"""Compaction: the request to the compaction model, the check of its reply, and the run.

The Compactor carries the configured sizes, the model alias, the prompts
directory and the HTTP transport, and runs one L1 or L2 range end to
end: choose it, build the request, call the model, check the reply,
store it. The functions after it are the pure parts and have no side
effects. A reply that fails the shape check is not rewritten into a
cleaner object.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time

from box import Box

from chatter import db as dbmod
from chatter import openrouter
from chatter import prompts

_LOGGER = logging.getLogger(__name__)


class Compactor:
    """Compaction as configured. One per process, built by chatter.configure.

    The sizes read cfg.compaction on each use, so a change there takes
    effect on the next call. prompts_dir holds _compact_L1.md and
    _compact_L2.md. transport is an httpx transport for tests, or None
    for the network.
    """

    def __init__(self, cfg, prompts_dir, transport=None):
        self.cfg = cfg
        self.prompts_dir = prompts_dir
        self.transport = transport

    @property
    def raw_tail(self):
        return int(self.cfg.compaction.raw_tail)

    @property
    def l1_opening_replies(self):
        return int(self.cfg.compaction.l1_opening_replies)

    @property
    def l1_range_replies(self):
        return int(self.cfg.compaction.l1_range_replies)

    @property
    def l2_range_digests(self):
        return int(self.cfg.compaction.l2_range_digests)

    @property
    def model(self):
        return str(self.cfg.compaction.model).strip()

    def next_l1_range(self, conv):
        """The L1 range a run would take next, or None."""
        return conv.next_l1_range(self.raw_tail, self.l1_opening_replies, self.l1_range_replies)

    def next_l2_range(self, conv):
        """The L2 range a run would take next, or None."""
        return conv.next_l2_range(self.raw_tail, self.l2_range_digests)

    def _prompt_id(self, name, text):
        """The prompt_texts row for this text as it was sent, stored once per version."""
        digest = hashlib.sha256(text.encode()).hexdigest()
        dbmod.db().c_insert_prompt_text.perform(name, digest, text)
        return dbmod.db().q_prompt_text_id.first_row(name, digest).id

    def _store(self, conv, layer, first_id, anchor_id, prior_id, text, prompt_name, system, result, started):
        """Insert one digest row and return its id and the elapsed seconds.

        The statement takes the table's own column names, level, last_id
        and body, until the schema follows the glossary.
        """
        elapsed = time.perf_counter() - started
        with dbmod.transaction():
            prompt_id = self._prompt_id(prompt_name, system)
            row = dbmod.db().c_insert_compaction.first_row(
                layer, first_id, anchor_id, prior_id, text, prompt_id, self.model,
                result.model, result.prompt_tokens, result.completion_tokens,
                round(elapsed * 1000), conv.id, dbmod.now_local(),
            )
        return row.id, round(elapsed, 3)

    async def compact_l1(self, conv):
        """Compact one L1 range. The model call stays outside the write transaction.

        Returns Box(anchor_id, digest_id, folded, duration, saved_tokens),
        or Box(reason) with anchor_id when a range was chosen but not
        stored. duration is the model call in seconds. saved_tokens is an
        estimate at four characters per token, negative when the digest is
        larger than the replies it folded.
        """
        l1_range = self.next_l1_range(conv)
        if l1_range is None:
            return Box(reason="no range is ready")
        try:
            system = prompts.load_named(self.prompts_dir, "_compact_L1.md")
        except prompts.OperatorPromptError as e:
            return Box(anchor_id=l1_range.anchor_id, reason=str(e))
        messages = l1_messages(system, l1_range)
        _LOGGER.info(
            f"Compact conversation={conv.id} anchor={l1_range.anchor_id} model={self.model} "
            f"rows={len(l1_range.exchanges)}"
        )
        started = time.perf_counter()
        try:
            result = await openrouter.complete(
                self.cfg, self.model, messages, json_object=True, transport=self.transport,
            )
        except (openrouter.MissingKey, openrouter.OpenRouterError) as e:
            return Box(anchor_id=l1_range.anchor_id, reason=str(e))
        accepted = accept_l1(result.text)
        if "reason" in accepted:
            return Box(anchor_id=l1_range.anchor_id, reason=accepted.reason)
        digest_id, duration = self._store(
            conv, 1, l1_range.first_id, l1_range.anchor_id, l1_range.prior_id, accepted.text,
            "_compact_L1.md", system, result, started,
        )
        original = sum(len(row.content) for row in l1_range.exchanges if row.role == "assistant")
        saved_tokens = round((original - len(accepted.text)) / 4)
        _LOGGER.info(
            f"Compact committed conversation={conv.id} anchor={l1_range.anchor_id} "
            f"digest={digest_id} folded={l1_range.folded} saved_tokens={saved_tokens}"
        )
        return Box(
            anchor_id=l1_range.anchor_id,
            digest_id=digest_id,
            folded=l1_range.folded,
            duration=duration,
            saved_tokens=saved_tokens,
        )

    async def compact_l2(self, conv):
        """Compact one L2 range. The model call stays outside the write transaction.

        Returns Box(anchor_id, digest_id, duration, saved_tokens), or
        Box(reason) with anchor_id when a range was chosen but not stored.
        """
        l2_range = self.next_l2_range(conv)
        if l2_range is None:
            return Box(reason="no range is ready")
        try:
            system = prompts.load_named(self.prompts_dir, "_compact_L2.md")
        except prompts.OperatorPromptError as e:
            return Box(anchor_id=l2_range.anchor_id, reason=str(e))
        messages = l2_messages(system, l2_range)
        _LOGGER.info(
            f"L2 conversation={conv.id} anchor={l2_range.anchor_id} model={self.model} "
            f"rows={len(l2_range.exchanges)}"
        )
        started = time.perf_counter()
        try:
            result = await openrouter.complete(
                self.cfg, self.model, messages, json_object=True, transport=self.transport,
            )
        except (openrouter.MissingKey, openrouter.OpenRouterError) as e:
            return Box(anchor_id=l2_range.anchor_id, reason=str(e))
        accepted = accept_l2(result.text)
        if "reason" in accepted:
            return Box(anchor_id=l2_range.anchor_id, reason=accepted.reason)
        digest_id, duration = self._store(
            conv, 2, l2_range.first_id, l2_range.anchor_id, l2_range.prior_id, accepted.text,
            "_compact_L2.md", system, result, started,
        )
        saved_tokens = round((l2_range.gross_chars - len(accepted.text)) / 4)
        _LOGGER.info(
            f"L2 committed conversation={conv.id} anchor={l2_range.anchor_id} "
            f"digest={digest_id} saved_tokens={saved_tokens}"
        )
        return Box(
            anchor_id=l2_range.anchor_id,
            digest_id=digest_id,
            duration=duration,
            saved_tokens=saved_tokens,
        )


def l1_messages(system_text, l1_range):
    """The chat-completion messages sent to the compaction model for one L1 range.

    The prior digest goes under the key previous_record, absent on the
    opening, embedded as an object so this call can read its fields.
    exchanges are the range's rows, in order, role and content only. The
    keys are the prompt's contract and keep their names.
    """
    payload = {}
    if l1_range.prior_text:
        payload["previous_record"] = json.loads(l1_range.prior_text)
    payload["exchanges"] = [
        {"role": row.role, "content": row.content} for row in l1_range.exchanges
    ]
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def accept_l1(text):
    """Box(text=original) when the reply is an L1 digest with the four fields, else Box(reason=...).

    `text` is the completion string and is returned unchanged. present and
    changed are arrays of strings. where and clock are strings, and clock
    may be empty. No message row is read or written.
    """
    try:
        digest = json.loads(text)
    except json.JSONDecodeError:
        return Box(reason="not JSON")
    if not isinstance(digest, dict):
        return Box(reason="not an object")
    reason = _l1_shape(digest)
    if reason:
        return Box(reason=reason)
    return Box(text=text)


def l2_messages(system_text, l2_range):
    """The chat-completion messages sent to the compaction model for one L2 range.

    The prior digest goes under the key previous_l2, absent on the first
    range, embedded as an object. span is the range in order: user lines
    as written, and the L1 digests as objects under the key record. The
    keys are the prompt's contract and keep their names.
    """
    payload = {}
    if l2_range.prior_text:
        payload["previous_l2"] = json.loads(l2_range.prior_text)
    span = []
    for row in l2_range.exchanges:
        if row.role == "assistant":
            span.append({"role": "assistant", "record": json.loads(row.content)})
        else:
            span.append({"role": "user", "content": row.content})
    payload["span"] = span
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def accept_l2(text):
    """Box(text=original) when the reply is an L2 digest with the six fields, else Box(reason=...).

    `text` is the completion string and is returned unchanged. present,
    characters, locations, changed, and residue are arrays of strings.
    where is a string. There is no clock. No message row is read or written.
    """
    try:
        digest = json.loads(text)
    except json.JSONDecodeError:
        return Box(reason="not JSON")
    if not isinstance(digest, dict):
        return Box(reason="not an object")
    reason = _l2_shape(digest)
    if reason:
        return Box(reason=reason)
    return Box(text=text)


def _string_list(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _l1_shape(digest):
    """None when this L1 digest has the four fields, else a reason string."""
    if "present" not in digest:
        return "present is missing"
    if not _string_list(digest["present"]):
        return "present is not an array of strings"
    if "where" not in digest:
        return "where is missing"
    if not isinstance(digest["where"], str):
        return "where is not a string"
    if "clock" not in digest:
        return "clock is missing"
    if not isinstance(digest["clock"], str):
        return "clock is not a string"
    if "changed" not in digest:
        return "changed is missing"
    if not _string_list(digest["changed"]):
        return "changed is not an array of strings"
    return None


def _l2_shape(digest):
    """None when this L2 digest has the six fields, else a reason string."""
    for key in ("present", "characters", "locations", "changed", "residue"):
        if key not in digest:
            return f"{key} is missing"
        if not _string_list(digest[key]):
            return f"{key} is not an array of strings"
    if "where" not in digest:
        return "where is missing"
    if not isinstance(digest["where"], str):
        return "where is not a string"
    return None
