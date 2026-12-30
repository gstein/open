"""Compaction: the request to the compressor, the check of its reply, and the run.

The Compactor carries the configured sizes, the model alias, the prompts
directory and the HTTP transport, and runs one clump or one L2 span end
to end: choose it, build the request, call the model, check the reply,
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
    effect on the next call. prompts_dir holds _compress.md and
    _L2_compress.md. transport is an httpx transport for tests, or None
    for the network.
    """

    def __init__(self, cfg, prompts_dir, transport=None):
        self.cfg = cfg
        self.prompts_dir = prompts_dir
        self.transport = transport

    @property
    def raw_tail(self):
        return int(self.cfg.compaction.raw_messages)

    @property
    def opening_assistants(self):
        return int(self.cfg.compaction.opening_assistants)

    @property
    def clump_assistants(self):
        return int(self.cfg.compaction.clump_assistants)

    @property
    def l2_records(self):
        return int(self.cfg.compaction.l2_records)

    @property
    def model(self):
        return str(self.cfg.compaction.model).strip()

    def next_clump(self, conv):
        """The clump a run would take next, or None."""
        return conv.next_clump(self.raw_tail, self.opening_assistants, self.clump_assistants)

    def next_l2(self, conv):
        """The L2 span a run would take next, or None."""
        return conv.next_l2(self.raw_tail, self.l2_records)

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

    async def run_clump(self, conv):
        """Compact one clump. The model call stays outside the write transaction.

        Returns Box(anchor_id, digest_id, folded, duration, saved_tokens),
        or Box(reason) with anchor_id when a clump was chosen but not
        stored. duration is the model call in seconds. saved_tokens is an
        estimate at four characters per token, negative when the digest is
        larger than the replies it replaced.
        """
        clump = self.next_clump(conv)
        if clump is None:
            return Box(reason="nothing waiting")
        try:
            system = prompts.load_named(self.prompts_dir, "_compress.md")
        except prompts.OperatorPromptError as e:
            return Box(anchor_id=clump.anchor_id, reason=str(e))
        messages = clump_messages(system, clump)
        _LOGGER.info(
            f"Compact conversation={conv.id} anchor={clump.anchor_id} model={self.model} "
            f"exchanges={len(clump.exchanges)}"
        )
        started = time.perf_counter()
        try:
            result = await openrouter.complete(
                self.cfg, self.model, messages, json_object=True, transport=self.transport,
            )
        except (openrouter.MissingKey, openrouter.OpenRouterError) as e:
            return Box(anchor_id=clump.anchor_id, reason=str(e))
        accepted = accept_l1(result.text)
        if "reason" in accepted:
            return Box(anchor_id=clump.anchor_id, reason=accepted.reason)
        digest_id, duration = self._store(
            conv, 1, clump.first_id, clump.anchor_id, clump.prior_id, accepted.text,
            "_compress.md", system, result, started,
        )
        original = sum(len(row.content) for row in clump.exchanges if row.role == "assistant")
        saved_tokens = round((original - len(accepted.text)) / 4)
        _LOGGER.info(
            f"Compact committed conversation={conv.id} anchor={clump.anchor_id} "
            f"digest={digest_id} folded={clump.folded} saved_tokens={saved_tokens}"
        )
        return Box(
            anchor_id=clump.anchor_id,
            digest_id=digest_id,
            folded=clump.folded,
            duration=duration,
            saved_tokens=saved_tokens,
        )

    async def run_l2(self, conv):
        """Compact one L2 span. The model call stays outside the write transaction.

        Returns Box(anchor_id, digest_id, duration, saved_tokens), or
        Box(reason) with anchor_id when a span was chosen but not stored.
        """
        group = self.next_l2(conv)
        if group is None:
            return Box(reason="nothing waiting")
        try:
            system = prompts.load_named(self.prompts_dir, "_L2_compress.md")
        except prompts.OperatorPromptError as e:
            return Box(anchor_id=group.anchor_id, reason=str(e))
        messages = l2_messages(system, group)
        _LOGGER.info(
            f"L2 conversation={conv.id} anchor={group.anchor_id} model={self.model} "
            f"lines={len(group.exchanges)}"
        )
        started = time.perf_counter()
        try:
            result = await openrouter.complete(
                self.cfg, self.model, messages, json_object=True, transport=self.transport,
            )
        except (openrouter.MissingKey, openrouter.OpenRouterError) as e:
            return Box(anchor_id=group.anchor_id, reason=str(e))
        accepted = accept_l2(result.text)
        if "reason" in accepted:
            return Box(anchor_id=group.anchor_id, reason=accepted.reason)
        digest_id, duration = self._store(
            conv, 2, group.first_id, group.anchor_id, group.prior_id, accepted.text,
            "_L2_compress.md", system, result, started,
        )
        saved_tokens = round((group.gross_chars - len(accepted.text)) / 4)
        _LOGGER.info(
            f"L2 committed conversation={conv.id} anchor={group.anchor_id} "
            f"digest={digest_id} saved_tokens={saved_tokens}"
        )
        return Box(
            anchor_id=group.anchor_id,
            digest_id=digest_id,
            duration=duration,
            saved_tokens=saved_tokens,
        )


def clump_messages(system_text, clump):
    """The chat-completion messages sent to the compressor LLM for one clump.

    The prior digest goes under the key previous_record, omitted on the
    opening, embedded as an object so this call can read its fields.
    exchanges are the raw lines, in order, role and content only. The
    keys are the prompt's contract and keep their names.
    """
    payload = {}
    if clump.prior_text:
        payload["previous_record"] = json.loads(clump.prior_text)
    payload["exchanges"] = [
        {"role": row.role, "content": row.content} for row in clump.exchanges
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


def l2_messages(system_text, group):
    """The chat-completion messages sent to the compressor LLM for one L2 span.

    The prior digest goes under the key previous_l2, omitted on the first
    span, embedded as an object. span is this block in order: user lines
    as written, and the L1 digests as objects under the key record. The
    keys are the prompt's contract and keep their names.
    """
    payload = {}
    if group.prior_text:
        payload["previous_l2"] = json.loads(group.prior_text)
    span = []
    for row in group.exchanges:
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
