"""One conversation, including the parent messages its cuts still include."""

from __future__ import annotations

import json
from collections import deque

from box import Box

from chatter import db as dbmod

_DIGEST_NOTE = (
    "JSON objects in earlier assistant messages are stored records of earlier turns. "
    "Your reply is prose. Never reply with a JSON object."
)


def _json_object(text):
    """True when text is one JSON object."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(value, dict)


class Conversation:
    """This conversation as the caller sees it.

    Messages may be stored on a parent. The generator walks those parents
    and applies each cut. Callers receive this conversation's log.
    """

    def __init__(self, row):
        self._row = row

    def __getattr__(self, name):
        return getattr(self._row, name)

    def segments(self):
        """The chain of rows that makes up this conversation, newest first.

        Each is Box(conversation_id, cut). cut is None for this
        conversation's own rows. For each ancestor it is the fork's
        fork_message_id: rows of that ancestor at or before the cut are
        part of this conversation. A missing cut ends the chain. Read from
        the conversations table alone, so whether any message belongs to
        this conversation is one lookup here, without reading the rows.
        """
        out = []
        conv = self._row
        cut = None
        while conv is not None:
            out.append(Box(conversation_id=conv.id, cut=cut))
            if not conv.parent_id or conv.fork_message_id is None:
                break
            cut = conv.fork_message_id
            conv = dbmod.db().q_conversation.first_row(conv.parent_id)
        return out

    def _applicable(self):
        """Digests this conversation applies, keyed by anchor id, as Box(l1, l2).

        A digest applies when both ends of its range belong to this
        conversation. Message ids interleave across sibling forks, but two
        conversations that both hold the anchor share every row between
        first_id and the anchor, so the two ends are enough. The raw tail
        is not considered here: the walk drops an anchor that falls inside
        it.

        This is where a table row becomes a digest: Box(id, layer,
        first_id, anchor_id, prior_id, text, duration_ms, created_at).
        The table's own column names, level, last_id and body, are read
        here and nowhere above.
        """
        cuts = {seg.conversation_id: seg.cut for seg in self.segments()}

        def ours(message_id, conversation_id):
            if conversation_id not in cuts:
                return False
            cut = cuts[conversation_id]
            return cut is None or message_id <= cut

        out = {}
        dbmod.db().q_compactions.perform()
        for row in dbmod.db().q_compactions:
            if not ours(row.first_id, row.first_conversation_id):
                continue
            if not ours(row.last_id, row.last_conversation_id):
                continue
            digest = Box(
                id=row.id,
                layer=row.level,
                first_id=row.first_id,
                anchor_id=row.last_id,
                prior_id=row.prior_id,
                text=row.body,
                duration_ms=row.duration_ms,
                created_at=row.created_at,
            )
            slot = out.setdefault(digest.anchor_id, Box(l1=None, l2=None))
            slot["l1" if digest.layer == 1 else "l2"] = digest
        return out

    def digests(self):
        """Every digest this conversation applies, oldest anchor first, L1 before L2 on one anchor."""
        out = []
        for slot in self._applicable().values():
            out.extend(digest for digest in (slot.l1, slot.l2) if digest is not None)
        out.sort(key=lambda digest: (digest.anchor_id, digest.layer))
        return out

    @classmethod
    def load(cls, conversation_id):
        row = dbmod.db().q_conversation.first_row(conversation_id)
        if row is None:
            return None
        return cls(row)

    @classmethod
    def create(cls, title, prompt_name, prompt_text, parent_id=None, cut=None, tweak=None):
        """Insert a conversation. The statement returns the new id."""
        row = dbmod.db().c_insert_conversation.first_row(
            title[:200],
            prompt_name,
            prompt_text,
            dbmod.now_local(),
            parent_id,
            cut,
            tweak,
        )
        return cls.load(row.id)

    def messages(self):
        """Yield this conversation's messages, latest first, from the cursor.

        Start on this conversation. When its own rows run out, cross to the
        parent and keep only rows at or before this fork's cut. The next
        cross uses the parent's cut, so a tail that fork already left out
        stays left out. Rows stream from the statement's cursor, so a
        caller that stops early reads no further. The two message cursors
        are shared: nothing may run them again until this walk is done,
        and the loop below is not a yield from, which would close the
        shared cursor when a caller stops early.
        """
        for seg in self.segments():
            if seg.cut is None:
                cursor = dbmod.db().q_messages_desc
                cursor.perform(seg.conversation_id)
            else:
                cursor = dbmod.db().q_messages_through
                cursor.perform(seg.conversation_id, seg.cut)
            for row in cursor:  # noqa: UP028  yield from would forward close() to the shared cursor
                yield row

    def walk(self):
        """Yield Box(row, l1, l2) for this conversation, newest first.

        l1 and l2 are the digests anchored on this row that this
        conversation applies, or None. Every row and every anchor is
        reported. The consumer decides which rows go as written, where
        the raw tail ends, and what a digest replaces: the walk only
        names what is there.
        """
        applicable = self._applicable()
        for row in self.messages():
            anchored = applicable.get(row.id)
            yield Box(
                row=row,
                l1=anchored and anchored.l1,
                l2=anchored and anchored.l2,
            )

    def last_id(self):
        """The latest message in this log, or None when it is empty."""
        for row in self.messages():
            return row.id
        return None

    def message(self, message_id):
        """The row with this id, or None when it is not in this log."""
        for row in self.messages():
            if row.id == message_id:
                return row
        return None

    def before_reply(self, message_id):
        """The user message that produced an assistant reply.

        None when that reply is not in this log, or the message before it
        is not a user message. The turns before that user message are not
        returned. gather walks them.
        """
        seen = False
        for row in self.messages():
            if not seen:
                if row.id == message_id and row.role == "assistant":
                    seen = True
                continue
            if row.role == "user":
                return row
            return None
        return None

    def cut_before(self, message_id):
        """The message id before this user row, or None when it is first.

        The edited row and everything after it stay on the parent. A missing
        row, or one that is not a user message, is a caller bug.
        """
        previous = None
        for row in self._rows_oldest_first():
            if row.id == message_id:
                if row.role != "user":
                    raise ValueError(f"message {message_id} is not a user message")
                return previous.id if previous else None
            previous = row
        raise ValueError(f"message {message_id} is not in this conversation")

    def _rows_oldest_first(self):
        """This conversation, oldest first.

        The newest-first walk has to finish before the oldest row is
        first, so this buffers.
        """
        rows = deque()
        for row in self.messages():
            rows.appendleft(row)
        return rows

    def display_messages(self):
        """Yield this conversation oldest first, for the page.

        The page shows each row's content as written. Compactions are
        not shown.
        """
        yield from self._rows_oldest_first()

    def gather(self, user_text, *, omit_from=None, raw_tail=30, tweak=None):
        """The chat-completions list for one turn.

        The system message is this conversation's stored prompt. Send
        leaves omit_from None. Regenerate and edit rebuild the request as
        it stood before an earlier user message: they pass that message's
        id, and that row and every newer row are dropped before the tail
        is counted. Both found the id in this conversation a moment
        earlier, so never meeting it raises ValueError rather than quietly
        sending everything. The last raw_tail messages go as written,
        anchors among them ignored. Older
        than that, the walk is newest first: an L2 digest sends its text
        and nothing else back to its first_id; an L1 digest sends its text
        in place of the assistant replies back to its first_id, and the
        user lines among them as written; any other row goes as written.
        The request is that selection oldest first. A tweak, when set, is a
        second system message after that log and before the new user line.
        user_text is appended last, so it does not push a stored message
        out of the tail. When an assistant turn in that list is
        a JSON object, a system message after the tweak and before the new
        user line says the reply is prose. That note calls digests records,
        a word for the chat model, not this code.
        """
        history = deque()
        skip_to = None
        skip_users = False
        seen = omit_from is None
        counted = 0
        for step in self.walk():
            row = step.row
            if not seen:
                seen = row.id == omit_from
                continue
            counted += 1
            if counted <= raw_tail:
                history.appendleft({"role": row.role, "content": row.content})
                continue
            if skip_to is not None and row.id >= skip_to:
                if skip_users or row.role == "assistant":
                    continue
                history.appendleft({"role": row.role, "content": row.content})
                continue
            skip_to = None
            if step.l2 is not None:
                history.appendleft({"role": "assistant", "content": step.l2.text})
                skip_to, skip_users = step.l2.first_id, True
            elif step.l1 is not None:
                history.appendleft({"role": "assistant", "content": step.l1.text})
                skip_to, skip_users = step.l1.first_id, False
            else:
                history.appendleft({"role": row.role, "content": row.content})
        if not seen:
            raise ValueError(f"message {omit_from} is not in this conversation")
        messages = [{"role": "system", "content": self.prompt_text}]
        messages.extend(history)
        tweak = (tweak or "").strip()
        if tweak:
            messages.append({"role": "system", "content": tweak})
        if any(
            message["role"] == "assistant" and _json_object(message["content"])
            for message in messages
        ):
            messages.append({"role": "system", "content": _DIGEST_NOTE})
        messages.append({"role": "user", "content": user_text})
        return messages

    def next_l1_range(self, raw_tail, l1_opening_replies, l1_range_replies):
        """The next ready L1 range outside the raw tail, or None.

        Walk newest first. Past the tail, collect rows until the newest
        row that is done: one anchoring an applicable digest, or one inside
        the range of a digest anchored in the tail. The L1 digest anchored
        there is the prior. The range is the oldest l1_range_replies
        replies collected, l1_opening_replies when no digest exists yet,
        with the user lines among them. Fewer, and nothing is ready. A
        digest anchored in the tail already covers the rows under it, so
        they are not compacted twice even though the request sends them
        as written. This method does not call a model and does not write.

        Returns Box(prior_text, prior_id, first_id, anchor_id, folded,
        exchanges, remaining). prior_text is the prior digest's text and
        prior_id its row, both None on the opening. first_id through
        anchor_id is the compaction model's input. remaining counts the
        ready ranges the collected replies hold, this one included.
        """
        if l1_opening_replies < 1 or l1_range_replies < 1:
            raise ValueError("range sizes must be at least 1")
        prior = None
        cover_to = None
        collected = []
        for n, step in enumerate(self.walk()):
            for anchor in (step.l2, step.l1):
                if anchor is not None and (cover_to is None or anchor.first_id < cover_to):
                    cover_to = anchor.first_id
            if n < raw_tail:
                continue
            if step.l1 is not None or step.l2 is not None:
                prior = step.l1
                break
            if cover_to is not None and step.row.id >= cover_to:
                # Under a digest anchored in the tail. Nothing newer is left to compact.
                return None
            collected.append(step.row)
        collected.reverse()
        replies = [i for i, row in enumerate(collected) if row.role == "assistant"]
        size = l1_range_replies if prior is not None else l1_opening_replies
        if len(replies) < size:
            return None
        rows = collected[:replies[size - 1] + 1]
        folded = [row for row in rows if row.role == "assistant"]
        return Box(
            prior_text=prior and prior.text,
            prior_id=prior and prior.id,
            first_id=rows[0].id,
            anchor_id=folded[-1].id,
            folded=len(folded),
            exchanges=[Box(id=row.id, role=row.role, content=row.content) for row in rows],
            remaining=1 + (len(replies) - size) // l1_range_replies,
        )

    def next_l2_range(self, raw_tail, l2_range_digests):
        """The next ready L2 range outside the raw tail, or None.

        Walk newest first. Past the tail, collect rows until the newest
        row anchoring an applicable L2 digest; that digest is the prior.
        Among the rows collected, a row anchoring an applicable L1 digest
        is a digest, a user line goes as written, and a reply folded into
        a digest is passed over. The range is the oldest l2_range_digests
        digests collected with the user lines among them. Fewer, and
        nothing is ready. A reply that is neither a digest nor folded
        would sit raw inside the range; the selection rules make that
        impossible, and met anyway nothing is ready rather than a range
        with a hole. An L2 digest anchored in the
        tail already covers the rows under it. This method does not call
        a model and does not write.

        Returns Box(prior_text, prior_id, first_id, anchor_id, exchanges,
        gross_chars, remaining). prior_text is the prior digest's text and
        prior_id its row, both None on the first range. exchanges are the
        user lines and the L1 digests in order; gross_chars is their size,
        which is what would leave the chat request. remaining counts the
        ready ranges the collected digests hold, this one included.
        """
        if l2_range_digests < 1:
            raise ValueError("l2 size must be at least 1")
        prior = None
        l2_cover = None
        l1_cover = None
        collected = []
        for n, step in enumerate(self.walk()):
            if step.l1 is not None and (l1_cover is None or step.l1.first_id < l1_cover):
                l1_cover = step.l1.first_id
            if n < raw_tail:
                if step.l2 is not None and (l2_cover is None or step.l2.first_id < l2_cover):
                    l2_cover = step.l2.first_id
                continue
            if step.l2 is not None:
                prior = step.l2
                break
            if l2_cover is not None and step.row.id >= l2_cover:
                # Under an L2 digest anchored in the tail. Nothing newer is left to compact.
                return None
            if step.l1 is not None:
                collected.append(Box(row=step.row, digest=step.l1))
            elif step.row.role == "assistant" and l1_cover is not None and step.row.id >= l1_cover:
                continue
            else:
                collected.append(Box(row=step.row, digest=None))
        collected.reverse()
        digests = [i for i, item in enumerate(collected) if item.digest is not None]
        if len(digests) < l2_range_digests:
            return None
        rows = collected[:digests[l2_range_digests - 1] + 1]
        if any(item.digest is None and item.row.role == "assistant" for item in rows):
            return None
        exchanges = []
        gross = 0
        for item in rows:
            if item.digest is not None:
                exchanges.append(Box(id=item.row.id, role="assistant", content=item.digest.text))
                gross += len(item.digest.text)
            else:
                exchanges.append(Box(id=item.row.id, role="user", content=item.row.content))
                gross += len(item.row.content)
        return Box(
            prior_text=prior and prior.text,
            prior_id=prior and prior.id,
            first_id=rows[0].row.id,
            anchor_id=rows[-1].row.id,
            exchanges=exchanges,
            gross_chars=gross,
            remaining=len(digests) // l2_range_digests,
        )

    def kept_tweak(self, prompt_text):
        """The tweak a fork onto prompt_text carries.

        This conversation's tweak when the prompt text stays the same,
        else None: a fork onto a new prompt is taken to have folded the
        tweak into it.
        """
        return self.tweak if prompt_text == self.prompt_text else None

    def fork(self, title, prompt_name, prompt_text, cut):
        """A child conversation. Messages stay where they were written."""
        return Conversation.create(
            title, prompt_name, prompt_text, self.id, cut, self.kept_tweak(prompt_text),
        )
