"""One conversation, including the parent messages its cuts still include."""

from __future__ import annotations

import json
from collections import deque

from box import Box

from chatter import db as dbmod


def _l2_plan(rows, cut, l2_records):
    """Full L2 groups waiting after the newest stored anchor, oldest first.

    A record at or before that anchor already belongs to a span, even when
    its own l2 is empty. The next group starts after the anchor, so it does
    not skip one to take later records and it does not start in front of one.
    An anchor inside the raw tail still counts: nothing outside the tail is
    after it. A still-raw assistant inside a span stops the walk. A short
    remainder is not a group.

    Returns the groups and a state: ready, short, hole, or done. Each group
    is Box(previous_l2, exchanges, anchor_id, gross_chars). previous_l2 is
    the stored text on the first group only. Later groups are a size, not a
    call, because their previous object does not exist until the first write.
    exchanges are the user lines and the first-level records in the span.
    gross_chars is the user text plus those records, which is what would
    leave the chat request.
    """
    if l2_records < 1:
        raise ValueError("l2 size must be at least 1")
    boundary = -1
    previous_l2 = None
    for i, row in enumerate(rows):
        if row.role == "assistant" and row.l2:
            boundary = i
            previous_l2 = row.l2
    candidates = []
    for i in range(cut):
        row = rows[i]
        if i <= boundary:
            continue
        if row.role == "assistant" and row.compact and row.compact != "null":
            candidates.append(i)
    groups = []
    blocked = False
    offset = 0
    while offset + l2_records <= len(candidates):
        anchor_i = candidates[offset + l2_records - 1]
        span = rows[boundary + 1:anchor_i + 1]
        if any(item.role == "assistant" and not item.compact for item in span):
            blocked = True
            break
        exchanges = []
        gross = 0
        for item in span:
            if item.role == "user":
                exchanges.append(Box(id=item.id, role="user", content=item.content))
                gross += len(item.content)
            elif item.role == "assistant" and item.compact and item.compact != "null":
                exchanges.append(Box(id=item.id, role="assistant", content=item.compact))
                gross += len(item.compact)
        groups.append(Box(
            previous_l2=previous_l2,
            exchanges=exchanges,
            anchor_id=rows[anchor_i].id,
            gross_chars=gross,
        ))
        # The next size starts after this anchor. Its text is not stored yet.
        previous_l2 = None
        boundary = anchor_i
        offset += l2_records
    if groups:
        state = "ready"
    elif blocked:
        state = "hole"
    elif candidates:
        state = "short"
    else:
        state = "done"
    return groups, state


_RECORD_NOTE = (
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
        """Compactions this conversation applies, keyed by last_id, as Box(l1, l2).

        A compaction applies when both ends of its range belong to this
        conversation. Message ids interleave across sibling forks, but two
        conversations that both hold last_id share every row between
        first_id and last_id, so the two ends are enough. The raw tail is
        not considered here: the walk drops an anchor that falls inside it.
        """
        cuts = {seg.conversation_id: seg.cut for seg in self.segments()}

        def ours(message_id, conversation_id):
            if conversation_id not in cuts:
                return False
            cut = cuts[conversation_id]
            return cut is None or message_id <= cut

        out = {}
        dbmod.db().q_compactions.perform()
        for item in dbmod.db().q_compactions:
            if not ours(item.first_id, item.first_conversation_id):
                continue
            if not ours(item.last_id, item.last_conversation_id):
                continue
            slot = out.setdefault(item.last_id, Box(l1=None, l2=None))
            slot["l1" if item.level == 1 else "l2"] = item
        return out

    @classmethod
    def load(cls, conversation_id):
        row = dbmod.db().q_conversation.first_row(conversation_id)
        if row is None:
            return None
        return cls(row)

    @classmethod
    def create(cls, title, prompt_name, prompt_text, parent_id=None, cut=None):
        """Insert a conversation. The statement returns the new id."""
        row = dbmod.db().c_insert_conversation.first_row(
            title[:200],
            prompt_name,
            prompt_text,
            dbmod.now_local(),
            parent_id,
            cut,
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
            for row in cursor:
                yield row

    def walk(self):
        """Yield Box(row, l1, l2) for this conversation, newest first.

        l1 and l2 are the compactions anchored on this row that this
        conversation applies, or None. Every row and every anchor is
        reported. The consumer decides which rows go as written, where
        the raw tail ends, and what a compaction replaces: the walk only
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

    def before_reply(self, message_id):
        """The user message that produced an assistant reply.

        None when that reply is not in this log, or the message before it
        is not a user message. The turns before that user message are not
        returned. completion_messages walks them.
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

    def _rows_oldest_first(self, omit_from=None):
        """This log, oldest first.

        omit_from drops that row and every newer row. The newest-first walk
        has to finish before the oldest row is first, so this buffers.
        A missing omit_from is a caller bug.
        """
        rows = deque()
        seen = omit_from is None
        for row in self.messages():
            if not seen:
                if row.id == omit_from:
                    seen = True
                continue
            rows.appendleft(row)
        if not seen:
            raise ValueError(f"message {omit_from} is not in this conversation")
        return rows

    def display_messages(self):
        """Yield this log oldest first, for the page.

        The page shows each row's content. A stored compact is not the text
        to render.
        """
        yield from self._rows_oldest_first()

    def completion_messages(self, user_text, *, omit_from=None, raw_tail=30, tweak=None):
        """The chat-completions list for one turn.

        The system message is this conversation's stored prompt. Send
        leaves omit_from None. Regenerate and edit rebuild the request as
        it stood before an earlier user message: they pass that message's
        id, and that row and every newer row are dropped before the tail
        is counted. Both found the id in this conversation a moment
        earlier, so never meeting it raises ValueError rather than quietly
        sending everything. The last raw_tail messages go as written,
        anchors among them ignored. Older
        than that, the walk is newest first: an L2 anchor sends its body
        and nothing else back to its first_id; an L1 anchor sends its body
        in place of the assistant replies back to its first_id, and the
        user lines among them as written; any other row goes as written.
        The request is that selection oldest first. A tweak, when set, is a
        second system message after that log and before the new user line.
        user_text is appended last, so it does not push a stored message
        into the compacted prefix. When an assistant turn in that list is
        a JSON object, a system message after the tweak and before the new
        user line says the reply is prose.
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
                history.appendleft({"role": "assistant", "content": step.l2.body})
                skip_to, skip_users = step.l2.first_id, True
            elif step.l1 is not None:
                history.appendleft({"role": "assistant", "content": step.l1.body})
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
            messages.append({"role": "system", "content": _RECORD_NOTE})
        messages.append({"role": "user", "content": user_text})
        return messages

    def next_clump(self, raw_tail, opening_assistants, clump_assistants):
        """The next unfinished clump outside the raw tail, or None.

        Walk newest first. Past the tail, collect rows until the newest
        row that is done: one anchoring an applicable record, or one inside
        the range of a record anchored in the tail. The record anchored
        there is the prior. The clump is the oldest clump_assistants
        replies collected, opening_assistants when no record exists yet,
        with the user lines among them. Fewer, and nothing is ready. A
        record anchored in the tail already covers the rows under it, so
        they are not compacted twice even though the request sends them
        as written. This method does not call a model and does not write.

        Returns Box(previous_record, prior_id, first_id, record_id, folded,
        exchanges, remaining). previous_record is the prior's body and
        prior_id its row, both None on the opening. first_id through
        record_id is the compressor's input. remaining counts the full
        clumps the collected replies hold, this one included.
        """
        if opening_assistants < 1 or clump_assistants < 1:
            raise ValueError("clump sizes must be at least 1")
        previous = None
        cover_to = None
        collected = []
        for n, step in enumerate(self.walk()):
            for anchor in (step.l2, step.l1):
                if anchor is not None and (cover_to is None or anchor.first_id < cover_to):
                    cover_to = anchor.first_id
            if n < raw_tail:
                continue
            if step.l1 is not None or step.l2 is not None:
                previous = step.l1
                break
            if cover_to is not None and step.row.id >= cover_to:
                # Under a record anchored in the tail. Nothing newer is waiting.
                return None
            collected.append(step.row)
        collected.reverse()
        replies = [i for i, row in enumerate(collected) if row.role == "assistant"]
        size = clump_assistants if previous is not None else opening_assistants
        if len(replies) < size:
            return None
        span = collected[:replies[size - 1] + 1]
        assistants = [row for row in span if row.role == "assistant"]
        return Box(
            previous_record=previous and previous.body,
            prior_id=previous and previous.id,
            first_id=span[0].id,
            record_id=assistants[-1].id,
            folded=len(assistants),
            exchanges=[Box(id=row.id, role=row.role, content=row.content) for row in span],
            remaining=1 + (len(replies) - size) // clump_assistants,
        )

    def next_l2(self, raw_tail, l2_records):
        """The next unfinished L2 group outside the raw tail, or None.

        Walk newest first. Past the tail, collect rows until the newest
        row anchoring an applicable L2; that L2 is the prior. Among the
        rows collected, a row anchoring an applicable L1 is a record, a
        user line goes as written, and a reply folded into a record is
        skipped. The group is the oldest l2_records records collected with
        the user lines among them. Fewer, and nothing is ready. A reply
        that is neither a record nor folded would sit raw inside the span;
        the selection rules make that impossible, and met anyway nothing
        is ready rather than a span with a hole. An L2 anchored in the
        tail already covers the rows under it. This method does not call
        a model and does not write.

        Returns Box(previous_l2, prior_id, first_id, anchor_id, exchanges,
        gross_chars, remaining). previous_l2 is the prior's body and
        prior_id its row, both None on the first span. exchanges are the
        user lines and the records in order; gross_chars is their size,
        which is what would leave the chat request. remaining counts the
        full groups the collected records hold, this one included.
        """
        if l2_records < 1:
            raise ValueError("l2 size must be at least 1")
        previous = None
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
                previous = step.l2
                break
            if l2_cover is not None and step.row.id >= l2_cover:
                # Under an L2 anchored in the tail. Nothing newer is waiting.
                return None
            if step.l1 is not None:
                collected.append(Box(row=step.row, record=step.l1))
            elif step.row.role == "assistant" and l1_cover is not None and step.row.id >= l1_cover:
                continue
            else:
                collected.append(Box(row=step.row, record=None))
        collected.reverse()
        records = [i for i, item in enumerate(collected) if item.record is not None]
        if len(records) < l2_records:
            return None
        span = collected[:records[l2_records - 1] + 1]
        if any(item.record is None and item.row.role == "assistant" for item in span):
            return None
        exchanges = []
        gross = 0
        for item in span:
            if item.record is not None:
                exchanges.append(Box(id=item.row.id, role="assistant", content=item.record.body))
                gross += len(item.record.body)
            else:
                exchanges.append(Box(id=item.row.id, role="user", content=item.row.content))
                gross += len(item.row.content)
        return Box(
            previous_l2=previous and previous.body,
            prior_id=previous and previous.id,
            first_id=span[0].row.id,
            anchor_id=span[-1].row.id,
            exchanges=exchanges,
            gross_chars=gross,
            remaining=len(records) // l2_records,
        )

    def fork(self, title, prompt_name, prompt_text, cut):
        """A child conversation. Messages stay where they were written."""
        return Conversation.create(title, prompt_name, prompt_text, self.id, cut)
