"""One conversation, including the parent messages its cuts still include."""

from __future__ import annotations

from collections import deque

from box import Box

from chatter import db as dbmod


def _completion_text(row):
    """Text an older assistant row contributes to a chat completion.

    None means the row adds nothing. The text null marks a clump member
    whose record sits on a later reply. Any other stored compact is sent
    as its text. The page does not use this.
    """
    if row.role == "assistant" and row.compact == "null":
        return None
    if row.role == "assistant" and row.compact:
        return row.compact
    return row.content


class Conversation:
    """This conversation as the caller sees it.

    Messages may be stored on a parent. The generator walks those parents
    and applies each cut. Callers receive this conversation's log.
    """

    def __init__(self, row):
        self._row = row

    def __getattr__(self, name):
        return getattr(self._row, name)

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
        """Yield this conversation's messages, latest first.

        Start on this conversation. When its own rows run out, cross to the
        parent and keep only rows at or before this fork's cut. A missing cut
        means the parent chain is empty. The next cross uses the parent's cut,
        so a tail that fork already left out stays left out.
        """
        conv = self._row
        cut = None
        while conv is not None:
            if cut is None:
                dbmod.db().q_messages_desc.perform(conv.id)
                yield from dbmod.db().q_messages_desc.fetchall()
            else:
                dbmod.db().q_messages_through.perform(conv.id, cut)
                yield from dbmod.db().q_messages_through.fetchall()
            if not conv.parent_id or conv.fork_message_id is None:
                return
            cut = conv.fork_message_id
            conv = dbmod.db().q_conversation.first_row(conv.parent_id)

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

    def completion_messages(self, user_text, *, omit_from=None, raw_tail=30):
        """The chat-completions list for one turn.

        The system message is this conversation's stored prompt. omit_from
        drops that row and every newer row, then the tail is counted on what
        remains. The last raw_tail stored messages use content. Older
        assistant rows use compact when it is set, and content when it is
        not. The text null adds nothing. User rows use content. user_text
        is appended after that tail, so it does not push a stored message
        into the compacted prefix.
        """
        rows = self._rows_oldest_first(omit_from)
        older_count = max(0, len(rows) - raw_tail)
        messages = [{"role": "system", "content": self.prompt_text}]
        for i, row in enumerate(rows):
            if i < older_count:
                text = _completion_text(row)
                if text is None:
                    continue
            else:
                text = row.content
            messages.append({"role": row.role, "content": text})
        messages.append({"role": "user", "content": user_text})
        return messages

    def next_clump(self, raw_tail, opening_assistants, clump_assistants):
        """The next unfinished clump outside the raw tail, or None.

        The opening clump is opening_assistants replies when no record
        exists yet. Each later clump is clump_assistants. A short remainder
        waits. The text null is done and is not a record. Nulls with no
        record are left alone. This method does not call a model and does
        not write the column.

        Returns Box(previous_record, exchanges, null_ids, record_id).
        exchanges are the raw user lines and assistant replies of the block,
        oldest first. null_ids are the assistant replies that will store
        null. record_id stores the object. previous_record is None on the
        opening.
        """
        if opening_assistants < 1 or clump_assistants < 1:
            raise ValueError("clump sizes must be at least 1")
        rows = list(self._rows_oldest_first())
        cut = max(0, len(rows) - raw_tail)
        start = None
        for i in range(cut):
            row = rows[i]
            if row.role == "assistant" and not row.compact:
                start = i
                break
        if start is None:
            return None

        previous = None
        saw_null = False
        for row in reversed(rows[:start]):
            if row.role != "assistant" or not row.compact:
                continue
            if row.compact == "null":
                saw_null = True
                continue
            previous = row.compact
            break
        # A clump was left unfinished. Compacting past it would drop the missing object.
        if previous is None and saw_null:
            return None

        size = opening_assistants if previous is None else clump_assistants
        assistants = []
        end = None
        for i in range(start, cut):
            row = rows[i]
            if row.role != "assistant":
                continue
            if row.compact:
                # A done reply before the clump is full. Do not skip ahead.
                return None
            assistants.append(row)
            end = i
            if len(assistants) == size:
                break
        if len(assistants) < size:
            return None

        exchange_start = start
        for i in range(start - 1, -1, -1):
            if rows[i].role == "assistant":
                break
            exchange_start = i
        exchanges = [
            Box(id=row.id, role=row.role, content=row.content)
            for row in rows[exchange_start:end + 1]
        ]
        return Box(
            previous_record=previous,
            exchanges=exchanges,
            null_ids=[row.id for row in assistants[:-1]],
            record_id=assistants[-1].id,
        )

    def fork(self, title, prompt_name, prompt_text, cut):
        """A child conversation. Messages stay where they were written."""
        return Conversation.create(title, prompt_name, prompt_text, self.id, cut)
