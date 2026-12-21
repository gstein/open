"""One conversation, including the parent messages its cuts still include."""

from __future__ import annotations

from collections import deque

from box import Box

from chatter import db as dbmod


def _completion_text(row):
    """Text an older assistant row contributes to a chat completion.

    A stored compact is sent as its text. The page does not use this. A
    later rendering of a compact object belongs here, because that string
    is part of the cached prefix.
    """
    if row.role == "assistant" and row.compact:
        return row.compact
    return row.content


def _prior_exchanges(rows, stop_index, count):
    """Up to count user-then-assistant exchanges immediately before stop_index.

    Oldest first. Each entry is a Box with role and content, taken from
    content. count is a number of exchanges, not a number of messages.
    """
    chosen = []
    i = stop_index - 1
    while i >= 1 and len(chosen) < count:
        reply = rows[i]
        earlier = rows[i - 1]
        if reply.role == "assistant" and earlier.role == "user":
            chosen.append((earlier, reply))
            i -= 2
            continue
        i -= 1
    chosen.reverse()
    out = []
    for earlier, reply in chosen:
        out.append(Box(role="user", content=earlier.content))
        out.append(Box(role="assistant", content=reply.content))
    return out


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
        not. User rows use content. user_text is appended after that tail,
        so it does not push a stored message into the compacted prefix.
        """
        rows = self._rows_oldest_first(omit_from)
        older_count = max(0, len(rows) - raw_tail)
        messages = [{"role": "system", "content": self.prompt_text}]
        for i, row in enumerate(rows):
            text = _completion_text(row) if i < older_count else row.content
            messages.append({"role": row.role, "content": text})
        messages.append({"role": "user", "content": user_text})
        return messages

    def next_compaction(self, raw_tail, initial_replies):
        """The next assistant reply to compact, or None.

        The target is the oldest assistant reply outside the raw tail whose
        compact is empty. previous_record is the compact on the previous
        assistant reply. prior_replies is the raw exchanges before that
        reply's user line, and only when previous_record is empty. This
        does not call a model and does not write the column.
        """
        rows = list(self._rows_oldest_first())
        cut = max(0, len(rows) - raw_tail)
        target_index = None
        for i in range(cut):
            row = rows[i]
            if row.role == "assistant" and not row.compact:
                target_index = i
                break
        if target_index is None:
            return None
        target = rows[target_index]
        previous_record = None
        for row in reversed(rows[:target_index]):
            if row.role == "assistant":
                previous_record = row.compact or None
                break
        user_index = None
        for i in range(target_index - 1, -1, -1):
            if rows[i].role == "user":
                user_index = i
                break
        next_user_line = None
        for row in rows[target_index + 1:]:
            if row.role == "user":
                next_user_line = row.content
                break
        # Index 0 is a real row. None is the missing user line.
        stop = user_index if user_index is not None else target_index
        prior = [] if previous_record else _prior_exchanges(rows, stop, initial_replies)
        user_line = rows[user_index].content if user_index is not None else None
        return Box(
            target_id=target.id,
            previous_record=previous_record,
            prior_replies=prior,
            user_line=user_line,
            target_reply=target.content,
            next_user_line=next_user_line,
        )

    def fork(self, title, prompt_name, prompt_text, cut):
        """A child conversation. Messages stay where they were written."""
        return Conversation.create(title, prompt_name, prompt_text, self.id, cut)
