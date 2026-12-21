"""One conversation, including the parent messages its cuts still include."""

from __future__ import annotations

from collections import deque

from chatter import db as dbmod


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
        """The user message that produced an assistant reply, and the turns before it.

        Newest-first, drop that reply and anything after it. None when the
        reply is not in this log, or nothing before it is a user message.
        The turns are oldest first.
        """
        seen = False
        prior = deque()
        for row in self.messages():
            if not seen:
                if row.id == message_id and row.role == "assistant":
                    seen = True
                continue
            prior.appendleft(row)
        if not seen or not prior or prior[-1].role != "user":
            return None
        user_row = prior.pop()
        return user_row, prior

    def build_messages(self, history, user_text):
        """System message, then the turns it was given, then the new user text.

        The system message is this conversation's stored prompt. Nothing else
        is added to it.
        """
        messages = [{"role": "system", "content": self.prompt_text}]
        for row in history:
            messages.append({"role": row.role, "content": row.content})
        messages.append({"role": "user", "content": user_text})
        return messages

    def fork(self, title, prompt_name, prompt_text, cut):
        """A child conversation. Messages stay where they were written."""
        return Conversation.create(title, prompt_name, prompt_text, self.id, cut)
