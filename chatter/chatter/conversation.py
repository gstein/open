"""One conversation, including the parent messages its cuts still include."""

from __future__ import annotations

from collections import deque

from box import Box

from chatter import db as dbmod


def _clump_run(eligible, opening_assistants, clump_assistants):
    """The unfinished run outside the tail, and why a clump is or isn't ready.

    Returns state, the consecutive empty replies the pass would take, how
    many stored replies sit after that run, the size of the next clump, and
    "opening" or "continuation".
    """
    start = None
    for i, row in enumerate(eligible):
        if not row.compact:
            start = i
            break
    if start is None:
        state = "done"
        for row in reversed(eligible):
            if not row.compact:
                continue
            if row.compact == "null":
                state = "blocked"
            break
        return state, [], 0, 0, ""

    previous = None
    saw_null = False
    for row in reversed(eligible[:start]):
        if not row.compact:
            continue
        if row.compact == "null":
            saw_null = True
            continue
        previous = row.compact
        break
    if previous is None and saw_null:
        return "blocked", [], 0, opening_assistants, "opening"

    run = []
    stored_after = 0
    hit_stored = False
    for row in eligible[start:]:
        if row.compact:
            hit_stored = True
        if hit_stored:
            if row.compact:
                stored_after += 1
            continue
        run.append(row)
    kind = "opening" if previous is None else "continuation"
    need = opening_assistants if previous is None else clump_assistants
    if stored_after and len(run) < need:
        return "hole", run, stored_after, need, kind
    if len(run) < need:
        return "short", run, stored_after, need, kind
    return "ready", run, stored_after, need, kind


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

        The system message is this conversation's stored prompt. omit_from
        drops that row and every newer row, then the tail is counted on what
        remains. The last raw_tail stored messages use content. Older
        assistant rows use compact when it is set, and content when it is
        not. The text null adds nothing. User rows use content. A tweak, when
        set, is a second system message after that log and before the new
        user line. user_text is appended last, so it does not push a stored
        message into the compacted prefix.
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
        tweak = (tweak or "").strip()
        if tweak:
            messages.append({"role": "system", "content": tweak})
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

    def compaction_report(self, raw_tail, opening_assistants, clump_assistants):
        """Counts for the compaction dashboard. Does not call a model or write.

        Token estimates are not made here. The page divides character totals
        by four. State is ready, short, blocked, hole, or done, matching
        next_clump: a full clump is ready, a short remainder waits, nulls
        with no record are blocked, and a stored compact inside the next
        clump is a hole.
        """
        if opening_assistants < 1 or clump_assistants < 1:
            raise ValueError("clump sizes must be at least 1")
        rows = list(self._rows_oldest_first())
        cut = max(0, len(rows) - raw_tail)
        users = assistants = 0
        user_chars = assistant_chars = 0
        own_messages = inherited_messages = 0
        measured = None
        measured_at = None
        model_id = None
        for i, row in enumerate(rows):
            if row.conversation_id == self.id:
                own_messages += 1
            else:
                inherited_messages += 1
            if row.role == "user":
                users += 1
                user_chars += len(row.content)
            elif row.role == "assistant":
                assistants += 1
                assistant_chars += len(row.content)
                measured = row.prompt_tokens
                measured_at = i
                if row.model:
                    model_id = row.model
        raw_before = None
        if measured_at is not None:
            raw_before = len(self.prompt_text) + sum(len(row.content) for row in rows[:measured_at])

        before_users = before_user_chars = 0
        before_raw = before_raw_chars = 0
        record_messages = sent_record = skipped_nulls = skipped_chars = 0
        for i, row in enumerate(rows):
            if i >= cut:
                break
            if row.role == "assistant" and row.compact == "null":
                skipped_nulls += 1
                skipped_chars += len(row.content)
            elif row.role == "assistant" and row.compact:
                record_messages += 1
                sent_record += len(row.compact)
            elif row.role == "user":
                before_users += 1
                before_user_chars += len(row.content)
            elif row.role == "assistant":
                before_raw += 1
                before_raw_chars += len(row.content)
        tail = rows[cut:]
        tail_chars = sum(len(row.content) for row in tail)
        gathered_messages = 1 + before_users + before_raw + record_messages + len(tail)
        gathered = (
            len(self.prompt_text) + before_user_chars + before_raw_chars
            + sent_record + tail_chars
        )

        eligible = [row for row in rows[:cut] if row.role == "assistant"]
        folded = sum(1 for row in eligible if row.compact == "null")
        clumps = []
        pending = []
        for row in eligible:
            if not row.compact:
                break
            if row.compact == "null":
                pending.append(row)
                continue
            original = sum(len(item.content) for item in pending) + len(row.content)
            clumps.append(Box(
                record_id=row.id,
                folded=len(pending) + 1,
                original_chars=original,
                record_chars=len(row.compact),
            ))
            pending = []

        state, run, stored_after, next_need, next_kind = _clump_run(
            eligible, opening_assistants, clump_assistants,
        )
        if len(run) >= next_need and next_need:
            full = run[:next_need]
            rest = run[next_need:]
            take = (len(rest) // clump_assistants) * clump_assistants
            full.extend(rest[:take])
            leftover = rest[take:]
            short_by = 0
            clumps_remaining = 1 + len(rest) // clump_assistants
        else:
            full = []
            leftover = run
            short_by = next_need - len(run) if state == "short" else 0
            clumps_remaining = 0
        next_record_id = run[next_need - 1].id if state == "ready" else None
        return Box(
            messages=len(rows),
            users=users,
            assistants=assistants,
            own_messages=own_messages,
            inherited_messages=inherited_messages,
            prompt_chars=len(self.prompt_text),
            user_chars=user_chars,
            assistant_chars=assistant_chars,
            model_id=model_id,
            measured=measured,
            raw_before_measured=raw_before,
            gathered_messages=gathered_messages,
            gathered_chars=gathered,
            before_user_messages=before_users,
            before_user_chars=before_user_chars,
            before_raw_messages=before_raw,
            before_raw_chars=before_raw_chars,
            record_messages=record_messages,
            sent_record_chars=sent_record,
            skipped_nulls=skipped_nulls,
            skipped_chars=skipped_chars,
            tail_messages=len(tail),
            tail_chars=tail_chars,
            tail_assistants=sum(1 for row in tail if row.role == "assistant"),
            eligible=len(eligible),
            folded=folded,
            records=len(clumps),
            replaced_chars=sum(clump.original_chars for clump in clumps),
            record_chars=sum(clump.record_chars for clump in clumps),
            clumps=clumps,
            state=state,
            unfinished=len(run),
            unfinished_chars=sum(len(row.content) for row in run),
            full_chars=sum(len(row.content) for row in full),
            leftover_replies=len(leftover),
            leftover_chars=sum(len(row.content) for row in leftover),
            clumps_remaining=clumps_remaining,
            short_by=short_by,
            next_need=next_need,
            next_kind=next_kind,
            next_record_id=next_record_id,
            stored_after=stored_after,
        )

    def fork(self, title, prompt_name, prompt_text, cut):
        """A child conversation. Messages stay where they were written."""
        return Conversation.create(title, prompt_name, prompt_text, self.id, cut)
