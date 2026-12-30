"""One conversation, including the parent messages its cuts still include."""

from __future__ import annotations

import json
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

    def walk(self, raw_tail, omit_from=None):
        """Yield Box(row, in_tail, l1, l2) for this conversation, newest first.

        Two callers. Send walks the whole conversation, with omit_from
        None. Regenerate and edit rebuild the request as it stood before
        an earlier user message: they pass that message's id as omit_from,
        and the walk drops that row and every newer row before it starts
        counting the tail. Both found that id in this conversation a
        moment earlier, so a walk that never meets it raises ValueError
        rather than quietly sending everything.

        l1 and l2 are the compactions anchored on this row that this
        conversation applies, or None. An anchor inside the raw tail is
        dropped, so the tail always goes as written. Consumers decide what
        a compaction replaces: the walk only names it.
        """
        applicable = self._applicable()
        seen = omit_from is None
        counted = 0
        for row in self.messages():
            if not seen:
                if row.id == omit_from:
                    seen = True
                continue
            in_tail = counted < raw_tail
            counted += 1
            anchored = None if in_tail else applicable.get(row.id)
            yield Box(
                row=row,
                in_tail=in_tail,
                l1=anchored and anchored.l1,
                l2=anchored and anchored.l2,
            )
        if not seen:
            raise ValueError(f"message {omit_from} is not in this conversation")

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
        remains. The last raw_tail stored messages go as written. Older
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
        for step in self.walk(raw_tail, omit_from):
            row = step.row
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

    def next_l2(self, raw_tail, l2_records):
        """The next unfinished L2 group outside the raw tail, or None.

        A group is l2_records first-level records after the newest stored
        anchor. A short remainder waits. A still-raw assistant inside the
        span returns None, and a later group is not considered. This method
        does not call a model and does not write the column.

        Returns the first group from _l2_plan.
        """
        rows = list(self._rows_oldest_first())
        cut = max(0, len(rows) - raw_tail)
        groups, _state = _l2_plan(rows, cut, l2_records)
        if not groups:
            return None
        return groups[0]

    def compaction_report(self, raw_tail, opening_assistants, clump_assistants, l2_records=10):
        """Counts for the compaction dashboard. Does not call a model or write.

        Token estimates are not made here. The page divides character totals
        by four. State is ready, short, blocked, hole, or done, matching
        next_clump: a full clump is ready, a short remainder waits, nulls
        with no record are blocked, and a stored compact inside the next
        clump is a hole. l2_state matches next_l2 the same way. Lines an L2
        span covers are not part of what the next completion would send.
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

        anchor_at = None
        for i in range(cut):
            row = rows[i]
            if row.role == "assistant" and row.l2:
                anchor_at = i

        before_users = before_user_chars = 0
        before_raw = before_raw_chars = 0
        record_messages = sent_record = skipped_nulls = skipped_chars = 0
        l2_anchors = l2_chars = covered_messages = covered_chars = l2_omitted = 0
        for i, row in enumerate(rows):
            if i >= cut:
                break
            covered = anchor_at is not None and i <= anchor_at
            if row.role == "assistant" and row.compact == "null":
                skipped_nulls += 1
                skipped_chars += len(row.content)
            elif covered and row.role == "assistant" and row.l2:
                l2_anchors += 1
                l2_chars += len(row.l2)
                if row.compact and row.compact != "null":
                    l2_omitted += len(row.compact)
            elif covered and row.role == "user":
                covered_messages += 1
                covered_chars += len(row.content)
                l2_omitted += len(row.content)
            elif covered and row.role == "assistant" and row.compact:
                covered_messages += 1
                covered_chars += len(row.compact)
                l2_omitted += len(row.compact)
            elif covered and row.role == "assistant":
                covered_messages += 1
                covered_chars += len(row.content)
                l2_omitted += len(row.content)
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
        gathered_messages = (
            1 + before_users + before_raw + record_messages + l2_anchors + len(tail)
        )
        gathered = (
            len(self.prompt_text) + before_user_chars + before_raw_chars
            + sent_record + l2_chars + tail_chars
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
        l2_groups, l2_state = _l2_plan(rows, cut, l2_records)
        spans = []
        previous = -1
        for i, row in enumerate(rows):
            if row.role != "assistant" or not row.l2:
                continue
            users_n = records_n = omitted = 0
            for item in rows[previous + 1:i + 1]:
                if item.role == "user":
                    users_n += 1
                    omitted += len(item.content)
                elif item.role == "assistant" and item.compact and item.compact != "null":
                    records_n += 1
                    omitted += len(item.compact)
            spans.append(Box(
                anchor_id=row.id,
                users=users_n,
                records=records_n,
                omitted_chars=omitted,
                l2_chars=len(row.l2),
                in_tail=i >= cut,
            ))
            previous = i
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
            l2_anchors=l2_anchors,
            l2_chars=l2_chars,
            l2_saved_chars=l2_omitted - l2_chars,
            l2_omitted_chars=l2_omitted,
            covered_messages=covered_messages,
            covered_chars=covered_chars,
            l2_state=l2_state,
            l2_groups_remaining=len(l2_groups),
            l2_available_chars=sum(group.gross_chars for group in l2_groups),
            l2_spans=spans,
        )

    def fork(self, title, prompt_name, prompt_text, cut):
        """A child conversation. Messages stay where they were written."""
        return Conversation.create(title, prompt_name, prompt_text, self.id, cut)
