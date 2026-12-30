"""The compaction page: its counts, estimates, sentences, and routes.

compaction_report reads one conversation and returns the numbers; the
sentence builders turn numbers into text; the routes render the page
and run one clump or one L2 span through the Compactor. The routes are
registered on chatter.APP when this module is imported.
"""

from __future__ import annotations

import ezt
import quart
from box import Box

from chatter import APP
from chatter.conversation import Conversation, _l2_plan
from chatter.pages import find_model, page_data, render_template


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


def compaction_report(conv, raw_tail, opening_assistants, clump_assistants, l2_records=10):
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
    rows = list(conv._rows_oldest_first())
    cut = max(0, len(rows) - raw_tail)
    users = assistants = 0
    user_chars = assistant_chars = 0
    own_messages = inherited_messages = 0
    measured = None
    measured_at = None
    model_id = None
    for i, row in enumerate(rows):
        if row.conversation_id == conv.id:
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
        raw_before = len(conv.prompt_text) + sum(len(row.content) for row in rows[:measured_at])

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
        len(conv.prompt_text) + before_user_chars + before_raw_chars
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
        prompt_chars=len(conv.prompt_text),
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


# Token estimates on the dashboard. Not a config key. The measured
# prompt count is the figure the model actually reported.
CHARS_PER_TOKEN = 4


def commas(number):
    return f"{number:,}"


def tokens(chars):
    return round(chars / CHARS_PER_TOKEN)


def saved_phrase(delta):
    """Approximate token change. Negative means the stored object is larger."""
    if delta < 0:
        return f"About {commas(-delta)} more tokens"
    return f"About {commas(delta)} fewer tokens"


def status_line(report, limit):
    """One sentence for the top of the dashboard."""
    measured = report.measured
    if limit is None:
        window = "This model has no working window."
    elif measured is None:
        window = "The last reply has no stored prompt count."
    elif int(measured) > int(limit):
        window = f"The last reply is {commas(int(measured) - int(limit))} tokens over the working window."
    elif int(measured) == int(limit):
        window = "The last reply is at the working window."
    else:
        window = f"The last reply is {commas(int(limit) - int(measured))} tokens under the working window."
    if report.state == "ready":
        noun = "clump" if report.clumps_remaining == 1 else "clumps"
        rest = f"{commas(report.clumps_remaining)} full {noun} can run."
    elif report.state == "short":
        rest = f"The next clump is short by {commas(report.short_by)} assistant replies."
    elif report.state == "blocked":
        rest = "Folded replies have no record, so a pass would stop."
    elif report.state == "hole":
        rest = "An earlier reply is still empty while a later one is already stored."
    else:
        rest = "Nothing outside the raw tail is waiting."
    if report.l2_groups_remaining:
        noun = "span" if report.l2_groups_remaining == 1 else "spans"
        rest += f" {commas(report.l2_groups_remaining)} full L2 {noun} can run."
    elif report.l2_state == "hole":
        rest += " An L2 span is blocked by a raw reply."
    return f"{window} {rest}"


def projection_line(report):
    """What a measured ratio would do to the replies that can still be compacted."""
    if report.records == 0:
        return (
            "No stored record yet, so there is no measured ratio. "
            f"The unfinished assistant replies outside the tail are {commas(report.unfinished_chars)} characters, "
            f"about {commas(tokens(report.unfinished_chars))} tokens."
        )
    if report.replaced_chars == 0:
        return "Stored records replaced assistant replies that had no text."
    percent = 100 * report.record_chars / report.replaced_chars
    sentence = (
        f"Stored records are {percent:.1f}% of the assistant text they replaced "
        f"({commas(report.record_chars)} of {commas(report.replaced_chars)} characters)."
    )
    if report.full_chars == 0:
        return sentence + " No full clump of raw replies is left to estimate."
    projected = round(report.full_chars * report.record_chars / report.replaced_chars)
    after = report.gathered_chars - (report.full_chars - projected)
    verb = "fall" if after < report.gathered_chars else "rise"
    return (
        sentence
        + f" At that ratio, the {commas(report.full_chars)} characters in the remaining full clumps"
        + f" would become about {commas(projected)} characters."
        + f" What we will send would {verb} from about {commas(tokens(report.gathered_chars))} tokens"
        + f" to about {commas(tokens(after))}."
    )


def observed_line(report):
    """Characters of the raw log before the last measured reply, per reported token."""
    if not report.measured:
        return "No reply has a stored prompt count, so there is no measured characters-per-token."
    rate = report.raw_before_measured / int(report.measured)
    return (
        f"The prompt and the messages before the last measured reply are {commas(report.raw_before_measured)} characters. "
        f"That reply measured {commas(int(report.measured))} prompt tokens, {rate:.1f} characters per token. "
        f"Estimates on this page use {CHARS_PER_TOKEN}."
    )


def next_line(report):
    if report.state == "ready" and report.next_kind == "opening":
        sentence = (
            f"The next clump is the opening of {commas(report.next_need)} assistant replies. "
            f"The record would be stored on message {report.next_record_id}."
        )
    elif report.state == "ready":
        sentence = (
            f"The next clump is {commas(report.next_need)} assistant replies. "
            f"The record would be stored on message {report.next_record_id}."
        )
    elif report.state == "short":
        sentence = (
            f"The next clump needs {commas(report.next_need)} assistant replies. "
            f"{commas(report.unfinished)} are outside the tail."
        )
    elif report.state == "blocked":
        sentence = "Nulls are stored without a record. A pass will not skip ahead."
    elif report.state == "hole":
        sentence = "A stored compact sits inside the next clump. A pass will not skip ahead."
    else:
        sentence = "Every assistant reply outside the raw tail already has a compact."
    if report.stored_after and report.state == "ready":
        sentence += f" {commas(report.stored_after)} stored replies sit further down and are not in the remaining count."
    if report.leftover_replies and report.state == "ready":
        sentence += (
            f" {commas(report.leftover_replies)} assistant replies remain outside the tail"
            f" after the full clumps, {commas(report.leftover_chars)} characters, and wait."
        )
    return sentence


def floor_line(report):
    if report.full_chars == 0:
        return None
    floor = report.gathered_chars - report.full_chars
    return (
        f"If those remaining full-clump replies contributed nothing, what we will send would be "
        f"about {commas(tokens(floor))} tokens. The prompt, the user lines, the raw tail, and any stored records would remain."
    )


def l2_note(report):
    """A ratio sentence once an L2 exists. Until then the gross size is not guessed."""
    if report.l2_anchors == 0 and report.l2_available_chars:
        return (
            "No stored L2 yet, so the available figure is the size of that prefix. "
            "The object that would replace it is not guessed."
        )
    if report.l2_anchors == 0 or report.l2_omitted_chars == 0:
        return None
    percent = 100 * report.l2_chars / report.l2_omitted_chars
    sentence = (
        f"Stored L2 objects are {percent:.1f}% of the user lines and records they replaced "
        f"({commas(report.l2_chars)} of {commas(report.l2_omitted_chars)} characters)."
    )
    if report.l2_available_chars == 0:
        return sentence + " No full L2 group is left to estimate."
    projected = round(report.l2_available_chars * report.l2_chars / report.l2_omitted_chars)
    return (
        sentence
        + f" At that ratio, the {commas(report.l2_available_chars)} characters still available"
        + f" would become about {commas(projected)} characters."
    )


def render_page(conv):
    cfg = APP.cfg
    compactor = APP.compactor
    report = compaction_report(
        conv,
        compactor.raw_tail,
        compactor.opening_assistants,
        compactor.clump_assistants,
        compactor.l2_records,
    )
    model_id = report.model_id or str(cfg.models[0].id).strip()
    model = find_model(cfg, model_id)
    label = model.label if model is not None else model_id
    limit = model.get("working_tokens") if model is not None else None
    clumps = []
    for clump in report.clumps:
        if clump.original_chars:
            percent = f"{100 * clump.record_chars / clump.original_chars:.1f}%"
        else:
            percent = "n/a"
        clumps.append(Box(
            record_id=clump.record_id,
            folded=clump.folded,
            original=commas(clump.original_chars),
            record=commas(clump.record_chars),
            percent=percent,
        ))
    spans = []
    for span in report.l2_spans:
        spans.append(Box(
            anchor_id=span.anchor_id,
            records=commas(span.records),
            users=commas(span.users),
            omitted=commas(span.omitted_chars),
            l2=commas(span.l2_chars),
            sent="no" if span.in_tail else "yes",
        ))
    measured = commas(int(report.measured)) if report.measured else "none"
    window = commas(int(limit)) if limit else "not set"
    if limit and report.measured:
        gap = int(report.measured) - int(limit)
        if gap > 0:
            headroom = f"{commas(gap)} over"
        elif gap < 0:
            headroom = f"{commas(-gap)} under"
        else:
            headroom = "at the window"
    elif not limit:
        headroom = "no window"
    else:
        headroom = "no count"
    user_avg = report.user_chars // report.users if report.users else 0
    assistant_avg = report.assistant_chars // report.assistants if report.assistants else 0
    stats = Box(
        status=status_line(report, limit),
        model_label=label,
        model_id=model_id,
        compressor=compactor.model,
        raw_messages=commas(compactor.raw_tail),
        opening=commas(compactor.opening_assistants),
        clump=commas(compactor.clump_assistants),
        l2_records=commas(compactor.l2_records),
        measured=measured,
        window=window,
        headroom=headroom,
        gathered_messages=commas(report.gathered_messages),
        gathered_tokens=commas(tokens(report.gathered_chars)),
        gathered_chars=commas(report.gathered_chars),
        messages=commas(report.messages),
        users=commas(report.users),
        assistants=commas(report.assistants),
        own_messages=commas(report.own_messages),
        inherited_messages=commas(report.inherited_messages),
        prompt_chars=commas(report.prompt_chars),
        user_chars=commas(report.user_chars),
        assistant_chars=commas(report.assistant_chars),
        user_avg=commas(user_avg),
        assistant_avg=commas(assistant_avg),
        before_user_messages=commas(report.before_user_messages),
        before_user_chars=commas(report.before_user_chars),
        before_user_tokens=commas(tokens(report.before_user_chars)),
        before_raw_messages=commas(report.before_raw_messages),
        before_raw_chars=commas(report.before_raw_chars),
        before_raw_tokens=commas(tokens(report.before_raw_chars)),
        record_messages=commas(report.record_messages),
        sent_record_chars=commas(report.sent_record_chars),
        sent_record_tokens=commas(tokens(report.sent_record_chars)),
        l2_anchors=commas(report.l2_anchors),
        l2_chars=commas(report.l2_chars),
        l2_tokens=commas(tokens(report.l2_chars)),
        covered_messages=commas(report.covered_messages),
        covered_chars=commas(report.covered_chars),
        l1_saved=saved_phrase(tokens(report.replaced_chars - report.record_chars)),
        l1_available=f"{commas(tokens(report.full_chars))} tokens",
        l2_saved=saved_phrase(tokens(report.l2_saved_chars)),
        l2_available=f"{commas(tokens(report.l2_available_chars))} tokens",
        prompt_tokens_est=commas(tokens(report.prompt_chars)),
        skipped_nulls=commas(report.skipped_nulls),
        skipped_chars=commas(report.skipped_chars),
        tail_messages=commas(report.tail_messages),
        tail_chars=commas(report.tail_chars),
        tail_tokens=commas(tokens(report.tail_chars)),
        tail_assistants=commas(report.tail_assistants),
        tail_users=commas(report.tail_messages - report.tail_assistants),
        eligible=commas(report.eligible),
        folded=commas(report.folded),
        records=commas(report.records),
        unfinished=commas(report.unfinished),
        unfinished_chars=commas(report.unfinished_chars),
        clumps_remaining=commas(report.clumps_remaining),
        next_line=next_line(report),
        projection=projection_line(report),
        observed=observed_line(report),
        floor=floor_line(report),
        has_records=ezt.boolean(report.clumps),
        clumps=clumps,
        has_l2=ezt.boolean(report.l2_spans),
        spans=spans,
        l2_note=l2_note(report),
        can_run=ezt.boolean(report.state == "ready"),
        can_l2=ezt.boolean(report.l2_groups_remaining),
        idle=ezt.boolean(report.state != "ready" and not report.l2_groups_remaining),
    )
    page = page_data(title=f"Compaction · {conv.title}", conv=conv, stats=stats)
    return render_template("compact.ezt", page)


async def _compact_one(conv):
    """Compact one clump and answer the page. The work is the Compactor's."""
    compactor = APP.compactor
    result = await compactor.run_clump(conv)
    if "reason" in result:
        return quart.jsonify(**result)
    fresh = Conversation.load(conv.id)
    remaining = compaction_report(
        fresh, compactor.raw_tail, compactor.opening_assistants, compactor.clump_assistants,
    ).clumps_remaining
    return quart.jsonify(
        record_id=result.record_id,
        folded=result.folded,
        duration=result.duration,
        remaining=remaining,
        saved=saved_phrase(result.saved_tokens),
    )


async def _l2_one(conv):
    """Compact one L2 span and answer the page. The work is the Compactor's."""
    compactor = APP.compactor
    result = await compactor.run_l2(conv)
    if "reason" in result:
        return quart.jsonify(**result)
    fresh = Conversation.load(conv.id)
    remaining = compaction_report(
        fresh, compactor.raw_tail, compactor.opening_assistants,
        compactor.clump_assistants, compactor.l2_records,
    ).l2_groups_remaining
    return quart.jsonify(
        anchor_id=result.anchor_id,
        duration=result.duration,
        remaining=remaining,
        saved=saved_phrase(result.saved_tokens),
    )


@APP.get("/c/<int:conversation_id>/compact")
async def compact_dashboard(conversation_id: int):
    conv = Conversation.load(conversation_id)
    if conv is None:
        return "No such conversation", 404
    return render_page(conv)


@APP.post("/do-compact")
async def do_compact():
    form = await quart.request.form
    conversation_id = int(form.get("conversation_id") or 0)
    conv = Conversation.load(conversation_id)
    if conv is None:
        return "No such conversation", 404
    running = APP.compacting
    if conversation_id in running:
        return quart.jsonify(reason="already running"), 409
    running.add(conversation_id)
    try:
        return await _compact_one(conv)
    finally:
        running.discard(conversation_id)


@APP.post("/do-l2-compact")
async def do_l2_compact():
    form = await quart.request.form
    conversation_id = int(form.get("conversation_id") or 0)
    conv = Conversation.load(conversation_id)
    if conv is None:
        return "No such conversation", 404
    running = APP.compacting
    if conversation_id in running:
        return quart.jsonify(reason="already running"), 409
    running.add(conversation_id)
    try:
        return await _l2_one(conv)
    finally:
        running.discard(conversation_id)
