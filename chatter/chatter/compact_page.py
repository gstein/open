"""The compaction page: its counts, estimates, sentences, and routes.

compaction_report reads one conversation and returns the numbers; the
sentence builders turn numbers into text; the routes render the page
and run one L1 or L2 range through the Compactor. The routes are
registered on chatter.APP when this module is imported.
"""

from __future__ import annotations

import ezt
import quart
from box import Box

from chatter import APP
from chatter import budget as budget_mod
from chatter import health as health_mod
from chatter import review as review_mod
from chatter.conversation import Conversation
from chatter.pages import find_model
from chatter.pages import page_data
from chatter.pages import render_template


def _range_start(rows, i, first_id):
    """The index of the oldest row an anchor at index i covers."""
    j = i
    while j > 0 and rows[j - 1].id >= first_id:
        j -= 1
    return j


def compaction_report(conv, raw_tail, l1_opening_replies, l1_range_replies, l2_range_digests=10):
    """Counts for the compaction dashboard. Does not call a model or write.

    One pass over walk(), oldest first, sorts the rows into what the next
    request would send: the tail as written; outside it, L2 digests, L1
    digests, user lines and raw replies, with the rows each digest
    folds not sent. An anchor inside the tail is not applied,
    as in gather, but the rows under it are done, as in
    next_l1_range. Token estimates are not made here; the page divides
    character totals by four.

    Three sizes of that request make the cascade: raw is every message as
    written; l1_applied puts each applied L1 digest in place of the replies
    it folded and nothing else; gathered applies the L2 digests too, and is
    what goes out. The L1 saving is raw less l1_applied and the L2 saving
    is l1_applied less gathered, so the two add up to the whole.

    sent_before_measured is the size of the request that produced the
    last reply holding a prompt count, rebuilt by gather
    with the compactions stored now. Against that count it gives the
    observed characters per token.

    state is ready, short or done, agreeing with next_l1_range: a
    complete L1 range is ready, an incomplete remainder is short, and
    done means nothing outside the tail is left. l2_state is the same
    from next_l2_range.
    """
    if l1_opening_replies < 1 or l1_range_replies < 1:
        raise ValueError("range sizes must be at least 1")
    if l2_range_digests < 1:
        raise ValueError("l2 size must be at least 1")
    steps = list(conv.walk())
    steps.reverse()
    rows = [step.row for step in steps]
    cut = max(0, len(rows) - raw_tail)

    user_lines = replies = 0
    user_line_chars = reply_chars = 0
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
            user_lines += 1
            user_line_chars += len(row.content)
        elif row.role == "assistant":
            replies += 1
            reply_chars += len(row.content)
            measured = row.prompt_tokens
            measured_at = i
            if row.model:
                model_id = row.model
    sent_before = None
    if measured_at is not None:
        # The turn is rebuilt from the user line that produced the reply,
        # as regenerate does. A reply with no user line before it stands
        # alone, and the request is everything older than the reply.
        user = None
        if measured_at and rows[measured_at - 1].role == "user":
            user = rows[measured_at - 1]
        request = conv.gather(
            user.content if user else "",
            omit_from=(user or rows[measured_at]).id,
            raw_tail=raw_tail,
        )
        sent_before = sum(len(message["content"]) for message in request)

    # Which applied compaction covers each row outside the tail. An anchor
    # in the tail is not applied, so its rows go as written.
    l1_of = {}
    l2_of = {}
    for i in range(cut):
        for anchor, of in ((steps[i].l1, l1_of), (steps[i].l2, l2_of)):
            if anchor is not None:
                for j in range(_range_start(rows, i, anchor.first_id), i + 1):
                    of[rows[j].id] = anchor

    before_user_lines = before_user_chars = 0
    before_raw = before_raw_chars = 0
    l1_sent = l1_sent_chars = 0
    l2_sent = l2_sent_chars = l2_folded = l2_folded_chars = 0
    replies_outside = l1_folded = 0
    for i in range(cut):
        row = rows[i]
        step = steps[i]
        l1 = l1_of.get(row.id)
        l2 = l2_of.get(row.id)
        if row.role == "assistant":
            replies_outside += 1
            if l1 is not None:
                l1_folded += 1
        if step.l2 is not None:
            l2_sent += 1
            l2_sent_chars += len(step.l2.text)
        if l2 is not None:
            # Under an L2 digest: what it folded is the user lines and the
            # L1 digests, or a reply as written where no digest exists.
            if row.role == "user":
                l2_folded += 1
                l2_folded_chars += len(row.content)
            elif step.l1 is not None:
                l2_folded += 1
                l2_folded_chars += len(step.l1.text)
            elif l1 is None:
                l2_folded += 1
                l2_folded_chars += len(row.content)
        elif row.role == "user":
            before_user_lines += 1
            before_user_chars += len(row.content)
        elif step.l1 is not None:
            l1_sent += 1
            l1_sent_chars += len(step.l1.text)
        elif l1 is None:
            before_raw += 1
            before_raw_chars += len(row.content)
    tail = rows[cut:]
    tail_chars = sum(len(row.content) for row in tail)
    gathered_messages = (
        1 + before_user_lines + before_raw + l1_sent + l2_sent + len(tail)
    )
    gathered = (
        len(conv.prompt_text) + before_user_chars + before_raw_chars
        + l1_sent_chars + l2_sent_chars + tail_chars
    )

    l1_digests = []
    for i in range(cut):
        digest = steps[i].l1
        if digest is None:
            continue
        folded = [
            row for row in rows[_range_start(rows, i, digest.first_id):i + 1]
            if row.role == "assistant"
        ]
        l1_digests.append(Box(
            anchor_id=digest.anchor_id,
            folded=len(folded),
            folded_chars=sum(len(row.content) for row in folded),
            text_chars=len(digest.text),
        ))

    l2_digests = []
    for i, step in enumerate(steps):
        if step.l2 is None:
            continue
        first = _range_start(rows, i, step.l2.first_id)
        users_n = l1_n = folded = raw = 0
        for j in range(first, i + 1):
            raw += len(rows[j].content)
            if rows[j].role == "user":
                users_n += 1
                folded += len(rows[j].content)
            elif steps[j].l1 is not None:
                l1_n += 1
                folded += len(steps[j].l1.text)
        l2_digests.append(Box(
            anchor_id=step.l2.anchor_id,
            user_lines=users_n,
            l1_count=l1_n,
            raw_chars=raw,
            folded_chars=folded,
            text_chars=len(step.l2.text),
            in_tail=i >= cut,
        ))

    # The replies next_l1_range would collect: outside the tail, newer than
    # the newest applied anchor, and not under an anchor in the tail.
    newest_done = -1
    for i in range(cut):
        if steps[i].l1 is not None or steps[i].l2 is not None:
            newest_done = i
    cover_to = None
    for i in range(cut, len(steps)):
        for anchor in (steps[i].l1, steps[i].l2):
            if anchor is not None and (cover_to is None or anchor.first_id < cover_to):
                cover_to = anchor.first_id
    raw_replies = []
    for i in range(newest_done + 1, cut):
        if cover_to is not None and rows[i].id >= cover_to:
            raw_replies = []
            break
        if rows[i].role == "assistant":
            raw_replies.append(rows[i])
    continuation = newest_done >= 0 and steps[newest_done].l1 is not None
    next_need = l1_range_replies if continuation else l1_opening_replies
    l1_next = conv.next_l1_range(raw_tail, l1_opening_replies, l1_range_replies)
    if l1_next is not None:
        state = "ready"
        l1_remaining = l1_next.remaining
        short_by = 0
        take = next_need + (l1_next.remaining - 1) * l1_range_replies
        ready = raw_replies[:take]
        short = raw_replies[take:]
    elif raw_replies:
        state = "short"
        l1_remaining = 0
        short_by = next_need - len(raw_replies)
        ready = []
        short = raw_replies
    else:
        state = "done"
        l1_remaining = 0
        short_by = 0
        ready = []
        short = []

    # The user lines and L1 digests next_l2_range would collect, oldest first.
    newest_l2 = -1
    for i in range(cut):
        if steps[i].l2 is not None:
            newest_l2 = i
    l2_cover = None
    for i in range(cut, len(steps)):
        if steps[i].l2 is not None and (l2_cover is None or steps[i].l2.first_id < l2_cover):
            l2_cover = steps[i].l2.first_id
    candidates = []
    for i in range(newest_l2 + 1, cut):
        if l2_cover is not None and rows[i].id >= l2_cover:
            candidates = []
            break
        if steps[i].l1 is not None:
            candidates.append(Box(digest=True, chars=len(steps[i].l1.text)))
        elif rows[i].role == "user":
            candidates.append(Box(digest=False, chars=len(rows[i].content)))
    l2_next = conv.next_l2_range(raw_tail, l2_range_digests)
    l2_remaining = l2_next.remaining if l2_next else 0
    if l2_next is not None:
        l2_state = "ready"
    elif any(item.digest for item in candidates):
        l2_state = "short"
    else:
        l2_state = "done"
    l2_available_l1 = l2_available_user = 0
    wanted = l2_remaining * l2_range_digests
    for item in candidates:
        if not wanted:
            break
        if item.digest:
            l2_available_l1 += item.chars
            wanted -= 1
        else:
            l2_available_user += item.chars

    return Box(
        messages=len(rows),
        user_lines=user_lines,
        replies=replies,
        own_messages=own_messages,
        inherited_messages=inherited_messages,
        prompt_chars=len(conv.prompt_text),
        user_line_chars=user_line_chars,
        reply_chars=reply_chars,
        model_id=model_id,
        measured=measured,
        sent_before_measured=sent_before,
        raw_messages=1 + len(rows),
        raw_chars=len(conv.prompt_text) + user_line_chars + reply_chars,
        l1_applied_messages=gathered_messages - l2_sent + l2_folded,
        l1_applied_chars=gathered - l2_sent_chars + l2_folded_chars,
        gathered_messages=gathered_messages,
        gathered_chars=gathered,
        before_user_lines=before_user_lines,
        before_user_chars=before_user_chars,
        before_raw_messages=before_raw,
        before_raw_chars=before_raw_chars,
        l1_sent=l1_sent,
        l1_sent_chars=l1_sent_chars,
        tail_messages=len(tail),
        tail_chars=tail_chars,
        tail_replies=sum(1 for row in tail if row.role == "assistant"),
        replies_outside=replies_outside,
        l1_folded=l1_folded,
        l1_count=len(l1_digests),
        l1_folded_chars=sum(digest.folded_chars for digest in l1_digests),
        l1_chars=sum(digest.text_chars for digest in l1_digests),
        l1_digests=l1_digests,
        state=state,
        raw_replies=len(raw_replies),
        raw_reply_chars=sum(len(row.content) for row in raw_replies),
        ready_chars=sum(len(row.content) for row in ready),
        short_replies=len(short),
        short_chars=sum(len(row.content) for row in short),
        l1_remaining=l1_remaining,
        short_by=short_by,
        next_need=next_need,
        next_kind="continuation" if continuation else "opening",
        next_anchor_id=l1_next and l1_next.anchor_id,
        l2_sent=l2_sent,
        l2_sent_chars=l2_sent_chars,
        l2_folded=l2_folded,
        l2_folded_chars=l2_folded_chars,
        l2_state=l2_state,
        l2_remaining=l2_remaining,
        l2_next_anchor_id=l2_next and l2_next.anchor_id,
        l2_available_chars=l2_available_l1 + l2_available_user,
        l2_available_l1_chars=l2_available_l1,
        l2_available_user_chars=l2_available_user,
        l2_digests=l2_digests,
    )


# Token estimates on the dashboard. Not a config key. The measured
# prompt count is the figure the model actually reported.
CHARS_PER_TOKEN = 4


def commas(number):
    return f"{number:,}"


def tokens(chars):
    return round(chars / CHARS_PER_TOKEN)


def saved_phrase(delta):
    """Approximate token change. Negative means the stored digest is larger."""
    if delta < 0:
        return f"About {commas(-delta)} more tokens"
    return f"About {commas(delta)} fewer tokens"


def clock(seconds):
    """Seconds as m:ss, for durations shown on the page."""
    whole = round(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def recent_durations(digests, layer, count=2):
    """The last count durations at this layer as a phrase, or an empty string.

    Shown beside the elapsed time of a running call, so the reader
    knows what to expect.
    """
    times = [
        clock(digest.duration_ms / 1000)
        for digest in digests
        if digest.layer == layer and digest.duration_ms is not None
    ][-count:]
    if not times:
        return ""
    if len(times) == 1:
        return f"The last one took {times[0]}."
    return f"The last {len(times)} took {' and '.join(times)}."


def status_line(report):
    """What is ready, beside the run buttons."""
    if report.state == "ready":
        phrase = "L1 range is" if report.l1_remaining == 1 else "L1 ranges are"
        rest = f"{commas(report.l1_remaining)} {phrase} ready."
    elif report.state == "short":
        rest = f"The next L1 range is short by {commas(report.short_by)} replies."
    else:
        rest = "Nothing outside the raw tail is left to compact."
    if report.l2_remaining:
        phrase = "L2 range is" if report.l2_remaining == 1 else "L2 ranges are"
        rest += f" {commas(report.l2_remaining)} {phrase} ready."
    return rest


def projection_line(report):
    """What a measured ratio would do to the replies that can still be compacted."""
    if report.l1_count == 0:
        return (
            "No stored L1 digest yet, so there is no measured ratio. "
            f"The raw replies outside the tail are {commas(report.raw_reply_chars)} characters, "
            f"about {commas(tokens(report.raw_reply_chars))} tokens."
        )
    if report.l1_folded_chars == 0:
        return "Stored L1 digests folded replies that had no text."
    percent = 100 * report.l1_chars / report.l1_folded_chars
    sentence = (
        f"Stored L1 digests are {percent:.1f}% of the replies they folded "
        f"({commas(report.l1_chars)} of {commas(report.l1_folded_chars)} characters)."
    )
    if report.ready_chars == 0:
        return sentence + " No L1 range is ready, so there is nothing to estimate."
    projected = round(report.ready_chars * report.l1_chars / report.l1_folded_chars)
    after = report.gathered_chars - (report.ready_chars - projected)
    verb = "fall" if after < report.gathered_chars else "rise"
    return (
        sentence
        + f" At that ratio, the {commas(report.ready_chars)} characters in the ready L1 ranges"
        + f" would become about {commas(projected)} characters."
        + f" What we will send would {verb} from about {commas(tokens(report.gathered_chars))} tokens"
        + f" to about {commas(tokens(after))}."
    )


def observed_line(report):
    """Characters sent per reported token, for the last reply that has a count.

    The request is rebuilt with the digests stored now, so a range
    compacted since that reply makes the rebuilt request smaller than
    the one the count was taken on, and the rate reads a little low.
    """
    if not report.measured:
        return "No reply has a stored prompt count, so there is no measured characters-per-token."
    rate = report.sent_before_measured / int(report.measured)
    return (
        f"The request behind the last measured reply, rebuilt with today's compactions, "
        f"is {commas(report.sent_before_measured)} characters. "
        f"That reply measured {commas(int(report.measured))} prompt tokens, {rate:.1f} characters per token. "
        f"Estimates on this page use {CHARS_PER_TOKEN}."
    )


def next_line(report):
    if report.state == "ready" and report.next_kind == "opening":
        sentence = (
            f"The next L1 range is the opening of {commas(report.next_need)} replies. "
            f"The digest would be anchored on message {report.next_anchor_id}."
        )
    elif report.state == "ready":
        sentence = (
            f"The next L1 range is {commas(report.next_need)} replies. "
            f"The digest would be anchored on message {report.next_anchor_id}."
        )
    elif report.state == "short":
        sentence = (
            f"The next L1 range needs {commas(report.next_need)} replies. "
            f"{commas(report.raw_replies)} are outside the tail."
        )
    else:
        sentence = "Every reply outside the raw tail is in a digest."
    if report.short_replies and report.state == "ready":
        sentence += (
            f" {commas(report.short_replies)} replies remain outside the tail"
            f" after the ready L1 ranges, {commas(report.short_chars)} characters, short of a range."
        )
    return sentence


def floor_line(report):
    if report.ready_chars == 0:
        return None
    floor = report.gathered_chars - report.ready_chars
    return (
        f"If the replies in the ready L1 ranges contributed nothing, what we will send would be "
        f"about {commas(tokens(floor))} tokens. The prompt, the user lines, the raw tail, and any stored digests would remain."
    )


def l2_note(report):
    """A ratio sentence once an L2 digest exists. Until then the gross size is not guessed."""
    if report.l2_sent == 0 and report.l2_available_chars:
        return (
            "No stored L2 digest yet, so the available figure is the size of that range. "
            "The digest that would replace it is not guessed."
        )
    if report.l2_sent == 0 or report.l2_folded_chars == 0:
        return None
    percent = 100 * report.l2_sent_chars / report.l2_folded_chars
    sentence = (
        f"Stored L2 digests are {percent:.1f}% of the user lines and L1 digests they folded "
        f"({commas(report.l2_sent_chars)} of {commas(report.l2_folded_chars)} characters)."
    )
    if report.l2_available_chars == 0:
        return sentence + " No L2 range is ready, so there is nothing to estimate."
    projected = round(report.l2_available_chars * report.l2_sent_chars / report.l2_folded_chars)
    return (
        sentence
        + f" At that ratio, the {commas(report.l2_available_chars)} characters still available"
        + f" would become about {commas(projected)} characters."
    )


def headline(plan, threshold):
    """The badge beside the next send: its distance from the threshold."""
    if not threshold:
        return Box(text="no threshold set", css="text-bg-secondary")
    gap = plan.next_send - int(threshold)
    at = f"the threshold of {commas(int(threshold))}"
    if gap > 0:
        return Box(text=f"{commas(gap)} over {at}", css="text-bg-warning")
    if gap < 0:
        return Box(text=f"{commas(-gap)} under {at}", css="text-bg-success")
    return Box(text=f"at {at}", css="text-bg-success")


def forecast_line(report, plan):
    """How the forecast bars were made, or why one is missing."""
    parts = []
    if plan.recent:
        which = (
            f"the last {plan.recent.count} L1 digests" if plan.recent.count == budget_mod.RECENT
            else f"all {plan.recent.count} L1 digests"
        )
        parts.append(f"The recent ratio is {100 * plan.recent.ratio:.1f}%: over {which}, digest characters against the reply characters they folded.")
    elif report.l1_remaining:
        parts.append("No L1 digest yet, so the ready L1 ranges are not forecast.")
    if plan.l2_ratio is not None and report.l2_remaining:
        parts.append(f"L2 digests are {100 * plan.l2_ratio:.1f}% of what they folded.")
    elif report.l2_remaining:
        parts.append("No L2 digest yet, so the ready L2 ranges are not forecast.")
    parts.append(f"Estimates use {CHARS_PER_TOKEN} characters per token.")
    return " ".join(parts)


def _display_fields(digest_fields):
    """review.fields() with its booleans made ezt booleans."""
    return [
        Box(
            name=field.name,
            line=field.line,
            entries=[Box(text=entry.text, carried=ezt.boolean(entry.carried)) for entry in field.entries],
        )
        for field in digest_fields
    ]


def review(conv, digest_id=None, digests=None):
    """The review panel for one digest, or None when the conversation has none.

    digest_id picks a digest; unknown or None means the newest. digests
    is conv.digests(), passed in when the caller already has it. The range
    pane lists the messages of the digest's range oldest first: for an L1
    digest the user lines and replies as written; for an L2 digest the
    user lines and, at each anchor, the L1 digest in place of its reply.
    The folded size follows compaction_report: reply characters for an L1
    digest, user line and L1 digest characters for an L2 digest.
    """
    if digests is None:
        digests = conv.digests()
    if not digests:
        return None
    index = len(digests) - 1
    for i, digest in enumerate(digests):
        if digest.id == digest_id:
            index = i
            break
    digest = digests[index]
    by_id = {d.id: d for d in digests}
    prior = digest.prior_id and by_id.get(digest.prior_id)
    prior_text = prior and prior.text
    l1_at = {d.anchor_id: d for d in digests if d.layer == 1}

    rows = [
        row for row in conv.messages()
        if digest.first_id <= row.id <= digest.anchor_id
    ]
    rows.reverse()
    items = []
    user_lines = replies = folded_chars = 0
    for row in rows:
        if row.role == "user":
            user_lines += 1
            items.append(Box(kind="user", text=row.content, fields=[]))
            if digest.layer == 2:
                folded_chars += len(row.content)
            continue
        replies += 1
        l1 = l1_at.get(row.id) if digest.layer == 2 else None
        if l1 is not None:
            folded_chars += len(l1.text)
            items.append(Box(
                kind="l1",
                text=f"L1 digest on message {row.id}",
                fields=_display_fields(review_mod.fields(l1.text)),
            ))
        else:
            if digest.layer == 1:
                folded_chars += len(row.content)
            items.append(Box(kind="reply", text=row.content, fields=[]))

    digest_fields = review_mod.fields(digest.text, prior_text)
    carried = review_mod.carried_count(digest_fields)
    share = review_mod.repeated(digest.text, prior_text)
    facts = [
        Box(label=fact.label, value=fact.value, flagged=ezt.boolean(fact.flagged))
        for fact in review_mod.facts(folded_chars, len(digest.text), share, CHARS_PER_TOKEN)
    ]
    link = f"/c/{conv.id}/compact?digest="
    return Box(
        title=f"L{digest.layer} digest on message {digest.anchor_id}",
        position=f"{index + 1} of {len(digests)}",
        newest=ezt.boolean(index == len(digests) - 1),
        prev=f"{link}{digests[index - 1].id}" if index > 0 else None,
        next=f"{link}{digests[index + 1].id}" if index < len(digests) - 1 else None,
        facts=facts,
        prior=_display_fields(review_mod.fields(prior_text)) if prior else None,
        prior_title=f"L{prior.layer} digest on message {prior.anchor_id}" if prior else None,
        range=items,
        range_note=f"{commas(user_lines)} user lines, {commas(replies)} replies",
        fields=_display_fields(digest_fields),
        carried_note=f"{commas(carried)} carried over" if carried else None,
    )


def render_page(conv, digest_id=None):
    cfg = APP.cfg
    compactor = APP.compactor
    report = compaction_report(
        conv,
        compactor.raw_tail,
        compactor.l1_opening_replies,
        compactor.l1_range_replies,
        compactor.l2_range_digests,
    )
    model_id = report.model_id or str(cfg.models[0].id).strip()
    model = find_model(cfg, model_id)
    label = model.label if model is not None else model_id
    threshold = model.get("compact_threshold") if model is not None else None
    plan = budget_mod.budget(report, CHARS_PER_TOKEN)
    chart = budget_mod.layout(plan, threshold, CHARS_PER_TOKEN)
    digests = conv.digests()
    health = health_mod.layout(
        health_mod.columns(report, digests, compactor.l2_range_digests),
        f"/c/{conv.id}/compact?digest=",
    )
    link = f"/c/{conv.id}/compact?digest="
    ids = {(d.layer, d.anchor_id): d.id for d in digests}
    l1_digests = []
    for digest in report.l1_digests:
        if digest.folded_chars:
            percent = f"{100 * digest.text_chars / digest.folded_chars:.1f}%"
        else:
            percent = "n/a"
        l1_digests.append(Box(
            anchor_id=digest.anchor_id,
            href=f"{link}{ids[1, digest.anchor_id]}",
            folded=digest.folded,
            folded_chars=commas(digest.folded_chars),
            text=commas(digest.text_chars),
            percent=percent,
        ))
    l2_digests = []
    for digest in report.l2_digests:
        l2_digests.append(Box(
            anchor_id=digest.anchor_id,
            href=f"{link}{ids[2, digest.anchor_id]}",
            l1_count=commas(digest.l1_count),
            user_lines=commas(digest.user_lines),
            raw=commas(digest.raw_chars),
            folded_chars=commas(digest.folded_chars),
            text=commas(digest.text_chars),
            sent="no" if digest.in_tail else "yes",
        ))
    if report.measured:
        measured = f"Last reply measured {commas(int(report.measured))} prompt tokens."
    else:
        measured = "No reply has a stored prompt count."
    user_line_avg = report.user_line_chars // report.user_lines if report.user_lines else 0
    reply_avg = report.reply_chars // report.replies if report.replies else 0
    # Each step's saving is the difference between neighbouring lines, in
    # tokens, so the two steps add up to raw less what we will send.
    raw_tokens = tokens(report.raw_chars)
    l1_applied_tokens = tokens(report.l1_applied_chars)
    gathered_tokens = tokens(report.gathered_chars)
    cascade = [
        Box(
            stage="Raw: every message as written",
            messages=commas(report.raw_messages),
            chars=commas(report.raw_chars),
            tokens=commas(raw_tokens),
            saved="",
            available="",
        ),
        Box(
            stage="L1 digests applied: each in place of the replies it folded",
            messages=commas(report.l1_applied_messages),
            chars=commas(report.l1_applied_chars),
            tokens=commas(l1_applied_tokens),
            saved=saved_phrase(raw_tokens - l1_applied_tokens),
            available=f"{commas(tokens(report.ready_chars))} tokens of replies",
        ),
        Box(
            stage="L2 digests applied, what we send: each in place of the L1 digests and user lines it folded",
            messages=commas(report.gathered_messages),
            chars=commas(report.gathered_chars),
            tokens=commas(gathered_tokens),
            saved=saved_phrase(l1_applied_tokens - gathered_tokens),
            available=f"{commas(tokens(report.l2_available_chars))} tokens of user lines and L1 digests",
        ),
    ]
    stats = Box(
        status=status_line(report),
        next_send=commas(plan.next_send),
        headline=headline(plan, threshold),
        forecast=forecast_line(report, plan),
        chart=chart,
        pieces=list(budget_mod.PIECES),
        model_label=label,
        model_id=model_id,
        compaction_model=compactor.model,
        raw_tail=commas(compactor.raw_tail),
        l1_opening_replies=commas(compactor.l1_opening_replies),
        l1_range_replies=commas(compactor.l1_range_replies),
        l2_range_digests=commas(compactor.l2_range_digests),
        measured=measured,
        gathered_messages=commas(report.gathered_messages),
        gathered_tokens=commas(gathered_tokens),
        gathered_chars=commas(report.gathered_chars),
        cascade=cascade,
        messages=commas(report.messages),
        user_lines=commas(report.user_lines),
        replies=commas(report.replies),
        own_messages=commas(report.own_messages),
        inherited_messages=commas(report.inherited_messages),
        prompt_chars=commas(report.prompt_chars),
        user_line_chars=commas(report.user_line_chars),
        reply_chars=commas(report.reply_chars),
        user_line_avg=commas(user_line_avg),
        reply_avg=commas(reply_avg),
        before_user_lines=commas(report.before_user_lines),
        before_user_chars=commas(report.before_user_chars),
        before_user_tokens=commas(tokens(report.before_user_chars)),
        before_raw_messages=commas(report.before_raw_messages),
        before_raw_chars=commas(report.before_raw_chars),
        before_raw_tokens=commas(tokens(report.before_raw_chars)),
        l1_sent=commas(report.l1_sent),
        l1_sent_chars=commas(report.l1_sent_chars),
        l1_sent_tokens=commas(tokens(report.l1_sent_chars)),
        l2_sent=commas(report.l2_sent),
        l2_sent_chars=commas(report.l2_sent_chars),
        l2_sent_tokens=commas(tokens(report.l2_sent_chars)),
        l2_folded=commas(report.l2_folded),
        l2_folded_chars=commas(report.l2_folded_chars),
        prompt_tokens_est=commas(tokens(report.prompt_chars)),
        l1_folded=commas(report.l1_folded),
        l1_folded_chars=commas(report.l1_folded_chars),
        tail_messages=commas(report.tail_messages),
        tail_chars=commas(report.tail_chars),
        tail_tokens=commas(tokens(report.tail_chars)),
        tail_replies=commas(report.tail_replies),
        tail_user_lines=commas(report.tail_messages - report.tail_replies),
        replies_outside=commas(report.replies_outside),
        l1_count=commas(report.l1_count),
        raw_replies=commas(report.raw_replies),
        raw_reply_chars=commas(report.raw_reply_chars),
        l1_remaining=commas(report.l1_remaining),
        next_line=next_line(report),
        projection=projection_line(report),
        observed=observed_line(report),
        floor=floor_line(report),
        has_l1=ezt.boolean(report.l1_digests),
        l1_digests=l1_digests,
        has_l2=ezt.boolean(report.l2_digests),
        l2_digests=l2_digests,
        l2_note=l2_note(report),
        can_run=ezt.boolean(report.state == "ready"),
        can_l2=ezt.boolean(report.l2_remaining),
        idle=ezt.boolean(report.state != "ready" and not report.l2_remaining),
        l1_next_anchor=str(report.next_anchor_id or ""),
        l2_next_anchor=str(report.l2_next_anchor_id or ""),
        l1_recent=recent_durations(digests, 1),
        l2_recent=recent_durations(digests, 2),
        review=review(conv, digest_id, digests),
        health=health,
    )
    page = page_data(title=f"Compaction · {conv.title}", conv=conv, stats=stats)
    return render_template("compact.ezt", page)


def _remaining(conv):
    """Both counts after a write, so the page can set both buttons."""
    l1_next = APP.compactor.next_l1_range(conv)
    l2_next = APP.compactor.next_l2_range(conv)
    return Box(
        l1_remaining=l1_next.remaining if l1_next else 0,
        l2_remaining=l2_next.remaining if l2_next else 0,
    )


async def _compact_one(conv):
    """Compact one L1 range and answer the page. The work is the Compactor's."""
    result = await APP.compactor.compact_l1(conv)
    if "reason" in result:
        return quart.jsonify(**result)
    return quart.jsonify(
        anchor_id=result.anchor_id,
        folded=result.folded,
        duration=result.duration,
        saved=saved_phrase(result.saved_tokens),
        **_remaining(conv),
    )


async def _l2_one(conv):
    """Compact one L2 range and answer the page. The work is the Compactor's."""
    result = await APP.compactor.compact_l2(conv)
    if "reason" in result:
        return quart.jsonify(**result)
    return quart.jsonify(
        anchor_id=result.anchor_id,
        duration=result.duration,
        saved=saved_phrase(result.saved_tokens),
        **_remaining(conv),
    )


@APP.get("/c/<int:conversation_id>/compact")
async def compact_dashboard(conversation_id: int):
    conv = Conversation.load(conversation_id)
    if conv is None:
        return "No such conversation", 404
    wanted = quart.request.args.get("digest", "")
    return render_page(conv, int(wanted) if wanted.isdigit() else None)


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
