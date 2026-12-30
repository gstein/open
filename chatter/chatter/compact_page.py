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
from chatter.conversation import Conversation
from chatter.pages import find_model, page_data, render_template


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
    replaces counted as omitted. An anchor inside the tail is not applied,
    as in gather, but the rows under it are done, as in
    next_l1_range. Token estimates are not made here; the page divides
    character totals by four.

    Three sizes of that request make the cascade: raw is every message as
    written; after_l1 puts the applied L1 digests in place of their replies
    and nothing else; gathered puts the applied L2 digests over their ranges
    too, and is what goes out. The L1 saving is raw less after_l1 and the
    L2 saving is after_l1 less gathered, so the two add up to the whole.

    sent_before_measured is the size of the request that produced the
    last reply holding a prompt count, rebuilt by gather
    with the compactions stored now. Against that count it gives the
    observed characters per token.

    state is ready, short or done, agreeing with next_l1_range: a full L1
    range is ready, a short remainder waits. l2_state is the same from
    next_l2_range.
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
    l2_sent = l2_sent_chars = covered_messages = covered_chars = 0
    eligible = folded = 0
    for i in range(cut):
        row = rows[i]
        step = steps[i]
        l1 = l1_of.get(row.id)
        l2 = l2_of.get(row.id)
        if row.role == "assistant":
            eligible += 1
            if l1 is not None:
                folded += 1
        if step.l2 is not None:
            l2_sent += 1
            l2_sent_chars += len(step.l2.text)
        if l2 is not None:
            # Under an L2 digest: what it replaced is the user lines and
            # the L1 digests, or a reply as written where no digest exists.
            if row.role == "user":
                covered_messages += 1
                covered_chars += len(row.content)
            elif step.l1 is not None:
                covered_messages += 1
                covered_chars += len(step.l1.text)
            elif l1 is None:
                covered_messages += 1
                covered_chars += len(row.content)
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
        replaced = [
            row for row in rows[_range_start(rows, i, digest.first_id):i + 1]
            if row.role == "assistant"
        ]
        l1_digests.append(Box(
            anchor_id=digest.anchor_id,
            folded=len(replaced),
            original_chars=sum(len(row.content) for row in replaced),
            text_chars=len(digest.text),
        ))

    l2_digests = []
    for i, step in enumerate(steps):
        if step.l2 is None:
            continue
        first = _range_start(rows, i, step.l2.first_id)
        users_n = l1_n = omitted = raw = 0
        for j in range(first, i + 1):
            raw += len(rows[j].content)
            if rows[j].role == "user":
                users_n += 1
                omitted += len(rows[j].content)
            elif steps[j].l1 is not None:
                l1_n += 1
                omitted += len(steps[j].l1.text)
        l2_digests.append(Box(
            anchor_id=step.l2.anchor_id,
            user_lines=users_n,
            l1_count=l1_n,
            raw_chars=raw,
            omitted_chars=omitted,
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
    unfinished = []
    for i in range(newest_done + 1, cut):
        if cover_to is not None and rows[i].id >= cover_to:
            unfinished = []
            break
        if rows[i].role == "assistant":
            unfinished.append(rows[i])
    continuation = newest_done >= 0 and steps[newest_done].l1 is not None
    next_need = l1_range_replies if continuation else l1_opening_replies
    l1_next = conv.next_l1_range(raw_tail, l1_opening_replies, l1_range_replies)
    if l1_next is not None:
        state = "ready"
        l1_remaining = l1_next.remaining
        short_by = 0
        take = next_need + (l1_next.remaining - 1) * l1_range_replies
        full = unfinished[:take]
        leftover = unfinished[take:]
    elif unfinished:
        state = "short"
        l1_remaining = 0
        short_by = next_need - len(unfinished)
        full = []
        leftover = unfinished
    else:
        state = "done"
        l1_remaining = 0
        short_by = 0
        full = []
        leftover = []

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
    l2_available = 0
    wanted = l2_remaining * l2_range_digests
    for item in candidates:
        if not wanted:
            break
        l2_available += item.chars
        if item.digest:
            wanted -= 1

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
        after_l1_messages=gathered_messages - l2_sent + covered_messages,
        after_l1_chars=gathered - l2_sent_chars + covered_chars,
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
        eligible=eligible,
        folded=folded,
        l1_count=len(l1_digests),
        replaced_chars=sum(digest.original_chars for digest in l1_digests),
        l1_chars=sum(digest.text_chars for digest in l1_digests),
        l1_digests=l1_digests,
        state=state,
        unfinished=len(unfinished),
        unfinished_chars=sum(len(row.content) for row in unfinished),
        full_chars=sum(len(row.content) for row in full),
        leftover_replies=len(leftover),
        leftover_chars=sum(len(row.content) for row in leftover),
        l1_remaining=l1_remaining,
        short_by=short_by,
        next_need=next_need,
        next_kind="continuation" if continuation else "opening",
        next_anchor_id=l1_next and l1_next.anchor_id,
        l2_sent=l2_sent,
        l2_sent_chars=l2_sent_chars,
        l2_saved_chars=covered_chars - l2_sent_chars,
        covered_messages=covered_messages,
        covered_chars=covered_chars,
        l2_state=l2_state,
        l2_remaining=l2_remaining,
        l2_available_chars=l2_available,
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
        noun = "L1 range" if report.l1_remaining == 1 else "L1 ranges"
        rest = f"{commas(report.l1_remaining)} full {noun} can run."
    elif report.state == "short":
        rest = f"The next L1 range is short by {commas(report.short_by)} replies."
    else:
        rest = "Nothing outside the raw tail is waiting."
    if report.l2_remaining:
        noun = "L2 range" if report.l2_remaining == 1 else "L2 ranges"
        rest += f" {commas(report.l2_remaining)} full {noun} can run."
    return f"{window} {rest}"


def projection_line(report):
    """What a measured ratio would do to the replies that can still be compacted."""
    if report.l1_count == 0:
        return (
            "No stored L1 digest yet, so there is no measured ratio. "
            f"The unfinished replies outside the tail are {commas(report.unfinished_chars)} characters, "
            f"about {commas(tokens(report.unfinished_chars))} tokens."
        )
    if report.replaced_chars == 0:
        return "Stored L1 digests replaced assistant replies that had no text."
    percent = 100 * report.l1_chars / report.replaced_chars
    sentence = (
        f"Stored L1 digests are {percent:.1f}% of the replies they replaced "
        f"({commas(report.l1_chars)} of {commas(report.replaced_chars)} characters)."
    )
    if report.full_chars == 0:
        return sentence + " No full L1 range of raw replies is left to estimate."
    projected = round(report.full_chars * report.l1_chars / report.replaced_chars)
    after = report.gathered_chars - (report.full_chars - projected)
    verb = "fall" if after < report.gathered_chars else "rise"
    return (
        sentence
        + f" At that ratio, the {commas(report.full_chars)} characters in the remaining full L1 ranges"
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
            f"{commas(report.unfinished)} are outside the tail."
        )
    else:
        sentence = "Every reply outside the raw tail is in a digest."
    if report.leftover_replies and report.state == "ready":
        sentence += (
            f" {commas(report.leftover_replies)} replies remain outside the tail"
            f" after the full L1 ranges, {commas(report.leftover_chars)} characters, and wait."
        )
    return sentence


def floor_line(report):
    if report.full_chars == 0:
        return None
    floor = report.gathered_chars - report.full_chars
    return (
        f"If the replies in those remaining full L1 ranges contributed nothing, what we will send would be "
        f"about {commas(tokens(floor))} tokens. The prompt, the user lines, the raw tail, and any stored digests would remain."
    )


def l2_note(report):
    """A ratio sentence once an L2 digest exists. Until then the gross size is not guessed."""
    if report.l2_sent == 0 and report.l2_available_chars:
        return (
            "No stored L2 digest yet, so the available figure is the size of that range. "
            "The digest that would replace it is not guessed."
        )
    if report.l2_sent == 0 or report.covered_chars == 0:
        return None
    percent = 100 * report.l2_sent_chars / report.covered_chars
    sentence = (
        f"Stored L2 digests are {percent:.1f}% of the user lines and L1 digests they replaced "
        f"({commas(report.l2_sent_chars)} of {commas(report.covered_chars)} characters)."
    )
    if report.l2_available_chars == 0:
        return sentence + " No full L2 range is left to estimate."
    projected = round(report.l2_available_chars * report.l2_sent_chars / report.covered_chars)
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
        compactor.l1_opening_replies,
        compactor.l1_range_replies,
        compactor.l2_range_digests,
    )
    model_id = report.model_id or str(cfg.models[0].id).strip()
    model = find_model(cfg, model_id)
    label = model.label if model is not None else model_id
    limit = model.get("working_tokens") if model is not None else None
    l1_digests = []
    for digest in report.l1_digests:
        if digest.original_chars:
            percent = f"{100 * digest.text_chars / digest.original_chars:.1f}%"
        else:
            percent = "n/a"
        l1_digests.append(Box(
            anchor_id=digest.anchor_id,
            folded=digest.folded,
            original=commas(digest.original_chars),
            text=commas(digest.text_chars),
            percent=percent,
        ))
    l2_digests = []
    for digest in report.l2_digests:
        l2_digests.append(Box(
            anchor_id=digest.anchor_id,
            l1_count=commas(digest.l1_count),
            user_lines=commas(digest.user_lines),
            raw=commas(digest.raw_chars),
            omitted=commas(digest.omitted_chars),
            text=commas(digest.text_chars),
            sent="no" if digest.in_tail else "yes",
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
    user_line_avg = report.user_line_chars // report.user_lines if report.user_lines else 0
    reply_avg = report.reply_chars // report.replies if report.replies else 0
    # Each step's saving is the difference between neighbouring lines, in
    # tokens, so the two steps add up to raw less what we will send.
    raw_tokens = tokens(report.raw_chars)
    after_l1_tokens = tokens(report.after_l1_chars)
    gathered_tokens = tokens(report.gathered_chars)
    cascade = [
        Box(
            stage="Raw, every message as written",
            messages=commas(report.raw_messages),
            chars=commas(report.raw_chars),
            tokens=commas(raw_tokens),
            saved="",
            available="",
        ),
        Box(
            stage="After L1, an L1 digest in place of each finished L1 range",
            messages=commas(report.after_l1_messages),
            chars=commas(report.after_l1_chars),
            tokens=commas(after_l1_tokens),
            saved=saved_phrase(raw_tokens - after_l1_tokens),
            available=f"{commas(tokens(report.full_chars))} tokens of replies",
        ),
        Box(
            stage="After L2, an L2 digest in place of each finished L2 range. Will send.",
            messages=commas(report.gathered_messages),
            chars=commas(report.gathered_chars),
            tokens=commas(gathered_tokens),
            saved=saved_phrase(after_l1_tokens - gathered_tokens),
            available=f"{commas(tokens(report.l2_available_chars))} tokens of user lines and L1 digests",
        ),
    ]
    stats = Box(
        status=status_line(report, limit),
        model_label=label,
        model_id=model_id,
        compressor=compactor.model,
        raw_tail=commas(compactor.raw_tail),
        l1_opening_replies=commas(compactor.l1_opening_replies),
        l1_range_replies=commas(compactor.l1_range_replies),
        l2_range_digests=commas(compactor.l2_range_digests),
        measured=measured,
        window=window,
        headroom=headroom,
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
        covered_messages=commas(report.covered_messages),
        covered_chars=commas(report.covered_chars),
        prompt_tokens_est=commas(tokens(report.prompt_chars)),
        skipped_nulls=commas(report.folded),
        skipped_chars=commas(report.replaced_chars),
        tail_messages=commas(report.tail_messages),
        tail_chars=commas(report.tail_chars),
        tail_tokens=commas(tokens(report.tail_chars)),
        tail_replies=commas(report.tail_replies),
        tail_user_lines=commas(report.tail_messages - report.tail_replies),
        eligible=commas(report.eligible),
        folded=commas(report.folded),
        l1_count=commas(report.l1_count),
        unfinished=commas(report.unfinished),
        unfinished_chars=commas(report.unfinished_chars),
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
    )
    page = page_data(title=f"Compaction · {conv.title}", conv=conv, stats=stats)
    return render_template("compact.ezt", page)


def _remaining(conv):
    """Both counts after a write, so the page can set both buttons."""
    l1_next = APP.compactor.next_l1_range(conv)
    l2_next = APP.compactor.next_l2_range(conv)
    return dict(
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
