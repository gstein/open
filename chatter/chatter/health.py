"""The health chart: one column per L1 digest, then the ready ranges and the raw tail.

Pure functions. columns() joins the report's L1 digests with the digest
Boxes and gives each column its two shares and its state; layout() turns
the columns into strings for the template's SVG. Nothing here reads the
database or renders.
"""

from __future__ import annotations

from box import Box

from chatter import review

# The states a column can be in, in the order of the legend, with the
# CSS class of the strip colour. The first three are L1 digests.
STATES = [
    Box(key="l2", css="c-l2", name="Folded into an L2 digest"),
    Box(key="ready_l2", css="c-l1", name="Ready for L2"),
    Box(key="l1_only", css="c-l1-only", name="L1 only"),
    Box(key="ready", css="c-raw", name="Ready range, not yet compacted"),
    Box(key="tail", css="c-tail", name="Raw tail"),
]
_CSS = {state.key: state.css for state in STATES}

# Geometry, in SVG units; the viewBox scales to the page.
WIDTH = 1240
LEFT = 60
RIGHT = 20
ROW_TOP = (20, 150)
ROW_HEIGHT = 98
ROW_MAX = 1.2  # a bar is cut at 120% so a bloated digest still fits
STRIP_Y = 262
STRIP_HEIGHT = 14
HEIGHT = 282
MIN_PITCH = 3


def _percent(share):
    return f"{100 * share:.0f}%"


def columns(report, digests, l2_range_digests):
    """One Box per column, oldest first.

    kind is "digest", "ready" or "tail". A digest column has id, anchor_id,
    share (digest characters over folded characters, or None), repeated
    (the share of its phrases also in the prior, or None without a prior),
    state and tip. A ready or tail column has only kind, state and tip.
    """
    by_anchor = {d.anchor_id: d for d in digests if d.layer == 1}
    by_id = {d.id: d for d in digests}
    in_tail = {d.anchor_id for d in report.l2_digests if d.in_tail}
    applied_l2 = [d for d in digests if d.layer == 2 and d.anchor_id not in in_tail]

    def covering(anchor_id):
        for l2 in applied_l2:
            if l2.first_id <= anchor_id <= l2.anchor_id:
                return l2
        return None

    out = []
    uncovered = []
    for item in report.l1_digests:
        digest = by_anchor.get(item.anchor_id)
        if digest is None:
            continue
        prior = digest.prior_id and by_id.get(digest.prior_id)
        share = item.text_chars / item.folded_chars if item.folded_chars else None
        repeated = review.repeated(digest.text, prior and prior.text)
        l2 = covering(item.anchor_id)
        column = Box(
            kind="digest",
            id=digest.id,
            anchor_id=item.anchor_id,
            folded_chars=item.folded_chars,
            text_chars=item.text_chars,
            share=share,
            repeated=repeated,
            state="l2" if l2 else None,
            l2_anchor_id=l2 and l2.anchor_id,
        )
        out.append(column)
        if l2 is None:
            uncovered.append(column)
    ready_for_l2 = report.l2_remaining * l2_range_digests
    for n, column in enumerate(uncovered):
        column.state = "ready_l2" if n < ready_for_l2 else "l1_only"
    for column in out:
        column.tip = _digest_tip(column)
    for n in range(report.l1_remaining):
        out.append(Box(kind="ready", state="ready", tip=f"Ready L1 range {n + 1} of {report.l1_remaining}, not yet compacted."))
    if report.tail_messages:
        out.append(Box(kind="tail", state="tail", tip=f"Raw tail: {report.tail_messages:,} messages, always sent as written."))
    return out


def _digest_tip(column):
    parts = [f"Message {column.anchor_id}: {column.folded_chars:,} → {column.text_chars:,} chars"]
    if column.share is not None:
        parts[0] += f", {_percent(column.share)}"
    parts[0] += "."
    if column.repeated is None:
        parts.append("No prior.")
    else:
        parts.append(f"{_percent(column.repeated)} repeated.")
    if column.state == "l2":
        parts.append(f"Folded into the L2 digest on message {column.l2_anchor_id}.")
    elif column.state == "ready_l2":
        parts.append("Ready for L2.")
    else:
        parts.append("L1 only.")
    return " ".join(parts)


def _bar(row, share, flag):
    """A bar in row 0 or 1 for a share, or None. Box(y, height, css)."""
    if share is None:
        return None
    top = ROW_TOP[row]
    bottom = top + ROW_HEIGHT
    height = ROW_HEIGHT * min(share, ROW_MAX) / ROW_MAX
    return Box(
        y=f"{bottom - height:.1f}",
        height=f"{max(height, 1.0):.1f}",
        css="bar flag" if share >= flag else "bar",
    )


def layout(cols, link):
    """Geometry for the template, all strings. None when there is no digest column.

    link is the review URL prefix the digest id is appended to.
    """
    if not any(column.kind == "digest" for column in cols):
        return None
    plot = WIDTH - LEFT - RIGHT
    pitch = max(plot / len(cols), MIN_PITCH)
    width = pitch * 0.75
    rows = []
    for n, top in enumerate(ROW_TOP):
        bottom = top + ROW_HEIGHT
        ticks = []
        for share in (0.0, 0.5, 1.0):
            y = bottom - ROW_HEIGHT * share / ROW_MAX
            ticks.append(Box(y=f"{y:.1f}", label=_percent(share), css="grid100" if share == 1.0 else "grid"))
        rows.append(Box(
            title=(
                "Digest as a share of the replies it folded",
                "Repeated from the prior digest",
            )[n],
            title_y=str(top - 6),
            ticks=ticks,
        ))
    out = []
    for n, column in enumerate(cols):
        x = LEFT + n * pitch
        box = Box(
            x=f"{x:.1f}",
            width=f"{width:.1f}",
            strip_css=_CSS[column.state],
            tip=column.tip,
            href=f"{link}{column.id}" if column.kind == "digest" else None,
            size=None,
            repeated=None,
        )
        if column.kind == "digest":
            box.size = _bar(0, column.share, review.DIGEST_FLAG)
            box.repeated = _bar(1, column.repeated, review.REPEATED_FLAG)
        out.append(box)
    return Box(
        width=str(WIDTH),
        height=str(HEIGHT),
        left=str(LEFT),
        right=str(WIDTH - RIGHT),
        strip_y=str(STRIP_Y),
        strip_height=str(STRIP_HEIGHT),
        rows=rows,
        columns=out,
        states=list(STATES),
        count=len(cols),
    )
