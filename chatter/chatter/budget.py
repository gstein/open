"""The budget: the next send against the threshold, now and after the ready ranges.

Pure functions over a compaction_report. budget() picks the numbers and
layout() turns them into SVG geometry, so the template only loops. The
next send is what gather would build for a new turn, in tokens. A
forecast bar applies the ready ranges at the recent ratio: digest
characters over the characters they folded, taken over the newest
RECENT L1 digests rather than over all of them, since the ratio has
drifted. The L2 forecast uses the ratio over every applied L2 digest.
"""

from __future__ import annotations

from box import Box

RECENT = 20

# Every bar shows these pieces in this order, so a colour means the same
# thing on every bar. The key names the report's piece; the text is the
# legend and the tooltip.
PIECES = (
    Box(key="system", name="System prompt"),
    Box(key="l2", name="L2 digests"),
    Box(key="l1", name="L1 digests"),
    Box(key="user", name="User lines"),
    Box(key="raw", name="Raw replies"),
    Box(key="tail", name="Raw tail"),
)

WIDTH = 1240
LEFT = 150
RIGHT = 100
TOP = 24
BAR_HEIGHT = 28
PITCH = 42
MIN_LABEL_WIDTH = 36


def recent_ratio(report, recent=RECENT):
    """Box(ratio, count) over the newest `recent` L1 digests, or None with none."""
    digests = report.l1_digests[-recent:]
    folded = sum(digest.folded_chars for digest in digests)
    if not folded:
        return None
    return Box(ratio=sum(digest.text_chars for digest in digests) / folded, count=len(digests))


def l2_ratio(report):
    """L2 digest characters over what they folded, or None before the first."""
    if not report.l2_folded_chars:
        return None
    return report.l2_sent_chars / report.l2_folded_chars


def budget(report, chars_per_token):
    """The bars: now, then after the ready L1 ranges, then after the ready L2 ranges.

    A forecast bar is left out when nothing at that layer is ready or no
    digest at that layer exists to take a ratio from.
    """
    now = Box(
        system=report.prompt_chars,
        l2=report.l2_sent_chars,
        l1=report.l1_sent_chars,
        user=report.before_user_chars,
        raw=report.before_raw_chars,
        tail=report.tail_chars,
    )
    bars = [Box(label="Now", chars=now)]
    recent = recent_ratio(report)
    stage = now
    if report.l1_remaining and recent:
        stage = Box(stage)
        stage.raw -= report.ready_chars
        stage.l1 += round(report.ready_chars * recent.ratio)
        bars.append(Box(label=f"After {report.l1_remaining} ready L1", chars=stage))
    ratio = l2_ratio(report)
    if report.l2_remaining and ratio is not None:
        stage = Box(stage)
        stage.l1 -= report.l2_available_l1_chars
        stage.user -= report.l2_available_user_chars
        stage.l2 += round(report.l2_available_chars * ratio)
        word = "Then" if len(bars) > 1 else "After"
        bars.append(Box(label=f"{word} {report.l2_remaining} ready L2", chars=stage))
    for bar in bars:
        bar.tokens = round(sum(bar.chars.values()) / chars_per_token)
    return Box(bars=bars, next_send=bars[0].tokens, recent=recent, l2_ratio=ratio)


def tick_step(top):
    """The round number of tokens between axis ticks, for at most six ticks."""
    for step in (5_000, 10_000, 20_000, 25_000, 50_000, 100_000, 200_000, 500_000):
        if top / step <= 6:
            return step
    return 1_000_000


def layout(plan, threshold, chars_per_token):
    """SVG geometry for the bars. Every number is a string ready for an attribute."""
    peak = max([bar.tokens for bar in plan.bars] + [int(threshold or 0)])
    top = max(peak * 1.08, 1000)
    px = (WIDTH - LEFT - RIGHT) / top
    plot_bottom = TOP + len(plan.bars) * PITCH - (PITCH - BAR_HEIGHT)
    step = tick_step(top)
    ticks = [
        Box(x=f"{LEFT + value * px:.1f}", label=f"{value // 1000}k")
        for value in range(0, int(top) + 1, step)
    ]
    bars = []
    for i, bar in enumerate(plan.bars):
        y = TOP + i * PITCH
        x = LEFT
        pieces = []
        for piece in PIECES:
            count = round(bar.chars[piece.key] / chars_per_token)
            width = count * px
            pieces.append(Box(
                css=f"c-{piece.key}",
                x=f"{x:.1f}",
                width=f"{width:.1f}",
                middle=f"{x + width / 2:.1f}",
                text=f"{round(count / 1000)}k" if width >= MIN_LABEL_WIDTH else "",
                tip=f"{piece.name}: about {count:,} tokens",
            ))
            x += width
        bars.append(Box(
            label=bar.label,
            y=str(y),
            text_y=str(y + 19),
            pieces=pieces,
            total_x=f"{x + 8:.1f}",
            total=f"~{bar.tokens:,}",
        ))
    marker = None
    if threshold:
        marker = Box(x=f"{LEFT + int(threshold) * px:.1f}", label=f"threshold {int(threshold):,}")
    return Box(
        width=str(WIDTH),
        height=str(plot_bottom + 30),
        bar_height=str(BAR_HEIGHT),
        label_x=str(LEFT - 10),
        plot_bottom=str(plot_bottom),
        tick_y=str(plot_bottom + 18),
        ticks=ticks,
        bars=bars,
        marker=marker,
    )
