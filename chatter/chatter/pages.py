"""Quart routes. GET renders ezt. POST /do-* mutates, then 303 See Other.

/do-extract renders the page. /do-compact returns JSON for one clump.
/do-l2-compact returns JSON for one L2 span.
"""

from __future__ import annotations

import io
import logging
import pathlib
import time
from collections import deque

import ezt
import quart
from box import Box

from chatter import compact
from chatter import db as dbmod
from chatter import openrouter
from chatter import prompts
from chatter.conversation import Conversation

_LOGGER = logging.getLogger(__name__)
THIS_DIR = pathlib.Path(__file__).resolve().parent
TEMPLATES = THIS_DIR.parent / "templates"

DEFAULT_TITLE = "New chat"


def validate_cfg(cfg):
    """Fail at startup when config.yaml is missing a piece the app requires."""
    host = str(cfg.http.host).strip()
    port = int(cfg.http.port)
    if not host or port <= 0:
        raise SystemExit("config.yaml http.host and http.port are required")
    if not str(cfg.sqlite).strip():
        raise SystemExit("config.yaml sqlite is required")
    if not str(cfg.secret_key).strip():
        raise SystemExit("config.yaml secret_key is required")
    _ = cfg.openrouter.api_key
    _ = cfg.openrouter.referer
    _ = cfg.openrouter.title

    ids = []
    for model in cfg.models:
        mid = str(model.id).strip()
        label = str(model.label).strip()
        if not mid or not label:
            raise SystemExit("each model in config.yaml needs an id and a label")
        if mid in ids:
            raise SystemExit(f"duplicate model id: {mid}")
        ids.append(mid)
    if not str(cfg.extraction_model).strip():
        raise SystemExit("config.yaml extraction_model is required")
    if int(cfg.compaction.raw_messages) < 0:
        raise SystemExit("config.yaml compaction.raw_messages must be zero or more")
    if int(cfg.compaction.opening_assistants) < 1:
        raise SystemExit("config.yaml compaction.opening_assistants must be at least 1")
    if int(cfg.compaction.clump_assistants) < 1:
        raise SystemExit("config.yaml compaction.clump_assistants must be at least 1")
    if int(cfg.compaction.l2_records) < 1:
        raise SystemExit("config.yaml compaction.l2_records must be at least 1")


def _see_other(path: str):
    """303 so the browser's next request is GET."""
    return quart.redirect(path, code=303)


def _cfg():
    return quart.current_app.cfg


def _render(name: str, data) -> str:
    template = ezt.Template(str(TEMPLATES / name), base_format=ezt.FORMAT_HTML)
    buf = io.StringIO()
    template.generate(buf, data)
    return buf.getvalue()


def _flashes():
    return [
        Box(category=category, message=message)
        for category, message in quart.get_flashed_messages(with_categories=True)
    ]


def _prompts_dir():
    override = getattr(quart.current_app, "prompts_dir", None)
    if override:
        return pathlib.Path(override)
    return prompts.PROMPTS_DIR


def _find_prompt(prompt_id: str):
    want = prompt_id.strip()
    for prompt in prompts.load_prompts(_prompts_dir()):
        if prompt.id == want:
            return prompt
    return None


def _model(cfg, model_id: str):
    want = model_id.strip()
    for model in cfg.models:
        if str(model.id).strip() == want:
            return model
    return None


def _conversation_rows():
    rows = []
    dbmod.db().q_conversations.perform()
    for row in dbmod.db().q_conversations.fetchall():
        rows.append(Box(id=row.id, title=row.title))
    return rows


def _page(**kw):
    data = Box(flashes=_flashes())
    data.update(kw)
    return data


def _extraction_material(name: str, prompt_text: str, rows) -> str:
    """The user message for one extraction. The system message is the file on disk."""
    parts = [
        f"Character: {name}",
        "",
        "Stored system prompt:",
        prompt_text,
        "",
        "Conversation:",
    ]
    for row in rows:
        who = "User" if row.role == "user" else "Assistant"
        parts.append(f"{who}:\n{row.content}")
    return "\n\n".join(parts)


def _view(row):
    is_user = row.role == "user"
    return Box(
        id=row.id,
        content=row.content,
        created_at=row.created_at,
        model=row.model,
        prompt_tokens=row.prompt_tokens,
        who="You" if is_user else "Assistant",
        is_user=ezt.boolean(is_user),
    )


def _compaction_reason(conv, cfg, model_id, prompt_tokens):
    """Hover text when compaction is warranted, else None.

    The selected chat model has a working_tokens limit, the latest
    assistant prompt count has reached it, and a full clump or a full L2
    group is waiting outside the raw tail. The text names both numbers.
    """
    model = _model(cfg, model_id)
    if model is None or prompt_tokens is None:
        return None
    limit = model.get("working_tokens")
    if not limit or int(prompt_tokens) < int(limit):
        return None
    raw_tail = int(cfg.compaction.raw_messages)
    clump_waiting = conv.next_clump(
        raw_tail,
        int(cfg.compaction.opening_assistants),
        int(cfg.compaction.clump_assistants),
    ) is not None
    l2_waiting = conv.next_l2(raw_tail, int(cfg.compaction.l2_records)) is not None
    if not clump_waiting and not l2_waiting:
        return None
    return (
        f"The last reply used {int(prompt_tokens)} prompt tokens. "
        f"The working window for {model.label} is {int(limit)}."
    )


# Token estimates on the dashboard. Not a config key. The measured
# prompt count is the figure the model actually reported.
CHARS_PER_TOKEN = 4


def _n(number):
    return f"{number:,}"


def _tokens(chars):
    return round(chars / CHARS_PER_TOKEN)


def _saved_phrase(delta):
    """Approximate token change. Negative means the stored object is larger."""
    if delta < 0:
        return f"About {_n(-delta)} more tokens"
    return f"About {_n(delta)} fewer tokens"


def _compact_status(report, limit):
    """One sentence for the top of the dashboard."""
    measured = report.measured
    if limit is None:
        window = "This model has no working window."
    elif measured is None:
        window = "The last reply has no stored prompt count."
    elif int(measured) > int(limit):
        window = f"The last reply is {_n(int(measured) - int(limit))} tokens over the working window."
    elif int(measured) == int(limit):
        window = "The last reply is at the working window."
    else:
        window = f"The last reply is {_n(int(limit) - int(measured))} tokens under the working window."
    if report.state == "ready":
        noun = "clump" if report.clumps_remaining == 1 else "clumps"
        rest = f"{_n(report.clumps_remaining)} full {noun} can run."
    elif report.state == "short":
        rest = f"The next clump is short by {_n(report.short_by)} assistant replies."
    elif report.state == "blocked":
        rest = "Folded replies have no record, so a pass would stop."
    elif report.state == "hole":
        rest = "An earlier reply is still empty while a later one is already stored."
    else:
        rest = "Nothing outside the raw tail is waiting."
    if report.l2_groups_remaining:
        noun = "span" if report.l2_groups_remaining == 1 else "spans"
        rest += f" {_n(report.l2_groups_remaining)} full L2 {noun} can run."
    elif report.l2_state == "hole":
        rest += " An L2 span is blocked by a raw reply."
    return f"{window} {rest}"


def _compact_projection(report):
    """What a measured ratio would do to the replies that can still be compacted."""
    if report.records == 0:
        return (
            "No stored record yet, so there is no measured ratio. "
            f"The unfinished assistant replies outside the tail are {_n(report.unfinished_chars)} characters, "
            f"about {_n(_tokens(report.unfinished_chars))} tokens."
        )
    if report.replaced_chars == 0:
        return "Stored records replaced assistant replies that had no text."
    percent = 100 * report.record_chars / report.replaced_chars
    sentence = (
        f"Stored records are {percent:.1f}% of the assistant text they replaced "
        f"({_n(report.record_chars)} of {_n(report.replaced_chars)} characters)."
    )
    if report.full_chars == 0:
        return sentence + " No full clump of raw replies is left to estimate."
    projected = round(report.full_chars * report.record_chars / report.replaced_chars)
    after = report.gathered_chars - (report.full_chars - projected)
    verb = "fall" if after < report.gathered_chars else "rise"
    return (
        sentence
        + f" At that ratio, the {_n(report.full_chars)} characters in the remaining full clumps"
        + f" would become about {_n(projected)} characters."
        + f" What we will send would {verb} from about {_n(_tokens(report.gathered_chars))} tokens"
        + f" to about {_n(_tokens(after))}."
    )


def _compact_observed(report):
    """Characters of the raw log before the last measured reply, per reported token."""
    if not report.measured:
        return "No reply has a stored prompt count, so there is no measured characters-per-token."
    rate = report.raw_before_measured / int(report.measured)
    return (
        f"The prompt and the messages before the last measured reply are {_n(report.raw_before_measured)} characters. "
        f"That reply measured {_n(int(report.measured))} prompt tokens, {rate:.1f} characters per token. "
        f"Estimates on this page use {CHARS_PER_TOKEN}."
    )


def _compact_next(report):
    if report.state == "ready" and report.next_kind == "opening":
        sentence = (
            f"The next clump is the opening of {_n(report.next_need)} assistant replies. "
            f"The record would be stored on message {report.next_record_id}."
        )
    elif report.state == "ready":
        sentence = (
            f"The next clump is {_n(report.next_need)} assistant replies. "
            f"The record would be stored on message {report.next_record_id}."
        )
    elif report.state == "short":
        sentence = (
            f"The next clump needs {_n(report.next_need)} assistant replies. "
            f"{_n(report.unfinished)} are outside the tail."
        )
    elif report.state == "blocked":
        sentence = "Nulls are stored without a record. A pass will not skip ahead."
    elif report.state == "hole":
        sentence = "A stored compact sits inside the next clump. A pass will not skip ahead."
    else:
        sentence = "Every assistant reply outside the raw tail already has a compact."
    if report.stored_after and report.state == "ready":
        sentence += f" {_n(report.stored_after)} stored replies sit further down and are not in the remaining count."
    if report.leftover_replies and report.state == "ready":
        sentence += (
            f" {_n(report.leftover_replies)} assistant replies remain outside the tail"
            f" after the full clumps, {_n(report.leftover_chars)} characters, and wait."
        )
    return sentence


def _compact_floor(report):
    if report.full_chars == 0:
        return None
    floor = report.gathered_chars - report.full_chars
    return (
        f"If those remaining full-clump replies contributed nothing, what we will send would be "
        f"about {_n(_tokens(floor))} tokens. The prompt, the user lines, the raw tail, and any stored records would remain."
    )


def _l2_note(report):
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
        f"({_n(report.l2_chars)} of {_n(report.l2_omitted_chars)} characters)."
    )
    if report.l2_available_chars == 0:
        return sentence + " No full L2 group is left to estimate."
    projected = round(report.l2_available_chars * report.l2_chars / report.l2_omitted_chars)
    return (
        sentence
        + f" At that ratio, the {_n(report.l2_available_chars)} characters still available"
        + f" would become about {_n(projected)} characters."
    )


def _render_compact(conv):
    cfg = _cfg()
    report = conv.compaction_report(
        int(cfg.compaction.raw_messages),
        int(cfg.compaction.opening_assistants),
        int(cfg.compaction.clump_assistants),
        int(cfg.compaction.l2_records),
    )
    model_id = report.model_id or str(cfg.models[0].id).strip()
    model = _model(cfg, model_id)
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
            original=_n(clump.original_chars),
            record=_n(clump.record_chars),
            percent=percent,
        ))
    spans = []
    for span in report.l2_spans:
        spans.append(Box(
            anchor_id=span.anchor_id,
            records=_n(span.records),
            users=_n(span.users),
            omitted=_n(span.omitted_chars),
            l2=_n(span.l2_chars),
            sent="no" if span.in_tail else "yes",
        ))
    measured = _n(int(report.measured)) if report.measured else "none"
    window = _n(int(limit)) if limit else "not set"
    if limit and report.measured:
        gap = int(report.measured) - int(limit)
        if gap > 0:
            headroom = f"{_n(gap)} over"
        elif gap < 0:
            headroom = f"{_n(-gap)} under"
        else:
            headroom = "at the window"
    elif not limit:
        headroom = "no window"
    else:
        headroom = "no count"
    user_avg = report.user_chars // report.users if report.users else 0
    assistant_avg = report.assistant_chars // report.assistants if report.assistants else 0
    stats = Box(
        status=_compact_status(report, limit),
        model_label=label,
        model_id=model_id,
        compressor=str(cfg.compaction.model),
        raw_messages=_n(int(cfg.compaction.raw_messages)),
        opening=_n(int(cfg.compaction.opening_assistants)),
        clump=_n(int(cfg.compaction.clump_assistants)),
        l2_records=_n(int(cfg.compaction.l2_records)),
        measured=measured,
        window=window,
        headroom=headroom,
        gathered_messages=_n(report.gathered_messages),
        gathered_tokens=_n(_tokens(report.gathered_chars)),
        gathered_chars=_n(report.gathered_chars),
        messages=_n(report.messages),
        users=_n(report.users),
        assistants=_n(report.assistants),
        own_messages=_n(report.own_messages),
        inherited_messages=_n(report.inherited_messages),
        prompt_chars=_n(report.prompt_chars),
        user_chars=_n(report.user_chars),
        assistant_chars=_n(report.assistant_chars),
        user_avg=_n(user_avg),
        assistant_avg=_n(assistant_avg),
        before_user_messages=_n(report.before_user_messages),
        before_user_chars=_n(report.before_user_chars),
        before_user_tokens=_n(_tokens(report.before_user_chars)),
        before_raw_messages=_n(report.before_raw_messages),
        before_raw_chars=_n(report.before_raw_chars),
        before_raw_tokens=_n(_tokens(report.before_raw_chars)),
        record_messages=_n(report.record_messages),
        sent_record_chars=_n(report.sent_record_chars),
        sent_record_tokens=_n(_tokens(report.sent_record_chars)),
        l2_anchors=_n(report.l2_anchors),
        l2_chars=_n(report.l2_chars),
        l2_tokens=_n(_tokens(report.l2_chars)),
        covered_messages=_n(report.covered_messages),
        covered_chars=_n(report.covered_chars),
        l1_saved=_saved_phrase(_tokens(report.replaced_chars - report.record_chars)),
        l1_available=f"{_n(_tokens(report.full_chars))} tokens",
        l2_saved=_saved_phrase(_tokens(report.l2_saved_chars)),
        l2_available=f"{_n(_tokens(report.l2_available_chars))} tokens",
        prompt_tokens_est=_n(_tokens(report.prompt_chars)),
        skipped_nulls=_n(report.skipped_nulls),
        skipped_chars=_n(report.skipped_chars),
        tail_messages=_n(report.tail_messages),
        tail_chars=_n(report.tail_chars),
        tail_tokens=_n(_tokens(report.tail_chars)),
        tail_assistants=_n(report.tail_assistants),
        tail_users=_n(report.tail_messages - report.tail_assistants),
        eligible=_n(report.eligible),
        folded=_n(report.folded),
        records=_n(report.records),
        unfinished=_n(report.unfinished),
        unfinished_chars=_n(report.unfinished_chars),
        clumps_remaining=_n(report.clumps_remaining),
        next_line=_compact_next(report),
        projection=_compact_projection(report),
        observed=_compact_observed(report),
        floor=_compact_floor(report),
        has_records=ezt.boolean(report.clumps),
        clumps=clumps,
        has_l2=ezt.boolean(report.l2_spans),
        spans=spans,
        l2_note=_l2_note(report),
        can_run=ezt.boolean(report.state == "ready"),
        can_l2=ezt.boolean(report.l2_groups_remaining),
        idle=ezt.boolean(report.state != "ready" and not report.l2_groups_remaining),
    )
    page = _page(title=f"Compaction · {conv.title}", conv=conv, stats=stats)
    return _render("compact.ezt", page)


def _render_conversation(conv, *, extraction=None, notice=None):
    cfg = _cfg()
    messages = []
    selected = None
    latest_tokens = None
    for row in conv.display_messages():
        if row.role == "assistant":
            if row.model:
                selected = row.model
            latest_tokens = row.prompt_tokens
        messages.append(_view(row))
    selected = selected or str(cfg.models[0].id).strip()
    earlier = []
    shown = messages
    focus = quart.request.args.get("at")
    if focus and focus.isdigit():
        focus_id = int(focus)
        for i, message in enumerate(messages):
            if message.id == focus_id:
                earlier = messages[:i]
                shown = messages[i:]
                break
    compact_reason = _compaction_reason(conv, cfg, selected, latest_tokens)
    tweak = _tweak(conv.id) or ""
    page = _page(
        title=conv.title,
        conv=conv,
        earlier=earlier,
        messages=shown,
        models=cfg.models,
        selected_model=selected,
        extraction=extraction,
        notice=notice,
        prompts=prompts.load_prompts(_prompts_dir()),
        needs_compaction=ezt.boolean(compact_reason),
        compact_reason=compact_reason,
        tweak=tweak,
        tweak_set=ezt.boolean(tweak),
        tweak_title=tweak or "No tweak.",
    )
    return _render("conversation.ezt", page)


async def _compact_one(conv):
    """Compact one clump. The model call stays outside the write transaction."""
    cfg = _cfg()
    raw_tail = int(cfg.compaction.raw_messages)
    opening = int(cfg.compaction.opening_assistants)
    clump_size = int(cfg.compaction.clump_assistants)
    clump = conv.next_clump(raw_tail, opening, clump_size)
    if clump is None:
        return quart.jsonify(reason="nothing waiting")
    try:
        system = prompts.load_named(_prompts_dir(), "_compress.md")
    except prompts.OperatorPromptError as e:
        return quart.jsonify(record_id=clump.record_id, reason=str(e))
    messages = compact.clump_messages(system, clump)
    model = str(cfg.compaction.model).strip()
    transport = getattr(quart.current_app, "http_transport", None)
    _LOGGER.info(
        f"Compact conversation={conv.id} record={clump.record_id} model={model} "
        f"exchanges={len(clump.exchanges)}"
    )
    started = time.perf_counter()
    try:
        result = await openrouter.complete(
            cfg, model, messages, json_object=True, transport=transport,
        )
    except openrouter.MissingKey as e:
        return quart.jsonify(record_id=clump.record_id, reason=str(e))
    except openrouter.OpenRouterError as e:
        return quart.jsonify(record_id=clump.record_id, reason=str(e))
    duration = round(time.perf_counter() - started, 3)
    accepted = compact.accept_record(result.text)
    if "reason" in accepted:
        return quart.jsonify(record_id=clump.record_id, reason=accepted.reason)
    conn = dbmod.db().conn
    conn.execute("BEGIN")
    err = None
    try:
        for message_id in clump.null_ids:
            dbmod.db().c_set_compact.perform("null", message_id)
        dbmod.db().c_set_compact.perform(accepted.text, clump.record_id)
    except Exception:
        err = "failed"
        raise
    finally:
        if err:
            conn.rollback()
            _LOGGER.info(
                f"Compact rolled back conversation={conv.id} record={clump.record_id}"
            )
        else:
            conn.commit()
    folded = len(clump.null_ids) + 1
    original = sum(len(row.content) for row in clump.exchanges if row.role == "assistant")
    delta = _tokens(original - len(accepted.text))
    saved = _saved_phrase(delta)
    fresh = Conversation.load(conv.id)
    remaining = fresh.compaction_report(raw_tail, opening, clump_size).clumps_remaining
    _LOGGER.info(
        f"Compact committed conversation={conv.id} record={clump.record_id} "
        f"folded={folded} saved_tokens={delta} remaining={remaining}"
    )
    return quart.jsonify(
        record_id=clump.record_id,
        folded=folded,
        duration=duration,
        remaining=remaining,
        saved=saved,
    )


async def _l2_one(conv):
    """Compact one L2 span. The model call stays outside the write transaction."""
    cfg = _cfg()
    raw_tail = int(cfg.compaction.raw_messages)
    l2_records = int(cfg.compaction.l2_records)
    group = conv.next_l2(raw_tail, l2_records)
    if group is None:
        return quart.jsonify(reason="nothing waiting")
    try:
        system = prompts.load_named(_prompts_dir(), "_L2_compress.md")
    except prompts.OperatorPromptError as e:
        return quart.jsonify(anchor_id=group.anchor_id, reason=str(e))
    messages = compact.l2_messages(system, group)
    model = str(cfg.compaction.model).strip()
    transport = getattr(quart.current_app, "http_transport", None)
    _LOGGER.info(
        f"L2 conversation={conv.id} anchor={group.anchor_id} model={model} "
        f"lines={len(group.exchanges)}"
    )
    started = time.perf_counter()
    try:
        result = await openrouter.complete(
            cfg, model, messages, json_object=True, transport=transport,
        )
    except openrouter.MissingKey as e:
        return quart.jsonify(anchor_id=group.anchor_id, reason=str(e))
    except openrouter.OpenRouterError as e:
        return quart.jsonify(anchor_id=group.anchor_id, reason=str(e))
    duration = round(time.perf_counter() - started, 3)
    accepted = compact.accept_l2(result.text)
    if "reason" in accepted:
        return quart.jsonify(anchor_id=group.anchor_id, reason=accepted.reason)
    conn = dbmod.db().conn
    conn.execute("BEGIN")
    err = None
    try:
        dbmod.db().c_set_l2.perform(accepted.text, group.anchor_id)
    except Exception:
        err = "failed"
        raise
    finally:
        if err:
            conn.rollback()
            _LOGGER.info(
                f"L2 rolled back conversation={conv.id} anchor={group.anchor_id}"
            )
        else:
            conn.commit()
    delta = _tokens(group.gross_chars - len(accepted.text))
    saved = _saved_phrase(delta)
    fresh = Conversation.load(conv.id)
    remaining = fresh.compaction_report(
        raw_tail,
        int(cfg.compaction.opening_assistants),
        int(cfg.compaction.clump_assistants),
        l2_records,
    ).l2_groups_remaining
    _LOGGER.info(
        f"L2 committed conversation={conv.id} anchor={group.anchor_id} "
        f"saved_tokens={delta} remaining={remaining}"
    )
    return quart.jsonify(
        anchor_id=group.anchor_id,
        duration=duration,
        remaining=remaining,
        saved=saved,
    )


def _tweak(conversation_id):
    """The in-memory prompt tweak for this conversation, or None."""
    return quart.current_app.tweaks.get(conversation_id) or None


def _copy_tweak(parent_id, child_id):
    """A fork keeps the parent's tweak. A restart still drops both."""
    tweak = quart.current_app.tweaks.get(parent_id)
    if tweak:
        quart.current_app.tweaks[child_id] = tweak


def _history_count(messages):
    """Stored turns in the request. System messages and the new user line are not history."""
    return sum(message["role"] != "system" for message in messages) - 1


def register(app: quart.Quart):
    """Attach routes to APP. Called after CFG and the database are ready."""
    app.compacting = set()
    app.tweaks = {}

    @app.get("/")
    async def index():
        page = _page(
            title="Chatter",
            prompts=prompts.load_prompts(_prompts_dir()),
            conversations=_conversation_rows(),
        )
        return _render("index.ezt", page)

    @app.get("/c/<int:conversation_id>")
    async def conversation(conversation_id: int):
        conv = Conversation.load(conversation_id)
        if conv is None:
            return "No such conversation", 404
        return _render_conversation(conv)

    @app.get("/c/<int:conversation_id>/compact")
    async def compact_dashboard(conversation_id: int):
        conv = Conversation.load(conversation_id)
        if conv is None:
            return "No such conversation", 404
        return _render_compact(conv)

    @app.post("/do-compact")
    async def do_compact():
        form = await quart.request.form
        conversation_id = int(form.get("conversation_id") or 0)
        conv = Conversation.load(conversation_id)
        if conv is None:
            return "No such conversation", 404
        running = quart.current_app.compacting
        if conversation_id in running:
            return quart.jsonify(reason="already running"), 409
        running.add(conversation_id)
        try:
            return await _compact_one(conv)
        finally:
            running.discard(conversation_id)

    @app.post("/do-l2-compact")
    async def do_l2_compact():
        form = await quart.request.form
        conversation_id = int(form.get("conversation_id") or 0)
        conv = Conversation.load(conversation_id)
        if conv is None:
            return "No such conversation", 404
        running = quart.current_app.compacting
        if conversation_id in running:
            return quart.jsonify(reason="already running"), 409
        running.add(conversation_id)
        try:
            return await _l2_one(conv)
        finally:
            running.discard(conversation_id)

    @app.post("/do-create-conversation")
    async def do_create_conversation():
        form = await quart.request.form
        name = (form.get("prompt_name") or "").strip()
        prompt = _find_prompt(name)
        if prompt is None:
            await quart.flash(f"Unknown system prompt: {name}", "danger")
            return _see_other("/")
        title = (form.get("title") or "").strip() or DEFAULT_TITLE
        created = Conversation.create(title, prompt.title, prompt.text)
        _LOGGER.info(f"Created conversation={created.id} prompt={name}")
        return _see_other(f"/c/{created.id}")

    @app.post("/do-rename-conversation")
    async def do_rename_conversation():
        form = await quart.request.form
        conversation_id = int(form.get("conversation_id") or 0)
        title = (form.get("title") or "").strip()
        if not title:
            await quart.flash("A conversation needs a title.", "danger")
            return _see_other(f"/c/{conversation_id}")
        if Conversation.load(conversation_id) is None:
            return "No such conversation", 404
        dbmod.db().c_rename_conversation.perform(title[:200], conversation_id)
        _LOGGER.info(f"Renamed conversation={conversation_id}")
        return _see_other(f"/c/{conversation_id}")

    @app.post("/do-tweak")
    async def do_tweak():
        form = await quart.request.form
        conversation_id = int(form.get("conversation_id") or 0)
        if Conversation.load(conversation_id) is None:
            return "No such conversation", 404
        tweak = (form.get("tweak") or "").strip()
        if tweak:
            quart.current_app.tweaks[conversation_id] = tweak
        else:
            quart.current_app.tweaks.pop(conversation_id, None)
        _LOGGER.info(f"Tweak conversation={conversation_id} chars={len(tweak)}")
        return _see_other(f"/c/{conversation_id}")

    @app.post("/do-delete-conversation")
    async def do_delete_conversation():
        form = await quart.request.form
        conversation_id = int(form.get("conversation_id") or 0)
        dbmod.db().q_children.perform(conversation_id)
        if dbmod.db().q_children.fetchall():
            await quart.flash("This conversation has a fork. Delete the fork first.", "danger")
            return _see_other(f"/c/{conversation_id}")
        dbmod.db().c_delete_conversation.perform(conversation_id)
        quart.current_app.tweaks.pop(conversation_id, None)
        _LOGGER.info(f"Deleted conversation={conversation_id}")
        return _see_other("/")

    @app.post("/do-send")
    async def do_send():
        form = await quart.request.form
        cfg = _cfg()
        conversation_id = int(form.get("conversation_id") or 0)
        conv = Conversation.load(conversation_id)
        if conv is None:
            return "No such conversation", 404
        back = f"/c/{conversation_id}"
        user_text = (form.get("text") or "").strip()
        if not user_text:
            await quart.flash("Write a message first.", "danger")
            return _see_other(back)
        model_id = (form.get("model") or "").strip()
        if _model(cfg, model_id) is None:
            await quart.flash(f"Unknown model: {model_id}", "danger")
            return _see_other(back)

        # Walk before the insert, or the new row would be sent twice.
        seen_own_user = False
        for row in conv.messages():
            if row.conversation_id == conversation_id and row.role == "user":
                seen_own_user = True
                break
        raw_tail = int(cfg.compaction.raw_messages)
        messages = conv.completion_messages(user_text, raw_tail=raw_tail, tweak=_tweak(conversation_id))
        _LOGGER.info(
            f"Send conversation={conversation_id} model={model_id} history={_history_count(messages)}"
        )
        when = dbmod.now_local()
        dbmod.db().c_insert_message.perform(conversation_id, "user", user_text, None, when, None)
        user_row = dbmod.db().q_last_id.first_row()

        if conv.title == DEFAULT_TITLE and not seen_own_user:
            dbmod.db().c_rename_conversation.perform(user_text.splitlines()[0][:80], conversation_id)
        transport = getattr(quart.current_app, "http_transport", None)
        try:
            result = await openrouter.complete(cfg, model_id, messages, transport=transport)
        except openrouter.MissingKey as e:
            await quart.flash(str(e), "danger")
            return _see_other(f"{back}?at={user_row.id}")
        except openrouter.OpenRouterError as e:
            await quart.flash(str(e), "danger")
            return _see_other(f"{back}?at={user_row.id}")

        dbmod.db().c_insert_message.perform(
            conversation_id, "assistant", result.text, model_id, dbmod.now_local(),
            result.prompt_tokens,
        )
        return _see_other(f"{back}?at={user_row.id}")

    @app.post("/do-extract")
    async def do_extract():
        form = await quart.request.form
        conversation_id = int(form.get("conversation_id") or 0)
        conv = Conversation.load(conversation_id)
        if conv is None:
            return "No such conversation", 404
        name = (form.get("character") or "").strip()
        if not name:
            return _render_conversation(conv, notice="Name a character first.")
        try:
            system = prompts.load_named(_prompts_dir(), "_extract.md")
        except prompts.OperatorPromptError as e:
            return _render_conversation(conv, notice=str(e))
        rows = deque()
        for row in conv.messages():
            rows.appendleft(row)
        material = _extraction_material(name, conv.prompt_text, rows)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": material},
        ]
        cfg = _cfg()
        transport = getattr(quart.current_app, "http_transport", None)
        _LOGGER.info(f"Extract conversation={conversation_id} character={name}")
        try:
            result = await openrouter.complete(
                cfg, str(cfg.extraction_model).strip(), messages, transport=transport,
            )
        except openrouter.MissingKey as e:
            return _render_conversation(conv, notice=str(e))
        except openrouter.OpenRouterError as e:
            return _render_conversation(conv, notice=str(e))
        return _render_conversation(conv, extraction=Box(name=name, text=result.text))

    @app.post("/do-fork-prompt")
    async def do_fork_prompt():
        form = await quart.request.form
        conversation_id = int(form.get("conversation_id") or 0)
        conv = Conversation.load(conversation_id)
        if conv is None:
            return "No such conversation", 404
        back = f"/c/{conversation_id}"
        name = (form.get("prompt_name") or "").strip()
        prompt = _find_prompt(name)
        if prompt is None:
            await quart.flash(f"Unknown system prompt: {name}", "danger")
            return _see_other(back)
        cut = conv.last_id()
        child = conv.fork(f"{conv.title} · {prompt.title}", prompt.title, prompt.text, cut)
        _copy_tweak(conversation_id, child.id)
        _LOGGER.info(f"Fork conversation={conversation_id} child={child.id} cut={cut} prompt={name}")
        return _see_other(f"/c/{child.id}")

    @app.post("/do-regenerate")
    async def do_regenerate():
        form = await quart.request.form
        cfg = _cfg()
        conversation_id = int(form.get("conversation_id") or 0)
        conv = Conversation.load(conversation_id)
        if conv is None:
            return "No such conversation", 404
        back = f"/c/{conversation_id}"
        message_id = int(form.get("message_id") or 0)
        model_id = (form.get("model") or "").strip()
        if _model(cfg, model_id) is None:
            await quart.flash(f"Unknown model: {model_id}", "danger")
            return _see_other(back)

        user_row = conv.before_reply(message_id)
        if user_row is None:
            await quart.flash("That reply is not in this conversation.", "danger")
            return _see_other(back)
        raw_tail = int(cfg.compaction.raw_messages)
        messages = conv.completion_messages(
            user_row.content, omit_from=user_row.id, raw_tail=raw_tail,
            tweak=_tweak(conversation_id),
        )
        title = f"{conv.title} · regen"[:200]

        # The new conversation and its reply commit together. A failed call
        # rolls the conversation back, so no empty fork is left behind.
        conn = dbmod.db().conn
        conn.execute("BEGIN")
        err = None
        child = None
        _LOGGER.info(
            f"Regenerate conversation={conversation_id} message={message_id} "
            f"cut={user_row.id} model={model_id} history={_history_count(messages)}"
        )
        try:
            child = conv.fork(title, conv.prompt_name, conv.prompt_text, user_row.id)
            transport = getattr(quart.current_app, "http_transport", None)
            result = await openrouter.complete(cfg, model_id, messages, transport=transport)
            dbmod.db().c_insert_message.perform(
                child.id, "assistant", result.text, model_id, dbmod.now_local(),
                result.prompt_tokens,
            )
        except openrouter.MissingKey as e:
            err = str(e)
        except openrouter.OpenRouterError as e:
            err = str(e)
        except Exception:
            err = "failed"
            raise
        finally:
            if err:
                conn.rollback()
                _LOGGER.info(
                    f"Regenerate rolled back conversation={conversation_id} message={message_id}"
                )
            else:
                conn.commit()
                _copy_tweak(conversation_id, child.id)
                _LOGGER.info(f"Regenerate committed child={child.id}")
        if err:
            await quart.flash(err, "danger")
            return _see_other(back)
        return _see_other(f"/c/{child.id}?at={user_row.id}")

    @app.post("/do-edit")
    async def do_edit():
        form = await quart.request.form
        cfg = _cfg()
        conversation_id = int(form.get("conversation_id") or 0)
        conv = Conversation.load(conversation_id)
        if conv is None:
            return "No such conversation", 404
        back = f"/c/{conversation_id}"
        message_id = int(form.get("message_id") or 0)
        text = (form.get("text") or "").strip()
        if not text:
            await quart.flash("Write a message first.", "danger")
            return _see_other(back)
        model_id = (form.get("model") or "").strip()
        if _model(cfg, model_id) is None:
            await quart.flash(f"Unknown model: {model_id}", "danger")
            return _see_other(back)
        choice = (form.get("prompt_name") or "prior").strip()
        if choice == "prior":
            prompt_name = conv.prompt_name
            prompt_text = conv.prompt_text
        else:
            prompt = _find_prompt(choice)
            if prompt is None:
                await quart.flash(f"Unknown system prompt: {choice}", "danger")
                return _see_other(back)
            prompt_name = prompt.title
            prompt_text = prompt.text
        try:
            cut = conv.cut_before(message_id)
        except ValueError:
            await quart.flash("That message is not in this conversation.", "danger")
            return _see_other(back)

        raw_tail = int(cfg.compaction.raw_messages)
        messages = conv.completion_messages(
            text, omit_from=message_id, raw_tail=raw_tail, tweak=_tweak(conversation_id),
        )
        # The child may snapshot a different prompt than the parent.
        messages[0]["content"] = prompt_text
        title = f"{conv.title} · edit"[:200]

        conn = dbmod.db().conn
        conn.execute("BEGIN")
        err = None
        child = None
        edited_id = None
        _LOGGER.info(
            f"Edit conversation={conversation_id} message={message_id} "
            f"cut={cut} model={model_id} prompt={choice} history={_history_count(messages)}"
        )
        try:
            child = conv.fork(title, prompt_name, prompt_text, cut)
            dbmod.db().c_insert_message.perform(
                child.id, "user", text, None, dbmod.now_local(), None,
            )
            edited_id = dbmod.db().q_last_id.first_row().id
            transport = getattr(quart.current_app, "http_transport", None)
            result = await openrouter.complete(cfg, model_id, messages, transport=transport)
            dbmod.db().c_insert_message.perform(
                child.id, "assistant", result.text, model_id, dbmod.now_local(),
                result.prompt_tokens,
            )
        except openrouter.MissingKey as e:
            err = str(e)
        except openrouter.OpenRouterError as e:
            err = str(e)
        except Exception:
            err = "failed"
            raise
        finally:
            if err:
                conn.rollback()
                _LOGGER.info(
                    f"Edit rolled back conversation={conversation_id} message={message_id}"
                )
            else:
                conn.commit()
                _copy_tweak(conversation_id, child.id)
                _LOGGER.info(f"Edit committed child={child.id}")
        if err:
            await quart.flash(err, "danger")
            return _see_other(back)
        return _see_other(f"/c/{child.id}?at={edited_id}")
