"""Quart routes for the chat. GET renders ezt. POST /c/<id>/do-* mutates, then 303 See Other.

/do-extract renders the page. The compaction page and its two POSTs are
in compact_page. The routes are registered on chatter.APP when this
module is imported.
"""

from __future__ import annotations

import functools
import io
import logging
import pathlib
from collections import deque

import ezt
import quart
from box import Box

from chatter import APP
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
    if int(cfg.compaction.raw_tail) < 0:
        raise SystemExit("config.yaml compaction.raw_tail must be zero or more")
    if int(cfg.compaction.l1_opening_replies) < 1:
        raise SystemExit("config.yaml compaction.l1_opening_replies must be at least 1")
    if int(cfg.compaction.l1_range_replies) < 1:
        raise SystemExit("config.yaml compaction.l1_range_replies must be at least 1")
    if int(cfg.compaction.l2_range_digests) < 1:
        raise SystemExit("config.yaml compaction.l2_range_digests must be at least 1")


def with_conversation(view):
    """Resolve the conversation named in the path, or answer 404, and pass it as conv.

    Every route under /c/<id> uses this, so a handler receives the loaded
    row and never parses or looks up the id itself.
    """
    @functools.wraps(view)
    async def wrapper(conversation_id: int, **kwargs):
        conv = Conversation.load(conversation_id)
        if conv is None:
            return "No such conversation", 404
        return await view(conv, **kwargs)
    return wrapper


def _see_other(path: str):
    """303 so the browser's next request is GET."""
    return quart.redirect(path, code=303)


def render_template(name: str, data) -> str:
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
    if APP.prompts_dir:
        return pathlib.Path(APP.prompts_dir)
    return prompts.PROMPTS_DIR


def _find_prompt(prompt_id: str):
    want = prompt_id.strip()
    for prompt in prompts.load_prompts(_prompts_dir()):
        if prompt.id == want:
            return prompt
    return None


def find_model(cfg, model_id: str):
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


def page_data(**kw):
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

    The selected chat model has a threshold, the latest reply's prompt
    count has reached it, and an L1 or L2 range is ready outside the
    raw tail. The text names both numbers.
    """
    model = find_model(cfg, model_id)
    if model is None or prompt_tokens is None:
        return None
    threshold = model.get("compact_threshold")
    if not threshold or int(prompt_tokens) < int(threshold):
        return None
    l1_ready = APP.compactor.next_l1_range(conv) is not None
    l2_ready = APP.compactor.next_l2_range(conv) is not None
    if not l1_ready and not l2_ready:
        return None
    return (
        f"The last reply used {int(prompt_tokens)} prompt tokens. "
        f"The threshold for {model.label} is {int(threshold)}."
    )


def _render_conversation(conv, *, extraction=None, notice=None):
    cfg = APP.cfg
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
    tweak = conv.tweak or ""
    page = page_data(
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
    return render_template("conversation.ezt", page)


def _history_count(messages):
    """Stored turns in the request. System messages and the new user line are not history."""
    return sum(message["role"] != "system" for message in messages) - 1


@APP.get("/")
async def index():
    page = page_data(
        title="Chatter",
        prompts=prompts.load_prompts(_prompts_dir()),
        conversations=_conversation_rows(),
    )
    return render_template("index.ezt", page)


@APP.get("/c/<int:conversation_id>")
@with_conversation
async def conversation(conv):
    return _render_conversation(conv)


@APP.post("/do-create-conversation")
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


@APP.post("/c/<int:conversation_id>/do-rename")
@with_conversation
async def do_rename_conversation(conv):
    form = await quart.request.form
    title = (form.get("title") or "").strip()
    if not title:
        await quart.flash("A conversation needs a title.", "danger")
        return _see_other(f"/c/{conv.id}")
    dbmod.db().c_rename_conversation.perform(title[:200], conv.id)
    _LOGGER.info(f"Renamed conversation={conv.id}")
    return _see_other(f"/c/{conv.id}")


@APP.post("/c/<int:conversation_id>/do-tweak")
@with_conversation
async def do_tweak(conv):
    form = await quart.request.form
    tweak = (form.get("tweak") or "").strip()
    dbmod.db().c_set_tweak.perform(tweak or None, conv.id)
    _LOGGER.info(f"Tweak conversation={conv.id} chars={len(tweak)}")
    return _see_other(f"/c/{conv.id}")


@APP.post("/c/<int:conversation_id>/do-delete")
@with_conversation
async def do_delete_conversation(conv):
    dbmod.db().q_children.perform(conv.id)
    if dbmod.db().q_children.fetchall():
        await quart.flash("This conversation has a fork. Delete the fork first.", "danger")
        return _see_other(f"/c/{conv.id}")
    dbmod.db().c_delete_conversation.perform(conv.id)
    _LOGGER.info(f"Deleted conversation={conv.id}")
    return _see_other("/")


@APP.post("/c/<int:conversation_id>/do-send")
@with_conversation
async def do_send(conv):
    form = await quart.request.form
    cfg = APP.cfg
    back = f"/c/{conv.id}"
    user_text = (form.get("text") or "").strip()
    if not user_text:
        await quart.flash("Write a message first.", "danger")
        return _see_other(back)
    model_id = (form.get("model") or "").strip()
    if find_model(cfg, model_id) is None:
        await quart.flash(f"Unknown model: {model_id}", "danger")
        return _see_other(back)

    # Walk before the insert, or the new row would be sent twice.
    seen_own_user = False
    for row in conv.messages():
        if row.conversation_id == conv.id and row.role == "user":
            seen_own_user = True
            break
    raw_tail = APP.compactor.raw_tail
    messages = conv.gather(user_text, raw_tail=raw_tail, tweak=conv.tweak)
    _LOGGER.info(
        f"Send conversation={conv.id} model={model_id} history={_history_count(messages)}"
    )
    when = dbmod.now_local()
    dbmod.db().c_insert_message.perform(conv.id, "user", user_text, None, when, None)
    user_row = dbmod.db().q_last_id.first_row()

    if conv.title == DEFAULT_TITLE and not seen_own_user:
        dbmod.db().c_rename_conversation.perform(user_text.splitlines()[0][:80], conv.id)
    transport = APP.http_transport
    try:
        result = await openrouter.complete(cfg, model_id, messages, transport=transport)
    except openrouter.MissingKey as e:
        await quart.flash(str(e), "danger")
        return _see_other(f"{back}?at={user_row.id}")
    except openrouter.OpenRouterError as e:
        await quart.flash(str(e), "danger")
        return _see_other(f"{back}?at={user_row.id}")

    dbmod.db().c_insert_message.perform(
        conv.id, "assistant", result.text, model_id, dbmod.now_local(),
        result.prompt_tokens,
    )
    return _see_other(f"{back}?at={user_row.id}")


@APP.post("/c/<int:conversation_id>/do-extract")
@with_conversation
async def do_extract(conv):
    form = await quart.request.form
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
    cfg = APP.cfg
    transport = APP.http_transport
    _LOGGER.info(f"Extract conversation={conv.id} character={name}")
    try:
        result = await openrouter.complete(
            cfg, str(cfg.extraction_model).strip(), messages, transport=transport,
        )
    except openrouter.MissingKey as e:
        return _render_conversation(conv, notice=str(e))
    except openrouter.OpenRouterError as e:
        return _render_conversation(conv, notice=str(e))
    return _render_conversation(conv, extraction=Box(name=name, text=result.text))


@APP.post("/c/<int:conversation_id>/do-fork")
@with_conversation
async def do_fork(conv):
    """Fork at a message, or duplicate the whole log, under a chosen prompt.

    prompt_name is a prompt id, or "prior" to keep this conversation's.
    Without message_id the child is a duplicate, cut at the last message.
    At a reply the child is cut there and nothing is sent; its page opens
    with a flash saying the model for the first new turn is chosen below.
    At a user line the child is cut there and the chosen model writes the
    reply now, as regenerate does, so nothing is copied. A failed call
    leaves the fork standing, with a warning on its page.
    """
    form = await quart.request.form
    cfg = APP.cfg
    back = f"/c/{conv.id}"
    choice = (form.get("prompt_name") or "prior").strip()
    if choice == "prior":
        prompt_name, prompt_text, suffix = conv.prompt_name, conv.prompt_text, "fork"
    else:
        prompt = _find_prompt(choice)
        if prompt is None:
            await quart.flash(f"Unknown system prompt: {choice}", "danger")
            return _see_other(back)
        prompt_name, prompt_text, suffix = prompt.title, prompt.text, prompt.title
    title = f"{conv.title} · {suffix}"[:200]

    message_id = int(form.get("message_id") or 0)
    if not message_id:
        cut = conv.last_id()
        child = conv.fork(title, prompt_name, prompt_text, cut)
        _LOGGER.info(f"Duplicate conversation={conv.id} child={child.id} cut={cut} prompt={choice}")
        return _see_other(f"/c/{child.id}")

    row = conv.message(message_id)
    if row is None:
        await quart.flash("That message is not in this conversation.", "danger")
        return _see_other(back)
    if row.role == "assistant":
        child = conv.fork(title, prompt_name, prompt_text, row.id)
        _LOGGER.info(f"Fork conversation={conv.id} child={child.id} cut={row.id} prompt={choice}")
        await quart.flash(
            f"Forked from #{conv.id} at message {row.id}. "
            "The model for the first new turn is chosen below.",
            "info",
        )
        return _see_other(f"/c/{child.id}?at={row.id}")

    model_id = (form.get("model") or "").strip()
    if find_model(cfg, model_id) is None:
        await quart.flash(f"Unknown model: {model_id}", "danger")
        return _see_other(back)
    raw_tail = APP.compactor.raw_tail
    # The request as it stood when this line was first sent, under the
    # chosen prompt, and without the tweak when the prompt changes.
    messages = conv.gather(
        row.content, omit_from=row.id, raw_tail=raw_tail, tweak=conv.kept_tweak(prompt_text),
    )
    messages[0]["content"] = prompt_text
    _LOGGER.info(
        f"Fork conversation={conv.id} message={row.id} model={model_id} "
        f"prompt={choice} history={_history_count(messages)}"
    )
    child = conv.fork(title, prompt_name, prompt_text, row.id)
    try:
        result = await openrouter.complete(cfg, model_id, messages, transport=APP.http_transport)
    except (openrouter.MissingKey, openrouter.OpenRouterError) as e:
        _LOGGER.warning(f"Fork child={child.id} made, reply failed: {e}")
        await quart.flash(f"Forked, but the reply was not written: {e}", "warning")
        return _see_other(f"/c/{child.id}?at={row.id}")
    dbmod.db().c_insert_message.perform(
        child.id, "assistant", result.text, model_id, dbmod.now_local(), result.prompt_tokens,
    )
    _LOGGER.info(f"Fork committed child={child.id}")
    return _see_other(f"/c/{child.id}?at={row.id}")


@APP.post("/c/<int:conversation_id>/do-regenerate")
@with_conversation
async def do_regenerate(conv):
    form = await quart.request.form
    cfg = APP.cfg
    back = f"/c/{conv.id}"
    message_id = int(form.get("message_id") or 0)
    model_id = (form.get("model") or "").strip()
    if find_model(cfg, model_id) is None:
        await quart.flash(f"Unknown model: {model_id}", "danger")
        return _see_other(back)

    user_row = conv.before_reply(message_id)
    if user_row is None:
        await quart.flash("That reply is not in this conversation.", "danger")
        return _see_other(back)
    raw_tail = APP.compactor.raw_tail
    messages = conv.gather(
        user_row.content, omit_from=user_row.id, raw_tail=raw_tail, tweak=conv.tweak,
    )
    title = f"{conv.title} · regen"[:200]

    # The new conversation and its reply commit together. A failed call
    # rolls the conversation back, so no empty fork is left behind.
    _LOGGER.info(
        f"Regenerate conversation={conv.id} message={message_id} "
        f"cut={user_row.id} model={model_id} history={_history_count(messages)}"
    )
    try:
        with dbmod.transaction():
            child = conv.fork(title, conv.prompt_name, conv.prompt_text, user_row.id)
            transport = APP.http_transport
            result = await openrouter.complete(cfg, model_id, messages, transport=transport)
            dbmod.db().c_insert_message.perform(
                child.id, "assistant", result.text, model_id, dbmod.now_local(),
                result.prompt_tokens,
            )
    except (openrouter.MissingKey, openrouter.OpenRouterError) as e:
        await quart.flash(str(e), "danger")
        return _see_other(back)
    _LOGGER.info(f"Regenerate committed child={child.id}")
    return _see_other(f"/c/{child.id}?at={user_row.id}")


@APP.post("/c/<int:conversation_id>/do-edit")
@with_conversation
async def do_edit(conv):
    form = await quart.request.form
    cfg = APP.cfg
    back = f"/c/{conv.id}"
    message_id = int(form.get("message_id") or 0)
    text = (form.get("text") or "").strip()
    if not text:
        await quart.flash("Write a message first.", "danger")
        return _see_other(back)
    model_id = (form.get("model") or "").strip()
    if find_model(cfg, model_id) is None:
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

    raw_tail = APP.compactor.raw_tail
    # The child may snapshot a different prompt than the parent, and then
    # it starts without the tweak; this first request matches.
    messages = conv.gather(
        text, omit_from=message_id, raw_tail=raw_tail, tweak=conv.kept_tweak(prompt_text),
    )
    messages[0]["content"] = prompt_text
    title = f"{conv.title} · edit"[:200]

    _LOGGER.info(
        f"Edit conversation={conv.id} message={message_id} "
        f"cut={cut} model={model_id} prompt={choice} history={_history_count(messages)}"
    )
    try:
        with dbmod.transaction():
            child = conv.fork(title, prompt_name, prompt_text, cut)
            dbmod.db().c_insert_message.perform(
                child.id, "user", text, None, dbmod.now_local(), None,
            )
            edited_id = dbmod.db().q_last_id.first_row().id
            transport = APP.http_transport
            result = await openrouter.complete(cfg, model_id, messages, transport=transport)
            dbmod.db().c_insert_message.perform(
                child.id, "assistant", result.text, model_id, dbmod.now_local(),
                result.prompt_tokens,
            )
    except (openrouter.MissingKey, openrouter.OpenRouterError) as e:
        await quart.flash(str(e), "danger")
        return _see_other(back)
    _LOGGER.info(f"Edit committed child={child.id}")
    return _see_other(f"/c/{child.id}?at={edited_id}")
