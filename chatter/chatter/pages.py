"""Quart routes. GET renders ezt. POST /do-* mutates, then 303 See Other."""

from __future__ import annotations

import io
import logging
import pathlib
from collections import deque

import ezt
import httpx
import quart
from box import Box

from chatter import db as dbmod
from chatter import openrouter
from chatter import prompts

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
        who="You" if is_user else "Assistant",
        is_user=ezt.boolean(is_user),
    )


def _resolved_newest_first(conv):
    """Yield included messages, latest first.

    Start on this conversation and step backward through its own rows.
    When those run out, cross to the parent and keep only rows at or
    before this fork's cut. A missing cut means the parent chain is empty.
    The next cross uses the parent's own cut, so a tail that fork already
    left out stays left out.
    """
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


def _render_conversation(conv, *, extraction=None, notice=None):
    cfg = _cfg()
    # Newest first. appendleft restores the order the page shows.
    messages = deque()
    selected = None
    for row in _resolved_newest_first(conv):
        if selected is None and row.role == "assistant" and row.model:
            selected = row.model
        messages.appendleft(_view(row))
    messages = list(messages)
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
    )
    return _render("conversation.ezt", page)


def register(app: quart.Quart):
    """Attach routes to APP. Called after CFG and the database are ready."""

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
        conv = dbmod.db().q_conversation.first_row(conversation_id)
        if conv is None:
            return "No such conversation", 404
        return _render_conversation(conv)

    @app.post("/do-create-conversation")
    async def do_create_conversation():
        form = await quart.request.form
        name = (form.get("prompt_name") or "").strip()
        prompt = _find_prompt(name)
        if prompt is None:
            await quart.flash(f"Unknown system prompt: {name}", "danger")
            return _see_other("/")
        title = (form.get("title") or "").strip() or DEFAULT_TITLE
        dbmod.db().c_insert_conversation.perform(
            title[:200],
            prompt.title,
            prompt.text,
            dbmod.now_local(),
            None,
            None,
        )
        row = dbmod.db().q_last_id.first_row()
        _LOGGER.info(f"Created conversation={row.id} prompt={name}")
        return _see_other(f"/c/{row.id}")

    @app.post("/do-rename-conversation")
    async def do_rename_conversation():
        form = await quart.request.form
        conversation_id = int(form.get("conversation_id") or 0)
        title = (form.get("title") or "").strip()
        if not title:
            await quart.flash("A conversation needs a title.", "danger")
            return _see_other(f"/c/{conversation_id}")
        conv = dbmod.db().q_conversation.first_row(conversation_id)
        if conv is None:
            return "No such conversation", 404
        dbmod.db().c_rename_conversation.perform(title[:200], conversation_id)
        _LOGGER.info(f"Renamed conversation={conversation_id}")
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
        _LOGGER.info(f"Deleted conversation={conversation_id}")
        return _see_other("/")

    @app.post("/do-send")
    async def do_send():
        form = await quart.request.form
        cfg = _cfg()
        conversation_id = int(form.get("conversation_id") or 0)
        conv = dbmod.db().q_conversation.first_row(conversation_id)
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
        history = deque()
        seen_own_user = False
        for row in _resolved_newest_first(conv):
            if row.conversation_id == conversation_id and row.role == "user":
                seen_own_user = True
            history.appendleft(row)
        messages = openrouter.build_messages(conv.prompt_text, history, user_text)
        _LOGGER.info(f"Send conversation={conversation_id} model={model_id} history={len(history)}")
        when = dbmod.now_local()
        dbmod.db().c_insert_message.perform(conversation_id, "user", user_text, None, when)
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
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:300] if e.response is not None else str(e)
            status = e.response.status_code if e.response is not None else "unknown"
            await quart.flash(f"OpenRouter returned HTTP {status}: {detail}", "danger")
            return _see_other(f"{back}?at={user_row.id}")
        except httpx.HTTPError as e:
            await quart.flash(f"OpenRouter request failed: {e}", "danger")
            return _see_other(f"{back}?at={user_row.id}")

        dbmod.db().c_insert_message.perform(
            conversation_id, "assistant", result.text, model_id, dbmod.now_local(),
        )
        return _see_other(f"{back}?at={user_row.id}")

    @app.post("/do-extract")
    async def do_extract():
        form = await quart.request.form
        conversation_id = int(form.get("conversation_id") or 0)
        conv = dbmod.db().q_conversation.first_row(conversation_id)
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
        for row in _resolved_newest_first(conv):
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
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:300] if e.response is not None else str(e)
            status = e.response.status_code if e.response is not None else "unknown"
            return _render_conversation(conv, notice=f"OpenRouter returned HTTP {status}: {detail}")
        except httpx.HTTPError as e:
            return _render_conversation(conv, notice=f"OpenRouter request failed: {e}")
        return _render_conversation(conv, extraction=Box(name=name, text=result.text))

    @app.post("/do-fork-prompt")
    async def do_fork_prompt():
        form = await quart.request.form
        conversation_id = int(form.get("conversation_id") or 0)
        conv = dbmod.db().q_conversation.first_row(conversation_id)
        if conv is None:
            return "No such conversation", 404
        back = f"/c/{conversation_id}"
        name = (form.get("prompt_name") or "").strip()
        prompt = _find_prompt(name)
        if prompt is None:
            await quart.flash(f"Unknown system prompt: {name}", "danger")
            return _see_other(back)
        # First row of the reverse walk is the last included message.
        cut = None
        for row in _resolved_newest_first(conv):
            cut = row.id
            break
        title = f"{conv.title} · {prompt.title}"[:200]
        dbmod.db().c_insert_conversation.perform(
            title,
            prompt.title,
            prompt.text,
            dbmod.now_local(),
            conversation_id,
            cut,
        )
        row = dbmod.db().q_last_id.first_row()
        _LOGGER.info(f"Fork conversation={conversation_id} child={row.id} cut={cut} prompt={name}")
        return _see_other(f"/c/{row.id}")

    @app.post("/do-regenerate")
    async def do_regenerate():
        form = await quart.request.form
        cfg = _cfg()
        conversation_id = int(form.get("conversation_id") or 0)
        conv = dbmod.db().q_conversation.first_row(conversation_id)
        if conv is None:
            return "No such conversation", 404
        back = f"/c/{conversation_id}"
        message_id = int(form.get("message_id") or 0)
        model_id = (form.get("model") or "").strip()
        if _model(cfg, model_id) is None:
            await quart.flash(f"Unknown model: {model_id}", "danger")
            return _see_other(back)

        # Newest-first. Drop the chosen reply and anything after it.
        # What remains ends at the user message that produced that reply.
        seen = False
        kept = deque()
        for row in _resolved_newest_first(conv):
            if not seen:
                if row.id == message_id and row.role == "assistant":
                    seen = True
                continue
            kept.appendleft(row)
        if not seen or not kept or kept[-1].role != "user":
            await quart.flash("That reply is not in this conversation.", "danger")
            return _see_other(back)
        user_row = kept.pop()
        messages = openrouter.build_messages(conv.prompt_text, kept, user_row.content)
        title = f"{conv.title} · regen"[:200]

        # The new conversation and its reply commit together. A failed call
        # rolls the conversation back, so no empty fork is left behind.
        conn = dbmod.db().conn
        conn.execute("BEGIN")
        err = None
        child = None
        _LOGGER.info(
            f"Regenerate conversation={conversation_id} message={message_id} "
            f"cut={user_row.id} model={model_id} history={len(kept)}"
        )
        try:
            dbmod.db().c_insert_conversation.perform(
                title,
                conv.prompt_name,
                conv.prompt_text,
                dbmod.now_local(),
                conversation_id,
                user_row.id,
            )
            child = dbmod.db().q_last_id.first_row()
            transport = getattr(quart.current_app, "http_transport", None)
            result = await openrouter.complete(cfg, model_id, messages, transport=transport)
            dbmod.db().c_insert_message.perform(
                child.id, "assistant", result.text, model_id, dbmod.now_local(),
            )
        except openrouter.MissingKey as e:
            err = str(e)
        except openrouter.OpenRouterError as e:
            err = str(e)
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:300] if e.response is not None else str(e)
            status = e.response.status_code if e.response is not None else "unknown"
            err = f"OpenRouter returned HTTP {status}: {detail}"
        except httpx.HTTPError as e:
            err = f"OpenRouter request failed: {e}"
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
                _LOGGER.info(f"Regenerate committed child={child.id}")
        if err:
            await quart.flash(err, "danger")
            return _see_other(back)
        return _see_other(f"/c/{child.id}?at={user_row.id}")
