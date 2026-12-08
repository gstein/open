"""Quart routes. GET renders ezt. POST /do-* mutates, then 303 See Other."""

from __future__ import annotations

import io
import logging
import pathlib

import ezt
import httpx
import quart
from box import Box

from chatter import db as dbmod
from chatter import openrouter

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

    names = []
    for prompt in cfg.prompts:
        name = str(prompt.name).strip()
        text = str(prompt.text).strip()
        if not name or not text:
            raise SystemExit("each prompt in config.yaml needs a name and text")
        if name in names:
            raise SystemExit(f"duplicate prompt name: {name}")
        names.append(name)
    if str(cfg.default_prompt).strip() not in names:
        raise SystemExit(f"config.yaml default_prompt {cfg.default_prompt!r} is not in prompts")

    ids = []
    for model in cfg.models:
        mid = str(model.id).strip()
        label = str(model.label).strip()
        if not mid or not label:
            raise SystemExit("each model in config.yaml needs an id and a label")
        if mid in ids:
            raise SystemExit(f"duplicate model id: {mid}")
        ids.append(mid)
    if str(cfg.default_model).strip() not in ids:
        raise SystemExit(f"config.yaml default_model {cfg.default_model!r} is not in models")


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


def _prompt(cfg, name: str):
    want = name.strip()
    for prompt in cfg.prompts:
        if str(prompt.name).strip() == want:
            return prompt
    return None


def _model(cfg, model_id: str):
    want = model_id.strip()
    for model in cfg.models:
        if str(model.id).strip() == want:
            return model
    return None


def _conversation_rows(current_id: int | None = None):
    rows = []
    dbmod.db().q_conversations.perform()
    for row in dbmod.db().q_conversations.fetchall():
        rows.append(Box(
            id=row.id,
            title=row.title,
            active=ezt.boolean(row.id == current_id),
        ))
    return rows


def _page(**kw):
    data = Box(flashes=_flashes(), conversations=_conversation_rows(kw.get("current_id")))
    data.update(kw)
    return data


def register(app: quart.Quart):
    """Attach routes to APP. Called after CFG and the database are ready."""

    @app.get("/")
    async def index():
        cfg = _cfg()
        page = _page(
            title="Chatter",
            prompts=cfg.prompts,
            default_prompt=str(cfg.default_prompt).strip(),
            current_id=None,
        )
        return _render("index.ezt", page)

    @app.get("/c/<int:conversation_id>")
    async def conversation(conversation_id: int):
        conv = dbmod.db().q_conversation.first_row(conversation_id)
        if conv is None:
            return "No such conversation", 404
        cfg = _cfg()
        dbmod.db().q_messages.perform(conversation_id)
        messages = []
        for row in dbmod.db().q_messages.fetchall():
            is_user = row.role == "user"
            messages.append(Box(
                id=row.id,
                content=row.content,
                created_at=row.created_at,
                model=row.model,
                who="You" if is_user else "Assistant",
                is_user=ezt.boolean(is_user),
            ))
        last = dbmod.db().q_last_model.first_row(conversation_id)
        selected = last.model if last else str(cfg.default_model).strip()
        page = _page(
            title=conv.title,
            current_id=conversation_id,
            conv=conv,
            messages=messages,
            models=cfg.models,
            selected_model=selected,
        )
        return _render("conversation.ezt", page)

    @app.post("/do-create-conversation")
    async def do_create_conversation():
        form = await quart.request.form
        cfg = _cfg()
        name = (form.get("prompt_name") or "").strip()
        prompt = _prompt(cfg, name)
        if prompt is None:
            await quart.flash(f"Unknown system prompt: {name}", "danger")
            return _see_other("/")
        title = (form.get("title") or "").strip() or DEFAULT_TITLE
        dbmod.db().c_insert_conversation.perform(
            title[:200],
            str(prompt.name).strip(),
            str(prompt.text).strip(),
            dbmod.now_local(),
        )
        row = dbmod.db().q_last_id.first_row()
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
        return _see_other(f"/c/{conversation_id}")

    @app.post("/do-delete-conversation")
    async def do_delete_conversation():
        form = await quart.request.form
        conversation_id = int(form.get("conversation_id") or 0)
        dbmod.db().c_delete_conversation.perform(conversation_id)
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

        dbmod.db().q_messages.perform(conversation_id)
        history = list(dbmod.db().q_messages.fetchall())
        when = dbmod.now_local()
        dbmod.db().c_insert_message.perform(conversation_id, "user", user_text, None, when)
        user_row = dbmod.db().q_last_id.first_row()

        if conv.title == DEFAULT_TITLE and not any(row.role == "user" for row in history):
            dbmod.db().c_rename_conversation.perform(user_text.splitlines()[0][:80], conversation_id)

        messages = openrouter.build_messages(conv.prompt_text, history, user_text)
        transport = getattr(quart.current_app, "http_transport", None)
        try:
            result = await openrouter.complete(cfg, model_id, messages, transport=transport)
        except openrouter.MissingKey as e:
            await quart.flash(str(e), "danger")
            return _see_other(f"{back}#m{user_row.id}")
        except openrouter.OpenRouterError as e:
            await quart.flash(str(e), "danger")
            return _see_other(f"{back}#m{user_row.id}")
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:300] if e.response is not None else str(e)
            status = e.response.status_code if e.response is not None else "unknown"
            await quart.flash(f"OpenRouter returned HTTP {status}: {detail}", "danger")
            return _see_other(f"{back}#m{user_row.id}")
        except httpx.HTTPError as e:
            await quart.flash(f"OpenRouter request failed: {e}", "danger")
            return _see_other(f"{back}#m{user_row.id}")

        dbmod.db().c_insert_message.perform(
            conversation_id, "assistant", result.text, model_id, dbmod.now_local(),
        )
        assistant = dbmod.db().q_last_id.first_row()
        return _see_other(f"{back}#m{assistant.id}")
