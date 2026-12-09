#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "quart>=0.19",
#   "PyYAML>=6.0.1",
#   "python-box>=7.4.1,<8",
#   "asfpy>=0.61",
#   "httpx>=0.27",
#   "ezt>=1.1,<2",
# ]
# ///
"""In-process checks. Does not bind a port."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
import quart
from box import Box

from chatter import db as dbmod
from chatter import openrouter
from chatter import pages


def cfg():
    return Box(dict(
        http=dict(host="127.0.0.1", port=8765),
        sqlite="unused.db",
        secret_key="test-secret",
        openrouter=dict(
            api_key="sk-or-test",
            referer="http://127.0.0.1:8765",
            title="chatter",
        ),
        default_prompt="default",
        default_model="openai/gpt-4o-mini",
        prompts=[
            dict(name="default", text="Be helpful.\n"),
            dict(name="terse", text="Be brief."),
        ],
        models=[
            dict(id="openai/gpt-4o-mini", label="GPT-4o mini"),
            dict(id="openai/gpt-4o", label="GPT-4o"),
        ],
    ))


def test_validate():
    pages.validate_cfg(cfg())
    bad = cfg()
    bad.default_prompt = "missing"
    try:
        pages.validate_cfg(bad)
    except SystemExit as e:
        assert "default_prompt" in str(e)
    else:
        raise AssertionError("missing default_prompt should fail")
    dup = cfg()
    dup.prompts.append(dict(name="default", text="again"))
    try:
        pages.validate_cfg(dup)
    except SystemExit as e:
        assert "duplicate prompt" in str(e)
    else:
        raise AssertionError("duplicate prompt should fail")


def test_messages_are_the_conversation():
    history = [Box(role="user", content="hi"), Box(role="assistant", content="hello")]
    messages = openrouter.build_messages("Be helpful.", history, "next")
    assert messages == [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "next"},
    ]


class Capture:
    def __init__(self):
        self.body = None
        self.headers = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.headers = request.headers
        self.body = json.loads(request.content)
        assert str(request.url) == openrouter.CHAT_URL
        return httpx.Response(200, json={
            "model": self.body["model"],
            "choices": [{"message": {"role": "assistant", "content": "hello back"}}],
        })


def make_app(path: Path, transport):
    dbmod.open_db(path)
    app = quart.Quart("chatter-test", static_folder=None)
    conf = cfg()
    app.secret_key = conf.secret_key
    app.cfg = conf
    app.http_transport = transport
    pages.register(app)
    return app


async def test_flow():
    capture = Capture()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "chats.db"
        app = make_app(path, httpx.MockTransport(capture.handler))
        async with app.test_client() as client:
            home = await client.get("/")
            assert home.status_code == 200
            html = await home.get_data(as_text=True)
            assert "No conversations yet." in html
            assert "bootstrap@5.3.3" in html
            assert ">default<" in html
            assert ">terse<" in html

            created = await client.post("/do-create-conversation", form={
                "title": "",
                "prompt_name": "default",
            })
            assert created.status_code == 303
            assert created.headers["Location"] == "/c/1"
            empty = await client.get("/c/1")
            assert empty.status_code == 200
            empty_html = await empty.get_data(as_text=True)
            assert "fixed for this conversation" in empty_html
            assert "bi-pencil" in empty_html
            assert "bi-trash" in empty_html
            assert "list-group" not in empty_html

            # Config text changes after creation. The stored copy must not.
            app.cfg.prompts[0].text = "REWRITTEN PROMPT THAT MUST NOT BE SENT"
            sent = await client.post("/do-send", form={
                "conversation_id": "1",
                "model": "openai/gpt-4o-mini",
                "text": "Say <b>hi</b>",
            })
            assert sent.status_code == 303
            assert sent.headers["Location"] == "/c/1#m2"
            shown = await client.get("/c/1")
            assert shown.status_code == 200
            page = await shown.get_data(as_text=True)
            assert "&lt;b&gt;hi&lt;/b&gt;" in page
            assert "hello back" in page
            assert "REWRITTEN" not in page
            assert "Be helpful." in page

            assert capture.body["model"] == "openai/gpt-4o-mini"
            assert "temperature" not in capture.body
            assert capture.body["messages"] == [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Say <b>hi</b>"},
            ]
            assert capture.headers["Authorization"] == "Bearer sk-or-test"
            assert "Say &lt;b&gt;hi&lt;/b&gt;" in page

            row = dbmod.db().q_conversation.first_row(1)
            assert row.prompt_text == "Be helpful."
            assert row.prompt_name == "default"
            assert row.title == "Say <b>hi</b>"
            assert 'value="openai/gpt-4o-mini" selected' in page

            again = await client.post("/do-send", form={
                "conversation_id": "1",
                "model": "openai/gpt-4o",
                "text": "second",
            })
            assert again.status_code == 303
            assert again.headers["Location"] == "/c/1#m4"
            assert capture.body["messages"] == [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Say <b>hi</b>"},
                {"role": "assistant", "content": "hello back"},
                {"role": "user", "content": "second"},
            ]
            assert capture.body["model"] == "openai/gpt-4o"

            unknown = await client.post("/do-send", form={
                "conversation_id": "1",
                "model": "nope/nope",
                "text": "no",
            }, follow_redirects=True)
            body = await unknown.get_data(as_text=True)
            assert "Unknown model" in body

            missing = await client.post("/do-create-conversation", form={
                "prompt_name": "nope",
            }, follow_redirects=True)
            body = await missing.get_data(as_text=True)
            assert "Unknown system prompt" in body

            deleted = await client.post("/do-delete-conversation", form={
                "conversation_id": "1",
            })
            assert deleted.status_code == 303
            assert deleted.headers["Location"] == "/"
            assert dbmod.db().q_conversation.first_row(1) is None
            dbmod.db().q_messages.perform(1)
            assert dbmod.db().q_messages.fetchall() == []


def main():
    test_validate()
    test_messages_are_the_conversation()
    asyncio.run(test_flow())
    print("ok")


if __name__ == "__main__":
    main()
