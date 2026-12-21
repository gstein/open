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
from chatter.conversation import Conversation
from chatter import prompts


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
        extraction_model="openai/gpt-4o-mini",
        models=[
            dict(id="openai/gpt-4o-mini", label="GPT-4o mini"),
            dict(id="openai/gpt-4o", label="GPT-4o"),
        ],
    ))


def test_validate():
    pages.validate_cfg(cfg())


def test_load_prompts():
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / "helpful.md").write_text("---\ntitle: Helpful\n---\n\nBe helpful.\n")
        (directory / "terse.md").write_text("---\ntitle: Terse\n---\n\nBe brief.\n")
        loaded = prompts.load_prompts(directory)
        assert [(p.id, p.title, p.text) for p in loaded] == [
            ("helpful", "Helpful", "Be helpful."),
            ("terse", "Terse", "Be brief."),
        ]
        (directory / "_extract.md").write_text("---\ntitle: Extract\n---\n\nExtract only the named person.\n")
        loaded = prompts.load_prompts(directory)
        assert [p.id for p in loaded] == ["helpful", "terse"]
        (directory / "again.md").write_text("---\ntitle: Helpful\n---\n\nAgain.\n")
        try:
            prompts.load_prompts(directory)
        except SystemExit as e:
            assert "duplicate prompt title" in str(e)
        else:
            raise AssertionError("duplicate title should fail")


def test_messages_are_the_conversation():
    history = [Box(role="user", content="hi"), Box(role="assistant", content="hello")]
    conv = Conversation(Box(prompt_text="Be helpful."))
    messages = conv.build_messages(history, "next")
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
        reply = "hello back"
        if self.body["messages"][0]["content"].startswith("Extract only"):
            reply = "DRAFT SHEET"
        return httpx.Response(200, json={
            "model": self.body["model"],
            "choices": [{"message": {"role": "assistant", "content": reply}}],
        })


def make_app(path: Path, transport, prompts_dir: Path):
    dbmod.open_db(path)
    app = quart.Quart("chatter-test", static_folder=None)
    conf = cfg()
    app.secret_key = conf.secret_key
    app.cfg = conf
    app.http_transport = transport
    app.prompts_dir = prompts_dir
    pages.register(app)
    return app


async def test_flow():
    capture = Capture()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "chats.db"
        prompts_dir = Path(tmp) / "prompts"
        prompts_dir.mkdir()
        helpful = prompts_dir / "helpful.md"
        helpful.write_text("---\ntitle: Helpful\n---\n\nBe helpful.\n")
        (prompts_dir / "terse.md").write_text("---\ntitle: Terse\n---\n\nBe brief.\n")
        (prompts_dir / "_extract.md").write_text("---\ntitle: Extract\n---\n\nExtract only the named person.\n")
        app = make_app(path, httpx.MockTransport(capture.handler), prompts_dir)
        async with app.test_client() as client:
            home = await client.get("/")
            assert home.status_code == 200
            html = await home.get_data(as_text=True)
            assert "No conversations yet." in html
            assert "bootstrap@5.3.3" in html
            assert 'value="helpful">Helpful' in html
            assert 'value="terse">Terse' in html
            assert 'value="_extract"' not in html

            created = await client.post("/do-create-conversation", form={
                "title": "",
                "prompt_name": "helpful",
            })
            assert created.status_code == 303
            assert created.headers["Location"] == "/c/1"
            empty = await client.get("/c/1")
            assert empty.status_code == 200
            empty_html = await empty.get_data(as_text=True)
            assert "fixed for this conversation" in empty_html
            assert "bi-pencil" in empty_html
            assert "Delete conversation" in empty_html
            assert 'id="sending"' in empty_html
            assert "spinner-border" in empty_html
            assert "list-group" not in empty_html

            # Editing the file after creation must not change the stored copy.
            helpful.write_text("---\ntitle: Helpful\n---\n\nREWRITTEN PROMPT THAT MUST NOT BE SENT\n")
            sent = await client.post("/do-send", form={
                "conversation_id": "1",
                "model": "openai/gpt-4o-mini",
                "text": "Say <b>hi</b>",
            })
            assert sent.status_code == 303
            assert sent.headers["Location"] == "/c/1?at=1"
            shown = await client.get("/c/1")
            assert shown.status_code == 200
            page = await shown.get_data(as_text=True)
            assert "&lt;b&gt;hi&lt;/b&gt;" in page
            assert "hello back" in page
            assert "bi-clipboard" in page
            assert "copy-btn" in page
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
            assert row.prompt_name == "Helpful"
            assert row.title == "Say <b>hi</b>"

            extracted = await client.post("/do-extract", form={
                "conversation_id": "1",
                "character": "Alice",
            })
            assert extracted.status_code == 200
            draft = await extracted.get_data(as_text=True)
            assert "DRAFT SHEET" in draft
            assert "Draft for Alice" in draft
            assert capture.body["model"] == "openai/gpt-4o-mini"
            assert capture.body["messages"][0]["content"] == "Extract only the named person."
            user_msg = capture.body["messages"][1]["content"]
            assert user_msg.startswith("Character: Alice")
            assert "Be helpful." in user_msg
            assert "Say <b>hi</b>" in user_msg
            assert len(capture.body["messages"]) == 2
            assert 'value="openai/gpt-4o-mini" selected' in page

            again = await client.post("/do-send", form={
                "conversation_id": "1",
                "model": "openai/gpt-4o",
                "text": "second",
            })
            assert again.status_code == 303
            assert again.headers["Location"] == "/c/1?at=3"
            focused = await client.get("/c/1?at=3")
            focused_html = await focused.get_data(as_text=True)
            assert "Earlier messages" in focused_html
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

            forked = await client.post("/do-fork-prompt", form={
                "conversation_id": "1",
                "prompt_name": "terse",
            })
            assert forked.status_code == 303
            assert forked.headers["Location"] == "/c/2"
            child = await client.get("/c/2")
            child_html = await child.get_data(as_text=True)
            assert "Be brief." in child_html
            assert "Terse" in child_html
            assert "Say &lt;b&gt;hi&lt;/b&gt;" in child_html
            assert "hello back" in child_html
            assert "fork of" in child_html
            child_row = dbmod.db().q_conversation.first_row(2)
            assert child_row.parent_id == 1
            assert child_row.fork_message_id == 4
            assert child_row.prompt_text == "Be brief."

            later = await client.post("/do-send", form={
                "conversation_id": "1",
                "model": "openai/gpt-4o-mini",
                "text": "only on the parent",
            })
            assert later.status_code == 303
            child_again = await client.get("/c/2")
            child_again_html = await child_again.get_data(as_text=True)
            assert "only on the parent" not in child_again_html

            on_child = await client.post("/do-send", form={
                "conversation_id": "2",
                "model": "openai/gpt-4o-mini",
                "text": "on the fork",
            })
            assert on_child.status_code == 303
            assert on_child.headers["Location"] == "/c/2?at=7"
            assert capture.body["messages"][0] == {"role": "system", "content": "Be brief."}
            roles = [(m["role"], m["content"]) for m in capture.body["messages"][1:]]
            assert roles == [
                ("user", "Say <b>hi</b>"),
                ("assistant", "hello back"),
                ("user", "second"),
                ("assistant", "hello back"),
                ("user", "on the fork"),
            ]

            regen = await client.post("/do-regenerate", form={
                "conversation_id": "1",
                "message_id": "4",
                "model": "openai/gpt-4o-mini",
            })
            assert regen.status_code == 303
            assert regen.headers["Location"] == "/c/3?at=3"
            assert capture.body["messages"] == [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Say <b>hi</b>"},
                {"role": "assistant", "content": "hello back"},
                {"role": "user", "content": "second"},
            ]
            regen_row = dbmod.db().q_conversation.first_row(3)
            assert regen_row.parent_id == 1
            assert regen_row.fork_message_id == 3
            assert regen_row.prompt_text == "Be helpful."
            regen_page = await client.get("/c/3")
            regen_html = await regen_page.get_data(as_text=True)
            assert "only on the parent" not in regen_html
            assert "on the fork" not in regen_html
            assert 'action="/do-regenerate"' in regen_html
            assert "Regenerate this reply as a new conversation?" in regen_html

            missing_reply = await client.post("/do-regenerate", form={
                "conversation_id": "1",
                "message_id": "1",
                "model": "openai/gpt-4o-mini",
            }, follow_redirects=True)
            missing_html = await missing_reply.get_data(as_text=True)
            assert "not in this conversation" in missing_html

            blocked = await client.post("/do-delete-conversation", form={
                "conversation_id": "1",
            }, follow_redirects=True)
            blocked_html = await blocked.get_data(as_text=True)
            assert "Delete the fork first" in blocked_html
            assert dbmod.db().q_conversation.first_row(1) is not None

            drop_child = await client.post("/do-delete-conversation", form={
                "conversation_id": "2",
            })
            assert drop_child.status_code == 303
            assert dbmod.db().q_conversation.first_row(2) is None
            drop_regen = await client.post("/do-delete-conversation", form={
                "conversation_id": "3",
            })
            assert drop_regen.status_code == 303
            assert dbmod.db().q_conversation.first_row(3) is None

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
    test_load_prompts()
    test_messages_are_the_conversation()
    asyncio.run(test_flow())
    print("ok")


if __name__ == "__main__":
    main()
