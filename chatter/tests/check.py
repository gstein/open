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

from chatter import compact
from chatter import db as dbmod
from chatter import openrouter
from chatter import pages
from chatter import prompts
from chatter.conversation import Conversation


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
        compaction=dict(
            raw_messages=30,
            opening_assistants=10,
            clump_assistants=5,
            model="~x-ai/grok-latest",
        ),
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


def _insert(conversation_id, role, content, model=None, prompt_tokens=None):
    dbmod.db().c_insert_message.perform(
        conversation_id, role, content, model, dbmod.now_local(), prompt_tokens,
    )
    return dbmod.db().q_last_id.first_row().id


def test_collectors():
    """Display stays raw. Completion uses a compact only outside the tail."""
    with tempfile.TemporaryDirectory() as tmp:
        dbmod.open_db(Path(tmp) / "chats.db")
        conv = Conversation.create("Chat", "Helpful", "Be helpful.")
        ids = [
            _insert(conv.id, "user", "u1"),
            _insert(conv.id, "assistant", "a1", "m"),
            _insert(conv.id, "user", "u2"),
            _insert(conv.id, "assistant", "a2", "m"),
            _insert(conv.id, "user", "u3"),
            _insert(conv.id, "assistant", "a3", "m"),
        ]
        dbmod.db().c_set_compact.perform("RECORD1", ids[1])
        dbmod.db().c_set_compact.perform("RECORD3", ids[5])

        shown = list(conv.display_messages())
        assert [row.content for row in shown] == ["u1", "a1", "u2", "a2", "u3", "a3"]
        assert shown[1].compact == "RECORD1"

        sent = conv.completion_messages("u4", raw_tail=2)
        assert sent == [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "RECORD1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "u4"},
        ]
        tweaked = conv.completion_messages("u4", raw_tail=2, tweak="Stop the tic.")
        assert tweaked[-2] == {"role": "system", "content": "Stop the tic."}
        assert tweaked[-1] == {"role": "user", "content": "u4"}
        assert tweaked[0]["content"] == "Be helpful."
        assert conv.completion_messages("u4", raw_tail=2, tweak="  ") == sent

        edited = conv.completion_messages("edited", omit_from=ids[4], raw_tail=2)
        assert edited == [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "RECORD1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "edited"},
        ]
        try:
            conv.completion_messages("nope", omit_from=999)
        except ValueError as e:
            assert "not in this conversation" in str(e)
        else:
            raise AssertionError("missing omit_from should fail")

        target = conv.next_clump(2, 1, 1)
        assert target.record_id == ids[3]
        assert target.null_ids == []
        assert target.previous_record == "RECORD1"
        assert [(row.role, row.content) for row in target.exchanges] == [
            ("user", "u2"),
            ("assistant", "a2"),
        ]

        dbmod.db().c_set_compact.perform("RECORD2", ids[3])
        assert conv.next_clump(2, 1, 1) is None

        child = conv.fork("Child", "Terse", "Be brief.", ids[1])
        _insert(child.id, "user", "on child")
        assert [row.content for row in child.display_messages()] == ["u1", "a1", "on child"]
        assert child.completion_messages("next", raw_tail=1) == [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "RECORD1"},
            {"role": "user", "content": "on child"},
            {"role": "user", "content": "next"},
        ]

        first = Conversation.create("Bare", "Helpful", "Be helpful.")
        _insert(first.id, "user", "u1")
        first_reply = _insert(first.id, "assistant", "a1", "m")
        _insert(first.id, "user", "u2")
        opening = first.next_clump(0, 1, 1)
        assert opening.record_id == first_reply
        assert opening.null_ids == []
        assert opening.previous_record is None
        assert [(row.role, row.content) for row in opening.exchanges] == [
            ("user", "u1"),
            ("assistant", "a1"),
        ]
        try:
            first.next_clump(0, 0, 1)
        except ValueError as e:
            assert "at least 1" in str(e)
        else:
            raise AssertionError("a clump size below 1 should fail")


def test_clumps():
    """Null is skipped on the way out. The collector returns one full clump."""
    with tempfile.TemporaryDirectory() as tmp:
        dbmod.open_db(Path(tmp) / "chats.db")
        conv = Conversation.create("Chat", "Helpful", "Be helpful.")
        ids = []
        for n in range(1, 6):
            ids.append(_insert(conv.id, "user", f"u{n}"))
            ids.append(_insert(conv.id, "assistant", f"a{n}", "m"))
        reply_ids = ids[1::2]

        # Four assistant replies sit outside a tail of one pair. Ten do not.
        assert conv.next_clump(2, 10, 5) is None
        clump = conv.next_clump(2, 2, 2)
        assert clump.previous_record is None
        assert clump.null_ids == [reply_ids[0]]
        assert clump.record_id == reply_ids[1]
        assert [(row.role, row.content) for row in clump.exchanges] == [
            ("user", "u1"),
            ("assistant", "a1"),
            ("user", "u2"),
            ("assistant", "a2"),
        ]

        dbmod.db().c_set_compact.perform("null", reply_ids[0])
        dbmod.db().c_set_compact.perform("OBJECT", reply_ids[1])
        assert [row.content for row in conv.display_messages()][:2] == ["u1", "a1"]
        sent = conv.completion_messages("u6", raw_tail=2)
        assert sent == [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "u1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "OBJECT"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "u4"},
            {"role": "assistant", "content": "a4"},
            {"role": "user", "content": "u5"},
            {"role": "assistant", "content": "a5"},
            {"role": "user", "content": "u6"},
        ]

        nxt = conv.next_clump(2, 2, 2)
        assert nxt.previous_record == "OBJECT"
        assert nxt.null_ids == [reply_ids[2]]
        assert nxt.record_id == reply_ids[3]
        assert [(row.role, row.content) for row in nxt.exchanges] == [
            ("user", "u3"),
            ("assistant", "a3"),
            ("user", "u4"),
            ("assistant", "a4"),
        ]

        # A done reply inside the next span stops the collector.
        dbmod.db().c_set_compact.perform("OBJECT2", reply_ids[3])
        assert conv.next_clump(2, 2, 2) is None

        # The tail stays raw even when its compact is null.
        dbmod.db().c_set_compact.perform("null", reply_ids[4])
        tailed = conv.completion_messages("u6", raw_tail=2)
        assert tailed[-2] == {"role": "assistant", "content": "a5"}

        half = Conversation.create("Half", "Helpful", "Be helpful.")
        _insert(half.id, "user", "u1")
        half_reply = _insert(half.id, "assistant", "a1", "m")
        _insert(half.id, "user", "u2")
        _insert(half.id, "assistant", "a2", "m")
        dbmod.db().c_set_compact.perform("null", half_reply)
        assert half.next_clump(0, 2, 2) is None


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
            "usage": {"prompt_tokens": 42, "completion_tokens": 7},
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
            assert "/do-compact" not in empty_html
            assert 'href="/c/1/compact"' in empty_html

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
            assert "bi-info-circle" in page
            assert 'title="Prompt tokens: 42"' in page
            assert "REWRITTEN" not in page
            assert "Be helpful." in page
            assert "/do-compact" not in page
            assert 'href="/c/1/compact"' in page

            assert capture.body["model"] == "openai/gpt-4o-mini"
            assert "temperature" not in capture.body
            assert "response_format" not in capture.body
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


async def test_json_object():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={
            "model": "m",
            "choices": [{"message": {"role": "assistant", "content": "{\"a\": 1}"}}],
            "usage": {"prompt_tokens": 3},
        })

    transport = httpx.MockTransport(handler)
    messages = [{"role": "user", "content": "Reply with a json object."}]
    plain = await openrouter.complete(cfg(), "m", messages, transport=transport)
    assert plain.text == '{"a": 1}'
    assert plain.prompt_tokens == 3
    assert "response_format" not in seen[0]
    asked = await openrouter.complete(
        cfg(), "m", messages, json_object=True, transport=transport,
    )
    assert asked.text == '{"a": 1}'
    assert seen[1]["response_format"] == {"type": "json_object"}
    assert seen[1]["model"] == "m"
    assert seen[1]["messages"] == messages
    assert "temperature" not in seen[1]


def _record(**fields):
    body = {
        "present": ["ann"],
        "where": "kitchen",
        "clock": "evening",
        "changed": ["sat down"],
    }
    body.update(fields)
    return json.dumps(body)


def test_clump_request():
    """The clump request omits an opening record and keeps a later one."""
    opening = Box(
        previous_record=None,
        exchanges=[
            Box(id=1, role="user", content="hello\nthere"),
            Box(id=2, role="assistant", content="hi"),
        ],
    )
    messages = compact.clump_messages("SYSTEM", opening)
    assert len(messages) == 2
    assert messages[0] == {"role": "system", "content": "SYSTEM"}
    assert messages[1]["role"] == "user"
    body = json.loads(messages[1]["content"])
    assert "previous_record" not in body
    assert body["exchanges"] == [
        {"role": "user", "content": "hello\nthere"},
        {"role": "assistant", "content": "hi"},
    ]

    stored = _record(clock="evening")
    later = Box(
        previous_record=stored,
        exchanges=[Box(id=3, role="user", content="next")],
    )
    later_body = json.loads(compact.clump_messages("SYSTEM", later)[1]["content"])
    assert later_body["previous_record"]["clock"] == "evening"
    assert list(later_body) == ["previous_record", "exchanges"]


def test_accept_record():
    """A record is the model's text, unchanged, or a reason and no text."""
    raw = "  " + _record(clock="") + "\n"
    accepted = compact.accept_record(raw)
    assert accepted.text == raw
    assert "reason" not in accepted

    extra = _record(note="kept")
    assert compact.accept_record(extra).text == extra
    assert compact.accept_record(_record(changed=[])).text
    assert compact.accept_record(_record(present=[])).text

    rejects = {
        "": "not JSON",
        "[]": "not an object",
        "null": "not an object",
        json.dumps({"where": "", "clock": "", "changed": []}): "present is missing",
        json.dumps({"present": [1], "where": "", "clock": "", "changed": []}): "present is not an array of strings",
        json.dumps({"present": [], "clock": "", "changed": []}): "where is missing",
        json.dumps({"present": [], "where": None, "clock": "", "changed": []}): "where is not a string",
        json.dumps({"present": [], "where": "", "changed": []}): "clock is missing",
        json.dumps({"present": [], "where": "", "clock": None, "changed": []}): "clock is not a string",
        json.dumps({"present": [], "where": "", "clock": ""}): "changed is missing",
        json.dumps({"present": [], "where": "", "clock": "", "changed": [1]}): "changed is not an array of strings",
    }
    for text, reason in rejects.items():
        rejected = compact.accept_record(text)
        assert rejected.reason == reason
        assert "text" not in rejected


def test_compaction_report():
    """Dashboard counts follow the gather rules and the clump rules."""
    with tempfile.TemporaryDirectory() as tmp:
        dbmod.open_db(Path(tmp) / "chats.db")
        conv = Conversation.create("Chat", "Helpful", "P")
        _insert(conv.id, "user", "UU")
        first = _insert(conv.id, "assistant", "AAAA", "m")
        _insert(conv.id, "user", "U")
        _insert(conv.id, "assistant", "BB", "m", 10)

        report = conv.compaction_report(2, 1, 1)
        assert report.measured == 10
        assert report.raw_before_measured == 1 + 2 + 4 + 1
        assert report.gathered_chars == 1 + 2 + 4 + 1 + 2
        assert report.eligible == 1
        assert report.state == "ready"
        assert report.next_kind == "opening"
        assert report.clumps_remaining == 1
        assert report.next_record_id == first
        assert conv.next_clump(2, 1, 1).record_id == first

        dbmod.db().c_set_compact.perform("RR", first)
        done = conv.compaction_report(2, 1, 1)
        assert done.state == "done"
        assert done.gathered_chars == 1 + 2 + 2 + 1 + 2
        assert done.before_user_messages == 1
        assert done.before_user_chars == 2
        assert done.before_raw_messages == 0
        assert done.record_messages == 1
        assert done.tail_messages == 2
        assert done.tail_chars == 1 + 2
        assert done.gathered_messages == 5
        assert done.sent_record_chars == 2
        assert done.records == 1
        assert done.replaced_chars == 4
        assert done.record_chars == 2
        assert done.clumps[0].folded == 1
        assert conv.next_clump(2, 1, 1) is None

        short = Conversation.create("Short", "Helpful", "P")
        _insert(short.id, "user", "U")
        _insert(short.id, "assistant", "AA", "m", 4)
        assert short.compaction_report(0, 2, 2).state == "short"
        assert short.compaction_report(0, 2, 2).short_by == 1

        blocked = Conversation.create("Blocked", "Helpful", "P")
        _insert(blocked.id, "user", "U")
        folded = _insert(blocked.id, "assistant", "AA", "m")
        _insert(blocked.id, "user", "U")
        _insert(blocked.id, "assistant", "BB", "m")
        dbmod.db().c_set_compact.perform("null", folded)
        assert blocked.compaction_report(0, 2, 2).state == "blocked"
        assert blocked.next_clump(0, 2, 2) is None

        hole = Conversation.create("Hole", "Helpful", "P")
        _insert(hole.id, "user", "U")
        _insert(hole.id, "assistant", "AA", "m")
        _insert(hole.id, "user", "U")
        later = _insert(hole.id, "assistant", "BB", "m")
        dbmod.db().c_set_compact.perform("RR", later)
        assert hole.compaction_report(0, 2, 2).state == "hole"
        assert hole.next_clump(0, 2, 2) is None

        wide = Conversation.create("Wide", "Helpful", "P")
        ids = []
        for text in ("AA", "BBB", "CC", "DDDD"):
            _insert(wide.id, "user", "U")
            ids.append(_insert(wide.id, "assistant", text, "m"))
        _insert(wide.id, "assistant", "tail", "m", 8)
        wide_report = wide.compaction_report(1, 2, 2)
        assert wide_report.state == "ready"
        assert wide_report.clumps_remaining == 2
        assert wide_report.full_chars == 2 + 3 + 2 + 4
        assert wide_report.leftover_replies == 0
        assert wide_report.next_record_id == ids[1]
        dbmod.db().c_set_compact.perform("null", ids[0])
        dbmod.db().c_set_compact.perform("OBJ", ids[1])
        later_report = wide.compaction_report(1, 2, 2)
        assert later_report.state == "ready"
        assert later_report.next_kind == "continuation"
        assert later_report.records == 1
        assert later_report.folded == 1
        assert later_report.replaced_chars == 2 + 3
        assert later_report.clumps[0].folded == 2
        assert later_report.skipped_nulls == 1
        assert later_report.skipped_chars == 2
        assert later_report.before_user_messages == 4
        assert later_report.before_user_chars == 4
        assert later_report.before_raw_messages == 2
        assert later_report.before_raw_chars == 2 + 4
        assert later_report.record_messages == 1
        assert later_report.tail_messages == 1
        assert later_report.tail_chars == 4
        assert later_report.gathered_messages == 9
        assert later_report.gathered_chars == 1 + 4 + 6 + 3 + 4


def _measured_log(assistants_outside, prompt_tokens):
    """assistants_outside pairs, then a raw tail of 30. The last reply holds the count."""
    conv = Conversation.create("Chat", "Helpful", "Be helpful.")
    model = "openai/gpt-4o-mini"
    reply_ids = []
    for i in range(assistants_outside):
        _insert(conv.id, "user", f"u{i}")
        reply_ids.append(_insert(conv.id, "assistant", f"a{i}", model))
    for i in range(29):
        if i % 2 == 0:
            _insert(conv.id, "user", f"t{i}")
        else:
            _insert(conv.id, "assistant", f"t{i}", model)
    _insert(conv.id, "assistant", "last", model, prompt_tokens)
    return conv, reply_ids


async def test_compaction_button():
    """The header button appears only when a clump is waiting at the window."""
    with tempfile.TemporaryDirectory() as tmp:
        prompts_dir = Path(tmp) / "prompts"
        prompts_dir.mkdir()
        (prompts_dir / "helpful.md").write_text("---\ntitle: Helpful\n---\n\nBe helpful.\n")
        app = make_app(
            Path(tmp) / "chats.db",
            httpx.MockTransport(lambda request: httpx.Response(500)),
            prompts_dir,
        )
        app.cfg.models[0].working_tokens = 40

        async def page(conversation_id):
            response = await client.get(f"/c/{conversation_id}")
            assert response.status_code == 200
            return await response.get_data(as_text=True)

        async with app.test_client() as client:
            low, _ = _measured_log(10, 39)
            low_html = await page(low.id)
            assert "/do-compact" not in low_html
            assert f'href="/c/{low.id}/compact"' in low_html
            assert ">Compact</a>" not in low_html

            ready, _ = _measured_log(10, 40)
            shown = await page(ready.id)
            assert f'href="/c/{ready.id}/compact"' in shown
            assert ">Compact</a>" in shown
            assert 'action="/do-compact"' not in shown
            assert (
                'title="The last reply used 40 prompt tokens. '
                'The working window for GPT-4o mini is 40."'
            ) in shown
            board = await client.get(f"/c/{ready.id}/compact")
            assert board.status_code == 200
            board_html = await board.get_data(as_text=True)
            assert "This page does not run a pass." not in board_html
            assert 'id="compact-start"' in board_html
            assert "Compact one clump" in board_html
            assert "Each click compacts one clump." in board_html
            assert "The last reply is at the working window." in board_html
            assert "GPT-4o mini" in board_html
            assert "~x-ai/grok-latest" in board_html
            assert "1 full clump can run." in board_html
            missing = await client.get("/c/999/compact")
            assert missing.status_code == 404

            app.cfg.models[0].working_tokens = 10000
            under = await client.get(f"/c/{ready.id}/compact")
            assert under.status_code == 200
            under_html = await under.get_data(as_text=True)
            assert 'id="compact-start"' in under_html
            assert ">Compact</a>" not in await page(ready.id)
            app.cfg.models[0].working_tokens = 40

            short, _ = _measured_log(9, 40)
            assert ">Compact</a>" not in await page(short.id)
            short_board = await client.get(f"/c/{short.id}/compact")
            short_html = await short_board.get_data(as_text=True)
            assert 'id="compact-start"' not in short_html
            assert "No full clump is ready, so this page has nothing to run." in short_html

            done, reply_ids = _measured_log(10, 40)
            for reply_id in reply_ids[:-1]:
                dbmod.db().c_set_compact.perform("null", reply_id)
            dbmod.db().c_set_compact.perform("OBJECT", reply_ids[-1])
            assert "/do-compact" not in await page(done.id)

            app.cfg.models[0].working_tokens = None
            assert "/do-compact" not in await page(ready.id)


def _message_rows(conversation_id):
    dbmod.db().q_messages.perform(conversation_id)
    return {row.id: row for row in dbmod.db().q_messages.fetchall()}


async def test_do_compact():
    """One POST compacts one clump. A bad reply and a second tab write nothing."""
    replies = []
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        reply = replies.pop(0)
        return httpx.Response(200, json={
            "model": "m",
            "choices": [{"message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 99},
        })

    with tempfile.TemporaryDirectory() as tmp:
        prompts_dir = Path(tmp) / "prompts"
        prompts_dir.mkdir()
        (prompts_dir / "helpful.md").write_text("---\ntitle: Helpful\n---\n\nBe helpful.\n")
        (prompts_dir / "_compress.md").write_text(
            "---\ntitle: Compress\n---\n\nYou compact one block.\n"
        )
        app = make_app(Path(tmp) / "chats.db", httpx.MockTransport(handler), prompts_dir)
        app.cfg.compaction.raw_messages = 0
        app.cfg.compaction.opening_assistants = 2
        app.cfg.compaction.clump_assistants = 2
        async with app.test_client() as client:
            missing = await client.post("/do-compact", form={"conversation_id": 999})
            assert missing.status_code == 404

            short = Conversation.create("Short", "Helpful", "Be helpful.")
            _insert(short.id, "user", "u1")
            _insert(short.id, "assistant", "a1", "m", 7)
            waiting = await client.post("/do-compact", form={"conversation_id": short.id})
            assert waiting.status_code == 200
            assert await waiting.get_json() == {"reason": "nothing waiting"}
            assert seen == []

            conv = Conversation.create("Chat", "Helpful", "Be helpful.")
            ids = []
            for n in range(1, 5):
                ids.append(_insert(conv.id, "user", f"u{n}"))
                ids.append(_insert(conv.id, "assistant", f"a{n}", "m", 7 if n == 1 else None))
            reply_ids = ids[1::2]
            first_text = "  " + _record() + "\n"
            second_text = _record(clock="the next day")
            replies.extend([first_text, second_text])

            opened = await client.post("/do-compact", form={"conversation_id": conv.id})
            assert opened.status_code == 200
            opened_body = await opened.get_json()
            assert opened_body["record_id"] == reply_ids[1]
            assert opened_body["folded"] == 2
            assert opened_body["remaining"] == 1
            assert opened_body["duration"] >= 0
            delta = pages._tokens(len("a1") + len("a2") - len(first_text))
            if delta < 0:
                assert opened_body["saved"] == f"About {pages._n(-delta)} more tokens"
            else:
                assert opened_body["saved"] == f"About {pages._n(delta)} fewer tokens"
            request = seen[0]
            assert request["model"] == "~x-ai/grok-latest"
            assert request["response_format"] == {"type": "json_object"}
            assert request["messages"][0] == {"role": "system", "content": "You compact one block."}
            user_body = json.loads(request["messages"][1]["content"])
            assert "previous_record" not in user_body
            assert user_body["exchanges"] == [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "a2"},
            ]
            stored = _message_rows(conv.id)
            assert stored[reply_ids[0]].compact == "null"
            assert stored[reply_ids[1]].compact == first_text
            assert stored[reply_ids[0]].prompt_tokens == 7
            assert stored[reply_ids[1]].prompt_tokens is None
            assert stored[reply_ids[0]].content == "a1"
            assert stored[ids[0]].compact is None

            continued = await client.post("/do-compact", form={"conversation_id": conv.id})
            assert continued.status_code == 200
            continued_body = await continued.get_json()
            assert continued_body["record_id"] == reply_ids[3]
            assert continued_body["folded"] == 2
            assert continued_body["remaining"] == 0
            later = json.loads(seen[1]["messages"][1]["content"])
            assert later["previous_record"]["clock"] == "evening"
            assert list(later) == ["previous_record", "exchanges"]
            assert later["exchanges"][0] == {"role": "user", "content": "u3"}
            stored = _message_rows(conv.id)
            assert stored[reply_ids[2]].compact == "null"
            assert stored[reply_ids[3]].compact == second_text
            assert stored[reply_ids[0]].prompt_tokens == 7

            bad = Conversation.create("Bad", "Helpful", "Be helpful.")
            _insert(bad.id, "user", "u1")
            bad_first = _insert(bad.id, "assistant", "a1", "m", 7)
            _insert(bad.id, "user", "u2")
            bad_record = _insert(bad.id, "assistant", "a2", "m")
            replies.append("nope")
            rejected = await client.post("/do-compact", form={"conversation_id": bad.id})
            assert rejected.status_code == 200
            assert await rejected.get_json() == {"record_id": bad_record, "reason": "not JSON"}
            bad_rows = _message_rows(bad.id)
            assert bad_rows[bad_first].compact is None
            assert bad_rows[bad_record].compact is None
            assert bad_rows[bad_first].prompt_tokens == 7

            held = Conversation.create("Held", "Helpful", "Be helpful.")
            _insert(held.id, "user", "u1")
            _insert(held.id, "assistant", "a1", "m")
            _insert(held.id, "user", "u2")
            _insert(held.id, "assistant", "a2", "m")
            calls = len(seen)
            app.compacting.add(held.id)
            busy = await client.post("/do-compact", form={"conversation_id": held.id})
            assert busy.status_code == 409
            assert await busy.get_json() == {"reason": "already running"}
            assert len(seen) == calls
            for row in _message_rows(held.id).values():
                assert row.compact is None


async def test_edit():
    """A pencil forks the edited user text and sends it. A failure leaves no child."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if body["messages"][-1]["content"] == "fail":
            return httpx.Response(500, text="nope")
        return httpx.Response(200, json={
            "model": body["model"],
            "choices": [{"message": {"role": "assistant", "content": "new reply"}}],
            "usage": {"prompt_tokens": 11},
        })

    with tempfile.TemporaryDirectory() as tmp:
        prompts_dir = Path(tmp) / "prompts"
        prompts_dir.mkdir()
        (prompts_dir / "helpful.md").write_text("---\ntitle: Helpful\n---\n\nBe helpful.\n")
        (prompts_dir / "terse.md").write_text("---\ntitle: Terse\n---\n\nBe brief.\n")
        app = make_app(Path(tmp) / "chats.db", httpx.MockTransport(handler), prompts_dir)
        async with app.test_client() as client:
            conv = Conversation.create("Chat", "Helpful", "Be helpful.")
            first = _insert(conv.id, "user", "one")
            kept = _insert(conv.id, "assistant", "two", "openai/gpt-4o-mini")
            edited = _insert(conv.id, "user", "three")
            _insert(conv.id, "assistant", "four", "openai/gpt-4o-mini")
            page = await client.get(f"/c/{conv.id}")
            html = await page.get_data(as_text=True)
            assert 'action="/do-edit"' in html
            assert "Prior prompt" in html
            assert 'value="terse"' in html
            assert "Edit this message as a new conversation?" in html

            empty = await client.post("/do-edit", form={
                "conversation_id": str(conv.id),
                "message_id": str(edited),
                "model": "openai/gpt-4o-mini",
                "prompt_name": "prior",
                "text": "  ",
            }, follow_redirects=True)
            assert "Write a message first." in await empty.get_data(as_text=True)
            assert seen == []

            middle = await client.post("/do-edit", form={
                "conversation_id": str(conv.id),
                "message_id": str(edited),
                "model": "openai/gpt-4o-mini",
                "prompt_name": "prior",
                "text": "replacement",
            })
            assert middle.status_code == 303
            child = dbmod.db().q_conversation.first_row(2)
            assert child.parent_id == conv.id
            assert child.fork_message_id == kept
            assert child.prompt_name == "Helpful"
            assert child.prompt_text == "Be helpful."
            assert child.title == "Chat · edit"
            child_rows = list(_message_rows(2).values())
            assert [(row.role, row.content) for row in child_rows] == [
                ("user", "replacement"),
                ("assistant", "new reply"),
            ]
            assert middle.headers["Location"] == f"/c/2?at={child_rows[0].id}"
            assert seen[0]["messages"] == [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "two"},
                {"role": "user", "content": "replacement"},
            ]
            parent_html = await (await client.get(f"/c/{conv.id}")).get_data(as_text=True)
            assert "three" in parent_html
            assert "four" in parent_html
            assert "replacement" not in parent_html
            child_log = [(row.role, row.content) for row in Conversation.load(2).display_messages()]
            assert child_log == [
                ("user", "one"),
                ("assistant", "two"),
                ("user", "replacement"),
                ("assistant", "new reply"),
            ]

            opening = await client.post("/do-edit", form={
                "conversation_id": str(conv.id),
                "message_id": str(first),
                "model": "openai/gpt-4o",
                "prompt_name": "terse",
                "text": "fresh start",
            })
            assert opening.status_code == 303
            fresh = dbmod.db().q_conversation.first_row(3)
            assert fresh.parent_id == conv.id
            assert fresh.fork_message_id is None
            assert fresh.prompt_name == "Terse"
            assert fresh.prompt_text == "Be brief."
            assert seen[1]["messages"] == [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "fresh start"},
            ]
            fresh_log = [(row.role, row.content) for row in Conversation.load(3).display_messages()]
            assert fresh_log == [
                ("user", "fresh start"),
                ("assistant", "new reply"),
            ]

            dbmod.db().q_conversations.perform()
            before = [row.id for row in dbmod.db().q_conversations.fetchall()]
            failed = await client.post("/do-edit", form={
                "conversation_id": str(conv.id),
                "message_id": str(edited),
                "model": "openai/gpt-4o-mini",
                "prompt_name": "prior",
                "text": "fail",
            }, follow_redirects=True)
            failed_html = await failed.get_data(as_text=True)
            assert "OpenRouter" in failed_html
            dbmod.db().q_conversations.perform()
            after = [row.id for row in dbmod.db().q_conversations.fetchall()]
            assert after == before


async def test_tweak():
    """A tweak is a second system message. The stored prompt stays locked."""
    capture = Capture()
    with tempfile.TemporaryDirectory() as tmp:
        prompts_dir = Path(tmp) / "prompts"
        prompts_dir.mkdir()
        (prompts_dir / "helpful.md").write_text("---\ntitle: Helpful\n---\n\nBe helpful.\n")
        (prompts_dir / "terse.md").write_text("---\ntitle: Terse\n---\n\nBe brief.\n")
        (prompts_dir / "_extract.md").write_text("---\ntitle: Extract\n---\n\nExtract only the named person.\n")
        (prompts_dir / "_compress.md").write_text("---\ntitle: Compress\n---\n\nCompact.\n")
        app = make_app(Path(tmp) / "chats.db", httpx.MockTransport(capture.handler), prompts_dir)
        async with app.test_client() as client:
            created = await client.post("/do-create-conversation", form={
                "title": "Chat",
                "prompt_name": "helpful",
            })
            assert created.status_code == 303
            page = await (await client.get("/c/1")).get_data(as_text=True)
            assert 'title="No tweak."' in page
            assert "link-secondary" in page
            assert 'action="/do-tweak"' in page

            saved = await client.post("/do-tweak", form={
                "conversation_id": "1",
                "tweak": "  Stop the tic.  ",
            })
            assert saved.status_code == 303
            assert app.tweaks[1] == "Stop the tic."
            page = await (await client.get("/c/1")).get_data(as_text=True)
            assert 'title="Stop the tic."' in page
            assert "link-body" in page
            assert "Be helpful." in page

            sent = await client.post("/do-send", form={
                "conversation_id": "1",
                "model": "openai/gpt-4o-mini",
                "text": "hello",
            })
            assert sent.status_code == 303
            assert capture.body["messages"] == [
                {"role": "system", "content": "Be helpful."},
                {"role": "system", "content": "Stop the tic."},
                {"role": "user", "content": "hello"},
            ]
            assert dbmod.db().q_conversation.first_row(1).prompt_text == "Be helpful."

            extracted = await client.post("/do-extract", form={
                "conversation_id": "1",
                "character": "Alice",
            })
            assert extracted.status_code == 200
            assert len(capture.body["messages"]) == 2
            assert "Stop the tic." not in capture.body["messages"][1]["content"]

            forked = await client.post("/do-fork-prompt", form={
                "conversation_id": "1",
                "prompt_name": "terse",
            })
            assert forked.status_code == 303
            assert forked.headers["Location"] == "/c/2"
            assert app.tweaks[2] == "Stop the tic."
            child = await (await client.get("/c/2")).get_data(as_text=True)
            assert 'title="Stop the tic."' in child
            assert "Be brief." in child

            cleared = await client.post("/do-tweak", form={
                "conversation_id": "1",
                "tweak": "   ",
            })
            assert cleared.status_code == 303
            assert 1 not in app.tweaks
            assert app.tweaks[2] == "Stop the tic."
            parent = await (await client.get("/c/1")).get_data(as_text=True)
            assert 'title="No tweak."' in parent


def main():
    test_validate()
    test_load_prompts()
    test_collectors()
    test_clumps()
    test_clump_request()
    test_accept_record()
    test_compaction_report()
    asyncio.run(test_json_object())
    asyncio.run(test_flow())
    asyncio.run(test_compaction_button())
    asyncio.run(test_do_compact())
    asyncio.run(test_edit())
    asyncio.run(test_tweak())
    print("ok")


if __name__ == "__main__":
    main()
