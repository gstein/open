"""The chat pages: send, extract, fork, edit and tweak."""

from __future__ import annotations

import json

import httpx

from chatter import db as dbmod
from chatter import openrouter
from chatter.conversation import Conversation
from tests.support import Capture
from tests.support import cfg
from tests.support import insert_message
from tests.support import make_app
from tests.support import message_rows


async def test_flow(tmp_path, prompts_dir):
    capture = Capture()
    path = tmp_path / "chats.db"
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
        (prompts_dir / "helpful.md").write_text("---\ntitle: Helpful\n---\n\nREWRITTEN PROMPT THAT MUST NOT BE SENT\n")
        sent = await client.post("/c/1/do-send", form={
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

        extracted = await client.post("/c/1/do-extract", form={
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

        again = await client.post("/c/1/do-send", form={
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

        unknown = await client.post("/c/1/do-send", form={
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

        forked = await client.post("/c/1/do-fork", form={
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

        later = await client.post("/c/1/do-send", form={
            "model": "openai/gpt-4o-mini",
            "text": "only on the parent",
        })
        assert later.status_code == 303
        child_again = await client.get("/c/2")
        child_again_html = await child_again.get_data(as_text=True)
        assert "only on the parent" not in child_again_html

        on_child = await client.post("/c/2/do-send", form={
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

        regen = await client.post("/c/1/do-regenerate", form={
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
        assert 'action="/c/3/do-regenerate"' in regen_html
        assert '<script src="/static/conversation.js"></script>' in regen_html

        missing_reply = await client.post("/c/1/do-regenerate", form={
            "message_id": "1",
            "model": "openai/gpt-4o-mini",
        }, follow_redirects=True)
        missing_html = await missing_reply.get_data(as_text=True)
        assert "not in this conversation" in missing_html

        blocked = await client.post("/c/1/do-delete", form={}, follow_redirects=True)
        blocked_html = await blocked.get_data(as_text=True)
        assert "Delete the fork first" in blocked_html
        assert dbmod.db().q_conversation.first_row(1) is not None

        drop_child = await client.post("/c/2/do-delete", form={})
        assert drop_child.status_code == 303
        assert dbmod.db().q_conversation.first_row(2) is None
        drop_regen = await client.post("/c/3/do-delete", form={})
        assert drop_regen.status_code == 303
        assert dbmod.db().q_conversation.first_row(3) is None

        deleted = await client.post("/c/1/do-delete", form={})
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


async def test_transport_failure():
    """An empty transport error still names its class, in the flash and the log."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("") from TimeoutError()

    try:
        await openrouter.complete(
            cfg(), "m", [{"role": "user", "content": "hi"}],
            transport=httpx.MockTransport(handler),
        )
    except openrouter.OpenRouterError as e:
        assert str(e) == "OpenRouter request failed: ConnectTimeout from TimeoutError"
    else:
        raise AssertionError("a transport failure should raise")


async def test_no_text():
    """A null content names the finish reason and where the text went."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "model": "m",
            "choices": [{
                "finish_reason": "stop",
                "native_finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "reasoning": "kept out of the flash",
                },
            }],
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 4,
                "completion_tokens_details": {"reasoning_tokens": 4},
            },
        })

    try:
        await openrouter.complete(
            cfg(), "m", [{"role": "user", "content": "hi"}],
            transport=httpx.MockTransport(handler),
        )
    except openrouter.OpenRouterError as e:
        text = str(e)
        assert text == (
            "OpenRouter returned no text: content is null, model=m, "
            "finish_reason=stop, message has reasoning, reasoning_tokens=4"
        )
        assert "kept out of the flash" not in text
    else:
        raise AssertionError("null content should raise")


async def test_edit(tmp_path, prompts_dir):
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

    app = make_app(tmp_path / "chats.db", httpx.MockTransport(handler), prompts_dir)
    async with app.test_client() as client:
        conv = Conversation.create("Chat", "Helpful", "Be helpful.")
        first = insert_message(conv.id, "user", "one")
        kept = insert_message(conv.id, "assistant", "two", "openai/gpt-4o-mini")
        edited = insert_message(conv.id, "user", "three")
        insert_message(conv.id, "assistant", "four", "openai/gpt-4o-mini")
        page = await client.get(f"/c/{conv.id}")
        html = await page.get_data(as_text=True)
        assert f'action="/c/{conv.id}/do-edit"' in html
        assert "Prior prompt" in html
        assert 'value="terse"' in html
        assert '<script src="/static/conversation.js"></script>' in html

        empty = await client.post(f"/c/{conv.id}/do-edit", form={
            "message_id": str(edited),
            "model": "openai/gpt-4o-mini",
            "prompt_name": "prior",
            "text": "  ",
        }, follow_redirects=True)
        assert "Write a message first." in await empty.get_data(as_text=True)
        assert seen == []

        middle = await client.post(f"/c/{conv.id}/do-edit", form={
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
        child_rows = list(message_rows(2).values())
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

        opening = await client.post(f"/c/{conv.id}/do-edit", form={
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
        failed = await client.post(f"/c/{conv.id}/do-edit", form={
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


async def test_fork(tmp_path, prompts_dir):
    """The fork modal's cases: duplicate, fork at a reply, fork at a user line."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if body["messages"][-1]["content"] == "fail":
            return httpx.Response(500, text="nope")
        return httpx.Response(200, json={
            "model": body["model"],
            "choices": [{"message": {"role": "assistant", "content": "forked reply"}}],
            "usage": {"prompt_tokens": 13},
        })

    def log(conversation_id):
        return [row.content for row in Conversation.load(conversation_id).display_messages()]

    def child_of(response, focus):
        assert response.status_code == 303
        location = response.headers["Location"]
        assert location.endswith(f"?at={focus}")
        return int(location.split("/c/")[1].split("?")[0])

    app = make_app(tmp_path / "chats.db", httpx.MockTransport(handler), prompts_dir)
    async with app.test_client() as client:
        conv = Conversation.create("Chat", "Helpful", "Be helpful.", tweak="Stay dry.")
        one = insert_message(conv.id, "user", "one")
        _ = insert_message(conv.id, "assistant", "two", "openai/gpt-4o-mini")
        three = insert_message(conv.id, "user", "three")
        four = insert_message(conv.id, "assistant", "four", "openai/gpt-4o-mini")
        fail = insert_message(conv.id, "user", "fail")
        omega = insert_message(conv.id, "assistant", "omega", "openai/gpt-4o-mini")

        page = await (await client.get(f"/c/{conv.id}")).get_data(as_text=True)
        assert f'action="/c/{conv.id}/do-fork"' in page
        assert 'id="tool-fork"' not in page
        assert "Duplicate this conversation" in page
        assert "Keep Helpful" in page
        assert f'data-message="{three}" data-role="user"' in page
        assert f'data-message="{four}" data-role="assistant"' in page

        # Duplicate under the same prompt: the whole log, the tweak kept, nothing sent.
        dup = await client.post(f"/c/{conv.id}/do-fork", form={"prompt_name": "prior"})
        assert dup.status_code == 303
        dup_id = int(dup.headers["Location"].rsplit("/", 1)[1])
        dup_row = dbmod.db().q_conversation.first_row(dup_id)
        assert dup_row.fork_message_id == omega
        assert dup_row.title == "Chat · fork"
        assert dup_row.prompt_text == "Be helpful."
        assert dup_row.tweak == "Stay dry."
        assert log(dup_id) == ["one", "two", "three", "four", "fail", "omega"]
        assert seen == []

        # Fork at a reply: cut there, nothing sent, and the child's page says
        # the model for the first new turn is chosen below.
        at_reply = await client.post(f"/c/{conv.id}/do-fork", form={
            "prompt_name": "terse",
            "message_id": str(four),
        })
        reply_child = child_of(at_reply, four)
        reply_row = dbmod.db().q_conversation.first_row(reply_child)
        assert reply_row.fork_message_id == four
        assert reply_row.title == "Chat · Terse"
        assert reply_row.prompt_text == "Be brief."
        assert reply_row.tweak is None
        assert log(reply_child) == ["one", "two", "three", "four"]
        child_page = await (await client.get(at_reply.headers["Location"])).get_data(as_text=True)
        assert "alert-info" in child_page
        assert f"Forked from #{conv.id} at message {four}." in child_page
        assert "The model for the first new turn is chosen below." in child_page
        assert seen == []

        # Fork at a user line: the chosen model writes the reply now, under
        # the chosen prompt, and a new prompt drops the tweak from the request.
        at_user = await client.post(f"/c/{conv.id}/do-fork", form={
            "prompt_name": "terse",
            "message_id": str(three),
            "model": "openai/gpt-4o",
        })
        user_child = child_of(at_user, three)
        user_row = dbmod.db().q_conversation.first_row(user_child)
        assert user_row.fork_message_id == three
        assert user_row.tweak is None
        assert len(seen) == 1
        assert seen[0]["model"] == "openai/gpt-4o"
        assert seen[0]["messages"] == [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
        ]
        assert log(user_child) == ["one", "two", "three", "forked reply"]
        written = list(Conversation.load(user_child).display_messages())[-1]
        assert written.conversation_id == user_child
        assert written.model == "openai/gpt-4o"
        assert written.prompt_tokens == 13

        # Keeping the prompt keeps the tweak, in the row and in the request.
        kept = await client.post(f"/c/{conv.id}/do-fork", form={
            "prompt_name": "prior",
            "message_id": str(three),
            "model": "openai/gpt-4o-mini",
        })
        kept_child = child_of(kept, three)
        assert dbmod.db().q_conversation.first_row(kept_child).tweak == "Stay dry."
        assert seen[1]["messages"] == [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "system", "content": "Stay dry."},
            {"role": "user", "content": "three"},
        ]

        # A failed call leaves the fork standing, with a warning on its page.
        failed = await client.post(f"/c/{conv.id}/do-fork", form={
            "prompt_name": "prior",
            "message_id": str(fail),
            "model": "openai/gpt-4o-mini",
        })
        failed_child = child_of(failed, fail)
        assert log(failed_child) == ["one", "two", "three", "four", "fail"]
        failed_page = await (await client.get(failed.headers["Location"])).get_data(as_text=True)
        assert "alert-warning" in failed_page
        assert "Forked, but the reply was not written:" in failed_page

        # A message not in this log, and an unknown model, make no conversation.
        dbmod.db().q_conversations.perform()
        before = len(dbmod.db().q_conversations.fetchall())
        missing = await client.post(f"/c/{conv.id}/do-fork", form={
            "prompt_name": "prior",
            "message_id": str(omega + 1),
        }, follow_redirects=True)
        assert "not in this conversation" in await missing.get_data(as_text=True)
        no_model = await client.post(f"/c/{conv.id}/do-fork", form={
            "prompt_name": "prior",
            "message_id": str(one),
            "model": "nope/nope",
        }, follow_redirects=True)
        assert "Unknown model" in await no_model.get_data(as_text=True)
        dbmod.db().q_conversations.perform()
        assert len(dbmod.db().q_conversations.fetchall()) == before
        assert len(seen) == 3


async def test_tweak(tmp_path, prompts_dir):
    """A tweak is a second system message. The stored prompt stays locked."""
    capture = Capture()
    app = make_app(tmp_path / "chats.db", httpx.MockTransport(capture.handler), prompts_dir)
    async with app.test_client() as client:
        created = await client.post("/do-create-conversation", form={
            "title": "Chat",
            "prompt_name": "helpful",
        })
        assert created.status_code == 303
        page = await (await client.get("/c/1")).get_data(as_text=True)
        assert 'title="No tweak."' in page
        assert "link-secondary" in page
        assert 'action="/c/1/do-tweak"' in page

        saved = await client.post("/c/1/do-tweak", form={
            "tweak": "  Stop the tic.  ",
        })
        assert saved.status_code == 303
        assert dbmod.db().q_conversation.first_row(1).tweak == "Stop the tic."
        page = await (await client.get("/c/1")).get_data(as_text=True)
        assert 'title="Stop the tic."' in page
        assert "link-body" in page
        assert "Be helpful." in page

        sent = await client.post("/c/1/do-send", form={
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

        extracted = await client.post("/c/1/do-extract", form={
            "character": "Alice",
        })
        assert extracted.status_code == 200
        assert len(capture.body["messages"]) == 2
        assert "Stop the tic." not in capture.body["messages"][1]["content"]

        forked = await client.post("/c/1/do-fork", form={
            "prompt_name": "terse",
        })
        assert forked.status_code == 303
        assert forked.headers["Location"] == "/c/2"
        # A new prompt is taken to have folded the tweak in.
        assert dbmod.db().q_conversation.first_row(2).tweak is None
        child = await (await client.get("/c/2")).get_data(as_text=True)
        assert 'title="No tweak."' in child
        assert "Be brief." in child

        # An edit that keeps the prompt keeps the tweak, in the row and
        # in the request for the edited turn.
        kept = await client.post("/c/1/do-edit", form={
            "message_id": "1",
            "text": "hello again",
            "model": "openai/gpt-4o-mini",
            "prompt_name": "prior",
        })
        assert kept.status_code == 303
        assert kept.headers["Location"].startswith("/c/3?at=")
        assert dbmod.db().q_conversation.first_row(3).tweak == "Stop the tic."
        assert capture.body["messages"] == [
            {"role": "system", "content": "Be helpful."},
            {"role": "system", "content": "Stop the tic."},
            {"role": "user", "content": "hello again"},
        ]

        # An edit onto a new prompt drops it from both.
        dropped = await client.post("/c/1/do-edit", form={
            "message_id": "1",
            "text": "hello anew",
            "model": "openai/gpt-4o-mini",
            "prompt_name": "terse",
        })
        assert dropped.status_code == 303
        assert dbmod.db().q_conversation.first_row(4).tweak is None
        assert capture.body["messages"] == [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hello anew"},
        ]

        cleared = await client.post("/c/1/do-tweak", form={
            "tweak": "   ",
        })
        assert cleared.status_code == 303
        assert dbmod.db().q_conversation.first_row(1).tweak is None
        assert dbmod.db().q_conversation.first_row(3).tweak == "Stop the tic."
        parent = await (await client.get("/c/1")).get_data(as_text=True)
        assert 'title="No tweak."' in parent
