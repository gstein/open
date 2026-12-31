"""The compaction page: report, budget, runs and review."""

from __future__ import annotations

import json

import httpx
from box import Box

from chatter import budget
from chatter import compact_page
from chatter import health
from chatter import review
from chatter.conversation import Conversation
from tests.support import insert_message
from tests.support import l1_json
from tests.support import l2_json
from tests.support import make_app
from tests.support import measured_log
from tests.support import message_rows
from tests.support import prompt_text_row
from tests.support import store_digest
from tests.support import stored_digests


def test_budget():
    """Three bars from a report: now, after the ready L1, then the ready L2."""
    digests = [Box(folded_chars=1000, text_chars=500)] * 5 + [Box(folded_chars=1000, text_chars=200)] * 20
    report = Box(
        prompt_chars=400,
        l2_sent_chars=800,
        l1_sent_chars=2000,
        before_user_chars=600,
        before_raw_chars=4000,
        tail_chars=1200,
        l1_digests=digests,
        l1_remaining=2,
        ready_chars=3000,
        l2_remaining=1,
        l2_available_chars=1500,
        l2_available_l1_chars=1200,
        l2_available_user_chars=300,
        l2_folded_chars=4000,
    )
    recent = budget.recent_ratio(report)
    assert recent.count == 20 and recent.ratio == 0.2
    assert budget.l2_ratio(report) == 0.2
    plan = budget.budget(report, 4)
    assert [bar.label for bar in plan.bars] == ["Now", "After 2 ready L1", "Then 1 ready L2"]
    assert plan.next_send == (400 + 800 + 2000 + 600 + 4000 + 1200) // 4
    after_l1 = plan.bars[1].chars
    assert after_l1.raw == 1000 and after_l1.l1 == 2600
    after_l2 = plan.bars[2].chars
    assert after_l2.l1 == 1400 and after_l2.user == 300 and after_l2.l2 == 1100
    assert plan.bars[0].chars.raw == 4000, "the now bar is not changed by a forecast"
    chart = budget.layout(plan, 3000, 4)
    assert chart.marker.label == "threshold 3,000"
    assert len(chart.bars) == 3 and len(chart.bars[0].pieces) == 6
    assert chart.bars[0].pieces[2].css == "c-l1"
    assert chart.ticks[0].label == "0k"
    assert chart.bars[0].total == f"~{plan.next_send:,}"

    nothing = Box(report, l1_digests=[], l1_remaining=0, l2_remaining=0, l2_folded_chars=0)
    bare = budget.budget(nothing, 4)
    assert [bar.label for bar in bare.bars] == ["Now"]
    assert bare.recent is None and bare.l2_ratio is None
    assert budget.layout(bare, None, 4).marker is None


def test_compaction_report(db):
    """Dashboard counts follow the gather rules and the L1 range rules."""
    conv = Conversation.create("Chat", "Helpful", "P")
    uu = insert_message(conv.id, "user", "UU")
    first = insert_message(conv.id, "assistant", "AAAA", "m")
    insert_message(conv.id, "user", "U")
    insert_message(conv.id, "assistant", "BB", "m", 10)

    report = compact_page.compaction_report(conv, 2, 1, 1)
    assert report.measured == 10
    assert report.sent_before_measured == 1 + 2 + 4 + 1
    assert report.gathered_chars == 1 + 2 + 4 + 1 + 2
    assert report.raw_messages == 5
    assert report.raw_chars == 1 + 2 + 4 + 1 + 2
    assert report.l1_applied_chars == report.gathered_chars
    assert report.replies_outside == 1
    assert report.state == "ready"
    assert report.next_kind == "opening"
    assert report.l1_remaining == 1
    assert report.next_anchor_id == first
    assert conv.next_l1_range(2, 1, 1).anchor_id == first

    store_digest(1, uu, first, "RR")
    done = compact_page.compaction_report(conv, 2, 1, 1)
    assert done.state == "done"
    assert done.gathered_chars == 1 + 2 + 2 + 1 + 2
    # The cascade: raw, then the record in place of its reply, then no
    # L2 to apply, so the last two lines agree.
    assert done.raw_messages == 5
    assert done.raw_chars == 10
    assert done.l1_applied_messages == 5
    assert done.l1_applied_chars == 8
    assert done.l1_applied_chars == done.gathered_chars
    # The measured reply's request, rebuilt: the tail of two holds the
    # record's reply as written, so the record is not applied there.
    assert done.sent_before_measured == 1 + 2 + 4 + 1
    assert done.before_user_lines == 1
    assert done.before_user_chars == 2
    assert done.before_raw_messages == 0
    assert done.l1_sent == 1
    assert done.tail_messages == 2
    assert done.tail_chars == 1 + 2
    assert done.gathered_messages == 5
    assert done.l1_sent_chars == 2
    assert done.l1_count == 1
    assert done.l1_folded_chars == 4
    assert done.l1_chars == 2
    assert done.l1_digests[0].folded == 1
    assert conv.next_l1_range(2, 1, 1) is None

    short = Conversation.create("Short", "Helpful", "P")
    insert_message(short.id, "user", "U")
    insert_message(short.id, "assistant", "AA", "m", 4)
    assert compact_page.compaction_report(short, 0, 2, 2).state == "short"
    assert compact_page.compaction_report(short, 0, 2, 2).short_by == 1

    # A raw reply older than the newest record is sent as written and
    # is not offered again. The table cannot produce this; a report must
    # still add up.
    older = Conversation.create("Older", "Helpful", "P")
    insert_message(older.id, "user", "U")
    insert_message(older.id, "assistant", "AA", "m")
    older_user = insert_message(older.id, "user", "U")
    later = insert_message(older.id, "assistant", "BB", "m")
    store_digest(1, older_user, later, "RR")
    older_report = compact_page.compaction_report(older, 0, 2, 2)
    assert older_report.state == "done"
    assert older_report.before_raw_messages == 1
    assert older_report.l1_sent == 1
    assert older_report.gathered_messages == 1 + 2 + 1 + 1
    assert older.next_l1_range(0, 2, 2) is None

    wide = Conversation.create("Wide", "Helpful", "P")
    ids = []
    for text in ("AA", "BBB", "CC", "DDDD"):
        insert_message(wide.id, "user", "U")
        ids.append(insert_message(wide.id, "assistant", text, "m"))
    insert_message(wide.id, "assistant", "tail", "m", 8)
    wide_report = compact_page.compaction_report(wide, 1, 2, 2)
    assert wide_report.state == "ready"
    assert wide_report.l1_remaining == 2
    assert wide_report.ready_chars == 2 + 3 + 2 + 4
    assert wide_report.short_replies == 0
    assert wide_report.next_anchor_id == ids[1]
    store_digest(1, ids[0] - 1, ids[1], "OBJ")
    later_report = compact_page.compaction_report(wide, 1, 2, 2)
    assert later_report.state == "ready"
    assert later_report.next_kind == "continuation"
    assert later_report.l1_count == 1
    assert later_report.l1_folded == 2
    assert later_report.replies_outside == 4
    assert later_report.l1_folded_chars == 2 + 3
    assert later_report.l1_digests[0].folded == 2
    assert later_report.l1_digests[0].anchor_id == ids[1]
    assert later_report.l1_remaining == 1
    assert later_report.next_anchor_id == ids[3]
    assert later_report.before_user_lines == 4
    assert later_report.before_user_chars == 4
    assert later_report.before_raw_messages == 2
    assert later_report.before_raw_chars == 2 + 4
    assert later_report.l1_sent == 1
    assert later_report.tail_messages == 1
    assert later_report.tail_chars == 4
    assert later_report.gathered_messages == 9
    assert later_report.gathered_chars == 1 + 4 + 6 + 3 + 4
    assert later_report.raw_messages == 10
    assert later_report.raw_chars == 1 + 4 + (2 + 3 + 2 + 4) + 4
    assert later_report.l1_applied_chars == later_report.gathered_chars
    # The measured reply follows a reply, not a user line, so its
    # request is everything older, with the record applied and the
    # tail of one as written.
    assert later_report.sent_before_measured == 1 + 4 + 3 + (2 + 4)
    assert "rebuilt with today's compactions, is 14 characters" in compact_page.observed_line(later_report)
    assert "1.8 characters per token" in compact_page.observed_line(later_report)


async def test_compaction_button(tmp_path, prompts_dir):
    """The header button appears only when a range is ready at the threshold."""
    app = make_app(
        tmp_path / "chats.db",
        httpx.MockTransport(lambda request: httpx.Response(500)),
        prompts_dir,
    )
    app.cfg.models[0].compact_threshold = 40

    async def page(conversation_id):
        response = await client.get(f"/c/{conversation_id}")
        assert response.status_code == 200
        return await response.get_data(as_text=True)

    async with app.test_client() as client:
        low, _ = measured_log(10, 39)
        low_html = await page(low.id)
        assert "/do-compact" not in low_html
        assert f'href="/c/{low.id}/compact"' in low_html
        assert ">Compact</a>" not in low_html

        ready, ready_ids = measured_log(10, 40)
        shown = await page(ready.id)
        assert f'href="/c/{ready.id}/compact"' in shown
        assert ">Compact</a>" in shown
        assert 'action="/do-compact"' not in shown
        assert (
            'title="The last reply used 40 prompt tokens. '
            'The threshold for GPT-4o mini is 40."'
        ) in shown
        board = await client.get(f"/c/{ready.id}/compact")
        assert board.status_code == 200
        board_html = await board.get_data(as_text=True)
        assert "This page does not run a pass." not in board_html
        assert 'id="compact-start"' in board_html
        assert "Compact one L1 range" in board_html
        assert 'id="compact-main"' in board_html
        assert f'data-conversation="{ready.id}"' in board_html
        assert f'data-layer="L1" data-anchor="{ready_ids[-1]}" data-recent=""' in board_html
        assert 'id="compact-live"' in board_html
        assert 'id="compact-failed"' in board_html
        assert 'src="/static/compact.js"' in board_html
        assert "Reload" not in board_html
        script = await client.get("/static/compact.js")
        assert script.status_code == 200
        assert "compact-main" in await script.get_data(as_text=True)
        assert "tokens in the next send" in board_html
        assert "the threshold of 40" in board_html
        assert "Last reply measured 40 prompt tokens." in board_html
        assert 'class="piece c-tail"' in board_html
        assert "Details and settings" in board_html
        assert "GPT-4o mini" in board_html
        assert "~x-ai/grok-latest" in board_html
        assert "1 L1 range is ready." in board_html
        missing = await client.get("/c/999/compact")
        assert missing.status_code == 404

        app.cfg.models[0].compact_threshold = 10000
        under = await client.get(f"/c/{ready.id}/compact")
        assert under.status_code == 200
        under_html = await under.get_data(as_text=True)
        assert 'id="compact-start"' in under_html
        assert ">Compact</a>" not in await page(ready.id)
        app.cfg.models[0].compact_threshold = 40

        short, _ = measured_log(9, 40)
        assert ">Compact</a>" not in await page(short.id)
        short_board = await client.get(f"/c/{short.id}/compact")
        short_html = await short_board.get_data(as_text=True)
        assert 'id="compact-start"' not in short_html
        assert "No range is ready, so this page has nothing to run." in short_html

        done, reply_ids = measured_log(10, 40)
        store_digest(1, reply_ids[0] - 1, reply_ids[-1], "OBJECT")
        assert "/do-compact" not in await page(done.id)

        app.cfg.models[0].compact_threshold = None
        assert "/do-compact" not in await page(ready.id)


async def test_do_compact(tmp_path, prompts_dir):
    """One POST compacts one L1 range. A bad reply and a second tab write nothing."""
    replies = []
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        reply = replies.pop(0)
        return httpx.Response(200, json={
            "model": "m",
            "choices": [{"message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 99, "completion_tokens": 12},
        })

    app = make_app(tmp_path / "chats.db", httpx.MockTransport(handler), prompts_dir)
    app.cfg.compaction.raw_tail = 0
    app.cfg.compaction.l1_opening_replies = 2
    app.cfg.compaction.l1_range_replies = 2
    async with app.test_client() as client:
        missing = await client.post("/do-compact", form={"conversation_id": 999})
        assert missing.status_code == 404

        short = Conversation.create("Short", "Helpful", "Be helpful.")
        insert_message(short.id, "user", "u1")
        insert_message(short.id, "assistant", "a1", "m", 7)
        waiting = await client.post("/do-compact", form={"conversation_id": short.id})
        assert waiting.status_code == 200
        assert await waiting.get_json() == {"reason": "no range is ready"}
        assert seen == []

        conv = Conversation.create("Chat", "Helpful", "Be helpful.")
        ids = []
        for n in range(1, 5):
            ids.append(insert_message(conv.id, "user", f"u{n}"))
            ids.append(insert_message(conv.id, "assistant", f"a{n}", "m", 7 if n == 1 else None))
        reply_ids = ids[1::2]
        first_text = "  " + l1_json() + "\n"
        second_text = l1_json(clock="the next day")
        replies.extend([first_text, second_text])

        opened = await client.post("/do-compact", form={"conversation_id": conv.id})
        assert opened.status_code == 200
        opened_body = await opened.get_json()
        assert opened_body["anchor_id"] == reply_ids[1]
        assert opened_body["folded"] == 2
        assert opened_body["l1_remaining"] == 1
        assert opened_body["l2_remaining"] == 0
        assert opened_body["duration"] >= 0
        delta = compact_page.tokens(len("a1") + len("a2") - len(first_text))
        if delta < 0:
            assert opened_body["saved"] == f"About {compact_page.commas(-delta)} more tokens"
        else:
            assert opened_body["saved"] == f"About {compact_page.commas(delta)} fewer tokens"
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
        rows = message_rows(conv.id)
        assert rows[reply_ids[0]].prompt_tokens == 7
        assert rows[reply_ids[1]].prompt_tokens is None
        assert rows[reply_ids[0]].content == "a1"
        stored = stored_digests(conv.id)
        assert list(stored) == [(1, reply_ids[1])]
        first = stored[1, reply_ids[1]]
        assert first.first_id == ids[0]
        assert first.prior_id is None
        assert first.body == first_text
        assert first.model_requested == "~x-ai/grok-latest"
        assert first.model == "m"
        assert first.prompt_tokens == 99
        assert first.completion_tokens == 12
        assert first.duration_ms >= 0
        assert first.run_in == conv.id
        prompt_row = prompt_text_row(first.prompt_id)
        assert prompt_row.name == "_compact_L1.md"
        assert prompt_row.text == "You compact one block."

        continued = await client.post("/do-compact", form={"conversation_id": conv.id})
        assert continued.status_code == 200
        continued_body = await continued.get_json()
        assert continued_body["anchor_id"] == reply_ids[3]
        assert continued_body["folded"] == 2
        assert continued_body["l1_remaining"] == 0
        later = json.loads(seen[1]["messages"][1]["content"])
        assert later["previous_record"]["clock"] == "evening"
        assert list(later) == ["previous_record", "exchanges"]
        assert later["exchanges"][0] == {"role": "user", "content": "u3"}
        stored = stored_digests(conv.id)
        assert sorted(stored) == [(1, reply_ids[1]), (1, reply_ids[3])]
        second = stored[1, reply_ids[3]]
        assert second.first_id == ids[4]
        assert second.prior_id == first.id
        assert second.body == second_text
        assert second.prompt_id == first.prompt_id
        assert message_rows(conv.id)[reply_ids[0]].prompt_tokens == 7

        bad = Conversation.create("Bad", "Helpful", "Be helpful.")
        insert_message(bad.id, "user", "u1")
        bad_first = insert_message(bad.id, "assistant", "a1", "m", 7)
        insert_message(bad.id, "user", "u2")
        bad_anchor = insert_message(bad.id, "assistant", "a2", "m")
        replies.append("nope")
        rejected = await client.post("/do-compact", form={"conversation_id": bad.id})
        assert rejected.status_code == 200
        assert await rejected.get_json() == {"anchor_id": bad_anchor, "reason": "not JSON"}
        assert stored_digests(bad.id) == {}
        assert message_rows(bad.id)[bad_first].prompt_tokens == 7

        held = Conversation.create("Held", "Helpful", "Be helpful.")
        insert_message(held.id, "user", "u1")
        insert_message(held.id, "assistant", "a1", "m")
        insert_message(held.id, "user", "u2")
        insert_message(held.id, "assistant", "a2", "m")
        calls = len(seen)
        app.compacting.add(held.id)
        busy = await client.post("/do-compact", form={"conversation_id": held.id})
        assert busy.status_code == 409
        assert await busy.get_json() == {"reason": "already running"}
        assert len(seen) == calls
        assert stored_digests(held.id) == {}


async def test_do_l2(tmp_path, prompts_dir):
    """One POST stores one L2. A bad reply and a busy conversation write nothing."""
    replies = []
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        reply = replies.pop(0)
        return httpx.Response(200, json={
            "model": "m",
            "choices": [{"message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 99, "completion_tokens": 12},
        })

    app = make_app(tmp_path / "chats.db", httpx.MockTransport(handler), prompts_dir)
    app.cfg.compaction.raw_tail = 0
    app.cfg.compaction.l2_range_digests = 2
    app.cfg.models[0].compact_threshold = 7
    async with app.test_client() as client:
        missing = await client.post("/do-l2-compact", form={"conversation_id": 999})
        assert missing.status_code == 404

        short = Conversation.create("Short", "Helpful", "Be helpful.")
        short_user = insert_message(short.id, "user", "u1")
        only = insert_message(short.id, "assistant", "a1", "m", 7)
        store_digest(1, short_user, only, l1_json())
        waiting = await client.post("/do-l2-compact", form={"conversation_id": short.id})
        assert waiting.status_code == 200
        assert await waiting.get_json() == {"reason": "no range is ready"}
        assert seen == []

        conv = Conversation.create("Chat", "Helpful", "Be helpful.")
        ids = []
        for n in range(1, 5):
            ids.append(insert_message(conv.id, "user", f"u{n}"))
            ids.append(insert_message(
                conv.id, "assistant", f"a{n}", "openai/gpt-4o-mini", 7 if n == 4 else None,
            ))
        reply_ids = ids[1::2]
        stored_l1 = l1_json()
        for n, reply_id in enumerate(reply_ids):
            store_digest(1, ids[2 * n], reply_id, stored_l1)
        page = await client.get(f"/c/{conv.id}")
        html = await page.get_data(as_text=True)
        assert ">Compact</a>" in html
        assert (
            'title="The last reply used 7 prompt tokens. '
            'The threshold for GPT-4o mini is 7."'
        ) in html
        app.cfg.models[0].compact_threshold = 10000
        assert ">Compact</a>" not in await (await client.get(f"/c/{conv.id}")).get_data(as_text=True)
        board = await client.get(f"/c/{conv.id}/compact")
        board_html = await board.get_data(as_text=True)
        assert 'id="l2-start"' in board_html
        assert "Compact one L2 range" in board_html
        assert "No range is ready, so this page has nothing to run." not in board_html
        assert "Saved at this step" in board_html
        assert "Raw: every message as written" in board_html
        assert "L1 digests applied" in board_html
        assert "L2 digests applied, what we send" in board_html
        assert "Folded into L2 digests, not sent" in board_html
        app.cfg.models[0].compact_threshold = 7

        first_text = "  " + l2_json() + "\n"
        second_text = l2_json(where="hall")
        replies.extend([first_text, second_text])
        opened = await client.post("/do-l2-compact", form={"conversation_id": conv.id})
        assert opened.status_code == 200
        opened_body = await opened.get_json()
        assert opened_body["anchor_id"] == reply_ids[1]
        assert opened_body["l2_remaining"] == 1
        assert opened_body["l1_remaining"] == 0
        assert opened_body["duration"] >= 0
        gross = len("u1") + len("u2") + 2 * len(stored_l1)
        delta = compact_page.tokens(gross - len(first_text))
        assert opened_body["saved"] == compact_page.saved_phrase(delta)
        request = seen[0]
        assert request["model"] == "~x-ai/grok-latest"
        assert request["response_format"] == {"type": "json_object"}
        assert request["messages"][0] == {
            "role": "system", "content": "You compact one range.",
        }
        user_body = json.loads(request["messages"][1]["content"])
        assert "previous_l2" not in user_body
        assert user_body["span"][0] == {"role": "user", "content": "u1"}
        assert user_body["span"][1]["record"]["where"] == "kitchen"
        rows = message_rows(conv.id)
        assert rows[reply_ids[1]].content == "a2"
        assert rows[reply_ids[3]].prompt_tokens == 7
        assert rows[reply_ids[1]].prompt_tokens is None
        stored = stored_digests(conv.id)
        assert (2, reply_ids[0]) not in stored
        first_span = stored[2, reply_ids[1]]
        assert first_span.first_id == ids[0]
        assert first_span.prior_id is None
        assert first_span.body == first_text
        assert first_span.model_requested == "~x-ai/grok-latest"
        assert first_span.model == "m"
        assert first_span.prompt_tokens == 99
        assert first_span.completion_tokens == 12
        assert first_span.run_in == conv.id
        assert prompt_text_row(first_span.prompt_id).name == "_compact_L2.md"
        assert stored[1, reply_ids[1]].body == stored_l1

        continued = await client.post("/do-l2-compact", form={"conversation_id": conv.id})
        assert continued.status_code == 200
        continued_body = await continued.get_json()
        assert continued_body["anchor_id"] == reply_ids[3]
        assert continued_body["l2_remaining"] == 0
        later = json.loads(seen[1]["messages"][1]["content"])
        assert later["previous_l2"]["where"] == "kitchen"
        assert list(later) == ["previous_l2", "span"]
        stored = stored_digests(conv.id)
        second_span = stored[2, reply_ids[3]]
        assert second_span.first_id == ids[4]
        assert second_span.prior_id == first_span.id
        assert second_span.body == second_text
        assert second_span.prompt_id == first_span.prompt_id
        assert stored[2, reply_ids[1]].body == first_text
        assert stored[1, reply_ids[3]].body == stored_l1

        shown = await (await client.get(f"/c/{conv.id}/compact")).get_data(as_text=True)
        assert "L2 digests</summary>" in shown
        assert f">{reply_ids[3]}<" in shown
        assert ">yes<" in shown

        bad = Conversation.create("Bad", "Helpful", "Be helpful.")
        insert_message(bad.id, "user", "u1")
        bad_first = insert_message(bad.id, "assistant", "a1", "m", 7)
        insert_message(bad.id, "user", "u2")
        bad_anchor = insert_message(bad.id, "assistant", "a2", "m")
        store_digest(1, bad_first - 1, bad_first, stored_l1)
        store_digest(1, bad_anchor - 1, bad_anchor, stored_l1)
        replies.append("nope")
        rejected = await client.post("/do-l2-compact", form={"conversation_id": bad.id})
        assert rejected.status_code == 200
        assert await rejected.get_json() == {"anchor_id": bad_anchor, "reason": "not JSON"}
        assert sorted(stored_digests(bad.id)) == [(1, bad_first), (1, bad_anchor)]
        assert message_rows(bad.id)[bad_first].prompt_tokens == 7

        (prompts_dir / "_compact_L2.md").unlink()
        bare = Conversation.create("Bare", "Helpful", "Be helpful.")
        insert_message(bare.id, "user", "u1")
        bare_first = insert_message(bare.id, "assistant", "a1", "m")
        insert_message(bare.id, "user", "u2")
        bare_anchor = insert_message(bare.id, "assistant", "a2", "m")
        store_digest(1, bare_first - 1, bare_first, stored_l1)
        store_digest(1, bare_anchor - 1, bare_anchor, stored_l1)
        calls = len(seen)
        gone = await client.post("/do-l2-compact", form={"conversation_id": bare.id})
        assert gone.status_code == 200
        gone_body = await gone.get_json()
        assert gone_body["anchor_id"] == bare_anchor
        assert "_compact_L2.md" in gone_body["reason"]
        assert len(seen) == calls
        assert (2, bare_anchor) not in stored_digests(bare.id)

        held = Conversation.create("Held", "Helpful", "Be helpful.")
        insert_message(held.id, "user", "u1")
        held_first = insert_message(held.id, "assistant", "a1", "m")
        insert_message(held.id, "user", "u2")
        held_anchor = insert_message(held.id, "assistant", "a2", "m")
        store_digest(1, held_first - 1, held_first, stored_l1)
        store_digest(1, held_anchor - 1, held_anchor, stored_l1)
        app.compacting.add(held.id)
        busy = await client.post("/do-l2-compact", form={"conversation_id": held.id})
        assert busy.status_code == 409
        assert await busy.get_json() == {"reason": "already running"}
        also = await client.post("/do-compact", form={"conversation_id": held.id})
        assert also.status_code == 409
        assert (2, held_anchor) not in stored_digests(held.id)


def test_recent_durations():
    """Durations read m:ss, and the phrase names the last two at one layer."""
    assert compact_page.clock(0) == "0:00"
    assert compact_page.clock(124.0) == "2:04"
    assert compact_page.clock(89.7) == "1:30"
    assert compact_page.clock(3600) == "60:00"
    digests = [
        Box(layer=1, duration_ms=124000),
        Box(layer=2, duration_ms=5000),
        Box(layer=1, duration_ms=None),
        Box(layer=1, duration_ms=89700),
        Box(layer=1, duration_ms=58800),
    ]
    assert compact_page.recent_durations(digests, 1) == "The last 2 took 1:30 and 0:59."
    assert compact_page.recent_durations(digests, 2) == "The last one took 0:05."
    assert compact_page.recent_durations(digests[2:3], 1) == ""
    assert compact_page.recent_durations([], 1) == ""


def test_health():
    """Each L1 digest gets a column with its shares and state; ready ranges and the tail follow."""
    long = json.dumps({"changed": ["one two three four five six seven eight"]})
    same = json.dumps({"changed": ["one two three four five six seven eight nine"]})
    digests = [
        Box(id=1, layer=1, first_id=1, anchor_id=10, prior_id=None, text=long),
        Box(id=2, layer=1, first_id=11, anchor_id=20, prior_id=1, text=same),
        Box(id=3, layer=1, first_id=21, anchor_id=30, prior_id=2, text=long),
        Box(id=4, layer=1, first_id=31, anchor_id=40, prior_id=3, text=long),
        Box(id=5, layer=2, first_id=1, anchor_id=20, prior_id=None, text="{}"),
        Box(id=6, layer=2, first_id=21, anchor_id=40, prior_id=5, text="{}"),
    ]
    report = Box(
        l1_digests=[
            Box(anchor_id=10, folded=5, folded_chars=1000, text_chars=100),
            Box(anchor_id=20, folded=5, folded_chars=1000, text_chars=950),
            Box(anchor_id=30, folded=5, folded_chars=0, text_chars=100),
            Box(anchor_id=40, folded=5, folded_chars=1000, text_chars=100),
        ],
        l2_digests=[Box(anchor_id=20, in_tail=False), Box(anchor_id=40, in_tail=True)],
        l2_remaining=0,
        l1_remaining=2,
        tail_messages=30,
    )
    cols = health.columns(report, digests, 10)
    assert [column.kind for column in cols] == ["digest"] * 4 + ["ready"] * 2 + ["tail"]
    assert [column.state for column in cols] == [
        "l2", "l2", "l1_only", "l1_only", "ready", "ready", "tail",
    ]
    assert cols[0].share == 0.1 and cols[0].repeated is None
    assert cols[1].share == 0.95 and cols[1].repeated == 0.8  # four of five phrases
    assert cols[2].share is None
    assert cols[0].tip == "Message 10: 1,000 → 100 chars, 10%. No prior. Folded into the L2 digest on message 20."
    assert cols[1].tip == "Message 20: 1,000 → 950 chars, 95%. 80% repeated. Folded into the L2 digest on message 20."
    assert cols[2].tip == "Message 30: 0 → 100 chars. 100% repeated. L1 only."
    assert cols[4].tip == "Ready L1 range 1 of 2, not yet compacted."
    assert cols[6].tip == "Raw tail: 30 messages, always sent as written."

    report.l2_remaining = 1
    cols = health.columns(report, digests, 1)
    assert [column.state for column in cols[2:4]] == ["ready_l2", "l1_only"]
    assert cols[2].tip.endswith("Ready for L2.")

    chart = health.layout(cols, "/c/1/compact?digest=")
    assert chart.count == 7
    assert [column.href for column in chart.columns] == [
        "/c/1/compact?digest=1", "/c/1/compact?digest=2", "/c/1/compact?digest=3",
        "/c/1/compact?digest=4", None, None, None,
    ]
    assert chart.columns[0].size.css == "bar" and chart.columns[1].size.css == "bar flag"
    assert chart.columns[1].repeated.css == "bar flag"
    assert chart.columns[2].size is None and chart.columns[4].size is None
    assert chart.columns[0].strip_css == "c-l2" and chart.columns[6].strip_css == "c-tail"
    assert [row.ticks[2].label for row in chart.rows] == ["100%", "100%"]
    assert [state.key for state in chart.states] == ["l2", "ready_l2", "l1_only", "ready", "tail"]
    assert health.layout([cols[4], cols[6]], "x") is None


def test_review_functions():
    """Phrases, the repeated share, carried-over items and the facts row."""
    a = json.dumps({"present": ["ann"], "where": "kitchen", "clock": "",
                    "changed": ["one two three four five six", "sat down"]})
    b = json.dumps({"present": ["ann", "bob"], "where": "hall", "clock": "",
                    "changed": ["sat down", "two three four five six seven"]})
    assert review.phrases("one two three four five six") == {
        "one two three four five", "two three four five six",
    }
    assert review.phrases("short") == set()
    assert review.repeated(a, None) is None
    assert review.repeated("short", a) is None
    assert review.repeated(a, a) == 1.0
    # Phrases run across the fields, as the strings are joined in order.
    assert review.repeated(b, a) == 1 / 7
    eight = json.dumps({"changed": ["one two three four five six seven eight"]})
    other = json.dumps({"changed": ["one two three four five six nine ten"]})
    assert review.repeated(other, eight) == 0.5

    fields = review.fields(b, a)
    assert [field.name for field in fields] == ["present", "where", "clock", "changed"]
    assert fields[1].line == "hall" and fields[1].entries == []
    assert fields[3].line is None
    assert [(item.text, item.carried) for item in fields[3].entries] == [
        ("sat down", True), ("two three four five six seven", False),
    ]
    assert [(item.text, item.carried) for item in fields[0].entries] == [
        ("ann", True), ("bob", False),
    ]
    assert review.carried_count(fields) == 2
    assert review.carried_count(review.fields(b)) == 0
    assert review.fields("not json")[0].line == "not json"

    facts = review.facts(1000, 250, 0.3, 4)
    assert [fact.label for fact in facts] == [
        "Folded → digest", "Digest / folded", "Repeated from prior", "Tokens saved",
    ]
    assert facts[0].value == "1,000 → 250 chars"
    assert facts[1].value == "25.0%" and not facts[1].flagged
    assert facts[2].value == "30%" and not facts[2].flagged
    assert facts[3].value == "~188" and not facts[3].flagged
    flagged = review.facts(1000, 950, 0.75, 4)
    assert flagged[1].value == "95.0% (no saving)" and flagged[1].flagged
    assert flagged[2].flagged
    none = review.facts(100, 120, None, 4)
    assert none[2].value == "no prior"
    assert none[3].value == "none" and none[3].flagged
    assert review.facts(0, 5, None, 4)[1].value == "n/a"


async def test_review_panel(tmp_path, prompts_dir):
    """The page reviews the newest digest, steps through all of them, and shows an L2 range."""
    app = make_app(
        tmp_path / "chats.db",
        httpx.MockTransport(lambda request: httpx.Response(500)),
        prompts_dir,
    )

    async def page(conversation_id, query=""):
        response = await client.get(f"/c/{conversation_id}/compact{query}")
        assert response.status_code == 200
        return await response.get_data(as_text=True)

    async with app.test_client() as client:
        empty = Conversation.create("Empty", "Helpful", "Be helpful.")
        empty_html = await page(empty.id)
        assert 'id="review"' not in empty_html
        assert 'id="health"' not in empty_html

        conv = Conversation.create("Chat", "Helpful", "Be helpful.")
        ids = []
        for n in range(1, 5):
            ids.append(insert_message(conv.id, "user", f"line {n}"))
            ids.append(insert_message(conv.id, "assistant", f"reply {n} " * 20, "m"))
        # Longer than the reply it folds, so the oldest review shows the flags.
        first_text = l1_json(changed=["stood up", "one two three four five six seven " * 5])
        second_text = l1_json(where="hall", changed=["stood up", "left the room"])
        first = store_digest(1, ids[0], ids[1], first_text)
        second = store_digest(1, ids[2], ids[3], second_text, prior_id=first)
        l2_text = l2_json(changed=["stood up"])
        l2 = store_digest(2, ids[0], ids[3], l2_text)
        # Outside the raw tail, so the digests apply and the health chart shows.
        app.cfg.compaction.raw_tail = 0

        newest = await page(conv.id)
        assert 'id="health"' in newest
        assert f'<a href="/c/{conv.id}/compact?digest={first}" aria-label="Message {ids[1]}:' in newest
        assert f"Folded into the L2 digest on message {ids[3]}.</title>" in newest
        assert 'class="bar flag"' in newest  # the first digest is larger than its reply
        assert 'class="strip c-l2"' in newest
        # The tables under Details link each anchor to its digest's review.
        assert f'<a href="/c/{conv.id}/compact?digest={first}">{ids[1]}</a>' in newest
        assert f'<a href="/c/{conv.id}/compact?digest={l2}">{ids[3]}</a>' in newest
        assert "Raw tail: 0 messages" not in newest
        assert 'id="review"' in newest
        assert f"Review: L2 digest on message {ids[3]}" in newest
        assert ">newest<" in newest
        assert "3 of 3" in newest
        assert f'href="/c/{conv.id}/compact?digest={second}"' in newest
        assert 'aria-label="Next digest"' not in newest
        assert "Opening: no prior." in newest
        assert "2 user lines, 2 replies" in newest
        assert f"L1 digest on message {ids[1]}" in newest
        assert f"L1 digest on message {ids[3]}" in newest
        assert "reply 1 reply 1" not in newest
        folded = len("line 1") + len("line 2") + len(first_text) + len(second_text)
        assert f"{folded:,} → {len(l2_text):,} chars" in newest
        assert "no prior" in newest

        middle = await page(conv.id, f"?digest={second}")
        assert f"Review: L1 digest on message {ids[3]}" in middle
        assert ">newest<" not in middle
        assert "2 of 3" in middle
        assert f'href="/c/{conv.id}/compact?digest={first}"' in middle
        assert f'href="/c/{conv.id}/compact?digest={l2}"' in middle
        assert f"L1 digest on message {ids[1]}</span>" in middle
        assert "1 user lines, 1 replies" in middle
        assert "reply 2 reply 2" in middle
        assert "2 carried over" in middle  # ann in present, stood up in changed
        assert '<li class="carried">stood up <span class="badge text-bg-light border">carried over</span></li>' in middle
        assert "<li>left the room</li>" in middle
        assert f"{len('reply 2 ' * 20):,} → {len(second_text):,} chars" in middle
        assert "no prior" not in middle

        oldest = await page(conv.id, f"?digest={first}")
        assert "1 of 3" in oldest
        assert 'aria-label="Previous digest"' not in oldest
        assert "Opening: no prior." in oldest
        assert "carried over" not in oldest
        assert "(no saving)" in oldest
        assert 'class="fw-semibold text-danger">none<' in oldest
        assert "text-danger" not in middle

        unknown = await page(conv.id, "?digest=999")
        assert "3 of 3" in unknown
        assert "3 of 3" in await page(conv.id, "?digest=x")
