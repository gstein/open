"""Conversation: the walk, gather, ranges and forks."""

from __future__ import annotations

import tempfile
from pathlib import Path

from chatter import compact_page
from chatter import conversation
from chatter import db as dbmod
from chatter.conversation import Conversation
from tests.support import insert_message
from tests.support import l1_json
from tests.support import store_digest


def test_collectors():
    """Display stays raw. Completion uses a compaction only outside the tail."""
    with tempfile.TemporaryDirectory() as tmp:
        dbmod.open_db(Path(tmp) / "chats.db")
        conv = Conversation.create("Chat", "Helpful", "Be helpful.")
        ids = [
            insert_message(conv.id, "user", "u1"),
            insert_message(conv.id, "assistant", "a1", "m"),
            insert_message(conv.id, "user", "u2"),
            insert_message(conv.id, "assistant", "a2", "m"),
            insert_message(conv.id, "user", "u3"),
            insert_message(conv.id, "assistant", "a3", "m"),
        ]
        digest1 = store_digest(1, ids[0], ids[1], "RECORD1")
        store_digest(1, ids[4], ids[5], "RECORD3")

        shown = list(conv.display_messages())
        assert [row.content for row in shown] == ["u1", "a1", "u2", "a2", "u3", "a3"]

        sent = conv.gather("u4", raw_tail=2)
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
        tweaked = conv.gather("u4", raw_tail=2, tweak="Stop the tic.")
        assert tweaked[-2] == {"role": "system", "content": "Stop the tic."}
        assert tweaked[-1] == {"role": "user", "content": "u4"}
        assert tweaked[0]["content"] == "Be helpful."
        assert conv.gather("u4", raw_tail=2, tweak="  ") == sent

        edited = conv.gather("edited", omit_from=ids[4], raw_tail=2)
        assert edited == [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "RECORD1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "edited"},
        ]
        try:
            conv.gather("nope", omit_from=999)
        except ValueError as e:
            assert "not in this conversation" in str(e)
        else:
            raise AssertionError("missing omit_from should fail")

        target = conv.next_l1_range(2, 1, 1)
        assert target.anchor_id == ids[3]
        assert target.first_id == ids[2]
        assert target.folded == 1
        assert target.remaining == 1
        assert target.prior_id == digest1
        assert target.prior_text == "RECORD1"
        assert [(row.role, row.content) for row in target.exchanges] == [
            ("user", "u2"),
            ("assistant", "a2"),
        ]

        store_digest(1, ids[2], ids[3], "RECORD2", prior_id=digest1)
        assert conv.next_l1_range(2, 1, 1) is None

        child = conv.fork("Child", "Terse", "Be brief.", ids[1])
        insert_message(child.id, "user", "on child")
        assert [row.content for row in child.display_messages()] == ["u1", "a1", "on child"]
        assert child.gather("next", raw_tail=1) == [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "RECORD1"},
            {"role": "user", "content": "on child"},
            {"role": "user", "content": "next"},
        ]

        first = Conversation.create("Bare", "Helpful", "Be helpful.")
        first_user = insert_message(first.id, "user", "u1")
        first_reply = insert_message(first.id, "assistant", "a1", "m")
        insert_message(first.id, "user", "u2")
        opening = first.next_l1_range(0, 1, 1)
        assert opening.anchor_id == first_reply
        assert opening.first_id == first_user
        assert opening.folded == 1
        assert opening.prior_id is None
        assert opening.prior_text is None
        assert [(row.role, row.content) for row in opening.exchanges] == [
            ("user", "u1"),
            ("assistant", "a1"),
        ]
        try:
            first.next_l1_range(0, 0, 1)
        except ValueError as e:
            assert "at least 1" in str(e)
        else:
            raise AssertionError("a range size below 1 should fail")


def test_digest_note():
    """A JSON assistant turn gets one system line after the tweak."""
    with tempfile.TemporaryDirectory() as tmp:
        dbmod.open_db(Path(tmp) / "chats.db")
        conv = Conversation.create("Chat", "Helpful", "Be helpful.")
        user_id = insert_message(conv.id, "user", "u1")
        reply_id = insert_message(conv.id, "assistant", "a1", "m")
        store_digest(1, user_id, reply_id, l1_json())
        sent = conv.gather("u2", raw_tail=0)
        assert sent[-3]["content"] == l1_json()
        assert sent[-2] == {"role": "system", "content": conversation._DIGEST_NOTE}
        assert sent[-1] == {"role": "user", "content": "u2"}
        tweaked = conv.gather("u2", raw_tail=0, tweak="Stop the tic.")
        assert tweaked[-3] == {"role": "system", "content": "Stop the tic."}
        assert tweaked[-2] == {"role": "system", "content": conversation._DIGEST_NOTE}
        assert tweaked[-1] == {"role": "user", "content": "u2"}
        prose = conv.gather("u2", omit_from=user_id, raw_tail=0)
        assert prose[-1] == {"role": "user", "content": "u2"}
        assert conversation._DIGEST_NOTE not in [message["content"] for message in prose]


def test_straddle():
    """A range that crosses a fork cut applies on the side that holds both ends."""
    with tempfile.TemporaryDirectory() as tmp:
        dbmod.open_db(Path(tmp) / "chats.db")
        parent = Conversation.create("Parent", "Helpful", "P")
        p = [
            insert_message(parent.id, "user", "u1"),
            insert_message(parent.id, "assistant", "a1", "m"),
            insert_message(parent.id, "user", "u2"),
            insert_message(parent.id, "assistant", "a2", "m"),
        ]
        fork = parent.fork("Fork", "Helpful", "P", p[3])
        insert_message(fork.id, "user", "u3")
        fork_reply = insert_message(fork.id, "assistant", "a3", "m")

        # Compacted from the fork: the range starts on the parent's rows.
        store_digest(1, p[0], fork_reply, "FORKREC", run_in=fork.id)
        assert fork.gather("next", raw_tail=0) == [
            {"role": "system", "content": "P"},
            {"role": "user", "content": "u1"},
            {"role": "user", "content": "u2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "FORKREC"},
            {"role": "user", "content": "next"},
        ]
        # The parent lacks the anchor, so it sends those replies as written.
        raw_parent = [
            {"role": "system", "content": "P"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
        ]
        assert parent.gather("next", raw_tail=0) == raw_parent + [
            {"role": "user", "content": "next"},
        ]

        # The parent carries on and compacts the same shared rows into its own range.
        insert_message(parent.id, "user", "u3p")
        parent_reply = insert_message(parent.id, "assistant", "a3p", "m")
        store_digest(1, p[0], parent_reply, "PARENTREC", run_in=parent.id)
        assert parent.gather("next", raw_tail=0) == [
            {"role": "system", "content": "P"},
            {"role": "user", "content": "u1"},
            {"role": "user", "content": "u2"},
            {"role": "user", "content": "u3p"},
            {"role": "assistant", "content": "PARENTREC"},
            {"role": "user", "content": "next"},
        ]
        assert fork.gather("next", raw_tail=0)[4] == {
            "role": "assistant", "content": "FORKREC",
        }

        # A fork of the fork, cut after the anchor, holds both ends too.
        grand = fork.fork("Grand", "Helpful", "P", fork_reply)
        insert_message(grand.id, "user", "g1")
        assert grand.gather("next", raw_tail=0) == [
            {"role": "system", "content": "P"},
            {"role": "user", "content": "u1"},
            {"role": "user", "content": "u2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "FORKREC"},
            {"role": "user", "content": "g1"},
            {"role": "user", "content": "next"},
        ]

        # An L2 over the same straddling range wins where it applies.
        store_digest(2, p[0], fork_reply, "L2FORK", run_in=fork.id)
        assert fork.gather("next", raw_tail=0) == [
            {"role": "system", "content": "P"},
            {"role": "assistant", "content": "L2FORK"},
            {"role": "user", "content": "next"},
        ]
        assert parent.gather("next", raw_tail=0)[4] == {
            "role": "assistant", "content": "PARENTREC",
        }
        # The anchor's segments: the fork's own rows, then the parent to its cut.
        assert [(seg.conversation_id, seg.cut) for seg in grand.segments()] == [
            (grand.id, None), (fork.id, fork_reply), (parent.id, p[3]),
        ]


def test_l1_ranges():
    """A folded reply is passed over on the way out. The collector returns one ready L1 range."""
    with tempfile.TemporaryDirectory() as tmp:
        dbmod.open_db(Path(tmp) / "chats.db")
        conv = Conversation.create("Chat", "Helpful", "Be helpful.")
        ids = []
        for n in range(1, 6):
            ids.append(insert_message(conv.id, "user", f"u{n}"))
            ids.append(insert_message(conv.id, "assistant", f"a{n}", "m"))
        reply_ids = ids[1::2]

        # Four assistant replies sit outside a tail of one pair. Ten do not.
        assert conv.next_l1_range(2, 10, 5) is None
        l1_range = conv.next_l1_range(2, 2, 2)
        assert l1_range.prior_text is None
        assert l1_range.prior_id is None
        assert l1_range.first_id == ids[0]
        assert l1_range.folded == 2
        assert l1_range.remaining == 2
        assert l1_range.anchor_id == reply_ids[1]
        assert [(row.role, row.content) for row in l1_range.exchanges] == [
            ("user", "u1"),
            ("assistant", "a1"),
            ("user", "u2"),
            ("assistant", "a2"),
        ]

        obj = store_digest(1, ids[0], reply_ids[1], "OBJECT")
        assert [row.content for row in conv.display_messages()][:2] == ["u1", "a1"]
        sent = conv.gather("u6", raw_tail=2)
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

        nxt = conv.next_l1_range(2, 2, 2)
        assert nxt.prior_text == "OBJECT"
        assert nxt.prior_id == obj
        assert nxt.first_id == ids[4]
        assert nxt.folded == 2
        assert nxt.remaining == 1
        assert nxt.anchor_id == reply_ids[3]
        assert [(row.role, row.content) for row in nxt.exchanges] == [
            ("user", "u3"),
            ("assistant", "a3"),
            ("user", "u4"),
            ("assistant", "a4"),
        ]

        # A digest anchored inside the next range stops the collector.
        store_digest(1, ids[6], reply_ids[3], "OBJECT2", prior_id=obj)
        assert conv.next_l1_range(2, 2, 2) is None

        # The tail stays raw even when a compaction is anchored inside it.
        store_digest(1, ids[8], reply_ids[4], "TAILOBJ")
        tailed = conv.gather("u6", raw_tail=2)
        assert tailed[-3:] == [
            {"role": "user", "content": "u5"},
            {"role": "assistant", "content": "a5"},
            {"role": "user", "content": "u6"},
        ]
        assert conv.gather("u6", raw_tail=0)[-2:] == [
            {"role": "assistant", "content": "TAILOBJ"},
            {"role": "user", "content": "u6"},
        ]

        # Three replies and a range of two: one full range, the third waits.
        half = Conversation.create("Half", "Helpful", "Be helpful.")
        half_ids = []
        for n in range(1, 4):
            half_ids.append(insert_message(half.id, "user", f"u{n}"))
            half_ids.append(insert_message(half.id, "assistant", f"a{n}", "m"))
        one = half.next_l1_range(0, 2, 2)
        assert one.anchor_id == half_ids[3]
        assert one.remaining == 1
        # A record anchored in the tail covers the rows under it. With a
        # tail of one row, u3 sits under that anchor: nothing newer waits.
        store_digest(1, half_ids[4], half_ids[5], "TAIL")
        assert half.next_l1_range(1, 2, 2) is None


def test_l2_gather():
    """An L2 digest outside the tail replaces its range. The tail stays raw."""
    with tempfile.TemporaryDirectory() as tmp:
        dbmod.open_db(Path(tmp) / "chats.db")
        conv = Conversation.create("Chat", "Helpful", "P")
        ids = []
        for n in range(1, 5):
            ids.append(insert_message(conv.id, "user", f"u{n}"))
            ids.append(insert_message(conv.id, "assistant", f"a{n}", "m"))
        reply = ids[1::2]
        for n, reply_id in enumerate(reply, start=1):
            store_digest(1, ids[2 * (n - 1)], reply_id, f"R{n}")

        waiting = conv.next_l2_range(0, 2)
        assert waiting.anchor_id == reply[1]
        assert waiting.first_id == ids[0]
        assert waiting.prior_id is None
        assert waiting.prior_text is None
        assert waiting.gross_chars == 8
        assert waiting.remaining == 2
        assert [(row.role, row.content) for row in waiting.exchanges] == [
            ("user", "u1"),
            ("assistant", "R1"),
            ("user", "u2"),
            ("assistant", "R2"),
        ]
        both = compact_page.compaction_report(conv, 0, 1, 1, 2)
        assert both.l2_remaining == 2
        assert both.l2_available_chars == 8 + 8
        assert both.l2_state == "ready"

        span_id = store_digest(2, ids[0], reply[1], "SPAN")
        sent = conv.gather("next", raw_tail=0)
        assert sent == [
            {"role": "system", "content": "P"},
            {"role": "assistant", "content": "SPAN"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "R3"},
            {"role": "user", "content": "u4"},
            {"role": "assistant", "content": "R4"},
            {"role": "user", "content": "next"},
        ]
        tweaked = conv.gather("next", raw_tail=0, tweak="Stop the tic.")
        assert tweaked[-2] == {"role": "system", "content": "Stop the tic."}
        assert tweaked[1]["content"] == "SPAN"

        nxt = conv.next_l2_range(0, 2)
        assert nxt.anchor_id == reply[3]
        assert nxt.first_id == ids[4]
        assert nxt.prior_id == span_id
        assert nxt.prior_text == "SPAN"
        assert nxt.remaining == 1
        assert [(row.role, row.content) for row in nxt.exchanges] == [
            ("user", "u3"),
            ("assistant", "R3"),
            ("user", "u4"),
            ("assistant", "R4"),
        ]
        assert conv.next_l2_range(0, 3) is None
        folded = compact_page.compaction_report(conv, 0, 1, 1, 2)
        assert folded.l2_sent == 1
        assert folded.l2_sent_chars == 4
        assert folded.l2_folded == 4
        assert folded.l2_folded_chars == 8
        assert folded.before_user_lines == 2
        assert folded.l1_sent == 2
        assert folded.gathered_messages == 6
        assert folded.gathered_chars == 1 + 4 + 8
        # The cascade: records the size of their replies, so L1 saves
        # nothing here, and the L2 takes the first range from 8 to 4.
        assert folded.raw_messages == 9
        assert folded.raw_chars == 1 + 16
        assert folded.l1_applied_messages == 9
        assert folded.l1_applied_chars == 1 + 16
        assert folded.l2_remaining == 1
        assert folded.l2_digests[0].anchor_id == reply[1]
        assert folded.l2_digests[0].in_tail is False
        assert folded.l2_digests[0].raw_chars == 8
        assert folded.l2_digests[0].folded_chars == 8
        assert folded.l2_digests[0].text_chars == 4
        assert folded.l2_available_chars == 8
        assert compact_page.l2_note(folded) == (
            "Stored L2 digests are 50.0% of the user lines and L1 digests they folded "
            "(4 of 8 characters). At that ratio, the 8 characters still available "
            "would become about 4 characters."
        )

        store_digest(2, ids[4], reply[3], "SPAN2", prior_id=span_id)
        assert conv.gather("next", raw_tail=0) == [
            {"role": "system", "content": "P"},
            {"role": "assistant", "content": "SPAN"},
            {"role": "assistant", "content": "SPAN2"},
            {"role": "user", "content": "next"},
        ]
        assert conv.next_l2_range(0, 2) is None

        # A raw reply inside the range: nothing is offered.
        hole = Conversation.create("Hole", "Helpful", "P")
        insert_message(hole.id, "user", "u1")
        first = insert_message(hole.id, "assistant", "a1", "m")
        insert_message(hole.id, "user", "u2")
        insert_message(hole.id, "assistant", "raw", "m")
        insert_message(hole.id, "user", "u3")
        third = insert_message(hole.id, "assistant", "a3", "m")
        insert_message(hole.id, "user", "u4")
        fourth = insert_message(hole.id, "assistant", "a4", "m")
        store_digest(1, first - 1, first, "R1")
        store_digest(1, third - 1, third, "R3")
        store_digest(1, fourth - 1, fourth, "R4")
        assert hole.next_l2_range(0, 2) is None
        assert compact_page.compaction_report(hole, 0, 1, 1, 2).l2_remaining == 0

        # An anchor in the raw tail does not cover the older rows and does not start a range.
        tailed = Conversation.create("Tail", "Helpful", "P")
        insert_message(tailed.id, "user", "u1")
        outside = insert_message(tailed.id, "assistant", "a1", "m")
        insert_message(tailed.id, "user", "u2")
        inside = insert_message(tailed.id, "assistant", "a2", "m")
        first_user = outside - 1
        store_digest(1, first_user, outside, "R1")
        store_digest(1, inside - 1, inside, "R2")
        store_digest(2, first_user, inside, "TAIL")
        assert tailed.next_l2_range(2, 1) is None
        assert tailed.gather("next", raw_tail=2) == [
            {"role": "system", "content": "P"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "R1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "next"},
        ]
        store_digest(2, first_user, outside, "OLD")
        assert tailed.gather("next", raw_tail=2) == [
            {"role": "system", "content": "P"},
            {"role": "assistant", "content": "OLD"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "next"},
        ]
        try:
            tailed.next_l2_range(0, 0)
        except ValueError as e:
            assert "at least 1" in str(e)
        else:
            raise AssertionError("an L2 size below 1 should fail")
