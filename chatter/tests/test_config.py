"""Configuration, prompt loading and the schema."""

from __future__ import annotations

import tempfile
from pathlib import Path

from chatter import db as dbmod
from chatter import pages
from chatter import prompts
from chatter.conversation import Conversation
from tests.support import cfg
from tests.support import insert_message


def test_validate():
    pages.validate_cfg(cfg())
    bad = cfg()
    bad.compaction.l2_range_digests = 0
    try:
        pages.validate_cfg(bad)
    except SystemExit as e:
        assert "l2_range_digests" in str(e)
    else:
        raise AssertionError("l2_range_digests below 1 should fail")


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


def test_compaction_tables():
    """The tables exist, a range is stored once, and last_id alone finds it."""
    import sqlite3
    with tempfile.TemporaryDirectory() as tmp:
        dbmod.open_db(Path(tmp) / "chats.db")
        db = dbmod.db()
        conv = Conversation.create("Chat", "Helpful", "Be helpful.")
        ids = [insert_message(conv.id, "user" if i % 2 == 0 else "assistant", f"m{i}") for i in range(6)]

        db.c_insert_prompt_text.perform("_compact_L1.md", "abc", "Compact.")
        db.c_insert_prompt_text.perform("_compact_L1.md", "abc", "Compact.")
        prompt_id = db.q_prompt_text_id.first_row("_compact_L1.md", "abc").id
        assert db.conn.execute("SELECT count(*) AS n FROM prompt_texts").fetchone().n == 1

        when = dbmod.now_local()
        first = db.c_insert_compaction.first_row(
            1, ids[0], ids[3], None, '{"r": 1}', prompt_id, "~alias",
            "alias-2026", 100, 20, 1500, conv.id, when,
        ).id
        second = db.c_insert_compaction.first_row(
            1, ids[4], ids[5], first, '{"r": 2}', prompt_id, "~alias",
            None, None, None, None, None, when,
        ).id
        assert second == first + 1
        try:
            db.c_insert_compaction.perform(
                1, ids[4], ids[5], first, '{"r": 2 again}', None, "~alias",
                None, None, None, None, None, when,
            )
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("a second body for the same range should be refused")

        db.q_compactions.perform()
        found = db.q_compactions.fetchall()
        assert [(row.id, row.level, row.first_id, row.last_id, row.prior_id) for row in found] == [
            (first, 1, ids[0], ids[3], None),
            (second, 1, ids[4], ids[5], first),
        ]
        assert found[0].first_conversation_id == conv.id
        assert found[0].last_conversation_id == conv.id
        assert found[0].model == "alias-2026"
        assert found[1].model is None

        plan = db.conn.execute(
            "EXPLAIN QUERY PLAN SELECT * FROM compactions WHERE last_id = ?", (ids[5],)
        ).fetchall()
        assert any("sqlite_autoindex_compactions" in str(step) for step in plan), plan

        # Deleting the conversation deletes its messages, and with them the records.
        db.c_delete_conversation.perform(conv.id)
        assert db.conn.execute("SELECT count(*) AS n FROM compactions").fetchone().n == 0
