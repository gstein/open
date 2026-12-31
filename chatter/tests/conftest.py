"""Fixtures shared by the test modules."""

from __future__ import annotations

import pytest

from chatter import db as dbmod

# The prompt files every test may rely on. A test that needs other text
# writes over one of these.
PROMPT_FILES = {
    "helpful.md": "---\ntitle: Helpful\n---\n\nBe helpful.\n",
    "terse.md": "---\ntitle: Terse\n---\n\nBe brief.\n",
    "_extract.md": "---\ntitle: Extract\n---\n\nExtract only the named person.\n",
    "_compact_L1.md": "---\ntitle: Compact L1\n---\n\nYou compact one block.\n",
    "_compact_L2.md": "---\ntitle: Compact L2\n---\n\nYou compact one range.\n",
}


@pytest.fixture
def prompts_dir(tmp_path):
    """A prompts directory with the standard files, under this test's tmp_path."""
    directory = tmp_path / "prompts"
    directory.mkdir()
    for name, text in PROMPT_FILES.items():
        (directory / name).write_text(text)
    return directory


@pytest.fixture
def db(tmp_path):
    """A fresh database at tmp_path/chats.db, opened and cached for this test."""
    return dbmod.open_db(tmp_path / "chats.db")
