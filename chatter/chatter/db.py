"""SQLite via asfpy.db. Schema applied once; foreign keys on."""

from __future__ import annotations

import contextlib
import datetime
import logging
import pathlib

import asfpy.db

_LOGGER = logging.getLogger(__name__)
THIS_DIR = pathlib.Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
QUERIES = ROOT / "queries.yaml"
SCHEMA = ROOT / "schema.sql"

_DB = None


def now_local() -> str:
    """Local timestamp stored on conversations and messages.

    ISO 8601 with the offset, such as 2026-12-29T20:03:11-06:00. SQLite's
    date functions parse this form. Whole seconds, like the rows before it.
    """
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def open_db(fname: str | pathlib.Path):
    """Open the SQLite file, apply schema.sql if the file is new, cache the handle.

    Relative paths are resolved against the project root (parent of this package).
    """
    global _DB
    path = pathlib.Path(fname)
    if not path.is_absolute():
        path = ROOT / path
    is_new = not path.exists()
    db = asfpy.db.DB(str(path), yaml_fname=QUERIES, yaml_section="chatter")
    db.conn.execute("PRAGMA foreign_keys = ON")
    if is_new:
        _LOGGER.info(f"Applying schema.sql to {path}")
        db.conn.executescript(SCHEMA.read_text())
    _DB = db
    return db


def db():
    """Return the cached asfpy.db.DB. Raises if open_db() has not run."""
    if _DB is None:
        raise RuntimeError("open_db() has not been called")
    return _DB


@contextlib.contextmanager
def transaction():
    """Run the block in one transaction: commit at the end, roll back if it raises.

    The exception propagates after the rollback. The block may await
    between statements; the connection is synchronous, so the transaction
    simply stays open across the await, as regenerate and edit need when
    they insert a row before the model call and another after it.
    """
    conn = db().conn
    conn.execute("BEGIN")
    try:
        yield conn
    except BaseException as e:
        conn.rollback()
        _LOGGER.info(f"Rolled back on {type(e).__name__}")
        raise
    conn.commit()
