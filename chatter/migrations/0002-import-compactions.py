#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "python-box>=7.4.1,<8",
# ]
# ///
"""Copy the compact and l2 columns into the compactions table.

One run, with the server stopped. Applies schema.sql first so the tables
exist on a file that predates them. Refuses to run when compactions
already has rows. Prints counts, never text.

    migrations/0002-import-compactions.py chats.db [--dry-run]

Each record row becomes one level 1 compaction. Its range runs from the
user lines before the first folded reply through the record's own row.
The folded replies are the consecutive null rows right before it in its
own chain, so a clump that straddles a fork cut is found whole, with the
record on the fork's row and the nulls on the parent's. Each anchor row
with an l2 becomes one level 2 compaction over the rows after the
previous anchor in its chain. prior_id links each to the one before it
in the same chain.

Nothing stored says when a compaction ran, what model answered, or what
prompt it read, so created_at is the record's message stamp, the best
available time, and model, prompt_id, tokens and duration are null.

A later "rebuild compaction" script will want the chain and log walking
here: segments(), log_rows(), and the two range finders.
"""

from __future__ import annotations

import pathlib
import sqlite3
import sys
from collections import Counter

from box import Box

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "schema.sql"
MODEL_REQUESTED = "~x-ai/grok-latest"


def connect(path):
    conn = sqlite3.connect(path)
    conn.row_factory = lambda cursor, row: Box(dict(sqlite3.Row(cursor, row)))
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def segments(conn, conversation_id):
    """The chain of (conversation_id, cut) that makes up one log, oldest first.

    cut is None for the conversation's own rows and the fork's
    fork_message_id for each ancestor: rows of that ancestor at or before
    the cut are in the log.
    """
    out = []
    cut = None
    conv = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    while conv is not None:
        out.append((conv.id, cut))
        if not conv.parent_id or conv.fork_message_id is None:
            break
        cut = conv.fork_message_id
        conv = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv.parent_id,)).fetchone()
    out.reverse()
    return out


def log_rows(conn, conversation_id):
    """Every row of one log, oldest first, without content."""
    rows = []
    for conv_id, cut in segments(conn, conversation_id):
        if cut is None:
            fetched = conn.execute(
                "SELECT id, conversation_id, role, compact, l2, created_at FROM messages"
                " WHERE conversation_id = ? ORDER BY id", (conv_id,),
            )
        else:
            fetched = conn.execute(
                "SELECT id, conversation_id, role, compact, l2, created_at FROM messages"
                " WHERE conversation_id = ? AND id <= ? ORDER BY id", (conv_id, cut),
            )
        rows.extend(fetched.fetchall())
    return rows


def is_record(row):
    return row.role == "assistant" and bool(row.compact) and row.compact != "null"


def is_null(row):
    return row.role == "assistant" and row.compact == "null"


def l1_ranges(rows):
    """Box(first_id, last_id, folded, prior_last_id, body, when) per record in this log."""
    out = []
    prior_last = None
    for i, row in enumerate(rows):
        if not is_record(row):
            continue
        # Back over the user lines and the null replies this record
        # folded, stopping at a reply that is raw or is itself a record.
        start = i
        folded = 1
        while start > 0:
            before = rows[start - 1]
            if before.role == "assistant":
                if not is_null(before):
                    break
                folded += 1
            start -= 1
        out.append(Box(
            first_id=rows[start].id,
            last_id=row.id,
            folded=folded,
            prior_last_id=prior_last,
            body=row.compact,
            when=row.created_at,
            run_in=row.conversation_id,
        ))
        prior_last = row.id
    return out


def l2_ranges(rows):
    """Box(first_id, last_id, records, prior_last_id, body, when) per anchor in this log."""
    out = []
    prior_last = None
    start = 0
    records = 0
    for i, row in enumerate(rows):
        if is_record(row):
            records += 1
        if row.role == "assistant" and row.l2:
            out.append(Box(
                first_id=rows[start].id,
                last_id=row.id,
                records=records,
                prior_last_id=prior_last,
                body=row.l2,
                when=row.created_at,
                run_in=row.conversation_id,
            ))
            prior_last = row.id
            start = i + 1
            records = 0
    return out


def main(argv):
    if len(argv) < 2 or len(argv) > 3 or (len(argv) == 3 and argv[2] != "--dry-run"):
        print(__doc__.split("\n\n")[1])
        return 2
    dry_run = len(argv) == 3
    conn = connect(argv[1])
    conn.executescript(SCHEMA.read_text())
    existing = conn.execute("SELECT count(*) AS n FROM compactions").fetchone().n
    if existing:
        print(f"compactions already has {existing} rows. Nothing done.")
        return 1

    # Every record row is reached through the chain of the conversation
    # that owns it, so each is imported once.
    owners = conn.execute(
        "SELECT DISTINCT conversation_id FROM messages"
        " WHERE (compact IS NOT NULL AND compact != '' AND compact != 'null')"
        " OR (l2 IS NOT NULL AND l2 != '') ORDER BY conversation_id",
    ).fetchall()
    l1 = {}
    l2 = {}
    for owner in owners:
        rows = log_rows(conn, owner.conversation_id)
        for item in l1_ranges(rows):
            if item.run_in == owner.conversation_id:
                l1[item.last_id] = item
        for item in l2_ranges(rows):
            if item.run_in == owner.conversation_id:
                l2[item.last_id] = item

    conv_of = {}
    for row in conn.execute("SELECT id, conversation_id FROM messages").fetchall():
        conv_of[row.id] = row.conversation_id

    def straddles(item):
        return conv_of[item.first_id] != conv_of[item.last_id]

    conn.execute("BEGIN")
    inserted = {}
    for level, items in ((1, l1), (2, l2)):
        for last_id in sorted(items):
            item = items[last_id]
            prior_id = inserted.get((level, item.prior_last_id))
            if item.prior_last_id is not None and prior_id is None:
                raise SystemExit(f"level {level} prior {item.prior_last_id} was not imported first")
            row = conn.execute(
                "INSERT INTO compactions (level, first_id, last_id, prior_id, body, prompt_id,"
                " model_requested, model, prompt_tokens, completion_tokens, duration_ms, run_in,"
                " created_at) VALUES (?, ?, ?, ?, ?, NULL, ?, NULL, NULL, NULL, NULL, ?, ?)"
                " RETURNING id",
                (level, item.first_id, item.last_id, prior_id, item.body, MODEL_REQUESTED,
                 item.run_in, item.when),
            ).fetchone()
            inserted[(level, last_id)] = row.id

    print(f"level 1 records: {len(l1)}, straddling a fork cut: {sum(straddles(i) for i in l1.values())}")
    print(f"  replies folded per record: {dict(sorted(Counter(i.folded for i in l1.values()).items()))}")
    print(f"  openings (no prior): {sum(i.prior_last_id is None for i in l1.values())}")
    print(f"level 2 objects: {len(l2)}, straddling a fork cut: {sum(straddles(i) for i in l2.values())}")
    print(f"  records per span: {dict(sorted(Counter(i.records for i in l2.values()).items()))}")
    print(f"  openings (no prior): {sum(i.prior_last_id is None for i in l2.values())}")
    print(f"  run in: {dict(sorted(Counter(i.run_in for i in list(l1.values()) + list(l2.values())).items()))}")
    nulls = conn.execute("SELECT count(*) AS n FROM messages WHERE compact = 'null'").fetchone().n
    print(f"null rows in messages: {nulls}; replies folded into records, less the records: "
          f"{sum(i.folded - 1 for i in l1.values())}")
    if dry_run:
        conn.rollback()
        print("dry run: rolled back")
    else:
        conn.commit()
        print(f"committed {len(inserted)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
