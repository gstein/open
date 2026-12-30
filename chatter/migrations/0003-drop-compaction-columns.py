#!/usr/bin/env python3
"""Drop the compact and l2 columns from messages.

The compactions table holds compaction now. Before dropping, every
record or L2 text still in a column must match a compactions row
anchored on that message, so nothing is lost; the null markers are
not kept. Refuses otherwise. Run with the server stopped, on a
backed-up file:

    ./migrations/0003-drop-compaction-columns.py chats.db [--dry-run]

Prints counts only. A second run finds no columns and does nothing.
"""

import sqlite3
import sys


def main():
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    dry_run = len(args) != len(sys.argv) - 1
    if len(args) != 1:
        sys.exit(__doc__)
    conn = sqlite3.connect(args[0])
    columns = [row[1] for row in conn.execute("PRAGMA table_info(messages)")]
    to_drop = [name for name in ("compact", "l2") if name in columns]
    if not to_drop:
        print("messages has neither column; nothing to do")
        return

    for column, level in (("compact", 1), ("l2", 2)):
        if column not in columns:
            continue
        held = conn.execute(
            f"SELECT count(*) FROM messages WHERE {column} IS NOT NULL AND {column} != 'null'"
        ).fetchone()[0]
        matched = conn.execute(
            f"""SELECT count(*) FROM messages m
                WHERE m.{column} IS NOT NULL AND m.{column} != 'null'
                  AND EXISTS (SELECT 1 FROM compactions c
                              WHERE c.last_id = m.id AND c.level = ? AND c.body = m.{column})""",
            (level,),
        ).fetchone()[0]
        print(f"{column}: {held} stored, {matched} matched in compactions")
        if held != matched:
            sys.exit(f"refusing: {held - matched} {column} values have no matching compaction")
    nulls = conn.execute("SELECT count(*) FROM messages WHERE compact = 'null'").fetchone()[0]
    print(f"null markers to discard: {nulls}")

    if dry_run:
        print(f"dry run: would drop {', '.join(to_drop)}")
        return
    for column in to_drop:
        conn.execute(f"ALTER TABLE messages DROP COLUMN {column}")
    conn.commit()
    remaining = [row[1] for row in conn.execute("PRAGMA table_info(messages)")]
    print(f"dropped {', '.join(to_drop)}; messages now has {len(remaining)} columns")


if __name__ == "__main__":
    main()
