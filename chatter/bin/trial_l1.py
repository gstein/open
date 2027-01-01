#!/usr/bin/env -S uv run
"""Compact stored L1 ranges again, with another model or prompt, and keep the answers as files.

    uv run bin/trial_l1.py --model NAME --out trials/run1 ID...

Each ID is a stored L1 digest. The script rebuilds the request that digest
got, the stored prior and the range, through the same functions the page
uses, and sends it to the named model. Nothing is written to the database:
the script works on a snapshot of chats.db, taken read-only, so the server
may keep running.

For each id the output directory gets <id>.stored.json, the digest as it
stands, <id>.<slug>.json, the trial's text, and <id>.<slug>.meta.json, the
model that answered, token counts, duration, and the reason when the shape
check refused the reply. The slug is the model name made file-safe, so runs
with other models on the same ids sit side by side. Only counts are printed.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import logging
import pathlib
import re
import sqlite3
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml
from box import Box

from chatter import compact
from chatter import db as dbmod
from chatter import openrouter
from chatter import prompts
from chatter import review
from chatter.conversation import Conversation

_LOGGER = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ids", nargs="+", type=int, help="stored L1 digest ids")
    parser.add_argument("--model", help="model to ask; default is the configured compaction model")
    parser.add_argument(
        "--prompt", type=pathlib.Path, default=prompts.PROMPTS_DIR / "_compact_L1.md",
        help="prompt file to send; default prompts/_compact_L1.md",
    )
    parser.add_argument(
        "--out", type=pathlib.Path,
        default=ROOT / "trials" / datetime.datetime.now().strftime("%Y-%m-%d-%H%M%S"),
        help="output directory; default trials/<timestamp>",
    )
    return parser.parse_args()


def slug(model):
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def snapshot(live, out):
    """Copy the live database into out/snapshot.db through a read-only connection."""
    dest = out / "snapshot.db"
    src = sqlite3.connect(f"file:{live}?mode=ro", uri=True)
    dst = sqlite3.connect(dest)
    with dst:
        src.backup(dst)
    src.close()
    dst.close()
    return dest


def digest_row(conn, digest_id):
    row = conn.execute(
        "SELECT id, level, first_id, last_id, prior_id, body FROM compactions WHERE id = ?",
        (digest_id,),
    ).fetchone()
    return row and Box(
        id=row.id, level=row.level, first_id=row.first_id, anchor_id=row.last_id,
        prior_id=row.prior_id, text=row.body,
    )


def l1_range(conn, digest):
    """The range Box l1_messages takes, rebuilt from a stored digest.

    The rows come from the anchor's conversation, whose log holds
    everything before the anchor, parent messages on a fork included.
    """
    prior_text = None
    if digest.prior_id is not None:
        prior_text = conn.execute("SELECT body FROM compactions WHERE id = ?", (digest.prior_id,)).fetchone().body
    conversation_id = conn.execute(
        "SELECT conversation_id FROM messages WHERE id = ?", (digest.anchor_id,)
    ).fetchone().conversation_id
    conv = Conversation.load(conversation_id)
    rows = [row for row in conv.messages() if digest.first_id <= row.id <= digest.anchor_id]
    rows.reverse()
    return Box(
        prior_text=prior_text,
        exchanges=[Box(id=row.id, role=row.role, content=row.content) for row in rows],
    )


def counts(text, prior_text):
    """A short line of sizes: characters, then items/carried per list field."""
    parts = [f"{len(text)} chars"]
    for field in review.fields(text, prior_text):
        if field.entries:
            carried = sum(entry.carried for entry in field.entries)
            parts.append(f"{field.name} {len(field.entries)}/{carried}")
    return ", ".join(parts)


async def trial(cfg, model, system, digest, l1_range_box, out):
    """One call. Writes the trial files and returns the meta Box."""
    messages = compact.l1_messages(system, l1_range_box)
    meta = Box(digest_id=digest.id, model_requested=model, rows=len(l1_range_box.exchanges))
    started = time.perf_counter()
    try:
        result = await openrouter.complete(cfg, model, messages, json_object=True)
    except (openrouter.MissingKey, openrouter.OpenRouterError) as e:
        meta.reason = str(e)
        return meta
    meta.duration_s = round(time.perf_counter() - started, 1)
    meta.model = result.model
    meta.prompt_tokens = result.prompt_tokens
    meta.completion_tokens = result.completion_tokens
    accepted = compact.accept_l1(result.text)
    if "reason" in accepted:
        meta.reason = accepted.reason
    _ = (out / f"{digest.id}.{slug(model)}.json").write_text(result.text)
    return meta


async def main():
    args = parse_args()
    cfg = Box(yaml.safe_load((ROOT / "config.yaml").read_text()))
    model = args.model or str(cfg.compaction.model).strip()
    args.out.mkdir(parents=True, exist_ok=True)
    system = prompts.load_named(args.prompt.parent, args.prompt.name)
    db = dbmod.open_db(snapshot(ROOT / cfg.sqlite, args.out))
    print(f"model {model}, prompt {args.prompt.name}, output {args.out}")

    for digest_id in args.ids:
        digest = digest_row(db.conn, digest_id)
        if digest is None or digest.level != 1:
            print(f"#{digest_id}: not a stored L1 digest, skipped")
            continue
        range_box = l1_range(db.conn, digest)
        _ = (args.out / f"{digest.id}.stored.json").write_text(digest.text)
        print(f"#{digest.id}: {len(range_box.exchanges)} rows; stored: {counts(digest.text, range_box.prior_text)}")
        meta = await trial(cfg, model, system, digest, range_box, args.out)
        _ = (args.out / f"{digest.id}.{slug(model)}.meta.json").write_text(json.dumps(meta, indent=2))
        if "reason" in meta:
            print(f"#{digest.id}: trial refused: {meta.reason}")
            continue
        text = (args.out / f"{digest.id}.{slug(model)}.json").read_text()
        print(f"#{digest.id}: trial ({meta.duration_s}s, {meta.completion_tokens} tokens): {counts(text, range_box.prior_text)}")


if __name__ == "__main__":
    asyncio.run(main())
