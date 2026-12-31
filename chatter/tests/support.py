"""Shared fixtures and helpers for the test modules."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from box import Box

import chatter
from chatter import db as dbmod
from chatter import openrouter
from chatter.conversation import Conversation


def cfg():
    return Box(
        http=Box(host="127.0.0.1", port=8765),
        sqlite="unused.db",
        secret_key="test-secret",
        openrouter=Box(
            api_key="sk-or-test",
            referer="http://127.0.0.1:8765",
            title="chatter",
        ),
        extraction_model="openai/gpt-4o-mini",
        compaction=Box(
            raw_tail=30,
            l1_opening_replies=10,
            l1_range_replies=5,
            model="~x-ai/grok-latest",
            l2_range_digests=10,
        ),
        models=[
            Box(id="openai/gpt-4o-mini", label="GPT-4o mini"),
            Box(id="openai/gpt-4o", label="GPT-4o"),
        ],
    )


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
    """Open a fresh database and configure the one APP for this test."""
    dbmod.open_db(path)
    chatter.configure(cfg(), prompts_dir, transport)
    return chatter.APP


def insert_message(conversation_id, role, content, model=None, prompt_tokens=None):
    dbmod.db().c_insert_message.perform(
        conversation_id, role, content, model, dbmod.now_local(), prompt_tokens,
    )
    return dbmod.db().q_last_id.first_row().id


def store_digest(layer, first_id, anchor_id, text, prior_id=None, run_in=None):
    """Store one digest over a range. Returns its id. Writes the table's own column names."""
    return dbmod.db().c_insert_compaction.first_row(
        layer, first_id, anchor_id, prior_id, text, None, "~alias",
        None, None, None, None, run_in, dbmod.now_local(),
    ).id


def stored_digests(conversation_id):
    """The digest rows anchored in this conversation, keyed by (layer, anchor id)."""
    dbmod.db().q_compactions.perform()
    return {
        (row.level, row.last_id): row
        for row in dbmod.db().q_compactions.fetchall()
        if row.last_conversation_id == conversation_id
    }


def prompt_text_row(prompt_id):
    return dbmod.db().conn.execute(
        "SELECT name, sha256, text FROM prompt_texts WHERE id = ?", (prompt_id,),
    ).fetchone()


def l1_json(**fields):
    body = {
        "present": ["ann"],
        "where": "kitchen",
        "clock": "evening",
        "changed": ["sat down"],
    }
    body.update(fields)
    return json.dumps(body)


def l2_json(**fields):
    body = {
        "present": ["ann"],
        "where": "kitchen",
        "characters": ["ann"],
        "locations": ["kitchen"],
        "changed": ["sat down"],
        "residue": ["owes a favor"],
    }
    body.update(fields)
    return json.dumps(body)


def measured_log(replies_outside, prompt_tokens):
    """replies_outside pairs, then a raw tail of 30. The last reply holds the count."""
    conv = Conversation.create("Chat", "Helpful", "Be helpful.")
    model = "openai/gpt-4o-mini"
    reply_ids = []
    for i in range(replies_outside):
        insert_message(conv.id, "user", f"u{i}")
        reply_ids.append(insert_message(conv.id, "assistant", f"a{i}", model))
    for i in range(29):
        if i % 2 == 0:
            insert_message(conv.id, "user", f"t{i}")
        else:
            insert_message(conv.id, "assistant", f"t{i}", model)
    insert_message(conv.id, "assistant", "last", model, prompt_tokens)
    return conv, reply_ids


def message_rows(conversation_id):
    dbmod.db().q_messages.perform(conversation_id)
    return {row.id: row for row in dbmod.db().q_messages.fetchall()}
