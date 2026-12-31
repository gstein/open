"""The compaction model's request and the acceptance of its reply."""

from __future__ import annotations

import json

from box import Box

from chatter import compact
from tests.support import l1_json
from tests.support import l2_json


def test_l1_request():
    """The L1 request omits an opening prior and keeps a later one."""
    opening = Box(
        prior_text=None,
        exchanges=[
            Box(id=1, role="user", content="hello\nthere"),
            Box(id=2, role="assistant", content="hi"),
        ],
    )
    messages = compact.l1_messages("SYSTEM", opening)
    assert len(messages) == 2
    assert messages[0] == {"role": "system", "content": "SYSTEM"}
    assert messages[1]["role"] == "user"
    body = json.loads(messages[1]["content"])
    assert "previous_record" not in body
    assert body["exchanges"] == [
        {"role": "user", "content": "hello\nthere"},
        {"role": "assistant", "content": "hi"},
    ]

    stored = l1_json(clock="evening")
    later = Box(
        prior_text=stored,
        exchanges=[Box(id=3, role="user", content="next")],
    )
    later_body = json.loads(compact.l1_messages("SYSTEM", later)[1]["content"])
    assert later_body["previous_record"]["clock"] == "evening"
    assert list(later_body) == ["previous_record", "exchanges"]


def test_l2_request():
    """The L2 request omits an opening prior and embeds L1 digests as objects, not text."""
    opening = Box(
        prior_text=None,
        exchanges=[
            Box(id=1, role="user", content="hello\nthere"),
            Box(id=2, role="assistant", content=l1_json()),
        ],
    )
    messages = compact.l2_messages("SYSTEM", opening)
    assert messages[0] == {"role": "system", "content": "SYSTEM"}
    body = json.loads(messages[1]["content"])
    assert "previous_l2" not in body
    assert list(body) == ["span"]
    assert body["span"] == [
        {"role": "user", "content": "hello\nthere"},
        {"role": "assistant", "record": json.loads(l1_json())},
    ]

    later = Box(
        prior_text=l2_json(residue=["owes a favor"]),
        exchanges=[Box(id=3, role="user", content="next")],
    )
    later_body = json.loads(compact.l2_messages("SYSTEM", later)[1]["content"])
    assert later_body["previous_l2"]["residue"] == ["owes a favor"]
    assert list(later_body) == ["previous_l2", "span"]


def test_accept_l1():
    """An L1 digest is the model's text, unchanged, or a reason and no text."""
    raw = "  " + l1_json(clock="") + "\n"
    accepted = compact.accept_l1(raw)
    assert accepted.text == raw
    assert "reason" not in accepted

    extra = l1_json(note="kept")
    assert compact.accept_l1(extra).text == extra
    assert compact.accept_l1(l1_json(changed=[])).text
    assert compact.accept_l1(l1_json(present=[])).text

    rejects = {
        "": "not JSON",
        "[]": "not an object",
        "null": "not an object",
        json.dumps({"where": "", "clock": "", "changed": []}): "present is missing",
        json.dumps({"present": [1], "where": "", "clock": "", "changed": []}): "present is not an array of strings",
        json.dumps({"present": [], "clock": "", "changed": []}): "where is missing",
        json.dumps({"present": [], "where": None, "clock": "", "changed": []}): "where is not a string",
        json.dumps({"present": [], "where": "", "changed": []}): "clock is missing",
        json.dumps({"present": [], "where": "", "clock": None, "changed": []}): "clock is not a string",
        json.dumps({"present": [], "where": "", "clock": ""}): "changed is missing",
        json.dumps({"present": [], "where": "", "clock": "", "changed": [1]}): "changed is not an array of strings",
    }
    for text, reason in rejects.items():
        rejected = compact.accept_l1(text)
        assert rejected.reason == reason
        assert "text" not in rejected


def test_accept_l2():
    """An L2 digest is the model's text, unchanged, or a reason and no text."""
    raw = "  " + l2_json(where="") + "\n"
    accepted = compact.accept_l2(raw)
    assert accepted.text == raw
    assert "reason" not in accepted
    assert compact.accept_l2(l2_json(clock="evening")).text
    assert compact.accept_l2(l2_json(residue=[])).text
    assert compact.accept_l2(l2_json(present=[])).text

    base = json.loads(l2_json())
    rejects = {
        "": "not JSON",
        "[]": "not an object",
        "null": "not an object",
    }
    for key in ("present", "characters", "locations", "changed", "residue"):
        missing = dict(base)
        del missing[key]
        rejects[json.dumps(missing)] = f"{key} is missing"
        bad = dict(base)
        bad[key] = [1]
        rejects[json.dumps(bad)] = f"{key} is not an array of strings"
    missing_where = dict(base)
    del missing_where["where"]
    rejects[json.dumps(missing_where)] = "where is missing"
    bad_where = dict(base)
    bad_where["where"] = None
    rejects[json.dumps(bad_where)] = "where is not a string"
    for text, reason in rejects.items():
        rejected = compact.accept_l2(text)
        assert rejected.reason == reason, text
        assert "text" not in rejected
