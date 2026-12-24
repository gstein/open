"""One compaction clump, or one L2 span: the request, and the check of the reply.

Nothing here calls a model or writes a message row. The text is the LLM's
reply. A reply that fails the shape check is not rewritten into a
cleaner object.
"""

from __future__ import annotations

import json

from box import Box


def clump_messages(system_text, clump):
    """The chat-completion messages sent to the compressor LLM for one clump.

    previous_record is omitted on the opening. When present it is the prior
    LLM reply, embedded as an object so this call can read its fields.
    exchanges are the raw lines, in order, role and content only.
    """
    body = {}
    if clump.previous_record:
        body["previous_record"] = json.loads(clump.previous_record)
    body["exchanges"] = [
        {"role": row.role, "content": row.content} for row in clump.exchanges
    ]
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
    ]


def accept_record(text):
    """Box(text=original) when the LLM reply has the four fields, else Box(reason=...).

    `text` is the completion string and is returned unchanged. present and
    changed are arrays of strings. where and clock are strings, and clock
    may be empty. No message row is read or written.
    """
    try:
        record = json.loads(text)
    except json.JSONDecodeError:
        return Box(reason="not JSON")
    if not isinstance(record, dict):
        return Box(reason="not an object")
    reason = _shape(record)
    if reason:
        return Box(reason=reason)
    return Box(text=text)


def l2_messages(system_text, group):
    """The chat-completion messages sent to the compressor LLM for one L2 span.

    previous_l2 is omitted on the first span. When present it is the prior
    LLM reply, embedded as an object. span is this block in order: user
    lines as written, and assistant records from the first compaction.
    """
    body = {}
    if group.previous_l2:
        body["previous_l2"] = json.loads(group.previous_l2)
    span = []
    for row in group.exchanges:
        if row.role == "assistant":
            span.append({"role": "assistant", "record": json.loads(row.content)})
        else:
            span.append({"role": "user", "content": row.content})
    body["span"] = span
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
    ]


def accept_l2(text):
    """Box(text=original) when the LLM reply has the six fields, else Box(reason=...).

    `text` is the completion string and is returned unchanged. present,
    characters, locations, changed, and residue are arrays of strings.
    where is a string. There is no clock. No message row is read or written.
    """
    try:
        record = json.loads(text)
    except json.JSONDecodeError:
        return Box(reason="not JSON")
    if not isinstance(record, dict):
        return Box(reason="not an object")
    reason = _l2_shape(record)
    if reason:
        return Box(reason=reason)
    return Box(text=text)


def _string_list(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _shape(record):
    """None when this LLM object has the four fields, else a reason string."""
    if "present" not in record:
        return "present is missing"
    if not _string_list(record["present"]):
        return "present is not an array of strings"
    if "where" not in record:
        return "where is missing"
    if not isinstance(record["where"], str):
        return "where is not a string"
    if "clock" not in record:
        return "clock is missing"
    if not isinstance(record["clock"], str):
        return "clock is not a string"
    if "changed" not in record:
        return "changed is missing"
    if not _string_list(record["changed"]):
        return "changed is not an array of strings"
    return None


def _l2_shape(record):
    """None when this LLM object has the six fields, else a reason string."""
    for key in ("present", "characters", "locations", "changed", "residue"):
        if key not in record:
            return f"{key} is missing"
        if not _string_list(record[key]):
            return f"{key} is not an array of strings"
    if "where" not in record:
        return "where is missing"
    if not isinstance(record["where"], str):
        return "where is not a string"
    return None
