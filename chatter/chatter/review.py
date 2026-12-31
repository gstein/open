"""Review one digest against its prior: fields, carried-over items, repeated phrases, facts.

Pure functions over digest text. Nothing here reads the database or
knows the page; compact_page builds the panel from what these return.
"""

from __future__ import annotations

import json
import re

from box import Box

# Starting values, not yet reviewed. A digest at or above DIGEST_FLAG of
# the characters it folded saved nothing worth the call. A digest whose
# phrases are at or above REPEATED_FLAG also in its prior mostly copied
# the prior forward.
DIGEST_FLAG = 0.90
REPEATED_FLAG = 0.60

PHRASE_WORDS = 5
_WORD = re.compile(r"[a-z0-9]+")


def _object(text):
    """The digest's JSON object, or None when the text is not one."""
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _strings(value):
    """Every string inside a JSON value, in document order."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def phrases(text):
    """The distinct five-word phrases in a digest's text.

    Words are runs of letters and digits, lowercased, over every string
    in the JSON. Text that is not JSON is taken as one string.
    """
    source = _object(text)
    words = _WORD.findall(" ".join(_strings(source if source is not None else text)).lower())
    return {
        " ".join(words[i:i + PHRASE_WORDS])
        for i in range(len(words) - PHRASE_WORDS + 1)
    }


def repeated(text, prior_text):
    """The share of the digest's phrases also in its prior's text.

    None without a prior, or when the digest has no phrase to count.
    """
    if not prior_text:
        return None
    own = phrases(text)
    if not own:
        return None
    return len(own & phrases(prior_text)) / len(own)


def fields(text, prior_text=None):
    """The digest's fields for display, in the order the model wrote them.

    Each is Box(name, line, entries). A string field has its value in line
    and no entries. A list field has one Box(text, carried) per item and no
    line; carried marks an item identical to one in the prior's list of
    the same name. Anything else is shown as JSON in line. Text that is
    not a JSON object is one field named text.
    """
    digest = _object(text)
    if digest is None:
        return [Box(name="text", line=text or "", entries=[])]
    prior = (prior_text and _object(prior_text)) or {}
    out = []
    for name, value in digest.items():
        if isinstance(value, list):
            earlier = prior.get(name)
            seen = set(earlier) if isinstance(earlier, list) else set()
            entries = [
                Box(text=item if isinstance(item, str) else json.dumps(item, ensure_ascii=False),
                    carried=item in seen)
                for item in value
            ]
            out.append(Box(name=name, line=None, entries=entries))
        elif isinstance(value, str):
            out.append(Box(name=name, line=value, entries=[]))
        else:
            out.append(Box(name=name, line=json.dumps(value, ensure_ascii=False), entries=[]))
    return out


def carried_count(digest_fields):
    """How many list items across the fields are carried over."""
    return sum(item.carried for field in digest_fields for item in field.entries)


def facts(folded_chars, text_chars, repeated_share, chars_per_token):
    """The facts row: Box(label, value, flagged) each, flagged at the two levels."""
    out = [Box(
        label="Folded → digest",
        value=f"{folded_chars:,} → {text_chars:,} chars",
        flagged=False,
    )]
    if folded_chars:
        share = text_chars / folded_chars
        value = f"{100 * share:.1f}%"
        if share >= DIGEST_FLAG:
            value += " (no saving)"
        out.append(Box(label="Digest / folded", value=value, flagged=share >= DIGEST_FLAG))
    else:
        out.append(Box(label="Digest / folded", value="n/a", flagged=False))
    if repeated_share is None:
        out.append(Box(label="Repeated from prior", value="no prior", flagged=False))
    else:
        out.append(Box(
            label="Repeated from prior",
            value=f"{100 * repeated_share:.0f}%",
            flagged=repeated_share >= REPEATED_FLAG,
        ))
    saved = round((folded_chars - text_chars) / chars_per_token)
    out.append(Box(
        label="Tokens saved",
        value=f"~{saved:,}" if saved > 0 else "none",
        flagged=saved <= 0,
    ))
    return out
