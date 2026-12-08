"""One chat-completions call to OpenRouter. No sampling overrides."""

from __future__ import annotations

import logging

import httpx
from box import Box

_LOGGER = logging.getLogger(__name__)

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


class MissingKey(Exception):
    """openrouter.api_key is absent or still the example placeholder."""


class OpenRouterError(Exception):
    """The provider answered, but not with assistant text."""


def build_messages(prompt_text: str, history: list, user_text: str) -> list[dict]:
    """System message, then this conversation's own turns, then the new user text.

    prompt_text is the snapshot stored on the conversation. Nothing else is
    added to the system message.
    """
    messages = [{"role": "system", "content": prompt_text}]
    for row in history:
        messages.append({"role": row.role, "content": row.content})
    messages.append({"role": "user", "content": user_text})
    return messages


async def complete(cfg, model: str, messages: list[dict], *, transport=None) -> Box:
    """POST messages to OpenRouter. Returns Box(text, model).

    transport is an httpx transport. Tests pass a MockTransport. Left None,
    httpx opens the network.
    """
    key = str(cfg.openrouter.api_key).strip()
    if not key or key.startswith("sk-or-..."):
        raise MissingKey("config.yaml openrouter.api_key is missing")
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": cfg.openrouter.referer,
        "X-Title": cfg.openrouter.title,
    }
    body = {"model": model, "messages": messages}
    _LOGGER.info(f"OpenRouter model={model} messages={len(messages)}")
    async with httpx.AsyncClient(timeout=httpx.Timeout(240.0, connect=30.0), transport=transport) as client:
        response = await client.post(CHAT_URL, headers=headers, json=body)
        response.raise_for_status()
        data = response.json()
    if "choices" not in data:
        raise OpenRouterError(f"OpenRouter returned no choices: {data.get('error') or data}")
    content = data["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise OpenRouterError("OpenRouter returned no text")
    real_model = data.get("model") or model
    return Box(text=content, model=real_model)
