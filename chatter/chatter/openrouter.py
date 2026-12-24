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


def _failure_text(exc):
    """Class names, and any message, along the cause chain.

    A transport error often carries an empty string. The useful bit is the
    class name of this error and of the anyio or timeout error under it.
    """
    parts = []
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        name = type(current).__name__
        text = str(current).strip()
        piece = f"{name}: {text}" if text and text != name else name
        if not parts or parts[-1] != piece:
            parts.append(piece)
        current = current.__cause__
    return " from ".join(parts)


async def complete(cfg, model: str, messages: list[dict], *, json_object=False, transport=None) -> Box:
    """POST messages to OpenRouter. Returns Box(text, model, prompt_tokens).

    json_object asks the model for one JSON object, via response_format
    type json_object. The reply stays the raw content string. Chat,
    regenerate, and extract leave the flag off. prompt_tokens is the usage
    count from this response, or None when the response has none. transport
    is an httpx transport. Tests pass a MockTransport. Left None, httpx
    opens the network. HTTP failures are raised as OpenRouterError.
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
    if json_object:
        # OpenRouter chat completions accept this. A schema is a different type.
        body["response_format"] = {"type": "json_object"}
    shape = " json_object" if json_object else ""
    _LOGGER.info(f"OpenRouter model={model} messages={len(messages)}{shape}")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(240.0, connect=30.0), transport=transport) as client:
            response = await client.post(CHAT_URL, headers=headers, json=body)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as e:
        detail = e.response.text[:300] if e.response is not None else str(e)
        status = e.response.status_code if e.response is not None else "unknown"
        raise OpenRouterError(f"OpenRouter returned HTTP {status}: {detail}") from e
    except httpx.HTTPError as e:
        detail = _failure_text(e)
        _LOGGER.warning(f"OpenRouter transport failed: {detail}")
        raise OpenRouterError(f"OpenRouter request failed: {detail}") from e
    if "choices" not in data:
        raise OpenRouterError(f"OpenRouter returned no choices: {data.get('error') or data}")
    content = data["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise OpenRouterError("OpenRouter returned no text")
    real_model = data.get("model") or model
    usage = data.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    if prompt_tokens is not None:
        prompt_tokens = int(prompt_tokens)
    _LOGGER.info(f"OpenRouter model={real_model} prompt_tokens={prompt_tokens}")
    return Box(text=content, model=real_model, prompt_tokens=prompt_tokens)
