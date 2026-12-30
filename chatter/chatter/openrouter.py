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


def _no_text_detail(data):
    """Facts from a 200 whose assistant content is not a string.

    The reasoning text itself stays out. Its presence is the fact.
    """
    choice = data["choices"][0]
    message = choice.get("message") or {}
    content = message.get("content")
    if content is None:
        kind = "null"
    elif isinstance(content, list):
        kind = f"a list of {len(content)}"
    else:
        kind = type(content).__name__
    parts = [f"content is {kind}"]
    model = data.get("model")
    if model:
        parts.append(f"model={model}")
    finish = choice.get("finish_reason")
    if finish:
        parts.append(f"finish_reason={finish}")
    native = choice.get("native_finish_reason")
    if native and native != finish:
        parts.append(f"native_finish_reason={native}")
    error = choice.get("error") or data.get("error")
    if error:
        text = str(error).strip()
        if text:
            parts.append(f"error={text[:200]}")
    refusal = message.get("refusal")
    if isinstance(refusal, str) and refusal.strip():
        parts.append(f"refusal={refusal.strip()[:200]}")
    present = [
        key for key in (
            "reasoning", "reasoning_content", "reasoning_details", "tool_calls",
        )
        if message.get(key)
    ]
    if present:
        parts.append("message has " + ", ".join(present))
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = details.get("reasoning_tokens")
    if reasoning_tokens:
        parts.append(f"reasoning_tokens={reasoning_tokens}")
    return ", ".join(parts)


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
    """POST messages to OpenRouter. Returns Box(text, model, prompt_tokens, completion_tokens).

    json_object asks the model for one JSON object, via response_format
    type json_object. The reply stays the raw content string. Chat,
    regenerate, and extract leave the flag off. prompt_tokens and
    completion_tokens are the usage counts from this response, or None
    when the response lacks them. transport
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
        detail = _no_text_detail(data)
        _LOGGER.warning(f"OpenRouter returned no text: {detail}")
        raise OpenRouterError(f"OpenRouter returned no text: {detail}")
    real_model = data.get("model") or model
    usage = data.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    if prompt_tokens is not None:
        prompt_tokens = int(prompt_tokens)
    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is not None:
        completion_tokens = int(completion_tokens)
    _LOGGER.info(f"OpenRouter model={real_model} prompt_tokens={prompt_tokens}")
    return Box(
        text=content, model=real_model, prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
