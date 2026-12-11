"""Streaming client for OpenAI-compatible chat-completions APIs (Groq, OpenAI).

Latency notes:
  * one long-lived httpx client per process with a long keep-alive, plus
    `warmup()` called when the user *starts* speaking, so the TLS handshake is
    never on the critical path;
  * optional request fields that a model may reject (`reasoning_effort`,
    `temperature`, `stream_options`) are dropped and the request retried once,
    so switching models never breaks a turn;
  * any <think>...</think> text that still leaks through is stripped downstream.

Rate limits: every request is recorded in a `TokenBudget` (input tokens per minute),
corrected with the real `usage`. An HTTP 429 becomes `RateLimited` with the
provider's retry hint (per-minute limits sync the bucket, daily limits pause
image requests), so callers can degrade instead of going silent.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

from .budget import RateLimited, TokenBudget, count_images, parse_provider_used, parse_retry_after, text_chars

log = logging.getLogger("llm")

# fields a model may not support: dropped (once each) if the API rejects them with HTTP 400
_OPTIONAL_FIELDS = ("reasoning_effort", "temperature", "stream_options")


@dataclass
class LLMChunk:
    text: str = ""
    usage: dict | None = None


class ProviderError(RuntimeError):
    """The provider refused for a reason waiting will not fix (no credit, bad key, bad model)."""


class ChatCompletionsLLM:
    name = "llm"

    def __init__(self, base_url: str, api_key: str, model: str, max_tokens: int = 150,
                 temperature: float = 0.4, reasoning_effort: str = "",
                 include_usage: bool = False, budget: TokenBudget | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort or None
        self.include_usage = include_usage
        self._dropped: set[str] = set()  # optional fields this model rejected
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(30.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=300),
            transport=transport,
        )
        self._last_use = 0.0
        self.budget = budget or TokenBudget(0)

    async def warmup(self) -> None:
        """Open/refresh the pooled connection if it may have gone cold."""
        if time.perf_counter() - self._last_use < 20:
            return
        self._last_use = time.perf_counter()
        try:
            await self._client.get("/models")
        except Exception as e:  # best effort
            log.debug("warmup failed: %s", e)

    def _payload(self, messages: list[dict]) -> dict:
        p = {"model": self.model, "messages": messages, "stream": True,
             "max_completion_tokens": self.max_tokens, "temperature": self.temperature}
        if self.reasoning_effort:
            p["reasoning_effort"] = self.reasoning_effort
        if self.include_usage:
            p["stream_options"] = {"include_usage": True}
        for f in self._dropped:
            p.pop(f, None)
        return p

    def _on_429(self, body: str, retry_header: str | None) -> RateLimited | ProviderError:
        if "insufficient_quota" in body or "exceeded your current quota" in body:
            return ProviderError(f"{self.name}: no API credit left (insufficient_quota)")
        b = self.budget
        retry = parse_retry_after(body, retry_header)
        if "per day" in body or "TPD" in body or "RPD" in body:
            b.on_daily_limit(retry)  # waiting a minute will not help: stop sending images
        else:
            per_minute = "per min" in body or "TPM" in body
            b.on_rate_limited(retry, parse_provider_used(body) if per_minute else None)
        log.warning("%s rate limit (retry in %.1fs, budget %s)", self.name, retry or -1, b.snapshot())
        return RateLimited(f"{self.name} HTTP 429: {body[:200]}", retry)

    async def stream(self, messages: list[dict]) -> AsyncIterator[LLMChunk]:
        b = self.budget
        n_img = count_images(messages)
        text_est = text_chars(messages) // 4 + 20
        for _attempt in range(len(_OPTIONAL_FIELDS) + 1):
            payload = self._payload(messages)
            self._last_use = time.perf_counter()
            entry = b.spend(b.estimate(messages))
            async with self._client.stream("POST", "/chat/completions", json=payload) as r:
                if r.status_code != 200:
                    b.refund(entry)  # rejected requests do not consume the provider's budget
                    body = (await r.aread()).decode(errors="replace")
                    if r.status_code == 400:
                        bad = next((f for f in _OPTIONAL_FIELDS
                                    if f in payload and f in body and f not in self._dropped), None)
                        if bad:
                            log.warning("%s rejected '%s'; retrying without it", self.model, bad)
                            self._dropped.add(bad)
                            continue
                    if r.status_code == 429:
                        raise self._on_429(body, r.headers.get("retry-after"))
                    if r.status_code in (400, 401, 403, 404):
                        raise ProviderError(f"{self.name} HTTP {r.status_code}: {body[:300]}")
                    raise RuntimeError(f"{self.name} HTTP {r.status_code}: {body[:400]}")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    j = json.loads(data)
                    usage = (j.get("x_groq") or {}).get("usage") or j.get("usage")
                    if usage:
                        b.settle(entry, usage.get("prompt_tokens"), n_img, text_est)
                    choices = j.get("choices") or []
                    text = ((choices[0].get("delta") or {}).get("content") or "") if choices else ""
                    if text or usage:
                        yield LLMChunk(text, usage)
                return
        raise RuntimeError(f"{self.name}: request kept being rejected")

    async def aclose(self) -> None:
        await self._client.aclose()
