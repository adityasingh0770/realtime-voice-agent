"""Groq chat-completions (OpenAI-compatible) with streaming, over a warm HTTP connection.

Latency notes:
  * one long-lived httpx client per process with a long keep-alive, plus
    `warmup()` called when the user *starts* speaking, so the TLS handshake is
    never on the critical path;
  * `reasoning_effort="none"` turns off Qwen3 "thinking" (pure latency for a
    voice turn); if the model rejects the field we drop it and retry once;
  * any <think>...</think> text that still leaks through is stripped downstream.

Rate limits: every request is recorded in a `TokenBudget` (input tokens per minute),
corrected with the real `usage`, and an HTTP 429 becomes `RateLimited` with the
provider's retry hint, so callers can degrade instead of going silent.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

from .budget import RateLimited, TokenBudget, count_images, parse_provider_used, parse_retry_after, text_chars

log = logging.getLogger("llm.groq")


@dataclass
class LLMChunk:
    text: str = ""
    usage: dict | None = None


class GroqLLM:
    BASE = "https://api.groq.com/openai/v1"

    def __init__(self, api_key: str, model: str, max_tokens: int = 150, temperature: float = 0.4,
                 reasoning_effort: str = "none", budget: TokenBudget | None = None):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort or None
        self._client = httpx.AsyncClient(
            base_url=self.BASE,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(30.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=300),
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

    async def stream(self, messages: list[dict]) -> AsyncIterator[LLMChunk]:
        payload = {
            "model": self.model, "messages": messages, "stream": True,
            "max_completion_tokens": self.max_tokens, "temperature": self.temperature,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        b = self.budget
        n_img = count_images(messages)
        text_est = text_chars(messages) // 4 + 20
        for attempt in range(2):
            self._last_use = time.perf_counter()
            entry = b.spend(b.estimate(messages))
            async with self._client.stream("POST", "/chat/completions", json=payload) as r:
                if r.status_code != 200:
                    b.refund(entry)  # rejected requests do not consume the provider's budget
                    body = (await r.aread()).decode(errors="replace")
                    if attempt == 0 and r.status_code == 400 and "reasoning" in body:
                        log.warning("model rejected reasoning_effort; retrying without it")
                        payload.pop("reasoning_effort", None)
                        self.reasoning_effort = None
                        continue
                    if r.status_code == 429:
                        retry = parse_retry_after(body, r.headers.get("retry-after"))
                        # only the per-minute meter maps onto the bucket; a daily (TPD) limit does not
                        if "per day" in body or "TPD" in body:
                            b.on_daily_limit(retry)
                        else:
                            per_minute = "per minute" in body or "ITPM" in body or "TPM" in body
                            b.on_rate_limited(retry, parse_provider_used(body) if per_minute else None)
                        log.warning("Groq rate limit (retry in %.1fs, ledger %s)", retry or -1,
                                    b.snapshot())
                        raise RateLimited(f"Groq HTTP 429: {body[:200]}", retry)
                    raise RuntimeError(f"Groq HTTP {r.status_code}: {body[:400]}")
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
                    text = (choices[0].get("delta") or {}).get("content") or "" if choices else ""
                    if text or usage:
                        yield LLMChunk(text, usage)
                return

    async def aclose(self) -> None:
        await self._client.aclose()
