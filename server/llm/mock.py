"""Offline LLM stand-in with realistic timing (time-to-first-token, token rate)."""
from __future__ import annotations

import asyncio
from typing import AsyncIterator

from .budget import RateLimited, TokenBudget
from .groq import LLMChunk


class MockLLM:
    def __init__(self, ttft_ms: float = 180.0, tokens_per_s: float = 400.0,
                 budget: TokenBudget | None = None, provider_limit: int = 0):
        self.ttft = ttft_ms / 1000
        self.tok_dt = 1 / tokens_per_s
        self.model = "mock"
        self.budget = budget or TokenBudget(0)
        # emulates the provider's own per-minute input limit (0 = unlimited)
        self._provider = TokenBudget(provider_limit, safety=1.0)
        self.requests: list[int] = []  # images per request, for tests

    async def warmup(self) -> None:
        pass

    async def stream(self, messages: list[dict]) -> AsyncIterator[LLMChunk]:
        user = messages[-1]["content"]
        if isinstance(user, list):
            text = next((p["text"] for p in user if p.get("type") == "text"), "")
            n_img = sum(1 for p in user if p.get("type") == "image_url")
        else:
            text, n_img = user, 0
        cost = self.budget.estimate(messages)
        if self._provider.enabled and not self._provider.can_afford(cost):
            used = self._provider.used()
            self.budget.on_rate_limited(1.0, used)
            raise RateLimited(f"mock 429: Used {used}, Requested {cost}", 1.0)
        self._provider.spend(cost)
        self.budget.spend(cost)
        self.requests.append(n_img)
        question = text.split("User said:")[-1].strip().strip('"')
        reply = (f"This is a mock reply. You asked: {question} "
                 f"I received {n_img} image{'s' if n_img != 1 else ''}, and the pipeline is "
                 f"streaming this answer sentence by sentence to the speech engine.")
        await asyncio.sleep(self.ttft)
        words = reply.split(" ")
        for i, w in enumerate(words):
            yield LLMChunk(w + (" " if i < len(words) - 1 else ""))
            await asyncio.sleep(self.tok_dt)
        yield LLMChunk("", {"prompt_tokens": cost, "completion_tokens": len(words)})

    async def aclose(self) -> None:
        pass
