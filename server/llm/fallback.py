"""Two providers, one voice: the primary answers when it can, the backup the moment it can't.

The primary (Groq) has the fastest first token but small free-tier limits; the backup
(OpenAI) has large limits. A request goes to the primary unless it is known to be
limited right now (a recent 429, its daily quota, or too little per-minute budget for
an image turn); a 429 or provider error *before any text* re-sends the same request to
the backup, so the user hears an answer instead of an apology. Once text has been
spoken the error propagates: two half-answers would be worse than one.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncIterator

from .budget import RateLimited
from .chat import LLMChunk, ProviderError

log = logging.getLogger("llm.fallback")


class FallbackLLM:
    def __init__(self, primary, backup):
        self.primary, self.backup = primary, backup
        self._primary_off_until = 0.0
        self.last_model: str | None = None  # which model produced the latest answer

    @property
    def model(self) -> str:
        return f"{self.primary.model} (fallback {self.backup.model})"

    def primary_available(self) -> bool:
        b = self.primary.budget
        if time.perf_counter() < self._primary_off_until or b.daily_blocked_s() > 0:
            return False
        return not b.enabled or b.can_afford(b.estimate_turn(1))

    def _active(self):
        return self.primary if self.primary_available() else self.backup

    @property
    def budget(self):
        """The budget of whichever provider will take the next request (vision gate, speculation)."""
        return self._active().budget

    async def warmup(self) -> None:
        await asyncio.gather(self.primary.warmup(), self.backup.warmup(), return_exceptions=True)

    async def stream(self, messages: list[dict]) -> AsyncIterator[LLMChunk]:
        if self.primary_available():
            produced = False
            try:
                self.last_model = self.primary.model
                async for c in self.primary.stream(messages):
                    produced = produced or bool(c.text)
                    yield c
                return
            except (RateLimited, ProviderError) as e:
                if produced:
                    raise
                off = 600.0 if isinstance(e, ProviderError) else min(max(e.retry_after_s or 30.0, 5.0), 600.0)
                self._primary_off_until = time.perf_counter() + off
                log.warning("%s unavailable for %.0fs (%s); using %s", self.primary.model, off,
                            str(e)[:120], self.backup.model)
        self.last_model = self.backup.model
        async for c in self.backup.stream(messages):
            yield c

    async def aclose(self) -> None:
        await asyncio.gather(self.primary.aclose(), self.backup.aclose(), return_exceptions=True)
