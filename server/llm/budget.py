"""Client-side ledger of the provider's input-token rate limit.

Groq's free tier allows ~7,000 input tokens per minute for the vision model, and one
image costs ~1,800 tokens whatever its size. Without a ledger, speculative runs
spend the budget and the real answer gets HTTP 429, so the agent goes silent.

The budget lets the turn manager decide *before* sending a request:
  * speculate only if the budget can also cover the committed answer;
  * reserve image quota for real visual answers; local checks can bypass this ledger;
  * report exhausted image quota rather than silently stripping visual evidence;
  * after a 429, respect the provider's "try again in Xs" hint.

The per-image cost is learned from the `usage` the provider returns.
"""
from __future__ import annotations

import re
import time

_RETRY_RE = re.compile(r"(?:try again|retry) in\s+((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)\s*)+)", re.I)
_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", re.I)
_UNIT_S = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
_USED_RE = re.compile(r"Used (\d+)")


class RateLimited(RuntimeError):
    def __init__(self, message: str, retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


def parse_retry_after(body: str, header: str | None = None) -> float | None:
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    m = _RETRY_RE.search(body or "")
    if not m:
        return None
    # "9.5s", "450ms", "1m30s", "2h3m4.5s" (Groq writes longer waits in minutes/hours)
    return sum(float(v) * _UNIT_S[u.lower()] for v, u in _PART_RE.findall(m.group(1)))


def parse_provider_used(body: str) -> int | None:
    m = _USED_RE.search(body or "")
    return int(m.group(1)) if m else None


def count_images(messages: list[dict]) -> int:
    n = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            n += sum(1 for p in c if p.get("type") == "image_url")
    return n


def text_chars(messages: list[dict]) -> int:
    n = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            n += len(c)
        elif isinstance(c, list):
            n += sum(len(p.get("text", "")) for p in c if p.get("type") == "text")
    return n


class TokenBudget:
    """Token bucket mirroring the provider's input-tokens-per-minute limit.

    Groq meters ITPM as a bucket that refills continuously (limit/60 tokens per second):
    a 429 saying "Used 5,826 ... try again in 9.0s" matches exactly the time to refill
    the missing tokens at 7,000/60 per second. A sliding 60 s window would be far too
    pessimistic after a burst. `limit_per_min <= 0` disables the budget.
    """

    def __init__(self, limit_per_min: int, image_tokens: int = 1816, safety: float = 0.95):
        self.limit = int(limit_per_min * safety) if limit_per_min > 0 else 0
        self.rate = self.limit / 60.0  # tokens regained per second
        self.image_tokens = image_tokens
        self._level = float(self.limit)
        self._t = time.perf_counter()
        self.rate_limited = 0  # 429s seen
        self.last_retry_after_s: float | None = None
        self._daily_blocked_until = 0.0  # daily quota exhausted: no image requests until then

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def estimate(self, messages: list[dict]) -> int:
        return count_images(messages) * self.image_tokens + text_chars(messages) // 4 + 20

    def estimate_turn(self, n_images: int, history_chars: int = 0) -> int:
        return n_images * self.image_tokens + (history_chars + 900) // 4

    def _refill(self) -> None:
        now = time.perf_counter()
        self._level = min(float(self.limit), self._level + (now - self._t) * self.rate)
        self._t = now

    def available(self) -> float:
        if not self.enabled:
            return float("inf")
        self._refill()
        return self._level

    def used(self) -> int:
        return int(self.limit - self.available()) if self.enabled else 0

    def can_afford(self, tokens: int, reserve: int = 0) -> bool:
        return self.available() >= tokens + reserve

    def seconds_until(self, tokens: int) -> float:
        """How long until `tokens` fit (0 if they fit now)."""
        if not self.enabled:
            return 0.0
        return max(0.0, (tokens - self.available()) / self.rate)

    def spend(self, tokens: int) -> list:
        """Record a request now; returns a handle so the estimate can be corrected."""
        entry = [time.perf_counter(), int(tokens)]
        if self.enabled:
            self._refill()
            self._level -= tokens
        return entry

    def refund(self, entry: list) -> None:
        """The provider rejected the request: it consumed nothing."""
        if self.enabled:
            self._level += entry[1]
        entry[1] = 0

    def settle(self, entry: list, actual_prompt_tokens: int | None, n_images: int,
               text_tokens_est: int) -> None:
        """Replace the estimate with the real count and learn the per-image cost."""
        if actual_prompt_tokens is None:
            return
        if self.enabled:
            self._level -= int(actual_prompt_tokens) - entry[1]
        entry[1] = int(actual_prompt_tokens)
        if n_images > 0:
            per_image = (actual_prompt_tokens - text_tokens_est) / n_images
            if 200 < per_image < 10000:
                self.image_tokens = int(0.7 * self.image_tokens + 0.3 * per_image)

    def on_rate_limited(self, retry_after_s: float | None, provider_used: int | None) -> None:
        """Sync with what the provider says was used: other clients of the same key
        (a second browser tab, a benchmark) spend from the same bucket."""
        self.rate_limited += 1
        self.last_retry_after_s = retry_after_s
        if provider_used is not None and self.enabled:
            self._refill()
            self._level = min(self._level, float(self.limit - provider_used))

    def on_daily_limit(self, retry_after_s: float | None) -> None:
        """Daily (TPD) quota exhausted. Images cost ~1,800 tokens each, so stop sending them
        until the provider's retry time; text-only answers may still fit."""
        self.rate_limited += 1
        wait = retry_after_s if retry_after_s else 600.0
        self._daily_blocked_until = max(self._daily_blocked_until, time.perf_counter() + wait)

    def daily_blocked_s(self) -> float:
        return max(0.0, self._daily_blocked_until - time.perf_counter())

    def snapshot(self) -> dict:
        return {"limit": self.limit, "available": int(self.available()) if self.enabled else None,
                "image_tokens": self.image_tokens, "rate_limited": self.rate_limited,
                "daily_blocked_s": round(self.daily_blocked_s())}
