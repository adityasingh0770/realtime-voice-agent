"""Gemini text/vision streaming through Google's OpenAI-compatible endpoint.

Uses the existing cancellable HTTP stream; no extra SDK or speech changes.
Model access and free-tier quotas belong to the user's Google project.
"""
from __future__ import annotations

import json
import re

from .budget import TokenBudget, parse_retry_after
from .chat import ChatCompletionsLLM, ProviderError


class GeminiLLM(ChatCompletionsLLM):
    name = "gemini"
    BASE = "https://generativelanguage.googleapis.com/v1beta/openai"

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite",
                 max_tokens: int = 1024, temperature: float = 0.4,
                 reasoning_effort: str = "minimal", budget: TokenBudget | None = None, **kw):
        super().__init__(self.BASE, api_key, model, max_tokens, temperature,
                         reasoning_effort, include_usage=True, budget=budget, **kw)

    def _on_429(self, body: str, retry_header: str | None):
        # Google returns QuotaFailure / RetryInfo details, rather than Groq's TPD text.
        try:
            error = json.loads(body).get("error", {})
            details = error.get("details", []) if isinstance(error, dict) else []
        except (ValueError, AttributeError):
            details = []
        retry = parse_retry_after(body, retry_header)
        violations = []
        for detail in details:
            if not isinstance(detail, dict):
                continue
            violations.extend(detail.get("violations", []))
            delay = detail.get("retryDelay")
            if retry is None and isinstance(delay, str) and delay.endswith("s"):
                try:
                    retry = max(0.0, float(delay[:-1]))
                except ValueError:
                    pass
        if any(str(v.get("quotaValue")) == "0" for v in violations if isinstance(v, dict)):
            return ProviderError("gemini: this project has zero quota for the selected model. "
                                 "Check free-tier model access and project eligibility in AI Studio.")
        daily = bool(re.search(r"per[ _-]?day", body, re.I))
        return super()._on_429(body + (" RPD" if daily else ""),
                               str(retry) if retry is not None else retry_header)
