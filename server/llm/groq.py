"""Groq (OpenAI-compatible). Fastest first token measured from India for text (~80-130 ms),
but the free tier has a 7,000 input-tokens/min and 200,000 tokens/day limit, and one
camera image costs ~1,800 tokens there.

`reasoning_effort="none"` turns off Qwen3 "thinking", which is pure latency for a voice turn.
"""
from __future__ import annotations

from .budget import TokenBudget
from .chat import ChatCompletionsLLM, LLMChunk, ProviderError  # noqa: F401  (re-exported)


class GroqLLM(ChatCompletionsLLM):
    name = "groq"
    BASE = "https://api.groq.com/openai/v1"

    def __init__(self, api_key: str, model: str, max_tokens: int = 150, temperature: float = 0.4,
                 reasoning_effort: str = "none", budget: TokenBudget | None = None, **kw):
        super().__init__(self.BASE, api_key, model, max_tokens, temperature, reasoning_effort,
                         budget=budget, **kw)
