"""OpenAI chat-completions. Much higher limits than a free tier and far cheaper images:
with `detail="low"` an image is a small fixed token cost, and our keyframes/mosaic are
already at most 512 px, which is exactly what low detail looks at, so nothing is lost.
"""
from __future__ import annotations

from .budget import TokenBudget
from .chat import ChatCompletionsLLM


class OpenAILLM(ChatCompletionsLLM):
    name = "openai"
    BASE = "https://api.openai.com/v1"

    def __init__(self, api_key: str, model: str, max_tokens: int = 150, temperature: float = 0.4,
                 reasoning_effort: str = "", budget: TokenBudget | None = None,
                 image_detail: str = "low", base_url: str | None = None, **kw):
        super().__init__(base_url or self.BASE, api_key, model, max_tokens, temperature,
                         reasoning_effort, include_usage=True, budget=budget, **kw)
        self.image_detail = image_detail

    def _payload(self, messages: list[dict]) -> dict:
        p = super()._payload(messages)
        if self.image_detail:
            p["messages"] = [_with_detail(m, self.image_detail) for m in messages]
        return p


def _with_detail(m: dict, detail: str) -> dict:
    c = m.get("content")
    if not isinstance(c, list):
        return m
    parts = [{**p, "image_url": {**p["image_url"], "detail": detail}}
             if p.get("type") == "image_url" else p for p in c]
    return {**m, "content": parts}
