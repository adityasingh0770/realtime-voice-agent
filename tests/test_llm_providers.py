"""LLM clients against a fake HTTP server: streaming, limits, field fallback, provider failover."""
import json

import httpx
import pytest

from server.llm.budget import RateLimited, TokenBudget
from server.llm.chat import ProviderError
from server.llm.fallback import FallbackLLM
from server.llm.groq import GroqLLM
from server.llm.openai import OpenAILLM

IMG = [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]}]
TXT = [{"role": "user", "content": "hello"}]


def sse(*texts, usage=None):
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': t}}]})}" for t in texts]
    if usage:
        lines.append(f"data: {json.dumps({'choices': [], 'usage': usage})}")
    lines.append("data: [DONE]")
    return httpx.Response(200, text="\n\n".join(lines) + "\n\n",
                          headers={"content-type": "text/event-stream"})


class FakeAPI:
    """Records each request body and answers with the next scripted response."""

    def __init__(self, *responses):
        self.responses, self.bodies = list(responses), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        self.bodies.append(json.loads(request.content))
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return r() if callable(r) else r


def err(status, message, code=None):
    return httpx.Response(status, json={"error": {"message": message, "code": code}})


async def collect(llm, messages):
    return "".join([c.text async for c in llm.stream(messages)])


async def test_openai_streams_with_low_detail_images_and_usage():
    api = FakeAPI(sse("A red ", "mug.", usage={"prompt_tokens": 120, "completion_tokens": 3}))
    llm = OpenAILLM("k", "gpt-4.1-mini", budget=TokenBudget(100000, 300),
                    transport=httpx.MockTransport(api))
    assert await collect(llm, IMG) == "A red mug."
    body = api.bodies[0]
    assert body["stream_options"] == {"include_usage": True}
    assert body["messages"][0]["content"][1]["image_url"]["detail"] == "low"
    assert "reasoning_effort" not in body  # not sent unless configured
    assert IMG[0]["content"][1]["image_url"].get("detail") is None  # caller's messages untouched
    await llm.aclose()


async def test_rejected_optional_field_is_dropped_and_retried_once():
    api = FakeAPI(err(400, "Unsupported parameter: 'reasoning_effort' is not supported with this model."),
                  sse("ok"))
    llm = GroqLLM("k", "m", reasoning_effort="none", transport=httpx.MockTransport(api))
    assert await collect(llm, TXT) == "ok"
    assert "reasoning_effort" in api.bodies[0] and "reasoning_effort" not in api.bodies[1]
    assert await collect(llm, TXT) == "ok"
    assert "reasoning_effort" not in api.bodies[2]  # remembered: no extra round trip next time
    await llm.aclose()


async def test_groq_daily_limit_blocks_images_and_per_minute_limit_syncs():
    daily = err(429, "Rate limit reached on tokens per day (TPD): Limit 200000, Used 199900, "
                     "Requested 1900. Please try again in 1m30s.")
    b = TokenBudget(7000)
    llm = GroqLLM("k", "m", budget=b, transport=httpx.MockTransport(FakeAPI(daily)))
    with pytest.raises(RateLimited):
        await collect(llm, TXT)
    assert 80 < b.daily_blocked_s() <= 90

    minute = err(429, "Rate limit reached on tokens per minute (TPM): Limit 7000, Used 6500, "
                      "Requested 1900. Please try again in 9s.")
    b2 = TokenBudget(7000)
    llm2 = GroqLLM("k", "m", budget=b2, transport=httpx.MockTransport(FakeAPI(minute)))
    with pytest.raises(RateLimited):
        await collect(llm2, TXT)
    assert b2.daily_blocked_s() == 0 and b2.used() >= 6450
    await llm.aclose(); await llm2.aclose()


async def test_no_credit_or_bad_key_is_a_provider_error_not_a_rate_limit():
    for resp in (err(429, "You exceeded your current quota, please check your plan.", "insufficient_quota"),
                 err(401, "Incorrect API key provided.")):
        llm = OpenAILLM("k", "m", transport=httpx.MockTransport(FakeAPI(resp)))
        with pytest.raises(ProviderError):
            await collect(llm, TXT)
        await llm.aclose()


async def test_fallback_switches_to_backup_and_stays_there_while_primary_is_limited():
    limited = err(429, "Rate limit reached on tokens per minute (TPM): Limit 7000, Used 7000. "
                       "Please try again in 20s.")
    p_api, b_api = FakeAPI(limited), FakeAPI(sse("from ", "backup"))
    primary = GroqLLM("k", "qwen", budget=TokenBudget(7000), transport=httpx.MockTransport(p_api))
    backup = OpenAILLM("k", "gpt", transport=httpx.MockTransport(b_api))
    llm = FallbackLLM(primary, backup)

    assert llm.budget is primary.budget  # nothing known yet: next request goes to Groq
    assert await collect(llm, IMG) == "from backup"  # one answer, no apology
    assert llm.last_model == "gpt" and len(p_api.bodies) == 1
    assert llm.budget is backup.budget  # vision gate now sees OpenAI's (large) budget
    assert await collect(llm, IMG) == "from backup"
    assert len(p_api.bodies) == 1  # Groq not retried during its back-off window
    await llm.aclose()


async def test_fallback_prefers_primary_when_it_is_healthy():
    p_api, b_api = FakeAPI(sse("fast")), FakeAPI(sse("slow"))
    llm = FallbackLLM(GroqLLM("k", "qwen", transport=httpx.MockTransport(p_api)),
                      OpenAILLM("k", "gpt", transport=httpx.MockTransport(b_api)))
    assert await collect(llm, TXT) == "fast" and llm.last_model == "qwen" and not b_api.bodies
    await llm.aclose()


async def test_fallback_goes_straight_to_backup_while_primary_daily_quota_is_out():
    p_api, b_api = FakeAPI(sse("never")), FakeAPI(sse("backup"))
    primary = GroqLLM("k", "qwen", budget=TokenBudget(7000), transport=httpx.MockTransport(p_api))
    primary.budget.on_daily_limit(600)
    llm = FallbackLLM(primary, OpenAILLM("k", "gpt", transport=httpx.MockTransport(b_api)))
    assert await collect(llm, IMG) == "backup" and not p_api.bodies
    await llm.aclose()


def test_provider_selection_from_env(monkeypatch):
    from server.config import load_settings
    from server.main import build_llm

    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("OPENAI_API_KEY", "o")
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    s = load_settings()
    assert s.llm_provider == "groq+openai" and "openai_api_key" not in s.public()
    assert isinstance(build_llm(s), FallbackLLM)

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    assert isinstance(build_llm(load_settings()), OpenAILLM)

    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    s = load_settings()
    assert s.llm_provider == "groq" and isinstance(build_llm(s), GroqLLM)
