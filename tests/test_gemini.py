"""Gemini configuration, image streaming, and Google's structured quota errors."""
import json

import httpx
import pytest

from server.config import load_settings
from server.llm.budget import RateLimited, TokenBudget, count_images
from server.llm.chat import ProviderError
from server.llm.diagnostics import provider_status
from server.llm.gemini import GeminiLLM
from server.main import build_llm
from tests.test_llm_providers import FakeAPI, IMG, TXT, collect, err, sse


async def test_gemini_streams_original_image_and_usage_at_google_endpoint():
    api = FakeAPI(sse("A red ", "mug.", usage={"prompt_tokens": 320, "completion_tokens": 4}))
    requests = []

    def respond(request):
        requests.append(request)
        return api(request)

    llm = GeminiLLM("test-key", transport=httpx.MockTransport(respond),
                    budget=TokenBudget(10000))
    try:
        chunks = [c async for c in llm.stream(IMG)]
        assert "".join(c.text for c in chunks) == "A red mug."
        assert chunks[-1].usage["prompt_tokens"] == 320
        assert str(requests[0].url) == (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
        assert requests[0].headers["Authorization"] == "Bearer test-key"
        body = api.bodies[0]
        assert body["model"] == "gemini-3.5-flash-lite"
        assert body["stream"] and body["stream_options"]["include_usage"]
        assert body["reasoning_effort"] == "minimal"
        assert body["max_completion_tokens"] == 1024
        assert body["messages"] == IMG and count_images(body["messages"]) == 1
        assert llm.budget.used() == pytest.approx(320, abs=5)
    finally:
        await llm.aclose()


def google_limit(quota_id, delay=None, value="20"):
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
        {"quotaId": quota_id, "quotaValue": value,
         "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests"}]}]
    if delay is not None:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay})
    return httpx.Response(429, json={"error": {
        "code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded.", "details": details}})


async def test_gemini_daily_quota_and_retry_info_are_understood():
    api = FakeAPI(google_limit("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "720s"))
    llm = GeminiLLM("test-key", transport=httpx.MockTransport(api))
    try:
        with pytest.raises(RateLimited) as caught:
            await collect(llm, IMG)
        assert caught.value.retry_after_s == 720
        assert 710 < llm.budget.daily_blocked_s() <= 720
    finally:
        await llm.aclose()


async def test_gemini_minute_quota_does_not_disable_camera_for_a_daily_window():
    api = FakeAPI(google_limit("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "6.5s"))
    llm = GeminiLLM("test-key", transport=httpx.MockTransport(api))
    try:
        with pytest.raises(RateLimited) as caught:
            await collect(llm, TXT)
        assert caught.value.retry_after_s == 6.5 and llm.budget.daily_blocked_s() == 0
    finally:
        await llm.aclose()


async def test_gemini_retry_in_message_is_respected_without_retry_info():
    llm = GeminiLLM("test-key", transport=httpx.MockTransport(FakeAPI(
        err(429, "Quota exceeded. Please retry in 13.75s."))))
    try:
        with pytest.raises(RateLimited) as caught:
            await collect(llm, TXT)
        assert caught.value.retry_after_s == 13.75
    finally:
        await llm.aclose()


@pytest.mark.parametrize("response", [
    google_limit("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "10s", value="0"),
    err(400, "API key not valid. Please pass a valid API key."),
    err(403, "API key has been disabled."),
])
async def test_unusable_key_or_zero_quota_is_an_actionable_provider_error(response):
    llm = GeminiLLM("test-key", transport=httpx.MockTransport(FakeAPI(response)))
    try:
        with pytest.raises(ProviderError):
            await collect(llm, IMG)
        assert llm.budget.daily_blocked_s() == 0
    finally:
        await llm.aclose()


async def test_gemini_auto_replaces_old_provider_without_enabling_paid_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret-sentinel")
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret-sentinel")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-sentinel")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "deepgram-secret-sentinel")
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    monkeypatch.setenv("PROVIDERS", "auto")
    monkeypatch.delenv("SPEC_MAX_ATTEMPTS", raising=False)
    s = load_settings()
    assert s.providers == "live" and s.llm_provider == "gemini"
    assert s.spec_max_attempts == 0  # reserve the free project's request quota for committed turns
    llm = build_llm(s)
    try:
        assert isinstance(llm, GeminiLLM) and not llm.budget.enabled
        status = provider_status(s, llm)
        assert status["active_provider"] == "gemini" and not status["fallback_configured"]
        public = json.dumps({"settings": s.public(), "status": status})
        assert "secret-sentinel" not in public and "gemini_api_key" not in s.public()
    finally:
        await llm.aclose()


async def test_gemini_only_key_selects_live_mode_and_honours_its_own_budget(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dummy")
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    monkeypatch.setenv("PROVIDERS", "auto")
    monkeypatch.setenv("GEMINI_INPUT_TPM", "12000")
    s = load_settings()
    llm = build_llm(s)
    try:
        assert s.providers == "live" and isinstance(llm, GeminiLLM)
        assert llm.budget.limit == 11400
    finally:
        await llm.aclose()


def test_explicit_gemini_without_key_fails_clearly(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_llm(load_settings())


@pytest.mark.parametrize("provider", ["gemini+groq+openai", "gemini+gemini"])
def test_provider_chain_never_silently_discards_a_selected_provider(monkeypatch, provider):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    with pytest.raises(ValueError, match="two different providers"):
        build_llm(load_settings())
