"""Ordinary conversation must not be blocked by an unavailable camera model."""
import asyncio

import httpx
import pytest

from server.llm.budget import TokenBudget, count_images
from server.llm.fallback import FallbackLLM
from server.llm.groq import GroqLLM
from server.llm.mock import MockLLM
from server.llm.openai import OpenAILLM
from server.pipeline.turn_manager import needs_vision
from tests.test_budget import CtxVision, _turn
from tests.test_llm_providers import FakeAPI, sse
from tests.test_pipeline import make_tm, wait_for


GENERAL_QUESTIONS = [
    "Say hello.", "Who is Albert Einstein?", "Explain how to count in Python.",
    "Describe photosynthesis.", "Read me a poem.", "What does the word hello mean?",
    "Tell me about black holes.", "How many planets are in the solar system?",
    "Why do people have fingers?", "Say hello again.", "Explain why it rains.",
]


@pytest.mark.parametrize("question", GENERAL_QUESTIONS)
def test_general_questions_do_not_require_camera(question):
    assert not needs_vision(question)
    assert not needs_vision(question, previous_used_vision=True)


@pytest.mark.parametrize("question", [
    "What colour is my shirt?", "What am I holding?", "How many fingers am I holding up?",
    "What does the sign say?", "Read this.", "Describe the scene.", "What is on my desk?",
    "Who is in front of me?", "What did I just show you?", "Which way is the arrow pointing?",
    "What is this?", "What can you see?", "What colour is the circle?",
    "Describe what you see.", "How many objects are there?", "How do I look?",
])
def test_actual_visual_questions_still_require_camera(question):
    assert needs_vision(question)


@pytest.mark.parametrize("question", GENERAL_QUESTIONS[:4])
async def test_camera_daily_limit_does_not_short_circuit_general_answers(tmp_path, question):
    llm = MockLLM(ttft_ms=1, tokens_per_s=5000, budget=TokenBudget(7000))
    llm.budget.on_daily_limit(720)
    tm, out = make_tm(tmp_path, llm=llm)
    tm.vision = CtxVision()
    tm.last_used_vision = True
    task = asyncio.create_task(tm.loop())
    try:
        await _turn(tm, question)
        await wait_for(lambda: "turn_metrics" in out.types())
        record = next(m for m in out.msgs if m["type"] == "turn_metrics")
        assert llm.requests == [0]
        assert record["degraded"] is None and not record["vision_used"]
        assert "Camera understanding" not in record["response"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_camera_turn_uses_backup_image_when_primary_daily_quota_is_exhausted(tmp_path):
    primary_api, backup_api = FakeAPI(sse("unused")), FakeAPI(sse("It is a red mug."))
    primary = GroqLLM("dummy-groq", "qwen", budget=TokenBudget(7000),
                      transport=httpx.MockTransport(primary_api))
    primary.budget.on_daily_limit(720)
    backup = OpenAILLM("dummy-openai", "gpt", transport=httpx.MockTransport(backup_api))
    llm = FallbackLLM(primary, backup)
    tm, out = make_tm(tmp_path, llm=llm)
    tm.vision = CtxVision()
    task = asyncio.create_task(tm.loop())
    try:
        await _turn(tm, "What am I holding?")
        await wait_for(lambda: "turn_metrics" in out.types())
        record = next(m for m in out.msgs if m["type"] == "turn_metrics")
        assert record["response"] == "It is a red mug."
        assert record["vision_used"] and record["degraded"] is None
        assert not primary_api.bodies and count_images(backup_api.bodies[0]["messages"]) == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await llm.aclose()


async def test_health_explains_missing_backup_and_daily_wait_without_secrets(monkeypatch):
    from server import main
    from server.config import load_settings

    monkeypatch.setenv("GROQ_API_KEY", "secret-groq-sentinel")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "secret-deepgram-sentinel")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("PROVIDERS", "live")
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    s = load_settings()
    llm = GroqLLM(s.groq_api_key, s.groq_model)
    llm.budget.on_daily_limit(720)
    monkeypatch.setattr(main.app.state, "settings", s, raising=False)
    monkeypatch.setattr(main.app.state, "providers", (llm, None, None), raising=False)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                     base_url="http://test") as client:
            response = await client.get("/api/health")
        data = response.json()
        assert data["ok"] and data["llm"]["active_provider"] == "groq"
        assert data["llm"]["fallback_configured"] is False
        assert data["llm"]["providers"][0]["budget"]["daily_blocked_s"] > 700
        assert "OPENAI_API_KEY" in " ".join(data["llm"]["warnings"])
        assert "secret-groq-sentinel" not in response.text
        assert "secret-deepgram-sentinel" not in response.text
    finally:
        await llm.aclose()


def test_selected_provider_without_key_fails_with_actionable_message(monkeypatch):
    from server.config import load_settings
    from server.main import build_llm

    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("LLM_PROVIDER", "groq+openai")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_llm(load_settings())
