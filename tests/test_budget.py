"""Rate-limit handling: token ledger, vision gate, and graceful degradation (no network)."""
import asyncio
import time
from types import SimpleNamespace

import pytest

from server.asr.base import TranscriptEvent
from server.llm.budget import TokenBudget, parse_provider_used, parse_retry_after
from server.llm.mock import MockLLM
from server.pipeline.response import VISION_LIMIT_NOTICE
from server.pipeline.turn_manager import needs_vision
from tests.test_pipeline import FakeOut, make_tm, wait_for

IMG = {"role": "user", "content": [{"type": "text", "text": "x" * 400},
                                   {"type": "image_url", "image_url": {"url": "data:"}}]}


def test_budget_ledger_and_learning():
    b = TokenBudget(7000, image_tokens=1816, safety=1.0)
    est = b.estimate([IMG])
    assert 1816 < est < 2000
    assert b.can_afford(est, reserve=est)
    for _ in range(3):
        b.spend(est)
    assert not b.can_afford(est)                    # 4th image request would exceed 7,000/min
    assert 0 < b.seconds_until(est) <= 60
    assert b.seconds_until(est) == pytest.approx((est - b.available()) / (7000 / 60), rel=0.05)
    assert b.can_afford(300)                        # a text-only answer still fits
    e = b.spend(est)
    b.settle(e, 2200, n_images=1, text_tokens_est=120)  # learn the real per-image cost
    assert e[1] == 2200 and b.image_tokens > 1816


def test_budget_syncs_with_provider_report():
    b = TokenBudget(7000, safety=1.0)
    b.on_rate_limited(15.0, provider_used=6658)     # another tab spent from the same key
    assert b.used() >= 6650 and not b.can_afford(1000)
    assert parse_retry_after('Please try again in 16.937s.') == pytest.approx(16.937)
    assert parse_retry_after('try again in 450ms') == pytest.approx(0.45)
    assert parse_provider_used("Limit 7000, Used 6791, Requested 2185") == 6791
    assert TokenBudget(0).can_afford(10 ** 9)       # 0 = unlimited (mock mode)


def test_vision_gate():
    for q in ["What colour is the circle in front of me?", "What word is written on the card?",
              "How many blue squares can you see?", "What shape am I showing you?",
              "What does the sign say?", "Which way is the arrow pointing?", "What is this?",
              "What word did you see on the card before this one?", "What am I holding?"]:
        assert needs_vision(q), q
    for q in ["Tell me a joke.", "What is the capital of France?", "How are you today?",
              "Explain how vaccines work."]:
        assert not needs_vision(q), q
    assert needs_vision("And now?", previous_used_vision=True)
    assert not needs_vision("And now?", previous_used_vision=False)


class CtxVision:
    stats = SimpleNamespace(frames_in=0)

    async def select(self, since_ts, current_only=False):
        return SimpleNamespace(caption="Camera view (now).", images=[b"x"], frame_ids=[1],
                               total_bytes=1, build_ms=0.1, data_urls=lambda: ["data:image/jpeg;base64,AA"])


async def _turn(tm, text):
    now = time.perf_counter()
    tm.post("vad_start", t_onset=now, t_detect=now)
    tm.post("transcript", ev=TranscriptEvent(text, True, False, now))
    tm.post("vad_end", t_speech_end=time.perf_counter())


@pytest.mark.asyncio
async def test_low_budget_visual_question_does_not_make_a_blind_text_request(tmp_path):
    llm = MockLLM(ttft_ms=5, tokens_per_s=2000, budget=TokenBudget(7000, safety=1.0))
    llm.budget.spend(6500)                          # e.g. used up by earlier turns
    tm, out = make_tm(tmp_path, llm=llm)
    tm.vision = CtxVision()
    task = asyncio.create_task(tm.loop())
    await _turn(tm, "What colour is the circle?")
    await wait_for(lambda: "turn_metrics" in out.types())
    rec = next(m for m in out.msgs if m["type"] == "turn_metrics")
    assert llm.requests == []                       # don't spend tokens asking a blind model to see
    assert rec["degraded"] == "notice" and rec["vision_used"] is False
    assert "catching up" in rec["response"] and out.audio_frames
    task.cancel()


@pytest.mark.asyncio
async def test_provider_429_falls_back_then_speaks_notice(tmp_path):
    # provider limit lower than one image request, and lower than a text request too
    llm = MockLLM(ttft_ms=5, tokens_per_s=2000, provider_limit=100)
    tm, out = make_tm(tmp_path, llm=llm)
    tm.vision = CtxVision()
    task = asyncio.create_task(tm.loop())
    await _turn(tm, "What colour is the circle?")
    await wait_for(lambda: "turn_metrics" in out.types())
    rec = next(m for m in out.msgs if m["type"] == "turn_metrics")
    assert rec["degraded"] == "notice"
    assert out.audio_frames                         # the notice was spoken, not silence
    text = "".join(m.get("delta", "") for m in out.msgs if m["type"] == "assistant_delta")
    assert VISION_LIMIT_NOTICE in text
    assert tm.history == []                         # the apology is not kept as conversation
    task.cancel()


@pytest.mark.asyncio
async def test_speculation_skipped_when_budget_is_low(tmp_path):
    llm = MockLLM(ttft_ms=5, tokens_per_s=2000, budget=TokenBudget(7000, safety=1.0))
    llm.budget.spend(4000)                          # room for one image turn, not two
    tm, out = make_tm(tmp_path, llm=llm)
    tm.vision = CtxVision()
    task = asyncio.create_task(tm.loop())
    now = time.perf_counter()
    tm.post("vad_start", t_onset=now, t_detect=now)
    tm.post("transcript", ev=TranscriptEvent("What colour is the circle?", True, False, now))
    tm.post("vad_pause", t=now)
    await asyncio.sleep(0.05)
    assert tm.run is None                           # no speculative run: it would starve the answer
    tm.post("vad_end", t_speech_end=time.perf_counter())
    await wait_for(lambda: "turn_metrics" in out.types())
    assert llm.requests == [1]                      # one request, with the image
    task.cancel()


@pytest.mark.asyncio
async def test_daily_limit_stops_images_and_says_why(tmp_path):
    seen = []

    class Spy(MockLLM):
        async def stream(self, messages):
            seen.append(messages[-1]["content"][0]["text"])
            async for c in super().stream(messages):
                yield c

    llm = Spy(ttft_ms=5, tokens_per_s=2000, budget=TokenBudget(7000))
    llm.budget.on_daily_limit(600)                  # provider said: daily quota, retry in 10 min
    tm, out = make_tm(tmp_path, llm=llm)
    tm.vision = CtxVision()
    task = asyncio.create_task(tm.loop())
    await _turn(tm, "What colour is this phone?")
    await wait_for(lambda: "turn_metrics" in out.types())
    assert llm.requests == [] and seen == []         # no image or text request is wasted
    notice = "".join(m.get("delta", "") for m in out.msgs if m["type"] == "assistant_delta")
    assert "free daily limit" in notice and "10 minutes" in notice
    task.cancel()
