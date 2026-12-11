import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from bench.run_bench import Client, FRAME, voiced_frames
from server.metrics import meets_deadline, percentiles, summarize


@pytest.mark.parametrize("value, expected", [
    (0, True), (499.9, True), (500, False), (-1, False), (None, False),
    (float("nan"), False), (float("inf"), False), (False, False),
])
def test_deadline_requires_valid_nonnegative_latency(value, expected):
    assert meets_deadline(value) is expected


def test_failed_or_notice_turns_cannot_inflate_deadline_rate():
    rows = [
        {"ttfab_ms": 0, "speculative_hit": True},
        {"ttfab_ms": 300, "error": "provider failed"},
        {"ttfab_ms": 200, "degraded": "notice"},
        {"ttfab_ms": 100, "interrupted": True},
        {"ttfab_ms": None},
        {"ttfab_ms": -50},
        {"ttfab_ms": 700},
    ]
    s = summarize(rows, [])
    assert s["turns"] == 7
    assert s["completed_responses"] == 2
    assert s["ttfab_under_500ms_rate"] == round(1 / 7, 3)
    assert s["ttfab_ms"] == {"n": 2, "mean": 350, "p50": 350, "p90": 630,
                              "p95": 665, "min": 0, "max": 700}
    assert s["errors"] == s["notices"] == s["interrupted"] == 1


def test_empty_and_nonfinite_summaries_are_explicit():
    assert summarize([], [])["ttfab_under_500ms_rate"] is None
    assert percentiles([None, float("nan"), float("inf")]) == {"n": 0}


def test_voiced_boundary_handles_tail_and_rejects_empty_or_silent_audio():
    pcm = np.zeros(FRAME + 3, dtype=np.int16)
    pcm[-3:] = 1000
    assert voiced_frames(pcm) == (1, 1)
    for value in (np.zeros(0, dtype=np.int16), np.zeros(FRAME, dtype=np.int16)):
        with pytest.raises(ValueError):
            voiced_frames(value)


@pytest.mark.asyncio
async def test_live_benchmark_guard_runs_before_websocket_connection(monkeypatch):
    async def get_health(self, url):
        return httpx.Response(200, json={"providers": "live"}, request=httpx.Request("GET", url))

    async def should_not_connect(*args, **kwargs):
        pytest.fail("A guarded benchmark must not replace the live app session")

    monkeypatch.setattr(httpx.AsyncClient, "get", get_health)
    monkeypatch.setattr("bench.run_bench.websockets.connect", should_not_connect)
    with pytest.raises(RuntimeError, match="before opening a session"):
        async with Client("ws://127.0.0.1:8000/ws", 4):
            pytest.fail("Must refuse live mode")


@pytest.mark.asyncio
async def test_summary_ignores_diagnostic_events(tmp_path, monkeypatch):
    import server.main as main

    (tmp_path / "session-a.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"kind": "echo", "detect_ms": 999},
        {"kind": "turn", "ttfab_ms": 300},
        {"kind": "bargein", "detect_ms": 96},
    ]), encoding="utf-8")
    monkeypatch.setattr(main.app.state, "settings", SimpleNamespace(metrics_dir=str(tmp_path)), raising=False)
    data = json.loads((await main.metrics_summary()).body)
    assert data["bargein"]["detect_ms"]["n"] == 1
    assert data["bargein"]["detect_ms"]["mean"] == 96
