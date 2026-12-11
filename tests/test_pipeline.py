"""Turn manager + response pipeline with mock providers (no network)."""
import asyncio
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server.asr.base import TranscriptEvent
from server.asr.mock import MockASR
from server.config import load_settings
from server.llm.mock import MockLLM
from server.metrics import MetricsLog
from server.pipeline.turn_manager import TurnManager
from server.tts.mock import MockTTS


class FakeOut:
    def __init__(self):
        self.msgs, self.audio_frames, self.cancelled = [], [], set()

    def json(self, obj, urgent=False):
        self.msgs.append(obj)

    def audio(self, turn_id, seq, pcm):
        self.audio_frames.append((turn_id, time.perf_counter()))

    def cancel_turn(self, turn_id):
        self.cancelled.add(turn_id)

    def interrupt(self, turn_id):
        self.cancel_turn(turn_id)
        self.msgs.append({"type": "interrupt", "turn_id": turn_id, "t": time.perf_counter()})

    def types(self):
        return [m["type"] for m in self.msgs]


class FakeVision:
    stats = SimpleNamespace(frames_in=0)

    async def select(self, since_ts, current_only=False):
        return None


def make_tm(tmp_path, llm=None):
    s = load_settings()
    out = FakeOut()
    asr = MockASR(latency_ms=5)
    tm = TurnManager(s, llm or MockLLM(ttft_ms=30), MockTTS(ttfb_ms=20), asr, FakeVision(), out,
                     MetricsLog(str(tmp_path), "t"), set_agent_audible=lambda a: None)
    return tm, out


async def wait_for(pred, timeout=3.0):
    t0 = time.perf_counter()
    while not pred():
        if time.perf_counter() - t0 > timeout:
            raise AssertionError("timeout")
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_speculative_turn_is_committed_and_measured(tmp_path):
    tm, out = make_tm(tmp_path)
    loop_task = asyncio.create_task(tm.loop())
    now = time.perf_counter()
    tm.post("vad_start", t_onset=now, t_detect=now)
    tm.post("transcript", ev=TranscriptEvent("tell me a joke", False, False, now))
    tm.post("vad_pause", t=now)                          # speculation starts here
    await asyncio.sleep(0.01)
    tm.post("transcript", ev=TranscriptEvent("tell me a joke", True, True, time.perf_counter()))
    await asyncio.sleep(0.15)                            # hangover: LLM + TTS already running
    t_end = time.perf_counter()
    tm.post("vad_end", t_speech_end=t_end)
    await wait_for(lambda: "turn_metrics" in out.types())
    rec = next(m for m in out.msgs if m["type"] == "turn_metrics")
    assert rec["speculative_hit"] is True
    assert rec["llm_start_vs_speech_end_ms"] < 0          # LLM started before end of speech
    assert rec["ttfab_ms"] < 50                           # audio was ready and held until commit
    assert out.audio_frames
    loop_task.cancel()


@pytest.mark.asyncio
async def test_resume_cancels_speculation_and_no_audio_leaks(tmp_path):
    tm, out = make_tm(tmp_path)
    loop_task = asyncio.create_task(tm.loop())
    now = time.perf_counter()
    tm.post("vad_start", t_onset=now, t_detect=now)
    tm.post("transcript", ev=TranscriptEvent("what is", True, True, now))
    tm.post("vad_pause", t=now)
    await wait_for(lambda: tm.run is not None)
    spec = tm.run
    await asyncio.sleep(0.2)                              # speculative audio is being held
    tm.post("vad_resume", t=time.perf_counter())
    await wait_for(lambda: spec.cancelled)
    assert out.audio_frames == []                         # nothing reached the client
    loop_task.cancel()


@pytest.mark.asyncio
async def test_bargein_cancels_generation_fast(tmp_path):
    tm, out = make_tm(tmp_path, llm=MockLLM(ttft_ms=10, tokens_per_s=20))  # long, slow answer
    loop_task = asyncio.create_task(tm.loop())
    now = time.perf_counter()
    tm.post("vad_start", t_onset=now, t_detect=now)
    tm.post("transcript", ev=TranscriptEvent("tell me a story", True, True, now))
    tm.post("vad_pause", t=now)
    tm.post("vad_end", t_speech_end=now)
    await wait_for(lambda: tm.state == "speaking")
    run = tm.run
    t_detect = time.perf_counter()
    tm.post("vad_start", t_onset=t_detect - 0.064, t_detect=t_detect)
    await wait_for(lambda: run.cancelled)
    interrupt = next(m for m in out.msgs if m["type"] == "interrupt")
    assert (interrupt["t"] - t_detect) * 1000 < 150
    n_audio = len(out.audio_frames)
    await asyncio.sleep(0.2)
    assert len(out.audio_frames) == n_audio               # generation really stopped
    tm.post("client_playback_stopped", turn_id=run.id, played_ms=300)
    await wait_for(lambda: "bargein_metrics" in out.types())
    bi = next(m for m in out.msgs if m["type"] == "bargein_metrics")
    assert bi["server_cancel_ms"] < 150
    assert "[interrupted by the user]" in tm.history[-1]["content"]
    loop_task.cancel()


# ------------------------------------------------------------------ end to end over the socket
def _frames(signal: np.ndarray):
    pcm = (np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes()
    return [b"\x01" + pcm[i:i + 1024] for i in range(0, len(pcm), 1024)]


def test_websocket_end_to_end_mock(monkeypatch, tmp_path):
    monkeypatch.setenv("PROVIDERS", "mock")
    monkeypatch.setenv("VAD_BACKEND", "energy")
    monkeypatch.setenv("METRICS_DIR", str(tmp_path))
    from server.main import app

    rng = np.random.default_rng(0)
    quiet = rng.normal(0, 0.001, 16000)
    speech = rng.normal(0, 0.2, 16000) * np.abs(np.sin(np.linspace(0, 12, 16000)))
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["type"] == "hello"
        ws.send_text(json.dumps({"type": "mock_transcript", "text": "hello agent"}))
        for f in _frames(np.concatenate([quiet, speech, quiet])):
            ws.send_bytes(f)
        got_audio, metrics = False, None
        t0 = time.time()
        while time.time() - t0 < 10 and metrics is None:
            msg = ws.receive()
            if msg.get("bytes"):
                got_audio = got_audio or msg["bytes"][0] == 0x10
            elif msg.get("text"):
                m = json.loads(msg["text"])
                if m["type"] == "turn_metrics":
                    metrics = m
        assert got_audio and metrics and metrics["transcript"] == "hello agent"
        assert metrics["ttfab_ms"] is not None


@pytest.mark.asyncio
async def test_false_endpoint_reopens_the_same_turn(tmp_path):
    tm, out = make_tm(tmp_path)
    loop_task = asyncio.create_task(tm.loop())
    now = time.perf_counter()
    tm.post("vad_start", t_onset=now, t_detect=now)
    tm.post("transcript", ev=TranscriptEvent("What color is the circle.", True, True, now))
    tm.post("vad_pause", t=now)
    tm.post("transcript", ev=TranscriptEvent("", True, True, now))   # finalize ack
    tm.post("vad_eager", t_speech_end=now)                              # looks complete -> commit
    await wait_for(lambda: "user_turn" in out.types())
    first = tm.run
    t = time.perf_counter()
    tm.post("vad_start", t_onset=t, t_detect=t)                         # ...user keeps talking
    await wait_for(lambda: "turn_continued" in out.types())
    assert first.cancelled and tm.history == []
    tm.post("transcript", ev=TranscriptEvent("in front of me?", True, True, t))
    tm.post("vad_pause", t=t)
    tm.post("transcript", ev=TranscriptEvent("", True, True, t))
    tm.post("vad_end", t_speech_end=t)
    await wait_for(lambda: [m for m in out.msgs if m["type"] == "user_turn"][-1]["turn_id"] != first.id)
    last = [m for m in out.msgs if m["type"] == "user_turn"][-1]
    assert last["text"] == "What color is the circle. in front of me?"
    loop_task.cancel()


@pytest.mark.asyncio
async def test_wordless_interruption_resumes_speech(tmp_path):
    tm, out = make_tm(tmp_path, llm=MockLLM(ttft_ms=10, tokens_per_s=20))
    loop_task = asyncio.create_task(tm.loop())
    now = time.perf_counter()
    tm.post("vad_start", t_onset=now, t_detect=now)
    tm.post("transcript", ev=TranscriptEvent("tell me a story", True, True, now))
    tm.post("vad_pause", t=now)
    tm.post("vad_end", t_speech_end=now)
    await wait_for(lambda: tm.state == "speaking")
    run = tm.run
    t = time.perf_counter()
    tm.post("vad_start", t_onset=t, t_detect=t)       # a cough...
    await wait_for(lambda: run.cancelled)
    tm.post("vad_pause", t=t)
    tm.post("vad_end", t_speech_end=t)                 # ...with no words: finalize times out empty
    await wait_for(lambda: "resume" in out.types(), timeout=2.0)
    assert next(m for m in out.msgs if m["type"] == "resume")["turn_id"] == run.id
    loop_task.cancel()


def test_echo_detection():
    from server.pipeline.turn_manager import is_echo
    agent = "I need a moment to see the camera. Please repeat the question."
    assert is_echo("I need a moment", agent)
    assert is_echo("need a moment to see the", agent)
    assert not is_echo("What colour is my shirt?", agent)
    assert not is_echo("Stop.", agent)                    # one word: never treated as echo
    assert not is_echo("No wait, tell me about the camera", agent)


@pytest.mark.asyncio
async def test_echo_of_agent_speech_is_not_a_turn(tmp_path):
    tm, out = make_tm(tmp_path, llm=MockLLM(ttft_ms=10, tokens_per_s=20))
    loop_task = asyncio.create_task(tm.loop())
    now = time.perf_counter()
    tm.post("vad_start", t_onset=now, t_detect=now)
    tm.post("transcript", ev=TranscriptEvent("tell me a story", True, True, now))
    tm.post("vad_pause", t=now)
    tm.post("vad_end", t_speech_end=now)
    await wait_for(lambda: tm.state == "speaking")
    run = tm.run
    await asyncio.sleep(0.4)                              # the agent has said a few words
    t = time.perf_counter()
    tm.post("vad_start", t_onset=t, t_detect=t)           # the mic picks up the speakers...
    await wait_for(lambda: run.cancelled)
    echo = " ".join(run.text.split()[:5])                 # ...and ASR transcribes the agent itself
    tm.post("transcript", ev=TranscriptEvent(echo, True, True, time.perf_counter()))
    tm.post("vad_pause", t=t)
    tm.post("vad_end", t_speech_end=time.perf_counter())
    await wait_for(lambda: "resume" in out.types(), timeout=2.0)
    assert "user_turn" not in out.types()[out.types().index("interrupt"):]  # no new turn
    loop_task.cancel()


def test_second_connection_replaces_the_first(monkeypatch, tmp_path):
    """Only one agent may speak: a new tab takes over and the old session is told to stop."""
    monkeypatch.setenv("VAD_BACKEND", "energy")
    monkeypatch.setenv("METRICS_DIR", str(tmp_path))
    from starlette.websockets import WebSocketDisconnect

    from server.main import app
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as first:
            assert first.receive_json()["type"] == "hello"
            with client.websocket_connect("/ws") as second:
                assert second.receive_json()["type"] == "hello"
                got_replaced, closed_code = False, None
                try:
                    for _ in range(50):
                        m = first.receive()
                        if m.get("type") == "websocket.close":
                            closed_code = m.get("code")
                            break
                        if m.get("text") and json.loads(m["text"]).get("type") == "replaced":
                            got_replaced = True
                except WebSocketDisconnect as e:
                    closed_code = e.code
                assert got_replaced and closed_code == 4000
                second.send_json({"type": "ping", "client_ts": 1})   # the new session still works
                for _ in range(50):
                    m = second.receive_json()
                    if m["type"] == "pong":
                        break
                assert m["type"] == "pong"


@pytest.mark.asyncio
async def test_reset_stops_response_and_clears_visual_followup_memory(tmp_path):
    tm, out = make_tm(tmp_path, llm=MockLLM(ttft_ms=5, tokens_per_s=20))
    task = asyncio.create_task(tm.loop())
    try:
        now = time.perf_counter()
        tm.post("vad_start", t_onset=now, t_detect=now)
        tm.post("transcript", ev=TranscriptEvent("Tell me a long story.", True, False, now))
        tm.post("vad_end", t_speech_end=now)
        await wait_for(lambda: tm.state == "speaking")
        run = tm.run
        tm.last_local_question = "fingers"
        tm.post("reset")
        await wait_for(lambda: tm.state == "listening")
        assert run.cancelled and run.id in out.cancelled
        assert tm.history == [] and tm.last_local_question is None and tm.utt is None
        count = len(out.audio_frames)
        await asyncio.sleep(.05)
        assert len(out.audio_frames) == count
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
