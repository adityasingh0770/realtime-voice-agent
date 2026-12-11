"""Per-turn latency records, JSONL logging and percentile summaries.

All timestamps are `time.perf_counter()` seconds on the server. Definitions:

  t_speech_end      arrival of the user's last voiced audio frame (VAD)
  TTFAB (server)    first TTS audio byte written to the socket  - t_speech_end
  TTFAB (client)    client's "playback started" ack received    - t_speech_end
                    (includes the return trip, so it is an upper bound)
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


def ms(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else round((b - a) * 1000, 1)


@dataclass
class TurnMetrics:
    turn_id: int
    t_speech_onset: float | None = None
    t_speech_end: float | None = None
    t_pause: float | None = None
    t_finalize_sent: float | None = None
    t_asr_final: float | None = None
    t_commit: float | None = None
    t_vision_ready: float | None = None
    t_llm_request: float | None = None
    t_llm_first_token: float | None = None
    t_first_tts_text: float | None = None
    t_tts_first_audio: float | None = None
    t_first_audio_out: float | None = None
    t_client_playback: float | None = None
    t_llm_done: float | None = None
    speculative_hit: bool = False
    spec_attempts: int = 0
    asr_finalize_timed_out: bool = False
    eager_endpoint: bool = False
    interrupted: bool = False
    transcript: str = ""
    response: str = ""
    images: int = 0
    image_tiles: int = 0
    vision_used: bool = False
    degraded: str | None = None  # "text_only" / "notice": rate limits forced a fallback
    llm_model: str | None = None  # which model answered (matters when a fallback provider is set)
    image_bytes: int = 0
    vision_build_ms: float = 0.0
    camera_frames_in_utterance: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None

    def summary(self) -> dict:
        end = self.t_speech_end
        return {
            "turn_id": self.turn_id,
            "ttfab_ms": ms(end, self.t_first_audio_out),
            "ttfab_client_ms": ms(end, self.t_client_playback),
            "utterance_ms": ms(self.t_speech_onset, end),
            "endpoint_wait_ms": ms(end, self.t_commit),
            "asr_finalize_ms": ms(self.t_finalize_sent, self.t_asr_final),
            "vision_build_ms": round(self.vision_build_ms, 1),
            "llm_ttft_ms": ms(self.t_llm_request, self.t_llm_first_token),
            "tts_ttfb_ms": ms(self.t_first_tts_text, self.t_tts_first_audio),
            "llm_start_vs_speech_end_ms": ms(end, self.t_llm_request),  # negative = speculative head start
            "llm_total_ms": ms(self.t_llm_request, self.t_llm_done),
            "speculative_hit": self.speculative_hit,
            "spec_attempts": self.spec_attempts,
            "asr_finalize_timed_out": self.asr_finalize_timed_out,
            "eager_endpoint": self.eager_endpoint,
            "interrupted": self.interrupted,
            "images": self.images,
            "image_tiles": self.image_tiles,
            "vision_used": self.vision_used,
            "degraded": self.degraded,
            "llm_model": self.llm_model,
            "image_bytes": self.image_bytes,
            "camera_frames_in_utterance": self.camera_frames_in_utterance,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "transcript": self.transcript,
            "response": self.response,
            "error": self.error,
        }


@dataclass
class BargeInMetrics:
    interrupted_turn: int
    t_onset: float
    t_detect: float
    t_cancelled: float | None = None
    t_client_stopped: float | None = None
    played_ms: float | None = None
    was_generating: bool = False

    def summary(self) -> dict:
        return {
            "interrupted_turn": self.interrupted_turn,
            "detect_ms": ms(self.t_onset, self.t_detect),            # VAD confirmation window
            "server_cancel_ms": ms(self.t_detect, self.t_cancelled),  # LLM + TTS torn down
            "client_stop_ms": ms(self.t_detect, self.t_client_stopped),  # incl. return trip
            "onset_to_silence_ms": ms(self.t_onset, self.t_client_stopped),
            "played_ms": self.played_ms,
            "was_generating": self.was_generating,
        }


@dataclass
class MetricsLog:
    directory: str
    session_id: str
    turns: list[dict] = field(default_factory=list)
    bargeins: list[dict] = field(default_factory=list)

    def __post_init__(self):
        Path(self.directory).mkdir(parents=True, exist_ok=True)
        self._path = Path(self.directory) / f"session-{self.session_id}.jsonl"

    def _write(self, kind: str, rec: dict) -> None:
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "wall_time": time.time(), **rec}) + "\n")

    def add_turn(self, rec: dict) -> None:
        self.turns.append(rec)
        self._write("turn", rec)

    def add_event(self, kind: str, rec: dict) -> None:
        self._write(kind, rec)

    def add_bargein(self, rec: dict) -> None:
        self.bargeins.append(rec)
        self._write("bargein", rec)


def percentiles(values: list[float]) -> dict:
    v = sorted(x for x in values if x is not None)
    if not v:
        return {"n": 0}

    def pct(p):
        k = (len(v) - 1) * p
        lo, hi = int(k), min(int(k) + 1, len(v) - 1)
        return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)

    return {"n": len(v), "mean": round(statistics.fmean(v), 1), "p50": pct(0.5), "p90": pct(0.9),
            "p95": pct(0.95), "min": round(v[0], 1), "max": round(v[-1], 1)}


def summarize(turns: list[dict], bargeins: list[dict]) -> dict:
    keys = ["ttfab_ms", "ttfab_client_ms", "endpoint_wait_ms", "asr_finalize_ms", "vision_build_ms",
            "llm_ttft_ms", "tts_ttfb_ms", "llm_start_vs_speech_end_ms"]
    ok = [t for t in turns if not t.get("error")]
    out = {k: percentiles([t.get(k) for t in ok]) for k in keys}
    out["turns"] = len(turns)
    out["eager_endpoint_rate"] = (round(sum(bool(t.get("eager_endpoint")) for t in ok) / len(ok), 3)
                                  if ok else None)
    out["speculation_hit_rate"] = (round(sum(t["speculative_hit"] for t in ok) / len(ok), 3)
                                   if ok else None)
    out["ttfab_under_500ms_rate"] = (round(sum(1 for t in ok if (t.get("ttfab_ms") or 1e9) < 500)
                                           / len(ok), 3) if ok else None)
    out["bargein"] = {k: percentiles([b.get(k) for b in bargeins])
                      for k in ["detect_ms", "server_cancel_ms", "client_stop_ms", "onset_to_silence_ms"]}
    return out
