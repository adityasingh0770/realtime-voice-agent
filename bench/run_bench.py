"""Headless benchmark client: plays recorded questions + camera scenes into the
server *in real time* over the same WebSocket protocol as the browser, and measures
from the client side:

  * TTFAB    = first TTS audio byte received - moment the question's last voiced
               audio frame was sent (energy-based 32 ms boundary proxy; includes
               VAD hangover, network both ways and all server stages)
  * keyword proxy = expected keyword found with vision attached (manual review required)
  * barge-in = interrupt message received - first voiced frame of an interruption
               (with --bargein)

    python -m bench.run_bench --runs 3                 # all cases, 3 repetitions
    python -m bench.run_bench --runs 5 --bargein       # also interrupt every answer
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import struct
import sys
import time
import wave
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np
import websockets

from server.metrics import meets_deadline, valid_number
from .evidence import provenance

ASSETS = Path(__file__).parent / "assets"
RESULTS = Path(__file__).parent / "results"
FRAME = 512  # samples @ 16 kHz = 32 ms
FRAME_S = FRAME / 16000


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"Expected mono 16 kHz, 16-bit PCM: {path}")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()


def voiced_frames(pcm: np.ndarray) -> tuple[int, int]:
    """First and last frame index whose RMS is within 35 dB of the loudest frame."""
    n = (len(pcm) + FRAME - 1) // FRAME
    if not n:
        raise ValueError("Cannot benchmark empty audio")
    rms = np.array([np.sqrt(np.mean(pcm[i * FRAME:(i + 1) * FRAME].astype(np.float64) ** 2))
                    for i in range(n)])
    if rms.max() == 0:
        raise ValueError("Cannot locate speech in silent audio")
    db = 20 * np.log10(np.maximum(rms, 1e-9) / rms.max())
    idx = np.where(db > -35)[0]
    return int(idx[0]), int(idx[-1])


def pct(v, p):
    v = sorted(v)
    if not v:
        return None
    k = (len(v) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)


def stats(v):
    v = [x for x in v if valid_number(x)]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": round(statistics.fmean(v), 1), "p50": pct(v, .5), "p90": pct(v, .9),
            "p95": pct(v, .95), "min": round(min(v), 1), "max": round(max(v), 1)}


class Client:
    def __init__(self, url: str, fps: float, allow_live: bool = False):
        self.url, self.fps = url, fps
        self.allow_live = allow_live
        self.ws = None
        self.events: asyncio.Queue = asyncio.Queue()
        self.scene: bytes | None = None
        self.mock = False
        self.dead: set[int] = set()
        self.bargein_text = "Wait, stop."  # turns that were interrupted / withdrawn
        self.noise = np.random.default_rng(0)

    async def __aenter__(self):
        if not self.allow_live:
            url = urlsplit(self.url)
            health_url = urlunsplit(("https" if url.scheme == "wss" else "http", url.netloc,
                                    "/api/health", "", ""))
            async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
                health = await client.get(health_url)
                health.raise_for_status()
                if health.json().get("providers") != "mock":
                    raise RuntimeError("Refusing live benchmark before opening a session. Start an isolated "
                                       "PROVIDERS=mock server or explicitly pass --allow-live. "
                                       "Live benchmarks consume quota/credits and replace any existing session.")
        self.ws = await websockets.connect(self.url, max_size=None)
        hello = json.loads(await self.ws.recv())
        self.mock = hello["config"]["providers"] == "mock"
        if not self.mock and not self.allow_live:
            await self.ws.close()
            raise RuntimeError("Live benchmark disabled: use an isolated PROVIDERS=mock server, "
                               "or explicitly pass --allow-live to use provider quota/credits. "
                               "The benchmark connection takes over any existing app session.")
        self.hello = hello
        self._rx = asyncio.create_task(self._recv())
        return self

    async def __aexit__(self, *a):
        self._rx.cancel()
        await self.ws.close()
        await asyncio.gather(self._rx, return_exceptions=True)

    async def _recv(self):
        async for msg in self.ws:
            now = time.perf_counter()
            if isinstance(msg, bytes):
                if msg[0] == 0x10:
                    turn_id = struct.unpack_from("<I", msg, 1)[0]
                    self.events.put_nowait(("audio", now, turn_id))
            else:
                m = json.loads(msg)
                self.events.put_nowait((m["type"], now, m))

    async def stream(self, pcm: np.ndarray, on_frame=None):
        """Send audio in real time (one 32 ms frame per 32 ms) with camera frames at self.fps."""
        t0 = time.perf_counter()
        next_video = t0
        for i in range((len(pcm) + FRAME - 1) // FRAME):
            target = t0 + i * FRAME_S
            await asyncio.sleep(max(0.0, target - time.perf_counter()))
            frame = pcm[i * FRAME:(i + 1) * FRAME]
            if len(frame) < FRAME:
                frame = np.pad(frame, (0, FRAME - len(frame)))
            await self.ws.send(b"\x01" + frame.tobytes())
            if on_frame:
                on_frame(i, time.perf_counter())
            if self.scene and time.perf_counter() >= next_video:
                await self.ws.send(b"\x02" + self.scene)
                next_video += 1 / self.fps

    def silence(self, seconds: float) -> np.ndarray:
        return (self.noise.normal(0, 30, int(seconds * 16000))).astype("<i2")  # ~-60 dBFS room noise


async def run_case(c: Client, case: dict, bargein_pcm: np.ndarray | None, timeout: float = 20.0) -> dict:
    scenes = [(ASSETS / s).read_bytes() for s in case["scenes"]]
    pcm = load_wav(ASSETS / case["audio"])
    first_v, last_v = voiced_frames(pcm)
    if c.mock:  # tell the mock recogniser what will be "heard", and over how long
        await c.ws.send(json.dumps({"type": "mock_transcript", "text": case["question"],
                                    "audio_ms": (last_v - first_v + 1) * FRAME_S * 1000}))
    # show the scene(s) before asking (for "before_cat": CAT for 3 s, then DOG)
    for s in scenes[:-1]:
        c.scene = s
        await c.stream(c.silence(3.0))
    c.scene = scenes[-1]
    await c.stream(c.silence(1.5))
    while not c.events.empty():
        c.events.get_nowait()

    sent: dict[int, float] = {}
    await c.stream(pcm, on_frame=lambda i, t: sent.__setitem__(i, t))
    t_voice_end = sent[last_v]
    res = {"case": case["name"], "question": case["question"], "expect": case["expect"]}

    # The microphone keeps sending room noise (the server's VAD must hear the silence).
    mic_free = asyncio.Event()      # set => the background noise loop pauses so we can talk over
    done = asyncio.Event()

    async def mic():
        while not done.is_set():
            if mic_free.is_set():
                await asyncio.sleep(0.01)
                continue
            await c.stream(c.silence(0.096))

    mic_task = asyncio.create_task(mic())
    live = {"turn": None}           # the turn whose audio is currently "playing"
    onset: dict = {}
    talk_task = None

    async def talk_over(tid: int):
        await asyncio.sleep(0.6)    # let the answer play a little, then interrupt it
        if live["turn"] != tid:
            return                  # that answer was withdrawn (turn continued): nothing to interrupt
        mic_free.set()
        await asyncio.sleep(0.1)
        bv0, bv1 = voiced_frames(bargein_pcm)
        if c.mock:
            await c.ws.send(json.dumps({"type": "mock_transcript", "text": c.bargein_text,
                                        "audio_ms": (bv1 - bv0 + 1) * FRAME_S * 1000}))
        await c.stream(bargein_pcm, on_frame=lambda i, t: i == bv0 and onset.setdefault("t", t))
        mic_free.clear()

    t_first_audio = None
    answer_turn = None              # the turn that answers the question (TTFAB is measured on it)
    deadline = time.perf_counter() + timeout
    try:
        while time.perf_counter() < deadline:
            try:
                kind, t, m = await asyncio.wait_for(c.events.get(), deadline - time.perf_counter())
            except asyncio.TimeoutError:
                break
            if kind == "audio" and live["turn"] is None and m not in c.dead:
                live["turn"] = m
                if t_first_audio is None:
                    t_first_audio, answer_turn = t, m
                await c.ws.send(json.dumps({"type": "playback_started", "turn_id": m}))
                if bargein_pcm is not None and talk_task is None:
                    talk_task = asyncio.create_task(talk_over(m))
            elif kind in ("interrupt", "turn_continued"):
                c.dead.add(m["turn_id"])
                if kind == "turn_continued" and m["turn_id"] == answer_turn:  # user was cut off
                    t_first_audio = answer_turn = None
                    talk_task and talk_task.cancel()
                    talk_task = None
                elif onset and "bargein_rx_ms" not in res:
                    res["bargein_rx_ms"] = round((t - onset["t"]) * 1000, 1)
                live["turn"] = None
                await c.ws.send(json.dumps({"type": kind == "interrupt" and "playback_stopped"
                                            or "playback_ended", "turn_id": m["turn_id"], "played_ms": 600}))
            elif kind == "bargein_metrics":
                res.setdefault("bargein_server", m)
            elif kind == "turn_metrics" and m["turn_id"] == answer_turn and "server" not in res:
                res["server"] = m
                if bargein_pcm is None:  # simulate the end of playback right away
                    await c.ws.send(json.dumps({"type": "playback_ended", "turn_id": m["turn_id"]}))
                    break
                # with barge-in we keep "playing" the long answer so the interruption hits speech
            elif kind == "turn_metrics" and "bargein_server" in res and m["turn_id"] != answer_turn \
                    and m["turn_id"] not in c.dead:
                await c.ws.send(json.dumps({"type": "playback_ended", "turn_id": m["turn_id"]}))
                break  # the interruption itself became a turn and was answered
            elif kind == "error":
                res["error"] = m["message"]
    finally:
        done.set()
        if talk_task:
            talk_task.cancel()
        await asyncio.gather(mic_task, *( [talk_task] if talk_task else []), return_exceptions=True)

    res["ttfab_client_ms"] = round((t_first_audio - t_voice_end) * 1000, 1) if t_first_audio else None
    answer = (res.get("server") or {}).get("response", "")
    res["answer"] = answer
    s = res.get("server") or {}
    res["keyword_match"] = None if c.mock else any(
        re.search(rf"\b{re.escape(k)}\b", answer, re.I) for k in case["expect"])
    res["correct"] = None if c.mock else bool(res["keyword_match"] and s.get("vision_used")
        and not (res.get("error") or s.get("error")) and s.get("degraded") not in {"notice", "text_only"})
    res["quality_method"] = "ungraded_mock" if c.mock else "keyword_plus_vision_proxy_requires_manual_review"
    return res


async def main_async(args):
    evidence = provenance()
    manifest = json.loads((ASSETS / "cases.json").read_text())
    cases = [c for c in manifest["cases"] if not args.cases or c["name"] in args.cases]
    if not cases:
        raise ValueError("No benchmark cases selected")
    unknown = set(args.cases or []) - {c["name"] for c in manifest["cases"]}
    if unknown:
        raise ValueError(f"Unknown cases: {sorted(unknown)}")
    bargein_pcm = load_wav(ASSETS / manifest["bargein_audio"]) if args.bargein else None

    results = []
    async with Client(args.url, args.fps, args.allow_live) as c:
        c.bargein_text = manifest.get("bargein_text", c.bargein_text)
        cfg = c.hello["config"]
        print(f"server: providers={cfg['providers']} model={c.hello['llm_model']} "
              f"vision_mode={cfg['vision_mode']}  runs={args.runs} cases={len(cases)}")
        if args.vision_mode:
            await c.ws.send(json.dumps({"type": "set", "vision_mode": args.vision_mode}))
        for r in range(args.runs):
            for case in cases:
                await c.ws.send(json.dumps({"type": "reset"}))
                res = await run_case(c, case, bargein_pcm)
                res["run"] = r
                results.append(res)
                s = res.get("server") or {}
                ok = {True: "✓", False: "✗", None: "-"}[res["correct"]]
                print(f"[{r}] {case['name']:14s} TTFAB client={res['ttfab_client_ms']} "
                      f"server={s.get('ttfab_ms')} ms  llm={s.get('llm_ttft_ms')} tts={s.get('tts_ttfb_ms')} "
                      f"spec={'hit' if s.get('speculative_hit') else 'miss'} {ok} "
                      f"{('barge-in ' + str(res.get('bargein_rx_ms')) + ' ms ') if args.bargein else ''}"
                      f"| {res['answer'][:70]!r}")
                await asyncio.sleep(args.gap)

    graded = [r["correct"] for r in results if r["correct"] is not None]
    acceptable = [r for r in results if not (r.get("error") or (r.get("server") or {}).get("error"))
                  and (r.get("server") or {}).get("degraded") != "notice"]
    timed = [r for r in acceptable if valid_number(r["ttfab_client_ms"]) and r["ttfab_client_ms"] >= 0]
    srv = [r.get("server") or {} for r in timed]
    summary = {
        "schema_version": 2,
        "evidence_type": "simulated_providers" if c.mock else "live_providers",
        "measurement": {
            "ttfab_client_ms": "last energy-positive audio frame sent -> first audio packet received",
            "speech_boundary": "relative RMS > -35 dB of peak; 32 ms frames; not human annotated",
            "ttfab_server_ms": "server VAD last voiced frame arrival -> outbound audio enqueue",
            "bargein": "interrupt-control arrival and simulated playback ACK; no actual audio rendering",
            "quality": "keyword + vision presence proxy; negations and hallucinations require manual review",
            "rate_denominator": "all attempted cases, including missing audio/errors/notices",
            "latency_population": "finite nonnegative first audio arrivals without errors/notices; interruption runs may be interrupted",
        },
        "config": {**c.hello["config"], "llm_model": c.hello["llm_model"],
                   "vision_mode_override": args.vision_mode},
        "turns": len(results),
        "valid_first_audio_arrivals": len(timed),
        "errors": sum(bool(r.get("error") or (r.get("server") or {}).get("error")) for r in results),
        "notices": sum((r.get("server") or {}).get("degraded") == "notice" for r in results),
        "missing_audio": sum(r["ttfab_client_ms"] is None for r in results),
        "invalid_or_early_audio": sum(r["ttfab_client_ms"] is not None and
                                     (not valid_number(r["ttfab_client_ms"]) or r["ttfab_client_ms"] < 0)
                                     for r in results),
        "ttfab_client_ms": stats([r["ttfab_client_ms"] for r in timed]),
        "ttfab_server_ms": stats([s.get("ttfab_ms") for s in srv]),
        "endpoint_wait_ms": stats([s.get("endpoint_wait_ms") for s in srv]),
        "asr_finalize_ms": stats([s.get("asr_finalize_ms") for s in srv]),
        "llm_ttft_ms": stats([s.get("llm_ttft_ms") for s in srv]),
        "tts_ttfb_ms": stats([s.get("tts_ttfb_ms") for s in srv]),
        "llm_start_vs_speech_end_ms": stats([s.get("llm_start_vs_speech_end_ms") for s in srv]),
        "prompt_tokens": stats([s.get("prompt_tokens") for s in srv]),
        "speculation_hit_rate": round(sum(bool(s.get("speculative_hit")) for s in srv) / max(1, len(srv)), 3),
        "ttfab_client_under_500_rate": round(sum(meets_deadline(r["ttfab_client_ms"]) for r in acceptable)
                                             / max(1, len(results)), 3),
        "accuracy": round(sum(graded) / len(graded), 3) if graded else None,
    }
    if args.bargein:
        bs = [r.get("bargein_server") or {} for r in results]
        summary["bargein"] = {
            "client_onset_to_interrupt_ms": stats([r.get("bargein_rx_ms") for r in results]),
            "server_detect_ms": stats([b.get("detect_ms") for b in bs]),
            "server_cancel_ms": stats([b.get("server_cancel_ms") for b in bs]),
            "server_detect_to_client_stop_ms": stats([b.get("client_stop_ms") for b in bs]),
        }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"bench-{time.strftime('%Y%m%d-%H%M%S')}-{cfg['providers']}.json"
    out.write_text(json.dumps({"provenance": evidence, "summary": summary, "results": results}, indent=2),
                   encoding="utf-8")
    print("\n" + markdown(summary))
    print(f"\nsaved {out}")
    if args.check and (len(timed) != len(results) or (args.bargein and any(
            not valid_number(r.get("bargein_rx_ms")) or not r.get("bargein_server") for r in results))):
        raise SystemExit("Benchmark correctness check failed: missing response/error/notice/interrupt evidence. "
                         "See the saved artifact. This check does not enforce latency or semantic accuracy.")


def markdown(summary: dict) -> str:
    """Report-ready table of the latency distribution and quality numbers."""
    rows = [("TTFAB, client-measured (end of speech -> first audio byte)", "ttfab_client_ms"),
            ("TTFAB, server-measured", "ttfab_server_ms"),
            ("endpoint wait (end of speech -> turn committed)", "endpoint_wait_ms"),
            ("ASR finalize", "asr_finalize_ms"),
            ("LLM time to first token", "llm_ttft_ms"),
            ("TTS time to first byte", "tts_ttfb_ms"),
            ("LLM start relative to end of speech (negative = speculative)", "llm_start_vs_speech_end_ms")]
    if "bargein" in summary:
        rows += [(f"barge-in: {k.replace('_', ' ')}", ("bargein", k)) for k in summary["bargein"]]
    out = ["| metric (ms) | n | mean | p50 | p90 | p95 | min | max |", "|---|---|---|---|---|---|---|---|"]
    for label, key in rows:
        st = summary[key[0]][key[1]] if isinstance(key, tuple) else summary[key]
        if st.get("n"):
            out.append(f"| {label} | {st['n']} | {st['mean']} | {st['p50']} | {st['p90']} | {st['p95']} "
                       f"| {st['min']} | {st['max']} |")
    out.append("")
    out.append(f"- turns: {summary['turns']}, TTFAB < 500 ms (client): "
               f"{summary['ttfab_client_under_500_rate']:.0%}, speculation hit rate: "
               f"{summary['speculation_hit_rate']:.0%}")
    if summary.get("accuracy") is not None:
        out.append(f"- keyword + vision proxy: {summary['accuracy']:.0%} (manual accuracy review required)")
    out.append(f"- evidence: {summary.get('evidence_type', 'legacy')}; headless client does not render audio")
    if summary["prompt_tokens"].get("n"):
        out.append(f"- prompt tokens per turn (median): {summary['prompt_tokens']['p50']}")
    return "\n".join(out)


def main():
    # Windows consoles default to cp1252, which cannot print the ✓/✗ marks.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--gap", type=float, default=1.0, help="seconds between turns (rate limits)")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--bargein", action="store_true")
    ap.add_argument("--vision-mode", choices=["latest", "multi", "mosaic"])
    ap.add_argument("--allow-live", action="store_true", help="explicitly allow consuming live provider quota/credits")
    ap.add_argument("--check", action="store_true", help="exit nonzero on missing audio/errors/notices or requested interrupt evidence")
    args = ap.parse_args()
    if args.runs < 1 or args.fps <= 0 or args.gap < 0:
        ap.error("runs and fps must be positive; gap must be nonnegative")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
