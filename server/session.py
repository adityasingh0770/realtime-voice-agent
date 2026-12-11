"""One client connection = one Session.

Decoupled stages, each its own asyncio task, connected by queues:

  WebSocket reader --audio--> AudioPipeline (VAD, ASR gating) --events--> TurnManager
                   --video--> VisionService (worker thread)  <--select--  TurnManager
  TurnManager --> ResponseRun(s) --> Outbound writer (priority queue) --> WebSocket

The reader never blocks: media is queued and processed elsewhere, and outbound
messages have one writer so control messages (interrupt) can jump the queue.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
import uuid
from collections import deque

from fastapi import WebSocket, WebSocketDisconnect

from .asr.mock import MockASR
from .audio.vad import VADEvent, VADSegmenter, make_vad, pcm16_to_float
from .config import Settings
from .metrics import MetricsLog
from .pipeline.turn_manager import TurnManager
from .protocol import AUDIO_IN, FRAME_MS, FRAME_SAMPLES, VIDEO_IN, pack_audio_out
from .vision.service import VisionService

log = logging.getLogger("session")


class Outbound:
    """Single writer for the socket. Priority 0 = control that must not wait behind audio."""

    def __init__(self, ws: WebSocket):
        self._ws = ws
        self._q: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._seq = itertools.count()
        self._cancelled: set[int] = set()
        self.muted = False  # set when this session is replaced: no more audio may leave

    def json(self, obj: dict, urgent: bool = False) -> None:
        obj.setdefault("server_ts", time.perf_counter())
        self._q.put_nowait((0 if urgent else 1, next(self._seq), json.dumps(obj)))

    def audio(self, turn_id: int, seq: int, pcm: bytes) -> None:
        self._q.put_nowait((1, next(self._seq), (turn_id, pack_audio_out(turn_id, seq, pcm))))

    def cancel_turn(self, turn_id: int) -> None:
        self._cancelled.add(turn_id)

    def interrupt(self, turn_id: int | None) -> None:
        if turn_id is not None:
            self.cancel_turn(turn_id)
        self.json({"type": "interrupt", "turn_id": turn_id}, urgent=True)

    async def run(self) -> None:
        while True:
            _, _, msg = await self._q.get()
            if isinstance(msg, tuple):
                turn_id, data = msg
                if self.muted or turn_id in self._cancelled:
                    continue  # audio of an interrupted / discarded turn never leaves the server
                await self._ws.send_bytes(data)
            else:
                await self._ws.send_text(msg)


class AudioPipeline:
    """Frames -> VAD -> turn events; also gates which audio reaches the ASR."""

    def __init__(self, s: Settings, asr, turns: TurnManager, out: Outbound):
        self.vad = make_vad(s.vad_backend)
        self.seg = VADSegmenter(s.vad_threshold, s.vad_neg_threshold, s.vad_start_ms,
                                s.vad_speculate_ms, s.vad_end_ms, s.bargein_threshold, s.bargein_ms,
                                s.vad_eager_ms)
        self.asr, self.turns, self.out = asr, turns, out
        self.q: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue()
        self._acc = b""
        self._preroll: deque[bytes] = deque(maxlen=max(1, s.vad_preroll_ms // FRAME_MS))
        self._arrival: deque[tuple[int, float]] = deque(maxlen=256)  # (frame index, arrival time)
        self._vad_ms_total = 0.0
        self.frames = 0

    def set_agent_audible(self, audible: bool) -> None:
        self.seg.agent_audible = audible

    def _arrival_of(self, frame_index: int) -> float:
        for i, t in reversed(self._arrival):
            if i <= frame_index:
                return t
        return self._arrival[0][1] if self._arrival else time.perf_counter()

    async def run(self) -> None:
        nbytes = FRAME_SAMPLES * 2
        while True:
            pcm, t_arrival = await self.q.get()
            self._acc += pcm
            while len(self._acc) >= nbytes:
                frame, self._acc = self._acc[:nbytes], self._acc[nbytes:]
                self._process(frame, t_arrival)
                await asyncio.sleep(0)  # let other tasks run between frames of a burst

    def _process(self, frame: bytes, t_arrival: float) -> None:
        idx = self.seg.frame_index
        self._arrival.append((idx, t_arrival))
        t0 = time.perf_counter()
        prob = self.vad(pcm16_to_float(frame))
        self._vad_ms_total += (time.perf_counter() - t0) * 1000
        self.frames += 1
        ev = self.seg.push(prob)
        if self.frames % 4 == 0:
            self.out.json({"type": "vad", "p": round(prob, 2), "speech": self.seg.in_speech})

        if ev and ev.event is VADEvent.START:
            self.asr.begin_utterance()
            for f in self._preroll:  # include the audio from before we were sure
                self.asr.send_audio(f)
            self._preroll.clear()
            self.turns.post("vad_start", t_onset=self._arrival_of(ev.frame_index),
                            t_detect=time.perf_counter())
        if self.seg.in_speech or (ev and ev.event is VADEvent.END):
            self.asr.send_audio(frame)
        else:
            self._preroll.append(frame)
        if ev and ev.event is VADEvent.PAUSE:
            self.turns.post("vad_pause", t=time.perf_counter())
        elif ev and ev.event is VADEvent.EAGER:
            self.turns.post("vad_eager", t_speech_end=self._arrival_of(ev.frame_index - 1))
        elif ev and ev.event is VADEvent.RESUME:
            self.turns.post("vad_resume", t=time.perf_counter())
        elif ev and ev.event is VADEvent.END:
            # speech ended when the last voiced frame (end index - 1) arrived
            self.turns.post("vad_end", t_speech_end=self._arrival_of(ev.frame_index - 1))

    @property
    def avg_vad_ms(self) -> float:
        return self._vad_ms_total / max(1, self.frames)


class Session:
    def __init__(self, ws: WebSocket, s: Settings, providers):
        self.ws, self.s = ws, s
        self.id = uuid.uuid4().hex[:8]
        self.llm, self.tts, self.make_asr = providers
        self.asr = self.make_asr()
        self.out = Outbound(ws)
        self.metrics = MetricsLog(s.metrics_dir, self.id)
        self.vision = VisionService(s, on_keyframe=self._on_keyframe)
        self.turns = TurnManager(s, self.llm, self.tts, self.asr, self.vision, self.out, self.metrics,
                                 set_agent_audible=lambda a: self.audio.set_agent_audible(a),
                                 end_vad_segment=lambda: self.audio.seg.end_segment())
        self.audio = AudioPipeline(s, self.asr, self.turns, self.out)
        self._tasks: list[asyncio.Task] = []

    def _on_keyframe(self, kf) -> None:
        self.out.json({"type": "keyframe", "id": kf.id, "reason": kf.reason,
                       "change": round(kf.change, 3), "thumb": kf.thumb_b64})

    async def _stats_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            self.out.json({"type": "vision_stats", **self.vision.stats.as_dict(),
                           "vad_avg_ms": round(self.audio.avg_vad_ms, 3)})

    async def run(self) -> None:
        await self.ws.accept()
        await self.asr.start(lambda ev: self.turns.post("transcript", ev=ev))
        self._tasks = [asyncio.create_task(c, name=n) for n, c in [
            ("outbound", self.out.run()), ("audio", self.audio.run()), ("vision", self.vision.run()),
            ("turns", self.turns.loop()), ("stats", self._stats_loop())]]
        asyncio.create_task(self.tts.prewarm())
        asyncio.create_task(self.llm.warmup())
        self.out.json({"type": "hello", "session_id": self.id, "config": self.s.public(),
                       "llm_model": getattr(self.llm, "model", "?")})
        log.info("session %s started (%s providers)", self.id, self.s.providers)
        try:
            await self._reader()
        except WebSocketDisconnect:
            pass
        finally:
            await self.close()

    async def _reader(self) -> None:
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            now = time.perf_counter()
            data = msg.get("bytes")
            if data:
                kind = data[0]
                if kind == AUDIO_IN:
                    self.audio.q.put_nowait((data[1:], now))
                elif kind == VIDEO_IN:
                    self.vision.submit(data[1:], now)
                continue
            if msg.get("text"):
                try:
                    self._on_control(json.loads(msg["text"]), now)
                except (ValueError, KeyError, TypeError) as e:  # a bad message must not end the session
                    log.warning("ignored malformed control message: %s", e)

    def _on_control(self, m: dict, now: float) -> None:
        t = m.get("type")
        if t == "playback_started":
            self.turns.post("client_playback_started", turn_id=m["turn_id"], t=now)
        elif t == "playback_ended":
            self.turns.post("client_playback_ended", turn_id=m["turn_id"])
        elif t == "playback_stopped":
            self.turns.post("client_playback_stopped", turn_id=m.get("turn_id"),
                            played_ms=m.get("played_ms"))
        elif t == "mock_transcript" and isinstance(self.asr, MockASR):
            self.asr.script(m["text"], float(m.get("audio_ms", 0)))
        elif t == "set":
            if m.get("vision_mode") in ("latest", "multi", "mosaic"):
                self.vision.mode = m["vision_mode"]
            if isinstance(m.get("vision_max_images"), int):
                self.vision.max_images = max(1, min(3, m["vision_max_images"]))
        elif t == "reset":
            self.turns.post("reset")
        elif t == "ping":
            self.out.json({"type": "pong", "client_ts": m.get("client_ts")}, urgent=True)

    async def replace(self) -> None:
        """Another client connected: only one agent may speak, so this one stops now.
        Audio is muted at once, the client is told why (it must not reconnect), then closed."""
        self.out.muted = True
        self.out.json({"type": "replaced"}, urgent=True)
        await asyncio.sleep(0.2)  # let the notice reach the old client before the socket closes
        try:
            await self.ws.close(code=4000, reason="replaced by a newer session")
        except Exception:  # already closed
            pass
        log.info("session %s replaced by a newer session", self.id)

    async def close(self) -> None:
        await self.turns.shutdown()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.asr.close()
        self.vision.close()
        log.info("session %s closed after %d turns", self.id, len(self.metrics.turns))
