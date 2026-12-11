"""Vision ingestion service: bounded queue -> worker thread -> keyframe buffer.

All CPU work (JPEG decode, features, re-encode, mosaic) runs on ONE dedicated
worker thread, so it never blocks the asyncio loop that carries audio, and the
buffer needs no locks. The input queue holds at most 2 frames: if the worker
falls behind, the oldest frame is dropped (fresh frames matter more than old).
"""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable
from pathlib import Path

from ..config import Settings
from .buffer import Keyframe, VisualBuffer, VisualContext
from .keyframes import KeyframeSelector, compute_features
from .local import LocalVision

log = logging.getLogger("vision")


class VisionService:
    def __init__(self, s: Settings, on_keyframe: Callable[[Keyframe], None] | None = None):
        self.mode = s.vision_mode
        self.max_images = s.vision_max_images
        self.selector = KeyframeSelector(
            change_threshold=s.kf_change_threshold, motion_threshold=s.kf_motion_threshold,
            settle_timeout_ms=s.kf_settle_timeout_ms, min_interval_ms=s.kf_min_interval_ms,
            refresh_s=s.kf_refresh_s, min_sharpness=s.kf_min_sharpness)
        self.buffer = VisualBuffer(max_side=s.vision_image_max_side, window_s=s.vision_window_s,
                                   change_threshold=s.kf_change_threshold)
        self._on_keyframe = on_keyframe
        self._q: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=2)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision")
        self.local = LocalVision(Path(__file__).resolve().parents[2] / "models")
        self._warm_local = s.providers == "live"

    @property
    def stats(self):
        return self.selector.stats

    def submit(self, jpeg: bytes, ts: float | None = None) -> None:
        if self._q.full():
            self._q.get_nowait()
            self.selector.stats.dropped_backpressure += 1
        self._q.put_nowait((jpeg, time.perf_counter() if ts is None else ts))

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        if self._warm_local:
            await loop.run_in_executor(self._pool, self.local.warmup)
        while True:
            jpeg, ts = await self._q.get()
            try:
                kept = await loop.run_in_executor(self._pool, self._process, jpeg, ts)
            except Exception as e:  # a corrupt frame must not kill the session
                log.warning("bad frame dropped: %s", e)
                continue
            if self._on_keyframe:
                for kf in kept:
                    self._on_keyframe(kf)

    def _process(self, jpeg: bytes, ts: float) -> list[Keyframe]:
        t0 = time.perf_counter()
        feats = compute_features(jpeg)
        d = self.selector.push(feats, ts, payload=jpeg, feature_ms=(time.perf_counter() - t0) * 1000)
        self.buffer.set_latest(jpeg, ts, 0.0 if d.keep else d.change)
        return [self.buffer.add_keyframe(k.payload, k.ts, k.reason, k.change) for k in d.kept]

    async def select(self, since_ts: float | None, current_only: bool = False) -> VisualContext | None:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, lambda: self.buffer.select(
            "latest" if current_only else self.mode, self.max_images, since_ts))

    async def answer_local(self, text: str, jpeg: bytes) -> str | None:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, self.local.answer, text, jpeg)

    def close(self) -> None:
        # The finalizer is queued behind in-flight detection, on the detector's own worker.
        self._pool.submit(self.local.close)
        self._pool.shutdown(wait=False)
