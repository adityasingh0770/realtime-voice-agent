"""Offline TTS stand-in: a soft two-tone "voice" whose length follows the text,
with a configurable time-to-first-byte, streamed faster than real time like a real engine."""
from __future__ import annotations

import asyncio

import numpy as np

from .base import ChunkDone


class MockTTSStream:
    def __init__(self, sample_rate: int, ttfb: float):
        self.sr, self.ttfb = sample_rate, ttfb
        self._q: asyncio.Queue = asyncio.Queue()
        self._texts: asyncio.Queue = asyncio.Queue()
        self._task = asyncio.create_task(self._synth())

    async def say(self, text: str) -> None:
        self._texts.put_nowait(text)

    async def end(self) -> None:
        self._texts.put_nowait(None)

    async def _synth(self) -> None:
        idx = 0
        while (text := await self._texts.get()) is not None:
            await asyncio.sleep(self.ttfb)
            dur = min(6.0, 0.06 * len(text))
            t = np.arange(int(dur * self.sr)) / self.sr
            env = 0.5 * (1 - np.cos(2 * np.pi * np.minimum(t / dur, 1)))  # fade in/out
            sig = (0.12 * env * (np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 330 * t)))
            pcm = (sig * 32767).astype("<i2").tobytes()
            step = int(0.04 * self.sr) * 2  # 40 ms chunks
            for i in range(0, len(pcm), step):
                self._q.put_nowait(pcm[i:i + step])
                await asyncio.sleep(0.008)  # ~5x faster than real time
            self._q.put_nowait(ChunkDone(idx))
            idx += 1
        self._q.put_nowait(None)

    async def __aiter__(self):
        while (item := await self._q.get()) is not None:
            yield item

    async def cancel(self) -> None:
        self._task.cancel()


class MockTTS:
    def __init__(self, sample_rate: int = 24000, ttfb_ms: float = 90.0):
        self.sample_rate = sample_rate
        self.ttfb = ttfb_ms / 1000

    async def prewarm(self) -> None:
        pass

    async def open_stream(self) -> MockTTSStream:
        return MockTTSStream(self.sample_rate, self.ttfb)

    async def aclose(self) -> None:
        pass
