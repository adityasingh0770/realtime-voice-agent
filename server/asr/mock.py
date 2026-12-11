"""Offline ASR stand-in that behaves like a streaming recogniser.

It cannot recognise speech. The client scripts what is "said" with
{"type": "mock_transcript", "text": ..., "audio_ms": ...}; words are then revealed
in proportion to the speech audio received (interim results every ~300 ms), and
the words heard so far are returned as a final result when finalized. A pause in
the middle of a sentence therefore yields a partial transcript, as with real ASR.
"""
from __future__ import annotations

import asyncio
import math
import time

from .base import TranscriptCallback, TranscriptEvent

_BYTES_PER_MS = 32  # 16 kHz * 2 bytes


class MockASR:
    def __init__(self, latency_ms: float = 60.0):
        self.latency = latency_ms / 1000
        self.next_text = "What do you see in front of you?"
        self.audio_ms = 0.0  # expected speech duration of next_text (0 = reveal all at once)
        self._cb: TranscriptCallback | None = None
        self._heard = 0       # bytes of speech audio in this utterance
        self._finalized = 0   # words already returned as final

    def script(self, text: str, audio_ms: float = 0.0) -> None:
        self.next_text, self.audio_ms = text, audio_ms

    def begin_utterance(self) -> None:
        self._heard = 0
        self._finalized = 0

    def _words_heard(self) -> list[str]:
        words = self.next_text.split()
        if self.audio_ms <= 0:
            return words
        frac = min(1.0, self._heard / _BYTES_PER_MS / self.audio_ms)
        return words[:math.ceil(len(words) * frac - 1e-9)]

    async def start(self, on_transcript: TranscriptCallback) -> None:
        self._cb = on_transcript

    def send_audio(self, pcm16: bytes) -> None:
        before, self._heard = self._heard, self._heard + len(pcm16)
        step = 300 * _BYTES_PER_MS
        if self._cb and before // step != self._heard // step:  # an interim every 300 ms of audio
            pending = self._words_heard()[self._finalized:]
            if pending:
                self._cb(TranscriptEvent(" ".join(pending), False, False, time.perf_counter()))

    async def finalize(self) -> None:
        words = self._words_heard()
        text = " ".join(words[self._finalized:])
        self._finalized = len(words)

        async def _emit():
            await asyncio.sleep(self.latency)
            if self._cb:
                self._cb(TranscriptEvent(text, True, True, time.perf_counter()))

        asyncio.create_task(_emit())

    async def close(self) -> None:
        pass
