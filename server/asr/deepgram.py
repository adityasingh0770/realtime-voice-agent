"""Deepgram streaming speech-to-text over a raw WebSocket.

We do our own end-of-turn detection with the local VAD. When it sees the user
pause we send {"type": "Finalize"}, and Deepgram returns the buffered words as a
final result marked `from_finalize`, which is much faster than waiting for its
own endpointing.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from urllib.parse import urlencode

import websockets

from .base import TranscriptCallback, TranscriptEvent

log = logging.getLogger("asr.deepgram")


class DeepgramASR:
    URL = "wss://api.deepgram.com/v1/listen"

    def __init__(self, api_key: str, model: str = "nova-3", sample_rate: int = 16000,
                 host: str = "api.deepgram.com"):
        self.URL = f"wss://{host}/v1/listen"
        self._api_key = api_key
        self._params = urlencode({
            "model": model, "encoding": "linear16", "sample_rate": sample_rate, "channels": 1,
            "interim_results": "true", "punctuate": "true", "smart_format": "true",
            "endpointing": "false",  # the local VAD decides when a turn ends
        })
        self._queue: asyncio.Queue[bytes | str | None] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._cb: TranscriptCallback | None = None
        self._closed = False

    async def start(self, on_transcript: TranscriptCallback) -> None:
        self._cb = on_transcript
        self._tasks.append(asyncio.create_task(self._run(), name="deepgram-asr"))

    def begin_utterance(self) -> None:
        pass  # audio is gated by the VAD, so utterances are already separated

    def send_audio(self, pcm16: bytes) -> None:
        self._queue.put_nowait(pcm16)

    async def finalize(self) -> None:
        self._queue.put_nowait(json.dumps({"type": "Finalize"}))

    async def close(self) -> None:
        self._closed = True
        self._queue.put_nowait(None)
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _run(self) -> None:
        backoff = 0.5
        while not self._closed:
            try:
                async with websockets.connect(
                    f"{self.URL}?{self._params}",
                    additional_headers={"Authorization": f"Token {self._api_key}"},
                    max_size=None, ping_interval=20,
                ) as ws:
                    log.info("connected")
                    backoff = 0.5
                    recv = asyncio.create_task(self._recv(ws))
                    try:
                        await self._send(ws)
                    finally:
                        recv.cancel()
                        await asyncio.gather(recv, return_exceptions=True)
                    if self._closed:
                        await ws.send(json.dumps({"type": "CloseStream"}))
                        return
            except asyncio.CancelledError:
                raise
            except Exception as e:  # network blip: reconnect, audio meanwhile is queued
                log.warning("connection error: %s (reconnecting in %.1fs)", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 5.0)

    async def _send(self, ws) -> None:
        while True:
            try:
                item = await asyncio.wait_for(self._queue.get(), timeout=5.0)
            except asyncio.TimeoutError:  # Deepgram closes after ~10 s without data
                await ws.send(json.dumps({"type": "KeepAlive"}))
                continue
            if item is None:
                return
            await ws.send(item)

    async def _recv(self, ws) -> None:
        async for raw in ws:
            if isinstance(raw, bytes):
                continue
            msg = json.loads(raw)
            if msg.get("type") != "Results":
                if msg.get("type") == "Error":
                    log.error("deepgram error: %s", msg)
                continue
            alts = msg.get("channel", {}).get("alternatives") or [{}]
            text = alts[0].get("transcript", "")
            if self._cb:
                self._cb(TranscriptEvent(text=text, is_final=bool(msg.get("is_final")),
                                         from_finalize=bool(msg.get("from_finalize")),
                                         ts=time.perf_counter()))
