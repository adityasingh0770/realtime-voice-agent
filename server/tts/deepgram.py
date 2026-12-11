"""Deepgram Aura streaming TTS over WebSocket, with a pre-opened spare connection.

Each response gets its *own* WebSocket: cancelling a response (barge-in) is then
just "drop this socket", with no risk of stale audio from the cancelled turn
arriving later on a shared connection. To keep the connect handshake off the
critical path, one spare connection is always kept open and refreshed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from urllib.parse import urlencode

import websockets
from websockets.protocol import State

from .base import ChunkDone

log = logging.getLogger("tts.deepgram")

_SPARE_MAX_AGE = 40.0  # s; refresh before the server may drop an idle socket


class DeepgramTTSStream:
    def __init__(self, ws):
        self._ws = ws
        self._q: asyncio.Queue = asyncio.Queue()
        self._sent = 0
        self._flushed = 0
        self._ended = False
        self._recv_task = asyncio.create_task(self._recv(), name="deepgram-tts-recv")

    async def say(self, text: str) -> None:
        await self._ws.send(json.dumps({"type": "Speak", "text": text}))
        await self._ws.send(json.dumps({"type": "Flush"}))  # synthesize now, don't wait for more text
        self._sent += 1

    async def end(self) -> None:
        self._ended = True
        if self._flushed >= self._sent:
            self._q.put_nowait(None)

    async def _recv(self) -> None:
        try:
            async for msg in self._ws:
                if isinstance(msg, bytes):
                    self._q.put_nowait(msg)
                    continue
                j = json.loads(msg)
                t = j.get("type")
                if t == "Flushed":
                    self._q.put_nowait(ChunkDone(self._flushed))
                    self._flushed += 1
                    if self._ended and self._flushed >= self._sent:
                        self._q.put_nowait(None)
                        return
                elif t == "Warning":
                    log.warning("deepgram tts warning: %s", j)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._q.put_nowait(e)
        self._q.put_nowait(None)

    async def __aiter__(self):
        while True:
            item = await self._q.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    async def cancel(self) -> None:
        self._recv_task.cancel()
        # closing handshake happens in the background: it must not delay barge-in
        asyncio.create_task(_close_quietly(self._ws))

    async def close(self) -> None:
        await self.cancel()


async def _close_quietly(ws) -> None:
    try:
        await asyncio.wait_for(ws.close(), 2.0)
    except Exception:
        pass


class DeepgramTTS:
    URL = "wss://api.deepgram.com/v1/speak"

    def __init__(self, api_key: str, model: str, sample_rate: int = 24000,
                 host: str = "api.deepgram.com"):
        self.URL = f"wss://{host}/v1/speak"
        self.sample_rate = sample_rate
        self._headers = {"Authorization": f"Token {api_key}"}
        self._url = f"{self.URL}?" + urlencode(
            {"model": model, "encoding": "linear16", "sample_rate": sample_rate})
        self._spare: tuple[object, float] | None = None
        self._spare_task: asyncio.Task | None = None

    async def _connect(self):
        # Deepgram answers HTTP 429 when too many sockets are opened at once (e.g. two
        # browser tabs plus spare sockets): back off briefly instead of failing the answer.
        for attempt in range(3):
            try:
                return await websockets.connect(self._url, additional_headers=self._headers,
                                                max_size=None, ping_interval=20)
            except websockets.exceptions.InvalidStatus as e:
                if attempt == 2 or getattr(e.response, "status_code", None) != 429:
                    raise
                await asyncio.sleep(0.25 * (attempt + 1))

    def _spare_ok(self) -> bool:
        if not self._spare:
            return False
        ws, born = self._spare
        return ws.state is State.OPEN and time.perf_counter() - born < _SPARE_MAX_AGE

    async def _refill(self) -> None:
        try:
            ws = await self._connect()
            if self._spare:
                asyncio.create_task(_close_quietly(self._spare[0]))
            self._spare = (ws, time.perf_counter())
        except Exception as e:
            log.warning("could not open spare TTS socket: %s", e)

    async def prewarm(self) -> None:
        """Make sure a fresh spare socket is (being) opened. Called at speech start."""
        if self._spare_ok() or (self._spare_task and not self._spare_task.done()):
            return
        self._spare_task = asyncio.create_task(self._refill())

    async def open_stream(self) -> DeepgramTTSStream:
        if not self._spare_ok() and self._spare_task and not self._spare_task.done():
            await self._spare_task  # a connect is already in flight: just wait for it
        if self._spare_ok():
            ws, _ = self._spare
            self._spare = None
        else:
            ws = await self._connect()
        self._spare_task = asyncio.create_task(self._refill())
        return DeepgramTTSStream(ws)

    async def aclose(self) -> None:
        if self._spare_task:
            self._spare_task.cancel()
        if self._spare:
            await _close_quietly(self._spare[0])
