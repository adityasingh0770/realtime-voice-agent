"""One assistant response: VLM token stream -> chunker -> streaming TTS -> socket.

Stages run as separate asyncio tasks joined by the TTS stream, so the LLM keeps
generating while earlier sentences are already being synthesised and sent.

A run can be *speculative*: started during a short pause before we are sure
the user has finished. Its audio is held back until `commit()`. If the user
keeps talking, the run is cancelled and nothing was ever played.

Rate limits: a visual question keeps its evidence or receives an explicit notice;
it is never silently converted into a blind text-only answer. Supported local
camera checks use the same speech pipeline without making an LLM request.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable

from ..llm.budget import RateLimited
from ..llm.chat import ProviderError
from ..llm.chat import LLMChunk
from ..tts.base import ChunkDone
from .chunker import SentenceChunker

log = logging.getLogger("response")

RATE_LIMIT_NOTICE = "Sorry, I'm being rate limited for a moment. Please ask me again in a few seconds."
PROVIDER_ERROR_NOTICE = "Sorry, I can't reach my language model right now. Please check the API key or credit."
VISION_LIMIT_NOTICE = "Camera understanding has reached its free limit. Please try this camera question again in a moment."


class ResponseRun:
    def __init__(self, run_id: int, user_text: str,
                 build_messages: Callable[[bool], Awaitable[list[dict]]],
                 llm, tts, send_audio: Callable[[int, int, bytes], None],
                 on_first_audio: Callable[["ResponseRun"], None],
                 on_finished: Callable[["ResponseRun"], None],
                 on_text: Callable[["ResponseRun", str], None] | None = None,
                 speculative: bool = False):
        self.id = run_id
        self.user_text = user_text
        self._build_messages = build_messages
        self._llm, self._tts_engine = llm, tts
        self._send_audio = send_audio
        self._on_first_audio, self._on_finished, self._on_text = on_first_audio, on_finished, on_text
        self.committed = not speculative
        self.speculative = speculative
        self.cancelled = False
        self.finished = False
        self.error: str | None = None
        self.t: dict[str, float] = {}
        self.text = ""
        self.chunks: list[str] = []
        self.chunk_end_ms: list[float] = []  # cumulative audio ms at the end of each chunk
        self.audio_ms = 0.0
        self.usage: dict | None = None
        self.vision = None  # VisualContext used for this run
        self.degraded: str | None = None  # "text_only" | "notice" when rate limits forced a fallback
        self.model_used: str | None = None  # model that produced the first text of this run
        self.vision_used = False
        self.requires_vision = False
        self.local_answer: str | None = None
        self._held: list[bytes] = []
        self._seq = 0
        self._tts = None
        self._tts_open: asyncio.Task | None = None
        self._producer: asyncio.Task | None = None
        self._task: asyncio.Task | None = None

    # -- control ----------------------------------------------------------------
    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name=f"run-{self.id}")

    def commit(self) -> None:
        """Speculation confirmed: release held audio and stream from now on."""
        if self.committed:
            return
        self.committed = True
        if self.text and self._on_text:
            self._on_text(self, self.text)
        held, self._held = self._held, []
        for pcm in held:
            self._emit(pcm)

    async def cancel(self) -> None:
        """Stop generation and synthesis immediately. Safe to call at any time."""
        if self.cancelled or self.finished:
            self.cancelled = True
            return
        self.cancelled = True
        for t in (self._producer, self._tts_open, self._task):
            if t and not t.done():
                t.cancel()
        tts = self._tts
        if tts is None and self._tts_open and self._tts_open.done() and not self._tts_open.cancelled() \
                and self._tts_open.exception() is None:
            tts = self._tts_open.result()
        if tts is not None:
            await tts.cancel()
        if self._task:
            await asyncio.wait([self._task], timeout=0.1)

    def spoken_text(self, played_ms: float) -> str:
        """Approximate text the user actually heard before an interruption."""
        out = []
        start = 0.0
        for chunk, end in zip(self.chunks, self.chunk_end_ms):
            if played_ms >= end:
                out.append(chunk)
            else:
                frac = max(0.0, (played_ms - start) / max(1.0, end - start))
                words = chunk.split()
                out.append(" ".join(words[:int(len(words) * frac)]))
                break
            start = end
        return " ".join(w for w in out if w).strip()

    # -- internals ----------------------------------------------------------------
    def _emit(self, pcm: bytes) -> None:
        if "first_audio_out" not in self.t:
            self.t["first_audio_out"] = time.perf_counter()
            self._on_first_audio(self)
        self._send_audio(self.id, self._seq, pcm)
        self._seq += 1

    async def _run(self) -> None:
        try:
            self._tts_open = asyncio.create_task(self._tts_engine.open_stream())
            messages = await self._build_messages(False)
            self.t["llm_request"] = time.perf_counter()
            self._producer = asyncio.create_task(self._produce(messages))
            self._tts = await self._tts_open
            sample_rate = self._tts_engine.sample_rate
            async for item in self._tts:
                if isinstance(item, ChunkDone):
                    self.chunk_end_ms.append(self.audio_ms)
                    continue
                self.t.setdefault("tts_first_audio", time.perf_counter())
                self.audio_ms += len(item) / 2 / sample_rate * 1000
                if self.committed:
                    self._emit(item)
                else:
                    self._held.append(item)
            await self._producer
        except asyncio.CancelledError:
            if self._tts is not None:
                await self._tts.cancel()
            raise
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            if isinstance(e, (RateLimited, ProviderError)) and not self.committed:
                log.info("speculative run %s dropped: %s", self.id, str(e)[:120])  # expected, no traceback
            else:
                log.exception("response run %s failed", self.id)
            if self._tts is not None:
                await self._tts.cancel()
            if self._producer:
                self._producer.cancel()
        finally:
            if not self.cancelled:
                self.finished = True
                self._on_finished(self)

    async def _llm_chunks(self, messages: list[dict]):
        if self.local_answer is not None:
            self.model_used = "local-vision" if self.vision_used else "local-notice"
            yield LLMChunk(self.local_answer)
            return
        produced = False
        try:
            async for c in self._llm.stream(messages):
                if not produced and c.text:
                    self.model_used = getattr(self._llm, "last_model", None) or getattr(self._llm, "model", None)
                produced = produced or bool(c.text)
                yield c
            return
        except ProviderError as e:  # bad key / no credit: waiting will not help, say so once
            if produced or not self.committed:
                raise
            log.error("run %s: %s", self.id, e)
            self.degraded = "notice"
            yield LLMChunk(PROVIDER_ERROR_NOTICE)
            return
        except RateLimited as e:
            if produced or not self.committed:
                raise  # a speculative run just fails; the commit starts a fresh, budgeted run
            log.warning("run %s rate limited (%s); falling back", self.id, e)
        if self.requires_vision:
            # A text-only retry cannot count fingers or see clothing. Never silently remove
            # the evidence and ask the model to pretend the camera is unavailable.
            self.degraded = "notice"
            self.vision_used = False
            yield LLMChunk(VISION_LIMIT_NOTICE)
            return
        if any(isinstance(m.get("content"), list) and
               any(p.get("type") == "image_url" for p in m["content"]) for m in messages):
            try:
                self.degraded = "text_only"
                async for c in self._llm.stream(await self._build_messages(True)):
                    yield c
                return
            except RateLimited as e:
                log.warning("run %s text-only fallback also rate limited (%s)", self.id, e)
        self.degraded = "notice"
        yield LLMChunk(RATE_LIMIT_NOTICE)

    async def _produce(self, messages: list[dict]) -> None:
        chunker = SentenceChunker()
        tts = None
        try:
            async for c in self._llm_chunks(messages):
                if c.usage:
                    self.usage = c.usage
                if not c.text:
                    continue
                self.t.setdefault("llm_first_token", time.perf_counter())
                self.text += c.text
                if self.committed and self._on_text:
                    self._on_text(self, c.text)
                for chunk in chunker.feed(c.text):
                    tts = tts or await self._tts_open
                    self.t.setdefault("first_tts_text", time.perf_counter())
                    self.chunks.append(chunk)
                    await tts.say(chunk)
            for chunk in chunker.flush():
                tts = tts or await self._tts_open
                self.t.setdefault("first_tts_text", time.perf_counter())
                self.chunks.append(chunk)
                await tts.say(chunk)
        finally:
            self.t["llm_done"] = time.perf_counter()
            if not self.cancelled:
                tts = tts or await self._tts_open
                await tts.end()  # lets the audio loop finish after the last chunk
