"""Turn-taking orchestrator.

Written as an *actor*: every input (VAD events, transcripts, client acks,
response-run callbacks) is posted to one queue and handled sequentially by one
task, so the conversation state is never mutated concurrently and the logic
reads like a state machine.

    LISTENING --vad start--> USER_SPEAKING --vad pause--> (speculative run starts,
        audio held)  --vad resume--> USER_SPEAKING (speculation cancelled)
                     --vad end + ASR final--> THINKING (run committed / restarted)
    THINKING --first audio--> SPEAKING --run done & playback ended--> LISTENING
    THINKING/SPEAKING --vad start (barge-in)--> cancel run, tell client to stop,
                                                 USER_SPEAKING
"""
from __future__ import annotations

import asyncio
import difflib
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from ..asr.base import TranscriptEvent
from ..metrics import BargeInMetrics, MetricsLog, TurnMetrics
from ..vision.local import local_question
from .response import ResponseRun

log = logging.getLogger("turns")

SYSTEM_PROMPT = (
    "You are a real-time voice assistant that can see the user through their camera. "
    "Your words are spoken aloud, so answer in one to three short, natural sentences, "
    "and put the direct answer first. Never use lists, markdown, emojis or stage directions. "
    "Ground your answer in the camera image when the question is about what is visible; "
    "When an image is attached, you can inspect it: count raised fingers and identify clothing "
    "colours directly from the current image. Never claim you cannot access the camera when "
    "an image is attached. If older frames are also attached, use the frame labelled now for "
    "questions about the present. Recheck the new image instead of repeating an older answer. "
    "if the image does not show what is asked, say so briefly. "
    "The user's words come from speech recognition and may contain small errors."
)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


_CONTINUATION = {
    "and", "but", "or", "so", "because", "the", "a", "an", "to", "of", "with", "um", "uh", "like",
    "my", "your", "this", "that", "is", "are", "if", "then", "in", "on", "at", "for", "about",
    "from", "what", "which", "how", "i", "we", "you", "it's", "its", "can", "could", "would",
}


# Camera intent needs a visual request or a reference to something in the scene.
# Bare words such as "say", "count", "word" and "describe" also occur in ordinary
# conversation; treating them as camera requests blocks those turns during a quota pause.
_VISUAL = re.compile(
    r"\b(camera|webcam|visible|holding|wearing|pointing)\b|"
    r"\b(what|which)\s+(colou?rs?|shape|size)\b|"
    r"\bhow many (fingers?|hands?|objects?|circles?|squares?)\b|\bwhat you see\b|\bhow do i look\b|"
    r"\b(what is|what's|what are|who is|who's)\s+(it|this|that|these|those)\b|"
    r"\b(can|do|did) you see\b|\bi\s+(just\s+)?(show|showed|showing|hold|held)\b|"
    r"^\s*what(?:'s| has)? changed(?:\s+(since (before|earlier|then)|now))?[?.! ]*$", re.I)
_VISUAL_REFERENCE = re.compile(
    r"\b(this|that|these|those|here)\b|\b(in front of|behind|around) me\b|"
    r"\b(my|your|the)\s+(current\s+)?(hands?|fingers?|face|shirt|glasses|sign|label|screen|"
    r"picture|photo|image|video|background|room|desk|table|wall|scene|circle|squares?|"
    r"card|paper|book|object|thing|item|arrow|logo)\b", re.I)
_VISUAL_TASK = re.compile(
    r"\b(what|which|who|where|how many|see|seeing|saw|seen|look|looking|watch|show|showing|"
    r"shown|read|written|writing|says?|count|describe|recogni[sz]e|identify|changed?)\b", re.I)
_FOLLOW_UP = re.compile(
    r"^\s*(and\s+)?(now|again|what else|what about|how about|"
    r"how many(?=\s*(?:(now|this time|are there)\s*)?[?.!]*$)|which one|the other one|"
    r"(is|are|was|were|can|could|do|does|did|has|have) (it|they|one)|"
    r"(describe|read|count|identify) (it|them))\b", re.I)
_HISTORICAL = re.compile(r"\b(earlier|before|previous|previously|changed?|remember|ago|removed|disappeared)\b", re.I)


def needs_vision(text: str, previous_used_vision: bool = False) -> bool:
    if _VISUAL.search(text) or (_VISUAL_REFERENCE.search(text) and _VISUAL_TASK.search(text)):
        return True
    return previous_used_vision and bool(_FOLLOW_UP.search(text))


def is_echo(heard: str, agent_said: str) -> bool:
    """True if an 'interruption' transcript is mostly the agent's own words picked up by the
    mic (speakers without headphones). Echo comes back as contiguous runs of the agent's
    words, so only runs of 2+ words count, against what was playing around that moment."""
    a, b = _norm(heard).split(), _norm(agent_said).split()
    if len(a) < 2 or not b:
        return False
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    matched = sum(m.size for m in sm.get_matching_blocks() if m.size >= 2)
    return matched / len(a) >= 0.6


def looks_complete(text: str) -> bool:
    """Cheap semantic end-of-turn check on the (punctuated) transcript: a finished sentence
    or question that does not end in a word that usually continues ("and", "the", "um")."""
    t = text.strip()
    if not t or not re.search(r"[.?!]$", t):
        return False
    last = re.sub(r"[^a-z']", "", t.split()[-1].lower())
    return last not in _CONTINUATION


@dataclass
class Utterance:
    t_onset: float
    camera_frames_at_onset: int
    finals: list[str] = field(default_factory=list)
    interim: str = ""
    paused: bool = False
    eager: bool = False          # medium silence reached: may end early if the text is complete
    eager_commit: bool = False
    t_eager_end: float | None = None
    ended: bool = False
    t_pause: float | None = None
    t_speech_end: float | None = None
    t_finalize_sent: float | None = None
    t_asr_final: float | None = None
    finalize_seq: int = 0
    pending_finalize: bool = False
    finalize_timed_out: bool = False
    spec_attempts: int = 0
    spec_skipped_budget: bool = False
    prefix: str = ""  # words from a turn we closed too early (false endpoint) and reopened

    def text(self) -> str:
        body = " ".join([*self.finals, self.interim]).strip()
        if not self.prefix or _norm(body).startswith(_norm(self.prefix)):
            return body
        if not body or _norm(self.prefix).endswith(_norm(body)):
            return self.prefix
        return f"{self.prefix} {body}"


class TurnManager:
    def __init__(self, settings, llm, tts, asr, vision, out, metrics: MetricsLog,
                 set_agent_audible: Callable[[bool], None],
                 end_vad_segment: Callable[[], None] = lambda: None):
        self.s = settings
        self.llm, self.tts, self.asr, self.vision, self.out = llm, tts, asr, vision, out
        self.metrics = metrics
        self._set_agent_audible = set_agent_audible
        self._end_vad_segment = end_vad_segment
        self.q: asyncio.Queue = asyncio.Queue()
        self.state = "listening"
        self.history: list[dict] = []
        self.utt: Utterance | None = None
        self.run: ResponseRun | None = None           # current (speculative or committed)
        self.turn: TurnMetrics | None = None          # metrics of the committed run
        self.last_turn_run: ResponseRun | None = None  # for truncating history after barge-in
        self.client_playing_turn: int | None = None
        self.bargein: BargeInMetrics | None = None
        self._run_ids = 0
        self._pending_turn_metrics: dict[int, TurnMetrics] = {}
        self.last_commit: dict | None = None  # {"run_id", "t", "eager"}
        self.resumable: dict | None = None    # interrupted turn that may resume if it was a false alarm
        self.last_used_vision = False
        self.last_local_question: str | None = None

    # ------------------------------------------------------------------ plumbing
    def post(self, kind: str, **data) -> None:
        self.q.put_nowait((kind, data))

    async def loop(self) -> None:
        while True:
            kind, data = await self.q.get()
            try:
                await getattr(self, f"_on_{kind}")(**data)
            except Exception:
                log.exception("error handling %s", kind)

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.out.json({"type": "state", "state": state})

    def _update_audible(self) -> None:
        audible = (self.run is not None and self.run.committed and "first_audio_out" in self.run.t) \
            or self.client_playing_turn is not None
        self._set_agent_audible(audible)

    # ------------------------------------------------------------------ VAD events
    async def _on_vad_start(self, t_onset: float, t_detect: float) -> None:
        active = self.run if (self.run and self.run.committed) else None
        prefix = ""
        if active or self.client_playing_turn is not None:
            prefix = await self._barge_in(active, t_onset, t_detect)
        elif self.run:  # stale speculative run (should not happen), drop it
            await self._cancel_run()
        self.utt = Utterance(t_onset=t_onset, camera_frames_at_onset=self.vision.stats.frames_in,
                             prefix=prefix)
        self._set_state("user_speaking")
        asyncio.create_task(self.llm.warmup())  # hide TLS/connection setup behind the user's speech
        asyncio.create_task(self.tts.prewarm())

    async def _on_vad_pause(self, t: float) -> None:
        u = self.utt
        if not u:
            return
        u.paused, u.t_pause = True, t
        await self._finalize_asr()
        self._maybe_speculate()

    async def _on_vad_resume(self, t: float) -> None:
        u = self.utt
        if not u:
            return
        u.paused = u.eager = False
        if self.run and not self.run.committed:
            await self._cancel_run()  # user kept talking: throw the speculation away
        self._set_state("user_speaking")

    async def _on_vad_eager(self, t_speech_end: float) -> None:
        u = self.utt
        if not u:
            return
        u.eager, u.t_eager_end = True, t_speech_end
        await self._try_eager_commit()

    async def _try_eager_commit(self) -> bool:
        u = self.utt
        if not (u and u.eager and not u.ended and not u.pending_finalize and looks_complete(u.text())):
            return False
        u.ended, u.eager_commit, u.t_speech_end = True, True, u.t_eager_end
        self._end_vad_segment()  # more speech now = a new segment (barge-in rules apply)
        await self._commit()
        return True

    async def _on_vad_end(self, t_speech_end: float) -> None:
        u = self.utt
        if not u:
            return
        u.ended, u.t_speech_end = True, t_speech_end
        if not u.pending_finalize:
            if u.t_finalize_sent is None:
                await self._finalize_asr()
            else:
                await self._commit()

    # ------------------------------------------------------------------ ASR events
    async def _on_transcript(self, ev: TranscriptEvent) -> None:
        u = self.utt
        if not u:
            return  # late result for a turn that was already committed
        if ev.is_final:
            if ev.text:
                u.finals.append(ev.text)
            u.interim = ""
        else:
            u.interim = ev.text
        if ev.from_finalize and u.pending_finalize:
            u.pending_finalize = False
            u.t_asr_final = ev.ts
        self.out.json({"type": "transcript", "text": u.text(), "final": not u.interim})
        if u.ended and not u.pending_finalize:
            await self._commit()
        elif u.paused:
            if self.run and not self.run.committed and not u.pending_finalize \
                    and _norm(self.run.user_text) != _norm(u.text()):
                await self._cancel_run()  # final transcript differs from what we speculated on
            if await self._try_eager_commit():
                return
            self._maybe_speculate()

    async def _on_finalize_timeout(self, seq: int) -> None:
        u = self.utt
        if not u or seq != u.finalize_seq or not u.pending_finalize:
            return
        u.pending_finalize, u.finalize_timed_out = False, True
        if u.ended:
            await self._commit()
        elif not await self._try_eager_commit():
            self._maybe_speculate()

    async def _finalize_asr(self) -> None:
        u = self.utt
        u.finalize_seq += 1
        u.pending_finalize = True
        u.t_finalize_sent = time.perf_counter()
        await self.asr.finalize()
        seq = u.finalize_seq
        loop = asyncio.get_running_loop()
        loop.call_later(self.s.asr_finalize_timeout_ms / 1000,
                        lambda: self.post("finalize_timeout", seq=seq))

    # ------------------------------------------------------------------ responses
    # ------------------------------------------------------------------ token budget
    def _wants_vision(self, text: str) -> bool:
        gate = self.s.vision_gate
        if gate == "never":
            return False
        return gate == "always" or needs_vision(text, self.last_used_vision)

    def _estimate_tokens(self, text: str, with_vision: bool | None = None) -> int:
        b = self.llm.budget
        if with_vision is None:
            with_vision = self._wants_vision(text)
        n_img = 0
        if with_vision and not b.daily_blocked_s():
            n_img = self.s.vision_max_images if self.s.vision_mode == "multi" else 1
        hist = sum(len(m["content"]) for m in self.history if isinstance(m.get("content"), str))
        return b.estimate_turn(n_img, hist + len(text))

    def _maybe_speculate(self) -> None:
        u = self.utt
        if u and u.paused and not u.ended and self.run is None and u.text() \
                and u.spec_attempts < self.s.spec_max_attempts:  # cap wasted calls (rate limits)
            if self._wants_vision(u.text()):
                return  # reserve image tokens and inspect the final, freshest view at commit
            b = self.llm.budget
            est = self._estimate_tokens(u.text())
            # speculate only if a miss would still leave enough for the real answer; never while
            # the daily quota is exhausted (every wasted request pushes the recovery further out)
            if b.daily_blocked_s() > 0 or (b.enabled and not b.can_afford(est, reserve=est)):
                if not u.spec_skipped_budget:
                    u.spec_skipped_budget = True
                    log.info("speculation skipped: token budget low (%s)", b.snapshot())
                return
            u.spec_attempts += 1
            self.run = self._new_run(u.text(), speculative=True, since=u.t_onset)

    def _agent_words_near_interruption(self, r: dict) -> str:
        run, played = r.get("run"), r.get("played_ms")
        if not run or not run.text:
            return ""
        if played is None:
            return run.text
        upto = run.spoken_text(played + 1500).split()
        before = run.spoken_text(max(0.0, played - 5000)).split()
        return " ".join(upto[len(before):])

    async def _commit(self) -> None:
        u, self.utt = self.utt, None
        text = u.text()
        if text and self.resumable and is_echo(text, self._agent_words_near_interruption(self.resumable)):
            log.info("echo of the agent's own speech ignored: %r", text)
            self.metrics.add_event("echo_ignored", {"turn_id": self.resumable["turn_id"], "text": text})
            text = ""
        if not text:
            log.info("utterance with empty transcript ignored (noise)")
            if self.run and not self.run.committed:
                await self._cancel_run()
            self._set_state("listening")
            await self._maybe_resume()
            return
        self.resumable = None
        spec_hit = bool(self.run and not self.run.committed and not self.run.error
                        and _norm(self.run.user_text) == _norm(text))
        if spec_hit:
            self.run.commit()
            if self.run.finished:  # it completed while held back: finish the turn after commit
                self.post("run_finished", run=self.run)
        else:
            if self.run:
                await self._cancel_run()
            self.run = self._new_run(text, speculative=False, since=u.t_onset)
        tm = TurnMetrics(
            turn_id=self.run.id, t_speech_onset=u.t_onset, t_speech_end=u.t_speech_end,
            t_pause=u.t_pause, t_finalize_sent=u.t_finalize_sent, t_asr_final=u.t_asr_final,
            t_commit=time.perf_counter(), speculative_hit=spec_hit, spec_attempts=u.spec_attempts,
            asr_finalize_timed_out=u.finalize_timed_out, transcript=text,
            eager_endpoint=u.eager_commit,
            camera_frames_in_utterance=self.vision.stats.frames_in - u.camera_frames_at_onset)
        self.turn = tm
        self.last_commit = {"run_id": self.run.id, "t": time.perf_counter(), "eager": u.eager_commit}
        self.out.json({"type": "user_turn", "turn_id": self.run.id, "text": text})
        if self.run.text:
            self.out.json({"type": "assistant_delta", "turn_id": self.run.id, "delta": self.run.text})
        if "first_audio_out" in self.run.t:  # speculative audio was already queued
            await self._on_run_first_audio(self.run)
        else:
            self._set_state("thinking")

    def _new_run(self, text: str, speculative: bool, since: float) -> ResponseRun:
        self._run_ids += 1
        run_id = self._run_ids
        holder: dict = {}

        async def build_messages(text_only: bool = False) -> list[dict]:
            run = holder["run"]
            wanted = self._wants_vision(text)
            run.requires_vision = wanted
            ctx = await self.vision.select(since_ts=since,
                                           current_only=not bool(_HISTORICAL.search(text))) \
                if wanted and not text_only else None
            local_answer = None
            if ctx and not text_only and hasattr(self.vision, "answer_local"):
                try:
                    local_text = text
                    if self.last_local_question and re.fullmatch(
                            r"(?:and |what about |how about |how many )?(?:now|again)[?.! ]*", text.strip(), re.I):
                        local_text = ("How many fingers am I holding up? " if self.last_local_question == "fingers"
                                      else "What colour is my shirt? ") + text
                    local_answer = await self.vision.answer_local(local_text, ctx.images[-1])
                except Exception:
                    log.exception("local camera check failed; using the VLM")
            if local_answer:
                run.local_answer = local_answer
                run.vision, run.vision_used, run.degraded = ctx, True, None
                run.t["vision_ready"] = time.perf_counter()
                self.out.json({"type": "vision_context", "turn_id": run_id, "status": "ready",
                               "message": "Checked the current camera frame.",
                               "thumb": getattr(ctx, "preview_b64", "")})
                return []  # the same response/TTS/player speaks the locally verified answer
            use_vision = wanted and not text_only
            b = self.llm.budget
            daily_wait = b.daily_blocked_s()
            if use_vision and daily_wait:
                use_vision = False  # images are refused for the rest of the daily window
            elif use_vision and b.enabled and not speculative:
                est = self._estimate_tokens(text, True)
                wait = b.seconds_until(est)
                if 0 < wait <= 0.8:
                    await asyncio.sleep(wait)  # nearly enough budget: a short wait beats no image
                elif wait > 0.8:
                    use_vision = False
                    log.info("image skipped for run %s: token budget low (%s)", run_id, b.snapshot())
            run.vision = ctx if use_vision else None
            run.vision_used = run.vision is not None
            run.t["vision_ready"] = time.perf_counter()
            content: list[dict] = []
            if wanted and (not use_vision or ctx is None):
                if ctx is None:
                    notice = "I don't have a fresh camera frame yet. Please check your camera and try again."
                    status = "missing"
                elif daily_wait:
                    minutes = max(1, round(daily_wait / 60))
                    notice = f"Camera understanding has reached its free daily limit. Please try again in about {minutes} minute{'s' if minutes != 1 else ''}."
                    status = "limited"
                else:
                    seconds = max(1, round(b.seconds_until(self._estimate_tokens(text, True))))
                    notice = f"Camera understanding is catching up. Please try again in about {seconds} second{'s' if seconds != 1 else ''}."
                    status = "limited"
                run.local_answer, run.degraded, run.vision_used = notice, "notice", False
                self.out.json({"type": "vision_context", "turn_id": run_id, "status": status,
                               "message": notice, "thumb": getattr(ctx, "preview_b64", "") if ctx else ""})
                return []  # don't spend another request asking a text-only model to see
            if ctx and use_vision:
                caption = ctx.caption
                self.out.json({"type": "vision_context", "turn_id": run_id, "status": "ready",
                               "message": "Looking at the current camera frame.",
                               "thumb": getattr(ctx, "preview_b64", "")})
            else:
                # The vision gate judged this not to be a camera question. Saying "no image is
                # attached" made the model announce "I can't see you" to greetings and to
                # half-heard fragments, so tell it what to do instead.
                caption = ("No camera image is attached because this did not sound like a question "
                           "about the camera. Do not mention the camera or what you can or cannot see. "
                           "If the words are only a fragment or unclear, briefly ask the user to "
                           "say that again.")
            content.append({"type": "text", "text": f"{caption}\nUser said: \"{text}\""})
            if ctx and use_vision:
                content += [{"type": "image_url", "image_url": {"url": u}} for u in ctx.data_urls()]
            return [{"role": "system", "content": SYSTEM_PROMPT}, *self.history,
                    {"role": "user", "content": content}]

        run = ResponseRun(
            run_id, text, build_messages, self.llm, self.tts,
            send_audio=self.out.audio,
            on_first_audio=lambda r: self.post("run_first_audio", run=r),
            on_finished=lambda r: self.post("run_finished", run=r),
            on_text=lambda r, d: self.out.json({"type": "assistant_delta", "turn_id": r.id, "delta": d}),
            speculative=speculative)
        holder["run"] = run
        run.start()
        return run

    async def _cancel_run(self) -> None:
        run, self.run = self.run, None
        if run:
            await run.cancel()
            self.out.cancel_turn(run.id)

    async def _on_run_first_audio(self, run: ResponseRun) -> None:
        if run is not self.run or not run.committed:
            return
        if self.turn and self.turn.turn_id == run.id:
            self.turn.t_first_audio_out = run.t["first_audio_out"]
        self._set_state("speaking")
        self._update_audible()

    async def _on_run_finished(self, run: ResponseRun) -> None:
        if run is not self.run:
            return
        self.run = None
        if not run.committed:  # speculative run finished before commit: keep it for commit
            self.run = run
            return
        self._record_turn(run)
        if self.client_playing_turn is None:
            self._set_state("listening")
        self._update_audible()

    def _record_turn(self, run: ResponseRun, interrupted: bool = False) -> None:
        tm = self.turn if (self.turn and self.turn.turn_id == run.id) else TurnMetrics(turn_id=run.id)
        self.turn = None
        t = run.t
        tm.t_vision_ready = t.get("vision_ready")
        tm.t_llm_request = t.get("llm_request")
        tm.t_llm_first_token = t.get("llm_first_token")
        tm.t_first_tts_text = t.get("first_tts_text")
        tm.t_tts_first_audio = t.get("tts_first_audio")
        tm.t_first_audio_out = t.get("first_audio_out")
        tm.t_llm_done = t.get("llm_done")
        tm.response, tm.error, tm.interrupted = run.text, run.error, interrupted
        tm.vision_used, tm.degraded = run.vision_used, run.degraded
        tm.llm_model = getattr(run, "model_used", None)
        self.last_used_vision = run.vision_used
        if run.vision_used:
            self.last_local_question = local_question(run.user_text) or (
                self.last_local_question if run.model_used == "local-vision" else None)
        else:
            self.last_local_question = None
        if run.requires_vision and run.degraded == "notice" and run.local_answer is None:
            self.out.json({"type": "vision_context", "turn_id": run.id, "status": "limited",
                           "message": run.text, "thumb": ""})
        if run.vision and run.vision_used:
            tm.images = len(run.vision.images)
            tm.image_tiles = len(run.vision.frame_ids)
            tm.image_bytes = run.vision.total_bytes
            tm.vision_build_ms = run.vision.build_ms
        if run.usage:
            tm.prompt_tokens = run.usage.get("prompt_tokens")
            tm.completion_tokens = run.usage.get("completion_tokens")
        if run.error:
            self.out.json({"type": "error", "message": run.error})
        # conversation memory: text only (images are re-selected every turn)
        if run.degraded != "notice":  # a rate-limit apology is not part of the conversation
            self.history += [{"role": "user", "content": run.user_text},
                             {"role": "assistant", "content": run.text or "..."}]
            self.history = self.history[-2 * self.s.history_turns:]
        self.last_turn_run = run
        self._pending_turn_metrics[run.id] = tm
        # the client's playback ack usually arrives before the run finishes; publish now
        self._publish_turn(run.id)

    def _publish_turn(self, run_id: int) -> None:
        tm = self._pending_turn_metrics.pop(run_id, None)
        if tm:
            rec = tm.summary()
            self.metrics.add_turn(rec)
            self.out.json({"type": "turn_metrics", **rec})

    # ------------------------------------------------------------------ barge-in
    async def _barge_in(self, run: ResponseRun | None, t_onset: float, t_detect: float) -> str:
        """User speech while the agent holds the floor. Returns a text prefix when this is
        really the *same* user turn continuing after an early (eager) endpoint."""
        turn_id = run.id if run else self.client_playing_turn
        lc = self.last_commit
        continuation = (
            run is not None and lc is not None and lc["run_id"] == run.id and lc["eager"]
            and t_detect - lc["t"] < self.s.continuation_window_s
            and ("first_audio_out" not in run.t or t_detect - run.t["first_audio_out"] < 0.4))
        # 1) tell the client first: stopping playback is what the user perceives
        self.out.interrupt(turn_id)
        if continuation:
            # false endpoint: the user had not finished. Drop the answer, reopen their turn.
            self.run, self.turn = None, None
            await run.cancel()
            self.metrics.add_event("false_endpoint", {"turn_id": run.id, "text": run.user_text})
            self.out.json({"type": "turn_continued", "turn_id": run.id})
            self._set_agent_audible(False)
            log.info("false endpoint: turn %s reopened", run.id)
            return run.user_text
        # 2) real interruption: tear down generation + synthesis
        bi = BargeInMetrics(interrupted_turn=turn_id, t_onset=t_onset, t_detect=t_detect,
                            was_generating=run is not None)
        if run:
            self.run = None
            await run.cancel()
            if not run.finished:
                self._record_turn(run, interrupted=True)
        bi.t_cancelled = time.perf_counter()
        self.bargein = bi
        self.resumable = {"turn_id": turn_id, "t": t_detect, "run": run or self.last_turn_run}
        self._set_agent_audible(False)
        log.info("barge-in: turn %s cancelled in %.1f ms after detection", turn_id,
                 (bi.t_cancelled - t_detect) * 1000)
        return ""

    async def _maybe_resume(self) -> None:
        """The 'interruption' produced no words (cough, door, echo): resume the agent's speech
        from where the client stopped it, instead of leaving the user without an answer."""
        r, self.resumable = self.resumable, None
        if not r or time.perf_counter() - r["t"] > self.s.false_interrupt_window_s:
            return
        self.out.json({"type": "resume", "turn_id": r["turn_id"]}, urgent=True)
        run = r["run"]
        if run and self.history and self.history[-1]["role"] == "assistant":
            self.history[-1] = {"role": "assistant", "content": run.text or "..."}
        self.metrics.add_event("false_interruption_resumed", {"turn_id": r["turn_id"]})
        log.info("false interruption: resuming turn %s", r["turn_id"])

    async def _finish_bargein(self, played_ms: float | None) -> None:
        bi, self.bargein = self.bargein, None
        if not bi:
            return
        bi.t_client_stopped = time.perf_counter()
        bi.played_ms = played_ms
        if self.resumable and self.resumable["turn_id"] == bi.interrupted_turn:
            self.resumable["played_ms"] = played_ms  # where the agent was when the user spoke
        run = self.last_turn_run
        if run and run.id == bi.interrupted_turn and played_ms is not None and self.history:
            heard = run.spoken_text(played_ms)
            self.history[-1] = {"role": "assistant",
                                "content": (heard + " ... [interrupted by the user]").strip()}
        rec = bi.summary()
        self.metrics.add_bargein(rec)
        self.out.json({"type": "bargein_metrics", **rec})

    # ------------------------------------------------------------------ client acks
    async def _on_client_playback_started(self, turn_id: int, t: float) -> None:
        self.client_playing_turn = turn_id
        tm = self._pending_turn_metrics.get(turn_id) or (
            self.turn if self.turn and self.turn.turn_id == turn_id else None)
        if tm and tm.t_client_playback is None:
            tm.t_client_playback = t
        self._update_audible()

    async def _on_client_playback_ended(self, turn_id: int) -> None:
        if self.client_playing_turn == turn_id:
            self.client_playing_turn = None
        if self.run is None and self.utt is None:
            self._set_state("listening")
        self._update_audible()

    async def _on_client_playback_stopped(self, turn_id: int, played_ms: float | None) -> None:
        self.client_playing_turn = None
        await self._finish_bargein(played_ms)
        self._update_audible()

    async def _on_reset(self) -> None:
        if self.run:
            self.out.interrupt(self.run.id)
            await self._cancel_run()
        elif self.client_playing_turn is not None:
            self.out.interrupt(self.client_playing_turn)
        self.resumable = None
        self.client_playing_turn = None
        self.last_turn_run = None
        self.last_commit = None
        self.utt = None
        self._end_vad_segment()
        self.last_used_vision = False
        self.last_local_question = None
        self.history.clear()
        self._update_audible()
        self._set_state("listening")

    async def shutdown(self) -> None:
        if self.run:
            await self.run.cancel()
