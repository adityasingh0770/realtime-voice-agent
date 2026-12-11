"""Voice activity detection.

Two layers:
  * a frame classifier (Silero VAD v5 via onnxruntime, or an energy fallback)
    that maps one 32 ms frame to a speech probability;
  * `VADSegmenter`, a small deterministic state machine that turns the
    probability stream into turn-taking events.

The segmenter counts *audio frames*, not wall-clock time, so it behaves the same
whether audio arrives in real time or faster (tests, benchmarks).
"""
from __future__ import annotations

import importlib.util
import logging
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from ..protocol import FRAME_MS, FRAME_SAMPLES, IN_SAMPLE_RATE

log = logging.getLogger("vad")

_ROOT = Path(__file__).resolve().parents[2]


def find_silero_model() -> Path | None:
    """Look for silero_vad.onnx in ./models, then inside the pip package
    (installed with --no-deps, so we never import it: it would pull in torch)."""
    candidates = [Path(os.getenv("SILERO_MODEL_PATH", "")), _ROOT / "models" / "silero_vad.onnx"]
    spec = importlib.util.find_spec("silero_vad")
    if spec and spec.submodule_search_locations:
        candidates.append(Path(list(spec.submodule_search_locations)[0]) / "data" / "silero_vad.onnx")
    for c in candidates:
        if c and c.is_file():
            return c
    return None


class SileroVAD:
    """Stateful Silero VAD v5 (ONNX). ~0.1-0.3 ms per 32 ms frame on one CPU core."""

    CONTEXT = 64  # v5 expects the last 64 samples of the previous frame prepended

    def __init__(self, model_path: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_path), sess_options=opts,
                                          providers=["CPUExecutionProvider"])
        self._sr = np.array(IN_SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._context, frame.reshape(1, -1)], axis=1)
        out, self._state = self._sess.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -self.CONTEXT:]
        return float(out[0, 0])


class EnergyVAD:
    """Fallback: RMS energy against an adaptive noise floor, squashed to [0, 1]."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._noise_db = -60.0

    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(frame * frame)) + 1e-9)
        db = 20 * np.log10(rms)
        if db < self._noise_db + 6:  # track the floor only on quiet frames
            self._noise_db = 0.95 * self._noise_db + 0.05 * db
        snr = db - self._noise_db
        return float(1 / (1 + np.exp(-(snr - 12) / 2.5)))


def make_vad(backend: str):
    if backend == "silero":
        path = find_silero_model()
        if path:
            log.info("Silero VAD loaded from %s", path)
            return SileroVAD(path)
        log.warning("silero_vad.onnx not found, falling back to energy VAD (run scripts/setup)")
    return EnergyVAD()


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


class VADEvent(str, Enum):
    START = "start"    # speech confirmed (onset = first voiced frame)
    PAUSE = "pause"    # short silence: a good moment to speculate
    EAGER = "eager"    # medium silence: end the turn now *if* the transcript looks complete
    RESUME = "resume"  # speech again after a PAUSE: the speculation was wrong
    END = "end"        # long silence: the user's turn is over


@dataclass
class SegmenterOutput:
    event: VADEvent
    frame_index: int  # frame at which the event refers to (onset / last voiced frame + 1)


class VADSegmenter:
    """Hysteresis state machine over per-frame speech probabilities.

    Two sensitivity profiles: normal, and `barge-in` (used while the agent is
    audible) which needs a higher probability for longer, to avoid the agent's
    own voice leaking through the speakers from interrupting it.
    """

    def __init__(self, threshold=0.5, neg_threshold=0.35, start_ms=64, speculate_ms=160,
                 end_ms=480, bargein_threshold=0.7, bargein_ms=96, eager_ms=256):
        self.threshold, self.neg_threshold = threshold, neg_threshold
        self.start_frames = max(1, start_ms // FRAME_MS)
        self.speculate_frames = max(1, speculate_ms // FRAME_MS)
        self.end_frames = max(self.speculate_frames + 1, end_ms // FRAME_MS)
        eager = eager_ms // FRAME_MS
        self.eager_frames = eager if self.speculate_frames < eager < self.end_frames else 0
        self.bargein_threshold = bargein_threshold
        self.bargein_frames = max(1, bargein_ms // FRAME_MS)
        self.agent_audible = False
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self.paused = False
        self._voiced_run = 0
        self._silence_run = 0
        self.frame_index = 0
        self.speech_onset_frame = 0

    def end_segment(self) -> None:
        """The turn was closed early (eager endpoint): further speech is a *new* segment,
        so it has to pass the (stricter, if the agent is audible) start criteria again."""
        self.in_speech = self.paused = False
        self._voiced_run = self._silence_run = 0

    def push(self, prob: float) -> SegmenterOutput | None:
        i = self.frame_index
        self.frame_index += 1
        if not self.in_speech:
            thr, need = ((self.bargein_threshold, self.bargein_frames) if self.agent_audible
                         else (self.threshold, self.start_frames))
            self._voiced_run = self._voiced_run + 1 if prob >= thr else 0
            if self._voiced_run >= need:
                self.in_speech, self.paused, self._silence_run = True, False, 0
                self.speech_onset_frame = i - need + 1
                self._voiced_run = 0
                return SegmenterOutput(VADEvent.START, self.speech_onset_frame)
            return None

        # in speech
        if prob >= self.threshold:
            self._silence_run = 0
            if self.paused:
                self.paused = False
                return SegmenterOutput(VADEvent.RESUME, i)
            return None
        if prob < self.neg_threshold or self._silence_run > 0:
            self._silence_run += 1
        if self._silence_run == self.speculate_frames and not self.paused:
            self.paused = True
            return SegmenterOutput(VADEvent.PAUSE, i - self._silence_run + 1)
        if self._silence_run == self.eager_frames and self.paused:
            return SegmenterOutput(VADEvent.EAGER, i - self._silence_run + 1)
        if self._silence_run >= self.end_frames:
            end_frame = i - self._silence_run + 1  # first silent frame
            self.in_speech, self.paused, self._silence_run = False, False, 0
            return SegmenterOutput(VADEvent.END, end_frame)
        return None
