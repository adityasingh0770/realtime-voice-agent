from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass
class TranscriptEvent:
    text: str
    is_final: bool          # this segment will not change any more
    from_finalize: bool     # produced in response to our Finalize request
    ts: float               # monotonic receive time


TranscriptCallback = Callable[[TranscriptEvent], None]


class ASRStream(Protocol):
    """A long-lived streaming recogniser for one session."""

    async def start(self, on_transcript: TranscriptCallback) -> None: ...

    def begin_utterance(self) -> None:
        """Called when the VAD detects the start of a new user utterance."""

    def send_audio(self, pcm16: bytes) -> None:
        """Non-blocking: queue 16 kHz PCM for the recogniser."""

    async def finalize(self) -> None:
        """Ask the recogniser to flush everything buffered as final results."""

    async def close(self) -> None: ...
