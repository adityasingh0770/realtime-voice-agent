from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, Protocol


@dataclass
class ChunkDone:
    """Marks the end of the audio for the `index`-th text chunk given to `say`."""
    index: int


class TTSStream(Protocol):
    """One response's worth of streaming speech synthesis. Cancel = drop it."""

    async def say(self, text: str) -> None: ...

    async def end(self) -> None: ...

    def __aiter__(self) -> AsyncIterator[bytes | ChunkDone]: ...

    async def cancel(self) -> None: ...


class TTSEngine(Protocol):
    sample_rate: int

    async def prewarm(self) -> None: ...

    async def open_stream(self) -> TTSStream: ...

    async def aclose(self) -> None: ...
