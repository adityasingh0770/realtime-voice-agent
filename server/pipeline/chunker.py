"""Turn a stream of LLM tokens into speakable chunks for the TTS engine.

The first chunk is cut as early as it can still sound natural (first clause,
>= `first_min_chars`), because time-to-first-audio depends on it. Later chunks
are whole sentences, which gives better prosody. Markdown and any reasoning
(<think>...</think>) are removed: they must never be spoken.
"""
from __future__ import annotations

import re

_SENT_END = re.compile(r"[.!?…][\"')\]]?(?=\s)")  # needs the next char: "3." may become "3.5"
_CLAUSE_END = re.compile(r"[,;:—–](?=\s)")
_ABBREV = re.compile(r"\b(?:e\.g|i\.e|etc|vs|mr|mrs|ms|dr|st|no)\.$", re.I)
_MD = re.compile(r"[*_#`>|]+|\[(?:[^\]]*)\]\([^)]*\)")


class ThinkFilter:
    """Drops text between <think> and </think>, even when tags are split across tokens."""

    def __init__(self):
        self._buf = ""
        self._inside = False

    def feed(self, text: str) -> str:
        self._buf += text
        out = []
        while True:
            if self._inside:
                end = self._buf.find("</think>")
                if end < 0:
                    self._buf = self._buf[-8:]
                    return "".join(out)
                self._buf = self._buf[end + 8:]
                self._inside = False
            else:
                start = self._buf.find("<think>")
                if start < 0:
                    # keep a possible partial tag at the end
                    cut = self._buf.rfind("<")
                    if cut >= 0 and "<think>".startswith(self._buf[cut:]):
                        out.append(self._buf[:cut])
                        self._buf = self._buf[cut:]
                    else:
                        out.append(self._buf)
                        self._buf = ""
                    return "".join(out)
                out.append(self._buf[:start])
                self._buf = self._buf[start + 7:]
                self._inside = True

    def flush(self) -> str:
        rest = "" if self._inside else self._buf
        self._buf = ""
        return rest


def clean_for_speech(text: str) -> str:
    text = _MD.sub("", text)
    return re.sub(r"\s+", " ", text)


class SentenceChunker:
    def __init__(self, first_min_chars: int = 18, first_max_chars: int = 70,
                 min_chars: int = 40, max_chars: int = 220):
        self.first_min, self.first_max = first_min_chars, first_max_chars
        self.min_chars, self.max_chars = min_chars, max_chars
        self._buf = ""
        self._emitted = 0
        self._think = ThinkFilter()

    def feed(self, token: str) -> list[str]:
        self._buf += clean_for_speech(self._think.feed(token)) if token else ""
        out = []
        while (c := self._next_cut()) is not None:
            chunk, self._buf = self._buf[:c].strip(), self._buf[c:].lstrip()
            if chunk:
                out.append(chunk)
                self._emitted += 1
        return out

    def flush(self) -> list[str]:
        self._buf += clean_for_speech(self._think.flush())
        chunk, self._buf = self._buf.strip(), ""
        return [chunk] if chunk else []

    def _next_cut(self) -> int | None:
        b = self._buf
        first = self._emitted == 0
        lo = self.first_min if first else self.min_chars
        hi = self.first_max if first else self.max_chars
        for m in _SENT_END.finditer(b):
            if m.end() >= lo and not _ABBREV.search(b[:m.end()]) and not self._is_decimal(b, m.start()):
                return m.end()
        if first:
            for m in _CLAUSE_END.finditer(b):
                if m.end() >= lo:
                    return m.end()
        if len(b) >= hi:
            sp = b.rfind(" ", 0, hi)
            return sp if sp > lo else hi
        return None

    @staticmethod
    def _is_decimal(b: str, i: int) -> bool:
        return b[i] == "." and i > 0 and b[i - 1].isdigit() and i + 1 < len(b) and b[i + 1].isdigit()
