"""FastAPI entry point: serves the web client and the /ws streaming endpoint.

Run:  python -m server.main     (or: uvicorn server.main:app --port 8000)
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, load_settings
from .llm.budget import TokenBudget
from .llm.diagnostics import configuration_warnings, provider_status
from .metrics import summarize
from .session import Session

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)-14s %(message)s")
log = logging.getLogger("main")

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def build_providers(s: Settings):
    """Returns (llm, tts, asr_factory). LLM/TTS are shared (warm connections); ASR is per session."""
    if s.providers == "live":
        from .asr.deepgram import DeepgramASR
        from .tts.deepgram import DeepgramTTS

        llm = build_llm(s)
        tts = DeepgramTTS(s.deepgram_api_key, s.deepgram_tts_model, s.tts_sample_rate,
                          host=s.deepgram_host)
        return llm, tts, lambda: DeepgramASR(s.deepgram_api_key, s.deepgram_stt_model,
                                             host=s.deepgram_host)

    from .asr.mock import MockASR
    from .llm.mock import MockLLM
    from .tts.mock import MockTTS

    return (MockLLM(budget=TokenBudget(s.llm_input_tpm, s.image_tokens)),
            MockTTS(s.tts_sample_rate), MockASR)


def build_llm(s: Settings):
    """One provider, or an explicitly selected primary and backup."""
    from .llm.fallback import FallbackLLM
    from .llm.gemini import GeminiLLM
    from .llm.groq import GroqLLM
    from .llm.openai import OpenAILLM

    def groq():
        return GroqLLM(s.groq_api_key, s.groq_model, s.llm_max_tokens, s.llm_temperature,
                       s.groq_reasoning_effort, budget=TokenBudget(s.llm_input_tpm, s.image_tokens))

    def openai():
        return OpenAILLM(s.openai_api_key, s.openai_model, s.llm_max_tokens, s.llm_temperature,
                         s.openai_reasoning_effort, budget=TokenBudget(s.openai_input_tpm, 300))

    def gemini():
        return GeminiLLM(s.gemini_api_key, s.gemini_model, s.gemini_max_tokens,
                         s.llm_temperature, s.gemini_reasoning_effort,
                         budget=TokenBudget(s.gemini_input_tpm, 1024))

    names = [n for n in s.llm_provider.split("+") if n]
    made = {"gemini": gemini, "groq": groq, "openai": openai}
    unknown = [n for n in names if n not in made]
    if unknown or not names or len(names) > 2 or len(set(names)) != len(names):
        raise ValueError("LLM_PROVIDER must be gemini, groq, openai, or a primary+backup pair "
                         f"of two different providers (got {s.llm_provider!r})")
    keys = {"gemini": s.gemini_api_key, "groq": s.groq_api_key, "openai": s.openai_api_key}
    missing = [f"{n.upper()}_API_KEY" for n in names if not keys[n]]
    if missing:
        raise ValueError(f"LLM_PROVIDER={s.llm_provider} requires {' and '.join(missing)}. "
                         "Add the missing key in .env, or select a configured provider.")
    llms = [made[n]() for n in names]
    return llms[0] if len(llms) == 1 else FallbackLLM(llms[0], llms[1])


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = load_settings()
    app.state.settings = s
    app.state.providers = build_providers(s)
    log.info("providers=%s llm=%s vision_mode=%s", s.providers,
             getattr(app.state.providers[0], "model", "?"), s.vision_mode)
    for warning in configuration_warnings(s):
        log.warning("%s", warning)
    yield
    llm, tts, _ = app.state.providers
    await llm.aclose()
    await tts.aclose()


app = FastAPI(title="Realtime Multimodal Voice Agent", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
async def health():
    s: Settings = app.state.settings
    llm = app.state.providers[0]
    return {"ok": True, "providers": s.providers, "model": getattr(llm, "model", "?"),
            "llm": provider_status(s, llm)}


@app.get("/api/metrics/summary")
async def metrics_summary(session: str | None = None):
    """Aggregate every turn logged in metrics/*.jsonl (or one session)."""
    s: Settings = app.state.settings
    turns, bargeins = [], []
    pattern = f"session-{session}.jsonl" if session else "session-*.jsonl"
    for p in sorted(Path(s.metrics_dir).glob(pattern)):
        for line in p.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["kind"] == "turn":
                turns.append(rec)
            elif rec["kind"] == "bargein":
                bargeins.append(rec)
    return JSONResponse(summarize(turns, bargeins))


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    # One agent voice at a time: a new tab/connection takes over and the previous session is
    # muted and closed. Two live sessions would both hear the mic and both answer out loud.
    session = Session(ws, app.state.settings, app.state.providers)
    previous = getattr(app.state, "active_session", None)
    app.state.active_session = session
    if previous is not None:
        await previous.replace()
    try:
        await session.run()
    finally:
        if getattr(app.state, "active_session", None) is session:
            app.state.active_session = None


def main() -> None:
    import os

    import uvicorn

    uvicorn.run("server.main:app", host=os.getenv("HOST", "127.0.0.1"),
                port=int(os.getenv("PORT", "8000")), log_level="info", ws_max_size=8 * 1024 * 1024)


if __name__ == "__main__":
    main()
