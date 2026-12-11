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
from .metrics import summarize
from .session import Session

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)-14s %(message)s")
log = logging.getLogger("main")

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def build_providers(s: Settings):
    """Returns (llm, tts, asr_factory). LLM/TTS are shared (warm connections); ASR is per session."""
    if s.providers == "live":
        from .asr.deepgram import DeepgramASR
        from .llm.groq import GroqLLM
        from .tts.deepgram import DeepgramTTS

        llm = GroqLLM(s.groq_api_key, s.groq_model, s.llm_max_tokens, s.llm_temperature,
                      s.groq_reasoning_effort, budget=TokenBudget(s.llm_input_tpm, s.image_tokens))
        tts = DeepgramTTS(s.deepgram_api_key, s.deepgram_tts_model, s.tts_sample_rate,
                          host=s.deepgram_host)
        return llm, tts, lambda: DeepgramASR(s.deepgram_api_key, s.deepgram_stt_model,
                                             host=s.deepgram_host)

    from .asr.mock import MockASR
    from .llm.mock import MockLLM
    from .tts.mock import MockTTS

    return (MockLLM(budget=TokenBudget(s.llm_input_tpm, s.image_tokens)),
            MockTTS(s.tts_sample_rate), MockASR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = load_settings()
    app.state.settings = s
    app.state.providers = build_providers(s)
    log.info("providers=%s llm=%s vision_mode=%s", s.providers, s.groq_model, s.vision_mode)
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
    return {"ok": True, "providers": s.providers, "model": s.groq_model}


@app.get("/api/metrics/summary")
async def metrics_summary(session: str | None = None):
    """Aggregate every turn logged in metrics/*.jsonl (or one session)."""
    s: Settings = app.state.settings
    turns, bargeins = [], []
    pattern = f"session-{session}.jsonl" if session else "session-*.jsonl"
    for p in sorted(Path(s.metrics_dir).glob(pattern)):
        for line in p.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            (turns if rec["kind"] == "turn" else bargeins).append(rec)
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
