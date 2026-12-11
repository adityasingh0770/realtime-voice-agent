"""Runtime configuration, loaded once from environment variables / .env.

Every tunable that affects latency or quality lives here so experiments can be
run by changing env vars, without touching code.
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass

from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger("config")


def _env(name: str, default, cast=str):
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    if cast is bool:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return cast(raw.strip())


@dataclass(frozen=True)
class Settings:
    # --- providers -------------------------------------------------------
    providers: str  # "live" | "mock"
    llm_provider: str  # "gemini" | "groq" | "openai" or an explicit primary+backup pair
    groq_api_key: str
    openai_api_key: str
    gemini_api_key: str
    deepgram_api_key: str
    groq_model: str
    groq_reasoning_effort: str  # "none" disables Qwen3 thinking; "" to omit the field
    openai_model: str
    openai_reasoning_effort: str  # only for reasoning models ("minimal"/"none"); "" omits it
    openai_input_tpm: int  # 0 = no client-side budget (paid tiers have large limits)
    gemini_model: str
    gemini_reasoning_effort: str
    gemini_input_tpm: int  # optional local cap; Google still enforces project quotas
    gemini_max_tokens: int  # includes the model's thinking tokens
    llm_max_tokens: int
    llm_temperature: float
    deepgram_stt_model: str
    deepgram_tts_model: str
    tts_sample_rate: int
    deepgram_host: str  # api.deepgram.com (US) or api.eu.deepgram.com (EU, ~80 ms faster from India)
    llm_input_tpm: int  # provider's input-token limit per minute (0 = unlimited)
    image_tokens: int  # prompt tokens one image costs (learned at runtime from usage)
    vision_gate: str  # "auto": attach the camera image only to visual questions | "always" | "never"

    # --- VAD / turn taking (all durations are *audio* time) ---------------
    vad_backend: str  # "silero" | "energy"
    vad_threshold: float
    vad_neg_threshold: float
    vad_start_ms: int  # voiced audio needed to declare speech start
    vad_speculate_ms: int  # silence after which we speculatively start the LLM
    vad_eager_ms: int  # silence after which a *complete-looking* turn is committed (0 = off)
    vad_end_ms: int  # silence after which the user turn is committed
    vad_preroll_ms: int  # audio kept before speech start and sent to ASR
    bargein_threshold: float  # stricter threshold while the agent is audible
    bargein_ms: int  # voiced audio needed to interrupt the agent
    asr_finalize_timeout_ms: int
    spec_max_attempts: int  # speculative LLM runs allowed per user turn
    continuation_window_s: float  # speech this soon after an eager commit = same turn
    false_interrupt_window_s: float  # wordless "interruption" this recent = resume speaking

    # --- vision ------------------------------------------------------------
    vision_mode: str  # "latest" | "multi" | "mosaic"
    vision_max_images: int
    vision_window_s: float
    vision_image_max_side: int
    kf_change_threshold: float
    kf_motion_threshold: float
    kf_settle_timeout_ms: int
    kf_min_interval_ms: int
    kf_refresh_s: float
    kf_min_sharpness: float

    # --- conversation --------------------------------------------------------
    history_turns: int
    metrics_dir: str

    def public(self) -> dict:
        d = asdict(self)
        return {name: value for name, value in d.items() if not name.endswith("_api_key")}


def load_settings() -> Settings:
    groq_key = _env("GROQ_API_KEY", "")
    openai_key = _env("OPENAI_API_KEY", "")
    gemini_key = _env("GEMINI_API_KEY", "")
    dg_key = _env("DEEPGRAM_API_KEY", "")
    llm_provider = _env("LLM_PROVIDER", "auto").lower()
    if llm_provider == "auto":
        # A Gemini key opts into the free-tier replacement. Paid fallbacks remain explicit.
        llm_provider = ("gemini" if gemini_key else
                        "+".join(n for n, k in (("groq", groq_key), ("openai", openai_key)) if k) or "groq")
    providers = _env("PROVIDERS", "auto").lower()
    if providers == "auto":
        providers = "live" if ((gemini_key or groq_key or openai_key) and dg_key) else "mock"
        if providers == "mock":
            log.warning("an LLM key (GEMINI_API_KEY / GROQ_API_KEY / OPENAI_API_KEY) or DEEPGRAM_API_KEY is missing: "
                        "running with MOCK providers")
    return Settings(
        providers=providers,
        llm_provider=llm_provider,
        groq_api_key=groq_key,
        openai_api_key=openai_key,
        gemini_api_key=gemini_key,
        deepgram_api_key=dg_key,
        groq_model=_env("GROQ_MODEL", "qwen/qwen3.8-27b"),
        groq_reasoning_effort=_env("GROQ_REASONING_EFFORT", "none"),
        openai_model=_env("OPENAI_MODEL", "gpt-4.1-mini"),
        openai_reasoning_effort=_env("OPENAI_REASONING_EFFORT", ""),
        openai_input_tpm=_env("OPENAI_INPUT_TPM", 0, int),
        gemini_model=_env("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        gemini_reasoning_effort=_env("GEMINI_REASONING_EFFORT", "minimal"),
        gemini_input_tpm=_env("GEMINI_INPUT_TPM", 0, int),
        gemini_max_tokens=_env("GEMINI_MAX_TOKENS", 1024, int),
        llm_max_tokens=_env("LLM_MAX_TOKENS", 150, int),
        llm_temperature=_env("LLM_TEMPERATURE", 0.4, float),
        deepgram_stt_model=_env("DEEPGRAM_STT_MODEL", "nova-3"),
        deepgram_tts_model=_env("DEEPGRAM_TTS_MODEL", "aura-2-asteria-en"),
        tts_sample_rate=_env("TTS_SAMPLE_RATE", 24000, int),
        deepgram_host=_env("DEEPGRAM_HOST", "api.deepgram.com"),
        # Groq free tier: 7,000 input tokens / min for qwen3.8-27b. Mock mode is unlimited.
        # (a .env written for live use must not throttle mock benchmarks: MOCK_INPUT_TPM emulates it)
        llm_input_tpm=(_env("LLM_INPUT_TPM", 7000, int) if providers == "live"
                       else _env("MOCK_INPUT_TPM", 0, int)),
        image_tokens=_env("IMAGE_TOKENS", 1816, int),
        vision_gate=_env("VISION_GATE", "auto").lower(),
        vad_backend=_env("VAD_BACKEND", "silero"),
        vad_threshold=_env("VAD_THRESHOLD", 0.5, float),
        vad_neg_threshold=_env("VAD_NEG_THRESHOLD", 0.35, float),
        vad_start_ms=_env("VAD_START_MS", 64, int),
        vad_speculate_ms=_env("VAD_SPECULATE_MS", 160, int),
        vad_eager_ms=_env("VAD_EAGER_MS", 256, int),
        vad_end_ms=_env("VAD_END_MS", 480, int),
        vad_preroll_ms=_env("VAD_PREROLL_MS", 320, int),
        bargein_threshold=_env("BARGEIN_THRESHOLD", 0.7, float),
        bargein_ms=_env("BARGEIN_MS", 96, int),
        asr_finalize_timeout_ms=_env("ASR_FINALIZE_TIMEOUT_MS", 500, int),
        spec_max_attempts=_env("SPEC_MAX_ATTEMPTS", 0 if providers == "live" and
                               llm_provider.split("+")[0] == "gemini" else 3, int),
        continuation_window_s=_env("CONTINUATION_WINDOW_S", 1.5, float),
        false_interrupt_window_s=_env("FALSE_INTERRUPT_WINDOW_S", 3.0, float),
        vision_mode=_env("VISION_MODE", "mosaic"),
        vision_max_images=_env("VISION_MAX_IMAGES", 2, int),
        vision_window_s=_env("VISION_WINDOW_S", 10.0, float),
        vision_image_max_side=_env("VISION_IMAGE_MAX_SIDE", 512, int),
        kf_change_threshold=_env("KF_CHANGE_THRESHOLD", 0.08, float),
        kf_motion_threshold=_env("KF_MOTION_THRESHOLD", 0.10, float),
        kf_settle_timeout_ms=_env("KF_SETTLE_TIMEOUT_MS", 600, int),
        kf_min_interval_ms=_env("KF_MIN_INTERVAL_MS", 300, int),
        kf_refresh_s=_env("KF_REFRESH_S", 15.0, float),
        kf_min_sharpness=_env("KF_MIN_SHARPNESS", 15.0, float),
        history_turns=_env("HISTORY_TURNS", 6, int),
        metrics_dir=_env("METRICS_DIR", "metrics"),
    )
