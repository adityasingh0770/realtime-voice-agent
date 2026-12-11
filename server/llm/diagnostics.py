"""Provider configuration and in-memory limits, without API calls or secret values.

Run from the repository root: python -m server.llm.diagnostics
"""
from __future__ import annotations

import json


def configuration_warnings(settings) -> list[str]:
    if settings.providers != "live":
        return ["Mock mode is active; answers do not use a live language model."]
    warnings = []
    if "gemini" in settings.llm_provider.split("+"):
        if not settings.gemini_api_key:
            warnings.append("GEMINI_API_KEY is missing. Create a free-tier key in Google AI Studio, "
                            "save it in .env, and restart the server.")
        else:
            warnings.append("Gemini is configured. Free-tier access and rate limits depend on your "
                            "Google project; check them in AI Studio. No billing is enabled by this app.")
    if settings.llm_provider == "groq":
        action = ("Set LLM_PROVIDER=auto to enable the configured OpenAI backup."
                  if settings.openai_api_key else
                  "Add OPENAI_API_KEY with available API credit and set LLM_PROVIDER=auto "
                  "to enable a backup, or obtain a higher Groq quota.")
        warnings.append("Groq is the only language model configured. Camera questions can stop "
                        "when its quota is exhausted. " + action +
                        " Restart the server after changing .env. Both providers have limits.")
    if settings.vision_gate == "always":
        warnings.append("VISION_GATE=always sends every question through camera handling. "
                        "Use VISION_GATE=auto to conserve image quota for visual questions.")
    return warnings


def provider_status(settings, llm) -> dict:
    from .fallback import FallbackLLM

    providers = [llm.primary, llm.backup] if isinstance(llm, FallbackLLM) else [llm]
    active = providers[0] if len(providers) == 1 or llm.primary_available() else providers[1]

    def name(provider):
        return getattr(provider, "name", "mock" if settings.providers == "mock" else "unknown")

    return {
        "active_provider": name(active),
        "fallback_configured": len(providers) > 1,
        "providers": [{"name": name(p), "model": p.model, "budget": p.budget.snapshot()}
                      for p in providers],
        "warnings": configuration_warnings(settings),
    }


def main() -> None:
    from ..config import load_settings

    s = load_settings()
    print(json.dumps({
        "mode": s.providers,
        "llm_provider": s.llm_provider,
        "vision_gate": s.vision_gate,
        "credentials_configured": {"GROQ_API_KEY": bool(s.groq_api_key),
                                   "OPENAI_API_KEY": bool(s.openai_api_key),
                                   "GEMINI_API_KEY": bool(s.gemini_api_key),
                                   "DEEPGRAM_API_KEY": bool(s.deepgram_api_key)},
        "warnings": configuration_warnings(s),
        "note": "No API request was made. This checks configuration, not provider credit or quota.",
    }, indent=2))


if __name__ == "__main__":
    main()
