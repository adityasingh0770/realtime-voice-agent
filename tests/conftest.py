"""Tests never talk to real providers, even when a .env with API keys exists."""
import pytest


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("PROVIDERS", "mock")
    monkeypatch.setenv("LLM_INPUT_TPM", "0")
    monkeypatch.setenv("GEMINI_API_KEY", "")
