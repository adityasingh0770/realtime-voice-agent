#!/usr/bin/env sh
# One-time setup on Linux/macOS. Run from the repo root:  sh scripts/setup.sh
set -e
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip install --no-deps silero-vad==5.1.2
.venv/bin/python scripts/download_vision_models.py
[ -f .env ] || { cp .env.example .env; echo "Created .env - add GEMINI_API_KEY (or GROQ_API_KEY) and DEEPGRAM_API_KEY"; }
.venv/bin/python -m pytest -q
