# One-time setup on Windows (PowerShell). Run from the repo root:  .\scripts\setup.ps1
$ErrorActionPreference = "Stop"
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pip install --no-deps silero-vad==5.1.2
if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "Created .env - add GEMINI_API_KEY (or GROQ_API_KEY) and DEEPGRAM_API_KEY" }
.\.venv\Scripts\python -m pytest -q
