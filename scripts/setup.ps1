# One-time setup on Windows (PowerShell). Run from the repo root:  .\scripts\setup.ps1
$ErrorActionPreference = "Stop"
python -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Virtual environment creation failed" }
.\.venv\Scripts\python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
.\.venv\Scripts\python -m pip install --no-deps silero-vad==5.1.2
if ($LASTEXITCODE -ne 0) { throw "Silero installation failed" }
.\.venv\Scripts\python scripts/download_vision_models.py
if ($LASTEXITCODE -ne 0) { throw "Vision model download failed" }
if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "Created .env - add GEMINI_API_KEY (or GROQ_API_KEY) and DEEPGRAM_API_KEY" }
.\.venv\Scripts\python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
