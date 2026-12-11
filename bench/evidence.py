"""Non-secret provenance for reproducible benchmark artifacts."""
from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def provenance() -> dict:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    files = []
    for directory in ("server", "web", "bench", "scripts", "tests", ".github"):
        files.extend(p for p in (root / directory).rglob("*") if p.is_file()
                     and p.suffix in {".py", ".js", ".cjs", ".html", ".css", ".ps1", ".sh", ".yml"}
                     and "__pycache__" not in p.parts)
    files.extend(root / name for name in ("requirements.txt", "requirements-dev.txt", "Dockerfile",
                                         "docker-compose.yml", "pytest.ini"))
    for path in sorted(files):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True))
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    dependencies = {}
    for name in ("numpy", "Pillow", "onnxruntime", "mediapipe", "fastapi", "websockets", "httpx", "silero-vad"):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    return {"started_at_utc": datetime.now(timezone.utc).isoformat(), "git_revision": revision,
            "working_tree_dirty": dirty, "source_sha256": digest.hexdigest(),
            "python": sys.version.split()[0], "os": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "dependencies": dependencies,
            "asset_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted((root / "bench" / "assets").glob("*")) if p.is_file()}}
