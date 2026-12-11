"""Download Google's two small MediaPipe model bundles for local camera questions."""
from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "models"
MODELS = {
    "hand_landmarker.task": "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task": "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}
SHA256 = {
    "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "pose_landmarker_lite.task": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
}


def main():
    ROOT.mkdir(exist_ok=True)
    for name, source in MODELS.items():
        path = ROOT / name
        if not path.is_file():
            with urlopen("https://storage.googleapis.com/mediapipe-models/" + source, timeout=60) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != SHA256[name]:
                raise ValueError(f"Model checksum mismatch for {name}")
            path.write_bytes(payload)
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
            raise ValueError(f"Existing model checksum mismatch: {path}")
        print(f"{name}: {path.stat().st_size:,} bytes; sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
