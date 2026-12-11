"""Generate benchmark assets: synthetic camera scenes with known ground truth and
spoken questions about them (16 kHz mono WAV).

Speech is synthesised with --tts sapi (Windows built-in voices, offline),
--tts espeak (Linux) or --tts deepgram (needs DEEPGRAM_API_KEY).

    python -m bench.make_assets --tts sapi
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import httpx
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "assets"

# name: (question, expected keywords (any), scene drawer(s); a list = shown in sequence)
CASES = {
    "red_circle": ("What color is the circle in front of me?", ["red"], "circle"),
    "banana_card": ("What word is written on the card?", ["banana"], "word:BANANA"),
    "three_squares": ("How many blue squares can you see?", ["three", "3"], "squares"),
    "triangle": ("What shape am I showing you?", ["triangle"], "triangle"),
    "number_42": ("What number is on the screen?", ["42", "forty-two", "forty two"], "word:42"),
    "green_star": ("What color is the star?", ["green"], "star"),
    "arrow_left": ("Which way is the arrow pointing?", ["left"], "arrow"),
    "stop_sign": ("What does the sign say?", ["stop"], "stop"),
    # temporal grounding: the answer is only in an *earlier* keyframe
    "before_cat": ("What word did you see on the card before this one?", ["cat"], ["word:CAT", "word:DOG"]),
}
BARGE_IN_TEXT = "Wait, stop. Thank you, that's enough."


def font(size):
    for f in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def draw_scene(kind: str) -> Image.Image:
    img = Image.new("RGB", (640, 480), (236, 232, 224))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 380, 640, 480), fill=(150, 112, 80))  # table
    if kind == "circle":
        d.ellipse((220, 120, 420, 320), fill=(215, 30, 35))
    elif kind == "squares":
        for x in (90, 270, 450):
            d.rectangle((x, 160, x + 110, 270), fill=(35, 70, 210))
    elif kind == "triangle":
        d.polygon([(320, 90), (470, 340), (170, 340)], fill=(240, 190, 20))
    elif kind == "star":
        import math
        pts = [(320 + (130 if i % 2 == 0 else 55) * math.sin(i * math.pi / 5),
                220 - (130 if i % 2 == 0 else 55) * math.cos(i * math.pi / 5)) for i in range(10)]
        d.polygon(pts, fill=(30, 170, 60))
    elif kind == "arrow":
        d.polygon([(110, 230), (260, 110), (260, 180), (520, 180), (520, 280), (260, 280), (260, 350)],
                  fill=(40, 40, 40))
    elif kind == "stop":
        import math
        pts = [(320 + 150 * math.cos(math.pi / 8 + i * math.pi / 4), 220 + 150 * math.sin(math.pi / 8 + i * math.pi / 4))
               for i in range(8)]
        d.polygon(pts, fill=(200, 20, 30))
        d.text((320, 220), "STOP", fill="white", font=font(80), anchor="mm")
    elif kind.startswith("word:"):
        d.rectangle((120, 110, 520, 330), fill=(255, 255, 255), outline=(30, 30, 30), width=4)
        d.text((320, 220), kind[5:], fill=(20, 20, 20), font=font(96), anchor="mm")
    return img


def tts_sapi(text: str, path: Path) -> None:
    script = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,"
        "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono);"
        "$s.SetOutputToWaveFile($env:TTS_OUT, $f); $s.Rate = 1; $s.Speak($env:TTS_TEXT); $s.Dispose()")
    env = {**os.environ, "TTS_OUT": str(path), "TTS_TEXT": text}
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True, env=env)


def tts_espeak(text: str, path: Path) -> None:
    raw = path.with_suffix(".raw.wav")
    subprocess.run(["espeak-ng", "-w", str(raw), text], check=True)
    subprocess.run(["sox", str(raw), "-r", "16000", "-c", "1", "-b", "16", str(path)], check=True)
    raw.unlink()


def tts_deepgram(text: str, path: Path) -> None:
    key = os.environ["DEEPGRAM_API_KEY"]
    r = httpx.post("https://api.deepgram.com/v1/speak",
                   params={"model": "aura-2-orion-en", "encoding": "linear16", "sample_rate": 16000,
                           "container": "none"},
                   headers={"Authorization": f"Token {key}"}, json={"text": text}, timeout=30)
    r.raise_for_status()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(r.content)


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", choices=["sapi", "espeak", "deepgram"],
                    default="sapi" if sys.platform == "win32" else "espeak")
    args = ap.parse_args()
    synth = {"sapi": tts_sapi, "espeak": tts_espeak, "deepgram": tts_deepgram}[args.tts]
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    manifest = []
    for name, (question, expect, scenes) in CASES.items():
        scenes = scenes if isinstance(scenes, list) else [scenes]
        files = []
        for i, sc in enumerate(scenes):
            f = OUT / f"{name}_{i}.jpg"
            buf = io.BytesIO()
            draw_scene(sc).save(buf, "JPEG", quality=85)
            f.write_bytes(buf.getvalue())
            files.append(f.name)
        wav = OUT / f"{name}.wav"
        synth(question, wav)
        manifest.append({"name": name, "question": question, "expect": expect, "scenes": files,
                         "audio": wav.name})
        print(f"  {name:14s} {question}")
    synth(BARGE_IN_TEXT, OUT / "bargein.wav")
    (OUT / "cases.json").write_text(json.dumps({"cases": manifest, "bargein_audio": "bargein.wav",
                                                "bargein_text": BARGE_IN_TEXT}, indent=2))
    print(f"wrote {len(manifest)} cases to {OUT}")


if __name__ == "__main__":
    main()
