"""Phase 2 benchmark: how many camera frames does each strategy keep, and how much
visual information survives?

A synthetic 5 fps camera stream with ground truth (which objects are visible in
every frame) includes the usual nuisances: sensor noise, auto-exposure flicker,
hand-held camera shake, motion blur while things move, brief events and long
static stretches. An "event" is a distinct visible state lasting >= 0.4 s. A
strategy *retains* an event if it keeps at least one sharp frame showing exactly
that state.

    python -m bench.bench_vision
"""
from __future__ import annotations

import io
import json
from .evidence import provenance
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from server.vision.keyframes import KeyframeSelector, compute_features

FPS = 5
IMG_TOKENS = 2048  # Groq: each image costs ~2k prompt tokens on qwen/qwen3.8-27b
OBJECTS = {
    "mug": ("ellipse", (215, 40, 40), (90, 170, 210, 300)),
    "book": ("rect", (40, 80, 200), (260, 200, 450, 300)),
    "phone": ("rect", (30, 30, 30), (480, 150, 560, 300)),
    "ball": ("ellipse", (40, 170, 70), (300, 60, 380, 140)),
    "card": ("rect", (250, 250, 250), (130, 60, 250, 140)),
    "ball_red": ("ellipse", (190, 60, 50), (300, 60, 380, 140)),  # same luminance as the green ball
}


def render(visible, shift=(0, 0), exposure=0.0, blur=0.0, noise=3.0, rng=None, moving=None):
    img = Image.new("RGB", (640, 480), (225, 220, 210))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 330, 640, 480), fill=(140, 105, 75))
    d.rectangle((560, 20, 630, 110), fill=(180, 190, 200))  # a window/poster: constant background
    for name in sorted(visible):
        kind, color, box = OBJECTS[name]
        if moving and name == moving[0]:
            dx = moving[1]
            box = (box[0] + dx, box[1], box[2] + dx, box[3])
        (d.ellipse if kind == "ellipse" else d.rectangle)(box, fill=color)
    if shift != (0, 0):
        img = img.transform(img.size, Image.AFFINE, (1, 0, shift[0], 0, 1, shift[1]), fillcolor=(225, 220, 210))
    if blur:
        img = img.filter(ImageFilter.BoxBlur(blur))
    a = np.asarray(img, dtype=np.float32) * (1 + exposure)
    a += rng.normal(0, noise, a.shape)
    buf = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=75)
    return buf.getvalue()


def make_stream(seed=0):
    """Returns list of (jpeg, state frozenset, sharp: bool) at FPS."""
    rng = np.random.default_rng(seed)
    frames = []

    def hold(state, seconds, shake=0, flicker=0.0):
        for i in range(int(seconds * FPS)):
            sh = (int(rng.integers(-shake, shake + 1)), int(rng.integers(-shake, shake + 1))) if shake else (0, 0)
            ex = flicker * np.sin(i * 1.3) if flicker else 0.0
            frames.append((render(state, sh, ex, rng=rng), frozenset(state), True))

    def move(state, name, seconds=0.8, dist=-160):
        n = int(seconds * FPS)
        for i in range(n):  # object slides in from the side, blurred while moving
            dx = int(dist * (1 - (i + 1) / n))
            frames.append((render(state | {name}, blur=4, rng=rng, moving=(name, dx)),
                           frozenset(state | {name}), False))

    s = set()
    hold(s, 6)                                   # empty desk, static
    hold(s, 4, flicker=0.08)                     # auto-exposure pumping: no new information
    move(s, "mug"); s |= {"mug"}; hold(s, 5)     # user puts a mug down
    hold(s, 4, shake=3)                          # hand-held camera shake
    move(s, "book"); s |= {"book"}; hold(s, 3)
    hold(s | {"card"}, 0.6)                      # card flashed briefly...
    hold(s, 3)                                   # ...and taken away again
    s -= {"mug"}; hold(s, 4)                     # mug removed (instant cut)
    move(s, "phone"); s |= {"phone"}; hold(s, 20)  # long static stretch
    hold(s | {"ball"}, 1.0)                      # ball held up for a second
    hold(s, 2)
    s = {"ball"}; hold(s, 4, shake=2)            # scene cleared, ball placed, shaky
    hold(s, 15)
    s = {"ball_red"}; hold(s, 4)                 # colour-only change: green ball swapped for a red one
    return frames


def events_of(frames):
    """Distinct visible states lasting >= 0.4 s (as frame index ranges)."""
    ev, start = [], 0
    for i in range(1, len(frames) + 1):
        if i == len(frames) or frames[i][1] != frames[start][1]:
            if (i - start) / FPS >= 0.4:
                ev.append((start, i, frames[start][1]))
            start = i
    return ev


def evaluate(name, kept_idx, frames, events, feature_ms):
    kept_idx = sorted(set(kept_idx))
    retained = sum(any(a <= k < b and frames[k][2] for k in kept_idx) for a, b, _ in events)
    redundant = sum(1 for p, q in zip(kept_idx, kept_idx[1:]) if frames[p][1] == frames[q][1])
    blurry = sum(1 for k in kept_idx if not frames[k][2])
    minutes = len(frames) / FPS / 60
    return {
        "strategy": name, "kept": len(kept_idx), "keep_ratio": round(len(kept_idx) / len(frames), 3),
        "kept_per_min": round(len(kept_idx) / minutes, 1),
        "event_recall": round(retained / len(events), 3), "redundant": redundant, "blurry_kept": blurry,
        "image_tokens_per_min": int(len(kept_idx) / minutes * IMG_TOKENS),
        "cpu_ms_per_frame": round(feature_ms, 3),
    }


def main():
    evidence = provenance()
    frames = make_stream()
    events = events_of(frames)
    n = len(frames)
    print(f"stream: {n} frames ({n / FPS:.0f} s at {FPS} fps), {len(events)} ground-truth visual events\n")
    results = [evaluate("send every frame", range(n), frames, events, 0.0)]
    for fps in (1.0, 0.5):
        step = int(FPS / fps)
        results.append(evaluate(f"uniform {fps:g} fps", range(0, n, step), frames, events, 0.0))

    # naive: pixel difference against the previous frame
    feats, t_feat = [], 0.0
    for jpeg, _, _ in frames:
        t0 = time.perf_counter()
        feats.append(compute_features(jpeg))
        t_feat += time.perf_counter() - t0
    feat_ms = t_feat / n * 1000
    for thr in (0.005, 0.01, 0.02):  # global mean difference vs previous frame, a few thresholds
        naive = [0] + [i for i in range(1, n)
                       if float(np.mean(np.abs(feats[i].sig - feats[i - 1].sig))) / 2 > thr]
        results.append(evaluate(f"naive frame-diff > {thr}", naive, frames, events, feat_ms))

    sel = KeyframeSelector()
    kept = []
    for i, f in enumerate(feats):
        d = sel.push(f, ts=i / FPS, payload=i)
        kept += [k.payload for k in d.kept]
    results.append(evaluate("ours (keyframe selector)", kept, frames, events, feat_ms))

    hdr = ["strategy", "kept", "keep_ratio", "kept_per_min", "event_recall", "redundant", "blurry_kept",
           "image_tokens_per_min", "cpu_ms_per_frame"]
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for r in results:
        print("| " + " | ".join(str(r[h]) for h in hdr) + " |")
    print(f"\nselector reasons: {sel.stats.reasons}")
    print(f"full JPEG decode avoided for {n - len(kept)} of {n} frames "
          f"(features use 1/8-scale DCT decode, {feat_ms:.2f} ms/frame)")

    # per-turn prompt cost: what one question costs in image tokens
    per_turn = {"naive: every frame of a 3 s utterance": 3 * FPS * IMG_TOKENS,
                "multi: 2 selected keyframes": 2 * IMG_TOKENS,
                "mosaic: 2 keyframes tiled into 1 image": 1 * IMG_TOKENS}
    print("\nimage tokens per turn:", json.dumps(per_turn, indent=1))
    out = Path(__file__).parent / "results" / "vision_filter.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"provenance": evidence, "evidence_type": "synthetic_scene_selection",
                               "token_counts": "estimates under fixed IMG_TOKENS; not measured API billing",
                               "cpu_scope": "signature feature computation only; excludes full decode, encoding and inference",
                               "events": len(events), "frames": n, "results": results,
                               "reasons": sel.stats.reasons, "per_turn_tokens": per_turn}, indent=2,
                              allow_nan=False), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
