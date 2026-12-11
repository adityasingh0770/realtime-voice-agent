"""Phase 1 benchmark: VAD precision.

Builds long test streams from the spoken benchmark questions (bench/assets/*.wav)
separated by random pauses, mixes in noise at several SNRs (white, pink, and
keyboard-like clicks, a classic false-trigger source), and scores:

  frame level   : precision / recall / F1 of "is this 32 ms frame speech?"
  segment level : utterances detected, false starts, utterances split in two,
                  detection delay (speech onset -> START event)

for Silero VAD (ONNX) and the energy-based baseline, through the same
`VADSegmenter` the server uses.

    python -m bench.bench_vad
"""
from __future__ import annotations

import json
from .evidence import provenance
import time
from pathlib import Path

import numpy as np

from bench.run_bench import load_wav
from server.audio.vad import EnergyVAD, VADEvent, VADSegmenter, find_silero_model, SileroVAD
from server.protocol import FRAME_MS, FRAME_SAMPLES as F

ASSETS = Path(__file__).parent / "assets"


def make_stream(rng, utterances):
    """Concatenate utterances with random 0.6-2.5 s gaps; return audio + per-frame labels + spans."""
    parts, labels, spans = [], [], []
    pos = 0
    for u in rng.permutation(len(utterances)):
        gap = np.zeros(int(rng.uniform(0.6, 2.5) * 16000 / F) * F, dtype=np.float32)
        x = utterances[u]
        x = x[: len(x) // F * F]
        frames = x.reshape(-1, F)
        rms = np.sqrt((frames ** 2).mean(axis=1)) + 1e-9
        voiced = 20 * np.log10(rms / rms.max()) > -35
        idx = np.where(voiced)[0]
        parts += [gap, x]
        labels += [False] * (len(gap) // F) + list(voiced)
        start = pos + len(gap) // F
        spans.append((start + idx[0], start + idx[-1] + 1))
        pos += len(gap) // F + len(frames)
    tail = np.zeros(63 * F, dtype=np.float32)  # ~2 s
    parts.append(tail)
    labels += [False] * (len(tail) // F)
    return np.concatenate(parts), np.array(labels), spans


def noise(kind, n, rng):
    if kind == "white":
        return rng.normal(0, 1, n)
    if kind == "pink":
        spec = np.fft.rfft(rng.normal(0, 1, n))
        f = np.arange(len(spec)) + 1
        return np.fft.irfft(spec / np.sqrt(f), n)
    if kind == "clicks":  # keyboard: 5 ms decaying bursts, ~7 per second
        out = np.zeros(n)
        for t in np.where(rng.random(n // 80) < 7 * 80 / 16000)[0] * 80:
            m = min(80, n - t)
            out[t:t + m] += rng.normal(0, 1, m) * np.exp(-np.arange(m) / 15)
        return out
    raise ValueError(kind)


def mix(speech, labels, kind, snr_db, rng):
    if snr_db is None:
        return speech
    s_rms = np.sqrt((speech.reshape(-1, F)[labels] ** 2).mean())
    nz = noise(kind, len(speech), rng)
    if kind == "clicks":  # level clicks by their peak bursts, not their (tiny) average
        nz = nz / (np.sqrt((nz[nz != 0] ** 2).mean()) + 1e-9)
    else:
        nz = nz / (np.sqrt((nz ** 2).mean()) + 1e-9)
    return speech + nz * s_rms / 10 ** (snr_db / 20)


def evaluate(make_vad, audio, labels, spans):
    vad, seg = make_vad(), VADSegmenter()  # server defaults
    probs, segments, start_detect, onset = [], [], [], None
    t0 = time.perf_counter()
    for i in range(len(audio) // F):
        p = vad(audio[i * F:(i + 1) * F].astype(np.float32))
        probs.append(p)
        ev = seg.push(p)
        if ev and ev.event is VADEvent.START:
            onset = ev.frame_index
            start_detect.append(i)
        elif ev and ev.event is VADEvent.END:
            segments.append((onset, ev.frame_index))
    ms_per_frame = (time.perf_counter() - t0) * 1000 / len(probs)
    pred = np.array(probs) >= 0.5
    tp = int((pred & labels).sum())
    prec = tp / max(1, pred.sum())
    rec = tp / max(1, labels.sum())
    hits, splits, delays = 0, 0, []
    for a, b in spans:
        overl = [s for s in segments if s[0] < b and s[1] > a]
        hits += bool(overl)
        splits += max(0, len(overl) - 1)
        det = [d for d in start_detect if a - 3 <= d < b]
        if det:
            delays.append((det[0] - a) * FRAME_MS)
    false_starts = sum(1 for s in segments if not any(s[0] < b and s[1] > a for a, b in spans))
    return {"precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(2 * prec * rec / max(1e-9, prec + rec), 3),
            "utterances_detected": f"{hits}/{len(spans)}", "false_starts": false_starts,
            "split_utterances": splits,
            "onset_detect_ms_median": round(float(np.median(delays)), 0) if delays else None,
            "ms_per_frame": round(ms_per_frame, 3)}


def main():
    evidence = provenance()
    utts = [load_wav(p).astype(np.float32) / 32768 for p in sorted(ASSETS.glob("*.wav"))]
    if not utts:
        raise SystemExit("run `python -m bench.make_assets` first")
    model = find_silero_model()
    backends = {"energy": EnergyVAD}
    if model:
        backends = {"silero": lambda: SileroVAD(model), **backends}
    conditions = [("clean", None, None), ("white 20dB", "white", 20), ("white 10dB", "white", 10),
                  ("white 5dB", "white", 5), ("pink 10dB", "pink", 10), ("pink 5dB", "pink", 5),
                  ("clicks 10dB", "clicks", 10), ("clicks 0dB", "clicks", 0)]
    results = []
    for cname, kind, snr in conditions:
        for seed in range(2):  # 2 shuffles x 10 utterances per condition
            rng = np.random.default_rng(seed)
            audio, labels, spans = make_stream(rng, utts)
            audio = mix(audio, labels, kind, snr, rng)
            for bname, mk in backends.items():
                results.append({"condition": cname, "seed": seed, "vad": bname,
                                **evaluate(mk, audio, labels, spans)})
    # aggregate seeds
    rows = []
    for cname, _, _ in conditions:
        for bname in backends:
            rs = [r for r in results if r["condition"] == cname and r["vad"] == bname]
            det = [tuple(map(int, r["utterances_detected"].split("/"))) for r in rs]
            onsets = [r["onset_detect_ms_median"] for r in rs if r["onset_detect_ms_median"] is not None]
            rows.append({
                "condition": cname, "vad": bname,
                "precision": round(np.mean([r["precision"] for r in rs]), 3),
                "recall": round(np.mean([r["recall"] for r in rs]), 3),
                "f1": round(np.mean([r["f1"] for r in rs]), 3),
                "detected": f"{sum(d[0] for d in det)}/{sum(d[1] for d in det)}",
                "false_starts": sum(r["false_starts"] for r in rs),
                "splits": sum(r["split_utterances"] for r in rs),
                "onset_ms": float(np.median(onsets)) if onsets else None,
                "ms_per_frame": round(np.mean([r["ms_per_frame"] for r in rs]), 3)})
    hdr = list(rows[0])
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join(str(r[h]) for h in hdr) + " |")
    out = Path(__file__).parent / "results" / "vad_precision.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"provenance": evidence, "label_method": "clean speech relative-energy proxy, not human annotation",
                               "rows": rows, "runs": results}, indent=2, default=float, allow_nan=False), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
