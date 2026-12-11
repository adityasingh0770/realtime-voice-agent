"""Keyframe selection: keep only the camera frames that carry new information.

Cost model: the camera sends ~4-5 fps, but each image sent to the VLM costs a
fixed ~2k prompt tokens (and upload time). We therefore keep a handful of
*keyframes* and drop everything else as early and as cheaply as possible.

Per frame (two-tier decode):
  1. Cheap path (~0.5 ms): JPEG is decoded at 1/8 scale via libjpeg DCT scaling
     (`Image.draft`), producing a tiny grayscale thumbnail. From it we compute a
     brightness/contrast-normalised 64x48 signature and its Laplacian variance.
  2. Only frames that become keyframes are fully decoded and re-encoded.

Change metric: *local* difference. The signature is split into an 8x6 grid and
we average the two most-changed cells. Sensor noise, exposure flicker and camera
shake spread small differences over the whole frame (score <= ~0.05), while a new
or removed object concentrates a large difference in a few cells (>= ~0.12 even
for a small card). A global mean difference cannot separate these two cases.

Policy:
  * change   = local difference vs the last keyframe
  * motion   = local difference vs the previous frame (still moving?)
  * A change above `change_threshold` opens a *candidate window*. During the
    window we track the sharpest frame and commit it once the scene settles
    (motion below `motion_threshold`), or when `settle_timeout` expires, or if
    the scene reverts after the change persisted (brief events are not lost).
  * A static scene is refreshed every `refresh_s` so the context stays current.
  * Brightness normalisation + dHash make it robust to auto-exposure flicker,
    sensor noise and small camera shake.
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

SIG_W, SIG_H = 64, 48


@dataclass
class FrameFeatures:
    sig: np.ndarray       # (48, 64) luminance, zero-mean, contrast-normalised
    chroma: np.ndarray    # (2, 48, 64) opponent colour (R-G, Y-B) relative to mean luminance
    dhash: int
    sharpness: float
    brightness: float


def _dhash(gray: Image.Image) -> int:
    small = np.asarray(gray.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def _laplacian_var(a: np.ndarray) -> float:
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    return float(lap.var())


def compute_features(jpeg: bytes | None = None, image: Image.Image | None = None) -> FrameFeatures:
    if image is None:
        image = Image.open(io.BytesIO(jpeg))
        image.draft("RGB", (SIG_W * 2, SIG_H * 2))  # DCT-domain downscale: decode is ~10x cheaper
    rgb = image.convert("RGB")
    if rgb.width > SIG_W * 4:
        rgb = rgb.resize((SIG_W * 2, SIG_H * 2), Image.BILINEAR)
    gray = rgb.convert("L")
    sharp = _laplacian_var(np.asarray(gray, dtype=np.float32))
    small = np.asarray(rgb.resize((SIG_W, SIG_H), Image.BILINEAR), dtype=np.float32)
    lum = small @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mean = float(lum.mean())
    sig = (lum - mean) / (lum.std() + 8.0)  # normalise exposure / contrast
    r, g, b = small[..., 0], small[..., 1], small[..., 2]
    # colour-only changes (a red cup swapped for a blue one) are invisible in luminance;
    # opponent channels divided by mean brightness stay stable under exposure changes
    chroma = np.stack([r - g, (r + g) / 2 - b]) / (mean + 8.0)
    return FrameFeatures(sig=sig, chroma=chroma, dhash=_dhash(gray), sharpness=sharp, brightness=mean)


def mad(a: FrameFeatures, b: FrameFeatures) -> float:
    """Global mean absolute luminance difference (~0 identical, ~1 unrelated)."""
    return float(np.mean(np.abs(a.sig - b.sig))) / 2.0


def _top_cells(d: np.ndarray, top_k: int) -> float:
    cells = d.reshape(SIG_H // 8, 8, SIG_W // 8, 8).mean(axis=(1, 3))
    return float(np.sort(cells.ravel())[-top_k:].mean())


def local_change(a: FrameFeatures, b: FrameFeatures, top_k: int = 2) -> float:
    """Mean of the `top_k` most-changed cells of an 8x6 grid (cells are 8x8 signature px),
    over luminance and colour; the larger of the two."""
    lum = _top_cells(np.abs(a.sig - b.sig), top_k) / 2.0
    col = _top_cells(np.abs(a.chroma - b.chroma).max(axis=0), top_k) / 2.0
    return max(lum, col)


def hamming(a: FrameFeatures, b: FrameFeatures) -> int:
    return bin(a.dhash ^ b.dhash).count("1")


@dataclass
class Kept:
    ts: float            # timestamp of the kept frame (may be an earlier, sharper one)
    payload: object      # whatever the caller attached to that frame (e.g. JPEG bytes)
    reason: str
    change: float


@dataclass
class Decision:
    reason: str
    change: float = 0.0
    motion: float = 0.0
    kept: list[Kept] = field(default_factory=list)

    @property
    def keep(self) -> bool:
        return bool(self.kept)


@dataclass
class FilterStats:
    frames_in: int = 0
    keyframes: int = 0
    dropped_static: int = 0
    dropped_in_motion: int = 0
    dropped_blurry: int = 0
    dropped_backpressure: int = 0
    feature_ms_total: float = 0.0
    reasons: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        n = max(1, self.frames_in)
        return {
            "frames_in": self.frames_in, "keyframes": self.keyframes,
            "dropped_static": self.dropped_static, "dropped_in_motion": self.dropped_in_motion,
            "dropped_blurry": self.dropped_blurry, "dropped_backpressure": self.dropped_backpressure,
            "keep_ratio": round(self.keyframes / n, 4),
            "avg_feature_ms": round(self.feature_ms_total / n, 3),
            "reasons": dict(self.reasons),
        }


class KeyframeSelector:
    def __init__(self, change_threshold=0.08, motion_threshold=0.10, settle_timeout_ms=600,
                 min_interval_ms=300, refresh_s=15.0, min_sharpness=15.0):
        self.change_threshold = change_threshold
        self.motion_threshold = motion_threshold
        self.settle_timeout = settle_timeout_ms / 1000
        self.min_interval = min_interval_ms / 1000
        self.refresh_s = refresh_s
        self.min_sharpness = min_sharpness
        self.stats = FilterStats()
        self._last_kf: FrameFeatures | None = None
        self._last_kf_ts = -1e9
        self._prev: FrameFeatures | None = None
        # candidate window
        self._cand: tuple[FrameFeatures, float, object, float] | None = None  # feats, ts, payload, change
        self._cand_open_ts = 0.0

    def change_score(self, f: FrameFeatures) -> float:
        if self._last_kf is None:
            return 1.0
        return local_change(f, self._last_kf)

    def _commit(self, out: list, feats, ts, payload, change, reason) -> None:
        self._last_kf, self._last_kf_ts = feats, ts
        self._cand = None
        self.stats.keyframes += 1
        self.stats.reasons[reason] = self.stats.reasons.get(reason, 0) + 1
        out.append(Kept(ts, payload, reason, change))

    def push(self, feats: FrameFeatures, ts: float | None = None, payload: object = None,
             feature_ms: float = 0.0) -> Decision:
        ts = time.perf_counter() if ts is None else ts
        st = self.stats
        st.frames_in += 1
        st.feature_ms_total += feature_ms
        motion = local_change(feats, self._prev) if self._prev is not None else 0.0
        self._prev = feats
        change = self.change_score(feats)
        sharp_ok = feats.sharpness >= self.min_sharpness
        d = Decision("static", change, motion)

        if self._last_kf is None:
            self._commit(d.kept, feats, ts, payload, change, "first")
            d.reason = "first"
            return d

        if change >= self.change_threshold:
            # scene differs from the last keyframe: track the sharpest frame in the window
            if self._cand is None:
                self._cand_open_ts = ts
            if self._cand is None or feats.sharpness > self._cand[0].sharpness * 1.05:
                self._cand = (feats, ts, payload, change)
            settled = motion < self.motion_threshold
            timed_out = ts - self._cand_open_ts >= self.settle_timeout
            if ts - self._last_kf_ts >= self.min_interval and (settled or timed_out):
                f, cts, cp, cch = (feats, ts, payload, change) if (settled and sharp_ok) else self._cand
                d.reason = "scene_change" if settled else "settle_timeout"
                self._commit(d.kept, f, cts, cp, cch, d.reason)
                return d
            d.reason = "pending"
            if not sharp_ok:
                st.dropped_blurry += 1
            else:
                st.dropped_in_motion += 1
            return d

        if self._cand is not None and motion < self.motion_threshold:
            # the scene settled back to the old keyframe; keep the event if it lasted a bit
            f, cts, cp, cch = self._cand
            self._cand = None
            if ts - self._cand_open_ts >= 0.2 and ts - self._last_kf_ts >= self.min_interval:
                self._commit(d.kept, f, cts, cp, cch, "transient")
                # the current frame shows the old scene again: make it the reference
                self._commit(d.kept, feats, ts, payload, change, "revert")
                d.reason = "transient"
                return d

        if ts - self._last_kf_ts >= self.refresh_s and sharp_ok and motion < self.motion_threshold:
            self._commit(d.kept, feats, ts, payload, change, "refresh")
            d.reason = "refresh"
            return d
        st.dropped_static += 1
        return d
