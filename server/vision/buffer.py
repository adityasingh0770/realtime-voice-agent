"""Rolling visual memory and per-turn image selection.

At the moment a user turn ends we must hand the VLM the *few* images that
explain what the user is talking about. Each image costs a fixed number of
prompt tokens (~2k on Qwen-VL via Groq), so the selection step decides:

  * always the freshest view ("now");
  * plus the most *salient* earlier keyframes from the user's utterance window
    (highest change score), e.g. an object the user showed then put away;
  * mode "mosaic" tiles them into ONE image with time labels (1 image worth of
    tokens instead of N), "multi" sends them separately, "latest" sends one.
"""
from __future__ import annotations

import base64
import io
import time
from collections import deque
from dataclasses import dataclass, field

from PIL import Image, ImageDraw, ImageFont


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


_LABEL_FONT = None


def _encode(img: Image.Image, quality: int = 80) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def _fit(img: Image.Image, max_side: int) -> Image.Image:
    img = img.convert("RGB")
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
    return img


@dataclass
class Keyframe:
    id: int
    ts: float
    image: Image.Image
    reason: str
    change: float
    thumb_b64: str


@dataclass
class VisualContext:
    images: list[bytes]                 # JPEGs to attach to the prompt
    caption: str                        # tells the model what each image/tile is
    frame_ids: list[int] = field(default_factory=list)
    build_ms: float = 0.0
    preview_b64: str = ""

    @property
    def total_bytes(self) -> int:
        return sum(len(i) for i in self.images)

    def data_urls(self) -> list[str]:
        return ["data:image/jpeg;base64," + base64.b64encode(i).decode() for i in self.images]


class VisualBuffer:
    def __init__(self, max_side: int = 512, capacity: int = 8, window_s: float = 10.0,
                 change_threshold: float = 0.08):
        self.max_side = max_side
        self.window_s = window_s
        self.change_threshold = change_threshold
        self.keyframes: deque[Keyframe] = deque(maxlen=capacity)
        self._next_id = 1
        self.latest_jpeg: bytes | None = None
        self.latest_ts = 0.0
        self.latest_change = 0.0  # change of the latest frame vs. the newest keyframe
        self._cache: tuple[tuple, VisualContext] | None = None

    # -- ingest -----------------------------------------------------------------
    def add_keyframe(self, jpeg: bytes, ts: float, reason: str, change: float) -> Keyframe:
        """Full decode + downscale (only for kept frames). Run off the event loop."""
        img = _fit(Image.open(io.BytesIO(jpeg)), self.max_side)
        thumb = img.copy()
        thumb.thumbnail((160, 120))
        kf = Keyframe(self._next_id, ts, img, reason, change,
                      base64.b64encode(_encode(thumb, 70)).decode())
        self._next_id += 1
        self.keyframes.append(kf)
        return kf

    def set_latest(self, jpeg: bytes, ts: float, change: float) -> None:
        self.latest_jpeg, self.latest_ts, self.latest_change = jpeg, ts, change

    # -- selection --------------------------------------------------------------
    def select(self, mode: str = "mosaic", max_images: int = 2, since_ts: float | None = None,
               now: float | None = None, max_age_s: float = 3.0) -> VisualContext | None:
        """Pick the images for one turn. CPU-bound (resize/encode): run in a thread."""
        t0 = time.perf_counter()
        now = time.perf_counter() if now is None else now
        if not self.keyframes and self.latest_jpeg is None:
            return None
        freshest_ts = max(self.latest_ts, self.keyframes[-1].ts if self.keyframes else 0.0)
        if now - freshest_ts > max_age_s:
            return None  # a paused/disconnected camera must not masquerade as a current view
        start = now - self.window_s
        frames: list[tuple[int, float, Image.Image, float]] = [
            (k.id, k.ts, k.image, k.change) for k in self.keyframes if k.ts >= start]
        if not frames and self.keyframes:  # static scene: the last keyframe is still current
            k = self.keyframes[-1]
            frames = [(k.id, k.ts, k.image, k.change)]

        newest_kf_ts = self.keyframes[-1].ts if self.keyframes else -1
        if self.latest_jpeg is not None and self.latest_ts > newest_kf_ts:
            # Current-view questions need the actual latest frame, even when a small finger
            # movement did not pass the keyframe/scene-change threshold.
            img = _fit(Image.open(io.BytesIO(self.latest_jpeg)), self.max_side)
            frames.append((-int(self.latest_ts * 1000), self.latest_ts, img, self.latest_change))

        newest = frames[-1]
        earlier = sorted(frames[:-1], key=lambda f: f[3], reverse=True)[:max(0, max_images - 1)]
        chosen = sorted(earlier, key=lambda f: f[1]) + [newest]
        if mode == "latest":
            chosen = [newest]

        key = (mode, tuple(f[0] for f in chosen))
        if self._cache and self._cache[0] == key:
            return self._cache[1]

        labels = ["now" if f is newest else f"{now - f[1]:.1f}s ago" for f in chosen]
        if mode == "mosaic" and len(chosen) > 1:
            images = [_encode(self._mosaic([f[2] for f in chosen], labels))]
            caption = ("The image is a time-ordered strip of camera frames, left to right: "
                       + ", ".join(labels) + ". The rightmost tile is the current view.")
        elif len(chosen) > 1:
            images = [_encode(f[2]) for f in chosen]
            caption = ("Camera frames in time order: " + ", ".join(labels)
                       + ". The last image is the current view.")
        else:
            images = [_encode(chosen[0][2])]
            caption = "The image is the current camera view."
        ctx = VisualContext(images, caption, [f[0] for f in chosen],
                            (time.perf_counter() - t0) * 1000)
        preview = newest[2].copy()
        preview.thumbnail((200, 150))
        ctx.preview_b64 = base64.b64encode(_encode(preview, 75)).decode()
        self._cache = (key, ctx)
        return ctx

    def _mosaic(self, imgs: list[Image.Image], labels: list[str]) -> Image.Image:
        global _LABEL_FONT
        h = min(384, max(i.height for i in imgs))
        tiles = [i.resize((round(i.width * h / i.height), h), Image.BILINEAR) for i in imgs]
        w = sum(t.width for t in tiles) + 6 * (len(tiles) - 1)
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        x = 0
        _LABEL_FONT = _LABEL_FONT or _font(20)
        draw = ImageDraw.Draw(canvas)
        for t, label in zip(tiles, labels):
            canvas.paste(t, (x, 0))
            box = draw.textbbox((x + 6, 6), label, font=_LABEL_FONT)
            draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(0, 0, 0))
            draw.text((x + 6, 6), label, fill=(255, 255, 0), font=_LABEL_FONT)
            x += t.width + 6
        max_w = self.max_side * 2
        if canvas.width > max_w:
            canvas = canvas.resize((max_w, round(h * max_w / canvas.width)), Image.BILINEAR)
        return canvas
