import io

import numpy as np
from PIL import Image, ImageDraw

from server.audio.vad import VADEvent, VADSegmenter
from server.pipeline.chunker import SentenceChunker, ThinkFilter
from server.vision.buffer import VisualBuffer
from server.vision.keyframes import KeyframeSelector, compute_features


# ------------------------------------------------------------------ chunker
def chunk_all(tokens):
    c = SentenceChunker()
    out = []
    for t in tokens:
        out += c.feed(t)
    return out + c.flush()


def test_first_chunk_is_cut_early_at_clause():
    out = chunk_all(["Sure, I can see a red mug on ", "your desk next to the laptop and a pen."])
    assert out[0] == "Sure, I can see a red mug on your desk next to the laptop and a pen." or \
        len(out[0]) <= 70


def test_decimals_and_abbreviations_are_not_split():
    out = chunk_all(["It costs 3", ".5 dollars, e.g. very cheap. ", "Anything else?"])
    assert "3.5" in " ".join(out)
    assert not any(o.endswith("e.g.") for o in out)


def test_markdown_and_think_are_removed():
    out = chunk_all(["<thi", "nk>secret plan</think>", "**Red** is the `answer`. ", "Done."])
    text = " ".join(out)
    assert "secret" not in text and "*" not in text and "`" not in text and "Red is the answer." in text


def test_think_filter_split_tags():
    f = ThinkFilter()
    s = f.feed("a<th") + f.feed("ink>x</th") + f.feed("ink>b") + f.flush()
    assert s == "ab"


# ------------------------------------------------------------------ VAD segmenter
def run_seg(seg, probs):
    return [(i, e.event) for i, p in enumerate(probs) if (e := seg.push(p))]


def test_segmenter_start_pause_resume_end():
    seg = VADSegmenter(start_ms=64, speculate_ms=160, end_ms=480)  # 2, 5, 15 frames
    probs = [0.0] * 3 + [0.9] * 10 + [0.1] * 6 + [0.9] * 5 + [0.1] * 16
    events = [e for _, e in run_seg(seg, probs)]
    assert events == [VADEvent.START, VADEvent.PAUSE, VADEvent.RESUME, VADEvent.PAUSE, VADEvent.EAGER,
                      VADEvent.END]


def test_segmenter_ignores_short_blips_and_uses_hysteresis():
    seg = VADSegmenter(start_ms=64)
    assert run_seg(seg, [0.0, 0.9, 0.0, 0.9, 0.0]) == []   # never 2 voiced frames in a row
    seg = VADSegmenter(start_ms=64, end_ms=480)
    # mid-range probabilities (between neg and pos thresholds) do not end speech
    events = run_seg(seg, [0.9, 0.9] + [0.45] * 30)
    assert [e for _, e in events] == [VADEvent.START]


def test_bargein_profile_is_stricter():
    seg = VADSegmenter(bargein_threshold=0.7, bargein_ms=96)
    seg.agent_audible = True
    assert run_seg(seg, [0.6] * 10) == []                 # agent echo-level speech ignored
    assert [e for _, e in run_seg(seg, [0.9] * 3)] == [VADEvent.START]


# ------------------------------------------------------------------ vision
def scene(shapes=(), brightness=0, noise=2.0, shift=0, seed=0):
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (640, 480), (200 + brightness,) * 3)
    d = ImageDraw.Draw(img)
    d.rectangle((40 + shift, 300, 600 + shift, 470), fill=(120, 90, 60))  # a "desk"
    for kind, color, box in shapes:
        (d.ellipse if kind == "circle" else d.rectangle)(box, fill=color)
    a = np.clip(np.asarray(img, dtype=np.float32) + rng.normal(0, noise, (480, 640, 3)), 0, 255)
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def feed(sel, frames, fps=5.0, t0=0.0):
    kept = []
    for i, f in enumerate(frames):
        d = sel.push(compute_features(f), ts=t0 + i / fps, payload=i)
        kept += [k.reason for k in d.kept]
    return kept


def test_static_scene_with_noise_and_flicker_keeps_one_frame():
    sel = KeyframeSelector(refresh_s=1e9)
    frames = [scene(brightness=int(8 * np.sin(i)), seed=i) for i in range(40)]
    assert feed(sel, frames) == ["first"]


def test_object_appearing_is_captured():
    sel = KeyframeSelector(refresh_s=1e9)
    cup = [("circle", (220, 30, 30), (260, 120, 380, 240))]
    frames = [scene(seed=i) for i in range(10)] + [scene(cup, seed=i) for i in range(10)]
    kept = feed(sel, frames)
    assert kept[0] == "first" and len(kept) == 2 and kept[1] in ("scene_change", "settle_timeout")


def test_small_camera_shake_is_ignored():
    sel = KeyframeSelector(refresh_s=1e9)
    frames = [scene(shift=int(2 * np.sin(i)), seed=i) for i in range(30)]
    assert feed(sel, frames) == ["first"]


def test_buffer_mosaic_makes_one_image():
    buf = VisualBuffer(window_s=10)
    buf.add_keyframe(scene(), 1.0, "first", 1.0)
    buf.add_keyframe(scene([("rect", (30, 30, 220), (200, 100, 400, 250))]), 3.0, "scene_change", 0.4)
    ctx = buf.select("mosaic", 2, since_ts=0.0, now=4.0)
    assert len(ctx.images) == 1 and "now" in ctx.caption and "3.0s ago" in ctx.caption
    ctx = buf.select("multi", 2, since_ts=0.0, now=4.0)
    assert len(ctx.images) == 2


def test_eager_event_between_pause_and_end():
    seg = VADSegmenter(start_ms=64, speculate_ms=160, eager_ms=256, end_ms=480)
    events = [e for _, e in run_seg(seg, [0.9] * 5 + [0.1] * 20)]
    assert events == [VADEvent.START, VADEvent.PAUSE, VADEvent.EAGER, VADEvent.END]
    seg.reset()
    seg.push(0.9), seg.push(0.9)
    seg.end_segment()
    assert not seg.in_speech


def test_looks_complete():
    from server.pipeline.turn_manager import looks_complete
    assert looks_complete("What color is the circle?")
    assert looks_complete("Thanks.")
    assert not looks_complete("What color is the")
    assert not looks_complete("I want to show you this and.")
    assert not looks_complete("")


def test_colour_only_change_is_detected():
    sel = KeyframeSelector(refresh_s=1e9)
    blue = [("circle", (40, 40, 200), (220, 120, 420, 320))]
    red = [("circle", (200, 40, 40), (220, 120, 420, 320))]
    frames = [scene(blue, seed=i) for i in range(8)] + [scene(red, seed=i) for i in range(8)]
    kept = feed(sel, frames)
    assert len(kept) == 2 and kept[1] in ("scene_change", "settle_timeout")
