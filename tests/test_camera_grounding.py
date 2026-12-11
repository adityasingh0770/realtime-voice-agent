"""Camera evidence, quota-safe local answers, and fresh-frame selection."""
import asyncio
import io
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from server.llm.budget import TokenBudget
from server.llm.mock import MockLLM
from server.vision.buffer import VisualBuffer
from server.vision.local import count_raised_fingers, dominant_colour, local_question, shirt_region
from tests.test_budget import CtxVision, _turn
from tests.test_pipeline import make_tm, wait_for


def jpeg(colour):
    out = io.BytesIO()
    Image.new("RGB", (160, 120), colour).save(out, "JPEG")
    return out.getvalue()


def test_current_frame_includes_subtle_changes_below_keyframe_threshold():
    buffer = VisualBuffer()
    buffer.add_keyframe(jpeg("blue"), 10.0, "first", 0.0)
    buffer.set_latest(jpeg("red"), 10.1, 0.001)
    context = buffer.select("latest", now=10.2)
    pixel = Image.open(io.BytesIO(context.images[0])).getpixel((80, 60))
    assert pixel[0] > 200 and pixel[2] < 30
    assert context.preview_b64 and context.frame_ids[0] < 0


def test_camera_disconnect_does_not_reuse_an_old_view():
    buffer = VisualBuffer()
    buffer.add_keyframe(jpeg("red"), 10.0, "first", 0.0)
    assert buffer.select(now=14.0) is None


@pytest.mark.parametrize("text,expected", [
    ("How many fingers am I holding up?", "fingers"),
    ("Count my raised fingers.", "fingers"),
    ("What color is my t-shirt?", "shirt_colour"),
    ("What colour am I wearing?", "shirt_colour"),
    ("What colour was my shirt before?", None),
    ("Why do people have fingers?", None),
    ("What colour is my mug?", None),
    # phrasings from live sessions
    ("How many fingers are there?", "fingers"),
    ("Okay. How many fingers am I holding up? Right now?", "fingers"),
    ("What COLOR is my tshirt", "shirt_colour"),
    ("Last time, how many fingers were there?", None),   # past: needs earlier frames (VLM)
    ("Last time, how many fingers I held up?", None),
])
def test_local_detector_only_handles_supported_current_questions(text, expected):
    assert local_question(text) == expected


@pytest.mark.parametrize("colour,expected", [("red", "red"), ("blue", "blue"),
                                               ("white", "white"), ("black", "black"),
                                               ("yellow", "yellow"), ("green", "green")])
def test_clothing_colour_classification(colour, expected):
    assert dominant_colour(np.array(Image.new("RGB", (30, 30), colour))) == expected


@pytest.mark.parametrize("rgb", [(187, 202, 225), (203, 214, 232)])
def test_light_blue_clothing_is_not_misclassified_as_white(rgb):
    assert dominant_colour(np.array(Image.new("RGB", (30, 30), rgb))) == "blue"


def test_clothing_colour_abstains_on_a_mixed_region():
    sample = np.zeros((30, 30, 3), dtype=np.uint8)
    sample[:, :10] = (255, 0, 0)
    sample[:, 10:20] = (0, 255, 0)
    sample[:, 20:] = (0, 0, 255)
    assert dominant_colour(sample) is None


def test_shirt_sample_is_inside_detected_torso_not_background():
    rgb = np.full((200, 200, 3), (255, 0, 0), dtype=np.uint8)
    rgb[90:155, 80:120] = (0, 0, 255)
    landmarks = [SimpleNamespace(x=0, y=0, visibility=0) for _ in range(33)]
    landmarks[11] = SimpleNamespace(x=.3, y=.3, visibility=.99)
    landmarks[12] = SimpleNamespace(x=.7, y=.3, visibility=.99)
    landmarks[23] = SimpleNamespace(x=.35, y=1, visibility=.99)
    landmarks[24] = SimpleNamespace(x=.65, y=1, visibility=.99)
    region = shirt_region(rgb, landmarks)
    assert dominant_colour(region) == "blue"
    landmarks[11].visibility = .1
    assert shirt_region(rgb, landmarks) is None


def skeleton(raised):
    points = np.zeros((21, 2))
    points[0] = (0, 4)
    points[1:5] = [(-1, 3), (-1.5, 2.5), (-.5, 2.5), (0, 2.5)]
    for index, x in enumerate((-1, 0, 1, 2)):
        mcp = 5 + 4 * index
        points[mcp:mcp + 4] = [(x, 2), (x, 1), (x, .5), (x, 0)] if index < raised \
            else [(x, 2), (x, 1), (x + .2, 1.5), (x + .2, 2.5)]
    return points


@pytest.mark.parametrize("raised", [0, 1, 2, 3, 4])
def test_finger_geometry_handles_mirrors_and_rotation(raised):
    points = skeleton(raised)
    assert count_raised_fingers(points) == raised
    assert count_raised_fingers(points * [-1, 1]) == raised
    assert count_raised_fingers(points @ np.array([[0, -1], [1, 0]])) == raised


def test_open_palm_includes_an_extended_thumb():
    points = skeleton(4)
    points[1:5] = [(-1, 3), (-2, 2.5), (-2.5, 2.25), (-3.5, 1.75)]
    assert count_raised_fingers(points) == 5


async def finish_turn(tm, out, text):
    task = asyncio.create_task(tm.loop())
    try:
        await _turn(tm, text)
        await wait_for(lambda: "turn_metrics" in out.types())
        return next(m for m in out.msgs if m["type"] == "turn_metrics")
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_local_camera_answer_works_after_cloud_daily_quota_exhaustion(tmp_path):
    llm = MockLLM(budget=TokenBudget(7000))
    llm.budget.on_daily_limit(600)
    tm, out = make_tm(tmp_path, llm=llm)

    class LocalCamera(CtxVision):
        async def select(self, since_ts, current_only=False):
            assert current_only is True
            return await super().select(since_ts, current_only)

        async def answer_local(self, text, image):
            return "You're holding up 3 fingers."

    tm.vision = LocalCamera()
    record = await finish_turn(tm, out, "How many fingers am I holding up?")
    assert record["response"] == "You're holding up 3 fingers."
    assert record["llm_model"] == "local-vision" and record["vision_used"]
    assert record["degraded"] is None and llm.requests == [] and out.audio_frames


@pytest.mark.asyncio
async def test_visual_question_with_no_fresh_frame_does_not_guess(tmp_path):
    tm, out = make_tm(tmp_path)
    record = await finish_turn(tm, out, "What colour is my shirt?")
    assert "fresh camera frame" in record["response"]
    assert tm.llm.requests == [] and record["degraded"] == "notice"
    assert tm.history == []


@pytest.mark.asyncio
async def test_uncertain_local_detector_preserves_image_for_vlm(tmp_path):
    tm, out = make_tm(tmp_path, llm=MockLLM(ttft_ms=1, tokens_per_s=5000))

    class UncertainCamera(CtxVision):
        async def answer_local(self, text, image):
            return None

    tm.vision = UncertainCamera()
    record = await finish_turn(tm, out, "What colour is my shirt?")
    assert tm.llm.requests == [1] and record["vision_used"]


@pytest.mark.asyncio
async def test_history_questions_keep_historical_context(tmp_path):
    tm, out = make_tm(tmp_path, llm=MockLLM(ttft_ms=1, tokens_per_s=5000))

    class HistoryCamera(CtxVision):
        async def select(self, since_ts, current_only=False):
            assert current_only is False
            return await super().select(since_ts, current_only)

    tm.vision = HistoryCamera()
    record = await finish_turn(tm, out, "What changed since before?")
    assert record["vision_used"]


@pytest.mark.asyncio
async def test_now_followup_rechecks_local_camera_instead_of_calling_cloud(tmp_path):
    tm, out = make_tm(tmp_path)
    seen = []

    class ChangingCamera(CtxVision):
        async def answer_local(self, text, image):
            seen.append(text)
            return f"You're holding up {len(seen) + 1} fingers."

    tm.vision = ChangingCamera()
    first = await finish_turn(tm, out, "How many fingers am I holding up?")
    out.msgs.clear()
    second = await finish_turn(tm, out, "And now?")
    assert first["response"] == "You're holding up 2 fingers."
    assert second["response"] == "You're holding up 3 fingers."
    assert "fingers" in seen[1] and tm.llm.requests == []
