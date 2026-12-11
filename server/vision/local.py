"""On-device answers for hand counts and clothing colour, without an image API call.

The detector models are downloaded explicitly by scripts/download_vision_models.py.
No network requests happen here. Uncertain detections return None so the VLM can
inspect the frame instead; an unavailable detector never invents an observation.
"""
from __future__ import annotations

import io
import logging
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger("vision.local")


def local_question(text: str) -> str | None:
    # questions about the past need the earlier frames, which only the VLM sees
    if re.search(r"\b(earlier|before|previous(ly)?|changed?|remember|last time|ago|at first|"
                 r"first time|were|was|did i|had|held)\b", text, re.I):
        return None
    if re.search(r"\bfingers?\b", text, re.I) and re.search(
            r"\b(how many|count|number|holding|showing|raised)\b", text, re.I):
        return "fingers"
    if re.search(r"\bcolou?r\b", text, re.I) and re.search(
            r"\b(shirt|t[\s-]?shirt|hoodie|sweater|jumper|wearing)\b", text, re.I):
        return "shirt_colour"
    return None


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u, v = a - b, c - b
    length = np.linalg.norm(u) * np.linalg.norm(v)
    if length < 1e-8:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(u, v) / length, -1, 1))))


def count_raised_fingers(points: np.ndarray) -> int:
    """Joint angles and wrist distance, independent of left/right or mirrored video."""
    points = np.asarray(points, dtype=float)
    wrist = points[0]
    raised = 0
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12),
                               (13, 14, 15, 16), (17, 18, 19, 20)):
        straight = _angle(points[mcp], points[pip], points[tip]) > 150
        extended = np.linalg.norm(points[tip] - wrist) > 1.1 * np.linalg.norm(points[pip] - wrist)
        raised += bool(straight and extended)
    palm = np.mean(points[[0, 5, 9, 13, 17]], axis=0)
    thumb_straight = _angle(points[1], points[2], points[4]) > 150
    thumb_out = np.linalg.norm(points[4] - palm) > 1.1 * np.linalg.norm(points[3] - palm)
    raised += bool(thumb_straight and thumb_out)
    return int(raised)


def dominant_colour(rgb: np.ndarray) -> str | None:
    """Describe a coherent colour region; abstain on small or highly mixed samples."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.size < 300:
        return None
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV"), dtype=float).reshape(-1, 3) / 255
    h, s, v = hsv.T
    labels = np.full(len(h), "red", dtype=object)
    for lo, hi, name in ((0.035, 0.10, "orange"), (0.10, 0.19, "yellow"),
                         (0.19, 0.46, "green"), (0.46, 0.54, "teal"),
                         (0.54, 0.72, "blue"), (0.72, 0.85, "purple"),
                         (0.85, 0.96, "pink")):
        labels[(h >= lo) & (h < hi)] = name
    labels[(h >= 0.025) & (h < 0.12) & (v < 0.65) & (s >= 0.3)] = "brown"
    labels[s < 0.10] = "grey"
    labels[(s < 0.10) & (v >= 0.74)] = "white"
    labels[v < 0.20] = "black"
    names, counts = np.unique(labels, return_counts=True)
    best = int(np.argmax(counts))
    return str(names[best]) if counts[best] / len(labels) >= 0.55 else None


def shirt_region(rgb: np.ndarray, landmarks) -> np.ndarray | None:
    """Sample inside detected shoulders/torso, not an arbitrary patch of background."""
    height, width = rgb.shape[:2]
    left, right = landmarks[11], landmarks[12]
    if min(left.visibility, right.visibility) < 0.65:
        return None
    shoulders = sorted((left, right), key=lambda p: p.x)
    x1, x2 = shoulders[0].x * width, shoulders[1].x * width
    span = x2 - x1
    if span < width * 0.12:
        return None
    shoulder_y = max(left.y, right.y) * height
    hips = [p for p in (landmarks[23], landmarks[24]) if p.visibility > 0.6 and p.y <= 1.05]
    torso = min(p.y * height for p in hips) - shoulder_y if hips else span * 1.25
    if torso < span * 0.4:
        return None
    top, bottom = int(shoulder_y + torso * 0.20), int(shoulder_y + torso * 0.62)
    xa, xb = max(0, int(x1 + span * 0.25)), min(width, int(x2 - span * 0.25))
    top, bottom = max(0, top), min(height, bottom)
    if bottom - top < 12 or xb - xa < 12:
        return None
    return rgb[top:bottom, xa:xb]


class LocalVision:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self._mp = None
        self._hands = self._pose = None
        self._loaded = False

    def warmup(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            import mediapipe as mp
            self._mp = mp
            options = mp.tasks.BaseOptions
            vision = mp.tasks.vision
            hand_path = self.model_dir / "hand_landmarker.task"
            pose_path = self.model_dir / "pose_landmarker_lite.task"
            if hand_path.is_file():
                self._hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                    base_options=options(model_asset_path=str(hand_path)), num_hands=2,
                    min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6))
            if pose_path.is_file():
                self._pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                    base_options=options(model_asset_path=str(pose_path)), num_poses=1,
                    min_pose_detection_confidence=0.6, min_pose_presence_confidence=0.6))
        except Exception as exc:
            log.warning("Local camera checks unavailable: %s", exc)

    def answer(self, text: str, jpeg: bytes) -> str | None:
        question = local_question(text)
        if not question:
            return None
        self.warmup()
        if self._mp is None:
            return None
        rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if question == "fingers" and self._hands is not None:
            result = self._hands.detect(image)
            if not result.hand_landmarks:
                return None
            total = sum(count_raised_fingers(np.array([(p.x * rgb.shape[1], p.y * rgb.shape[0])
                                                       for p in hand])) for hand in result.hand_landmarks)
            return f"You're holding up {total} finger{'s' if total != 1 else ''}."
        if question == "shirt_colour" and self._pose is not None:
            result = self._pose.detect(image)
            if result.pose_landmarks:
                region = shirt_region(rgb, result.pose_landmarks[0])
                colour = dominant_colour(region) if region is not None else None
                if colour:
                    return f"Your shirt looks {colour}."
        return None

    def close(self) -> None:
        for detector in (self._hands, self._pose):
            if detector is not None:
                detector.close()
