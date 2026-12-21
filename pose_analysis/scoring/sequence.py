from __future__ import annotations

PREPROCESSING_VERSION = 3

from collections.abc import Sequence

import numpy as np

from pose_analysis.features import normalize_landmarks
from pose_analysis.landmarks import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from pose_analysis.records import FrameRecord, Landmark

SAMPLE_COUNT = 64
BODY_CHANNELS = 27
# 0 north, then northwest, west, southwest, south, southeast, east, northeast.
PERSPECTIVE_COUNT = 8
PERSPECTIVE_CHANNELS = 2
INPUT_CHANNELS = BODY_CHANNELS + PERSPECTIVE_CHANNELS
_VISIBILITY = 0.3
_BODY_JOINTS = (
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
)
_REQUIRED = (LEFT_HIP, RIGHT_HIP, LEFT_SHOULDER, RIGHT_SHOULDER)


def frame_is_usable(landmarks: Sequence[Landmark]) -> bool:
    return all(landmarks[index].visibility > _VISIBILITY for index in _BODY_JOINTS)


def missing_fraction(frames: Sequence[FrameRecord]) -> float:
    if not frames:
        return 1.0
    missing = sum(1 for frame in frames if not frame_is_usable(frame.landmarks))
    return missing / len(frames)


def perspective_channels(code: int) -> np.ndarray:
    if code not in range(PERSPECTIVE_COUNT):
        raise ValueError(f"perspective must be 0-7, got {code}")
    angle = code * np.pi / 4
    return np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)


def trial_tensor(frames: Sequence[FrameRecord], perspective: int | None = None) -> np.ndarray:
    if not frames:
        raise ValueError("trial has no frames")
    rows = [_frame_row(frame.landmarks) for frame in frames]
    sampled = [rows[index] for index in _sample_indices(len(rows), SAMPLE_COUNT)]
    body = np.stack(sampled, axis=1).astype(np.float32)
    heading = (
        np.zeros(PERSPECTIVE_CHANNELS, dtype=np.float32)
        if perspective is None
        else perspective_channels(perspective)
    )
    view = np.repeat(heading[:, None], SAMPLE_COUNT, axis=1)
    return np.concatenate([body, view], axis=0)


def _frame_row(landmarks: Sequence[Landmark]) -> np.ndarray:
    row = np.zeros(BODY_CHANNELS, dtype=np.float32)
    if not frame_is_usable(landmarks):
        row[24] = 1.0
        return row
    posed = normalize_landmarks(landmarks)
    row[25] = (landmarks[LEFT_HIP].x + landmarks[RIGHT_HIP].x) / 2
    row[26] = (landmarks[LEFT_HIP].y + landmarks[RIGHT_HIP].y) / 2
    cursor = 0
    for index in _BODY_JOINTS:
        row[cursor] = posed[index].x
        row[cursor + 1] = posed[index].y
        cursor += 2
    return row


def _sample_indices(length: int, count: int) -> list[int]:
    if length == 1:
        return [0] * count
    return [round(i * (length - 1) / (count - 1)) for i in range(count)]
