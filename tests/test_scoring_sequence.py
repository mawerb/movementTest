import numpy as np
import pytest

from pose_analysis.records import FrameRecord, Landmark, NUM_LANDMARKS
from pose_analysis.scoring.sequence import (
    SAMPLE_COUNT,
    frame_is_usable,
    missing_fraction,
    perspective_channels,
    trial_tensor,
)
from tests.poses import standing_pose


def _frames(count: int, missing_at: set[int]) -> list[FrameRecord]:
    blank = tuple(Landmark(0.0, 0.0, 0.0, 0.0) for _ in range(NUM_LANDMARKS))
    frames = []
    for index in range(count):
        pose = blank if index in missing_at else standing_pose()
        frames.append(FrameRecord("01 Jump", index, index / 30.0, pose))
    return frames


def test_zero_visibility_pose_is_not_usable():
    blank = tuple(Landmark(0.0, 0.0, 0.0, 0.0) for _ in range(NUM_LANDMARKS))
    assert frame_is_usable(blank) is False
    assert frame_is_usable(standing_pose()) is True


def test_missing_fraction_counts_unusable_frames():
    frames = _frames(4, {0, 1})
    assert missing_fraction(frames) == 0.5
    assert missing_fraction([]) == 1.0


def test_trial_tensor_is_27_by_64_and_keeps_missing_frames():
    frames = _frames(4, {0})
    tensor = trial_tensor(frames)
    assert tensor.shape == (29, SAMPLE_COUNT)
    assert tensor[24, 0] == 1.0
    assert tensor[:24, 0].sum() == 0.0
    assert tensor[24, -1] == 0.0
    assert np.all(tensor[27:] == 0.0)


def test_perspective_is_eight_headings_around_a_circle():
    north = perspective_channels(0)
    northeast = perspective_channels(7)
    south = perspective_channels(4)
    assert np.allclose(north, [1.0, 0.0])
    assert np.linalg.norm(north - northeast) < np.linalg.norm(north - south)
    with pytest.raises(ValueError):
        perspective_channels(8)


def test_trial_tensor_repeats_the_camera_heading_on_every_frame():
    tensor = trial_tensor(_frames(4, set()), perspective=0)
    assert np.allclose(tensor[27], 1.0)
    assert np.allclose(tensor[28], 0.0)


def test_invisible_limb_makes_frame_unusable():
    from pose_analysis.scoring.sequence import frame_is_usable
    from pose_analysis.landmarks import LEFT_WRIST
    from pose_analysis.records import Landmark
    from tests.poses import standing_pose
    points = list(standing_pose())
    points[LEFT_WRIST] = Landmark(0, 0, 0, 0)
    assert not frame_is_usable(points)


def test_trial_tensor_preserves_body_translation():
    frames = _frames(2, set())
    moved = tuple(Landmark(p.x + 0.1, p.y - 0.2, p.z, p.visibility) for p in frames[1].landmarks)
    frames[1] = FrameRecord('jump', 1, 1 / 30, moved)
    tensor = trial_tensor(frames)
    assert tensor.shape == (29, SAMPLE_COUNT)
    assert np.allclose(tensor[25:27, -1] - tensor[25:27, 0], [0.1, -0.2])
