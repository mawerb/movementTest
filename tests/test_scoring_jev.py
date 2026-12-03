import pytest

from pose_analysis.features import normalize_landmarks
from pose_analysis.landmarks import LEFT_SHOULDER, RIGHT_ANKLE
from pose_analysis.records import FrameRecord, Landmark, NUM_LANDMARKS
from pose_analysis.scoring.actions import Action
from pose_analysis.scoring.criteria import criteria_for
from pose_analysis.scoring.jev import build_questions, build_state
from tests.poses import standing_pose

_JOINT_NAMES = {
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
}


def _clip(count: int, missing_at: set[int]) -> list[FrameRecord]:
    blank = tuple(Landmark(0.0, 0.0, 0.0, 0.0) for _ in range(NUM_LANDMARKS))
    frames = []
    for index in range(count):
        pose = blank if index in missing_at else standing_pose()
        frames.append(FrameRecord("01 Jump", index, index / 30.0, pose))
    return frames


def test_state_names_the_pose_space_joints():
    state = build_state(_clip(1, set()), 0)
    posed = normalize_landmarks(standing_pose())
    assert state["camera_heading"] == "north"
    assert state["legend"] == (
        "64 evenly sampled frames from one trial. "
        "Coordinates are pose space: hip midpoint at the origin, y up, divided by torso length. "
        "A missing frame has no joint positions. "
        "Joints are left and right shoulder, elbow, wrist, hip, knee, and ankle."
    )
    assert len(state["frames"]) == 64
    assert set(state["frames"][0]) == _JOINT_NAMES
    assert state["frames"][0]["left_shoulder"] == {
        "x": posed[LEFT_SHOULDER].x,
        "y": posed[LEFT_SHOULDER].y,
    }
    assert state["frames"][0]["right_ankle"] == {
        "x": posed[RIGHT_ANKLE].x,
        "y": posed[RIGHT_ANKLE].y,
    }


def test_missing_frame_keeps_its_place():
    state = build_state(_clip(4, {0}), None)
    assert state["camera_heading"] == "unknown"
    assert state["frames"][0] == {"missing": True}
    assert "left_shoulder" in state["frames"][-1]


def test_perspective_outside_zero_to_seven_is_refused():
    with pytest.raises(ValueError, match="0-7"):
        build_state(_clip(1, set()), 8)


def test_questions_use_the_jump_sentences():
    questions = build_questions(criteria_for(Action.HORIZONTAL_JUMP))
    assert list(questions) == ["criterion_1", "criterion_2", "criterion_3", "criterion_4"]
    first = questions["criterion_1"]
    assert first["type"] == "noul"
    assert first["instructions"] == "Does the child do the following during this horizontal jump?"
    assert first["criteria"]["true"] == (
        "Prior to takeoff both knees are flexed and arms are extended behind the back"
    )
    assert first["criteria"]["false"] == "The child does not do that."
    assert questions["criterion_2"]["criteria"]["true"] == (
        "Arms extending forcefully forward and upward, reaching above the head"
    )
    assert questions["criterion_3"]["criteria"]["true"] == (
        "Both feet come off the floor together and land together"
    )
    assert questions["criterion_4"]["criteria"]["true"] == (
        "Both arms are forced downward during landing"
    )
