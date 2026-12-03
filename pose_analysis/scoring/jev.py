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
from pose_analysis.scoring.sequence import SAMPLE_COUNT, _sample_indices, frame_is_usable

LEGEND = (
    "64 evenly sampled frames from one trial. "
    "Coordinates are pose space: hip midpoint at the origin, y up, divided by torso length. "
    "A missing frame has no joint positions. "
    "Joints are left and right shoulder, elbow, wrist, hip, knee, and ankle."
)

HEADINGS = (
    "north",
    "northwest",
    "west",
    "southwest",
    "south",
    "southeast",
    "east",
    "northeast",
)

_JOINTS = (
    ("left_shoulder", LEFT_SHOULDER),
    ("right_shoulder", RIGHT_SHOULDER),
    ("left_elbow", LEFT_ELBOW),
    ("right_elbow", RIGHT_ELBOW),
    ("left_wrist", LEFT_WRIST),
    ("right_wrist", RIGHT_WRIST),
    ("left_hip", LEFT_HIP),
    ("right_hip", RIGHT_HIP),
    ("left_knee", LEFT_KNEE),
    ("right_knee", RIGHT_KNEE),
    ("left_ankle", LEFT_ANKLE),
    ("right_ankle", RIGHT_ANKLE),
)


def camera_heading(perspective: int | None) -> str:
    if perspective is None:
        return "unknown"
    if perspective not in range(len(HEADINGS)):
        raise ValueError(f"perspective must be 0-7, got {perspective}")
    return HEADINGS[perspective]


def _frame_object(frame) -> dict:
    if not frame_is_usable(frame.landmarks):
        return {"missing": True}
    posed = normalize_landmarks(frame.landmarks)
    return {name: {"x": posed[index].x, "y": posed[index].y} for name, index in _JOINTS}


def build_state(frames, perspective: int | None) -> dict:
    if not frames:
        raise ValueError("trial has no frames")
    sampled = [_frame_object(frames[index]) for index in _sample_indices(len(frames), SAMPLE_COUNT)]
    return {
        "legend": LEGEND,
        "camera_heading": camera_heading(perspective),
        "frames": sampled,
    }


INSTRUCTIONS = "Does the child do the following during this horizontal jump?"
FALSE_CRITERION = "The child does not do that."


def build_questions(criteria: tuple[str, str, str, str]) -> dict:
    return {
        f"criterion_{number}": {
            "type": "noul",
            "instructions": INSTRUCTIONS,
            "criteria": {"true": text, "false": FALSE_CRITERION},
        }
        for number, text in enumerate(criteria, start=1)
    }
