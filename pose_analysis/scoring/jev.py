import json
import math
import os
from urllib import error, request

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
from pose_analysis.scoring.actions import TrialScore, TrialStatus
from pose_analysis.scoring.criteria import criteria_for
from pose_analysis.scoring.jump_net import decide
from pose_analysis.scoring.sequence import SAMPLE_COUNT, _sample_indices, frame_is_usable

LEGEND = (
    "64 evenly sampled trial frames. joints is an array ordered by joint_order, "
    "containing pose-space x,y: hip midpoint "
    "at origin, y up, scaled by torso length; null means visibility at or below 0.3. "
    "hip_center is the hip midpoint in normalized image coordinates, x right and y down. "
    "A null frame has no usable pose."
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


def _frame_object(frame) -> dict | None:
    if not all(frame.landmarks[index].visibility > 0.3 for index in
               (LEFT_HIP, RIGHT_HIP, LEFT_SHOULDER, RIGHT_SHOULDER)):
        return None
    posed = normalize_landmarks(frame.landmarks)
    left, right = frame.landmarks[LEFT_HIP], frame.landmarks[RIGHT_HIP]
    return {
        "hip_center": [round((left.x + right.x) / 2, 3), round((left.y + right.y) / 2, 3)],
        "joints": [
             [round(posed[index].x, 3), round(posed[index].y, 3)]
            if frame.landmarks[index].visibility > 0.3 else None
            for _, index in _JOINTS
        ],
    }


def build_state(frames, perspective: int | None) -> dict:
    if not frames:
        raise ValueError("trial has no frames")
    sampled = [_frame_object(frames[index]) for index in _sample_indices(len(frames), SAMPLE_COUNT)]
    return {
        "legend": LEGEND,
        "camera_heading": camera_heading(perspective),
        "joint_order": [name for name, _ in _JOINTS],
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


_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
_MODEL = "jev-1.14.0"
_KEYS = ("criterion_1", "criterion_2", "criterion_3", "criterion_4")


def post_systemone(body: dict) -> dict:
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("TYPESAFE_API_KEY is not set")
    req = request.Request(
        _ENDPOINT,
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=30) as response:
            status = response.status
            raw = response.read()
    except error.HTTPError as exc:
        excerpt = exc.read()[:500].decode("utf-8", errors="replace")
        raise RuntimeError(f"Jev request failed: {exc.code} {excerpt}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Jev request failed: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Jev request failed: {exc}") from exc
    if status != 200:
        excerpt = raw[:500].decode("utf-8", errors="replace")
        raise RuntimeError(f"Jev request failed: {status} {excerpt}")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Jev request failed: response was not JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Jev request failed: response was not JSON")
    return payload


def probabilities_from_response(payload: dict) -> tuple[float, float, float, float]:
    answers = payload.get("answers")
    if not isinstance(answers, dict):
        raise RuntimeError("Jev request failed: response was not JSON")
    values = []
    for key in _KEYS:
        answer = answers.get(key)
        if isinstance(answer, dict) and answer.get("type") != "noul":
            raise RuntimeError(f"Jev request failed: {key} answer type is not noul")
        noul = answer.get("noul") if isinstance(answer, dict) else None
        if type(noul) not in (int, float):
            raise RuntimeError(f"Jev request failed: {key} noul is not a number")
        if not 0 <= noul <= 1 or not math.isfinite(noul):
            raise RuntimeError(f"Jev request failed: {key} noul must be finite and between 0 and 1")
        values.append(float(noul))
    return tuple(values)  # type: ignore[return-value]


def score_with_jev(action, frames, perspective: int | None = None) -> TrialScore:
    criteria = criteria_for(action)
    camera_heading(perspective)
    if not frames or any(not frame_is_usable(frame.landmarks) for frame in frames):
        return TrialScore(status=TrialStatus.UNCERTAIN, scores=None, probabilities=None, trial_score=None)
    body = {
        "model": _MODEL,
        "state": build_state(frames, perspective),
        "questions": build_questions(criteria),
    }
    probabilities = probabilities_from_response(post_systemone(body))
    scores = decide(probabilities)
    return TrialScore(
        status=TrialStatus.SCORED,
        scores=scores,
        probabilities=probabilities,
        trial_score=sum(scores),
    )
