import json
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
from pose_analysis.scoring.sequence import SAMPLE_COUNT, _sample_indices, frame_is_usable, missing_fraction

LEGEND = (
    "64 evenly sampled frames from one trial. "
    "Each frame is 24 numbers, x then y, for left_shoulder, right_shoulder, "
    "left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, "
    "left_knee, right_knee, left_ankle, right_ankle. "
    "Coordinates are pose space: hip midpoint at the origin, y up, divided by torso length. "
    "A missing frame is null."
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


def _frame_object(frame) -> list[float] | None:
    if not frame_is_usable(frame.landmarks):
        return None
    posed = normalize_landmarks(frame.landmarks)
    numbers = []
    for _name, index in _JOINTS:
        numbers.append(round(posed[index].x, 3))
        numbers.append(round(posed[index].y, 3))
    return numbers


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
        noul = answer.get("noul") if isinstance(answer, dict) else None
        if type(noul) not in (int, float):
            raise RuntimeError(f"Jev request failed: {key} noul is not a number")
        values.append(float(noul))
    return tuple(values)  # type: ignore[return-value]


def score_with_jev(action, frames, perspective: int | None = None) -> TrialScore:
    criteria = criteria_for(action)
    camera_heading(perspective)
    if missing_fraction(frames) > 0.5:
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
