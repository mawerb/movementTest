import io
import json
from email.message import Message
from urllib.error import HTTPError, URLError

import pytest

from pose_analysis.features import normalize_landmarks
from pose_analysis.landmarks import LEFT_SHOULDER, RIGHT_ANKLE
from pose_analysis.records import FrameRecord, Landmark, NUM_LANDMARKS
from pose_analysis.scoring.actions import Action, TrialStatus
from pose_analysis.scoring.criteria import criteria_for
from pose_analysis.scoring.jev import build_questions, build_state, post_systemone, score_with_jev
from pose_analysis.scoring.route import score_trial
from tests.poses import standing_pose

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
    assert "visibility" in state["legend"]
    assert state["joint_order"][0] == "left_shoulder"
    assert state["joint_order"][-1] == "right_ankle"
    assert len(state["frames"]) == 64
    frame = state["frames"][0]
    assert frame["joints"][0] == [round(posed[LEFT_SHOULDER].x, 3), round(posed[LEFT_SHOULDER].y, 3)]
    assert frame["joints"][11] == [round(posed[RIGHT_ANKLE].x, 3), round(posed[RIGHT_ANKLE].y, 3)]


def test_missing_frame_keeps_its_place():
    state = build_state(_clip(4, {0}), None)
    assert state["camera_heading"] == "unknown"
    assert state["frames"][0] is None
    assert len(state["frames"][-1]["joints"]) == 12


def test_full_trial_state_fits_the_question_context():
    state = build_state(_clip(80, set()), None)
    body = {
        "model": "jev-1.14.0",
        "state": state,
        "questions": build_questions(criteria_for(Action.HORIZONTAL_JUMP)),
    }
    raw = json.dumps(body, separators=(",", ":"))
    assert len(raw) < 40000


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


class _Body:
    def __init__(self, status: int, payload: bytes):
        self.status = status
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._payload


def _answers(values):
    return {
        "answers": {
            f"criterion_{index}": {"type": "noul", "noul": value}
            for index, value in enumerate(values, start=1)
        }
    }


def test_scored_trial_cuts_probabilities_at_one_half(monkeypatch):
    seen = {}

    def fake_post(body):
        seen["body"] = body
        return _answers((0.2, 0.5, 0.8, 0.9))

    monkeypatch.setattr("pose_analysis.scoring.jev.post_systemone", fake_post)
    result = score_with_jev(Action.HORIZONTAL_JUMP, _clip(1, set()), perspective=6)
    assert result.status is TrialStatus.SCORED
    assert result.scores == (0, 0, 1, 1)
    assert result.probabilities == (0.2, 0.5, 0.8, 0.9)
    assert result.trial_score == 2
    assert seen["body"]["model"] == "jev-1.14.0"
    assert seen["body"]["state"]["camera_heading"] == "east"
    assert len(seen["body"]["state"]["frames"]) == 64
    assert seen["body"]["questions"]["criterion_1"]["criteria"]["true"].startswith("Prior to takeoff")


def test_too_many_missing_frames_do_not_post(monkeypatch):
    def fake_post(body):
        raise AssertionError("posted")

    monkeypatch.setattr("pose_analysis.scoring.jev.post_systemone", fake_post)
    result = score_with_jev(Action.HORIZONTAL_JUMP, _clip(4, {0, 1, 2}))
    assert result.status is TrialStatus.UNCERTAIN
    assert result.scores is None
    assert result.probabilities is None
    assert result.trial_score is None


def test_empty_trial_is_uncertain(monkeypatch):
    def fake_post(body):
        raise AssertionError("posted")

    monkeypatch.setattr("pose_analysis.scoring.jev.post_systemone", fake_post)
    result = score_with_jev(Action.HORIZONTAL_JUMP, [])
    assert result.status is TrialStatus.UNCERTAIN


@pytest.mark.parametrize("visibility", [0.0, 0.3])
def test_one_hidden_joint_in_unsampled_frame_rejects_whole_trial(monkeypatch, visibility):
    from pose_analysis.scoring.sequence import _sample_indices

    frames = _clip(100, set())
    index = next(i for i in range(len(frames)) if i not in _sample_indices(len(frames), 64))
    frame = frames[index]
    pose = list(frame.landmarks)
    old = pose[RIGHT_ANKLE]
    pose[RIGHT_ANKLE] = Landmark(old.x, old.y, old.z, visibility)
    frames[index] = FrameRecord(frame.video_id, frame.frame_index, frame.timestamp, tuple(pose))
    monkeypatch.setattr("pose_analysis.scoring.jev.post_systemone", lambda body: pytest.fail("posted"))
    result = score_with_jev(Action.HORIZONTAL_JUMP, frames)
    assert result.status is TrialStatus.UNCERTAIN
    assert (result.scores, result.probabilities, result.trial_score) == (None, None, None)


def test_bad_perspective_is_refused_before_post(monkeypatch):
    def fake_post(body):
        raise AssertionError("posted")

    monkeypatch.setattr("pose_analysis.scoring.jev.post_systemone", fake_post)
    with pytest.raises(ValueError, match="0-7"):
        score_with_jev(Action.HORIZONTAL_JUMP, _clip(1, set()), perspective=8)


def test_missing_criteria_row_is_refused():
    with pytest.raises(ValueError, match="no criteria"):
        score_with_jev("skip", _clip(1, set()))


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY is not set"):
        post_systemone({"model": "jev-1.14.0"})


def test_blank_api_key_raises(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "   ")
    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY is not set"):
        post_systemone({"model": "jev-1.14.0"})


def test_post_sends_bearer_key_and_times_out_at_thirty_seconds(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    seen = {}

    def capture(req, timeout=0):
        seen["req"] = req
        seen["timeout"] = timeout
        return _Body(200, b"{}")

    monkeypatch.setattr("pose_analysis.scoring.jev.request.urlopen", capture)
    assert post_systemone({"model": "jev-1.14.0"}) == {}
    assert seen["timeout"] == 30
    assert seen["req"].full_url == "https://api.typesafe.ai/v1/systemone"
    assert seen["req"].get_header("Authorization") == "Bearer test-key"


def test_non_200_includes_status_and_caps_the_body(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setattr(
        "pose_analysis.scoring.jev.request.urlopen",
        lambda *args, **kwargs: _Body(500, b"x" * 600),
    )
    with pytest.raises(RuntimeError) as exc:
        post_systemone({"model": "jev-1.14.0"})
    assert str(exc.value) == "Jev request failed: 500 " + ("x" * 500)


def test_http_error_includes_status_and_caps_the_body(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")

    def raise_http_error(*args, **kwargs):
        raise HTTPError(
            "https://api.typesafe.ai/v1/systemone",
            500,
            "Internal Server Error",
            Message(),
            io.BytesIO(b"x" * 600),
        )

    monkeypatch.setattr("pose_analysis.scoring.jev.request.urlopen", raise_http_error)
    with pytest.raises(RuntimeError) as exc:
        post_systemone({"model": "jev-1.14.0"})
    assert str(exc.value) == "Jev request failed: 500 " + ("x" * 500)


def test_timeout_raises_runtime_error(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")

    def explode(*args, **kwargs):
        raise URLError("timed out")

    monkeypatch.setattr("pose_analysis.scoring.jev.request.urlopen", explode)
    with pytest.raises(RuntimeError, match="timed out"):
        post_systemone({"model": "jev-1.14.0"})


def test_stalled_response_read_raises_runtime_error(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")

    class StalledBody:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            raise TimeoutError("timed out")

    monkeypatch.setattr(
        "pose_analysis.scoring.jev.request.urlopen",
        lambda *args, **kwargs: StalledBody(),
    )
    with pytest.raises(RuntimeError, match="timed out"):
        post_systemone({"model": "jev-1.14.0"})


def test_non_json_body_raises(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setattr(
        "pose_analysis.scoring.jev.request.urlopen",
        lambda *args, **kwargs: _Body(200, b"not-json"),
    )
    with pytest.raises(RuntimeError, match="not JSON"):
        post_systemone({"model": "jev-1.14.0"})


def test_missing_probability_raises(monkeypatch):
    payload = _answers((0.2, 0.5, 0.8, 0.9))
    del payload["answers"]["criterion_4"]

    monkeypatch.setattr("pose_analysis.scoring.jev.post_systemone", lambda body: payload)
    with pytest.raises(RuntimeError, match="criterion_4"):
        score_with_jev(Action.HORIZONTAL_JUMP, _clip(1, set()))


def test_boolean_noul_is_refused(monkeypatch):
    monkeypatch.setattr(
        "pose_analysis.scoring.jev.post_systemone",
        lambda body: _answers((True, 0.5, 0.8, 0.9)),
    )
    with pytest.raises(RuntimeError, match="criterion_1"):
        score_with_jev(Action.HORIZONTAL_JUMP, _clip(1, set()))


def test_score_trial_jev_returns_the_same_marks(monkeypatch):
    monkeypatch.setattr(
        "pose_analysis.scoring.jev.post_systemone",
        lambda body: _answers((0.2, 0.5, 0.8, 0.9)),
    )
    result = score_trial(Action.HORIZONTAL_JUMP, _clip(1, set()), scorer="jev")
    assert result.status is TrialStatus.SCORED
    assert result.scores == (0, 0, 1, 1)
    assert result.trial_score == 2


def test_unknown_scorer_is_refused():
    with pytest.raises(ValueError, match="unknown scorer"):
        score_trial(Action.HORIZONTAL_JUMP, [], scorer="pose")


def test_default_scorer_stays_the_cnn(tmp_path):
    result = score_trial(Action.HORIZONTAL_JUMP, [], weight_path=tmp_path / "missing.pt")
    assert result.status is TrialStatus.NOT_TRAINED


def test_state_retains_translation_and_marks_hidden_joints():
    frames = _clip(2, set())
    pose = list(frames[1].landmarks)
    pose[RIGHT_ANKLE] = Landmark(0.9, 0.8, 0.0, 0.0)
    pose = tuple(Landmark(p.x + 0.1, p.y - 0.2, p.z, p.visibility) for p in pose)
    frames[1] = FrameRecord('01 Jump', 1, 1 / 30, pose)
    state = build_state(frames, None)
    assert state['frames'][-1]['joints'][11] is None
    assert state['frames'][0]['hip_center'] != state['frames'][-1]['hip_center']


@pytest.mark.parametrize('value', [-0.01, 1.01, float('nan'), float('inf'), float('-inf')])
def test_invalid_probability_is_rejected(value):
    from pose_analysis.scoring.jev import probabilities_from_response
    with pytest.raises(RuntimeError, match='criterion_1'):
        probabilities_from_response(_answers((value, 0.5, 0.8, 0.9)))


def test_wrong_answer_type_is_rejected():
    from pose_analysis.scoring.jev import probabilities_from_response
    payload = _answers((0.2, 0.5, 0.8, 0.9))
    payload['answers']['criterion_1']['type'] = 'choice'
    with pytest.raises(RuntimeError, match='criterion_1'):
        probabilities_from_response(payload)
