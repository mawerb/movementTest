import json

import cv2
import pytest
import numpy as np

from pathlib import Path

from pose_analysis.records import FrameRecord, Landmark, NUM_LANDMARKS, write_jsonl
from tests.poses import standing_pose


def test_analyze_jsonl_prints_feedback(tmp_path, monkeypatch, capsys):
    from main import main

    monkeypatch.chdir(tmp_path)
    frames = [
        FrameRecord(
            video_id="clip",
            frame_index=i,
            timestamp=i / 30.0,
            landmarks=standing_pose(),
        )
        for i in range(20)
    ]
    landmark_dir = tmp_path / "data" / "landmarks" / "Jump" / "Jump-01"
    landmark_dir.mkdir(parents=True)
    write_jsonl(landmark_dir / "01_Jump-1.jsonl", frames)

    assert main(["analyze", "Jump/Jump-01", "01_Jump-1", "--window-size", "10", "--stride", "10"]) == 0
    output = capsys.readouterr().out.strip().splitlines()
    assert output
    assert '"movement"' in output[0]


def _write_video(path, frames: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (48, 32))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.zeros((32, 48, 3), dtype=np.uint8))
    writer.release()


def test_extract_names_landmarks_after_the_video(tmp_path, monkeypatch, capsys):
    from main import main

    monkeypatch.chdir(tmp_path)
    _write_video(tmp_path / "data" / "videos" / "Jump" / "Jump-01" / "01_Jump-1.avi")

    seen = {}

    def fake_records(path, video_id, model):
        seen["path"] = Path(path)
        seen["video_id"] = video_id
        return [
            FrameRecord(
                video_id=video_id,
                frame_index=0,
                timestamp=0.0,
                landmarks=standing_pose(),
            )
        ]

    monkeypatch.setattr("main._records_from_video", fake_records)
    assert main(["extract", "Jump/Jump-01", "01_Jump-1.avi"]) == 0
    assert Path(seen["path"]).resolve() == (
        tmp_path / "data" / "videos" / "Jump" / "Jump-01" / "01_Jump-1.avi"
    ).resolve()
    assert seen["video_id"] == "01_Jump-1"
    out = tmp_path / "data" / "landmarks" / "Jump" / "Jump-01" / "01_Jump-1.jsonl"
    assert out.exists()
    assert "01_Jump-1.jsonl" in capsys.readouterr().out


def test_overlay_pairs_video_and_landmarks_by_name(tmp_path, monkeypatch, capsys):
    from main import main

    monkeypatch.chdir(tmp_path)
    _write_video(tmp_path / "data" / "videos" / "Jump" / "Jump-01" / "01_Jump-1.avi")
    records = [
        FrameRecord(
            video_id="clip",
            frame_index=i,
            timestamp=i / 10.0,
            landmarks=tuple(Landmark(0.3, 0.3, 0.0, 1.0) for _ in range(NUM_LANDMARKS)),
        )
        for i in range(3)
    ]
    landmark_dir = tmp_path / "data" / "landmarks" / "Jump" / "Jump-01"
    landmark_dir.mkdir(parents=True)
    write_jsonl(landmark_dir / "01_Jump-1.jsonl", records)
    out = tmp_path / "overlay.avi"

    assert main(["overlay", "Jump/Jump-01", "01_Jump-1.avi", "--out", str(out)]) == 0
    assert out.exists()
    assert "wrote 3 overlay frames" in capsys.readouterr().out


def _write_jump_landmarks(tmp_path) -> None:
    frames = [
        FrameRecord("01 Jump", index, index / 30.0, standing_pose())
        for index in range(4)
    ]
    landmark_dir = tmp_path / "data" / "landmarks" / "Jump" / "Jump-01"
    landmark_dir.mkdir(parents=True)
    write_jsonl(landmark_dir / "01_Jump-1.jsonl", frames)


def test_score_defaults_to_the_cnn(tmp_path, monkeypatch, capsys):
    from main import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    _write_jump_landmarks(tmp_path)

    assert main(["score", "Jump/Jump-01", "01_Jump-1", "--trimmed-trial"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "not_trained"
    assert payload["scores"] is None
    assert payload["trial_score"] is None


def test_score_jev_posts_the_trial(tmp_path, monkeypatch, capsys):
    from main import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    _write_jump_landmarks(tmp_path)
    monkeypatch.setattr(
        "pose_analysis.scoring.jev.post_systemone",
        lambda body: {
            "answers": {
                "criterion_1": {"type": "noul", "noul": 0.2},
                "criterion_2": {"type": "noul", "noul": 0.5},
                "criterion_3": {"type": "noul", "noul": 0.8},
                "criterion_4": {"type": "noul", "noul": 0.9},
            }
        },
    )

    assert main(["score", "Jump/Jump-01", "01_Jump-1", "--trimmed-trial", "--scorer", "jev"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "scored"
    assert payload["scores"] == [0, 0, 1, 1]
    assert payload["trial_score"] == 2


def test_score_jev_requires_the_api_key(tmp_path, monkeypatch):
    from main import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    _write_jump_landmarks(tmp_path)

    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY is not set"):
        main(["score", "Jump/Jump-01", "01_Jump-1", "--trimmed-trial", "--scorer", "jev"])


def test_score_rejects_an_unknown_scorer(capsys):
    from main import main

    with pytest.raises(SystemExit):
        main(["score", "Jump/Jump-01", "01_Jump-1", "--scorer", "pose"])
    assert "choose from cnn, jev" in capsys.readouterr().err


def test_score_requires_explicit_trimmed_trial_confirmation(tmp_path, monkeypatch):
    from main import main
    monkeypatch.chdir(tmp_path)
    _write_jump_landmarks(tmp_path)
    with pytest.raises(SystemExit, match="trimmed"):
        main(["score", "Jump/Jump-01", "01_Jump-1"])


@pytest.mark.parametrize('scorer', ['cnn', 'jev'])
def test_score_passes_perspective_to_scorer(tmp_path, monkeypatch, scorer):
    from main import main
    from pose_analysis.scoring.actions import TrialScore, TrialStatus
    monkeypatch.chdir(tmp_path)
    _write_jump_landmarks(tmp_path)
    seen = {}
    def fake_score(action, frames, **kwargs):
        seen.update(kwargs)
        return TrialScore(status=TrialStatus.UNCERTAIN, scores=None, probabilities=None, trial_score=None)
    monkeypatch.setattr('main.score_trial', fake_score)
    assert main(['score', 'Jump/Jump-01', '01_Jump-1', '--trimmed-trial', '--scorer', scorer, '--perspective', '6']) == 0
    assert seen['perspective'] == 6


def test_score_rejects_invalid_perspective():
    from main import main
    with pytest.raises(SystemExit):
        main(['score', 'Jump/Jump-01', '01_Jump-1', '--trimmed-trial', '--perspective', '8'])
