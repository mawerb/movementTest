import cv2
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
