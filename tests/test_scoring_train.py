import numpy as np
import torch

from pose_analysis.records import FrameRecord, Landmark, NUM_LANDMARKS, write_jsonl
from pose_analysis.scoring.jump_net import HorizontalJumpNet, decide
from pose_analysis.scoring.labels import label_row
from pose_analysis.scoring.train import collect_examples, train_jump
from tests.poses import standing_pose


def _frames(count: int, missing_at: set[int]) -> list[FrameRecord]:
    blank = tuple(Landmark(0.0, 0.0, 0.0, 0.0) for _ in range(NUM_LANDMARKS))
    frames = []
    for index in range(count):
        pose = blank if index in missing_at else standing_pose()
        frames.append(FrameRecord("01 Jump", index, index / 30.0, pose))
    return frames


def test_collect_examples_copies_camera_perspective_onto_the_tensor(tmp_path):
    folder = tmp_path / "Jump" / "Jump-01"
    folder.mkdir(parents=True)
    write_jsonl(folder / "Jump-1.jsonl", _frames(4, set()))
    row = label_row(
        "01 Jump",
        [[1, 0, 1, 0, 0, 0, 0, 0]],
        ("Jump/Jump-01/Jump-1", None),
        perspectives=(0, None),
        trial_times=((0, 0.1), None),
    )
    examples, _skipped = collect_examples([row], tmp_path)
    assert np.allclose(examples[0].tensor[27], 1.0)
    assert np.allclose(examples[0].tensor[28], 0.0)


def test_collect_examples_skips_a_mostly_missing_trial(tmp_path):
    folder = tmp_path / "Jump" / "Jump-01"
    folder.mkdir(parents=True)
    write_jsonl(folder / "Jump-1.jsonl", _frames(4, set()))
    write_jsonl(folder / "Jump-2.jsonl", _frames(4, {0, 1, 2}))
    row = label_row(
        "01 Jump",
        [[1, 0, 1, 0, 0, 0, 0, 0]],
        ("Jump/Jump-01/Jump-1", "Jump/Jump-01/Jump-2"),
        trial_times=((0, 0.1), (0, 0.1)),
    )
    examples, skipped = collect_examples([row], tmp_path)
    assert [example.trial for example in examples] == [1]
    assert examples[0].gold == (1, 1, 0, 0)
    assert any("Jump-2" in line for line in skipped)


def test_train_jump_fits_one_repeated_label():
    tensor = np.zeros((29, 64), dtype=np.float32)
    state = train_jump([(tensor, (1, 0, 1, 0))] * 4, epochs=40, lr=0.05, seed=0)
    net = HorizontalJumpNet()
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        probabilities = net(torch.from_numpy(tensor).unsqueeze(0)).squeeze(0).tolist()
    assert decide(probabilities) == (1, 0, 1, 0)


def test_training_collection_requires_trial_timing(tmp_path):
    from pose_analysis.scoring.labels import label_row
    from pose_analysis.scoring.train import collect_examples
    row = label_row('child', [[1] * 8], trial_files=('clip', None))
    examples, skipped = collect_examples([row], tmp_path)
    assert not examples
    assert any('trial timing' in reason for reason in skipped)


def test_collection_rejects_window_beyond_recording(tmp_path):
    write_jsonl(tmp_path / "clip.jsonl", _frames(4, set()))
    row = label_row("child", [[1] * 8], trial_files=("clip", None), trial_times=((0, 1), None))
    examples, skipped = collect_examples([row], tmp_path)
    assert not examples
    assert any("outside recording" in reason for reason in skipped)
