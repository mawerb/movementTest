# Horizontal Jump CNN Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score one horizontal-jump trial from the locked child's landmarks with a local 1D CNN, and turn assessor marks into gold 0/1 labels.

**Architecture:** `score_trial(Action.HORIZONTAL_JUMP, frames)` loads `models/horizontal_jump_cnn.pt` if it exists, resamples the trial to a 25×64 tensor, and returns four criterion scores plus their sum. Assessor cells are averaged in a local map. Other TGMD skills are refused. Nothing is trained in this plan.

**Tech Stack:** Python 3.12, PyTorch CPU `torch==2.5.1`, existing `pose_analysis.features.normalize_landmarks`, pytest.

## Global Constraints

- Probability and gold averages become 1 only when strictly greater than 0.5. A value of 0.5 is 0.
- One `score_trial` call scores one trial and returns four marks in sheet order: preparation, arm swing, feet together, arms down on landing.
- `Jump_Total` is the sum of the eight gold marks (4 criteria × 2 trials), from 0 to 8. The spreadsheet's total column is ignored.
- A frame is usable only when both hips and both shoulders have visibility above 0.3.
- More than half the trial's frames missing returns `uncertain` with empty scores.
- Missing weights return `not_trained` and do not invent scores. This check happens before the missing-frame check.
- Both trials of one spreadsheet name, such as `01 Jump`, stay on the same side of a split.
- Weights stay on this machine at `models/horizontal_jump_cnn.pt`.
- Do not train on real rows. Do not add Skip, dribble, or kick.

---

### Task 1: Scoring entry

**Files:**
- Create: `pose_analysis/scoring/__init__.py`
- Create: `pose_analysis/scoring/actions.py`
- Create: `pose_analysis/scoring/route.py`
- Test: `tests/test_scoring_route.py`

**Interfaces:**
- Consumes: nothing
- Produces: `Action`, `TrialStatus`, `TrialScore`, `score_trial(action: Action, frames: Sequence[FrameRecord], weight_path: Path | None = None) -> TrialScore`

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path

import pytest

from pose_analysis.scoring.actions import Action, TrialStatus
from pose_analysis.scoring.route import score_trial


def test_horizontal_jump_without_weights_is_not_trained(tmp_path):
    result = score_trial(Action.HORIZONTAL_JUMP, [], weight_path=tmp_path / "missing.pt")
    assert result.status is TrialStatus.NOT_TRAINED
    assert result.scores is None
    assert result.probabilities is None
    assert result.trial_score is None


def test_other_actions_are_refused():
    with pytest.raises(ValueError, match="no scorer"):
        score_trial("skip", [])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_scoring_route.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'pose_analysis.scoring'`

- [ ] **Step 3: Write minimal implementation**

`pose_analysis/scoring/actions.py`

```python
from dataclasses import dataclass
from enum import Enum


class Action(Enum):
    HORIZONTAL_JUMP = "horizontal_jump"


class TrialStatus(Enum):
    SCORED = "scored"
    UNCERTAIN = "uncertain"
    NOT_TRAINED = "not_trained"


@dataclass(frozen=True)
class TrialScore:
    status: TrialStatus
    scores: tuple[int, int, int, int] | None
    probabilities: tuple[float, float, float, float] | None
    trial_score: int | None
```

`pose_analysis/scoring/route.py`

```python
from pathlib import Path

from pose_analysis.scoring.actions import Action, TrialScore, TrialStatus

WEIGHT_PATH = Path("models/horizontal_jump_cnn.pt")


def score_trial(action: Action, frames, weight_path: Path | None = None) -> TrialScore:
    if action is not Action.HORIZONTAL_JUMP:
        raise ValueError(f"no scorer for {action}")
    path = WEIGHT_PATH if weight_path is None else weight_path
    if not path.is_file():
        return TrialScore(
            status=TrialStatus.NOT_TRAINED,
            scores=None,
            probabilities=None,
            trial_score=None,
        )
    raise RuntimeError("weights exist but the jump network is not wired yet")
```

`pose_analysis/scoring/__init__.py`

```python
from pose_analysis.scoring.actions import Action, TrialScore, TrialStatus
from pose_analysis.scoring.route import score_trial

__all__ = ["Action", "TrialScore", "TrialStatus", "score_trial"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_scoring_route.py -q`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pose_analysis/scoring/__init__.py pose_analysis/scoring/actions.py pose_analysis/scoring/route.py tests/test_scoring_route.py
git commit -m "$(cat <<'EOF'
Add the horizontal-jump scoring entry.

Unknown actions are refused, and a missing weight file returns not_trained instead of invented scores.

EOF
)"
```

---

### Task 2: Assessor gold marks

**Files:**
- Create: `pose_analysis/scoring/labels.py`
- Test: `tests/test_scoring_labels.py`

**Interfaces:**
- Consumes: nothing from Task 1
- Produces:
  - `JUMP_COLUMNS: tuple[str, ...]` length 8, order `Jump_1_1, Jump_1_2, Jump_2_1, Jump_2_2, Jump_3_1, Jump_3_2, Jump_4_1, Jump_4_2`
  - `gold_mark(scores: Sequence[int]) -> int | None`
  - `JumpLabelRow` with fields `video_name: str`, `assessor_marks: tuple[tuple[int | None, ...], ...]`, `gold: tuple[int | None, ...]`, `trial_files: tuple[str | None, str | None]`, `jump_total: int | None`
  - `label_row(video_name: str, assessor_marks: Sequence[Sequence[int | None]], trial_files: tuple[str | None, str | None] = (None, None)) -> JumpLabelRow`
  - `trial_gold(row: JumpLabelRow, trial: int) -> tuple[int | None, int | None, int | None, int | None]`
  - `import_label_csv(text: str) -> tuple[JumpLabelRow, ...]`

- [ ] **Step 1: Write the failing test**

```python
from pose_analysis.scoring.labels import gold_mark, import_label_csv, label_row, trial_gold


def test_gold_mark_thresholds_the_assessor_average():
    assert gold_mark([1, 0]) == 0
    assert gold_mark([1, 1, 0]) == 1
    assert gold_mark([1]) == 1
    assert gold_mark([]) is None


def test_label_row_ignores_blank_cells_and_sums_eight_gold_marks():
    row = label_row(
        "01 Jump",
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, None, None, None, None, None, None],
        ],
    )
    assert row.gold[0] == 0
    assert row.gold[1] == 0
    assert row.gold[2] is None
    assert row.jump_total is None
    assert row.trial_files == (None, None)
    assert trial_gold(row, 1) == (0, None, None, None)
    assert trial_gold(row, 2)[0] == 0


def test_jump_total_is_the_sum_of_eight_gold_marks():
    row = label_row("02 Jump", [[1, 1, 0, 0, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1, 0, 0]])
    assert row.gold == (1, 1, 0, 0, 1, 1, 0, 0)
    assert row.jump_total == 4


def test_import_label_csv_groups_assessors_and_leaves_files_empty():
    text = """video_name,assessor,Jump_1_1,Jump_1_2,Jump_2_1,Jump_2_2,Jump_3_1,Jump_3_2,Jump_4_1,Jump_4_2,Jump_Total
01 Jump,Jacqlyn,0,0,0,0,0,0,0,0,0
01 Jump,Victor,0,1,0,0,0,0,0,0,1
"""
    rows = import_label_csv(text)
    assert len(rows) == 1
    assert rows[0].video_name == "01 Jump"
    assert rows[0].gold[1] == 0
    assert rows[0].trial_files == (None, None)
    assert rows[0].jump_total == 0


def test_import_label_csv_keeps_trial_filenames_when_present():
    text = """video_name,assessor,Jump_1_1,Jump_1_2,Jump_2_1,Jump_2_2,Jump_3_1,Jump_3_2,Jump_4_1,Jump_4_2,trial_1_file,trial_2_file
01 Jump,Jacqlyn,1,1,1,1,1,1,1,1,01_Jump-1.mp4,01_Jump-2.mp4
"""
    rows = import_label_csv(text)
    assert rows[0].trial_files == ("01_Jump-1.mp4", "01_Jump-2.mp4")
    assert rows[0].jump_total == 8
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_scoring_labels.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'pose_analysis.scoring.labels'`

- [ ] **Step 3: Write minimal implementation**

`pose_analysis/scoring/labels.py`

```python
from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from io import StringIO

JUMP_COLUMNS = (
    "Jump_1_1",
    "Jump_1_2",
    "Jump_2_1",
    "Jump_2_2",
    "Jump_3_1",
    "Jump_3_2",
    "Jump_4_1",
    "Jump_4_2",
)


def gold_mark(scores: Sequence[int]) -> int | None:
    if not scores:
        return None
    average = sum(scores) / len(scores)
    return 1 if average > 0.5 else 0


@dataclass(frozen=True)
class JumpLabelRow:
    video_name: str
    assessor_marks: tuple[tuple[int | None, ...], ...]
    gold: tuple[int | None, ...]
    trial_files: tuple[str | None, str | None]
    jump_total: int | None


def label_row(
    video_name: str,
    assessor_marks: Sequence[Sequence[int | None]],
    trial_files: tuple[str | None, str | None] = (None, None),
) -> JumpLabelRow:
    stored = tuple(tuple(marks) for marks in assessor_marks)
    for marks in stored:
        if len(marks) != 8:
            raise ValueError(f"expected 8 jump marks, got {len(marks)}")
    gold = []
    for index in range(8):
        given = [marks[index] for marks in stored if marks[index] is not None]
        gold.append(gold_mark(given))
    gold_tuple = tuple(gold)
    total = sum(gold_tuple) if all(mark is not None for mark in gold_tuple) else None
    return JumpLabelRow(
        video_name=video_name,
        assessor_marks=stored,
        gold=gold_tuple,
        trial_files=trial_files,
        jump_total=total,
    )


def trial_gold(
    row: JumpLabelRow, trial: int
) -> tuple[int | None, int | None, int | None, int | None]:
    if trial not in (1, 2):
        raise ValueError(f"trial must be 1 or 2, got {trial}")
    offset = trial - 1
    return (
        row.gold[offset],
        row.gold[2 + offset],
        row.gold[4 + offset],
        row.gold[6 + offset],
    )


def import_label_csv(text: str) -> tuple[JumpLabelRow, ...]:
    reader = csv.DictReader(StringIO(text))
    grouped: dict[str, list[tuple[int | None, ...]]] = defaultdict(list)
    files: dict[str, tuple[str | None, str | None]] = {}
    order: list[str] = []
    for raw in reader:
        name = raw["video_name"].strip()
        if name not in grouped:
            order.append(name)
        grouped[name].append(tuple(_cell(raw.get(column)) for column in JUMP_COLUMNS))
        trial_files = (
            _filename(raw.get("trial_1_file")),
            _filename(raw.get("trial_2_file")),
        )
        if any(trial_files):
            files[name] = trial_files
    return tuple(
        label_row(name, grouped[name], files.get(name, (None, None))) for name in order
    )


def _cell(value: str | None) -> int | None:
    if value is None:
        return None
    stripped = value.strip()
    if stripped == "":
        return None
    number = int(stripped)
    if number not in (0, 1):
        raise ValueError(f"jump mark must be 0 or 1, got {number}")
    return number


def _filename(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_scoring_labels.py -q`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pose_analysis/scoring/labels.py tests/test_scoring_labels.py
git commit -m "$(cat <<'EOF'
Turn assessor jump marks into gold 0/1 labels.

A cell becomes 1 only when the assessor average is above 0.5, and Jump_Total is the sum of the eight gold marks.

EOF
)"
```

---

### Task 3: Trial tensor

**Files:**
- Create: `pose_analysis/scoring/sequence.py`
- Test: `tests/test_scoring_sequence.py`

**Interfaces:**
- Consumes: `FrameRecord` from `pose_analysis.records`, `normalize_landmarks` from `pose_analysis.features`, `standing_pose` from `tests.poses`
- Produces:
  - `SAMPLE_COUNT = 64`
  - `frame_is_usable(landmarks) -> bool`
  - `missing_fraction(frames: Sequence[FrameRecord]) -> float`
  - `trial_tensor(frames: Sequence[FrameRecord]) -> np.ndarray` with shape `(25, 64)`

- [ ] **Step 1: Write the failing test**

```python
from pose_analysis.records import FrameRecord, Landmark, NUM_LANDMARKS
from pose_analysis.scoring.sequence import SAMPLE_COUNT, frame_is_usable, missing_fraction, trial_tensor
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


def test_trial_tensor_is_25_by_64_and_keeps_missing_frames():
    frames = _frames(4, {0})
    tensor = trial_tensor(frames)
    assert tensor.shape == (25, SAMPLE_COUNT)
    assert tensor[24, 0] == 1.0
    assert tensor[:24, 0].sum() == 0.0
    assert tensor[24, -1] == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_scoring_sequence.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'pose_analysis.scoring.sequence'`

- [ ] **Step 3: Write minimal implementation**

`pose_analysis/scoring/sequence.py`

```python
from __future__ import annotations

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
    return all(landmarks[index].visibility > _VISIBILITY for index in _REQUIRED)


def missing_fraction(frames: Sequence[FrameRecord]) -> float:
    if not frames:
        return 1.0
    missing = sum(1 for frame in frames if not frame_is_usable(frame.landmarks))
    return missing / len(frames)


def trial_tensor(frames: Sequence[FrameRecord]) -> np.ndarray:
    if not frames:
        raise ValueError("trial has no frames")
    rows = [_frame_row(frame.landmarks) for frame in frames]
    sampled = [rows[index] for index in _sample_indices(len(rows), SAMPLE_COUNT)]
    return np.stack(sampled, axis=1).astype(np.float32)


def _frame_row(landmarks: Sequence[Landmark]) -> np.ndarray:
    row = np.zeros(25, dtype=np.float32)
    if not frame_is_usable(landmarks):
        row[24] = 1.0
        return row
    posed = normalize_landmarks(landmarks)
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_scoring_sequence.py -q`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pose_analysis/scoring/sequence.py tests/test_scoring_sequence.py
git commit -m "$(cat <<'EOF'
Resample a jump trial into a 25 by 64 pose tensor.

Missing poses stay on the timeline as zeros with a missing flag so the CNN can see gaps.

EOF
)"
```

---

### Task 4: Jump network and decision

**Files:**
- Modify: `requirements.txt`
- Create: `pose_analysis/scoring/jump_net.py`
- Test: `tests/test_scoring_jump_net.py`

**Interfaces:**
- Consumes: nothing from earlier tasks except the 25-channel tensor shape from Task 3
- Produces:
  - `HorizontalJumpNet`
  - `decide(probabilities: Sequence[float]) -> tuple[int, int, int, int]`
  - `masked_bce(probabilities: torch.Tensor, gold: Sequence[int | None]) -> torch.Tensor`

- [ ] **Step 1: Write the failing test**

```python
import torch

from pose_analysis.scoring.jump_net import HorizontalJumpNet, decide, masked_bce


def test_decide_uses_a_strict_half_cutoff():
    assert decide([0.2, 0.5, 0.9, 0.51]) == (0, 0, 1, 1)


def test_network_returns_four_probabilities():
    net = HorizontalJumpNet()
    output = net(torch.zeros(2, 25, 64))
    assert output.shape == (2, 4)
    assert torch.all(output > 0.0)
    assert torch.all(output < 1.0)


def test_masked_bce_ignores_criteria_without_gold():
    probabilities = torch.tensor([0.9, 0.1, 0.8, 0.2])
    loss = masked_bce(probabilities, [1, None, 0, None])
    expected = torch.nn.functional.binary_cross_entropy(
        probabilities[[0, 2]], torch.tensor([1.0, 0.0])
    )
    assert torch.isclose(loss, expected)


def test_masked_bce_is_zero_when_no_criterion_has_gold():
    loss = masked_bce(torch.tensor([0.2, 0.3, 0.4, 0.6]), [None, None, None, None])
    assert float(loss) == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_scoring_jump_net.py -q`

Expected: FAIL with `ModuleNotFoundError` or `ModuleNotFoundError: No module named 'torch'`

- [ ] **Step 3: Write minimal implementation**

Add this line to `requirements.txt`:

```text
torch==2.5.1
```

Run: `.venv/bin/python -m pip install torch==2.5.1`

`pose_analysis/scoring/jump_net.py`

```python
from collections.abc import Sequence

import torch
from torch import nn


class HorizontalJumpNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(25, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(64, 4)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = self.conv(features).squeeze(-1)
        return torch.sigmoid(self.head(pooled))


def decide(probabilities: Sequence[float]) -> tuple[int, int, int, int]:
    if len(probabilities) != 4:
        raise ValueError(f"expected 4 probabilities, got {len(probabilities)}")
    scores = tuple(1 if probability > 0.5 else 0 for probability in probabilities)
    return scores  # type: ignore[return-value]


def masked_bce(probabilities: torch.Tensor, gold: Sequence[int | None]) -> torch.Tensor:
    if probabilities.shape[-1] != 4 or len(gold) != 4:
        raise ValueError("expected 4 criteria")
    indexes = [index for index, mark in enumerate(gold) if mark is not None]
    if not indexes:
        return probabilities.new_zeros(())
    chosen = probabilities[..., indexes]
    target = probabilities.new_tensor([float(gold[index]) for index in indexes])
    return torch.nn.functional.binary_cross_entropy(chosen, target)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_scoring_jump_net.py -q`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add requirements.txt pose_analysis/scoring/jump_net.py tests/test_scoring_jump_net.py
git commit -m "$(cat <<'EOF'
Add the local 1D CNN for horizontal-jump criteria.

Four probabilities are cut at 0.5, and criteria without a gold mark do not enter the loss.

EOF
)"
```

---

### Task 5: Child split

**Files:**
- Modify: `pose_analysis/scoring/labels.py`
- Test: `tests/test_scoring_labels.py`

**Interfaces:**
- Consumes: `JumpLabelRow`, `trial_gold` from Task 2
- Produces: `split_by_child(rows: Sequence[JumpLabelRow], holdout: set[str]) -> tuple[tuple[JumpLabelRow, ...], tuple[JumpLabelRow, ...]]`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_scoring_labels.py`:

```python
from pose_analysis.scoring.labels import split_by_child


def test_split_keeps_both_trials_of_a_child_together():
    first = label_row("01 Jump", [[1, 0, 1, 0, 1, 0, 1, 0]])
    second = label_row("02 Jump", [[0, 0, 0, 0, 0, 0, 0, 0]])
    train, test = split_by_child([first, second], {"01 Jump"})
    assert [row.video_name for row in test] == ["01 Jump"]
    assert [row.video_name for row in train] == ["02 Jump"]
    assert trial_gold(test[0], 1)[0] == 1
    assert trial_gold(test[0], 2)[0] == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_scoring_labels.py::test_split_keeps_both_trials_of_a_child_together -q`

Expected: FAIL with `ImportError: cannot import name 'split_by_child'`

- [ ] **Step 3: Write minimal implementation**

Add to `pose_analysis/scoring/labels.py`:

```python
def split_by_child(
    rows: Sequence[JumpLabelRow], holdout: set[str]
) -> tuple[tuple[JumpLabelRow, ...], tuple[JumpLabelRow, ...]]:
    train = tuple(row for row in rows if row.video_name not in holdout)
    test = tuple(row for row in rows if row.video_name in holdout)
    return train, test
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_scoring_labels.py -q`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pose_analysis/scoring/labels.py tests/test_scoring_labels.py
git commit -m "$(cat <<'EOF'
Keep both jump trials of one child on the same side of a split.

EOF
)"
```

---

### Task 6: Wire the trial scorer

**Files:**
- Modify: `pose_analysis/scoring/route.py`
- Modify: `.gitignore`
- Test: `tests/test_scoring_route.py`

**Interfaces:**
- Consumes: `TrialScore`, `TrialStatus`, `Action`, `missing_fraction`, `trial_tensor`, `HorizontalJumpNet`, `decide`, `WEIGHT_PATH`
- Produces: the finished `score_trial` used by later callers. A scored result has `status is TrialStatus.SCORED`, four integers, four probabilities, and `trial_score == sum(scores)`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_scoring_route.py`:

```python
import torch

from pose_analysis.records import FrameRecord, Landmark, NUM_LANDMARKS
from pose_analysis.scoring.jump_net import HorizontalJumpNet
from tests.poses import standing_pose


def _clip(count: int, missing_at: set[int]) -> list[FrameRecord]:
    blank = tuple(Landmark(0.0, 0.0, 0.0, 0.0) for _ in range(NUM_LANDMARKS))
    frames = []
    for index in range(count):
        pose = blank if index in missing_at else standing_pose()
        frames.append(FrameRecord("01 Jump", index, index / 30.0, pose))
    return frames


def _save_known_net(path):
    net = HorizontalJumpNet()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        net.head.bias.copy_(torch.tensor([0.0, 0.0, 2.0, -2.0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)


def test_too_many_missing_frames_are_uncertain(tmp_path):
    weights = tmp_path / "horizontal_jump_cnn.pt"
    _save_known_net(weights)
    result = score_trial(Action.HORIZONTAL_JUMP, _clip(4, {0, 1, 2}), weight_path=weights)
    assert result.status is TrialStatus.UNCERTAIN
    assert result.scores is None
    assert result.trial_score is None


def test_scored_trial_sums_the_four_marks(tmp_path):
    weights = tmp_path / "horizontal_jump_cnn.pt"
    _save_known_net(weights)
    result = score_trial(Action.HORIZONTAL_JUMP, _clip(4, set()), weight_path=weights)
    assert result.status is TrialStatus.SCORED
    assert result.scores == (0, 0, 1, 0)
    assert result.trial_score == 1
    assert result.probabilities is not None
    assert len(result.probabilities) == 4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_scoring_route.py::test_too_many_missing_frames_are_uncertain tests/test_scoring_route.py::test_scored_trial_sums_the_four_marks -q`

Expected: FAIL because `score_trial` raises `RuntimeError: weights exist but the jump network is not wired yet`

- [ ] **Step 3: Write minimal implementation**

Replace `pose_analysis/scoring/route.py` with:

```python
from pathlib import Path

import torch

from pose_analysis.scoring.actions import Action, TrialScore, TrialStatus
from pose_analysis.scoring.jump_net import HorizontalJumpNet, decide
from pose_analysis.scoring.sequence import missing_fraction, trial_tensor

WEIGHT_PATH = Path("models/horizontal_jump_cnn.pt")


def score_trial(action: Action, frames, weight_path: Path | None = None) -> TrialScore:
    if action is not Action.HORIZONTAL_JUMP:
        raise ValueError(f"no scorer for {action}")
    path = WEIGHT_PATH if weight_path is None else weight_path
    if not path.is_file():
        return _empty(TrialStatus.NOT_TRAINED)
    if missing_fraction(frames) > 0.5:
        return _empty(TrialStatus.UNCERTAIN)
    net = HorizontalJumpNet()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    features = torch.from_numpy(trial_tensor(frames)).unsqueeze(0)
    with torch.no_grad():
        probabilities = net(features).squeeze(0).tolist()
    scores = decide(probabilities)
    return TrialScore(
        status=TrialStatus.SCORED,
        scores=scores,
        probabilities=tuple(float(value) for value in probabilities),
        trial_score=sum(scores),
    )


def _empty(status: TrialStatus) -> TrialScore:
    return TrialScore(status=status, scores=None, probabilities=None, trial_score=None)
```

Add this line to `.gitignore`:

```text
models/*.pt
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_scoring_route.py tests/test_scoring_labels.py tests/test_scoring_sequence.py tests/test_scoring_jump_net.py -q`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pose_analysis/scoring/route.py tests/test_scoring_route.py .gitignore
git commit -m "$(cat <<'EOF'
Score a horizontal-jump trial from saved local weights.

A clip with too many missing poses stays uncertain, and the trial score is the sum of the four criterion marks.

EOF
)"
```

---

## Self-review

Spec coverage:

- `score_trial` entry and refused actions: Task 1 and Task 6
- Four scores, probabilities, trial sum 0–4: Task 4 `decide`, Task 6
- Eight-cell gold, `Jump_1_2` as criterion 1 trial 2: Task 2 `trial_gold`
- Average rule, blanks, empty cell, `Jump_Total`: Task 2
- CSV map with optional filenames: Task 2 `import_label_csv`
- Pose tensor 25×64 and missing flag: Task 3
- 1D CNN, sigmoid, cutoff, masked loss: Task 4
- Child split: Task 5
- `uncertain` and `not_trained`: Task 6 and Task 1
- Weights under `models/` and gitignored: Task 6
- Real spreadsheet import and training: not in this plan. The spec says training waits until a spreadsheet with linked files is imported. The CSV map is the local stand-in until that file arrives.

Placeholder scan: none. Type names match across tasks.
