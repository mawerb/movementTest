from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from pose_analysis.records import read_jsonl
from pose_analysis.scoring.jump_net import HorizontalJumpNet, decide, masked_bce
from pose_analysis.scoring.labels import (
    JumpLabelRow,
    import_label_csv,
    split_by_child,
    trial_gold,
)
from pose_analysis.scoring.route import WEIGHT_PATH
from pose_analysis.scoring.sequence import PREPROCESSING_VERSION, missing_fraction, trial_tensor

LABELS_PATH = Path("data/labels/horizontal_jump.csv")
LANDMARKS_DIR = Path("data/landmarks")


@dataclass(frozen=True)
class JumpExample:
    video_name: str
    trial: int
    tensor: np.ndarray
    gold: tuple[int | None, int | None, int | None, int | None]


def collect_examples(
    rows: Sequence[JumpLabelRow], landmarks_dir: Path
) -> tuple[tuple[JumpExample, ...], tuple[str, ...]]:
    examples: list[JumpExample] = []
    skipped: list[str] = []
    for row in rows:
        for trial, filename in ((1, row.trial_files[0]), (2, row.trial_files[1])):
            label = f"{row.video_name} trial {trial}"
            gold = trial_gold(row, trial)
            if not filename:
                skipped.append(f"{label}: no file")
                continue
            if all(mark is None for mark in gold):
                skipped.append(f"{label}: no gold")
                continue
            window = row.trial_times[trial - 1]
            if window is None:
                skipped.append(f"{label}: no trial timing")
                continue
            path = landmarks_dir / f"{filename}.jsonl"
            if not path.is_file():
                skipped.append(f"{label}: landmarks not found: {path}")
                continue
            recording = read_jsonl(path)
            timestamps = [frame.timestamp for frame in recording]
            intervals = [b - a for a, b in zip(timestamps, timestamps[1:]) if b > a]
            tolerance = float(np.median(intervals)) if intervals else 0.0
            if not timestamps or window[0] < min(timestamps) - tolerance or window[1] > max(timestamps) + tolerance:
                skipped.append(f"{label} {filename}: trial window outside recording")
                continue
            frames = [frame for frame in recording if window[0] <= frame.timestamp <= window[1]]
            missing = missing_fraction(frames)
            if missing > 0.5:
                skipped.append(f"{label} {filename}: missing fraction {missing:.2f}")
                continue
            examples.append(
                JumpExample(
                    row.video_name,
                    trial,
                    trial_tensor(frames, row.perspectives[trial - 1]),
                    gold,
                )
            )
    return tuple(examples), tuple(skipped)


def train_jump(
    samples: Sequence[tuple[np.ndarray, tuple[int | None, int | None, int | None, int | None]]],
    epochs: int = 80,
    lr: float = 1e-3,
    seed: int = 0,
) -> dict:
    if not samples:
        raise ValueError("no trials to train")
    torch.manual_seed(seed)
    net = HorizontalJumpNet()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    features = torch.from_numpy(np.stack([tensor for tensor, _gold in samples])).float()
    golds = [gold for _tensor, gold in samples]
    net.train()
    for _epoch in range(epochs):
        optimizer.zero_grad()
        probabilities = net(features)
        loss = torch.stack(
            [masked_bce(probabilities[index], golds[index]) for index in range(len(golds))]
        ).mean()
        loss.backward()
        optimizer.step()
    return {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}


def criterion_matches(state: dict, examples: Sequence[JumpExample]) -> tuple[int, int]:
    net = _load(state)
    correct = 0
    total = 0
    with torch.no_grad():
        for example in examples:
            scores = _scores(net, example.tensor)
            for score, mark in zip(scores, example.gold, strict=True):
                if mark is None:
                    continue
                total += 1
                correct += int(score == mark)
    return correct, total


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='append', required=True, help='Participant ID reserved for evaluation; repeat for multiple participants')
    args = parser.parse_args(argv)
    holdout = set(args.holdout)
    rows = import_label_csv(LABELS_PATH.read_text())
    train_rows, test_rows = split_by_child(rows, holdout)
    train_examples, train_skipped = collect_examples(train_rows, LANDMARKS_DIR)
    test_examples, test_skipped = collect_examples(test_rows, LANDMARKS_DIR)
    for line in (*train_skipped, *test_skipped):
        print(f"skip {line}")
    state = train_jump([(example.tensor, example.gold) for example in train_examples])
    WEIGHT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"preprocessing_version": PREPROCESSING_VERSION, "state_dict": state}, WEIGHT_PATH)
    print(f"wrote {WEIGHT_PATH}")
    print(f"holdout: {', '.join(sorted(holdout))}")
    _report("train", state, train_examples)
    _report("test", state, test_examples)
    return 0


def _report(title: str, state: dict, examples: Sequence[JumpExample]) -> None:
    correct, total = criterion_matches(state, examples)
    baseline = sum(mark == 0 for example in examples for mark in example.gold if mark is not None)
    print(f"{title}: {correct}/{total} criterion marks, always-zero baseline {baseline}/{total}")
    net = _load(state)
    with torch.no_grad():
        for example in examples:
            scores = _scores(net, example.tensor)
            print(f"  {example.video_name} trial {example.trial}: pred {scores} gold {example.gold}")


def _load(state: dict) -> HorizontalJumpNet:
    net = HorizontalJumpNet()
    net.load_state_dict(state)
    net.eval()
    return net


def _scores(net: HorizontalJumpNet, tensor: np.ndarray) -> tuple[int, int, int, int]:
    probabilities = net(torch.from_numpy(tensor).unsqueeze(0)).squeeze(0).tolist()
    return decide(probabilities)


if __name__ == "__main__":
    raise SystemExit(main())
