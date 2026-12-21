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
    perspectives: tuple[int | None, int | None]
    jump_total: int | None
    trial_times: tuple[tuple[float, float] | None, tuple[float, float] | None] = (None, None)
    participant_id: str | None = None


def label_row(
    video_name: str,
    assessor_marks: Sequence[Sequence[int | None]],
    trial_files: tuple[str | None, str | None] = (None, None),
    perspectives: tuple[int | None, int | None] = (None, None),
    trial_times: tuple[tuple[float, float] | None, tuple[float, float] | None] = (None, None),
    participant_id: str | None = None,
) -> JumpLabelRow:
    stored = tuple(tuple(marks) for marks in assessor_marks)
    for marks in stored:
        if len(marks) != 8:
            raise ValueError(f"expected 8 jump marks, got {len(marks)}")
    gold = []
    for index in range(8):
        values = [marks[index] for marks in stored if marks[index] is not None]
        gold.append(gold_mark(values))
    gold_tuple = tuple(gold)
    total = sum(gold_tuple) if all(mark is not None for mark in gold_tuple) else None
    for code in perspectives:
        if code is not None and code not in range(8):
            raise ValueError(f"perspective must be 0-7, got {code}")
    return JumpLabelRow(
        video_name=video_name,
        assessor_marks=stored,
        gold=gold_tuple,
        trial_files=trial_files,
        perspectives=perspectives,
        jump_total=total,
        trial_times=trial_times,
        participant_id=participant_id,
    )


def split_by_child(
    rows: Sequence[JumpLabelRow], holdout: set[str]
) -> tuple[tuple[JumpLabelRow, ...], tuple[JumpLabelRow, ...]]:
    if any(not row.participant_id or not row.participant_id.strip() for row in rows):
        raise ValueError('participant_id is required for every video')
    unknown = holdout - {row.participant_id for row in rows}
    if not holdout or unknown:
        raise ValueError(f'holdout participant IDs missing or unknown: {unknown}')
    train = tuple(row for row in rows if row.participant_id not in holdout)
    test = tuple(row for row in rows if row.participant_id in holdout)
    return train, test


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
    perspectives: dict[str, tuple[int | None, int | None]] = {}
    times: dict[str, tuple[tuple[float, float] | None, tuple[float, float] | None]] = {}
    participants: dict[str, str] = {}
    order: list[str] = []
    for raw in reader:
        name = raw["video_name"].strip()
        participant = (raw.get('participant_id') or '').strip()
        if participant:
            if name in participants and participants[name] != participant:
                raise ValueError(f'conflicting participant_id for {name}')
            participants[name] = participant
        if name not in grouped:
            order.append(name)
        grouped[name].append(tuple(_cell(raw.get(column)) for column in JUMP_COLUMNS))
        trial_files = (
            _filename(raw.get("trial_1_file")),
            _filename(raw.get("trial_2_file")),
        )
        if any(trial_files):
            files[name] = _merge(files.get(name, (None, None)), trial_files)
        headings = (
            _perspective(raw.get("trial_1_perspective")),
            _perspective(raw.get("trial_2_perspective")),
        )
        if any(code is not None for code in headings):
            perspectives[name] = _merge(perspectives.get(name, (None, None)), headings)
        windows = tuple(_window(raw.get(f'trial_{i}_start'), raw.get(f'trial_{i}_end')) for i in (1, 2))
        times[name] = _merge(times.get(name, (None, None)), windows)
    return tuple(
        label_row(
            name,
            grouped[name],
            files.get(name, (None, None)),
            perspectives.get(name, (None, None)),
            times.get(name, (None, None)),
            participants.get(name),
        )
        for name in order
    )


def _merge(old, new):
    for previous, current in zip(old, new):
        if previous is not None and current is not None and previous != current:
            raise ValueError('conflicting trial metadata')
    return tuple(current if current is not None else previous for previous, current in zip(old, new))


def _window(start, end):
    start, end = (value.strip() if value else '' for value in (start, end))
    if not start and not end:
        return None
    if not start or not end:
        raise ValueError('trial timing requires start and end')
    bounds = (float(start), float(end))
    if not (0 <= bounds[0] < bounds[1]):
        raise ValueError('invalid trial timing')
    return bounds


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


def _perspective(value: str | None) -> int | None:
    if value is None:
        return None
    stripped = value.strip()
    if stripped == "":
        return None
    return int(stripped)


def _filename(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
