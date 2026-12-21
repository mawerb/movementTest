from __future__ import annotations

import argparse
import json
from pathlib import Path

from pose_analysis.extract import extract_frames
from pose_analysis.landmarker import MediaPipePoseLandmarker, ensure_model
from pose_analysis.overlay import preview_overlay_video, write_overlay_video
from pose_analysis.pipeline import analyze_frames
from pose_analysis.records import read_jsonl, write_jsonl
from pose_analysis.scoring import Action, score_trial
from pose_analysis.video import iter_rgb_frames, open_video
from pose_analysis.windows import sliding_windows

VIDEOS_DIR = Path("data/videos")
LANDMARKS_DIR = Path("data/landmarks")
_VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv")
_SCORING_ACTIONS = {"jump": Action.HORIZONTAL_JUMP}


def clip_stem(name: str) -> str:
    return Path(name).stem


def action_path(action: str) -> Path:
    path = Path(action)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise SystemExit(f"action must be a relative folder, such as Jump/Jump-01: {action}")
    return path


def landmark_path(action: str, name: str) -> Path:
    return LANDMARKS_DIR / action_path(action) / f"{clip_stem(name)}.jsonl"


def resolve_video(action: str, name: str) -> Path:
    folder = VIDEOS_DIR / action_path(action)
    path = Path(name)
    if path.is_file():
        return path
    named = folder / path.name
    if named.is_file():
        return named
    if not path.suffix:
        for suffix in _VIDEO_SUFFIXES:
            candidate = folder / f"{path.name}{suffix}"
            if candidate.is_file():
                return candidate
    raise SystemExit(f"video not found: {folder / path.name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract pose landmarks from video and analyze jumpshot form."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    extract_cmd = sub.add_parser("extract", help="Run Pose Landmarker on a video and save JSONL.")
    extract_cmd.add_argument("action", help="Relative folder under data/videos, such as Jump/Jump-01.")
    extract_cmd.add_argument("video", help="File name in data/videos/<action>, or a path to a video.")
    extract_cmd.add_argument("--model", choices=("lite", "full"), default="lite")

    analyze_cmd = sub.add_parser(
        "analyze", help="Analyze a video file or a previously extracted JSONL file."
    )
    analyze_cmd.add_argument("action", help="Relative folder under data/videos, such as Jump/Jump-01.")
    analyze_cmd.add_argument("source", help="Clip name, video, or JSONL path.")
    analyze_cmd.add_argument("--model", choices=("lite", "full"), default="lite")
    analyze_cmd.add_argument("--window-size", type=int, default=45)
    analyze_cmd.add_argument("--stride", type=int, default=15)

    overlay_cmd = sub.add_parser(
        "overlay",
        help="Replay a video with skeleton lines from a JSONL landmark file.",
    )
    overlay_cmd.add_argument("action", help="Relative folder under data/videos, such as Jump/Jump-01.")
    overlay_cmd.add_argument("video", help="File name in that folder. Landmarks use the same folders and file name.")
    overlay_cmd.add_argument("--out", help="Write an annotated video (e.g. overlay.mp4).")
    overlay_cmd.add_argument(
        "--preview",
        action="store_true",
        help="Show the overlay in a window (q to quit).",
    )
    overlay_cmd.add_argument(
        "--analyze",
        action="store_true",
        help="Also stamp movement/form text from the heuristic analyzer.",
    )
    overlay_cmd.add_argument("--window-size", type=int, default=45)
    overlay_cmd.add_argument("--stride", type=int, default=15)

    score_cmd = sub.add_parser("score", help="Score one extracted trial with the CNN or Jev.")
    score_cmd.add_argument("action", help="Relative folder under data/landmarks, such as Jump/Jump-01.")
    score_cmd.add_argument("source", help="Clip name or a JSONL path.")
    score_cmd.add_argument("--trimmed-trial", action="store_true", help="Confirm the input contains exactly one trimmed trial.")
    score_cmd.add_argument("--perspective", type=int, choices=range(8), help="Camera heading code 0–7; omit if unknown.")
    score_cmd.add_argument(
        "--scorer",
        choices=("cnn", "jev"),
        default="cnn",
        help="cnn reads local weights. jev reads TYPESAFE_API_KEY from the environment.",
    )

    args = parser.parse_args(argv)
    if args.command == "extract":
        return _extract(args)
    if args.command == "analyze":
        return _analyze(args)
    if args.command == "score":
        return _score(args)
    return _overlay(args)


def _extract(args) -> int:
    video = resolve_video(args.action, args.video)
    video_id = video.stem
    records = _records_from_video(video, video_id, args.model)
    out_path = landmark_path(args.action, video_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, records)
    print(f"wrote {len(records)} frames to {out_path}")
    return 0


def _analyze(args) -> int:
    source = Path(args.source)
    paired = landmark_path(args.action, source)
    if source.suffix.lower() == ".jsonl" and source.is_file():
        records = read_jsonl(source)
    elif paired.is_file():
        records = read_jsonl(paired)
    else:
        video = resolve_video(args.action, args.source)
        records = _records_from_video(video, video.stem, args.model)
    results = analyze_frames(records, window_size=args.window_size, stride=args.stride)
    if not results:
        print(json.dumps({"movement": "uncertain", "confidence": 0.0, "phase": None, "issues": []}))
        return 0
    for item in results:
        print(json.dumps(item.to_dict()))
    return 0


def scoring_action(folder: str) -> Action:
    name = action_path(folder).parts[0].lower()
    try:
        return _SCORING_ACTIONS[name]
    except KeyError as exc:
        raise SystemExit(f"no scorer for {folder}") from exc


def _trial_frames(action: str, source: str):
    direct = Path(source)
    if direct.suffix.lower() == ".jsonl" and direct.is_file():
        return read_jsonl(direct)
    path = landmark_path(action, source)
    if not path.is_file():
        raise SystemExit(f"landmarks not found: {path}")
    return read_jsonl(path)


def _score(args) -> int:
    if not args.trimmed_trial:
        raise SystemExit("score requires --trimmed-trial: input must contain exactly one trimmed trial")
    result = score_trial(
        scoring_action(args.action),
        _trial_frames(args.action, args.source),
        scorer=args.scorer,
        perspective=args.perspective,
    )
    print(
        json.dumps(
            {
                "status": result.status.value,
                "scores": None if result.scores is None else list(result.scores),
                "probabilities": None if result.probabilities is None else list(result.probabilities),
                "trial_score": result.trial_score,
            }
        )
    )
    return 0


def _overlay(args) -> int:
    if not args.out and not args.preview:
        raise SystemExit("overlay needs --out and/or --preview")
    video = resolve_video(args.action, args.video)
    landmarks = landmark_path(args.action, video.stem)
    if not landmarks.is_file():
        raise SystemExit(f"landmarks not found: {landmarks}")
    records = read_jsonl(landmarks)
    feedbacks = None
    if args.analyze:
        feedbacks = _feedbacks_per_frame(records, args.window_size, args.stride)
    if args.out:
        written = write_overlay_video(video, records, args.out, feedbacks)
        print(f"wrote {written} overlay frames to {args.out}")
    if args.preview:
        preview_overlay_video(video, records, feedbacks)
    return 0


def _feedbacks_per_frame(records, window_size: int, stride: int):
    results = analyze_frames(records, window_size=window_size, stride=stride)
    windows = sliding_windows(records, size=window_size, stride=stride)
    stamped = [None] * len(records)
    if not windows:
        if results:
            return list(results[:1]) * len(records)
        return stamped
    for window, feedback in zip(windows, results, strict=False):
        for frame in window:
            if 0 <= frame.frame_index < len(stamped):
                stamped[frame.frame_index] = feedback
    return stamped


def _records_from_video(path, video_id: str, model: str):
    model_path = ensure_model(model)
    capture, fps = open_video(path)
    with MediaPipePoseLandmarker(model_path) as landmarker:
        return extract_frames(iter_rgb_frames(capture), landmarker, video_id, fps)


if __name__ == "__main__":
    raise SystemExit(main())
