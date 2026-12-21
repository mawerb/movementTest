# movementTest

Pose Landmarker pipeline for basketball movement detection and jumpshot form feedback.

## Setup

Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The lite Pose Landmarker model downloads automatically into `models/` on first run.

When two people are in frame, pose runs on each person and the shorter leg is kept. A later pose is dropped when its leg is more than 1.5 times the leg from the last time the chosen person changed.

This project pins `mediapipe==0.10.14`. Newer MediaPipe 1.x builds currently crash on this Mac during Pose Landmarker graph init.

## Live camera

```bash
python camera.py
```

Press `q` to quit. The overlay shows the current movement guess, jumpshot phase, and rule-based form issues when confidence is high enough.

## Offline video

Videos live in `data/videos/Jump/Jump-01/`. Extract writes `data/landmarks/Jump/Jump-01/<same name>.jsonl`.

```bash
python main.py extract Jump/Jump-01 01_Jump-1.mp4
python main.py analyze Jump/Jump-01 01_Jump-1
python main.py overlay Jump/Jump-01 01_Jump-1.mp4 --out clip_overlay.mp4
python main.py overlay Jump/Jump-01 01_Jump-1.mp4 --preview
```

## Horizontal jump scores

One call scores one extracted trial. The four marks are preparation, arm swing, feet together, and arms down on landing. `trial_score` is their sum, from 0 to 4. Both trials together are the sheet total, from 0 to 8.

```bash
python main.py score Jump/Jump-01 01_Jump-1 --trimmed-trial
python main.py score Jump/Jump-01 01_Jump-1 --trimmed-trial --scorer jev
```

`--trimmed-trial` confirms the input contains exactly one trimmed trial; it does not trim the input. `--scorer` is `cnn` by default. `jev` sends the trial to TypeSafe Jev (`jev-1.14.0`) and reads `TYPESAFE_API_KEY` from the environment. Export that variable before the Jev command. A missing key raises. The same four marks come back. The command prints one JSON object with `status`, `scores`, `probabilities`, and `trial_score`.

Pass `--perspective 0` through `--perspective 7` when the camera heading is known; omit it when unknown. The codes are north, northwest, west, southwest, south, southeast, east, and northeast, respectively.

Jev returns `uncertain` without sending a request if any trial frame lacks a visible shoulder, elbow, wrist, hip, knee, or ankle on either side (visibility must exceed 0.3). This checks every input frame, including frames not included in the sampled request.

```python
from pose_analysis.records import read_jsonl
from pose_analysis.scoring import Action, score_trial

frames = read_jsonl("data/landmarks/Jump/Jump-01/01_Jump-1.jsonl")
result = score_trial(Action.HORIZONTAL_JUMP, frames)
jev = score_trial(Action.HORIZONTAL_JUMP, frames, scorer="jev")
```

`result.scores` is four 0/1 marks. `result.probabilities` is the value behind each mark.

Weights are read from `models/horizontal_jump_cnn.pt`. Until that file is present, `result.status` is `not_trained` and the scores are empty. A trial with more than half its frames missing returns `uncertain`.

Gold marks come from the assessor sheet in `data/labels/horizontal_jump.csv`. Each cell is the average of the assessors who filled it, and a blank is left out. An average greater than 0.5 becomes 1. Otherwise it becomes 0. A cell nobody scored has no gold mark.

Before training, add `trial_1_start`, `trial_1_end`, `trial_2_start`, and `trial_2_end` columns to the label CSV. Values are seconds from the beginning of the corresponding video; each start and end must bound the labeled trial. The current sheet lacks these times, so training skips those trials until they are supplied. Checkpoints made before preprocessing version 3 must be retrained. The CNN uses image-normalized hip position to retain whole-body motion; camera movement can affect that signal.

Add a `participant_id` column identifying the same child across videos. Training requires an explicit holdout participant ID and keeps all videos from that participant together. It writes `models/horizontal_jump_cnn.pt`. A row with no clip, and a trial with more than half its frames missing, are left out. The loss uses only criteria that have a gold mark.

```bash
python -m pose_analysis.scoring.train --holdout PARTICIPANT_ID
```

## Tests

```bash
python -m pytest
```

Movement classification is a kinematic baseline until labeled videos exist. Jumpshot form checks are geometric: elbow under the wrist, stacked release, and landing balance.
