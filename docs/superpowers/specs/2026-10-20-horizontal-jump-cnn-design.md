# Horizontal jump CNN

Local scorer for the TGMD-3 horizontal jump. One trial of the locked child’s landmarks goes in. Four criterion scores come out. Other TGMD skills are not part of this model.

## Entry

`score_trial(action, frames)` is the only scoring entry.

`action` is an enum. `Action.HORIZONTAL_JUMP` selects this network. Any other action is refused.

`frames` is one trial: the `FrameRecord` sequence already extracted for that clip. The child lock has already been applied.

## Trial result

One call returns:

- four criterion scores, each 0 or 1, in sheet order
- the probability behind each score
- the trial score, the sum of the four marks, from 0 to 4

Sheet order:

1. Before takeoff, both knees are flexed and both arms are extended behind the back.
2. The arms swing forward and up, reaching above the head.
3. Both feet leave the floor together and land together.
4. Both arms are forced downward during landing.

The TGMD skill score on the examiner sheet is both trials added together, from 0 to 8. That sum is `Jump_Total`. It is produced only after both trial clips have been scored. One call scores one trial.

Column names are `Jump_{criterion}_{trial}`. `Jump_1_2` is criterion 1 on trial 2.

Two non-score results exist:

- `uncertain`: more than half of the trial’s frames have no usable pose. The four scores are empty.
- `not_trained`: weights are not on disk yet. No 0/1 scores are invented.

A usable pose is one `normalize_landmarks` can place: both hips and both shoulders have visibility above 0.3. The all-zero missing pose stored by extract is not usable.

## Labels

The spreadsheet has one row per child, named like `01 Jump`. Each row holds both trials. Two assessor blocks use the same eight columns. The AI Score block is the same eight columns and is where this model’s output is written. It is not a training target.

The local map stores every assessor mark and the gold mark for each of the eight cells. The filename for each trial may be empty. A row with no file is kept and is not scored or trained on.

Gold for one cell is the average of the assessors who filled that cell. A blank is left out. If the average is greater than 0.5, the gold mark is 1. Otherwise it is 0. Two assessors who split 1 and 0 produce 0. If nobody scored the cell, it has no gold mark.

`Jump_Total` in the map is the sum of the eight gold marks. The total column in the spreadsheet is not averaged.

## Input tensor

Usable frames are converted with the existing pose-space transform: hip midpoint at the origin, y up, divided by torso length.

Each frame has 27 numbers:

- x and y for both shoulders, elbows, wrists, hips, knees, and ankles (24)
- 1 if the frame has no usable pose, otherwise 0
- cos and sin of the camera heading, constant across the trial

Heading codes are 0 north, 1 northwest, 2 west, 3 southwest, 4 south, 5 southeast, 6 east, 7 northeast. Each step is 45°. Code 7 sits next to code 0. A trial with no heading stores 0, 0, which is not one of the eight headings.

A missing frame stays on the timeline. Its 24 coordinates are 0. The trial is then sampled at 64 evenly spaced indices across the original frame count, so timing is unchanged. The tensor shape is 27 channels by 64 frames.

The label sheet may include `trial_1_perspective` and `trial_2_perspective`. Blank cells leave that trial’s heading unknown.

## Network

A local 1D CNN in PyTorch, run on CPU:

- three temporal convolutions, kernel size 5, channels 32, then 64, then 64, each followed by ReLU
- average pool over time
- a linear layer to 4 outputs
- sigmoid

A criterion probability greater than 0.5 becomes 1. Otherwise it becomes 0. The same cutoff is used for gold marks and for model decisions.

The loss is binary cross-entropy on criteria that have a gold mark. A criterion with no gold mark does not enter the loss.

Both trials of one child stay on the same side of a split. The child id is the spreadsheet name, such as `01 Jump`. Weights are stored on this machine under `models/`. Training does not run until the spreadsheet has been imported and at least one trial file is linked.

## Wiring

Landmarks remain at `data/landmarks/Jump/Jump-01/01_Jump-1.jsonl`, matching `data/videos/Jump/Jump-01/01_Jump-1.mp4`.

The importer, when the spreadsheet is provided, fills the local map. A later video-name column supplies the clip filename. Until that column exists, filename fields stay empty.

## Tests

Tests use a fixture table, not the spreadsheet file.

- averages: 1 and 0 become 0; 1 and 1 and 0 become 1; a blank is ignored; an empty cell has no gold mark
- a trial becomes 27 by 64, and a heading is repeated on the last two channels
- `HORIZONTAL_JUMP` reaches this network, and another action is refused
- a trial with more than half its frames missing returns `uncertain`
- a call with no weights returns `not_trained`
- the trial score is the sum of the four marks

## Out of scope

Skip, dribble, kick, and any other TGMD skill. A second model inside the jump scorer. Training on rows that have no video file. Using an external scoring service.
