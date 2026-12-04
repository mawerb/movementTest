from pose_analysis.scoring.actions import Action

HORIZONTAL_JUMP_CRITERIA = (
    "Prior to takeoff both knees are flexed and arms are extended behind the back",
    "Arms extending forcefully forward and upward, reaching above the head",
    "Both feet come off the floor together and land together",
    "Both arms are forced downward during landing",
)

CRITERIA = {Action.HORIZONTAL_JUMP: HORIZONTAL_JUMP_CRITERIA}


def criteria_for(action: Action) -> tuple[str, str, str, str]:
    try:
        return CRITERIA[action]
    except KeyError as exc:
        raise ValueError(f"no criteria for {action}") from exc