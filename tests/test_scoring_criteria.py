import pytest

from pose_analysis.scoring.actions import Action
from pose_analysis.scoring.criteria import HORIZONTAL_JUMP_CRITERIA, criteria_for


def test_horizontal_jump_criteria_are_the_four_sentences():
    assert HORIZONTAL_JUMP_CRITERIA == (
        "Prior to takeoff both knees are flexed and arms are extended behind the back",
        "Arms extending forcefully forward and upward, reaching above the head",
        "Both feet come off the floor together and land together",
        "Both arms are forced downward during landing",
    )
    assert criteria_for(Action.HORIZONTAL_JUMP) == HORIZONTAL_JUMP_CRITERIA


def test_an_action_without_a_row_is_refused():
    with pytest.raises(ValueError, match="no criteria"):
        criteria_for("skip")