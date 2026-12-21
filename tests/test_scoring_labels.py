from pose_analysis.scoring.labels import (
    gold_mark,
    import_label_csv,
    label_row,
    split_by_child,
    trial_gold,
)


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
    assert row.gold == (0, 0, 0, 0, 0, 0, 0, 0)
    assert row.jump_total == 0
    assert row.trial_files == (None, None)
    assert trial_gold(row, 1) == (0, 0, 0, 0)
    assert trial_gold(row, 2)[0] == 0


def test_label_row_gold_none_only_when_every_assessor_blank():
    row = label_row("03 Jump", [[1, None, 1, 1, 1, 1, 1, 1]])
    assert row.gold[1] is None
    assert row.jump_total is None
    lone = label_row("04 Jump", [[None, 1, None, None, None, None, None, None]])
    assert lone.gold[1] == 1
    assert lone.jump_total is None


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


def test_import_label_csv_reads_camera_perspective():
    text = """video_name,assessor,Jump_1_1,Jump_1_2,Jump_2_1,Jump_2_2,Jump_3_1,Jump_3_2,Jump_4_1,Jump_4_2,trial_1_perspective,trial_2_perspective
01 Jump,Jacqlyn,1,1,1,1,1,1,1,1,0,7
"""
    rows = import_label_csv(text)
    assert rows[0].perspectives == (0, 7)


def test_import_label_csv_keeps_trial_filenames_when_present():
    text = """video_name,assessor,Jump_1_1,Jump_1_2,Jump_2_1,Jump_2_2,Jump_3_1,Jump_3_2,Jump_4_1,Jump_4_2,trial_1_file,trial_2_file
01 Jump,Jacqlyn,1,1,1,1,1,1,1,1,01_Jump-1.mp4,01_Jump-2.mp4
"""
    rows = import_label_csv(text)
    assert rows[0].trial_files == ("01_Jump-1.mp4", "01_Jump-2.mp4")
    assert rows[0].jump_total == 8


def test_split_keeps_both_trials_of_a_child_together():
    first = label_row("01 Jump", [[1, 0, 1, 0, 1, 0, 1, 0]], participant_id="01 Jump")
    second = label_row("02 Jump", [[0, 0, 0, 0, 0, 0, 0, 0]], participant_id="02 Jump")
    train, test = split_by_child([first, second], {"01 Jump"})
    assert [row.video_name for row in test] == ["01 Jump"]
    assert [row.video_name for row in train] == ["02 Jump"]
    assert trial_gold(test[0], 1)[0] == 1
    assert trial_gold(test[0], 2)[0] == 0


def test_assessor_rows_merge_trial_metadata_individually():
    from pose_analysis.scoring.labels import import_label_csv
    rows = import_label_csv('video_name,trial_1_file,trial_2_file,trial_1_perspective,trial_2_perspective\nchild,first,,1,\nchild,,second,,2\n')
    assert rows[0].trial_files == ('first', 'second')
    assert rows[0].perspectives == (1, 2)


def test_split_groups_multiple_videos_by_participant():
    import pytest
    rows = import_label_csv('video_name,participant_id\na,child1\nb,child1\nc,child2\n')
    train, test = split_by_child(rows, {'child1'})
    assert [r.video_name for r in test] == ['a', 'b']
    assert [r.video_name for r in train] == ['c']
    with pytest.raises(ValueError, match='participant'):
        split_by_child(import_label_csv('video_name\na\n'), {'child1'})


def test_participant_conflicts_and_unknown_holdouts_are_rejected():
    import pytest
    with pytest.raises(ValueError, match='conflicting participant'):
        import_label_csv('video_name,participant_id\na,child1\na,child2\n')
    rows = import_label_csv('video_name,participant_id\na,child1\n')
    with pytest.raises(ValueError, match='holdout'):
        split_by_child(rows, {'child2'})
