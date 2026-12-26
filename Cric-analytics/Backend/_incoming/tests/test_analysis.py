import pytest
import analysis_engine as ae
from conftest import BATTER, BOWLER, features_for


def test_front_facing_batter():
    f = features_for(BATTER)
    assert f["body_metrics"]["shoulder_alignment_angle_deg"] == 0
    assert f["body_metrics"]["hip_alignment_angle_deg"] == 0
    assert ae.detect_posture(f) == "batting_like"


def test_side_on_batter_skips_width_measures():
    side = {**BATTER, "left_shoulder": (.51, .30), "right_shoulder": (.49, .30),
            "left_hip": (.51, .55), "right_hip": (.49, .55)}
    f = features_for(side)
    assert f["body_metrics"]["shoulder_alignment_angle_deg"] is None
    assert f["body_metrics"]["stance_to_shoulder_ratio"] is None
    assert ae.detect_posture(f) == "batting_like"


@pytest.mark.parametrize("points,selected,warned", [
    (BATTER, "batsman", False), (BATTER, "bowler", True),
    (BOWLER, "bowler", False), (BOWLER, "batsman", True)])
def test_selection_kept(points, selected, warned):
    f = features_for(points)
    assert ae.analyze(f, selected)["player_type"] == selected
    assert bool(ae.mismatch_warning(selected, ae.detect_posture(f))) is warned
