#Cric-analytics/Backend/tests/test_analysis.py

import pytest
import analysis_engine as ae
from conftest import BATTER, BOWLER, features_for
from analysis_engine import has_bowling_arm

def test_low_single_wrist_is_not_bowling():
    features = {
        "keypoints_px": {
            "left_shoulder": (100, 100),
            "right_shoulder": (140, 100),
            "left_wrist": (110, 220),
        },
        "wrist_separation_torso": None,
    }
    assert not has_bowling_arm(features)

def test_front_facing_batter():
    f = features_for(BATTER)
    assert f["body_metrics"]["shoulder_alignment_angle_deg"] == 0
    assert f["body_metrics"]["hip_alignment_angle_deg"] == 0
    assert ae.detect_posture(f) == "batting_like"


def test_side_on_batter_skips_width_measures():
    side = {
        **BATTER,
        "left_shoulder": (.51, .30), "right_shoulder": (.49, .30),
        "left_hip": (.51, .55), "right_hip": (.49, .55),
    }
    f = features_for(side)
    assert f["body_metrics"]["shoulder_alignment_angle_deg"] is None
    assert f["body_metrics"]["stance_to_shoulder_ratio"] is None
    assert ae.detect_posture(f) == "batting_like"


@pytest.mark.parametrize("points,selected,warned", [
    (BATTER, "batsman", False),
    (BATTER, "bowler", True),
    (BOWLER, "bowler", False),
    (BOWLER, "batsman", True),
])
def test_selection_kept(points, selected, warned):
    f = features_for(points)
    result = ae.analyze(f, selected)
    assert result["player_type"] == selected
    assert result["player_mismatch"] is warned
    assert bool(ae.mismatch_warning(selected, ae.detect_posture(f))) is warned
    assert result["model"] == "rule-based-v1"
    assert result["pro_comparison"] == "Not available yet"
    assert result["mismatch_confidence"] is None


def test_frontend_contract_and_no_invented_values():
    # Bent knees so all 3 batting heuristic checks pass
    bent = {
        **BATTER,
        "left_knee": (.65, .72), "right_knee": (.35, .72),
    }
    f = features_for(bent)
    result = ae.analyze(f, "batsman")
    expected_keys = {
        "player_type", "summary", "overall_score", "scores",
        "observations", "strengths", "weaknesses", "vulnerable_zones",
        "drills", "recommendations", "pro_comparison", "model",
        "disclaimer", "player_mismatch", "detected_as",
        "mismatch_confidence", "mismatch_warning",
    }
    assert expected_keys.issubset(result.keys())
    # All 3 synthetic batter checks pass -> score 100 and empty vulnerable_zones
    assert result["overall_score"] == 100
    assert result["vulnerable_zones"] == []
    assert result["drills"] == []
    assert result["weaknesses"] == []
    assert set(result["scores"].keys()) == {"stance", "balance", "knee_flex"}


def test_default_batter_flags_straight_legs_only():
    # BATTER fixture has 173.1 deg knees (> 170 deg heuristic)
    f = features_for(BATTER)
    result = ae.analyze(f, "batsman")
    assert result["overall_score"] == round(100 * 2 / 3)
    assert result["scores"] == {"stance": 100, "balance": 100, "knee_flex": 0}
    assert len(result["weaknesses"]) == 1
    assert result["weaknesses"][0]["joint"] == "left_knee"


def test_unmeasured_checks_produce_null_score_not_invented():
    # Minimal core landmarks only (no nose, no wrists, no knees, no ankles)
    minimal = {
        "left_shoulder": (.60, .30), "right_shoulder": (.40, .30),
        "left_hip": (.56, .55), "right_hip": (.44, .55),
    }
    f = features_for(minimal)
    result = ae.analyze(f, "batsman")
    assert result["overall_score"] is None
    assert result["scores"] == {}
    assert result["vulnerable_zones"] == []
    assert f["body_metrics"]["head_offset_torso_ratio"] is None
    assert f["body_metrics"]["stance_to_shoulder_ratio"] is None
    assert f["body_metrics"]["wrist_height_torso_ratio"] is None


def test_weaknesses_and_drills_are_structured_objects():
    narrow = {
        **BATTER,
        "left_ankle": (.51, .90), "right_ankle": (.49, .90),
    }
    f = features_for(narrow)
    result = ae.analyze(f, "batsman")
    assert len(result["weaknesses"]) == 1
    w = result["weaknesses"][0]
    assert {"title", "detail", "severity", "joint"}.issubset(w.keys())
    assert len(result["drills"]) == 1
    d = result["drills"][0]
    assert {"name", "description", "duration", "targets"}.issubset(d.keys())
    assert len(result["vulnerable_zones"]) == 1
    z = result["vulnerable_zones"][0]
    assert {"delivery", "reason", "risk"}.issubset(z.keys())
    assert result["overall_score"] == round(100 * 2 / 3)


def test_shoulder_and_hip_tilt_do_not_affect_posture():
    # Tilt shoulders and hips strongly without raising an arm or separating wrists
    tilted = {
        **BATTER,
        "left_shoulder": (.60, .40), "right_shoulder": (.40, .20),
        "left_hip": (.56, .62), "right_hip": (.44, .48),
    }
    f = features_for(tilted)
    assert ae.detect_posture(f) != "bowling_like"
