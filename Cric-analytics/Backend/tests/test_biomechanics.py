#Cric-analytics\Backend\tests\test_biomechanics.py

from types import SimpleNamespace as NS

import pytest
import analysis_engine as ae
import pose
from conftest import BOWLER, features_for, landmarks

KEYS = ("shoulder_width_torso_ratio", "stance_width_torso_ratio",
        "head_offset_torso_ratio", "wrist_height_torso_ratio")


def test_resize_and_crop_keep_metrics():
    base = features_for(BOWLER)["body_metrics"]
    bigger = pose.build_features(landmarks(BOWLER), None, 1600, 1600)["body_metrics"]
    cropped = {n: ((x * 800 - 24) / 752, (y * 800 - 24) / 752) for n, (x, y) in BOWLER.items()}
    small = pose.build_features(landmarks(cropped), None, 752, 752)["body_metrics"]
    for k in KEYS:
        assert bigger[k] == pytest.approx(base[k], abs=0.02)
        assert small[k] == pytest.approx(base[k], abs=0.02)


@pytest.mark.parametrize("hand,front", [("right", "left"), ("left", "right")])
def test_front_leg_is_opposite_bowling_arm(hand, front):
    result = ae.analyze(features_for(BOWLER), "bowler", hand)
    assert any(o.startswith(f"Front ({front}) knee") for o in result["observations"])


def test_main_player_is_large_and_central():
    def box(x0, x1):
        return [NS(x=x0, y=.2), NS(x=x1, y=.9)]
    assert pose.choose_player([box(0, .1), box(.35, .65)]) == 1


def test_invalid_handedness(client):
    r = client.post("/analyze", data={"handedness": "both"},
                    files={"file": ("a.jpg", b"x", "image/jpeg")})
    assert r.json()["error"] == "INVALID_HANDEDNESS"