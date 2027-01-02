#Cric-analytics/Backend/tests/test_pose_detection.py

from pathlib import Path
import pytest
import pose
from conftest import BATTER, BOWLER, features_for, image_bytes

ASSETS_DIR = Path(__file__).parent / "assets"


def post(client, data=None, player="batsman"):
    return client.post(
        "/analyze",
        data={"player_type": player},
        files={"file": ("a.jpg", data or image_bytes(), "image/jpeg")},
    )


@pytest.mark.parametrize("points,player", [
    (BATTER, "batsman"), (BOWLER, "batsman"), (BOWLER, "bowler")
])
def test_analyze_keeps_selection(client, fake_pose, points, player):
    fake_pose(points)
    r = post(client, player=player)
    assert r.status_code == 200
    body = r.json()
    assert body["success"] and body["selected_player_type"] == player
    assert body["analysis"]["player_type"] == player
    assert body["analysis"]["model"] == "rule-based-v1"
    assert body["analysis"]["pro_comparison"] == "Not available yet"
    assert body["annotated_image"].startswith("data:image/jpeg;base64,")


def test_batter_as_bowler_returns_not_bowling_pose(client, fake_pose):
    fake_pose(BATTER)
    r = post(client, player="bowler")
    assert r.status_code == 422
    body = r.json()
    assert body["success"] is False
    assert body["error"] == "NOT_BOWLING_POSE"
    assert body["detail"] == body["message"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model"] == "rule-based-v1"
    assert body["mediapipe_model"] is True


def test_no_person(client, fake_pose):
    fake_pose(None)
    r = post(client)
    assert r.status_code == 422 and r.json()["error"] == "NO_POSE"


def test_low_confidence():
    with pytest.raises(pose.PoseNotDetected):
        features_for(BATTER, {"left_hip": .1})
    f = features_for(BATTER, {"left_wrist": .1})
    assert f["joint_angles_deg"]["left_elbow"] is None


@pytest.mark.parametrize("contents", [None, b"not a model"])
def test_model_missing_or_broken(client, monkeypatch, tmp_path, contents):
    path = tmp_path / "m.task"
    if contents:
        path.write_bytes(contents)
    monkeypatch.setattr(pose, "MODEL_PATH", path)
    monkeypatch.setattr(pose, "_landmarker", None)
    def broken(_options):
        raise RuntimeError("bad model")
    monkeypatch.setattr(pose.mp_vision.PoseLandmarker, "create_from_options", broken)
    r = post(client)
    assert r.status_code == 503 and r.json()["error"] == "POSE_MODEL_UNAVAILABLE"


def test_request_errors(client):
    assert client.post("/analyze").json()["error"] == "MISSING_FILE"
    assert post(client, player="keeper").json()["error"] == "INVALID_PLAYER_TYPE"
    assert post(client, b"junk").json()["error"] == "INVALID_IMAGE"


@pytest.mark.parametrize("filename", ["virat_test.jpg", "Dhoni_test.jpg", "Dhoni test 2.jpg"])
def test_real_batting_photos_no_bowling_mismatch(client, filename):
    photo_path = ASSETS_DIR / filename
    assert photo_path.is_file(), f"Missing asset: {photo_path}"
    r = client.post(
        "/analyze",
        data={"player_type": "batsman"},
        files={"file": (filename, photo_path.read_bytes(), "image/jpeg")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["success"] is True
    assert body["selected_player_type"] == "batsman"
    assert body["analysis"]["player_type"] == "batsman"
    assert body["detected_posture"] != "bowling_like"
    assert body["warning"] is None
    assert body["analysis"]["player_mismatch"] is False
    assert body["analysis"]["model"] == "rule-based-v1"
    assert body["analysis"]["pro_comparison"] == "Not available yet"
    assert body["annotated_image"].startswith("data:image/jpeg;base64,")
