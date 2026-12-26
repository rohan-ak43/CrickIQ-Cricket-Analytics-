import pytest
import pose
from conftest import BATTER, BOWLER, features_for, image_bytes


def post(client, data=None, player="batsman"):
    return client.post("/analyze", data={"player_type": player},
                       files={"file": ("a.jpg", data or image_bytes(), "image/jpeg")})


@pytest.mark.parametrize("points,player", [(BATTER, "batsman"), (BOWLER, "batsman"), (BATTER, "bowler")])
def test_analyze_keeps_selection(client, fake_pose, points, player):
    fake_pose(points)
    body = post(client, player=player).json()
    assert body["success"] and body["selected_player_type"] == player
    assert body["analysis"]["player_type"] == player
    assert body["annotated_image"].startswith("data:image/jpeg;base64,")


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
    r = post(client)
    assert r.status_code == 503 and r.json()["error"] == "POSE_MODEL_UNAVAILABLE"


def test_request_errors(client):
    assert client.post("/analyze").json()["error"] == "MISSING_FILE"
    assert post(client, player="keeper").json()["error"] == "INVALID_PLAYER_TYPE"
    assert post(client, b"junk").json()["error"] == "INVALID_IMAGE"
