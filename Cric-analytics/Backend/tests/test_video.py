import cv2
import numpy as np
import pytest
from conftest import BATTER, BOWLER


def clip(tmp_path, frames=15):
    path = str(tmp_path / "c.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (400, 600))
    for _ in range(frames):
        out.write(np.full((600, 400, 3), 128, np.uint8))
    out.release()
    with open(path, "rb") as f:
        return f.read()


def post(client, data, name="c.mp4", player="bowler"):
    return client.post("/analyze/video", data={"player_type": player},
                       files={"file": (name, data, "video/mp4")})


@pytest.mark.parametrize("points,player,has_key", [
    (BOWLER, "bowler", True), (BATTER, "batsman", False)])
def test_series_and_key_frame(client, fake_pose, tmp_path, points, player, has_key):
    fake_pose(points)
    body = post(client, clip(tmp_path), player=player).json()
    assert body["success"] and len(body["series"]) == 15
    assert (body["key_frame"] is not None) is has_key


def test_bad_uploads(client, fake_pose, tmp_path):
    fake_pose(BOWLER)
    assert post(client, b"x", name="a.txt").json()["error"] == "UNSUPPORTED_FORMAT"
    assert post(client, b"junk").json()["error"] == "INVALID_VIDEO"
    fake_pose(None)
    assert post(client, clip(tmp_path)).json()["error"] == "NO_POSE"