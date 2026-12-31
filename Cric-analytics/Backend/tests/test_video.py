from types import SimpleNamespace as NS

import cv2
import numpy as np

import bowler
from conftest import BATTER, BOWLER


def clip(tmp_path, frames=15):
    path = str(tmp_path / "c.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (400, 600))
    for _ in range(frames):
        out.write(np.full((600, 400, 3), 128, np.uint8))
    out.release()
    with open(path, "rb") as f:
        return f.read()


def post(client, data, name="c.mp4", player="batsman"):
    return client.post("/analyze/video", data={"player_type": player},
                       files={"file": (name, data, "video/mp4")})


class Array(np.ndarray):
    def cpu(self):
        return self

    def int(self):
        return self.astype(np.int64)


def fake_yolo():
    kp = np.zeros((17, 3))
    kp[:, 2] = 1
    kp[[5, 6], :2] = [200, 300]
    kp[[11, 12], :2] = [200, 400]
    kp[[15, 16], :2] = [200, 550]
    kp[9, :2] = [200, 180]   # raised wrist
    result = NS(boxes=NS(id=np.array([1]).view(Array)),
                keypoints=NS(data=kp[None].view(Array)))
    return NS(track=lambda *a, **k: [result])


def test_batting_series(client, fake_pose, tmp_path):
    fake_pose(BATTER)
    body = post(client, clip(tmp_path)).json()
    assert body["success"] and len(body["series"]) == 15
    assert body["key_frame"] is None


def test_bowling_picks_release(client, monkeypatch, tmp_path):
    monkeypatch.setattr(bowler, "load_model", fake_yolo)
    body = post(client, clip(tmp_path), player="bowler").json()
    assert body["success"] and body["event"] == "estimated_release"
    assert body["key_frame"] is not None and body["frames_with_pose"] == 15


def test_bad_uploads(client, fake_pose, tmp_path):
    fake_pose(BOWLER)
    assert post(client, b"x", name="a.txt").json()["error"] == "UNSUPPORTED_FORMAT"
    assert post(client, b"junk").json()["error"] == "INVALID_VIDEO"
    fake_pose(None)
    assert post(client, clip(tmp_path)).json()["error"] == "NO_POSE"