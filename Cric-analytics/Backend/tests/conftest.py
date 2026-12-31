#Cric-analytics/Backend/tests/conftest.py

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pose  # noqa: E402

# Synthetic, normalised (x, y). Front-facing: the player's right is on the image left.
BATTER = {
    "nose": (.50, .18),
    "left_shoulder": (.60, .30), "right_shoulder": (.40, .30),
    "left_elbow": (.62, .42), "right_elbow": (.40, .43),
    "left_wrist": (.52, .52), "right_wrist": (.48, .51),
    "left_hip": (.56, .55), "right_hip": (.44, .55),
    "left_knee": (.60, .72), "right_knee": (.40, .72),
    "left_ankle": (.62, .90), "right_ankle": (.38, .90),
}
BOWLER = {
    **BATTER,
    "right_elbow": (.38, .18), "right_wrist": (.36, .06),
    "left_elbow": (.68, .36), "left_wrist": (.76, .42),
}


def landmarks(points, visibility=None):
    visibility = visibility or {}
    out = [SimpleNamespace(x=0, y=0, z=0, visibility=0) for _ in range(33)]
    for name, (x, y) in points.items():
        out[pose.LANDMARKS[name]] = SimpleNamespace(
            x=x, y=y, z=0, visibility=visibility.get(name, .99)
        )
    return out


def features_for(points, visibility=None):
    return pose.build_features(landmarks(points, visibility), None, 800, 800)


def image_bytes(fmt="JPEG", size=(400, 600), **kw):
    buf = io.BytesIO()
    Image.new("RGB", size, "gray").save(buf, fmt, **kw)
    return buf.getvalue()


class FakeLandmarker:
    def __init__(self, points):
        self.points = points

    def detect(self, _):
        found = [landmarks(self.points)] if self.points else []
        return SimpleNamespace(pose_landmarks=found, pose_world_landmarks=[])


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import main
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def fake_pose(monkeypatch):
    def use(points):
        monkeypatch.setattr(pose, "_landmarker", FakeLandmarker(points))
        # The fake ignores the image, so a second pass on a crop is meaningless.
        monkeypatch.setattr(pose, "_refine", lambda img, lms, world: (lms, world))
    return use
