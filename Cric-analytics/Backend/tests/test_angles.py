#Cric-analytics/Backend/tests/test_angles.py

import pytest
from geometry import joint_angle, line_tilt, torso_rotation, yaw_from_camera_plane


@pytest.mark.parametrize("p,q,expected", [
    ((100, 50), (200, 50), 0), ((200, 50), (100, 50), 0),       # order independent
    ((100, 100), (200, 0), 45), ((200, 0), (100, 100), 45),
    ((100, 100), (200, 200), -45),
    ((100, 0), (100, 90), 90), ((100, 90), (100, 0), 90),       # vertical is stable
])
def test_tilt(p, q, expected):
    assert line_tilt(p, q) == pytest.approx(expected)


def test_overlapping_points():
    assert line_tilt((5, 5), (5, 5)) is None
    assert joint_angle((1, 1), (1, 1), (2, 2)) is None


def test_yaw_front_and_side():
    assert yaw_from_camera_plane((1, 0, 0), (-1, 0, 0)) == pytest.approx(0)
    assert yaw_from_camera_plane((0, 0, -1), (0, 0, 1)) == pytest.approx(90)


def test_rotation():
    front = ((1, 0, 0), (-1, 0, 0))
    assert torso_rotation(*front, *front) == pytest.approx(0)
    assert torso_rotation((0, 0, -1), (0, 0, 1), *front) == pytest.approx(90)
