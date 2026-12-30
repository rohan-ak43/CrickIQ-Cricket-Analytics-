#Cric-analytics/Backend/geometry.py

"""Pure geometry. Image coordinates: x grows right, y grows DOWN."""
import math
from typing import Optional


def joint_angle(a, b, c) -> Optional[float]:
    """Angle ABC in degrees (0-180), 2D or 3D. None if two points overlap."""
    ba = [p - q for p, q in zip(a, b)]
    bc = [p - q for p, q in zip(c, b)]
    mag = math.hypot(*ba) * math.hypot(*bc)
    if mag == 0:
        return None
    cos = sum(p * q for p, q in zip(ba, bc)) / mag
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def line_tilt(p, q, min_length: float = 1.0) -> Optional[float]:
    """Tilt of line pq from horizontal, in [-90, 90].

    Independent of point order, so a front-facing player (whose right side is
    on the image left) no longer reads as ~180. Positive means the end on the
    image right is higher. None if the points (nearly) overlap.
    """
    dx, dy = q[0] - p[0], q[1] - p[1]
    if math.hypot(dx, dy) < max(min_length, 1e-9):
        return None
    if dx < 0 or (dx == 0 and dy > 0):
        dx, dy = -dx, -dy
    return math.degrees(math.atan2(-dy, dx))


def yaw_from_camera_plane(left, right, min_length: float = 1e-6) -> Optional[float]:
    """Turn of a left-right body line out of the camera plane, using 3D (x,y,z).

    0 = square to the camera (front or back), 90 = side-on.
    None if the line has almost no horizontal extent.
    """
    dx, dz = right[0] - left[0], right[2] - left[2]
    if math.hypot(dx, dz) < min_length:
        return None
    return math.degrees(math.atan2(abs(dz), abs(dx)))


def torso_rotation(ls, rs, lh, rh, min_length: float = 1e-6) -> Optional[float]:
    """Shoulder-to-hip separation about the vertical axis, 0-180 degrees."""
    s = (rs[0] - ls[0], rs[2] - ls[2])
    h = (rh[0] - lh[0], rh[2] - lh[2])
    if math.hypot(*s) < min_length or math.hypot(*h) < min_length:
        return None
    cross = s[0] * h[1] - s[1] * h[0]
    dot = s[0] * h[0] + s[1] * h[1]
    return abs(math.degrees(math.atan2(cross, dot)))
