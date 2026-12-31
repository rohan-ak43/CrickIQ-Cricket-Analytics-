#Cric-analytics/Backend/pose.py

"""MediaPipe pose extraction, measurements and skeleton overlay."""
import logging
import math
import threading
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from types import SimpleNamespace

from geometry import joint_angle, line_tilt, torso_rotation, yaw_from_camera_plane

log = logging.getLogger("crickiq.pose")

MODEL_PATH = Path(__file__).parent / "models" / "pose_landmarker_full.task"
MIN_VISIBILITY = 0.5
GREEN = (92, 255, 74)  # BGR

LANDMARKS = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}

ANGLE_JOINTS = {}
for side in ("left", "right"):
    ANGLE_JOINTS[f"{side}_elbow"] = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")
    ANGLE_JOINTS[f"{side}_knee"] = (f"{side}_hip", f"{side}_knee", f"{side}_ankle")
    ANGLE_JOINTS[f"{side}_shoulder"] = (f"{side}_elbow", f"{side}_shoulder", f"{side}_hip")
    ANGLE_JOINTS[f"{side}_hip"] = (f"{side}_shoulder", f"{side}_hip", f"{side}_knee")

BONES = [
    ("nose", "left_shoulder"), ("nose", "right_shoulder"),
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
]
for s in ("left", "right"):
    BONES += [
        (f"{s}_shoulder", f"{s}_elbow"), (f"{s}_elbow", f"{s}_wrist"),
        (f"{s}_shoulder", f"{s}_hip"), (f"{s}_hip", f"{s}_knee"),
        (f"{s}_knee", f"{s}_ankle"),
    ]


class PoseUnavailable(Exception):
    """Model missing or MediaPipe failed to start."""


class PoseNotDetected(Exception):
    """No usable pose in the image."""


_landmarker = None
_lock = threading.Lock()


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        if not MODEL_PATH.is_file():
            log.error("Pose model not found at %s", MODEL_PATH)
            raise PoseUnavailable()
        try:
            _landmarker = mp_vision.PoseLandmarker.create_from_options(
                mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_poses=5,
                    min_pose_detection_confidence=0.4,
                    min_pose_presence_confidence=0.4,
                )
            )
        except Exception as exc:
            log.exception("MediaPipe initialisation failed")
            raise PoseUnavailable() from exc
    return _landmarker


def close_landmarker() -> None:
    """Close the shared MediaPipe landmarker cleanly on shutdown."""
    global _landmarker
    with _lock:
        if _landmarker is not None:
            try:
                _landmarker.close()
            except Exception:
                log.debug("Failed to close MediaPipe landmarker cleanly", exc_info=True)
            finally:
                _landmarker = None


def choose_player(poses) -> int:
    """Index of the main player: large and near the centre."""
    def score(lms):
        xs, ys = [p.x for p in lms], [p.y for p in lms]
        off = math.dist(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2), (.5, .5))
        return (max(xs) - min(xs)) * (max(ys) - min(ys)) / (1 + 2 * off)
    return max(range(len(poses)), key=lambda i: score(poses[i]))

def _detect(img_bgr):
    rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    with _lock:  # the landmarker is shared between request threads
        return _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))


def extract_pose(img_bgr: np.ndarray) -> dict:
    h, w = img_bgr.shape[:2]
    result = _detect(img_bgr)
    poses = result.pose_landmarks
    if not poses:
        # Retry with a border: some tightly framed players are only found this way.
        px, py = w // 4, h // 4
        result = _detect(cv2.copyMakeBorder(img_bgr, py, py, px, px, cv2.BORDER_CONSTANT))
        poses = [  # convert back to the original photo's coordinates
            [SimpleNamespace(x=(p.x * (w + 2 * px) - px) / w,
                             y=(p.y * (h + 2 * py) - py) / h,
                             visibility=p.visibility) for p in lms]
            for lms in result.pose_landmarks
        ]
    if not poses:
        raise PoseNotDetected("No person was detected. Use a clear photo of one player.")
    i = choose_player(poses)
    world = result.pose_world_landmarks[i] if result.pose_world_landmarks else None
    lms, world = _refine(img_bgr, poses[i], world)
    return build_features(lms, world, w, h)


def _refine(img_bgr, lms, world):
    """Detect again on a fixed-size square around the player, so that
    framing and photo resolution matter less."""
    h, w = img_bgr.shape[:2]
    seen = [p for p in lms if (p.visibility or 0) >= MIN_VISIBILITY]
    if len(seen) < 4:
        return lms, world
    xs, ys = [p.x * w for p in seen], [p.y * h for p in seen]
    side = int(1.4 * max(max(xs) - min(xs), max(ys) - min(ys)))
    if side < 40:
        return lms, world
    x0 = int((min(xs) + max(xs)) / 2 - side / 2)
    y0 = int((min(ys) + max(ys)) / 2 - side / 2)
    pad = side
    big = cv2.copyMakeBorder(img_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    crop = big[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    again = _detect(cv2.resize(crop, (640, 640), interpolation=cv2.INTER_AREA))
    if not again.pose_landmarks:
        return lms, world
    j = choose_player(again.pose_landmarks)
    mapped = [SimpleNamespace(x=(p.x * side + x0) / w, y=(p.y * side + y0) / h,
                              visibility=p.visibility) for p in again.pose_landmarks[j]]
    return mapped, again.pose_world_landmarks[j] if again.pose_world_landmarks else world


def build_features(lms, world, w: int, h: int) -> dict:
    """Turn landmarks into measurements. Unreliable values are None."""
    pts = {}
    for name, i in LANDMARKS.items():
        lm = lms[i]
        visible = (lm.visibility or 0) >= MIN_VISIBILITY
        if visible and -0.02 <= lm.x <= 1.02 and -0.02 <= lm.y <= 1.02:
            pts[name] = (int(round(lm.x * w)), int(round(lm.y * h)))

    core = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    if any(n not in pts for n in core):
        raise PoseNotDetected("Both shoulders and hips must be clearly visible.")

    def have(*names):
        return all(n in pts for n in names)

    def mid(a, b):
        return ((pts[a][0] + pts[b][0]) / 2, (pts[a][1] + pts[b][1]) / 2)

    def rounded(v, n=1):
        return None if v is None else round(v, n)

    shoulder_mid, hip_mid = mid(*core[:2]), mid(*core[2:])
    torso = math.dist(shoulder_mid, hip_mid)
    if torso < 20:
        raise PoseNotDetected("The player is too small or folded to measure. Use a closer photo.")

    xyz = (
        {n: (world[i].x, world[i].y, world[i].z) for n, i in LANDMARKS.items()}
        if world else None
    )
    src = xyz or pts  # 3D when available; visibility is still gated by pts
    angles = {
        name: rounded(joint_angle(src[a], src[b], src[c])) if have(a, b, c) else None
        for name, (a, b, c) in ANGLE_JOINTS.items()
    }

    # Lines much shorter than the torso are mostly landmark noise.
    min_line = 0.2 * torso
    shoulder_yaw = hip_yaw = rotation = None
    if xyz:
        shoulder_yaw = yaw_from_camera_plane(xyz["left_shoulder"], xyz["right_shoulder"])
        hip_yaw = yaw_from_camera_plane(xyz["left_hip"], xyz["right_hip"])
        rotation = torso_rotation(*(xyz[n] for n in core))

    shoulder_w = abs(pts["right_shoulder"][0] - pts["left_shoulder"][0])
    stance_w = (
        abs(pts["right_ankle"][0] - pts["left_ankle"][0])
        if have("left_ankle", "right_ankle") else None
    )
    ratio = None
    if stance_w is not None and shoulder_w >= 0.35 * torso:  # not meaningful side-on
        ratio = stance_w / shoulder_w
    wrists = [pts[n][1] for n in ("left_wrist", "right_wrist") if n in pts]
    head = (pts["nose"][0] - hip_mid[0]) / torso if "nose" in pts else None

    metrics = {
        "shoulder_width_torso_ratio": rounded(shoulder_w / torso, 3),
        "stance_width_torso_ratio": None if stance_w is None else round(stance_w / torso, 3),
        "stance_to_shoulder_ratio": rounded(ratio, 3),
        "head_offset_torso_ratio": rounded(head, 3),
        "wrist_height_torso_ratio": rounded((hip_mid[1] - min(wrists)) / torso, 3) if wrists else None,
        "shoulder_alignment_angle_deg": rounded(
            line_tilt(pts["left_shoulder"], pts["right_shoulder"], min_line)),
        "hip_alignment_angle_deg": rounded(
            line_tilt(pts["left_hip"], pts["right_hip"], min_line)),
        "torso_lean_deg": rounded(math.degrees(math.atan2(
            shoulder_mid[0] - hip_mid[0], hip_mid[1] - shoulder_mid[1]))),
        "shoulder_yaw_estimate_deg": rounded(shoulder_yaw),
        "hip_yaw_estimate_deg": rounded(hip_yaw),
        "torso_rotation_estimate_deg": rounded(rotation),
    }

    return {
        "joint_angles_deg": angles,
        "joint_angles_2d": {
            name: joint_angle(pts[a], pts[b], pts[c]) if have(a, b, c) else None
            for name, (a, b, c) in ANGLE_JOINTS.items()
        },
        "body_metrics": metrics,
        "keypoints_px": pts,
        "unavailable": [k for k, v in {**angles, **metrics}.items() if v is None],
        "torso_length_px": torso,
        "wrist_separation_torso": (
            math.dist(pts["left_wrist"], pts["right_wrist"]) / torso
            if have("left_wrist", "right_wrist") else None
        ),
    }


def draw_skeleton(img_bgr: np.ndarray, features: dict) -> np.ndarray:
    pts, angles = features["keypoints_px"], features["joint_angles_deg"]
    out = cv2.addWeighted(img_bgr, 0.62, np.zeros_like(img_bgr), 0.38, 0)
    h, w = out.shape[:2]
    for a, b in BONES:
        if a in pts and b in pts:
            cv2.line(out, pts[a], pts[b], (20, 100, 20), 8, cv2.LINE_AA)
            cv2.line(out, pts[a], pts[b], GREEN, 2, cv2.LINE_AA)
    for pt in pts.values():
        cv2.circle(out, pt, 9, (15, 60, 15), -1, cv2.LINE_AA)
        cv2.circle(out, pt, 6, GREEN, -1, cv2.LINE_AA)
    for name in ("left_elbow", "right_elbow", "left_knee", "right_knee"):
        if name in pts and angles.get(name) is not None:
            text = f"{int(angles[name])} deg"  # OpenCV fonts cannot draw the degree sign
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            tx = max(4, min(pts[name][0] + 12, w - tw - 4))
            ty = max(th + 4, min(pts[name][1] - 8, h - 4))
            cv2.putText(out, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, GREEN, 1, cv2.LINE_AA)
    cv2.putText(
        out,
        "CrickIQ Analysis",
        (10, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        GREEN,
        1,
        cv2.LINE_AA,
    )
    return out
