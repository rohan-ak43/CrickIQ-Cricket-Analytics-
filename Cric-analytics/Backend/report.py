"""Give video results the same fields as image results."""
import math
from statistics import median

import analysis_engine

COCO = {"nose": 0, "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7,
        "right_elbow": 8, "left_wrist": 9, "right_wrist": 10, "left_hip": 11,
        "right_hip": 12, "left_knee": 13, "right_knee": 14,
        "left_ankle": 15, "right_ankle": 16}


def _median(rows):
    out = {}
    for key in rows[0]:
        values = [r[key] for r in rows if r.get(key) is not None]
        out[key] = round(median(values), 2) if values else None
    return out


def from_yolo(kp, angles):
    pts = {n: (int(kp[i][0]), int(kp[i][1])) for n, i in COCO.items() if kp[i][2] >= 0.5}
    sx, sy = [(pts["left_shoulder"][k] + pts["right_shoulder"][k]) / 2 for k in (0, 1)]
    hx, hy = [(pts["left_hip"][k] + pts["right_hip"][k]) / 2 for k in (0, 1)]
    torso = max(math.dist((sx, sy), (hx, hy)), 1.0)
    gap = None
    if "left_wrist" in pts and "right_wrist" in pts:
        gap = math.dist(pts["left_wrist"], pts["right_wrist"]) / torso
    return {"keypoints_px": pts, "joint_angles_deg": angles, "joint_angles_2d": angles,
            "body_metrics": {"torso_lean_deg": round(math.degrees(math.atan2(sx - hx, hy - sy)), 1)},
            "wrist_separation_torso": gap}


def build(frames, key, player_type, handedness, image):
    combined = dict(key)
    if player_type == "batsman":   # combine all frames; bowling uses the release frame
        combined["joint_angles_deg"] = _median([f["joint_angles_deg"] for f in frames])
        combined["body_metrics"] = _median([f["body_metrics"] for f in frames])
    return {"annotated_image": image,
            "features": {"joint_angles": combined["joint_angles_deg"],
                         "body_metrics": combined["body_metrics"]},
            "analysis": analysis_engine.analyze(combined, player_type, handedness)}