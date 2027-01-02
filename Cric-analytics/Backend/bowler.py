"""Bowling videos: YOLO pose tracking, because MediaPipe misses small bowlers."""
import base64

import cv2
import numpy as np
import report
import logging
import classifier
import math
from pathlib import Path
from fastapi.responses import JSONResponse

from geometry import joint_angle

MAX_FRAMES = 150
MIN_SEEN = 8      # frames the bowler must be tracked in
MIN_RAISE = 0.6   # wrist above shoulders, in torso lengths
WEIGHTS = Path(__file__).parent / "models" / "yolo11n-pose.pt"

# COCO point numbers used by YOLO
JOINTS = {"left_elbow": (5, 7, 9), "right_elbow": (6, 8, 10),
          "left_knee": (11, 13, 15), "right_knee": (12, 14, 16),
          "left_shoulder": (7, 5, 11), "right_shoulder": (8, 6, 12),
          "left_hip": (5, 11, 13), "right_hip": (6, 12, 14)}


def error(status, code, message):
    return JSONResponse(status_code=status, content={
        "success": False, "error": code, "message": message, "detail": message})


def load_model():
    from ultralytics import YOLO   # new each request, so player IDs start fresh
    return YOLO(str(WEIGHTS))


def angles(kp):
    out = {}
    for name, ids in JOINTS.items():
        seen = all(kp[i][2] >= 0.5 for i in ids)
        value = joint_angle(*(kp[i][:2] for i in ids)) if seen else None
        out[name] = None if value is None else round(float(value), 1)
    return out


def arm_raise(kp):
    """Height of the higher wrist above the shoulders, in torso lengths."""
    if any(kp[i][2] < 0.5 for i in (5, 6, 11, 12)):
        return 0.0
    shoulders = (kp[5][1] + kp[6][1]) / 2
    torso = max(abs((kp[11][1] + kp[12][1]) / 2 - shoulders), 1.0)
    return max([(shoulders - kp[w][1]) / torso for w in (9, 10) if kp[w][2] >= 0.5],
               default=0.0)


def find_bowler(players, height):
    """(player_id, release_frame) for the best raised arm at the camera end."""
    best = None
    for pid, seq in players.items():
        if len(seq) < MIN_SEEN:
            continue
        for i, kp in seq.items():
            if max(kp[15][1], kp[16][1]) < 0.55 * height:
                continue                      # far end: batter or wicketkeeper
            score = arm_raise(kp)
            if score >= MIN_RAISE and (best is None or score > best[0]):
                best = (score, pid, i)
    return None if best is None else best[1:]


def analyze(cap, fps, total, hand="right"):
    try:
        model = load_model()
    except Exception:
        logging.getLogger("crickiq").exception("YOLO model failed to load")
        return error(503, "POSE_MODEL_UNAVAILABLE", "Bowling analysis is unavailable.")
    players, images, height = {}, [], 0
    stride = max(1, math.ceil(total / MAX_FRAMES))
    index = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        if index % stride:
            continue
        height = frame.shape[0]
        r = model.track(frame, persist=True, imgsz=1280, conf=0.2, verbose=False)[0]
        if r.boxes.id is not None:
            points = np.asarray(r.keypoints.data.cpu())
            for pid, kp in zip(r.boxes.id.int().tolist(), points):
                players.setdefault(pid, {})[len(images)] = kp
        images.append(cv2.imencode(".jpg", frame)[1])

    found = find_bowler(players, height)
    if found is None:
        return error(422, "NO_BOWLER", "No bowling delivery was found in this clip.")
    pid, release = found
    seq = players[pid]
    picture = cv2.imdecode(images[release], cv2.IMREAD_COLOR)
    for x, y, c in seq[release]:
        if c >= 0.5:
            cv2.circle(picture, (int(x), int(y)), 5, (92, 255, 74), -1)
    buf = cv2.imencode(".jpg", picture)[1]
    result = {
        "success": True,
        "event": "estimated_release",
        "key_frame": {"frame": release * stride, "time_s": round(release * stride / fps, 3),
                      "joint_angles": angles(seq[release]),
                      "image": "data:image/jpeg;base64," + base64.b64encode(buf).decode()},
        "series": [{"frame": i * stride, "time_s": round(i * stride / fps, 3), "joint_angles": angles(seq[i])}
                   for i in sorted(seq)],
        "frames_total": total,
        "frames_with_pose": len(seq),
        "note": "Estimated from 2D body movement only. The ball is not detected.",
    }
    features = report.from_yolo(seq[release], angles(seq[release]))
    result.update(report.build([features], features, "bowler", hand,
                               result["key_frame"]["image"]))
    result["bowling_type"] = classifier.predict(seq, release)
    return result