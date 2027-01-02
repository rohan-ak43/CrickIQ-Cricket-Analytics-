"""POST /analyze/video: joint angles over time and an estimated key frame."""
import base64
import math
import os
import tempfile
import report

import cv2
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

import bowler
import pose

router = APIRouter()
MAX_BYTES = 50 * 1024 * 1024
MAX_SECONDS = 20
MAX_FRAMES = 150          # longer clips are sampled
TYPES = (".mp4", ".avi", ".mov", ".mkv")
MIN_RAISE = 0.5           # wrist above shoulder, torso lengths (bowling)
MIN_SPEED = 1.0           # wrist speed, torso lengths per second (batting)


def error(status, code, message):
    return JSONResponse(status_code=status, content={
        "success": False, "error": code, "message": message, "detail": message})


def centre(lms):
    return ((lms[23].x + lms[24].x) / 2, (lms[23].y + lms[24].y) / 2)


def same_player(poses, previous):
    """Main player at first, then whoever is closest to where he was."""
    if previous is None:
        return pose.choose_player(poses)
    i = min(range(len(poses)), key=lambda k: math.dist(centre(poses[k]), previous))
    return i if math.dist(centre(poses[i]), previous) < 0.2 else None


def track(cap, fps, stride):
    frames, previous, index, lost = [], None, -1, 0
    while True:
        ok, img = cap.read()
        if not ok or index >= fps * MAX_SECONDS:
            break
        index += 1
        if index % stride:
            continue
        result = pose._detect(img)
        i = same_player(result.pose_landmarks, previous) if result.pose_landmarks else None
        if i is None:
            lost += 1
            if lost > 5:       # gone for a while, e.g. a camera cut
                previous = None
            continue
        lost = 0
        lms = result.pose_landmarks[i]
        previous = centre(lms)
        world = result.pose_world_landmarks[i] if result.pose_world_landmarks else None
        h, w = img.shape[:2]
        try:
            features = pose.build_features(lms, world, w, h)
        except pose.PoseNotDetected:
            continue
        frames.append({"frame": index, "time_s": round(index / fps, 3),
                       "features": features, "image": img})
    return frames


def release_frame(frames, hand):
    """Bowling: the frame where the bowling wrist is highest above its shoulder."""
    best = None
    for f in frames:
        pts, torso = f["features"]["keypoints_px"], f["features"]["torso_length_px"]
        wrist, shoulder = pts.get(f"{hand}_wrist"), pts.get(f"{hand}_shoulder")
        if wrist and shoulder:
            raised = (shoulder[1] - wrist[1]) / torso
            if raised >= MIN_RAISE and (best is None or raised > best[0]):
                best = (raised, f)
    return best[1] if best else None


def impact_frame(frames):
    """Batting: the frame where the hands move fastest relative to the hips."""
    def hands(f):
        p, t = f["features"]["keypoints_px"], f["features"]["torso_length_px"]
        need = ("left_wrist", "right_wrist", "left_hip", "right_hip")
        if any(n not in p for n in need):
            return None
        return tuple((p[need[0]][k] + p[need[1]][k] - p[need[2]][k] - p[need[3]][k]) / (2 * t)
                     for k in (0, 1))

    best = None
    for a, b in zip(frames, frames[1:]):
        ha, hb, gap = hands(a), hands(b), b["time_s"] - a["time_s"]
        if ha and hb and 0 < gap <= 0.25:
            speed = math.dist(ha, hb) / gap
            if speed >= MIN_SPEED and (best is None or speed > best[0]):
                best = (speed, b)
    return best[1] if best else None


@router.post("/analyze/video")
def analyze_video(file: UploadFile = File(...), player_type: str = Form("batsman"),
                  handedness: str = Form("right")):
    selected, hand = player_type.strip().lower(), handedness.strip().lower()
    if selected not in ("batsman", "bowler"):
        return error(400, "INVALID_PLAYER_TYPE", "player_type must be 'batsman' or 'bowler'.")
    if hand not in ("right", "left"):
        return error(400, "INVALID_HANDEDNESS", "handedness must be 'right' or 'left'.")
    suffix = os.path.splitext(file.filename or "")[1].lower()
    if suffix not in TYPES:
        return error(415, "UNSUPPORTED_FORMAT", "Upload an MP4, AVI, MOV or MKV clip.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return error(413, "FILE_TOO_LARGE", "Video must be 50 MB or smaller.")

    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        cap = cv2.VideoCapture(path)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or total <= 0:
                return error(400, "INVALID_VIDEO", "The video could not be read.")
            if total / fps > MAX_SECONDS:
                return error(413, "VIDEO_TOO_LONG", f"Clips must be {MAX_SECONDS} s or shorter.")
            if selected == "bowler":
                return bowler.analyze(cap, fps, total, hand)
            frames = track(cap, fps, max(1, math.ceil(total / MAX_FRAMES)))
        finally:
            cap.release()
    finally:
        os.remove(path)

    if len(frames) < 5:
        return error(422, "NO_POSE", "The player could not be tracked in enough frames.")

    key = release_frame(frames, hand) if selected == "bowler" else impact_frame(frames)
    key_out = None
    if key:
        ok, buf = cv2.imencode(".jpg", pose.draw_skeleton(key["image"], key["features"]))
        key_out = {"frame": key["frame"], "time_s": key["time_s"],
                   "joint_angles": key["features"]["joint_angles_deg"],
                   "image": "data:image/jpeg;base64," + base64.b64encode(buf).decode()}
    result = {
        "success": True,
        "event": "estimated_release" if selected == "bowler" else "estimated_impact",
        "key_frame": key_out,
        "series": [{"frame": f["frame"], "time_s": f["time_s"],
                    "joint_angles": f["features"]["joint_angles_deg"]} for f in frames],
        "frames_total": total,
        "frames_with_pose": len(frames),
        "note": "Estimated from body movement only. The ball and bat are not detected.",
    }
    shown = key or frames[len(frames) // 2]
    ok, shot = cv2.imencode(".jpg", pose.draw_skeleton(shown["image"], shown["features"]))
    image = "data:image/jpeg;base64," + base64.b64encode(shot).decode()
    result.update(report.build([f["features"] for f in frames], shown["features"],
                               selected, hand, image))
    return result