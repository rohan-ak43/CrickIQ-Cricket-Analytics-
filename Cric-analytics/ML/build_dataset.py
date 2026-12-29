"""CrickIQ dataset builder.

Folder layout:   data/<class_name>/<clip>.mp4
Step 1:          python build_dataset.py manifest
                 (check manifest.csv: set keep=0 for bad clips, fill source_video)
Step 2:          python build_dataset.py build --limit 20   (20 clips per class)
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

DATA = Path("data")
MANIFEST = Path("manifest.csv")
MODEL = "../Backend/models/pose_landmarker_full.task"
SEQ_LEN = 30
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv"}


def make_manifest():
    if MANIFEST.exists():
        raise SystemExit("manifest.csv already exists; delete it to start again.")
    clips = sorted(p for p in DATA.glob("*/*") if p.suffix.lower() in VIDEO_TYPES)
    if not clips:
        raise SystemExit("No videos found in data/<class_name>/")
    with MANIFEST.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "source_video", "keep"])
        for p in clips:
            w.writerow([p.as_posix(), p.parent.name, "", 1])
    print(Counter(p.parent.name for p in clips))


def area(landmarks):
    xs = [p.x for p in landmarks]
    ys = [p.y for p in landmarks]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def clip_to_sequence(path):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=3,
    )
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames, i = [], 0
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(i * 1000 / fps))
            i += 1
            if not result.pose_landmarks:
                continue
            # Largest person for now: replace with the person-selection code.
            best = max(range(len(result.pose_landmarks)),
                       key=lambda k: area(result.pose_landmarks[k]))
            frames.append([[p.x, p.y, p.z, p.visibility]
                           for p in result.pose_world_landmarks[best]])
    cap.release()
    if i == 0 or len(frames) < 0.5 * i:
        return None  # unreadable, or pose missing in most frames
    idx = np.linspace(0, len(frames) - 1, SEQ_LEN).round().astype(int)
    return np.array(frames, dtype=np.float32)[idx].reshape(SEQ_LEN, -1)


def build(limit):
    with MANIFEST.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["keep"].strip() == "1"]
    X, y, sources, paths, skipped = [], [], [], [], []
    done = Counter()
    for r in rows:
        if limit and done[r["label"]] >= limit:
            continue
        seq = clip_to_sequence(r["path"])
        if seq is None:
            skipped.append(r["path"])
            continue
        done[r["label"]] += 1
        X.append(seq)
        y.append(r["label"])
        sources.append(r["source_video"])
        paths.append(r["path"])
    if not X:
        raise SystemExit("No usable clips.")
    np.savez_compressed("dataset.npz", X=np.stack(X), y=np.array(y),
                        source=np.array(sources), path=np.array(paths))
    print("X shape:", np.stack(X).shape, dict(done))
    print("Skipped:", len(skipped), skipped[:10])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["manifest", "build"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    make_manifest() if args.command == "manifest" else build(args.limit)