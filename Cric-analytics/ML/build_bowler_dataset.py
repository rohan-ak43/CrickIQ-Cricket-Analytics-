"""Bowler pose dataset using YOLO pose tracking. Reads manifest.csv.

python build_bowler_dataset.py preview --limit 3   (check who was picked)
python build_bowler_dataset.py build --limit 20
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

SEARCH = 150     # frames searched for the delivery
FRAMES = 16      # frames kept around the release
MIN_SEEN = 8     # bowler must be detected in at least this many of them
MIN_RAISE = 0.6  # wrist height above shoulders, in torso lengths


def track(model, path):
    """Return the first frames and {player_id: {frame_no: 17x3 keypoints}}."""
    if model.predictor is not None:          # new clip: forget old player IDs
        for t in getattr(model.predictor, "trackers", []):
            t.reset()
    cap = cv2.VideoCapture(path)
    frames, players = [], {}
    for i in range(SEARCH):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        r = model.track(frame, persist=True, imgsz=1280, conf=0.2, verbose=False)[0]
        if r.boxes.id is None:
            continue
        for pid, kp in zip(r.boxes.id.int().tolist(), r.keypoints.data.cpu().numpy()):
            players.setdefault(pid, {})[i] = kp
    cap.release()
    return frames, players


def normalise(kp):
    """Centre on the hips and scale by torso length."""
    hips = kp[[11, 12], :2].mean(axis=0)
    size = max(np.linalg.norm(kp[[5, 6], :2].mean(axis=0) - hips), 1.0)
    out = kp.copy()
    out[:, :2] = (kp[:, :2] - hips) / size
    return out


def arm_raise(kp):
    """Height of the higher wrist above the shoulders, in torso lengths."""
    if (kp[[5, 6, 11, 12], 2] < 0.5).any():
        return 0.0
    n = normalise(kp)
    wrists = [n[w] for w in (9, 10) if n[w, 2] > 0.5]
    return max([float(n[[5, 6], 1].mean() - w[1]) for w in wrists], default=0.0)


def pick_bowler(players, height):
    """Return (player_id, {0..15: keypoints}) for the delivery, or None."""
    best = None
    for pid, seq in players.items():
        for i, kp in seq.items():
            # The bowler is at the camera end: skip anyone high up in the picture.
            if kp[[15, 16], 1].max() < 0.55 * height:
                continue
            score = arm_raise(kp)
            if score >= MIN_RAISE and (best is None or score > best[0]):
                best = (score, pid, i)
    if best is None:
        return None
    _, pid, release = best
    start = max(release - 10, 0)
    window = {i - start: k for i, k in players[pid].items() if start <= i < start + FRAMES}
    return (pid, window) if len(window) >= MIN_SEEN else None


def to_array(seq):
    have = sorted(seq)
    data = np.stack([normalise(seq[i]) for i in have]).reshape(len(have), -1)
    full = [np.interp(np.arange(FRAMES), have, data[:, c]) for c in range(data.shape[1])]
    return np.stack(full, axis=1).astype(np.float32)


def save_preview(frames, seq, path):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (w, h))
    for i, frame in enumerate(frames):
        for x, y, c in seq.get(i, []):
            if c > 0.5:
                cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)
        out.write(frame)
    out.release()


def main(command, limit):
    from ultralytics import YOLO

    model = YOLO("yolo11n-pose.pt")
    with open("manifest.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["keep"].strip() == "1"]
    if command == "preview":
        Path("previews").mkdir(exist_ok=True)
    X, y, sources, paths, skipped = [], [], [], [], 0
    done = Counter()
    for r in rows:
        if limit and done[r["label"]] >= limit:
            continue
        frames, players = track(model, r["path"])
        found = pick_bowler(players, frames[0].shape[0]) if frames else None
        if found is None:
            skipped += 1
            continue
        pid, window = found
        done[r["label"]] += 1
        print(sum(done.values()), r["path"])
        if command == "preview":
            save_preview(frames, players[pid], Path("previews") / (Path(r["path"]).stem + ".mp4"))
            continue
        X.append(to_array(window))
        y.append(r["label"])
        sources.append(r["source_video"])
        paths.append(r["path"])
    if command == "build" and X:
        np.savez_compressed("bowler_dataset.npz", X=np.stack(X), y=np.array(y),
                            source=np.array(sources), path=np.array(paths))
        print("X shape:", np.stack(X).shape)
    print(dict(done), "skipped:", skipped)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["preview", "build"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    main(a.command, a.limit)