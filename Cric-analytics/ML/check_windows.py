"""Show the 16 frames saved for 3 random clips per class (sheets go to audit/)."""
import random
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from build_bowler_dataset import FRAMES, pick_bowler, track

data = np.load("bowler_dataset.npz")
model = YOLO("yolo11n-pose.pt")
Path("audit").mkdir(exist_ok=True)
random.seed(1)

for label in sorted(set(data["y"])):
    for path in random.sample(list(data["path"][data["y"] == label]), 3):
        frames, players = track(model, str(path))
        found = pick_bowler(players, frames[0].shape[0])
        if found is None:
            print("not found again:", path)
            continue
        pid, window = found
        first = min(window)
        start = next(i for i, k in players[pid].items() if k is window[first]) - first
        tiles = []
        for j in range(FRAMES):
            tile = np.zeros((270, 480, 3), np.uint8)
            if start + j < len(frames):
                frame = frames[start + j].copy()
                for x, y, c in window.get(j, []):
                    if c > 0.5:
                        cv2.circle(frame, (int(x), int(y)), 6, (0, 255, 0), -1)
                tile = cv2.resize(frame, (480, 270))
            cv2.putText(tile, str(j), (8, 24), 0, 0.8, (0, 255, 255), 2)
            tiles.append(tile)
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, FRAMES, 4)])
        name = "window_" + Path(str(path)).stem + ".jpg"
        cv2.imwrite("audit/" + name, sheet)
        print(label, name)