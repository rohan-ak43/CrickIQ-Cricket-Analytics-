import csv
from collections import Counter
import cv2
import numpy as np

rows = list(csv.DictReader(open("manifest.csv", encoding="utf-8-sig")))
group, _ = Counter(r["source_video"] for r in rows).most_common(1)[0]
tiles = []
for r in [r for r in rows if r["source_video"] == group]:
    cap = cv2.VideoCapture(r["path"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, cap.get(cv2.CAP_PROP_FRAME_COUNT) - 3)
    ok, frame = cap.read()
    tile = cv2.resize(frame, (384, 216))
    cv2.putText(tile, r["label"], (8, 24), 0, 0.7, (0, 255, 255), 2)
    tiles.append(tile)
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite("group.jpg", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))