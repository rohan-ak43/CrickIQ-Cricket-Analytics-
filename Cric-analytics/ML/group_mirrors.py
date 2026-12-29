"""Give mirrored and duplicate clips the same source_video in manifest.csv."""
import csv
import shutil

import cv2
import numpy as np

LIMIT = 6.0   # mean pixel difference (0-255) still counted as the same picture


def signature(path):
    cap = cv2.VideoCapture(path)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None, count
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32), count


def main():
    with open("manifest.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    sigs = [signature(r["path"]) for r in rows]
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted((i for i, s in enumerate(sigs) if s[0] is not None), key=lambda i: sigs[i][1])
    for n, i in enumerate(order):
        a, count = sigs[i]
        for j in order[n + 1:]:
            b, other = sigs[j]
            if other - count > 2:
                break
            if min(np.abs(a - b).mean(), np.abs(a - b[:, ::-1]).mean()) < LIMIT:
                parent[root(j)] = root(i)

    sizes = {}
    for i, r in enumerate(rows):
        group = root(i)
        r["source_video"] = f"g{group:05d}"
        sizes[group] = sizes.get(group, 0) + 1
        if sigs[i][0] is None:
            r["keep"] = "0"   # unreadable

    shutil.copy("manifest.csv", "manifest_backup.csv")
    with open("manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("clips:", len(rows), "groups:", len(sizes))
    print("groups of 2:", sum(s == 2 for s in sizes.values()),
          "larger:", sum(s > 2 for s in sizes.values()), "biggest:", max(sizes.values()))
    print("unreadable:", sum(s[0] is None for s in sigs))


if __name__ == "__main__":
    main()