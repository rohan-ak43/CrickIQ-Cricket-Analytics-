import csv
from pathlib import Path

names = {Path(x.strip()).stem for x in Path("exclude.txt").read_text(encoding="utf-8-sig").splitlines() if x.strip()}
with open("manifest.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

changed = 0
for r in rows:
    if Path(r["path"]).stem in names:
        r["keep"] = "0"
        changed += 1

with open("manifest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print("listed:", len(names), "rows set to 0:", changed)