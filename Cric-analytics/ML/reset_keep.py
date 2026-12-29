import csv

with open("manifest.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

for r in rows:
    if r["source_video"] == "g000120":
        r["source_video"] = "g00012"
    r["keep"] = "1"

with open("manifest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print("rows reset:", len(rows))