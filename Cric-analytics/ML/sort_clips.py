from pathlib import Path

for f in list(Path("data").iterdir()):
    if f.suffix.lower() in {".mp4", ".avi"}:
        label = f.stem.rsplit("_", 1)[0]  # off_right_0000373 -> off_right
        folder = Path("data") / label
        folder.mkdir(exist_ok=True)
        f.rename(folder / f.name)
        print(f.name, "->", label)