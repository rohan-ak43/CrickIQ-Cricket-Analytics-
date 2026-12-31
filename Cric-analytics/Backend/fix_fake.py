from pathlib import Path

p = Path("tests/conftest.py")
text = p.read_text(encoding="utf-8")
old = 'monkeypatch.setattr(pose, "_landmarker", FakeLandmarker(points))\n'
new = old + ('        # The fake ignores the image, so a second pass on a crop is meaningless.\n'
             '        monkeypatch.setattr(pose, "_refine", lambda img, lms, world: (lms, world))\n')
if text.count(old) != 1 or '"_refine"' in text:
    raise SystemExit("Nothing changed.")
p.write_text(text.replace(old, new), encoding="utf-8")
print("conftest.py updated")