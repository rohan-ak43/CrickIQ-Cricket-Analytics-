"""Run from Backend/: connects video.py and steadies single-photo results."""
from pathlib import Path

m, p = Path("main.py"), Path("pose.py")
main, pose = m.read_text(encoding="utf-8"), p.read_text(encoding="utf-8")

edits_main = [("import pose\n", "import pose\nimport video\n"),
              ('@app.get("/health")', 'app.include_router(video.router)\n\n\n@app.get("/health")')]
old_pose = "    i = choose_player(poses)\n    world = result.pose_world_landmarks[i] if result.pose_world_landmarks else None\n    return build_features(poses[i], world, w, h)\n"
new_pose = '''    i = choose_player(poses)
    world = result.pose_world_landmarks[i] if result.pose_world_landmarks else None
    lms, world = _refine(img_bgr, poses[i], world)
    return build_features(lms, world, w, h)


def _refine(img_bgr, lms, world):
    """Detect again on a fixed-size square around the player, so that
    framing and photo resolution matter less."""
    h, w = img_bgr.shape[:2]
    seen = [p for p in lms if (p.visibility or 0) >= MIN_VISIBILITY]
    if len(seen) < 4:
        return lms, world
    xs, ys = [p.x * w for p in seen], [p.y * h for p in seen]
    side = int(1.4 * max(max(xs) - min(xs), max(ys) - min(ys)))
    if side < 40:
        return lms, world
    x0 = int((min(xs) + max(xs)) / 2 - side / 2)
    y0 = int((min(ys) + max(ys)) / 2 - side / 2)
    pad = side
    big = cv2.copyMakeBorder(img_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    crop = big[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    again = _detect(cv2.resize(crop, (640, 640), interpolation=cv2.INTER_AREA))
    if not again.pose_landmarks:
        return lms, world
    j = choose_player(again.pose_landmarks)
    mapped = [SimpleNamespace(x=(p.x * side + x0) / w, y=(p.y * side + y0) / h,
                              visibility=p.visibility) for p in again.pose_landmarks[j]]
    return mapped, again.pose_world_landmarks[j] if again.pose_world_landmarks else world
'''
for old, new in edits_main:
    if main.count(old) != 1:
        raise SystemExit(f"Nothing changed. main.py: expected one {old!r}")
    main = main.replace(old, new)
if pose.count(old_pose) != 1:
    raise SystemExit("Nothing changed. pose.py: end of extract_pose not found.")
m.write_text(main, encoding="utf-8")
p.write_text(pose.replace(old_pose, new_pose), encoding="utf-8")
print("main.py and pose.py updated")