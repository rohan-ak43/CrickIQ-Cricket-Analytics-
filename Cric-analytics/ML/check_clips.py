import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from build_dataset import MODEL

options = vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO, num_poses=3)

for n in ["00000001", "00000003", "00000004", "00000006", "00000007"]:
    cap = cv2.VideoCapture(f"data/fast_left/fast_left_{n}.avi")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    size = (int(cap.get(3)), int(cap.get(4)))
    total = found = 0
    with vision.PoseLandmarker.create_from_options(options) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = lm.detect_for_video(image, int(total * 1000 / fps))
            total += 1
            found += bool(result.pose_landmarks)
    cap.release()
    print(n, "size:", size, "frames:", total, "with pose:", found)