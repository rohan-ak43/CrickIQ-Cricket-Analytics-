import sys
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from build_dataset import MODEL, area

options = vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO, num_poses=3)

cap = cv2.VideoCapture(sys.argv[1])
fps = cap.get(cv2.CAP_PROP_FPS) or 30
w, h = int(cap.get(3)), int(cap.get(4))
out = cv2.VideoWriter("preview.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
i = 0
with vision.PoseLandmarker.create_from_options(options) as lm:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        poses = lm.detect_for_video(image, int(i * 1000 / fps)).pose_landmarks
        if poses:
            for p in max(poses, key=area):
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (0, 255, 0), -1)
        out.write(frame)
        i += 1
cap.release()
out.release()