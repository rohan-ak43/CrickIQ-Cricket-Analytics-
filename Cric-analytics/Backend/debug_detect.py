import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import pose

img = cv2.imread("tests/assets/missed.jpg")
h, w = img.shape[:2]
versions = {
    "original": img,
    "2x": cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
    "padded": cv2.copyMakeBorder(img, h // 4, h // 4, w // 4, w // 4, cv2.BORDER_CONSTANT),
}

for num in (1, 5):
    for conf in (0.4, 0.2):
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(pose.MODEL_PATH)),
            num_poses=num,
            min_pose_detection_confidence=conf,
            min_pose_presence_confidence=conf,
        )
        with vision.PoseLandmarker.create_from_options(options) as lm:
            for name, version in versions.items():
                rgb = cv2.cvtColor(version, cv2.COLOR_BGR2RGB)
                result = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                print(f"num={num} conf={conf} {name}: {len(result.pose_landmarks)} pose(s)")