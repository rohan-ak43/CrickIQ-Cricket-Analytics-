import cv2

import pose
from images import decode_image

path = "tests/assets/missed.jpg"
with open(path, "rb") as f:
    img = decode_image(f.read(), "missed.jpg", "image/jpeg")
print("shape after decoding:", img.shape)

try:
    features = pose.extract_pose(img)
except Exception as exc:
    print("failed:", type(exc).__name__, exc)
else:
    cv2.imwrite("debug_app.jpg", pose.draw_skeleton(img, features))
    print("OK, saved debug_app.jpg")