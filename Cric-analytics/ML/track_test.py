import sys
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n-pose.pt")  # downloads on first run
cap = cv2.VideoCapture(sys.argv[1])
out = None
for i in range(20):
    ok, frame = cap.read()
    if not ok:
        break
    result = model.track(frame, persist=True, imgsz=1280, conf=0.2, verbose=False)[0]
    drawn = result.plot()
    if out is None:
        h, w = drawn.shape[:2]
        out = cv2.VideoWriter("track.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    out.write(drawn)
cap.release()
out.release()