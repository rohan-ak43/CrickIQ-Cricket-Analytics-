import cv2

import analysis_engine as ae
import pose

img = cv2.imread("tests/assets/Dhoni test 2.jpg")
f = pose.extract_pose(img)
print("posture:", ae.detect_posture(f))
print("wrist gap:", f["wrist_separation_torso"])
for s in ("left", "right"):
    print(s, "elbow:", f["joint_angles_deg"][f"{s}_elbow"],
          "wrist:", f["keypoints_px"].get(f"{s}_wrist"))
print("nose:", f["keypoints_px"].get("nose"))
cv2.imwrite("debug_pose.jpg", pose.draw_skeleton(img, f))