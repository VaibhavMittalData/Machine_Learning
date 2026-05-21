import cv2
from ultralytics import YOLO
import math

model = YOLO("yolov8n-pose.pt")
cap = cv2.VideoCapture(0)

CONF_THRESHOLD = 0.5
MAX_EYE_NOSE_DIST = 60  # pixels (adjust if needed)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    results = model(frame)

    for r in results:
        if r.keypoints is None:
            continue

        for kp_xy, kp_conf in zip(r.keypoints.xy, r.keypoints.conf):

            # Nose
            nx, ny = kp_xy[0]

            # Left eye
            if kp_conf[1] > CONF_THRESHOLD:
                lx, ly = kp_xy[1]

                if inside := (0 <= lx < w and 0 <= ly < h):
                    dist = math.hypot(lx - nx, ly - ny)
                    if dist < MAX_EYE_NOSE_DIST:
                        cv2.circle(frame, (int(lx), int(ly)), 6, (0,255,0), -1)

            # Right eye
            if kp_conf[2] > CONF_THRESHOLD:
                rx, ry = kp_xy[2]

                if inside := (0 <= rx < w and 0 <= ry < h):
                    dist = math.hypot(rx - nx, ry - ny)
                    if dist < MAX_EYE_NOSE_DIST:
                        cv2.circle(frame, (int(rx), int(ry)), 6, (0,255,0), -1)

    cv2.imshow("Smart Eye Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

