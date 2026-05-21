import cv2
from ultralytics import YOLO

model_body = YOLO("yolov8n.pt")
model_eye = YOLO("yolov8n-pose.pt")

max_threshold = 0.8

cap = cv2.VideoCapture(0)

while True:
    ret,frame = cap.read()
    if not ret:
        break

    image  = model_eye(frame)
    for r in image:
        if r.keypoints is None:
            continue

        for k_xy,k_conf in zip(r.keypoints.xy,r.keypoints.conf):
            if k_conf[1]>max_threshold:
                lx,ly = k_xy[1]
                cv2.circle(frame,(int(lx),int(ly)),25,(0,255,0),1)
            if k_conf[2] > max_threshold:
                rx,ry = k_xy[2]
                cv2.circle(frame,(int(rx),int(ry)),25,(0,255,0),1)

    result =model_body(frame,classes = [0])
    for r in result:
        boexs =r.boxes
        for box in boexs: 
            cls = box.cls[0]
            if cls ==0:
                x1,y1,x2,y2 = map(int,box.xyxy[0])
                conf = float(box.conf[0])
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),1)
    
    cv2.imshow("body",frame)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

