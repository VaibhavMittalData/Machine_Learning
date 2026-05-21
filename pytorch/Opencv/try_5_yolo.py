import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret,frame = cap.read()
    if not ret:
        break

    result = model(frame,classes=[44])

    for r in result:
        boxs = r.boxes
        for box in boxs:
            cls = int(box.cls[0])
            if cls==44:
                x1,y1,x2,y2 = map(int,box.xyxy[0])
                conf = float(box.conf[0])

                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),1)
                cv2.putText(frame,f"Bowl detected{conf}",(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),1)
    
    cv2.imshow("Body detected",frame)

    if cv2.waitKey(1) & 0xff==ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
