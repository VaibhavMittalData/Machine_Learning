import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

frame = cv2.VideoCapture(0)

while True:
    ret,image = frame.read()
    if not ret:
        break

    result = model(image)
    for r in result:
        boxs = r.boxes
        for box in boxs:
            cls = int(box.cls[0])
            if cls == 0:
                x1,y1,x2,y2 = map(int,box.xyxy[0])
                conf = float(box.conf[0])

                cv2.rectangle(image,(x1,y1),(x2,y2),(0,255,0),1)
                cv2.putText(image,f"Person detect: {conf}",(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),1)
    
    cv2.imshow("Body dectection",image)
    if cv2.waitKey(1) & 0xff == ord('q'):
        break

frame.release()
cv2.destroyAllWindows()


