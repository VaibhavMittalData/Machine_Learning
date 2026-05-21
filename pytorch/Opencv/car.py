from ultralytics import YOLO

# Load YOLOv8 classification model
model = YOLO("yolov8n-cls.pt")  # nano = fast, use s/m for better accuracy

# Train model
model.train(
    data="pytorch/Opencv/dataset",   # path to dataset
    epochs=50,
    imgsz=224,
    batch=32,
    lr0=0.001,
    optimizer="Adam",
    patience=10
)
