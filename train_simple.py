from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="drone_dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    workers=0,
    verbose=True,
    exist_ok=True
)