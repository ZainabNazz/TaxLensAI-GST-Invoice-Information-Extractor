from ultralytics import YOLO

# Load pretrained YOLOv9 model
model = YOLO("yolov9c.pt")

# Train model
model.train(
    data="dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    device="cpu",
    name="gst_invoice_detector"
)