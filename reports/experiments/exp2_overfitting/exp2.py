from ultralytics import YOLO

model = YOLO("yolo11s.pt")
model.train(
    data="/kaggle/working/mot17.yaml",
    epochs=100,
    imgsz=1280,
    batch=16,
    device=[0, 1],
    patience=0,
    seed=42,
    plots=True,
    mosaic=0.0,
    fliplr=0.0,
    scale=0.0,
    translate=0.0,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    erasing=0.0,
    project="/kaggle/working/experiments",
    name="exp2_overfitting",
    exist_ok=True,
)
