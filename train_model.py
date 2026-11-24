
from ultralytics import YOLO

# Load pretrained YOLO11 model
model = YOLO("yolo11n.pt")

# Train using your hygiene dataset
results = model.train(
    data="raw_dataset/kitchen_hygiene_monitor/data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    name="food_hygiene"
)

print("Training completed!")
print("Best model saved in runs/detect/food_hygiene/weights/best.pt")
