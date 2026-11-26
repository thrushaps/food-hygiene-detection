from ultralytics import YOLO

# Load pretrained YOLO11 Nano model
model = YOLO("yolo11n.pt")

# Train using the prepared gloves and hairnet dataset
results = model.train(
    data="prepared_dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    name="food_hygiene"
)

print("Training completed!")
print("Best model saved in runs/detect/food_hygiene/weights/best.pt")