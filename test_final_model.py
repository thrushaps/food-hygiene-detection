from ultralytics import YOLO

model = YOLO("models/HygieneGuard_Final_best.pt")

image_path = "test_image.jpg"

results = model.predict(
    source=image_path,
    conf=0.25,
    save=True,
    show=False
)

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            f"Detected: {model.names[class_id]} "
            f"| Confidence: {confidence:.2f}"
        )

print("Testing completed!")