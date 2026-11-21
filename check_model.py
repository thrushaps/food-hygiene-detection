
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

print("Model classes:")
print(model.names)
