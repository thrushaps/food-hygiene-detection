
from pathlib import Path
import cv2

image_path = Path("raw_dataset/kitchen_ppe/train/images/1596291314663_jpg.rf.d98f5f4f207ec200aa24f5c0ca60d73e.jpg")

label_path = Path("raw_dataset/kitchen_ppe/train/labels/1596291314663_jpg.rf.d98f5f4f207ec200aa24f5c0ca60d73e.txt")

image = cv2.imread(str(image_path))

if image is None:
    print("Image not found!")
    exit()

height, width = image.shape[:2]

for line in label_path.read_text().splitlines():
    parts = line.split()
    class_id = int(parts[0])

    if class_id == 0:
        x, y, w, h = map(float, parts[1:5])

        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, "Class 6", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

cv2.imwrite("class6_boxes.jpg", image)
print("Saved as class6_boxes.jpg")
