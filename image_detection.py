from ultralytics import YOLO
import cv2

# Load a pretrained YOLO model
model = YOLO("yolo11n.pt")

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Could not open webcam")
    raise SystemExit

while True:
    success, frame = camera.read()

    if not success:
        break

    results = model.predict(frame, conf=0.4, verbose=False)
    output = results[0].plot()

    cv2.imshow("YOLO Object Detection", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()