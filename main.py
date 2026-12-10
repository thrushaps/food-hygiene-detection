import threading
import time
from pathlib import Path
from datetime import datetime, timedelta
import csv
import cv2
from ultralytics import YOLO
from config import MODEL_PATH, CONFIDENCE, CAMERA_INDEX, VIOLATION_PERSIST_FRAMES, SNAPSHOT_DIR, LOG_FILE, PERSON_CLASSES, GLOVE_CLASSES, HEAD_COVER_CLASSES
from camera_lock import CameraInUseError, CameraLock

ROOT = Path(__file__).resolve().parent
SNAPSHOTS = ROOT / SNAPSHOT_DIR
LOG_PATH = ROOT / LOG_FILE
SNAPSHOTS.mkdir(parents=True, exist_ok=True)

def ensure_log():
    if not LOG_PATH.exists():
        with LOG_PATH.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["timestamp", "person_id", "violation_type", "snapshot"])

def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def contains_point(box, point, padding=0):
    x1, y1, x2, y2 = box
    px, py = point
    return x1 - padding <= px <= x2 + padding and y1 - padding <= py <= y2 + padding

def equipment_associated(person_box, equipment_box, kind):
    """Heuristic association. PPE datasets and camera angles affect reliability."""
    px1, py1, px2, py2 = person_box
    ex1, ey1, ex2, ey2 = equipment_box
    cx, cy = box_center(equipment_box)
    pw, ph = max(1, px2 - px1), max(1, py2 - py1)
    if kind == "head":
        # Head covers should be near the upper portion of the person's box.
        return (px1 - 0.10 * pw <= cx <= px2 + 0.10 * pw and
                py1 - 0.05 * ph <= cy <= py1 + 0.38 * ph)
    # Gloves should generally lie inside the person's body region.
    return (px1 - 0.10 * pw <= cx <= px2 + 0.10 * pw and
            py1 + 0.20 * ph <= cy <= py2 + 0.08 * ph)

def append_log(timestamp, person_id, violation_type, snapshot):
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([timestamp, person_id, violation_type, snapshot])

def cleanup_old_violations():
    """Delete violation records and snapshots after 7 days."""
    retention_period = timedelta(days=7)

    while True:
        try:
            ensure_log()

            cutoff = datetime.now() - retention_period
            kept_rows = []

            with LOG_PATH.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)

                for row in reader:
                    try:
                        recorded_at = datetime.strptime(
                            row["timestamp"],
                            "%Y-%m-%d %H:%M:%S"
                        )

                        if recorded_at >= cutoff:
                            kept_rows.append(row)
                        else:
                            snapshot = Path(row["snapshot"])

                            if not snapshot.is_absolute():
                                snapshot = ROOT / snapshot

                            if snapshot.exists():
                                snapshot.unlink()

                    except (ValueError, KeyError):
                        kept_rows.append(row)

            with LOG_PATH.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "timestamp",
                        "person_id",
                        "violation_type",
                        "snapshot"
                    ]
                )
                writer.writeheader()
                writer.writerows(kept_rows)

        except Exception as error:
            print("Automatic cleanup error:", error)

        time.sleep(60)        

def main():
    ensure_log()

    cleanup_thread = threading.Thread(
        target=cleanup_old_violations,
        daemon=True
    )
    cleanup_thread.start()


    model_path = ROOT / MODEL_PATH
    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        print("Put your trained PPE YOLO weights at this path, or update MODEL_PATH in config.py.")
        print("A general COCO YOLO model does not reliably detect gloves/head covers.")
        return

    model = YOLO(str(model_path))
    names = model.names
    print("Model classes:", names)
    print("Expected classes in config.py:", PERSON_CLASSES, GLOVE_CLASSES, HEAD_COVER_CLASSES)
    camera_lock = CameraLock()
    try:
        camera_lock.acquire()
    except CameraInUseError as error:
        print(error)
        return

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print("Could not open webcam. Check camera permissions or change CAMERA_INDEX in config.py.")
        camera_lock.release()
        return

    persistence = {}
    frame_number = 0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a camera frame.")
                break
            frame_number += 1
            result = model.predict(frame, conf=CONFIDENCE, verbose=False)[0]
            detections = []
            for b in result.boxes:
                cls_id = int(b.cls[0])
                label = str(names[cls_id]).lower().replace("-", "_").replace(" ", "_")
                xyxy = tuple(int(v) for v in b.xyxy[0].tolist())
                detections.append({"label": label, "box": xyxy, "confidence": float(b.conf[0])})

            persons = [d for d in detections if d["label"] in PERSON_CLASSES]
            gloves = [d for d in detections if d["label"] in GLOVE_CLASSES]
            covers = [
                d for d in detections
                if d["label"] in HEAD_COVER_CLASSES and d["confidence"] >= 0.85
           ]

            current_keys = set()
            for idx, person in enumerate(persons, start=1):
                pbox = person["box"]
                has_gloves = any(equipment_associated(pbox, g["box"], "glove") for g in gloves)
                has_cover = any(equipment_associated(pbox, h["box"], "head") for h in covers)

                missing = []
                if not has_gloves:
                    missing.append("gloves")
                if not has_cover:
                    missing.append("head_cover")

                # A simple per-frame person index; not a persistent identity tracker.
                key = f"person_{idx}"
                current_keys.add(key)
                violation = bool(missing)
                persistence[key] = persistence.get(key, 0) + 1 if violation else 0

                color = (0, 0, 255) if violation else (0, 180, 0)
                status = "VIOLATION: missing " + ", ".join(missing) if violation else "COMPLIANT"
                x1, y1, x2, y2 = pbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{key}: {status}", (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                # Log only once when the persistence threshold is crossed.
                if violation and persistence[key] == VIOLATION_PERSIST_FRAMES:
                    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    snapshot_name = f"violation_{stamp}.jpg"
                    snapshot_path = SNAPSHOTS / snapshot_name
                    cv2.imwrite(str(snapshot_path), frame)
                    append_log(now, key, ", ".join(missing), str(Path(SNAPSHOT_DIR) / snapshot_name))

            for key in list(persistence):
                if key not in current_keys:
                    persistence.pop(key, None)

            # Show detections of equipment too, to help debug the model.
            for d in detections:
                if d["label"] not in PERSON_CLASSES:
                    x1, y1, x2, y2 = d["box"]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 1)
                    cv2.putText(frame, d["label"], (x1, max(18, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 1)

            cv2.imshow("Automated Hygiene Compliance Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        camera_lock.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
