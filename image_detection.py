
from ultralytics import YOLO
import torch
torch.set_num_threads(8)

import cv2
import csv
import os
import json
import urllib.request
from datetime import datetime
from camera_lock import CameraInUseError, CameraLock


# ==========================================
# LOAD MODELS
# ==========================================

ppe_model = YOLO("models/ppe_best_v2.pt")
hairnet_model = YOLO("models/hairnet_best.pt")
person_model = YOLO("yolo11n.pt")


# ==========================================
# SETTINGS
# ==========================================

LOG_FILE = "violations.csv"
SNAPSHOT_DIR = "snapshots"
REQUIRED_FRAMES = 10

LIVE_MODE = os.environ.get("HYGIENEGUARD_LIVE_MODE") == "1"

LIVE_FRAME_URL = os.environ.get(
    "HYGIENEGUARD_FRAME_URL",
    "http://127.0.0.1:8000/api/live/frame"
)

LIVE_STOP_FILE = os.environ.get("HYGIENEGUARD_STOP_FILE")

MIN_CONFIDENCE = {
    "gloves": 0.35,
    "hairnet": 0.50
}

os.makedirs(SNAPSHOT_DIR, exist_ok=True)


# ==========================================
# CREATE CSV
# ==========================================

if not os.path.exists(LOG_FILE):

    with open(LOG_FILE, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Date",
            "Time",
            "Person",
            "Missing Equipment",
            "Status",
            "Snapshot"
        ])


# ==========================================
# PUBLISH LIVE FRAME
# ==========================================

def publish_live_frame(frame, detections):

    success, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 80]
    )

    if not success:
        raise RuntimeError("Could not encode the live webcam frame.")

    request = urllib.request.Request(
        LIVE_FRAME_URL,
        data=encoded.tobytes(),
        headers={
            "Content-Type": "image/jpeg",
            "X-Detection-Data": json.dumps(
                detections,
                separators=(",", ":")
            )
        },
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=5) as response:

        if response.status != 204:
            raise RuntimeError(
                f"Live frame endpoint returned HTTP {response.status}."
            )


# ==========================================
# OPEN WEBCAM
# ==========================================

camera_lock = CameraLock()

try:
    camera_lock.acquire()

except CameraInUseError as error:
    print(error)
    raise SystemExit(1)

camera = cv2.VideoCapture(0, cv2.CAP_MSMF)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():

    print("Could not open webcam")
    camera_lock.release()
    raise SystemExit

person_status = {}

print("Food Factory Hygiene Compliance Detection Started.")
print("LIVE MODE:", LIVE_MODE)
print("Press Q to quit.")
print("PPE MODEL CLASSES:", ppe_model.names)
print("HAIRNET MODEL CLASSES:", hairnet_model.names)


# ==========================================
# MAIN LOOP
# ==========================================

try:

    while True:

        if LIVE_STOP_FILE and os.path.exists(LIVE_STOP_FILE):
            break

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        output = frame.copy()

        # ======================================
        # PERSON DETECTION
        # ======================================

        person_results = person_model.predict(
            frame,
            classes=[0],
            conf=0.50,
            verbose=False
        )

        people = []

        for person_box in person_results[0].boxes:

            px1, py1, px2, py2 = map(
                int, person_box.xyxy[0]
            )

            if px2 <= px1 or py2 <= py1:
                continue

            people.append({
                "box": (px1, py1, px2, py2),
                "gloves": False,
                "hairnet": False
            })

        # ======================================
        # PPE DETECTION
        # ======================================

        ppe_boxes = []

        # Existing PPE model - GLOVES

        ppe_results = ppe_model.predict(
            frame,
            conf=0.10,
            verbose=False
        )

        for box in ppe_results[0].boxes:

            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = ppe_model.names[cls_id].lower()

            if class_name != "gloves":
                continue

            if confidence < MIN_CONFIDENCE["gloves"]:
                continue

            x1, y1, x2, y2 = map(
                int, box.xyxy[0]
            )

            ppe_boxes.append({
                "name": "gloves",
                "confidence": confidence,
                "box": (x1, y1, x2, y2)
            })

        # New hairnet model - ALL HAIRNET COLORS

        hairnet_results = hairnet_model.predict(
            frame,
            conf=0.10,
            verbose=False
        )

        for box in hairnet_results[0].boxes:

            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = hairnet_model.names[cls_id].lower()

            if class_name != "hairnet":
                continue

            if confidence < MIN_CONFIDENCE["hairnet"]:
                continue

            x1, y1, x2, y2 = map(
                int, box.xyxy[0]
            )

            ppe_boxes.append({
                "name": "hairnet",
                "confidence": confidence,
                "box": (x1, y1, x2, y2)
            })

        # ======================================
        # DEBUG INFORMATION
        # ======================================

        detected_classes = [
            (item["name"], round(item["confidence"], 2))
            for item in ppe_boxes
        ]

        print("PPE DETECTED:", detected_classes)

        # ======================================
        # PPE TO PERSON ASSOCIATION
        # ======================================

        for ppe in ppe_boxes:

            x1, y1, x2, y2 = ppe["box"]

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            candidates = []

            for index, person in enumerate(people):

                px1, py1, px2, py2 = person["box"]

                width = px2 - px1
                height = py2 - py1

                if width <= 0 or height <= 0:
                    continue

                relative_y = (cy - py1) / height

                person_center_x = (px1 + px2) / 2

                x_distance = abs(cx - person_center_x) / width

                if ppe["name"] == "hairnet":

                    # Allow hairnet boxes slightly above the person box

                    if not (-0.10 <= relative_y <= 0.60):
                        continue

                    target_y = 0.15

                elif ppe["name"] == "gloves":

                    # Gloves should be inside the person box

                    if not (
                        px1 <= cx <= px2
                        and py1 <= cy <= py2
                    ):
                        continue

                    if relative_y < 0.25:
                        continue

                    target_y = 0.70

                else:
                    continue

                y_distance = abs(relative_y - target_y)

                score = x_distance + y_distance

                candidates.append((score, index))

            if candidates:

                candidates.sort(key=lambda item: item[0])

                best_index = candidates[0][1]

                if ppe["name"] == "gloves":
                    people[best_index]["gloves"] = True

                elif ppe["name"] == "hairnet":
                    people[best_index]["hairnet"] = True

        # ======================================
        # PERSON COMPLIANCE CHECK
        # ======================================

        current_person_status = {}
        live_people = []

        for index, person in enumerate(people):

            px1, py1, px2, py2 = person["box"]

            has_gloves = person["gloves"]
            has_hairnet = person["hairnet"]

            raw_status = (
                "COMPLIANT"
                if has_gloves and has_hairnet
                else "VIOLATION"
            )

            # Initialize tracking

            if index not in person_status:

                person_status[index] = {
                    "candidate": raw_status,
                    "count": 1,
                    "confirmed": None,
                    "logged": False
                }

            else:

                state = person_status[index]

                if state["candidate"] == raw_status:
                    state["count"] += 1

                else:
                    state["candidate"] = raw_status
                    state["count"] = 1

            state = person_status[index]

            # Confirm after five consecutive frames

            if state["count"] >= REQUIRED_FRAMES:
                state["confirmed"] = raw_status

            confirmed_status = state["confirmed"]

            current_person_status[index] = True

            live_people.append({
                "person": f"Person {index + 1}",
                "box": list(person["box"]),
                "gloves": has_gloves,
                "hairnet": has_hairnet,
                "status": confirmed_status or "PENDING"
            })

            # ==================================
            # STATUS DISPLAY AND LOGGING
            # ==================================

            if confirmed_status == "COMPLIANT":

                color = (0, 200, 0)

                display_status = f"Person {index + 1}: COMPLIANT"

                state["logged"] = False

            elif confirmed_status == "VIOLATION":

                color = (0, 0, 255)

                display_status = f"Person {index + 1}: VIOLATION"

                if not state["logged"]:

                    now = datetime.now()

                    missing = []

                    if not has_gloves:
                        missing.append("Gloves")

                    if not has_hairnet:
                        missing.append("Hairnet")

                    missing_equipment = ", ".join(missing)

                    snapshot_name = (
                        f"violation_{now.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                    )

                    snapshot_path = os.path.join(
                        SNAPSHOT_DIR,
                        snapshot_name
                    )

                    cv2.imwrite(snapshot_path, frame)

                    with open(
                        LOG_FILE,
                        "a",
                        newline="",
                        encoding="utf-8"
                    ) as file:

                        writer = csv.writer(file)

                        writer.writerow([
                            now.strftime("%Y-%m-%d"),
                            now.strftime("%H:%M:%S"),
                            f"Person {index + 1}",
                            missing_equipment,
                            "VIOLATION",
                            snapshot_path
                        ])

                    print(
                        f"VIOLATION: Person {index + 1} | "
                        f"Missing: {missing_equipment}"
                    )

                    state["logged"] = True

            else:

                display_status = ""

                color = (0, 255, 255)

            # ==================================
            # DRAW PERSON BOUNDING BOX
            # ==================================

            if display_status:

                cv2.rectangle(
                    output,
                    (px1, py1),
                    (px2, py2),
                    color,
                    2
                )

                label = display_status

                (text_width, text_height), _ = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    2
                )

                label_y = max(py1, text_height + 8)

                cv2.rectangle(
                    output,
                    (px1, label_y - text_height - 8),
                    (px1 + text_width + 8, label_y + 4),
                    color,
                    -1
                )

                cv2.putText(
                    output,
                    label,
                    (px1 + 4, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )

        # ======================================
        # REMOVE OLD PERSON STATES
        # ======================================

        person_status = {
            index: state
            for index, state in person_status.items()
            if index in current_person_status
        }

        # ======================================
        # DRAW PPE BOUNDING BOXES
        # ======================================

        for ppe in ppe_boxes:

            x1, y1, x2, y2 = ppe["box"]

            class_name = ppe["name"].upper()

            confidence = ppe["confidence"]

            label = f"{class_name} {confidence:.2f}"

            ppe_color = (255, 150, 0)

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                ppe_color,
                2
            )

            (text_width, text_height), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                2
            )

            label_y = max(y1, text_height + 8)

            cv2.rectangle(
                output,
                (x1, label_y - text_height - 6),
                (x1 + text_width + 6, label_y + 3),
                ppe_color,
                -1
            )

            cv2.putText(
                output,
                label,
                (x1 + 3, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

        # ======================================
        # DISPLAY
        # ======================================

        if LIVE_MODE:

            publish_live_frame(frame, {
                "frame_width": frame.shape[1],
                "frame_height": frame.shape[0],
                "people": live_people,
                "ppe": [
                    {
                        "name": item["name"],
                        "confidence": item["confidence"],
                        "box": list(item["box"])
                    }
                    for item in ppe_boxes
                ]
            })

        else:

            cv2.imshow(
                "Food Factory Hygiene Compliance",
                output
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:

    # ==========================================
    # CLEANUP
    # ==========================================

    camera.release()
    camera_lock.release()
    cv2.destroyAllWindows()
