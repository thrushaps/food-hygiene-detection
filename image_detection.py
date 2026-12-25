import urllib.error
from ultralytics import YOLO
import torch

torch.set_num_threads(8)

import cv2
import csv
import os
import json
import urllib.request
import time

from datetime import datetime
from collections import deque

from camera_lock import CameraInUseError, CameraLock


# ==========================================
# LOAD MODELS ONCE
# ==========================================

ppe_model = YOLO("models/food_hygiene_best.pt")
person_model = YOLO("yolo11n.pt")


# ==========================================
# SETTINGS
# ==========================================

LOG_FILE = "violations.csv"
SNAPSHOT_DIR = "snapshots"

LIVE_MODE = os.environ.get("HYGIENEGUARD_LIVE_MODE") == "1"

LIVE_FRAME_URL = os.environ.get(
    "HYGIENEGUARD_FRAME_URL",
    "http://127.0.0.1:8000/api/live/frame"
)

LIVE_STOP_FILE = os.environ.get("HYGIENEGUARD_STOP_FILE")
LIVE_START_FILE = os.environ.get("HYGIENEGUARD_START_FILE")
LIVE_SHUTDOWN_FILE = os.environ.get("HYGIENEGUARD_SHUTDOWN_FILE")

PPE_MODEL_CONFIDENCE = 0.10
PERSON_CONFIDENCE = 0.50

MIN_CONFIDENCE = {
    "gloves": 0.35,
    "hairnet": 0.40
}

PPE_MAX_MISSED_FRAMES = 8
PPE_MATCH_IOU = 0.20

PERSON_MATCH_IOU = 0.25
PERSON_MAX_MISSED_FRAMES = 12

STATUS_HISTORY_LENGTH = 12
STATUS_VOTE_THRESHOLD = 0.70
MIN_STATUS_SAMPLES = 6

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
# HELPER FUNCTIONS
# ==========================================

def box_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)

    intersection = iw * ih

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# ==========================================
# PUBLISH LIVE FRAME
# ==========================================

def publish_live_frame(frame, detections):

    try:

        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 70]
        )

        if not success:
            print("Could not encode live webcam frame.")
            return False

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

        with urllib.request.urlopen(request, timeout=2) as response:

            if response.status != 204:
                print(
                    "Live frame endpoint returned:",
                    response.status
                )
                return False

        return True

    except (urllib.error.URLError, TimeoutError, OSError) as error:

        print("Live frame connection issue:", error)
        return False


# ==========================================
# PERSON DETECTION
# ==========================================

def detect_people(frame):

    results = person_model.predict(
        frame,
        classes=[0],
        conf=PERSON_CONFIDENCE,
        verbose=False
    )

    detections = []

    if not results or results[0].boxes is None:
        return detections

    for box in results[0].boxes:

        coords = tuple(map(int, box.xyxy[0].tolist()))

        x1, y1, x2, y2 = coords

        if x2 > x1 and y2 > y1:
            detections.append(coords)

    return detections


# ==========================================
# PPE DETECTION
# ==========================================

def detect_ppe(frame):

    results = ppe_model.predict(
        frame,
        conf=PPE_MODEL_CONFIDENCE,
        verbose=False
    )

    detections = []

    if not results or results[0].boxes is None:
        return detections

    for box in results[0].boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = str(
            ppe_model.names[class_id]
        ).lower().strip()

        if class_name not in MIN_CONFIDENCE:
            continue

        if confidence < MIN_CONFIDENCE[class_name]:
            continue

        coords = tuple(map(int, box.xyxy[0].tolist()))

        x1, y1, x2, y2 = coords

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "name": class_name,
            "confidence": confidence,
            "box": coords,
            "missed": 0,
            "seen": True
        })

    return detections


# ==========================================
# PPE DETECTION SMOOTHING
# ==========================================

def smooth_ppe_detections(previous_tracks, current_detections):

    updated = []
    used_previous = set()

    for current in current_detections:

        best_index = None
        best_iou = 0.0

        for index, old in enumerate(previous_tracks):

            if index in used_previous:
                continue

            if old["name"] != current["name"]:
                continue

            overlap = box_iou(
                current["box"],
                old["box"]
            )

            if overlap > best_iou:
                best_iou = overlap
                best_index = index

        if best_index is not None and best_iou >= PPE_MATCH_IOU:

            old = previous_tracks[best_index]
            used_previous.add(best_index)

            old_box = old["box"]
            new_box = current["box"]

            smoothed_box = tuple(
                int(0.60 * new + 0.40 * previous)
                for previous, new in zip(old_box, new_box)
            )

            updated.append({
                **current,
                "box": smoothed_box,
                "missed": 0,
                "seen": True
            })

        else:
            updated.append(current)

    for index, old in enumerate(previous_tracks):

        if index in used_previous:
            continue

        missed = old["missed"] + 1

        if missed <= PPE_MAX_MISSED_FRAMES:

            updated.append({
                **old,
                "missed": missed,
                "seen": False
            })

    return updated


# ==========================================
# PERSON TRACKING
# ==========================================

def update_person_tracks(
    previous_tracks,
    current_boxes,
    next_id
):

    candidates = []

    for track_id, track in previous_tracks.items():

        for detection_index, detection_box in enumerate(current_boxes):

            overlap = box_iou(
                track["box"],
                detection_box
            )

            if overlap >= PERSON_MATCH_IOU:

                candidates.append((
                    overlap,
                    track_id,
                    detection_index
                ))

    candidates.sort(
        reverse=True,
        key=lambda item: item[0]
    )

    matched_tracks = set()
    matched_detections = set()
    assignments = {}

    for overlap, track_id, detection_index in candidates:

        if track_id in matched_tracks:
            continue

        if detection_index in matched_detections:
            continue

        matched_tracks.add(track_id)
        matched_detections.add(detection_index)

        assignments[detection_index] = track_id

    new_tracks = {}

    for detection_index, detection_box in enumerate(current_boxes):

        if detection_index in assignments:

            track_id = assignments[detection_index]
            track = previous_tracks[track_id]

            track["box"] = detection_box
            track["missed"] = 0

        else:

            track_id = next_id
            next_id += 1

            track = {
                "box": detection_box,
                "missed": 0,

                "history": deque(
                    maxlen=STATUS_HISTORY_LENGTH
                ),

                "gloves_history": deque(
                    maxlen=STATUS_HISTORY_LENGTH
                ),

                "hairnet_history": deque(
                    maxlen=STATUS_HISTORY_LENGTH
                ),

                "stable_gloves": False,
                "stable_hairnet": False,

                "confirmed": "PENDING",
                "logged_violation": False
            }

        new_tracks[track_id] = track

    for track_id, track in previous_tracks.items():

        if track_id in new_tracks:
            continue

        missed = track["missed"] + 1

        if missed <= PERSON_MAX_MISSED_FRAMES:

            track["missed"] = missed
            new_tracks[track_id] = track

    return new_tracks, assignments, next_id


# ==========================================
# PPE TO PERSON ASSOCIATION
# ==========================================

def associate_ppe_with_people(ppe_detections, people):

    for person in people.values():

        person["gloves"] = False
        person["hairnet"] = False

    for ppe in ppe_detections:

        x1, y1, x2, y2 = ppe["box"]

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        candidates = []

        for track_id, person in people.items():

            px1, py1, px2, py2 = person["box"]

            width = px2 - px1
            height = py2 - py1

            if width <= 0 or height <= 0:
                continue

            relative_y = (cy - py1) / height

            center_x = (px1 + px2) / 2

            x_distance = abs(cx - center_x) / width

            if ppe["name"] == "hairnet":

                if not (-0.05 <= relative_y <= 0.35):
                    continue

                if not (px1 <= cx <= px2):
                    continue

                target_y = 0.15

            elif ppe["name"] == "gloves":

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

            score = (
                x_distance +
                abs(relative_y - target_y)
            )

            candidates.append((score, track_id))

        if candidates:

            candidates.sort(key=lambda item: item[0])

            best_track_id = candidates[0][1]

            people[best_track_id][ppe["name"]] = True


# ==========================================
# DRAW BOXES
# ==========================================

def draw_box(image, box, color, label):

    x1, y1, x2, y2 = box

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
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
        image,
        (x1, label_y - text_height - 8),
        (x1 + text_width + 8, label_y + 3),
        color,
        -1
    )

    cv2.putText(
        image,
        label,
        (x1 + 4, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        2
    )

# ==========================================
# CAMERA SESSION
# ==========================================

def run_camera_session():

    camera_lock = CameraLock()

    try:
        camera_lock.acquire()

    except CameraInUseError as error:
        print(error)
        return

    camera = None

    try:
        camera = cv2.VideoCapture(0, cv2.CAP_MSMF)

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not camera.isOpened():
            print("Could not open webcam.")
            return

        person_tracks = {}
        next_person_id = 1
        ppe_tracks = []

        print("Food Factory Hygiene Compliance Detection Started.")
        print("LIVE MODE:", LIVE_MODE)
        print("PPE MODEL CLASSES:", ppe_model.names)
        print("PERSON MODEL CLASSES:", person_model.names)

        # ==========================================
        # MAIN DETECTION LOOP
        # ==========================================
        fps_start = time.time()
        fps_frames = 0
        while True:

            # Stop the current monitoring session
            if LIVE_MODE:

                if LIVE_SHUTDOWN_FILE and os.path.exists(
                    LIVE_SHUTDOWN_FILE
                ):
                    break

                if LIVE_STOP_FILE and os.path.exists(
                    LIVE_STOP_FILE
                ):
                    break

            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            output = frame.copy()

            # ======================================
            # 1. PERSON DETECTION AND TRACKING
            # ======================================

            current_person_boxes = detect_people(frame)

            person_tracks, assignments, next_person_id = (
                update_person_tracks(
                    person_tracks,
                    current_person_boxes,
                    next_person_id
                )
            )

            current_people = {}

            for detection_index, track_id in assignments.items():
                current_people[track_id] = person_tracks[track_id]

            # ======================================
            # 2. PPE DETECTION AND SMOOTHING
            # ======================================

            raw_ppe = detect_ppe(frame)

            ppe_tracks = smooth_ppe_detections(
                ppe_tracks,
                raw_ppe
            )

            # ======================================
            # 3. PPE TO PERSON ASSOCIATION
            # ======================================

            associate_ppe_with_people(
                ppe_tracks,
                current_people
            )

            # ======================================
            # 4. COMPLIANCE STATUS STABILIZATION
            # ======================================

            live_people = []

            for track_id, person in current_people.items():

                person["gloves_history"].append(
                    bool(person["gloves"])
                )

                person["hairnet_history"].append(
                    bool(person["hairnet"])
                )

                # Stabilize glove detection
                if len(person["gloves_history"]) >= MIN_STATUS_SAMPLES:

                    gloves_ratio = (
                        sum(person["gloves_history"]) /
                        len(person["gloves_history"])
                    )

                    person["stable_gloves"] = (
                        gloves_ratio >= 0.50
                    )

                # Stabilize hairnet detection
                if len(person["hairnet_history"]) >= MIN_STATUS_SAMPLES:

                    hairnet_ratio = (
                        sum(person["hairnet_history"]) /
                        len(person["hairnet_history"])
                    )

                    person["stable_hairnet"] = (
                        hairnet_ratio >= 0.50
                    )

                # Check whether histories are ready
                ready = (
                    len(person["gloves_history"]) >= MIN_STATUS_SAMPLES
                    and
                    len(person["hairnet_history"]) >= MIN_STATUS_SAMPLES
                )

                has_gloves = person["stable_gloves"]
                has_hairnet = person["stable_hairnet"]

                if ready:

                    raw_status = (
                        "COMPLIANT"
                        if has_gloves and has_hairnet
                        else "VIOLATION"
                    )

                    person["history"].append(raw_status)

                    history = list(person["history"])

                    compliant_ratio = (
                        history.count("COMPLIANT") / len(history)
                    )

                    if len(history) >= MIN_STATUS_SAMPLES:

                        if compliant_ratio >= STATUS_VOTE_THRESHOLD:
                            person["confirmed"] = "COMPLIANT"

                        elif compliant_ratio <= (
                            1.0 - STATUS_VOTE_THRESHOLD
                        ):
                            person["confirmed"] = "VIOLATION"

                else:
                    person["confirmed"] = "PENDING"

                confirmed_status = person["confirmed"]

                # Dashboard information
                live_people.append({
                    "person": f"Person {track_id}",
                    "box": list(person["box"]),
                    "gloves": has_gloves,
                    "hairnet": has_hairnet,
                    "status": confirmed_status
                })

                # ==================================
                # DRAW PERSON BOX
                # ==================================

                if confirmed_status == "COMPLIANT":
                    color = (0, 200, 0)

                elif confirmed_status == "VIOLATION":
                    color = (0, 0, 255)

                else:
                    color = (0, 255, 255)

                label = (
                    f"Person {track_id}: {confirmed_status}"
                )

                draw_box(
                    output,
                    person["box"],
                    color,
                    label
                )

                # ==================================
                # VIOLATION LOGGING
                # ==================================

                if confirmed_status == "VIOLATION":

                    if not person["logged_violation"]:

                        missing = []

                        if not has_gloves:
                            missing.append("Gloves")

                        if not has_hairnet:
                            missing.append("Hairnet")

                        missing_equipment = ", ".join(missing)

                        now = datetime.now()

                        snapshot_name = (
                            f"violation_{now.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                        )

                        snapshot_path = os.path.join(
                            SNAPSHOT_DIR,
                            snapshot_name
                        )

                        cv2.imwrite(
                            snapshot_path,
                            frame
                        )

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
                                f"Person {track_id}",
                                missing_equipment,
                                "VIOLATION",
                                snapshot_path
                            ])

                        print(
                            f"VIOLATION: Person {track_id} | "
                            f"Missing: {missing_equipment}"
                        )

                        person["logged_violation"] = True

                elif confirmed_status == "COMPLIANT":
                    person["logged_violation"] = False

            # ======================================
            # 5. DRAW PPE BOXES
            # ======================================

            live_ppe = []

            for ppe in ppe_tracks:

                if ppe["seen"]:
                    color = (255, 150, 0)
                else:
                    color = (150, 150, 150)

                label = (
                    f"{ppe['name'].upper()} "
                    f"{ppe['confidence']:.2f}"
                )

                if not ppe["seen"]:
                    label += " (held)"

                draw_box(
                    output,
                    ppe["box"],
                    color,
                    label
                )

                live_ppe.append({
                    "name": ppe["name"],
                    "confidence": ppe["confidence"],
                    "box": list(ppe["box"])
                })

            # ======================================
            # 6. DISPLAY / LIVE MONITORING
            # ======================================

            if LIVE_MODE:

                publish_live_frame(frame, {
                    "frame_width": frame.shape[1],
                    "frame_height": frame.shape[0],
                    "people": live_people,
                    "ppe": live_ppe
                })

            else:

                cv2.imshow(
                    "Food Factory Hygiene Compliance",
                    output
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                            # FPS measurement
            fps_frames += 1

            if fps_frames == 30:
                elapsed = time.time() - fps_start
                print(f"PROCESSING SPEED: {fps_frames / elapsed:.2f} FPS")
                fps_start = time.time()
                fps_frames = 0

    finally:

        # ==========================================
        # RELEASE CAMERA AFTER EACH SESSION
        # ==========================================

        if camera is not None:
            camera.release()

        camera_lock.release()

        cv2.destroyAllWindows()

        print("Camera session stopped.")


# ==========================================
# PERSISTENT WORKER
# ==========================================

def run_persistent_worker():

    print("Persistent HygieneGuard worker started.")
    print("YOLO models are loaded and ready.")

    while True:

        # Exit only when the backend shuts down
        if (
            LIVE_SHUTDOWN_FILE
            and os.path.exists(LIVE_SHUTDOWN_FILE)
        ):
            print("Worker shutdown requested.")
            break

        # Wait until the backend requests monitoring
        if not (
            LIVE_START_FILE
            and os.path.exists(LIVE_START_FILE)
        ):
            time.sleep(0.25)
            continue

        # A monitoring session has been requested
        print("Starting live monitoring session...")

        try:
            run_camera_session()

        except Exception as error:
            print("Live monitoring error:", error)

        finally:

            # Tell the backend that this session has ended
            if LIVE_START_FILE and os.path.exists(LIVE_START_FILE):
                try:
                    os.remove(LIVE_START_FILE)
                except OSError:
                    pass

            if LIVE_STOP_FILE and os.path.exists(LIVE_STOP_FILE):
                try:
                    os.remove(LIVE_STOP_FILE)
                except OSError:
                    pass

        print("Worker is waiting for the next Start request.")

    print("Persistent worker stopped.")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    if LIVE_MODE:
        run_persistent_worker()
    else:
        run_camera_session()