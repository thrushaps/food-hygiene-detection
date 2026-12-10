import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import csv
import hashlib

from datetime import datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles


app = FastAPI(
    title="Food Factory Hygiene Compliance API",
    description="Backend API for monitoring food factory hygiene compliance",
    version="1.0"
)


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_FILE = BASE_DIR / "violations.csv"
SNAPSHOT_DIR = BASE_DIR / "snapshots"
DETECTOR_SCRIPT = BASE_DIR / "image_detection.py"

MAX_FRAME_BYTES = 4 * 1024 * 1024

SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LIVE MONITORING VARIABLES
# --------------------------------------------------

live_lock = threading.Lock()
live_lifecycle_lock = threading.Lock()

live_process = None
live_frame = None

live_detections = {
    "frame_width": 640,
    "frame_height": 480,
    "people": [],
    "ppe": []
}

live_frame_number = 0

live_stop_file = None
live_start_file = None
live_shutdown_file = None

print("BACKEND FILE:", __file__)
print("BACKEND CSV PATH:", CSV_FILE)
print("CSV EXISTS:", CSV_FILE.exists())
print("SNAPSHOT DIRECTORY:", SNAPSHOT_DIR)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4200",
        "http://127.0.0.1:4200"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# STATIC SNAPSHOT DIRECTORY
# --------------------------------------------------

app.mount(
    "/snapshots",
    StaticFiles(directory=str(SNAPSHOT_DIR), check_dir=False),
    name="snapshots"
)


# --------------------------------------------------
# BASIC ROUTES
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Food Hygiene Compliance API is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# --------------------------------------------------
# VIOLATION RETENTION AND FILE HELPERS
# --------------------------------------------------

CSV_LOCK = threading.RLock()

RETENTION_DAYS = 7
CLEANUP_INTERVAL_SECONDS = 60


def _safe_snapshot_path(snapshot_value):

    if not snapshot_value:
        return None

    filename = Path(
        str(snapshot_value).replace("\\", "/")
    ).name

    if not filename:
        return None

    path = (SNAPSHOT_DIR / filename).resolve()

    try:
        path.relative_to(SNAPSHOT_DIR.resolve())

    except ValueError:
        return None

    return path


# --------------------------------------------------
# CSV ROW NORMALIZATION
# --------------------------------------------------

def _normalise_csv_row(row):

    extra = row.get(None) or []

    if extra and len(extra) >= 2:

        date = row.get("timestamp", "")
        time_value = row.get("person_id", "")
        person = row.get("violation_type", "")
        missing = row.get("snapshot", "")

        status = extra[0] or "VIOLATION"
        snapshot = extra[1] or ""

    elif "timestamp" in row and "person_id" in row:

        timestamp = row.get("timestamp", "")

        date, _, time_value = timestamp.partition(" ")

        person = row.get("person_id", "")
        missing = row.get("violation_type", "")

        status = "VIOLATION"
        snapshot = row.get("snapshot", "")

    else:

        date = row.get("Date", "")
        time_value = row.get("Time", "")
        person = row.get("Person", "")

        missing = row.get("Missing Equipment", "")

        status = row.get("Status", "VIOLATION")
        snapshot = row.get("Snapshot", "")

    timestamp_text = f"{date} {time_value}".strip()

    identity = "|".join([
        timestamp_text,
        str(person),
        str(missing),
        str(snapshot)
    ])

    record_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:20]

    return {
        "id": record_id,
        "Date": date,
        "Time": time_value,
        "Person": person,
        "Missing Equipment": missing,
        "Status": status,
        "Snapshot": snapshot
    }


# --------------------------------------------------
# READ CSV
# --------------------------------------------------

def _read_csv_rows():

    if not CSV_FILE.exists():
        return [], []

    with CSV_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        fieldnames = reader.fieldnames or [
            "timestamp",
            "person_id",
            "violation_type",
            "snapshot"
        ]

        rows = list(reader)

    return fieldnames, rows


# --------------------------------------------------
# WRITE CSV
# --------------------------------------------------

def _write_csv_rows(fieldnames, rows):

    temp_file = CSV_FILE.with_suffix(
        CSV_FILE.suffix + ".tmp"
    )

    with temp_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(fieldnames)

        for row in rows:

            values = [
                row.get(name, "")
                for name in fieldnames
            ]

            values.extend(row.get(None) or [])

            writer.writerow(values)

    temp_file.replace(CSV_FILE)


# --------------------------------------------------
# DATE AND TIME PARSING
# --------------------------------------------------

def _parse_record_datetime(record):

    text = (
        f"{record.get('Date', '')} "
        f"{record.get('Time', '')}"
    ).strip()

    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%d-%m-%Y %H:%M:%S"
    ):

        try:
            return datetime.strptime(text, fmt)

        except ValueError:
            pass

    return None


# --------------------------------------------------
# AUTOMATIC SEVEN-DAY CLEANUP
# --------------------------------------------------

def cleanup_expired_violations():

    cutoff = datetime.now() - timedelta(
        days=RETENTION_DAYS
    )

    with CSV_LOCK:

        fieldnames, rows = _read_csv_rows()

        if not rows:
            return 0

        kept_rows = []
        deleted = 0

        for row in rows:

            record = _normalise_csv_row(row)

            recorded_at = _parse_record_datetime(record)

            if (
                recorded_at is not None
                and recorded_at <= cutoff
            ):

                snapshot_path = _safe_snapshot_path(
                    record.get("Snapshot", "")
                )

                if snapshot_path and snapshot_path.is_file():

                    try:
                        snapshot_path.unlink()

                    except OSError as error:
                        print(
                            "Could not delete expired snapshot:",
                            error
                        )

                deleted += 1

            else:
                kept_rows.append(row)

        if deleted:

            _write_csv_rows(
                fieldnames,
                kept_rows
            )

            print(
                f"Automatic cleanup removed {deleted} expired violation(s)."
            )

        return deleted


def _cleanup_worker():

    while True:

        try:
            cleanup_expired_violations()

        except Exception as error:
            print(
                "Automatic violation cleanup error:",
                error
            )

        time.sleep(CLEANUP_INTERVAL_SECONDS)


@app.on_event("startup")
def start_violation_cleanup():

    thread = threading.Thread(
        target=_cleanup_worker,
        name="violation-retention-cleanup",
        daemon=True
    )

    thread.start()


# --------------------------------------------------
# GET VIOLATION RECORDS
# --------------------------------------------------

@app.get("/api/violations")
def get_violations():

    with CSV_LOCK:
        _, raw_records = _read_csv_rows()

    records = []

    for row in raw_records:

        record = _normalise_csv_row(row)

        snapshot_path = _safe_snapshot_path(
            record["Snapshot"]
        )

        filename = (
            snapshot_path.name
            if snapshot_path
            else ""
        )

        snapshot_url = (
            f"/snapshots/{filename}"
            if (
                snapshot_path
                and snapshot_path.is_file()
            )
            else None
        )

        records.append({
            **record,
            "snapshot_url": snapshot_url,
            "date": record["Date"],
            "time": record["Time"],
            "person": record["Person"],
            "missing_equipment": record["Missing Equipment"],
            "status": record["Status"],
            "snapshot": record["Snapshot"]
        })

    return records


# --------------------------------------------------
# DELETE SINGLE VIOLATION
# --------------------------------------------------

@app.delete("/api/violations/{record_id}")
def delete_violation(record_id: str):

    with CSV_LOCK:

        fieldnames, rows = _read_csv_rows()

        kept_rows = []
        deleted_row = None

        for row in rows:

            if (
                deleted_row is None
                and _normalise_csv_row(row)["id"] == record_id
            ):

                deleted_row = row

            else:
                kept_rows.append(row)

        if deleted_row is None:

            raise HTTPException(
                status_code=404,
                detail="Violation record not found."
            )

        _write_csv_rows(
            fieldnames,
            kept_rows
        )

    record = _normalise_csv_row(deleted_row)

    snapshot_path = _safe_snapshot_path(
        record.get("Snapshot", "")
    )

    if snapshot_path and snapshot_path.is_file():

        try:
            snapshot_path.unlink()

        except OSError as error:

            raise HTTPException(
                status_code=500,
                detail=(
                    "Record deleted, but snapshot "
                    f"could not be removed: {error}"
                )
            ) from error

    return {
        "message": "Violation deleted successfully."
    }


# --------------------------------------------------
# DELETE ALL VIOLATIONS
# --------------------------------------------------

@app.delete("/api/violations")
def delete_all_violations():

    with CSV_LOCK:

        fieldnames, rows = _read_csv_rows()

        snapshot_paths = [
            _safe_snapshot_path(
                _normalise_csv_row(row).get("Snapshot", "")
            )
            for row in rows
        ]

        _write_csv_rows(
            fieldnames,
            []
        )

    deleted_images = 0

    for path in snapshot_paths:

        if path and path.is_file():

            try:
                path.unlink()
                deleted_images += 1

            except OSError as error:
                print(
                    "Could not delete snapshot:",
                    path,
                    error
                )

    return {
        "message": "All violation records deleted.",
        "deleted_records": len(rows),
        "deleted_snapshots": deleted_images
    }


# --------------------------------------------------
# DASHBOARD STATISTICS
# --------------------------------------------------

@app.get("/api/stats")
def get_stats():

    violations = get_violations()

    return {
        "total_violations": len(violations),
        "total_records": len(violations),
        "status": "active"
    }


# --------------------------------------------------
# START LIVE DETECTOR
# PERSISTENT YOLO WORKER
# --------------------------------------------------

def start_live_detector():

    with live_lifecycle_lock:
        _start_live_detector()


def _start_live_detector():

    global live_process
    global live_frame
    global live_detections
    global live_frame_number
    global live_stop_file
    global live_start_file
    global live_shutdown_file

    with live_lock:

        # Reuse existing worker if it is alive
        if (
            live_process is not None
            and live_process.poll() is None
        ):

            if (
                live_shutdown_file
                and os.path.exists(live_shutdown_file)
            ):
                os.remove(live_shutdown_file)

            if (
                live_stop_file
                and os.path.exists(live_stop_file)
            ):
                os.remove(live_stop_file)

            if live_start_file:
                Path(live_start_file).touch()

            live_frame = None

            live_detections = {
                "frame_width": 640,
                "frame_height": 480,
                "people": [],
                "ppe": []
            }

            live_frame_number = 0

            return

        # Create control files for a new worker
        token = uuid.uuid4().hex
        temp_dir = tempfile.gettempdir()

        live_stop_file = os.path.join(
            temp_dir,
            f"hygieneguard-stop-{token}"
        )

        live_start_file = os.path.join(
            temp_dir,
            f"hygieneguard-start-{token}"
        )

        live_shutdown_file = os.path.join(
            temp_dir,
            f"hygieneguard-shutdown-{token}"
        )

        environment = os.environ.copy()

        environment["HYGIENEGUARD_LIVE_MODE"] = "1"
        environment["HYGIENEGUARD_STOP_FILE"] = live_stop_file
        environment["HYGIENEGUARD_START_FILE"] = live_start_file
        environment["HYGIENEGUARD_SHUTDOWN_FILE"] = live_shutdown_file

        environment["HYGIENEGUARD_FRAME_URL"] = (
            os.environ.get("HYGIENEGUARD_FRAME_URL")
            or "http://127.0.0.1:8000/api/live/frame"
        )

        try:

            live_process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(DETECTOR_SCRIPT)
                ],
                cwd=str(BASE_DIR),
                env=environment
            )

        except OSError as error:

            live_process = None

            raise HTTPException(
                status_code=503,
                detail=(
                    "Could not start the Python detector: "
                    f"{error}"
                )
            ) from error

        live_frame = None

        live_detections = {
            "frame_width": 640,
            "frame_height": 480,
            "people": [],
            "ppe": []
        }

        live_frame_number = 0

        # Signal the worker to open the camera
        Path(live_start_file).touch()


# --------------------------------------------------
# STOP LIVE DETECTOR
# RELEASE CAMERA, KEEP YOLO MODELS LOADED
# --------------------------------------------------

def stop_live_detector():

    with live_lifecycle_lock:
        _stop_live_detector()


def _stop_live_detector():

    global live_frame
    global live_detections

    with live_lock:

        process = live_process
        stop_file = live_stop_file
        start_file = live_start_file

        if (
            process is not None
            and process.poll() is None
            and stop_file
        ):

            Path(stop_file).touch()

    # Wait until the detector releases the camera
    if (
        process is not None
        and process.poll() is None
        and start_file
    ):

        deadline = time.time() + 8

        while (
            time.time() < deadline
            and process.poll() is None
            and os.path.exists(start_file)
        ):

            time.sleep(0.05)

    with live_lock:

        live_frame = None

        live_detections = {
            "frame_width": 640,
            "frame_height": 480,
            "people": [],
            "ppe": []
        }


# --------------------------------------------------
# LIVE STATUS
# --------------------------------------------------

def get_live_status():

    with live_lock:

        process = live_process

        if process is None:
            status = "stopped"

        elif process.poll() is not None:
            status = "error"

        elif (
            live_start_file
            and not os.path.exists(live_start_file)
        ):
            status = "stopped"

        elif live_frame is None:
            status = "starting"

        else:
            status = "running"

        return {
            "status": status,
            "frame_number": live_frame_number,
            "detections": live_detections
        }


# --------------------------------------------------
# START LIVE MONITORING API
# --------------------------------------------------

@app.post("/api/live/start")
def start_live_monitoring():

    start_live_detector()

    return get_live_status()


# --------------------------------------------------
# STOP LIVE MONITORING API
# --------------------------------------------------

@app.post("/api/live/stop")
def stop_live_monitoring():

    stop_live_detector()

    return get_live_status()


# --------------------------------------------------
# RECEIVE WEBCAM FRAMES
# --------------------------------------------------

@app.post("/api/live/frame", status_code=204)
async def receive_live_frame(request: Request):

    global live_frame
    global live_detections
    global live_frame_number

    content_length = request.headers.get(
        "content-length"
    )

    if (
        content_length
        and int(content_length) > MAX_FRAME_BYTES
    ):

        raise HTTPException(
            status_code=413,
            detail="Live frame is too large."
        )

    frame = await request.body()

    if (
        not frame
        or len(frame) > MAX_FRAME_BYTES
    ):

        raise HTTPException(
            status_code=413,
            detail="Live frame is empty or too large."
        )

    try:

        detections = json.loads(
            request.headers.get(
                "x-detection-data",
                "{}"
            )
        )

    except json.JSONDecodeError as error:

        raise HTTPException(
            status_code=400,
            detail="Live detection metadata is not valid JSON."
        ) from error

    if not isinstance(detections, dict):

        raise HTTPException(
            status_code=400,
            detail=(
                "Live detection metadata must be "
                "a JSON object."
            )
        )

    with live_lock:

        live_frame = frame
        live_detections = detections

        live_frame_number += 1

    return Response(status_code=204)


# --------------------------------------------------
# LIVE VIDEO STREAM
# --------------------------------------------------

def live_frame_stream():

    last_frame_number = 0

    while True:

        with live_lock:

            current_frame = live_frame
            current_frame_number = live_frame_number
            process = live_process

            stopped = (
                live_start_file is not None
                and not os.path.exists(live_start_file)
            )

        if (
            current_frame is not None
            and current_frame_number != last_frame_number
        ):

            last_frame_number = current_frame_number

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: "
                + str(len(current_frame)).encode("ascii")
                + b"\r\n\r\n"
                + current_frame
                + b"\r\n"
            )

        elif (
            process is None
            or process.poll() is not None
            or stopped
        ):

            return

        else:

            time.sleep(0.05)


@app.get("/api/live/stream")
def get_live_stream():

    start_live_detector()

    return StreamingResponse(
        live_frame_stream(),
        media_type=(
            "multipart/x-mixed-replace; boundary=frame"
        )
    )


# --------------------------------------------------
# LIVE DETECTION API
# --------------------------------------------------

@app.get("/api/live/detections")
def get_live_detections():

    return get_live_status()


# --------------------------------------------------
# APPLICATION SHUTDOWN
# --------------------------------------------------

@app.on_event("shutdown")
def stop_detector_on_shutdown():

    global live_process

    with live_lifecycle_lock:

        process = live_process

        if (
            process is not None
            and process.poll() is None
        ):

            if live_shutdown_file:
                Path(live_shutdown_file).touch()

            if live_stop_file:
                Path(live_stop_file).touch()

            try:

                process.wait(timeout=12)

            except subprocess.TimeoutExpired:

                process.terminate()

                try:

                    process.wait(timeout=5)

                except subprocess.TimeoutExpired:

                    process.kill()
                    process.wait(timeout=5)

        live_process = None