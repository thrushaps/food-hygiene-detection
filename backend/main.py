
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import csv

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

print("BACKEND FILE:", __file__)
print("BACKEND CSV PATH:", CSV_FILE)
print("CSV EXISTS:", CSV_FILE.exists())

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
# VIOLATION RECORDS
# --------------------------------------------------

@app.get("/api/violations")
def get_violations():

    if not CSV_FILE.exists():
        return []

    with open(
        CSV_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        records = list(csv.DictReader(file))

    for record in records:

        snapshot = record.get("Snapshot", "")

        if snapshot:

            filename = Path(
                snapshot.replace("\\", "/")
            ).name

            snapshot_path = SNAPSHOT_DIR / filename

            record["snapshot_url"] = (
                f"/snapshots/{filename}"
                if snapshot_path.is_file()
                else None
            )

        else:
            record["snapshot_url"] = None

    return records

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

    with live_lock:

        if (
            live_process is not None
            and live_process.poll() is None
        ):
            return

        live_stop_file = os.path.join(
            tempfile.gettempdir(),
            f"hygieneguard-stop-{uuid.uuid4().hex}"
        )

        environment = os.environ.copy()

        environment["HYGIENEGUARD_LIVE_MODE"] = "1"

        environment["HYGIENEGUARD_STOP_FILE"] = live_stop_file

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
                detail=f"Could not start the Python detector: {error}"
            ) from error

        live_frame = None

        live_detections = {
            "frame_width": 640,
            "frame_height": 480,
            "people": [],
            "ppe": []
        }

        live_frame_number = 0

# --------------------------------------------------
# STOP LIVE DETECTOR
# --------------------------------------------------

def stop_live_detector():

    with live_lifecycle_lock:
        _stop_live_detector()

def _stop_live_detector():

    global live_process
    global live_frame
    global live_detections
    global live_stop_file

    with live_lock:

        process = live_process
        stop_file = live_stop_file

        if (
            process is not None
            and process.poll() is None
            and stop_file
        ):
            Path(stop_file).touch()

    if (
        process is not None
        and process.poll() is None
    ):

        try:

            process.wait(timeout=15)

        except subprocess.TimeoutExpired:

            process.terminate()

            try:

                process.wait(timeout=5)

            except subprocess.TimeoutExpired:

                process.kill()
                process.wait(timeout=5)

    with live_lock:

        if live_process is process:

            live_process = None
            live_frame = None

            live_detections = {
                "frame_width": 640,
                "frame_height": 480,
                "people": [],
                "ppe": []
            }

            live_stop_file = None

            if (
                stop_file
                and os.path.exists(stop_file)
            ):
                os.remove(stop_file)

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
# START API
# --------------------------------------------------

@app.post("/api/live/start")
def start_live_monitoring():

    start_live_detector()

    return get_live_status()

# --------------------------------------------------
# STOP API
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

    content_length = request.headers.get("content-length")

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
            request.headers.get("x-detection-data", "{}")
        )

    except json.JSONDecodeError as error:

        raise HTTPException(
            status_code=400,
            detail="Live detection metadata is not valid JSON."
        ) from error

    if not isinstance(detections, dict):

        raise HTTPException(
            status_code=400,
            detail="Live detection metadata must be a JSON object."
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
        ):

            return

        else:

            time.sleep(0.05)

@app.get("/api/live/stream")
def get_live_stream():

    start_live_detector()

    return StreamingResponse(
        live_frame_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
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

    stop_live_detector()
    