# Automated Hygiene Compliance Detection System in Food Factory

A Python/OpenCV/YOLO mini-project prototype that reads a webcam, detects people and PPE, estimates whether each person has gloves and a head cover, displays compliance labels, and records persistent violations as snapshots plus CSV rows.

## Important model requirement

The existing detector uses these model files and does not require retraining:

- PPE detection: `models/ppe_best_v2.pt`
- Person detection: `yolo11n.pt`

## Setup (Windows)

1. Install Python and Node.js/npm.
2. Open this project folder in VS Code.
3. Open **Terminal → New Terminal**.
4. Create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

5. Activate it:

   ```powershell
   .venv\Scripts\activate
   ```

6. Install packages:

   ```powershell
   python -m pip install -r requirements.txt
   ```

7. Install frontend packages:

   ```powershell
   cd frontend
   npm ci
   ```

## Run the complete dashboard

Start the backend from the repository root in one terminal:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Start Angular from a second terminal:

```powershell
cd frontend
npm start -- --host 127.0.0.1 --port 4200
```

Open `http://localhost:4200/` and select **Live Monitoring** to start the webcam detector and display its live feed. Leaving that page stops the API-managed detector and releases the camera.

To use the existing standalone desktop detector instead, stop live monitoring in the dashboard and run this from the repository root:

```powershell
python image_detection.py
```

The standalone detector and dashboard live feed share a camera lock; do not run both against the webcam at the same time. Press **Q** to close the standalone camera window.

## Folder structure

```text
food_hygiene_detection_project/
├── main.py
├── image_detection.py
├── camera_lock.py
├── config.py
├── requirements.txt
├── data.yaml.example
├── README.md
├── models/
│   └── ppe_best_v2.pt    # existing PPE model
├── yolo11n.pt            # existing person model
├── backend/
│   └── main.py
├── frontend/
├── dataset/              # optional: training data
├── snapshots/            # violation images created automatically
└── violations.csv         # event log created automatically
```

## Training a custom YOLO model (if needed)

This optional training guidance is not part of the dashboard setup. The current detector uses the existing model files listed above; do not retrain or replace them to run this project.

1. Gather lawful, representative images of food-factory workers with and without the required PPE.
2. Annotate boxes for `person`, `gloves`, and `head_cover` using a tool such as Roboflow or CVAT.
3. Export the dataset in YOLO format and arrange training/validation/test splits.
4. Copy `data.yaml.example` to `data.yaml` and update paths and class names.
5. Install the same requirements, then train with a command similar to:

   ```powershell
   yolo detect train model=yolov8n.pt data=data.yaml epochs=50 imgsz=640
   ```

6. Inspect the training output, validate the model, and test it on images not used during training.
7. Copy the selected `best.pt` into `models/ppe_best_v2.pt` only if you intentionally replace the current PPE model.

Training is not guaranteed to work well with a small or unrepresentative dataset. Follow your dataset tool's export instructions.

## How the active detector works

1. `image_detection.py` loads the existing PPE and person models and opens the webcam.
2. The detector associates glove and hairnet detections with people and confirms each status after five consecutive frames.
3. Violations are appended using the existing CSV columns and snapshots are saved in `snapshots/`.
4. In standalone mode, annotated frames appear in the Python window. In dashboard mode, the same detection process publishes frames and detections to FastAPI for the Angular live feed.

## Limitations to document in your report

- PPE detection depends on the model classes, dataset quality, lighting, camera angle, and occlusion.
- The association logic is a simple heuristic, not a robust human-pose or tracking solution.
- The `Person 1`, `Person 2` identifiers are per-frame indexes, not persistent identities; with multiple people they can change between frames.
- The prototype treats a PPE item that is not detected as missing. This can create false violations when equipment is hidden or the model misses it.
- A real deployment needs testing, privacy safeguards, camera placement validation, and review by food-safety personnel.

## Suggested demo checklist

- Person with all required PPE.
- Person without gloves.
- Person without a head cover.
- More than one person in view.
- A violation lasting long enough to cross the persistence threshold.
- Confirm snapshot files and `violations.csv` are created.
