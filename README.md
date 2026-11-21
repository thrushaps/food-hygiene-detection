# Automated Hygiene Compliance Detection System in Food Factory

A Python/OpenCV/YOLO mini-project prototype that reads a webcam, detects people and PPE, estimates whether each person has gloves and a head cover, displays compliance labels, and records persistent violations as snapshots plus CSV rows.

## Important model requirement

This project code does **not** include trained PPE weights. The standard general-purpose YOLO weights (for example `yolov8n.pt`) do not reliably include glove and hairnet classes. You must obtain or train a YOLO model with classes matching the labels in `config.py`, then place its weights at:

`models/ppe_best.pt`

Create the `models` folder if needed. Check the dataset/model license before using it.

## Setup (Windows)

1. Install Python 3.10 or 3.11 and VS Code.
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

7. Put your PPE model at `models/ppe_best.pt`.
8. Check class names and update the sets in `config.py`.
9. Run:

   ```powershell
   python main.py
   ```

Press **Q** to close the camera window.

## Folder structure

```text
food_hygiene_detection_project/
├── main.py
├── config.py
├── requirements.txt
├── data.yaml.example
├── README.md
├── models/
│   └── ppe_best.pt       # add your trained PPE model
├── dataset/              # optional: training data
├── snapshots/            # violation images created automatically
└── violations.csv         # event log created automatically
```

## Training a custom YOLO model (if needed)

1. Gather lawful, representative images of food-factory workers with and without the required PPE.
2. Annotate boxes for `person`, `gloves`, and `head_cover` using a tool such as Roboflow or CVAT.
3. Export the dataset in YOLO format and arrange training/validation/test splits.
4. Copy `data.yaml.example` to `data.yaml` and update paths and class names.
5. Install the same requirements, then train with a command similar to:

   ```powershell
   yolo detect train model=yolov8n.pt data=data.yaml epochs=50 imgsz=640
   ```

6. Inspect the training output, validate the model, and test it on images not used during training.
7. Copy the selected `best.pt` into `models/ppe_best.pt`.

Training is not guaranteed to work well with a small or unrepresentative dataset. Follow your dataset tool's export instructions.

## How the program works

1. Open the webcam.
2. Run YOLO on each frame.
3. Read detections and class labels.
4. Associate glove/head-cover boxes with person boxes using a simple geometric heuristic.
5. If required PPE appears missing for 15 consecutive frames, save a snapshot and append timestamp, person index, violation type, and snapshot path to `violations.csv`.
6. Draw the result and show the live frame.

## Limitations to document in your report

- PPE detection depends on the model classes, dataset quality, lighting, camera angle, and occlusion.
- The association logic is a simple heuristic, not a robust human-pose or tracking solution.
- The `person_1`, `person_2` identifiers are per-frame indexes, not persistent identities; with multiple people they can change between frames.
- The prototype treats a PPE item that is not detected as missing. This can create false violations when equipment is hidden or the model misses it.
- A real deployment needs testing, privacy safeguards, camera placement validation, and review by food-safety personnel.

## Suggested demo checklist

- Person with all required PPE.
- Person without gloves.
- Person without a head cover.
- More than one person in view.
- A violation lasting long enough to cross the persistence threshold.
- Confirm snapshot files and `violations.csv` are created.
