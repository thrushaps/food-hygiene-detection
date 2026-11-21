# Update these values to match the exact class names in your trained YOLO model.
MODEL_PATH = "yolo11n.pt"
CONFIDENCE = 0.40
CAMERA_INDEX = 0
VIOLATION_PERSIST_FRAMES = 15
SNAPSHOT_DIR = "snapshots"
LOG_FILE = "violations.csv"

# Class labels are normalized to lowercase with spaces/hyphens replaced by underscores.
PERSON_CLASSES = {"person", "worker"}
GLOVE_CLASSES = {"gloves", "glove"}
HEAD_COVER_CLASSES = {"head_cover", "headcover", "hairnet", "cap", "helmet"}
