
import sys
import types
import unittest
from unittest.mock import Mock

# Use a dummy YOLO class so tests do not load the actual model files.
# This allows unit tests to run without opening the webcam or loading weights.

ultralytics_stub = types.ModuleType("ultralytics")


class DummyYOLO:
    def __init__(self, model_path):
        self.names = (
            {0: "gloves", 1: "hairnet"}
            if "food_hygiene" in model_path
            else {0: "person"}
        )

    def predict(self, *args, **kwargs):
        return []


ultralytics_stub.YOLO = DummyYOLO
sys.modules["ultralytics"] = ultralytics_stub

import image_detection as detector
from camera_lock import CameraLock, CameraInUseError


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------

class FakeCoordinates:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeBox:
    def __init__(self, coords, class_id=0, confidence=0.90):
        self.xyxy = [FakeCoordinates(coords)]
        self.cls = [class_id]
        self.conf = [confidence]


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    def __init__(self, names, boxes):
        self.names = names
        self.predict = Mock(return_value=[FakeResult(boxes)])


# --------------------------------------------------
# UNIT TESTS
# --------------------------------------------------

class HygieneGuardUnitTests(unittest.TestCase):

    # UT-01: Identical boxes should have IoU 1.0
    def test_iou_identical_boxes(self):
        result = detector.box_iou(
            (0, 0, 100, 100),
            (0, 0, 100, 100)
        )
        self.assertAlmostEqual(result, 1.0)

    # UT-02: Non-overlapping boxes should have IoU 0
    def test_iou_no_overlap(self):
        result = detector.box_iou(
            (0, 0, 50, 50),
            (60, 60, 100, 100)
        )
        self.assertEqual(result, 0.0)

    # UT-03: Partial overlap calculation
    def test_iou_partial_overlap(self):
        result = detector.box_iou(
            (0, 0, 10, 10),
            (5, 5, 15, 15)
        )
        self.assertAlmostEqual(result, 25 / 175)

    # UT-04: Zero-area boxes should return 0
    def test_iou_zero_area(self):
        result = detector.box_iou(
            (10, 10, 10, 10),
            (0, 0, 20, 20)
        )
        self.assertEqual(result, 0.0)

    # UT-05: New person detection should create a new track
    def test_new_person_track(self):
        tracks, assignments, next_id = detector.update_person_tracks(
            {},
            [(10, 10, 100, 150)],
            1
        )

        self.assertIn(1, tracks)
        self.assertEqual(assignments, {})
        self.assertEqual(next_id, 2)
        self.assertEqual(tracks[1]["confirmed"], "PENDING")

    # UT-06: Existing person should retain the same ID
    def test_existing_person_track(self):
        previous = {
            1: {
                "box": (10, 10, 100, 150),
                "missed": 0,
                "history": detector.deque(maxlen=12),
                "gloves_history": detector.deque(maxlen=12),
                "hairnet_history": detector.deque(maxlen=12),
                "stable_gloves": False,
                "stable_hairnet": False,
                "confirmed": "PENDING",
                "logged_violation": False
            }
        }

        tracks, assignments, next_id = detector.update_person_tracks(
            previous,
            [(12, 12, 102, 152)],
            2
        )

        self.assertIn(1, tracks)
        self.assertEqual(assignments, {0: 1})
        self.assertEqual(tracks[1]["missed"], 0)
        self.assertEqual(next_id, 2)

    # UT-07: Missing person track should be retained temporarily
    def test_person_track_retention(self):
        previous = {
            1: {
                "box": (10, 10, 100, 150),
                "missed": 0,
                "history": detector.deque(maxlen=12),
                "gloves_history": detector.deque(maxlen=12),
                "hairnet_history": detector.deque(maxlen=12),
                "stable_gloves": False,
                "stable_hairnet": False,
                "confirmed": "PENDING",
                "logged_violation": False
            }
        }

        tracks, assignments, _ = detector.update_person_tracks(
            previous,
            [],
            2
        )

        self.assertIn(1, tracks)
        self.assertEqual(tracks[1]["missed"], 1)
        self.assertEqual(assignments, {})

    # UT-08: PPE box should be smoothed between frames
    def test_ppe_box_smoothing(self):
        previous = [{
            "name": "gloves",
            "confidence": 0.90,
            "box": (0, 0, 10, 10),
            "missed": 0,
            "seen": True
        }]

        current = [{
            "name": "gloves",
            "confidence": 0.95,
            "box": (2, 2, 12, 12),
            "missed": 0,
            "seen": True
        }]

        result = detector.smooth_ppe_detections(
            previous,
            current
        )

        self.assertEqual(result[0]["box"], (1, 1, 11, 11))
        self.assertTrue(result[0]["seen"])

    # UT-09: Unmatched PPE should be retained for a limited time
    def test_ppe_retention(self):
        previous = [{
            "name": "hairnet",
            "confidence": 0.90,
            "box": (20, 20, 40, 40),
            "missed": 0,
            "seen": True
        }]

        result = detector.smooth_ppe_detections(previous, [])

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["missed"], 1)
        self.assertFalse(result[0]["seen"])

    # UT-10: PPE should be associated with the correct person
    def test_ppe_person_association(self):
        people = {
            1: {
                "box": (0, 0, 100, 200)
            }
        }

        ppe = [
            {
                "name": "hairnet",
                "box": (40, 10, 60, 30)
            },
            {
                "name": "gloves",
                "box": (40, 130, 60, 150)
            }
        ]

        detector.associate_ppe_with_people(ppe, people)

        self.assertTrue(people[1]["hairnet"])
        self.assertTrue(people[1]["gloves"])

    # UT-11: Person detection should ignore invalid boxes
    def test_person_detection_filters_invalid_boxes(self):
        detector.person_model = FakeModel(
            {0: "person"},
            [
                FakeBox((10, 10, 100, 150)),
                FakeBox((20, 20, 20, 100))
            ]
        )

        result = detector.detect_people(None)

        self.assertEqual(result, [(10, 10, 100, 150)])

    # UT-12: PPE detection should filter classes and low confidence
    def test_ppe_detection_filters_invalid_results(self):
        detector.ppe_model = FakeModel(
            {
                0: "gloves",
                1: "hairnet",
                2: "person"
            },
            [
                FakeBox((10, 10, 40, 40), 0, 0.90),
                FakeBox((50, 50, 80, 80), 1, 0.90),
                FakeBox((10, 10, 40, 40), 0, 0.20),
                FakeBox((10, 10, 40, 40), 2, 0.99),
                FakeBox((20, 20, 20, 50), 0, 0.90)
            ]
        )

        result = detector.detect_ppe(None)

        self.assertEqual(len(result), 2)
        self.assertEqual(
            [item["name"] for item in result],
            ["gloves", "hairnet"]
        )


# --------------------------------------------------
# CAMERA LOCK TEST
# --------------------------------------------------

class CameraLockTests(unittest.TestCase):

    def test_camera_lock_acquire_and_release(self):
        lock = CameraLock()

        try:
            lock.acquire()
            self.assertIsNotNone(lock._file)
        finally:
            lock.release()

        self.assertIsNone(lock._file)


# --------------------------------------------------
# RUN ALL TESTS
# --------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
