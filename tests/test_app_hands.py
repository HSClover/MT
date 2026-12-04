import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

from src import app as app_module
from src.modules.hand_features import HAND_LANDMARK_COUNT
from src.modules.hand_tracker import HandFrame


class FakeClassifier:
    calls = []

    def __init__(self, input_dim, num_classes):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.calls = []
        FakeClassifier.calls.append(self)

    def to(self, _device):
        return self

    def load_state_dict(self, _state):
        return None

    def eval(self):
        return self

    def __call__(self, inputs):
        self.calls.append(tuple(inputs.shape))
        return torch.ones((inputs.shape[0], self.num_classes))


class FakeYOLO:
    def __init__(self, _model_path):
        pass

    def __call__(self, _frame, verbose=False):
        return [SimpleNamespace(keypoints=None)]


class FakeRefiner:
    def __init__(self, use_llm=True):
        self.words = []

    def push_word(self, word):
        self.words.append(word)

    def get_sentence(self):
        return ""

    def stop(self):
        return None


class FakeHandTracker:
    frame = HandFrame(
        landmarks=np.zeros((2, HAND_LANDMARK_COUNT, 3), dtype=np.float32),
        detected=np.zeros(2, dtype=bool),
    )

    def __init__(self):
        pass

    def detect(self, _frame, _timestamp_ms, mirrored_input=True):
        return self.frame

    def close(self):
        return None


class HandWebSocketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        success, encoded = cv2.imencode(".jpg", np.zeros((480, 640, 3), dtype=np.uint8))
        if not success:
            raise RuntimeError("Could not encode the test frame")
        cls.jpeg = encoded.tobytes()

    def setUp(self):
        FakeClassifier.calls = []
        FakeHandTracker.frame = HandFrame(
            landmarks=np.zeros((2, HAND_LANDMARK_COUNT, 3), dtype=np.float32),
            detected=np.zeros(2, dtype=bool),
        )

    def _run_stream(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            label_map = root / "labels.json"
            model_path = root / "model.pt"
            hand_model_path = root / "hand.task"
            label_map.write_text('{"0":"HELLO"}', encoding="utf-8")
            model_path.touch()
            hand_model_path.touch()

            with (
                patch.dict(os.environ, {"MT_HAND_AWARE": "1"}),
                patch.object(app_module, "LABEL_MAP_PATH", label_map),
                patch.object(app_module, "HAND_SIGN_MODEL_PATH", model_path),
                patch.object(app_module, "HAND_LANDMARKER_MODEL_PATH", hand_model_path),
                patch.object(app_module, "SignLanguageClassifier", FakeClassifier),
                patch.object(app_module, "YOLO", FakeYOLO),
                patch.object(app_module, "AsyncSignRefiner", FakeRefiner),
                patch.object(app_module, "HandLandmarkTracker", FakeHandTracker),
                patch.object(app_module.torch, "load", return_value={"fake": True}),
                patch.object(app_module.torch.cuda, "is_available", return_value=False),
            ):
                with TestClient(app_module.app) as client:
                    with client.websocket_connect("/ws") as websocket:
                        response = None
                        for _ in range(30):
                            websocket.send_bytes(self.jpeg)
                            response = websocket.receive_json()
                        return response

    def test_no_detected_hands_suppresses_word_inference(self):
        response = self._run_stream()

        self.assertEqual(FakeClassifier.calls[0].calls, [])
        self.assertEqual(response["hands"], {"left": [], "right": []})
        self.assertEqual(response["words"], "")

    def test_detected_hand_is_returned_and_used_in_354d_input(self):
        left_hand = np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float32)
        left_hand[:, 0] = np.linspace(0.35, 0.55, HAND_LANDMARK_COUNT)
        left_hand[:, 1] = 0.4
        FakeHandTracker.frame = HandFrame(
            landmarks=np.stack((left_hand, np.zeros_like(left_hand))),
            detected=np.array([True, False]),
        )

        response = self._run_stream()

        self.assertEqual(FakeClassifier.calls[0].calls[-1], (1, 30, 354))
        self.assertEqual(len(response["hands"]["left"]), HAND_LANDMARK_COUNT)
        self.assertEqual(response["hands"]["right"], [])
        self.assertEqual(response["words"], "HELLO")


if __name__ == "__main__":
    unittest.main()
