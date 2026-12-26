import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

from src import app as app_module
from src.modules.batch_rtmpose_pipeline import _should_skip_zip
from src.modules.refiner import AsyncSignRefiner
from src.modules.rtmpose_config import RTMPOSE_RAW_DIM, RTMPOSE_TOTAL_POINTS
from src.modules.rtmpose_extractor import (
    index_morpheme_files,
    normalize_wholebody_133,
    parse_morpheme_labels,
)


class RTMPoseExtractorTests(unittest.TestCase):
    def test_normalize_wholebody_133_centers_on_shoulders_and_keeps_missing_zero(self):
        pts = np.zeros((RTMPOSE_TOTAL_POINTS, 2), dtype=np.float32)
        scores = np.zeros(RTMPOSE_TOTAL_POINTS, dtype=np.float32)
        # Left shoulder (5) = (100, 200), Right shoulder (6) = (200, 200) -> center (150, 200), scale 100
        pts[5] = [100.0, 200.0]
        pts[6] = [200.0, 200.0]
        scores[5] = 0.9
        scores[6] = 0.9
        pts[91] = [250.0, 100.0]  # left hand wrist
        scores[91] = 0.8

        norm = normalize_wholebody_133(pts, scores).reshape(RTMPOSE_TOTAL_POINTS, 3)

        self.assertEqual(norm.shape, (RTMPOSE_TOTAL_POINTS, 3))
        self.assertAlmostEqual(float(norm[5, 0]), -0.5, places=5)
        self.assertAlmostEqual(float(norm[6, 0]), 0.5, places=5)
        self.assertAlmostEqual(float(norm[91, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(norm[91, 1]), -1.0, places=5)
        # Undetected point stays strictly zero
        self.assertTrue(np.all(norm[0] == 0.0))

    def test_normalize_wholebody_133_handles_short_input(self):
        out = normalize_wholebody_133(np.zeros((5, 2)), np.zeros(5))
        self.assertEqual(out.shape, (RTMPOSE_RAW_DIM,))
        self.assertTrue(np.all(out == 0.0))

    def test_parse_and_index_morpheme_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "01" / "SAMPLE_01_morpheme.json"
            p.parent.mkdir(parents=True)
            p.write_text(
                json.dumps(
                    {
                        "metaData": {"duration": 4.0},
                        "data": [
                            {"start": 0.5, "end": 1.5, "attributes": [{"name": "안녕"}]},
                            {"start": 2.0, "end": 1.0, "attributes": [{"name": "잘못된구간"}]},
                            {"start": 2.0, "end": 3.0, "attributes": []},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            idx = index_morpheme_files(root)
            self.assertIn("SAMPLE_01", idx)
            duration, segs = parse_morpheme_labels(idx["SAMPLE_01"])
            self.assertEqual(duration, 4.0)
            self.assertEqual(segs, [("안녕", 0.5, 1.5)])


class BatchResumeTests(unittest.TestCase):
    def test_should_skip_zip_rules(self):
        self.assertFalse(_should_skip_zip(None, retry_failed=False))
        self.assertTrue(_should_skip_zip({"completed": True}, retry_failed=False))
        self.assertTrue(_should_skip_zip({"completed": True}, retry_failed=True))

        partial_fail = {"completed": False, "done": 2905, "skipped": 0, "failed": 1}
        self.assertTrue(_should_skip_zip(partial_fail, retry_failed=False))
        self.assertFalse(_should_skip_zip(partial_fail, retry_failed=True))

        hard_error = {"completed": False, "error": "zip corrupt"}
        self.assertFalse(_should_skip_zip(hard_error, retry_failed=False))


class RefinerFallbackTests(unittest.TestCase):
    def test_seq2seq_error_logs_warning_and_falls_back(self):
        refiner = AsyncSignRefiner(use_llm=False)
        try:
            class BrokenTokenizer:
                def __call__(self, *args, **kwargs):
                    raise RuntimeError("boom")

            refiner.model = object()
            refiner.tokenizer = BrokenTokenizer()
            buf = io.StringIO()
            with redirect_stdout(buf):
                out = refiner._seq2seq_refine(["오늘", "학교"])
            self.assertEqual(out, "오늘 학교.")
            self.assertIn("boom", buf.getvalue())
        finally:
            refiner.stop()


class RTMPoseWebSocketSharedModelTests(unittest.TestCase):
    def test_rtmpose_ws_reuses_shared_models_and_feeds_798d(self):
        class FakeClassifier:
            init_count = 0
            shapes = []

            def __init__(self, input_dim, num_classes):
                FakeClassifier.init_count += 1
                self.num_classes = num_classes

            def to(self, _device):
                return self

            def load_state_dict(self, _state):
                return None

            def eval(self):
                return self

            def __call__(self, x):
                FakeClassifier.shapes.append(tuple(x.shape))
                return torch.ones((x.shape[0], self.num_classes))

        class FakeRTMPoseTracker:
            init_count = 0

            def __init__(self, mode="balanced", device="cpu"):
                FakeRTMPoseTracker.init_count += 1

            def detect_frame(self, _frame):
                norm = np.ones(RTMPOSE_RAW_DIM, dtype=np.float32) * 0.5
                raw = np.ones((RTMPOSE_TOTAL_POINTS, 3), dtype=np.float32)
                return norm, raw

        class FakeRefiner:
            def __init__(self, use_llm=True):
                self.words = []

            def push_word(self, word):
                self.words.append(word)

            def get_sentence(self):
                return " ".join(self.words)

            def stop(self):
                return None

        ok, enc = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertTrue(ok)
        jpeg = enc.tobytes()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            label_map = root / "labels.json"
            model_path = root / "rtmpose.pt"
            label_map.write_text('{"0":"안녕"}', encoding="utf-8")
            model_path.touch()

            with (
                patch.dict(os.environ, {"MT_RTMPOSE": "1"}),
                patch.object(app_module, "LABEL_MAP_PATH", label_map),
                patch.object(app_module, "RTMPOSE_SIGN_MODEL_PATH", model_path),
                patch.object(app_module, "SignLanguageClassifier", FakeClassifier),
                patch.object(app_module, "RTMPoseWholebodyTracker", FakeRTMPoseTracker),
                patch.object(app_module, "AsyncSignRefiner", FakeRefiner),
                patch.object(app_module.torch, "load", return_value={"fake": True}),
                patch.object(app_module.torch.cuda, "is_available", return_value=False),
            ):
                with TestClient(app_module.app) as client:
                    # 1차 연결
                    with client.websocket_connect("/ws") as ws:
                        res = None
                        for _ in range(30):
                            ws.send_bytes(jpeg)
                            res = ws.receive_json()
                        self.assertEqual(res["words"], "안녕")
                        self.assertEqual(len(res["keypoints"]), 17)
                        self.assertEqual(len(res["hands"]["left"]), 21)
                    # 2차 재연결 -> 모델 재로드 없이 재사용되어야 함
                    with client.websocket_connect("/ws") as ws:
                        ws.send_bytes(jpeg)
                        _ = ws.receive_json()

        self.assertEqual(FakeClassifier.init_count, 1)
        self.assertEqual(FakeRTMPoseTracker.init_count, 1)
        self.assertEqual(FakeClassifier.shapes[-1], (1, 30, 798))


if __name__ == "__main__":
    unittest.main()
