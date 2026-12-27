import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from fastapi.testclient import TestClient

from src import app as app_module
from src.modules.cslr import (
    SignCSLRModel,
    build_cslr_manifest,
    compute_wer,
    ctc_greedy_decode,
    edit_distance,
)
from src.modules.feedback import save_feedback
from src.modules.non_manual import NonManualTracker, detect_non_manual_tags
from src.modules.presets import get_presets, rank_topk_candidates
from src.modules.refiner import apply_non_manual_nuance
from src.modules.rtmpose_config import RTMPOSE_INPUT_DIM, RTMPOSE_RAW_DIM, RTMPOSE_TOTAL_POINTS
from src.modules.sign_player import (
    build_sign_dict_index,
    text_to_sign_sequence,
    tokenize_text_to_glosses,
)


class NonManualAndRefinerTests(unittest.TestCase):
    def _make_base_face_seq(self, t: int = 12) -> np.ndarray:
        seq = np.zeros((t, RTMPOSE_TOTAL_POINTS, 3), dtype=np.float32)
        # Left/right eye (face 36..41 -> 59..64, 42..47 -> 65..70)
        seq[:, 59:65, :2] = [-1.0, 0.0]
        seq[:, 59:65, 2] = 0.9
        seq[:, 65:71, :2] = [1.0, 0.0]
        seq[:, 65:71, 2] = 0.9
        # Eyebrows (40..44, 45..49)
        seq[:, 40:45, :2] = [-1.0, -0.8]
        seq[:, 40:45, 2] = 0.9
        seq[:, 45:50, :2] = [1.0, -0.8]
        seq[:, 45:50, 2] = 0.9
        # Ears & nose
        seq[:, 3, :] = [-1.5, 0.0, 0.9]
        seq[:, 4, :] = [1.5, 0.0, 0.9]
        seq[:, 0, :] = [0.0, 0.1, 0.9]
        # Mouth corners & inner lips (71, 77, 85, 89)
        seq[:, 71, :] = [-0.5, 0.9, 0.9]
        seq[:, 77, :] = [0.5, 0.9, 0.9]
        seq[:, 85, :] = [0.0, 0.85, 0.9]
        seq[:, 89, :] = [0.0, 0.95, 0.9]
        return seq

    def test_detects_question_shake_and_emphasis(self):
        seq = self._make_base_face_seq(12)
        # Raise eyebrows strongly in second half
        seq[6:, 40:50, 1] = -1.6
        # Shake head left-right-left-right
        seq[:, 0, 0] = [0.0, 0.4, -0.4, 0.4, -0.4, 0.0, 0.4, -0.4, 0.0, 0.0, 0.0, 0.0]
        # Open mouth wide
        seq[6:, 89, 1] = 1.6

        tags = detect_non_manual_tags(seq.reshape(12, RTMPOSE_RAW_DIM), baseline_brow=0.4)
        self.assertIn("의문", tags)
        self.assertIn("부정", tags)
        self.assertIn("강조", tags)

    def test_tracker_adapts_baseline_and_nuance_formatter(self):
        tracker = NonManualTracker()
        base = self._make_base_face_seq(10).reshape(10, RTMPOSE_RAW_DIM)
        self.assertIsInstance(tracker.analyze(base), list)
        self.assertEqual(apply_non_manual_nuance("병원 가다.", ["의문"]), "병원 가다?")
        self.assertEqual(apply_non_manual_nuance("여기 맞다.", ["강조"]), "여기 맞다!")
        self.assertEqual(apply_non_manual_nuance("버스 가다.", ["부정"]), "버스 가다 (부정).")


class PresetsAndFeedbackTests(unittest.TestCase):
    def test_presets_boost_matching_word_without_hiding_high_conf_outlier(self):
        presets = get_presets()
        self.assertGreaterEqual(len(presets), 4)
        id2label = {0: "버스", 1: "지갑", 2: "사과"}
        probs = np.array([0.36, 0.34, 0.30], dtype=np.float32)

        cands, top_word, _ = rank_topk_candidates(probs, id2label, preset_id="emergency", k=3)
        self.assertEqual(len(cands), 3)
        self.assertEqual(top_word, "지갑")

        # Very high outlier probability still wins
        probs_outlier = np.array([0.05, 0.05, 0.90], dtype=np.float32)
        _, top_outlier, _ = rank_topk_candidates(probs_outlier, id2label, preset_id="emergency", k=3)
        self.assertEqual(top_outlier, "사과")

    def test_save_feedback_writes_jsonl_and_npy(self):
        with tempfile.TemporaryDirectory() as tmp:
            fb_dir = Path(tmp)
            seq = np.ones((30, RTMPOSE_RAW_DIM), dtype=np.float32)
            rec = save_feedback(
                predicted="버스",
                corrected="택시",
                candidates=[{"word": "버스", "prob": 0.6}],
                preset="transit",
                window_seq=seq,
                feedback_dir=fb_dir,
            )
            log_lines = (fb_dir / "reports.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(log_lines), 1)
            loaded = json.loads(log_lines[0])
            self.assertEqual(loaded["corrected"], "택시")
            self.assertIsNotNone(rec["npy_file"])
            self.assertTrue((fb_dir / str(rec["npy_file"])).is_file())


class SignPlayerTests(unittest.TestCase):
    def test_build_index_and_text_to_sign_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npy_dir = root / "kpts"
            morph_dir = root / "morph"
            npy_dir.mkdir()
            morph_dir.mkdir()

            stem = "NIA_SL_WORD0001_REAL01_F"
            seq = np.ones((30, RTMPOSE_RAW_DIM), dtype=np.float32) * 0.8
            np.save(npy_dir / f"{stem}.npy", seq)
            (morph_dir / f"{stem}_morpheme.json").write_text(
                json.dumps(
                    {
                        "metaData": {"duration": 1.0},
                        "data": [{"start": 0.0, "end": 0.8, "attributes": [{"name": "버스"}]}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            idx_path = root / "dict.json"
            idx = build_sign_dict_index(npy_dir=npy_dir, morpheme_root=morph_dir, output_path=idx_path)
            self.assertIn("버스", idx)

            matched, missing = tokenize_text_to_glosses("버스로 어디", idx)
            self.assertEqual(matched, ["버스"])
            self.assertEqual(missing, ["어디"])

            res = text_to_sign_sequence("버스", index_path=idx_path, npy_base_dir=root, playback_fps=15)
            self.assertEqual(res["matched_words"], ["버스"])
            self.assertGreater(len(res["frames"]), 0)
            self.assertEqual(len(res["frames"][0]["body"]), 17)
            self.assertEqual(len(res["frames"][0]["left"]), 21)


class AppMvpEndpointTests(unittest.TestCase):
    def test_rest_presets_and_feedback_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(app_module, "save_feedback", return_value={"corrected": "택시"}):
                with TestClient(app_module.app) as client:
                    r_presets = client.get("/api/presets")
                    self.assertEqual(r_presets.status_code, 200)
                    self.assertGreaterEqual(len(r_presets.json()["presets"]), 4)

                    r_fb = client.post(
                        "/api/feedback",
                        json={"predicted": "버스", "corrected": "택시", "preset": "transit"},
                    )
                    self.assertEqual(r_fb.status_code, 200)
                    self.assertTrue(r_fb.json()["ok"])


class CSLRModuleTests(unittest.TestCase):
    def test_model_forward_ctc_decode_and_wer(self):
        model = SignCSLRModel(input_dim=RTMPOSE_INPUT_DIM, num_classes=5, hidden_dim=16)
        x = torch.randn(2, 20, RTMPOSE_INPUT_DIM)
        lens = torch.tensor([20, 14], dtype=torch.long)
        log_probs, out_lens = model(x, lens)

        self.assertEqual(log_probs.shape, (10, 2, 6))
        self.assertEqual(out_lens.tolist(), [10, 7])

        # Greedy decode collapses duplicates and removes blank(0)
        fake_lp = torch.full((5, 1, 4), -10.0)
        for t, cls in enumerate([0, 1, 1, 0, 2]):
            fake_lp[t, 0, cls] = 0.0
        decoded = ctc_greedy_decode(fake_lp, torch.tensor([5]), {1: "버스", 2: "가다"})
        self.assertEqual(decoded, [["버스", "가다"]])

        self.assertEqual(edit_distance(["버스", "가다"], ["버스", "오다"]), 1)
        self.assertAlmostEqual(compute_wer([["버스", "가다"]], [["버스", "오다"]]), 0.5)

    def test_build_cslr_manifest_groups_views_and_filters_short_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npy_dir = root / "kpts"
            morph_dir = root / "morph"
            npy_dir.mkdir()
            morph_dir.mkdir()

            samples = [
                ("NIA_SL_SEN0001_REAL01_F", [("돈", 0.1, 0.5), ("얼마", 0.6, 1.0)]),
                ("NIA_SL_SEN0001_REAL01_D", [("돈", 0.1, 0.5), ("얼마", 0.6, 1.0)]),
                ("NIA_SL_SEN0002_REAL01_F", [("돈", 0.1, 0.5), ("확인", 0.6, 1.0)]),
                ("NIA_SL_SEN0003_REAL01_F", [("왼쪽", 0.1, 0.5)]),  # 1 gloss -> excluded
            ]
            for stem, segs in samples:
                np.save(npy_dir / f"{stem}.npy", np.zeros((20, RTMPOSE_RAW_DIM), dtype=np.float32))
                (morph_dir / f"{stem}_morpheme.json").write_text(
                    json.dumps(
                        {
                            "metaData": {"duration": 2.0},
                            "data": [{"start": s, "end": e, "attributes": [{"name": n}]} for n, s, e in segs],
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

            out_dir = root / "cslr"
            vocab_path = root / "vocab.json"
            vocab = build_cslr_manifest(
                npy_dir=npy_dir,
                morpheme_root=morph_dir,
                output_dir=out_dir,
                vocab_path=vocab_path,
                num_classes=10,
                min_glosses=2,
            )
            self.assertEqual(vocab["n_train"] + vocab["n_val"], 3)
            self.assertEqual(vocab["num_classes"], 3)


if __name__ == "__main__":
    unittest.main()
