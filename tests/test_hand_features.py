import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import src.modules.build_feature_cache as feature_cache
from src.modules.hand_config import HAND_INPUT_DIM
from src.modules.hand_config import HAND_RAW_DIM as CACHE_HAND_RAW_DIM
from src.modules.hand_features import (
    HAND_RAW_DIM,
    normalize_combined_keypoints,
    result_to_hand_slots,
)
from src.modules.hand_tracker import HandFrame
from src.modules import word_extractor
from src.modules.word_extractor import CachedFeatureReader
from src.modules.features import extract_features_with_velocity


class HandFeatureTests(unittest.TestCase):
    @staticmethod
    def _hand(offset: float):
        return [
            SimpleNamespace(x=offset + index / 100.0, y=0.4, z=-index / 100.0)
            for index in range(21)
        ]

    def test_result_slots_follow_handedness(self):
        result = SimpleNamespace(
            hand_landmarks=[self._hand(0.6), self._hand(0.2)],
            handedness=[
                [SimpleNamespace(category_name="Right")],
                [SimpleNamespace(category_name="Left")],
            ],
        )

        slots, detected = result_to_hand_slots(result)

        self.assertEqual(detected.tolist(), [True, True])
        self.assertAlmostEqual(float(slots[0, 0, 0]), 0.2)
        self.assertAlmostEqual(float(slots[1, 0, 0]), 0.6)

    def test_unmirrored_video_corrects_mediapipe_handedness(self):
        result = SimpleNamespace(
            hand_landmarks=[self._hand(0.6)],
            handedness=[[SimpleNamespace(category_name="Left")]],
        )

        slots, detected = result_to_hand_slots(result, mirrored_input=False)

        self.assertEqual(detected.tolist(), [False, True])
        self.assertAlmostEqual(float(slots[1, 0, 0]), 0.6)

    def test_duplicate_handedness_fills_other_slot_by_wrist_position(self):
        result = SimpleNamespace(
            hand_landmarks=[self._hand(0.7), self._hand(0.2)],
            handedness=[
                [SimpleNamespace(category_name="Right", score=0.6)],
                [SimpleNamespace(category_name="Right", score=0.9)],
            ],
        )

        slots, detected = result_to_hand_slots(result, mirrored_input=False)

        self.assertEqual(detected.tolist(), [True, True])
        self.assertAlmostEqual(float(slots[0, 0, 0]), 0.2)
        self.assertAlmostEqual(float(slots[1, 0, 0]), 0.7)

    def test_no_hands_returns_zero_slots(self):
        slots, detected = result_to_hand_slots(
            SimpleNamespace(hand_landmarks=[], handedness=[])
        )

        self.assertEqual(slots.shape, (2, 21, 3))
        self.assertFalse(detected.any())
        self.assertFalse(slots.any())
        self.assertFalse(HandFrame(slots, detected).any_detected)

    def test_combined_features_include_both_hands_and_velocity(self):
        body = np.zeros((2, 51), dtype=np.float32)
        body[:, 5 * 3 : 6 * 3] = [100.0, 100.0, 1.0]
        body[:, 6 * 3 : 7 * 3] = [300.0, 100.0, 1.0]
        slots = np.zeros((2, 2, 21, 3), dtype=np.float32)
        slots[:, 0] = np.asarray(
            [[point.x, point.y, point.z] for point in self._hand(0.4)],
            dtype=np.float32,
        )

        normalized = normalize_combined_keypoints(
            body,
            slots.reshape(2, HAND_RAW_DIM),
            image_width=400,
            image_height=300,
        )
        features = extract_features_with_velocity(normalized)

        self.assertEqual(normalized.shape, (2, 177))
        self.assertEqual(features.shape, (2, HAND_INPUT_DIM))
        self.assertTrue(np.all(normalized[:, 114:177] == 0))

    def test_cached_reader_uses_hand_aware_dimension(self):
        expected = np.arange(2 * 30 * HAND_INPUT_DIM, dtype=np.float32).reshape(
            2, 30, HAND_INPUT_DIM
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "features.bin"
            expected.tofile(path)
            reader = CachedFeatureReader(path, n_samples=2, input_dim=HAND_INPUT_DIM)
            try:
                np.testing.assert_array_equal(reader.rows(1, 2), expected[1:2])
            finally:
                reader.close()

    def test_feature_cache_uses_metadata_video_count(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            features_path = root / "features.bin"
            labels_path = root / "labels.bin"
            video_idx_path = root / "video_idx.bin"
            videos_path = root / "videos.txt"
            info_path = root / "info.json"

            np.zeros((1, word_extractor.FIXED_SEQ_LEN, word_extractor.INPUT_DIM), dtype=np.float32).tofile(
                features_path
            )
            np.zeros(1, dtype=np.int16).tofile(labels_path)
            np.zeros(1, dtype=np.int32).tofile(video_idx_path)
            videos_path.write_text("clip", encoding="utf-8")
            info_path.write_text(
                json.dumps(
                    {
                        "n_samples": 1,
                        "n_videos": 3,
                        "n_classes": 1,
                        "feature_shape": [word_extractor.FIXED_SEQ_LEN, word_extractor.INPUT_DIM],
                        "hand_aware": False,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(word_extractor, "CACHE_FEATURES_BIN", features_path),
                patch.object(word_extractor, "CACHE_LABELS_BIN", labels_path),
                patch.object(word_extractor, "CACHE_VIDEO_IDX_BIN", video_idx_path),
                patch.object(word_extractor, "CACHE_VIDEOS_TXT", videos_path),
                patch.object(word_extractor, "CACHE_INFO_JSON", info_path),
            ):
                cache = word_extractor.load_feature_cache()

            self.assertIsNotNone(cache)
            self.assertEqual(cache["n_videos"], 3)
            cache["features"].close()

    def test_hand_cache_uses_original_video_split_universe(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            features_path = root / "features.bin"
            labels_path = root / "labels.bin"
            video_idx_path = root / "video_idx.bin"
            videos_path = root / "videos.txt"
            info_path = root / "info.json"
            val_universe = np.random.default_rng(
                word_extractor.RANDOM_SEED or 42
            ).permutation(np.arange(10, dtype=np.int32))[
                :max(1, int(10 * word_extractor.VAL_SPLIT_RATIO))
            ]
            video_ids = np.unique(
                np.concatenate((np.asarray([0, 2, 7, 9], dtype=np.int32), val_universe))
            )

            np.zeros((len(video_ids), word_extractor.FIXED_SEQ_LEN, word_extractor.HAND_INPUT_DIM), dtype=np.float32).tofile(
                features_path
            )
            np.zeros(len(video_ids), dtype=np.int16).tofile(labels_path)
            video_ids.tofile(video_idx_path)
            videos_path.write_text("a\nb\nc\nd", encoding="utf-8")
            info_path.write_text(
                json.dumps(
                    {
                        "n_samples": len(video_ids),
                        "n_videos": len(video_ids),
                        "split_n_videos": 10,
                        "n_classes": 1,
                        "feature_shape": [word_extractor.FIXED_SEQ_LEN, word_extractor.HAND_INPUT_DIM],
                        "hand_aware": True,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(word_extractor, "HAND_CACHE_FEATURES_BIN", features_path),
                patch.object(word_extractor, "HAND_CACHE_LABELS_BIN", labels_path),
                patch.object(word_extractor, "HAND_CACHE_VIDEO_IDX_BIN", video_idx_path),
                patch.object(word_extractor, "HAND_CACHE_VIDEOS_TXT", videos_path),
                patch.object(word_extractor, "HAND_CACHE_INFO_JSON", info_path),
            ):
                train_source, val_source, _ = word_extractor.prepare_data_sources(hand_aware=True)

            try:
                expected_val = np.flatnonzero(np.isin(video_ids, val_universe))
                np.testing.assert_array_equal(val_source.sample_ids, expected_val)
                self.assertGreater(len(val_source.sample_ids), 0)
                self.assertEqual(
                    len(np.intersect1d(train_source.sample_ids, val_source.sample_ids)),
                    0,
                )
            finally:
                train_source.features.close()

    def test_empty_available_validation_split_is_rejected(self):
        split_videos = np.arange(10, dtype=np.int32)
        val_videos = np.random.default_rng(
            word_extractor.RANDOM_SEED or 42
        ).permutation(split_videos)[:max(1, int(10 * word_extractor.VAL_SPLIT_RATIO))]
        train_only_video = next(video for video in split_videos if video not in val_videos)
        closed = []
        cache = {
            "features": SimpleNamespace(close=lambda: closed.append(True)),
            "labels": np.zeros(1, dtype=np.int16),
            "video_idx": np.asarray([train_only_video], dtype=np.int32),
            "n_videos": 1,
            "split_n_videos": len(split_videos),
            "n_samples": 1,
            "num_classes": 1,
        }

        with patch.object(word_extractor, "load_feature_cache", return_value=cache):
            train_source, val_source, num_classes = word_extractor.prepare_data_sources(
                hand_aware=True
            )

        self.assertIsNone(train_source)
        self.assertIsNone(val_source)
        self.assertEqual(num_classes, 0)
        self.assertEqual(closed, [True])

    def test_hand_cache_builder_writes_versioned_feature_shape(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            processed = root / "processed"
            hands = processed / "hand_landmarks"
            cache = processed / "feat_cache_hands"
            body_cache = processed / "feat_cache"
            processed.mkdir()
            hands.mkdir()
            body_cache.mkdir()
            body_videos = body_cache / "videos.txt"
            body_videos.write_text("body-cache-list", encoding="utf-8")
            body = np.zeros((2, 51), dtype=np.float32)
            body[:, 5 * 3 : 6 * 3] = [100.0, 100.0, 1.0]
            body[:, 6 * 3 : 7 * 3] = [300.0, 100.0, 1.0]
            np.save(processed / "missing.npy", body)
            np.save(processed / "clip.npy", body)
            np.save(hands / "clip.npy", np.ones((2, CACHE_HAND_RAW_DIM), dtype=np.float32))
            merged = root / "merged.json"
            gesture = {
                "gloss_id": "HELLO",
                "start": 0,
                "end": 2,
            }
            merged.write_text(
                json.dumps(
                    {
                        "missing": {
                            "content": {
                                "metaData": {"fps": 1},
                                "sign_script": {
                                    "sign_gestures_strong": [gesture]
                                },
                            }
                        },
                        "clip": {
                            "content": {
                                "metaData": {"fps": 1},
                                "sign_script": {
                                    "sign_gestures_strong": [gesture]
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(feature_cache, "MERGED_JSON_PATH", merged),
                patch.object(feature_cache, "PROCESSED_DATA_DIR", processed),
                patch.object(feature_cache, "HAND_LANDMARKS_DIR", hands),
                patch.object(feature_cache, "HAND_FEATURE_CACHE_DIR", cache),
                patch.object(feature_cache, "VIDEOS_TXT", body_videos),
                patch.object(feature_cache, "FLUSH_EVERY", 1),
            ):
                info = feature_cache.build_cache({"HELLO": 0}, limit=0, hand_aware=True)
                self.assertTrue(feature_cache.verify(info, hand_aware=True))

            self.assertEqual(info["feature_shape"], [30, HAND_INPUT_DIM])
            self.assertEqual(info["n_samples"], 1)
            self.assertEqual(info["n_videos"], 1)
            self.assertEqual(info["split_n_videos"], 2)
            np.testing.assert_array_equal(np.fromfile(cache / "video_idx.bin", dtype=np.int32), [1])
            self.assertEqual((cache / "videos.txt").read_text(encoding="utf-8"), "clip")
            self.assertEqual(body_videos.read_text(encoding="utf-8"), "body-cache-list")


if __name__ == "__main__":
    unittest.main()
