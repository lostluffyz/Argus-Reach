"""Unit tests for preview sizing, resume planning, calibration persistence, and checkpoint sync."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.collect_hand_dataset import build_remaining_collection_plan
from scripts.inspect_hand_dataset import inspect_dataset
from src.camera.display import compute_display_size
from src.gaze import (
    FIVE_POINT_TARGETS,
    GazeCalibrationProfile,
    GazeCalibrator,
    validate_calibration_profile,
)
from src.hand import DEFAULT_SELECTED_CHECKPOINT_PATH
from src.hand.dataset import TRAINABLE_GESTURE_CLASSES, assign_grouped_splits, compute_landmark_hash, export_prepared_dataset
from src.hand.geometry_features import SCHEMA_V1_63D, extract_feature_vector
from src.hand.training import TrainingConfig, compare_feature_schemas
from tests.test_dataset_and_training import _pointing_hand


class TestDisplayAndWorkflows(unittest.TestCase):
    """Verify aspect-preserving display sizing, resume logic, and checkpoint/calib sync."""

    def test_compute_display_size_preserves_4_to_3_aspect_ratio(self) -> None:
        w_full, h_full = compute_display_size(640, 480, screen_size=(1920, 1080))
        self.assertEqual((w_full, h_full), (1200, 900))
        self.assertAlmostEqual(w_full / h_full, 640 / 480, places=3)

        w_small, h_small = compute_display_size(640, 480, screen_size=(1366, 768))
        self.assertLessEqual(w_small, 1200)
        self.assertLessEqual(h_small, 768)
        self.assertAlmostEqual(w_small / h_small, 640 / 480, places=2)

        w_canvas, h_canvas = compute_display_size(1200, 900, screen_size=(1366, 768))
        self.assertLessEqual(w_canvas, 1366 * 0.88)
        self.assertLessEqual(h_canvas, 768 * 0.86)
        self.assertAlmostEqual(w_canvas / h_canvas, 1200 / 900, places=2)

    def test_resume_plan_skips_completed_classes_and_handles_partial(self) -> None:
        counts = Counter({"open_palm": 100, "closed_fist": 70})
        hand_counts = Counter(
            {
                ("open_palm", "Right"): 50,
                ("open_palm", "Left"): 50,
                ("closed_fist", "Right"): 50,
                ("closed_fist", "Left"): 20,
            }
        )
        plan = build_remaining_collection_plan(counts, hand_counts, target_per_hand=50)
        labels_in_plan = [p[0] for p in plan]
        self.assertNotIn("open_palm", labels_in_plan)
        self.assertEqual(plan[0], ("closed_fist", "LEFT", 20))

    def test_gaze_calibration_persistence_validation_and_target_layout(self) -> None:
        target_dict = {name: (tx, ty) for name, tx, ty in FIVE_POINT_TARGETS}
        # User physical left corresponds to left side of screen (x < 0.5)
        self.assertLess(target_dict["USER_LEFT"][0], 0.5)
        self.assertGreater(target_dict["USER_RIGHT"][0], 0.5)

        cal = GazeCalibrator(mode="5_point")
        # Incomplete calibration must raise ValueError
        with self.assertRaises(ValueError):
            cal.finalize()

        for _ in range(5):
            cal.add_sample("CENTER", iris_rel_x=0.50, iris_rel_y=0.50, ear=0.31)
            cal.add_sample("USER_LEFT", iris_rel_x=0.72, iris_rel_y=0.50, ear=0.31)
            cal.add_sample("USER_RIGHT", iris_rel_x=0.28, iris_rel_y=0.50, ear=0.31)
            cal.add_sample("UP", iris_rel_x=0.50, iris_rel_y=0.25, ear=0.31)
            cal.add_sample("DOWN", iris_rel_x=0.50, iris_rel_y=0.75, ear=0.31)
        for _ in FIVE_POINT_TARGETS:
            cal.advance_target()

        profile = cal.finalize()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "gaze_calibration.json"
            profile.to_json(out_path)
            loaded = GazeCalibrationProfile.from_json(out_path)
            self.assertEqual(loaded, profile)

            # Corrupt / uncalibrated file must be rejected
            bad_path = Path(tmpdir) / "bad.json"
            bad_path.write_text(json.dumps({"is_calibrated": False}), encoding="utf-8")
            with self.assertRaises(ValueError):
                GazeCalibrationProfile.from_json(bad_path)

        with self.assertRaises(ValueError):
            validate_calibration_profile(
                GazeCalibrationProfile(
                    is_calibrated=True,
                    center_x=0.50,
                    img_left_threshold_x=0.60,
                    img_right_threshold_x=0.40,
                )
            )

    def test_three_session_pilot_split_and_selected_checkpoint_canonical_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_root = Path(tmpdir) / "raw"
            proc_root = Path(tmpdir) / "processed"
            models_dir = Path(tmpdir) / "models"

            for s_idx in range(3):
                sdir = raw_root / "p001" / f"20261206_s0{s_idx+1}"
                sdir.mkdir(parents=True, exist_ok=True)
                lines = []
                seq = 0
                for rep in range(3):
                    for c_idx, label in enumerate(TRAINABLE_GESTURE_CLASSES):
                        seq += 1
                        ang = c_idx * 0.8 + 0.02 * rep + 0.005 * s_idx
                        pts = _pointing_hand(np.cos(ang), np.sin(ang), dz=-0.02 - 0.002 * rep)
                        rec = {
                            "sample_id": f"s0{s_idx+1}_{seq}",
                            "gesture_label": label,
                            "feature_schema_version": SCHEMA_V1_63D,
                            "raw_landmarks": pts.tolist(),
                            "normalized_features": extract_feature_vector(pts, SCHEMA_V1_63D).tolist(),
                            "participant_id": "p001",
                            "session_id": f"20261206_s0{s_idx+1}",
                            "timestamp_utc": "2026-12-06T00:00:00Z",
                            "timestamp_ms": seq * 200,
                            "handedness": "Right",
                            "handedness_score": 0.95,
                            "image_width": 640,
                            "image_height": 480,
                            "camera_mirrored": False,
                            "lighting_condition": "normal_indoor",
                            "distance_band": "medium",
                            "valid": True,
                            "landmark_sha256": compute_landmark_hash(pts),
                        }
                        lines.append(json.dumps(rec))
                (sdir / "samples.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

            insp = inspect_dataset(raw_root, target_per_class_per_session=3)
            self.assertEqual(insp["session_count"], 3)
            self.assertEqual(insp["additional_sessions_for_3_session_pilot"], 0)
            self.assertEqual(insp["additional_sessions_for_6_session_recommended"], 3)

            manifest = export_prepared_dataset(raw_root, proc_root, seed=42)
            self.assertEqual(len(manifest["splits"]["train"]["sessions"]), 1)
            self.assertEqual(len(manifest["splits"]["val"]["sessions"]), 1)
            self.assertEqual(len(manifest["splits"]["test"]["sessions"]), 1)

            comp = compare_feature_schemas(
                proc_root,
                models_dir,
                config=TrainingConfig(epochs=4, batch_size=16, patience=2),
            )
            canonical = models_dir / DEFAULT_SELECTED_CHECKPOINT_PATH.name
            self.assertTrue(canonical.is_file())
            self.assertEqual(Path(comp["selected_checkpoint"]), canonical)


if __name__ == "__main__":
    unittest.main()
