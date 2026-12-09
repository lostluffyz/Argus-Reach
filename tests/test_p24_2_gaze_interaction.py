"""P24.2 discrete four-target gaze selection, calibration persistence, and Reach3 interaction tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.discrete_four_target import (
    REACH3_TILE_CENTERS,
    compare_four_target_classifiers,
    discrete_classifier_from_dict,
)
from src.gaze.screen_calibration import IndependentXYRidgeCalibrator
from src.iot.patient_ui import PatientCommunicationController
from src.iot.protocol import LocalIoTStateStore


def _synthetic_v4_four_target_dataset(seed: int = 17, n_per_class: int = 15):
    """Simulate 7D V4+geom features with strong horizontal range and smaller noisy vertical range."""
    rng = np.random.default_rng(seed)
    # [yaw_rad, pitch_rad, iris_x, iris_y, head_yaw, head_pitch, head_roll]
    # 0=TL, 1=TR, 2=BL, 3=BR
    means = np.array([
        [-0.08, 0.03, 0.36, 0.44, 0.01, 0.01, 0.0],
        [0.08, 0.03, 0.64, 0.44, -0.01, 0.01, 0.0],
        [-0.08, -0.03, 0.36, 0.56, 0.01, -0.01, 0.0],
        [0.08, -0.03, 0.64, 0.56, -0.01, -0.01, 0.0],
    ], dtype=np.float64)
    stds = np.array([0.015, 0.012, 0.03, 0.025, 0.02, 0.015, 0.01], dtype=np.float64)
    X_list, y_list = [], []
    for c in range(4):
        X_list.append(rng.normal(means[c], stds, size=(n_per_class, 7)))
        y_list.append(np.full(n_per_class, c, dtype=np.int64))
    return np.vstack(X_list).astype(np.float32), np.concatenate(y_list)


class TestP242GazeInteraction(unittest.TestCase):
    def test_calibration_enter_selects_only_a_validated_recommended_layout(self) -> None:
        from scripts.run_argus import _select_validated_calibration_layout

        approved = {"reach3": False, "reach_horizontal": True, "focus4": True}
        is_approved = lambda name: approved.get(name, False)
        self.assertEqual(
            _select_validated_calibration_layout("reach3", "reach_horizontal", is_approved),
            "reach_horizontal",
        )
        self.assertEqual(
            _select_validated_calibration_layout("focus4", "reach_horizontal", is_approved),
            "focus4",
        )
        self.assertIsNone(_select_validated_calibration_layout("reach3", "none", is_approved))
        self.assertIsNone(_select_validated_calibration_layout("reach3", "reach_horizontal", lambda _name: False))

    def test_five_discrete_classifiers_and_independent_validation_selection(self) -> None:
        fit_X, fit_y = _synthetic_v4_four_target_dataset(seed=10, n_per_class=12)
        val_X, val_y = _synthetic_v4_four_target_dataset(seed=99, n_per_class=10)
        comp = compare_four_target_classifiers(fit_X, fit_y, val_X, val_y)
        self.assertEqual(len(comp["all_evaluations"]), 5)
        m = comp["selected_metrics"]
        self.assertTrue(m["approved"], msg=f"Expected >=90% per-target approval, got {m}")
        self.assertGreaterEqual(m["min_per_target_accuracy"], 0.90)
        self.assertEqual(len(m["confusion_matrix"]), 4)

        # Low-confidence and ambiguous midpoint inputs must be rejected
        clf = comp["selected_classifier"]
        low_conf = clf.predict_one(val_X[0], input_confidence=0.20)
        self.assertFalse(low_conf.accepted)
        self.assertIsNone(low_conf.center_xy)

        ambig = clf.predict_one(np.mean(val_X, axis=0), input_confidence=1.0)
        self.assertFalse(ambig.accepted)

        # Serialization round-trip
        restored = discrete_classifier_from_dict(clf.to_dict())
        p1 = clf.predict_one(val_X[0], input_confidence=1.0)
        p2 = restored.predict_one(val_X[0], input_confidence=1.0)
        self.assertEqual(p1.target_idx, p2.target_idx)
        self.assertEqual(p1.center_xy, p2.center_xy)

    def test_calibration_registry_persists_discrete_four_target_classifier(self) -> None:
        fit_X, fit_y = _synthetic_v4_four_target_dataset(seed=21, n_per_class=12)
        val_X, val_y = _synthetic_v4_four_target_dataset(seed=42, n_per_class=10)
        comp = compare_four_target_classifiers(fit_X, fit_y, val_X, val_y)
        d4 = comp["selected_classifier"]

        fit_xy = np.array([REACH3_TILE_CENTERS[i] for i in fit_y], dtype=np.float32)
        cal = IndependentXYRidgeCalibrator().fit(fit_X, fit_xy)

        with TemporaryDirectory() as tmp:
            reg = CalibrationRegistry(root_dir=Path(tmp))
            reg.save_profile(
                cal,
                gaze_backend="gazenet_v4_onnx",
                camera_signature="640x480_MJPG_device_c930e",
                checkpoint_sha256="eecfe2c01330",
                screen_geometry="1222x917",
                preprocessing_version="argus_eye_64x96_rgb_unit_v4",
                recommended_mode="DISCRETE_4_QUADRANT",
                validation_rmse_norm=0.12,
                validation_ang_deg=3.0,
                discrete_fallback_enabled=True,
                quadrant_accuracy=1.0,
                layout_approvals={"reach_focus4_approved": True, "focus4_approved": True},
                discrete_four_target=d4.to_dict(),
            )
            loaded = reg.load_profile(
                gaze_backend="gazenet_v4_onnx",
                camera_signature="640x480_MJPG_device_c930e",
                checkpoint_sha256="eecfe2c01330",
                screen_geometry="1222x917",
                preprocessing_version="argus_eye_64x96_rgb_unit_v4",
            )
            self.assertIsNotNone(loaded)
            self.assertIsNotNone(loaded["discrete_four_target"])
            restored = discrete_classifier_from_dict(loaded["discrete_four_target"])
            self.assertEqual(restored.predict_one(val_X[0]).target_idx, 0)

    def test_reach3_dwell_navigation_all_9_requests_and_cancel_paths(self) -> None:
        store = LocalIoTStateStore(session_mode="demo")
        ui = PatientCommunicationController(layout_mode="reach3", dwell_seconds=1.5, iot_store=store)
        ui.set_gaze_selection_allowed(True)

        # Look-away cancels dwell cleanly
        for _ in range(8):
            ui.step_cursor(REACH3_TILE_CENTERS[0], tracking_state="ACTIVE", dt_s=0.1)
        self.assertGreater(ui.dwell_elapsed_s, 0.5)
        ui.step_cursor((0.50, 0.19), tracking_state="ACTIVE", dt_s=0.1)
        self.assertEqual(ui.dwell_elapsed_s, 0.0)

        # Tracking-loss cancels dwell cleanly
        for _ in range(8):
            ui.step_cursor(REACH3_TILE_CENTERS[0], tracking_state="ACTIVE", dt_s=0.1)
        ui.step_cursor(None, tracking_state="TRACKING_LOST", dt_s=0.1)
        self.assertEqual(ui.dwell_elapsed_s, 0.0)

        # Navigate all 3 pages and select all 9 requests via 1.5s dwell + Confirm
        sent = set()
        for page_idx in range(3):
            self.assertEqual(ui.reach_page, page_idx)
            for slot_idx in range(3):
                # Dwell on tile (1.5s + rearm cooldown)
                for _ in range(22):
                    ui.step_cursor(REACH3_TILE_CENTERS[slot_idx], tracking_state="ACTIVE", dt_s=0.1)
                self.assertIsNotNone(ui.pending_confirmation)
                sent.add(ui.pending_confirmation)
                # Move away briefly to rearm, then dwell on CONFIRM (left half = 0.25, 0.55)
                for _ in range(4):
                    ui.step_cursor((0.50, 0.19), tracking_state="ACTIVE", dt_s=0.1)
                for _ in range(22):
                    ui.step_cursor((0.25, 0.55), tracking_state="ACTIVE", dt_s=0.1)
                self.assertIsNone(ui.pending_confirmation)
                for _ in range(4):
                    ui.step_cursor((0.50, 0.19), tracking_state="ACTIVE", dt_s=0.1)
            # Dwell on NEXT / HOME (slot 3) -> must navigate without sending IoT request
            pre_count = len(store.snapshot()["requests"])
            for _ in range(22):
                ui.step_cursor(REACH3_TILE_CENTERS[3], tracking_state="ACTIVE", dt_s=0.1)
            self.assertEqual(len(store.snapshot()["requests"]), pre_count)
            for _ in range(4):
                ui.step_cursor((0.50, 0.19), tracking_state="ACTIVE", dt_s=0.1)

        self.assertEqual(ui.reach_page, 0)
        self.assertEqual(len(sent), 9)
        self.assertEqual(len(store.snapshot()["requests"]), 9)


if __name__ == "__main__":
    unittest.main()
