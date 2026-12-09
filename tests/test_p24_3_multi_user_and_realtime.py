"""P24.3 multi-user calibration isolation, guest cleanup, async worker, and discrete stabilizer tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np

from scripts.run_argus_launcher import resolve_card_argv
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.discrete_four_target import (
    REACH3_TILE_CENTERS,
    DiscreteFourTargetPrediction,
    DiscreteTargetStabilizer,
    discrete_classifier_from_dict,
    select_and_evaluate_four_target_classifiers,
)
from src.gaze.patient_profiles import (
    PatientProfileSpec,
    get_patient_profile,
    load_patient_profiles,
    save_patient_profile,
    sanitize_profile_id,
)
from src.gaze.screen_calibration import IndependentXYRidgeCalibrator
from src.runtime.async_gaze import AsyncGazeInferenceWorker, GazeObservation
from tests.test_p24_2_gaze_interaction import _synthetic_v4_four_target_dataset


class TestP243MultiUserAndRealtime(unittest.TestCase):
    def test_multi_user_calibration_isolation_and_switching(self) -> None:
        # Patient A (p001) and Patient B (p002) have shifted vertical/horizontal offsets
        fit_a, y_a = _synthetic_v4_four_target_dataset(seed=10, n_per_class=12)
        val_a, y_va = _synthetic_v4_four_target_dataset(seed=11, n_per_class=10)
        fit_b = fit_a.copy()
        val_b = val_a.copy()
        fit_b[:, 0] += 0.12  # shifted user B yaw offset
        val_b[:, 0] += 0.12
        fit_b[:, 1] -= 0.04  # shifted user B pitch offset
        val_b[:, 1] -= 0.04

        res_a = select_and_evaluate_four_target_classifiers(fit_a, y_a, val_a, y_va)
        res_b = select_and_evaluate_four_target_classifiers(fit_b, y_a, val_b, y_va)
        self.assertTrue(res_a["selected_metrics"]["approved"])
        self.assertTrue(res_b["selected_metrics"]["approved"])
        self.assertIn("accepted_coverage", res_a["selected_metrics"])

        cal_a = IndependentXYRidgeCalibrator().fit(fit_a, np.array([REACH3_TILE_CENTERS[i] for i in y_a], dtype=np.float32))
        cal_b = IndependentXYRidgeCalibrator().fit(fit_b, np.array([REACH3_TILE_CENTERS[i] for i in y_a], dtype=np.float32))

        with TemporaryDirectory() as tmp:
            reg = CalibrationRegistry(root_dir=Path(tmp))
            common = dict(
                gaze_backend="gazenet_v4_onnx",
                camera_signature="640x480_MJPG_device_c930e",
                checkpoint_sha256="eecfe2c01330",
                screen_geometry="1222x917",
                preprocessing_version="argus_eye_64x96_rgb_unit_v4",
                recommended_mode="DISCRETE_4_QUADRANT",
                validation_rmse_norm=0.11,
                validation_ang_deg=2.8,
                discrete_fallback_enabled=True,
                quadrant_accuracy=1.0,
                layout_approvals={"reach_focus4_approved": True, "focus4_approved": True},
            )
            reg.save_profile(cal_a, user_id="p001", discrete_four_target=res_a["selected_classifier"].to_dict(), **common)
            reg.save_profile(cal_b, user_id="p002", discrete_four_target=res_b["selected_classifier"].to_dict(), **common)

            # Switch to p002 -> must load p002's shifted normalization/classifier, NOT p001's
            loaded_b = reg.load_profile(
                user_id="p002",
                gaze_backend=common["gaze_backend"],
                camera_signature=common["camera_signature"],
                checkpoint_sha256=common["checkpoint_sha256"],
                screen_geometry=common["screen_geometry"],
                preprocessing_version=common["preprocessing_version"],
            )
            self.assertIsNotNone(loaded_b)
            clf_b = discrete_classifier_from_dict(loaded_b["discrete_four_target"])
            self.assertGreater(float(clf_b.mean[0]), 0.05)

            # Switch back to p001 -> must load p001's unshifted classifier
            loaded_a = reg.load_profile(
                user_id="p001",
                gaze_backend=common["gaze_backend"],
                camera_signature=common["camera_signature"],
                checkpoint_sha256=common["checkpoint_sha256"],
                screen_geometry=common["screen_geometry"],
                preprocessing_version=common["preprocessing_version"],
            )
            clf_a = discrete_classifier_from_dict(loaded_a["discrete_four_target"])
            self.assertLess(abs(float(clf_a.mean[0])), 0.03)

            # Uncalibrated user p003 must return None (never reuse p001/p002)
            self.assertIsNone(reg.load_profile(
                user_id="p003",
                gaze_backend=common["gaze_backend"],
                camera_signature=common["camera_signature"],
                checkpoint_sha256=common["checkpoint_sha256"],
                screen_geometry=common["screen_geometry"],
                preprocessing_version=common["preprocessing_version"],
            ))

    def test_patient_profiles_and_guest_temporary_isolation(self) -> None:
        with TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "profiles.json"
            profs = load_patient_profiles(cfg)
            self.assertEqual([p.profile_id for p in profs], ["p001", "p002", "guest"])
            save_patient_profile(PatientProfileSpec("Patient 3!", "Patient Three", dwell_seconds=2.0), path=cfg)
            p3 = get_patient_profile("Patient 3!", path=cfg)
            self.assertEqual(p3.profile_id, sanitize_profile_id("Patient 3!"))
            self.assertEqual(p3.dwell_seconds, 2.0)

            # Guest is never persisted to profiles.json
            save_patient_profile(PatientProfileSpec("guest", "Guest", is_guest=True), path=cfg)
            self.assertNotIn('"profile_id": "guest"', cfg.read_text(encoding="utf-8"))

        argv = resolve_card_argv("assist", patient_profile="p002")
        self.assertIn("--patient-profile", argv)
        self.assertIn("p002", argv)

    def test_discrete_stabilizer_and_async_stale_rejection(self) -> None:
        stab = DiscreteTargetStabilizer(confirm_frames=2, max_history=3)
        p_tl = DiscreteFourTargetPrediction(0, "TOP_LEFT", 0.9, 0.5, True, REACH3_TILE_CENTERS[0], "accepted")
        p_amb = DiscreteFourTargetPrediction(None, "AMBIGUOUS", 0.3, 0.05, False, None, "ambiguous")

        # Requires 2 frames to confirm focus, then holds crisply
        self.assertIsNone(stab.update(p_tl))
        self.assertEqual(stab.update(p_tl), REACH3_TILE_CENTERS[0])
        # Single ambiguous frame does not drop immediately; 2 ambiguous frames cancel promptly
        self.assertEqual(stab.update(p_amb), REACH3_TILE_CENTERS[0])
        self.assertIsNone(stab.update(p_amb))

        # AsyncGazeInferenceWorker rejects stale observations older than max_age_s
        worker = AsyncGazeInferenceWorker(None, None, None, None)
        now = time.monotonic()
        worker._latest = GazeObservation(
            frame=None, face_result=None, eye_metrics=None, gaze_output=None,
            feat_vec=None, gaze_latency_ms=1.0, face_latency_ms=5.0, timestamp_s=now - 1.0,
        )
        self.assertIsNone(worker.get_latest(max_age_s=0.35, now_s=now))
        worker._latest = GazeObservation(
            frame=None, face_result=None, eye_metrics=None, gaze_output=None,
            feat_vec=None, gaze_latency_ms=1.0, face_latency_ms=5.0, timestamp_s=now - 0.05,
        )
        self.assertIsNotNone(worker.get_latest(max_age_s=0.35, now_s=now))


if __name__ == "__main__":
    unittest.main()
