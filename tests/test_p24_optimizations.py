"""P24 optimization, filter, UI cache, and launcher regression tests."""

import json
from pathlib import Path
import unittest

import numpy as np

from scripts.run_argus_launcher import resolve_card_argv
from scripts.run_p20_platform import collect_system_health
from src.gaze.screen_calibration import GazeCursorSmoother
from src.gaze.temporal import OneEuroConfidenceGazeFilter, benchmark_temporal_gaze_filters
from src.iot.patient_ui import PatientCommunicationController, render_patient_communication_screen


class TestP24Optimizations(unittest.TestCase):
    def test_one_euro_confidence_filter_rejects_low_conf_and_preserves_safety(self) -> None:
        flt = OneEuroConfidenceGazeFilter()
        pos, st = flt.update((0.25, 0.25), face_detected=True, eyes_open=True, now_s=0.0, confidence=0.95)
        self.assertEqual(st, "ACTIVE")
        self.assertIsNotNone(pos)

        # Low-confidence outlier burst must not yank cursor
        pos2, st2 = flt.update((0.90, 0.90), face_detected=True, eyes_open=True, now_s=0.04, confidence=0.15)
        self.assertEqual(st2, "ACTIVE")
        self.assertAlmostEqual(pos2[0], pos[0], places=4)
        self.assertAlmostEqual(pos2[1], pos[1], places=4)

        # Prolonged eye closure transitions to TRACKING_LOST
        _, st_blink = flt.update(None, face_detected=True, eyes_open=False, now_s=0.10, confidence=0.0)
        self.assertEqual(st_blink, "BLINK_HOLD")
        pos_lost, st_lost = flt.update(None, face_detected=True, eyes_open=False, now_s=0.70, confidence=0.0)
        self.assertIsNone(pos_lost)
        self.assertEqual(st_lost, "TRACKING_LOST")

    def test_gaze_cursor_smoother_and_benchmark_include_one_euro_confidence(self) -> None:
        smoother = GazeCursorSmoother()
        p1, s1 = smoother.update((0.40, 0.60), face_detected=True, eyes_open=True, now_s=1.0, confidence=0.9)
        self.assertEqual(s1, "ACTIVE")
        self.assertIsNotNone(p1)
        bench = benchmark_temporal_gaze_filters()
        m = bench["filters"]["one_euro_confidence"]
        self.assertGreater(m["jitter_reduction_pct"], 60.0)
        self.assertLess(m["low_conf_burst_drift_norm"], 0.05)
        self.assertLessEqual(m["response_delay_ms"], 50.0)

    def test_patient_ui_static_cache_and_dynamic_dwell_overlay(self) -> None:
        ui = PatientCommunicationController(layout_mode="reach3")
        f1 = render_patient_communication_screen(ui, width=800, height=480)
        ui.hovered_label = "Food"
        ui.dwell_elapsed_s = 0.75
        f2 = render_patient_communication_screen(ui, width=800, height=480, cursor_xy=(0.25, 0.40))
        self.assertEqual(f1.shape, (480, 800, 3))
        self.assertEqual(f2.shape, (480, 800, 3))
        self.assertFalse(np.array_equal(f1, f2))

    def test_launcher_and_platform_health_v4_and_motion_v4_defaults(self) -> None:
        assist_argv = resolve_card_argv("assist")
        self.assertIn("desktop_external_webcam", assist_argv)
        self.assertIn("gazenet_v4_onnx", assist_argv)
        self.assertIn("reach3", assist_argv)
        self.assertIn("16", assist_argv)
        self.assertIn("--lan", assist_argv)
        self.assertIn("demo", assist_argv)
        self.assertIn("--communication-only", assist_argv)
        self.assertIn("--camera-consent", assist_argv)

        drive_argv = resolve_card_argv("drive")
        self.assertIn("--motion-v4", drive_argv)
        self.assertIn("--prefer-external-camera", drive_argv)

        patient_argv = resolve_card_argv("patient")
        self.assertIn("gazenet_v4_onnx", patient_argv)
        self.assertIn("16", patient_argv)
        self.assertIn("--camera-consent", patient_argv)

        health = collect_system_health()
        self.assertEqual(health["active_models"]["gaze_primary"], "gazenet_v4_onnx")
        self.assertEqual(health["physical_motor_output"], "STOP (HARDWARE DISABLED)")

    def test_reach3_uses_focus4_quadrant_gate_without_weakening_thresholds(self) -> None:
        from src.iot.reach_calibration import REACH_VALIDATION_TARGETS, reach_layout_approvals

        class Exact:
            def predict(self, features):
                return features

        coords = np.repeat(np.array([t[1:] for t in REACH_VALIDATION_TARGETS]), 6, axis=0)
        res = reach_layout_approvals(
            Exact(), coords, coords, horizontal=True, continuous=False, focus4=True, horizontal_wizard=False,
        )
        self.assertTrue(res["reach_focus4_approved"])
        self.assertTrue(res["reach_controls_approved"])

        bad = coords.copy()
        bad[:6] = (0.85, 0.85)  # miss top-left quadrant
        res_bad = reach_layout_approvals(
            Exact(), bad, coords, horizontal=True, continuous=False, focus4=True, horizontal_wizard=False,
        )
        self.assertFalse(res_bad["reach_focus4_approved"])


if __name__ == "__main__":
    unittest.main()
