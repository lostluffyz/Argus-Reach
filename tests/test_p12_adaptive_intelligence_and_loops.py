"""P12 comprehensive tests: Model Registry, Importer, Calibration, Temporal, Hybrid, Pi Runtime & All Launch Frame Loops."""

from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import torch

from src.camera import CameraFrame, CameraStatus, OpenCVCamera
from src.control.commands import WheelchairCommand
from src.eye.base import EyeState
from src.eye.features import EyeGeometryFeatures, extract_eye_geometry
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze.gaze_net import ARGUSGazeNet, ARGUSGazeNetConfig, save_gazenet_checkpoint
from src.gaze.importer import import_deployment_zip_to_registry
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine
from src.gaze.model_registry import GazeModelRegistry
from src.gaze.screen_calibration import (
    compare_screen_calibrators,
    get_screen_calibration_targets,
    is_calibration_compatible_with_window,
)
from src.gaze.temporal import benchmark_temporal_gaze_filters
from src.gaze.vision_v2 import (
    ARGUSVisionV2Engine,
    VisionV2Config,
    evaluate_hybrid_gaze_development_probe,
)
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.runtime.pi_optimizer import (
    benchmark_gazenet_stage_b_fp32_vs_int8,
    create_onnx_cpu_session,
)
from src.runtime.pi_runtime import DEFAULT_PI_CONFIG_PATH, PiDeploymentConfig, PiLightweightRuntime
from tests.test_eye_and_gaze import _mock_face_landmarks
from tests.test_p11_platform_suite import _ScriptedFakeCapture, _StubFaceLandmarker, _StubHandLandmarker


class TestP12ModelRegistryAndCalibration(unittest.TestCase):
    """P12 Task 4, 5, 6, 7, 8, 10 verification."""

    def test_versioned_model_registry_strict_selection_and_rollback(self) -> None:
        reg = GazeModelRegistry()
        audit = reg.audit_all()
        self.assertEqual(audit["total_models"], 9)
        for v4 in ("gazenet_v4_onnx", "gazenet_v4_pytorch"):
            self.assertIn(v4, audit["models"])
            self.assertEqual(reg.get(v4).deployment_status, "EXPERIMENTAL_NOT_PROMOTED")
        self.assertIn("gazenet_ds_cnn_stage_b", audit["models"])
        self.assertTrue(audit["models"]["gazenet_ds_cnn_stage_b"]["valid"])
        self.assertEqual(audit["models"]["gazenet_ds_cnn_full"]["status"], "READY_IMPORTED")
        self.assertEqual(audit["models"]["gazenet_ds_cnn_onnx"]["status"], "READY_IMPORTED")
        self.assertEqual(audit["models"]["gazenet_mobilenetv3_full"]["status"], "READY_IMPORTED")
        self.assertEqual(audit["models"]["gazenet_mobilenetv3_onnx"]["status"], "READY_IMPORTED")

        # Strict selection refuses silent switch when a model checkpoint is missing
        with tempfile.TemporaryDirectory() as tmp:
            reg_tmp = GazeModelRegistry(Path(tmp) / "reg.json")
            reg_tmp.entries["gazenet_ds_cnn_full"].checkpoint_path = str(Path(tmp) / "missing.pt")
            reg_tmp.save()
            with self.assertRaises(RuntimeError):
                reg_tmp.select_backend("gazenet_ds_cnn_full", allow_explicit_fallback=False)

            # Explicit fallback works visibly
            fb = reg_tmp.select_backend("gazenet_ds_cnn_full", allow_explicit_fallback=True)
            self.assertTrue(fb["fallback_used"])
            self.assertEqual(fb["active_model_id"], "geometric_canthal_v3")

            # Select Stage B and rollback cleanly
            sel_b = reg_tmp.select_backend("gazenet_ds_cnn_stage_b")
            self.assertFalse(sel_b["fallback_used"])
            self.assertEqual(reg_tmp.active_model_id, "gazenet_ds_cnn_stage_b")
            rb = reg_tmp.rollback()
            self.assertEqual(rb["rolled_back_to"], "geometric_canthal_v3")

    def test_deployment_zip_importer_stages_ds_cnn_and_mobilenetv3_without_overwriting(self) -> None:
        import importlib.util

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            zip_p = tmp_p / "colab_export.zip"
            ds_pt = tmp_p / "ds_cnn.pt"
            save_gazenet_checkpoint(ds_pt, model=ARGUSGazeNet(ARGUSGazeNetConfig(backbone="ds_cnn")), epoch=5)

            has_tv = importlib.util.find_spec("torchvision") is not None
            with zipfile.ZipFile(zip_p, "w") as zf:
                zf.write(ds_pt, arcname="ds_cnn/argus_gazenet_best.pt")
                if has_tv:
                    mv3_pt = tmp_p / "mobilenetv3.pt"
                    save_gazenet_checkpoint(
                        mv3_pt,
                        model=ARGUSGazeNet(ARGUSGazeNetConfig(backbone="mobilenet_v3_small", pretrained_backbone=False)),
                        epoch=5,
                    )
                    zf.write(mv3_pt, arcname="mobilenetv3/argus_gazenet_best.pt")

            reg_path = tmp_p / "registry.json"
            models_root = tmp_p / "models_gaze_net"
            res = import_deployment_zip_to_registry(zip_p, models_root=models_root, registry_path=reg_path)
            self.assertIn("gazenet_ds_cnn_full", res["imported_models"])
            if has_tv:
                self.assertIn("gazenet_mobilenetv3_full", res["imported_models"])

            reg2 = GazeModelRegistry(reg_path)
            self.assertTrue(reg2.verify_entry("gazenet_ds_cnn_full")["valid"])
            if has_tv:
                self.assertTrue(reg2.verify_entry("gazenet_mobilenetv3_full")["valid"])

            # Overwrite protection blocks silent overwrite
            with self.assertRaises(FileExistsError):
                import_deployment_zip_to_registry(zip_p, models_root=models_root, registry_path=reg_path, overwrite=False)

    def test_no_silent_neural_to_geometric_fallback(self) -> None:
        eng_missing = GazeInferenceEngine(
            GazeInferenceConfig(
                backend="gazenet_mobilenetv3",
                checkpoint_path=Path("models/nonexistent_mobilenetv3.pt"),
                allow_geometric_fallback=False,
            )
        )
        self.assertFalse(eng_missing.initialize())

        # Valid Stage B neural engine refuses per-frame geometric fallback when landmarks are missing
        eng_b = GazeInferenceEngine(
            GazeInferenceConfig(backend="gazenet_ds_cnn", allow_geometric_fallback=False)
        )
        self.assertTrue(eng_b.initialize())
        geom = extract_eye_geometry(_mock_face_landmarks(iris_x_offset=0.01), image_width=640, image_height=480)
        f_res = FaceLandmarkResult(face_detected=True, valid=True, eye_geometry=geom, timestamp_ms=100, inference_latency_ms=1.0)
        out = eng_b.predict(np.full((480, 640, 3), 120, dtype=np.uint8), f_res, eye_state=EyeState.OPEN, raw_face_landmarks=None)
        self.assertFalse(out.valid)
        self.assertEqual(out.error, "neural_crops_or_landmarks_unavailable")

    def test_5_9_16_25_calibration_window_compat_and_mlp_data_guard(self) -> None:
        for n_pts in (5, 9, 16, 25):
            pts = get_screen_calibration_targets(n_pts, randomize=True, seed=11)
            self.assertEqual(len(pts), n_pts)

        rng = np.random.default_rng(5)
        small_f = rng.normal(0.0, 0.2, size=(18, 2)).astype(np.float32)
        small_y = np.clip(0.5 + 1.5 * small_f, 0.1, 0.9).astype(np.float32)
        comp_small = compare_screen_calibrators(small_f, small_y, small_f[:6], small_y[:6], filter_outliers=False)
        self.assertTrue(comp_small["learned_mlp_skipped"])
        self.assertIn("INSUFFICIENT_DATA_SKIPPED", comp_small["learned_metrics"].recommended_mode)

        large_f = rng.normal(0.0, 0.2, size=(48, 2)).astype(np.float32)
        large_y = np.clip(0.5 + 1.5 * large_f, 0.1, 0.9).astype(np.float32)
        comp_large = compare_screen_calibrators(large_f, large_y, large_f[:8], large_y[:8], filter_outliers=False)
        self.assertFalse(comp_large["learned_mlp_skipped"])

        ok_win, _ = is_calibration_compatible_with_window({"aspect_ratio": 1.3333}, 1200, 900)
        self.assertTrue(ok_win)
        bad_win, reason = is_calibration_compatible_with_window({"aspect_ratio": 1.3333}, 1920, 800)
        self.assertFalse(bad_win)
        self.assertIn("aspect_mismatch", reason)

    def test_temporal_7_metrics_hybrid_gaze_probe_and_pi_runtime_eye_open_fix(self) -> None:
        temp_res = benchmark_temporal_gaze_filters()
        for fname in ("adaptive_ema", "one_euro", "kalman_2d", "velocity_fixation"):
            m = temp_res["filters"][fname]
            for key in (
                "static_jitter_px",
                "target_acquisition_ms",
                "overshoot_pct",
                "settling_time_ms",
                "tracking_recovery_ms",
                "false_dwell_activations",
                "end_to_end_selection_ms",
            ):
                self.assertIn(key, m)

        hyb = evaluate_hybrid_gaze_development_probe()
        self.assertFalse(hyb["promoted_as_default"])
        self.assertTrue(hyb["disagreement_is_reliability_heuristic"])

        # VisionV2 secondary stride decimation
        v2 = ARGUSVisionV2Engine(
            VisionV2Config(primary_backend="geometric", secondary_backends=("gazenet_ds_cnn",), secondary_infer_stride=2)
        )
        v2.initialize()
        lms = _mock_face_landmarks(iris_x_offset=0.01)
        geom = extract_eye_geometry(lms, image_width=640, image_height=480)
        f_res = FaceLandmarkResult(face_detected=True, valid=True, eye_geometry=geom, timestamp_ms=100, inference_latency_ms=1.0)
        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        r1 = v2.predict(img, f_res, eye_state=EyeState.OPEN, timestamp_s=1.0, raw_face_landmarks=lms)
        self.assertTrue(r1["secondary_decimated"])

        # PiLightweightRuntime: verify EyeState.OPEN produces ACTIVE cursor (not stuck in BLINK_HOLD!)
        rt = PiLightweightRuntime(
            PiDeploymentConfig(enable_dashboard_server=False),
            face_infer_fn=lambda _f: (f_res, lms),
        )
        try:
            wu = rt.warmup_models()
            self.assertEqual(wu["gaze_backend"], "geometric")
            frame = CameraFrame(img, 640, 480, timestamp_s=1.0, frame_id=1, status=CameraStatus.OK)
            _, m_pi = rt.step(frame, hand_model_available=False, now_s=1.0)
            self.assertEqual(m_pi.cursor_state, "ACTIVE")
            self.assertGreater(m_pi.rss_mb, 0.0)
            rt.adapt_inference_frequencies(cpu_temp_c=80.0, step_ms=10.0)
            self.assertTrue(rt._thermal_throttled)
            self.assertLessEqual(rt._effective_eye_hz, 8.0)
        finally:
            rt.close()

        # ONNX helper + Stage B INT8 check
        onnx_miss = create_onnx_cpu_session(Path("models/nonexistent.onnx"))
        self.assertFalse(onnx_miss["ready"])
        sb_int8 = benchmark_gazenet_stage_b_fp32_vs_int8(warmup_iters=1, bench_iters=3, threads=2)
        self.assertEqual(sb_int8["measurement_scope"], "LAPTOP_CPU_ESTIMATE_NOT_ARM64_PI")


class TestAllLaunchScriptsInjectableFrameLoops(unittest.TestCase):
    """P12 Task 3: Frame-processing integration tests for all remaining major launch scripts."""

    def test_remaining_major_launch_scripts_frame_loops(self) -> None:
        from scripts.run_gaze_cursor import run_gaze_cursor_ui
        from scripts.run_hand_recognition import run_recognition_preview
        from scripts.run_multimodal import run_multimodal_diagnostics
        from scripts.run_patient_ui import run_patient_ui
        from scripts.run_pi_deployment import run_pi_deployment
        from scripts.run_simulator import run_simulator
        from scripts.test_eye_tracking import run_eye_diagnostic as run_p3_eye_tracking

        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        make_cam = lambda: OpenCVCamera(capture_factory=lambda _i, _b: _ScriptedFakeCapture([(True, img)] * 8))

        # 1. run_hand_recognition.py
        rc_hr = run_recognition_preview(
            Namespace(
                checkpoint=DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
                landmarker_model=Path("models/hand/hand_landmarker.task"),
                camera_index=0,
                width=640,
                height=480,
                fps=30.0,
                headless=True,
                max_frames=3,
            ),
            camera=make_cam(),
            landmarker=_StubHandLandmarker(),
        )
        self.assertEqual(rc_hr, 0)

        # 2. run_simulator.py (AI mode)
        stub_h = _StubHandLandmarker()
        rc_sim = run_simulator(
            Namespace(
                mode="ai",
                no_camera=False,
                checkpoint=DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
                hand_model=Path("models/hand/hand_landmarker.task"),
                camera_index=0,
                fourcc="MJPG",
                buffer_size=1,
                preset="slalom",
                headless=True,
                max_frames=3,
            ),
            camera=make_cam(),
            hand_landmarker=stub_h,
        )
        self.assertEqual(rc_sim, 0)
        self.assertEqual(stub_h.calls, 3)

        # 3. run_gaze_cursor.py
        stub_f1 = _StubFaceLandmarker()
        rc_gc = run_gaze_cursor_ui(
            Namespace(
                calib_points=9,
                dwell_seconds=1.5,
                gaze_backend="gazenet_ds_cnn",
                gazenet_checkpoint=None,
                face_model=Path("models/eye/face_landmarker.task"),
                camera_index=0,
                fourcc="MJPG",
                buffer_size=1,
                headless=True,
                max_frames=3,
            ),
            camera=make_cam(),
            face_landmarker=stub_f1,
        )
        self.assertEqual(rc_gc, 0)
        self.assertEqual(stub_f1.calls, 3)

        # 4. run_patient_ui.py
        stub_f2 = _StubFaceLandmarker()
        rc_pui = run_patient_ui(
            Namespace(
                no_camera=False,
                fullscreen=False,
                dwell_seconds=1.5,
                tts=False,
                integrated_dashboard=False,
                dashboard_port=8765,
                dashboard_url=None,
                gaze_backend="geometric",
                gazenet_checkpoint=None,
                face_model=Path("models/eye/face_landmarker.task"),
                camera_index=0,
                fourcc="MJPG",
                buffer_size=1,
                headless=True,
                max_frames=3,
            ),
            camera=make_cam(),
            face_landmarker=stub_f2,
        )
        self.assertEqual(rc_pui, 0)
        self.assertEqual(stub_f2.calls, 3)

        # 5. test_eye_tracking.py
        stub_f3 = _StubFaceLandmarker()
        rc_p3 = run_p3_eye_tracking(
            Namespace(
                face_model=Path("models/eye/face_landmarker.task"),
                calibration_out=Path("models/gaze/gaze_calibration.json"),
                calib_mode="5_point",
                samples_per_target=5,
                settle_seconds=0.5,
                camera_index=0,
                width=640,
                height=480,
                fps=30.0,
                headless=True,
                max_frames=3,
            ),
            camera=make_cam(),
            face_landmarker=stub_f3,
        )
        self.assertEqual(rc_p3, 0)
        self.assertEqual(stub_f3.calls, 3)

        # 6. run_multimodal.py
        stub_h2 = _StubHandLandmarker()
        stub_f4 = _StubFaceLandmarker()
        rc_mm = run_multimodal_diagnostics(
            Namespace(
                checkpoint=DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
                hand_model=Path("models/hand/hand_landmarker.task"),
                face_model=Path("models/eye/face_landmarker.task"),
                gaze_calibration=Path("models/gaze/gaze_calibration.json"),
                camera_index=0,
                width=640,
                height=480,
                fps=30.0,
                headless=True,
                max_frames=3,
            ),
            camera=make_cam(),
            hand_landmarker=stub_h2,
            face_landmarker=stub_f4,
        )
        self.assertEqual(rc_mm, 0)
        self.assertEqual(stub_h2.calls, 3)
        self.assertEqual(stub_f4.calls, 3)

        # 7. run_pi_deployment.py (with injected camera + LatestFrameSlot)
        stub_h3 = _StubHandLandmarker()
        stub_f5 = _StubFaceLandmarker()
        rc_pi = run_pi_deployment(
            Namespace(
                config=DEFAULT_PI_CONFIG_PATH,
                mode="multimodal_split",
                gaze_backend="geometric",
                gazenet_checkpoint=None,
                no_camera=False,
                headless=True,
                fullscreen=False,
                dashboard=False,
                max_frames=4,
            ),
            camera=make_cam(),
            hand_landmarker=stub_h3,
            face_landmarker=stub_f5,
        )
        self.assertEqual(rc_pi, 0)


class TestP121FullModelIntegration(unittest.TestCase):
    """P12.1 security, ONNX parity gating, all 5 imported backends, rollback & frame loops."""

    def test_manifest_hash_tamper_and_unsafe_paths_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pt_file = tmp_p / "ds.pt"
            save_gazenet_checkpoint(pt_file, model=ARGUSGazeNet(ARGUSGazeNetConfig(backbone="ds_cnn")), epoch=1)

            # 1. Tampered manifest_sha256.json
            z_tamper = tmp_p / "tamper.zip"
            with zipfile.ZipFile(z_tamper, "w") as zf:
                zf.write(pt_file, arcname="models/ds_cnn_97k/argus_gazenet_best.pt")
                zf.writestr(
                    "manifest_sha256.json",
                    json.dumps(
                        {
                            "models/ds_cnn_97k/argus_gazenet_best.pt": {
                                "bytes": pt_file.stat().st_size,
                                "sha256": "0" * 64,
                            }
                        }
                    ),
                )
            with self.assertRaises(ValueError):
                import_deployment_zip_to_registry(z_tamper, models_root=tmp_p / "out1", registry_path=tmp_p / "r1.json")

            # 2. Path traversal entry
            z_trav = tmp_p / "trav.zip"
            with zipfile.ZipFile(z_trav, "w") as zf:
                zf.writestr("../escape.txt", "bad")
            with self.assertRaises(ValueError):
                import_deployment_zip_to_registry(z_trav, models_root=tmp_p / "out2", registry_path=tmp_p / "r2.json")

            # 3. Forbidden pickle extension
            z_pkl = tmp_p / "bad_ext.zip"
            with zipfile.ZipFile(z_pkl, "w") as zf:
                zf.writestr("models/payload.pkl", "bad")
            with self.assertRaises(ValueError):
                import_deployment_zip_to_registry(z_pkl, models_root=tmp_p / "out3", registry_path=tmp_p / "r3.json")

    def test_onnx_parity_failure_refuses_activation(self) -> None:
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            onnx_copy = tmp_p / "argus_gazenet_best.onnx"
            pt_mismatch = tmp_p / "argus_gazenet_best.pt"
            shutil.copy2(Path("models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx"), onnx_copy)
            # Save an untrained random DS-CNN checkpoint as sibling .pt -> guarantees parity mismatch
            save_gazenet_checkpoint(pt_mismatch, model=ARGUSGazeNet(ARGUSGazeNetConfig(backbone="ds_cnn")), epoch=0)

            eng = GazeInferenceEngine(
                GazeInferenceConfig(
                    backend="gazenet_ds_cnn_onnx",
                    checkpoint_path=onnx_copy,
                    allow_geometric_fallback=False,
                )
            )
            self.assertFalse(eng.initialize())
            self.assertIn("parity", (eng.last_error or "").lower())

    def test_imported_backends_predict_and_hybrid_reports_disagreement(self) -> None:
        img = np.full((480, 640, 3), 128, dtype=np.uint8)
        raw_lm = _mock_face_landmarks(iris_x_offset=0.04, iris_y_offset=-0.02)
        geom = extract_eye_geometry(raw_lm, image_width=640, image_height=480)
        fr = FaceLandmarkResult(
            face_detected=True,
            valid=True,
            eye_geometry=geom,
            timestamp_ms=100,
            inference_latency_ms=5.0,
        )

        for be in (
            "gazenet_ds_cnn_full",
            "gazenet_ds_cnn_onnx",
            "gazenet_mobilenetv3_full",
            "gazenet_mobilenetv3_onnx",
            "hybrid_gaze_v2",
        ):
            eng = GazeInferenceEngine(GazeInferenceConfig(backend=be, allow_geometric_fallback=False, cpu_threads=2))
            self.assertTrue(eng.initialize(), f"Failed init for {be}: {eng.last_error}")
            self.assertEqual(eng.active_backend, be)
            self.assertFalse(eng.fallback_active)
            pred = eng.predict(img, fr, eye_state=EyeState.OPEN, timestamp_s=0.1, raw_face_landmarks=raw_lm)
            self.assertTrue(pred.valid, f"Predict invalid for {be}")
            self.assertIsNotNone(pred.yaw_rad)
            self.assertIsNotNone(pred.pitch_rad)
            if be == "hybrid_gaze_v2":
                self.assertIsNotNone(pred.disagreement_deg)
                self.assertTrue(pred.disagreement_is_reliability_heuristic)

    def test_eye_lab_and_run_argus_with_p121_backends_and_rollback(self) -> None:
        from scripts.run_argus import run_argus
        from scripts.run_eye_diagnostic import run_eye_diagnostic

        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        make_cam = lambda: OpenCVCamera(capture_factory=lambda _i, _b: _ScriptedFakeCapture([(True, img)] * 6))

        for be in ("gazenet_ds_cnn_onnx", "gazenet_mobilenetv3_onnx", "hybrid_gaze_v2"):
            stub_f = _StubFaceLandmarker()
            rc = run_eye_diagnostic(
                Namespace(
                    camera_index=0,
                    gaze_backend=be,
                    checkpoint=None,
                    allow_geometric_fallback=False,
                    threads=2,
                    calib_points=9,
                    dwell_seconds=1.5,
                    no_camera=False,
                    headless=True,
                    max_frames=3,
                ),
                camera=make_cam(),
                face_landmarker=stub_f,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(stub_f.calls, 3)

        # Explicit fallback test in Eye Lab with missing checkpoint + allow_geometric_fallback=True
        stub_fb = _StubFaceLandmarker()
        rc_fb = run_eye_diagnostic(
            Namespace(
                camera_index=0,
                gaze_backend="gazenet_mobilenetv3_onnx",
                checkpoint=Path("models/gaze_net/does_not_exist.onnx"),
                allow_geometric_fallback=True,
                threads=2,
                calib_points=9,
                dwell_seconds=1.5,
                no_camera=False,
                headless=True,
                max_frames=2,
            ),
            camera=make_cam(),
            face_landmarker=stub_fb,
        )
        self.assertEqual(rc_fb, 0)

        # Unified run_argus with gazenet_ds_cnn_onnx + LAN flag off + Pi config
        with tempfile.TemporaryDirectory() as tmp:
            stub_h = _StubHandLandmarker()
            stub_f2 = _StubFaceLandmarker()
            rc_argus = run_argus(
                Namespace(
                    profile="pi",
                    mode="communication",
                    config=DEFAULT_PI_CONFIG_PATH,
                    communication_only=False,
                    full_ui=False,
                    no_camera=False,
                    fullscreen=False,
                    window_width=1200,
                    window_height=900,
                    dashboard=False,
                    no_dashboard=True,
                    dashboard_port=8765,
                    lan=False,
                    auth_token=None,
                    tls_cert=None,
                    tls_key=None,
                    db_path=Path(tmp) / "care.db",
                    gaze_backend="gazenet_ds_cnn_onnx",
                    gazenet_checkpoint=None,
                    allow_geometric_fallback=False,
                    threads=2,
                    hand_model=DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
                    dwell_seconds=1.5,
                    calib_points=9,
                    tts=False,
                    demo=False,
                    guided_hand=False,
                    headless=True,
                    max_frames=3,
                ),
                camera=make_cam(),
                hand_landmarker=stub_h,
                face_landmarker=stub_f2,
            )
            self.assertEqual(rc_argus, 0)

        # Rollback verification in isolated temp copy + prior model preservation check
        with tempfile.TemporaryDirectory() as tmp:
            import shutil

            reg_copy = Path(tmp) / "reg.json"
            shutil.copy2(Path("configs/gaze_model_registry.json"), reg_copy)
            r = GazeModelRegistry(reg_copy)
            r.select_backend("gazenet_ds_cnn_onnx")
            r.select_backend("gazenet_mobilenetv3_onnx")
            rb = r.rollback()
            self.assertEqual(rb["rolled_back_to"], "gazenet_ds_cnn_onnx")
            self.assertEqual(r.active_model_id, "gazenet_ds_cnn_onnx")
            r.select_backend("geometric_canthal_v3")
            self.assertEqual(r.active_model_id, "geometric_canthal_v3")

        self.assertTrue(Path("models/gaze_net_exp/stage_b_15000/argus_gazenet_stage_b_ds_cnn.pt").is_file())
        self.assertTrue(DEFAULT_V2_SELECTED_CHECKPOINT_PATH.is_file())
        self.assertTrue(Path("models/gaze/gaze_calibration.json").is_file())


if __name__ == "__main__":
    unittest.main()
