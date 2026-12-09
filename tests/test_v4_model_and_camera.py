"""V4 contract, model integrity, camera selection and calibration-scope regressions."""

from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np

from scripts.run_argus_launcher import resolve_card_argv
from src.camera.devices import CameraDevice, choose_camera
from src.camera.opencv_camera import OpenCVCamera
from src.gaze.calibration_registry import CalibrationRegistry, make_camera_signature
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine, SUPPORTED_GAZE_BACKENDS
from src.gaze.screen_calibration import LinearRidgeScreenCalibrator
from src.gaze.v4_release import V4_BACKENDS, V4_ONNX, V4_PREPROCESSING, V4_PYTORCH, prepare_v4_eye, v4_default_path


class TestV4CameraIntegration(unittest.TestCase):
    def test_v4_unit_scaling_order_and_launcher_arguments(self) -> None:
        crop = np.empty((64, 96, 3), dtype=np.uint8)
        crop[:] = (255, 128, 0)
        result = prepare_v4_eye(crop)
        self.assertEqual(result.shape, (1, 3, 64, 96))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result[0, :, 0, 0], [1.0, 128 / 255.0, 0.0])
        self.assertTrue(all(name in SUPPORTED_GAZE_BACKENDS for name in V4_BACKENDS))
        argv = resolve_card_argv("assist", gaze_backend=V4_ONNX, camera_device="/dev/video4")
        self.assertEqual(argv[-4:], ["--camera-device", "/dev/video4", "--gaze-backend", V4_ONNX])

    @unittest.skipUnless(sys.platform == "win32", "Windows camera index selection is Windows-only")
    def test_windows_camera_selection_does_not_probe_devices(self) -> None:
        with patch("src.camera.devices.enumerate_cameras", side_effect=AssertionError("must not probe")):
            camera = choose_camera(2, None)
        self.assertEqual(camera.index, 2)
        self.assertEqual(camera.source, "2")
        self.assertEqual(camera.status, "CAPTURE")

    @unittest.skipUnless(sys.platform.startswith("linux"), "V4L2 node selection is Linux-only")
    def test_explicit_metadata_node_does_not_use_available_capture(self) -> None:
        metadata = CameraDevice(1, "/dev/video1", "Metadata", None, "usb1", "METADATA_ONLY")
        capture = CameraDevice(2, "/dev/video2", "Webcam", None, "usb2", "CAPTURE")
        with patch("src.camera.devices.enumerate_cameras", return_value=[metadata, capture]):
            self.assertEqual(choose_camera(None, None), capture)
            with self.assertRaisesRegex(OSError, "METADATA_ONLY"):
                choose_camera(1, None)

    @unittest.skipUnless(sys.platform.startswith("linux"), "V4L2 reconnection identity is Linux-only")
    def test_disconnected_camera_retries_its_original_device_only(self) -> None:
        camera = OpenCVCamera(camera_index=2)
        device = CameraDevice(2, "/dev/video2", "Camera", "/dev/v4l/by-id/camera-a", "usb", "CAPTURE")
        camera.device = device
        camera._opened_once = True
        with patch("src.camera.opencv_camera.choose_camera", side_effect=OSError("MISSING")) as choose:
            camera.read()
            choose.assert_called_once_with(None, device.source)
            self.assertFalse(camera.connected)
            self.assertEqual(camera.last_error, "MISSING")

    def test_v4_calibration_isolated_by_identity_hash_and_screen(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            registry = CalibrationRegistry(Path(directory))
            a = make_camera_signature(640, 480, identity="physical-a")
            b = make_camera_signature(640, 480, identity="physical-b")
            x = np.array([[-.2, -.2], [-.2, .2], [.2, -.2], [.2, .2]], dtype=np.float32)
            model = LinearRidgeScreenCalibrator().fit(x, x + .5)
            keys = {"gaze_backend": V4_ONNX, "camera_signature": a,
                    "checkpoint_sha256": "a" * 64, "screen_geometry": "1200x900",
                    "preprocessing_version": V4_PREPROCESSING}
            registry.save_profile(model, **keys, recommended_mode="CONTINUOUS_CURSOR",
                                  validation_rmse_norm=.02, validation_ang_deg=.8)
            self.assertIsNotNone(registry.load_profile(**keys))
            for override in ({"camera_signature": b}, {"screen_geometry": "800x480"},
                             {"checkpoint_sha256": "a" * 12 + "b" * 52}, {"gaze_backend": V4_PYTORCH},
                             {"preprocessing_version": "legacy"}):
                self.assertIsNone(registry.load_profile(**(keys | override)))

    def test_v4_missing_weights_refuse_explicit_backend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            engine = GazeInferenceEngine(GazeInferenceConfig(
                backend=V4_ONNX, checkpoint_path=Path(directory) / v4_default_path(V4_ONNX).name,
                allow_geometric_fallback=False,
            ))
            self.assertFalse(engine.initialize())
            self.assertFalse(engine.fallback_active)
            self.assertIn("Missing V4 artifact", engine.last_error)

    @unittest.skipUnless(sys.platform.startswith("linux"), "V4L2 camera naming is Linux-only")
    def test_external_c930e_preference_and_no_silent_fallback(self) -> None:
        from unittest.mock import patch
        from src.camera.devices import CameraDevice, camera_label, choose_camera
        from src.runtime.pi_runtime import load_reach_profile

        prof = load_reach_profile("desktop_external_webcam")
        self.assertEqual(prof.camera_source, "external_logitech_c930e")
        self.assertEqual(prof.gaze_backend, "gazenet_v4_onnx")

        fake_devices = [
            CameraDevice(0, "/dev/video0", "HP TrueVision HD Camera", "/dev/v4l/by-id/hp0", "usb0", "CAPTURE"),
            CameraDevice(1, "/dev/video1", "HP TrueVision HD Camera", "/dev/v4l/by-id/hp1", "usb0", "METADATA_ONLY"),
            CameraDevice(2, "/dev/video2", "Logitech Webcam C930e", "/dev/v4l/by-id/c930e0", "usb2", "CAPTURE"),
        ]
        with patch("src.camera.devices.enumerate_cameras", return_value=fake_devices):
            chosen = choose_camera(None, None, preferred_name_hint="C930e")
            self.assertEqual(chosen.node, "/dev/video2")
            self.assertEqual(chosen.source, "/dev/v4l/by-id/c930e0")

        with patch("src.camera.devices.enumerate_cameras", return_value=fake_devices[:2]):
            with self.assertRaises(OSError):
                choose_camera(None, None, preferred_name_hint="C930e")

        class _StubCam:
            device = fake_devices[2]
            actual_width = 640
            actual_height = 480
            requested_width = 640
            requested_height = 480
            reported_fps = 30.0
            requested_fps = 30.0
            measured_fps = 29.7
            connected = True

        lbl = camera_label(_StubCam())
        self.assertIn("CAPTURING", lbl)
        self.assertIn("Logitech Webcam C930e", lbl)
        self.assertIn("640x480", lbl)
        self.assertIn("cfg 30.0 / meas 29.7 FPS", lbl)
        self.assertIn("/dev/v4l/by-id/c930e0", lbl)


if __name__ == "__main__":
    unittest.main()
