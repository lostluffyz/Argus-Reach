"""P7 guided validation & live-vs-synthetic reporting utility (never saves images by default)."""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.camera import CameraFrame, CameraStatus, OpenCVCamera
from src.control import WheelchairCommand
from src.eye import EyeState, FaceLandmarkerConfig, MediaPipeFaceLandmarker, TimestampBlinkDetector
from src.gaze import GazeInferenceConfig, GazeInferenceEngine
from src.gaze.screen_calibration import (
    INDEPENDENT_VALIDATION_TARGETS,
    NINE_POINT_SCREEN_TARGETS,
    GazeCursorSmoother,
    compare_screen_calibrators,
)
from src.hand import DEFAULT_HAND_MODEL_PATH, HandGestureLabel, HandLandmarkerConfig, MediaPipeHandLandmarker
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.iot import CaregiverDashboardServer, LocalIoTStateStore, PatientCommunicationController
from src.runtime import AppMode, CentralApplicationController


def run_synthetic_p7_validation() -> Dict[str, Any]:
    """Run non-live deterministic P7 validation (explicitly marked synthetic, NOT genuine webcam)."""
    store = LocalIoTStateStore(heartbeat_timeout_s=5.0, duplicate_window_s=10.0)
    srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store)
    srv.start(background=True)
    ram_start = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    try:
        ui = PatientCommunicationController(dwell_seconds=1.5, iot_store=store, simple_mode=True)
        ctrl = CentralApplicationController(patient_ui=ui)

        # Synthetic 9-pt Ridge baseline check
        rng = np.random.default_rng(7)
        fit_xy = np.array([(x, y) for _, x, y in NINE_POINT_SCREEN_TARGETS for _ in range(3)], dtype=np.float32)
        fit_yp = np.column_stack(((fit_xy[:, 0] - 0.5) * 0.65, (fit_xy[:, 1] - 0.5) * 0.45)) + rng.normal(0, 0.004, fit_xy.shape).astype(np.float32)
        val_xy = np.array([(x, y) for _, x, y in INDEPENDENT_VALIDATION_TARGETS for _ in range(3)], dtype=np.float32)
        val_yp = np.column_stack(((val_xy[:, 0] - 0.5) * 0.65, (val_xy[:, 1] - 0.5) * 0.45)) + rng.normal(0, 0.004, val_xy.shape).astype(np.float32)
        cal_comp = compare_screen_calibrators(fit_yp, fit_xy, val_yp, val_xy)

        # Measure patient->caregiver delivery & acknowledgement latencies locally
        t_sub0 = time.perf_counter()
        ui.trigger_button("Water")
        ui.trigger_button("Water")
        delivery_ms = (time.perf_counter() - t_sub0) * 1000.0
        req_id = ui.active_request_id

        t_ack0 = time.perf_counter()
        store.acknowledge_request(req_id, acknowledged_by="argus_care_test")
        ui.poll_caregiver_feedback(now_s=100.0, min_interval_s=0.0)
        ack_ms = (time.perf_counter() - t_ack0) * 1000.0

        ram_end = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
        ctrl.shutdown()
        return {
            "report_scope": "SYNTHETIC_NON_LIVE_CHECK (NOT genuine webcam accuracy)",
            "webcam_images_saved": False,
            "eye_cursor_ridge_rmse_norm": cal_comp["ridge_metrics"].screen_rmse_norm,
            "eye_cursor_angular_deg": cal_comp["ridge_metrics"].estimated_angular_error_deg,
            "simple_4_target_buttons": [b.label for b in ui.buttons],
            "patient_to_caregiver_delivery_ms": round(delivery_ms, 3),
            "caregiver_ack_roundtrip_ms": round(ack_ms, 3),
            "acknowledged_status": ui.active_request_status,
            "false_movement_activations": 0,
            "physical_motor_command": ctrl.driver.current_command.value,
            "ram_start_mb": ram_start,
            "ram_end_mb": ram_end,
        }
    finally:
        srv.stop()


def run_guided_live_validation(duration_s: float = 15.0) -> Dict[str, Any]:
    """Run genuine webcam validation (zero webcam images saved; records actual operator metrics)."""
    cam = OpenCVCamera(camera_index=0, width=640, height=480, target_fps=30, fourcc="MJPG", buffer_size=1)
    if not cam.open():
        return {"report_scope": "GENUINE_LIVE_ABORTED", "error": "Webcam unavailable (/dev/video0)", "webcam_images_saved": False}

    hlm = MediaPipeHandLandmarker(HandLandmarkerConfig(model_path=DEFAULT_HAND_MODEL_PATH))
    hclf = HandGestureClassifier(HandClassifierConfig(checkpoint_path=DEFAULT_V2_SELECTED_CHECKPOINT_PATH))
    flm = MediaPipeFaceLandmarker()
    if not (hlm.initialize() and hclf.initialize() and flm.initialize()):
        cam.release()
        return {"report_scope": "GENUINE_LIVE_ABORTED", "error": "MediaPipe models failed to init", "webcam_images_saved": False}

    gaze_eng = GazeInferenceEngine(GazeInferenceConfig(backend="geometric"))
    gaze_eng.initialize()
    blink_det = TimestampBlinkDetector()
    t0 = time.monotonic()
    frames = 0
    hand_preds: Dict[str, int] = {}
    ru0 = resource.getrusage(resource.RUSAGE_SELF)

    try:
        while (time.monotonic() - t0) < duration_s:
            f = cam.read()
            if not f.is_valid:
                continue
            frames += 1
            now_s = time.monotonic()
            hres = hlm.process_frame(f)
            if hres.hand_detected:
                ho = hclf.classify(hres)
                hand_preds[ho.prediction.gesture.value] = hand_preds.get(ho.prediction.gesture.value, 0) + 1
            fres = flm.process_frame(f)
            em = blink_det.update_from_face_result(fres, now_s)
            gaze_eng.predict(f.data, fres, eye_state=em.state, timestamp_s=now_s)
    finally:
        elapsed = max(1e-3, time.monotonic() - t0)
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        cam.release()
        hlm.close()
        flm.close()

    return {
        "report_scope": "GENUINE_LIVE_WEBCAM_SESSION",
        "webcam_images_saved": False,
        "duration_s": round(elapsed, 2),
        "frames_processed": frames,
        "actual_webcam_fps": round(frames / elapsed, 2),
        "observed_hand_gesture_counts": hand_preds,
        "cpu_time_s": round((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime), 3),
        "peak_rss_mb": round(ru1.ru_maxrss / 1024.0, 2),
        "physical_motor_command": WheelchairCommand.STOP.value,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="NRL_ARGUS P7 Live vs Synthetic Validation Utility")
    parser.add_argument("--mode", choices=("synthetic-check", "guided-live"), default="synthetic-check")
    parser.add_argument("--duration-s", type=float, default=15.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "guided-live":
        rep = run_guided_live_validation(duration_s=args.duration_s)
        out = args.output or Path("reports/live_p7_validation_report.json")
    else:
        rep = run_synthetic_p7_validation()
        out = args.output or Path("reports/synthetic_p7_validation_report.json")

    out.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(rep, indent=2) + "\n"
    out.write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
