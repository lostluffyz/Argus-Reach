"""Bounded-duration integrated runtime & soak benchmark (deterministic or live webcam)."""

import argparse
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Optional
from urllib.request import urlopen

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.camera import CameraFrame, CameraStatus, OpenCVCamera
from src.control import WheelchairCommand
from src.eye import (
    DEFAULT_FACE_MODEL_PATH,
    EyeState,
    FaceLandmarkerConfig,
    MediaPipeFaceLandmarker,
    TimestampBlinkDetector,
)
from src.gaze import DEFAULT_GAZE_CALIBRATION_PATH, GazeInferenceConfig, GazeInferenceEngine
from src.gaze.screen_calibration import GazeCursorSmoother
from src.hand import DEFAULT_HAND_MODEL_PATH, HandGestureLabel, HandLandmarkerConfig, MediaPipeHandLandmarker
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.iot import CaregiverDashboardServer, LocalIoTStateStore, PatientCommunicationController
from src.runtime import (
    AppMode,
    CentralApplicationController,
    LatestFrameSlot,
    configure_bounded_cpu_threads,
)


def _current_rss_mb() -> float:
    statm = Path("/proc/self/statm")
    if statm.is_file():
        pages = int(statm.read_text(encoding="utf-8").split()[1])
        return round((pages * resource.getpagesize()) / (1024.0 * 1024.0), 2)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _summary_ms(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"samples": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    arr = np.array(values, dtype=np.float64)
    return {
        "samples": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def run_benchmark(
    *,
    mode: str,
    duration_s: float = 5.0,
    camera_index: int = 0,
    threads: int = 2,
) -> Dict[str, Any]:
    configure_bounded_cpu_threads(threads)
    is_live = mode == "live"

    store = LocalIoTStateStore(heartbeat_timeout_s=5.0)
    srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store)
    srv.start(background=True)

    hand_lm = MediaPipeHandLandmarker(HandLandmarkerConfig(model_path=DEFAULT_HAND_MODEL_PATH))
    hand_clf = HandGestureClassifier(HandClassifierConfig(checkpoint_path=DEFAULT_V2_SELECTED_CHECKPOINT_PATH))
    face_lm = MediaPipeFaceLandmarker(FaceLandmarkerConfig(model_path=DEFAULT_FACE_MODEL_PATH, num_faces=1))
    hand_ready = hand_lm.initialize() and hand_clf.initialize()
    face_ready = face_lm.initialize()

    gaze_eng = GazeInferenceEngine(
        GazeInferenceConfig(
            backend="geometric",
            gaze_calibration_path=DEFAULT_GAZE_CALIBRATION_PATH,
            allow_geometric_fallback=True,
        )
    )
    gaze_eng.initialize()
    blink_det = TimestampBlinkDetector()
    smoother = GazeCursorSmoother()

    patient_ui = PatientCommunicationController(dwell_seconds=1.5, iot_store=store, dashboard_url=srv.url)
    ctrl = CentralApplicationController(patient_ui=patient_ui)

    camera: Optional[OpenCVCamera] = None
    slot: Optional[LatestFrameSlot] = None
    if is_live:
        camera = OpenCVCamera(camera_index=camera_index, width=640, height=480, target_fps=30, fourcc="MJPG", buffer_size=1)
        if not camera.open():
            srv.stop()
            hand_lm.close()
            face_lm.close()
            raise RuntimeError(f"Live camera {camera_index} failed to open")
        slot = LatestFrameSlot(camera)
        slot.start()

    hand_lats: List[float] = []
    eye_lats: List[float] = []
    e2e_lats: List[float] = []
    frame_ages: List[float] = []
    dash_lats: List[float] = []
    stop_violations = 0
    frames_processed = 0

    ram_start = _current_rss_mb()
    ru_start = resource.getrusage(resource.RUSAGE_SELF)
    wall_start = time.monotonic()
    last_dash_t = -1e9

    try:
        while (time.monotonic() - wall_start) < duration_s:
            now_s = time.monotonic()
            if is_live:
                assert slot is not None
                frame = slot.take_latest()
                if frame is None:
                    time.sleep(0.005)
                    continue
            else:
                frame = CameraFrame(
                    data=np.full((480, 640, 3), 120, dtype=np.uint8),
                    width=640,
                    height=480,
                    timestamp_s=now_s,
                    frame_id=frames_processed + 1,
                    status=CameraStatus.OK,
                )

            frames_processed += 1
            frame_ages.append(max(0.0, (now_s - frame.timestamp_s) * 1000.0))

            t_e2e0 = time.perf_counter()
            hand_pred = None
            if hand_ready:
                th0 = time.perf_counter()
                hlm_res = hand_lm.process_frame(frame)
                hand_pred = hand_clf.classify(hlm_res).prediction
                hand_lats.append((time.perf_counter() - th0) * 1000.0)

            cursor_xy = None
            track_state = "TRACKING_LOST"
            if face_ready:
                te0 = time.perf_counter()
                f_res = face_lm.process_frame(frame)
                eye_m = blink_det.update_from_face_result(f_res, now_s)
                g_out = gaze_eng.predict(
                    frame.data,
                    f_res,
                    eye_state=eye_m.state,
                    timestamp_s=now_s,
                    raw_face_landmarks=getattr(face_lm, "last_raw_landmarks", None),
                )
                eye_lats.append((time.perf_counter() - te0) * 1000.0)
                raw_xy = None
                if g_out.valid and g_out.yaw_rad is not None and g_out.pitch_rad is not None:
                    raw_xy = (0.5 - float(g_out.yaw_rad) / 0.70, 0.5 - float(g_out.pitch_rad) / 0.55)
                cursor_xy, track_state = smoother.update(
                    raw_xy,
                    face_detected=bool(f_res.face_detected),
                    eyes_open=(eye_m.state == EyeState.OPEN),
                    now_s=now_s,
                )

            # Alternate Communication & Mobility Sim gently halfway through deterministic run
            if not is_live and frames_processed == 5 and ctrl.app_mode == AppMode.COMMUNICATION:
                ctrl.switch_mode(AppMode.MOBILITY_SIM, now_s=now_s)
                ctrl.arm_mobility(now_s=now_s)

            ctrl.step(
                frame=frame,
                hand_prediction=hand_pred,
                hand_model_available=hand_ready,
                cursor_xy=cursor_xy,
                tracking_state=track_state,
                dt_s=0.04,
                now_s=now_s,
            )
            e2e_lats.append((time.perf_counter() - t_e2e0) * 1000.0)
            if ctrl.driver.current_command != WheelchairCommand.STOP:
                stop_violations += 1

            if (now_s - last_dash_t) >= 0.25:
                last_dash_t = now_s
                store.record_heartbeat(
                    {"device_id": "bench_runner", "seq": frames_processed, "actual_motor_command": "STOP"},
                    now_s=now_s,
                )
                td0 = time.perf_counter()
                with urlopen(f"{srv.url}/api/state", timeout=1.0) as resp:
                    _ = json.loads(resp.read().decode("utf-8"))
                dash_lats.append((time.perf_counter() - td0) * 1000.0)

        # Explicit tracking-loss verification at end of run
        _, sim_after_loss = ctrl.step(frame=None, cursor_xy=None, tracking_state="TRACKING_LOST", dt_s=0.05)
        tracking_loss_verified = bool(
            ctrl.patient_ui.dwell_elapsed_s == 0.0
            and sim_after_loss.active_command == WheelchairCommand.STOP
            and ctrl.driver.current_command == WheelchairCommand.STOP
        )
    finally:
        wall_elapsed = max(1e-3, time.monotonic() - wall_start)
        ru_end = resource.getrusage(resource.RUSAGE_SELF)
        ram_end = _current_rss_mb()
        ram_peak = round(ru_end.ru_maxrss / 1024.0, 2)
        cpu_s = (ru_end.ru_utime - ru_start.ru_utime) + (ru_end.ru_stime - ru_start.ru_stime)
        cpu_pct = round((cpu_s / wall_elapsed) * 100.0, 2)
        dropped = slot.dropped_stale_frames if slot is not None else 0

        ctrl.shutdown()
        if slot is not None:
            slot.stop()
        if camera is not None:
            camera.release()
        hand_lm.close()
        face_lm.close()
        srv.stop()

    return {
        "benchmark_scope": (
            "LIVE_WEBCAM_BENCHMARK (local laptop)"
            if is_live
            else "SYNTHETIC_DETERMINISTIC_BENCHMARK (no camera; NOT genuine webcam or Raspberry Pi performance)"
        ),
        "host": platform.platform(),
        "machine": platform.machine(),
        "bounded_cpu_threads": threads,
        "duration_s": round(wall_elapsed, 3),
        "frames_processed": frames_processed,
        "camera_fps": round(frames_processed / wall_elapsed, 2),
        "dropped_stale_frames": dropped,
        "hand_inference_latency_ms": _summary_ms(hand_lats),
        "eye_inference_latency_ms": _summary_ms(eye_lats),
        "end_to_end_latency_ms": _summary_ms(e2e_lats),
        "frame_age_ms": _summary_ms(frame_ages),
        "dashboard_response_latency_ms": _summary_ms(dash_lats),
        "process_cpu_pct": cpu_pct,
        "ram_start_mb": ram_start,
        "ram_end_mb": ram_end,
        "ram_peak_mb": ram_peak,
        "ram_growth_mb": round(ram_end - ram_start, 2),
        "tracking_loss_behavior_verified": tracking_loss_verified,
        "stop_invariant_violations": stop_violations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="NRL_ARGUS Integrated Runtime Benchmark")
    parser.add_argument("--mode", choices=("deterministic", "live"), default="deterministic")
    parser.add_argument("--duration-s", type=float, default=3.0)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("reports/integrated_deterministic_benchmark.json"))
    args = parser.parse_args()

    rep = run_benchmark(
        mode=args.mode,
        duration_s=args.duration_s,
        camera_index=args.camera_index,
        threads=args.threads,
    )
    txt = json.dumps(rep, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if rep["stop_invariant_violations"] == 0 and rep["tracking_loss_behavior_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
