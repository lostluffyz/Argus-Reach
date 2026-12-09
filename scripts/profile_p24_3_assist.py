#!/usr/bin/env python3
"""P24.3 live Logitech C930e Assist pipeline profiler."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import OpenCVCamera
from src.camera.devices import choose_camera
from src.eye import EyeState, FaceLandmarkerConfig, MediaPipeFaceLandmarker, TimestampBlinkDetector
from src.gaze.discrete_four_target import LogisticL2FourTargetClassifier
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine, extract_screen_feature_vector
from src.gaze.screen_calibration import GazeCursorSmoother
from src.iot.patient_ui import PatientCommunicationController, render_patient_communication_screen
from src.iot.protocol import LocalIoTStateStore
from src.runtime import LatestFrameSlot, configure_bounded_cpu_threads


def _stats(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"n": 0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _read_rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024.0, 2)
    return 0.0


def profile_c930e_formats() -> Dict[str, Any]:
    dev = choose_camera(None, None, preferred_name_hint="C930e")
    out: Dict[str, Any] = {}
    for w, h in ((640, 480), (1280, 720)):
        for fourcc in ("MJPG", "YUYV"):
            cam = OpenCVCamera(camera_device=dev.source, width=w, height=h, target_fps=30.0, fourcc=fourcc, buffer_size=1)
            if not cam.open():
                out[f"{w}x{h}_{fourcc}"] = {"opened": False}
                continue
            for _ in range(5):
                cam.read()
            t0 = time.perf_counter()
            ok_n = 0
            for _ in range(25):
                if cam.read().is_valid:
                    ok_n += 1
            dt = time.perf_counter() - t0
            out[f"{w}x{h}_{fourcc}"] = {
                "opened": True,
                "reported_fourcc": cam.reported_fourcc,
                "actual_res": f"{cam.actual_width}x{cam.actual_height}",
                "capture_fps": round(ok_n / max(1e-6, dt), 2),
            }
            cam.release()
    return out


def profile_assist_loop(n_steps: int = 90) -> Dict[str, Any]:
    configure_bounded_cpu_threads(2)
    dev = choose_camera(None, None, preferred_name_hint="C930e")
    cam = OpenCVCamera(camera_device=dev.source, width=640, height=480, target_fps=30.0, fourcc="MJPG", buffer_size=1)
    assert cam.open(), cam.last_error
    slot = LatestFrameSlot(cam)
    slot.start()

    face_lm = MediaPipeFaceLandmarker(FaceLandmarkerConfig(num_faces=1))
    assert face_lm.initialize()
    gaze_eng = GazeInferenceEngine(GazeInferenceConfig(backend="gazenet_v4_onnx", cpu_threads=2, allow_geometric_fallback=False))
    assert gaze_eng.initialize()
    blink_det = TimestampBlinkDetector()
    smoother = GazeCursorSmoother()
    ui = PatientCommunicationController(layout_mode="reach3")
    store = LocalIoTStateStore(session_mode="demo")
    d4 = LogisticL2FourTargetClassifier().fit(
        np.random.default_rng(0).normal(0, 1, (20, 7)),
        np.array([0, 1, 2, 3] * 5, dtype=np.int64),
    )

    face_ms: List[float] = []
    v4_ms: List[float] = []
    d4_ms: List[float] = []
    filt_ms: List[float] = []
    ui_ms: List[float] = []
    iot_ms: List[float] = []
    age_ms: List[float] = []
    total_ms: List[float] = []

    rss_samples: List[float] = []
    t_wall0 = time.monotonic()
    try:
        # Warmup
        for _ in range(10):
            f = slot.take_latest()
            if f is not None and f.is_valid:
                fr = face_lm.process_frame(f)
                gaze_eng.predict(f.data, fr, eye_state=EyeState.OPEN, timestamp_s=f.timestamp_s, raw_face_landmarks=getattr(face_lm, "last_raw_landmarks", None))
            else:
                time.sleep(0.01)

        steps = 0
        while steps < n_steps:
            frame = slot.take_latest()
            if frame is None:
                time.sleep(0.002)
                continue
            steps += 1
            t0 = time.perf_counter()
            now_s = time.monotonic()
            age_ms.append(max(0.0, (now_s - frame.timestamp_s) * 1000.0))

            tf0 = time.perf_counter()
            f_res = face_lm.process_frame(frame)
            face_ms.append((time.perf_counter() - tf0) * 1000.0)

            eye_m = blink_det.update_from_face_result(f_res, now_s)
            tv0 = time.perf_counter()
            g_out = gaze_eng.predict(
                frame.data, f_res, eye_state=eye_m.state, timestamp_s=now_s,
                raw_face_landmarks=getattr(face_lm, "last_raw_landmarks", None),
            )
            v4_ms.append((time.perf_counter() - tv0) * 1000.0)

            td0 = time.perf_counter()
            fv = extract_screen_feature_vector(f_res, g_out, include_geom_with_neural=True)
            if fv is not None:
                _ = d4.predict_one(fv, input_confidence=0.9)
            d4_ms.append((time.perf_counter() - td0) * 1000.0)

            ts0 = time.perf_counter()
            cxy, tst = smoother.update((0.255, 0.41), face_detected=f_res.face_detected, eyes_open=(eye_m.state == EyeState.OPEN), now_s=now_s)
            ui.step_cursor(cxy, tracking_state=tst, dt_s=0.033)
            filt_ms.append((time.perf_counter() - ts0) * 1000.0)

            tu0 = time.perf_counter()
            render_patient_communication_screen(ui, width=1200, height=900, cursor_xy=cxy, tracking_state=tst)
            ui_ms.append((time.perf_counter() - tu0) * 1000.0)

            ti0 = time.perf_counter()
            store.record_heartbeat({"fps": 30.0, "gaze_backend": "gazenet_v4_onnx"}, now_s=now_s)
            iot_ms.append((time.perf_counter() - ti0) * 1000.0)

            total_ms.append((time.perf_counter() - t0) * 1000.0)
            if steps % 30 == 0:
                rss_samples.append(_read_rss_mb())
    finally:
        elapsed_s = max(1e-6, time.monotonic() - t_wall0)
        slot.stop()
        cam.release()
        face_lm.close()

    return {
        "steps": n_steps,
        "elapsed_s": round(elapsed_s, 3),
        "effective_loop_hz": round(n_steps / elapsed_s, 2),
        "camera_measured_fps": round(cam.measured_fps, 2),
        "dropped_stale_frames": slot.dropped_stale_frames,
        "face_landmarker": _stats(face_ms),
        "gazenet_v4_e2e_incl_preprocess": _stats(v4_ms),
        "discrete_4target": _stats(d4_ms),
        "filter_and_fixation": _stats(filt_ms),
        "ui_render_1200x900": _stats(ui_ms),
        "iot_telemetry_update": _stats(iot_ms),
        "end_to_end_frame_age": _stats(age_ms),
        "loop_step_total": _stats(total_ms),
        "rss_mb_samples": rss_samples,
        "peak_rss_mb": max(rss_samples) if rss_samples else _read_rss_mb(),
    }


if __name__ == "__main__":
    res = {
        "c930e_formats": profile_c930e_formats(),
        "assist_baseline": profile_assist_loop(),
    }
    Path("reports/p24_3_before_profile.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
