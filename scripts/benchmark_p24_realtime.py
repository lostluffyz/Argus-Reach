#!/usr/bin/env python3
"""P24-A real-time performance profiler for ARGUS Reach components.

Measures mean, median, p95, p99 latencies, CPU/RAM usage, and 1/2/4 thread sweeps.
"""

from __future__ import annotations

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

from src.camera import CameraFrame, OpenCVCamera
from src.camera.devices import choose_camera
from src.eye import FaceLandmarkerConfig, MediaPipeFaceLandmarker
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine
from src.gaze.temporal import ConfidenceAdaptiveGazeFilter, OneEuroGazeFilter
from src.hand import (
    DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
    HandLandmarkerConfig,
    MediaPipeHandLandmarker,
)
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.geometry_features import compute_104d_flex_geometry_features
from src.hand.motion_v4 import ARGUSMotionV4Hybrid
from src.iot.patient_ui import PatientCommunicationController, render_patient_communication_screen
from src.runtime import configure_bounded_cpu_threads
from scripts.run_simulator import render_simulator_canvas
from src.sim import DifferentialDriveSimulator


def _stats(samples_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


def _read_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def benchmark_v4_threads(threads_list: List[int], n_iters: int = 120) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    left = rng.random((1, 3, 64, 96), dtype=np.float32)
    right = rng.random((1, 3, 64, 96), dtype=np.float32)
    geom = np.zeros((1, 8), dtype=np.float32)

    results: Dict[str, Any] = {}
    for t in threads_list:
        configure_bounded_cpu_threads(t)
        eng = GazeInferenceEngine(
            GazeInferenceConfig(backend="gazenet_v4_onnx", cpu_threads=t, allow_geometric_fallback=False)
        )
        eng.initialize()
        for _ in range(15):
            eng.predict_gazenet_tensors(left, right, geom)
        times: List[float] = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            eng.predict_gazenet_tensors(left, right, geom)
            times.append((time.perf_counter() - t0) * 1000.0)
        results[f"threads_{t}"] = _stats(times)
    return results


def benchmark_hand_v2(n_iters: int = 200) -> Dict[str, Any]:
    import torch
    from src.hand import HandLandmarkResult

    clf = HandGestureClassifier(HandClassifierConfig(checkpoint_path=DEFAULT_V2_SELECTED_CHECKPOINT_PATH))
    clf.initialize()
    rng = np.random.default_rng(7)
    lms = rng.normal(0.5, 0.1, (21, 3)).astype(np.float32)
    lm_res = HandLandmarkResult(
        hand_detected=True, valid=True, landmarks=lms, normalized_features=None,
        handedness="Right", handedness_score=0.95, timestamp_ms=100, inference_latency_ms=1.0,
    )

    # Warmup
    feat = compute_104d_flex_geometry_features(lms)
    feat_t = torch.from_numpy(feat.reshape(1, -1))
    with torch.inference_mode():
        for _ in range(20):
            clf._model(feat_t)
            clf.classify(lm_res)

    feat_times: List[float] = []
    model_times: List[float] = []
    e2e_times: List[float] = []
    for i in range(n_iters):
        t0 = time.perf_counter()
        _ = compute_104d_flex_geometry_features(lms)
        t1 = time.perf_counter()
        with torch.inference_mode():
            clf._model(feat_t)
        t2 = time.perf_counter()
        clf.classify(lm_res)
        t3 = time.perf_counter()
        feat_times.append((t1 - t0) * 1000.0)
        model_times.append((t2 - t1) * 1000.0)
        e2e_times.append((t3 - t2) * 1000.0)

    return {
        "feature_104d": _stats(feat_times),
        "model_only": _stats(model_times),
        "classify_full": _stats(e2e_times),
    }


def benchmark_mediapipe_and_filters(n_iters: int = 40) -> Dict[str, Any]:
    rng = np.random.default_rng(99)
    frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    face_det = MediaPipeFaceLandmarker(FaceLandmarkerConfig())
    hand_det = MediaPipeHandLandmarker(HandLandmarkerConfig(num_hands=2))
    face_det.initialize()
    hand_det.initialize()

    for i in range(5):
        cf = CameraFrame(data=frame, width=640, height=480, timestamp_s=0.01 + i * 0.033, frame_id=i)
        face_det.process_frame(cf)
        hand_det.process_frame(cf)

    face_times: List[float] = []
    hand_times: List[float] = []
    for i in range(n_iters):
        cf = CameraFrame(data=frame, width=640, height=480, timestamp_s=0.2 + i * 0.033, frame_id=5 + i)
        t0 = time.perf_counter()
        face_det.process_frame(cf)
        face_times.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        hand_det.process_frame(cf)
        hand_times.append((time.perf_counter() - t1) * 1000.0)

    face_det.close()
    hand_det.close()

    # Temporal filters
    one_euro = OneEuroGazeFilter()
    conf_ema = ConfidenceAdaptiveGazeFilter()
    motion_v4 = ARGUSMotionV4Hybrid()
    from src.hand import HandLandmarkResult
    rng_h = np.random.default_rng(11)
    lms_h = rng_h.normal(0.5, 0.08, (21, 3)).astype(np.float32)
    lm_res_h = HandLandmarkResult(
        hand_detected=True, valid=True, landmarks=lms_h, normalized_features=None,
        handedness="Right", handedness_score=0.95, timestamp_ms=100, inference_latency_ms=1.0,
    )
    motion_v4.initialize()
    t_gaze: List[float] = []
    t_hand: List[float] = []
    for i in range(200):
        ts = i * 0.033
        t0 = time.perf_counter()
        one_euro.update((0.5, 0.5), face_detected=True, eyes_open=True, now_s=ts, confidence=0.9)
        conf_ema.update((0.5, 0.5), face_detected=True, eyes_open=True, now_s=ts, confidence=0.9)
        t_gaze.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        motion_v4.step(lm_res_h, frame_timestamp_s=ts, now_s=ts)
        t_hand.append((time.perf_counter() - t1) * 1000.0)

    return {
        "face_landmarker_640x480": _stats(face_times),
        "hand_landmarker_640x480": _stats(hand_times),
        "gaze_temporal_filters": _stats(t_gaze),
        "hand_motion_v4_filter": _stats(t_hand),
    }


def benchmark_ui_and_sim(n_iters: int = 60) -> Dict[str, Any]:
    from src.control import WheelchairCommand

    ui = PatientCommunicationController(layout_mode="reach3")
    sim = DifferentialDriveSimulator()

    ui_1200: List[float] = []
    ui_800: List[float] = []
    sim_phys: List[float] = []
    sim_render: List[float] = []

    for i in range(n_iters):
        t0 = time.perf_counter()
        render_patient_communication_screen(ui, width=1200, height=900)
        ui_1200.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        render_patient_communication_screen(ui, width=800, height=480)
        ui_800.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        sim.step(WheelchairCommand.FORWARD, simulated_armed=True, emergency_stop=False, dt_s=0.033)
        t1 = time.perf_counter()
        render_simulator_canvas(
            sim, width=1024, height=640, proposed_intent=WheelchairCommand.FORWARD, state_label="ARMED"
        )
        t2 = time.perf_counter()
        sim_phys.append((t1 - t0) * 1000.0)
        sim_render.append((t2 - t1) * 1000.0)

    return {
        "patient_ui_1200x900": _stats(ui_1200),
        "patient_ui_800x480": _stats(ui_800),
        "simulator_physics_step": _stats(sim_phys),
        "simulator_render_1024x640": _stats(sim_render),
    }


def benchmark_live_camera(max_frames: int = 45) -> Dict[str, Any]:
    dev = choose_camera(None, None).source
    cam = OpenCVCamera(camera_device=dev, width=640, height=480, target_fps=30, buffer_size=1)
    if not cam.open():
        return {"available": False, "device": dev}
    cap_times: List[float] = []
    ages_ms: List[float] = []
    drops = 0
    try:
        for _ in range(5):
            cam.read()
        for _ in range(max_frames):
            t0 = time.perf_counter()
            frame = cam.read()
            t1 = time.perf_counter()
            if not frame.is_valid:
                drops += 1
                continue
            cap_times.append((t1 - t0) * 1000.0)
            ages_ms.append(max(0.0, (time.monotonic() - frame.timestamp_s) * 1000.0))
    finally:
        cam.release()
    return {
        "available": True,
        "device": dev,
        "dropped_frames": drops,
        "capture_latency": _stats(cap_times) if cap_times else {},
        "frame_age": _stats(ages_ms) if ages_ms else {},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="P24-A Real-Time Profiler")
    parser.add_argument("--with-camera", action="store_true", help="Also profile bounded live camera capture")
    parser.add_argument("--json-out", type=str, default="", help="Optional output JSON path")
    args = parser.parse_args()

    configure_bounded_cpu_threads(2)
    report: Dict[str, Any] = {
        "v4_onnx_thread_sweep": benchmark_v4_threads([1, 2, 4]),
        "hand_v2": benchmark_hand_v2(),
        "mediapipe_and_filters": benchmark_mediapipe_and_filters(),
        "ui_and_sim": benchmark_ui_and_sim(),
        "live_camera": benchmark_live_camera() if args.with_camera else {"skipped": True},
        "process_rss_mb": _read_rss_mb(),
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
