"""Hardware-independent CPU latency, FPS, RAM, thermal & dashboard benchmark for Raspberry Pi 4B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, Optional
from urllib.request import urlopen

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.camera.base import CameraFrame, CameraStatus
from src.eye.base import EyeState
from src.eye.features import extract_eye_geometry
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult, MediaPipeFaceLandmarker
from src.gaze import GazeInferenceConfig, GazeInferenceEngine
from src.hand import HandLandmarkerConfig, HandLandmarkResult, MediaPipeHandLandmarker
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.protocol import LocalIoTStateStore
from src.runtime import PiDeploymentConfig, PiLightweightRuntime, configure_bounded_cpu_threads
from src.runtime.paths import resolve_config_path, resolve_model_path
from src.runtime.pi_runtime import DEFAULT_PI_CONFIG_PATH
from tests.test_eye_and_gaze import _mock_face_landmarks


def _bench_ms(fn, iters: int) -> dict:
    for _ in range(3):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times, dtype=np.float64)
    return {
        "iters": iters,
        "mean_ms": round(float(np.mean(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _read_cpu_temp_and_throttling() -> Dict[str, Any]:
    temp_c: Optional[float] = None
    tz = Path("/sys/class/thermal/thermal_zone0/temp")
    if tz.is_file():
        try:
            temp_c = round(float(tz.read_text(encoding="utf-8").strip()) / 1000.0, 2)
        except Exception:
            temp_c = None
    throttled: Any = "NOT_ON_RASPBERRY_PI"
    if platform.machine() in ("aarch64", "arm64"):
        try:
            proc = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, check=False, timeout=2.0)
            throttled = proc.stdout.strip() if proc.returncode == 0 else "vcgencmd_unavailable"
        except Exception as exc:
            throttled = f"error:{exc}"
    return {"cpu_temperature_c": temp_c, "throttling": throttled}


def _read_cpu_util_pct(sample_s: float = 0.1) -> Optional[float]:
    stat_p = Path("/proc/stat")
    if not stat_p.is_file():
        return None
    try:
        def _snap():
            toks = [int(x) for x in stat_p.read_text(encoding="utf-8").splitlines()[0].split()[1:]]
            idle = toks[3] + (toks[4] if len(toks) > 4 else 0)
            return idle, sum(toks)

        i1, t1 = _snap()
        time.sleep(sample_s)
        i2, t2 = _snap()
        return round(100.0 * (1.0 - (i2 - i1) / max(1, t2 - t1)), 2)
    except Exception:
        return None


def run_benchmark(
    config_path: Path,
    iters: int = 30,
    *,
    duration_s: float = 0.0,
    width: Optional[int] = None,
    height: Optional[int] = None,
    threads: Optional[int] = None,
    mode: str = "multimodal",
    headless: bool = True,
) -> dict:
    resolved_cfg = resolve_config_path(config_path)
    cfg = PiDeploymentConfig.from_json(resolved_cfg) if resolved_cfg.is_file() else PiDeploymentConfig()
    eff_threads = configure_bounded_cpu_threads(threads if threads is not None else cfg.cpu_threads)
    w = int(width or cfg.camera_width)
    h = int(height or cfg.camera_height)

    frame_rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    frame = CameraFrame(
        data=frame_rgb,
        width=w,
        height=h,
        timestamp_s=1.0,
        frame_id=1,
        status=CameraStatus.OK,
    )

    # Model initialization timings
    t_init0 = time.perf_counter()
    hlm = MediaPipeHandLandmarker(HandLandmarkerConfig(model_path=resolve_model_path(cfg.hand_landmarker_path)))
    hlm_ok = hlm.initialize() if mode in ("multimodal", "hand") else False
    clf = HandGestureClassifier(HandClassifierConfig(checkpoint_path=resolve_model_path(cfg.hand_model_path)))
    clf_ok = clf.initialize() if (mode in ("multimodal", "hand") and resolve_model_path(cfg.hand_model_path).is_file()) else False

    flm = MediaPipeFaceLandmarker(
        # default config resolves via resolve_model_path internally
    )
    flm_ok = flm.initialize() if mode in ("multimodal", "eye") else False

    onnx_default = resolve_model_path("models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx")
    gazenet_eng = None
    gazenet_ok = False
    if mode in ("multimodal", "eye") and onnx_default.is_file():
        gazenet_eng = GazeInferenceEngine(
            GazeInferenceConfig(
                backend="gazenet_ds_cnn_onnx",
                checkpoint_path=onnx_default,
                cpu_threads=eff_threads,
            )
        )
        gazenet_ok = gazenet_eng.initialize() and not gazenet_eng.fallback_active
    init_total_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)

    hand_lm_ms = _bench_ms(lambda: hlm.process_frame(frame), min(iters, 20)) if hlm_ok else None
    dummy_pts = np.linspace(0.2, 0.8, 63, dtype=np.float32).reshape(21, 3)
    dummy_res = HandLandmarkResult(
        hand_detected=True,
        valid=True,
        landmarks=dummy_pts,
        normalized_features=dummy_pts.reshape(-1),
        handedness="Right",
        handedness_score=0.98,
        timestamp_ms=100,
        inference_latency_ms=1.0,
    )
    hand_feat_mlp_ms = _bench_ms(lambda: clf.classify(dummy_res), iters) if clf_ok else None

    face_lm_ms = _bench_ms(lambda: flm.process_frame(frame), min(iters, 20)) if flm_ok else None
    mock_lms = _mock_face_landmarks(iris_x_offset=0.02)
    geom = extract_eye_geometry(mock_lms, image_width=w, image_height=h)
    face_res = FaceLandmarkResult(
        face_detected=True, valid=True, eye_geometry=geom, timestamp_ms=100, inference_latency_ms=1.0
    )

    gaze_eng = GazeInferenceEngine(
        GazeInferenceConfig(backend=cfg.gaze_backend, checkpoint_path=cfg.gazenet_checkpoint_path)
    )
    gaze_eng.initialize()
    gaze_ms = _bench_ms(
        lambda: gaze_eng.predict(frame_rgb, face_res, eye_state=EyeState.OPEN, timestamp_s=1.0, raw_face_landmarks=mock_lms),
        iters,
    )
    gazenet_onnx_ms = (
        _bench_ms(
            lambda: gazenet_eng.predict(frame_rgb, face_res, eye_state=EyeState.OPEN, timestamp_s=1.0, raw_face_landmarks=mock_lms),
            iters,
        )
        if gazenet_ok and gazenet_eng is not None
        else None
    )

    bench_cfg = dict(cfg.__dict__)
    bench_cfg["enable_dashboard_server"] = False
    bench_cfg["camera_width"] = w
    bench_cfg["camera_height"] = h
    bench_cfg["cpu_threads"] = eff_threads
    rt = PiLightweightRuntime(PiDeploymentConfig(**bench_cfg))

    e2e_steps = 0
    t_e2e_start = time.perf_counter()
    if duration_s > 0:
        while (time.perf_counter() - t_e2e_start) < duration_s:
            rt.step(frame, hand_model_available=False, now_s=time.monotonic())
            e2e_steps += 1
    else:
        for _ in range(iters):
            rt.step(frame, hand_model_available=False, now_s=time.monotonic())
            e2e_steps += 1
    e2e_elapsed_s = max(1e-6, time.perf_counter() - t_e2e_start)
    e2e_fps = round(e2e_steps / e2e_elapsed_s, 2)
    runtime_step_ms = _bench_ms(lambda: rt.step(frame, hand_model_available=False, now_s=time.monotonic()), iters)
    rt.close()

    # Dashboard loopback latency check
    dash_latency_ms = None
    if mode in ("multimodal", "dashboard"):
        store = LocalIoTStateStore(db_path=Path(":memory:"))
        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store, enable_lan=False)
        srv.start(background=True)
        try:
            url = f"http://127.0.0.1:{srv.port}/api/state"
            dash_latency_ms = _bench_ms(lambda: urlopen(url, timeout=1.0).read(), min(iters, 15))
        finally:
            srv.stop()

    if hlm_ok:
        hlm.close()
    if flm_ok:
        flm.close()

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    therm = _read_cpu_temp_and_throttling()
    return {
        "benchmark_host": platform.platform(),
        "machine": platform.machine(),
        "is_target_raspberry_pi": platform.machine() in ("aarch64", "arm64"),
        "mode": mode,
        "headless": bool(headless),
        "camera_resolution": [w, h],
        "bounded_cpu_threads": eff_threads,
        "model_initialization_ms": init_total_ms,
        "measured_local_cpu_latencies_ms": {
            "mediapipe_hand_blank_frame": hand_lm_ms,
            "hand_v2_feature_extraction": hand_feat_mlp_ms,
            "mediapipe_face_blank_frame": face_lm_ms,
            "gaze_engine_geometric": gaze_ms,
            "gazenet_ds_cnn_onnx": gazenet_onnx_ms,
            "pi_runtime_orchestration_step": runtime_step_ms,
            "dashboard_loopback_api_state": dash_latency_ms,
        },
        "end_to_end_loop_fps_synthetic": e2e_fps,
        "cpu_utilization_pct": _read_cpu_util_pct(),
        "measured_peak_rss_mb": rss_mb,
        "thermal_and_power": therm,
        "estimated_raspberry_pi_4b_targets": {
            "estimate_disclaimer": "Estimates based on BCM2711 Cortex-A72 throughput relative to desktop CPU; must be benchmarked on actual Raspberry Pi 4B.",
            "estimated_total_rss_mb": "420-650 MB (single process, dry-run/dashboard)",
            "estimated_sustainable_decimated_fps": "10-15 Hz hand + 10-15 Hz eye at 640x480 MJPG",
            "estimated_cpu_utilization_pct": "55-80% across 4 cores with cpu_threads=2",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark local CPU overhead & estimate Pi 4B resources")
    parser.add_argument("--config", type=Path, default=DEFAULT_PI_CONFIG_PATH)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--duration-s", type=float, default=0.0)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--mode", choices=("multimodal", "eye", "hand", "dashboard"), default="multimodal")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--output", type=Path, default=Path("reports/pi_runtime_laptop_benchmark.json"))
    args = parser.parse_args()
    rep = run_benchmark(
        args.config,
        iters=args.iters,
        duration_s=args.duration_s,
        width=args.width,
        height=args.height,
        threads=args.threads,
        mode=args.mode,
        headless=args.headless,
    )
    txt = json.dumps(rep, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
