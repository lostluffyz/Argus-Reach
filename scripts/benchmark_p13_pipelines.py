"""Benchmark P13 gaze & screen pipelines across thread counts 2 and 4 (Ryzen 5 5500U CPU)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.eye.base import EyeState
from src.eye.features import extract_eye_geometry
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze import Direct2DScreenEstimator, DiscreteTargetClassifier, GazeInferenceConfig, GazeInferenceEngine
from src.gaze.screen_calibration import NINE_POINT_SCREEN_TARGETS
from tests.test_eye_and_gaze import _mock_face_landmarks

OUT_PATH = Path("reports/P13_PIPELINE_BENCHMARK.json")


def _bench_gaze_backend(
    backend: str,
    *,
    threads: int,
    hybrid_prefer_onnx: bool = True,
    n_iters: int = 30,
) -> Dict[str, Any]:
    torch.set_num_threads(threads)
    eng = GazeInferenceEngine(
        GazeInferenceConfig(
            backend=backend,
            allow_geometric_fallback=False,
            cpu_threads=threads,
            hybrid_prefer_onnx=hybrid_prefer_onnx,
        )
    )
    t_init0 = time.perf_counter()
    ok = eng.initialize()
    init_ms = (time.perf_counter() - t_init0) * 1000.0
    if not ok:
        return {"backend": backend, "threads": threads, "available": False, "error": eng.last_error}

    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    lms = _mock_face_landmarks(iris_x_offset=0.012, iris_y_offset=-0.010, ear_height=0.024)
    geom = extract_eye_geometry(lms, image_width=640, image_height=480)
    f_res = FaceLandmarkResult(face_detected=True, valid=True, eye_geometry=geom, timestamp_ms=10, inference_latency_ms=1.0)

    # Warmup
    for _ in range(3):
        eng.predict(img, f_res, eye_state=EyeState.OPEN, raw_face_landmarks=lms)

    e2e_ms: List[float] = []
    model_ms: List[float] = []
    for idx in range(n_iters):
        t0 = time.perf_counter()
        out = eng.predict(img, f_res, eye_state=EyeState.OPEN, timestamp_s=float(idx) * 0.033, raw_face_landmarks=lms)
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        model_ms.append(float(out.inference_latency_ms))

    drops_at_30fps = sum(1 for ms in e2e_ms if ms > 33.33)
    mean_e2e = float(np.mean(e2e_ms))
    return {
        "backend": backend,
        "threads": threads,
        "hybrid_prefer_onnx": (hybrid_prefer_onnx if backend == "hybrid_gaze_v2" else None),
        "available": True,
        "init_ms": round(init_ms, 2),
        "model_only_mean_ms": round(float(np.mean(model_ms)), 3),
        "e2e_pipeline_mean_ms": round(mean_e2e, 3),
        "e2e_pipeline_p95_ms": round(float(np.quantile(e2e_ms, 0.95)), 3),
        "theoretical_max_fps": round(1000.0 / max(1e-3, mean_e2e), 1),
        "budget_33ms_exceeded_frames": int(drops_at_30fps),
        "iters": int(n_iters),
    }


def _bench_screen_heads() -> Dict[str, Any]:
    rng = np.random.default_rng(11)
    feats, xy, lbls = [], [], []
    for _, tx, ty in NINE_POINT_SCREEN_TARGETS:
        for _ in range(5):
            feats.append([(tx - 0.5) * 0.5 + rng.normal(0, 0.01), (ty - 0.5) * 0.4 + rng.normal(0, 0.01), tx - 0.5, ty - 0.5, 0.0])
            xy.append([tx, ty])
            lbls.append(("TOP_" if ty < 0.5 else "BOTTOM_") + ("LEFT" if tx < 0.5 else "RIGHT") if (tx, ty) != (0.5, 0.5) else "NEUTRAL")
    f_arr = np.asarray(feats, dtype=np.float32)
    xy_arr = np.asarray(xy, dtype=np.float32)

    t0 = time.perf_counter()
    d2 = Direct2DScreenEstimator(mode="combined_neural_geom").fit(f_arr, xy_arr)
    d2_fit_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    for _ in range(100):
        _ = d2.predict(f_arr[0])
    d2_pred_us = ((time.perf_counter() - t0) * 1e6) / 100.0

    clf = DiscreteTargetClassifier(method="mahalanobis_gaussian").fit(f_arr, lbls)
    t0 = time.perf_counter()
    for _ in range(100):
        _ = clf.predict(f_arr[0])
    clf_pred_us = ((time.perf_counter() - t0) * 1e6) / 100.0

    return {
        "direct_2d_combined_fit_ms": round(d2_fit_ms, 3),
        "direct_2d_predict_us": round(d2_pred_us, 2),
        "discrete_mahalanobis_predict_us": round(clf_pred_us, 2),
    }


def main() -> int:
    results: Dict[str, Any] = {
        "report_id": "P13_PIPELINE_BENCHMARK",
        "device": "CPU (local workstation)",
        "rss_mb_start": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "benchmarks": [],
        "screen_mapping_heads": _bench_screen_heads(),
    }

    specs = (
        ("geometric", True),
        ("gazenet_ds_cnn", True),
        ("gazenet_ds_cnn_full", True),
        ("gazenet_ds_cnn_onnx", True),
        ("gazenet_mobilenetv3_full", True),
        ("gazenet_mobilenetv3_onnx", True),
        ("hybrid_gaze_v2", True),
        ("hybrid_gaze_v2", False),
        ("gazenet_v3", True),
    )
    for threads in (2, 4):
        for be, pref_onnx in specs:
            results["benchmarks"].append(_bench_gaze_backend(be, threads=threads, hybrid_prefer_onnx=pref_onnx))

    results["rss_mb_peak"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
