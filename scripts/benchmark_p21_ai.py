"""P21 AI model integrity & latency benchmark (DS-CNN ONNX + Hand V2 MLP + full pipeline)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.camera.base import CameraFrame, CameraStatus
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine
from src.gaze.model_registry import GazeModelRegistry, compute_file_sha256
from src.hand.base import HandGestureLabel, HandPrediction
from src.hand.geometry_features import compute_104d_flex_geometry_features
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH, apply_checkpoint_standardization, load_hand_checkpoint
from src.runtime.app_state import CentralApplicationController
from src.runtime.pi_runtime import configure_bounded_cpu_threads


def _latency_stats(samples_ms: List[float]) -> Dict[str, float]:
    s = sorted(samples_ms)
    n = len(s)
    p95_idx = min(n - 1, int(0.95 * (n - 1))) if n else 0
    return {
        "iterations": n,
        "mean_ms": round(statistics.mean(s), 4) if s else 0.0,
        "median_ms": round(statistics.median(s), 4) if s else 0.0,
        "p95_ms": round(s[p95_idx], 4) if s else 0.0,
        "min_ms": round(s[0], 4) if s else 0.0,
        "max_ms": round(s[-1], 4) if s else 0.0,
    }


def _read_rss_mb() -> float:
    try:
        pages = int(Path("/proc/self/statm").read_text(encoding="utf-8").split()[1])
        return round((pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0), 2)
    except Exception:
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _read_cpu_ticks() -> Optional[int]:
    try:
        p = Path("/proc/self/stat").read_text(encoding="utf-8").split()
        return int(p[13]) + int(p[14])
    except Exception:
        return None


def run_benchmark(*, warmup: int = 10, iterations: int = 120) -> Dict[str, Any]:
    ds_path = PROJECT_ROOT / "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx"
    hand_path = PROJECT_ROOT / DEFAULT_V2_SELECTED_CHECKPOINT_PATH
    reg = GazeModelRegistry()
    reg_audit = reg.audit_all()

    clk_tck = float(os.sysconf("SC_CLK_TCK")) if hasattr(os, "sysconf") else 100.0
    configure_bounded_cpu_threads(2)

    # 1. Cold startup timing: Hand V2 + DS-CNN ONNX
    t_hand0 = time.perf_counter()
    hand_model, hand_payload = load_hand_checkpoint(hand_path)
    hand_cold_ms = round((time.perf_counter() - t_hand0) * 1000.0, 2)

    t_ds0 = time.perf_counter()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    ds_sess = ort.InferenceSession(str(ds_path), sess_options=opts, providers=["CPUExecutionProvider"])
    ds_cold_ms = round((time.perf_counter() - t_ds0) * 1000.0, 2)

    gaze_feed = {
        "left_eye": np.random.default_rng(1).normal(size=(1, 3, 64, 96)).astype(np.float32),
        "right_eye": np.random.default_rng(2).normal(size=(1, 3, 64, 96)).astype(np.float32),
        "geometry": np.random.default_rng(3).normal(size=(1, 8)).astype(np.float32),
    }

    for _ in range(warmup):
        ds_sess.run(["gaze"], gaze_feed)

    ds_lat: List[float] = []
    c0, wt0 = _read_cpu_ticks(), time.perf_counter()
    for _ in range(iterations):
        ts = time.perf_counter()
        out = ds_sess.run(["gaze"], gaze_feed)
        ds_lat.append((time.perf_counter() - ts) * 1000.0)
    c1, wt1 = _read_cpu_ticks(), time.perf_counter()
    ds_cpu_pct = round(((c1 - c0) / clk_tck) / max(1e-4, wt1 - wt0) * 100.0, 2) if (c0 is not None and c1 is not None) else None

    # 2. Hand V2 model-only + 104D feature extraction pipeline
    raw_lms = np.random.default_rng(42).uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)
    raw_lms[0] = np.array([0.5, 0.5, 0.0], dtype=np.float32)

    hand_in = torch.zeros((1, 104), dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = hand_model(hand_in)
        hand_only_lat: List[float] = []
        hand_pipe_lat: List[float] = []
        for _ in range(iterations):
            ts1 = time.perf_counter()
            _ = hand_model(hand_in)
            hand_only_lat.append((time.perf_counter() - ts1) * 1000.0)

            ts2 = time.perf_counter()
            feat = compute_104d_flex_geometry_features(raw_lms, image_width=640, image_height=480).reshape(1, -1)
            feat_std = apply_checkpoint_standardization(feat, hand_payload)
            logits = hand_model(torch.from_numpy(feat_std))
            _ = int(torch.argmax(logits, dim=-1).item())
            hand_pipe_lat.append((time.perf_counter() - ts2) * 1000.0)

    # 3. Full GazeInferenceEngine + CentralApplicationController step latency
    gaze_eng = GazeInferenceEngine(
        GazeInferenceConfig(
            backend="gazenet_ds_cnn_onnx",
            checkpoint_path=ds_path,
            cpu_threads=2,
            allow_geometric_fallback=False,
        )
    )
    t_eng0 = time.perf_counter()
    gaze_init_ok = gaze_eng.initialize()
    gaze_eng_cold_ms = round((time.perf_counter() - t_eng0) * 1000.0, 2)

    ctrl = CentralApplicationController()
    fake_frame = CameraFrame(
        data=np.full((480, 640, 3), 120, dtype=np.uint8),
        width=640,
        height=480,
        timestamp_s=1.0,
        frame_id=1,
        status=CameraStatus.OK,
    )
    app_pipe_lat: List[float] = []
    for i in range(iterations):
        ts = time.perf_counter()
        ctrl.step(
            frame=fake_frame,
            hand_prediction=HandPrediction(HandGestureLabel.OPEN_PALM, 0.91, timestamp_s=1.0 + i * 0.05),
            hand_model_available=True,
            cursor_xy=(0.25, 0.25),
            tracking_state="ACTIVE",
            dt_s=0.05,
            now_s=1.0 + i * 0.05,
        )
        app_pipe_lat.append((time.perf_counter() - ts) * 1000.0)
    ctrl.shutdown()

    return {
        "hardware": "x86_64 CPU (AMD Ryzen 5 5500U desktop host; Pi 4B measurements require Pi hardware)",
        "threads": 2,
        "physical_motor_output": ctrl.driver.current_command.value,
        "model_integrity": {
            "hand_v2_path": str(DEFAULT_V2_SELECTED_CHECKPOINT_PATH),
            "hand_v2_size_bytes": hand_path.stat().st_size,
            "hand_v2_sha256": compute_file_sha256(hand_path),
            "ds_cnn_onnx_path": "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx",
            "ds_cnn_onnx_size_bytes": ds_path.stat().st_size,
            "ds_cnn_onnx_sha256": compute_file_sha256(ds_path),
            "gaze_registry_ready": f"{reg_audit['ready_count']}/{reg_audit['total_models']}",
            "gaze_engine_initialized": gaze_init_ok,
            "gaze_engine_backend": gaze_eng.active_backend,
            "sample_gaze_output_shape": list(np.asarray(out[0]).shape),
        },
        "cold_startup_ms": {
            "hand_v2_pt_load_ms": hand_cold_ms,
            "ds_cnn_onnx_session_ms": ds_cold_ms,
            "gaze_inference_engine_init_ms": gaze_eng_cold_ms,
        },
        "latency_ms": {
            "ds_cnn_onnx_model_only": _latency_stats(ds_lat),
            "hand_v2_model_only": _latency_stats(hand_only_lat),
            "hand_v2_104d_feature_plus_model": _latency_stats(hand_pipe_lat),
            "central_controller_step_pipeline": _latency_stats(app_pipe_lat),
        },
        "ds_cnn_loop_cpu_percent": ds_cpu_pct,
        "current_rss_mb": _read_rss_mb(),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    res = run_benchmark(warmup=args.warmup, iterations=args.iterations)
    txt = json.dumps(res, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
