"""Reproducible P16 Gaze & Hand benchmark suite (CPU-only, bounded, preserves all checkpoints)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from scripts.evaluate_hand_baselines import evaluate_geometric_on_session, evaluate_mlp_on_session
from scripts.inspect_hand_dataset import inspect_dataset
from src.gaze.calibration_v5 import run_personalized_calibration_v5
from src.gaze.model_registry import GazeModelRegistry, compute_file_sha256
from src.gaze.screen_calibration import INDEPENDENT_VALIDATION_TARGETS, SIXTEEN_POINT_SCREEN_TARGETS
from src.gaze.screen_estimation import Direct2DScreenEstimator
from src.hand.dataset import DEFAULT_RAW_DATA_DIR, load_raw_sessions
from src.hand.geometry_features import extract_feature_vector
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH, apply_checkpoint_standardization, load_hand_checkpoint
from src.hand.motion_v4 import TinyHandTemporalTCN
from src.hand.training import compute_classification_metrics


def benchmark_gaze_calibrators_and_onnx() -> Dict[str, Any]:
    rng = np.random.default_rng(1601)
    ff, fxy, vf, vxy = [], [], [], []
    for _, tx, ty in SIXTEEN_POINT_SCREEN_TARGETS:
        for _ in range(5):
            yaw = (tx - 0.5) * 0.58 + float(rng.normal(0.0, 0.006))
            pit = (0.5 - ty) * 0.42 + float(rng.normal(0.0, 0.008))
            ff.append([yaw, pit, 0.5 + (tx - 0.5) * 0.24, 0.5 + (ty - 0.5) * 0.20, 0.0, 0.0, 0.0])
            fxy.append([tx, ty])
    for _, tx, ty in INDEPENDENT_VALIDATION_TARGETS:
        for _ in range(4):
            yaw = (tx - 0.5) * 0.58 + float(rng.normal(0.0, 0.006))
            pit = (0.5 - ty) * 0.42 + float(rng.normal(0.0, 0.008))
            vf.append([yaw, pit, 0.5 + (tx - 0.5) * 0.24, 0.5 + (ty - 0.5) * 0.20, 0.0, 0.0, 0.0])
            vxy.append([tx, ty])

    f_arr = np.asarray(ff, dtype=np.float32)
    fxy_arr = np.asarray(fxy, dtype=np.float32)
    v_arr = np.asarray(vf, dtype=np.float32)
    vxy_arr = np.asarray(vxy, dtype=np.float32)

    t0 = time.perf_counter()
    v5_res = run_personalized_calibration_v5(
        f_arr, fxy_arr, v_arr, vxy_arr, gaze_backend="gazenet_ds_cnn_onnx"
    )
    fit_ms = (time.perf_counter() - t0) * 1000.0

    d2 = Direct2DScreenEstimator(mode="combined_neural_geom").fit(f_arr, fxy_arr)
    d2_preds = d2.predict(v_arr)
    d2_rmse = float(np.sqrt(np.mean(np.sum((d2_preds - vxy_arr) ** 2, axis=1))))

    onnx_bench: Dict[str, Any] = {}
    for slot, p_str in (
        ("gazenet_ds_cnn_onnx", "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx"),
        ("gazenet_mobilenetv3_onnx", "models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx"),
    ):
        p = Path(p_str)
        if not p.is_file():
            continue
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
        feed = {
            "left_eye": np.zeros((1, 3, 64, 96), dtype=np.float32),
            "right_eye": np.zeros((1, 3, 64, 96), dtype=np.float32),
            "geometry": np.zeros((1, 8), dtype=np.float32),
        }
        for _ in range(5):
            sess.run(["gaze"], feed)
        t_s = time.perf_counter()
        for _ in range(40):
            sess.run(["gaze"], feed)
        mean_ms = ((time.perf_counter() - t_s) * 1000.0) / 40.0
        onnx_bench[slot] = {
            "path": p_str,
            "size_bytes": p.stat().st_size,
            "sha256": compute_file_sha256(p),
            "cpu_2thread_mean_ms": round(mean_ms, 3),
        }

    reg_audit = GazeModelRegistry().audit_all()
    best_m = v5_res["best_metrics"]
    return {
        "registry_ready_count": reg_audit["ready_count"],
        "registry_total_models": reg_audit["total_models"],
        "synthetic_calibrator_comparison": {
            "selected_calibrator": v5_res["selected_calibrator"],
            "recommended_mode": v5_res["recommended_mode"],
            "fit_and_cv_ms": round(fit_ms, 2),
            "best_screen_rmse_norm": round(float(best_m.screen_rmse_norm), 4),
            "best_h_rmse_norm": round(float(best_m.horizontal_rmse_norm), 4),
            "best_v_rmse_norm": round(float(best_m.vertical_rmse_norm), 4),
            "candidates": v5_res["candidate_comparison"],
            "direct_2d_rmse_norm": round(d2_rmse, 4),
        },
        "onnx_cpu_benchmarks": onnx_bench,
    }


def benchmark_hand_audit_and_models() -> Dict[str, Any]:
    ds_audit = inspect_dataset(DEFAULT_RAW_DATA_DIR)
    recs, _ = load_raw_sessions(DEFAULT_RAW_DATA_DIR)
    s05 = [r for r in recs if r.session_id == "20261206_s05"]
    s06 = [r for r in recs if r.session_id == "20261206_s06"]

    v2_s05 = evaluate_mlp_on_session(DEFAULT_V2_SELECTED_CHECKPOINT_PATH, s05)
    v2_s06 = evaluate_mlp_on_session(DEFAULT_V2_SELECTED_CHECKPOINT_PATH, s06)
    geo_s05 = evaluate_geometric_on_session(s05)
    geo_s06 = evaluate_geometric_on_session(s06)

    v3_path = Path("models/hand_v3/hand_mlp_v3_exp.pt")
    v3_s05 = evaluate_mlp_on_session(v3_path, s05) if v3_path.is_file() else None

    # Measure Hand V2 single-sample CPU latency
    model, payload = load_hand_checkpoint(DEFAULT_V2_SELECTED_CHECKPOINT_PATH)
    sample_r = s06[0]
    feat = extract_feature_vector(
        np.array(sample_r.raw_landmarks, dtype=np.float32),
        schema_version=payload["feature_schema_version"],
        handedness=sample_r.handedness,
        image_width=sample_r.image_width,
        image_height=sample_r.image_height,
    )
    feat_std = apply_checkpoint_standardization(feat[None, :], payload)
    t_tensor = torch.from_numpy(feat_std)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(100):
            _ = model(t_tensor)
    v2_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0

    # Measure TinyHandTemporalTCN latency (8-frame window)
    tcn = TinyHandTemporalTCN().eval()
    seq_in = torch.zeros(1, 8, 63)
    t1 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(100):
            _ = tcn(seq_in)
    tcn_ms = ((time.perf_counter() - t1) * 1000.0) / 100.0

    return {
        "dataset_audit": ds_audit,
        "hand_v2_s05": v2_s05,
        "hand_v2_s06_heldout": v2_s06,
        "geometric_s05": geo_s05,
        "geometric_s06_heldout": geo_s06,
        "hand_v3_exp_s05": v3_s05,
        "cpu_latency_ms": {
            "hand_v2_mlp_104d": round(v2_ms, 4),
            "tiny_hand_tcn_8frame_untrained": round(tcn_ms, 4),
        },
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }


def main() -> int:
    torch.set_num_threads(2)
    out = {
        "gaze": benchmark_gaze_calibrators_and_onnx(),
        "hand": benchmark_hand_audit_and_models(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
