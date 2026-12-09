"""Bounded CPU comparison: V2 DS-CNN vs V3 SE-Interaction-Uncertainty on identical splits."""

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.gaze.datasets import load_prepared_gaze_npz, preprocess_mpiifacegaze_to_npz
from src.gaze.gaze_net import angular_error_deg, load_gazenet_checkpoint
from src.gaze.gaze_net_v3 import (
    ARGUSGazeNetV3,
    ARGUSGazeNetV3Config,
    benchmark_v3_fp32_vs_int8_and_onnx,
    gazenet_v3_uncertainty_loss,
    load_gazenet_v3_checkpoint,
    save_gazenet_v3_checkpoint,
)
from src.gaze.training import (
    GazeTrainingConfig,
    benchmark_gazenet_cpu_latency,
    evaluate_gazenet,
    train_gazenet,
)

DEFAULT_V3_CKPT = Path("models/gaze_net_v3/argus_gazenet_v3_bounded_exp.pt")
DEFAULT_REPORT = Path("reports/gazenet_v3_bounded_comparison.json")


def _eval_v3_with_uncertainty(model: ARGUSGazeNetV3, ds: Any) -> Dict[str, Any]:
    model.eval()
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    errs = []
    sigmas = []
    with torch.no_grad():
        for le, re, fg, yp in loader:
            pred, log_var = model.forward_with_uncertainty(le, re, fg)
            ang = angular_error_deg(pred, yp)
            # Predicted angular std approximation in degrees from log_var
            pred_std_deg = torch.sqrt(torch.sum(torch.exp(log_var), dim=1)) * (180.0 / math.pi)
            errs.append(ang.numpy())
            sigmas.append(pred_std_deg.numpy())
    e_arr = np.concatenate(errs)
    s_arr = np.concatenate(sigmas)
    corr = float(np.corrcoef(e_arr, s_arr)[0, 1]) if np.std(s_arr) > 1e-6 else 0.0
    return {
        "samples": int(len(e_arr)),
        "mean_angular_error_deg": round(float(np.mean(e_arr)), 4),
        "median_angular_error_deg": round(float(np.median(e_arr)), 4),
        "p95_angular_error_deg": round(float(np.quantile(e_arr, 0.95)), 4),
        "mean_predicted_sigma_deg": round(float(np.mean(s_arr)), 4),
        "uncertainty_error_pearson_r": round(corr, 4),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded CPU evaluation/comparison of ARGUSGazeNetV3")
    parser.add_argument("--dataset-dir", type=str, default="", help="Extracted MPIIFaceGaze directory")
    parser.add_argument("--npz-path", type=str, default="", help="Prepared MPIIFaceGaze .npz cache path")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_V3_CKPT))
    parser.add_argument("--out-report", type=str, default=str(DEFAULT_REPORT))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing V3 checkpoint without retraining")
    args = parser.parse_args(argv)

    torch.set_num_threads(max(1, int(args.threads)))
    npz_path = Path(args.npz_path) if args.npz_path else None
    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else None
    out_ckpt = Path(args.checkpoint)
    out_report = Path(args.out_report)

    if npz_path is None:
        if dataset_dir is not None and dataset_dir.is_dir():
            npz_path = Path("/tmp/mpii_p13_v3_eval.npz")
            if not npz_path.is_file():
                preprocess_mpiifacegaze_to_npz(dataset_dir, npz_path, max_samples_per_participant=150, seed=42)
        else:
            print(
                "Error: GazeNet V3 bounded evaluation requires either --npz-path <file.npz> or "
                "--dataset-dir <extracted_MPIIFaceGaze_dir> (no hardcoded /tmp dataset dependency).",
                file=sys.stderr,
            )
            return 2

    if not npz_path.is_file():
        print(f"Error: Prepared dataset NPZ not found: {npz_path}", file=sys.stderr)
        return 2

    splits = load_prepared_gaze_npz(npz_path, pilot_max_train=None, pilot_max_val=None, seed=42)
    tmp_v2_dir = Path("models/gaze_net_v3/_tmp_v2")
    t0_v2 = time.monotonic()
    v2_res = train_gazenet(
        splits["train"],
        splits["val"],
        output_dir=tmp_v2_dir,
        config=GazeTrainingConfig(
            seed=42,
            backbone="ds_cnn",
            epochs=4,
            batch_size=64,
            lr=1.5e-3,
            patience=4,
            dropout=0.15,
            use_amp=False,
        ),
        resume=False,
    )
    v2_model, _ = load_gazenet_checkpoint(Path(v2_res["best_checkpoint"]))
    v2_val = evaluate_gazenet(v2_model, splits["val"], batch_size=64, device=torch.device("cpu"))
    v2_test = evaluate_gazenet(v2_model, splits["test"], batch_size=64, device=torch.device("cpu"))
    v2_lat = benchmark_gazenet_cpu_latency(v2_model, n_iters=40)
    v2_size_kb = round(Path(v2_res["best_checkpoint"]).stat().st_size / 1024.0, 2)
    v2_wall_s = round(time.monotonic() - t0_v2, 2)
    shutil.rmtree(tmp_v2_dir, ignore_errors=True)

    if args.eval_only and out_ckpt.is_file():
        v3_model, payload = load_gazenet_v3_checkpoint(out_ckpt)
        best_ep = int(payload.get("epoch", 0))
        v3_wall_s = 0.0
    else:
        torch.manual_seed(42)
        v3_model = ARGUSGazeNetV3(ARGUSGazeNetV3Config())
        opt = torch.optim.AdamW(v3_model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        loader = DataLoader(splits["train"], batch_size=64, shuffle=True)
        t0_v3 = time.monotonic()
        best_v3_deg = float("inf")
        best_sd = None
        best_ep = 0
        for ep in range(1, 5):
            v3_model.train()
            for le, re, fg, yp in loader:
                opt.zero_grad()
                pred, log_var = v3_model.forward_with_uncertainty(le, re, fg)
                loss = gazenet_v3_uncertainty_loss(pred, log_var, yp)
                loss.backward()
                opt.step()
            val_m = _eval_v3_with_uncertainty(v3_model, splits["val"])
            if val_m["mean_angular_error_deg"] < best_v3_deg:
                best_v3_deg = val_m["mean_angular_error_deg"]
                best_ep = ep
                best_sd = {k: v.clone() for k, v in v3_model.state_dict().items()}
        if best_sd is not None:
            v3_model.load_state_dict(best_sd)
        v3_wall_s = round(time.monotonic() - t0_v3, 2)
        save_gazenet_v3_checkpoint(out_ckpt, model=v3_model, metrics=_eval_v3_with_uncertainty(v3_model, splits["val"]), epoch=best_ep)

    v3_val = _eval_v3_with_uncertainty(v3_model, splits["val"])
    v3_test = _eval_v3_with_uncertainty(v3_model, splits["test"])
    v3_ckpt_kb = round(out_ckpt.stat().st_size / 1024.0, 2)
    v3_quant = benchmark_v3_fp32_vs_int8_and_onnx(v3_model, n_iters=40)

    report = {
        "experiment": "P11_bounded_v2_vs_v3_se_interaction_uncertainty",
        "protocol": "identical_participant_disjoint_split_4threads",
        "promoted_as_default": False,
        "split_counts": {k: len(splits[k]) for k in ("train", "val", "test")},
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "v2_ds_cnn": {
            "parameters": v2_res["parameters"],
            "artifact_kb": v2_size_kb,
            "wall_time_s": v2_wall_s,
            "val_metrics": v2_val,
            "test_participant_disjoint": v2_test,
            "cpu_latency_ms": v2_lat,
        },
        "v3_se_interaction_uncertainty": {
            "parameters": v3_quant["parameters"],
            "artifact_kb": v3_ckpt_kb,
            "best_epoch": best_ep,
            "wall_time_s": v3_wall_s,
            "val_metrics": v3_val,
            "test_participant_disjoint": v3_test,
            "quantization_and_onnx": v3_quant,
            "checkpoint": str(out_ckpt),
        },
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "v2_val_deg": v2_val["mean_angular_error_deg"],
        "v2_test_deg": v2_test["mean_angular_error_deg"],
        "v3_val_deg": v3_val["mean_angular_error_deg"],
        "v3_test_deg": v3_test["mean_angular_error_deg"],
        "v3_uncert_corr_r": v3_test["uncertainty_error_pearson_r"],
        "v3_int8_parity_deg": v3_quant["fp32_vs_int8_parity_deg"],
        "v3_fp32_vs_int8_ms": (v3_quant["fp32_cpu_ms"], v3_quant["int8_cpu_ms"]),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
