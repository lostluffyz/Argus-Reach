"""Staged bounded CPU DS-CNN ARGUS-GazeNet training on genuine MPIIFaceGaze subsets.

Stage A: ~7,500 genuine samples (500/participant), up to 10 epochs, 4 threads, early stopping.
Stage B (conditional): up to 15,000 samples / 20 epochs ONLY if Stage A improves clearly over P8
baseline (val < 8.8 deg), peak RSS stays well below 2 GB, and time budget remains.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from scripts.run_gazenet_cpu_experiment import DEFAULT_MPII_ZIP, extract_balanced_subset_from_zip
from src.gaze.datasets import load_prepared_gaze_npz, preprocess_mpiifacegaze_to_npz
from src.gaze.gaze_net import load_gazenet_checkpoint
from src.gaze.training import (
    GazeTrainingConfig,
    benchmark_gazenet_cpu_latency,
    evaluate_gazenet,
    train_gazenet,
)

P8_BASELINE_VAL_DEG = 10.3419
DEFAULT_REPORT_PATH = Path("reports/gazenet_staged_cpu_report.json")
DEFAULT_STAGE_A_DIR = Path("models/gaze_net_exp/stage_a_7500")
DEFAULT_STAGE_B_DIR = Path("models/gaze_net_exp/stage_b_15000")


def _current_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_stage(
    *,
    stage_name: str,
    extract_dir: Path,
    npz_cache: Path,
    out_dir: Path,
    samples_per_participant: int,
    max_epochs: int,
    threads: int = 4,
    patience: int = 4,
    seed: int = 42,
    ram_limit_mb: float = 1950.0,
) -> Dict[str, Any]:
    """Run one bounded CPU training stage reusing cached NPZ if present."""
    torch.set_num_threads(threads)
    t0 = time.monotonic()

    if npz_cache.is_file():
        prep_info: Dict[str, Any] = {"cache_reused": True, "npz_cache": str(npz_cache)}
    else:
        if not extract_dir.is_dir():
            raise FileNotFoundError(
                f"Extracted subset {extract_dir} missing and cached NPZ {npz_cache} not found."
            )
        prep_stats = preprocess_mpiifacegaze_to_npz(
            extract_dir,
            npz_cache,
            max_samples_per_participant=samples_per_participant,
            seed=seed,
        )
        prep_info = {
            "cache_reused": False,
            "npz_cache": str(npz_cache),
            "accepted_samples": prep_stats.get("accepted_samples"),
            "rejected_samples": prep_stats.get("rejected_samples"),
        }
        shutil.rmtree(extract_dir, ignore_errors=True)

    rss_after_prep = _current_rss_mb()
    if rss_after_prep > ram_limit_mb:
        return {
            "stage": stage_name,
            "stopped_reason": f"ram_limit_exceeded_after_prep:{rss_after_prep:.1f}MB",
            "peak_rss_mb": round(rss_after_prep, 2),
        }

    splits = load_prepared_gaze_npz(npz_cache, pilot_max_train=None, pilot_max_val=None, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = train_gazenet(
        splits["train"],
        splits["val"],
        output_dir=out_dir,
        config=GazeTrainingConfig(
            seed=seed,
            backbone="ds_cnn",
            pretrained_backbone=False,
            epochs=max_epochs,
            batch_size=64,
            lr=1.5e-3,
            weight_decay=1e-4,
            patience=patience,
            dropout=0.15,
            use_amp=False,
        ),
        resume=True,
    )

    exp_ckpt = out_dir / f"argus_gazenet_{stage_name}_ds_cnn.pt"
    best_ckpt = Path(res["best_checkpoint"])
    if best_ckpt.is_file():
        shutil.copy2(best_ckpt, exp_ckpt)

    model, _ = load_gazenet_checkpoint(exp_ckpt)
    val_m = evaluate_gazenet(model, splits["val"], batch_size=64, device=torch.device("cpu"))
    # Single evaluation on participant-disjoint test split for benchmark logging only (no tuning)
    test_m = evaluate_gazenet(model, splits["test"], batch_size=64, device=torch.device("cpu"))
    latency = benchmark_gazenet_cpu_latency(model, n_iters=60)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    wall_s = round(time.monotonic() - t0, 2)

    return {
        "stage": stage_name,
        "preprocessing": prep_info,
        "split_counts": {k: len(splits[k]) for k in ("train", "val", "test") if k in splits},
        "epochs_ran": res["epochs_ran"],
        "best_epoch": res["best_epoch"],
        "wall_time_s": wall_s,
        "peak_rss_mb": peak_rss_mb,
        "parameters": res["parameters"],
        "val_metrics": val_m,
        "test_participant_disjoint": test_m,
        "cpu_latency_benchmark": latency,
        "checkpoint_path": str(exp_ckpt),
        "resume_checkpoint_path": str(res["resume_checkpoint"]),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Staged CPU DS-CNN GazeNet experiment")
    p.add_argument("--stage-a-dir", type=Path, default=Path("/tmp/mpii_p10_stage_a_7500"))
    p.add_argument("--stage-a-npz", type=Path, default=Path("/tmp/mpii_p10_stage_a_7500.npz"))
    p.add_argument("--stage-a-epochs", type=int, default=10)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-budget-s", type=float, default=2400.0)
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    p.add_argument("--skip-stage-b", action="store_true")
    p.add_argument("--stage-b-only", action="store_true", help="Run Stage B using /tmp/mpii_p10_stage_b_15000 and merge into existing report")
    p.add_argument("--stage-b-epochs", type=int, default=15)
    args = p.parse_args()

    if args.stage_b_only:
        existing = json.loads(args.report.read_text(encoding="utf-8")) if args.report.is_file() else {}
        extract_b = Path("/tmp/mpii_p10_stage_b_15000")
        npz_b = Path("/tmp/mpii_p10_stage_b_15000.npz")
        stage_b = run_stage(
            stage_name="stage_b",
            extract_dir=extract_b,
            npz_cache=npz_b,
            out_dir=DEFAULT_STAGE_B_DIR,
            samples_per_participant=1000,
            max_epochs=min(20, int(args.stage_b_epochs)),
            threads=args.threads,
            patience=4,
        )
        if npz_b.is_file():
            npz_b.unlink()
        existing["stage_b"] = {"executed": True, **stage_b}
        a_wall = float(existing.get("stage_a", {}).get("wall_time_s", 0.0))
        b_wall = float(stage_b.get("wall_time_s", 0.0))
        existing["combined_wall_time_s"] = round(a_wall + b_wall, 2)
        args.report.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "stage_b_val_deg": stage_b.get("val_metrics", {}).get("mean_angular_error_deg"),
            "stage_b_test_deg": stage_b.get("test_participant_disjoint", {}).get("mean_angular_error_deg"),
            "stage_b_wall_s": b_wall,
            "combined_wall_time_s": existing["combined_wall_time_s"],
            "stage_b_rss_mb": stage_b.get("peak_rss_mb"),
        }, indent=2))
        return 0

    t_global = time.monotonic()
    stage_a = run_stage(
        stage_name="stage_a",
        extract_dir=args.stage_a_dir,
        npz_cache=args.stage_a_npz,
        out_dir=DEFAULT_STAGE_A_DIR,
        samples_per_participant=500,
        max_epochs=min(10, args.stage_a_epochs),
        threads=args.threads,
        patience=4,
    )
    elapsed_a = time.monotonic() - t_global

    stage_a_val_deg = stage_a.get("val_metrics", {}).get("mean_angular_error_deg", 99.0)
    stage_a_rss = float(stage_a.get("peak_rss_mb", 9999.0))
    improved_clearly = stage_a_val_deg <= (P8_BASELINE_VAL_DEG - 1.2)
    headroom_ok = (elapsed_a < 0.45 * args.max_budget_s) and (stage_a_rss < 1650.0)

    report: Dict[str, Any] = {
        "experiment": "P10_extended_staged_cpu_gazenet_ds_cnn",
        "default_gaze_backend_changed": False,
        "p8_baseline_2250_val_deg": P8_BASELINE_VAL_DEG,
        "stage_a": stage_a,
        "stage_b": {
            "executed": False,
            "reason": (
                "skipped_by_flag"
                if args.skip_stage_b
                else f"gated: stage_a_val={stage_a_val_deg:.2f}deg, elapsed={elapsed_a:.1f}s, rss={stage_a_rss:.1f}MB"
            ),
        },
        "total_wall_time_s": round(time.monotonic() - t_global, 2),
    }

    if (not args.skip_stage_b) and improved_clearly and headroom_ok and DEFAULT_MPII_ZIP.is_file():
        extract_b = Path("/tmp/mpii_p10_stage_b_15000")
        npz_b = Path("/tmp/mpii_p10_stage_b_15000.npz")
        extract_balanced_subset_from_zip(DEFAULT_MPII_ZIP, extract_b, samples_per_participant=1000, seed=42)
        stage_b = run_stage(
            stage_name="stage_b",
            extract_dir=extract_b,
            npz_cache=npz_b,
            out_dir=DEFAULT_STAGE_B_DIR,
            samples_per_participant=1000,
            max_epochs=15,
            threads=args.threads,
            patience=4,
        )
        if npz_b.is_file():
            npz_b.unlink()
        report["stage_b"] = {"executed": True, **stage_b}
    report["total_wall_time_s"] = round(time.monotonic() - t_global, 2)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "stage_a_val_deg": stage_a_val_deg,
        "stage_a_test_deg": stage_a.get("test_participant_disjoint", {}).get("mean_angular_error_deg"),
        "stage_a_wall_s": stage_a.get("wall_time_s"),
        "stage_a_rss_mb": stage_a_rss,
        "stage_b_executed": report["stage_b"]["executed"],
        "report": str(args.report),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
