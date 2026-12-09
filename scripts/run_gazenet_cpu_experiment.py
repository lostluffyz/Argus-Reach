"""Bounded CPU DS-CNN ARGUS-GazeNet experiment on a verified genuine MPIIFaceGaze subset.

Does NOT modify default geometric gaze backend or models/gaze/gaze_calibration.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List
import zipfile

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.gaze.datasets import load_prepared_gaze_npz, preprocess_mpiifacegaze_to_npz
from src.gaze.gaze_net import load_gazenet_checkpoint
from src.gaze.training import (
    GazeTrainingConfig,
    benchmark_gazenet_cpu_latency,
    evaluate_gazenet,
    train_gazenet,
)

import os

DEFAULT_MPII_ZIP = Path(os.environ.get("ARGUS_MPII_ZIP", Path.home() / "Downloads" / "MPIIFaceGaze.zip"))
DEFAULT_TMP_EXTRACT = Path("/tmp/mpii_p8_cpu_2250")
DEFAULT_TMP_NPZ = Path("/tmp/mpii_p8_cpu_2250.npz")
DEFAULT_EXP_MODEL = Path("models/gaze_net_exp/argus_gazenet_ds_cnn_exp.pt")
DEFAULT_EXP_REPORT = Path("reports/gazenet_cpu_experiment_2250.json")


def extract_balanced_subset_from_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    samples_per_participant: int = 150,
    seed: int = 42,
) -> Dict[str, Any]:
    """Selectively extract balanced genuine subset + annotation files from MPIIFaceGaze.zip."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"MPIIFaceGaze archive not found: {zip_path}")
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    extracted_samples = 0
    participants: List[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        ann_members = sorted(
            n for n in names if n.endswith(".txt") and "/p" in n and n.rsplit("/", 1)[-1].startswith("p")
        )
        for ann_member in ann_members:
            pid = ann_member.rsplit("/", 1)[-1].replace(".txt", "")
            prefix = ann_member.rsplit("/", 1)[0]
            raw_lines = [
                ln for ln in zf.read(ann_member).decode("utf-8", errors="replace").splitlines() if ln.strip()
            ]
            chosen = raw_lines if len(raw_lines) <= samples_per_participant else rng.sample(raw_lines, samples_per_participant)

            p_out = dest_dir / pid
            p_out.mkdir(parents=True, exist_ok=True)
            kept_lines: List[str] = []
            for ln in chosen:
                rel_img = ln.split()[0]
                zip_img = f"{prefix}/{rel_img}"
                if zip_img in names:
                    target_img = p_out / rel_img
                    target_img.parent.mkdir(parents=True, exist_ok=True)
                    target_img.write_bytes(zf.read(zip_img))
                    kept_lines.append(ln)
            (p_out / f"{pid}.txt").write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
            extracted_samples += len(kept_lines)
            participants.append(pid)

    return {
        "zip_path": str(zip_path),
        "extract_dir": str(dest_dir),
        "participant_count": len(participants),
        "samples_extracted": extracted_samples,
    }


def run_bounded_cpu_training(
    extract_dir: Path,
    npz_path: Path,
    exp_model_path: Path,
    report_path: Path,
    *,
    samples_per_participant: int = 150,
    epochs: int = 5,
    threads: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Preprocess genuine subset, train DS-CNN <=5 epochs on CPU, evaluate & clean /tmp."""
    torch.set_num_threads(threads)
    t_start = time.monotonic()

    prep_stats = preprocess_mpiifacegaze_to_npz(
        extract_dir,
        npz_path,
        max_samples_per_participant=samples_per_participant,
        seed=seed,
    )
    if extract_dir.exists():
        shutil.rmtree(extract_dir)

    splits = load_prepared_gaze_npz(npz_path, pilot_max_train=None, pilot_max_val=None, seed=seed)
    exp_dir = exp_model_path.parent
    exp_dir.mkdir(parents=True, exist_ok=True)

    train_res = train_gazenet(
        splits["train"],
        splits["val"],
        output_dir=exp_dir,
        config=GazeTrainingConfig(
            seed=seed,
            backbone="ds_cnn",
            pretrained_backbone=False,
            epochs=min(5, int(epochs)),
            batch_size=64,
            lr=1.5e-3,
            weight_decay=1e-4,
            patience=5,
            dropout=0.15,
            use_amp=False,
        ),
        resume=False,
    )

    best_ckpt = Path(train_res["best_checkpoint"])
    if best_ckpt != exp_model_path:
        shutil.copy2(best_ckpt, exp_model_path)
    # Remove intermediate best/resume duplicates to keep models/gaze_net_exp lean
    for junk_name in ("argus_gazenet_best.pt", "argus_gazenet_resume_state.pt"):
        jp = exp_dir / junk_name
        if jp.is_file() and jp != exp_model_path:
            jp.unlink()

    model, _ = load_gazenet_checkpoint(exp_model_path)
    test_metrics = evaluate_gazenet(model, splits["test"], batch_size=64, device=torch.device("cpu"))
    val_metrics = evaluate_gazenet(model, splits["val"], batch_size=64, device=torch.device("cpu"))
    train_eval_metrics = evaluate_gazenet(model, splits["train"], batch_size=64, device=torch.device("cpu"))
    latency = benchmark_gazenet_cpu_latency(model, n_iters=60)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    wall_s = round(time.monotonic() - t_start, 2)

    if npz_path.is_file():
        npz_path.unlink()

    report = {
        "experiment": "ARGUS-GazeNet_DS_CNN_bounded_cpu",
        "dataset_source": "MPIIFaceGaze.zip (genuine subset, participant-disjoint split)",
        "default_gaze_backend_changed": False,
        "status": "BOUNDED_CPU_EXPERIMENT_EXPERIMENTAL_ONLY",
        "cpu_threads": threads,
        "epochs_run": train_res["epochs_ran"],
        "wall_time_s": wall_s,
        "peak_rss_mb": peak_rss_mb,
        "parameters": train_res["parameters"],
        "preprocessing": {
            "accepted_samples": prep_stats.get("accepted_samples"),
            "rejected_samples": prep_stats.get("rejected_samples"),
            "split_counts": {
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "test": len(splits["test"]),
            },
        },
        "metrics": {
            "train": train_eval_metrics,
            "val": val_metrics,
            "test_participant_disjoint": test_metrics,
        },
        "cpu_latency_benchmark": latency,
        "experimental_checkpoint": str(exp_model_path),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bounded CPU ARGUS-GazeNet DS-CNN experiment")
    p.add_argument("--zip-path", type=Path, default=DEFAULT_MPII_ZIP)
    p.add_argument("--extract-dir", type=Path, default=DEFAULT_TMP_EXTRACT)
    p.add_argument("--npz-path", type=Path, default=DEFAULT_TMP_NPZ)
    p.add_argument("--exp-model", type=Path, default=DEFAULT_EXP_MODEL)
    p.add_argument("--report", type=Path, default=DEFAULT_EXP_REPORT)
    p.add_argument("--samples-per-participant", type=int, default=150)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--extract-only", action="store_true")
    p.add_argument("--train-only", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.extract_only:
        res = extract_balanced_subset_from_zip(
            args.zip_path, args.extract_dir, samples_per_participant=args.samples_per_participant
        )
        print(json.dumps(res, indent=2))
        return 0
    if not args.train_only:
        extract_balanced_subset_from_zip(
            args.zip_path, args.extract_dir, samples_per_participant=args.samples_per_participant
        )
    rep = run_bounded_cpu_training(
        args.extract_dir,
        args.npz_path,
        args.exp_model,
        args.report,
        samples_per_participant=args.samples_per_participant,
        epochs=args.epochs,
        threads=args.threads,
    )
    print(json.dumps({
        "wall_time_s": rep["wall_time_s"],
        "split_counts": rep["preprocessing"]["split_counts"],
        "val_deg": rep["metrics"]["val"]["mean_angular_error_deg"],
        "test_deg": rep["metrics"]["test_participant_disjoint"]["mean_angular_error_deg"],
        "latency_ms": rep["cpu_latency_benchmark"],
        "peak_rss_mb": rep["peak_rss_mb"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
