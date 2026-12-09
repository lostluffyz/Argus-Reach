"""CPU thread-sweep edge optimization benchmark (1, 2, 4 threads) on laptop x86_64."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

import numpy as np
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH, load_hand_checkpoint
from src.runtime.pi_runtime import configure_bounded_cpu_threads


def run_thread_sweep() -> Dict[str, Any]:
    ds_path = Path("models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx")
    mb_path = Path("models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx")
    hand_model, _ = load_hand_checkpoint(DEFAULT_V2_SELECTED_CHECKPOINT_PATH)
    hand_in = torch.zeros((1, 104), dtype=torch.float32)
    gaze_feed = {
        "left_eye": np.zeros((1, 3, 64, 96), dtype=np.float32),
        "right_eye": np.zeros((1, 3, 64, 96), dtype=np.float32),
        "geometry": np.zeros((1, 8), dtype=np.float32),
    }

    results: Dict[str, Any] = {}
    for n_threads in (1, 2, 4):
        configure_bounded_cpu_threads(n_threads)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = n_threads
        opts.inter_op_num_threads = 1

        ds_sess = ort.InferenceSession(str(ds_path), sess_options=opts, providers=["CPUExecutionProvider"])
        for _ in range(5):
            ds_sess.run(["gaze"], gaze_feed)
        t0 = time.perf_counter()
        for _ in range(50):
            ds_sess.run(["gaze"], gaze_feed)
        ds_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0

        mb_ms = None
        if mb_path.is_file():
            mb_sess = ort.InferenceSession(str(mb_path), sess_options=opts, providers=["CPUExecutionProvider"])
            for _ in range(5):
                mb_sess.run(["gaze"], gaze_feed)
            t1 = time.perf_counter()
            for _ in range(50):
                mb_sess.run(["gaze"], gaze_feed)
            mb_ms = ((time.perf_counter() - t1) * 1000.0) / 50.0

        t2 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(100):
                _ = hand_model(hand_in)
        hand_ms = ((time.perf_counter() - t2) * 1000.0) / 100.0

        results[f"{n_threads}_threads"] = {
            "ds_cnn_onnx_ms": round(ds_ms, 3),
            "mobilenetv3_onnx_ms": round(mb_ms, 3) if mb_ms is not None else None,
            "hand_v2_mlp_ms": round(hand_ms, 4),
        }

    return {
        "hardware": "Laptop x86_64 Ryzen 5 5500U CPU (NOT Raspberry Pi 4B measurement)",
        "thread_sweep": results,
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }


if __name__ == "__main__":
    print(json.dumps(run_thread_sweep(), indent=2))
