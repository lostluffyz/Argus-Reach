"""Compare V1 and experimental V4 with the same seed, crop inputs and CPU limits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

BACKENDS = ("gazenet_ds_cnn_onnx", "gazenet_ds_cnn_full", "gazenet_v4_onnx", "gazenet_v4_pytorch")


def summarize(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    idx = max(0, (95 * len(samples) + 99) // 100 - 1)
    return {"mean_ms": round(statistics.mean(samples), 4),
            "median_ms": round(statistics.median(samples), 4),
            "p95_ms": round(ordered[idx], 4)}


def run_worker(backend: str, repeats: int, threads: int) -> dict:
    import numpy as np
    from src.eye.base import EyeState
    from src.eye.features import EyeGeometryFeatures
    from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
    from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine
    from src.gaze.v4_release import V4_BACKENDS, V4_ONNX, v4_default_path
    from src.runtime.pi_runtime import configure_bounded_cpu_threads

    configure_bounded_cpu_threads(threads)
    rng = np.random.default_rng(20261208)
    geometry = np.array([[.08, -.16, .04, .5, .46, .17, .08, .08]], dtype=np.float32)
    samples = [(rng.random((1, 3, 64, 96), dtype=np.float32), rng.random((1, 3, 64, 96), dtype=np.float32), geometry)
               for _ in range(12)]
    frames = rng.integers(0, 256, size=(8, 480, 640, 3), dtype=np.uint8)
    points = [SimpleNamespace(x=.5, y=.5) for _ in range(478)]
    for idx, x, y in ((33, .34, .45), (133, .42, .45), (362, .54, .45), (263, .62, .45)):
        points[idx] = SimpleNamespace(x=x, y=y)
    geo = EyeGeometryFeatures(True, .28, .28, .28, .5, .5, -.08, -.16, False, .92, head_roll_rad=-.04)
    face = FaceLandmarkResult(True, True, geo, 0, 0.0)
    if backend in V4_BACKENDS:
        checkpoint = PROJECT_ROOT / v4_default_path(backend)
    else:
        ext = ".onnx" if backend.endswith("_onnx") else ".pt"
        checkpoint = PROJECT_ROOT / "models/gaze_net/ds_cnn_full" / ("argus_gazenet_best" + ext)

    start_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = time.perf_counter()
    engine = GazeInferenceEngine(GazeInferenceConfig(
        backend=backend, checkpoint_path=checkpoint, allow_geometric_fallback=False, cpu_threads=threads,
    ))
    if not engine.initialize():
        raise RuntimeError(engine.last_error)
    init_ms = (time.perf_counter() - start) * 1000
    crop_outputs = []
    for frame in frames:
        result = engine.predict(frame, face, eye_state=EyeState.OPEN, raw_face_landmarks=points)
        if not result.valid:
            raise RuntimeError(f"{backend} failed crop-to-gaze fixture: {result.error}")
        crop_outputs.append([result.yaw_rad, result.pitch_rad])
    parity = [engine.predict_gazenet_tensors(*sample)[0].tolist() for sample in samples]
    pure_ms, crop_ms = [], []
    for i in range(repeats):
        start = time.perf_counter()
        engine.predict_gazenet_tensors(*samples[i % len(samples)])
        pure_ms.append(1000 * (time.perf_counter() - start))
    for i in range(repeats):
        start = time.perf_counter()
        engine.predict(frames[i % len(frames)], face, eye_state=EyeState.OPEN, raw_face_landmarks=points)
        crop_ms.append(1000 * (time.perf_counter() - start))
    total_size = checkpoint.stat().st_size
    if backend == V4_ONNX:
        total_size += checkpoint.with_name(checkpoint.name + ".data").stat().st_size
    peak_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"backend": backend, "init_ms": round(init_ms, 3),
            "model_bytes": total_size, "cpu_threads": threads,
            "process_peak_rss_mib": round(peak_mem / 1024, 2),
            "peak_growth_over_imports_mib": round((peak_mem - start_mem) / 1024, 2),
            "prepared_tensor": summarize(pure_ms), "crop_to_gaze": summarize(crop_ms),
            "parity_outputs": parity, "native_preprocessing_outputs": crop_outputs}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2, choices=(1, 2, 3, 4))
    parser.add_argument("--repeats", type=int, default=160)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=BACKENDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.worker:
        print(json.dumps(run_worker(args.worker, args.repeats, args.threads)))
        return 0
    rows = []
    for backend in BACKENDS:
        command = [sys.executable, __file__, "--worker", backend, "--threads", str(args.threads),
                   "--repeats", str(args.repeats)]
        rows.append(json.loads(subprocess.check_output(command, cwd=PROJECT_ROOT, text=True)))
    parity = {}
    for name, left, right in (("V1", rows[0], rows[1]), ("V4", rows[2], rows[3])):
        for field in ("parity_outputs", "native_preprocessing_outputs"):
            deltas = (abs(a - b) for ys, zs in zip(left.pop(field), right.pop(field)) for a, b in zip(ys, zs))
            parity[f"{name}_{field}_max_rad"] = max(deltas)
    report = {"scope": "SIMULATED on-host batch-one CPU benchmark; no camera or MediaPipe detection",
              "repeats_per_backend": args.repeats, "max_pytorch_onnx_differences": parity, "models": rows}
    if any(value > 1e-4 for value in parity.values()):
        raise RuntimeError(f"Unexpected PyTorch vs ONNX mismatch: {parity}")
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
