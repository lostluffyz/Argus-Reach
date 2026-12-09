#!/usr/bin/env python3
"""P24.4 controlled same-session comparison of GazeNet V1 ONNX, GazeNet V4 ONNX, and Geometric.

Captures consented live frames in memory (never retains face images on disk),
evaluates all three backends on the exact same frames, and prints per-target
accuracy, accepted coverage, false activations, feature distributions, and latency.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import OpenCVCamera
from src.camera.devices import choose_camera
from src.eye import EyeState, FaceLandmarkerConfig, MediaPipeFaceLandmarker, TimestampBlinkDetector
from src.gaze.discrete_four_target import (
    REACH3_QUADRANT_TARGETS,
    REACH3_TILE_LABELS,
    label_from_xy,
    select_and_evaluate_four_target_classifiers,
)
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine, extract_screen_feature_vector
from src.runtime import configure_bounded_cpu_threads


def _collect_stage(
    cam: OpenCVCamera,
    face_lm: MediaPipeFaceLandmarker,
    blink_det: TimestampBlinkDetector,
    *,
    stage_name: str,
    samples_per_target: int,
) -> List[Tuple[int, np.ndarray, Any, Any, Any]]:
    targets = list(REACH3_QUADRANT_TARGETS)
    random.shuffle(targets)
    collected: List[Tuple[int, np.ndarray, Any, Any, Any]] = []
    win = "ARGUS P24.4 Backend Comparison"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1200, 900)

    for idx, (lbl, tx, ty) in enumerate(targets):
        settle_until = time.monotonic() + 1.1
        n_got = 0
        while n_got < samples_per_target:
            fr = cam.read()
            if not fr.is_valid:
                continue
            now_s = time.monotonic()
            f_res = face_lm.process_frame(fr)
            eye_m = blink_det.update_from_face_result(f_res, now_s)

            canvas = np.full((900, 1200, 3), (18, 22, 28), dtype=np.uint8)
            px, py = int(tx * 1200), int(ty * 900)
            cv2.circle(canvas, (px, py), 24, (80, 95, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 6, (255, 255, 255), -1, cv2.LINE_AA)
            msg = f"{stage_name}: {lbl} ({idx + 1}/4) [{n_got}/{samples_per_target}]"
            cv2.putText(canvas, msg, (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 245, 255), 2, cv2.LINE_AA)
            if now_s < settle_until:
                cv2.putText(canvas, "SETTLE EYES ON DOT...", (40, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 220, 255), 2, cv2.LINE_AA)
            cv2.imshow(win, canvas)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                cv2.destroyAllWindows()
                raise KeyboardInterrupt("Operator cancelled comparison")

            if now_s >= settle_until and f_res.face_detected and eye_m.state == EyeState.OPEN:
                raw_lms = getattr(face_lm, "last_raw_landmarks", None)
                if raw_lms is not None:
                    collected.append((label_from_xy((tx, ty)), fr.data.copy(), f_res, eye_m.state, raw_lms))
                    n_got += 1
                    time.sleep(0.05)

    cv2.destroyAllWindows()
    return collected


def _eval_backend(
    backend_name: str,
    fit_items: List[Tuple[int, np.ndarray, Any, Any, Any]],
    val_items: List[Tuple[int, np.ndarray, Any, Any, Any]],
) -> Dict[str, Any]:
    eng = GazeInferenceEngine(GazeInferenceConfig(backend=backend_name, cpu_threads=2, allow_geometric_fallback=False))
    if not eng.initialize():
        return {"backend": backend_name, "error": eng.last_error}

    def _extract(items):
        X, y, lat = [], [], []
        for lbl_idx, bgr, f_res, est, raw_lms in items:
            t0 = time.perf_counter()
            g_out = eng.predict(bgr, f_res, eye_state=est, timestamp_s=time.monotonic(), raw_face_landmarks=raw_lms)
            lat.append((time.perf_counter() - t0) * 1000.0)
            fv = extract_screen_feature_vector(f_res, g_out, include_geom_with_neural=True)
            if fv is not None:
                X.append(fv)
                y.append(lbl_idx)
        return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64), lat

    fit_X, fit_y, lat_f = _extract(fit_items)
    val_X, val_y, lat_v = _extract(val_items)
    res = select_and_evaluate_four_target_classifiers(fit_X, fit_y, val_X, val_y)

    # Raw feature distributions per target (yaw, pitch, iris_x, iris_y, head_yaw, head_pitch)
    dists: Dict[str, Any] = {}
    for c_idx, c_name in enumerate(REACH3_TILE_LABELS):
        mask = val_y == c_idx
        if np.any(mask):
            sub = val_X[mask]
            dists[c_name] = {
                "n": int(np.sum(mask)),
                "yaw_mean_std": [round(float(np.mean(sub[:, 0])), 4), round(float(np.std(sub[:, 0])), 4)],
                "pitch_mean_std": [round(float(np.mean(sub[:, 1])), 4), round(float(np.std(sub[:, 1])), 4)],
                "iris_x_mean_std": [round(float(np.mean(sub[:, 2])), 4), round(float(np.std(sub[:, 2])), 4)] if sub.shape[1] >= 4 else None,
                "iris_y_mean_std": [round(float(np.mean(sub[:, 3])), 4), round(float(np.std(sub[:, 3])), 4)] if sub.shape[1] >= 4 else None,
            }

    all_lat = np.asarray(lat_f + lat_v, dtype=np.float64)
    return {
        "backend": backend_name,
        "selected_metrics": res["selected_metrics"],
        "cv_selection": res["cv_selection"],
        "val_feature_distributions": dists,
        "latency_median_ms": round(float(np.median(all_lat)), 3),
        "latency_p95_ms": round(float(np.percentile(all_lat, 95)), 3),
    }


def main() -> int:
    configure_bounded_cpu_threads(2)
    dev = choose_camera(None, None, preferred_name_hint="C930e")
    cam = OpenCVCamera(camera_device=dev.source, width=640, height=480, target_fps=30.0, fourcc="MJPG", buffer_size=1)
    if not cam.open():
        print(f"[ERROR] Camera failed: {cam.last_error}", file=sys.stderr)
        return 1
    face_lm = MediaPipeFaceLandmarker(FaceLandmarkerConfig(num_faces=1))
    if not face_lm.initialize():
        print("[ERROR] FaceLandmarker failed", file=sys.stderr)
        cam.release()
        return 1
    blink_det = TimestampBlinkDetector()

    try:
        fit_items = _collect_stage(cam, face_lm, blink_det, stage_name="FIT", samples_per_target=12)
        val_items = _collect_stage(cam, face_lm, blink_det, stage_name="VAL", samples_per_target=8)
    finally:
        cam.release()
        face_lm.close()

    report = {
        "camera": dev.source,
        "fit_samples": len(fit_items),
        "val_samples": len(val_items),
        "backends": [
            _eval_backend(b, fit_items, val_items)
            for b in ("gazenet_ds_cnn_onnx", "gazenet_v4_onnx", "geometric")
        ],
    }
    out = Path("reports/p24_4_backend_comparison.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
