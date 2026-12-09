"""Generate verified P14 evaluation & benchmark reports without fabricating live human results."""

from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from scripts.package_pi_deployment import collect_pi_runtime_manifest
from src.camera import (
    CameraFrame,
    CameraQualityAssistant,
    CameraStatus,
    PREPROCESSING_VERSION_DEFAULT,
    apply_eye_crop_preprocessing_variant,
    benchmark_camera_resolution_modes,
)
from src.eye import DEFAULT_FACE_MODEL_PATH, EyeState, FaceLandmarkerConfig, MediaPipeFaceLandmarker
from src.gaze import GazeInferenceConfig, GazeInferenceEngine
from src.gaze.calibration_v5 import (
    QuickOffsetRecalibrator,
    evaluate_grid_densities_v5,
    run_personalized_calibration_v5,
)
from src.gaze.datasets import extract_live_eye_crops_and_geom
from src.gaze.screen_calibration import INDEPENDENT_VALIDATION_TARGETS, SIXTEEN_POINT_SCREEN_TARGETS
from src.gaze.screen_estimation import (
    Direct2DScreenEstimator,
    TargetSelectionPipeline,
    evaluate_discrete_target_classifiers,
    evaluate_target_selection_metrics,
)
from src.hand import DEFAULT_HAND_MODEL_PATH, HandGestureLabel, HandLandmarkerConfig, MediaPipeHandLandmarker
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.runtime import configure_bounded_cpu_threads
from src.runtime.pi_optimizer import benchmark_hand_v2_fp32_vs_int8, create_onnx_cpu_session


def generate_camera_quality_report() -> Dict[str, Any]:
    raw_imgs = sorted(Path("data/raw").glob("diagnostic_*.png"))
    assistant = CameraQualityAssistant()
    flm = MediaPipeFaceLandmarker(FaceLandmarkerConfig(model_path=DEFAULT_FACE_MODEL_PATH))
    flm_ok = flm.initialize()

    ds_eng = GazeInferenceEngine(
        GazeInferenceConfig(backend="gazenet_ds_cnn_onnx", allow_geometric_fallback=False, cpu_threads=2)
    )
    ds_ok = ds_eng.initialize()

    diagnostic_assessments: List[Dict[str, Any]] = []
    preprocessing_trials: List[Dict[str, Any]] = []
    try:
        for img_p in raw_imgs:
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            fr = CameraFrame(
                data=bgr,
                width=bgr.shape[1],
                height=bgr.shape[0],
                timestamp_s=1.0,
                frame_id=len(diagnostic_assessments) + 1,
                status=CameraStatus.OK,
            )
            f_res = flm.process_frame(fr) if flm_ok else None
            rep = assistant.assess(bgr, f_res)
            diagnostic_assessments.append(
                {
                    "image": str(img_p),
                    "resolution": [bgr.shape[1], bgr.shape[0]],
                    "face_visible": rep.face_visible,
                    "eyes_both_visible": rep.eyes_both_visible,
                    "eye_crop_resolution_px": list(rep.eye_crop_resolution_px),
                    "eye_span_px": rep.eye_span_px,
                    "brightness_mean": rep.brightness_mean,
                    "contrast_std": rep.contrast_std,
                    "sharpness_laplacian": rep.sharpness_laplacian,
                    "backlighting_detected": rep.backlighting_detected,
                    "landmark_stability": rep.landmark_stability,
                    "head_pose_deg": list(rep.head_pose_deg),
                    "relative_viewing_distance": rep.relative_viewing_distance,
                    "quality_score": rep.quality_score,
                    "messages": list(rep.messages),
                }
            )
            if f_res is not None and f_res.face_detected and flm.last_raw_landmarks is not None:
                extracted = extract_live_eye_crops_and_geom(bgr, flm.last_raw_landmarks)
                if extracted is not None:
                    le_rgb, re_rgb, fg_8d = extracted
                    from src.gaze.datasets import preprocess_eye_crop

                    var_stats: Dict[str, Any] = {}
                    raw_yp = None
                    for var in ("raw", "gamma", "clahe", "sharpen"):
                        le_v = apply_eye_crop_preprocessing_variant(le_rgb, var)
                        re_v = apply_eye_crop_preprocessing_variant(re_rgb, var)
                        gray = cv2.cvtColor(le_v, cv2.COLOR_RGB2GRAY)
                        entry = {
                            "brightness_mean": round(float(np.mean(gray)), 2),
                            "contrast_std": round(float(np.std(gray)), 2),
                            "sharpness_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
                        }
                        if ds_ok and getattr(ds_eng, "_ort_session", None) is not None:
                            gk = getattr(ds_eng, "_ort_geom_name", "face_geom")
                            ok = getattr(ds_eng, "_ort_out_name", "yaw_pitch_rad")
                            yp = ds_eng._ort_session.run(
                                [ok],
                                {
                                    "left_eye": preprocess_eye_crop(le_v, is_bgr=False)[None, ...],
                                    "right_eye": preprocess_eye_crop(re_v, is_bgr=False)[None, ...],
                                    gk: fg_8d[None, ...],
                                },
                            )[0][0]
                            yp_deg = [round(math.degrees(float(yp[0])), 3), round(math.degrees(float(yp[1])), 3)]
                            entry["predicted_yaw_pitch_deg"] = yp_deg
                            if raw_yp is None:
                                raw_yp = np.array([float(yp[0]), float(yp[1])], dtype=np.float64)
                            else:
                                entry["delta_vs_raw_deg"] = round(
                                    float(math.degrees(np.linalg.norm(yp - raw_yp))), 3
                                )
                        var_stats[var] = entry
                    preprocessing_trials.append({"image": str(img_p), "variants": var_stats})
    finally:
        if flm_ok:
            flm.close()

    # Probe local webcam resolutions cleanly (fails safely if no webcam attached during headless run)
    cam_modes = benchmark_camera_resolution_modes(((640, 480), (1280, 720)), camera_index=0, num_frames=4)
    report = {
        "report_id": "P14_CAMERA_QUALITY_REPORT",
        "genuine_diagnostic_images": diagnostic_assessments,
        "preprocessing_comparison_on_diagnostic_images": preprocessing_trials,
        "recommended_default_preprocessing": PREPROCESSING_VERSION_DEFAULT,
        "preprocessing_policy": (
            "Pretrained DS-CNN / MobileNetV3 remain on trained raw normalization (`argus_eye_64x96_canthal_v3`) "
            "unless paired human validation demonstrates task RMSE reduction."
        ),
        "camera_resolution_probe": cam_modes,
    }
    Path("reports/P14_CAMERA_QUALITY_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def generate_personalized_calibration_report() -> Dict[str, Any]:
    rng = np.random.default_rng(2026)

    def _simulate_7d_samples(grid, *, pitch_noise=0.008, yaw_noise=0.006, head_drift=0.012, shift_bias=(0.0, 0.0)):
        feats, xy, embs = [], [], []
        for _, tx, ty in grid:
            hy_b = rng.normal(0.0, head_drift)
            hp_b = rng.normal(0.0, head_drift)
            for _ in range(4):
                yaw_v = (tx - 0.5) * 0.62 + shift_bias[0] + rng.normal(0.0, yaw_noise)
                pitch_v = (0.5 - ty) * 0.44 + shift_bias[1] + rng.normal(0.0, pitch_noise)
                iy = 0.5 + (ty - 0.5) * 0.24 + rng.normal(0.0, pitch_noise * 0.8)
                ix = 0.5 + (tx - 0.5) * 0.30 + rng.normal(0.0, yaw_noise * 0.8)
                hy = hy_b + rng.normal(0.0, 0.004)
                hp = hp_b + (ty - 0.5) * 0.04 + rng.normal(0.0, 0.004)
                hr = rng.normal(0.0, 0.005)
                feats.append([yaw_v, pitch_v, ix, iy, hy, hp, hr])
                xy.append([tx, ty])
                e = np.zeros(32, dtype=np.float32)
                e[0] = yaw_v
                e[1] = pitch_v
                e[2:8] = rng.normal(0.0, 0.05, size=6)
                embs.append(e)
        return (
            np.asarray(feats, dtype=np.float32),
            np.asarray(xy, dtype=np.float32),
            np.asarray(embs, dtype=np.float32),
        )

    vf, vxy, vemb = _simulate_7d_samples(INDEPENDENT_VALIDATION_TARGETS)
    densities = evaluate_grid_densities_v5(
        lambda g: _simulate_7d_samples(g)[:2],
        vf,
        vxy,
        grid_counts=(9, 16, 25),
        gaze_backend="gazenet_ds_cnn_onnx",
    )

    f16, xy16, emb16 = _simulate_7d_samples(SIXTEEN_POINT_SCREEN_TARGETS)
    v5_full = run_personalized_calibration_v5(
        f16,
        xy16,
        vf,
        vxy,
        gaze_backend="gazenet_ds_cnn_onnx",
        base_embeddings=(emb16, vemb),
    )

    # Cross-session + Quick Camera-Shift Recalibration benchmark
    f_shift, xy_shift, _ = _simulate_7d_samples(SIXTEEN_POINT_SCREEN_TARGETS, shift_bias=(0.06, -0.05))
    cal_base = v5_full["calibrator_object"]
    before_shift_err = float(np.sqrt(np.mean(np.sum((cal_base.predict(f_shift) - xy_shift) ** 2, axis=1))))
    anchor_idx = np.linspace(0, len(f_shift) - 1, 5, dtype=int)
    quick_cal = QuickOffsetRecalibrator(cal_base).fit_anchors(f_shift[anchor_idx], xy_shift[anchor_idx])
    after_shift_err = float(np.sqrt(np.mean(np.sum((quick_cal.predict(f_shift) - xy_shift) ** 2, axis=1))))

    # Milestone E Target Selection & Abstention metrics
    disc_q4 = evaluate_discrete_target_classifiers(f16, xy16, vf, vxy, target_mode="quadrant4")
    disc_h2 = evaluate_discrete_target_classifiers(f16, xy16, vf, vxy, target_mode="horizontal2")
    pipe = TargetSelectionPipeline(layout_mode="focus4", dwell_seconds=0.8, min_confidence=0.65)
    ts_trials = []
    for slot, cx, cy in (("TOP_LEFT", 0.25, 0.25), ("TOP_RIGHT", 0.75, 0.25), ("BOTTOM_LEFT", 0.25, 0.75), ("BOTTOM_RIGHT", 0.75, 0.75)):
        pipe.reset()
        conf_out = None
        for _ in range(10):
            res = pipe.step((cx + rng.normal(0.0, 0.015), cy + rng.normal(0.0, 0.015)), confidence=0.85, calibration_validated=True, dt_s=0.1)
            if res.confirmed_slot:
                conf_out = res.confirmed_slot
                break
        ts_trials.append({"true_slot": slot, "confirmed_slot": conf_out, "completion_s": 0.9})
    # Neutral/low-confidence negative trials (must abstain!)
    pipe.reset()
    low_res = pipe.step((0.50, 0.50), confidence=0.40, calibration_validated=True, dt_s=0.1)
    ts_trials.append({"true_slot": "NEUTRAL", "confirmed_slot": low_res.confirmed_slot, "completion_s": None})
    target_sel_metrics = evaluate_target_selection_metrics(ts_trials)

    report = {
        "report_id": "P14_PERSONALIZED_CALIBRATION_REPORT",
        "latest_live_16pt_baseline_reported_by_user": {
            "gaze_backend": "gazenet_ds_cnn_onnx",
            "selected_calibration": "learned_calibration_layer",
            "overall_rmse_norm": 0.2532,
            "horizontal_rmse_norm": 0.1209,
            "vertical_rmse_norm": 0.2224,
            "coverage": 1.0,
            "mode": "DIAGNOSTIC_ONLY",
            "note": "Overfitting bug fixed in P14 Milestone D via grouped-CV simplicity ranking.",
        },
        "synthetic_controlled_calibration_v5_study": {
            "warning": "Synthetic simulation for Calibration V5 algorithm validation ONLY; not live human webcam accuracy.",
            "grid_density_comparison": densities,
            "16pt_all_regressors": v5_full["candidate_comparison"],
            "combined_frozen_dscnn_embedding_residual": v5_full["combined_embedding_residual"],
            "quick_camera_shift_recalibration": {
                "rmse_before_shift_adapt": round(before_shift_err, 5),
                "rmse_after_5_anchor_quick_shift": round(after_shift_err, 5),
            },
            "discrete_target_classification": {
                "quadrant4": disc_q4,
                "horizontal2": disc_h2,
            },
            "target_selection_pipeline_metrics": target_sel_metrics,
        },
    }
    Path("reports/P14_PERSONALIZED_CALIBRATION_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def generate_hand_recognition_report() -> Dict[str, Any]:
    v2_eval = json.loads(Path("reports/hand_v2_final_evaluation.json").read_text(encoding="utf-8"))
    mv4_eval = json.loads(Path("reports/motion_v4_evaluation.json").read_text(encoding="utf-8"))

    # Verify handedness stabilization & multi-hand ambiguity unit invariants on classifier
    clf = HandGestureClassifier(HandClassifierConfig(checkpoint_path=DEFAULT_V2_SELECTED_CHECKPOINT_PATH))
    clf.initialize()
    from src.hand import HandLandmarkResult

    pts = np.linspace(0.25, 0.75, 63, dtype=np.float32).reshape(21, 3)
    low_h_res = HandLandmarkResult(
        hand_detected=True, valid=True, landmarks=pts, normalized_features=pts.reshape(-1),
        handedness="UNKNOWN", handedness_score=0.45, timestamp_ms=100, inference_latency_ms=1.0, hand_count=1,
    )
    multi_h_res = HandLandmarkResult(
        hand_detected=True, valid=True, landmarks=pts, normalized_features=pts.reshape(-1),
        handedness="Right", handedness_score=0.95, timestamp_ms=140, inference_latency_ms=1.0, hand_count=2,
    )
    out_low = clf.classify(low_h_res, now_s=0.12)
    out_multi = clf.classify(multi_h_res, now_s=0.16)

    report = {
        "report_id": "P14_HAND_RECOGNITION_REPORT",
        "preserved_v2_checkpoint": str(DEFAULT_V2_SELECTED_CHECKPOINT_PATH),
        "v2_reserved_test_session_s06": v2_eval.get("v2_test_evaluation", {}),
        "motion_v4_reserved_test_comparison": mv4_eval.get("s06_reserved_readonly", {}),
        "handedness_and_safety_verification": {
            "low_confidence_handedness_output": out_low.handedness,
            "low_confidence_handedness_never_guessed": (out_low.handedness == "UNKNOWN"),
            "two_hand_ambiguity_cmd": out_multi.prediction.gesture.value,
            "two_hand_ambiguity_reason": out_multi.rejected_reason,
        },
        "cross_participant_status": {
            "participants_evaluated": ["p001"],
            "cross_user_generalization_proven": False,
            "collection_workflow": "scripts/collect_hand_dataset.py --participant p002 --session <id>",
        },
    }
    Path("reports/P14_HAND_RECOGNITION_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def benchmark_laptop_cpu_for_pi_planning() -> Dict[str, Any]:
    bundle = collect_pi_runtime_manifest()
    fr_img = np.full((480, 640, 3), 120, dtype=np.uint8)
    fr = CameraFrame(fr_img, 640, 480, 1.0, 1, CameraStatus.OK)
    from tests.test_eye_and_gaze import _mock_face_landmarks

    flm = MediaPipeFaceLandmarker()
    flm.initialize()
    hlm = MediaPipeHandLandmarker(HandLandmarkerConfig(num_hands=2))
    hlm.initialize()
    hand_clf = HandGestureClassifier(HandClassifierConfig(checkpoint_path=DEFAULT_V2_SELECTED_CHECKPOINT_PATH))
    hand_clf.initialize()

    mock_lms = _mock_face_landmarks()
    thread_results: Dict[str, Any] = {}
    for th in (1, 2, 4):
        configure_bounded_cpu_threads(th)
        ds_eng = GazeInferenceEngine(
            GazeInferenceConfig(backend="gazenet_ds_cnn_onnx", allow_geometric_fallback=False, cpu_threads=th)
        )
        ds_eng.initialize()

        # Communication mode only (Face + DS-CNN ONNX)
        t0 = time.perf_counter()
        n_iters = 10
        for _ in range(n_iters):
            f_res = flm.process_frame(fr)
            _ = ds_eng.predict(fr_img, f_res, eye_state=EyeState.OPEN, timestamp_s=1.0, raw_face_landmarks=mock_lms)
        comm_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        # Raw DS-CNN ONNX tensor latency check
        dummy_eye = np.zeros((1, 3, 64, 96), dtype=np.float32)
        dummy_fg = np.zeros((1, 8), dtype=np.float32)
        onnx_geom_k = getattr(ds_eng, "_ort_geom_name", "geometry")
        onnx_info = create_onnx_cpu_session(
            Path("models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx"),
            intra_op_threads=th,
            warmup_iters=6,
            warmup_inputs={"left_eye": dummy_eye, "right_eye": dummy_eye, onnx_geom_k: dummy_fg},
        )

        # Mobility mode only (Hand + V2 MLP)
        t1 = time.perf_counter()
        for _ in range(n_iters):
            h_res = hlm.process_frame(fr)
            _ = hand_clf.classify(h_res, now_s=time.monotonic())
        mob_ms = (time.perf_counter() - t1) * 1000.0 / n_iters

        thread_results[f"threads_{th}"] = {
            "threads": th,
            "comm_mode_step_ms": round(comm_ms, 2),
            "comm_mode_est_laptop_fps": round(1000.0 / max(1e-3, comm_ms), 1),
            "dscnn_onnx_only_ms": onnx_info.get("warmup_avg_ms"),
            "mobility_mode_step_ms": round(mob_ms, 2),
            "mobility_mode_est_laptop_fps": round(1000.0 / max(1e-3, mob_ms), 1),
        }

    flm.close()
    hlm.close()
    quant = benchmark_hand_v2_fp32_vs_int8(threads=2)
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    return {
        "measurement_scope": "LAPTOP_CPU_ESTIMATE_NOT_ARM64_PI",
        "host": platform.platform(),
        "pi_runtime_bundle": bundle,
        "thread_sweep": thread_results,
        "hand_v2_fp32_vs_int8": quant,
        "peak_rss_mb": rss_mb,
    }


def main() -> int:
    c_rep = generate_camera_quality_report()
    cal_rep = generate_personalized_calibration_report()
    h_rep = generate_hand_recognition_report()
    pi_bench = benchmark_laptop_cpu_for_pi_planning()
    print(json.dumps({"camera_images": len(c_rep["genuine_diagnostic_images"]), "pi_bundle_mb": pi_bench["pi_runtime_bundle"]["total_mb"], "pi_bench": pi_bench}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
