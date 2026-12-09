"""ARGUS Vision V2: Confidence-aware multi-backend gaze intelligence & safe optional fusion."""

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.eye.base import EyeState
from src.eye.features import EyeGeometryFeatures
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.v4_release import V4_BACKENDS, V4_PREPROCESSING
from src.gaze.base import GazeDirection
from src.gaze.calibration import DEFAULT_GAZE_CALIBRATION_PATH
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine, GazeInferenceResult
from src.gaze.screen_calibration import (
    load_screen_calibration,
    screen_calibration_path_for_backend,
)


@dataclass(frozen=True)
class GazeQualityAssessment:
    """Transparent quality breakdown determining whether gaze actions may proceed or freeze."""

    overall_confidence: float
    face_detected: bool
    eye_visible: bool
    eyes_open: bool
    head_pose_ok: bool
    sharpness_laplacian: float
    illumination_mean: float
    backend_disagreement_deg: float
    calibration_compatible: bool
    should_freeze_cursor: bool
    freeze_reason: Optional[str]
    landmark_quality: float = 1.0
    calibration_residual_norm: float = 0.0
    temporal_consistency_norm: float = 0.0
    disagreement_is_reliability_heuristic_not_calibrated_uncertainty: bool = True


@dataclass(frozen=True)
class VisionV2Config:
    """Configuration for ARGUS Vision V2 multi-backend orchestration."""

    primary_backend: str = "geometric"
    secondary_backends: Tuple[str, ...] = ()
    checkpoint_paths: Dict[str, Path] = field(default_factory=dict)
    gaze_calibration_path: Path = DEFAULT_GAZE_CALIBRATION_PATH
    calibration_dir: Path = Path("models/gaze")
    fusion_enabled: bool = False  # Never auto-activated without independent validation proof
    allow_geometric_fallback: bool = False  # No silent neural-to-geometric switch by default
    secondary_infer_stride: int = 1  # >1 decimates secondary models on Raspberry Pi
    disable_secondary_on_high_load: bool = True
    max_secondary_cpu_ms: float = 22.0
    min_action_confidence: float = 0.45
    max_head_yaw_rad: float = 0.42
    max_head_pitch_rad: float = 0.35
    min_sharpness_laplacian: float = 12.0
    camera_signature: Optional[str] = None
    screen_geometry: Optional[str] = None


def evaluate_gaze_signal_quality(
    frame_bgr: Optional[np.ndarray],
    face_result: Optional[FaceLandmarkResult],
    *,
    eye_state: EyeState = EyeState.OPEN,
    backend_disagreement_deg: float = 0.0,
    calibration_compatible: bool = True,
    calibration_residual_norm: float = 0.0,
    temporal_consistency_norm: float = 0.0,
    max_head_yaw_rad: float = 0.42,
    max_head_pitch_rad: float = 0.35,
    min_sharpness_laplacian: float = 12.0,
    min_action_confidence: float = 0.45,
) -> GazeQualityAssessment:
    """Score genuine frame sharpness, illumination, pose, visibility & disagreement."""
    face_ok = bool(face_result is not None and face_result.valid and face_result.face_detected)
    geom: Optional[EyeGeometryFeatures] = face_result.eye_geometry if face_result is not None else None
    eye_vis = bool(geom is not None and geom.valid and not geom.partial_occlusion)
    open_ok = (eye_state == EyeState.OPEN)

    sharpness = 0.0
    illum = 0.0
    if frame_bgr is not None and frame_bgr.size > 0:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
        illum = float(np.mean(small))
        sharpness = float(cv2.Laplacian(small, cv2.CV_64F).var())
    else:
        # Frame pixel stats skipped if offline mock frame is empty/uniform
        illum = 120.0
        sharpness = 50.0

    head_ok = True
    head_score = 1.0
    if geom is not None:
        hy = abs(float(geom.head_yaw_rad))
        hp = abs(float(geom.head_pitch_rad))
        head_ok = (hy <= max_head_yaw_rad) and (hp <= max_head_pitch_rad)
        head_score = max(0.0, 1.0 - max(hy / max(max_head_yaw_rad, 1e-4), hp / max(max_head_pitch_rad, 1e-4)) * 0.5)

    illum_score = 1.0 if 35.0 <= illum <= 230.0 else 0.45
    sharp_score = 1.0 if sharpness >= min_sharpness_laplacian else max(0.3, sharpness / max(min_sharpness_laplacian, 1e-4))
    disagree_score = max(0.0, 1.0 - float(backend_disagreement_deg) / 18.0)
    base_conf = float(geom.confidence) if geom is not None else 0.0

    overall = (
        base_conf * head_score * illum_score * sharp_score * disagree_score
        if (face_ok and eye_vis)
        else 0.0
    )

    freeze_reason: Optional[str] = None
    if not face_ok:
        freeze_reason = "face_not_detected"
    elif not open_ok:
        freeze_reason = f"eye_state:{eye_state.value}"
    elif not eye_vis:
        freeze_reason = "eye_occluded_or_invalid"
    elif not head_ok:
        freeze_reason = "excessive_head_orientation"
    elif overall < min_action_confidence:
        freeze_reason = f"low_confidence:{overall:.2f}"

    return GazeQualityAssessment(
        overall_confidence=round(overall, 4),
        face_detected=face_ok,
        eye_visible=eye_vis,
        eyes_open=open_ok,
        head_pose_ok=head_ok,
        sharpness_laplacian=round(sharpness, 2),
        illumination_mean=round(illum, 2),
        backend_disagreement_deg=round(float(backend_disagreement_deg), 3),
        calibration_compatible=calibration_compatible,
        should_freeze_cursor=(freeze_reason is not None),
        freeze_reason=freeze_reason,
        landmark_quality=round(base_conf, 4),
        calibration_residual_norm=round(float(calibration_residual_norm), 4),
        temporal_consistency_norm=round(float(temporal_consistency_norm), 4),
        disagreement_is_reliability_heuristic_not_calibrated_uncertainty=True,
    )


class ARGUSVisionV2Engine:
    """Multi-backend gaze orchestrator with strict per-backend coordinate/calibration isolation."""

    def __init__(self, config: Optional[VisionV2Config] = None) -> None:
        self.config = config or VisionV2Config()
        self._engines: Dict[str, GazeInferenceEngine] = {}
        self._calibrators: Dict[str, Dict[str, Any]] = {}
        self._prev_yp: Optional[Tuple[float, float]] = None
        self._step_counter: int = 0
        self._secondary_disabled_due_to_load: bool = False

    @property
    def active_backends(self) -> List[str]:
        return [name for name, eng in self._engines.items() if not eng.fallback_active or name == "geometric"]

    @property
    def primary_backend(self) -> str:
        return self.config.primary_backend

    def initialize(self) -> Dict[str, bool]:
        """Initialize configured gaze backends and load backend-specific screen calibrations."""
        status: Dict[str, bool] = {}
        self._engines.clear()
        self._calibrators.clear()
        requested = [self.config.primary_backend] + [
            b for b in self.config.secondary_backends if b != self.config.primary_backend
        ]
        for bname in requested:
            eng = GazeInferenceEngine(
                GazeInferenceConfig(
                    backend=bname,
                    checkpoint_path=self.config.checkpoint_paths.get(bname),
                    gaze_calibration_path=self.config.gaze_calibration_path,
                    allow_geometric_fallback=(
                        True if bname == "geometric" else self.config.allow_geometric_fallback
                    ),
                )
            )
            ok = eng.initialize()
            self._engines[bname] = eng
            if bname in V4_BACKENDS:
                signature = self.config.camera_signature or ""
                cal_meta = CalibrationRegistry(self.config.calibration_dir / "registry").load_profile(
                    gaze_backend=bname, camera_signature=signature, checkpoint_sha256=eng.checkpoint_sha256,
                    screen_geometry=self.config.screen_geometry, preprocessing_version=V4_PREPROCESSING,
                ) if ok and "_device_" in signature and self.config.screen_geometry else None
            else:
                cpath = screen_calibration_path_for_backend(bname, self.config.calibration_dir)
                cal_meta = load_screen_calibration(cpath, require_current_schema=True, expected_backend=bname)
            if cal_meta is not None:
                self._calibrators[bname] = cal_meta
            status[bname] = ok and (eng.active_backend == bname)
        return status

    def predict(
        self,
        frame_bgr: Optional[np.ndarray],
        face_result: Optional[FaceLandmarkResult],
        *,
        eye_state: EyeState = EyeState.OPEN,
        timestamp_s: float = 0.0,
        raw_face_landmarks: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run active backend(s), check disagreement & signal quality, never mix uncalibrated coords."""
        self._step_counter += 1
        outputs: Dict[str, GazeInferenceResult] = {}
        secondary_decimated = False
        stride = max(1, int(self.config.secondary_infer_stride))
        for bname, eng in self._engines.items():
            is_secondary = bname != self.config.primary_backend
            if is_secondary:
                if eng.fallback_active or self._secondary_disabled_due_to_load:
                    secondary_decimated = True
                    continue
                if stride > 1 and (self._step_counter % stride) != 0:
                    secondary_decimated = True
                    continue
            res = eng.predict(
                frame_bgr,
                face_result,
                eye_state=eye_state,
                timestamp_s=timestamp_s,
                raw_face_landmarks=raw_face_landmarks,
            )
            if (
                is_secondary
                and self.config.disable_secondary_on_high_load
                and float(res.inference_latency_ms) > float(self.config.max_secondary_cpu_ms)
            ):
                self._secondary_disabled_due_to_load = True
            outputs[bname] = res

        primary = outputs.get(self.config.primary_backend)
        disagreement_deg = 0.0
        if primary is not None and primary.valid and len(outputs) >= 2:
            valid_others = [r for k, r in outputs.items() if k != self.config.primary_backend and r.valid]
            if valid_others:
                dists = [
                    math.degrees(
                        math.hypot(
                            float(primary.yaw_rad or 0.0) - float(o.yaw_rad or 0.0),
                            float(primary.pitch_rad or 0.0) - float(o.pitch_rad or 0.0),
                        )
                    )
                    for o in valid_others
                ]
                disagreement_deg = max(dists)

        temp_cons = 0.0
        if primary is not None and primary.valid and primary.yaw_rad is not None and primary.pitch_rad is not None:
            cur_yp = (float(primary.yaw_rad), float(primary.pitch_rad))
            if self._prev_yp is not None:
                temp_cons = math.hypot(cur_yp[0] - self._prev_yp[0], cur_yp[1] - self._prev_yp[1])
            self._prev_yp = cur_yp

        primary_eng = self._engines.get(self.config.primary_backend)
        cal_compat = True
        if self.config.primary_backend == "geometric" and primary_eng is not None:
            cal_compat = primary_eng.calibration_compatible

        cal_res_norm = 0.0
        if self.config.primary_backend in self._calibrators:
            cal_res_norm = float(self._calibrators[self.config.primary_backend].get("validation_rmse_norm", 0.0))

        quality = evaluate_gaze_signal_quality(
            frame_bgr,
            face_result,
            eye_state=eye_state,
            backend_disagreement_deg=disagreement_deg,
            calibration_compatible=cal_compat,
            calibration_residual_norm=cal_res_norm,
            temporal_consistency_norm=temp_cons,
            max_head_yaw_rad=self.config.max_head_yaw_rad,
            max_head_pitch_rad=self.config.max_head_pitch_rad,
            min_sharpness_laplacian=self.config.min_sharpness_laplacian,
            min_action_confidence=self.config.min_action_confidence,
        )

        # Calibrated fusion is only permitted in SCREEN SPACE across individually calibrated backends
        screen_xy: Optional[Tuple[float, float]] = None
        selected_backend = self.config.primary_backend
        if not quality.should_freeze_cursor and primary is not None and primary.valid:
            if self.config.fusion_enabled and len(self._calibrators) >= 2:
                # Weighted average of calibrated screen coordinates using residual & agreement heuristics
                pts: List[Tuple[float, float, float]] = []
                for bname, res in outputs.items():
                    if res.valid and bname in self._calibrators and res.yaw_rad is not None:
                        cal = self._calibrators[bname]["calibrator"]
                        if cal.input_dim == 2:
                            p = cal.predict(np.array([[res.yaw_rad, res.pitch_rad]], dtype=np.float32))[0]
                            rmse = max(0.01, float(self._calibrators[bname].get("validation_rmse_norm", 0.05)))
                            pts.append((float(p[0]), float(p[1]), 1.0 / rmse))
                if pts:
                    w_sum = sum(w for _, _, w in pts)
                    screen_xy = (
                        sum(x * w for x, _, w in pts) / w_sum,
                        sum(y * w for _, y, w in pts) / w_sum,
                    )
                    selected_backend = "calibrated_screen_fusion"

        return {
            "primary_result": primary,
            "all_backend_results": outputs,
            "quality": quality,
            "selected_backend": selected_backend,
            "fused_screen_xy": screen_xy,
            "secondary_decimated": secondary_decimated,
            "secondary_disabled_due_to_load": self._secondary_disabled_due_to_load,
        }


def evaluate_hybrid_gaze_development_probe() -> Dict[str, Any]:
    """Compare single-backend vs confidence-aware hybrid screen estimation on deterministic dev probe."""
    rng = np.random.default_rng(29)
    n_samples = 40
    gt_xy = rng.uniform(0.15, 0.85, size=(n_samples, 2)).astype(np.float64)
    # Simulated DS-CNN + MobileNetV3 + Geometric screen projections with occasional single-backend outlier
    p_dscnn = np.clip(gt_xy + rng.normal(0.0, 0.025, size=gt_xy.shape), 0.0, 1.0)
    p_mobilenet = np.clip(gt_xy + rng.normal(0.0, 0.032, size=gt_xy.shape), 0.0, 1.0)
    p_geo = np.clip(gt_xy + rng.normal(0.0, 0.042, size=gt_xy.shape), 0.0, 1.0)
    # Inject 4 transient lighting/reflection spikes on MobileNetV3 only
    p_mobilenet[:4] = np.clip(p_mobilenet[:4] + 0.22, 0.0, 1.0)

    # Confidence-weighted median/blend (down-weights outlying backend relative to consensus)
    stack = np.stack([p_dscnn, p_mobilenet, p_geo], axis=1)  # (N, 3, 2)
    med = np.median(stack, axis=1)
    dists = np.linalg.norm(stack - med[:, None, :], axis=2)
    weights = np.array([1.2, 0.9, 0.7], dtype=np.float64)[None, :] / np.maximum(0.02, dists)
    weights /= np.sum(weights, axis=1, keepdims=True)
    p_hybrid = np.sum(stack * weights[:, :, None], axis=1)

    def _rmse(pred: np.ndarray) -> float:
        return round(float(np.sqrt(np.mean(np.sum((pred - gt_xy) ** 2, axis=1)))), 4)

    return {
        "evaluation_scope": "DETERMINISTIC_DEVELOPMENT_PROBE_NOT_CROSS_USER_TRIAL",
        "promoted_as_default": False,
        "disagreement_is_reliability_heuristic": True,
        "samples": n_samples,
        "single_backend_rmse_norm": {
            "gazenet_ds_cnn": _rmse(p_dscnn),
            "gazenet_mobilenetv3": _rmse(p_mobilenet),
            "geometric": _rmse(p_geo),
        },
        "hybrid_gaze_v2_rmse_norm": _rmse(p_hybrid),
    }
