"""Unified gaze inference interface supporting geometric baseline, PyTorch GazeNet, and ONNX."""

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import time
from typing import Any, Optional, Tuple

import numpy as np
import torch

from src.eye.base import EyeState
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze.base import GazeDirection
from src.gaze.calibration import (
    CURRENT_GAZE_CALIBRATION_SCHEMA,
    DEFAULT_GAZE_CALIBRATION_PATH,
    GazeCalibrationProfile,
    is_current_canthal_calibration,
)
from src.gaze.datasets import extract_live_eye_crops_and_geom, preprocess_eye_crop
from src.gaze.estimator import GeometricGazeEstimator
from src.gaze.v4_release import (
    V4_BACKENDS, V4_ONNX, V4_PREPROCESSING, prepare_v4_eye, v4_default_path,
    validate_v4_onnx_session, verify_v4_artifact,
)
from src.gaze.gaze_net import (
    EYE_CROP_HEIGHT,
    EYE_CROP_WIDTH,
    FACE_GEOM_DIM,
    load_gazenet_checkpoint,
)
from src.gaze.mobilegaze import (
    decode_mobilegaze_bins,
    extract_face_crop_for_mobilegaze,
    load_mobilegaze_onnx_session,
    load_mobilegaze_pytorch_checkpoint,
)

logger = logging.getLogger(__name__)

SUPPORTED_GAZE_BACKENDS: tuple[str, ...] = (
    "geometric",
    "pytorch",
    "gazenet_ds_cnn",
    "gazenet_ds_cnn_full",
    "gazenet_ds_cnn_onnx",
    "gazenet_mobilenetv3",
    "gazenet_mobilenetv3_full",
    "gazenet_mobilenetv3_onnx",
    "gazenet_v3",
    *V4_BACKENDS,
    "hybrid_gaze_v2",
    "onnx",
    "mobilegaze_mobilenetv2",
    "mobilegaze_mobileone_s0",
    "mobilegaze_onnx",
)
DEFAULT_STAGE_B_GAZENET_PATH = Path("models/gaze_net_exp/stage_b_15000/argus_gazenet_stage_b_ds_cnn.pt")
DEFAULT_EXP_GAZENET_PATH = Path("models/gaze_net_exp/argus_gazenet_ds_cnn_exp.pt")
DEFAULT_FULL_DS_CNN_PATH = Path("models/gaze_net/ds_cnn_full/argus_gazenet_best.pt")
DEFAULT_FULL_DS_CNN_ONNX_PATH = Path("models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx")
DEFAULT_FULL_MOBILENETV3_PATH = Path("models/gaze_net/mobilenetv3_full/argus_gazenet_best.pt")
DEFAULT_FULL_MOBILENETV3_ONNX_PATH = Path("models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx")
DEFAULT_V3_EXP_GAZENET_PATH = Path("models/gaze_net_v3/argus_gazenet_v3_bounded_exp.pt")
DEFAULT_MOBILEGAZE_DIR = Path("models/mobilegaze")


@dataclass(frozen=True)
class GazeInferenceConfig:
    """Configuration for unified geometric / PyTorch / ONNX gaze prediction."""

    backend: str = "geometric"  # See SUPPORTED_GAZE_BACKENDS
    checkpoint_path: Optional[Path] = None
    gaze_calibration_path: Path = DEFAULT_GAZE_CALIBRATION_PATH
    allow_geometric_fallback: bool = True
    cpu_threads: int = 2
    hybrid_secondary_stride: int = 1
    hybrid_prefer_onnx: bool = True


@dataclass(frozen=True)
class GazeInferenceResult:
    """Continuous [yaw, pitch] + discrete direction output from GazeInferenceEngine."""

    valid: bool
    yaw_rad: Optional[float]
    pitch_rad: Optional[float]
    discrete_direction: GazeDirection
    confidence: float
    backend_used: str
    fallback_active: bool = False
    inference_latency_ms: float = 0.0
    error: Optional[str] = None
    disagreement_deg: Optional[float] = None
    disagreement_is_reliability_heuristic: bool = True


def geometric_features_to_continuous_yaw_pitch(
    geom: Any,
    *,
    head_yaw_gain: float = 0.15,
    head_pitch_gain: float = 0.15,
) -> Optional[tuple[float, float]]:
    """Map unmirrored MediaPipe EyeGeometryFeatures to continuous [yaw_rad, pitch_rad]."""
    if (
        geom is None
        or not geom.valid
        or geom.iris_rel_x is None
        or geom.iris_rel_y is None
        or not (math.isfinite(geom.iris_rel_x) and math.isfinite(geom.iris_rel_y))
    ):
        return None
    comp_x = float(geom.iris_rel_x) + head_yaw_gain * math.sin(float(geom.head_yaw_rad))
    comp_y = float(geom.iris_rel_y) + head_pitch_gain * math.sin(float(geom.head_pitch_rad))
    # Unmirrored camera: user left (+x) -> negative yaw; user down (+y) -> negative pitch (+Y up convention).
    yaw_rad = -(comp_x - 0.50) * 1.4
    pitch_rad = -(comp_y - 0.50) * 1.1
    return float(yaw_rad), float(pitch_rad)


def extract_screen_feature_vector(
    face_result: Optional[FaceLandmarkResult],
    gaze_result: Optional[GazeInferenceResult],
    *,
    include_geom_with_neural: bool = False,
) -> Optional[np.ndarray]:
    """Return consistent screen-calibration feature vector (7D eye+head or 2D/7D neural)."""
    if gaze_result is None or not gaze_result.valid or gaze_result.yaw_rad is None or gaze_result.pitch_rad is None:
        return None
    if (
        (gaze_result.backend_used == "geometric" or include_geom_with_neural)
        and face_result is not None
        and face_result.eye_geometry is not None
    ):
        g = face_result.eye_geometry
        if g.valid and g.iris_rel_x is not None and g.iris_rel_y is not None:
            return np.array(
                [
                    float(gaze_result.yaw_rad),
                    float(gaze_result.pitch_rad),
                    float(g.iris_rel_x),
                    float(g.iris_rel_y),
                    float(g.head_yaw_rad),
                    float(g.head_pitch_rad),
                    float(getattr(g, "head_roll_rad", 0.0)),
                ],
                dtype=np.float32,
            )
    return np.array([float(gaze_result.yaw_rad), float(gaze_result.pitch_rad)], dtype=np.float32)


class GazeInferenceEngine:
    """Shared inference wrapper supporting geometric baseline, GazeNet, and MobileGaze."""

    def __init__(self, config: Optional[GazeInferenceConfig] = None) -> None:
        self.config = config or GazeInferenceConfig()
        self._estimator = GeometricGazeEstimator()
        self._pt_model: Optional[torch.nn.Module] = None
        self._ort_session: Optional[Any] = None
        self._mg_pt_model: Optional[Any] = None
        self._mg_ort_session: Optional[Any] = None
        self._hybrid_engines: dict[str, "GazeInferenceEngine"] = {}
        self._hybrid_step: int = 0
        self._active_backend: str = "geometric"
        self._fallback_active: bool = False
        self._calibration_compatible: bool = False
        self._last_error: Optional[str] = None
        self._metadata: dict[str, Any] = {}
        self._checkpoint_sha256: str = "geometric"

    @property
    def checkpoint_sha256(self) -> str:
        """SHA-256 identity of the currently active model checkpoint (or backend identity)."""
        return self._checkpoint_sha256

    @property
    def active_backend(self) -> str:
        return self._active_backend

    @property
    def fallback_active(self) -> bool:
        return self._fallback_active

    @property
    def calibration_compatible(self) -> bool:
        """True only if active geometric calibration uses current v3 canthal schema."""
        return self._calibration_compatible

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def fallback_reason(self) -> Optional[str]:
        return self._last_error if self._fallback_active else None

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    @property
    def calibration_profile(self) -> GazeCalibrationProfile:
        return self._estimator.profile

    def set_calibration_profile(self, profile: GazeCalibrationProfile) -> None:
        self._estimator.set_profile(profile)
        self._calibration_compatible = is_current_canthal_calibration(profile)

    def initialize(self) -> bool:
        """Load profile (flagging stale pre-v3 schemas) and requested gaze model safely."""
        self._pt_model = None
        self._ort_session = None
        self._mg_pt_model = None
        self._mg_ort_session = None
        self._hybrid_engines = {}
        self._hybrid_step = 0
        self._active_backend = "geometric"
        self._fallback_active = False
        self._calibration_compatible = False
        self._last_error = None
        self._metadata = {}
        self._checkpoint_sha256 = "geometric"

        from src.runtime.paths import resolve_model_path

        req_backend = self.config.backend.strip().lower()
        # V4 uses only its calibrated screen mapping; the V1 geometric profile cannot scope it.
        if self.config.gaze_calibration_path is not None and req_backend not in V4_BACKENDS:
            resolved_cal = resolve_model_path(self.config.gaze_calibration_path)
            if resolved_cal.is_file():
                try:
                    prof = GazeCalibrationProfile.from_json(resolved_cal)
                    self._calibration_compatible = is_current_canthal_calibration(prof)
                    if self._calibration_compatible:
                        self._estimator.set_profile(prof)
                    elif prof.is_calibrated:
                        logger.warning(
                            "Refused stale gaze calibration schema (%s != %s); left uncalibrated until fresh calibration",
                            prof.calibration_schema_version,
                            CURRENT_GAZE_CALIBRATION_SCHEMA,
                        )
                except Exception as exc:
                    logger.warning("Ignored invalid gaze calibration (%s): %s", resolved_cal, exc)

        if req_backend == "geometric":
            return True

        ckpt = self.config.checkpoint_path
        if req_backend in V4_BACKENDS:
            try:
                path = resolve_model_path(ckpt if ckpt is not None else v4_default_path(req_backend))
                identity = verify_v4_artifact(path, req_backend)
                threads = max(1, min(4, int(self.config.cpu_threads)))
                if req_backend == V4_ONNX:
                    import onnxruntime as ort

                    options = ort.SessionOptions()
                    options.intra_op_num_threads = threads
                    options.inter_op_num_threads = 1
                    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
                    validate_v4_onnx_session(session)
                    self._ort_session = session
                    self._ort_geom_name, self._ort_out_name = "geometry", "gaze"
                else:
                    from src.gaze.gaze_net_v4 import load_v4_checkpoint

                    torch.set_num_threads(threads)
                    self._pt_model = load_v4_checkpoint(path)
                self._active_backend = req_backend
                self._checkpoint_sha256 = identity
                self._metadata = {
                    "checkpoint_path": str(path),
                    "preprocessing_version": V4_PREPROCESSING,
                    "experimental_not_promoted": True,
                }
                return True
            except Exception as exc:
                self._last_error = f"Experimental GazeNet V4 unavailable ({exc})"
                logger.warning(self._last_error)
                self._fallback_active = bool(self.config.allow_geometric_fallback)
                return self._fallback_active

        if req_backend in ("pytorch", "gazenet_ds_cnn", "gazenet_ds_cnn_full", "gazenet_mobilenetv3", "gazenet_mobilenetv3_full"):
            try:
                if ckpt is None:
                    if req_backend == "gazenet_ds_cnn":
                        for cand in (DEFAULT_STAGE_B_GAZENET_PATH, DEFAULT_EXP_GAZENET_PATH):
                            rc = resolve_model_path(cand)
                            if rc.is_file():
                                ckpt = rc
                                break
                    elif req_backend == "gazenet_ds_cnn_full":
                        rc = resolve_model_path(DEFAULT_FULL_DS_CNN_PATH)
                        if rc.is_file():
                            ckpt = rc
                    elif req_backend in ("gazenet_mobilenetv3", "gazenet_mobilenetv3_full"):
                        rc = resolve_model_path(DEFAULT_FULL_MOBILENETV3_PATH)
                        if rc.is_file():
                            ckpt = rc
                if ckpt is None:
                    raise FileNotFoundError(f"checkpoint_path not found for backend={req_backend!r}")
                ckpt = resolve_model_path(ckpt)
                model, payload = load_gazenet_checkpoint(Path(ckpt))
                if payload.get("format_version") != "nrl_argus_gazenet_ckpt_v1":
                    raise ValueError(f"Unsupported checkpoint format: {payload.get('format_version')!r}")
                cfg = payload.get("config", {})
                if (
                    int(cfg.get("eye_height", 0)) != EYE_CROP_HEIGHT
                    or int(cfg.get("eye_width", 0)) != EYE_CROP_WIDTH
                    or int(cfg.get("geom_dim", 0)) != FACE_GEOM_DIM
                ):
                    raise ValueError(f"Incompatible GazeNet checkpoint dimensions: {cfg}")
                expected_bb = (
                    "mobilenet_v3_small"
                    if "mobilenet" in req_backend
                    else ("ds_cnn" if "ds_cnn" in req_backend else None)
                )
                actual_bb = str(cfg.get("backbone", ""))
                if expected_bb is not None and actual_bb != expected_bb:
                    raise ValueError(f"Architecture mismatch: expected {expected_bb!r}, got {actual_bb!r}")
                self._pt_model = model
                self._metadata = {k: v for k, v in payload.items() if k != "state_dict"}
                self._active_backend = req_backend
                from src.gaze.model_registry import compute_file_sha256

                self._checkpoint_sha256 = compute_file_sha256(Path(ckpt)) or "unknown"
                return True
            except Exception as exc:
                self._last_error = f"PyTorch GazeNet unavailable ({exc})"
                logger.warning(self._last_error)
                if self.config.allow_geometric_fallback:
                    self._fallback_active = True
                    return True
                return False

        if req_backend == "gazenet_v3":
            try:
                from src.gaze.gaze_net_v3 import load_gazenet_v3_checkpoint
                from src.gaze.model_registry import compute_file_sha256

                v3_path = Path(ckpt) if ckpt is not None else DEFAULT_V3_EXP_GAZENET_PATH
                if not v3_path.is_file():
                    raise FileNotFoundError(f"GazeNet V3 checkpoint not found: {v3_path}")
                v3_model, payload = load_gazenet_v3_checkpoint(v3_path)
                if payload.get("format_version") != "nrl_argus_gazenet_v3_exp":
                    raise ValueError(f"Unsupported GazeNet V3 format: {payload.get('format_version')!r}")
                self._pt_model = v3_model
                self._metadata = {
                    **{k: v for k, v in payload.items() if k != "state_dict"},
                    "experimental_not_promoted": True,
                    "research_only": True,
                }
                self._active_backend = "gazenet_v3"
                self._checkpoint_sha256 = compute_file_sha256(v3_path) or "unknown"
                return True
            except Exception as exc:
                self._last_error = f"Experimental GazeNet V3 unavailable ({exc})"
                logger.warning(self._last_error)
                if self.config.allow_geometric_fallback:
                    self._fallback_active = True
                    return True
                return False

        if req_backend in ("mobilegaze_mobilenetv2", "mobilegaze_mobileone_s0"):
            arch = "mobilenetv2" if req_backend == "mobilegaze_mobilenetv2" else "mobileone_s0"
            default_w = DEFAULT_MOBILEGAZE_DIR / f"{arch}.pt"
            try:
                wpath = Path(ckpt) if ckpt is not None else default_w
                model_mg, meta_mg = load_mobilegaze_pytorch_checkpoint(wpath, arch=arch)
                self._mg_pt_model = model_mg
                self._metadata = meta_mg
                self._active_backend = req_backend
                return True
            except Exception as exc:
                self._last_error = f"MobileGaze {arch} unavailable ({exc})"
                logger.warning(self._last_error)
                if self.config.allow_geometric_fallback:
                    self._fallback_active = True
                    return True
                return False

        if req_backend == "mobilegaze_onnx":
            try:
                opath = Path(ckpt) if ckpt is not None else (DEFAULT_MOBILEGAZE_DIR / "mobilenetv2_gaze.onnx")
                self._mg_ort_session = load_mobilegaze_onnx_session(opath)
                self._metadata = {"arch": "mobilegaze_onnx", "onnx_path": str(opath)}
                self._active_backend = "mobilegaze_onnx"
                return True
            except Exception as exc:
                self._last_error = f"MobileGaze ONNX unavailable ({exc})"
                logger.warning(self._last_error)
                if self.config.allow_geometric_fallback:
                    self._fallback_active = True
                    return True
                return False

        if req_backend in ("onnx", "gazenet_ds_cnn_onnx", "gazenet_mobilenetv3_onnx"):
            try:
                if ckpt is None:
                    if req_backend == "gazenet_ds_cnn_onnx":
                        ckpt = resolve_model_path(DEFAULT_FULL_DS_CNN_ONNX_PATH)
                    elif req_backend == "gazenet_mobilenetv3_onnx":
                        ckpt = resolve_model_path(DEFAULT_FULL_MOBILENETV3_ONNX_PATH)
                else:
                    ckpt = resolve_model_path(ckpt)
                if ckpt is None or not Path(ckpt).is_file():
                    raise FileNotFoundError(f"ONNX model not found: {ckpt}")
                from src.gaze.importer import resolve_onnx_gazenet_io_names, validate_onnx_gazenet_model

                ref_pt = Path(ckpt).with_suffix(".pt")
                parity_rep = validate_onnx_gazenet_model(Path(ckpt), reference_pt_path=ref_pt if ref_pt.is_file() else None)
                if not parity_rep.get("valid"):
                    raise ValueError(f"ONNX validation failed: {parity_rep.get('error')}")
                if parity_rep.get("parity_checked") and not parity_rep.get("parity_passed"):
                    raise ValueError(
                        f"ONNX parity verification failed (max_abs_diff={parity_rep.get('max_abs_diff')}): refusing to activate"
                    )
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = max(1, int(self.config.cpu_threads))
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(str(ckpt), sess_options=opts, providers=["CPUExecutionProvider"])
                geom_name, out_name, _ = resolve_onnx_gazenet_io_names(sess)
                self._ort_session = sess
                self._ort_geom_name = geom_name
                self._ort_out_name = out_name
                self._metadata = {
                    "onnx_path": str(ckpt),
                    "inputs": ["left_eye", "right_eye", geom_name],
                    "output": out_name,
                    "parity": parity_rep,
                }
                self._active_backend = req_backend
                from src.gaze.model_registry import compute_file_sha256

                self._checkpoint_sha256 = compute_file_sha256(Path(ckpt)) or "unknown"
                return True
            except Exception as exc:
                self._last_error = f"ONNX GazeNet unavailable ({exc})"
                logger.warning(self._last_error)
                if self.config.allow_geometric_fallback:
                    self._fallback_active = True
                    return True
                return False

        if req_backend == "hybrid_gaze_v2":
            # Experimental confidence-aware hybrid combining DS-CNN + MobileNetV3 + Geometric
            prefer_onnx = bool(getattr(self.config, "hybrid_prefer_onnx", True))
            if prefer_onnx and DEFAULT_FULL_DS_CNN_ONNX_PATH.is_file() and DEFAULT_FULL_MOBILENETV3_ONNX_PATH.is_file():
                sub_specs = (
                    ("ds_cnn", "gazenet_ds_cnn_onnx"),
                    ("mobilenetv3", "gazenet_mobilenetv3_onnx"),
                )
            else:
                sub_specs = (
                    ("ds_cnn", "gazenet_ds_cnn_full" if DEFAULT_FULL_DS_CNN_PATH.is_file() else "gazenet_ds_cnn"),
                    ("mobilenetv3", "gazenet_mobilenetv3_full"),
                )
            for tag, sub_be in sub_specs:
                sub_eng = GazeInferenceEngine(
                    GazeInferenceConfig(
                        backend=sub_be,
                        gaze_calibration_path=self.config.gaze_calibration_path,
                        allow_geometric_fallback=False,
                        cpu_threads=self.config.cpu_threads,
                    )
                )
                if sub_eng.initialize():
                    self._hybrid_engines[tag] = sub_eng
            self._active_backend = "hybrid_gaze_v2"
            sub_hashes = [e.checkpoint_sha256[:12] for e in self._hybrid_engines.values()]
            self._checkpoint_sha256 = "hybrid_" + "_".join(sorted(sub_hashes)) if sub_hashes else "hybrid_geo"
            self._metadata = {
                "experimental_not_promoted": True,
                "active_sub_backends": ["geometric"] + list(self._hybrid_engines.keys()),
                "disagreement_is_reliability_heuristic": True,
            }
            return True

        self._last_error = f"Unsupported gaze backend: {self.config.backend!r}"
        return self.config.allow_geometric_fallback

    def predict(
        self,
        frame_bgr: Optional[np.ndarray],
        face_result: Optional[FaceLandmarkResult],
        *,
        eye_state: EyeState = EyeState.OPEN,
        timestamp_s: float = 0.0,
        raw_face_landmarks: Optional[Any] = None,
    ) -> GazeInferenceResult:
        """Run gaze estimation using active backend (geometric, PyTorch, or ONNX)."""
        if (
            face_result is None
            or not face_result.valid
            or not face_result.face_detected
            or eye_state != EyeState.OPEN
        ):
            return GazeInferenceResult(
                valid=False,
                yaw_rad=None,
                pitch_rad=None,
                discrete_direction=GazeDirection.UNKNOWN,
                confidence=0.0,
                backend_used=self._active_backend,
                fallback_active=self._fallback_active,
            )

        disc_est = self._estimator.estimate_from_face_result(
            face_result, eye_state=eye_state, timestamp_s=timestamp_s
        )

        if self._active_backend == "hybrid_gaze_v2":
            self._hybrid_step += 1
            t0 = time.perf_counter()
            yp_geo = geometric_features_to_continuous_yaw_pitch(
                face_result.eye_geometry,
                head_yaw_gain=self._estimator.profile.head_yaw_gain,
                head_pitch_gain=self._estimator.profile.head_pitch_gain,
            )
            preds: dict[str, tuple[float, float, float]] = {}
            if yp_geo is not None:
                preds["geometric"] = (yp_geo[0], yp_geo[1], 0.65)
            stride = max(1, int(self.config.hybrid_secondary_stride))
            for tag, eng in self._hybrid_engines.items():
                if tag == "mobilenetv3" and stride > 1 and (self._hybrid_step % stride) != 0:
                    continue
                sub_res = eng.predict(
                    frame_bgr,
                    face_result,
                    eye_state=eye_state,
                    timestamp_s=timestamp_s,
                    raw_face_landmarks=raw_face_landmarks,
                )
                if sub_res.valid and sub_res.yaw_rad is not None and sub_res.pitch_rad is not None:
                    w = 1.25 if tag == "ds_cnn" else 0.90
                    preds[tag] = (float(sub_res.yaw_rad), float(sub_res.pitch_rad), w)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if not preds:
                return GazeInferenceResult(
                    valid=False,
                    yaw_rad=None,
                    pitch_rad=None,
                    discrete_direction=GazeDirection.UNKNOWN,
                    confidence=0.0,
                    backend_used="hybrid_gaze_v2",
                    inference_latency_ms=round(lat_ms, 3),
                )
            vals = list(preds.values())
            yaws = np.array([v[0] for v in vals], dtype=np.float64)
            pitches = np.array([v[1] for v in vals], dtype=np.float64)
            base_w = np.array([v[2] for v in vals], dtype=np.float64)
            med_y, med_p = float(np.median(yaws)), float(np.median(pitches))
            dists_rad = np.hypot(yaws - med_y, pitches - med_p)
            disagree_deg = float(np.degrees(np.max(dists_rad))) if len(vals) >= 2 else 0.0
            # Down-weight discordant backends cleanly (reliability heuristic, NOT calibrated uncertainty)
            weights = base_w / np.maximum(0.03, dists_rad + 0.03)
            weights /= np.sum(weights)
            out_y = float(np.sum(yaws * weights))
            out_p = float(np.sum(pitches * weights))
            conf_adj = max(0.0, min(1.0, float(disc_est.confidence) * max(0.35, 1.0 - disagree_deg / 20.0)))
            return GazeInferenceResult(
                valid=True,
                yaw_rad=out_y,
                pitch_rad=out_p,
                discrete_direction=disc_est.direction,
                confidence=round(conf_adj, 4),
                backend_used="hybrid_gaze_v2",
                fallback_active=False,
                inference_latency_ms=round(lat_ms, 3),
                disagreement_deg=round(disagree_deg, 3),
                disagreement_is_reliability_heuristic=True,
            )

        if self._active_backend in (
            "pytorch",
            "gazenet_ds_cnn",
            "gazenet_ds_cnn_full",
            "gazenet_mobilenetv3",
            "gazenet_mobilenetv3_full",
            "gazenet_v3",
            *V4_BACKENDS,
            "onnx",
            "gazenet_ds_cnn_onnx",
            "gazenet_mobilenetv3_onnx",
        ) and frame_bgr is not None and raw_face_landmarks is not None:
            prepared = self._prepare_gazenet_inputs(
                frame_bgr, face_result, raw_face_landmarks, v4=self._active_backend in V4_BACKENDS,
            )
            if prepared is not None:
                le_t, re_t, fg_t = prepared
                t0 = time.perf_counter()
                v3_sigma_deg: Optional[float] = None
                if self._pt_model is not None and self._active_backend == "gazenet_v3" and hasattr(self._pt_model, "forward_with_uncertainty"):
                    with torch.no_grad():
                        pred_t, log_var_t = self._pt_model.forward_with_uncertainty(
                            torch.from_numpy(le_t),
                            torch.from_numpy(re_t),
                            torch.from_numpy(fg_t),
                        )
                        yp = pred_t.squeeze(0).numpy()
                        v3_sigma_deg = float(torch.sqrt(torch.sum(torch.exp(log_var_t), dim=1)).item()) * (180.0 / math.pi)
                elif self._ort_session is not None or self._pt_model is not None:
                    yp = self.predict_gazenet_tensors(le_t, re_t, fg_t)[0]
                else:
                    yp = None
                lat_ms = (time.perf_counter() - t0) * 1000.0
                if yp is not None and np.all(np.isfinite(yp)):
                    conf_out = float(disc_est.confidence)
                    if v3_sigma_deg is not None:
                        conf_out = max(0.05, min(1.0, conf_out * max(0.25, 1.0 - max(0.0, v3_sigma_deg - 6.0) / 18.0)))
                    return GazeInferenceResult(
                        valid=True,
                        yaw_rad=float(yp[0]),
                        pitch_rad=float(yp[1]),
                        discrete_direction=disc_est.direction,
                        confidence=round(conf_out, 4),
                        backend_used=self._active_backend,
                        fallback_active=self._fallback_active,
                        inference_latency_ms=round(lat_ms, 3),
                        disagreement_deg=(round(v3_sigma_deg, 3) if v3_sigma_deg is not None else None),
                    )

        if (
            self._active_backend in ("mobilegaze_mobilenetv2", "mobilegaze_mobileone_s0", "mobilegaze_onnx")
            and frame_bgr is not None
            and raw_face_landmarks is not None
        ):
            face_chw = extract_face_crop_for_mobilegaze(frame_bgr, raw_face_landmarks)
            if face_chw is not None:
                t0 = time.perf_counter()
                yaw_r: Optional[float] = None
                pitch_r: Optional[float] = None
                if self._mg_pt_model is not None:
                    with torch.no_grad():
                        ly, lp = self._mg_pt_model(torch.from_numpy(face_chw[None, ...]))
                    yaw_r, pitch_r = decode_mobilegaze_bins(ly.squeeze(0), lp.squeeze(0))
                elif self._mg_ort_session is not None:
                    inp_name = self._mg_ort_session.get_inputs()[0].name
                    outs = self._mg_ort_session.run(None, {inp_name: face_chw[None, ...]})
                    yaw_r, pitch_r = decode_mobilegaze_bins(
                        torch.from_numpy(outs[0][0]), torch.from_numpy(outs[1][0])
                    )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                if yaw_r is not None and pitch_r is not None and math.isfinite(yaw_r) and math.isfinite(pitch_r):
                    return GazeInferenceResult(
                        valid=True,
                        yaw_rad=float(yaw_r),
                        pitch_rad=float(pitch_r),
                        discrete_direction=disc_est.direction,
                        confidence=float(disc_est.confidence),
                        backend_used=self._active_backend,
                        fallback_active=self._fallback_active,
                        inference_latency_ms=round(lat_ms, 3),
                    )

        # Refuse silent neural-to-geometric per-frame switching when fallback is disabled
        if self._active_backend != "geometric" and not self.config.allow_geometric_fallback:
            return GazeInferenceResult(
                valid=False,
                yaw_rad=None,
                pitch_rad=None,
                discrete_direction=GazeDirection.UNKNOWN,
                confidence=0.0,
                backend_used=self._active_backend,
                fallback_active=False,
                error="neural_crops_or_landmarks_unavailable",
            )

        # Geometric baseline (or explicit fallback when crops/landmarks are unavailable)
        t0 = time.perf_counter()
        yp_geo = geometric_features_to_continuous_yaw_pitch(
            face_result.eye_geometry,
            head_yaw_gain=self._estimator.profile.head_yaw_gain,
            head_pitch_gain=self._estimator.profile.head_pitch_gain,
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        if yp_geo is None:
            return GazeInferenceResult(
                valid=False,
                yaw_rad=None,
                pitch_rad=None,
                discrete_direction=GazeDirection.UNKNOWN,
                confidence=0.0,
                backend_used="geometric",
                fallback_active=self._fallback_active,
            )
        return GazeInferenceResult(
            valid=True,
            yaw_rad=yp_geo[0],
            pitch_rad=yp_geo[1],
            discrete_direction=disc_est.direction,
            confidence=float(disc_est.confidence),
            backend_used="geometric",
            fallback_active=self._fallback_active,
            inference_latency_ms=round(lat_ms, 3),
        )

    def predict_gazenet_tensors(
        self, left_eye: np.ndarray, right_eye: np.ndarray, geometry: np.ndarray,
    ) -> np.ndarray:
        """Run an initialized GazeNet on prepared batch-one tensors."""
        if self._ort_session is not None:
            return self._ort_session.run(
                [self._ort_out_name],
                {"left_eye": left_eye, "right_eye": right_eye, self._ort_geom_name: geometry},
            )[0]
        if self._pt_model is not None:
            with torch.inference_mode():
                return self._pt_model(
                    torch.from_numpy(left_eye), torch.from_numpy(right_eye), torch.from_numpy(geometry),
                ).numpy()
        raise RuntimeError("No GazeNet tensor backend is initialized")

    @staticmethod
    def _prepare_gazenet_inputs(
        frame_bgr: Optional[np.ndarray],
        face_result: Optional[FaceLandmarkResult],
        raw_face_landmarks: Optional[Any],
        *,
        v4: bool = False,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if frame_bgr is None or face_result is None or raw_face_landmarks is None:
            return None
        geom = face_result.eye_geometry
        # Align MediaPipe GL pose (+Y up, +Z toward cam) with MPIIFaceGaze OpenCV pose (+Y down, +Z away):
        # C * R * C conjugation with C = diag(1, -1, -1) negates yaw and roll while preserving pitch.
        extracted = extract_live_eye_crops_and_geom(
            frame_bgr,
            raw_face_landmarks,
            head_yaw_rad=-float(geom.head_yaw_rad) if geom else 0.0,
            head_pitch_rad=float(geom.head_pitch_rad) if geom else 0.0,
            head_roll_rad=-float(getattr(geom, "head_roll_rad", 0.0)) if geom else 0.0,
        )
        if extracted is None:
            return None
        le_rgb, re_rgb, fg_8d = extracted
        if v4:
            return prepare_v4_eye(le_rgb), prepare_v4_eye(re_rgb), fg_8d[None, ...]
        return (
            preprocess_eye_crop(le_rgb, is_bgr=False)[None, ...],
            preprocess_eye_crop(re_rgb, is_bgr=False)[None, ...],
            fg_8d[None, ...],
        )

    def extract_encoder_embedding(
        self,
        frame_bgr: Optional[np.ndarray],
        face_result: Optional[FaceLandmarkResult],
        raw_face_landmarks: Optional[Any],
    ) -> Optional[np.ndarray]:
        """Extract frozen fused encoder embedding (288D); lazily loads sibling .pt encoder for ONNX backends."""
        enc_model = self._pt_model
        if enc_model is None and self._active_backend in ("onnx", "gazenet_ds_cnn_onnx", "gazenet_mobilenetv3_onnx"):
            sibling = getattr(self, "_encoder_pt_cache", None)
            if sibling is None:
                cand_pt: Optional[Path] = None
                onnx_p = (self._metadata or {}).get("onnx_path")
                if onnx_p and Path(str(onnx_p)).with_suffix(".pt").is_file():
                    cand_pt = Path(str(onnx_p)).with_suffix(".pt")
                elif "mobilenet" in self._active_backend and DEFAULT_FULL_MOBILENETV3_PATH.is_file():
                    cand_pt = DEFAULT_FULL_MOBILENETV3_PATH
                elif DEFAULT_FULL_DS_CNN_PATH.is_file():
                    cand_pt = DEFAULT_FULL_DS_CNN_PATH
                if cand_pt is not None:
                    try:
                        sibling, _ = load_gazenet_checkpoint(cand_pt)
                        self._encoder_pt_cache = sibling
                    except Exception:
                        sibling = None
            enc_model = sibling

        if enc_model is None or not hasattr(enc_model, "encode_features"):
            return None
        prepared = self._prepare_gazenet_inputs(frame_bgr, face_result, raw_face_landmarks)
        if prepared is None:
            return None
        le_t, re_t, fg_t = prepared
        with torch.no_grad():
            emb = enc_model.encode_features(
                torch.from_numpy(le_t),
                torch.from_numpy(re_t),
                torch.from_numpy(fg_t),
            )
        return emb.squeeze(0).cpu().numpy().astype(np.float32)
