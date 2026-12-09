"""Versioned gaze model registry with strict compatibility checks, SHA-256 provenance, and rollback."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

from src.gaze.calibration import CURRENT_GAZE_CALIBRATION_SCHEMA, DEFAULT_GAZE_CALIBRATION_PATH
from src.gaze.gaze_net import EYE_CROP_HEIGHT, EYE_CROP_WIDTH, FACE_GEOM_DIM
from src.gaze.importer import (
    EXPECTED_CKPT_FORMAT,
    EXPECTED_GEOM_FEATURES,
    EXPECTED_IMAGENET_MEAN,
    EXPECTED_IMAGENET_STD,
    validate_onnx_gazenet_model,
    validate_pytorch_gazenet_checkpoint,
)

DEFAULT_MODEL_REGISTRY_PATH = Path("configs/gaze_model_registry.json")
REGISTRY_SCHEMA_VERSION = "argus_gaze_model_registry_v1"

# Preserved Colab research metrics (MPIIFaceGaze: 37,660 accepted = 24,514 train / 5,122 val / 8,024 test across 15p)
COLAB_MPII_SPLIT_PROVENANCE = {
    "dataset": "MPIIFaceGaze",
    "accepted_samples": 37660,
    "train_samples": 24514,
    "val_samples": 5122,
    "independent_test_samples": 8024,
    "participants": 15,
    "participant_disjoint_verified": True,
    "source": "Google Colab GPU training run (checkpoints arrive separately via deployment ZIP)",
}


def compute_file_sha256(path: Path) -> Optional[str]:
    """Compute SHA-256 hex digest of an existing file without loading full file into RAM."""
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class GazeModelEntry:
    """Versioned registry entry for a geometric, PyTorch, ONNX, or hybrid gaze model."""

    model_id: str
    backend_type: str  # geometric | pytorch | onnx | hybrid
    runtime_backend: str  # backend identifier accepted by GazeInferenceConfig / VisionV2
    architecture: str
    param_count: int
    checkpoint_path: Optional[str]
    checkpoint_hash: Optional[str]
    feature_schema: Dict[str, Any]
    input_normalization: Dict[str, Any]
    output_conventions: Dict[str, Any]
    training_provenance: Dict[str, Any]
    validation_metrics: Dict[str, Any]
    independent_test_metrics: Dict[str, Any]
    deployment_status: str  # READY_BASELINE | READY_STAGE_B | AWAITING_IMPORT | READY_IMPORTED | EXPERIMENTAL_NOT_PROMOTED | INVALID
    research_role: str = ""
    fallback_policy: str = "explicit_only_no_silent_switch"
    updated_utc: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "GazeModelEntry":
        return cls(**payload)


def build_default_registry_entries() -> List[GazeModelEntry]:
    """Build canonical P12 gaze model entries preserving Stage B, Colab research slots, and hybrid."""
    stage_b_path = Path("models/gaze_net_exp/stage_b_15000/argus_gazenet_stage_b_ds_cnn.pt")
    stage_b_hash = compute_file_sha256(stage_b_path)
    geo_path = DEFAULT_GAZE_CALIBRATION_PATH

    std_gazenet_schema = {
        "checkpoint_format": EXPECTED_CKPT_FORMAT,
        "left_eye_shape": [1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH],
        "right_eye_shape": [1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH],
        "face_geom_dim": FACE_GEOM_DIM,
        "face_geom_order": list(EXPECTED_GEOM_FEATURES),
    }
    std_gazenet_norm = {
        "rgb_scale": "1/255.0",
        "imagenet_mean": list(EXPECTED_IMAGENET_MEAN),
        "imagenet_std": list(EXPECTED_IMAGENET_STD),
        "eye_ordering": "unmirrored camera: smaller X = right_eye, larger X = left_eye",
    }
    std_gazenet_out = {
        "output_shape": [1, 2],
        "units": "radians",
        "axes": ["yaw_rad", "pitch_rad"],
        "convention": "+yaw=right_cam_neg, +pitch=up (+Y up cam -Z)",
    }

    return [
        GazeModelEntry(
            model_id="geometric_canthal_v3",
            backend_type="geometric",
            runtime_backend="geometric",
            architecture="GeometricGazeEstimator (roll-aligned canthal iris + head pose)",
            param_count=0,
            checkpoint_path=str(geo_path),
            checkpoint_hash=compute_file_sha256(geo_path),
            feature_schema={
                "calibration_schema": CURRENT_GAZE_CALIBRATION_SCHEMA,
                "legacy_on_disk_schema": "v2_head_compensated",
                "screen_feature_dim": 7,
            },
            input_normalization={"canthal_width_norm": True, "vertical_baseline": "0.40 * span_x"},
            output_conventions={
                "axes": ["yaw_rad", "pitch_rad", "discrete_direction"],
                "convention": "unmirrored camera: yaw < 0 = user left, pitch > 0 = user up",
            },
            training_provenance={"dataset": "per-user live calibration", "zero_ml_weights": True},
            validation_metrics={"note": "Requires live per-user [C] calibration; screen RMSE measured post-fit"},
            independent_test_metrics={"note": "User/session dependent"},
            deployment_status="READY_BASELINE",
            research_role="Deterministic non-neural baseline; requires explicit selection or opt-in fallback",
        ),
        GazeModelEntry(
            model_id="gazenet_ds_cnn_stage_b",
            backend_type="pytorch",
            runtime_backend="gazenet_ds_cnn",
            architecture="ARGUSGazeNet (ds_cnn)",
            param_count=97146,
            checkpoint_path=str(stage_b_path),
            checkpoint_hash=stage_b_hash,
            feature_schema=std_gazenet_schema,
            input_normalization=std_gazenet_norm,
            output_conventions=std_gazenet_out,
            training_provenance={
                "dataset": "MPIIFaceGaze (local Stage B subset)",
                "samples": 14997,
                "epochs": 12,
                "participant_disjoint_verified": True,
            },
            validation_metrics={
                "mean_angular_error_deg": 5.3556,
                "median_angular_error_deg": 4.8026,
                "p95_angular_error_deg": 11.1884,
            },
            independent_test_metrics={
                "mean_angular_error_deg": 5.9333,
                "avg_cpu_latency_ms": 6.952,
            },
            deployment_status="READY_STAGE_B" if stage_b_hash else "MISSING_LOCAL_FILE",
            research_role="Active local neural baseline until full Colab deployment ZIP is imported",
        ),
        GazeModelEntry(
            model_id="gazenet_ds_cnn_full",
            backend_type="pytorch",
            runtime_backend="gazenet_ds_cnn_full",
            architecture="ARGUSGazeNet (ds_cnn)",
            param_count=97146,
            checkpoint_path="models/gaze_net/ds_cnn_full/argus_gazenet_best.pt",
            checkpoint_hash=None,
            feature_schema=std_gazenet_schema,
            input_normalization=std_gazenet_norm,
            output_conventions=std_gazenet_out,
            training_provenance=dict(COLAB_MPII_SPLIT_PROVENANCE),
            validation_metrics={"mean_angular_error_deg": 4.941},
            independent_test_metrics={
                "mean_angular_error_deg": 5.1002,
                "median_angular_error_deg": 4.2476,
                "p95_angular_error_deg": 11.5013,
                "yaw_mae_deg": 3.0428,
                "pitch_mae_deg": 3.5948,
                "generalization_gap_deg": 0.1592,
                "within_3_deg_pct": 31.343,
                "within_5_deg_pct": 58.524,
                "within_10_deg_pct": 89.818,
                "colab_cpu_inference_ms": 7.344,
                "checkpoint_size_mb": 0.410,
            },
            deployment_status="AWAITING_IMPORT",
            research_role="Preferred provisional embedded engineering candidate (size, latency, generalization)",
        ),
        GazeModelEntry(
            model_id="gazenet_mobilenetv3_full",
            backend_type="pytorch",
            runtime_backend="gazenet_mobilenetv3",
            architecture="ARGUSGazeNet (mobilenet_v3_small)",
            param_count=1048162,
            checkpoint_path="models/gaze_net/mobilenetv3_full/argus_gazenet_best.pt",
            checkpoint_hash=None,
            feature_schema=std_gazenet_schema,
            input_normalization=std_gazenet_norm,
            output_conventions=std_gazenet_out,
            training_provenance=dict(COLAB_MPII_SPLIT_PROVENANCE),
            validation_metrics={"mean_angular_error_deg": 4.8989},
            independent_test_metrics={
                "mean_angular_error_deg": 6.652,
                "median_angular_error_deg": 6.4071,
                "p95_angular_error_deg": 12.0848,
                "yaw_mae_deg": 3.3584,
                "pitch_mae_deg": 5.0752,
                "generalization_gap_deg": 1.7531,
                "within_5_deg_pct": 32.154,
                "colab_cpu_inference_ms": 11.281,
                "checkpoint_size_mb": 4.139,
            },
            deployment_status="AWAITING_IMPORT",
            research_role="Original validation-selected research candidate (preserved alongside DS-CNN)",
        ),
        GazeModelEntry(
            model_id="gazenet_ds_cnn_onnx",
            backend_type="onnx",
            runtime_backend="gazenet_ds_cnn_onnx",
            architecture="ARGUSGazeNet (ds_cnn, ONNX FP32)",
            param_count=97146,
            checkpoint_path="models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx",
            checkpoint_hash=None,
            feature_schema=std_gazenet_schema,
            input_normalization=std_gazenet_norm,
            output_conventions=std_gazenet_out,
            training_provenance=dict(COLAB_MPII_SPLIT_PROVENANCE),
            validation_metrics={"note": "Parity against PyTorch DS-CNN checked on import"},
            independent_test_metrics={"note": "Pending ONNX export artifact in deployment ZIP"},
            deployment_status="AWAITING_IMPORT",
            research_role="Optional ONNX Runtime CPU deployment variant for Raspberry Pi 4B",
        ),
        GazeModelEntry(
            model_id="gazenet_mobilenetv3_onnx",
            backend_type="onnx",
            runtime_backend="gazenet_mobilenetv3_onnx",
            architecture="ARGUSGazeNet (mobilenet_v3_small, ONNX FP32)",
            param_count=1048162,
            checkpoint_path="models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx",
            checkpoint_hash=None,
            feature_schema=std_gazenet_schema,
            input_normalization=std_gazenet_norm,
            output_conventions=std_gazenet_out,
            training_provenance=dict(COLAB_MPII_SPLIT_PROVENANCE),
            validation_metrics={"note": "Parity against PyTorch MobileNetV3 checked on import"},
            independent_test_metrics={"note": "Pending ONNX export artifact in deployment ZIP"},
            deployment_status="AWAITING_IMPORT",
            research_role="Optional ONNX Runtime MobileNetV3 variant",
        ),
        GazeModelEntry(
            model_id="hybrid_gaze_v2",
            backend_type="hybrid",
            runtime_backend="hybrid_gaze_v2",
            architecture="ARGUSVisionV2Engine (DS-CNN + MobileNetV3 + Geometric Screen-Space Fusion)",
            param_count=0,
            checkpoint_path=None,
            checkpoint_hash=None,
            feature_schema={
                "requires_per_backend_screen_calibration": True,
                "canonical_angle_space": "yaw_pitch_rad",
            },
            input_normalization={"per_backend_isolated": True},
            output_conventions={"screen_space": "[0, 1]^2 normalized", "disagreement_metric": "degrees"},
            training_provenance={"note": "Experimental confidence-aware multi-backend research"},
            validation_metrics={"note": "Evaluated via deterministic/development probe; never auto-promoted"},
            independent_test_metrics={"note": "Pending live multi-user evaluation"},
            deployment_status="EXPERIMENTAL_NOT_PROMOTED",
            research_role="Experimental reliability & disagreement research backend",
        ),
    ]


class GazeModelRegistry:
    """Versioned gaze model registry supporting strict validation, explicit selection, and rollback."""

    def __init__(self, registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH) -> None:
        from src.runtime.paths import resolve_config_path

        self.registry_path = resolve_config_path(registry_path)
        self.schema_version: str = REGISTRY_SCHEMA_VERSION
        self.active_model_id: str = "geometric_canthal_v3"
        self.previous_model_id: Optional[str] = None
        self.entries: Dict[str, GazeModelEntry] = {}
        if self.registry_path.is_file():
            self.load()
        else:
            for item in build_default_registry_entries():
                self.entries[item.model_id] = item

    def load(self) -> None:
        payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
        self.schema_version = str(payload.get("schema_version", REGISTRY_SCHEMA_VERSION))
        self.active_model_id = str(payload.get("active_model_id", "geometric_canthal_v3"))
        prev = payload.get("previous_model_id")
        self.previous_model_id = str(prev) if prev else None
        self.entries = {
            item["model_id"]: GazeModelEntry.from_dict(item)
            for item in payload.get("models", [])
        }

    def save(self, path: Optional[Path] = None) -> Path:
        dest = Path(path) if path is not None else self.registry_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.schema_version,
            "active_model_id": self.active_model_id,
            "previous_model_id": self.previous_model_id,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "models": [self.entries[k].to_dict() for k in sorted(self.entries.keys())],
        }
        dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return dest

    def get(self, model_id: str) -> GazeModelEntry:
        if model_id not in self.entries:
            raise KeyError(f"Unknown gaze model_id: {model_id!r}")
        return self.entries[model_id]

    def register_entry(self, entry: GazeModelEntry, *, overwrite: bool = False) -> GazeModelEntry:
        if entry.model_id in self.entries and not overwrite:
            raise FileExistsError(
                f"Model {entry.model_id!r} already registered; pass overwrite=True explicitly."
            )
        self.entries[entry.model_id] = entry
        return entry

    def verify_entry(self, model_id: str) -> Dict[str, Any]:
        """Strictly verify architecture, tensor shapes, hash, and finite forward pass for an entry."""
        entry = self.get(model_id)
        if entry.backend_type == "geometric":
            return {
                "model_id": model_id,
                "valid": True,
                "status": entry.deployment_status,
                "checkpoint_hash": compute_file_sha256(Path(entry.checkpoint_path)) if entry.checkpoint_path else None,
            }
        if entry.backend_type == "hybrid":
            return {"model_id": model_id, "valid": True, "status": entry.deployment_status}

        if not entry.checkpoint_path:
            return {"model_id": model_id, "valid": False, "status": "AWAITING_IMPORT", "error": "checkpoint_path is None"}

        from src.runtime.paths import resolve_model_path

        ckpt = resolve_model_path(entry.checkpoint_path)
        if not ckpt.is_file():
            return {
                "model_id": model_id,
                "valid": False,
                "status": "AWAITING_IMPORT",
                "error": f"Checkpoint file not present yet: {ckpt}",
            }

        actual_hash = compute_file_sha256(ckpt)
        if entry.checkpoint_hash and actual_hash != entry.checkpoint_hash:
            return {
                "model_id": model_id,
                "valid": False,
                "status": "HASH_MISMATCH",
                "error": f"SHA-256 mismatch: expected {entry.checkpoint_hash}, got {actual_hash}",
            }

        from src.gaze.v4_release import V4_BACKENDS

        if entry.runtime_backend in V4_BACKENDS:
            from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine

            engine = GazeInferenceEngine(GazeInferenceConfig(
                backend=entry.runtime_backend, checkpoint_path=ckpt, allow_geometric_fallback=False,
            ))
            ready = engine.initialize()
            return {
                "model_id": model_id,
                "valid": ready,
                "status": entry.deployment_status if ready else "INVALID",
                "checkpoint_hash": engine.checkpoint_sha256 if ready else actual_hash,
                "error": engine.last_error,
            }

        if entry.backend_type == "pytorch":
            rep = validate_pytorch_gazenet_checkpoint(ckpt)
            if not rep.valid:
                return {"model_id": model_id, "valid": False, "status": "INVALID", "error": rep.error}
            expected_bb = "mobilenet_v3_small" if "mobilenet" in entry.architecture.lower() else "ds_cnn"
            if rep.backbone != expected_bb:
                return {
                    "model_id": model_id,
                    "valid": False,
                    "status": "ARCHITECTURE_MISMATCH",
                    "error": f"Expected backbone={expected_bb!r}, got {rep.backbone!r}",
                }
            if entry.param_count and rep.total_params != entry.param_count:
                return {
                    "model_id": model_id,
                    "valid": False,
                    "status": "PARAM_COUNT_MISMATCH",
                    "error": f"Expected {entry.param_count} params, got {rep.total_params}",
                }
            return {
                "model_id": model_id,
                "valid": True,
                "status": entry.deployment_status,
                "backbone": rep.backbone,
                "total_params": rep.total_params,
                "checkpoint_hash": actual_hash,
                "pytorch_latency_ms": rep.pytorch_latency_ms,
            }

        if entry.backend_type == "onnx":
            if entry.deployment_status == "ONNX_PARITY_FAILED":
                return {
                    "model_id": model_id,
                    "valid": False,
                    "status": "ONNX_PARITY_FAILED",
                    "error": "ONNX export failed PyTorch parity verification",
                }
            ref_pt = ckpt.with_suffix(".pt")
            rep_onnx = validate_onnx_gazenet_model(ckpt, reference_pt_path=ref_pt if ref_pt.is_file() else None)
            parity_ok = bool(rep_onnx.get("parity_passed", True)) if rep_onnx.get("parity_checked") else True
            ok_final = bool(rep_onnx.get("valid", False)) and parity_ok
            return {
                "model_id": model_id,
                "valid": ok_final,
                "status": entry.deployment_status if ok_final else "ONNX_PARITY_FAILED",
                "checkpoint_hash": actual_hash,
                **rep_onnx,
            }

        return {"model_id": model_id, "valid": False, "status": "UNSUPPORTED", "error": entry.backend_type}

    def select_backend(
        self,
        model_id: str,
        *,
        allow_explicit_fallback: bool = False,
        fallback_model_id: str = "geometric_canthal_v3",
    ) -> Dict[str, Any]:
        """Explicitly select a gaze backend without silent neural-to-geometric switching."""
        ver = self.verify_entry(model_id)
        if ver["valid"]:
            if model_id != self.active_model_id:
                self.previous_model_id = self.active_model_id
                self.active_model_id = model_id
            return {
                "selected_model_id": model_id,
                "active_model_id": self.active_model_id,
                "previous_model_id": self.previous_model_id,
                "fallback_used": False,
                "fallback_reason": None,
                "verification": ver,
            }

        if not allow_explicit_fallback:
            raise RuntimeError(
                f"Selected gaze model {model_id!r} failed compatibility/availability check "
                f"({ver.get('status')}: {ver.get('error')}). Refusing silent switch to geometric."
            )

        fb_ver = self.verify_entry(fallback_model_id)
        if not fb_ver["valid"]:
            raise RuntimeError(f"Both {model_id!r} and fallback {fallback_model_id!r} failed verification.")
        self.previous_model_id = self.active_model_id
        self.active_model_id = fallback_model_id
        return {
            "selected_model_id": fallback_model_id,
            "requested_model_id": model_id,
            "active_model_id": self.active_model_id,
            "previous_model_id": self.previous_model_id,
            "fallback_used": True,
            "fallback_reason": f"{ver.get('status')}: {ver.get('error')}",
            "verification": fb_ver,
        }

    def rollback(self) -> Dict[str, Any]:
        """Roll back to the previous verified model_id when available."""
        if not self.previous_model_id:
            raise RuntimeError("No previous_model_id recorded for rollback")
        target = self.previous_model_id
        ver = self.verify_entry(target)
        if not ver["valid"]:
            raise RuntimeError(f"Rollback target {target!r} failed verification: {ver.get('error')}")
        cur = self.active_model_id
        self.active_model_id = target
        self.previous_model_id = cur
        return {
            "rolled_back_to": target,
            "rolled_back_from": cur,
            "verification": ver,
        }

    def audit_all(self) -> Dict[str, Any]:
        results = {mid: self.verify_entry(mid) for mid in sorted(self.entries.keys())}
        return {
            "schema_version": self.schema_version,
            "active_model_id": self.active_model_id,
            "previous_model_id": self.previous_model_id,
            "total_models": len(self.entries),
            "ready_count": sum(1 for r in results.values() if r["valid"]),
            "models": results,
        }
