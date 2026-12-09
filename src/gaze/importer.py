"""Safe model import and validation utility for Colab-trained ARGUS-GazeNet artifacts."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, Optional, Tuple
import zipfile

import numpy as np
import torch

from src.gaze.gaze_net import (
    EYE_CROP_HEIGHT,
    EYE_CROP_WIDTH,
    FACE_GEOM_DIM,
    count_parameters,
    load_gazenet_checkpoint,
)

EXPECTED_CKPT_FORMAT = "nrl_argus_gazenet_ckpt_v1"
EXPECTED_IMAGENET_MEAN = (0.485, 0.456, 0.406)
EXPECTED_IMAGENET_STD = (0.229, 0.224, 0.225)
EXPECTED_GEOM_FEATURES = (
    "head_yaw_rad",
    "head_pitch_rad",
    "head_roll_rad",
    "face_cx_eye4",
    "face_cy_eye4",
    "inter_ocular_norm",
    "left_eye_width_norm",
    "right_eye_width_norm",
)


@dataclass(frozen=True)
class GazeNetImportValidationResult:
    """Structured compatibility & numerical parity verification report for GazeNet weights."""

    valid: bool
    checkpoint_path: str
    backbone: Optional[str] = None
    total_params: int = 0
    input_spec: Optional[Dict[str, Any]] = None
    normalization_spec: Optional[Dict[str, Any]] = None
    pytorch_latency_ms: float = 0.0
    onnx_checked: bool = False
    onnx_parity_passed: Optional[bool] = None
    onnx_max_abs_diff: Optional[float] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_pytorch_gazenet_checkpoint(checkpoint_path: Path) -> GazeNetImportValidationResult:
    """Validate weights_only PyTorch checkpoint metadata, tensor contracts, and finite forward pass."""
    ckpt = Path(checkpoint_path)
    try:
        model, payload = load_gazenet_checkpoint(ckpt)
        fmt = payload.get("format_version")
        if fmt != EXPECTED_CKPT_FORMAT:
            raise ValueError(f"Unsupported format_version={fmt!r}, expected {EXPECTED_CKPT_FORMAT!r}")

        cfg = payload.get("config", {})
        if (
            int(cfg.get("eye_height", 0)) != EYE_CROP_HEIGHT
            or int(cfg.get("eye_width", 0)) != EYE_CROP_WIDTH
            or int(cfg.get("geom_dim", 0)) != FACE_GEOM_DIM
        ):
            raise ValueError(
                f"Incompatible tensor dims: expected ({EYE_CROP_HEIGHT}, {EYE_CROP_WIDTH}, {FACE_GEOM_DIM}), got {cfg}"
            )

        rng = np.random.default_rng(7)
        le = torch.from_numpy(rng.normal(0.0, 1.0, size=(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)).astype(np.float32))
        re = torch.from_numpy(rng.normal(0.0, 1.0, size=(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)).astype(np.float32))
        fg = torch.from_numpy(rng.normal(0.0, 0.2, size=(1, FACE_GEOM_DIM)).astype(np.float32))

        with torch.no_grad():
            t0 = time.perf_counter()
            out = model(le, re, fg)
            lat_ms = (time.perf_counter() - t0) * 1000.0
        if tuple(out.shape) != (1, 2) or not torch.isfinite(out).all():
            raise ValueError(f"Invalid forward output shape={tuple(out.shape)} or non-finite values")

        params = count_parameters(model)
        return GazeNetImportValidationResult(
            valid=True,
            checkpoint_path=str(ckpt),
            backbone=str(cfg.get("backbone", "unknown")),
            total_params=int(params["total_params"]),
            input_spec={
                "left_eye": [1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH],
                "right_eye": [1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH],
                "face_geom": [1, FACE_GEOM_DIM],
                "output_yaw_pitch_rad": [1, 2],
                "eye_ordering": "unmirrored camera: smaller X = right_eye, larger X = left_eye",
                "geometry_order": list(EXPECTED_GEOM_FEATURES),
                "yaw_pitch_convention": "+yaw=right_cam_neg, +pitch=up (+Y up cam -Z)",
            },
            normalization_spec={
                "rgb_scale": "1/255.0",
                "imagenet_mean": list(EXPECTED_IMAGENET_MEAN),
                "imagenet_std": list(EXPECTED_IMAGENET_STD),
            },
            pytorch_latency_ms=round(lat_ms, 3),
        )
    except Exception as exc:
        return GazeNetImportValidationResult(
            valid=False,
            checkpoint_path=str(ckpt),
            error=str(exc),
        )


def resolve_onnx_gazenet_io_names(sess: Any) -> Tuple[str, str, int]:
    """Resolve supported GazeNet ONNX input/output tensor names and preferred batch size."""
    inputs = {i.name: i for i in sess.get_inputs()}
    outputs = {o.name: o for o in sess.get_outputs()}
    if "left_eye" not in inputs or "right_eye" not in inputs:
        raise ValueError(f"Missing required eye ONNX inputs: got {sorted(inputs)}")
    if "face_geom" in inputs:
        geom_name = "face_geom"
    elif "geometry" in inputs:
        geom_name = "geometry"
    else:
        raise ValueError(f"Missing required ONNX geometry input ('face_geom' or 'geometry'): got {sorted(inputs)}")
    if "yaw_pitch_rad" in outputs:
        out_name = "yaw_pitch_rad"
    elif "gaze" in outputs:
        out_name = "gaze"
    else:
        raise ValueError(f"Missing required ONNX gaze output ('yaw_pitch_rad' or 'gaze'): got {sorted(outputs)}")
    b0 = inputs["left_eye"].shape[0] if getattr(inputs["left_eye"], "shape", None) else 1
    batch = 1 if (isinstance(b0, int) and b0 == 1) else 2
    return geom_name, out_name, batch


def validate_onnx_gazenet_model(
    onnx_path: Path,
    *,
    reference_pt_path: Optional[Path] = None,
    atol: float = 1e-4,
) -> Dict[str, Any]:
    """Validate ONNX GazeNet inputs/outputs and optional PyTorch numerical parity."""
    onnx_file = Path(onnx_path)
    if not onnx_file.is_file():
        return {"valid": False, "onnx_path": str(onnx_file), "error": f"ONNX file not found: {onnx_file}"}

    try:
        import onnxruntime as ort
    except ImportError:
        return {
            "valid": False,
            "onnxruntime_installed": False,
            "onnx_path": str(onnx_file),
            "error": "onnxruntime package not installed in current environment",
        }

    try:
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        geom_name, out_name, batch = resolve_onnx_gazenet_io_names(sess)

        rng = np.random.default_rng(11)
        le = rng.normal(0.0, 1.0, size=(batch, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)).astype(np.float32)
        re = rng.normal(0.0, 1.0, size=(batch, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)).astype(np.float32)
        fg = rng.normal(0.0, 0.2, size=(batch, FACE_GEOM_DIM)).astype(np.float32)

        ort_out = sess.run([out_name], {"left_eye": le, "right_eye": re, geom_name: fg})[0]
        if ort_out.shape != (batch, 2) or not np.all(np.isfinite(ort_out)):
            raise ValueError(f"Invalid ONNX output shape={ort_out.shape}")

        parity: Dict[str, Any] = {
            "onnx_checked": True,
            "parity_checked": False,
            "geom_input_name": geom_name,
            "output_name": out_name,
        }
        if reference_pt_path is not None and Path(reference_pt_path).is_file():
            model, _ = load_gazenet_checkpoint(Path(reference_pt_path))
            with torch.no_grad():
                pt_out = model(torch.from_numpy(le), torch.from_numpy(re), torch.from_numpy(fg)).numpy()
            max_diff = float(np.max(np.abs(pt_out - ort_out)))
            parity = {
                "onnx_checked": True,
                "parity_checked": True,
                "max_abs_diff": round(max_diff, 7),
                "parity_passed": bool(max_diff < atol),
            }
        return {"valid": True, "onnx_path": str(onnx_file), "onnxruntime_installed": True, **parity}
    except Exception as exc:
        return {"valid": False, "onnx_path": str(onnx_file), "onnxruntime_installed": True, "error": str(exc)}


def import_colab_gazenet_bundle(
    source_zip_or_dir: Path,
    dest_dir: Path = Path("models/gaze_net"),
    *,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Safely validate & import ARGUS_GazeNet_Trained_Export.zip without touching existing models by default."""
    src = Path(source_zip_or_dir)
    dst = Path(dest_dir)
    if not src.exists():
        raise FileNotFoundError(f"Trained GazeNet export not found: {src}")

    dst.mkdir(parents=True, exist_ok=True)
    pt_target = dst / "argus_gazenet_best.pt"
    onnx_target = dst / "argus_gazenet_best.onnx"
    if not overwrite and (pt_target.exists() or onnx_target.exists()):
        raise FileExistsError(
            f"Destination already contains GazeNet weights in {dst}; pass overwrite=True explicitly to replace."
        )

    staged_files = []
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                name = member.filename
                if name.startswith("/") or ".." in Path(name).parts:
                    raise ValueError(f"Rejected unsafe archive member path: {name!r}")
                if Path(name).suffix.lower() in (".pkl", ".pickle"):
                    raise ValueError(f"Rejected arbitrary pickle artifact in archive: {name!r}")
                out_file = dst / name
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(zf.read(member))
                staged_files.append(name)
    elif src.is_dir():
        for item in src.rglob("*"):
            if item.is_file():
                rel = item.relative_to(src)
                if item.suffix.lower() in (".pkl", ".pickle"):
                    raise ValueError(f"Rejected arbitrary pickle artifact: {rel}")
                out_file = dst / rel
                out_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, out_file)
                staged_files.append(str(rel))
    else:
        raise ValueError(f"Expected .zip export or directory, got {src}")

    pt_report = validate_pytorch_gazenet_checkpoint(pt_target)
    if not pt_report.valid:
        raise ValueError(f"Imported PyTorch checkpoint failed validation: {pt_report.error}")

    onnx_report = validate_onnx_gazenet_model(onnx_target, reference_pt_path=pt_target) if onnx_target.is_file() else None
    manifest = {
        "import_source": str(src),
        "destination": str(dst),
        "staged_files": sorted(staged_files),
        "pytorch_validation": pt_report.to_dict(),
        "onnx_validation": onnx_report,
    }
    (dst / "import_validation_report.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def import_deployment_zip_to_registry(
    source_zip_or_dir: Path,
    *,
    models_root: Path = Path("models/gaze_net"),
    registry_path: Optional[Path] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Safely validate a multi-model Colab deployment ZIP (manifest_sha256 + PT/ONNX parity) and register."""
    import hashlib
    import tempfile
    from src.gaze.model_registry import (
        DEFAULT_MODEL_REGISTRY_PATH,
        GazeModelEntry,
        GazeModelRegistry,
        compute_file_sha256,
    )

    src = Path(source_zip_or_dir)
    if not src.exists():
        raise FileNotFoundError(f"Deployment ZIP/directory not found: {src}")

    reg_path = Path(registry_path) if registry_path is not None else DEFAULT_MODEL_REGISTRY_PATH
    reg = GazeModelRegistry(reg_path)
    stage_root = Path(models_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    forbidden_exts = {".pkl", ".pickle", ".so", ".dll", ".exe", ".sh"}
    imported_models: Dict[str, Any] = {}
    manifest_verified: Optional[Dict[str, Any]] = None
    metadata_payload: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp) / "staged"
        stage_dir.mkdir(parents=True, exist_ok=True)
        if src.is_file() and src.suffix.lower() == ".zip":
            with zipfile.ZipFile(src, "r") as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    name = member.filename
                    if name.startswith("/") or "\\" in name or ".." in Path(name).parts:
                        raise ValueError(f"Rejected unsafe archive path: {name!r}")
                    if Path(name).suffix.lower() in forbidden_exts:
                        raise ValueError(f"Rejected unsafe archive artifact: {name!r}")
                    out_p = stage_dir / name
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_bytes(zf.read(member))
        elif src.is_dir():
            for item in src.rglob("*"):
                if item.is_file():
                    rel = item.relative_to(src)
                    if item.suffix.lower() in forbidden_exts:
                        raise ValueError(f"Rejected unsafe artifact: {rel}")
                    out_p = stage_dir / rel
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, out_p)
        else:
            raise ValueError(f"Expected .zip or directory, got {src}")

        # Verify manifest_sha256.json when included in bundle
        manifest_file = stage_dir / "manifest_sha256.json"
        if manifest_file.is_file():
            manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
            verified_files = 0
            for rel_key, spec in manifest_data.items():
                if rel_key.startswith("/") or ".." in Path(rel_key).parts:
                    raise ValueError(f"Unsafe path inside manifest_sha256.json: {rel_key!r}")
                target_f = stage_dir / rel_key
                if not target_f.is_file():
                    raise FileNotFoundError(f"Manifest entry missing from bundle: {rel_key}")
                raw_bytes = target_f.read_bytes()
                actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                if len(raw_bytes) != int(spec["bytes"]) or actual_sha != str(spec["sha256"]):
                    raise ValueError(
                        f"Manifest SHA-256 mismatch for {rel_key}: "
                        f"expected ({spec['bytes']}B, {spec['sha256']}), got ({len(raw_bytes)}B, {actual_sha})"
                    )
                verified_files += 1
            manifest_verified = {"verified": True, "file_count": verified_files}

        meta_file = stage_dir / "deployment_metadata.json"
        if meta_file.is_file():
            metadata_payload = json.loads(meta_file.read_text(encoding="utf-8"))

        # Archive bundle reports/metadata into a separate non-destructive directory under models_root
        bundle_meta_dir = stage_root / "v1_deployment_reports"
        for extra_name in ("deployment_metadata.json", "manifest_sha256.json"):
            ep = stage_dir / extra_name
            if ep.is_file():
                bundle_meta_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ep, bundle_meta_dir / extra_name)
        if (stage_dir / "reports").is_dir():
            for rep_f in (stage_dir / "reports").iterdir():
                if rep_f.is_file():
                    (bundle_meta_dir / "reports").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(rep_f, bundle_meta_dir / "reports" / rep_f.name)

        pt_files = sorted(stage_dir.rglob("*.pt"))
        if not pt_files:
            raise ValueError("Deployment bundle contains zero PyTorch .pt checkpoints")

        meta_models = metadata_payload.get("models", {}) if isinstance(metadata_payload, dict) else {}

        for pt_file in pt_files:
            rep = validate_pytorch_gazenet_checkpoint(pt_file)
            if not rep.valid:
                raise ValueError(f"Checkpoint failed strict compatibility check ({pt_file.name}): {rep.error}")
            bb = str(rep.backbone or "unknown")
            if bb == "ds_cnn":
                model_id, sub_name, rt_be, meta_key = "gazenet_ds_cnn_full", "ds_cnn_full", "gazenet_ds_cnn_full", "ds_cnn_97k"
            elif bb == "mobilenet_v3_small":
                model_id, sub_name, rt_be, meta_key = (
                    "gazenet_mobilenetv3_full",
                    "mobilenetv3_full",
                    "gazenet_mobilenetv3_full",
                    "mobilenet_v3_small_imagenet_tl",
                )
            else:
                safe_bb = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in bb)
                model_id, sub_name, rt_be, meta_key = f"gazenet_{safe_bb}", safe_bb, "pytorch", safe_bb

            dest_dir = stage_root / sub_name
            dest_pt = dest_dir / "argus_gazenet_best.pt"
            if dest_pt.exists() and not overwrite:
                raise FileExistsError(f"Refusing to overwrite existing checkpoint at {dest_pt}")
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pt_file, dest_pt)
            sha = compute_file_sha256(dest_pt)

            # Check matching .onnx in the same directory
            onnx_candidates = [pt_file.with_suffix(".onnx")] + sorted(pt_file.parent.glob("*.onnx"))
            onnx_candidate = next((c for c in onnx_candidates if c.is_file()), None)
            onnx_rep = None
            dest_onnx = None
            if onnx_candidate is not None:
                cand_dest = dest_dir / "argus_gazenet_best.onnx"
                if cand_dest.exists() and not overwrite:
                    raise FileExistsError(f"Refusing to overwrite existing ONNX model at {cand_dest}")
                shutil.copy2(onnx_candidate, cand_dest)
                onnx_rep = validate_onnx_gazenet_model(cand_dest, reference_pt_path=dest_pt)
                dest_onnx = str(cand_dest)

            m_meta = meta_models.get(meta_key, {}) if isinstance(meta_models, dict) else {}
            if model_id in reg.entries:
                ent = reg.entries[model_id]
                ent.checkpoint_path = str(dest_pt)
                ent.checkpoint_hash = sha
                ent.param_count = rep.total_params
                if m_meta.get("validation_metrics"):
                    ent.validation_metrics = m_meta["validation_metrics"]
                if m_meta.get("test_metrics"):
                    ent.independent_test_metrics = m_meta["test_metrics"]
                ent.deployment_status = "READY_IMPORTED"
                ent.updated_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            else:
                reg.register_entry(
                    GazeModelEntry(
                        model_id=model_id,
                        backend_type="pytorch",
                        runtime_backend=rt_be,
                        architecture=f"ARGUSGazeNet ({bb})",
                        param_count=rep.total_params,
                        checkpoint_path=str(dest_pt),
                        checkpoint_hash=sha,
                        feature_schema=rep.input_spec or {},
                        input_normalization=rep.normalization_spec or {},
                        output_conventions={"output_shape": [1, 2], "units": "radians"},
                        training_provenance={"import_source": str(src)},
                        validation_metrics=m_meta.get("validation_metrics", {}),
                        independent_test_metrics=m_meta.get("test_metrics", {}),
                        deployment_status="READY_IMPORTED",
                    ),
                    overwrite=overwrite,
                )

            if dest_onnx is not None:
                onnx_id = f"{model_id.replace('_full', '')}_onnx"
                onnx_ok = bool(onnx_rep and onnx_rep.get("valid") and onnx_rep.get("parity_passed", False))
                if onnx_id in reg.entries:
                    o_ent = reg.entries[onnx_id]
                    o_ent.checkpoint_path = dest_onnx
                    o_ent.checkpoint_hash = compute_file_sha256(Path(dest_onnx))
                    o_ent.validation_metrics = {
                        **(o_ent.validation_metrics if isinstance(o_ent.validation_metrics, dict) else {}),
                        "onnx_parity": onnx_rep,
                    }
                    o_ent.deployment_status = "READY_IMPORTED" if onnx_ok else "ONNX_PARITY_FAILED"
                    o_ent.updated_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

            imported_models[model_id] = {
                "checkpoint_path": str(dest_pt),
                "checkpoint_hash": sha,
                "pytorch_validation": rep.to_dict(),
                "onnx_validation": onnx_rep,
            }

    reg.save()
    return {
        "import_source": str(src),
        "registry_path": str(reg_path),
        "manifest_sha256": manifest_verified,
        "release": metadata_payload.get("release"),
        "imported_models": imported_models,
    }
