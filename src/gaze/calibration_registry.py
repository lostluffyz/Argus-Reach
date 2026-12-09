"""Per-user/per-camera/per-backend calibration registry, drift monitoring & explicit refinement."""

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Deque, Dict, Optional, Sequence, Tuple

import numpy as np

from src.gaze.calibration import CURRENT_GAZE_CALIBRATION_SCHEMA, backup_calibration_file
from src.gaze.screen_calibration import (
    ResidualPersonalizedCalibrator,
    RidgeScreenCalibrator,
    load_screen_calibration,
    save_screen_calibration,
)


def make_camera_signature(width: int = 640, height: int = 480, fourcc: str = "MJPG", *, identity: Optional[str] = None) -> str:
    """Build a resolution/format signature with a stable camera identity when available."""
    fc = "".join(ch for ch in str(fourcc).upper() if ch.isalnum()) or "ANY"
    prefix = f"{int(width)}x{int(height)}_{fc}"
    if identity:
        return f"{prefix}_device_{hashlib.sha256(identity.encode()).hexdigest()[:24]}"
    return prefix


def capture_signature(camera: Any, width: int, height: int, fourcc: str = "MJPG") -> str:
    """Use negotiated properties for real hardware and preserve injected-source compatibility."""
    device = getattr(camera, "device", None)
    if device is None:
        return make_camera_signature(width, height, fourcc)
    return make_camera_signature(
        camera.actual_width or width, camera.actual_height or height,
        camera.reported_fourcc if camera.reported_fourcc != "UNKNOWN" else fourcc,
        identity=device.identity,
    )


class CalibrationRegistry:
    """Persistent calibration lookup isolated per `(user_id, gaze_backend, camera_signature)`."""

    def __init__(self, root_dir: Path = Path("models/gaze/registry")) -> None:
        self.root_dir = Path(root_dir)

    def list_profiles(self) -> Tuple[Path, ...]:
        """List saved calibration profile files inside this registry root."""
        if not self.root_dir.is_dir():
            return ()
        return tuple(sorted(self.root_dir.rglob("*.json")))

    def profile_path(
        self,
        *,
        user_id: str = "p001",
        gaze_backend: str = "geometric",
        camera_signature: str = "640x480_MJPG",
        checkpoint_sha256: Optional[str] = None,
        screen_geometry: Optional[str] = None,
    ) -> Path:
        uid = "".join(ch for ch in user_id if ch.isalnum() or ch in ("_", "-")) or "default"
        be = "".join(ch for ch in gaze_backend.lower() if ch.isalnum() or ch in ("_", "-")) or "geometric"
        cam = "".join(ch for ch in camera_signature if ch.isalnum() or ch in ("_", "-")) or "default"
        parts = [be, cam]
        if checkpoint_sha256:
            ck = "".join(ch for ch in str(checkpoint_sha256).lower() if ch.isalnum())[:12]
            if ck:
                parts.append(f"ckpt_{ck}")
        if screen_geometry:
            sg = "".join(ch for ch in str(screen_geometry).lower() if ch.isalnum() or ch in ("x", "_"))
            if sg:
                parts.append(sg)
        return self.root_dir / uid / f"{'_'.join(parts)}.json"

    def save_profile(
        self,
        calibrator: Any,
        *,
        user_id: str = "p001",
        gaze_backend: str = "geometric",
        camera_signature: str = "640x480_MJPG",
        recommended_mode: str,
        validation_rmse_norm: float,
        validation_ang_deg: float,
        discrete_fallback_enabled: bool = False,
        quadrant_accuracy: Optional[float] = None,
        horizontal_only_approved: bool = False,
        horizontal_accuracy: Optional[float] = None,
        checkpoint_sha256: Optional[str] = None,
        screen_geometry: Optional[str] = None,
        preprocessing_version: str = "argus_eye_64x96_canthal_v3",
        calibration_v4_metrics: Optional[Dict[str, Any]] = None,
        layout_approvals: Optional[Dict[str, Any]] = None,
        discrete_four_target: Optional[Dict[str, Any]] = None,
    ) -> Path:
        dest = self.profile_path(
            user_id=user_id,
            gaze_backend=gaze_backend,
            camera_signature=camera_signature,
            checkpoint_sha256=checkpoint_sha256,
            screen_geometry=screen_geometry,
        )
        disp_sz = (1200, 900)
        if screen_geometry and "x" in screen_geometry:
            try:
                sw, sh = screen_geometry.lower().split("x", 1)
                disp_sz = (int(sw), int(sh))
            except Exception:
                pass
        save_screen_calibration(
            dest,
            calibrator,
            recommended_mode=recommended_mode,
            validation_rmse_norm=validation_rmse_norm,
            validation_ang_deg=validation_ang_deg,
            discrete_fallback_enabled=discrete_fallback_enabled,
            gaze_backend=gaze_backend,
            quadrant_accuracy=quadrant_accuracy,
            horizontal_only_approved=horizontal_only_approved,
            horizontal_accuracy=horizontal_accuracy,
            display_size=disp_sz,
            checkpoint_sha256=checkpoint_sha256,
            preprocessing_version=preprocessing_version,
            calibration_v4_metrics=calibration_v4_metrics,
            layout_approvals=layout_approvals,
            discrete_four_target=discrete_four_target,
        )
        # Attach user, camera & checkpoint identity metadata without mutating schema
        payload = json.loads(dest.read_text(encoding="utf-8"))
        payload["user_id"] = user_id
        payload["camera_signature"] = camera_signature
        if checkpoint_sha256 is not None:
            payload["checkpoint_sha256"] = str(checkpoint_sha256)
        if screen_geometry is not None:
            payload["screen_geometry"] = str(screen_geometry)
        payload["preprocessing_version"] = str(preprocessing_version)
        payload["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return dest

    def load_profile(
        self,
        *,
        user_id: str = "p001",
        gaze_backend: str = "geometric",
        camera_signature: str = "640x480_MJPG",
        checkpoint_sha256: Optional[str] = None,
        screen_geometry: Optional[str] = None,
        preprocessing_version: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        path = self.profile_path(
            user_id=user_id,
            gaze_backend=gaze_backend,
            camera_signature=camera_signature,
            checkpoint_sha256=checkpoint_sha256,
            screen_geometry=screen_geometry,
        )
        loaded = load_screen_calibration(
            path,
            require_current_schema=True,
            expected_backend=gaze_backend,
            expected_checkpoint_sha256=checkpoint_sha256,
        )
        if loaded is None:
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        if str(raw.get("camera_signature", camera_signature)) != camera_signature:
            return None
        if "_device_" in camera_signature and raw.get("screen_geometry") != screen_geometry:
            return None
        if preprocessing_version and str(raw.get("preprocessing_version", preprocessing_version)) != preprocessing_version:
            return None
        loaded["user_id"] = str(raw.get("user_id", user_id))
        loaded["camera_signature"] = camera_signature
        loaded["checkpoint_sha256"] = raw.get("checkpoint_sha256")
        loaded["screen_geometry"] = raw.get("screen_geometry")
        return loaded


@dataclass(frozen=True)
class DriftReport:
    """Explicit drift summary recommending recalibration when error grows."""

    sample_count: int
    rolling_rmse_norm: float
    drift_detected: bool
    status_label: str


class CalibrationDriftMonitor:
    """Monitors residual error against explicitly validated targets; never silently updates weights."""

    def __init__(self, *, window_size: int = 24, drift_threshold_norm: float = 0.085) -> None:
        self.drift_threshold_norm = float(drift_threshold_norm)
        self._errors: Deque[float] = deque(maxlen=max(4, int(window_size)))

    def reset(self) -> None:
        self._errors.clear()

    def record_anchor_observation(
        self, predicted_xy: Tuple[float, float], known_anchor_xy: Tuple[float, float]
    ) -> DriftReport:
        err = math.hypot(predicted_xy[0] - known_anchor_xy[0], predicted_xy[1] - known_anchor_xy[1])
        self._errors.append(err)
        return self.status()

    def status(self) -> DriftReport:
        if len(self._errors) < 4:
            rmse = float(math.sqrt(sum(e * e for e in self._errors) / len(self._errors))) if self._errors else 0.0
            return DriftReport(len(self._errors), round(rmse, 4), False, "INSUFFICIENT_ANCHORS")
        rmse = float(math.sqrt(sum(e * e for e in self._errors) / len(self._errors)))
        drifted = rmse > self.drift_threshold_norm
        return DriftReport(
            sample_count=len(self._errors),
            rolling_rmse_norm=round(rmse, 4),
            drift_detected=drifted,
            status_label="DRIFT_DETECTED_RECALIBRATE" if drifted else "CALIBRATION_STABLE",
        )


def apply_user_confirmed_refinement(
    base_calibrator: Any,
    confirmed_features: np.ndarray,
    confirmed_targets_xy: np.ndarray,
    *,
    user_confirmed: bool,
    save_path: Optional[Path] = None,
    blend_alpha: float = 0.5,
) -> Optional[ResidualPersonalizedCalibrator]:
    """Refine a base calibrator ONLY when `user_confirmed=True` (never silent retraining)."""
    if not user_confirmed:
        return None
    feats = np.asarray(confirmed_features, dtype=np.float64)
    targets = np.asarray(confirmed_targets_xy, dtype=np.float64)
    if len(feats) < 4 or len(feats) != len(targets):
        raise ValueError("Need >= 4 confirmed anchor samples for explicit refinement")

    refined = ResidualPersonalizedCalibrator()
    # Preserve base calibration behavior while nudging toward user-confirmed anchors
    refined.input_dim = int(feats.shape[1])
    refined.gaze_backend = getattr(base_calibrator, "gaze_backend", "geometric")
    refined.schema_version = CURRENT_GAZE_CALIBRATION_SCHEMA
    base_preds = base_calibrator.predict(feats).astype(np.float64)
    blended_targets = (1.0 - float(blend_alpha)) * base_preds + float(blend_alpha) * targets
    refined.fit(feats, blended_targets)

    if save_path is not None:
        backup_calibration_file(save_path)
        save_screen_calibration(
            save_path,
            refined,
            recommended_mode="CONTINUOUS_CURSOR",
            validation_rmse_norm=float(
                math.sqrt(np.mean(np.sum((refined.predict(feats) - targets) ** 2, axis=1)))
            ),
            validation_ang_deg=0.0,
            gaze_backend=refined.gaze_backend,
        )
    return refined
