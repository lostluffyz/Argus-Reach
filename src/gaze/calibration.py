"""5-point / 9-point gaze calibration, validation, persistence, and optional PyTorch regressor."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_GAZE_CALIBRATION_PATH = Path("models/gaze/gaze_calibration.json")

# Screen-normalized target coordinates (x=0.10 is left side of display = USER_LEFT).
FIVE_POINT_TARGETS: Tuple[Tuple[str, float, float], ...] = (
    ("CENTER", 0.50, 0.50),
    ("USER_LEFT", 0.10, 0.50),
    ("USER_RIGHT", 0.90, 0.50),
    ("UP", 0.50, 0.18),
    ("DOWN", 0.50, 0.82),
)

NINE_POINT_TARGETS: Tuple[Tuple[str, float, float], ...] = (
    ("CENTER", 0.50, 0.50),
    ("USER_LEFT", 0.10, 0.50),
    ("USER_RIGHT", 0.90, 0.50),
    ("UP", 0.50, 0.18),
    ("DOWN", 0.50, 0.82),
    ("TOP_LEFT", 0.10, 0.18),
    ("TOP_RIGHT", 0.90, 0.18),
    ("BOTTOM_LEFT", 0.10, 0.82),
    ("BOTTOM_RIGHT", 0.90, 0.82),
)


CURRENT_GAZE_CALIBRATION_SCHEMA = "v3_canthal_corner_head_compensated"


@dataclass(frozen=True)
class GazeCalibrationProfile:
    """Personalized gaze decision thresholds (unmirrored user-relative camera)."""

    mode: str = "uncalibrated"
    is_calibrated: bool = False
    center_x: float = 0.50
    center_y: float = 0.50
    # In unmirrored raw image coordinates: user looking RIGHT shifts iris toward x=0;
    # user looking LEFT shifts iris toward x=1.
    img_left_threshold_x: float = 0.42
    img_right_threshold_x: float = 0.58
    up_threshold_y: float = 0.36
    down_threshold_y: float = 0.64
    head_yaw_gain: float = 0.15
    head_pitch_gain: float = 0.15
    calibrated_ear_threshold: float = 0.21
    calibration_schema_version: str = "v1_raw"

    def to_json(self, path: Path) -> None:
        validate_calibration_profile(self)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "GazeCalibrationProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        profile = cls(**data)
        validate_calibration_profile(profile)
        return profile


def validate_calibration_profile(profile: GazeCalibrationProfile) -> None:
    """Reject incomplete or geometrically invalid calibration profiles."""
    if not profile.is_calibrated:
        raise ValueError("Calibration profile is not marked as calibrated")
    numeric_vals = (
        profile.center_x,
        profile.center_y,
        profile.img_left_threshold_x,
        profile.img_right_threshold_x,
        profile.up_threshold_y,
        profile.down_threshold_y,
        profile.head_yaw_gain,
        profile.head_pitch_gain,
        profile.calibrated_ear_threshold,
    )
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in numeric_vals):
        raise ValueError("Calibration profile contains non-finite numeric fields")
    if not (profile.img_left_threshold_x < profile.center_x < profile.img_right_threshold_x):
        raise ValueError(
            "Invalid horizontal calibration bounds: expected "
            "img_left_threshold_x < center_x < img_right_threshold_x"
        )
    if not (profile.up_threshold_y < profile.center_y < profile.down_threshold_y):
        raise ValueError(
            "Invalid vertical calibration bounds: expected "
            "up_threshold_y < center_y < down_threshold_y"
        )
    if not (0.10 <= profile.calibrated_ear_threshold <= 0.45):
        raise ValueError(
            f"Calibrated EAR threshold out of range [0.10, 0.45]: "
            f"{profile.calibrated_ear_threshold}"
        )


CURRENT_GAZE_CALIBRATION_SCHEMA = "v3_canthal_corner_head_compensated"


@dataclass(frozen=True)
class GazeCalibrationSample:
    """Genuine gaze calibration dataset sample (stored only if explicitly requested)."""

    target_name: str
    target_norm_x: float
    target_norm_y: float
    iris_rel_x: float
    iris_rel_y: float
    head_yaw_rad: float
    head_pitch_rad: float
    ear: float
    timestamp_s: float


class GazeCalibrator:
    """Collects 5-point or 9-point gaze calibration targets and builds thresholds."""

    def __init__(self, mode: str = "5_point") -> None:
        if mode not in ("5_point", "9_point"):
            raise ValueError(f"Unsupported calibration mode: {mode!r}")
        self.mode = mode
        self.targets = FIVE_POINT_TARGETS if mode == "5_point" else NINE_POINT_TARGETS
        self._samples_by_target: Dict[str, List[GazeCalibrationSample]] = {
            name: [] for name, _, _ in self.targets
        }
        self._current_idx = 0

    @property
    def current_target(self) -> Optional[Tuple[str, float, float]]:
        if self._current_idx >= len(self.targets):
            return None
        return self.targets[self._current_idx]

    @property
    def is_complete(self) -> bool:
        return self._current_idx >= len(self.targets)

    def add_sample(
        self,
        target_name: str,
        *,
        iris_rel_x: float,
        iris_rel_y: float,
        head_yaw_rad: float = 0.0,
        head_pitch_rad: float = 0.0,
        ear: float = 0.30,
        timestamp_s: float = 0.0,
    ) -> None:
        if target_name not in self._samples_by_target:
            raise ValueError(f"Unknown calibration target: {target_name!r}")
        if not all(
            math.isfinite(v)
            for v in (iris_rel_x, iris_rel_y, head_yaw_rad, head_pitch_rad, ear)
        ):
            raise ValueError("Calibration sample contains non-finite values")

        target_map = {n: (tx, ty) for n, tx, ty in self.targets}
        tx, ty = target_map[target_name]
        self._samples_by_target[target_name].append(
            GazeCalibrationSample(
                target_name=target_name,
                target_norm_x=tx,
                target_norm_y=ty,
                iris_rel_x=float(iris_rel_x),
                iris_rel_y=float(iris_rel_y),
                head_yaw_rad=float(head_yaw_rad),
                head_pitch_rad=float(head_pitch_rad),
                ear=float(ear),
                timestamp_s=float(timestamp_s),
            )
        )

    def advance_target(self) -> Optional[Tuple[str, float, float]]:
        self._current_idx += 1
        return self.current_target

    def finalize(self) -> GazeCalibrationProfile:
        """Compute and validate personalized thresholds from collected targets."""
        if not self.is_complete:
            raise ValueError("Calibration sequence is incomplete; finish all targets before finalizing")

        center_samples = self._samples_by_target.get("CENTER", [])
        left_samples = self._samples_by_target.get("USER_LEFT", [])
        right_samples = self._samples_by_target.get("USER_RIGHT", [])
        up_samples = self._samples_by_target.get("UP", [])
        down_samples = self._samples_by_target.get("DOWN", [])

        if not (center_samples and left_samples and right_samples):
            raise ValueError("Calibration requires CENTER, USER_LEFT, and USER_RIGHT samples")

        default_profile = GazeCalibrationProfile()
        yaw_gain = default_profile.head_yaw_gain
        pitch_gain = default_profile.head_pitch_gain

        def comp_x(s: GazeCalibrationSample) -> float:
            # Right-handed MediaPipe yaw > 0 = head turned toward user's left (+x);
            # eyes counter-rotate right (-x) to hold target, so add +gain*sin(yaw).
            return float(s.iris_rel_x) + yaw_gain * math.sin(s.head_yaw_rad)

        def comp_y(s: GazeCalibrationSample) -> float:
            # Right-handed MediaPipe pitch > 0 = head pitched down;
            # eyes counter-rotate up (-y) to hold target, so add +gain*sin(pitch).
            return float(s.iris_rel_y) + pitch_gain * math.sin(s.head_pitch_rad)

        cx = float(np.median([comp_x(s) for s in center_samples]))
        cy = float(np.median([comp_y(s) for s in center_samples]))
        # User left -> larger image x; User right -> smaller image x
        user_left_x = float(np.median([comp_x(s) for s in left_samples]))
        user_right_x = float(np.median([comp_x(s) for s in right_samples]))
        if user_left_x <= user_right_x + 0.03:
            raw_left = float(np.median([s.iris_rel_x for s in left_samples]))
            raw_right = float(np.median([s.iris_rel_x for s in right_samples]))
            raise ValueError(
                f"Insufficient horizontal gaze separation during calibration: "
                f"comp_left_x={user_left_x:.3f}, comp_right_x={user_right_x:.3f} "
                f"(raw_left={raw_left:.3f}, raw_right={raw_right:.3f}). "
                "Keep your head still facing the center and move ONLY your eyes to the left/right dots."
            )

        img_left_thresh = 0.5 * (cx + user_right_x)
        img_right_thresh = 0.5 * (cx + user_left_x)

        if up_samples and down_samples:
            up_y = float(np.median([comp_y(s) for s in up_samples]))
            down_y = float(np.median([comp_y(s) for s in down_samples]))
            up_thresh = 0.5 * (cy + up_y) if up_y < cy else cy - 0.12
            down_thresh = 0.5 * (cy + down_y) if down_y > cy else cy + 0.12
        else:
            up_thresh = cy - 0.14
            down_thresh = cy + 0.14

        all_ears = [
            s.ear for samples in self._samples_by_target.values() for s in samples if s.ear > 0.15
        ]
        ear_thresh = (
            max(0.14, min(0.28, float(np.mean(all_ears)) - 2.5 * max(float(np.std(all_ears)), 0.01)))
            if len(all_ears) >= 5
            else 0.21
        )

        profile = GazeCalibrationProfile(
            mode=self.mode,
            is_calibrated=True,
            center_x=cx,
            center_y=cy,
            img_left_threshold_x=img_left_thresh,
            img_right_threshold_x=img_right_thresh,
            up_threshold_y=up_thresh,
            down_threshold_y=down_thresh,
            head_yaw_gain=0.15,
            head_pitch_gain=0.15,
            calibrated_ear_threshold=ear_thresh,
            calibration_schema_version=CURRENT_GAZE_CALIBRATION_SCHEMA,
        )
        validate_calibration_profile(profile)
        return profile


def is_fresh_head_compensated_calibration(profile: GazeCalibrationProfile) -> bool:
    """Return True if profile uses a head-compensated calibration schema (v2 or v3 canthal)."""
    return bool(
        profile.is_calibrated
        and profile.calibration_schema_version in ("v2_head_compensated", CURRENT_GAZE_CALIBRATION_SCHEMA)
    )


def is_current_canthal_calibration(profile: GazeCalibrationProfile) -> bool:
    """Return True ONLY if profile was calibrated under the rigid canthal v3 baseline."""
    return bool(
        profile.is_calibrated
        and profile.calibration_schema_version == CURRENT_GAZE_CALIBRATION_SCHEMA
    )


def inspect_or_quarantine_stale_calibration(
    path: Path = DEFAULT_GAZE_CALIBRATION_PATH,
    *,
    backup_dir: Optional[Path] = None,
    archive_stale: bool = False,
) -> Dict[str, Any]:
    """Inspect a calibration JSON and optionally archive stale pre-v3 schema without silent activation."""
    p = Path(path)
    if not p.is_file():
        return {"exists": False, "compatible": False, "schema_version": None, "backup_path": None}
    try:
        prof = GazeCalibrationProfile.from_json(p)
        compat = is_current_canthal_calibration(prof)
        b_path: Optional[Path] = None
        if (not compat) and archive_stale:
            b_path = backup_calibration_file(p, backup_dir=backup_dir or (p.parent / "backups"))
        return {
            "exists": True,
            "compatible": compat,
            "schema_version": prof.calibration_schema_version,
            "backup_path": (str(b_path) if b_path is not None else None),
        }
    except Exception as exc:
        return {"exists": True, "compatible": False, "schema_version": "corrupt", "error": str(exc), "backup_path": None}


def assess_calibration_quality(profile: GazeCalibrationProfile) -> Dict[str, object]:
    """Summarize deadband margins, implied raw separation, and quality without weakening thresholds."""
    h_span = float(profile.img_right_threshold_x - profile.img_left_threshold_x)
    v_span = float(profile.down_threshold_y - profile.up_threshold_y)
    # Thresholds sit midway between center_x and left/right extremes: deadband h_span = 0.5 * raw separation.
    implied_h_sep = 2.0 * h_span
    left_margin = float(profile.center_x - profile.img_left_threshold_x)
    right_margin = float(profile.img_right_threshold_x - profile.center_x)
    up_margin = float(profile.center_y - profile.up_threshold_y)
    down_margin = float(profile.down_threshold_y - profile.center_y)

    if not profile.is_calibrated:
        vertical_status = "UNCALIBRATED"
    elif abs(up_margin - 0.12) < 1e-4 or abs(down_margin - 0.12) < 1e-4:
        vertical_status = "FALLBACK_TRIGGERED"
    elif min(up_margin, down_margin) < 0.015:
        vertical_status = "NARROW_VERTICAL_MARGIN"
    else:
        vertical_status = "OK"

    if not profile.is_calibrated:
        grade = "UNCALIBRATED"
        advice = "Run calibration while holding head steady and moving eyes clearly to each target."
    elif h_span < 0.04:
        grade = "NARROW"
        advice = (
            f"Horizontal deadband={h_span:.4f} (<0.04; implied eye sep={implied_h_sep:.4f}). "
            "Keep head steady facing center and look wider toward left/right targets."
        )
    elif h_span < 0.07:
        grade = "MODERATE"
        advice = "Usable horizontal separation; recalibrate if cursor or discrete gaze flickers."
    else:
        grade = "GOOD"
        advice = "Strong horizontal eye separation."
    schema_stale = bool(
        profile.is_calibrated and profile.calibration_schema_version != CURRENT_GAZE_CALIBRATION_SCHEMA
    )
    if schema_stale:
        advice = (
            f"{advice} [STALE SCHEMA {profile.calibration_schema_version!r} != "
            f"{CURRENT_GAZE_CALIBRATION_SCHEMA!r}: recalibrate for canthal vertical baseline]"
        )
    return {
        "quality_grade": grade,
        "horizontal_deadband_span": round(h_span, 4),
        "implied_horizontal_gaze_separation": round(implied_h_sep, 4),
        "vertical_deadband_span": round(v_span, 4),
        "left_deadband_margin": round(left_margin, 4),
        "right_deadband_margin": round(right_margin, 4),
        "up_deadband_margin": round(up_margin, 4),
        "down_deadband_margin": round(down_margin, 4),
        "vertical_status": vertical_status,
        "schema_version": profile.calibration_schema_version,
        "schema_stale": schema_stale,
        "advice": advice,
    }

    def export_samples_jsonl(self, path: Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(asdict(s))
            for samples in self._samples_by_target.values()
            for s in samples
        ]
        out.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def build_optional_pytorch_gaze_regressor(input_dim: int = 8):
    """Optional PyTorch gaze regression MLP interface for future learned gaze training."""
    import torch
    import torch.nn as nn

    class OptionalGazeRegressor(nn.Module):
        def __init__(self, in_dim: int = input_dim) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 2),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    return OptionalGazeRegressor(input_dim)


def backup_calibration_file(
    path: Path,
    backup_dir: Path = Path("models/gaze/backups"),
) -> Optional[Path]:
    """Preserve a timestamped copy of an existing calibration JSON before overwriting it."""
    import shutil
    import time

    src = Path(path)
    if not src.is_file():
        return None
    bdir = Path(backup_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    dest = bdir / f"{src.stem}_{stamp}{src.suffix}"
    if dest.exists():
        dest = bdir / f"{src.stem}_{stamp}_{time.monotonic_ns() % 10000}{src.suffix}"
    shutil.copy2(src, dest)
    return dest
