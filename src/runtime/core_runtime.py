"""Hardened P11 Core Runtime: health validation, workload scheduling, JSON logging, and fault recovery."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import math
from src import _resource_compat as resource
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from src.gaze.calibration import DEFAULT_GAZE_CALIBRATION_PATH, GazeCalibrationProfile, assess_calibration_quality
from src.gaze.screen_calibration import DEFAULT_SCREEN_CALIBRATION_PATH, load_screen_calibration
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.runtime.app_state import AppMode
from src.runtime.pi_runtime import PiDeploymentConfig, configure_bounded_cpu_threads


def read_cpu_temperature_c(thermal_path: Path = Path("/sys/class/thermal/thermal_zone0/temp")) -> Optional[float]:
    """Read Linux sysfs CPU temperature in Celsius if available, returning None safely otherwise."""
    try:
        if not thermal_path.is_file():
            return None
        raw = thermal_path.read_text(encoding="utf-8").strip()
        val = float(raw)
        if val > 1000.0:
            val /= 1000.0
        return round(val, 2) if math.isfinite(val) else None
    except Exception:
        return None


def get_process_rss_mb() -> float:
    """Return current or peak process RSS in MB cleanly on Linux."""
    statm = Path("/proc/self/statm")
    try:
        if statm.is_file():
            pages = int(statm.read_text(encoding="utf-8").split()[1])
            return round((pages * 4096.0) / (1024.0 * 1024.0), 3)
    except Exception:
        pass
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(rss_kb) / 1024.0, 3)


class StructuredJsonFormatter(logging.Formatter):
    """Structured single-line JSON log formatter for runtime and safety events."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        event_data = getattr(record, "event_data", None)
        if isinstance(event_data, dict):
            payload["event"] = event_data
        return json.dumps(payload, default=str, ensure_ascii=True)


def configure_structured_logging(
    *,
    level: int = logging.INFO,
    log_path: Optional[Path] = None,
    logger_name: str = "nrl_argus",
) -> logging.Logger:
    """Configure deterministic structured JSON logging without duplicate handlers."""
    log = logging.getLogger(logger_name)
    log.setLevel(level)
    if not any(isinstance(getattr(h, "formatter", None), StructuredJsonFormatter) for h in log.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(StructuredJsonFormatter())
        log.addHandler(stream_handler)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        resolved = str(log_path.resolve())
        if not any(getattr(h, "baseFilename", None) == resolved for h in log.handlers):
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setFormatter(StructuredJsonFormatter())
            log.addHandler(fh)
    return log


@dataclass(frozen=True)
class ArtifactCheckResult:
    """Validation result for one model checkpoint, calibration JSON, or runtime config."""

    name: str
    path: str
    exists: bool
    valid: bool
    status: str
    detail: str
    fallback: Optional[str] = None


@dataclass(frozen=True)
class WorkloadSchedulePolicy:
    """Hardware-profile and mode-aware scheduler preventing redundant heavy inference."""

    profile: str
    app_mode: str
    num_threads: int
    infer_hz: float
    enable_hand_pipeline: bool
    enable_eye_pipeline: bool
    enable_heavy_gaze_net: bool
    thermal_throttled: bool
    cpu_temp_c: Optional[float]
    note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_workload_policy(
    app_mode: AppMode | str,
    *,
    profile: str = "desktop",
    gaze_backend: str = "geometric",
    cpu_temp_c: Optional[float] = None,
) -> WorkloadSchedulePolicy:
    """Allocate inference pipelines cleanly based on active mode, hardware profile, and thermals."""
    mode_val = app_mode.value if isinstance(app_mode, AppMode) else str(app_mode).upper()
    prof = "pi" if str(profile).strip().lower() == "pi" else "desktop"
    temp = cpu_temp_c if cpu_temp_c is not None else read_cpu_temperature_c()
    thermal_throttled = temp is not None and temp >= 75.0

    threads = 2 if prof == "pi" else 4
    base_hz = 12.0 if prof == "pi" else 30.0
    if thermal_throttled:
        base_hz = min(base_hz, 8.0)

    if mode_val == "COMMUNICATION":
        enable_hand = False
        enable_eye = True
        heavy_gaze = (gaze_backend in ("pytorch", "onnx")) and (not thermal_throttled)
        note = "Communication mode: hand pipeline paused to save CPU."
    elif mode_val == "MOBILITY_SIM":
        enable_hand = True
        enable_eye = False
        heavy_gaze = False
        note = "Mobility simulator mode: hand-only pipeline active; gaze isolated."
    else:
        enable_hand = True
        enable_eye = True
        heavy_gaze = (gaze_backend in ("pytorch", "onnx")) and prof == "desktop" and (not thermal_throttled)
        note = "Diagnostics mode: multimodal monitoring with bounded threads."

    return WorkloadSchedulePolicy(
        profile=prof,
        app_mode=mode_val,
        num_threads=threads,
        infer_hz=base_hz,
        enable_hand_pipeline=enable_hand,
        enable_eye_pipeline=enable_eye,
        enable_heavy_gaze_net=heavy_gaze,
        thermal_throttled=thermal_throttled,
        cpu_temp_c=temp,
        note=note,
    )


def _check_torch_checkpoint(name: str, path: Path, fallback: str) -> ArtifactCheckResult:
    if not path.is_file():
        return ArtifactCheckResult(name, str(path), False, False, "MISSING", "file_not_found", fallback)
    if path.stat().st_size <= 0:
        return ArtifactCheckResult(name, str(path), True, False, "CORRUPTED", "empty_file", fallback)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else None
        if isinstance(state, dict):
            for key, tensor in state.items():
                if isinstance(tensor, torch.Tensor) and not torch.isfinite(tensor).all():
                    return ArtifactCheckResult(
                        name, str(path), True, False, "CORRUPTED", f"non_finite_tensor:{key}", fallback
                    )
        return ArtifactCheckResult(name, str(path), True, True, "OK", "checkpoint_verified", None)
    except Exception as exc:
        return ArtifactCheckResult(name, str(path), True, False, "CORRUPTED", f"load_error:{type(exc).__name__}", fallback)


def _check_binary_bundle(name: str, path: Path, fallback: str) -> ArtifactCheckResult:
    if not path.is_file():
        return ArtifactCheckResult(name, str(path), False, False, "MISSING", "file_not_found", fallback)
    if path.stat().st_size < 1024:
        return ArtifactCheckResult(name, str(path), True, False, "CORRUPTED", "bundle_too_small", fallback)
    return ArtifactCheckResult(name, str(path), True, True, "OK", f"size_kb={round(path.stat().st_size / 1024.0, 1)}", None)


def validate_all_artifacts(
    *,
    hand_checkpoint: Path = DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
    hand_landmarker: Path = Path("models/hand/hand_landmarker.task"),
    face_landmarker: Path = Path("models/eye/face_landmarker.task"),
    gaze_calibration: Path = DEFAULT_GAZE_CALIBRATION_PATH,
    screen_calibration: Path = DEFAULT_SCREEN_CALIBRATION_PATH,
    pi_config: Path = Path("configs/pi4_deployment.json"),
    gazenet_checkpoint: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate checkpoints, Task bundles, calibration files, and config safely with fallback advice."""
    results: List[ArtifactCheckResult] = [
        _check_torch_checkpoint("hand_v2_checkpoint", hand_checkpoint, "HOLD_STOP_AND_DISARM"),
        _check_binary_bundle("hand_landmarker", hand_landmarker, "DISABLE_HAND_HOLD_STOP"),
        _check_binary_bundle("face_landmarker", face_landmarker, "DISABLE_EYE_MOUSE_FALLBACK"),
    ]

    # Legacy/geometric gaze calibration JSON
    if not gaze_calibration.is_file():
        results.append(ArtifactCheckResult("gaze_calibration", str(gaze_calibration), False, False, "MISSING", "file_not_found", "DEFAULT_GEOMETRIC_PROFILE"))
    else:
        try:
            prof = GazeCalibrationProfile.from_json(gaze_calibration)
            diag = assess_calibration_quality(prof)
            results.append(ArtifactCheckResult("gaze_calibration", str(gaze_calibration), True, True, "OK", f"grade={diag['quality_grade']}", None))
        except Exception as exc:
            results.append(ArtifactCheckResult("gaze_calibration", str(gaze_calibration), True, False, "CORRUPTED", str(exc), "DEFAULT_GEOMETRIC_PROFILE"))

    # Personalized screen calibration JSON
    if not screen_calibration.is_file():
        results.append(ArtifactCheckResult("screen_calibration", str(screen_calibration), False, False, "MISSING", "file_not_found", "RUN_9PT_CALIBRATION_OR_MOUSE"))
    else:
        try:
            loaded = load_screen_calibration(screen_calibration)
            if loaded is None:
                results.append(ArtifactCheckResult("screen_calibration", str(screen_calibration), True, False, "CORRUPTED", "invalid_or_stale_schema", "RUN_9PT_CALIBRATION_OR_MOUSE"))
            else:
                cal_obj = loaded.get("calibrator")
                cal_type = type(cal_obj).__name__ if cal_obj is not None else "unknown"
                results.append(ArtifactCheckResult("screen_calibration", str(screen_calibration), True, True, "OK", f"type={cal_type}", None))
        except Exception as exc:
            results.append(ArtifactCheckResult("screen_calibration", str(screen_calibration), True, False, "CORRUPTED", str(exc), "RUN_9PT_CALIBRATION_OR_MOUSE"))

    # Pi config JSON
    if not pi_config.is_file():
        results.append(ArtifactCheckResult("pi_config", str(pi_config), False, False, "MISSING", "file_not_found", "USE_BUILTIN_PI_DEFAULTS"))
    else:
        try:
            PiDeploymentConfig.from_json(pi_config)
            results.append(ArtifactCheckResult("pi_config", str(pi_config), True, True, "OK", "config_valid", None))
        except Exception as exc:
            results.append(ArtifactCheckResult("pi_config", str(pi_config), True, False, "CORRUPTED", str(exc), "USE_BUILTIN_PI_DEFAULTS"))

    if gazenet_checkpoint is not None:
        results.append(_check_torch_checkpoint("gazenet_checkpoint", gazenet_checkpoint, "FALLBACK_TO_GEOMETRIC"))

    overall_healthy = all(r.valid for r in results if r.name in ("hand_v2_checkpoint", "hand_landmarker", "face_landmarker", "pi_config"))
    return {
        "overall_core_healthy": overall_healthy,
        "physical_motor_invariant": "STOP",
        "artifacts": [asdict(r) for r in results],
    }


class HardenedRuntimeSupervisor:
    """Supervises subsystem calls, enforces safe STOP on exceptions/faults, and throttles retries."""

    def __init__(self, *, max_consecutive_failures: int = 3, cooldown_s: float = 0.5) -> None:
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.consecutive_failures: Dict[str, int] = {}
        self.degraded_subsystems: Dict[str, str] = {}
        self.cooldown_until_s: Dict[str, float] = {}
        self.recovery_events: List[Dict[str, Any]] = []
        self.physical_motor_command: str = "STOP"

    def guard_call(
        self,
        subsystem: str,
        fn: Callable[..., Any],
        *args: Any,
        now_s: Optional[float] = None,
        fallback: Any = None,
        **kwargs: Any,
    ) -> Tuple[bool, Any]:
        """Execute a subsystem step safely, catching exceptions and isolating degraded workers."""
        t = time.monotonic() if now_s is None else float(now_s)
        if t < self.cooldown_until_s.get(subsystem, -1.0):
            return False, fallback
        try:
            out = fn(*args, **kwargs)
            if subsystem in self.degraded_subsystems:
                self.recovery_events.append({"subsystem": subsystem, "event": "recovered", "t_s": round(t, 3)})
                self.degraded_subsystems.pop(subsystem, None)
            self.consecutive_failures[subsystem] = 0
            return True, out
        except Exception as exc:
            fails = self.consecutive_failures.get(subsystem, 0) + 1
            self.consecutive_failures[subsystem] = fails
            self.degraded_subsystems[subsystem] = f"{type(exc).__name__}: {exc}"
            if fails >= self.max_consecutive_failures:
                self.cooldown_until_s[subsystem] = t + self.cooldown_s
                self.recovery_events.append(
                    {"subsystem": subsystem, "event": "cooldown_isolated", "fails": fails, "t_s": round(t, 3)}
                )
            return False, fallback

    def apply_thread_budget(self, policy: WorkloadSchedulePolicy) -> None:
        configure_bounded_cpu_threads(policy.num_threads)

    def summary(self) -> Dict[str, Any]:
        return {
            "degraded_subsystems": dict(self.degraded_subsystems),
            "consecutive_failures": dict(self.consecutive_failures),
            "recovery_events": list(self.recovery_events[-20:]),
            "physical_motor_command": self.physical_motor_command,
        }
