"""Lightweight single-process deployment runtime tailored for Raspberry Pi 4B ARM64."""

from collections import deque
from dataclasses import dataclass, field
import gc
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Deque, Dict, Optional

import cv2
import torch

from src.camera.base import CameraFrame, CameraSource
from src.control.commands import CommandPacket, WheelchairCommand
from src.eye.base import EyeState
from src.eye.blink_detector import EyeMetrics, TimestampBlinkDetector
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.fusion.engine import MultimodalInput
from src.fusion.state_machine import (
    FusionDecision,
    MultimodalSafetyStateMachine,
    StateMachineConfig,
)
from src.gaze.calibration import DEFAULT_GAZE_CALIBRATION_PATH
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.v4_release import V4_BACKENDS, V4_PREPROCESSING
from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine, GazeInferenceResult, extract_screen_feature_vector
from src.gaze.screen_calibration import GazeCursorSmoother
from src.hand.base import HandPrediction
from src.hardware.base import DryRunMotorDriver, MotorDriver
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import PatientCommunicationController
from src.iot.protocol import LocalIoTStateStore

from src.runtime.paths import resolve_config_path, resolve_model_path

DEFAULT_PI_CONFIG_PATH = Path("configs/pi4_deployment.json")
DEFAULT_REACH_PROFILES_PATH = Path("configs/argus_reach_profiles.json")


@dataclass(frozen=True)
class ReachDeploymentProfile:
    """Typed deployment profile loaded from configs/argus_reach_profiles.json."""

    name: str
    device_role: str = "combined_all_in_one"
    patient_id: str = "p1"
    device_id: str = "nrl_argus_local"
    camera_source: str = "integrated_webcam_0"
    camera_resolution: tuple[int, int] = (640, 480)
    inference_threads: int = 4
    gaze_backend: str = "gazenet_ds_cnn_onnx"
    hand_model_version: str = "Hand V2"
    assist_layout: str = "paginated9"
    mqtt_transport: str = "mock_or_local"
    mqtt_topics: Dict[str, Any] = field(default_factory=dict)
    watch_backend: str = "unavailable_or_recorded"
    modules_enabled: tuple[str, ...] = ("ARGUS Assist", "ARGUS Care")
    physical_motors_enabled: bool = False
    communication_only_default: bool = False
    can_arm_mobility: bool = True
    target_ram_mb_limit: int = 4096

    @property
    def is_pi_profile(self) -> bool:
        return self.name.startswith("pi4_") or "pi4" in self.device_role.lower()

    @property
    def requires_mqtt(self) -> bool:
        return "paho" in self.mqtt_transport.lower() or "mosquitto" in self.mqtt_transport.lower()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "device_role": self.device_role,
            "patient_id": self.patient_id,
            "device_id": self.device_id,
            "camera_source": self.camera_source,
            "camera_resolution": list(self.camera_resolution),
            "inference_threads": self.inference_threads,
            "gaze_backend": self.gaze_backend,
            "hand_model_version": self.hand_model_version,
            "assist_layout": self.assist_layout,
            "mqtt_transport": self.mqtt_transport,
            "mqtt_topics": dict(self.mqtt_topics),
            "watch_backend": self.watch_backend,
            "modules_enabled": list(self.modules_enabled),
            "physical_motors_enabled": False,
            "communication_only_default": self.communication_only_default,
            "can_arm_mobility": self.can_arm_mobility,
            "target_ram_mb_limit": self.target_ram_mb_limit,
        }


def list_reach_profiles(path: Path = DEFAULT_REACH_PROFILES_PATH) -> Dict[str, ReachDeploymentProfile]:
    """Load all deployment profiles from configs/argus_reach_profiles.json cleanly."""
    resolved = resolve_config_path(path)
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    profiles_raw = raw.get("profiles", {})
    out: Dict[str, ReachDeploymentProfile] = {}
    for pname, cfg in profiles_raw.items():
        if not isinstance(cfg, dict):
            continue
        res_raw = cfg.get("camera_resolution", [640, 480])
        cam_res = (int(res_raw[0]), int(res_raw[1])) if isinstance(res_raw, (list, tuple)) and len(res_raw) >= 2 else (640, 480)
        out[str(pname)] = ReachDeploymentProfile(
            name=str(pname),
            device_role=str(cfg.get("device_role", "combined_all_in_one")),
            patient_id=str(cfg.get("patient_id", "p1")),
            device_id=str(cfg.get("device_id", f"nrl_argus_{pname}")),
            camera_source=str(cfg.get("camera_source", "integrated_webcam_0")),
            camera_resolution=cam_res,
            inference_threads=max(1, min(8, int(cfg.get("inference_threads", 2 if str(pname).startswith("pi4_") else 4)))),
            gaze_backend=str(cfg.get("gaze_backend", "gazenet_ds_cnn_onnx")),
            hand_model_version=str(cfg.get("hand_model_version", "Hand V2")),
            assist_layout=str(cfg.get("assist_layout", "paginated9")),
            mqtt_transport=str(cfg.get("mqtt_transport", "mock_or_local")),
            mqtt_topics=dict(cfg.get("mqtt_topics", {})),
            watch_backend=str(cfg.get("watch_backend", "unavailable_or_recorded")),
            modules_enabled=tuple(str(m) for m in cfg.get("modules_enabled", ("ARGUS Assist",))),
            physical_motors_enabled=False,
            communication_only_default=bool(cfg.get("communication_only_default", False)),
            can_arm_mobility=bool(cfg.get("can_arm_mobility", True)) and not bool(cfg.get("communication_only_default", False)),
            target_ram_mb_limit=max(512, int(cfg.get("target_ram_mb_limit", 4096))),
        )
    return out


def load_reach_profile(
    profile_name: Optional[str] = None,
    *,
    path: Path = DEFAULT_REACH_PROFILES_PATH,
) -> ReachDeploymentProfile:
    """Resolve a named ARGUS Reach deployment profile (or schema default)."""
    resolved = resolve_config_path(path)
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    target = str(profile_name or raw.get("default_profile") or "desktop_integrated_webcam").strip()
    profiles = list_reach_profiles(resolved)
    if target not in profiles:
        raise KeyError(f"Unknown ARGUS Reach deployment profile {target!r}; available={sorted(profiles)}")
    return profiles[target]


@dataclass(frozen=True)
class PiDeploymentConfig:
    """Bounded resource & safety configuration for Raspberry Pi 4B deployment."""

    deployment_mode: str = "multimodal_split"  # "multimodal_split", "hand_only", "communication_only"
    camera_index: Optional[int] = 0
    camera_device: Optional[str] = None
    camera_width: int = 640
    camera_height: int = 480
    camera_target_fps: int = 30
    camera_fourcc: Optional[str] = "MJPG"
    camera_buffer_size: int = 1
    max_frame_age_s: float = 0.5
    use_latest_frame_slot: bool = True

    cpu_threads: int = 2
    hand_infer_hz: float = 12.0
    eye_infer_hz: float = 12.0
    ui_render_hz: float = 15.0
    dashboard_poll_hz: float = 2.0
    max_metric_history: int = 120
    gc_interval_frames: int = 300

    hand_model_path: Path = Path("models/hand_v2/hand_mlp_v2_selected.pt")
    hand_landmarker_path: Path = Path("models/hand/hand_landmarker.task")
    face_landmarker_path: Path = Path("models/eye/face_landmarker.task")
    gaze_calibration_path: Path = DEFAULT_GAZE_CALIBRATION_PATH
    gaze_backend: str = "geometric"
    gazenet_checkpoint_path: Optional[Path] = None
    allow_geometric_fallback: bool = True

    dwell_seconds: float = 1.5
    enable_tts: bool = False
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8765
    enable_dashboard_server: bool = False

    temporal_confirmation_s: float = 0.25
    hardware_motors_enabled: bool = False  # Enforced False for software-only validation

    @classmethod
    def from_json(cls, path: Path) -> "PiDeploymentConfig":
        resolved = resolve_config_path(path)
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        cam = raw.get("camera", {})
        perf = raw.get("performance", {})
        models = raw.get("models", {})
        comm = raw.get("communication", {})
        safety = raw.get("safety", {})
        if bool(safety.get("hardware_motors_enabled", False)):
            raise ValueError("Safety invariant violation: hardware_motors_enabled must remain False.")
        ckpt_raw = models.get("gazenet_checkpoint_path")
        return cls(
            deployment_mode=str(raw.get("deployment_mode", "multimodal_split")),
            camera_index=int(cam["device_index"]) if cam.get("device_index") is not None else None,
            camera_device=cam.get("device_path"),
            camera_width=int(cam.get("width", 640)),
            camera_height=int(cam.get("height", 480)),
            camera_target_fps=int(cam.get("target_fps", 30)),
            camera_fourcc=cam.get("fourcc", "MJPG"),
            camera_buffer_size=int(cam.get("buffer_size", 1)),
            max_frame_age_s=float(cam.get("max_frame_age_s", 0.5)),
            use_latest_frame_slot=bool(cam.get("use_latest_frame_slot", True)),
            cpu_threads=max(1, min(4, int(perf.get("cpu_threads", 2)))),
            hand_infer_hz=max(1.0, float(perf.get("hand_infer_hz", 12.0))),
            eye_infer_hz=max(1.0, float(perf.get("eye_infer_hz", 12.0))),
            ui_render_hz=max(1.0, float(perf.get("ui_render_hz", 15.0))),
            dashboard_poll_hz=max(0.5, float(perf.get("dashboard_poll_hz", 2.0))),
            max_metric_history=max(10, int(perf.get("max_metric_history", 120))),
            gc_interval_frames=max(30, int(perf.get("gc_interval_frames", 300))),
            hand_model_path=resolve_model_path(models.get("hand_model_path", "models/hand_v2/hand_mlp_v2_selected.pt")),
            hand_landmarker_path=resolve_model_path(models.get("hand_landmarker_path", "models/hand/hand_landmarker.task")),
            face_landmarker_path=resolve_model_path(models.get("face_landmarker_path", "models/eye/face_landmarker.task")),
            gaze_calibration_path=resolve_model_path(models.get("gaze_calibration_path", str(DEFAULT_GAZE_CALIBRATION_PATH))),
            gaze_backend=str(models.get("gaze_backend", "geometric")),
            gazenet_checkpoint_path=resolve_model_path(ckpt_raw) if ckpt_raw else None,
            allow_geometric_fallback=bool(models.get("allow_geometric_fallback", True)),
            dwell_seconds=float(comm.get("dwell_seconds", 1.5)),
            enable_tts=bool(comm.get("enable_tts", False)),
            dashboard_host=str(comm.get("dashboard_host", "127.0.0.1")),
            dashboard_port=int(comm.get("dashboard_port", 8765)),
            enable_dashboard_server=bool(comm.get("enable_dashboard_server", False)),
            temporal_confirmation_s=float(safety.get("temporal_confirmation_s", 0.25)),
            hardware_motors_enabled=False,
        )


def configure_bounded_cpu_threads(num_threads: int = 2) -> int:
    """Clamp CPU thread pools cleanly so vision & UI do not thrash 4-core Pi CPUs."""
    n = max(1, min(4, int(num_threads)))
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
    try:
        cv2.setNumThreads(n)
    except Exception:
        pass
    try:
        torch.set_num_threads(n)
    except Exception:
        pass
    return n


class LatestFrameSlot:
    """Single-slot thread-safe camera buffer holding strictly the newest frame (drops old frames)."""

    def __init__(self, camera: CameraSource) -> None:
        self._camera = camera
        self._lock = threading.Lock()
        self._latest: Optional[CameraFrame] = None
        self._dropped_stale_frames = 0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def dropped_stale_frames(self) -> int:
        with self._lock:
            return self._dropped_stale_frames

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="pi-latest-frame", daemon=True)
        self._thread.start()

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            frame = self._camera.read()
            with self._lock:
                if self._latest is not None:
                    self._dropped_stale_frames += 1
                self._latest = frame
            if not frame.is_valid:
                time.sleep(0.01)

    def take_latest(self) -> Optional[CameraFrame]:
        with self._lock:
            frame = self._latest
            self._latest = None
            return frame

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


@dataclass(frozen=True)
class PiRuntimeStepMetrics:
    """Bounded per-step telemetry snapshot from PiLightweightRuntime."""

    frame_index: int
    ran_hand_infer: bool
    ran_eye_infer: bool
    mobility_command: WheelchairCommand
    physical_motor_command: WheelchairCommand
    gaze_backend_used: str
    gaze_fallback_active: bool
    cursor_state: str
    step_latency_ms: float
    active_request: Optional[str] = None
    rss_mb: float = 0.0
    effective_hand_hz: float = 0.0
    effective_eye_hz: float = 0.0
    thermal_throttled: bool = False


class PiLightweightRuntime:
    """Single-process Pi 4B orchestrator: shared camera, decimated hand/eye inference, dry-run STOP."""

    def __init__(
        self,
        config: Optional[PiDeploymentConfig] = None,
        *,
        motor_driver: Optional[MotorDriver] = None,
        hand_infer_fn: Optional[Callable[[CameraFrame], HandPrediction]] = None,
        face_infer_fn: Optional[Callable[[CameraFrame], tuple[FaceLandmarkResult, Optional[Any]]]] = None,
    ) -> None:
        self.config = config or PiDeploymentConfig()
        configure_bounded_cpu_threads(self.config.cpu_threads)

        self.driver: MotorDriver = motor_driver or DryRunMotorDriver()
        self.state_machine = MultimodalSafetyStateMachine(
            StateMachineConfig(
                temporal_confirmation_s=self.config.temporal_confirmation_s,
                stale_input_timeout_s=self.config.max_frame_age_s,
                allow_gaze_only_navigation=False,
            )
        )
        self.blink_detector = TimestampBlinkDetector()
        self.gaze_engine = GazeInferenceEngine(
            GazeInferenceConfig(
                backend=self.config.gaze_backend,
                checkpoint_path=self.config.gazenet_checkpoint_path,
                gaze_calibration_path=self.config.gaze_calibration_path,
                allow_geometric_fallback=self.config.allow_geometric_fallback,
                cpu_threads=self.config.cpu_threads,
            )
        )
        self.gaze_initialized = self.gaze_engine.initialize()
        self._v4_screen_calibrator = None
        self._v4_context: Optional[tuple[str, str]] = None
        self.cursor_smoother = GazeCursorSmoother()

        self._store: Optional[LocalIoTStateStore] = None
        self._dashboard_srv: Optional[CaregiverDashboardServer] = None
        if self.config.enable_dashboard_server:
            self._store = LocalIoTStateStore(heartbeat_timeout_s=5.0, duplicate_window_s=15.0)
            try:
                self._dashboard_srv = CaregiverDashboardServer(
                    host=self.config.dashboard_host,
                    port=self.config.dashboard_port,
                    store=self._store,
                )
                self._dashboard_srv.start(background=True)
            except OSError as exc:
                logging.getLogger(__name__).warning(
                    "Embedded dashboard server unavailable (%s); continuing without HTTP server", exc
                )
                self._dashboard_srv = None

        dash_url = self._dashboard_srv.url if self._dashboard_srv is not None else (
            f"http://{self.config.dashboard_host}:{self.config.dashboard_port}"
        )
        self.patient_ui = PatientCommunicationController(
            dwell_seconds=self.config.dwell_seconds,
            iot_store=self._store,
            dashboard_url=None if self._store is not None else dash_url,
            enable_tts=self.config.enable_tts,
            layout_mode="focus4" if self.config.gaze_backend in V4_BACKENDS else "legacy",
        )
        if self.config.gaze_backend in V4_BACKENDS:
            self.patient_ui.set_gaze_selection_allowed(False, "V4 needs a matching Focus4 calibration from Assist")

        self._hand_infer_fn = hand_infer_fn
        self._face_infer_fn = face_infer_fn

        self._last_hand_t = -1e9
        self._last_eye_t = -1e9
        self._last_dash_poll_t = -1e9
        self._last_hand_pred: Optional[HandPrediction] = None
        self._last_eye_metrics: Optional[EyeMetrics] = None
        self._last_gaze_result: Optional[GazeInferenceResult] = None
        self._cursor_xy: Optional[tuple[float, float]] = None
        self._cursor_state: str = "TRACKING_LOST"
        self._frame_count = 0
        self._effective_hand_hz = float(self.config.hand_infer_hz)
        self._effective_eye_hz = float(self.config.eye_infer_hz)
        self._thermal_throttled = False
        self.metric_history: Deque[PiRuntimeStepMetrics] = deque(maxlen=self.config.max_metric_history)

    def configure_gaze_context(self, camera_signature: str, screen_geometry: str) -> bool:
        """Allow V4 dwell only for an independently approved matching Focus4 profile."""
        if self.gaze_engine.active_backend not in V4_BACKENDS:
            return False
        context = (camera_signature, screen_geometry)
        if self._v4_context == context:
            return self._v4_screen_calibrator is not None
        self._v4_context = context
        profile = CalibrationRegistry().load_profile(
            gaze_backend=self.gaze_engine.active_backend,
            camera_signature=camera_signature,
            checkpoint_sha256=self.gaze_engine.checkpoint_sha256,
            screen_geometry=screen_geometry,
            preprocessing_version=V4_PREPROCESSING,
        ) if "_device_" in camera_signature else None
        ready = bool(
            profile
            and profile["recommended_mode"] == "CONTINUOUS_CURSOR"
            and (profile.get("layout_approvals") or {}).get("focus4_approved")
        )
        self._v4_screen_calibrator = profile["calibrator"] if ready else None
        self.cursor_smoother.reset()
        self.patient_ui.step_cursor(None, tracking_state="TRACKING_LOST", dt_s=0.0)
        self.patient_ui.set_gaze_selection_allowed(ready, "V4 needs a matching continuous Focus4 calibration from Assist")
        return ready

    def warmup_models(self) -> Dict[str, Any]:
        """Run bounded warm-up pass across active gaze engine to stabilize first-frame latency."""
        import numpy as np

        t0 = time.perf_counter()
        _ = self.gaze_engine.predict(
            np.full((self.config.camera_height, self.config.camera_width, 3), 120, dtype=np.uint8),
            None,
            eye_state=EyeState.OPEN,
            timestamp_s=0.0,
        )
        return {
            "gaze_backend": self.gaze_engine.active_backend,
            "warmup_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def adapt_inference_frequencies(self, *, cpu_temp_c: Optional[float] = None, step_ms: float = 0.0) -> None:
        """Adapt hand & eye inference schedules independently under thermal or latency load."""
        from src.runtime.core_runtime import read_cpu_temperature_c

        temp = cpu_temp_c if cpu_temp_c is not None else read_cpu_temperature_c()
        self._thermal_throttled = temp is not None and temp >= 75.0
        if self._thermal_throttled:
            self._effective_hand_hz = min(float(self.config.hand_infer_hz), 8.0)
            self._effective_eye_hz = min(float(self.config.eye_infer_hz), 8.0)
        elif step_ms > 55.0:
            self._effective_hand_hz = max(6.0, float(self.config.hand_infer_hz) * 0.75)
            self._effective_eye_hz = max(6.0, float(self.config.eye_infer_hz) * 0.75)
        else:
            self._effective_hand_hz = float(self.config.hand_infer_hz)
            self._effective_eye_hz = float(self.config.eye_infer_hz)

    @property
    def dashboard_url(self) -> Optional[str]:
        return self._dashboard_srv.url if self._dashboard_srv is not None else None

    def _run_hand_if_due(self, frame: CameraFrame, now_s: float) -> bool:
        if self.config.deployment_mode == "communication_only" or self._hand_infer_fn is None:
            return False
        if (now_s - self._last_hand_t) < (1.0 / max(1.0, self._effective_hand_hz)):
            return False
        self._last_hand_t = now_s
        self._last_hand_pred = self._hand_infer_fn(frame)
        return True

    def _run_eye_if_due(self, frame: CameraFrame, now_s: float) -> bool:
        if self.config.deployment_mode == "hand_only" or self._face_infer_fn is None:
            return False
        if (now_s - self._last_eye_t) < (1.0 / max(1.0, self._effective_eye_hz)):
            return False
        dt_eye = max(0.0, min(0.25, now_s - self._last_eye_t)) if self._last_eye_t > 0 else (1.0 / max(1.0, self._effective_eye_hz))
        self._last_eye_t = now_s

        face_res, raw_lms = self._face_infer_fn(frame)
        eye_metrics = self.blink_detector.update_from_face_result(face_res, now_s)
        self._last_eye_metrics = eye_metrics

        gaze_res = self.gaze_engine.predict(
            frame.data,
            face_res,
            eye_state=eye_metrics.state,
            timestamp_s=now_s,
            raw_face_landmarks=raw_lms,
        )
        self._last_gaze_result = gaze_res

        raw_xy: Optional[tuple[float, float]] = None
        if self.gaze_engine.active_backend in V4_BACKENDS:
            features = extract_screen_feature_vector(face_res, gaze_res)
            cal = self._v4_screen_calibrator
            if cal is not None and features is not None and len(features) == cal.input_dim:
                x, y = cal.predict(features[None, :])[0]
                raw_xy = float(x), float(y)
        elif gaze_res.valid and gaze_res.yaw_rad is not None and gaze_res.pitch_rad is not None:
            # Map canonical [yaw, pitch] radians into normalized [0, 1] UI space smoothly (unmirrored cam)
            norm_x = max(0.0, min(1.0, 0.5 + float(gaze_res.yaw_rad) / 0.16))
            norm_y = max(0.0, min(1.0, 0.5 - float(gaze_res.pitch_rad) / 0.14))
            raw_xy = (norm_x, norm_y)

        smoothed_xy, c_state = self.cursor_smoother.update(
            raw_xy,
            face_detected=bool(face_res.face_detected),
            eyes_open=(eye_metrics.state == EyeState.OPEN),
            now_s=now_s,
        )
        self._cursor_xy = smoothed_xy
        self._cursor_state = c_state
        self.patient_ui.step_cursor(smoothed_xy, tracking_state=c_state, dt_s=dt_eye)
        return True

    def step(
        self,
        frame: Optional[CameraFrame],
        *,
        hand_model_available: bool = True,
        now_s: Optional[float] = None,
    ) -> tuple[FusionDecision, PiRuntimeStepMetrics]:
        """Run one bounded-memory runtime step while enforcing physical motor output STOP."""
        t0 = time.perf_counter()
        t_now = time.monotonic() if now_s is None else float(now_s)
        self._frame_count += 1

        ran_hand = False
        ran_eye = False
        if frame is not None and frame.is_valid:
            ran_hand = self._run_hand_if_due(frame, t_now)
            ran_eye = self._run_eye_if_due(frame, t_now)
        else:
            self._last_hand_pred = None
            if self._cursor_state != "TRACKING_LOST":
                self.cursor_smoother.reset()
                self.blink_detector = TimestampBlinkDetector()
            self._cursor_xy = None
            self._cursor_state = "TRACKING_LOST"
            self.patient_ui.step_cursor(None, tracking_state="TRACKING_LOST", dt_s=0.05)

        if self._store is not None and (t_now - self._last_dash_poll_t) >= (1.0 / self.config.dashboard_poll_hz):
            self._last_dash_poll_t = t_now
            self._store.record_heartbeat(
                {
                    "device_id": "pi4_runtime",
                    "seq": self._frame_count,
                    "actual_motor_command": "STOP",
                    "gaze_backend": self.gaze_engine.active_backend,
                    "gaze_model_ok": self.gaze_initialized,
                    "calibration_quality": ("FRESH_CONTINUOUS" if self._v4_screen_calibrator is not None
                                            else "CALIBRATION_REQUIRED") if self.config.gaze_backend in V4_BACKENDS else "UNKNOWN",
                    "tracking_available": self._cursor_state == "ACTIVE",
                },
                now_s=t_now,
            )
            self.patient_ui.poll_caregiver_feedback(now_s=t_now)

        # Strict role isolation: hand drives simulated mobility state machine; eyes stay communication-only
        mm_in = (
            MultimodalInput(
                frame=frame,
                hand=self._last_hand_pred if self.config.deployment_mode != "communication_only" else None,
                eye=None,
                gaze=None,
                timestamp_s=t_now,
            )
            if frame is not None
            else None
        )
        decision = self.state_machine.step(
            mm_in,
            hand_model_available=hand_model_available and (self.config.deployment_mode != "communication_only"),
            eye_available=False,
            gaze_calibrated=False,
            now_s=t_now,
        )

        # Hardware safety invariant: physical motor output ALWAYS remains STOP
        physical_pkt = CommandPacket(
            command=WheelchairCommand.STOP,
            reason=f"pi_dry_run:{decision.reason}",
            confidence=0.0,
            timestamp_s=t_now,
            emergency_stop=decision.enforced_packet.emergency_stop,
            source="pi_dry_run",
        )
        self.driver.send_command(physical_pkt)
        if isinstance(self.driver, DryRunMotorDriver) and len(self.driver.history) > self.config.max_metric_history:
            self.driver.history = self.driver.history[-self.config.max_metric_history :]

        if self._frame_count % self.config.gc_interval_frames == 0:
            gc.collect(0)

        lat_ms = (time.perf_counter() - t0) * 1000.0
        if self._frame_count % 30 == 0:
            self.adapt_inference_frequencies(step_ms=lat_ms)
        from src.runtime.core_runtime import get_process_rss_mb

        rss_mb = get_process_rss_mb() if (self._frame_count % 15 == 1) else (
            self.metric_history[-1].rss_mb if self.metric_history else get_process_rss_mb()
        )
        metrics = PiRuntimeStepMetrics(
            frame_index=self._frame_count,
            ran_hand_infer=ran_hand,
            ran_eye_infer=ran_eye,
            mobility_command=decision.enforced_packet.command,
            physical_motor_command=physical_pkt.command,
            gaze_backend_used=self.gaze_engine.active_backend,
            gaze_fallback_active=self.gaze_engine.fallback_active,
            cursor_state=self._cursor_state,
            step_latency_ms=round(lat_ms, 3),
            active_request=self.patient_ui.active_request_type,
            rss_mb=rss_mb,
            effective_hand_hz=round(self._effective_hand_hz, 2),
            effective_eye_hz=round(self._effective_eye_hz, 2),
            thermal_throttled=self._thermal_throttled,
        )
        self.metric_history.append(metrics)
        return decision, metrics

    def close(self) -> None:
        self.driver.close()
        if self._dashboard_srv is not None:
            self._dashboard_srv.stop()
