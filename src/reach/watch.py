"""ARGUS Watch safety monitoring interfaces, camera health, experimental pose/motion analysis, and replay."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
from urllib.request import Request, urlopen

import cv2
import numpy as np

from src.camera.display import fit_canvas_text
from src.ui import brand
from src.ui.brand import bgr

from src.reach.events import (
    ARGUS_WATCH,
    ModuleHealthRegistry,
    ModuleHealthStatus,
    ReachErrorCode,
    SafetyEventType,
    utc_now_iso,
)
from src.reach.supervisor import SafetyEventSupervisor


class WatchCueLabel(str, Enum):
    """Conservative non-diagnostic monitoring cues (never clinical diagnoses)."""

    NONE = "NONE"
    POSSIBLE_FALL = "POSSIBLE_FALL"
    POSSIBLE_SEIZURE = "POSSIBLE_SEIZURE"
    NO_RESPONSE = "NO_RESPONSE"
    CAMERA_BLOCKED = "CAMERA_BLOCKED"
    CAMERA_OFFLINE = "CAMERA_OFFLINE"
    UNAVAILABLE = "UNAVAILABLE"


class WatchSourceType(str, Enum):
    """Explicit camera/feed source types for ARGUS Watch."""

    ROOM_CAMERA = "room_camera"
    USB_WEBCAM = "usb_webcam"
    RECORDED_VIDEO = "recorded_video"
    RTSP_CAMERA = "rtsp_camera"
    COMPANION_CAMERA = "companion_camera"
    SIMULATED_STREAM = "simulated_stream"


@dataclass(frozen=True)
class WatchObservation:
    """Normalized observation produced by a room/chair safety monitor backend."""

    cue: WatchCueLabel = WatchCueLabel.NONE
    confidence: float = 0.0
    camera_available: bool = True
    camera_obstructed: bool = False
    simulated: bool = False
    recorded: bool = False
    source_type: str = WatchSourceType.SIMULATED_STREAM.value
    backend_name: str = "replay"
    model_version: str = "experimental_pose_heuristic_v1"
    detail: str = ""
    motion_score: float = 0.0
    tracking_available: bool = True
    timestamp_utc: str = field(default_factory=utc_now_iso)

    @property
    def origin_label(self) -> str:
        if self.simulated:
            return "SIMULATED"
        if self.recorded:
            return "RECORDED"
        return "LIVE"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["cue"] = self.cue.value
        d["origin"] = self.origin_label
        return d


def assess_frame_obstruction(
    frame_bgr: Optional[np.ndarray],
    *,
    dark_mean_thresh: float = 10.0,
    flat_std_thresh: float = 3.5,
) -> Tuple[bool, str]:
    """Check whether camera frame is missing, blacked out, or covered/flat."""
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        return True, "camera_frame_missing"
    mean_v = float(np.mean(frame_bgr))
    std_v = float(np.std(frame_bgr))
    if mean_v < dark_mean_thresh and std_v < flat_std_thresh:
        return True, f"lens_covered_dark(mean={mean_v:.1f},std={std_v:.1f})"
    if std_v < flat_std_thresh * 0.6:
        return True, f"uniform_blocked_frame(std={std_v:.2f})"
    return False, "clear"


class CameraHealthMonitor:
    """Monitors Watch video feed for disconnect, obstruction, frozen frames, darkness, timeout, and high latency."""

    def __init__(
        self,
        *,
        frozen_frame_limit: int = 8,
        frame_timeout_s: float = 2.0,
        max_latency_ms: float = 250.0,
        low_visibility_mean_thresh: float = 18.0,
        reconnect_backoff_s: Tuple[float, ...] = (0.5, 1.0, 2.0, 5.0),
    ) -> None:
        self.frozen_frame_limit = max(3, int(frozen_frame_limit))
        self.frame_timeout_s = max(0.5, float(frame_timeout_s))
        self.max_latency_ms = max(20.0, float(max_latency_ms))
        self.low_visibility_mean_thresh = float(low_visibility_mean_thresh)
        self.reconnect_backoff_s = tuple(float(x) for x in reconnect_backoff_s)
        self._last_hash: Optional[str] = None
        self._identical_count: int = 0
        self._last_valid_ts_s: Optional[float] = None
        self._reconnect_failures: int = 0

    def reset(self) -> None:
        self._last_hash = None
        self._identical_count = 0
        self._last_valid_ts_s = None
        self._reconnect_failures = 0

    def next_reconnect_delay_s(self) -> float:
        idx = min(self._reconnect_failures, len(self.reconnect_backoff_s) - 1)
        self._reconnect_failures += 1
        return float(self.reconnect_backoff_s[idx])

    def assess(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        now_s: float,
        inference_latency_ms: float = 0.0,
    ) -> Tuple[str, str]:
        """Return (health_code, detail). Camera failures never map to medical events."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            if self._last_valid_ts_s is not None and (now_s - self._last_valid_ts_s) > self.frame_timeout_s:
                return "CAMERA_OFFLINE", f"frame_timeout({now_s - self._last_valid_ts_s:.2f}s)"
            return "CAMERA_OFFLINE", "camera_disconnected_or_empty"

        self._last_valid_ts_s = float(now_s)
        self._reconnect_failures = 0

        blocked, reason = assess_frame_obstruction(frame_bgr)
        if blocked:
            return "CAMERA_BLOCKED", reason

        mean_v = float(np.mean(frame_bgr))
        if mean_v < self.low_visibility_mean_thresh:
            return "CAMERA_BLOCKED", f"excessive_darkness_low_visibility(mean={mean_v:.1f})"

        small = cv2.resize(frame_bgr, (32, 24), interpolation=cv2.INTER_AREA)
        fhash = hashlib.blake2b(small.tobytes(), digest_size=8).hexdigest()
        if fhash == self._last_hash:
            self._identical_count += 1
        else:
            self._last_hash = fhash
            self._identical_count = 1
        if self._identical_count >= self.frozen_frame_limit:
            return "CAMERA_BLOCKED", f"frozen_identical_frames(count={self._identical_count})"

        if float(inference_latency_ms) > self.max_latency_ms:
            return "DEGRADED_LATENCY", f"excessive_latency({inference_latency_ms:.1f}ms)"

        return "OK", "clear"


class WatchFrameSource:
    """Common Watch camera/video source abstraction."""

    source_type: WatchSourceType = WatchSourceType.SIMULATED_STREAM
    is_recorded: bool = False
    is_simulated: bool = True

    def open(self) -> bool:
        return True

    def read_frame(self) -> Optional[np.ndarray]:
        raise NotImplementedError

    def close(self) -> None:
        return None


class SimulatedWatchSource(WatchFrameSource):
    """Bounded deterministic frame queue for Watch testing without physical room cameras."""

    def __init__(
        self,
        frames: Optional[Sequence[Optional[np.ndarray]]] = None,
        *,
        source_type: WatchSourceType = WatchSourceType.SIMULATED_STREAM,
    ) -> None:
        self.source_type = source_type
        self.is_recorded = source_type == WatchSourceType.RECORDED_VIDEO
        self.is_simulated = source_type == WatchSourceType.SIMULATED_STREAM
        self._frames: Deque[Optional[np.ndarray]] = deque(frames or ())

    def push_frame(self, frame: Optional[np.ndarray]) -> None:
        self._frames.append(frame)

    def read_frame(self) -> Optional[np.ndarray]:
        if not self._frames:
            return None
        return self._frames.popleft()


class RecordedVideoWatchSource(WatchFrameSource):
    """Recorded video file reader clearly flagged as RECORDED (never LIVE)."""

    def __init__(self, video_path: str) -> None:
        self.source_type = WatchSourceType.RECORDED_VIDEO
        self.is_recorded = True
        self.is_simulated = False
        self.video_path = str(video_path)
        self._cap: Any = None

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self.video_path)
        return bool(self._cap is not None and self._cap.isOpened())

    def read_frame(self) -> Optional[np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class OpenCVWatchSource(WatchFrameSource):
    """USB webcam or authorized local RTSP camera source with explicit origin tagging."""

    def __init__(self, source: int | str = 0, *, source_type: WatchSourceType = WatchSourceType.USB_WEBCAM) -> None:
        self.source = source
        self.source_type = source_type
        self.is_recorded = False
        self.is_simulated = False
        self._cap: Any = None

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self.source)
        return bool(self._cap is not None and self._cap.isOpened())

    def read_frame(self) -> Optional[np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class PoseHeuristicFallDetector:
    """Experimental pose/bounding-box fall heuristic separating detection from temporal confirmation.

    Avoids treating ordinary horizontal posture or calm wheelchair sitting as a fall: requires
    rapid downward torso velocity + tilted/horizontal torso + sustained confirmation frames.
    """

    def __init__(self, *, confirm_frames: int = 3, descent_vel_thresh: float = 0.25) -> None:
        self.confirm_frames = max(2, int(confirm_frames))
        self.descent_vel_thresh = float(descent_vel_thresh)
        self._prev_hip_y: Optional[float] = None
        self._prev_ts_s: Optional[float] = None
        self._confirm_streak: int = 0

    def reset(self) -> None:
        self._prev_hip_y = None
        self._prev_ts_s = None
        self._confirm_streak = 0

    def update_from_pose(
        self,
        *,
        shoulder_xy: Tuple[float, float],
        hip_xy: Tuple[float, float],
        bbox_wh: Tuple[float, float],
        timestamp_s: float,
        wheelchair_transfer_active: bool = False,
    ) -> Tuple[bool, float, str]:
        if wheelchair_transfer_active:
            self._confirm_streak = 0
            self._prev_hip_y = float(hip_xy[1])
            self._prev_ts_s = float(timestamp_s)
            return False, 0.0, "suppressed_wheelchair_transfer"

        dx = float(shoulder_xy[0]) - float(hip_xy[0])
        dy = float(hip_xy[1]) - float(shoulder_xy[1])
        torso_angle_deg = abs(float(np.degrees(np.arctan2(abs(dx), max(1e-4, abs(dy))))))
        aspect = float(bbox_wh[0]) / max(1e-4, float(bbox_wh[1]))

        vel_y = 0.0
        if self._prev_hip_y is not None and self._prev_ts_s is not None:
            dt = max(1e-3, float(timestamp_s) - self._prev_ts_s)
            vel_y = (float(hip_xy[1]) - self._prev_hip_y) / dt
        self._prev_hip_y = float(hip_xy[1])
        self._prev_ts_s = float(timestamp_s)

        low_posture = float(hip_xy[1]) >= 0.68 and (torso_angle_deg >= 50.0 or aspect >= 1.25)
        abrupt_or_sustained = vel_y >= self.descent_vel_thresh or self._confirm_streak > 0
        if low_posture and abrupt_or_sustained:
            self._confirm_streak += 1
        else:
            self._confirm_streak = max(0, self._confirm_streak - 1)

        confirmed = self._confirm_streak >= self.confirm_frames
        conf = min(0.92, 0.45 + 0.15 * self._confirm_streak) if low_posture else 0.0
        detail = f"angle={torso_angle_deg:.1f}deg,aspect={aspect:.2f},vel_y={vel_y:.2f},streak={self._confirm_streak}/{self.confirm_frames}"
        return confirmed, round(conf, 3), detail


class RepetitiveMotionAnalyzer:
    """Experimental non-diagnostic repetitive limb motion analyzer (NOT clinical seizure detection)."""

    def __init__(self, *, window_size: int = 16, min_cycles: int = 4, min_amp: float = 0.05) -> None:
        self.window_size = max(8, int(window_size))
        self.min_cycles = max(3, int(min_cycles))
        self.min_amp = float(min_amp)
        self._deltas: Deque[float] = deque(maxlen=self.window_size)
        self._prev_pt: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self._deltas.clear()
        self._prev_pt = None

    def update(self, limb_xy: Tuple[float, float]) -> Tuple[bool, float, str]:
        pt = (float(limb_xy[0]), float(limb_xy[1]))
        if self._prev_pt is not None:
            self._deltas.append(pt[0] - self._prev_pt[0])
        self._prev_pt = pt
        if len(self._deltas) < self.window_size:
            return False, 0.0, "warming_window"

        arr = np.asarray(self._deltas, dtype=np.float32)
        amp = float(np.max(np.abs(arr)))
        signs = np.sign(arr[np.abs(arr) >= self.min_amp * 0.5])
        sign_flips = int(np.sum(signs[1:] * signs[:-1] < 0)) if len(signs) >= 2 else 0
        detected = amp >= self.min_amp and sign_flips >= self.min_cycles
        score = min(0.90, 0.35 + 0.10 * sign_flips) if detected else min(0.45, amp * 2.0)
        return detected, round(score, 3), f"amp={amp:.3f},oscillations={sign_flips}"


class NoResponseMonitor:
    """Caregiver-initiated response check-in workflow (never infers unconsciousness from stillness)."""

    def __init__(self, *, response_window_s: float = 20.0) -> None:
        self.response_window_s = max(2.0, float(response_window_s))
        self.check_active: bool = False
        self.check_started_s: Optional[float] = None
        self.last_status: str = "IDLE"

    def start_check(self, *, now_s: Optional[float] = None) -> None:
        self.check_active = True
        self.check_started_s = time.monotonic() if now_s is None else float(now_s)
        self.last_status = "AWAITING_PATIENT_RESPONSE"

    def record_patient_response(self, *, source: str = "gaze_or_button") -> None:
        self.check_active = False
        self.check_started_s = None
        self.last_status = f"RESPONSE_OBSERVED:{source}"

    def step(self, *, now_s: float, camera_ok: bool, tracking_available: bool) -> Tuple[WatchCueLabel, float, str]:
        if not self.check_active or self.check_started_s is None:
            return WatchCueLabel.NONE, 0.0, self.last_status
        if (not camera_ok) or (not tracking_available):
            self.last_status = "UNKNOWN_TRACKING_UNAVAILABLE"
            return WatchCueLabel.NONE, 0.0, "Check-in inconclusive: camera/tracking unavailable (UNKNOWN)"
        elapsed = max(0.0, float(now_s) - self.check_started_s)
        if elapsed >= self.response_window_s:
            self.check_active = False
            self.last_status = "NO_RESPONSE_OBSERVED"
            return (
                WatchCueLabel.NO_RESPONSE,
                0.80,
                f"No response observed during {self.response_window_s:.1f}s caregiver check-in (uncertain; verify in person)",
            )
        return WatchCueLabel.NONE, 0.0, f"Awaiting response ({elapsed:.1f}s/{self.response_window_s:.1f}s)"


class WatchMonitorBackend:
    """Base interface for room/recorded safety monitoring backends (YOLO/MediaPipe Pose/Replay)."""

    backend_name: str = "base"

    def process_frame(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        timestamp_s: float = 0.0,
        patient_inactivity_only: bool = False,
    ) -> WatchObservation:
        raise NotImplementedError


class UnavailablePoseBackend(WatchMonitorBackend):
    """Placeholder contract for future YOLO / MediaPipe Pose research models."""

    def __init__(self, backend_name: str = "future_yolo_pose") -> None:
        self.backend_name = backend_name
        self.health_monitor = CameraHealthMonitor()

    def process_frame(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        timestamp_s: float = 0.0,
        patient_inactivity_only: bool = False,
    ) -> WatchObservation:
        h_code, reason = self.health_monitor.assess(frame_bgr, now_s=timestamp_s)
        if h_code == "CAMERA_OFFLINE":
            return WatchObservation(
                cue=WatchCueLabel.CAMERA_OFFLINE,
                confidence=1.0,
                camera_available=False,
                tracking_available=False,
                backend_name=self.backend_name,
                source_type=WatchSourceType.USB_WEBCAM.value,
                detail=reason or "No video feed available",
            )
        if h_code == "CAMERA_BLOCKED":
            return WatchObservation(
                cue=WatchCueLabel.CAMERA_BLOCKED,
                confidence=1.0,
                camera_available=True,
                camera_obstructed=True,
                tracking_available=False,
                backend_name=self.backend_name,
                source_type=WatchSourceType.USB_WEBCAM.value,
                detail=reason,
            )
        return WatchObservation(
            cue=WatchCueLabel.UNAVAILABLE,
            confidence=0.0,
            camera_available=True,
            tracking_available=False,
            backend_name=self.backend_name,
            source_type=WatchSourceType.USB_WEBCAM.value,
            detail="Pose monitoring model not loaded (research plan in docs/P17_SAFETY_MONITORING_RESEARCH_PLAN.md)",
        )


class ReplayWatchBackend(WatchMonitorBackend):
    """Deterministic replay/mock observation sequence for validation and drills."""

    backend_name: str = "replay_mock"

    def __init__(
        self,
        observations: Optional[Sequence[WatchObservation]] = None,
        *,
        simulated: bool = True,
        recorded: bool = False,
    ) -> None:
        self._observations: List[WatchObservation] = list(observations or [])
        self._cursor: int = 0
        self.simulated = bool(simulated)
        self.recorded = bool(recorded)
        self.health_monitor = CameraHealthMonitor()

    def push_observation(self, obs: WatchObservation) -> None:
        self._observations.append(obs)

    def process_frame(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        timestamp_s: float = 0.0,
        patient_inactivity_only: bool = False,
    ) -> WatchObservation:
        if patient_inactivity_only:
            return WatchObservation(
                cue=WatchCueLabel.NONE,
                confidence=0.0,
                camera_available=(frame_bgr is not None),
                simulated=self.simulated,
                recorded=self.recorded,
                backend_name=self.backend_name,
                detail="Stillness alone suppressed (does not classify unconsciousness)",
            )
        if self._cursor < len(self._observations):
            obs = self._observations[self._cursor]
            self._cursor += 1
            return WatchObservation(
                cue=obs.cue,
                confidence=obs.confidence,
                camera_available=obs.camera_available,
                camera_obstructed=obs.camera_obstructed,
                simulated=(obs.simulated or self.simulated),
                recorded=(obs.recorded or self.recorded),
                source_type=obs.source_type,
                backend_name=self.backend_name,
                detail=obs.detail,
                motion_score=obs.motion_score,
                tracking_available=obs.tracking_available,
            )
        h_code, reason = self.health_monitor.assess(frame_bgr, now_s=timestamp_s)
        if h_code == "CAMERA_OFFLINE":
            return WatchObservation(
                cue=WatchCueLabel.CAMERA_OFFLINE,
                confidence=1.0,
                camera_available=False,
                tracking_available=False,
                simulated=self.simulated,
                recorded=self.recorded,
                backend_name=self.backend_name,
                detail=reason or "No frame supplied",
            )
        if h_code == "CAMERA_BLOCKED":
            return WatchObservation(
                cue=WatchCueLabel.CAMERA_BLOCKED,
                confidence=1.0,
                camera_available=True,
                camera_obstructed=True,
                tracking_available=False,
                simulated=self.simulated,
                recorded=self.recorded,
                backend_name=self.backend_name,
                detail=reason,
            )
        return WatchObservation(
            cue=WatchCueLabel.NONE,
            confidence=0.0,
            camera_available=True,
            simulated=self.simulated,
            recorded=self.recorded,
            backend_name=self.backend_name,
            detail="Clear monitoring frame",
        )


class ARGUSWatchMonitor:
    """Bridges WatchMonitorBackend cues into SafetyEventSupervisor with confidence gating."""

    def __init__(
        self,
        *,
        supervisor: SafetyEventSupervisor,
        health_registry: Optional[ModuleHealthRegistry] = None,
        backend: Optional[WatchMonitorBackend] = None,
        min_cue_confidence: float = 0.65,
    ) -> None:
        self.supervisor = supervisor
        self.health_registry = health_registry or ModuleHealthRegistry()
        self.backend = backend or UnavailablePoseBackend()
        self.min_cue_confidence = max(0.1, min(1.0, float(min_cue_confidence)))
        self.last_observation: Optional[WatchObservation] = None

    def step(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        timestamp_s: float = 0.0,
        now_monotonic_s: Optional[float] = None,
        patient_inactivity_only: bool = False,
    ) -> WatchObservation:
        obs = self.backend.process_frame(
            frame_bgr, timestamp_s=timestamp_s, patient_inactivity_only=patient_inactivity_only
        )
        self.last_observation = obs

        if obs.cue == WatchCueLabel.CAMERA_OFFLINE or (not obs.camera_available):
            self.health_registry.update(
                ARGUS_WATCH,
                ModuleHealthStatus.OFFLINE,
                detail=obs.detail or "camera offline",
                error_code=ReachErrorCode.CAMERA_OFFLINE,
                simulated=obs.simulated,
                metadata=obs.to_dict(),
            )
            self.supervisor.raise_event(
                SafetyEventType.CAMERA_OFFLINE,
                source=f"argus_watch:{obs.backend_name}:{obs.origin_label.lower()}",
                confidence=obs.confidence,
                simulated=obs.simulated,
                note=obs.detail or "Room/chair camera offline",
                now_monotonic_s=now_monotonic_s,
            )
        elif obs.cue == WatchCueLabel.CAMERA_BLOCKED or obs.camera_obstructed:
            self.health_registry.update(
                ARGUS_WATCH,
                ModuleHealthStatus.DEGRADED,
                detail=obs.detail or "camera obstructed",
                error_code=ReachErrorCode.CAMERA_BLOCKED,
                simulated=obs.simulated,
                metadata=obs.to_dict(),
            )
            self.supervisor.raise_event(
                SafetyEventType.CAMERA_BLOCKED,
                source=f"argus_watch:{obs.backend_name}:{obs.origin_label.lower()}",
                confidence=obs.confidence,
                simulated=obs.simulated,
                note=obs.detail or "Camera obstructed / dark / frozen frame",
                now_monotonic_s=now_monotonic_s,
            )
        elif obs.cue in (WatchCueLabel.POSSIBLE_FALL, WatchCueLabel.POSSIBLE_SEIZURE, WatchCueLabel.NO_RESPONSE):
            if float(obs.confidence) >= self.min_cue_confidence:
                etype = SafetyEventType(obs.cue.value)
                self.supervisor.raise_event(
                    etype,
                    source=f"argus_watch:{obs.backend_name}:{obs.origin_label.lower()}",
                    confidence=obs.confidence,
                    simulated=obs.simulated,
                    note=obs.detail or f"{obs.cue.value} cue ({obs.confidence:.2f})",
                    now_monotonic_s=now_monotonic_s,
                )
            self.health_registry.update(
                ARGUS_WATCH,
                ModuleHealthStatus.SIMULATED if obs.simulated else ModuleHealthStatus.OK,
                detail=f"{obs.cue.value} ({obs.confidence:.2f})",
                simulated=obs.simulated,
                metadata=obs.to_dict(),
            )
        elif obs.cue == WatchCueLabel.UNAVAILABLE:
            self.health_registry.update(
                ARGUS_WATCH,
                ModuleHealthStatus.UNAVAILABLE,
                detail=obs.detail,
                simulated=obs.simulated,
                metadata=obs.to_dict(),
            )
        else:
            self.health_registry.update(
                ARGUS_WATCH,
                ModuleHealthStatus.SIMULATED if obs.simulated else ModuleHealthStatus.OK,
                detail=obs.detail or "monitoring normal",
                simulated=obs.simulated,
                metadata=obs.to_dict(),
            )
        return obs


def render_watch_diagnostic_frame(
    frame_bgr: Optional[np.ndarray],
    obs: Optional[WatchObservation],
    supervisor_snapshot: Dict[str, Any],
    *,
    width: int = 800,
    height: int = 520,
) -> np.ndarray:
    """Render opt-in local diagnostic Watch visualization (never streamed to caregiver phone)."""
    canvas = np.full((height, width, 3), bgr(brand.GRAPHITE), dtype=np.uint8)
    if frame_bgr is not None and isinstance(frame_bgr, np.ndarray) and frame_bgr.size > 0:
        pv = cv2.resize(frame_bgr, (width // 2, height - 110), interpolation=cv2.INTER_LINEAR)
        canvas[54 : 54 + pv.shape[0], 16 : 16 + pv.shape[1]] = pv
        cv2.rectangle(canvas, (16, 54), (16 + pv.shape[1], 54 + pv.shape[0]), bgr(brand.CONTROL_LINE), 1)
    else:
        cv2.rectangle(canvas, (16, 54), (16 + width // 2, height - 56), bgr(brand.SURFACE), -1)
        cv2.putText(canvas, "NO WATCH VIDEO FEED", (32, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.72, bgr(brand.WARNING), 2)

    origin = obs.origin_label if obs else "SIMULATED"
    cue = obs.cue.value if obs else "UNAVAILABLE"
    conf = obs.confidence if obs else 0.0
    src = obs.source_type if obs else "none"
    model_v = obs.model_version if obs else "none"
    lock_txt = "LOCKED (UNSAFE)" if supervisor_snapshot.get("mobility_locked") else "UNLOCKED (DISARMED)"

    cv2.rectangle(canvas, (0, 0), (width, 48), bgr(brand.BLACK), -1)
    title = f"ARGUS Watch / {origin} / EXPERIMENTAL"
    cv2.putText(canvas, fit_canvas_text(title, width - 32, font_scale=0.62), (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, bgr(brand.TEXT), 1, cv2.LINE_AA)

    rx = width // 2 + 32
    lines = [
        f"Source: {src}",
        f"Origin: {origin}",
        f"Cue: {cue} ({conf:.2f})",
        f"Cam OK: {obs.camera_available if obs else False}",
        f"Obstructed: {obs.camera_obstructed if obs else False}",
        f"Motion Score: {obs.motion_score:.2f}" if obs else "Motion Score: 0.00",
        f"Safety State: {supervisor_snapshot.get('state', 'NORMAL')}",
        f"Mobility Lock: {lock_txt}",
        f"Model: {model_v[:28]}",
    ]
    step = min(38, max(20, (height - 118) // len(lines)))
    for i, line in enumerate(lines):
        shown = fit_canvas_text(line, width - rx - 16, font_scale=0.51)
        y = 78 + i * step
        cv2.putText(canvas, shown, (rx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.51,
                    bgr(brand.WARNING if i == 7 else brand.TEXT), 1, cv2.LINE_AA)
    footer = "Monitoring cues only   |   Verify in person   |   Physical motor: STOP"
    cv2.putText(canvas, fit_canvas_text(footer, width - 32, font_scale=0.45), (16, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr(brand.MUTED), 1, cv2.LINE_AA)
    return canvas


class RecordedMotionWatchBackend(WatchMonitorBackend):
    """Frame-level experimental pose-box/motion Watch backend for recorded video & local streams.

    Computes real inter-frame motion energy and foreground bounding-box / centroid trajectories
    (WITHOUT claiming clinical diagnosis) and delegates temporal confirmation to
    PoseHeuristicFallDetector and RepetitiveMotionAnalyzer.
    """

    backend_name: str = "recorded_motion_heuristic_v1"

    def __init__(
        self,
        *,
        source_type: WatchSourceType = WatchSourceType.RECORDED_VIDEO,
        simulated: bool = False,
        recorded: bool = True,
        min_contour_area_frac: float = 0.008,
        fall_confirm_frames: int = 3,
        fall_descent_vel_thresh: float = 0.22,
        osc_window_size: int = 14,
        osc_min_cycles: int = 4,
        osc_min_amp: float = 0.04,
    ) -> None:
        self.source_type = source_type
        self.simulated = bool(simulated)
        self.recorded = bool(recorded)
        self.min_contour_area_frac = max(0.001, float(min_contour_area_frac))
        self.health_monitor = CameraHealthMonitor(frozen_frame_limit=12, frame_timeout_s=2.0)
        self.fall_detector = PoseHeuristicFallDetector(
            confirm_frames=fall_confirm_frames,
            descent_vel_thresh=fall_descent_vel_thresh,
        )
        self.motion_analyzer = RepetitiveMotionAnalyzer(
            window_size=osc_window_size,
            min_cycles=osc_min_cycles,
            min_amp=osc_min_amp,
        )
        self._bg_gray: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._last_centroid: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self.health_monitor.reset()
        self.fall_detector.reset()
        self.motion_analyzer.reset()
        self._bg_gray = None
        self._prev_gray = None
        self._last_centroid = None

    def process_frame(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        timestamp_s: float = 0.0,
        patient_inactivity_only: bool = False,
    ) -> WatchObservation:
        if patient_inactivity_only:
            return WatchObservation(
                cue=WatchCueLabel.NONE,
                confidence=0.0,
                camera_available=(frame_bgr is not None),
                simulated=self.simulated,
                recorded=self.recorded,
                source_type=self.source_type.value,
                backend_name=self.backend_name,
                model_version="experimental_recorded_motion_v1",
                detail="Stillness alone suppressed (does not classify unconsciousness)",
            )

        h_code, reason = self.health_monitor.assess(frame_bgr, now_s=timestamp_s)
        if h_code == "CAMERA_OFFLINE":
            return WatchObservation(
                cue=WatchCueLabel.CAMERA_OFFLINE,
                confidence=1.0,
                camera_available=False,
                tracking_available=False,
                simulated=self.simulated,
                recorded=self.recorded,
                source_type=self.source_type.value,
                backend_name=self.backend_name,
                model_version="experimental_recorded_motion_v1",
                detail=reason or "Video frame missing",
            )
        if h_code == "CAMERA_BLOCKED":
            return WatchObservation(
                cue=WatchCueLabel.CAMERA_BLOCKED,
                confidence=1.0,
                camera_available=True,
                camera_obstructed=True,
                tracking_available=False,
                simulated=self.simulated,
                recorded=self.recorded,
                source_type=self.source_type.value,
                backend_name=self.backend_name,
                model_version="experimental_recorded_motion_v1",
                detail=reason,
            )

        assert frame_bgr is not None
        gray = cv2.GaussianBlur(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        fh, fw = gray.shape[:2]
        frame_area = float(max(1, fh * fw))
        if self._bg_gray is None:
            self._bg_gray = gray.astype(np.float32)
        if self._prev_gray is None:
            self._prev_gray = gray.copy()

        motion_diff = cv2.absdiff(gray, self._prev_gray)
        motion_score = round(min(1.0, float(np.mean(motion_diff)) / 25.0), 4)
        self._prev_gray = gray.copy()

        # Blend static background slowly when scene changes moderately, detect salient foreground silhouette
        fg_diff = cv2.absdiff(gray, cv2.convertScaleAbs(self._bg_gray))
        _, thresh = cv2.threshold(fg_diff, 22, 255, cv2.THRESH_BINARY)
        if np.count_nonzero(thresh) < int(frame_area * self.min_contour_area_frac):
            # Fallback to relative luminance foreground mask in clean recorded scenes
            med = float(np.median(gray))
            _, thresh = cv2.threshold(cv2.absdiff(gray, np.full_like(gray, int(round(med)))), 28, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.accumulateWeighted(gray.astype(np.float32), self._bg_gray, 0.02)

        largest = None
        max_area = 0.0
        for cnt in contours:
            a = float(cv2.contourArea(cnt))
            if a >= frame_area * self.min_contour_area_frac and a > max_area:
                max_area = a
                largest = cnt

        if largest is None:
            self.fall_detector.update_from_pose(
                shoulder_xy=(0.5, 0.35),
                hip_xy=(0.5, 0.50),
                bbox_wh=(0.20, 0.35),
                timestamp_s=timestamp_s,
            )
            return WatchObservation(
                cue=WatchCueLabel.NONE,
                confidence=0.0,
                camera_available=True,
                tracking_available=False,
                simulated=self.simulated,
                recorded=self.recorded,
                source_type=self.source_type.value,
                backend_name=self.backend_name,
                model_version="experimental_recorded_motion_v1",
                motion_score=motion_score,
                detail="No salient motion/person region detected",
            )

        x, y, bw, bh = cv2.boundingRect(largest)
        cx_norm = (x + 0.5 * bw) / float(fw)
        cy_norm = (y + 0.5 * bh) / float(fh)
        bw_norm = bw / float(fw)
        bh_norm = bh / float(fh)
        shoulder_y = (y + 0.25 * bh) / float(fh)
        hip_y = (y + 0.72 * bh) / float(fh)
        shoulder_x = (x + 0.25 * bw) / float(fw) if bw > bh * 1.15 else cx_norm
        hip_x = (x + 0.75 * bw) / float(fw) if bw > bh * 1.15 else cx_norm

        fall_ok, fall_conf, fall_detail = self.fall_detector.update_from_pose(
            shoulder_xy=(shoulder_x, shoulder_y),
            hip_xy=(hip_x, hip_y),
            bbox_wh=(bw_norm, bh_norm),
            timestamp_s=timestamp_s,
        )
        osc_ok, osc_conf, osc_detail = self.motion_analyzer.update((cx_norm, cy_norm))
        self._last_centroid = (cx_norm, cy_norm)

        if fall_ok:
            return WatchObservation(
                cue=WatchCueLabel.POSSIBLE_FALL,
                confidence=fall_conf,
                camera_available=True,
                tracking_available=True,
                simulated=self.simulated,
                recorded=self.recorded,
                source_type=self.source_type.value,
                backend_name=self.backend_name,
                model_version="experimental_recorded_motion_v1",
                motion_score=motion_score,
                detail=f"Experimental heuristic cue ({fall_detail})",
            )
        if osc_ok:
            return WatchObservation(
                cue=WatchCueLabel.POSSIBLE_SEIZURE,
                confidence=osc_conf,
                camera_available=True,
                tracking_available=True,
                simulated=self.simulated,
                recorded=self.recorded,
                source_type=self.source_type.value,
                backend_name=self.backend_name,
                model_version="experimental_recorded_motion_v1",
                motion_score=motion_score,
                detail=f"Experimental repetitive motion cue (NOT clinical diagnosis; {osc_detail})",
            )
        return WatchObservation(
            cue=WatchCueLabel.NONE,
            confidence=0.0,
            camera_available=True,
            tracking_available=True,
            simulated=self.simulated,
            recorded=self.recorded,
            source_type=self.source_type.value,
            backend_name=self.backend_name,
            model_version="experimental_recorded_motion_v1",
            motion_score=motion_score,
            detail=f"Normal observed motion ({fall_detail}; {osc_detail})",
        )


@dataclass(frozen=True)
class WatchGroundTruthSegment:
    """Explicit ground-truth time window for evaluating recorded Watch clips."""

    label: str
    start_s: float
    end_s: float


def load_watch_annotations(path: Path) -> List[WatchGroundTruthSegment]:
    """Load recorded-video Watch ground-truth segments from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    segs_raw = raw.get("segments", raw if isinstance(raw, list) else [])
    segments: List[WatchGroundTruthSegment] = []
    for item in segs_raw:
        if not isinstance(item, dict):
            continue
        lbl = str(item.get("label", "NONE")).upper()
        if lbl in ("NONE", "NORMAL"):
            continue
        segments.append(
            WatchGroundTruthSegment(
                label=lbl,
                start_s=float(item.get("start_s", 0.0)),
                end_s=float(item.get("end_s", 0.0)),
            )
        )
    return segments


def post_watch_observation_to_care(
    dashboard_url: str,
    obs: WatchObservation,
    *,
    auth_token: Optional[str] = None,
    timeout_s: float = 1.5,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Dispatch non-image Watch observation metadata to ARGUS Care POST /api/watch."""
    url = f"{dashboard_url.rstrip('/')}/api/watch"
    hdrs = {"Content-Type": "application/json"}
    if auth_token:
        hdrs["Authorization"] = f"Bearer {auth_token}"
    req = Request(url, data=json.dumps(obs.to_dict()).encode("utf-8"), headers=hdrs, method="POST")
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            return True, json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False, None


def evaluate_recorded_video_watch(
    video_path: Path,
    *,
    annotations_path: Optional[Path] = None,
    min_cue_confidence: float = 0.65,
    dashboard_url: Optional[str] = None,
    auth_token: Optional[str] = None,
    fps_fallback: float = 15.0,
) -> Dict[str, Any]:
    """Evaluate ARGUS Watch on an actual recorded video clip with honest ground-truth metrics."""
    src = RecordedVideoWatchSource(str(video_path))
    if not src.open():
        raise FileNotFoundError(f"Unable to open recorded Watch video: {video_path}")

    fps = float(src._cap.get(cv2.CAP_PROP_FPS) or 0.0) if src._cap is not None else 0.0
    if fps <= 0.1 or fps > 120.0:
        fps = float(fps_fallback)
    dt_s = 1.0 / fps

    supervisor = SafetyEventSupervisor(dedup_window_s=6.0, escalation_timeout_s=30.0)
    health_registry = ModuleHealthRegistry()
    backend = RecordedMotionWatchBackend(source_type=WatchSourceType.RECORDED_VIDEO, simulated=False, recorded=True)
    watch = ARGUSWatchMonitor(
        supervisor=supervisor,
        health_registry=health_registry,
        backend=backend,
        min_cue_confidence=min_cue_confidence,
    )

    frame_idx = 0
    detected_events: List[Dict[str, Any]] = []
    care_posts = 0
    t_eval0 = time.perf_counter()
    try:
        while True:
            frame = src.read_frame()
            if frame is None:
                break
            ts_s = frame_idx * dt_s
            obs = watch.step(frame, timestamp_s=ts_s, now_monotonic_s=100.0 + ts_s)
            if obs.cue != WatchCueLabel.NONE and obs.cue != WatchCueLabel.UNAVAILABLE:
                detected_events.append(
                    {
                        "frame_idx": frame_idx,
                        "timestamp_s": round(ts_s, 3),
                        "cue": obs.cue.value,
                        "confidence": obs.confidence,
                        "origin": obs.origin_label,
                        "detail": obs.detail,
                    }
                )
                if dashboard_url and obs.confidence >= min_cue_confidence:
                    ok_post, _ = post_watch_observation_to_care(dashboard_url, obs, auth_token=auth_token)
                    if ok_post:
                        care_posts += 1
            elif dashboard_url and frame_idx == 0:
                ok_post, _ = post_watch_observation_to_care(dashboard_url, obs, auth_token=auth_token)
                if ok_post:
                    care_posts += 1
            frame_idx += 1
    finally:
        src.close()

    eval_ms = (time.perf_counter() - t_eval0) * 1000.0
    gt_segments = load_watch_annotations(annotations_path) if annotations_path is not None else []
    gt_provided = annotations_path is not None

    tp = 0
    fp = 0
    fn = 0
    latencies_s: List[float] = []
    matched_gt: set[int] = set()
    if gt_provided:
        for det in detected_events:
            d_t = float(det["timestamp_s"])
            d_cue = str(det["cue"])
            hit_idx = None
            for idx_g, seg in enumerate(gt_segments):
                if seg.label == d_cue and (seg.start_s - 0.5) <= d_t <= (seg.end_s + 1.5):
                    hit_idx = idx_g
                    break
            if hit_idx is not None:
                if hit_idx not in matched_gt:
                    matched_gt.add(hit_idx)
                    tp += 1
                    latencies_s.append(round(max(0.0, d_t - gt_segments[hit_idx].start_s), 3))
            else:
                fp += 1
        fn = len(gt_segments) - len(matched_gt)

    precision = round(tp / float(tp + fp), 4) if (gt_provided and (tp + fp) > 0) else None
    recall = round(tp / float(tp + fn), 4) if (gt_provided and (tp + fn) > 0) else None
    mean_latency_s = round(sum(latencies_s) / float(len(latencies_s)), 3) if latencies_s else None

    sup_snap = supervisor.snapshot()
    return {
        "scope": "RECORDED_VIDEO_EVALUATION_NON_CLINICAL",
        "disclaimer": "Experimental heuristic evaluation only — NOT clinical fall or seizure diagnosis.",
        "video_path": str(video_path),
        "frames_processed": frame_idx,
        "video_fps": round(fps, 2),
        "ground_truth_provided": gt_provided,
        "ground_truth_segment_count": len(gt_segments) if gt_provided else None,
        "detected_event_count": len(detected_events),
        "detected_events": detected_events[:50],
        "true_positives": tp if gt_provided else None,
        "false_positives": fp if gt_provided else None,
        "false_negatives": fn if gt_provided else None,
        "precision": precision,
        "recall": recall,
        "detection_latencies_s": latencies_s if gt_provided else None,
        "mean_detection_latency_s": mean_latency_s,
        "supervisor_state": sup_snap["state"],
        "mobility_locked": sup_snap["mobility_locked"],
        "care_posts_sent": care_posts,
        "evaluation_runtime_ms": round(eval_ms, 2),
    }
