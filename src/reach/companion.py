"""ARGUS Companion virtual patient interface, event integration, multi-camera fusion, and disabled ESP32 contract."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
import math
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2

from src.camera.display import fit_canvas_text
from src.ui import brand
from src.ui.brand import bgr
import numpy as np

from src.reach.events import (
    ARGUS_COMPANION,
    ModuleHealthRegistry,
    ModuleHealthStatus,
    ReachErrorCode,
    ReachEvent,
    utc_now_iso,
)
from src.reach.speech import SpeechQueueService, format_spoken_request
from src.reach.watch import WatchCueLabel, WatchObservation


class CompanionExpression(str, Enum):
    """Virtual patient companion visual expression and operational states."""

    IDLE = "IDLE"
    CONNECTING = "CONNECTING"
    LISTENING = "LISTENING"
    REQUEST_RECEIVED = "REQUEST_RECEIVED"
    SPEAKING = "SPEAKING"
    CAREGIVER_REPLY_RECEIVED = "CAREGIVER_REPLY_RECEIVED"
    REMINDER = "REMINDER"
    ALERT = "ALERT"
    OFFLINE = "OFFLINE"
    PRIVACY_MODE = "PRIVACY_MODE"
    RESTING = "RESTING"


COMPANION_DEMO_CONTROLS: Tuple[Tuple[str, str, str], ...] = (
    ("1", "Idle", "IDLE"),
    ("2", "Connect", "CONNECTING"),
    ("3", "Listen", "LISTENING"),
    ("4", "Request", "REQUEST_RECEIVED"),
    ("5", "Speak", "SPEAKING"),
    ("6", "Reply", "CAREGIVER_REPLY_RECEIVED"),
    ("7", "Remind", "REMINDER"),
    ("8", "Alert", "ALERT"),
    ("9", "Privacy", "PRIVACY_MODE"),
    ("0", "Offline", "OFFLINE"),
)


@dataclass(frozen=True)
class ESP32CompanionContract:
    """Future ESP32-based companion hardware interface (strictly disabled in software-only mode)."""

    node_id: str = "argus-p1-companion-esp32"
    physical_hardware_enabled: bool = False
    supports_oled_display: bool = True
    supports_speaker_dac: bool = True
    supports_pan_tilt_servo: bool = False
    supports_esp32_cam: bool = False
    max_servo_speed_dps: float = 0.0
    serial_or_mqtt_topic: str = "argus/p1/companion"

    def send_hardware_frame(self, expression: CompanionExpression, message: str) -> Tuple[bool, str]:
        if not self.physical_hardware_enabled:
            return False, ReachErrorCode.HARDWARE_DISABLED.value
        return True, "dispatched"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CaregiverReminder:
    """Gentle routine prompt queued by caregiver or local schedule (no medical dosage advice)."""

    reminder_id: str
    title: str
    spoken_text: str
    kind: str = "general"  # water | medicine | check_in | general
    interval_min: int = 60
    due_utc: str = field(default_factory=utc_now_iso)
    delivered: bool = False
    language: str = "en"


class MultiCameraWatchFusion:
    """Fuses observations from primary (room/chair) and secondary (companion) cameras safely.

    Safety rule: An urgent observation from EITHER camera immediately triggers caregiver alerting;
    an urgent cue is NEVER suppressed merely because the second camera did not observe it.
    """

    URGENT_CUES = frozenset(
        {
            WatchCueLabel.POSSIBLE_FALL,
            WatchCueLabel.POSSIBLE_SEIZURE,
            WatchCueLabel.NO_RESPONSE,
        }
    )

    def fuse(
        self,
        primary: Optional[WatchObservation],
        secondary: Optional[WatchObservation],
    ) -> WatchObservation:
        candidates = [obs for obs in (primary, secondary) if obs is not None]
        if not candidates:
            return WatchObservation(
                cue=WatchCueLabel.CAMERA_OFFLINE,
                confidence=1.0,
                camera_available=False,
                simulated=True,
                backend_name="multi_cam_fusion",
                detail="All Watch camera streams unavailable",
            )
        urgent = [obs for obs in candidates if obs.cue in self.URGENT_CUES]
        if urgent:
            top = max(urgent, key=lambda o: o.confidence)
            return WatchObservation(
                cue=top.cue,
                confidence=top.confidence,
                camera_available=any(o.camera_available for o in candidates),
                camera_obstructed=all(o.camera_obstructed for o in candidates),
                simulated=any(o.simulated for o in candidates),
                recorded=any(o.recorded for o in candidates),
                source_type=f"fused({top.source_type})",
                backend_name="multi_cam_fusion",
                detail=f"Single-camera urgent pass-through from {top.source_type}: {top.detail}",
                motion_score=max(o.motion_score for o in candidates),
                tracking_available=any(o.tracking_available for o in candidates),
            )
        health_issues = [obs for obs in candidates if obs.cue in (WatchCueLabel.CAMERA_BLOCKED, WatchCueLabel.CAMERA_OFFLINE)]
        if len(health_issues) == len(candidates):
            return health_issues[0]
        clear = [obs for obs in candidates if obs.cue == WatchCueLabel.NONE]
        if clear:
            return clear[0]
        return candidates[0]


class VirtualCompanionController:
    """Patient-friendly virtual companion managing expressions, ARGUS event sync, reminders & privacy."""

    can_control_mobility: bool = False

    def __init__(
        self,
        *,
        speech_service: Optional[SpeechQueueService] = None,
        health_registry: Optional[ModuleHealthRegistry] = None,
        hardware_contract: Optional[ESP32CompanionContract] = None,
        language: str = "en",
    ) -> None:
        self.expression: CompanionExpression = CompanionExpression.IDLE
        self.speech_service = speech_service
        self.health_registry = health_registry or ModuleHealthRegistry()
        self.hardware_contract = hardware_contract or ESP32CompanionContract(physical_hardware_enabled=False)
        self.language: str = "hi" if str(language).lower().startswith("hi") else "en"
        self.current_message: str = "ARGUS Companion ready."
        self.privacy_mode: bool = False
        self.connected: bool = True
        self.connection_detail: str = "Ready"
        self.heartbeat_age_s: Optional[float] = None
        self.reconnect_attempts: int = 0
        self.auth_required: bool = False
        self.demo_mode: bool = False
        self.reminders: List[CaregiverReminder] = []
        self.history: List[Dict[str, Any]] = []
        self._last_speak_s: float = -1e9
        self._last_state_change_s: float = time.monotonic()
        self._seen_event_ids: Deque[str] = deque(maxlen=256)
        self._seen_event_set: set[str] = set()
        self._last_synced_req_id: Optional[str] = None
        self._last_synced_ack_id: Optional[str] = None
        self._last_synced_reply_id: Optional[str] = None
        self._session_id: Optional[str] = None
        self._reminder_deadlines: Dict[str, float] = {}
        self.health_registry.update(
            ARGUS_COMPANION,
            ModuleHealthStatus.OK,
            detail="Virtual companion active (ESP32 physical node disabled)",
        )

    def _mark_event_seen(self, event_id: Optional[str]) -> bool:
        """Return True if event_id is new (or None); False if duplicate already processed."""
        if not event_id:
            return True
        k = str(event_id)
        if k in self._seen_event_set:
            return False
        if len(self._seen_event_ids) == self._seen_event_ids.maxlen:
            old = self._seen_event_ids.popleft()
            self._seen_event_set.discard(old)
        self._seen_event_ids.append(k)
        self._seen_event_set.add(k)
        return True

    def set_privacy_mode(self, enabled: bool) -> bool:
        self.privacy_mode = bool(enabled)
        self.demo_mode = False
        if self.privacy_mode:
            self.expression = CompanionExpression.PRIVACY_MODE
            self.current_message = "Privacy mode active. Companion paused."
            self.health_registry.update(ARGUS_COMPANION, ModuleHealthStatus.OK, detail="Privacy mode active")
        else:
            self.expression = CompanionExpression.IDLE
            self.current_message = "ARGUS Companion ready."
            self.health_registry.update(ARGUS_COMPANION, ModuleHealthStatus.OK, detail="Virtual companion active")
        return self.privacy_mode

    def set_connecting(self, detail: str = "Connecting to ARGUS Care...") -> None:
        self.connected = False
        self.auth_required = False
        self.connection_detail = str(detail)
        if not self.privacy_mode:
            self.expression = CompanionExpression.CONNECTING
            self.current_message = self.connection_detail

    def set_offline(self, detail: str, *, auth_required: bool = False, reconnect_attempts: int = 0) -> None:
        self.connected = False
        self.auth_required = bool(auth_required)
        self.reconnect_attempts = int(reconnect_attempts)
        self.connection_detail = str(detail)
        if not self.privacy_mode:
            self.expression = CompanionExpression.OFFLINE
            self.current_message = self.connection_detail

    def trigger_demo_state(self, state_name: str, *, now_s: Optional[float] = None) -> CompanionExpression:
        """Explicitly preview any Companion state cleanly labelled [SIMULATED DEMO]."""
        now = time.monotonic() if now_s is None else float(now_s)
        key = str(state_name).strip().upper()
        self.demo_mode = True
        self._last_state_change_s = now
        if key == "PRIVACY_MODE" or key == "PRIVACY":
            self.privacy_mode = True
            self.expression = CompanionExpression.PRIVACY_MODE
            self.current_message = "[SIMULATED DEMO] Privacy mode paused."
            return self.expression
        self.privacy_mode = False
        if key == "OFFLINE":
            self.expression = CompanionExpression.OFFLINE
            self.current_message = "[SIMULATED DEMO] Care link offline (simulated)."
        elif key == "CONNECTING":
            self.expression = CompanionExpression.CONNECTING
            self.current_message = "[SIMULATED DEMO] Reconnecting to Care..."
        elif key == "LISTENING":
            self.expression = CompanionExpression.LISTENING
            self.current_message = "[SIMULATED DEMO] Listening for patient request..."
        elif key == "REQUEST_RECEIVED":
            self.expression = CompanionExpression.REQUEST_RECEIVED
            self.current_message = "[SIMULATED DEMO] Request sent: Water."
        elif key == "SPEAKING":
            self._last_speak_s = now
            self.expression = CompanionExpression.SPEAKING
            self.current_message = "[SIMULATED DEMO] Speaking patient cue."
        elif key == "CAREGIVER_REPLY_RECEIVED":
            self._last_speak_s = now
            self.expression = CompanionExpression.CAREGIVER_REPLY_RECEIVED
            self.current_message = "[SIMULATED DEMO] Caregiver reply: Someone is coming."
        elif key == "REMINDER":
            self.expression = CompanionExpression.REMINDER
            self.current_message = "[SIMULATED DEMO] Gentle reminder: hydration check-in."
        elif key == "ALERT":
            self.expression = CompanionExpression.ALERT
            self.current_message = "[SIMULATED DEMO] Urgent alert sent to caregiver."
        elif key == "RESTING":
            self.expression = CompanionExpression.RESTING
            self.current_message = "[SIMULATED DEMO] Rest Eyes calm standby."
        else:
            self.expression = CompanionExpression.IDLE
            self.current_message = "[SIMULATED DEMO] Companion calm & ready."
        return self.expression

    def set_listening(self) -> None:
        if not self.privacy_mode and self.connected:
            self.demo_mode = False
            self.expression = CompanionExpression.LISTENING
            self.current_message = "Listening for your request..."

    def sync_from_state(
        self,
        *,
        rest_eyes: bool = False,
        urgent_alert: bool = False,
        connected: Optional[bool] = None,
        now_s: Optional[float] = None,
    ) -> CompanionExpression:
        now = time.monotonic() if now_s is None else float(now_s)
        if connected is not None:
            self.connected = bool(connected)
        if self.demo_mode and (now - self._last_state_change_s) < 5.0:
            return self.expression
        self.demo_mode = False
        if self.privacy_mode:
            self.expression = CompanionExpression.PRIVACY_MODE
        elif not self.connected:
            if self.expression != CompanionExpression.CONNECTING:
                self.expression = CompanionExpression.OFFLINE
        elif urgent_alert:
            self.expression = CompanionExpression.ALERT
        elif rest_eyes:
            self.expression = CompanionExpression.RESTING
        elif self.expression in (
            CompanionExpression.REQUEST_RECEIVED,
            CompanionExpression.CAREGIVER_REPLY_RECEIVED,
            CompanionExpression.REMINDER,
        ) and (now - self._last_state_change_s) < 3.5:
            pass
        elif (now - self._last_speak_s) < 2.0:
            self.expression = CompanionExpression.SPEAKING
        else:
            self.expression = CompanionExpression.IDLE
        return self.expression

    def announce(
        self,
        text: str,
        *,
        language: Optional[str] = None,
        urgent: bool = False,
        event_id: Optional[str] = None,
        expression: Optional[CompanionExpression] = None,
        now_s: Optional[float] = None,
    ) -> bool:
        if self.privacy_mode:
            return False
        if not self._mark_event_seen(event_id):
            return False
        now = time.monotonic() if now_s is None else float(now_s)
        lang = ("hi" if str(language).lower().startswith("hi") else "en") if language else self.language
        self.current_message = str(text)[:120]
        self._last_speak_s = now
        self._last_state_change_s = now
        self.expression = expression or (CompanionExpression.ALERT if urgent else CompanionExpression.SPEAKING)
        if self.speech_service is not None:
            self.speech_service.enqueue(self.current_message, language=lang, force=urgent, event_id=event_id)
        self.history.append(
            {
                "timestamp_utc": utc_now_iso(),
                "event_id": event_id,
                "expression": self.expression.value,
                "message": self.current_message,
                "urgent": bool(urgent),
            }
        )
        if len(self.history) > 100:
            self.history = self.history[-100:]
        return True

    def handle_event(self, event: ReachEvent, *, now_s: Optional[float] = None) -> CompanionExpression:
        """React to typed ARGUS Reach events with duplicate suppression and safety checks."""
        et = str(event.event_type).upper()
        payload = event.payload or {}
        if et == "PRIVACY_MODE":
            self.set_privacy_mode(bool(payload.get("enabled", True)))
            return self.expression
        if et == "DEVICE_OFFLINE":
            self.connected = False
            self.expression = CompanionExpression.OFFLINE
            self.current_message = "Care link offline. Reconnecting..."
            return self.expression
        if et == "DEVICE_ONLINE":
            self.connected = True
            self.sync_from_state(connected=True, now_s=now_s)
            return self.expression
        if self.privacy_mode:
            return self.expression
        if et == "REQUEST_CREATED":
            req_type = str(payload.get("request_type", "Help"))
            phrase = format_spoken_request(req_type, language=self.language)
            self.announce(phrase, event_id=event.event_id, expression=CompanionExpression.REQUEST_RECEIVED, now_s=now_s)
        elif et in ("REQUEST_ACKNOWLEDGED", "CAREGIVER_REPLY"):
            msg = str(payload.get("message") or ("Someone is coming" if self.language == "en" else "मदद आ रही है"))
            self.announce(msg, event_id=event.event_id, expression=CompanionExpression.CAREGIVER_REPLY_RECEIVED, now_s=now_s)
        elif et == "REMINDER_DUE":
            title = str(payload.get("title", "Reminder"))
            spoken = str(payload.get("spoken_text") or f"Gentle reminder: {title}")
            self.announce(spoken, event_id=event.event_id, expression=CompanionExpression.REMINDER, now_s=now_s)
        elif et == "URGENT_ALERT_CREATED":
            atype = str(payload.get("safety_type", "Urgent alert"))
            self.announce(f"Caregiver notified: {atype}", urgent=True, event_id=event.event_id, expression=CompanionExpression.ALERT, now_s=now_s)
        elif et == "URGENT_ALERT_RESOLVED":
            if self._mark_event_seen(event.event_id):
                self.current_message = "Alert resolved. You are safe."
                self.expression = CompanionExpression.IDLE
        return self.expression

    def sync_from_store_snapshot(self, snap: Dict[str, Any], *, now_s: Optional[float] = None) -> CompanionExpression:
        """Synchronize companion state cleanly from LocalIoTStateStore.snapshot() without replaying stale history."""
        conn_info = snap.get("connection", {}) if isinstance(snap.get("connection"), dict) else {}
        conn = bool(conn_info.get("connected", True))
        hb_raw = conn_info.get("heartbeat_age_s")
        self.heartbeat_age_s = float(hb_raw) if hb_raw is not None else None
        self.auth_required = False
        self.reconnect_attempts = 0
        self.connection_detail = str(conn_info.get("reason", "connected" if conn else "awaiting_heartbeat"))
        self.demo_mode = False
        sup = snap.get("safety_supervisor", {})
        urgent_active = int(sup.get("active_urgent_count", 0)) > 0
        rest_eyes = bool(snap.get("communication_mode", {}).get("rest_eyes_mode", False))
        now = time.monotonic() if now_s is None else now_s
        session_id = snap.get("session", {}).get("id")
        changed = session_id is not None and session_id != self._session_id and (
            self._session_id is not None or self._last_synced_req_id is None
        )
        if session_id is not None:
            self._session_id = session_id
        if changed:
            self._last_synced_req_id = None
            self._last_synced_reply_id = None
            self._last_synced_ack_id = (snap.get("latest_request") or {}).get("request_id")
            self._reminder_deadlines.clear()
            self.current_message = "ARGUS Companion ready."
            self.expression = CompanionExpression.IDLE
            self._last_speak_s = -1e9

        lr = snap.get("latest_request")
        if isinstance(lr, dict) and lr.get("request_id"):
            rid = str(lr["request_id"])
            if self._last_synced_req_id is None:
                # Baseline existing latest request on initial connect without speaking stale history
                self._last_synced_req_id = rid
            elif rid != self._last_synced_req_id and lr.get("status") == "PENDING":
                self._last_synced_req_id = rid
                self.announce(
                    format_spoken_request(str(lr.get("request_type", "")), language=self.language),
                    event_id=f"comp_req_{rid}",
                    expression=CompanionExpression.REQUEST_RECEIVED,
                    now_s=now_s,
                )
            if lr.get("status") == "ACKNOWLEDGED" and rid != self._last_synced_ack_id:
                self._last_synced_ack_id = rid
                self.announce(
                    "Someone is coming" if self.language == "en" else "मदद आ रही है",
                    event_id=f"comp_ack_{rid}",
                    expression=CompanionExpression.CAREGIVER_REPLY_RECEIVED,
                    now_s=now_s,
                )
        elif self._last_synced_req_id is None:
            self._last_synced_req_id = "__NONE__"

        replies = snap.get("caregiver_replies") or [snap.get("latest_caregiver_reply")]
        replies = [r for r in replies if isinstance(r, dict) and r.get("reply_id")]
        if self._last_synced_reply_id is not None:
            cursor = next((i + 1 for i, r in enumerate(replies) if r["reply_id"] == self._last_synced_reply_id), 0)
            for reply in replies[cursor:]:
                self.announce(
                    str(reply["message"]), event_id=f"comp_rep_{reply['reply_id']}",
                    expression=CompanionExpression.CAREGIVER_REPLY_RECEIVED, now_s=now_s,
                )
        self._last_synced_reply_id = replies[-1]["reply_id"] if replies else "__NONE__"
        self._sync_session_reminders(snap.get("reminders", []), now, conn and not urgent_active and not rest_eyes)

        return self.sync_from_state(rest_eyes=rest_eyes, urgent_alert=urgent_active, connected=conn, now_s=now_s)

    def _sync_session_reminders(self, reminders: List[Dict[str, Any]], now: float, available: bool) -> None:
        active_ids = {item["reminder_id"] for item in reminders if item.get("enabled") and item.get("reminder_id")}
        self._reminder_deadlines = {k: v for k, v in self._reminder_deadlines.items() if k in active_ids}
        for item in reminders:
            key = item.get("reminder_id")
            if key not in active_ids:
                continue
            seconds = max(5, int(item["interval_min"])) * 60
            deadline = self._reminder_deadlines.setdefault(key, now + seconds)
            if now < deadline:
                continue
            self._reminder_deadlines[key] = now + seconds
            if available and not self.privacy_mode:
                language = item.get("language", self.language)
                label = "याद दिलाना" if language == "hi" else "Reminder"
                self.announce(f"{label}: {item['title']}", language=language,
                              expression=CompanionExpression.REMINDER, now_s=now)

    def schedule_reminder(
        self,
        reminder_id: str,
        title: str,
        spoken_text: str,
        *,
        kind: str = "general",
        interval_min: int = 60,
        language: str = "en",
    ) -> CaregiverReminder:
        """Schedule water/medicine/check-in cue (never recommends or modifies dosages)."""
        rem = CaregiverReminder(
            reminder_id=reminder_id,
            title=title,
            spoken_text=spoken_text,
            kind=kind,
            interval_min=max(5, int(interval_min)),
            language=language,
        )
        self.reminders.append(rem)
        return rem

    def deliver_next_reminder(self) -> Optional[CaregiverReminder]:
        if self.privacy_mode:
            return None
        for rem in self.reminders:
            if not rem.delivered:
                rem.delivered = True
                self.announce(
                    rem.spoken_text,
                    language=rem.language,
                    urgent=False,
                    event_id=f"rem_{rem.reminder_id}",
                    expression=CompanionExpression.REMINDER,
                )
                return rem
        return None


def companion_demo_button_rects(width: int = 800, height: int = 480) -> List[Tuple[str, str, str, int, int, int, int]]:
    """Return clickable demo state button rectangles [(key, label, state_name, x1, y1, x2, y2), ...]."""
    n = len(COMPANION_DEMO_CONTROLS)
    mx = 16
    gap = 6
    columns = n if width >= 900 else (n + 1) // 2
    rows = (n + columns - 1) // columns
    bw = (width - 2 * mx - (columns - 1) * gap) // columns
    row_height = 34
    top = height - 34 - rows * (row_height + gap)
    out: List[Tuple[str, str, str, int, int, int, int]] = []
    for i, (k_txt, lbl, st_name) in enumerate(COMPANION_DEMO_CONTROLS):
        row, col = divmod(i, columns)
        x1 = mx + col * (bw + gap)
        y1 = top + row * (row_height + gap)
        out.append((k_txt, lbl, st_name, x1, y1, x1 + bw, y1 + row_height))
    return out


def render_companion_window(
    companion: VirtualCompanionController,
    *,
    width: int = 800,
    height: int = 480,
    phase_s: float = 0.0,
    reduced_motion: bool = False,
    standalone: bool = False,
    simulated_preview: bool = False,
) -> np.ndarray:
    """Render connection, expression and rehearsal controls without remote robotics."""
    colors = {
        CompanionExpression.CONNECTING: brand.WARNING,
        CompanionExpression.LISTENING: brand.LIME,
        CompanionExpression.SPEAKING: brand.LIME,
        CompanionExpression.CAREGIVER_REPLY_RECEIVED: brand.SUCCESS,
        CompanionExpression.REQUEST_RECEIVED: brand.SUCCESS,
        CompanionExpression.REMINDER: brand.WARNING,
        CompanionExpression.ALERT: brand.DANGER,
        CompanionExpression.OFFLINE: brand.MUTED,
        CompanionExpression.PRIVACY_MODE: brand.MUTED,
        CompanionExpression.RESTING: brand.MUTED,
    }
    accent = bgr(colors.get(companion.expression, brand.PURPLE_LIGHT))
    if reduced_motion:
        phase_s = 0.5
    canvas = np.full((height, width, 3), bgr(brand.GRAPHITE), dtype=np.uint8)

    cx, cy = width // 2, int(height * 0.36)
    eye_dx = max(70, int(width * 0.14))
    eye_y = cy - int(height * 0.06)

    # Subtle animated blink every ~4.5 seconds
    blink_phase = float(phase_s) % 4.5
    is_natural_blink = (0.0 <= blink_phase <= 0.14) and companion.expression in (
        CompanionExpression.IDLE,
        CompanionExpression.LISTENING,
        CompanionExpression.SPEAKING,
    )

    if companion.expression in (CompanionExpression.PRIVACY_MODE, CompanionExpression.RESTING) or is_natural_blink:
        for sx in (-eye_dx, eye_dx):
            cv2.ellipse(canvas, (cx + sx, eye_y), (34, 14), 0, 0, 180, accent, 5, cv2.LINE_AA)
        cv2.line(canvas, (cx - 28, cy + 44), (cx + 28, cy + 44), accent, 4, cv2.LINE_AA)
    elif companion.expression == CompanionExpression.CONNECTING:
        arc_start = int(round((phase_s * 180.0) % 360.0))
        for sx in (-eye_dx, eye_dx):
            cv2.circle(canvas, (cx + sx, eye_y), 24, (55, 85, 115), 3, cv2.LINE_AA)
            cv2.ellipse(canvas, (cx + sx, eye_y), (24, 24), arc_start, 0, 140, accent, 5, cv2.LINE_AA)
        cv2.line(canvas, (cx - 26, cy + 46), (cx + 26, cy + 46), accent, 3, cv2.LINE_AA)
    elif companion.expression == CompanionExpression.OFFLINE:
        for sx in (-eye_dx, eye_dx):
            cv2.ellipse(canvas, (cx + sx, eye_y), (26, 8), 0, 0, 360, accent, 3, cv2.LINE_AA)
        cv2.line(canvas, (cx - 28, cy + 46), (cx + 28, cy + 46), accent, 3, cv2.LINE_AA)
    else:
        eye_r = 28 if companion.expression != CompanionExpression.ALERT else 32
        pupil_dx = int(round(4.0 * math.sin(phase_s * 1.4)))
        for sx in (-eye_dx, eye_dx):
            cv2.circle(canvas, (cx + sx, eye_y), eye_r, accent, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx + sx - 7 + pupil_dx, eye_y - 7), 8, (255, 255, 255), -1, cv2.LINE_AA)
        if companion.expression in (CompanionExpression.SPEAKING, CompanionExpression.CAREGIVER_REPLY_RECEIVED):
            open_h = max(6, int(round(14 + 8 * math.sin(phase_s * 8.0))))
            cv2.ellipse(canvas, (cx, cy + 44), (38, open_h), 0, 0, 360, accent, 4, cv2.LINE_AA)
        elif companion.expression == CompanionExpression.ALERT:
            cv2.circle(canvas, (cx, cy + 48), 18, (180, 220, 255), 5, cv2.LINE_AA)
        else:
            cv2.ellipse(canvas, (cx, cy + 36), (42, 22), 0, 15, 165, accent, 5, cv2.LINE_AA)

    # Identity, source, and current expression are distinct from the face itself.
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(canvas, (0, 0), (width, 48), (0, 0, 0), -1)
    cv2.line(canvas, (0, 48), (width, 48), bgr(brand.LINE), 1)
    logo = brand.native_lockup(124)
    if logo is not None and width > 300:
        canvas[5:5 + logo.shape[0], 12:12 + logo.shape[1]] = logo
    else:
        cv2.putText(canvas, "ARGUS", (12, 29), font, 0.62, bgr(brand.TEXT), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Companion", (148, 29), font, 0.60, bgr(brand.TEXT), 1, cv2.LINE_AA)

    if companion.demo_mode or simulated_preview:
        link = "SIMULATED DEMO"
    elif standalone:
        link = "STANDALONE"
    elif companion.auth_required:
        link = "CARE AUTH REQUIRED"
    elif companion.connected:
        link = "CARE CONNECTED"
    else:
        link = "CARE " + ("CONNECTING" if companion.expression == CompanionExpression.CONNECTING else "OFFLINE")
    speech = "Speech off"
    if companion.speech_service is not None:
        backend = companion.speech_service.backend_status
        speech = "Speech muted" if companion.speech_service.muted else (
            f"Speech: {backend.backend_name}" if backend and backend.available else "Text feedback"
        )
    heartbeat = f" | HB {companion.heartbeat_age_s:.1f}s" if companion.heartbeat_age_s is not None else ""
    state_line = f"{link}{heartbeat}  |  {speech}"
    cv2.putText(canvas, fit_canvas_text(state_line, width - 32, font_scale=0.53),
                (16, 72), font, 0.53, accent, 1, cv2.LINE_AA)

    controls = companion_demo_button_rects(width, height)
    control_top = controls[0][4]
    state = companion.expression.value.replace("_", " ").title()
    title_width = cv2.getTextSize(state, font, 0.82, 2)[0][0]
    cv2.putText(canvas, state, (max(16, (width - title_width) // 2), control_top - 68),
                font, 0.82, accent, 2, cv2.LINE_AA)
    message = fit_canvas_text(companion.current_message, width - 32, font_scale=0.49)
    msg_width = cv2.getTextSize(message, font, 0.49, 1)[0][0]
    cv2.putText(canvas, message, (max(16, (width - msg_width) // 2), control_top - 43),
                font, 0.49, bgr(brand.TEXT), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Simulated expressions", (16, control_top - 10),
                font, 0.46, bgr(brand.MUTED), 1, cv2.LINE_AA)

    for key, label, state_name, x1, y1, x2, y2 in controls:
        active = companion.demo_mode and companion.expression.value == state_name
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr(brand.SELECTED if active else brand.SURFACE), -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr(brand.PURPLE_LIGHT if active else brand.CONTROL_LINE), 1)
        caption = fit_canvas_text(f"{key}  {label}", x2 - x1 - 12, font_scale=0.41)
        cv2.putText(canvas, caption, (x1 + 6, y2 - 10), font, 0.41, bgr(brand.TEXT), 1, cv2.LINE_AA)
    foot = "Virtual only  |  Physical motor: STOP  |  [P] Privacy  [R] Reminder  [Q] Exit"
    cv2.putText(canvas, fit_canvas_text(foot, width - 32, font_scale=0.43), (16, height - 13),
                font, 0.43, bgr(brand.MUTED), 1, cv2.LINE_AA)
    return canvas


def render_companion_badge(
    canvas: np.ndarray,
    companion: VirtualCompanionController,
    *,
    top_left: Tuple[int, int] = (16, 48),
) -> None:
    """Draw compact virtual companion status face and prompt onto an existing OpenCV frame."""
    h, w = canvas.shape[:2]
    x0, y0 = int(top_left[0]), int(top_left[1])
    bw, bh = 250, 58
    if x0 + bw >= w or y0 + bh >= h:
        return
    col_map = {
        CompanionExpression.IDLE: (28, 72, 115),
        CompanionExpression.LISTENING: (25, 115, 145),
        CompanionExpression.REQUEST_RECEIVED: (25, 125, 115),
        CompanionExpression.SPEAKING: (22, 130, 82),
        CompanionExpression.CAREGIVER_REPLY_RECEIVED: (22, 135, 92),
        CompanionExpression.REMINDER: (110, 85, 22),
        CompanionExpression.ALERT: (30, 35, 175),
        CompanionExpression.OFFLINE: (55, 55, 62),
        CompanionExpression.PRIVACY_MODE: (38, 42, 54),
        CompanionExpression.RESTING: (48, 52, 70),
    }
    bg = col_map.get(companion.expression, (28, 72, 115))
    cv2.rectangle(canvas, (x0, y0), (x0 + bw, y0 + bh), bg, -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + bw, y0 + bh), (200, 235, 255), 2)
    cx, cy = x0 + 26, y0 + bh // 2
    cv2.circle(canvas, (cx, cy), 16, (235, 248, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx - 5, cy - 4), 2, (255, 255, 255), -1)
    cv2.circle(canvas, (cx + 5, cy - 4), 2, (255, 255, 255), -1)
    if companion.expression == CompanionExpression.ALERT:
        cv2.circle(canvas, (cx, cy + 5), 4, (180, 220, 255), 2)
    elif companion.expression == CompanionExpression.SPEAKING:
        cv2.ellipse(canvas, (cx, cy + 4), (7, 4), 0, 0, 180, (255, 255, 255), 2)
    else:
        cv2.line(canvas, (cx - 5, cy + 5), (cx + 5, cy + 5), (255, 255, 255), 2)
    cv2.putText(canvas, f"COMPANION: {companion.expression.value[:12]}", (x0 + 52, y0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, companion.current_message[:26], (x0 + 52, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 240, 255), 1, cv2.LINE_AA)
