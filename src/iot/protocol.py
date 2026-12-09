"""Local IoT telemetry, heartbeat, and caregiver event protocol (no images/landmarks/motors)."""

from collections import deque
from contextlib import closing
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from src.iot.sessions import clear_demo_archives, demo_archives, prepare_session
from src.reach.events import (
    ARGUS_CARE,
    ARGUS_LINK,
    EventSeverity,
    ModuleHealthRegistry,
    ModuleHealthStatus,
    SafetyEventRecord,
    SafetyEventState,
    SafetyEventType,
)
from src.reach.supervisor import FIRST_AID_MEDICAL_DISCLAIMER, SafetyEventSupervisor

SUPPORTED_CAREGIVER_REQUESTS: Tuple[str, ...] = (
    "Water",
    "Meal",
    "Washroom",
    "Medicine request",
    "Assistance",
    "Repositioning",
    "Emergency help",
    "Food",
)

EXTENDED_CAREGIVER_REQUESTS: Tuple[str, ...] = (
    "Help",
    "Pain",
    "Water",
    "Food",
    "Toilet",
    "Medicine",
    "Yes",
    "No",
    "Family",
    # Preserved P14 aliases for full backward compatibility
    "Meal",
    "Washroom",
    "Medicine request",
    "Assistance",
    "Repositioning",
    "Emergency help",
)

HIGH_PRIORITY_REQUESTS = frozenset({"Emergency help", "Pain", "Assistance", "Help"})

CAREGIVER_REPLY_PRESETS: Tuple[str, ...] = (
    "Someone is coming",
    "Please wait",
    "Request received",
    "Request completed",
)

CANONICAL_REQUEST_SCHEMA: Dict[str, Dict[str, Any]] = {
    "Help": {"label_en": "Help", "label_hi": "मदद (Madad)", "priority": "HIGH", "urgent": True},
    "Pain": {"label_en": "Pain", "label_hi": "दर्द (Dard)", "priority": "HIGH", "urgent": True},
    "Water": {"label_en": "Water", "label_hi": "पानी (Pani)", "priority": "NORMAL", "urgent": False},
    "Food": {"label_en": "Food", "label_hi": "भोजन (Bhojan)", "priority": "NORMAL", "urgent": False},
    "Toilet": {"label_en": "Toilet", "label_hi": "शौचालय (Shauchalay)", "priority": "NORMAL", "urgent": False},
    "Medicine": {"label_en": "Medicine", "label_hi": "दवा (Dava)", "priority": "NORMAL", "urgent": False},
    "Yes": {"label_en": "Yes", "label_hi": "हाँ (Haan)", "priority": "NORMAL", "urgent": False},
    "No": {"label_en": "No", "label_hi": "नहीं (Nahi)", "priority": "NORMAL", "urgent": False},
    "Family": {"label_en": "Family", "label_hi": "परिवार (Parivar)", "priority": "NORMAL", "urgent": False},
    "Repositioning": {"label_en": "Repositioning", "label_hi": "करवट (Karwat)", "priority": "NORMAL", "urgent": False},
}

REQUEST_ALIAS_MAP: Dict[str, str] = {
    "help": "Help",
    "assistance": "Help",
    "emergency help": "Help",
    "pain": "Pain",
    "water": "Water",
    "food": "Food",
    "meal": "Food",
    "toilet": "Toilet",
    "washroom": "Toilet",
    "medicine": "Medicine",
    "medicine request": "Medicine",
    "yes": "Yes",
    "no": "No",
    "family": "Family",
    "repositioning": "Repositioning",
}


def resolve_canonical_request_type(raw_request_type: str) -> Tuple[str, str]:
    """Return (canonical_type, preserved_display_type) for a supported request or alias."""
    raw_req = " ".join(str(raw_request_type).split())
    matched = next((r for r in EXTENDED_CAREGIVER_REQUESTS if r.lower() == raw_req.lower()), None)
    if matched is not None:
        canonical = REQUEST_ALIAS_MAP.get(matched.lower(), matched)
        return canonical, matched
    if raw_req.startswith("Custom:") and len(raw_req) > 7:
        cleaned = raw_req[:80]
        return cleaned, cleaned
    raise ValueError(f"Unsupported caregiver request type: {raw_request_type!r}")

PATIENT_COMMUNICATION_OPTIONS: Tuple[str, ...] = (
    "Water",
    "Meal",
    "Washroom",
    "Medicine request",
    "Assistance",
    "Repositioning",
    "Emergency help",
    "Cancel",
)

# Fields strictly forbidden in IoT telemetry payloads (privacy & safety boundary).
FORBIDDEN_TELEMETRY_KEYS = frozenset(
    {
        "image",
        "frame",
        "frame_data",
        "bgr_frame",
        "raw_landmarks",
        "face_landmarks",
        "hand_landmarks",
        "eye_geometry",
        "left_eye_px",
        "right_eye_px",
        "motor_pwm",
        "motor_target",
        "enable_motors",
    }
)


class RequestStatus(str, Enum):
    """Lifecycle states for a local caregiver communication request."""

    PENDING = "PENDING"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    RESOLVED = "RESOLVED"


@dataclass(frozen=True)
class TelemetryMessage:
    """Structured local JSON telemetry message (discrete labels + numeric metrics only)."""

    device_id: str
    seq: int
    timestamp_utc: str
    timestamp_s: float
    hand_gesture: str
    eye_state: str
    gaze_direction: str
    safety_state: str
    simulated_direction: str
    actual_motor_command: str = "STOP"
    fps: float = 0.0
    inference_latency_ms: float = 0.0
    capture_fps: float = 0.0
    frame_age_ms: Optional[float] = None
    app_mode: str = "COMMUNICATION"
    tracking_available: bool = False
    calibration_quality: str = "UNKNOWN"
    hand_model_ok: bool = False
    gaze_model_ok: bool = False
    gaze_backend: str = "geometric"
    tracking_quality: float = 0.0
    stable_gesture: str = "UNKNOWN"
    hand_confidence: float = 0.0
    proposed_command: str = "STOP"
    armed: bool = False
    emergency_stop: bool = False
    hand_tracking_available: bool = False
    safety_rejection_reason: str = ""
    active_hand_model: str = "NONE"

    def __post_init__(self) -> None:
        if self.actual_motor_command != "STOP":
            raise ValueError(
                f"IoT telemetry physical motor output must remain STOP, got {self.actual_motor_command!r}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CaregiverRequestRecord:
    """Tracked caregiver request with unique ID, canonical schema, bilingual labels, and lifecycle states."""

    request_id: str
    request_type: str
    source: str
    timestamp_utc: str
    created_monotonic_s: float
    status: RequestStatus = RequestStatus.PENDING
    acknowledged_by: Optional[str] = None
    acknowledged_utc: Optional[str] = None
    note: str = ""
    priority: str = "NORMAL"
    acknowledged_monotonic_s: Optional[float] = None
    canonical_type: str = ""
    patient_id: str = "p1"
    device_id: str = "nrl_argus_local"
    label_en: str = ""
    label_hi: str = ""
    delivery_state: str = "DELIVERED"
    acknowledgement_state: str = "PENDING"
    resolution_state: str = "OPEN"
    resolved_by: Optional[str] = None
    resolved_utc: Optional[str] = None
    caregiver_reply: Optional[str] = None
    caregiver_reply_utc: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.canonical_type:
            self.canonical_type = REQUEST_ALIAS_MAP.get(self.request_type.lower(), self.request_type)
        meta = CANONICAL_REQUEST_SCHEMA.get(self.canonical_type)
        if not self.label_en:
            self.label_en = meta["label_en"] if meta else self.request_type
        if not self.label_hi:
            self.label_hi = meta["label_hi"] if meta else self.request_type
        if self.status == RequestStatus.RESOLVED:
            self.resolution_state = "RESOLVED"
            if self.acknowledged_by:
                self.acknowledgement_state = "ACKNOWLEDGED"
        elif self.status == RequestStatus.ACKNOWLEDGED:
            self.acknowledgement_state = "ACKNOWLEDGED"

    @property
    def response_time_s(self) -> Optional[float]:
        if self.acknowledged_monotonic_s is None:
            return None
        return round(max(0.0, self.acknowledged_monotonic_s - self.created_monotonic_s), 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "request_type": self.request_type,
            "canonical_type": self.canonical_type,
            "patient_id": self.patient_id,
            "device_id": self.device_id,
            "label_en": self.label_en,
            "label_hi": self.label_hi,
            "source": self.source,
            "timestamp_utc": self.timestamp_utc,
            "status": self.status.value,
            "priority": self.priority,
            "delivery_state": self.delivery_state,
            "acknowledgement_state": self.acknowledgement_state,
            "resolution_state": self.resolution_state,
            "acknowledged_by": self.acknowledged_by,
            "acknowledged_utc": self.acknowledged_utc,
            "resolved_by": self.resolved_by,
            "resolved_utc": self.resolved_utc,
            "caregiver_reply": self.caregiver_reply,
            "caregiver_reply_utc": self.caregiver_reply_utc,
            "response_time_s": self.response_time_s,
            "note": self.note,
        }


def validate_no_forbidden_payload(payload: Dict[str, Any]) -> None:
    """Reject any payload attempting to transmit images, biometric landmarks, or motor commands."""
    for key in payload:
        if str(key).lower() in FORBIDDEN_TELEMETRY_KEYS:
            raise ValueError(f"Forbidden telemetry field rejected: {key!r}")


class LocalIoTStateStore:
    """Thread-safe store for heartbeats, telemetry, and SQLite-backed caregiver requests."""

    def __init__(
        self,
        *,
        heartbeat_timeout_s: float = 2.5,
        duplicate_window_s: float = 5.0,
        max_requests: int = 100,
        db_path: Optional[Path] = None,
        session_mode: str = "persistent",
        supervisor: Optional[SafetyEventSupervisor] = None,
        health_registry: Optional[ModuleHealthRegistry] = None,
        on_rest_eyes_resume: Optional[Callable[[str], None]] = None,
    ) -> None:
        import threading

        self._lock = threading.Lock()
        self.heartbeat_timeout_s = float(heartbeat_timeout_s)
        self.duplicate_window_s = float(duplicate_window_s)
        self.max_requests = int(max_requests)
        self.session_mode = session_mode
        self.db_path, self.session_id = prepare_session(Path(db_path) if db_path is not None else None, session_mode)
        self.session_started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.health_registry = health_registry or ModuleHealthRegistry()
        self._on_rest_eyes_resume = on_rest_eyes_resume
        self.rest_eyes_resume_requested: bool = False
        self.supervisor = supervisor or SafetyEventSupervisor(on_change_cb=self._persist_safety_event)
        if supervisor is not None and self.supervisor._on_change_cb is None:
            self.supervisor._on_change_cb = self._persist_safety_event

        self._last_heartbeat_s: Optional[float] = None
        self._last_heartbeat_utc: Optional[str] = None
        self._latest_telemetry = TelemetryMessage(
            device_id="nrl_argus_local",
            seq=0,
            timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            timestamp_s=0.0,
            hand_gesture="NO_HAND",
            eye_state="UNKNOWN",
            gaze_direction="UNKNOWN",
            safety_state="DISARMED",
            simulated_direction="STOP",
            actual_motor_command="STOP",
            fps=0.0,
            inference_latency_ms=0.0,
            app_mode="COMMUNICATION",
            tracking_available=False,
            calibration_quality="UNKNOWN",
            hand_model_ok=False,
            gaze_model_ok=False,
        )
        self._requests: List[CaregiverRequestRecord] = []
        self._seen_request_ids: set[str] = set()
        self._latest_reply: Optional[Dict[str, Any]] = None
        self._recent_replies: deque[Dict[str, Any]] = deque(maxlen=32)
        self._reminders: List[Dict[str, Any]] = []
        self._companion_status: Dict[str, Any] = {
            "expression": "IDLE",
            "message": "ARGUS Companion ready.",
            "hardware_enabled": False,
            "updated_utc": None,
        }
        self._communication_mode: Dict[str, Any] = {
            "layout_mode": "focus4",
            "rest_eyes_mode": False,
            "language": "en",
            "dwell_seconds": 1.5,
            "rest_eyes_resume_seq": 0,
        }
        self._camera_health: Dict[str, Any] = {
            "status": "UNKNOWN",
            "available": False,
            "detail": "awaiting_probe",
        }
        self._watch_status: Dict[str, Any] = {
            "cue": "UNAVAILABLE",
            "origin": "SIMULATED",
            "source_type": "simulated_stream",
            "camera_available": False,
            "tracking_available": False,
            "motion_score": 0.0,
            "confidence": 0.0,
            "model_version": "experimental_pose_heuristic_v1",
            "detail": "Experimental Watch not active",
        }
        if self.db_path is not None:
            self._init_sqlite()

    def close_demo_session(self) -> None:
        if self.session_mode == "demo" and self.db_path is not None:
            (self.db_path.parent / "closed").touch(exist_ok=True)

    def demo_archive_history(self) -> list[dict[str, str]]:
        return demo_archives(self.db_path, self.session_id) if self.session_mode == "demo" else []

    def clear_demo_history(self) -> int:
        if self.session_mode != "demo":
            raise ValueError("Demo history is accessible in demo mode only")
        return clear_demo_archives(self.db_path, self.session_id)

    def seed_demo_requests(self) -> None:
        if self.session_mode != "demo":
            raise ValueError("Simulated demo requests require demo mode")
        for request_type in ("Food", "Water", "Help"):
            self.submit_request(request_type, source="SIMULATED")

    def _connect_sqlite(self) -> sqlite3.Connection:
        assert self.db_path is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    def _init_sqlite(self) -> None:
        with closing(self._connect_sqlite()) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS care_session (slot INTEGER PRIMARY KEY CHECK(slot = 1), "
                "session_id TEXT NOT NULL, mode TEXT NOT NULL, started_utc TEXT NOT NULL)"
            )
            conn.execute("INSERT OR IGNORE INTO care_session VALUES (1, ?, ?, ?)",
                         (self.session_id, self.session_mode, self.session_started_utc))
            identity, mode, started = conn.execute(
                "SELECT session_id, mode, started_utc FROM care_session WHERE slot = 1"
            ).fetchone()
            if mode != self.session_mode:
                raise ValueError("Database mode does not match the requested care session")
            self.session_id, self.session_started_utc = identity, started
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS caregiver_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT UNIQUE NOT NULL,
                    request_type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    created_monotonic_s REAL NOT NULL,
                    status TEXT NOT NULL,
                    acknowledged_by TEXT,
                    acknowledged_utc TEXT,
                    note TEXT NOT NULL DEFAULT '',
                    priority TEXT NOT NULL DEFAULT 'NORMAL',
                    acknowledged_monotonic_s REAL
                )
                """
            )
            # Safe schema migration for pre-P11 SQLite files
            cols = {r[1] for r in conn.execute("PRAGMA table_info(caregiver_requests)").fetchall()}
            migrations = {
                "priority": "ALTER TABLE caregiver_requests ADD COLUMN priority TEXT NOT NULL DEFAULT 'NORMAL'",
                "acknowledged_monotonic_s": "ALTER TABLE caregiver_requests ADD COLUMN acknowledged_monotonic_s REAL",
                "canonical_type": "ALTER TABLE caregiver_requests ADD COLUMN canonical_type TEXT NOT NULL DEFAULT ''",
                "patient_id": "ALTER TABLE caregiver_requests ADD COLUMN patient_id TEXT NOT NULL DEFAULT 'p1'",
                "device_id": "ALTER TABLE caregiver_requests ADD COLUMN device_id TEXT NOT NULL DEFAULT 'nrl_argus_local'",
                "label_en": "ALTER TABLE caregiver_requests ADD COLUMN label_en TEXT NOT NULL DEFAULT ''",
                "label_hi": "ALTER TABLE caregiver_requests ADD COLUMN label_hi TEXT NOT NULL DEFAULT ''",
                "delivery_state": "ALTER TABLE caregiver_requests ADD COLUMN delivery_state TEXT NOT NULL DEFAULT 'DELIVERED'",
                "acknowledgement_state": "ALTER TABLE caregiver_requests ADD COLUMN acknowledgement_state TEXT NOT NULL DEFAULT 'PENDING'",
                "resolution_state": "ALTER TABLE caregiver_requests ADD COLUMN resolution_state TEXT NOT NULL DEFAULT 'OPEN'",
                "resolved_by": "ALTER TABLE caregiver_requests ADD COLUMN resolved_by TEXT",
                "resolved_utc": "ALTER TABLE caregiver_requests ADD COLUMN resolved_utc TEXT",
                "caregiver_reply": "ALTER TABLE caregiver_requests ADD COLUMN caregiver_reply TEXT",
                "caregiver_reply_utc": "ALTER TABLE caregiver_requests ADD COLUMN caregiver_reply_utc TEXT",
            }
            for col_name, ddl in migrations.items():
                if col_name not in cols:
                    conn.execute(ddl)
            rows = conn.execute(
                """
                SELECT request_id, request_type, source, timestamp_utc, created_monotonic_s,
                       status, acknowledged_by, acknowledged_utc, note, priority, acknowledged_monotonic_s,
                       canonical_type, patient_id, device_id, label_en, label_hi,
                       delivery_state, acknowledgement_state, resolution_state,
                       resolved_by, resolved_utc, caregiver_reply, caregiver_reply_utc
                FROM caregiver_requests
                WHERE (priority = 'HIGH' AND status != 'RESOLVED') OR id IN (
                    SELECT id FROM caregiver_requests ORDER BY id DESC LIMIT ?
                )
                ORDER BY id DESC
                """,
                (self.max_requests,),
            ).fetchall()
            for r in rows:
                rec = CaregiverRequestRecord(
                    request_id=r[0],
                    request_type=r[1],
                    source=r[2],
                    timestamp_utc=r[3],
                    created_monotonic_s=float(r[4]),
                    status=RequestStatus(r[5]),
                    acknowledged_by=r[6],
                    acknowledged_utc=r[7],
                    note=r[8] or "",
                    priority=str(r[9] or ("HIGH" if r[1] in HIGH_PRIORITY_REQUESTS else "NORMAL")),
                    acknowledged_monotonic_s=float(r[10]) if r[10] is not None else None,
                    canonical_type=r[11] or "",
                    patient_id=r[12] or "p1",
                    device_id=r[13] or "nrl_argus_local",
                    label_en=r[14] or "",
                    label_hi=r[15] or "",
                    delivery_state=r[16] or "DELIVERED",
                    acknowledgement_state=r[17] or ("ACKNOWLEDGED" if r[5] == "ACKNOWLEDGED" else "PENDING"),
                    resolution_state=r[18] or ("RESOLVED" if r[5] == "RESOLVED" else "OPEN"),
                    resolved_by=r[19],
                    resolved_utc=r[20],
                    caregiver_reply=r[21],
                    caregiver_reply_utc=r[22],
                )
                self._requests.append(rec)
                self._seen_request_ids.add(rec.request_id)

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS safety_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    state TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    source TEXT NOT NULL,
                    patient_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    confidence REAL,
                    simulated INTEGER NOT NULL DEFAULT 0,
                    mobility_locked INTEGER NOT NULL DEFAULT 0,
                    note TEXT NOT NULL DEFAULT '',
                    created_utc TEXT NOT NULL,
                    created_monotonic_s REAL NOT NULL,
                    acknowledged_utc TEXT,
                    acknowledged_by TEXT,
                    resolved_utc TEXT,
                    resolved_by TEXT,
                    resolution_note TEXT NOT NULL DEFAULT '',
                    escalation_triggered INTEGER NOT NULL DEFAULT 0,
                    escalation_utc TEXT,
                    escalation_target TEXT NOT NULL DEFAULT 'none'
                )
                """
            )
            sev_rows = conn.execute(
                """
                SELECT event_id, event_type, state, severity, source, patient_id, device_id,
                       confidence, simulated, mobility_locked, note, created_utc, created_monotonic_s,
                       acknowledged_utc, acknowledged_by, resolved_utc, resolved_by,
                       resolution_note, escalation_triggered, escalation_utc, escalation_target
                FROM safety_events
                WHERE state != 'RESOLVED' OR rowid IN (
                    SELECT rowid FROM safety_events WHERE state = 'RESOLVED'
                    ORDER BY rowid DESC LIMIT 100
                )
                ORDER BY rowid DESC
                """
            ).fetchall()
            loaded: List[SafetyEventRecord] = []
            for r in sev_rows:
                loaded.append(
                    SafetyEventRecord(
                        event_id=r[0],
                        event_type=SafetyEventType(r[1]),
                        state=SafetyEventState(r[2]),
                        severity=EventSeverity(r[3]),
                        source=r[4],
                        patient_id=r[5],
                        device_id=r[6],
                        confidence=(None if r[7] is None else float(r[7])),
                        simulated=bool(r[8]),
                        mobility_locked=bool(r[9]),
                        note=r[10] or "",
                        created_utc=r[11],
                        created_monotonic_s=float(r[12]),
                        acknowledged_utc=r[13],
                        acknowledged_by=r[14],
                        resolved_utc=r[15],
                        resolved_by=r[16],
                        resolution_note=r[17] or "",
                        escalation_triggered=bool(r[18]),
                        escalation_utc=r[19],
                        escalation_target=r[20] or "none",
                    )
                )
            if loaded:
                self.supervisor.load_persisted_events(loaded)

    def _persist_safety_event(self, ev: SafetyEventRecord) -> None:
        if self.db_path is None:
            return
        try:
            with closing(self._connect_sqlite()) as conn, conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO safety_events (
                        event_id, event_type, state, severity, source, patient_id, device_id,
                        confidence, simulated, mobility_locked, note, created_utc, created_monotonic_s,
                        acknowledged_utc, acknowledged_by, resolved_utc, resolved_by,
                        resolution_note, escalation_triggered, escalation_utc, escalation_target
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev.event_id,
                        ev.event_type.value,
                        ev.state.value,
                        ev.severity.value,
                        ev.source,
                        ev.patient_id,
                        ev.device_id,
                        ev.confidence,
                        1 if ev.simulated else 0,
                        1 if ev.mobility_locked else 0,
                        ev.note,
                        ev.created_utc,
                        ev.created_monotonic_s,
                        ev.acknowledged_utc,
                        ev.acknowledged_by,
                        ev.resolved_utc,
                        ev.resolved_by,
                        ev.resolution_note,
                        1 if ev.escalation_triggered else 0,
                        ev.escalation_utc,
                        ev.escalation_target,
                    ),
                )
        except Exception:
            pass

    def connection_status(self, now_s: Optional[float] = None) -> Dict[str, Any]:
        ts = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            if self._last_heartbeat_s is None:
                return {
                    "connected": False,
                    "status": "DISCONNECTED",
                    "reason": "awaiting_first_heartbeat",
                    "last_heartbeat_utc": None,
                    "heartbeat_age_s": None,
                }
            age = max(0.0, ts - self._last_heartbeat_s)
            connected = age <= self.heartbeat_timeout_s
            return {
                "connected": connected,
                "status": "CONNECTED" if connected else "DISCONNECTED",
                "reason": "heartbeat_ok" if connected else "heartbeat_timeout",
                "last_heartbeat_utc": self._last_heartbeat_utc,
                "heartbeat_age_s": round(age, 3),
            }

    def record_heartbeat(
        self,
        payload: Dict[str, Any],
        *,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        validate_no_forbidden_payload(payload)
        ts = time.monotonic() if now_s is None else float(now_s)
        now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        actual_motor = str(payload.get("actual_motor_command", "STOP")).upper()
        safety_str = str(payload.get("safety_state", self._latest_telemetry.safety_state))
        msg = TelemetryMessage(
            device_id=str(payload.get("device_id", "nrl_argus_local")),
            seq=int(payload.get("seq", self._latest_telemetry.seq + 1)),
            timestamp_utc=str(payload.get("timestamp_utc") or now_utc),
            timestamp_s=ts,
            hand_gesture=str(payload.get("hand_gesture", self._latest_telemetry.hand_gesture)),
            eye_state=str(payload.get("eye_state", self._latest_telemetry.eye_state)),
            gaze_direction=str(payload.get("gaze_direction", self._latest_telemetry.gaze_direction)),
            safety_state=safety_str,
            simulated_direction=str(
                payload.get("simulated_direction", self._latest_telemetry.simulated_direction)
            ),
            actual_motor_command=actual_motor,
            fps=float(payload.get("fps", self._latest_telemetry.fps)),
            inference_latency_ms=float(
                payload.get("inference_latency_ms", self._latest_telemetry.inference_latency_ms)
            ),
            capture_fps=float(payload.get("capture_fps", 0.0)),
            frame_age_ms=float(payload["frame_age_ms"]) if payload.get("frame_age_ms") is not None else None,
            app_mode=str(payload.get("app_mode", self._latest_telemetry.app_mode)),
            tracking_available=bool(payload.get("tracking_available", self._latest_telemetry.tracking_available)),
            calibration_quality=str(
                payload.get("calibration_quality", self._latest_telemetry.calibration_quality)
            ),
            hand_model_ok=bool(payload.get("hand_model_ok", self._latest_telemetry.hand_model_ok)),
            gaze_model_ok=bool(payload.get("gaze_model_ok", self._latest_telemetry.gaze_model_ok)),
            gaze_backend=str(payload.get("gaze_backend", self._latest_telemetry.gaze_backend)),
            tracking_quality=max(0.0, min(1.0, float(payload.get("tracking_quality", self._latest_telemetry.tracking_quality)))),
            stable_gesture=str(payload.get("stable_gesture", self._latest_telemetry.stable_gesture)),
            hand_confidence=max(0.0, min(1.0, float(payload.get("hand_confidence", self._latest_telemetry.hand_confidence)))),
            proposed_command=str(payload.get("proposed_command", self._latest_telemetry.proposed_command)),
            armed=bool(payload.get("armed", safety_str == "ARMED")),
            emergency_stop=bool(payload.get("emergency_stop", safety_str == "EMERGENCY_STOP")),
            hand_tracking_available=bool(
                payload.get("hand_tracking_available", payload.get("tracking_available", self._latest_telemetry.hand_tracking_available))
            ),
            safety_rejection_reason=str(payload.get("safety_rejection_reason", "")),
            active_hand_model=str(payload.get("active_hand_model", self._latest_telemetry.active_hand_model)),
        )
        with self._lock:
            self._last_heartbeat_s = ts
            self._last_heartbeat_utc = now_utc
            self._latest_telemetry = msg
        return {"ok": True, "heartbeat_utc": now_utc, "seq": msg.seq}

    def _sqlite_request_exists(self, request_id: str) -> bool:
        with closing(self._connect_sqlite()) as conn:
            return conn.execute(
                "SELECT 1 FROM caregiver_requests WHERE request_id = ?", (request_id,)
            ).fetchone() is not None

    def submit_request(
        self,
        request_type: str,
        *,
        request_id: Optional[str] = None,
        source: str = "wheelchair_ui",
        note: str = "",
        patient_id: str = "p1",
        device_id: Optional[str] = None,
        now_s: Optional[float] = None,
    ) -> Tuple[bool, str, Optional[CaregiverRequestRecord]]:
        """Submit a caregiver request with canonical alias mapping, ID, and cross-alias duplicate guard."""
        canonical_type, preserved_type = resolve_canonical_request_type(request_type)
        if self.session_mode == "demo" and not source.upper().startswith("SIMULATED"):
            source = f"SIMULATED / {source}"

        ts = time.monotonic() if now_s is None else float(now_s)
        req_id = str(request_id or f"req_{uuid.uuid4().hex[:10]}")
        now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        dev_id = str(device_id or self._latest_telemetry.device_id or "nrl_argus_local")

        with self._lock:
            if req_id in self._seen_request_ids or (
                self.db_path is not None and self._sqlite_request_exists(req_id)
            ):
                return False, "duplicate_request_id", None

            for existing in self._requests:
                if (
                    existing.canonical_type == canonical_type
                    and existing.status == RequestStatus.PENDING
                    and (ts - existing.created_monotonic_s) <= self.duplicate_window_s
                ):
                    return False, "duplicate_active_request", existing

            prio = "HIGH" if (preserved_type in HIGH_PRIORITY_REQUESTS or canonical_type in HIGH_PRIORITY_REQUESTS) else "NORMAL"
            rec = CaregiverRequestRecord(
                request_id=req_id,
                request_type=preserved_type,
                canonical_type=canonical_type,
                patient_id=str(patient_id),
                device_id=dev_id,
                source=str(source),
                timestamp_utc=now_utc,
                created_monotonic_s=ts,
                note=str(note),
                priority=prio,
                delivery_state="DELIVERED",
                acknowledgement_state="PENDING",
                resolution_state="OPEN",
            )
            self._seen_request_ids.add(req_id)
            self._requests.insert(0, rec)
            self._requests = self._requests[:self.max_requests] + [
                older for older in self._requests[self.max_requests:]
                if older.priority == "HIGH" and older.status != RequestStatus.RESOLVED
            ]
            if self.db_path is not None:
                with closing(self._connect_sqlite()) as conn, conn:
                    conn.execute(
                        """
                        INSERT INTO caregiver_requests (
                            request_id, request_type, source, timestamp_utc, created_monotonic_s,
                            status, acknowledged_by, acknowledged_utc, note, priority, acknowledged_monotonic_s,
                            canonical_type, patient_id, device_id, label_en, label_hi,
                            delivery_state, acknowledgement_state, resolution_state
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec.request_id,
                            rec.request_type,
                            rec.source,
                            rec.timestamp_utc,
                            rec.created_monotonic_s,
                            rec.status.value,
                            rec.acknowledged_by,
                            rec.acknowledged_utc,
                            rec.note,
                            rec.priority,
                            rec.acknowledged_monotonic_s,
                            rec.canonical_type,
                            rec.patient_id,
                            rec.device_id,
                            rec.label_en,
                            rec.label_hi,
                            rec.delivery_state,
                            rec.acknowledgement_state,
                            rec.resolution_state,
                        ),
                    )
        # Escalate urgent patient help/pain requests into shared SafetyEventSupervisor cleanly outside lock
        if canonical_type == "Help":
            self.supervisor.raise_event(
                SafetyEventType.HELP_REQUEST,
                source=source,
                note=f"Patient request {preserved_type} ({rec.request_id})",
                simulated=("simulated" in str(source).lower()),
                now_monotonic_s=ts,
            )
        elif canonical_type == "Pain":
            self.supervisor.raise_event(
                SafetyEventType.PAIN_REQUEST,
                source=source,
                note=f"Patient pain request ({rec.request_id})",
                simulated=("simulated" in str(source).lower()),
                now_monotonic_s=ts,
            )
        return True, "created", rec

    def acknowledge_request_checked(
        self,
        request_id: str,
        *,
        acknowledged_by: str = "caregiver",
        now_s: Optional[float] = None,
    ) -> Tuple[str, Optional[CaregiverRequestRecord]]:
        """Acknowledge a pending request once; reject already-acknowledged/resolved stale retries."""
        ack_ts = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            for rec in self._requests:
                if rec.request_id == request_id:
                    if rec.status == RequestStatus.RESOLVED:
                        return "already_resolved", rec
                    if rec.status == RequestStatus.ACKNOWLEDGED:
                        return "already_acknowledged", rec
                    rec.status = RequestStatus.ACKNOWLEDGED
                    rec.acknowledgement_state = "ACKNOWLEDGED"
                    rec.acknowledged_by = str(acknowledged_by)
                    rec.acknowledged_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    rec.acknowledged_monotonic_s = ack_ts
                    if self.db_path is not None:
                        with closing(self._connect_sqlite()) as conn, conn:
                            conn.execute(
                                """
                                UPDATE caregiver_requests
                                SET status = ?, acknowledgement_state = ?, acknowledged_by = ?,
                                    acknowledged_utc = ?, acknowledged_monotonic_s = ?
                                WHERE request_id = ?
                                """,
                                (
                                    rec.status.value,
                                    rec.acknowledgement_state,
                                    rec.acknowledged_by,
                                    rec.acknowledged_utc,
                                    rec.acknowledged_monotonic_s,
                                    rec.request_id,
                                ),
                            )
                    return "acknowledged", rec
        return "not_found", None

    def resolve_request_checked(
        self,
        request_id: str,
        *,
        resolved_by: str = "caregiver",
        note: str = "",
        now_s: Optional[float] = None,
    ) -> Tuple[str, Optional[CaregiverRequestRecord]]:
        """Mark a patient communication request as RESOLVED cleanly and persist to SQLite."""
        res_ts = time.monotonic() if now_s is None else float(now_s)
        now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            for rec in self._requests:
                if rec.request_id == request_id:
                    if rec.status == RequestStatus.RESOLVED:
                        return "already_resolved", rec
                    if rec.acknowledged_by is None:
                        rec.acknowledged_by = str(resolved_by)
                        rec.acknowledged_utc = now_utc
                        rec.acknowledged_monotonic_s = res_ts
                    rec.acknowledgement_state = "ACKNOWLEDGED"
                    rec.status = RequestStatus.RESOLVED
                    rec.resolution_state = "RESOLVED"
                    rec.resolved_by = str(resolved_by)
                    rec.resolved_utc = now_utc
                    if note:
                        rec.note = f"{rec.note} | {note}".strip(" |")
                    if self.db_path is not None:
                        with closing(self._connect_sqlite()) as conn, conn:
                            conn.execute(
                                """
                                UPDATE caregiver_requests
                                SET status = ?, acknowledgement_state = ?, resolution_state = ?,
                                    acknowledged_by = ?, acknowledged_utc = ?, acknowledged_monotonic_s = ?,
                                    resolved_by = ?, resolved_utc = ?, note = ?
                                WHERE request_id = ?
                                """,
                                (
                                    rec.status.value,
                                    rec.acknowledgement_state,
                                    rec.resolution_state,
                                    rec.acknowledged_by,
                                    rec.acknowledged_utc,
                                    rec.acknowledged_monotonic_s,
                                    rec.resolved_by,
                                    rec.resolved_utc,
                                    rec.note,
                                    rec.request_id,
                                ),
                            )
                    return "resolved", rec
        return "not_found", None

    def send_caregiver_reply(
        self,
        reply_text: str,
        *,
        request_id: Optional[str] = None,
        sent_by: str = "caregiver",
    ) -> Dict[str, Any]:
        """Record a caregiver reply message delivered back to the patient Assist screen."""
        cleaned = " ".join(str(reply_text).split())[:120]
        if not cleaned:
            raise ValueError("Reply text must be non-empty")
        now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        reply_id = f"rep_{uuid.uuid4().hex[:10]}"
        with self._lock:
            target_rec: Optional[CaregiverRequestRecord] = None
            if request_id:
                target_rec = next((r for r in self._requests if r.request_id == request_id), None)
            elif self._requests:
                target_rec = self._requests[0]
            if target_rec is not None:
                target_rec.caregiver_reply = cleaned
                target_rec.caregiver_reply_utc = now_utc
                if target_rec.status == RequestStatus.PENDING:
                    target_rec.status = RequestStatus.ACKNOWLEDGED
                    target_rec.acknowledgement_state = "ACKNOWLEDGED"
                    target_rec.acknowledged_by = str(sent_by)
                    target_rec.acknowledged_utc = now_utc
                    target_rec.acknowledged_monotonic_s = time.monotonic()
                if self.db_path is not None:
                    with closing(self._connect_sqlite()) as conn, conn:
                        conn.execute(
                            """
                            UPDATE caregiver_requests
                            SET status = ?, acknowledgement_state = ?, acknowledged_by = ?,
                                acknowledged_utc = ?, acknowledged_monotonic_s = ?,
                                caregiver_reply = ?, caregiver_reply_utc = ?
                            WHERE request_id = ?
                            """,
                            (
                                target_rec.status.value,
                                target_rec.acknowledgement_state,
                                target_rec.acknowledged_by,
                                target_rec.acknowledged_utc,
                                target_rec.acknowledged_monotonic_s,
                                target_rec.caregiver_reply,
                                target_rec.caregiver_reply_utc,
                                target_rec.request_id,
                            ),
                        )
            entry = {
                "reply_id": reply_id,
                "session_id": self.session_id,
                "request_id": target_rec.request_id if target_rec else request_id,
                "request_type": target_rec.request_type if target_rec else None,
                "message": cleaned,
                "sent_by": str(sent_by),
                "timestamp_utc": now_utc,
            }
            self._latest_reply = entry
            self._recent_replies.append(entry)
            return dict(entry)

    def update_companion_status(
        self,
        *,
        expression: str,
        message: str,
        hardware_enabled: bool = False,
    ) -> None:
        with self._lock:
            self._companion_status = {
                "expression": str(expression),
                "message": str(message)[:120],
                "hardware_enabled": bool(hardware_enabled),
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

    def update_communication_state(
        self,
        *,
        layout_mode: str,
        rest_eyes_mode: bool,
        language: str,
        dwell_seconds: float,
    ) -> None:
        with self._lock:
            seq = int(self._communication_mode.get("rest_eyes_resume_seq", 0))
            self._communication_mode = {
                "layout_mode": str(layout_mode),
                "rest_eyes_mode": bool(rest_eyes_mode),
                "language": str(language),
                "dwell_seconds": round(float(dwell_seconds), 2),
                "rest_eyes_resume_seq": seq,
            }

    def update_camera_health(self, *, status: str, available: bool, detail: str = "") -> None:
        with self._lock:
            self._camera_health = {
                "status": str(status),
                "available": bool(available),
                "detail": str(detail),
            }

    def update_watch_status(self, obs_dict: Dict[str, Any]) -> None:
        """Update event-based Watch telemetry (strictly non-image metadata)."""
        validate_no_forbidden_payload(obs_dict)
        with self._lock:
            self._watch_status = {
                "cue": str(obs_dict.get("cue", "NONE")),
                "origin": str(obs_dict.get("origin", "SIMULATED")),
                "source_type": str(obs_dict.get("source_type", "simulated_stream")),
                "camera_available": bool(obs_dict.get("camera_available", False)),
                "tracking_available": bool(obs_dict.get("tracking_available", False)),
                "motion_score": float(obs_dict.get("motion_score", 0.0)),
                "confidence": float(obs_dict.get("confidence", 0.0)),
                "model_version": str(obs_dict.get("model_version", "experimental_pose_heuristic_v1")),
                "detail": str(obs_dict.get("detail", ""))[:160],
                "timestamp_utc": str(obs_dict.get("timestamp_utc", "")),
            }

    def add_reminder_setting(self, *, title: str, interval_min: int = 60, language: str = "en", enabled: bool = True) -> Dict[str, Any]:
        clean_title = " ".join(str(title).split())[:64]
        if not clean_title:
            raise ValueError("Reminder title must be non-empty")
        item = {
            "reminder_id": f"rem_{uuid.uuid4().hex[:8]}",
            "title": clean_title,
            "interval_min": max(5, min(720, int(interval_min))),
            "language": "hi" if str(language).lower().startswith("hi") else "en",
            "enabled": bool(enabled),
            "note": "Caregiver schedule cue only (no medical dosage advice)",
        }
        with self._lock:
            self._reminders.insert(0, item)
            self._reminders = self._reminders[:20]
        return dict(item)

    def acknowledge_request(
        self,
        request_id: str,
        *,
        acknowledged_by: str = "caregiver",
    ) -> Optional[CaregiverRequestRecord]:
        status_str, rec = self.acknowledge_request_checked(request_id, acknowledged_by=acknowledged_by)
        return rec if status_str in ("acknowledged", "already_acknowledged") else None

    def filter_requests(
        self,
        *,
        query: str = "",
        date_prefix: str = "",
        status: str = "",
        priority: str = "",
    ) -> List[Dict[str, Any]]:
        """Search and filter request timeline by text query, UTC YYYY-MM-DD prefix, status, and priority."""
        q = str(query).strip().lower()
        dp = str(date_prefix).strip()
        st = str(status).strip().upper()
        pr = str(priority).strip().upper()
        with self._lock:
            out: List[Dict[str, Any]] = []
            for r in self._requests:
                if dp and not r.timestamp_utc.startswith(dp):
                    continue
                if st and r.status.value != st:
                    continue
                if pr and pr != "ALL" and r.priority != pr:
                    continue
                if q and (
                    q not in r.request_type.lower()
                    and q not in r.request_id.lower()
                    and q not in r.note.lower()
                    and q not in r.source.lower()
                ):
                    continue
                out.append(dict(r.to_dict(), session_id=self.session_id))
            return out

    def analytics_summary(self) -> Dict[str, Any]:
        """Compute caregiver response-time & request priority analytics."""
        import statistics

        with self._lock:
            rtimes = [r.response_time_s for r in self._requests if r.response_time_s is not None]
            high_cnt = sum(1 for r in self._requests if r.priority == "HIGH")
            pend_cnt = sum(1 for r in self._requests if r.status == RequestStatus.PENDING)
            ack_cnt = sum(1 for r in self._requests if r.status in (RequestStatus.ACKNOWLEDGED, RequestStatus.RESOLVED))
            res_cnt = sum(1 for r in self._requests if r.status == RequestStatus.RESOLVED)
        return {
            "total_requests": len(self._requests),
            "pending_count": pend_cnt,
            "acknowledged_count": ack_cnt,
            "resolved_count": res_cnt,
            "high_priority_count": high_cnt,
            "mean_response_time_s": round(statistics.mean(rtimes), 2) if rtimes else None,
            "median_response_time_s": round(statistics.median(rtimes), 2) if rtimes else None,
        }

    def export_requests_csv(self) -> str:
        """Render clean CSV export of request history without biometric payloads."""
        import csv
        import io

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "request_id", "timestamp_utc", "request_type", "priority",
            "status", "source", "acknowledged_by", "acknowledged_utc", "response_time_s", "note",
        ])
        with self._lock:
            for r in self._requests:
                writer.writerow([
                    r.request_id, r.timestamp_utc, r.request_type, r.priority,
                    r.status.value, r.source, r.acknowledged_by or "", r.acknowledged_utc or "",
                    "" if r.response_time_s is None else r.response_time_s, r.note,
                ])
        return buf.getvalue()

    def acknowledge_safety_event(self, event_id: str, *, acknowledged_by: str = "argus_care") -> Tuple[str, Optional[Dict[str, Any]]]:
        st, ev = self.supervisor.acknowledge_event(event_id, acknowledged_by=acknowledged_by)
        return st, (ev.to_dict() if ev is not None else None)

    def resolve_safety_event(self, event_id: str, *, resolved_by: str = "argus_care", note: str = "") -> Tuple[str, Optional[Dict[str, Any]]]:
        st, ev = self.supervisor.resolve_event(event_id, resolved_by=resolved_by, note=note)
        return st, (ev.to_dict() if ev is not None else None)

    def inject_simulated_safety_event(self, event_type: str, *, note: str = "Caregiver dashboard simulation test", confidence: float = 0.85) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        ok, reason, ev = self.supervisor.inject_simulated_event(event_type, confidence=confidence, note=note)
        return ok, reason, (ev.to_dict() if ev is not None else None)

    def trigger_rest_eyes_resume(self, *, source: str = "caregiver_dashboard") -> None:
        with self._lock:
            self.rest_eyes_resume_requested = True
            self._communication_mode["rest_eyes_mode"] = False
            self._communication_mode["rest_eyes_resume_seq"] = (
                int(self._communication_mode.get("rest_eyes_resume_seq", 0)) + 1
            )
        if self._on_rest_eyes_resume is not None:
            self._on_rest_eyes_resume(source)

    def snapshot(self, now_s: Optional[float] = None) -> Dict[str, Any]:
        conn = self.connection_status(now_s=now_s)
        analytics = self.analytics_summary()
        sup_snap = self.supervisor.snapshot(now_monotonic_s=now_s)
        self.health_registry.update(
            ARGUS_LINK,
            ModuleHealthStatus.OK if conn["connected"] else ModuleHealthStatus.DEGRADED,
            detail=conn["reason"],
        )
        self.health_registry.update(ARGUS_CARE, ModuleHealthStatus.OK, detail="ARGUS Care active")
        with self._lock:
            pending_cnt = sum(1 for r in self._requests if r.status == RequestStatus.PENDING)
            ack_cnt = sum(1 for r in self._requests if r.status == RequestStatus.ACKNOWLEDGED)
            resolved_cnt = sum(1 for r in self._requests if r.status == RequestStatus.RESOLVED)
            ordered = sorted(
                self._requests,
                key=lambda r: (
                    0 if r.status == RequestStatus.PENDING else (1 if r.status == RequestStatus.ACKNOWLEDGED else 2),
                    0 if r.priority == "HIGH" else 1,
                ),
            )
            req_dicts = [dict(r.to_dict(), session_id=self.session_id) for r in ordered]
            now = time.monotonic() if now_s is None else now_s
            demo_escalations = [
                r.request_id for r in ordered
                if r.status == RequestStatus.PENDING and now - r.created_monotonic_s >= 30.0
            ] if self.session_mode == "demo" else []
            urgent_reqs = [r for r in req_dicts if r.get("priority") == "HIGH"]
            routine_reqs = [r for r in req_dicts if r.get("priority") != "HIGH"]
            return {
                "project": "NRL_ARGUS",
                "session": {"id": self.session_id, "mode": self.session_mode,
                            "started_utc": self.session_started_utc},
                "simulated_escalation_request_ids": demo_escalations,
                "communication_isolated_from_movement": True,
                "physical_motors_disabled": True,
                "sqlite_persistence": self.db_path is not None,
                "medical_disclaimer": FIRST_AID_MEDICAL_DISCLAIMER,
                "safety_notices": [
                    "Local caregiver communication alert only; no external emergency service connectivity.",
                    "No automatic medication dispensing; Medicine request notifies local caregiver only.",
                    "Motor actuation disabled and cannot be triggered from this dashboard.",
                    FIRST_AID_MEDICAL_DISCLAIMER,
                ],
                "connection": conn,
                "analytics": analytics,
                "telemetry": self._latest_telemetry.to_dict(),
                "safety_supervisor": sup_snap,
                "module_health": self.health_registry.snapshot(),
                "recent_requests": [dict(r.to_dict(), session_id=self.session_id) for r in self._requests[:4]],
                "latest_request": req_dicts[0] if req_dicts else None,
                "latest_caregiver_reply": dict(self._latest_reply) if self._latest_reply else None,
                "caregiver_replies": [dict(reply) for reply in self._recent_replies],
                "reply_presets": list(CAREGIVER_REPLY_PRESETS),
                "companion_status": dict(self._companion_status),
                "communication_mode": dict(self._communication_mode),
                "camera_health": dict(self._camera_health),
                "watch_status": dict(self._watch_status),
                "reminders": list(self._reminders),
                "urgent_requests": urgent_reqs,
                "routine_requests": routine_reqs,
                "counts": {"pending": pending_cnt, "acknowledged": ack_cnt, "resolved": resolved_cnt, "total": len(self._requests)},
                "supported_requests": list(SUPPORTED_CAREGIVER_REQUESTS),
                "extended_requests": list(EXTENDED_CAREGIVER_REQUESTS),
                "canonical_requests": list(CANONICAL_REQUEST_SCHEMA.keys()),
                "requests": req_dicts,
            }
