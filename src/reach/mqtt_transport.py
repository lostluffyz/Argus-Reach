"""ARGUS Link MQTT foundation: pluggable mock/Mosquitto transport, security rules, and safety bridge."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import importlib.util
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import uuid

from src.iot.protocol import FORBIDDEN_TELEMETRY_KEYS, LocalIoTStateStore
from src.reach.events import ARGUS_LINK, ARGUS_REACH_SCHEMA_VERSION, ModuleHealthStatus, ReachErrorCode, utc_now_iso

logger = logging.getLogger(__name__)

FORBIDDEN_MQTT_CONTROL_KEYS = frozenset(FORBIDDEN_TELEMETRY_KEYS) | frozenset(
    {
        "arm_mobility",
        "auto_arm",
        "reset_estop",
        "wheelchair_command",
        "move_command",
        "motor_speed",
    }
)


def find_forbidden_keys_recursive(obj: Any) -> List[str]:
    """Recursively scan nested dicts/lists for forbidden biometric or motor-control keys."""
    found: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_MQTT_CONTROL_KEYS:
                found.append(str(k))
            found.extend(find_forbidden_keys_recursive(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found.extend(find_forbidden_keys_recursive(item))
    return sorted(set(found))


@dataclass(frozen=True)
class ArgusMQTTTopics:
    """Canonical patient-scoped MQTT topic map."""

    patient_id: str = "p1"

    @property
    def request(self) -> str:
        return f"argus/{self.patient_id}/request"

    @property
    def safety(self) -> str:
        return f"argus/{self.patient_id}/safety"

    @property
    def chair(self) -> str:
        return f"argus/{self.patient_id}/chair"

    @property
    def reply(self) -> str:
        return f"argus/{self.patient_id}/reply"

    @property
    def companion(self) -> str:
        return f"argus/{self.patient_id}/companion"

    @property
    def device_status(self) -> str:
        return f"argus/{self.patient_id}/device/status"

    def all_topics(self) -> Tuple[str, ...]:
        return (self.request, self.safety, self.chair, self.reply, self.companion, self.device_status)


@dataclass(frozen=True)
class MQTTBrokerConfig:
    """MQTT broker, TLS, ACL, freshness, and bounded-queue configuration (zero embedded secrets)."""

    broker_host: str = "127.0.0.1"
    broker_port: int = 1883
    patient_id: str = "p1"
    device_id: str = "argus-p1-chair"
    client_id: str = "argus-p1-node"
    use_tls: bool = False
    ca_cert_path: Optional[str] = None
    client_cert_path: Optional[str] = None
    client_key_path: Optional[str] = None
    username_env: str = "ARGUS_MQTT_USER"
    password_env: str = "ARGUS_MQTT_PASSWORD"
    acl_role: str = "patient_device_rw_reply_ro"
    max_message_age_s: float = 30.0
    max_queue_size: int = 64
    max_seen_ids: int = 512
    reconnect_backoff_s: Tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)
    keepalive_s: int = 30

    def resolve_credentials_from_env(self) -> Tuple[Optional[str], Optional[str]]:
        """Read optional broker credentials exclusively from environment variables."""
        user = os.environ.get(self.username_env)
        pw = os.environ.get(self.password_env)
        return (user if user else None), (pw if pw else None)

    def to_sanitized_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        u, p = self.resolve_credentials_from_env()
        d["credentials_configured"] = bool(u and p)
        return d


@dataclass(frozen=True)
class MQTTEnvelope:
    """Versioned MQTT JSON envelope."""

    schema_version: str = ARGUS_REACH_SCHEMA_VERSION
    event_id: str = field(default_factory=lambda: f"mq_{uuid.uuid4().hex[:12]}")
    patient_id: str = "p1"
    device_id: str = "argus-p1-chair"
    topic: str = ""
    timestamp_utc: str = field(default_factory=utc_now_iso)
    timestamp_s: float = field(default_factory=time.time)
    sequence_number: int = 0
    expires_at_s: Optional[float] = None
    retained: bool = False
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str, *, topic: str = "", retained: bool = False) -> "MQTTEnvelope":
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("MQTT JSON payload must be an object")
        payload = data.get("payload")
        if payload is None:
            payload = {
                k: v
                for k, v in data.items()
                if k not in (
                    "schema_version",
                    "event_id",
                    "patient_id",
                    "device_id",
                    "topic",
                    "timestamp_utc",
                    "timestamp_s",
                    "sequence_number",
                    "expires_at_s",
                    "retained",
                )
            }
        exp_raw = data.get("expires_at_s")
        return cls(
            schema_version=str(data.get("schema_version", "")),
            event_id=str(data.get("event_id") or ""),
            patient_id=str(data.get("patient_id") or "p1"),
            device_id=str(data.get("device_id") or "unknown"),
            topic=str(data.get("topic") or topic),
            timestamp_utc=str(data.get("timestamp_utc") or utc_now_iso()),
            timestamp_s=float(data.get("timestamp_s", 0.0)),
            sequence_number=int(data.get("sequence_number", 0)),
            expires_at_s=(None if exp_raw is None else float(exp_raw)),
            retained=bool(retained or data.get("retained", False)),
            payload=dict(payload) if isinstance(payload, dict) else {},
        )


class MQTTTransportBase:
    """Abstract MQTT transport interface with offline buffering and reconnect state."""

    def __init__(self, config: Optional[MQTTBrokerConfig] = None) -> None:
        self.config = config or MQTTBrokerConfig()
        self.connected: bool = False
        self.reconnect_attempts: int = 0
        self._lock = threading.Lock()
        self._callbacks: Dict[str, List[Callable[[str, str, bool], None]]] = {}
        self._outbound_queue: Deque[Tuple[str, str, bool]] = deque(maxlen=self.config.max_queue_size)

    def connect(self) -> bool:
        raise NotImplementedError

    def disconnect(self) -> None:
        raise NotImplementedError

    def subscribe(self, topic: str, cb: Callable[[str, str, bool], None]) -> None:
        with self._lock:
            self._callbacks.setdefault(topic, []).append(cb)

    def publish(self, topic: str, payload_json: str, *, retain: bool = False) -> bool:
        raise NotImplementedError

    def buffered_count(self) -> int:
        with self._lock:
            return len(self._outbound_queue)

    def _enqueue_offline(self, topic: str, payload_json: str, retain: bool) -> None:
        with self._lock:
            self._outbound_queue.append((topic, payload_json, retain))

    def flush_outbound(self) -> int:
        raise NotImplementedError


class MockMQTTTransport(MQTTTransportBase):
    """In-process deterministic MQTT broker/transport for unit tests and local demos."""

    def __init__(self, config: Optional[MQTTBrokerConfig] = None) -> None:
        super().__init__(config)
        self.published_messages: List[Tuple[str, str, bool]] = []
        self.retained_store: Dict[str, str] = {}

    def connect(self) -> bool:
        self.connected = True
        self.flush_outbound()
        return True

    def disconnect(self) -> None:
        self.connected = False

    def simulate_reconnect(self) -> int:
        self.reconnect_attempts += 1
        self.connected = True
        return self.flush_outbound()

    def publish(self, topic: str, payload_json: str, *, retain: bool = False) -> bool:
        if not self.connected:
            self._enqueue_offline(topic, payload_json, retain)
            return False
        with self._lock:
            self.published_messages.append((topic, payload_json, bool(retain)))
            if retain:
                self.retained_store[topic] = payload_json
            cbs = list(self._callbacks.get(topic, ())) + list(self._callbacks.get("#", ()))
        for cb in cbs:
            cb(topic, payload_json, bool(retain))
        return True

    def inject_incoming(self, topic: str, payload_json: str, *, retained: bool = False) -> None:
        """Deliver an external broker message (optionally flagged retained) to subscribers."""
        with self._lock:
            cbs = list(self._callbacks.get(topic, ())) + list(self._callbacks.get("#", ()))
        for cb in cbs:
            cb(topic, payload_json, bool(retained))

    def flush_outbound(self) -> int:
        flushed = 0
        if not self.connected:
            return 0
        pending: List[Tuple[str, str, bool]] = []
        with self._lock:
            while self._outbound_queue:
                pending.append(self._outbound_queue.popleft())
        for topic, payload_json, retain in pending:
            if self.publish(topic, payload_json, retain=retain):
                flushed += 1
        return flushed


class PahoMQTTTransport(MQTTTransportBase):
    """Optional real Mosquitto / paho-mqtt adapter when paho-mqtt is installed."""

    @staticmethod
    def is_library_available() -> bool:
        return importlib.util.find_spec("paho") is not None

    def __init__(self, config: Optional[MQTTBrokerConfig] = None) -> None:
        super().__init__(config)
        self._client: Any = None

    def connect(self) -> bool:
        if not self.is_library_available():
            logger.warning("paho-mqtt not installed; keeping transport offline")
            self.connected = False
            return False
        import paho.mqtt.client as mqtt  # type: ignore

        client = mqtt.Client(client_id=self.config.client_id)
        user, pw = self.config.resolve_credentials_from_env()
        if user and pw:
            client.username_pw_set(user, pw)
        if self.config.use_tls:
            client.tls_set(
                ca_certs=self.config.ca_cert_path,
                certfile=self.config.client_cert_path,
                keyfile=self.config.client_key_path,
            )

        def _on_message(_c: Any, _ud: Any, msg: Any) -> None:
            raw = msg.payload.decode("utf-8", errors="replace")
            with self._lock:
                cbs = list(self._callbacks.get(msg.topic, ())) + list(self._callbacks.get("#", ()))
            for cb in cbs:
                cb(msg.topic, raw, bool(getattr(msg, "retain", False)))

        client.on_message = _on_message
        try:
            client.connect(self.config.broker_host, self.config.broker_port, keepalive=self.config.keepalive_s)
            client.loop_start()
            with self._lock:
                topics = list(self._callbacks.keys())
            for topic in topics:
                client.subscribe(topic)
            self._client = client
            self.connected = True
            self.flush_outbound()
            return True
        except Exception as exc:
            logger.warning("MQTT broker connection unavailable: %s", exc)
            self.connected = False
            self.reconnect_attempts += 1
            return False

    def disconnect(self) -> None:
        if self._client is not None:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            except Exception:
                pass
            self._client = None
        self.connected = False

    def publish(self, topic: str, payload_json: str, *, retain: bool = False) -> bool:
        if (not self.connected) or self._client is None:
            self._enqueue_offline(topic, payload_json, retain)
            return False
        res = self._client.publish(topic, payload=payload_json, qos=1, retain=bool(retain))
        return getattr(res, "rc", 1) == 0

    def flush_outbound(self) -> int:
        if (not self.connected) or self._client is None:
            return 0
        flushed = 0
        pending: List[Tuple[str, str, bool]] = []
        with self._lock:
            while self._outbound_queue:
                pending.append(self._outbound_queue.popleft())
        for topic, payload_json, retain in pending:
            if self.publish(topic, payload_json, retain=retain):
                flushed += 1
        return flushed


class ArgusLinkMQTTBridge:
    """Bridges LocalIoTStateStore & SafetyEventSupervisor with MQTT topics safely."""

    def __init__(
        self,
        *,
        store: LocalIoTStateStore,
        transport: Optional[MQTTTransportBase] = None,
        config: Optional[MQTTBrokerConfig] = None,
    ) -> None:
        self.store = store
        self.config = config or MQTTBrokerConfig()
        self.topics = ArgusMQTTTopics(patient_id=self.config.patient_id)
        self.transport: MQTTTransportBase = transport or MockMQTTTransport(self.config)
        self._seen_ids: Deque[str] = deque(maxlen=self.config.max_seen_ids)
        self._seen_set: set[str] = set()
        self.rejected_log: List[Dict[str, str]] = []
        self.accepted_log: List[Dict[str, Any]] = []

        self.transport.subscribe(self.topics.reply, self._handle_incoming)
        self.transport.subscribe(self.topics.chair, self._handle_incoming)
        self.transport.subscribe(self.topics.safety, self._handle_incoming)

    def start(self) -> bool:
        ok = self.transport.connect()
        self.store.health_registry.update(
            ARGUS_LINK,
            ModuleHealthStatus.OK if ok else ModuleHealthStatus.DEGRADED,
            detail="MQTT bridge connected" if ok else "MQTT broker offline (buffering outbound)",
            error_code=ReachErrorCode.NONE if ok else ReachErrorCode.TRANSPORT_OFFLINE,
        )
        return ok

    def stop(self) -> None:
        self.transport.disconnect()

    def _record_reject(self, topic: str, reason: str, event_id: str = "") -> None:
        self.rejected_log.append(
            {"topic": topic, "reason": reason, "event_id": event_id, "timestamp_utc": utc_now_iso()}
        )
        if len(self.rejected_log) > 100:
            self.rejected_log = self.rejected_log[-100:]

    def _validate_envelope(
        self,
        topic: str,
        raw_json: str,
        *,
        retained: bool,
        now_epoch_s: Optional[float] = None,
    ) -> Tuple[bool, str, Optional[MQTTEnvelope]]:
        try:
            env = MQTTEnvelope.from_json(raw_json, topic=topic, retained=retained)
        except Exception as exc:
            self._record_reject(topic, f"invalid_json:{exc}")
            return False, f"invalid_json:{exc}", None

        if env.schema_version != ARGUS_REACH_SCHEMA_VERSION:
            self._record_reject(topic, "incompatible_schema_version", env.event_id)
            return False, "incompatible_schema_version", None

        if not env.event_id:
            self._record_reject(topic, "missing_event_id")
            return False, "missing_event_id", None

        if env.retained:
            self._record_reject(topic, "retained_message_rejected", env.event_id)
            return False, "retained_message_rejected", None

        expected_prefix = f"argus/{self.config.patient_id}/"
        if not str(topic).startswith(expected_prefix):
            self._record_reject(topic, "unauthorized_topic_prefix", env.event_id)
            return False, "unauthorized_topic_prefix", None

        session_id = env.payload.get("session_id")
        if ((session_id is not None or self.store.session_mode == "demo") and session_id != self.store.session_id):
            self._record_reject(topic, "care_session_mismatch", env.event_id)
            return False, "care_session_mismatch", None

        now_s = time.time() if now_epoch_s is None else float(now_epoch_s)
        if env.timestamp_s <= 0.0 or abs(now_s - env.timestamp_s) > self.config.max_message_age_s:
            self._record_reject(topic, "stale_timestamp_rejected", env.event_id)
            return False, "stale_timestamp_rejected", None
        if env.expires_at_s is not None and now_s > env.expires_at_s:
            self._record_reject(topic, "expired_message_rejected", env.event_id)
            return False, "expired_message_rejected", None

        if env.event_id in self._seen_set:
            self._record_reject(topic, "duplicate_event_id", env.event_id)
            return False, "duplicate_event_id", None

        # Reject any forbidden image/landmark/motor/mobility control keys anywhere in nested payload
        bad = find_forbidden_keys_recursive(env.payload)
        if bad:
            self._record_reject(topic, f"forbidden_control_or_biometric_keys:{bad}", env.event_id)
            return False, f"forbidden_control_or_biometric_keys:{bad}", None

        if len(self._seen_ids) == self._seen_ids.maxlen:
            old = self._seen_ids.popleft()
            self._seen_set.discard(old)
        self._seen_ids.append(env.event_id)
        self._seen_set.add(env.event_id)
        return True, "ok", env

    def _handle_incoming(self, topic: str, raw_json: str, retained: bool) -> None:
        # Mobility authorization from MQTT is unconditionally forbidden regardless of payload.
        if topic == self.topics.chair:
            try:
                env_tmp = MQTTEnvelope.from_json(raw_json, topic=topic, retained=retained)
                ev_id = env_tmp.event_id
            except Exception:
                ev_id = ""
            self._record_reject(topic, "inbound_mobility_topic_forbidden", ev_id)
            return

        ok, reason, env = self._validate_envelope(topic, raw_json, retained=retained)
        if not ok or env is None:
            return

        if topic == self.topics.reply:
            action = str(env.payload.get("action", "")).lower()
            if action == "ack_request" and env.payload.get("request_id"):
                self.store.acknowledge_request_checked(
                    str(env.payload["request_id"]),
                    acknowledged_by=str(env.payload.get("by", "mqtt_caregiver")),
                )
            elif action == "ack_safety" and env.payload.get("event_id"):
                self.store.acknowledge_safety_event(
                    str(env.payload["event_id"]),
                    acknowledged_by=str(env.payload.get("by", "mqtt_caregiver")),
                )
            elif action == "resolve_safety" and env.payload.get("event_id"):
                self.store.resolve_safety_event(
                    str(env.payload["event_id"]),
                    resolved_by=str(env.payload.get("by", "mqtt_caregiver")),
                    note=str(env.payload.get("note", "resolved via mqtt")),
                )
            elif action == "reply" and env.payload.get("message"):
                request_id = env.payload.get("request_id")
                if request_id and not any(r["request_id"] == request_id for r in self.store.filter_requests()):
                    self._record_reject(topic, "request_not_found", env.event_id)
                    return
                self.store.send_caregiver_reply(str(env.payload["message"]), request_id=request_id,
                                                sent_by=str(env.payload.get("by", "mqtt_caregiver")))
            elif action == "resume_rest_eyes":
                self.store.trigger_rest_eyes_resume(source="mqtt_reply")
            self.accepted_log.append({"topic": topic, "event_id": env.event_id, "action": action})
        elif topic == self.topics.safety:
            ev_type = env.payload.get("event_type")
            if ev_type:
                self.store.supervisor.raise_event(
                    str(ev_type),
                    source=f"mqtt:{env.device_id}",
                    event_id=env.event_id,
                    confidence=env.payload.get("confidence"),
                    simulated=(self.store.session_mode == "demo" or bool(env.payload.get("simulated", False))),
                    note=str(env.payload.get("note", "")),
                )
                self.accepted_log.append({"topic": topic, "event_id": env.event_id, "event_type": ev_type})

    def publish_event(self, topic: str, payload: Dict[str, Any], *, retain: bool = False) -> Tuple[bool, str]:
        """Publish versioned JSON envelope without raw images/landmarks/motor commands."""
        expected_prefix = f"argus/{self.config.patient_id}/"
        if not str(topic).startswith(expected_prefix):
            raise ValueError(f"Refusing to publish to unauthorized topic: {topic!r}")
        bad = find_forbidden_keys_recursive(payload)
        if bad:
            raise ValueError(f"Refusing to publish forbidden keys over MQTT: {bad}")
        seq = getattr(self, "_tx_seq", 0) + 1
        self._tx_seq = seq
        now_s = time.time()
        env = MQTTEnvelope(
            patient_id=self.config.patient_id,
            device_id=self.config.device_id,
            topic=topic,
            timestamp_s=now_s,
            sequence_number=seq,
            expires_at_s=now_s + self.config.max_message_age_s,
            payload=dict(payload, session_id=self.store.session_id),
        )
        ok = self.transport.publish(topic, env.to_json(), retain=retain)
        return ok, env.event_id

    def publish_device_status(self) -> Tuple[bool, str]:
        snap = self.store.snapshot()
        return self.publish_event(
            self.topics.device_status,
            {
                "connected": snap["connection"]["connected"],
                "safety_state": snap["safety_supervisor"]["state"],
                "mobility_locked": snap["safety_supervisor"]["mobility_locked"],
                "physical_motors_disabled": True,
                "actual_motor_command": "STOP",
            },
            retain=False,
        )
