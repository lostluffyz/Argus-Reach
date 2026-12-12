"""Non-blocking WiFi UDP sender for streaming ARGUS simulator control packets to an ESP32."""

from dataclasses import dataclass
import json
import socket
import time
from typing import Optional

WIFI_PROTOCOL_VERSION = "argus_wifi_v1"
DEFAULT_ESP32_AP_IP = "192.168.4.1"
DEFAULT_ESP32_UDP_PORT = 4210


@dataclass(frozen=True)
class ESP32WiFiConfig:
    """Configuration for streaming simulator control frames to an ESP32 over WiFi UDP."""

    host: str = DEFAULT_ESP32_AP_IP
    port: int = DEFAULT_ESP32_UDP_PORT
    ttl_ms: int = 400
    send_hz: float = 20.0
    enabled: bool = True


class ESP32WiFiTelemetrySender:
    """Streams safety-gated simulator command, state, estop, and speed over UDP."""

    def __init__(self, config: Optional[ESP32WiFiConfig] = None) -> None:
        self.config = config or ESP32WiFiConfig()
        self._sock: Optional[socket.socket] = None
        self._seq: int = 0
        self._last_sent_s: float = -1e9
        self._last_edge_key: Optional[tuple[str, str, bool]] = None
        self.packets_sent: int = 0
        self.last_error: Optional[str] = None
        if self.config.enabled:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setblocking(False)

    def send_simulator_state(
        self,
        *,
        cmd: str,
        state: str,
        estop: bool,
        speed_mps: float,
        now_s: Optional[float] = None,
    ) -> bool:
        """Send a UDP JSON packet at send_hz, or immediately on cmd/state/estop transitions."""
        if not self.config.enabled or self._sock is None:
            return False
        t_now = time.monotonic() if now_s is None else float(now_s)
        edge_key = (str(cmd), str(state), bool(estop))
        min_period = 1.0 / max(1.0, float(self.config.send_hz))
        if edge_key == self._last_edge_key and (t_now - self._last_sent_s) < min_period:
            return False

        self._seq += 1
        payload = {
            "proto": WIFI_PROTOCOL_VERSION,
            "seq": self._seq,
            "ts_ms": int(time.time() * 1000.0),
            "ttl_ms": int(self.config.ttl_ms),
            "cmd": str(cmd),
            "state": str(state),
            "estop": bool(estop),
            "speed_mps": round(float(speed_mps), 3),
        }
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self._sock.sendto(raw, (self.config.host, int(self.config.port)))
            self._last_sent_s = t_now
            self._last_edge_key = edge_key
            self.packets_sent += 1
            self.last_error = None
            return True
        except OSError as exc:
            self._last_sent_s = t_now
            self.last_error = str(exc)
            return False

    def close(self) -> None:
        """Send a final STOP packet and close the UDP socket."""
        if self._sock is not None:
            try:
                self.send_simulator_state(
                    cmd="STOP",
                    state="DISARMED",
                    estop=False,
                    speed_mps=0.0,
                )
            finally:
                self._sock.close()
                self._sock = None
