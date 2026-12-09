"""Mobile-first ARGUS Care caregiver web application & optional authenticated LAN server."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

from src.iot.lan_security import LANSafetyAuth, build_optional_ssl_context
from src.iot.protocol import CAREGIVER_REPLY_PRESETS, LocalIoTStateStore, SUPPORTED_CAREGIVER_REQUESTS
from src.reach.events import SafetyEventType
from src.reach.mqtt_transport import find_forbidden_keys_recursive
from src.ui.brand import BLACK, GRAPHITE, LOCKUP, WORDMARK, css_color_tokens

MANIFEST_JSON = json.dumps(
    {
        "name": "ARGUS Care — Caregiver Assistive Monitor",
        "short_name": "ARGUS Care",
        "start_url": "/",
        "display": "standalone",
        "background_color": GRAPHITE,
        "theme_color": BLACK,
        "description": "Local assistive caregiver alerts (no remote motors, no biometrics).",
    },
    indent=2,
)

SERVICE_WORKER_JS = """// ARGUS Care minimal offline shell service worker (foreground polling only; NO OS background push).
self.addEventListener("install", (event) => { self.skipWaiting(); });
self.addEventListener("activate", (event) => { event.waitUntil(self.clients.claim()); });
self.addEventListener("fetch", (event) => { /* Network-first live telemetry */ });
"""

WEB_DIR = Path(__file__).with_name("web")
LOGIN_HTML = (WEB_DIR / "login.html").read_text(encoding="utf-8")
DASHBOARD_HTML = (WEB_DIR / "care.html").read_text(encoding="utf-8")
CARE_CSS = css_color_tokens() + (WEB_DIR / "care.css").read_text(encoding="utf-8")
CARE_JS = (WEB_DIR / "care.js").read_text(encoding="utf-8")
LOGIN_JS = (WEB_DIR / "login.js").read_text(encoding="utf-8")


class CaregiverDashboardServer:
    """ARGUS Care localhost-default or authenticated-LAN ThreadingHTTPServer."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        store: Optional[LocalIoTStateStore] = None,
        enable_lan: bool = False,
        auth_token: Optional[str] = None,
        tls_cert_path: Optional[Path] = None,
        tls_key_path: Optional[Path] = None,
        enable_experimental_controls: bool = True,
    ) -> None:
        is_loopback = host in ("127.0.0.1", "localhost", "::1")
        if (not is_loopback) and (not enable_lan):
            raise ValueError(f"Dashboard must bind to localhost unless enable_lan=True, got {host!r}")
        self.host = host
        self.requested_port = int(port)
        self.store = store or LocalIoTStateStore()
        self.enable_lan = bool(enable_lan)
        self.enable_experimental_controls = enable_experimental_controls
        self.auth: Optional[LANSafetyAuth] = LANSafetyAuth(auth_token) if self.enable_lan else None
        self.ssl_context = build_optional_ssl_context(tls_cert_path, tls_key_path)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.requested_port

    @property
    def url(self) -> str:
        scheme = "https" if self.ssl_context is not None else "http"
        return f"{scheme}://{self.host}:{self.port}"

    @property
    def auth_token(self) -> Optional[str]:
        return self.auth.token if self.auth is not None else None

    def _build_handler(self):
        store = self.store
        auth = self.auth
        experimental = self.enable_experimental_controls
        tls = self.ssl_context is not None

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, data: Dict[str, Any]) -> None:
                body = json.dumps(data).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_text(self, code: int, body_txt: str, ctype: str, cookie: Optional[str] = None) -> None:
                body = body_txt.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                if cookie:
                    self.send_header("Set-Cookie", cookie)
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("JSON body must be an object")
                return obj

            def _require_auth(self) -> bool:
                if auth is None:
                    return True
                if auth.is_authorized_request(self.headers):
                    return True
                if self.path == "/" or self.path.startswith("/?"):
                    self.send_response(302)
                    self.send_header("Location", "/login")
                    self.end_headers()
                else:
                    self._send_json(401, {"error": "unauthorized", "message": "Authentication required for LAN mode"})
                return False

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path
                if path == "/login":
                    self._send_text(200, LOGIN_HTML, "text/html; charset=utf-8")
                    return
                if path == "/manifest.webmanifest":
                    self._send_text(200, MANIFEST_JSON, "application/manifest+json; charset=utf-8")
                    return
                if path == "/sw.js":
                    self._send_text(200, SERVICE_WORKER_JS, "application/javascript; charset=utf-8")
                    return
                if path == "/care.css":
                    self._send_text(200, CARE_CSS, "text/css; charset=utf-8")
                    return
                if path == "/login.js":
                    self._send_text(200, LOGIN_JS, "application/javascript; charset=utf-8")
                    return
                if path in ("/brand/argus-lockup.jpg", "/brand/argus-wordmark.jpg"):
                    artwork = LOCKUP if path.endswith("lockup.jpg") else WORDMARK
                    if not artwork.is_file():
                        self.send_error(404)
                        return
                    body = artwork.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if not self._require_auth():
                    return
                if path == "/care.js":
                    self._send_text(200, CARE_JS, "application/javascript; charset=utf-8")
                elif path == "/":
                    html = DASHBOARD_HTML if experimental else DASHBOARD_HTML.replace(
                        'id="demoControls"', 'id="demoControls" hidden'
                    )
                    self._send_text(200, html, "text/html; charset=utf-8")
                elif path == "/api/state":
                    self._send_json(200, store.snapshot())
                elif path == "/api/demo/history":
                    self._send_json(200, {"archives": store.demo_archive_history()})
                elif path == "/api/analytics":
                    self._send_json(200, store.analytics_summary())
                elif path == "/api/requests":
                    qs = parse_qs(parsed.query)
                    items = store.filter_requests(
                        query=qs.get("q", qs.get("search", [""]))[0],
                        date_prefix=qs.get("date", qs.get("date_prefix", [""]))[0],
                        status=qs.get("status", [""])[0],
                        priority=qs.get("priority", [""])[0],
                    )
                    self._send_json(200, {"requests": items, "count": len(items)})
                elif path == "/api/requests.csv":
                    csv_txt = store.export_requests_csv()
                    self._send_text(200, csv_txt, "text/csv; charset=utf-8")
                elif path == "/api/health":
                    self._send_json(200, {"ok": True, "connection": store.connection_status(), "module_health": store.health_registry.snapshot()})
                elif path == "/api/safety":
                    self._send_json(200, store.supervisor.snapshot())
                elif path == "/api/watch":
                    snap_w = store.snapshot()
                    self._send_json(
                        200,
                        {
                            "watch_status": snap_w["watch_status"],
                            "camera_health": snap_w["camera_health"],
                            "safety_supervisor": snap_w["safety_supervisor"],
                            "raw_video_streamed": False,
                        },
                    )
                else:
                    self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path.startswith("/api/motor"):
                    self._send_json(403, {"error": "motor_control_disabled", "actual_motor_command": "STOP"})
                    return
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json(400, {"error": f"invalid_json:{exc}"})
                    return

                if path == "/login":
                    if auth is None or auth.verify_token(str(body.get("token", ""))):
                        cookie = (
                            f"{LANSafetyAuth.COOKIE_NAME}={auth.create_session_cookie_value()}; Path=/; HttpOnly; SameSite=Lax"
                            if auth is not None
                            else None
                        )
                        if cookie and tls:
                            cookie += "; Secure"
                        self._send_text(200, json.dumps({"ok": True}), "application/json; charset=utf-8", cookie=cookie)
                    else:
                        self._send_json(401, {"ok": False, "error": "invalid_token"})
                    return

                if not self._require_auth():
                    return
                if not experimental and path in ("/api/simulate", "/api/safety/simulate", "/api/patient/resume_rest"):
                    self._send_json(404, {"error": "not_found"})
                    return

                session_id = body.get("session_id")
                if session_id is not None and session_id != store.session_id:
                    self._send_json(409, {"error": "care_session_changed"})
                    return
                if path == "/api/demo/history/clear":
                    if store.session_mode != "demo" or body.get("confirm") is not True:
                        self._send_json(400, {"error": "demo_mode_and_confirmation_required"})
                        return
                    self._send_json(200, {"ok": True, "archived": store.clear_demo_history()})
                elif path == "/api/heartbeat":
                    try:
                        res = store.record_heartbeat(body)
                        self._send_json(200, res)
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                elif path == "/api/requests":
                    req_type = str(body.get("request_type", ""))
                    try:
                        accepted, reason, rec = store.submit_request(
                            req_type,
                            request_id=body.get("request_id"),
                            source=str(body.get("source", "wheelchair_ui")),
                            note=str(body.get("note", "")),
                        )
                        code = 201 if accepted else 409
                        self._send_json(
                            code,
                            {"accepted": accepted, "reason": reason, "request": dict(rec.to_dict(), session_id=store.session_id) if rec else None},
                        )
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                elif path == "/api/simulate":
                    if "telemetry" in body and isinstance(body["telemetry"], dict):
                        try:
                            store.record_heartbeat(body["telemetry"])
                        except ValueError as exc:
                            self._send_json(400, {"error": str(exc)})
                            return
                    req_type = body.get("request_type")
                    if req_type:
                        try:
                            accepted, reason, rec = store.submit_request(
                                str(req_type),
                                request_id=body.get("request_id"),
                                source="simulated_dashboard_test",
                            )
                            self._send_json(
                                201 if accepted else 200,
                                {"accepted": accepted, "reason": reason, "request": dict(rec.to_dict(), session_id=store.session_id) if rec else None},
                            )
                        except ValueError as exc:
                            self._send_json(400, {"error": str(exc)})
                    else:
                        self._send_json(200, {"ok": True, "supported_requests": list(SUPPORTED_CAREGIVER_REQUESTS)})
                elif path.startswith("/api/requests/") and path.endswith("/ack"):
                    parts = path.split("/")
                    if len(parts) == 5:
                        req_id = parts[3]
                        status_str, rec = store.acknowledge_request_checked(
                            req_id,
                            acknowledged_by=str(body.get("acknowledged_by", "caregiver")),
                        )
                        if status_str == "not_found" or rec is None:
                            self._send_json(404, {"error": "request_not_found"})
                        elif status_str in ("already_acknowledged", "already_resolved"):
                            self._send_json(409, {"ok": False, "error": st_msg if False else status_str, "request": rec.to_dict()})
                        else:
                            self._send_json(200, {"ok": True, "request": rec.to_dict()})
                    else:
                        self._send_json(404, {"error": "not_found"})
                elif path.startswith("/api/requests/") and path.endswith("/resolve"):
                    parts = path.split("/")
                    if len(parts) == 5:
                        req_id = parts[3]
                        status_str, rec = store.resolve_request_checked(
                            req_id,
                            resolved_by=str(body.get("resolved_by", "caregiver")),
                            note=str(body.get("note", "")),
                        )
                        if status_str == "not_found" or rec is None:
                            self._send_json(404, {"error": "request_not_found"})
                        elif status_str == "already_resolved":
                            self._send_json(409, {"ok": False, "error": "already_resolved", "request": rec.to_dict()})
                        else:
                            self._send_json(200, {"ok": True, "request": rec.to_dict()})
                    else:
                        self._send_json(404, {"error": "not_found"})
                elif path.startswith("/api/requests/") and path.endswith("/reply"):
                    parts = path.split("/")
                    if len(parts) == 5:
                        req_id = parts[3]
                        try:
                            rep = store.send_caregiver_reply(
                                str(body.get("message", "")),
                                request_id=req_id,
                                sent_by=str(body.get("sent_by", "caregiver")),
                            )
                            self._send_json(200, {"ok": True, "reply": rep})
                        except ValueError as exc:
                            self._send_json(400, {"error": str(exc)})
                    else:
                        self._send_json(404, {"error": "not_found"})
                elif path == "/api/patient/reply":
                    try:
                        rep = store.send_caregiver_reply(
                            str(body.get("message", "")),
                            request_id=body.get("request_id"),
                            sent_by=str(body.get("sent_by", "caregiver")),
                        )
                        self._send_json(200, {"ok": True, "reply": rep})
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                elif path == "/api/reminders":
                    try:
                        rem = store.add_reminder_setting(
                            title=str(body.get("title", "")),
                            interval_min=int(body.get("interval_min", 60)),
                            language=str(body.get("language", "en")),
                            enabled=bool(body.get("enabled", True)),
                        )
                        self._send_json(201, {"ok": True, "reminder": rem})
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                elif path == "/api/safety/simulate":
                    ev_type = str(body.get("event_type", "POSSIBLE_FALL"))
                    try:
                        accepted, reason, ev = store.inject_simulated_safety_event(
                            ev_type,
                            note=str(body.get("note", "SIMULATED Caregiver test")),
                            confidence=float(body.get("confidence", 0.85)),
                        )
                        self._send_json(201 if accepted else 200, {"accepted": accepted, "reason": reason, "event": ev})
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                elif path == "/api/patient/resume_rest":
                    store.trigger_rest_eyes_resume(source=str(body.get("source", "caregiver_dashboard")))
                    self._send_json(200, {"ok": True, "resumed": True})
                elif path == "/api/watch":
                    bad = find_forbidden_keys_recursive(body)
                    if bad:
                        self._send_json(400, {"error": f"forbidden_payload_keys:{bad}"})
                        return
                    try:
                        store.update_watch_status(body)
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    cue_s = str(body.get("cue", "NONE")).upper()
                    conf_v = float(body.get("confidence", 0.0))
                    is_sim = bool(body.get("simulated", str(body.get("origin", "")).upper() == "SIMULATED"))
                    ev_d = None
                    if cue_s in (
                        SafetyEventType.POSSIBLE_FALL.value,
                        SafetyEventType.POSSIBLE_SEIZURE.value,
                        SafetyEventType.NO_RESPONSE.value,
                        SafetyEventType.CAMERA_BLOCKED.value,
                        SafetyEventType.CAMERA_OFFLINE.value,
                    ) and (conf_v >= 0.65 or cue_s.startswith("CAMERA_")):
                        _, _, ev = store.supervisor.raise_event(
                            cue_s,
                            source=f"argus_watch:{body.get('backend_name', 'watch')}:{str(body.get('origin', 'RECORDED')).lower()}",
                            event_id=(str(body["event_id"]) if body.get("event_id") else None),
                            confidence=conf_v,
                            simulated=is_sim,
                            note=str(body.get("detail", f"Watch cue {cue_s}")),
                        )
                        ev_d = ev.to_dict() if ev is not None else None
                    self._send_json(200, {"ok": True, "watch_status": store.snapshot()["watch_status"], "event": ev_d})
                elif path.startswith("/api/safety/") and (path.endswith("/ack") or path.endswith("/resolve")):
                    parts = path.split("/")
                    if len(parts) == 5:
                        ev_id = parts[3]
                        if path.endswith("/ack"):
                            st, ev_d = store.acknowledge_safety_event(
                                ev_id, acknowledged_by=str(body.get("acknowledged_by", "caregiver"))
                            )
                        else:
                            st, ev_d = store.resolve_safety_event(
                                ev_id,
                                resolved_by=str(body.get("resolved_by", "caregiver")),
                                note=str(body.get("note", "")),
                            )
                        if st == "not_found" or ev_d is None:
                            self._send_json(404, {"error": "safety_event_not_found"})
                        elif st in ("already_acknowledged", "already_resolved"):
                            self._send_json(409, {"ok": False, "error": st, "event": ev_d})
                        else:
                            self._send_json(200, {"ok": True, "event": ev_d})
                    else:
                        self._send_json(404, {"error": "not_found"})
                else:
                    self._send_json(404, {"error": "not_found"})

        return _Handler

    def start(self, *, background: bool = True) -> None:
        if self._httpd is not None:
            return
        httpd = ThreadingHTTPServer((self.host, self.requested_port), self._build_handler())
        try:
            if self.ssl_context is not None:
                httpd.socket = self.ssl_context.wrap_socket(httpd.socket, server_side=True)
        except OSError:
            httpd.server_close()
            raise
        self._httpd = httpd
        if background:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()
        else:
            self._httpd.serve_forever()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
