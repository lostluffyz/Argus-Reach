"""Launch the localhost NRL_ARGUS caregiver web dashboard (optionally with simulated telemetry)."""

import argparse
import json
from pathlib import Path
import sys
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.iot import (
    CaregiverDashboardServer,
    LocalIoTStateStore,
    discover_local_lan_ip,
    format_smartphone_pairing_info,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ARGUS Care caregiver web application")
    parser.add_argument("--host", default=None, help="Bind host (default 127.0.0.1; 0.0.0.0 when --lan)")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default: 8765)")
    parser.add_argument("--lan", action="store_true", help="Enable authenticated LAN mode for smartphone access")
    parser.add_argument("--auth-token", default=None, help="Optional fixed token for LAN mode (else auto-generated)")
    parser.add_argument("--token-file", type=Path, default=None, help="Optional JSON/text file containing LAN auth token")
    parser.add_argument("--tls-cert", type=Path, default=None, help="Optional TLS certificate PEM for HTTPS")
    parser.add_argument("--tls-key", type=Path, default=None, help="Optional TLS private key PEM for HTTPS")
    parser.add_argument("--session-mode", choices=("demo", "persistent"), default=None)
    parser.add_argument("--seed-demo-requests", action="store_true", help="Create three labelled simulated requests")
    parser.add_argument("--db-path", type=Path, default=Path("reports/caregiver_requests.db"), help="SQLite DB path")
    parser.add_argument("--simulate-demo", action="store_true", help="Publish simulated local heartbeats")
    return parser.parse_args()


def _resolve_auth_token(args: argparse.Namespace) -> str | None:
    if args.auth_token:
        return str(args.auth_token)
    if args.token_file is not None and args.token_file.is_file():
        raw = args.token_file.read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            data = json.loads(raw)
            tok = data.get("token") or data.get("auth_token")
            return str(tok).strip() if tok else None
        return raw or None
    return None


def main() -> int:
    args = parse_args()
    bind_host = args.host or ("0.0.0.0" if args.lan else "127.0.0.1")
    session_mode = args.session_mode or ("demo" if args.simulate_demo else "persistent")
    if args.seed_demo_requests and session_mode != "demo":
        raise SystemExit("--seed-demo-requests requires --session-mode demo")
    store = LocalIoTStateStore(db_path=args.db_path, session_mode=session_mode)
    if args.seed_demo_requests:
        store.seed_demo_requests()
    server = CaregiverDashboardServer(
        host=bind_host,
        port=args.port,
        store=store,
        enable_lan=args.lan,
        auth_token=_resolve_auth_token(args),
        tls_cert_path=args.tls_cert,
        tls_key_path=args.tls_key,
    )
    server.start(background=True)
    lan_ip = discover_local_lan_ip()
    scheme = "https" if (args.tls_cert and args.tls_key) else "http"
    phone_url = f"{scheme}://{lan_ip}:{server.port}" if args.lan else server.url
    print(format_smartphone_pairing_info(phone_url, has_tls=bool(args.tls_cert and args.tls_key), lan_enabled=args.lan))
    if args.lan and server.auth_token:
        print(f"[ARGUS Care] Caregiver Token (enter manually on phone — NEVER share in QR): {server.auth_token}")
    print("[ARGUS Care] Press Ctrl+C to stop. Physical motor outputs remain DISABLED (STOP).")

    stop_evt = threading.Event()
    if args.simulate_demo:
        def _sim_loop() -> None:
            seq = 0
            gestures = ("open_palm", "point_up", "point_left", "other_hand")
            while not stop_evt.is_set():
                seq += 1
                g = gestures[seq % len(gestures)]
                server.store.record_heartbeat(
                    {
                        "device_id": "nrl_argus_sim_demo",
                        "seq": seq,
                        "hand_gesture": g,
                        "eye_state": "OPEN",
                        "gaze_direction": "CENTER",
                        "safety_state": "DISARMED" if g == "open_palm" else "ARMED",
                        "simulated_direction": "FORWARD" if g == "point_up" else "STOP",
                        "actual_motor_command": "STOP",
                        "fps": 28.4,
                        "inference_latency_ms": 18.2,
                    }
                )
                stop_evt.wait(1.0)

        threading.Thread(target=_sim_loop, daemon=True).start()

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[NRL_ARGUS] Stopping caregiver dashboard...")
    finally:
        stop_evt.set()
        server.stop()
        store.close_demo_session()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
