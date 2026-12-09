"""Standalone ARGUS Companion virtual robot-face runner (physical motors & ESP32 HW disabled)."""

from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import sys
import time
from typing import Optional
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import create_resizable_window, is_exit_key
from src.camera.display import DisplayViewportTransform, query_active_window_size
from src.reach.companion import (
    COMPANION_DEMO_CONTROLS,
    CompanionExpression,
    ESP32CompanionContract,
    VirtualCompanionController,
    companion_demo_button_rects,
    render_companion_window,
)
from src.reach.events import ReachEvent
from src.reach.speech import SpeechQueueService

WINDOW_TITLE = "ARGUS Companion (Virtual Robot Interface - Physical Motors Disabled)"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dashboard-url", default="http://127.0.0.1:8765", help="ARGUS Care URL (default: http://127.0.0.1:8765)")
    p.add_argument("--standalone", action="store_true", help="Run disconnected standalone preview without polling Care")
    p.add_argument("--auth-token", default=None, help="Optional LAN bearer token for ARGUS Care (or set ARGUS_CARE_TOKEN)")
    p.add_argument("--prompt-auth-token", action="store_true", help="Enter LAN token privately at startup")
    p.add_argument("--language", choices=("en", "hi"), default="en")
    p.add_argument("--tts", action="store_true", help="Enable offline speech queue")
    p.add_argument("--privacy", action="store_true", help="Start in privacy mode")
    p.add_argument("--demo", action="store_true", help="Run scripted event walkthrough")
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--reduced-motion", action="store_true", help="Use fixed expressions without idle animation")
    p.add_argument("--max-frames", type=int, default=None)
    return p.parse_args()


def run_companion(args: argparse.Namespace) -> int:
    token = getattr(args, "auth_token", None) or os.environ.get("ARGUS_CARE_TOKEN")
    if getattr(args, "prompt_auth_token", False) and not token and sys.stdin.isatty():
        token = getpass.getpass("ARGUS Care bearer token (hidden): ").strip() or None

    speech: Optional[SpeechQueueService] = SpeechQueueService(enabled=True, language=args.language) if args.tts else None
    comp = VirtualCompanionController(
        speech_service=speech,
        hardware_contract=ESP32CompanionContract(physical_hardware_enabled=False),
        language=args.language,
    )
    if args.privacy:
        comp.set_privacy_mode(True)

    dash_url = None if getattr(args, "standalone", False) else args.dashboard_url
    if dash_url:
        comp.set_connecting(f"Connecting to ARGUS Care ({dash_url})...")

    simulated_preview = bool(args.demo)
    if args.demo:
        comp.schedule_reminder("water_1", "Water check-in", "Gentle reminder: would you like water?", kind="water")
        comp.handle_event(ReachEvent(event_type="REQUEST_CREATED", event_id="demo_req_1", payload={"request_type": "Water"}))
        comp.handle_event(ReachEvent(event_type="CAREGIVER_REPLY", event_id="demo_rep_1", payload={"message": "Someone is coming"}))
        comp.deliver_next_reminder()

    if not args.headless:
        create_resizable_window(WINDOW_TITLE, args.width, args.height)

        def _on_mouse(event, x, y, _flags, _param) -> None:
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            win_w, win_h = query_active_window_size(WINDOW_TITLE, args.width, args.height)
            transform = DisplayViewportTransform(args.width, args.height, win_w, win_h)
            nx, ny = transform.window_px_to_norm(x, y)
            x, y = transform.norm_to_canvas_px(nx, ny)
            for _, _, st_name, x1, y1, x2, y2 in companion_demo_button_rects(args.width, args.height):
                if x1 <= x <= x2 and y1 <= y <= y2:
                    comp.trigger_demo_state(st_name)
                    return

        cv2.setMouseCallback(WINDOW_TITLE, _on_mouse)

    frames = 0
    last_poll = -1e9
    poll_interval_s = 0.6
    retry_attempts = 0
    demo_key_map = {ord(k_ch): st_name for k_ch, _, st_name in COMPANION_DEMO_CONTROLS}
    try:
        while args.max_frames is None or frames < args.max_frames:
            now_s = time.monotonic()
            if dash_url and (now_s - last_poll) >= poll_interval_s:
                last_poll = now_s
                try:
                    hdrs = {"Authorization": f"Bearer {token}"} if token else {}
                    req = Request(f"{dash_url.rstrip('/')}/api/state", headers=hdrs, method="GET")
                    with urlopen(req, timeout=1.0) as resp:
                        snap = json.loads(resp.read().decode("utf-8"))
                    comp.sync_from_store_snapshot(snap, now_s=now_s)
                    simulated_preview = False
                    retry_attempts = 0
                    poll_interval_s = 0.6
                except HTTPError as err:
                    with err:
                        retry_attempts += 1
                        if err.code == 401:
                            comp.set_offline(
                                "Care Auth Required (HTTP 401): pass --prompt-auth-token or ARGUS_CARE_TOKEN",
                                auth_required=True,
                                reconnect_attempts=retry_attempts,
                            )
                            poll_interval_s = 2.0
                        else:
                            comp.set_offline(
                                f"Care HTTP {err.code} — retrying ({retry_attempts})",
                                reconnect_attempts=retry_attempts,
                            )
                            poll_interval_s = min(5.0, 0.6 * (1.5 ** min(retry_attempts, 4)))
                except Exception:
                    retry_attempts += 1
                    comp.set_offline(
                        f"Care offline ({dash_url}) — reconnecting (#{retry_attempts}); demo keys [1-0] ready",
                        reconnect_attempts=retry_attempts,
                    )
                    poll_interval_s = min(5.0, 0.6 * (1.5 ** min(retry_attempts, 4)))
            else:
                comp.sync_from_state(now_s=now_s)

            if not args.headless:
                canvas = render_companion_window(
                    comp, width=args.width, height=args.height, phase_s=now_s,
                    reduced_motion=getattr(args, "reduced_motion", False),
                    standalone=dash_url is None, simulated_preview=simulated_preview,
                )
                cv2.imshow(WINDOW_TITLE, canvas)
                k = cv2.waitKey(30)
                if is_exit_key(k):
                    break
                kl = k & 0xFF
                if kl == ord("p"):
                    comp.set_privacy_mode(not comp.privacy_mode)
                elif kl == ord("r"):
                    if not comp.deliver_next_reminder():
                        comp.trigger_demo_state("REMINDER", now_s=now_s)
                elif kl in demo_key_map:
                    comp.trigger_demo_state(demo_key_map[kl], now_s=now_s)
            else:
                time.sleep(0.02)
            frames += 1
        print(
            json.dumps(
                {
                    "companion_expression": comp.expression.value,
                    "privacy_mode": comp.privacy_mode,
                    "can_control_mobility": comp.can_control_mobility,
                    "hardware_enabled": comp.hardware_contract.physical_hardware_enabled,
                    "frames_rendered": frames,
                },
                indent=2,
            )
        )
        return 0
    finally:
        if speech is not None:
            speech.stop()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(run_companion(parse_args()))
