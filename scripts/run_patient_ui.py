"""Responsive fullscreen/1200x900 Patient Communication Interface (Gaze + Mouse/KB + IoT)."""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional, Tuple
from urllib.request import Request, urlopen

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.devices import add_camera_arguments
from src.camera import CameraSource, DisplayViewportTransform, OpenCVCamera, create_resizable_window, is_exit_key, query_active_window_size
from src.control import SafetyConfig, SafetyController
from src.eye import (
    DEFAULT_FACE_MODEL_PATH,
    EyeState,
    FaceLandmarkerConfig,
    MediaPipeFaceLandmarker,
    TimestampBlinkDetector,
)
from src.gaze.v4_release import V4_BACKENDS
from src.gaze import GazeInferenceConfig, GazeInferenceEngine, SUPPORTED_GAZE_BACKENDS
from src.gaze.screen_calibration import (
    INDEPENDENT_VALIDATION_TARGETS,
    NINE_POINT_SCREEN_TARGETS,
    GazeCursorSmoother,
    compare_screen_calibrators,
)
from src.hardware import DryRunMotorDriver
from src.iot import CaregiverDashboardServer, LocalIoTStateStore
from src.iot.patient_ui import PatientCommunicationController, render_patient_communication_screen

WINDOW_TITLE = "NRL_ARGUS - Patient Communication Interface (PHYSICAL MOTORS DISABLED)"


def _send_iot_heartbeat(
    *,
    iot_store: Optional[LocalIoTStateStore],
    dashboard_url: Optional[str],
    seq: int,
    eye_state: str,
    gaze_dir: str,
    fps: float,
    latency_ms: float,
) -> None:
    # Privacy & safety boundary: discrete labels & numeric telemetry ONLY (no images/landmarks/motors).
    payload = {
        "device_id": "nrl_argus_patient_ui",
        "seq": seq,
        "hand_gesture": "STOP_ISOLATED",
        "eye_state": eye_state,
        "gaze_direction": gaze_dir,
        "safety_state": "COMMUNICATION",
        "simulated_direction": "STOP",
        "actual_motor_command": "STOP",
        "fps": round(fps, 1),
        "inference_latency_ms": round(latency_ms, 2),
    }
    if iot_store is not None:
        iot_store.record_heartbeat(payload)
    elif dashboard_url:
        try:
            req = Request(
                f"{dashboard_url.rstrip('/')}/api/heartbeat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=0.5):
                pass
        except Exception:
            pass


def run_patient_ui(
    args: argparse.Namespace,
    *,
    camera: Optional[CameraSource] = None,
    face_landmarker: Optional[Any] = None,
) -> int:
    import cv2

    embedded_server: Optional[CaregiverDashboardServer] = None
    iot_store: Optional[LocalIoTStateStore] = None
    dashboard_url: Optional[str] = args.dashboard_url

    if args.integrated_dashboard:
        iot_store = LocalIoTStateStore(heartbeat_timeout_s=3.0, duplicate_window_s=5.0)
        embedded_server = CaregiverDashboardServer(host="127.0.0.1", port=args.dashboard_port, store=iot_store)
        embedded_server.start(background=True)
        dashboard_url = embedded_server.url
        print(f"[INFO] Integrated Caregiver Dashboard active at {dashboard_url}")

    layout_val = getattr(args, "layout", "legacy")
    ctrl = PatientCommunicationController(
        dwell_seconds=args.dwell_seconds,
        iot_store=iot_store,
        dashboard_url=dashboard_url,
        enable_tts=args.tts,
        layout_mode=layout_val,
        auto_scan_pages=not bool(getattr(args, "no_auto_scan", False)),
        horizontal_scan_interval_s=float(getattr(args, "scan_seconds", 4.5)),
    )
    safety = SafetyController(SafetyConfig())
    driver = DryRunMotorDriver()
    smoother = GazeCursorSmoother()

    use_gaze = not args.no_camera
    face_lm = face_landmarker
    blink = None
    gaze_engine = None
    active_calibrator = None

    if use_gaze:
        if camera is None:
            camera = OpenCVCamera(
                camera_index=getattr(args, "camera_index", None),
                camera_device=getattr(args, "camera_device", None),
                width=640,
                height=480,
                target_fps=30.0,
                fourcc=args.fourcc,
                buffer_size=args.buffer_size,
            )
        if face_lm is None:
            face_lm = MediaPipeFaceLandmarker(FaceLandmarkerConfig(model_path=args.face_model, num_faces=1))
        blink = TimestampBlinkDetector()
        gaze_engine = GazeInferenceEngine(
            GazeInferenceConfig(
                backend=args.gaze_backend,
                checkpoint_path=args.gazenet_checkpoint,
                allow_geometric_fallback=True,
            )
        )
        gaze_engine.initialize()
        flm_ok = face_lm.is_initialized if hasattr(face_lm, "is_initialized") and face_lm.is_initialized else face_lm.initialize()
        if not flm_ok or not camera.open():
            print("[WARN] Camera/FaceLandmarker unavailable; switching to MOUSE/KB diagnostic mode.", file=sys.stderr)
            use_gaze = False

    headless = bool(getattr(args, "headless", False))
    max_frames = getattr(args, "max_frames", None)
    disp_w, disp_h = (1200, 900)
    is_fullscreen = bool(args.fullscreen)
    mouse_pos: dict[str, Optional[Tuple[float, float]]] = {"xy": (0.5, 0.5)}
    if not headless:
        disp_w, disp_h = create_resizable_window(WINDOW_TITLE, 1200, 900)
        if is_fullscreen:
            cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        def _on_mouse(event, x, y, _flags, _param) -> None:
            cur_w, cur_h = disp_w, disp_h
            try:
                _, _, rw, rh = cv2.getWindowImageRect(WINDOW_TITLE)
                if rw > 10 and rh > 10:
                    cur_w, cur_h = rw, rh
            except Exception:
                pass
            mouse_pos["xy"] = (max(0.0, min(1.0, x / float(cur_w))), max(0.0, min(1.0, y / float(cur_h))))
            if event == cv2.EVENT_LBUTTONDOWN and not use_gaze:
                hit = next((b.label for b in ctrl.buttons if b.contains(*mouse_pos["xy"])), None)
                if hit is not None:
                    ctrl.trigger_button(hit)

        cv2.setMouseCallback(WINDOW_TITLE, _on_mouse)

    calibrating = False
    cal_stage = "FIT"
    cal_idx = 0
    cal_settle_until = 0.0
    fit_yp, fit_xy, val_yp, val_xy = [], [], [], []
    last_t = time.monotonic()
    last_hb_s = 0.0
    hb_seq = 0

    frame_idx = 0
    try:
        driver.send_command(safety.last_packet)
        while max_frames is None or frame_idx < max_frames:
            frame_idx += 1
            now_s = time.monotonic()
            dt_s = max(0.005, min(now_s - last_t, 0.2))
            last_t = now_s

            # Safety invariant: communication mode unconditionally locks physical motors to STOP.
            safety.evaluate(None, camera_ok=True, now_s=now_s)
            driver.send_command(safety.last_packet)

            eye_txt = "UNKNOWN"
            gaze_dir_txt = "UNKNOWN"
            infer_ms = 0.0
            tracking_state = "ACTIVE"
            cursor_xy = mouse_pos["xy"]

            if use_gaze and camera is not None and face_lm is not None and blink is not None and gaze_engine is not None:
                frame = camera.read()
                if frame.is_valid:
                    face_res = face_lm.process_frame(frame)
                    eye_m = blink.update_from_face_result(face_res, now_s)
                    eye_txt = eye_m.state.value
                    gaze_out = gaze_engine.predict(frame.data, face_res, eye_state=eye_m.state, timestamp_s=now_s)
                    gaze_dir_txt = gaze_out.discrete_direction.value
                    infer_ms = face_res.inference_latency_ms + gaze_out.inference_latency_ms
                    yp = (gaze_out.yaw_rad, gaze_out.pitch_rad) if gaze_out.valid else None

                    if calibrating:
                        cur_list = NINE_POINT_SCREEN_TARGETS if cal_stage == "FIT" else INDEPENDENT_VALIDATION_TARGETS
                        if cal_idx >= len(cur_list):
                            if cal_stage == "FIT":
                                cal_stage = "VAL"
                                cal_idx = 0
                                cal_settle_until = now_s + 1.0
                            else:
                                comp = compare_screen_calibrators(
                                    np.array(fit_yp, dtype=np.float32),
                                    np.array(fit_xy, dtype=np.float32),
                                    np.array(val_yp, dtype=np.float32),
                                    np.array(val_xy, dtype=np.float32),
                                    display_size=(disp_w, disp_h),
                                )
                                active_calibrator = comp["calibrator_object"]
                                calibrating = False
                                ctrl.caregiver_feedback = f"Gaze screen calibration ready ({comp['selected_calibrator']})."
                        elif now_s >= cal_settle_until and yp is not None:
                            _, tx, ty = cur_list[cal_idx]
                            if cal_stage == "FIT":
                                fit_yp.append(yp); fit_xy.append((tx, ty))
                                if len([x for x in fit_xy if x == (tx, ty)]) >= 10:
                                    cal_idx += 1; cal_settle_until = now_s + 0.9
                            else:
                                val_yp.append(yp); val_xy.append((tx, ty))
                                if len([x for x in val_xy if x == (tx, ty)]) >= 8:
                                    cal_idx += 1; cal_settle_until = now_s + 0.9
                        cursor_xy, tracking_state = None, "CALIBRATING"
                    else:
                        raw_xy = None
                        if active_calibrator is not None and yp is not None:
                            pred = active_calibrator.predict(np.array([yp], dtype=np.float32))[0]
                            raw_xy = (float(pred[0]), float(pred[1]))
                        cursor_xy, tracking_state = smoother.update(
                            raw_xy,
                            face_detected=face_res.face_detected,
                            eyes_open=(eye_m.state == EyeState.OPEN),
                            now_s=now_s,
                        )
                else:
                    cursor_xy, tracking_state = smoother.update(None, face_detected=False, eyes_open=False, now_s=now_s)

            if not calibrating:
                ctrl.step_cursor(cursor_xy, tracking_state=tracking_state, dt_s=dt_s, is_diagnostic_mouse=(not use_gaze))

            if (now_s - last_hb_s) >= 0.8:
                hb_seq += 1
                _send_iot_heartbeat(
                    iot_store=iot_store,
                    dashboard_url=dashboard_url,
                    seq=hb_seq,
                    eye_state=eye_txt,
                    gaze_dir=gaze_dir_txt,
                    fps=1.0 / dt_s,
                    latency_ms=infer_ms,
                )
                last_hb_s = now_s

            ctrl.poll_caregiver_feedback(now_s)
            win_w, win_h = (disp_w, disp_h) if headless else query_active_window_size(WINDOW_TITLE, disp_w, disp_h)
            xform = DisplayViewportTransform(disp_w, disp_h, win_w, win_h)
            canvas = render_patient_communication_screen(
                ctrl,
                width=disp_w,
                height=disp_h,
                cursor_xy=cursor_xy,
                tracking_state=tracking_state,
                input_mode="GAZE" if use_gaze else "MOUSE/KB",
                eye_state_txt=eye_txt,
                viewport_transform=xform,
            )

            if calibrating:
                cur_list = NINE_POINT_SCREEN_TARGETS if cal_stage == "FIT" else INDEPENDENT_VALIDATION_TARGETS
                if cal_idx < len(cur_list):
                    t_name, tx, ty = cur_list[cal_idx]
                    px, py = xform.norm_to_canvas_px(tx, ty)
                    col = (0, 165, 255) if now_s < cal_settle_until else (0, 255, 255)
                    cv2.circle(canvas, (px, py), 24, col, 3, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), 7, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(canvas, f"{cal_stage}:{t_name}", (max(20, px - 60), max(120, py - 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

            if headless:
                continue
            cv2.imshow(WINDOW_TITLE, canvas)
            key = cv2.waitKey(16) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key == 27:  # ESC cancels pending confirmation first; exits if idle
                if ctrl.pending_confirmation is not None:
                    ctrl.cancel_pending()
                else:
                    break
            elif ord("1") <= key <= ord("8"):
                btn = ctrl.buttons[key - ord("1")]
                ctrl.trigger_button(btn.label)
            elif key in (13, 10) and ctrl.pending_confirmation is not None:
                ctrl.trigger_button(ctrl.pending_confirmation)
            elif key in (ord("+"), ord("=")):
                ctrl.adjust_dwell(0.25)
            elif key in (ord("-"), ord("_")):
                ctrl.adjust_dwell(-0.25)
            elif key in (ord("m"), ord("M")):
                if camera is not None and face_lm is not None and camera.is_opened():
                    use_gaze = not use_gaze
                    smoother.reset()
            elif key in (ord("l"), ord("L")):
                ctrl.cycle_layout_mode()
            elif key in (ord("n"), ord("N")) and ctrl.layout_mode == "horizontal2":
                ctrl.next_horizontal_page()
            elif key in (ord("p"), ord("P")) and ctrl.layout_mode == "horizontal2":
                ctrl.toggle_auto_scan()
            elif key in (ord("c"), ord("C")) and use_gaze:
                calibrating = True
                cal_stage = "FIT"
                cal_idx = 0
                cal_settle_until = now_s + 1.0
                fit_yp.clear(); fit_xy.clear(); val_yp.clear(); val_xy.clear()
                smoother.reset()
            elif key == 198:  # F11 key in OpenCV on Linux X11/XWayland
                is_fullscreen = not is_fullscreen
                cv2.setWindowProperty(
                    WINDOW_TITLE,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                )
        return 0
    finally:
        if embedded_server is not None:
            embedded_server.stop()
        driver.close()
        if face_lm is not None:
            face_lm.close()
        if camera is not None:
            camera.release()
        if not headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS Patient Communication Interface")
    parser.add_argument("--no-camera", action="store_true", help="Mouse & keyboard diagnostic mode")
    parser.add_argument("--fullscreen", action="store_true", help="Launch fullscreen for Pi/tablet display")
    parser.add_argument("--layout", choices=("focus4", "horizontal2", "diagnostic", "legacy"), default="focus4")
    parser.add_argument("--scan-seconds", type=float, default=4.5)
    parser.add_argument("--no-auto-scan", action="store_true")
    parser.add_argument("--dwell-seconds", type=float, default=1.5)
    parser.add_argument("--tts", action="store_true", help="Enable optional local Linux text-to-speech")
    parser.add_argument("--integrated-dashboard", action="store_true", help="Host localhost caregiver dashboard in-process")
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument("--dashboard-url", type=str, default="http://127.0.0.1:8765")
    parser.add_argument("--gaze-backend", choices=tuple(name for name in SUPPORTED_GAZE_BACKENDS if name not in V4_BACKENDS), default="geometric", help="Legacy flow; use Eye Lab or Assist for experimental V4")
    parser.add_argument("--gazenet-checkpoint", type=Path, default=None)
    parser.add_argument("--face-model", type=Path, default=DEFAULT_FACE_MODEL_PATH)
    add_camera_arguments(parser)
    parser.add_argument("--fourcc", type=str, default=None)
    parser.add_argument("--buffer-size", type=int, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_patient_ui(parse_args()))
