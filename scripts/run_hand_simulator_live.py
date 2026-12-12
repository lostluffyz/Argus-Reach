"""Standalone Live Genuine Hand-Controlled Virtual Robot & Guided 70-Trial Validator (STOP)."""

import argparse
from collections import deque
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_multimodal import resolve_dry_run_motor_packet
from scripts.run_simulator import render_simulator_canvas
from src.camera.devices import add_camera_arguments, camera_label
from src.camera import CameraFrame, CameraSource, CameraStatus, OpenCVCamera, create_resizable_window, is_exit_key
from src.runtime import LatestFrameSlot, configure_bounded_cpu_threads
from src.control import WheelchairCommand
from src.hand import DEFAULT_HAND_MODEL_PATH, HandGestureLabel, HandLandmarkerConfig, HandPrediction, MediaPipeHandLandmarker
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.hand.motion_v4 import ARGUSMotionV4Hybrid
from src.hardware import (
    DEFAULT_ESP32_AP_IP,
    DEFAULT_ESP32_UDP_PORT,
    DryRunMotorDriver,
    ESP32WiFiConfig,
    ESP32WiFiTelemetrySender,
)
from src.runtime.unified_ui import annotate_live_webcam_preview
from src.sim import DifferentialDriveSimulator, SimulatorConfig, step_hand_only_simulator
from src.fusion import MultimodalSafetyStateMachine, StateMachineConfig, SystemState

WINDOW_TITLE = "NRL_ARGUS - Genuine Live Hand-Controlled Robot (PHYSICAL MOTORS DISABLED)"
ALL_SEVEN_CLASSES: Tuple[str, ...] = (
    "open_palm",
    "closed_fist",
    "point_up",
    "point_left",
    "point_right",
    "point_down",
    "other_hand",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS Standalone Live Hand-Controlled Robot Test")
    parser.add_argument("--mode", choices=("ai", "keyboard"), default="ai", help="ai=genuine webcam hands (mouse movement disabled); keyboard=diagnostic")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_V2_SELECTED_CHECKPOINT_PATH)
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL_PATH)
    parser.add_argument("--motion-v4", action="store_true", help="Enable experimental Motion V4 hybrid safety gate (default keeps Hand V2)")
    add_camera_arguments(parser)
    parser.add_argument("--prefer-external-camera", action="store_true", help="Prefer external Logitech C930e without silent fallback")
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--buffer-size", type=int, default=1)
    parser.add_argument("--guided", action="store_true", help="Run 70-trial (10/class) operator-guided validation session")
    parser.add_argument("--trials-per-class", type=int, default=10)
    parser.add_argument("--output-report", type=Path, default=Path("reports/live_hand_validation_70trials.json"))
    parser.add_argument("--no-camera", action="store_true", help="Keyboard-only synthetic mode without webcam")
    parser.add_argument("--headless", action="store_true", help="Headless dry-run check")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--esp32-ip", default=DEFAULT_ESP32_AP_IP, help="ESP32 WiFi AP IP for UDP control packets")
    parser.add_argument("--esp32-port", type=int, default=DEFAULT_ESP32_UDP_PORT, help="ESP32 UDP port (default: 4210)")
    parser.add_argument("--no-esp32-wifi", action="store_true", help="Disable streaming simulator control packets over WiFi UDP")
    return parser.parse_args()


def compute_confusion_and_metrics(
    trials: List[Dict[str, Any]],
    classes: Tuple[str, ...] = ALL_SEVEN_CLASSES,
) -> Dict[str, Any]:
    """Compute per-class precision/recall, confusion matrix, false movement, and STOP latency."""
    idx_map = {c: i for i, c in enumerate(classes)}
    cm = [[0 for _ in classes] for _ in classes]
    false_moves = 0
    stop_latencies_ms: List[float] = []

    for tr in trials:
        true_lbl = tr["true_label"]
        pred_lbl = tr["predicted_label"]
        if true_lbl in idx_map and pred_lbl in idx_map:
            cm[idx_map[true_lbl]][idx_map[pred_lbl]] += 1
        if tr.get("false_movement_activation"):
            false_moves += 1
        if tr.get("stop_latency_ms") is not None:
            stop_latencies_ms.append(float(tr["stop_latency_ms"]))

    per_class: Dict[str, Dict[str, Any]] = {}
    for i, c in enumerate(classes):
        tp = cm[i][i]
        fn = sum(cm[i]) - tp
        fp = sum(cm[r][i] for r in range(len(classes))) - tp
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        per_class[c] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "support": tp + fn,
        }
    total = len(trials)
    correct = sum(cm[i][i] for i in range(len(classes)))
    return {
        "total_trials": total,
        "accuracy": round(correct / float(total), 4) if total > 0 else 0.0,
        "false_movement_activations": false_moves,
        "mean_stop_response_latency_ms": round(float(np.mean(stop_latencies_ms)), 2) if stop_latencies_ms else None,
        "per_class": per_class,
        "confusion_matrix_labels": list(classes),
        "confusion_matrix": cm,
    }


def run_live_hand_simulator(
    args: argparse.Namespace,
    *,
    camera: Optional[CameraSource] = None,
    hand_landmarker: Optional[Any] = None,
) -> int:
    sim = DifferentialDriveSimulator(SimulatorConfig())
    sm = MultimodalSafetyStateMachine(StateMachineConfig(temporal_confirmation_s=0.25))
    driver = DryRunMotorDriver()
    wifi_sender = ESP32WiFiTelemetrySender(
        ESP32WiFiConfig(
            host=getattr(args, "esp32_ip", DEFAULT_ESP32_AP_IP),
            port=int(getattr(args, "esp32_port", DEFAULT_ESP32_UDP_PORT)),
            enabled=not bool(getattr(args, "no_esp32_wifi", False)) and not bool(args.headless),
        )
    )
    is_ai_mode = (args.mode == "ai") and (not args.no_camera)

    cam: Optional[CameraSource] = camera
    hlm: Optional[Any] = hand_landmarker
    clf: Optional[HandGestureClassifier] = None
    motion_v4: Optional[ARGUSMotionV4Hybrid] = None
    cam_ok = False
    model_ok = False

    is_arm64 = platform.machine().lower() in ("aarch64", "arm64")
    if is_arm64:
        configure_bounded_cpu_threads(2)

    if is_ai_mode:
        if cam is None:
            cam_idx = getattr(args, "camera_index", None)
            cam_dev = getattr(args, "camera_device", None)
            pref_hint = "C930e" if (getattr(args, "prefer_external_camera", False) and cam_idx is None and not cam_dev) else None
            cam = OpenCVCamera(
                camera_index=cam_idx,
                camera_device=cam_dev,
                preferred_name_hint=pref_hint,
                width=640,
                height=480,
                target_fps=30.0,
                fourcc=args.fourcc,
                buffer_size=args.buffer_size,
            )
        if hlm is None:
            hlm = MediaPipeHandLandmarker(HandLandmarkerConfig(model_path=args.hand_model, num_hands=(1 if is_arm64 else 2)))
        clf = HandGestureClassifier(HandClassifierConfig(checkpoint_path=args.checkpoint))
        if getattr(args, "motion_v4", False):
            motion_v4 = ARGUSMotionV4Hybrid(v2_checkpoint=args.checkpoint)
            model_ok = (hlm.is_initialized if hasattr(hlm, "is_initialized") and hlm.is_initialized else hlm.initialize()) and motion_v4.initialize() and clf.initialize()
        else:
            hlm_ok = hlm.is_initialized if hasattr(hlm, "is_initialized") and hlm.is_initialized else hlm.initialize()
            model_ok = hlm_ok and clf.initialize()
        cam_ok = cam.open()
        if not (model_ok and cam_ok):
            if not cam_ok:
                print(f"[CAMERA] {getattr(cam, 'last_error', None) or 'Capture source failed to open'}", file=sys.stderr)
            if not model_ok:
                print("[HAND MODEL] Verify the Hand Landmarker and Hand V2 checkpoint files.", file=sys.stderr)
            cam.release()
            hlm.close()
            driver.close()
            return 1

    disp_w, disp_h = (1280, 900)
    if not args.headless:
        disp_w, disp_h = create_resizable_window(WINDOW_TITLE, 1280, 900)

    # Disable mouse control completely in genuine AI mode
    kb_cmd = WheelchairCommand.STOP
    kb_armed = False
    kb_estop = False
    if cam_ok:
        print(f"[CAMERA] {camera_label(cam)}")

    use_slot = is_ai_mode and cam_ok and camera is None and cam is not None
    slot: Optional[LatestFrameSlot] = LatestFrameSlot(cam) if use_slot else None
    if slot is not None:
        slot.start()
    fps_win: Deque[float] = deque(maxlen=30)
    prev_t = time.monotonic()
    frame_idx = 0

    # Guided 10-trials/class state (operator presses Space/Enter when ready for a trial, never fabricated)
    guided_active = bool(args.guided)
    guided_cls_idx = 0
    guided_trial_num = 1
    guided_trials: List[Dict[str, Any]] = []
    trial_pending_record = False
    stop_transition_start: Optional[float] = None
    last_moving = False

    try:
        driver.send_command(sm.controller.last_packet)
        while args.max_frames is None or frame_idx < args.max_frames:
            frame_idx += 1
            now_s = time.monotonic()
            dt = max(0.005, min(now_s - prev_t, 0.2))
            prev_t = now_s

            frame: Optional[CameraFrame] = None
            sim_s = None
            hand_detected = False
            hand_landmarks = None
            raw_lbl = "NO_HAND"
            stable_lbl = "NO_HAND"
            top3_str = "N/A"
            conf_val = 0.0
            rej_reason = "none"
            handed_lbl = "UNKNOWN"
            handed_conf = 0.0
            proposed = WheelchairCommand.STOP
            accepted = WheelchairCommand.STOP
            state_lbl = sm.state.value
            infer_ms = 0.0

            if is_ai_mode and cam is not None and hlm is not None and clf is not None:
                frame = slot.take_latest() if slot is not None else cam.read()
                if frame is None:
                    time.sleep(0.005)
                    continue
                if not frame.is_valid:
                    sm.trigger_fault("camera_read_failed", now_s=now_s)
                    sim.step(WheelchairCommand.STOP, dt, simulated_armed=False, emergency_stop=False, mode="AI_CAMERA_LOST")
                    continue

                hres = hlm.process_frame(frame)
                if motion_v4 is not None:
                    t_mv0 = time.perf_counter()
                    mv4 = motion_v4.step(hres, image_width=frame.width, image_height=frame.height, now_s=now_s, armed=True)
                    infer_ms = hres.inference_latency_ms + (time.perf_counter() - t_mv0) * 1000.0
                    hand_detected = hres.hand_detected
                    hand_landmarks = hres.landmarks if hres.hand_detected else None
                    raw_lbl = mv4.v2_label
                    stable_lbl = mv4.gesture.value
                    conf_val = float(mv4.confidence)
                    handed_lbl = str(getattr(hres, "handedness", None) or "UNKNOWN")
                    handed_conf = float(getattr(hres, "handedness_score", 0.0) or 0.0)
                    top3_str = f"v2={mv4.v2_label}:{mv4.v2_confidence:.2f} | geo={mv4.geometric_label}"
                    rej_reason = mv4.reason
                    hand_pred_for_sm = HandPrediction(
                        gesture=mv4.gesture,
                        confidence=float(mv4.confidence),
                        timestamp_s=now_s,
                        hand_detected=hres.hand_detected,
                        valid=bool(hres.valid and not mv4.ood_rejected and not mv4.stale_rejected),
                    )
                else:
                    cls_out = clf.classify(hres, image_width=frame.width, image_height=frame.height, now_s=now_s)
                    infer_ms = hres.inference_latency_ms + cls_out.inference_latency_ms
                    hand_detected = hres.hand_detected
                    hand_landmarks = hres.landmarks if hres.hand_detected else None
                    raw_lbl = cls_out.raw_label.value
                    stable_lbl = cls_out.stable_label.value
                    conf_val = float(cls_out.probabilities.get(raw_lbl, 0.0))
                    handed_lbl = getattr(cls_out, "handedness", "UNKNOWN") or "UNKNOWN"
                    handed_conf = float(getattr(cls_out, "handedness_confidence", 0.0) or 0.0)
                    top3_str = " | ".join(f"{k}:{v:.2f}" for k, v in cls_out.top3_probabilities) or "N/A"
                    rej_reason = cls_out.rejected_reason or "accepted"
                    hand_pred_for_sm = cls_out.prediction

                dec, sim_s = step_hand_only_simulator(
                    sm,
                    sim,
                    frame=frame,
                    hand_prediction=hand_pred_for_sm,
                    hand_model_available=clf.is_ready,
                    dt_s=dt,
                    now_s=now_s,
                )
                driver.send_command(resolve_dry_run_motor_packet(dec.enforced_packet, now_s))
                proposed = dec.proposed_intent
                accepted = dec.enforced_packet.command
                state_lbl = dec.state.value
                if dec.reason not in ("ok", "accepted", "confirmed"):
                    rej_reason = f"{rej_reason} | sm={dec.reason}"

                if last_moving and accepted == WheelchairCommand.STOP and stop_transition_start is not None:
                    stop_lat = (now_s - stop_transition_start) * 1000.0
                else:
                    stop_lat = None
                if accepted != WheelchairCommand.STOP:
                    last_moving = True
                    stop_transition_start = now_s if raw_lbl in ("open_palm", "no_hand", "closed_fist") else None
                else:
                    last_moving = False

                if guided_active and trial_pending_record:
                    true_c = ALL_SEVEN_CLASSES[guided_cls_idx]
                    pred_rec = raw_lbl if raw_lbl in ALL_SEVEN_CLASSES else "other_hand"
                    false_mv = (
                        true_c in ("open_palm", "closed_fist", "other_hand")
                        and accepted in (WheelchairCommand.FORWARD, WheelchairCommand.BACKWARD, WheelchairCommand.LEFT, WheelchairCommand.RIGHT)
                    )
                    guided_trials.append({
                        "trial": guided_trial_num,
                        "true_label": true_c,
                        "predicted_label": pred_rec,
                        "stable_label": stable_lbl,
                        "confidence": round(conf_val, 3),
                        "accepted_command": accepted.value,
                        "false_movement_activation": false_mv,
                        "stop_latency_ms": stop_lat,
                    })
                    trial_pending_record = False
                    guided_trial_num += 1
                    if guided_trial_num > args.trials_per_class:
                        guided_trial_num = 1
                        guided_cls_idx += 1
                        if guided_cls_idx >= len(ALL_SEVEN_CLASSES):
                            guided_active = False
                            summary = {
                                "report_scope": "GENUINE_LIVE_GUIDED_HAND_VALIDATION",
                                "checkpoint": str(args.checkpoint),
                                "metrics": compute_confusion_and_metrics(guided_trials),
                                "trials": guided_trials,
                            }
                            args.output_report.parent.mkdir(parents=True, exist_ok=True)
                            args.output_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                            print(f"[SAVED] Genuine 7-class validation report -> {args.output_report}")
            else:
                frame = CameraFrame(np.zeros((480, 640, 3), dtype=np.uint8), 640, 480, now_s, frame_idx, CameraStatus.OK)
                state_lbl = "EMERGENCY_STOP" if kb_estop else ("ARMED" if kb_armed else "DISARMED")
                accepted = kb_cmd if (kb_armed and not kb_estop) else WheelchairCommand.STOP
                proposed = kb_cmd
                rej_reason = "keyboard_diagnostic"
                sim.step(accepted, dt, simulated_armed=kb_armed, emergency_stop=kb_estop, mode="KEYBOARD_DIAGNOSTIC")
                driver.send_command(resolve_dry_run_motor_packet(sm.controller.last_packet, now_s))

            fps_win.append(time.monotonic())
            fps_val = (len(fps_win) - 1) / max(1e-3, fps_win[-1] - fps_win[0]) if len(fps_win) >= 2 else 0.0
            wifi_sender.send_simulator_state(
                cmd=accepted.value,
                state=state_lbl,
                estop=(state_lbl == "EMERGENCY_STOP"),
                speed_mps=getattr(sim_s, "linear_velocity_mps", 0.0),
                now_s=now_s,
            )

            if not args.headless:
                preview = annotate_live_webcam_preview(
                    frame.data if frame is not None else None,
                    hand_landmarks=hand_landmarks,
                    is_genuine_webcam=is_ai_mode,
                    width=320,
                    height=240,
                )
                canvas = render_simulator_canvas(
                    sim,
                    width=disp_w,
                    height=disp_h,
                    proposed_intent=proposed,
                    state_label=state_lbl,
                    gesture_txt=f"{stable_lbl} (raw={raw_lbl} c={conf_val:.2f})",
                    gaze_txt="ISOLATED",
                    reason_txt=rej_reason[:70],
                    camera_preview=preview,
                    hand_raw_label=raw_lbl,
                    hand_confidence=conf_val,
                    handedness_txt=handed_lbl,
                    handedness_confidence=handed_conf,
                    tracking_notes=(
                        f"Camera {'OK' if cam_ok else 'OFF'} / Hand {'YES' if hand_detected else 'NO'}",
                        f"Top predictions: {top3_str}",
                        f"{fps_val:.1f} FPS / {infer_ms:.1f} ms",
                    ),
                    key_legend=(
                        "[K] Arm sim  [E] E-STOP  [R] Reset to disarmed  [Q] Exit"
                        + ("  [WASD] Simulate  [Space] STOP" if not is_ai_mode else "")
                    ),
                )
                if guided_active and "EMERGENCY_STOP" not in state_lbl and guided_cls_idx < len(ALL_SEVEN_CLASSES):
                    gmsg = (
                        f"GUIDED TEST: Show '{ALL_SEVEN_CLASSES[guided_cls_idx].upper()}' "
                        f"Trial {guided_trial_num}/{args.trials_per_class} -> Press [ENTER] to capture trial"
                    )
                    cv2.rectangle(canvas, (10, 128), (disp_w - 10, 160), (20, 95, 165), -1)
                    cv2.putText(canvas, gmsg, (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

                cv2.imshow(WINDOW_TITLE, canvas)
                key = cv2.waitKey(1) & 0xFF
                if is_exit_key(key):
                    break
                elif key in (ord("k"), ord("K")):
                    if is_ai_mode:
                        if sm.state == SystemState.DISARMED:
                            sm.arm()
                        elif sm.state == SystemState.ARMED:
                            sm.disarm()
                    elif not kb_estop:
                        kb_armed = not kb_armed
                elif key in (ord("e"), ord("E")):
                    if is_ai_mode:
                        sm.trigger_emergency_stop("manual_estop", now_s=now_s)
                    else:
                        kb_estop = True
                        kb_armed = False
                        kb_cmd = WheelchairCommand.STOP
                elif key in (ord("r"), ord("R")):
                    if is_ai_mode:
                        if sm.state == SystemState.FAULT:
                            sm.clear_fault(now_s=now_s)
                        else:
                            sm.reset_emergency_stop(now_s=now_s)
                    else:
                        kb_estop = False
                        kb_armed = False
                elif key in (10, 13) and guided_active:
                    trial_pending_record = True
                elif not is_ai_mode:
                    if key in (ord("w"), ord("W")):
                        kb_cmd = WheelchairCommand.FORWARD
                    elif key in (ord("s"), ord("S")):
                        kb_cmd = WheelchairCommand.BACKWARD
                    elif key in (ord("a"), ord("A")):
                        kb_cmd = WheelchairCommand.LEFT
                    elif key in (ord("d"), ord("D")):
                        kb_cmd = WheelchairCommand.RIGHT
                    elif key == ord(" "):
                        kb_cmd = WheelchairCommand.STOP
    finally:
        if slot is not None:
            slot.stop()
        if cam is not None:
            cam.release()
        if hlm is not None:
            hlm.close()
        wifi_sender.close()
        driver.close()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


def main() -> int:
    return run_live_hand_simulator(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
