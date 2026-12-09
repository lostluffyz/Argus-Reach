"""Unified P4 multimodal diagnostic runner (single camera, dry-run STOP-enforced)."""

import argparse
from collections import deque
from pathlib import Path
import sys
import time
from typing import Any, Deque, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.devices import add_camera_arguments, camera_label
from src.camera import (
    CameraSource,
    OpenCVCamera,
    create_resizable_window,
    draw_hud_panels,
    is_exit_key,
    resize_preserving_aspect,
)
from src.control import CommandPacket, WheelchairCommand
from src.eye import (
    DEFAULT_FACE_MODEL_PATH,
    FaceLandmarkerConfig,
    MediaPipeFaceLandmarker,
    TimestampBlinkDetector,
)
from src.fusion import (
    CaregiverCommunicator,
    CommunicationIntent,
    MultimodalInput,
    MultimodalSafetyStateMachine,
    StateMachineConfig,
    SystemState,
)
from src.gaze import (
    DEFAULT_GAZE_CALIBRATION_PATH,
    GazeCalibrationProfile,
    GeometricGazeEstimator,
)
from src.hand import (
    DEFAULT_HAND_MODEL_PATH,
    HAND_CONNECTIONS,
    HandLandmarkerConfig,
    MediaPipeHandLandmarker,
)
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.model import DEFAULT_SELECTED_CHECKPOINT_PATH, DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.hardware import DryRunMotorDriver

WINDOW_TITLE = "NRL_ARGUS - P4 Multimodal Diagnostics (DRY-RUN)"


def resolve_dry_run_motor_packet(enforced_packet: CommandPacket, now_s: float) -> CommandPacket:
    """Enforce STOP on the dry-run motor sink even when ARMED state machine authorizes intent."""
    if enforced_packet.command == WheelchairCommand.STOP:
        return enforced_packet
    return CommandPacket(
        command=WheelchairCommand.STOP,
        reason=f"dry_run_stop_lock:{enforced_packet.reason}",
        confidence=0.0,
        timestamp_s=now_s,
        emergency_stop=enforced_packet.emergency_stop,
        source="dry_run_lock",
    )

COMM_KEYS = {
    ord("1"): CommunicationIntent.WATER,
    ord("2"): CommunicationIntent.FOOD,
    ord("3"): CommunicationIntent.MEDICINE,
    ord("4"): CommunicationIntent.ASSISTANCE,
    ord("5"): CommunicationIntent.REPOSITION_COMFORT,
    ord("6"): CommunicationIntent.CLEAR_ALERT,
}


def run_multimodal_diagnostics(
    args: argparse.Namespace,
    *,
    camera: Optional[CameraSource] = None,
    hand_landmarker: Optional[Any] = None,
    face_landmarker: Optional[Any] = None,
) -> int:
    import cv2

    if camera is None:
        camera = OpenCVCamera(
            camera_index=getattr(args, "camera_index", None), camera_device=getattr(args, "camera_device", None),
            width=args.width,
            height=args.height,
            target_fps=args.fps,
        )
    if hand_landmarker is None:
        hand_landmarker = MediaPipeHandLandmarker(
            HandLandmarkerConfig(model_path=args.hand_model, num_hands=1)
        )
    if face_landmarker is None:
        face_landmarker = MediaPipeFaceLandmarker(
            FaceLandmarkerConfig(model_path=args.face_model, num_faces=1)
        )
    classifier = HandGestureClassifier(HandClassifierConfig(checkpoint_path=args.checkpoint))
    blink_detector = TimestampBlinkDetector()
    gaze_estimator = GeometricGazeEstimator()

    if args.gaze_calibration is not None and Path(args.gaze_calibration).is_file():
        try:
            profile = GazeCalibrationProfile.from_json(Path(args.gaze_calibration))
            gaze_estimator.set_profile(profile)
            blink_detector.close_threshold = profile.calibrated_ear_threshold
            blink_detector.open_threshold = (
                profile.calibrated_ear_threshold + blink_detector.config.hysteresis_margin
            )
            print(f"[INFO] Loaded gaze calibration from {args.gaze_calibration}")
        except Exception as exc:
            print(
                f"[WARN] Gaze calibration file invalid ({args.gaze_calibration}: {exc}); "
                "gaze steering disabled safely."
            )
    else:
        print(
            f"[INFO] Gaze calibration file not found at {args.gaze_calibration}; "
            "run `python scripts/test_eye_tracking.py` and press [C] to calibrate."
        )

    state_machine = MultimodalSafetyStateMachine(StateMachineConfig())
    communicator = CaregiverCommunicator()
    driver = DryRunMotorDriver()
    fps_window: Deque[float] = deque(maxlen=30)

    headless = bool(getattr(args, "headless", False))
    max_frames = getattr(args, "max_frames", None)
    try:
        driver.send_command(state_machine.controller.last_packet)
        hand_ready = hand_landmarker.is_initialized if hasattr(hand_landmarker, "is_initialized") and hand_landmarker.is_initialized else hand_landmarker.initialize()
        face_ready = face_landmarker.is_initialized if hasattr(face_landmarker, "is_initialized") and face_landmarker.is_initialized else face_landmarker.initialize()
        cls_ready = classifier.initialize()

        if not camera.open():
            detail = getattr(camera, "last_error", None)
            if detail:
                print(f"[CAMERA] {detail}", file=sys.stderr)
            state_machine.trigger_fault("camera_open_failed", now_s=time.monotonic())
            driver.send_command(state_machine.controller.last_packet)
            print(f"[ERROR] Camera failed to open: {camera.last_error}", file=sys.stderr)
            return 1

        if not cls_ready:
            print(f"[INFO] Hand classifier disabled safely: {classifier.last_error}")

        disp_size = (args.width, args.height) if headless else create_resizable_window(WINDOW_TITLE, args.width, args.height)
        disp_w, disp_h = disp_size
        scale_x = disp_w / float(args.width)
        scale_y = disp_h / float(args.height)

        frame_idx = 0
        print(f"[CAMERA] {camera_label(camera)}")
        while max_frames is None or frame_idx < max_frames:
            frame_idx += 1
            frame = camera.read()
            now_s = time.monotonic()

            hand_res = hand_landmarker.process_frame(frame) if hand_ready and frame.is_valid else None
            cls_out = (
                classifier.classify(
                    hand_res,
                    image_width=frame.width,
                    image_height=frame.height,
                    now_s=now_s,
                )
                if cls_ready and hand_res is not None
                else None
            )
            face_res = face_landmarker.process_frame(frame) if face_ready and frame.is_valid else None
            eye_metrics = blink_detector.update_from_face_result(face_res, now_s) if face_ready else None
            gaze_est = (
                gaze_estimator.estimate_from_face_result(
                    face_res,
                    eye_state=eye_metrics.state,
                    timestamp_s=now_s,
                )
                if face_ready and eye_metrics is not None
                else None
            )

            decision = state_machine.step(
                MultimodalInput(
                    frame=frame,
                    hand=cls_out.prediction if cls_out is not None else None,
                    eye=eye_metrics,
                    gaze=gaze_est,
                    timestamp_s=now_s,
                ),
                hand_model_available=cls_ready,
                eye_available=face_ready,
                gaze_calibrated=gaze_estimator.profile.is_calibrated,
                now_s=now_s,
            )

            enforced_pkt = decision.enforced_packet
            motor_pkt = resolve_dry_run_motor_packet(enforced_pkt, now_s)
            driver.send_command(motor_pkt)
            actual_cmd = driver.current_command

            if not frame.is_valid:
                break

            fps_window.append(time.monotonic())
            overall_fps = (
                (len(fps_window) - 1) / (fps_window[-1] - fps_window[0])
                if len(fps_window) >= 2 and fps_window[-1] > fps_window[0]
                else 0.0
            )

            canvas = resize_preserving_aspect(frame.data, disp_size)
            if hand_res is not None and hand_res.valid and hand_res.hand_detected and hand_res.landmarks is not None:
                pts = [
                    (
                        max(0, min(disp_w - 1, int(round(float(x) * disp_w)))),
                        max(0, min(disp_h - 1, int(round(float(y) * disp_h)))),
                    )
                    for x, y, _ in hand_res.landmarks
                ]
                for s_idx, e_idx in HAND_CONNECTIONS:
                    cv2.line(canvas, pts[s_idx], pts[e_idx], (0, 220, 120), 3, cv2.LINE_AA)
                for px, py in pts:
                    cv2.circle(canvas, (px, py), 5, (255, 220, 0), -1, cv2.LINE_AA)

            if face_res is not None and face_res.eye_geometry is not None:
                geom = face_res.eye_geometry
                for arr, col in (
                    (geom.left_eye_px, (0, 200, 120)),
                    (geom.right_eye_px, (0, 200, 120)),
                    (geom.left_iris_px, (0, 165, 255)),
                    (geom.right_iris_px, (0, 165, 255)),
                ):
                    if arr is not None:
                        for px, py in arr:
                            cv2.circle(
                                canvas,
                                (int(round(px * scale_x)), int(round(py * scale_y))),
                                3,
                                col,
                                -1,
                                cv2.LINE_AA,
                            )

            av = decision.availability
            gesture_txt = cls_out.stable_label.value if cls_out else "DISABLED (NO CKPT)"
            eye_txt = eye_metrics.state.value if eye_metrics else "DISABLED"
            gaze_txt = (
                f"{gaze_est.direction.value}"
                if gaze_est and gaze_estimator.profile.is_calibrated
                else "UNCALIBRATED"
            )
            comm_txt = (
                f"Active={communicator.active_alert.intent.value}"
                if communicator.active_alert
                else (f"Selected={communicator.selected_intent.value}" if communicator.selected_intent else "None")
            )
            header = [
                (f"Fusion State: {decision.state.value} | Reason: {decision.reason} | FPS: {overall_fps:.1f}", (240, 240, 240)),
                (f"Avail [Cam/Hand/Eye/Gaze]: {int(av.camera_available)}/{int(av.hand_available)}/{int(av.eye_available)}/{int(av.gaze_available)}", (215, 235, 215)),
                (f"Hand: {gesture_txt} ({decision.hand_confidence:.2f}) | Eye: {eye_txt} ({decision.eye_confidence:.2f}) | Gaze: {gaze_txt} ({decision.gaze_confidence:.2f})", (235, 235, 235)),
                (f"Proposed: {decision.proposed_intent.value} | SM Output: {enforced_pkt.command.value} | Motor Out: {actual_cmd.value} (DRY-RUN)", (0, 255, 255)),
            ]
            footer = [
                (f"Communication Status: {comm_txt}", (160, 230, 255)),
                ("Keys: [A] Arm/Disarm | [M] Comm Mode | [1-6 + Enter] Caregiver Req | [E] E-STOP | [R] Reset | [Q/ESC] Exit", (215, 215, 215)),
            ]
            badge_col = (
                (0, 0, 200)
                if decision.state in (SystemState.EMERGENCY_STOP, SystemState.FAULT)
                else ((35, 145, 70) if decision.state == SystemState.ARMED else (40, 120, 180))
            )
            draw_hud_panels(
                canvas,
                header_lines=header,
                footer_lines=footer,
                badge_text=decision.state.value,
                badge_color=badge_col,
            )

            if headless:
                continue
            cv2.imshow(WINDOW_TITLE, canvas)
            key = cv2.waitKey(1) & 0xFF
            if is_exit_key(key):
                break
            elif key in (ord("a"), ord("A")):
                if state_machine.state == SystemState.DISARMED:
                    state_machine.arm()
                elif state_machine.state == SystemState.ARMED:
                    state_machine.disarm()
            elif key in (ord("m"), ord("M")):
                if state_machine.state == SystemState.COMMUNICATION:
                    state_machine.exit_communication_mode()
                else:
                    state_machine.enter_communication_mode()
            elif key in (ord("e"), ord("E")):
                state_machine.trigger_emergency_stop("keyboard_estop", now_s=now_s)
            elif key in (ord("r"), ord("R")):
                if state_machine.state == SystemState.EMERGENCY_STOP:
                    state_machine.reset_emergency_stop(now_s=now_s)
                elif state_machine.state == SystemState.FAULT:
                    state_machine.clear_fault(now_s=now_s)
            elif state_machine.state == SystemState.COMMUNICATION:
                if key in COMM_KEYS:
                    communicator.select(COMM_KEYS[key])
                elif key in (13, 10, ord(" ")):
                    communicator.confirm(now_s=now_s)
        return 0
    finally:
        driver.close()
        hand_landmarker.close()
        face_landmarker.close()
        camera.release()
        if not headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    default_ckpt = (
        DEFAULT_V2_SELECTED_CHECKPOINT_PATH
        if DEFAULT_V2_SELECTED_CHECKPOINT_PATH.is_file()
        else DEFAULT_SELECTED_CHECKPOINT_PATH
    )
    parser = argparse.ArgumentParser(description="NRL_ARGUS P4 multimodal diagnostic runner")
    parser.add_argument("--checkpoint", type=Path, default=default_ckpt)
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL_PATH)
    parser.add_argument("--face-model", type=Path, default=DEFAULT_FACE_MODEL_PATH)
    parser.add_argument("--gaze-calibration", type=Path, default=DEFAULT_GAZE_CALIBRATION_PATH)
    add_camera_arguments(parser)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_multimodal_diagnostics(parse_args()))
