"""Standalone P3 eye tracking & gaze calibration preview (DRY-RUN, STOP-only)."""

import argparse
from collections import deque
from pathlib import Path
import sys
import time
from typing import Any, Deque, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.devices import add_camera_arguments
from src.camera import (
    CameraSource,
    OpenCVCamera,
    create_resizable_window,
    draw_hud_panels,
    is_exit_key,
    resize_preserving_aspect,
)
from src.control import SafetyConfig, SafetyController
from src.eye import (
    DEFAULT_FACE_MODEL_PATH,
    FaceLandmarkerConfig,
    MediaPipeFaceLandmarker,
    TimestampBlinkDetector,
)
from src.fusion import FusionConfig, MultimodalInput, SafetyFusionEngine
from src.gaze import (
    DEFAULT_GAZE_CALIBRATION_PATH,
    GazeCalibrationProfile,
    GazeCalibrator,
    GeometricGazeEstimator,
    assess_calibration_quality,
)
from src.hardware import DryRunMotorDriver

WINDOW_TITLE = "NRL_ARGUS - P3 Eye Tracking & Gaze Diagnostic (DRY-RUN STOP)"


def _apply_profile(
    profile: GazeCalibrationProfile,
    gaze_estimator: GeometricGazeEstimator,
    blink_detector: TimestampBlinkDetector,
) -> None:
    gaze_estimator.set_profile(profile)
    blink_detector.close_threshold = profile.calibrated_ear_threshold
    blink_detector.open_threshold = (
        profile.calibrated_ear_threshold + blink_detector.config.hysteresis_margin
    )


def run_eye_diagnostic(
    args: argparse.Namespace,
    *,
    camera: Optional[CameraSource] = None,
    face_landmarker: Optional[Any] = None,
) -> int:
    import cv2

    if camera is None:
        camera = OpenCVCamera(
            camera_index=getattr(args, "camera_index", None),
            camera_device=getattr(args, "camera_device", None),
            width=args.width,
            height=args.height,
            target_fps=args.fps,
        )
    if face_landmarker is None:
        face_landmarker = MediaPipeFaceLandmarker(
            FaceLandmarkerConfig(model_path=args.face_model, num_faces=1)
        )
    blink_detector = TimestampBlinkDetector()
    gaze_estimator = GeometricGazeEstimator()

    calib_notice = "UNCALIBRATED (press [C] to start 5-point calibration)"
    calib_notice_until = 0.0
    if args.calibration_out.is_file():
        try:
            loaded = GazeCalibrationProfile.from_json(args.calibration_out)
            _apply_profile(loaded, gaze_estimator, blink_detector)
            calib_notice = f"CALIBRATED ({loaded.mode}) loaded from {args.calibration_out}"
            print(f"[INFO] Loaded gaze calibration from {args.calibration_out}")
        except Exception as exc:
            print(f"[WARN] Ignored invalid gaze calibration file {args.calibration_out}: {exc}")

    calibrator: Optional[GazeCalibrator] = None
    calib_samples_collected = 0
    target_settle_until = 0.0
    fps_window: Deque[float] = deque(maxlen=30)

    fusion = SafetyFusionEngine(FusionConfig())
    controller = SafetyController(SafetyConfig())
    driver = DryRunMotorDriver()

    headless = bool(getattr(args, "headless", False))
    max_frames = getattr(args, "max_frames", None)
    try:
        driver.send_command(controller.last_packet)
        flm_ok = face_landmarker.is_initialized if hasattr(face_landmarker, "is_initialized") and face_landmarker.is_initialized else face_landmarker.initialize()
        if not flm_ok or not camera.open():
            controller.evaluate(None, camera_ok=False, now_s=time.monotonic())
            driver.send_command(controller.last_packet)
            print("[ERROR] Camera or FaceLandmarker failed to initialize.", file=sys.stderr)
            return 1

        disp_size = (args.width, args.height) if headless else create_resizable_window(WINDOW_TITLE, args.width, args.height)
        disp_w, disp_h = disp_size
        scale_x = disp_w / float(args.width)
        scale_y = disp_h / float(args.height)

        frame_idx = 0
        while max_frames is None or frame_idx < max_frames:
            frame_idx += 1
            frame = camera.read()
            now_s = time.monotonic()
            if not frame.is_valid:
                controller.evaluate(None, camera_ok=False, now_s=now_s)
                driver.send_command(controller.last_packet)
                break

            face_res = face_landmarker.process_frame(frame)
            eye_metrics = blink_detector.update_from_face_result(face_res, now_s)
            gaze_est = gaze_estimator.estimate_from_face_result(
                face_res,
                eye_state=eye_metrics.state,
                timestamp_s=now_s,
            )

            fused = fusion.fuse(
                MultimodalInput(frame=frame, eye=eye_metrics, gaze=gaze_est, timestamp_s=now_s),
                now_s=now_s,
            )
            vetted = controller.evaluate(
                controller.last_packet if fused.emergency_stop else None,
                camera_ok=frame.is_valid,
                now_s=now_s,
            )
            if fused.emergency_stop:
                vetted = controller.trigger_emergency_stop(fused.reason, now_s=now_s)

            canvas = resize_preserving_aspect(frame.data, disp_size)

            # Draw eye & iris landmarks scaled cleanly to display_size
            geom = face_res.eye_geometry
            if geom is not None:
                for pts_arr, col, rad in (
                    (geom.left_eye_px, (0, 220, 120), 3),
                    (geom.right_eye_px, (0, 220, 120), 3),
                    (geom.left_iris_px, (0, 165, 255), 4),
                    (geom.right_iris_px, (0, 165, 255), 4),
                ):
                    if pts_arr is not None:
                        for px, py in pts_arr:
                            cv2.circle(
                                canvas,
                                (int(round(px * scale_x)), int(round(py * scale_y))),
                                rad,
                                col,
                                -1,
                                cv2.LINE_AA,
                            )

            # Interactive calibration target display & sampling
            active_target_prompt = None
            if calibrator is not None:
                target = calibrator.current_target
                if target is None:
                    try:
                        profile = calibrator.finalize()
                        profile.to_json(args.calibration_out)
                        _apply_profile(profile, gaze_estimator, blink_detector)
                        qual = assess_calibration_quality(profile)
                        h_span = qual["horizontal_deadband_span"]
                        calib_notice = f"CALIBRATION SAVED ({qual['quality_grade']}) -> {args.calibration_out}"
                        calib_notice_until = now_s + 5.0
                        print(
                            f"[INFO] Gaze calibration saved to {args.calibration_out} | "
                            f"grade={qual['quality_grade']} h_deadband={h_span:.4f} "
                            f"implied_sep={qual['implied_horizontal_gaze_separation']:.4f} "
                            f"v_span={qual['vertical_deadband_span']:.4f} "
                            f"v_status={qual['vertical_status']}"
                        )
                        if qual["quality_grade"] == "NARROW" or qual["vertical_status"] != "OK":
                            print(f"[WARN] {qual['advice']}", file=sys.stderr)
                    except ValueError as exc:
                        calib_notice = f"CALIBRATION REJECTED: {exc}"
                        calib_notice_until = now_s + 5.0
                        print(f"[WARN] Gaze calibration rejected: {exc}", file=sys.stderr)
                    calibrator = None
                else:
                    t_name, tx, ty = target
                    px_t = int(round(tx * disp_w))
                    py_t = int(round(ty * disp_h))
                    settling = now_s < target_settle_until
                    ring_col = (0, 165, 255) if settling else (0, 255, 255)
                    cv2.circle(canvas, (px_t, py_t), 24, ring_col, 3, cv2.LINE_AA)
                    cv2.circle(canvas, (px_t, py_t), 8, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(
                        canvas,
                        f"LOOK HERE: {t_name}",
                        (max(16, px_t - 95), max(120, py_t - 34)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        ring_col,
                        2,
                        cv2.LINE_AA,
                    )
                    if settling:
                        active_target_prompt = (
                            f"CALIBRATING: Focus eyes on {t_name} ({target_settle_until - now_s:.1f}s)"
                        )
                    else:
                        active_target_prompt = (
                            f"CALIBRATING: Holding {t_name} ({calib_samples_collected}/{args.samples_per_target})"
                        )
                        if (
                            face_res.face_detected
                            and geom is not None
                            and geom.iris_rel_x is not None
                            and geom.iris_rel_y is not None
                            and geom.mean_ear is not None
                        ):
                            calibrator.add_sample(
                                t_name,
                                iris_rel_x=geom.iris_rel_x,
                                iris_rel_y=geom.iris_rel_y,
                                head_yaw_rad=geom.head_yaw_rad,
                                head_pitch_rad=geom.head_pitch_rad,
                                ear=geom.mean_ear,
                                timestamp_s=now_s,
                            )
                            calib_samples_collected += 1
                            if calib_samples_collected >= args.samples_per_target:
                                calibrator.advance_target()
                                calib_samples_collected = 0
                                target_settle_until = time.monotonic() + args.settle_seconds
            elif gaze_estimator.profile.is_calibrated and now_s > calib_notice_until:
                calib_notice = f"CALIBRATED ({gaze_estimator.profile.mode}) | {args.calibration_out}"
            elif not gaze_estimator.profile.is_calibrated and now_s > calib_notice_until:
                calib_notice = "UNCALIBRATED (press [C] to calibrate)"

            fps_window.append(time.monotonic())
            overall_fps = (
                (len(fps_window) - 1) / (fps_window[-1] - fps_window[0])
                if len(fps_window) >= 2 and fps_window[-1] > fps_window[0]
                else 0.0
            )

            ear_txt = (
                f"L={geom.left_ear:.3f} R={geom.right_ear:.3f} Mean={geom.mean_ear:.3f}"
                if geom is not None and geom.left_ear is not None and geom.right_ear is not None
                else (f"Mean={eye_metrics.ear:.3f}" if eye_metrics.ear is not None else "N/A")
            )
            calib_display = active_target_prompt or calib_notice
            header = [
                (f"Face: {'DETECTED' if face_res.face_detected else 'MISSING'} | Eye: {eye_metrics.state.value} | EAR: {ear_txt}", (235, 235, 235)),
                (f"Blinks (1/2/L): {blink_detector.single_blink_count}/{blink_detector.double_blink_count}/{blink_detector.long_blink_count} | Last Blink: {blink_detector.last_blink_duration_s*1000:.0f} ms", (215, 235, 215)),
                (f"Gaze: {gaze_est.direction.value} (conf={gaze_est.confidence:.2f}) | FPS: {overall_fps:.1f} | Face Infer: {face_res.inference_latency_ms:.2f} ms", (235, 235, 235)),
                (f"Calibration: {calib_display}", (0, 255, 255) if calibrator else (120, 240, 160)),
            ]
            footer = [
                (f"Actual Motor Command: {vetted.command.value} (DRY-RUN)", (0, 255, 255)),
                ("Controls: [C] Start 5-Point Calibration | [R] Reset | [Q / ESC] Safe Exit", (215, 215, 215)),
            ]
            draw_hud_panels(
                canvas,
                header_lines=header,
                footer_lines=footer,
                badge_text="CALIBRATING" if calibrator else ("CALIBRATED" if gaze_estimator.profile.is_calibrated else "UNCALIBRATED"),
                badge_color=(0, 140, 220) if calibrator else ((35, 145, 70) if gaze_estimator.profile.is_calibrated else (100, 100, 100)),
            )

            if headless:
                continue
            cv2.imshow(WINDOW_TITLE, canvas)
            key = cv2.waitKey(1) & 0xFF
            if is_exit_key(key):
                break
            elif key in (ord("c"), ord("C")):
                calibrator = GazeCalibrator(mode=args.calib_mode)
                calib_samples_collected = 0
                target_settle_until = time.monotonic() + args.settle_seconds
            elif key in (ord("r"), ord("R")):
                calibrator = None
                gaze_estimator.set_profile(GazeCalibrationProfile())
                calib_notice = "Calibration reset (in-memory); press [C] to recalibrate"
                calib_notice_until = time.monotonic() + 3.0
        return 0
    finally:
        driver.close()
        face_landmarker.close()
        camera.release()
        if not headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS P3 eye tracking diagnostic")
    parser.add_argument("--face-model", type=Path, default=DEFAULT_FACE_MODEL_PATH)
    parser.add_argument("--calibration-out", type=Path, default=DEFAULT_GAZE_CALIBRATION_PATH)
    parser.add_argument("--calib-mode", choices=("5_point", "9_point"), default="5_point")
    parser.add_argument("--samples-per-target", type=int, default=20)
    parser.add_argument("--settle-seconds", type=float, default=1.2)
    add_camera_arguments(parser)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_eye_diagnostic(parse_args()))
