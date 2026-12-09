"""Interactive shared-webcam Eye-Gaze Screen Cursor & Communication UI (physical motors DISABLED)."""

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np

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
)
from src.control import SafetyConfig, SafetyController
from src.eye import (
    DEFAULT_FACE_MODEL_PATH,
    EyeState,
    FaceLandmarkerConfig,
    MediaPipeFaceLandmarker,
    TimestampBlinkDetector,
)
from src.gaze.v4_release import V4_BACKENDS
from src.gaze import (
    DEFAULT_GAZE_CALIBRATION_PATH,
    SUPPORTED_GAZE_BACKENDS,
    GazeInferenceConfig,
    GazeInferenceEngine,
    extract_screen_feature_vector,
)
from src.gaze.screen_calibration import (
    INDEPENDENT_VALIDATION_TARGETS,
    NINE_POINT_SCREEN_TARGETS,
    SIXTEEN_POINT_SCREEN_TARGETS,
    FixationDetector,
    GazeCursorSmoother,
    build_large_communication_tiles,
    compare_screen_calibrators,
    evaluate_four_quadrant_reliability,
    load_screen_calibration,
    rolling_cursor_jitter_px,
    save_screen_calibration,
    screen_calibration_path_for_backend,
)
from src.hardware import DryRunMotorDriver

WINDOW_TITLE = "NRL_ARGUS - Gaze Screen Cursor & Communication (NO MOVEMENT / STOP)"


def run_gaze_cursor_ui(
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
            width=640,
            height=480,
            target_fps=30.0,
            fourcc=args.fourcc,
            buffer_size=args.buffer_size,
        )
    face_lm = face_landmarker or MediaPipeFaceLandmarker(FaceLandmarkerConfig(model_path=args.face_model, num_faces=1))
    blink = TimestampBlinkDetector()
    gaze_engine = GazeInferenceEngine(
        GazeInferenceConfig(
            backend=args.gaze_backend,
            checkpoint_path=args.gazenet_checkpoint,
            gaze_calibration_path=DEFAULT_GAZE_CALIBRATION_PATH,
            allow_geometric_fallback=True,
        )
    )
    controller = SafetyController(SafetyConfig())
    driver = DryRunMotorDriver()
    tiles = build_large_communication_tiles()
    smoother = GazeCursorSmoother()
    fixation_det = FixationDetector()

    targets = SIXTEEN_POINT_SCREEN_TARGETS if args.calib_points == 16 else NINE_POINT_SCREEN_TARGETS
    calibrating = False
    cal_stage = "FIT"
    cal_idx = 0
    cal_settle_until = 0.0
    fit_yp, fit_xy, val_yp, val_xy = [], [], [], []
    active_calibrator = None
    gaze_selection_allowed = False
    cal_summary_txt = "CALIBRATION REQUIRED (press [C] for 9/16-pt + 4-pt validation)"
    fallback_mode = True
    last_selected_req = "None"
    dwell_tile: Optional[str] = None
    dwell_elapsed_s: float = 0.0
    last_frame_s = time.monotonic()

    try:
        driver.send_command(controller.last_packet)
        gaze_engine.initialize()
        cal_path = screen_calibration_path_for_backend(gaze_engine.active_backend)
        loaded_cal = load_screen_calibration(
            cal_path,
            require_current_schema=True,
            expected_backend=gaze_engine.active_backend,
        )
        if loaded_cal is not None:
            active_calibrator = loaded_cal["calibrator"]
            gaze_selection_allowed = (loaded_cal["recommended_mode"] == "CONTINUOUS_CURSOR") or bool(loaded_cal["discrete_fallback_enabled"])
            fallback_mode = (loaded_cal["recommended_mode"] != "CONTINUOUS_CURSOR")
            cal_summary_txt = f"Loaded {gaze_engine.active_backend} cal (RMSE={loaded_cal['validation_rmse_norm']:.3f}, allow={gaze_selection_allowed})"
        elif gaze_engine.active_backend == "geometric" and not gaze_engine.calibration_compatible:
            cal_summary_txt = f"STALE/MISSING v3 calibration ({gaze_engine.calibration_profile.calibration_schema_version}): press [C]"
        flm_ok = face_lm.is_initialized if hasattr(face_lm, "is_initialized") and face_lm.is_initialized else face_lm.initialize()
        if not flm_ok or not camera.open():
            print("[ERROR] Camera or FaceLandmarker failed to open.", file=sys.stderr)
            return 1

        headless = bool(getattr(args, "headless", False))
        max_frames = getattr(args, "max_frames", None)
        disp_w, disp_h = (1200, 900) if headless else create_resizable_window(WINDOW_TITLE, 1200, 900)
        frame_idx = 0
        while max_frames is None or frame_idx < max_frames:
            frame_idx += 1
            frame = camera.read()
            now_s = time.monotonic()
            dt_s = max(0.0, min(now_s - last_frame_s, 0.2))
            last_frame_s = now_s

            # Safety invariant: eye-cursor mode strictly keeps physical wheelchair STOP.
            controller.evaluate(None, camera_ok=frame.is_valid, now_s=now_s)
            driver.send_command(controller.last_packet)
            if not frame.is_valid:
                break

            face_res = face_lm.process_frame(frame)
            eye_m = blink.update_from_face_result(face_res, now_s)
            gaze_out = gaze_engine.predict(
                frame.data,
                face_res,
                eye_state=eye_m.state,
                timestamp_s=now_s,
                raw_face_landmarks=getattr(face_lm, "last_raw_landmarks", None),
            )
            feat_vec = extract_screen_feature_vector(face_res, gaze_out)

            raw_xy = None
            if not calibrating and active_calibrator is not None and feat_vec is not None and len(feat_vec) == active_calibrator.input_dim:
                pred = active_calibrator.predict(feat_vec[None, ...])[0]
                raw_xy = (float(pred[0]), float(pred[1]))
            elif not calibrating and gaze_out.valid and gaze_out.yaw_rad is not None and gaze_out.pitch_rad is not None:
                raw_xy = (
                    max(0.0, min(1.0, 0.5 + float(gaze_out.yaw_rad) / 0.16)),
                    max(0.0, min(1.0, 0.5 - float(gaze_out.pitch_rad) / 0.14)),
                )

            cursor_xy, tracking_state = smoother.update(
                raw_xy,
                face_detected=face_res.face_detected,
                eyes_open=(eye_m.state == EyeState.OPEN),
                now_s=now_s,
            )

            canvas = np.full((disp_h, disp_w, 3), (22, 26, 33), dtype=np.uint8)

            hovered_tile: Optional[str] = None
            for tile in tiles:
                x1, y1 = int(round(tile.x1_norm * disp_w)), int(round(tile.y1_norm * disp_h))
                x2, y2 = int(round(tile.x2_norm * disp_w)), int(round(tile.y2_norm * disp_h))
                is_hover = cursor_xy is not None and tile.contains(cursor_xy[0], cursor_xy[1])
                if is_hover:
                    hovered_tile = tile.request_type
                fill = (42, 74, 110) if is_hover else (34, 41, 54)
                border = (0, 230, 255) if is_hover else (90, 120, 150)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), fill, -1)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), border, 3 if is_hover else 2)
                cv2.putText(
                    canvas, tile.request_type, (x1 + 18, (y1 + y2) // 2 + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (240, 245, 250), 2, cv2.LINE_AA,
                )

            # Natural blinks freeze dwell without resetting or triggering; tracking loss cancels dwell
            if not gaze_selection_allowed or tracking_state == "TRACKING_LOST":
                dwell_tile = None
                dwell_elapsed_s = 0.0
            elif tracking_state == "ACTIVE" and hovered_tile is not None:
                if dwell_tile != hovered_tile:
                    dwell_tile = hovered_tile
                    dwell_elapsed_s = 0.0
                else:
                    dwell_elapsed_s += dt_s
                    if dwell_elapsed_s >= args.dwell_seconds:
                        last_selected_req = f"{hovered_tile} (DWELL {args.dwell_seconds:.1f}s)"
                        dwell_elapsed_s = 0.0
            elif tracking_state == "ACTIVE":
                dwell_tile = None
                dwell_elapsed_s = 0.0

            if calibrating:
                cur_list = targets if cal_stage == "FIT" else INDEPENDENT_VALIDATION_TARGETS
                if cal_idx >= len(cur_list):
                    if cal_stage == "FIT":
                        cal_stage = "VAL"
                        cal_idx = 0
                        cal_settle_until = now_s + 1.1
                    else:
                        comp = compare_screen_calibrators(
                            np.array(fit_yp, dtype=np.float32),
                            np.array(fit_xy, dtype=np.float32),
                            np.array(val_yp, dtype=np.float32),
                            np.array(val_xy, dtype=np.float32),
                            display_size=(disp_w, disp_h),
                            gaze_backend=gaze_engine.active_backend,
                        )
                        cal_obj = comp["calibrator_object"]
                        sel_name = comp["selected_calibrator"]
                        sel_m = comp.get("best_metrics") or {
                            "linear_ridge": comp["linear_ridge_metrics"],
                            "ridge_regression": comp["ridge_metrics"],
                            "robust_regression": comp["robust_metrics"],
                            "residual_personalization": comp["residual_metrics"],
                            "learned_calibration_layer": comp["learned_metrics"],
                        }[sel_name]
                        if comp["recommended_mode"] == "CONTINUOUS_CURSOR":
                            active_calibrator = cal_obj
                            fallback_mode = False
                            gaze_selection_allowed = True
                            save_screen_calibration(
                                cal_path,
                                cal_obj,
                                recommended_mode="CONTINUOUS_CURSOR",
                                validation_rmse_norm=sel_m.screen_rmse_norm,
                                validation_ang_deg=sel_m.estimated_angular_error_deg,
                                discrete_fallback_enabled=False,
                                gaze_backend=gaze_engine.active_backend,
                            )
                        else:
                            mode_q, q_ok, q_acc = evaluate_four_quadrant_reliability(
                                cal_obj, np.array(val_yp, dtype=np.float32), np.array(val_xy, dtype=np.float32)
                            )
                            active_calibrator = cal_obj
                            fallback_mode = q_ok
                            gaze_selection_allowed = q_ok
                            save_screen_calibration(
                                cal_path,
                                cal_obj,
                                recommended_mode=mode_q,
                                validation_rmse_norm=sel_m.screen_rmse_norm,
                                validation_ang_deg=sel_m.estimated_angular_error_deg,
                                discrete_fallback_enabled=q_ok,
                                gaze_backend=gaze_engine.active_backend,
                                quadrant_accuracy=q_acc,
                            )
                        cal_summary_txt = (
                            f"{sel_name} ({gaze_engine.active_backend}) | val={sel_m.screen_rmse_px:.1f}px ({sel_m.estimated_angular_error_deg:.2f}deg) "
                            f"| jitter={sel_m.cursor_jitter_px:.1f}px | sel_ok={gaze_selection_allowed}"
                        )
                        calibrating = False
                else:
                    t_name, tx, ty = cur_list[cal_idx]
                    px, py = int(round(tx * disp_w)), int(round(ty * disp_h))
                    settling = now_s < cal_settle_until
                    col = (0, 165, 255) if settling else (0, 255, 255)
                    cv2.circle(canvas, (px, py), 24, col, 3, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), 7, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(canvas, f"{cal_stage}: {t_name}", (max(20, px - 70), max(120, py - 32)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
                    if not settling and feat_vec is not None:
                        if cal_stage == "FIT":
                            fit_yp.append(feat_vec)
                            fit_xy.append((tx, ty))
                            if len([x for x in fit_xy if x == (tx, ty)]) >= 12:
                                cal_idx += 1
                                cal_settle_until = now_s + 1.0
                        else:
                            val_yp.append(feat_vec)
                            val_xy.append((tx, ty))
                            if len([x for x in val_xy if x == (tx, ty)]) >= 10:
                                cal_idx += 1
                                cal_settle_until = now_s + 1.0
            elif cursor_xy is not None:
                cpx, cpy = int(round(cursor_xy[0] * disp_w)), int(round(cursor_xy[1] * disp_h))
                cv2.circle(canvas, (cpx, cpy), 16, (0, 255, 180), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cpx, cpy), 4, (0, 255, 255), -1, cv2.LINE_AA)
                if dwell_tile is not None and args.dwell_seconds > 0:
                    frac = min(1.0, dwell_elapsed_s / args.dwell_seconds)
                    cv2.ellipse(canvas, (cpx, cpy), (22, 22), -90, 0, int(round(360 * frac)), (0, 220, 255), 3, cv2.LINE_AA)

            mode_lbl = "LARGE_TARGET_FALLBACK" if fallback_mode else "CONTINUOUS_CURSOR"
            header = [
                (f"Cursor Mode: {mode_lbl} | Track: {tracking_state} | Backend: {gaze_engine.active_backend} | Selected: {last_selected_req}", (240, 240, 240)),
                (f"Calibration: {cal_summary_txt}", (160, 235, 255)),
                ("Role Isolation: Eye Gaze = Cursor & Caregiver Comm ONLY | Physical Motor = STOP (DISABLED)", (0, 255, 255)),
            ]
            footer = [("Keys: [C] Start Calibration | [F] Toggle Fallback Tiles | [Q/ESC] Exit", (215, 215, 215))]
            draw_hud_panels(canvas, header_lines=header, footer_lines=footer, badge_text=mode_lbl, badge_color=(35, 135, 85))
            if headless:
                continue
            cv2.imshow(WINDOW_TITLE, canvas)
            key = cv2.waitKey(1) & 0xFF
            if is_exit_key(key):
                break
            elif key in (ord("c"), ord("C")):
                calibrating = True
                cal_stage = "FIT"
                cal_idx = 0
                cal_settle_until = now_s + 1.1
                fit_yp.clear(); fit_xy.clear(); val_yp.clear(); val_xy.clear()
                smoother.reset()
                dwell_tile = None
                dwell_elapsed_s = 0.0
            elif key in (ord("f"), ord("F")):
                fallback_mode = not fallback_mode
        return 0
    finally:
        driver.close()
        face_lm.close()
        camera.release()
        if not headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ARGUS gaze cursor & communication UI")
    parser.add_argument("--calib-points", type=int, choices=(9, 16), default=9)
    parser.add_argument("--dwell-seconds", type=float, default=1.5)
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
    raise SystemExit(run_gaze_cursor_ui(parse_args()))
