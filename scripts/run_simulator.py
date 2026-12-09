"""Interactive 1200x900 2D Virtual Wheelchair Simulator (Keyboard + AI Multimodal, Physical STOP)."""

import argparse
import math
from pathlib import Path
import sys
import time
from typing import Any, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_multimodal import resolve_dry_run_motor_packet
from src.camera.devices import add_camera_arguments, camera_label
from src.camera.display import fit_canvas_text
from src.ui import brand
from src.ui.brand import bgr
from src.camera import (
    CameraSource,
    OpenCVCamera,
    create_resizable_window,
    draw_hud_panels,
    is_exit_key,
)
from src.control import WheelchairCommand
from src.fusion import MultimodalSafetyStateMachine, StateMachineConfig, SystemState
from src.hand import DEFAULT_HAND_MODEL_PATH, HandLandmarkerConfig, MediaPipeHandLandmarker
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.model import DEFAULT_SELECTED_CHECKPOINT_PATH, DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.hardware import DryRunMotorDriver
from src.sim import DifferentialDriveSimulator, SimulatorConfig, step_hand_only_simulator

WINDOW_TITLE = "NRL_ARGUS - 2D Virtual Wheelchair Simulator (PHYSICAL MOTORS DISABLED)"

EMERGENCY_STOP_BANNER_LINES: Tuple[str, str] = (
    "EMERGENCY STOP ACTIVE - RELEASE THE FIST. Movement is LATCHED at STOP.",
    "Press verified reset [R] -> returns to DISARMED -> explicitly rearm [K] before movement.",
)


def format_mobility_blocker_reason(
    state_label: str,
    rejected_reason: Optional[str] = None,
    decision_reason: Optional[str] = None,
) -> str:
    """Return canonical human-readable mobility blocker tag or ACCEPTED."""
    st = str(state_label).upper()
    comb = f"{rejected_reason or ''} {decision_reason or ''}".lower()
    if "EMERGENCY_STOP" in st:
        return "EMERGENCY STOP LATCHED"
    if "multi_hand_ambiguity" in comb or "ambiguous_hands" in comb:
        return "AMBIGUOUS HANDS"
    if "no_hand" in comb or "hand_tracking_lost" in comb or "hand_unavailable" in comb:
        return "HAND TRACKING LOST"
    if "stale" in comb:
        return "STALE COMMAND"
    if "low_confidence" in comb or "low_margin" in comb:
        return "LOW CONFIDENCE"
    if "awaiting_temporal_stability" in comb or "unstable" in comb or "confirm" in comb:
        return "UNSTABLE GESTURE"
    if "DISARMED" in st:
        return "DISARMED"
    if "FAULT" in st:
        return "SAFETY FAULT"
    return "READY"


def render_emergency_stop_banner(
    canvas: np.ndarray,
    *,
    y_top: int = 80,
) -> None:
    """Draw persistent Emergency STOP usability instructions without hiding raw gesture HUD."""
    import cv2

    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (18, y_top), (w - 18, y_top + 56), bgr(brand.DANGER_SURFACE), -1)
    cv2.rectangle(canvas, (18, y_top), (w - 18, y_top + 56), bgr(brand.DANGER), 3)
    cv2.putText(canvas, EMERGENCY_STOP_BANNER_LINES[0], (30, y_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, EMERGENCY_STOP_BANNER_LINES[1], (30, y_top + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 235, 165), 2, cv2.LINE_AA)


def render_simulator_canvas(
    sim: DifferentialDriveSimulator,
    *,
    width: int = 1200,
    height: int = 900,
    proposed_intent: WheelchairCommand = WheelchairCommand.STOP,
    state_label: str = "DISARMED",
    gesture_txt: str = "N/A",
    gaze_txt: str = "N/A",
    reason_txt: str = "ready",
    camera_preview: Optional[np.ndarray] = None,
    hand_raw_label: Optional[str] = None,
    hand_confidence: Optional[float] = None,
    handedness_txt: str = "UNKNOWN",
    handedness_confidence: Optional[float] = None,
    blocker_label: Optional[str] = None,
    navigation_inset: int = 0,
    key_legend: Optional[str] = None,
    tracking_notes: Sequence[str] = (),
) -> np.ndarray:
    """Render Mobility Simulator V4: wheelchair animation, compass/speed dials, handedness, blocker & E-STOP banner."""
    import cv2

    canvas = np.full((height, width, 3), bgr(brand.GRAPHITE), dtype=np.uint8)
    snap = sim.snapshot()
    cfg = sim.config

    emergency = snap.emergency_stop or "EMERGENCY_STOP" in state_label.upper()
    pad_x, pad_bot = 16, 42
    pad_top = max(90, navigation_inset + 96) + (60 if emergency else 0)
    rail_w = max(242, int(width * 0.31)) if width >= 650 else 0
    arena_space = width - 2 * pad_x - (rail_w + 16 if rail_w else 0)
    space_h = max(65, height - pad_top - pad_bot)
    scale = min(arena_space / cfg.arena_width_m, space_h / cfg.arena_height_m)
    aw = int(round(cfg.arena_width_m * scale))
    ah = int(round(cfg.arena_height_m * scale))
    ox = pad_x + (arena_space - aw) // 2
    oy = pad_top + (space_h - ah) // 2

    def to_px(xm: float, ym: float) -> tuple[int, int]:
        return ox + int(round(xm * scale)), oy + int(round(ym * scale))

    # Arena floor & 1m grid
    cv2.rectangle(canvas, (ox, oy), (ox + aw, oy + ah), bgr(brand.SURFACE), -1)
    for gx in range(1, int(cfg.arena_width_m)):
        px, _ = to_px(float(gx), 0.0)
        cv2.line(canvas, (px, oy), (px, oy + ah), bgr(brand.LINE), 1)
    for gy in range(1, int(cfg.arena_height_m)):
        _, py = to_px(0.0, float(gy))
        cv2.line(canvas, (ox, py), (ox + aw, py), bgr(brand.LINE), 1)
    arena_border = bgr(brand.DANGER if snap.collision_prevented else (brand.SUCCESS if snap.simulated_armed else brand.CONTROL_LINE))
    cv2.rectangle(canvas, (ox, oy), (ox + aw, oy + ah), arena_border, 3 if snap.collision_prevented else 2)

    # Obstacles with collision highlight
    col_obs = (snap.collision_reason or "").split(":", 1)[1] if (snap.collision_reason or "").startswith("obstacle:") else None
    for obs in sim.obstacles:
        p1 = to_px(obs.x_min, obs.y_min)
        p2 = to_px(obs.x_max, obs.y_max)
        hit_this = col_obs == obs.label
        obs_fill = bgr(brand.DANGER_SURFACE if hit_this else brand.ELEVATED)
        obs_edge = bgr(brand.DANGER if hit_this else brand.CONTROL_LINE)
        cv2.rectangle(canvas, p1, p2, obs_fill, -1)
        cv2.rectangle(canvas, p1, p2, obs_edge, 4 if hit_this else 2)
        cv2.putText(
            canvas,
            f"{obs.label.upper()}{' [GUARD]' if hit_this else ''}",
            (p1[0] + 6, p1[1] + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 220, 200) if hit_this else (230, 235, 245),
            2 if hit_this else 1,
            cv2.LINE_AA,
        )

    # Movement trail with start anchor
    if len(snap.trajectory) >= 1:
        sx, sy = to_px(snap.trajectory[0][0], snap.trajectory[0][1])
        cv2.circle(canvas, (sx, sy), 6, (100, 190, 255), -1, cv2.LINE_AA)
        if len(snap.trajectory) >= 2:
            pts = [to_px(px, py) for px, py in snap.trajectory]
            n_seg = len(pts) - 1
            for i in range(1, len(pts)):
                frac = i / float(max(1, n_seg))
                col = (int(50 + 30 * frac), int(150 + 95 * frac), 255)
                cv2.line(canvas, pts[i - 1], pts[i], col, 3 if frac > 0.7 else 2, cv2.LINE_AA)
                if i % 6 == 0 or i == n_seg:
                    cv2.circle(canvas, pts[i], 3 if i < n_seg else 4, col, -1, cv2.LINE_AA)

    # Oriented top-down wheelchair silhouette + backrest + caster + animated drive wheels
    cx, cy = to_px(snap.x_m, snap.y_m)
    rad_px = max(16, int(round(cfg.wheelchair_radius_m * scale)))
    fwd_x = math.cos(snap.theta_rad)
    fwd_y = math.sin(snap.theta_rad)
    perp_x = -fwd_y
    perp_y = fwd_x

    # Safety envelope halo
    body_col = bgr(brand.DANGER if emergency else (brand.LIME if snap.simulated_armed else brand.MUTED))
    cv2.circle(canvas, (cx, cy), rad_px + 3, body_col, 2, cv2.LINE_AA)

    # Rectangular chassis polygon oriented with heading
    def _body_pt(local_f_m: float, local_s_m: float) -> tuple[int, int]:
        return to_px(snap.x_m + local_f_m * fwd_x + local_s_m * perp_x, snap.y_m + local_f_m * fwd_y + local_s_m * perp_y)

    chassis = np.array(
        [_body_pt(0.28, -0.22), _body_pt(0.28, 0.22), _body_pt(-0.28, 0.22), _body_pt(-0.28, -0.22)],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(canvas, chassis, (45, 58, 78))
    cv2.polylines(canvas, [chassis], True, body_col, 3, cv2.LINE_AA)
    # Seat cushion & backrest + footrest indicator
    backrest = np.array([_body_pt(-0.22, -0.18), _body_pt(-0.22, 0.18), _body_pt(-0.29, 0.18), _body_pt(-0.29, -0.18)], dtype=np.int32)
    cv2.fillConvexPoly(canvas, backrest, (95, 115, 145))
    footrest = np.array([_body_pt(0.28, -0.14), _body_pt(0.35, -0.11), _body_pt(0.35, 0.11), _body_pt(0.28, 0.14)], dtype=np.int32)
    cv2.fillConvexPoly(canvas, footrest, (80, 95, 118))

    # Front caster wheels
    for s_off in (-0.17, 0.17):
        fcx, fcy = _body_pt(0.24, s_off)
        cv2.circle(canvas, (fcx, fcy), 5, (180, 195, 215), -1, cv2.LINE_AA)

    # Left & right animated differential drive wheels with rotating spoke/tread animation
    track_half = 0.5 * cfg.wheel_track_m
    for side, w_ang, w_spd in (
        (-1.0, snap.left_wheel_angle_rad, snap.left_wheel_speed_mps),
        (1.0, snap.right_wheel_angle_rad, snap.right_wheel_speed_mps),
    ):
        w_ctr_x = snap.x_m + side * track_half * perp_x
        w_ctr_y = snap.y_m + side * track_half * perp_y
        wx, wy = to_px(w_ctr_x, w_ctr_y)
        moving_w = abs(w_spd) > 1e-3
        w_col = (0, 245, 255) if moving_w else (165, 175, 190)
        tire = np.array(
            [
                to_px(w_ctr_x + 0.16 * fwd_x - 0.045 * perp_x, w_ctr_y + 0.16 * fwd_y - 0.045 * perp_y),
                to_px(w_ctr_x + 0.16 * fwd_x + 0.045 * perp_x, w_ctr_y + 0.16 * fwd_y + 0.045 * perp_y),
                to_px(w_ctr_x - 0.16 * fwd_x + 0.045 * perp_x, w_ctr_y - 0.16 * fwd_y + 0.045 * perp_y),
                to_px(w_ctr_x - 0.16 * fwd_x - 0.045 * perp_x, w_ctr_y - 0.16 * fwd_y - 0.045 * perp_y),
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(canvas, tire, (20, 95, 115) if moving_w else (40, 45, 55))
        cv2.polylines(canvas, [tire], True, w_col, 2, cv2.LINE_AA)
        # Moving tread stripe along tire surface synced with wheel rotation angle
        tread_pos = 0.13 * math.sin(w_ang)
        t1 = to_px(w_ctr_x + tread_pos * fwd_x - 0.04 * perp_x, w_ctr_y + tread_pos * fwd_y - 0.04 * perp_y)
        t2 = to_px(w_ctr_x + tread_pos * fwd_x + 0.04 * perp_x, w_ctr_y + tread_pos * fwd_y + 0.04 * perp_y)
        cv2.line(canvas, t1, t2, (255, 255, 120) if moving_w else (195, 200, 210), 3 if moving_w else 2, cv2.LINE_AA)
        cv2.circle(canvas, (wx, wy), 3, w_col, -1, cv2.LINE_AA)

    # Directional vector + active motion indicator badge beside robot
    arrow_len_m = 0.62 if snap.active_command == WheelchairCommand.FORWARD else (-0.52 if snap.active_command == WheelchairCommand.BACKWARD else 0.48)
    hx, hy = to_px(snap.x_m + arrow_len_m * fwd_x, snap.y_m + arrow_len_m * fwd_y)
    arrow_col = bgr(brand.LIME if snap.active_command != WheelchairCommand.STOP else brand.MUTED)
    cv2.arrowedLine(canvas, (cx, cy), (hx, hy), arrow_col, 3, cv2.LINE_AA, tipLength=0.35)
    if snap.active_command in (WheelchairCommand.LEFT, WheelchairCommand.RIGHT):
        rot_sgn = -1 if snap.active_command == WheelchairCommand.LEFT else 1
        cv2.ellipse(canvas, (cx, cy), (rad_px + 10, rad_px + 10), 0, -45 if rot_sgn < 0 else 135, 45 if rot_sgn < 0 else 225, (0, 255, 255), 3, cv2.LINE_AA)
    # Compact command badge hovering near chassis
    cmd_badge = (
        "E-STOP LATCHED"
        if emergency
        else (f"CMD: {snap.active_command.value}" if snap.active_command != WheelchairCommand.STOP else "CMD: STOP")
    )
    cv2.putText(
        canvas,
        cmd_badge,
        (max(ox + 8, cx - 54), max(oy + 22, cy - rad_px - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (70, 90, 255) if emergency else ((90, 255, 145) if snap.active_command != WheelchairCommand.STOP else (190, 210, 230)),
        2,
        cv2.LINE_AA,
    )
    # Keep command decisions and camera evidence beside the arena.
    blocker = blocker_label or format_mobility_blocker_reason(state_label, reason_txt)
    if rail_w:
        rx = width - pad_x - rail_w
        ry = pad_top
        cv2.rectangle(canvas, (rx, ry), (width - pad_x, height - pad_bot), bgr(brand.SURFACE), -1)
        cv2.line(canvas, (rx, ry), (width - pad_x, ry), bgr(brand.PURPLE_LIGHT), 2)
        gesture = f"{hand_raw_label} ({hand_confidence:.0%})" if hand_raw_label and hand_confidence is not None else gesture_txt
        lines = [
            ("Simulator state", brand.MUTED),
            (state_label, brand.DANGER if emergency else (brand.SUCCESS if snap.simulated_armed else brand.TEXT)),
            (f"Accepted {snap.active_command.value} / Intent {proposed_intent.value}", brand.TEXT),
            (f"Gate: {blocker}", brand.WARNING if blocker != "READY" else brand.MUTED),
            (f"Hand: {gesture}  /  {handedness_txt}", brand.MUTED),
            (f"{snap.linear_speed_mps:.2f} m/s / Travel {snap.distance_traveled_m:.2f} m", brand.MUTED),
        ]
        if handedness_confidence is not None and handedness_txt != "UNKNOWN":
            lines.append((f"Handedness confidence: {handedness_confidence:.0%}", brand.MUTED))
        if reason_txt and reason_txt != "ready":
            lines.append((f"Reason: {reason_txt}", brand.MUTED))
        lines.extend((line, brand.MUTED) for line in tracking_notes)
        for index, (line, color) in enumerate(lines):
            cv2.putText(canvas, fit_canvas_text(line, rail_w - 22, font_scale=0.46),
                        (rx + 11, ry + 20 + index * 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                        bgr(color), 1, cv2.LINE_AA)
        if camera_preview is not None and camera_preview.size:
            py = ry + len(lines) * 19 + 12
            available_h = height - pad_bot - py - 10
            pip_h = min((rail_w - 22) * 3 // 4, available_h)
            if pip_h > 20:
                pip_w = pip_h * 4 // 3
                camera = cv2.resize(camera_preview, (pip_w, pip_h))
                canvas[py:py + pip_h, rx + 11:rx + 11 + pip_w] = camera

    deg = math.degrees(snap.theta_rad) % 360.0
    col_txt = f"COLLISION GUARD ({snap.collision_reason})" if snap.collision_prevented else "CLEAR"
    faults = [k for k, v in (("SNS", snap.sensor_failure), ("COM", snap.comms_loss), ("CAM", snap.camera_loss)) if v]
    fault_txt = f"FAULT:{','.join(faults)}" if faults else "FAULTS:NONE"
    header = [
        (f"ARGUS Drive / SIMULATED | Physical motor: STOP | State: {state_label}", (240, 240, 240)),
        (f"Course {snap.obstacle_preset.upper()} | {snap.mode} | {fault_txt} | {col_txt} | x={snap.x_m:.2f}m y={snap.y_m:.2f}m hdg={deg:.1f}deg", (210, 235, 220)),
        (f"Accepted: {snap.active_command.value} | Proposed: {proposed_intent.value} | Gate: {blocker} | Gaze: {gaze_txt}", (0, 255, 255)),
    ]
    controls = key_legend or "[K] Arm [E] E-STOP [R] Reset [Space] Stop [WASD] [M] Input [O] Course [F] Fault [Q] Exit"
    badge_col = bgr(brand.DANGER_SURFACE if emergency else (
        brand.SUCCESS_SURFACE if snap.simulated_armed else brand.SELECTED
    ))
    draw_hud_panels(
        canvas, header_lines=header, footer_lines=[(controls, bgr(brand.MUTED))],
        badge_text="E-STOP" if emergency else ("ARMED" if snap.simulated_armed else "DISARMED"),
        badge_color=badge_col, header_top=navigation_inset,
    )
    if emergency:
        render_emergency_stop_banner(canvas, y_top=max(navigation_inset + 88, 88))
    return canvas


def run_simulator(
    args: argparse.Namespace,
    *,
    camera: Optional[CameraSource] = None,
    hand_landmarker: Optional[Any] = None,
) -> int:
    import cv2

    preset = getattr(args, "preset", "room")
    sim = DifferentialDriveSimulator(SimulatorConfig(obstacle_preset=preset))
    sm = MultimodalSafetyStateMachine(StateMachineConfig())
    driver = DryRunMotorDriver()
    mode = args.mode.upper()

    hand_lm = hand_landmarker
    classifier = None
    ai_ready = False

    if not args.no_camera:
        if camera is None:
            camera = OpenCVCamera(
                camera_index=getattr(args, "camera_index", None), camera_device=getattr(args, "camera_device", None),
                width=640,
                height=480,
                target_fps=30.0,
                fourcc=args.fourcc,
                buffer_size=args.buffer_size,
            )
        if hand_lm is None:
            hand_lm = MediaPipeHandLandmarker(HandLandmarkerConfig(model_path=args.hand_model, num_hands=1))
        classifier = HandGestureClassifier(HandClassifierConfig(checkpoint_path=args.checkpoint))
        # Hand-only mobility requires no face landmarker and no gaze calibration.
        hm_ok = hand_lm.is_initialized if hasattr(hand_lm, "is_initialized") and hand_lm.is_initialized else hand_lm.initialize()
        ai_ready = (
            hm_ok
            and classifier.initialize()
            and camera.open()
        )
        if not ai_ready and mode == "AI":
            print(f"[WARN] {getattr(camera, 'last_error', None) or 'Hand model unavailable'}; using simulated keyboard mode.", file=sys.stderr)
            mode = "KEYBOARD"

    if ai_ready:
        print(f"[CAMERA] {camera_label(camera)}")

    kb_cmd = WheelchairCommand.STOP
    kb_armed = False
    kb_estop = False
    prev_t = time.monotonic()
    headless = bool(getattr(args, "headless", False))
    max_frames = getattr(args, "max_frames", None)
    frame_idx = 0

    try:
        disp_w, disp_h = (1200, 900) if headless else create_resizable_window(WINDOW_TITLE, 1200, 900)
        while max_frames is None or frame_idx < max_frames:
            frame_idx += 1
            now_s = time.monotonic()
            dt = max(0.005, min(now_s - prev_t, 0.1))
            prev_t = now_s

            frame_img = None
            proposed = kb_cmd
            sim_cmd = WheelchairCommand.STOP
            state_label = "ARMED" if kb_armed else "DISARMED"
            gesture_txt = "N/A"
            gaze_txt = "N/A"
            reason_txt = "keyboard_mode"

            hand_raw_lbl = None
            hand_conf = None
            if mode == "AI" and ai_ready and camera is not None:
                from src.runtime.unified_ui import annotate_live_webcam_preview

                frame = camera.read()
                frame_img = frame.data if frame.is_valid else None
                hand_res = hand_lm.process_frame(frame) if frame.is_valid else None
                cls_out = classifier.classify(hand_res, image_width=frame.width, image_height=frame.height, now_s=now_s) if hand_res else None
                if frame_img is not None:
                    frame_img = annotate_live_webcam_preview(
                        frame_img,
                        hand_landmarks=hand_res.landmarks if (hand_res and hand_res.hand_detected) else None,
                        is_genuine_webcam=not getattr(args, "no_camera", False),
                        width=320,
                        height=240,
                    )

                dec, _ = step_hand_only_simulator(
                    sm,
                    sim,
                    frame=frame,
                    hand_prediction=cls_out.prediction if cls_out else None,
                    hand_model_available=classifier.is_ready,
                    dt_s=dt,
                    now_s=now_s,
                )
                driver.send_command(resolve_dry_run_motor_packet(dec.enforced_packet, now_s))
                proposed = dec.proposed_intent
                sim_cmd = dec.enforced_packet.command
                state_label = dec.state.value
                gesture_txt = cls_out.stable_label.value if cls_out else "N/A"
                hand_raw_lbl = cls_out.raw_label.value if cls_out else "N/A"
                hand_conf = float(cls_out.probabilities.get(hand_raw_lbl, cls_out.prediction.confidence)) if cls_out else 0.0
                gaze_txt = "ISOLATED"
                rej_clf = (cls_out.rejected_reason or "").strip() if cls_out else ""
                reason_txt = f"{dec.reason}" + (f" ({rej_clf})" if rej_clf else "")
            else:
                if kb_estop:
                    state_label = "EMERGENCY_STOP"
                    sim_cmd = WheelchairCommand.STOP
                    reason_txt = "keyboard_estop"
                elif not kb_armed:
                    state_label = "DISARMED"
                    sim_cmd = WheelchairCommand.STOP
                    reason_txt = "keyboard_disarmed"
                else:
                    state_label = "ARMED"
                    sim_cmd = kb_cmd
                    reason_txt = "keyboard_drive"
                driver.send_command(resolve_dry_run_motor_packet(sm.controller.last_packet, now_s))
                sim.step(sim_cmd, dt, simulated_armed=kb_armed, emergency_stop=kb_estop, mode="KEYBOARD")

            canvas = render_simulator_canvas(
                sim,
                width=disp_w,
                height=disp_h,
                proposed_intent=proposed,
                state_label=state_label,
                gesture_txt=gesture_txt,
                gaze_txt=gaze_txt,
                reason_txt=reason_txt,
                camera_preview=frame_img,
                hand_raw_label=hand_raw_lbl,
                hand_confidence=hand_conf,
            )
            if headless:
                continue
            cv2.imshow(WINDOW_TITLE, canvas)
            key = cv2.waitKey(16) & 0xFF
            if is_exit_key(key):
                break
            elif key in (ord("m"), ord("M"), 9):
                mode = "AI" if (mode == "KEYBOARD" and ai_ready) else "KEYBOARD"
                kb_cmd = WheelchairCommand.STOP
            elif key in (ord("k"), ord("K")):
                if mode == "AI":
                    if sm.state == SystemState.DISARMED:
                        sm.arm()
                    elif sm.state == SystemState.ARMED:
                        sm.disarm()
                elif not kb_estop:
                    kb_armed = not kb_armed
                    if not kb_armed:
                        kb_cmd = WheelchairCommand.STOP
            elif key in (ord("e"), ord("E")):
                kb_estop = True
                kb_armed = False
                kb_cmd = WheelchairCommand.STOP
                sm.trigger_emergency_stop("sim_estop_key", now_s=now_s)
            elif key in (ord("r"), ord("R")):
                kb_estop = False
                kb_armed = False
                kb_cmd = WheelchairCommand.STOP
                sm.reset_emergency_stop(now_s=now_s)
                sm.clear_fault(now_s=now_s)
                sim.reset_pose()
            elif key in (ord("o"), ord("O")):
                presets = ("room", "corridor", "slalom")
                nxt = presets[(presets.index(sim.obstacle_preset) + 1) % len(presets)] if sim.obstacle_preset in presets else "room"
                sim.set_obstacle_preset(nxt)
                kb_armed = False
                kb_cmd = WheelchairCommand.STOP
            elif key in (ord("f"), ord("F")):
                if sim.sensor_failure or sim.comms_loss or sim.camera_loss:
                    sim.clear_faults()
                else:
                    sim.inject_fault(sensor_failure=True)
            elif key == ord(" "):
                kb_cmd = WheelchairCommand.STOP
            elif mode == "KEYBOARD":
                if key in (ord("w"), ord("W")):
                    kb_cmd = WheelchairCommand.FORWARD
                elif key in (ord("s"), ord("S")):
                    kb_cmd = WheelchairCommand.BACKWARD
                elif key in (ord("a"), ord("A")):
                    kb_cmd = WheelchairCommand.LEFT
                elif key in (ord("d"), ord("D")):
                    kb_cmd = WheelchairCommand.RIGHT
        return 0
    finally:
        driver.close()
        if hand_lm is not None:
            hand_lm.close()
        if camera is not None:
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
    parser = argparse.ArgumentParser(description="NRL_ARGUS 2D virtual wheelchair simulator")
    parser.add_argument("--mode", choices=("keyboard", "ai"), default="keyboard")
    parser.add_argument("--no-camera", action="store_true", help="Disable camera for pure keyboard simulation")
    parser.add_argument("--checkpoint", "--hand-checkpoint", dest="checkpoint", type=Path, default=default_ckpt)
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL_PATH)
    parser.add_argument("--motion-v4", action="store_true", help="Enable optional Motion V4 hybrid safety gate")
    add_camera_arguments(parser)
    parser.add_argument("--fourcc", type=str, default=None)
    parser.add_argument("--buffer-size", type=int, default=None)
    parser.add_argument("--preset", choices=("room", "corridor", "slalom"), default="room")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_simulator(parse_args()))
