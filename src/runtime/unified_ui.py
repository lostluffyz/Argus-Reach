"""Unified high-contrast patient, mobility simulation, and live AI diagnostics UI."""

from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from scripts.run_simulator import (
    format_mobility_blocker_reason,
    render_simulator_canvas,
)
from src.camera.display import DisplayViewportTransform, draw_hud_panels, fit_canvas_text
from src.ui import brand
from src.ui.brand import bgr
from src.hand.features import HAND_CONNECTIONS
from src.iot.patient_ui import (
    REACH_LAYOUTS,
    render_calibration_summary_overlay,
    render_calibration_target_overlay,
    render_patient_communication_screen,
)
from src.runtime.app_state import AppMode, CentralApplicationController, StartupHealthReport

NAV_TABS: Tuple[Tuple[AppMode, str, float, float], ...] = (
    (AppMode.COMMUNICATION, "Assist  [F1]", 0.02, 0.33),
    (AppMode.MOBILITY_SIM, "Drive / Sim  [F2]", 0.34, 0.66),
    (AppMode.DIAGNOSTICS, "Diagnostics  [F3]", 0.67, 0.98),
)


def _nav_height(height: int) -> int:
    return max(44, int(round(height * 0.065)))


def hit_test_nav_tab(norm_x: float, norm_y: float, *, canvas_height: Optional[int] = None) -> Optional[AppMode]:
    """Return clicked navigation AppMode if (norm_x, norm_y) lies inside top tab bar."""
    bottom = _nav_height(canvas_height) / canvas_height if canvas_height else 0.07
    if not (0.0 <= norm_y <= bottom):
        return None
    for mode, _, x1, x2 in NAV_TABS:
        if x1 <= norm_x <= x2:
            return mode
    return None


def annotate_live_webcam_preview(
    frame_bgr: Optional[np.ndarray],
    *,
    eye_geometry: Optional[Any] = None,
    hand_landmarks: Optional[np.ndarray] = None,
    is_genuine_webcam: bool = True,
    width: int = 360,
    height: int = 270,
) -> np.ndarray:
    """Render live camera frame with face/iris landmarks and 21-point hand skeleton overlay."""
    if frame_bgr is None or frame_bgr.size == 0:
        img = np.full((height, width, 3), (20, 24, 32), dtype=np.uint8)
        cv2.putText(img, "NO CAMERA SIGNAL", (58, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (90, 120, 255), 2)
        return img

    img = frame_bgr.copy()
    fh, fw = img.shape[:2]

    # Draw eye & iris contours
    if eye_geometry is not None:
        for pts_arr, col, rad in (
            (getattr(eye_geometry, "left_eye_px", None), (0, 230, 130), 2),
            (getattr(eye_geometry, "right_eye_px", None), (0, 230, 130), 2),
            (getattr(eye_geometry, "left_iris_px", None), (0, 165, 255), 3),
            (getattr(eye_geometry, "right_iris_px", None), (0, 165, 255), 3),
        ):
            if pts_arr is not None:
                for px, py in pts_arr:
                    cv2.circle(img, (int(round(px)), int(round(py))), rad, col, -1, cv2.LINE_AA)

    # Draw 21-point hand skeleton
    if hand_landmarks is not None and len(hand_landmarks) >= 21:
        pts_px = [
            (int(round(float(hand_landmarks[i, 0]) * fw)), int(round(float(hand_landmarks[i, 1]) * fh)))
            for i in range(21)
        ]
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, pts_px[a], pts_px[b], (255, 215, 0), 2, cv2.LINE_AA)
        for idx, (px, py) in enumerate(pts_px):
            col = (0, 120, 255) if idx in (4, 8, 12, 16, 20) else (60, 245, 130)
            cv2.circle(img, (px, py), 4 if idx in (0, 4, 8, 12, 16, 20) else 3, col, -1, cv2.LINE_AA)

    src_txt = "GENUINE LIVE WEBCAM" if is_genuine_webcam else "SIMULATED INPUT (NO CAM)"
    src_col = (25, 135, 65) if is_genuine_webcam else (25, 95, 175)
    cv2.rectangle(img, (6, 6), (252, 30), src_col, -1)
    cv2.putText(img, src_txt, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    interp = cv2.INTER_NEAREST if width <= 260 else cv2.INTER_LINEAR
    return cv2.resize(img, (width, height), interpolation=interp)


def _draw_nav_bar(
    canvas: np.ndarray,
    active_mode: AppMode,
    *,
    width: int,
    height: int,
    communication_only: bool,
    demo_banner: Optional[str] = None,
) -> None:
    bar_h = _nav_height(height)
    cv2.rectangle(canvas, (0, 0), (width, bar_h), bgr(brand.BLACK), -1)
    for mode, label, x1n, x2n in NAV_TABS:
        x1 = int(round(x1n * width))
        x2 = int(round(x2n * width))
        is_act = mode == active_mode
        disabled = communication_only and mode == AppMode.MOBILITY_SIM
        if disabled:
            bg, fg, border = bgr(brand.GRAPHITE), bgr(brand.MUTED), bgr(brand.LINE)
            txt = f"{label} (LOCKED)"
        elif is_act:
            bg, fg, border = bgr(brand.SELECTED), bgr(brand.TEXT), bgr(brand.PURPLE_LIGHT)
            txt = label
        else:
            bg, fg, border = bgr(brand.BLACK), bgr(brand.MUTED), bgr(brand.LINE)
            txt = label
        cv2.rectangle(canvas, (x1, 4), (x2, bar_h - 4), bg, -1)
        cv2.line(canvas, (x1, bar_h - 4), (x2, bar_h - 4), border, 2 if is_act else 1)
        scale = max(0.50, min(0.75, width / 1650.0))
        txt = fit_canvas_text(txt, x2 - x1 - 12, font_scale=scale, thickness=2)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(
            canvas,
            txt,
            (x1 + max(6, (x2 - x1 - tw) // 2), (bar_h + th) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            fg,
            2,
            cv2.LINE_AA,
        )

    if demo_banner:
        cv2.rectangle(canvas, (0, bar_h), (width, bar_h + 26), (110, 65, 10), -1)
        cv2.putText(
            canvas,
            demo_banner,
            (16, bar_h + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 245, 180),
            1,
            cv2.LINE_AA,
        )


def _render_diagnostics_view(
    ctrl: CentralApplicationController,
    health: StartupHealthReport,
    *,
    width: int,
    height: int,
    fps: float,
    latency_ms: float,
    rss_mb: float,
    input_mode: str,
    tracking_state: str,
    raw_gaze_xy: Optional[Tuple[float, float]],
    cursor_xy: Optional[Tuple[float, float]],
    hand_label_txt: str,
    hand_conf: float,
    hand_raw_txt: str,
    hand_rejected_reason: str,
    kb_mobility_active: bool,
    gaze_dir_txt: str,
    camera_preview: Optional[np.ndarray],
    hand_handedness: str = "UNKNOWN",
    hand_handedness_conf: float = 0.0,
    camera_status: str = "",
    gaze_detail: str = "",
) -> np.ndarray:
    canvas = np.full((height, width, 3), bgr(brand.GRAPHITE), dtype=np.uint8)
    raw_g_str = f"({raw_gaze_xy[0]:.3f}, {raw_gaze_xy[1]:.3f})" if raw_gaze_xy is not None else "N/A"
    sm_g_str = f"({cursor_xy[0]:.3f}, {cursor_xy[1]:.3f})" if cursor_xy is not None else "N/A"
    rej_disp = hand_rejected_reason or ("no hand" if hand_label_txt == "NO_HAND" else "accepted")
    if kb_mobility_active:
        mobility_input = "KEYBOARD FALLBACK"
    elif health.camera_available:
        mobility_input = "HAND AI"
    else:
        mobility_input = "NO CAMERA"

    sup_snap = ctrl.supervisor.snapshot()
    care_req = ctrl.patient_ui.active_request_type or "None"
    care_st = ctrl.patient_ui.active_request_status
    care_rep = getattr(ctrl.patient_ui, "latest_reply_message", None) or "none"

    items = [
        ("ARGUS Diagnostics", bgr(brand.TEXT), 0.76),
        (f"Source: {'GENUINE LIVE WEBCAM' if health.camera_available else 'SIMULATED / NO CAMERA'} | Mode: {ctrl.app_mode.value}", (140, 255, 175) if health.camera_available else (90, 185, 255), 0.56),
        (f"Eye Tracking: {tracking_state} | Gaze Dir: {gaze_dir_txt} | Input: {input_mode}", (230, 240, 248), 0.54),
        (f"Raw Gaze XY: {raw_g_str} | Smoothed Cursor XY: {sm_g_str}", (215, 235, 255), 0.54),
        (f"Hand Stable: {hand_label_txt} | Raw: {hand_raw_txt} ({hand_conf:.2f}) | Side: {hand_handedness} ({hand_handedness_conf:.2f}) | Gate: {rej_disp}", (220, 245, 215), 0.48),
        (f"Mobility input: {mobility_input} | Accepted: {ctrl.last_sim_state.active_command.value} | Proposed: {ctrl.last_proposed_intent.value} | {ctrl.state_machine.state.value}", bgr(brand.MUTED), 0.50),
        (f"ARGUS Care: Req={care_req} [{care_st}] | Reply={care_rep[:34]} | Sup={sup_snap['state']} (Urgent={sup_snap['active_urgent_count']})", (150, 245, 210), 0.50),
        (f"Backends: HandV2=104D_MLP | Gaze={health.gaze_backend} (Fallback={health.gaze_fallback_active})", (205, 225, 245), 0.54),
        (f"Calibration Quality: {health.calibration_quality} | Dashboard: {health.dashboard_status}", (205, 225, 245), 0.54),
        (f"FPS: {fps:.1f} | Step Latency: {latency_ms:.2f} ms | Peak RSS: {rss_mb:.1f} MB", (200, 225, 245), 0.54),
        (f"PHYSICAL MOTOR OUTPUT: {ctrl.driver.current_command.value} (DISABLED)", (0, 255, 255), 0.68),
    ]
    if camera_status:
        items.insert(2, (camera_status, bgr(brand.MUTED), 0.46))
    if gaze_detail:
        items.insert(-1, (gaze_detail, bgr(brand.MUTED), 0.46))
    x = 16
    y = _nav_height(height) + 24
    panel_w = width - 32
    if camera_preview is not None and camera_preview.size > 0 and width >= 760:
        pw = int(round(width * 0.34))
        ph = int(round(pw * 0.75))
        px = width - pw - 16
        if y + ph < height - 50:
            panel_w = px - x - 18
            pv = cv2.resize(camera_preview, (pw, ph), interpolation=cv2.INTER_LINEAR)
            canvas[y:y + ph, px:px + pw] = pv
            cv2.rectangle(canvas, (px, y), (px + pw, y + ph), bgr(brand.CONTROL_LINE), 1)
    step_y = max(20, (height - y - 58) // len(items))
    for index, (txt, col, scale) in enumerate(items):
        thickness = 2 if index == 0 else 1
        if index == 0:
            y += 8
        if index == len(items) - 1:
            cv2.rectangle(canvas, (x, y - 19), (x + panel_w, y + 6), bgr(brand.SELECTED), -1)
        value = fit_canvas_text(txt, panel_w - 12, font_scale=scale, thickness=thickness)
        cv2.putText(canvas, value, (x + 5, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thickness, cv2.LINE_AA)
        y += step_y

    draw_hud_panels(
        canvas,
        header_lines=[],
        footer_lines=[
            ("[C] Calibrate  [G] Guided test  [U] Tiles  [M] Input  [F1/F2/F3] Tabs", bgr(brand.MUTED)),
        ],

    )
    return canvas


def render_unified_argus_frame(
    ctrl: CentralApplicationController,
    health: StartupHealthReport,
    *,
    width: int = 1200,
    height: int = 900,
    cursor_xy: Optional[Tuple[float, float]] = None,
    raw_gaze_xy: Optional[Tuple[float, float]] = None,
    tracking_state: str = "ACTIVE",
    input_mode: str = "GAZE",
    eye_state_txt: str = "OPEN",
    hand_label_txt: str = "NO_HAND",
    hand_conf: float = 0.0,
    hand_raw_txt: str = "NO_HAND",
    hand_rejected_reason: str = "",
    hand_handedness: str = "UNKNOWN",
    hand_handedness_conf: float = 0.0,
    kb_mobility_active: bool = False,
    hand_top3: Sequence[Tuple[str, float]] = (),
    gaze_dir_txt: str = "UNKNOWN",
    fps: float = 0.0,
    latency_ms: float = 0.0,
    rss_mb: float = 0.0,
    camera_preview: Optional[np.ndarray] = None,
    demo_banner: Optional[str] = None,
    calib_overlay_prompt: Optional[Any] = None,
    calib_wizard_summary: Optional[Dict[str, Any]] = None,
    guided_hand_prompt: Optional[str] = None,
    viewport_transform: Optional[DisplayViewportTransform] = None,
    camera_status: str = "",
    patient_camera_active: bool = False,
    gaze_detail: str = "",
) -> np.ndarray:
    """Render active section (Communication, Mobility Sim, or Diagnostics) + navigation bar."""
    xform = viewport_transform or DisplayViewportTransform(width, height, width, height)
    if ctrl.app_mode == AppMode.MOBILITY_SIM and not ctrl.communication_only:
        diag_label = " [KB FALLBACK]" if kb_mobility_active else " [GENUINE HAND AI]"
        reason = ctrl.last_decision.reason if ctrl.last_decision is not None else "ready"
        rej_str = f" | gate={hand_rejected_reason}" if hand_rejected_reason else ""
        top3_str = " ".join(f"{k}:{v:.2f}" for k, v in hand_top3[:3]) if hand_top3 else f"{hand_raw_txt}:{hand_conf:.2f}"
        st_name = ctrl.state_machine.state.value
        blocker = format_mobility_blocker_reason(st_name, hand_rejected_reason, reason)
        canvas = render_simulator_canvas(
            ctrl.simulator,
            width=width,
            height=height,
            proposed_intent=ctrl.last_proposed_intent,
            state_label=f"{st_name}{diag_label}",
            gesture_txt=f"stable={hand_label_txt} ({top3_str})",
            gaze_txt=f"{gaze_dir_txt}(ISOLATED)",
            reason_txt=f"{reason}{rej_str}",
            camera_preview=camera_preview,
            hand_raw_label=hand_raw_txt,
            hand_confidence=hand_conf,
            handedness_txt=hand_handedness,
            handedness_confidence=hand_handedness_conf,
            blocker_label=blocker,
            navigation_inset=_nav_height(height),
            key_legend="[K] Arm sim  [E] E-STOP  [R] Reset to disarmed  [B] Keyboard fallback  [Q] Exit",
        )
        if guided_hand_prompt and st_name != "EMERGENCY_STOP":
            cv2.rectangle(canvas, (20, int(height * 0.145)), (width - 20, int(height * 0.145) + 34), (20, 95, 165), -1)
            cv2.putText(canvas, guided_hand_prompt, (30, int(height * 0.145) + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    elif ctrl.app_mode == AppMode.DIAGNOSTICS:
        canvas = _render_diagnostics_view(
            ctrl,
            health,
            width=width,
            height=height,
            fps=fps,
            latency_ms=latency_ms,
            rss_mb=rss_mb,
            input_mode=input_mode,
            tracking_state=tracking_state,
            raw_gaze_xy=raw_gaze_xy,
            cursor_xy=cursor_xy,
            hand_label_txt=hand_label_txt,
            hand_conf=hand_conf,
            hand_raw_txt=hand_raw_txt,
            hand_rejected_reason=hand_rejected_reason,
            kb_mobility_active=kb_mobility_active,
            gaze_dir_txt=gaze_dir_txt,
            camera_preview=camera_preview,
            hand_handedness=hand_handedness,
            hand_handedness_conf=hand_handedness_conf,
            camera_status=camera_status,
            gaze_detail=gaze_detail,
        )
    else:
        lmode = getattr(ctrl.patient_ui, "layout_mode", "legacy")
        show_pip = bool(getattr(ctrl.patient_ui, "show_pip", False)) or (lmode in ("diagnostic", "legacy"))
        nav_h = _nav_height(height) if lmode not in ("focus4", *REACH_LAYOUTS) else 0
        inset_px = nav_h + (26 if (nav_h > 0 and demo_banner) else 0)
        warn_txt: Optional[str] = None
        if not ctrl.patient_ui.allow_gaze_selection and ctrl.patient_ui.gaze_blocked_reason:
            warn_txt = f"GAZE BLOCKED: {ctrl.patient_ui.gaze_blocked_reason} | [C] Calib | [H] Horiz-3pt | [M] Mouse"
        elif health.calibration_quality in ("NARROW", "UNCALIBRATED", "INVALID") and lmode in ("diagnostic", "legacy"):
            warn_txt = f"WARN: Cal={health.calibration_quality} ({health.calibration_advice[:48]}) | [C] Calib | [M] Mouse"

        canvas = render_patient_communication_screen(
            ctrl.patient_ui,
            width=width,
            height=height,
            cursor_xy=cursor_xy,
            raw_cursor_xy=raw_gaze_xy,
            tracking_state=tracking_state,
            input_mode=input_mode,
            eye_state_txt=eye_state_txt,
            viewport_transform=xform,
            camera_preview=(camera_preview if (show_pip and calib_overlay_prompt is None) else None),
            show_pip=False,
            top_inset_px=inset_px,
            warning_banner_text=warn_txt,
            camera_active=patient_camera_active,
        )

        # Hide webcam preview and technical diagnostics in focus4 / horizontal2 unless PiP [I] is explicitly enabled
        if lmode == "diagnostic" and calib_overlay_prompt is None:
            raw_s = f"({raw_gaze_xy[0]:.3f},{raw_gaze_xy[1]:.3f})" if raw_gaze_xy is not None else "N/A"
            cur_s = f"({cursor_xy[0]:.3f},{cursor_xy[1]:.3f})" if cursor_xy is not None else "N/A"
            diag_strip = f"DIAG | Backend={health.gaze_backend} | Cal={health.calibration_quality} | Raw={raw_s} | Cursor={cur_s} | FPS={fps:.1f} ({latency_ms:.1f}ms)"
            cv2.rectangle(canvas, (14, int(height * 0.855)), (width - 230, int(height * 0.895)), (12, 22, 34), -1)
            cv2.putText(canvas, diag_strip[:96], (20, int(height * 0.882)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 240, 255), 1, cv2.LINE_AA)

        if show_pip and camera_preview is not None and camera_preview.size > 0 and calib_overlay_prompt is None and calib_wizard_summary is None:
            pw, ph = (240, 180) if lmode == "diagnostic" else (200, 150)
            px, py = width - pw - 16, height - ph - 48
            if px > 20 and py > 20:
                pv = cv2.resize(camera_preview, (pw, ph), interpolation=cv2.INTER_NEAREST)
                canvas[py : py + ph, px : px + pw] = pv
                cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (0, 225, 255), 2)

        # Interactive calibration + validation target overlay / wizard summary
        if calib_overlay_prompt is not None:
            if isinstance(calib_overlay_prompt, dict):
                render_calibration_target_overlay(canvas, xform=xform, **calib_overlay_prompt)
            else:
                t_label, (tx, ty), status_msg = calib_overlay_prompt
                render_calibration_target_overlay(canvas, label=t_label, target_xy=(tx, ty), status_msg=status_msg, xform=xform)
        elif calib_wizard_summary is not None:
            render_calibration_summary_overlay(canvas, calib_wizard_summary)

    in_wizard = (ctrl.app_mode == AppMode.COMMUNICATION and (calib_overlay_prompt is not None or calib_wizard_summary is not None))
    if (not in_wizard) and not (ctrl.app_mode == AppMode.COMMUNICATION and getattr(ctrl.patient_ui, "layout_mode", "legacy") in ("focus4", *REACH_LAYOUTS)):
        _draw_nav_bar(
            canvas,
            ctrl.app_mode,
            width=width,
            height=height,
            communication_only=ctrl.communication_only,
            demo_banner=demo_banner,
        )
    elif demo_banner and not in_wizard:
        cv2.rectangle(canvas, (0, 0), (width, 26), (110, 65, 10), -1)
        cv2.putText(canvas, demo_banner, (16, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 245, 180), 1, cv2.LINE_AA)
    return canvas
