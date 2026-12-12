"""Optional lightweight Tkinter graphical launcher for ARGUS Reach (Physical Motors: STOP)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import platform
import secrets
import subprocess
import signal
import sys
import time
import webbrowser
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CARE_LOCAL_URL = "http://127.0.0.1:8765/"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.devices import enumerate_cameras
from src.gaze.v4_release import V4_BACKENDS
from src.gaze.model_registry import GazeModelRegistry, compute_file_sha256
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.iot import discover_local_lan_ip
from src.runtime.core_runtime import validate_all_artifacts
from src.runtime.pi_runtime import DEFAULT_PI_CONFIG_PATH, PiDeploymentConfig, list_reach_profiles


@dataclass(frozen=True)
class LauncherCardSpec:
    """Typed specification for a graphical launcher module card."""

    card_id: str
    title: str
    subtitle: str
    uses_webcam: bool
    experimental: bool
    safety_note: str
    command_args: tuple[str, ...]
    cwd_relative: bool = True


LAUNCHER_CARDS: tuple[LauncherCardSpec, ...] = (
    LauncherCardSpec(
        card_id="assist",
        title="Complete ARGUS Reach",
        subtitle="Three-page patient workspace, Care, Companion and Watch",
        uses_webcam=True,
        experimental=False,
        safety_note="Gaze for communication only; mobility stays isolated & disarmed.",
        command_args=(
            "scripts/run_argus.py",
            "--reach-profile",
            "desktop_external_webcam",
            "--gaze-backend",
            "gazenet_v4_onnx",
            "--threads",
            "2",
            "--calib-points",
            "16",
            "--dwell-seconds",
            "1.5",
            "--layout",
            "reach3",
            "--lan",
            "--session-mode",
            "demo",
            "--communication-only",
        ),
    ),
    LauncherCardSpec(
        card_id="patient",
        title="Patient communication",
        subtitle="Three-page dashboard with V4 and independent calibration",
        uses_webcam=True,
        experimental=False,
        safety_note="Communication only. Physical motors STOP.",
        command_args=(
            "scripts/run_argus.py",
            "--reach-profile",
            "desktop_external_webcam",
            "--communication-only",
            "--layout",
            "reach3",
            "--gaze-backend",
            "gazenet_v4_onnx",
            "--threads",
            "2",
            "--calib-points",
            "16",
            "--dwell-seconds",
            "1.5",
            "--lan",
        ),
    ),
    LauncherCardSpec(
        card_id="drive",
        title="ARGUS Drive (Sim)",
        subtitle="Hand-Only Wheelchair Simulator",
        uses_webcam=True,
        experimental=False,
        safety_note="Physical motors ALWAYS STOP. Starts DISARMED; never auto-arms.",
        command_args=(
            "scripts/run_hand_simulator_live.py",
            "--mode",
            "ai",
            "--motion-v4",
            "--prefer-external-camera",
            "--checkpoint",
            "models/hand_v2/hand_mlp_v2_selected.pt",
        ),
    ),
    LauncherCardSpec(
        card_id="care",
        title="ARGUS Care",
        subtitle="Caregiver Smartphone Web Dashboard",
        uses_webcam=False,
        experimental=False,
        safety_note="LAN auth & SQLite persistence; remote motor endpoints disabled.",
        command_args=("scripts/run_dashboard.py",),
    ),
    LauncherCardSpec(
        card_id="watch",
        title="ARGUS Watch",
        subtitle="Safety Monitoring Replay (SIMULATED / RECORDED)",
        uses_webcam=False,
        experimental=True,
        safety_note="EXPERIMENTAL, NOT MEDICAL DIAGNOSIS. Replay / recorded evaluation only.",
        command_args=("scripts/run_watch_replay.py",),
    ),
    LauncherCardSpec(
        card_id="companion",
        title="ARGUS Companion",
        subtitle="Virtual Companion Robot Interface",
        uses_webcam=False,
        experimental=True,
        safety_note="Virtual bedside face/voice feedback only (ESP32 HW disabled).",
        command_args=("scripts/run_companion.py", "--dashboard-url", "http://127.0.0.1:8765", "--tts"),
    ),
    LauncherCardSpec(
        card_id="eye_lab",
        title="V1 Eye Lab",
        subtitle="16-Pt Calibration & Vision Diagnostics",
        uses_webcam=True,
        experimental=False,
        safety_note="Inspect raw/smoothed gaze & collect fresh Screen V4 calibrations.",
        command_args=(
            "scripts/run_eye_diagnostic.py",
            "--gaze-backend",
            "gazenet_ds_cnn_onnx",
            "--threads",
            "2",
            "--calib-points",
            "16",
        ),
    ),
    LauncherCardSpec(
        card_id="eye_lab_v4",
        title="V4 Eye Lab",
        subtitle="Model and camera diagnostics with V4 ONNX",
        uses_webcam=True,
        experimental=True,
        safety_note="Standalone validation. Physical motors STOP.",
        command_args=("scripts/run_eye_diagnostic.py", "--gaze-backend", "gazenet_v4_onnx",
                      "--threads", "2", "--calib-points", "16"),
    ),
    LauncherCardSpec(
        card_id="hand_lab",
        title="Hand Gesture Lab",
        subtitle="Live seven-class hand recognition preview",
        uses_webcam=True,
        experimental=False,
        safety_note="Recognition preview only. Physical motors remain STOP.",
        command_args=(
            "scripts/run_hand_recognition.py",
            "--checkpoint",
            "models/hand_v2/hand_mlp_v2_selected.pt",
        ),
    ),
    LauncherCardSpec(
        card_id="health",
        title="Link & Health",
        subtitle="Model Registry, Pi Bundle & System Diagnostics",
        uses_webcam=False,
        experimental=False,
        safety_note="Checks DS-CNN ONNX, Hand V2, RAM/CPU, and profile configuration.",
        command_args=("scripts/run_p20_platform.py", "health"),
    ),
    LauncherCardSpec(
        card_id="demo",
        title="Simulated Demo",
        subtitle="Automated 5-Scenario System Walkthrough",
        uses_webcam=False,
        experimental=True,
        safety_note="Deterministic simulated demo verifying STOP invariant & locks.",
        command_args=("scripts/run_p20_platform.py", "demo"),
    ),
    LauncherCardSpec(
        card_id="tests",
        title="System Validation",
        subtitle="Full automated unittest suite",
        uses_webcam=False,
        experimental=False,
        safety_note="Runs full Python test suite verification.",
        command_args=("-m", "unittest", "discover", "-s", "tests", "-v"),
    ),
)

FRONT_MODE_COPY = {
    "assist": (
        "Messages and help",
        "Choose a picture to tell your caregiver what you need.",
        "Camera use requires consent. Mobility controls are separate and start stopped.",
    ),
    "eye_lab_v4": (
        "Eye tracking check",
        "Check the camera and see what the eye tracker detects.",
        "Camera use requires consent. This is a check and setup screen.",
    ),
    "hand_lab": (
        "Hand gesture check",
        "Show a hand sign to see what the camera recognizes.",
        "Camera use requires consent. Preview only; no motors move.",
    ),
    "drive": (
        "Wheelchair practice (simulation)",
        "Practice in a virtual room. This does not move a real wheelchair.",
        "Practice only. The virtual wheelchair starts stopped.",
    ),
}

FRONT_QUICK_MODES = (
    ("Messages", "assist"),
    ("Eye tracking", "eye_lab_v4"),
    ("Hand signs", "hand_lab"),
    ("Simulator", "drive"),
)

FRONT_CARD_DESCRIPTIONS = {
    "assist": ("Messages", "Ask for help or share what you need."),
    "eye_lab_v4": ("Eye tracking", "Check what the camera can see."),
    "hand_lab": ("Hand signs", "Try a hand sign and see the result."),
    "drive": ("Simulator", "Practice in a virtual room."),
}


def _rounded_polygon_points(x0: float, y0: float, x1: float, y1: float, radius: float) -> list[float]:
    """Return smooth, clockwise points for a rounded canvas panel."""
    r = max(0.0, min(radius, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    corners = ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0),
               (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180))
    points: list[float] = []
    for cx, cy, start in corners:
        for step in range(7):
            angle = math.radians(start + step * 15)
            points.extend((cx + math.cos(angle) * r, cy + math.sin(angle) * r))
    return points


def _draw_rounded_panel(
    canvas: Any,
    bounds: tuple[float, float, float, float],
    *,
    fill: str,
    outline: str,
    radius: float = 18,
    width: int = 1,
) -> int:
    """Draw a rounded, anti-aliased panel on a Tk canvas."""
    x0, y0, x1, y1 = bounds
    return int(canvas.create_polygon(
        *_rounded_polygon_points(x0, y0, x1, y1, radius),
        smooth=True, splinesteps=24, fill=fill, outline=outline, width=width,
    ))


def probe_launcher_readiness(repo_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Inspect model integrity, calibration registry, profiles, and camera node presence."""
    root = Path(repo_root)
    pi_cfg = PiDeploymentConfig.from_json(root / DEFAULT_PI_CONFIG_PATH) if (root / DEFAULT_PI_CONFIG_PATH).is_file() else PiDeploymentConfig()
    artifacts = validate_all_artifacts(
        hand_checkpoint=root / DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
        hand_landmarker=root / pi_cfg.hand_landmarker_path,
        face_landmarker=root / pi_cfg.face_landmarker_path,
        gaze_calibration=root / pi_cfg.gaze_calibration_path,
        pi_config=root / DEFAULT_PI_CONFIG_PATH,
    )
    registry = GazeModelRegistry()
    reg_audit = registry.audit_all()
    dscnn_path = root / "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx"
    hand_v2_path = root / DEFAULT_V2_SELECTED_CHECKPOINT_PATH
    profiles = list_reach_profiles() if (root / "configs/argus_reach_profiles.json").is_file() else {}
    capture_nodes = [camera for camera in enumerate_cameras() if camera.status == "CAPTURE"]
    video_nodes = [Path(camera.node).name for camera in capture_nodes]

    card_scripts_ok: Dict[str, bool] = {}
    for card in LAUNCHER_CARDS:
        first_arg = card.command_args[0]
        if first_arg.startswith("-"):
            card_scripts_ok[card.card_id] = True
        else:
            card_scripts_ok[card.card_id] = (root / first_arg).is_file()

    return {
        "python_exe": sys.executable,
        "physical_motor_invariant": "STOP",
        "auto_arm_mobility": False,
        "hand_v2_ready": hand_v2_path.is_file(),
        "hand_v2_sha256": compute_file_sha256(hand_v2_path) if hand_v2_path.is_file() else None,
        "dscnn_onnx_ready": dscnn_path.is_file(),
        "dscnn_onnx_sha256": compute_file_sha256(dscnn_path) if dscnn_path.is_file() else None,
        "gaze_registry_ready_count": int(reg_audit.get("ready_count", 0)),
        "gaze_registry_total": int(reg_audit.get("total_models", 0)),
        "reach_profiles_count": len(profiles),
        "camera_devices": video_nodes,
        "camera_present": len(video_nodes) > 0,
        "artifact_health": artifacts,
        "card_scripts_ok": card_scripts_ok,
    }


CARE_SERVER_CARDS = ("assist", "patient", "care")
GAZE_MODEL_CARDS = ("assist", "patient", "eye_lab", "eye_lab_v4")

def resolve_card_argv(
    card_id: str,
    *,
    python_exe: Optional[str] = None,
    camera_device: Optional[str] = None,
    camera_index: Optional[int] = None,
    gaze_backend: Optional[str] = None,
    session_mode: Optional[str] = None,
    calibration_points: Optional[int] = None,
    patient_profile: Optional[str] = None,
    auth_token: Optional[str] = None,
) -> List[str]:
    """Build exact subprocess argv for a launcher card without auto-arming mobility."""
    spec = next((c for c in LAUNCHER_CARDS if c.card_id == card_id), None)
    if spec is None:
        raise KeyError(f"Unknown launcher card: {card_id!r}")
    py = python_exe or sys.executable
    argv = [py, *spec.command_args]
    is_arm64 = platform.machine().lower() in ("aarch64", "arm64")
    if is_arm64 and card_id in ("assist", "patient") and "desktop_external_webcam" in argv:
        idx = argv.index("desktop_external_webcam")
        argv[idx] = "pi4_single_device"
    if card_id in ("assist", "patient"):
        argv.append("--camera-consent")
    if camera_device and spec.uses_webcam:
        argv.extend(("--camera-device", camera_device))
    elif camera_index is not None and spec.uses_webcam:
        argv.extend(("--camera-index", str(camera_index)))
    if gaze_backend and card_id in GAZE_MODEL_CARDS:
        argv.extend(("--gaze-backend", gaze_backend))
    elif (
        is_arm64
        and gaze_backend is None
        and card_id in ("assist", "patient")
        and not (PROJECT_ROOT / "models/gaze_net/v4/argus_gazenet_v4_best.onnx").is_file()
        and (PROJECT_ROOT / "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx").is_file()
    ):
        argv.extend(("--gaze-backend", "gazenet_ds_cnn_onnx"))
    if session_mode and card_id in CARE_SERVER_CARDS:
        argv.extend(("--session-mode", session_mode))
    if calibration_points and card_id in GAZE_MODEL_CARDS:
        argv.extend(("--calib-points", str(calibration_points)))
    if patient_profile and card_id in ("assist", "patient"):
        argv.extend(("--patient-profile", patient_profile))
    if card_id in ("assist", "patient", "eye_lab", "eye_lab_v4") and "--fullscreen" not in argv:
        argv.append("--fullscreen")
    if auth_token and card_id in CARE_SERVER_CARDS:
        if card_id == "care" and "--lan" not in argv:
            argv.append("--lan")
        argv.extend(("--auth-token", auth_token))
    return argv


class LauncherProcessManager:
    """Manages child subprocesses with webcam mutual-exclusion conflict prevention."""

    def __init__(self, *, repo_root: Path = PROJECT_ROOT, python_exe: Optional[str] = None) -> None:
        self.repo_root = Path(repo_root)
        self.python_exe = python_exe or sys.executable
        self._processes: Dict[str, subprocess.Popen[bytes]] = {}
        self.last_returncodes: Dict[str, int] = {}
        self._specs: Dict[str, LauncherCardSpec] = {c.card_id: c for c in LAUNCHER_CARDS}

    def refresh_exited(self) -> List[str]:
        """Reap finished child processes and return newly exited card IDs."""
        done: List[str] = []
        for cid, proc in list(self._processes.items()):
            code = proc.poll()
            if code is not None:
                self.last_returncodes[cid] = code
                done.append(cid)
                del self._processes[cid]
        return done

    def is_running(self, card_id: str) -> bool:
        """Report whether a module is still running."""
        return card_id in self._processes

    def active_webcam_card(self) -> Optional[str]:
        self.refresh_exited()
        for cid in self._processes:
            if self._specs[cid].uses_webcam:
                return cid
        return None

    def check_launch_allowed(self, card_id: str) -> tuple[bool, str]:
        """Enforce single-process per card and single exclusive webcam consumer."""
        self.refresh_exited()
        if card_id not in self._specs:
            return False, f"Unknown module card: {card_id}"
        if card_id in self._processes:
            return False, f"{self._specs[card_id].title} is already running."
        spec = self._specs[card_id]
        if card_id in CARE_SERVER_CARDS:
            server_card = next((c for c in self._processes if c in CARE_SERVER_CARDS), None)
            if server_card is not None:
                return False, f"Care already runs with {self._specs[server_card].title}. Open its dashboard."
        if spec.uses_webcam:
            blocker = self.active_webcam_card()
            if blocker is not None:
                return False, (
                    f"Webcam in use by {self._specs[blocker].title}. "
                    "Stop it first to prevent conflicting V4L2 camera access."
                )
        return True, "ok"

    def start(
        self, card_id: str, *, camera_device: Optional[str] = None, camera_index: Optional[int] = None,
        gaze_backend: Optional[str] = None,
        session_mode: Optional[str] = None, calibration_points: Optional[int] = None,
        patient_profile: Optional[str] = None,
        auth_token: Optional[str] = None,
    ) -> tuple[bool, str]:
        ok, reason = self.check_launch_allowed(card_id)
        if not ok:
            return False, reason
        argv = resolve_card_argv(
            card_id, python_exe=self.python_exe, camera_device=camera_device, camera_index=camera_index,
            gaze_backend=gaze_backend,
            session_mode=session_mode, calibration_points=calibration_points,
            patient_profile=patient_profile,
            auth_token=auth_token,
        )
        env = dict(os.environ)
        env.setdefault("QT_QPA_PLATFORM", "xcb")
        proc = subprocess.Popen(argv, cwd=str(self.repo_root), env=env)
        self._processes[card_id] = proc
        return True, f"Started {self._specs[card_id].title} (PID {proc.pid})"

    def stop(self, card_id: str) -> tuple[bool, str]:
        proc = self._processes.get(card_id)
        if proc is None:
            return False, f"{card_id} is not running."
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT) if card_id in CARE_SERVER_CARDS else proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        self._processes.pop(card_id, None)
        return True, f"Stopped {self._specs[card_id].title}"

    def stop_all(self) -> None:
        for cid in list(self._processes.keys()):
            self.stop(cid)


def launch_tk_gui(readiness: Dict[str, Any], manager: LauncherProcessManager) -> int:
    """Open the native module workspace with keyboard-accessible process controls."""
    import tkinter as tk
    from tkinter import font, ttk

    from src.ui import brand

    root = tk.Tk()
    root.title("ARGUS Control Center")
    screen_w, screen_h = int(root.winfo_screenwidth()), int(root.winfo_screenheight())
    ui_scale = min(1.25, max(0.82, min(screen_w / 1440.0, screen_h / 900.0)))
    window_w = min(max(760, int(1180 * ui_scale)), max(560, screen_w - 48))
    window_h = min(max(520, int(760 * ui_scale)), max(410, screen_h - 88))
    root.geometry(f"{window_w}x{window_h}")
    root.minsize(min(560, window_w), min(410, window_h))
    root.configure(bg=brand.GRAPHITE)
    body_font = font.nametofont("TkDefaultFont")
    body_font.configure(size=max(10, round(int(body_font.cget("size")) * ui_scale)))
    title_font = body_font.copy()
    title_font.configure(size=max(19, round(27 * ui_scale)), weight="bold")
    bold_font = body_font.copy()
    bold_font.configure(weight="bold")

    header = tk.Frame(root, bg="#000000", padx=16, pady=8)
    header.pack(fill="x")
    logo = None
    try:
        from PIL import Image, ImageTk

        with Image.open(brand.LOCKUP) as artwork:
            artwork.thumbnail((round(190 * ui_scale), round(58 * ui_scale)), Image.Resampling.LANCZOS)
            logo = ImageTk.PhotoImage(artwork, master=root)
    except (ImportError, OSError):
        pass
    brand_group = tk.Frame(header, bg="#000000")
    brand_group.pack(side="left")
    tk.Label(brand_group, image=logo, text="" if logo else "ARGUS", font=bold_font,
             fg=brand.TEXT, bg="#000000").pack(side="left")
    tk.Label(brand_group, text="CONTROL CENTER  ·  ASSISTIVE WORKSPACE",
             fg=brand.MUTED, bg="#000000", font=body_font).pack(side="left", padx=(14, 0))
    header_right = tk.Frame(header, bg="#000000")
    header_right.pack(side="right")
    sys_health_var = tk.StringVar(value="")
    tk.Label(header_right, textvariable=sys_health_var, fg=brand.MUTED, bg="#141418",
             font=("DejaVu Sans Mono", max(8, round(9 * ui_scale))), padx=10, pady=3).pack(side="left", padx=(0, 12))
    tk.Label(header_right, text="Physical motor: STOP", fg=brand.WARNING, bg="#000000",
             font=bold_font).pack(side="left")

    footer = tk.Frame(root, bg=brand.SURFACE, padx=16, pady=6)
    footer.pack(side="bottom", fill="x")
    status = tk.StringVar(value="Choose one of the four options to get started.")
    status_label = tk.Label(footer, textvariable=status, bg=brand.SURFACE, fg=brand.MUTED,
                            justify="left", anchor="w")
    status_label.pack(fill="x")
    footer.bind("<Configure>", lambda event: status_label.configure(wraplength=max(150, event.width - 32)))

    workspace = tk.Frame(root, bg=brand.GRAPHITE)
    workspace.pack(fill="both", expand=True)
    sidebar = tk.Frame(workspace, bg=brand.SURFACE, padx=8, pady=8)
    sidebar.configure(width=max(220, round(260 * ui_scale)))
    sidebar.pack_propagate(False)
    tk.Label(sidebar, text="Modules", font=bold_font, fg=brand.TEXT, bg=brand.SURFACE,
             anchor="w", padx=8).pack(fill="x", pady=(0, 4))
    module_list = tk.Listbox(
        sidebar, width=27, height=len(LAUNCHER_CARDS), bg=brand.SURFACE, fg=brand.TEXT,
        selectbackground=brand.SELECTED, selectforeground=brand.TEXT, activestyle="dotbox",
        selectmode="browse", exportselection=False, borderwidth=0, font=body_font,
        highlightthickness=2, highlightbackground=brand.SURFACE, highlightcolor=brand.LIME,
    )
    module_list.pack(fill="both", expand=True)
    scrollbar = tk.Scrollbar(sidebar, orient="vertical", command=module_list.yview)
    module_list.configure(yscrollcommand=lambda first, last: update_scrollbar(first, last))

    def update_scrollbar(first: str, last: str) -> None:
        scrollbar.set(first, last)
        if float(first) > 0.0 or float(last) < 1.0:
            scrollbar.place(relx=1, rely=0.09, relheight=0.9, anchor="ne")
        else:
            scrollbar.place_forget()

    work = tk.Frame(workspace, bg=brand.GRAPHITE, padx=20, pady=14)
    work.pack(side="left", fill="both", expand=True)
    hero_canvas = tk.Canvas(
        work, height=max(98, round(128 * ui_scale)), bg=brand.GRAPHITE,
        highlightthickness=0, bd=0,
    )
    hero_canvas.pack(fill="x", pady=(0, 12))

    _last_hero_size: list[tuple[int, int]] = [(0, 0)]

    def draw_hero(_event: Optional[tk.Event] = None) -> None:
        width = max(1, hero_canvas.winfo_width())
        height = max(1, hero_canvas.winfo_height())
        if (width, height) == _last_hero_size[0]:
            return
        _last_hero_size[0] = (width, height)
        hero_canvas.delete("all")
        _draw_rounded_panel(
            hero_canvas, (2, 2, width - 2, height - 2),
            fill="#211a30", outline="#44325f", radius=22,
        )
        hero_canvas.create_line(
            width * .48, height * .95, width * .59, height * .62,
            width * .70, height * .86, width * .83, height * .30,
            width * 1.02, height * .55,
            smooth=True, splinesteps=8, fill="#7043a6", width=max(2, round(3 * ui_scale)),
        )
        hero_canvas.create_line(
            width * .57, height * 1.1, width * .70, height * .68,
            width * .81, height * .91, width * .94, height * .44,
            smooth=True, splinesteps=8, fill="#a484d2", width=max(1, round(2 * ui_scale)),
        )
        hero_canvas.create_text(
            24, height * .36, text="Welcome to ARGUS", anchor="w",
            fill=brand.TEXT, font=("Segoe UI", max(16, round(21 * ui_scale)), "bold"),
        )
        hero_canvas.create_text(
            25, height * .70, text="Choose a tool. The advanced options are here when you need them.",
            anchor="w", fill=brand.MUTED, font=("Segoe UI", max(10, round(11 * ui_scale))),
        )
        _draw_rounded_panel(
            hero_canvas, (width - 202, 15, width - 22, 43),
            fill="#322645", outline="#574071", radius=14,
        )
        hero_canvas.create_text(
            width - 112, 29, text="LOCAL WORKSPACE", fill=brand.PURPLE_LIGHT,
            font=("Segoe UI", max(8, round(9 * ui_scale)), "bold"),
        )
    hero_canvas.bind("<Configure>", draw_hero)

    title = tk.StringVar()
    subtitle = tk.StringVar()
    scope = tk.StringVar()
    process = tk.StringVar()
    notes = tk.StringVar()

    def copy_line(value: tk.StringVar, foreground: str, family: font.Font, gap: int) -> tk.Label:
        label = tk.Label(work, textvariable=value, fg=foreground, bg=brand.GRAPHITE,
                         font=family, anchor="w", justify="left")
        label.pack(fill="x", pady=(0, gap))
        return label

    labels = [
        copy_line(scope, brand.PURPLE_LIGHT, bold_font, 4),
        copy_line(title, brand.TEXT, title_font, 6),
        copy_line(subtitle, brand.MUTED, body_font, 12),
        copy_line(process, brand.SUCCESS, bold_font, 4),
        copy_line(notes, brand.MUTED, body_font, 10),
    ]
    is_arm64 = platform.machine().lower() in ("aarch64", "arm64")
    v4_available = (PROJECT_ROOT / "models/gaze_net/v4/argus_gazenet_v4_best.onnx").is_file()
    v1_available = (PROJECT_ROOT / "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx").is_file()
    default_backend_label = "V1 DS-CNN ONNX" if (is_arm64 and not v4_available and v1_available) else "Module default"
    default_points_label = "9" if is_arm64 else "25"
    camera_option = tk.StringVar(value="Auto · first capture camera")
    backend_option = tk.StringVar(value=default_backend_label)
    session_option = tk.StringVar(value="Fresh Demo Session")
    point_option = tk.StringVar(value=default_points_label)
    profile_option = tk.StringVar(value="Patient 1 (p001)")
    session_modes = {"Fresh Demo Session": "demo", "Persistent Care Session": "persistent"}
    profile_choices = {
        "Patient 1 (p001)": "p001",
        "Patient 2 (p002)": "p002",
        "Guest (Temporary)": "guest",
    }
    backends = {"Module default": None, "V1 DS-CNN ONNX": "gazenet_ds_cnn_onnx",
                "V4 ONNX": V4_BACKENDS[0],
                "V4 PyTorch · Experimental": V4_BACKENDS[1],
                "Geometric · Diagnostic": "geometric"}
    camera_options: dict[str, tuple[Optional[str], Optional[int]]] = {
        camera_option.get(): (None, None),
    }
    selectors = tk.Frame(work, bg=brand.GRAPHITE)
    selectors.columnconfigure(1, weight=1)

    def selection_label(text: str, row: int) -> None:
        tk.Label(selectors, text=text, fg=brand.TEXT, bg=brand.GRAPHITE).grid(
            row=row, column=0, sticky="w", padx=(0, 10), pady=3,
        )

    selection_label("Camera", 0)
    camera_picker = ttk.Combobox(selectors, textvariable=camera_option, state="readonly", width=18)
    camera_picker.grid(row=0, column=1, sticky="ew", pady=3)
    selection_label("Gaze model", 1)
    backend_picker = ttk.Combobox(selectors, textvariable=backend_option, values=list(backends), state="readonly", width=18)
    backend_picker.grid(row=1, column=1, sticky="ew", pady=3)

    selection_label("Care session", 2)
    session_picker = ttk.Combobox(selectors, textvariable=session_option,
                                  values=list(session_modes), state="readonly")
    session_picker.grid(row=2, column=1, sticky="ew", pady=3)
    selection_label("Calibration points", 3)
    points_picker = ttk.Combobox(selectors, textvariable=point_option,
                                 values=("5", "9", "16", "25"), state="readonly")
    points_picker.grid(row=3, column=1, sticky="ew", pady=3)
    selection_label("Patient profile", 4)
    profile_picker = ttk.Combobox(selectors, textvariable=profile_option,
                                  values=list(profile_choices), state="readonly")
    profile_picker.grid(row=4, column=1, sticky="ew", pady=3)

    def refresh_cameras() -> None:
        previous = camera_options.get(camera_option.get())
        has_previous = previous is not None and previous != (None, None)
        preferred_usb: Optional[str] = None
        if sys.platform == "win32":
            # Windows camera enumeration would open/probe devices; offer explicit indices instead.
            options: dict[str, tuple[Optional[str], Optional[int]]] = {
                f"Windows camera {index}": (None, index) for index in range(6)
            }
        else:
            options = {"Auto · first capture camera": (None, None)}
            for device in enumerate_cameras():
                if device.status == "CAPTURE" and "isp" not in device.name.lower():
                    label = f"{device.name} · video{device.index} (CAPTURE)"
                    options[label] = (device.source, None)
                    if preferred_usb is None and "usb" in device.bus.lower():
                        preferred_usb = label
        if has_previous and previous not in options.values():
            options["Previously selected · unavailable"] = previous
        camera_options.clear()
        camera_options.update(options)
        camera_picker.configure(values=list(camera_options))
        if not has_previous:
            preferred = next((lbl for lbl in options if "c930e" in lbl.lower()), None) or preferred_usb
            default_camera = "Windows camera 0" if sys.platform == "win32" else "Auto · first capture camera"
            camera_option.set(preferred or default_camera)
        else:
            camera_option.set(next(label for label, selection in options.items() if selection == previous))

    tk.Button(selectors, text="Refresh", command=refresh_cameras, bg=brand.ELEVATED, fg=brand.TEXT,
              takefocus=True).grid(row=0, column=2, padx=(8, 0), pady=3)
    refresh_cameras()
    quick_modes = tk.Frame(work, bg=brand.GRAPHITE)
    quick_modes.pack(fill="x", pady=(2, 14))
    tk.Label(quick_modes, text="CHOOSE WHAT YOU WANT TO DO", fg=brand.PURPLE_LIGHT, bg=brand.GRAPHITE,
             font=bold_font, anchor="w").pack(fill="x", pady=(0, 5))
    quick_buttons = tk.Frame(quick_modes, bg=brand.GRAPHITE)
    quick_buttons.pack(fill="x")
    mode_card_canvases: dict[str, Any] = {}
    mode_card_hovered: set[str] = set()
    mode_card_accents = {
        "assist": brand.PURPLE_LIGHT,
        "eye_lab_v4": brand.LIME,
        "hand_lab": "#73C9FF",
        "drive": brand.WARNING,
    }
    for column in range(len(FRONT_QUICK_MODES)):
        quick_buttons.columnconfigure(column, weight=1, uniform="mode-card")
    buttons = tk.Frame(work, bg=brand.GRAPHITE)
    buttons.pack(fill="x")

    def process_button(text: str, command, *, primary: bool = False) -> tk.Button:
        background = brand.LIME if primary else brand.ELEVATED
        foreground = brand.BLACK if primary else brand.TEXT
        button = tk.Button(buttons, text=text, command=command, bg=background, fg=foreground,
                           activebackground=brand.PURPLE_LIGHT, activeforeground=brand.BLACK,
                           disabledforeground=brand.MUTED, borderwidth=0, font=bold_font,
                           padx=10, pady=5, takefocus=True, highlightthickness=2,
                           highlightbackground=brand.GRAPHITE, highlightcolor=brand.LIME)
        button.bind("<Return>", lambda _event: button.invoke())
        return button

    selected = LAUNCHER_CARDS[0]
    advanced_view = False

    session_token_var = tk.StringVar(value="Argus123")
    lan_ip = discover_local_lan_ip()
    care_lan_login_url = f"http://{lan_ip}:8765/login"
    care_status = tk.StringVar(value="Click to open · starts locally if needed")
    care_panel = tk.Frame(
        work, bg=brand.SURFACE, padx=14, pady=10,
        highlightthickness=1, highlightbackground=brand.LINE,
    )
    care_panel.pack(fill="x", pady=(0, 12), before=buttons)
    care_copy = tk.Frame(care_panel, bg=brand.SURFACE)
    care_copy.pack(side="left", fill="x", expand=True)
    tk.Label(care_copy, text="Care dashboard", fg=brand.TEXT, bg=brand.SURFACE,
             font=bold_font, anchor="w").pack(fill="x")
    tk.Label(care_copy, text=f"Local: {CARE_LOCAL_URL}  ·  Phone/LAN: {care_lan_login_url}",
             fg=brand.MUTED, bg=brand.SURFACE, anchor="w").pack(fill="x", pady=(2, 1))
    care_link = tk.Label(
        care_copy, text=CARE_LOCAL_URL, fg=brand.PURPLE_LIGHT, bg=brand.SURFACE,
        cursor="hand2", font=("Segoe UI", max(9, round(10 * ui_scale)), "underline"), anchor="w",
    )
    care_link.pack(fill="x")
    care_link.bind("<Button-1>", lambda _event: open_care_dashboard())
    token_row = tk.Frame(care_copy, bg=brand.SURFACE)
    token_row.pack(fill="x", pady=(4, 0))
    tk.Label(token_row, text="Web IoT login token:", fg=brand.MUTED, bg=brand.SURFACE,
             font=body_font).pack(side="left")
    tk.Entry(
        token_row, textvariable=session_token_var, fg=brand.SUCCESS, bg=brand.GRAPHITE,
        insertbackground=brand.TEXT, relief="flat", bd=4, width=18,
        font=("DejaVu Sans Mono", max(9, round(10 * ui_scale)), "bold"),
    ).pack(side="left", padx=(6, 8))

    def current_session_token() -> str:
        return session_token_var.get().strip() or "Argus123"

    def copy_session_token() -> None:
        tok = current_session_token()
        root.clipboard_clear()
        root.clipboard_append(tok)
        status.set(f"Copied Care web IoT login token ({tok}) to clipboard.")

    tk.Button(
        token_row, text="Copy token", command=copy_session_token,
        bg=brand.GRAPHITE, fg=brand.TEXT, relief="flat", bd=0,
        padx=8, pady=2, cursor="hand2",
    ).pack(side="left")
    tk.Button(
        token_row, text="Open Care UI", command=lambda: open_care_dashboard(),
        bg=brand.PURPLE, fg=brand.TEXT, relief="flat", bd=0,
        padx=10, pady=2, cursor="hand2",
    ).pack(side="left", padx=(8, 0))
    care_state_label = tk.Label(care_panel, textvariable=care_status, fg=brand.MUTED,
                                bg=brand.SURFACE, font=body_font, anchor="e", justify="right")
    care_state_label.pack(side="right", padx=(10, 0))

    def care_service_active() -> bool:
        return any(manager.is_running(card_id) for card_id in CARE_SERVER_CARDS)

    def open_care_dashboard() -> None:
        if not care_service_active():
            try:
                started, message = manager.start("care", auth_token=current_session_token())
            except OSError as exc:
                started, message = False, f"Unable to start the local Care dashboard: {exc}"
            if not started:
                status.set(message)
                refresh()
                return
            status.set("Starting the local Care dashboard…")
            care_status.set("Starting locally…")
            refresh()
            root.after(1100, lambda: webbrowser.open(CARE_LOCAL_URL))
            return
        webbrowser.open(CARE_LOCAL_URL)
        status.set("Opened the local Care dashboard in your browser.")

    def launch() -> None:
        from tkinter import messagebox

        allowed, reason = manager.check_launch_allowed(selected.card_id)
        if not allowed:
            status.set(reason)
            return
        if selected.uses_webcam and not messagebox.askyesno(
            "Camera consent", "Has the patient or guardian consented to local camera capture?", parent=root,
        ):
            return
        try:
            _, message = manager.start(
                selected.card_id,
                camera_device=camera_options.get(camera_option.get(), (None, None))[0],
                camera_index=camera_options.get(camera_option.get(), (None, None))[1],
                gaze_backend=backends.get(backend_option.get()),
                session_mode=session_modes[session_option.get()],
                calibration_points=int(point_option.get()),
                patient_profile=profile_choices[profile_option.get()],
                auth_token=current_session_token(),
            )
        except OSError as exc:
            message = f"Unable to start {selected.title}: {exc}"
        status.set(message)
        refresh()

    def stop() -> None:
        _, message = manager.stop(selected.card_id)
        status.set(message)
        refresh()

    launch_button = process_button("Start this option", launch, primary=True)
    launch_button.pack(side="left", padx=(0, 8))
    stop_button = process_button("Stop", stop)
    stop_button.pack(side="left")
    camera_readiness = (
        "Windows camera index selection available"
        if sys.platform == "win32"
        else f"Webcam {'detected' if readiness['camera_present'] else 'not detected'}"
    )
    check_text = (
        f"{camera_readiness}"
        f"   ·   GazeNet {'present' if readiness['dscnn_onnx_ready'] else 'missing'}"
        f"   ·   Hand V2 {'present' if readiness['hand_v2_ready'] else 'missing'}"
    )
    front_readiness = "The camera stays off until you choose a camera mode and confirm camera use."
    readiness_text = tk.StringVar(value=front_readiness)
    readiness_label = tk.Label(work, textvariable=readiness_text, fg=brand.MUTED, bg=brand.GRAPHITE,
                               anchor="sw", justify="left")
    readiness_label.pack(side="bottom", fill="x")

    _last_wrap_w: list[int] = [0]

    def wrap_details(event: tk.Event) -> None:
        w = max(150, event.width - 40)
        if abs(w - _last_wrap_w[0]) < 8:
            return
        _last_wrap_w[0] = w
        for label in (*labels, readiness_label):
            label.configure(wraplength=w)

    work.bind("<Configure>", wrap_details)

    for card in LAUNCHER_CARDS:
        module_list.insert("end", card.title.removeprefix("ARGUS "))
    module_list.selection_set(0)

    def refresh() -> None:
        for card_id in manager.refresh_exited():
            spec = next(card for card in LAUNCHER_CARDS if card.card_id == card_id)
            code = manager.last_returncodes[card_id]
            status.set(f"{spec.title} finished (exit {code}).")
        for index, card in enumerate(LAUNCHER_CARDS):
            running = manager.is_running(card.card_id)
            module_list.itemconfigure(index, foreground=brand.SUCCESS if running else brand.TEXT)
        running = manager.is_running(selected.card_id)
        available = readiness["card_scripts_ok"].get(selected.card_id, False)
        allowed, blocker = (True, "") if running else manager.check_launch_allowed(selected.card_id)
        if running:
            state = "RUNNING"
        elif not available:
            state = "SCRIPT UNAVAILABLE"
        elif not allowed:
            state = "WEBCAM BUSY"
        elif selected.uses_webcam and len(camera_options) == 1:
            state = "NO WEBCAM DETECTED"
        else:
            state = "STANDBY"
        simple_state = {
            "RUNNING": "Running",
            "SCRIPT UNAVAILABLE": "Not available",
            "WEBCAM BUSY": "Camera is already in use",
            "NO WEBCAM DETECTED": "No camera found",
            "STANDBY": "Ready to start",
        }.get(state, state)
        process.set(simple_state if not advanced_view else state)
        labels[3].configure(fg=brand.SUCCESS if running else (brand.MUTED if state == "STANDBY" else brand.WARNING))
        if selected.card_id in FRONT_MODE_COPY:
            simple_note = FRONT_MODE_COPY[selected.card_id][2]
            if not allowed:
                simple_note += " Another camera mode is running; stop it first."
            notes.set(simple_note)
        else:
            notes.set(selected.safety_note + (f"\n{blocker}" if not allowed else ""))
        launch_button.configure(state="normal" if available and allowed and not running else "disabled",
                                bg=brand.LIME if available and allowed and not running else brand.ELEVATED,
                                text=("Start this option" if not advanced_view else "Launch module"))
        stop_button.configure(state="normal" if running else "disabled")
        stop_button.configure(text=("Stop" if not advanced_view else "Stop process"))
        care_status.set("Running locally" if care_service_active() else "Click to open · starts locally if needed")
        for card_id in mode_card_canvases:
            draw_mode_card(card_id)

    def select(_event: Optional[tk.Event] = None) -> None:
        nonlocal selected
        indices = module_list.curselection()
        if indices:
            selected = LAUNCHER_CARDS[indices[0]]
        front_copy = FRONT_MODE_COPY.get(selected.card_id) if not advanced_view else None
        title.set(front_copy[0] if front_copy else selected.title)
        subtitle.set(front_copy[1] if front_copy else selected.subtitle)
        camera_picker.configure(state="readonly" if selected.uses_webcam else "disabled")
        backend_picker.configure(state="readonly" if selected.card_id in GAZE_MODEL_CARDS else "disabled")
        points_picker.configure(state="readonly" if selected.card_id in GAZE_MODEL_CARDS else "disabled")
        session_picker.configure(state="readonly" if selected.card_id in CARE_SERVER_CARDS else "disabled")
        if front_copy:
            parts = ["CAMERA NEEDED"] if selected.uses_webcam else ["SIMULATION ONLY"]
        else:
            parts = ["EXPERIMENTAL"] if selected.experimental else []
            if selected.uses_webcam:
                parts.append("WEBCAM")
            if selected.card_id in {"demo", "watch", "drive"}:
                parts.append("SIMULATED")
        scope.set("  /  ".join(parts))
        refresh()

    def choose_quick_mode(card_id: str) -> None:
        index = next(i for i, card in enumerate(LAUNCHER_CARDS) if card.card_id == card_id)
        module_list.selection_clear(0, "end")
        module_list.selection_set(index)
        module_list.see(index)
        select()

    _last_card_state: dict[str, tuple[int, int, bool, bool, bool, bool]] = {}

    def draw_mode_card(card_id: str) -> None:
        canvas = mode_card_canvases.get(card_id)
        if canvas is None:
            return
        width = max(120, canvas.winfo_width())
        height = max(90, canvas.winfo_height())
        selected_card = selected.card_id == card_id
        try:
            focused = canvas == root.focus_get()
        except (KeyError, tk.TclError):
            focused = False
        hovered = card_id in mode_card_hovered
        is_active = manager.is_running(card_id)
        state_key = (width, height, selected_card, focused, hovered, is_active)
        if _last_card_state.get(card_id) == state_key:
            return
        _last_card_state[card_id] = state_key
        canvas.delete("all")
        accent = mode_card_accents[card_id]
        fill = "#2B2535" if selected_card or hovered else brand.SURFACE
        outline = brand.LIME if selected_card or focused else (brand.PURPLE if hovered else brand.LINE)
        _draw_rounded_panel(canvas, (2, 2, width - 2, height - 2),
                            fill=fill, outline=outline, radius=18, width=2 if selected_card else 1)
        if selected_card or hovered:
            canvas.create_line(22, 4, width - 22, 4, fill=accent, width=3)
        canvas.create_oval(16, 15, 46, 45, fill=accent, outline="")
        canvas.create_text(31, 30, text=str(tuple(FRONT_CARD_DESCRIPTIONS).index(card_id) + 1),
                           fill=brand.BLACK, font=("Segoe UI", max(9, round(10 * ui_scale)), "bold"))
        if is_active:
            _draw_rounded_panel(canvas, (width - 82, 13, width - 14, 33),
                                fill="#193824", outline=brand.SUCCESS, radius=10, width=1)
            canvas.create_text(width - 48, 23, text="● ACTIVE", fill=brand.SUCCESS,
                               font=("Segoe UI", max(7, round(8 * ui_scale)), "bold"))
        label, description = FRONT_CARD_DESCRIPTIONS[card_id]
        canvas.create_text(58, 21, text=label, anchor="nw", fill=brand.TEXT,
                           font=("Segoe UI", max(10, round(12 * ui_scale)), "bold"),
                           width=max(50, width - 76))
        canvas.create_text(17, 58, text=description, anchor="nw", fill=brand.MUTED,
                           font=("Segoe UI", max(9, round(10 * ui_scale))),
                           width=max(70, width - 34), justify="left")
        canvas.create_line(width * .52, height - 15, width * .66, height - 25,
                           width * .78, height - 13, width * .98, height - 24,
                           smooth=True, splinesteps=8, fill=accent, width=2)

    for column, (_label, card_id) in enumerate(FRONT_QUICK_MODES):
        card_canvas = tk.Canvas(
            quick_buttons, height=max(104, round(124 * ui_scale)), bg=brand.GRAPHITE,
            highlightthickness=0, bd=0, cursor="hand2", takefocus=True,
        )
        card_canvas.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 5, 5))
        mode_card_canvases[card_id] = card_canvas
        card_canvas.bind("<Configure>", lambda _event, cid=card_id: draw_mode_card(cid))
        card_canvas.bind("<Button-1>", lambda _event, cid=card_id: choose_quick_mode(cid))
        card_canvas.bind("<Return>", lambda _event, cid=card_id: choose_quick_mode(cid))
        card_canvas.bind("<space>", lambda _event, cid=card_id: choose_quick_mode(cid))
        card_canvas.bind("<Enter>", lambda _event, cid=card_id: (mode_card_hovered.add(cid), draw_mode_card(cid)))
        card_canvas.bind("<Leave>", lambda _event, cid=card_id: (mode_card_hovered.discard(cid), draw_mode_card(cid)))
        card_canvas.bind("<FocusIn>", lambda _event, cid=card_id: draw_mode_card(cid))
        card_canvas.bind("<FocusOut>", lambda _event, cid=card_id: draw_mode_card(cid))

    def toggle_advanced() -> None:
        nonlocal advanced_view, selected
        advanced_view = not advanced_view
        if advanced_view:
            sidebar.pack(side="left", fill="y", before=work)
            selectors.pack(fill="x", pady=(0, 10), before=quick_modes)
            readiness_text.set(check_text)
            more_tools_button.configure(text="Hide extra tools and settings")
            index = next(i for i, card in enumerate(LAUNCHER_CARDS) if card.card_id == selected.card_id)
            module_list.selection_clear(0, "end")
            module_list.selection_set(index)
            module_list.see(index)
        else:
            selectors.pack_forget()
            sidebar.pack_forget()
            readiness_text.set(front_readiness)
            more_tools_button.configure(text="More tools and settings")
            if selected.card_id not in FRONT_MODE_COPY:
                selected = LAUNCHER_CARDS[0]
                module_list.selection_clear(0, "end")
                module_list.selection_set(0)
        select()

    more_tools_button = tk.Button(
        work, text="More tools and settings", command=toggle_advanced,
        bg=brand.GRAPHITE, fg=brand.PURPLE_LIGHT, activebackground=brand.SELECTED,
        activeforeground=brand.TEXT, borderwidth=0, font=bold_font,
        anchor="w", takefocus=True,
    )
    more_tools_button.pack(fill="x", pady=(12, 0))

    _last_tick_state: list[tuple[tuple[str, ...], bool]] = [((), False)]
    _tick_count: list[int] = [0]

    def _update_sys_health() -> None:
        parts: list[str] = []
        try:
            temp_c = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()) / 1000.0
            parts.append(f"CPU {temp_c:.0f}°C")
        except OSError:
            pass
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    avail_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                    parts.append(f"RAM {avail_gb:.1f}GB free")
                    break
        except OSError:
            pass
        sys_health_var.set("  ·  ".join(parts))

    def tick() -> None:
        manager.refresh_exited()
        running_now = tuple(sorted(c.card_id for c in LAUNCHER_CARDS if manager.is_running(c.card_id)))
        care_now = care_service_active()
        state_now = (running_now, care_now)
        if state_now != _last_tick_state[0]:
            _last_tick_state[0] = state_now
            refresh()
        if _tick_count[0] % 5 == 0:
            _update_sys_health()
        _tick_count[0] += 1
        root.after(1000, tick)

    def close() -> None:
        manager.stop_all()
        root.destroy()

    module_list.bind("<<ListboxSelect>>", select)
    module_list.bind("<Return>", lambda _event: launch_button.invoke())
    root.protocol("WM_DELETE_WINDOW", close)
    select()
    module_list.focus_set()
    root.after(500, tick)
    root.mainloop()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print readiness & launcher card commands without opening GUI")
    args = parser.parse_args(argv)
    readiness = probe_launcher_readiness()
    if args.dry_run:
        cards_out = [
            {
                "card_id": c.card_id,
                "title": c.title,
                "uses_webcam": c.uses_webcam,
                "experimental": c.experimental,
                "script_ok": readiness["card_scripts_ok"].get(c.card_id, False),
                "argv": resolve_card_argv(c.card_id),
            }
            for c in LAUNCHER_CARDS
        ]
        print(json.dumps({"readiness": readiness, "cards": cards_out}, indent=2))
        return 0
    manager = LauncherProcessManager()
    return launch_tk_gui(readiness, manager)


if __name__ == "__main__":
    raise SystemExit(main())
