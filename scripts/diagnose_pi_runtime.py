"""Hardware-independent compatibility & readiness diagnostic for Raspberry Pi 4B."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional
from dataclasses import asdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.camera.devices import add_camera_arguments, camera_label, enumerate_cameras
from src.camera.opencv_camera import OpenCVCamera
from src.control import WheelchairCommand
from src.gaze import GazeCalibrationProfile, assess_calibration_quality
from src.iot import discover_local_lan_ip
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.protocol import LocalIoTStateStore
from src.runtime import PiDeploymentConfig, PiLightweightRuntime
from src.runtime.paths import resolve_config_path, resolve_model_path
from src.runtime.pi_runtime import DEFAULT_PI_CONFIG_PATH
from src.sim import DifferentialDriveSimulator


def check_package(mod_name: str) -> dict:
    try:
        mod = importlib.import_module(mod_name)
        ver = getattr(mod, "__version__", "installed")
        return {"installed": True, "version": str(ver)}
    except ImportError as exc:
        return {"installed": False, "error": str(exc)}


def _read_os_release() -> str:
    osr = Path("/etc/os-release")
    if osr.is_file():
        for ln in osr.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("PRETTY_NAME="):
                return ln.split("=", 1)[1].strip().strip('"')
    return platform.platform()


def _probe_v4l2_formats(video_devices: List[str]) -> Dict[str, Any]:
    if not video_devices:
        return {}
    if not shutil.which("v4l2-ctl"):
        return {"tool": "v4l2-ctl_unavailable"}
    out: Dict[str, Any] = {}
    for dev in video_devices[:3]:
        try:
            proc = subprocess.run(
                ["v4l2-ctl", "--device", dev, "--list-formats-ext"],
                capture_output=True,
                text=True,
                check=False,
                timeout=2.0,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()][:16]
            out[dev] = lines if proc.returncode == 0 else [f"error:{proc.stderr.strip()}"]
        except Exception as exc:
            out[dev] = [f"probe_error:{exc}"]
    return out


def _probe_hardware_env(*, probe_camera: bool = False, camera_index: Optional[int] = None, camera_device: Optional[str] = None) -> Dict[str, Any]:
    """Probe CPU temp, memory, disk, display, network, Pi throttling & ESP32 ports safely."""
    temp_c: Optional[float] = None
    tz = Path("/sys/class/thermal/thermal_zone0/temp")
    if tz.is_file():
        try:
            temp_c = round(float(tz.read_text(encoding="utf-8").strip()) / 1000.0, 2)
        except Exception:
            temp_c = None

    mem_mb: Dict[str, Any] = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            raw_m: Dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    parts = v.strip().split()
                    if parts and parts[0].isdigit():
                        raw_m[k] = int(parts[0])
            mem_mb = {
                "mem_total_mb": round(raw_m.get("MemTotal", 0) / 1024.0, 1),
                "mem_available_mb": round(raw_m.get("MemAvailable", 0) / 1024.0, 1),
                "swap_total_mb": round(raw_m.get("SwapTotal", 0) / 1024.0, 1),
            }
        except Exception:
            mem_mb = {}

    du = shutil.disk_usage(str(PROJECT_ROOT))
    disk_gb = {
        "total_gb": round(du.total / (1024.0**3), 2),
        "free_gb": round(du.free / (1024.0**3), 2),
    }

    drm_connected: List[str] = []
    drm_root = Path("/sys/class/drm")
    if drm_root.is_dir():
        for st_p in sorted(drm_root.glob("card*-*/status")):
            try:
                if st_p.read_text(encoding="utf-8").strip().lower() == "connected":
                    drm_connected.append(st_p.parent.name)
            except Exception:
                pass

    is_arm64 = platform.machine() in ("aarch64", "arm64")
    throttled: Dict[str, Any] = {"status": "NOT_ON_RASPBERRY_PI"}
    if is_arm64:
        try:
            proc = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, check=False, timeout=2.0)
            if proc.returncode == 0:
                val_s = proc.stdout.strip().split("=")[-1]
                bits = int(val_s, 16) if val_s.startswith("0x") else int(val_s)
                throttled = {
                    "raw_hex": hex(bits),
                    "under_voltage_now": bool(bits & 0x1),
                    "freq_capped_now": bool(bits & 0x2),
                    "throttled_now": bool(bits & 0x4),
                    "under_voltage_occurred": bool(bits & 0x10000),
                    "throttled_occurred": bool(bits & 0x40000),
                }
            else:
                throttled = {"status": "vcgencmd_unavailable"}
        except Exception as exc:
            throttled = {"status": f"probe_error:{exc}"}

    serial_ports: List[str] = []
    for pat in ("ttyUSB*", "ttyACM*"):
        serial_ports.extend(sorted(str(p) for p in Path("/dev").glob(pat)))
    if Path("/dev/serial/by-id").is_dir():
        serial_ports.extend(sorted(str(p) for p in Path("/dev/serial/by-id").iterdir()))

    video_devices = sorted(str(p) for p in Path("/dev").glob("video*")) if Path("/dev").exists() else []
    cam_probe: Dict[str, Any] = {"probed": False}
    if probe_camera:
        capture = OpenCVCamera(camera_index=camera_index, camera_device=camera_device, fourcc="MJPG")
        try:
            opened = capture.open()
            frame = capture.read() if opened else None
            cam_probe = {
                "probed": True, "opened": opened,
                "frame_ok": bool(frame and frame.is_valid),
                "shape": list(frame.data.shape) if frame and frame.is_valid else None,
                "description": camera_label(capture),
                "error": capture.last_error,
            }
        finally:
            capture.release()
    try:
        lan_ip = discover_local_lan_ip()
    except OSError:
        lan_ip = None
    return {
        "cpu_temperature_c": temp_c,
        "memory_mb": mem_mb,
        "disk_gb": disk_gb,
        "display": {
            "x11_display": os.environ.get("DISPLAY"),
            "wayland_display": os.environ.get("WAYLAND_DISPLAY"),
            "qt_qpa_platform": os.environ.get("QT_QPA_PLATFORM"),
            "gui_available": bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
            "drm_connected_outputs": drm_connected,
        },
        "network": {
            "primary_lan_ip": lan_ip,
            "loopback_dashboard_default": "127.0.0.1:8765",
        },
        "power_throttling": throttled,
        "esp32_serial_candidates": sorted(set(serial_ports)),
        "camera_formats": _probe_v4l2_formats(video_devices),
        "camera_probe": cam_probe,
    }


def _check_dashboard_and_simulator_readiness() -> Dict[str, Any]:
    dash_ready = False
    dash_err: Optional[str] = None
    try:
        store = LocalIoTStateStore(db_path=Path(":memory:"))
        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store, enable_lan=False)
        srv.start(background=True)
        dash_ready = srv.port > 0
        srv.stop()
    except Exception as exc:
        dash_err = str(exc)

    sim_ready = False
    sim_err: Optional[str] = None
    try:
        sim = DifferentialDriveSimulator()
        snap = sim.step(WheelchairCommand.STOP, 0.05, simulated_armed=False, emergency_stop=False)
        sim_ready = snap is not None
    except Exception as exc:
        sim_err = str(exc)

    return {
        "dashboard_loopback_ready": dash_ready,
        "dashboard_error": dash_err,
        "simulator_ready": sim_ready,
        "simulator_error": sim_err,
        "physical_motor_output": "STOP",
    }


def run_diagnostics(config_path: Path, *, probe_camera: bool = False, camera_index: Optional[int] = None, camera_device: Optional[str] = None) -> dict:
    arch = platform.machine()
    py_ver = platform.python_version()
    py_minor = sys.version_info[:2]
    is_arm64 = arch in ("aarch64", "arm64")

    resolved_cfg = resolve_config_path(config_path)
    cfg = PiDeploymentConfig.from_json(resolved_cfg) if resolved_cfg.is_file() else PiDeploymentConfig()

    pkgs = {
        "numpy": check_package("numpy"),
        "cv2": check_package("cv2"),
        "mediapipe": check_package("mediapipe"),
        "torch": check_package("torch"),
        "onnxruntime": check_package("onnxruntime"),
        "PIL": check_package("PIL"),
        "paho.mqtt": check_package("paho.mqtt"),
        "serial": check_package("serial"),
        "qrcode": check_package("qrcode"),
    }

    from scripts.setup_models import verify_models

    model_hashes = verify_models(repo_root=PROJECT_ROOT)

    hand_v2_p = resolve_model_path(cfg.hand_model_path)
    hand_lm_p = resolve_model_path(cfg.hand_landmarker_path)
    face_lm_p = resolve_model_path(cfg.face_landmarker_path)
    gaze_cal_p = resolve_model_path(cfg.gaze_calibration_path)
    gazenet_p = resolve_model_path(cfg.gazenet_checkpoint_path) if cfg.gazenet_checkpoint_path else None

    artifacts = {
        "pi_config": str(resolved_cfg),
        "pi_config_exists": resolved_cfg.is_file(),
        "hand_v2_model_exists": hand_v2_p.is_file(),
        "hand_landmarker_exists": hand_lm_p.is_file(),
        "face_landmarker_exists": face_lm_p.is_file(),
        "gaze_calibration_exists": gaze_cal_p.is_file(),
        "gazenet_checkpoint_configured": str(gazenet_p) if gazenet_p else None,
        "gazenet_checkpoint_exists": bool(gazenet_p and gazenet_p.is_file()),
    }

    calib_diag = {}
    if gaze_cal_p.is_file():
        try:
            prof = GazeCalibrationProfile.from_json(gaze_cal_p)
            calib_diag = assess_calibration_quality(prof)
        except Exception as exc:
            calib_diag = {"error": str(exc)}

    diag_cfg_dict = dict(cfg.__dict__)
    diag_cfg_dict["enable_dashboard_server"] = False
    rt = PiLightweightRuntime(PiDeploymentConfig(**diag_cfg_dict))
    dec, m = rt.step(None, hand_model_available=False, now_s=1.0)
    rt.close()

    video_devices = sorted(str(p) for p in Path("/dev").glob("video*")) if Path("/dev").exists() else []
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    return {
        "verification_scope": (
            "Executed on target ARM64 host"
            if is_arm64
            else "Laptop x86_64 hardware-independent dry check (ARM64 Pi execution NOT yet tested)"
        ),
        "host": {
            "machine": arch,
            "os_pretty": _read_os_release(),
            "platform": platform.platform(),
            "python_version": py_ver,
            "recommended_pi_python": "3.11 (Raspberry Pi OS Bookworm 64-bit) or 3.12 (supported: 3.11-3.13)",
            "desktop_python_mismatch": py_minor >= (3, 14) and not is_arm64,
        },
        "packages": pkgs,
        "artifacts": artifacts,
        "model_hash_verification": {
            "all_required_verified": model_hashes["all_required_verified"],
            "missing_required": model_hashes["missing_required"],
            "invalid_hashes": model_hashes["invalid_hashes"],
            "models": [
                {"model_id": item["model_id"], "status": item["status"], "required": item["required"]}
                for item in model_hashes["models"]
            ],
        },
        "gaze_calibration_diagnostics": calib_diag,
        "runtime_safety_check": {
            "hardware_motors_enabled": cfg.hardware_motors_enabled,
            "null_frame_mobility_cmd": dec.enforced_packet.command.value,
            "null_frame_physical_cmd": m.physical_motor_command.value,
            "gaze_backend_used": m.gaze_backend_used,
            "gaze_fallback_active": m.gaze_fallback_active,
        },
        "subsystem_readiness": _check_dashboard_and_simulator_readiness(),
        "video_devices_detected": video_devices,
        "camera_devices": [asdict(camera) for camera in enumerate_cameras()],
        "hardware_probes": _probe_hardware_env(
            probe_camera=probe_camera, camera_index=camera_index, camera_device=camera_device,
        ),
        "peak_process_rss_mb": round(rss_kb / 1024.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="NRL_ARGUS Raspberry Pi compatibility diagnostic")
    parser.add_argument("--config", type=Path, default=DEFAULT_PI_CONFIG_PATH)
    parser.add_argument("--probe-camera", action="store_true", help="Open and read a frame from the selected camera")
    add_camera_arguments(parser)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    rep = run_diagnostics(args.config, probe_camera=bool(args.probe_camera), camera_index=args.camera_index, camera_device=args.camera_device)
    txt = json.dumps(rep, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
