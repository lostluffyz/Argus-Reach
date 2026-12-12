"""Linux V4L2 discovery without opening a video stream."""

import argparse
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, Optional

_NODE = re.compile(r"video(\d+)$")
_QUERYCAP = 0x80685600  # _IOR('V', 0, struct v4l2_capability), Linux x86-64 and ARM64
_CAPABILITY = struct.Struct("=16s32s32s6I")
_VIDEO_CAPTURE = 0x00000001 | 0x00001000
_META_CAPTURE = 0x00800000
_DEVICE_CAPS = 0x80000000
_STABLE_FOLDERS = ("by-id", "by-path")


@dataclass(frozen=True)
class CameraDevice:
    index: int
    node: str
    name: str
    stable_path: Optional[str]
    bus: str
    status: str

    @property
    def source(self) -> str:
        return self.stable_path or self.node

    @property
    def identity(self) -> str:
        return self.stable_path or f"{self.bus}|{self.name}|{self.node}"


def _decode(value: bytes) -> str:
    return value.split(b"\0", 1)[0].decode("utf-8", errors="replace")


def inspect_camera(source: str, *, stable_path: Optional[str] = None) -> CameraDevice:
    """Classify one local V4L2 node using its per-device capabilities."""
    import fcntl

    path = Path(source)
    resolved = path.resolve()
    match = _NODE.fullmatch(resolved.name)
    index = int(match.group(1)) if match is not None else -1
    name, bus = resolved.name, ""
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as device:
            buffer = bytearray(_CAPABILITY.size)
            fcntl.ioctl(device.fileno(), _QUERYCAP, buffer, True)
        _, card, bus_info, _, capabilities, device_caps, *_ = _CAPABILITY.unpack(buffer)
        name, bus = _decode(card).strip(), _decode(bus_info).strip()
        flags = device_caps if capabilities & _DEVICE_CAPS else capabilities
        status = "CAPTURE" if flags & _VIDEO_CAPTURE else (
            "METADATA_ONLY" if flags & _META_CAPTURE else "NOT_CAPTURE"
        )
    except OSError as error:
        status = {
            errno.ENOENT: "MISSING", errno.ENODEV: "MISSING",
            errno.EACCES: "PERMISSION_DENIED", errno.EPERM: "PERMISSION_DENIED",
            errno.EBUSY: "BUSY", errno.ENOTTY: "NOT_CAPTURE",
        }.get(error.errno, f"V4L2_ERROR_{error.errno}")
    return CameraDevice(index, str(resolved), name, stable_path, bus, status)


def enumerate_cameras(dev_root: Path = Path("/dev")) -> list[CameraDevice]:
    """Return capture and non-capture nodes, keeping aliases on the same device."""
    if not sys.platform.startswith("linux"):
        return []
    aliases = {}
    for folder in _STABLE_FOLDERS:
        for link in sorted((dev_root / "v4l" / folder).glob("*")):
            if link.is_symlink() and link.exists():
                aliases.setdefault(link.resolve(), str(link))
    paths = [path for path in dev_root.glob("video*") if _NODE.fullmatch(path.name)]
    paths.sort(key=lambda path: int(path.name[5:]))
    return [inspect_camera(str(path), stable_path=aliases.get(path.resolve())) for path in paths]


def camera_status_message(device: CameraDevice, selection: str) -> str:
    """Translate V4L2 diagnostics into an operator-actionable message."""
    guidance = {
        "MISSING": "Reconnect the webcam or select a listed capture device.",
        "METADATA_ONLY": "Select this webcam’s video capture node, usually video-index0.",
        "NOT_CAPTURE": "Select a node with V4L2 Video Capture capability.",
        "PERMISSION_DENIED": "Check your session's device ACL or video group access and reconnect.",
        "BUSY": "Close other camera applications and retry.",
    }
    return f"{selection}: {device.status}. {guidance.get(device.status, 'Inspect the V4L2 device and driver.')}"


def choose_camera(
    index: Optional[int],
    device_path: Optional[str],
    *,
    preferred_name_hint: Optional[str] = None,
) -> CameraDevice:
    """Resolve one camera. An explicit failing selection never falls back to another."""
    # Windows does not expose V4L2 nodes. Resolve a numeric OpenCV index without
    # opening/probing the camera; OpenCVCamera opens it only after the app's consent gate.
    if os.name == "nt":
        if device_path is not None:
            raise ValueError("On Windows, select a camera with --camera-index; --camera-device is for Linux V4L2")
        selected_index = 0 if index is None else index
        return CameraDevice(selected_index, str(selected_index), f"Windows camera {selected_index}", None, "", "CAPTURE")
    if device_path is not None:
        path = Path(device_path)
        if not (path.is_absolute() and (not path.exists() or path.resolve().parent == Path("/dev")) and (
            _NODE.fullmatch(path.name) or path.parent in tuple(Path("/dev/v4l") / d for d in _STABLE_FOLDERS)
        )):
            raise ValueError("Use a local /dev/videoN or /dev/v4l/by-id or by-path entry")
    devices = enumerate_cameras()
    if index is None and device_path is None:
        if preferred_name_hint:
            needle = preferred_name_hint.strip().lower()
            for device in devices:
                hay = f"{device.name} {device.stable_path or ''}".lower()
                if device.status == "CAPTURE" and needle in hay:
                    return device
            raise OSError(
                f"Explicitly preferred external camera matching {preferred_name_hint!r} is unavailable; "
                "refusing silent fallback to another camera."
            )
        for device in devices:
            if device.status == "CAPTURE" and "usb" in device.bus.lower():
                return device
        for device in devices:
            if device.status == "CAPTURE" and "isp" not in device.name.lower():
                return device
        for device in devices:
            if device.status == "CAPTURE":
                return device
        detail = ", ".join(f"{device.node}={device.status}" for device in devices)
        raise OSError("No accessible V4L2 capture camera" + (f" ({detail})" if detail else " (/dev/video* absent)"))
    selected = device_path if device_path is not None else f"/dev/video{index}"
    path = Path(selected)
    camera = next((candidate for candidate in devices if candidate.node == str(path.resolve())), None)
    if camera is None:
        camera = inspect_camera(selected, stable_path=device_path if path.is_symlink() else None)
    if camera.status != "CAPTURE":
        raise OSError(camera_status_message(camera, selected))
    return camera


def _camera_index(value: str) -> int:
    try:
        index = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a nonnegative camera index") from exc
    if index < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative camera index")
    return index


def add_camera_arguments(parser: argparse.ArgumentParser) -> None:
    """Install the same mutually exclusive camera options on each live command."""
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--camera-index", type=_camera_index, help="Exact /dev/videoN capture number")
    selector.add_argument("--camera-device", help="Exact stable /dev/v4l/by-id or by-path entry")


def camera_label(camera: Any) -> str:
    """Describe the selected capture and negotiated stream for operator displays."""
    if camera is None:
        return "Camera unavailable or disabled"
    device = getattr(camera, "device", None)
    if device is None:
        return "CAMERA OFFLINE" if getattr(camera, "last_error", None) else "Injected camera source"
    width = camera.actual_width or camera.requested_width
    height = camera.actual_height or camera.requested_height
    cfg_fps = float(getattr(camera, "reported_fps", 0.0) or getattr(camera, "requested_fps", 0.0) or 0.0)
    meas_fps = float(getattr(camera, "measured_fps", 0.0) or 0.0)
    status = "CAPTURING" if camera.connected else "OFFLINE"
    return f"{status} | {device.name} {width}x{height} cfg {cfg_fps:.1f} / meas {meas_fps:.1f} FPS | {device.source}"
