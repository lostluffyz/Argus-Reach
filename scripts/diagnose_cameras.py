"""List local capture interfaces and optionally verify frames without saving images."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.devices import add_camera_arguments, camera_label, enumerate_cameras
from src.camera.opencv_camera import OpenCVCamera


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_camera_arguments(parser)
    parser.add_argument("--probe", action="store_true", help="Open and read frames from only the selected camera")
    parser.add_argument("--frames", type=int, default=12, choices=range(1, 61), metavar="1-60")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    devices = enumerate_cameras()
    result = {"devices": [asdict(node) for node in devices]}
    status = 0
    if args.probe:
        camera = OpenCVCamera(camera_index=args.camera_index, camera_device=args.camera_device,
                              width=640, height=480, target_fps=30, fourcc="MJPG", buffer_size=1)
        try:
            opened = camera.open()
            frames = sum(camera.read().is_valid for _ in range(args.frames)) if opened else 0
            result["probe"] = {
                "opened": opened, "valid_frames": frames, "requested_frames": args.frames,
                "description": camera_label(camera), "error": camera.last_error,
                "width": camera.actual_width, "height": camera.actual_height,
                "reported_fps": camera.reported_fps, "measured_fps": camera.measured_fps,
                "fourcc": camera.reported_fourcc, "backend": camera.backend_name,
            }
            status = int(frames != args.frames)
        finally:
            camera.release()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for node in devices:
            print(f"{node.node} {node.status:18s} {node.name} | {node.source}")
        if not devices:
            print("No /dev/video nodes available in this session.")
        if args.probe:
            probe = result["probe"]
            print(probe["description"])
            print(f"Valid frames: {frames}/{args.frames} | {probe['fourcc']} | {probe['backend']}")
            if probe["error"]:
                print(probe["error"], file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
