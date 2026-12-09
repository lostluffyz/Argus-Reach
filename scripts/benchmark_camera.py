"""Standalone P1 camera performance and safety benchmark (dry-run, STOP-only)."""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.camera import CameraSource, OpenCVCamera
from src.control import SafetyConfig, SafetyController, WheelchairCommand
from src.fusion import FusionConfig, MultimodalInput, SafetyFusionEngine
from src.hardware import DryRunMotorDriver

DEFAULT_DURATION_S = 300.0
DEFAULT_WINDOW_S = 5.0
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "camera_benchmark.json"


def _percentile(sorted_values: List[float], pct: float) -> float:
    """Compute percentile from an already-sorted non-empty list using linear interpolation."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _read_process_memory_mb() -> Dict[str, float]:
    """Read current RSS and peak RSS (VmHWM / ru_maxrss) in MiB using Linux stdlib."""
    rss_mb = 0.0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    rss_mb = int(parts[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    peak_mb = max(peak_mb, int(parts[1]) / 1024.0)
    return {"rss_mb": round(rss_mb, 3), "peak_rss_mb": round(peak_mb, 3)}


def _latency_summary(samples_ms: List[float]) -> Dict[str, float]:
    if not samples_ms:
        return {"avg_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(samples_ms)
    return {
        "avg_ms": round(statistics.mean(ordered), 4),
        "median_ms": round(statistics.median(ordered), 4),
        "p95_ms": round(_percentile(ordered, 95.0), 4),
        "min_ms": round(ordered[0], 4),
        "max_ms": round(ordered[-1], 4),
    }


def run_benchmark(
    *,
    duration_s: float = DEFAULT_DURATION_S,
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
    target_fps: float = 30.0,
    fourcc: Optional[str] = None,
    buffer_size: Optional[int] = None,
    window_s: float = DEFAULT_WINDOW_S,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    camera_factory: Optional[Callable[[], CameraSource]] = None,
) -> Dict[str, Any]:
    """Run a timed camera read benchmark while strictly enforcing dry-run STOP."""
    if duration_s <= 0:
        raise ValueError(f"duration_s must be positive, got {duration_s}")
    if window_s <= 0:
        raise ValueError(f"window_s must be positive, got {window_s}")

    camera: CameraSource = (
        camera_factory()
        if camera_factory is not None
        else OpenCVCamera(
            camera_index=camera_index,
            width=width,
            height=height,
            target_fps=target_fps,
            fourcc=fourcc,
            buffer_size=buffer_size,
        )
    )
    fusion = SafetyFusionEngine(FusionConfig())
    controller = SafetyController(SafetyConfig())
    driver = DryRunMotorDriver()

    mem_start = _read_process_memory_mb()
    cpu_start = time.process_time()
    rusage_start = resource.getrusage(resource.RUSAGE_SELF)
    wall_start = time.monotonic()

    successful_reads = 0
    failed_reads = 0
    camera_init_failed = False
    interrupted = False
    only_stop_emitted = True
    observed_resolutions = set()
    failure_reasons: List[str] = []
    read_latencies_ms: List[float] = []
    safety_latencies_ms: List[float] = []
    window_fps_samples: List[float] = []
    cleanup_ok = False

    def record_failure(reason: str) -> None:
        if reason and reason not in failure_reasons and len(failure_reasons) < 20:
            failure_reasons.append(reason)

    def enforce_stop(packet, camera_ok: bool, now_s: float) -> None:
        nonlocal only_stop_emitted
        vetted = controller.evaluate(packet, camera_ok=camera_ok, now_s=now_s)
        if vetted.command != WheelchairCommand.STOP:
            only_stop_emitted = False
            vetted = controller.trigger_emergency_stop("p1_benchmark_movement_blocked", now_s=now_s)
        driver.send_command(vetted)
        if driver.current_command != WheelchairCommand.STOP:
            only_stop_emitted = False

    try:
        enforce_stop(controller.last_packet, camera_ok=True, now_s=wall_start)

        if not camera.open():
            camera_init_failed = True
            err = getattr(camera, "last_error", None) or "camera_open_failed"
            record_failure(str(err))
            enforce_stop(None, camera_ok=False, now_s=time.monotonic())
        else:
            deadline = wall_start + duration_s
            window_start = time.monotonic()
            window_frames = 0
            next_progress_log = wall_start + 30.0

            while True:
                now_loop = time.monotonic()
                if now_loop >= deadline:
                    break

                # Measure strictly camera.read() latency (excludes AI inference/hardware).
                t_read_start = time.perf_counter()
                frame = camera.read()
                t_read_end = time.perf_counter()
                read_ms = (t_read_end - t_read_start) * 1000.0

                t_safe_start = time.perf_counter()
                now_s = time.monotonic()
                fused = fusion.fuse(MultimodalInput(frame=frame, timestamp_s=now_s), now_s=now_s)
                enforce_stop(fused, camera_ok=frame.is_valid, now_s=now_s)
                t_safe_end = time.perf_counter()
                safety_latencies_ms.append((t_safe_end - t_safe_start) * 1000.0)

                if frame.is_valid:
                    successful_reads += 1
                    window_frames += 1
                    read_latencies_ms.append(read_ms)
                    observed_resolutions.add((frame.width, frame.height))
                else:
                    failed_reads += 1
                    record_failure(f"read_{frame.status.value}")

                window_elapsed = now_s - window_start
                if window_elapsed >= window_s:
                    window_fps_samples.append(window_frames / window_elapsed)
                    window_start = now_s
                    window_frames = 0

                if now_s >= next_progress_log:
                    elapsed_so_far = now_s - wall_start
                    avg_so_far = successful_reads / elapsed_so_far if elapsed_so_far > 0 else 0.0
                    print(
                        f"[BENCHMARK] elapsed={elapsed_so_far:.1f}s/{duration_s:.0f}s | "
                        f"ok={successful_reads} fail={failed_reads} | "
                        f"avg_fps={avg_so_far:.2f} | cmd={controller.current_command.value}"
                    )
                    next_progress_log = now_s + 30.0

            # Include final trailing window if at least 1.0s of samples accumulated.
            trailing_elapsed = time.monotonic() - window_start
            if trailing_elapsed >= 1.0 and window_frames > 0:
                window_fps_samples.append(window_frames / trailing_elapsed)

    except KeyboardInterrupt:
        interrupted = True
        record_failure("keyboard_interrupt")
    except Exception as exc:
        record_failure(f"unexpected_exception: {exc}")
        controller.trigger_emergency_stop("benchmark_unexpected_exception")
        driver.send_command(controller.last_packet)
    finally:
        try:
            driver.close()
            camera.release()
            cleanup_ok = (
                not camera.is_opened()
                and driver.closed
                and driver.current_command == WheelchairCommand.STOP
            )
        except Exception as cleanup_exc:
            cleanup_ok = False
            record_failure(f"cleanup_exception: {cleanup_exc}")

    wall_end = time.monotonic()
    cpu_end = time.process_time()
    rusage_end = resource.getrusage(resource.RUSAGE_SELF)
    mem_end = _read_process_memory_mb()

    total_runtime_s = max(wall_end - wall_start, 1e-9)
    cpu_elapsed_s = max(cpu_end - cpu_start, 0.0)
    user_cpu_s = max(rusage_end.ru_utime - rusage_start.ru_utime, 0.0)
    sys_cpu_s = max(rusage_end.ru_stime - rusage_start.ru_stime, 0.0)
    avg_fps = successful_reads / total_runtime_s

    res_list = [{"width": w, "height": h} for (w, h) in sorted(observed_resolutions)]
    actual_res = res_list[-1] if res_list else {
        "width": getattr(camera, "actual_width", 0),
        "height": getattr(camera, "actual_height", 0),
    }

    report: Dict[str, Any] = {
        "project": "NRL_ARGUS",
        "phase": "P1_CAMERA_BENCHMARK",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "configuration": {
            "camera_index": camera_index,
            "requested_width": width,
            "requested_height": height,
            "requested_fps": target_fps,
            "requested_fourcc": fourcc,
            "requested_buffer_size": buffer_size,
            "requested_duration_s": duration_s,
            "sampling_window_s": window_s,
        },
        "camera_info": {
            "backend": getattr(camera, "backend_name", "UNKNOWN"),
            "reported_fourcc": getattr(camera, "reported_fourcc", "UNKNOWN"),
            "reported_width": getattr(camera, "actual_width", 0),
            "reported_height": getattr(camera, "actual_height", 0),
            "reported_fps": getattr(camera, "reported_fps", 0.0),
            "actual_captured_resolution": actual_res,
            "observed_resolutions": res_list,
        },
        "frame_metrics": {
            "total_read_attempts": successful_reads + failed_reads,
            "successful_reads": successful_reads,
            "failed_reads": failed_reads,
            "average_measured_fps": round(avg_fps, 3),
            "window_count": len(window_fps_samples),
            "min_window_fps": round(min(window_fps_samples), 3) if window_fps_samples else 0.0,
            "max_window_fps": round(max(window_fps_samples), 3) if window_fps_samples else 0.0,
        },
        "latency_metrics": {
            "latency_scope": (
                "camera_read_only: measures OpenCVCamera.read() only; excludes future "
                "MediaPipe/PyTorch inference, full multimodal fusion, and hardware actuation"
            ),
            "camera_read_latency_ms": _latency_summary(read_latencies_ms),
            "safety_dry_run_overhead_ms": _latency_summary(safety_latencies_ms),
        },
        "resource_metrics": {
            "total_runtime_s": round(total_runtime_s, 3),
            "process_cpu_percent": round((cpu_elapsed_s / total_runtime_s) * 100.0, 2),
            "process_cpu_time_s": round(cpu_elapsed_s, 3),
            "user_cpu_time_s": round(user_cpu_s, 3),
            "system_cpu_time_s": round(sys_cpu_s, 3),
            "ram_rss_start_mb": mem_start["rss_mb"],
            "ram_rss_end_mb": mem_end["rss_mb"],
            "ram_peak_rss_mb": mem_end["peak_rss_mb"],
        },
        "reliability_and_safety": {
            "camera_init_failed": camera_init_failed,
            "camera_failure_count": failed_reads + (1 if camera_init_failed else 0),
            "failure_reasons": failure_reasons,
            "interrupted": interrupted,
            "cleanup_ok": cleanup_ok,
            "dry_run_mode": True,
            "only_stop_emitted": only_stop_emitted,
            "final_command": driver.current_command.value,
            "images_saved": 0,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS P1 camera performance benchmark")
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_S,
        help="Benchmark duration in seconds (default: 300)",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Video device index")
    parser.add_argument("--width", type=int, default=640, help="Requested frame width")
    parser.add_argument("--height", type=int, default=480, help="Requested frame height")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested target FPS")
    parser.add_argument("--fourcc", type=str, default=None, help="Optional FourCC code e.g. MJPG or YUYV")
    parser.add_argument("--buffer-size", type=int, default=None, help="Optional V4L2 buffer count")
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=DEFAULT_WINDOW_S,
        help="Sampling window duration in seconds for min/max FPS (default: 5)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="JSON output path (default: reports/camera_benchmark.json)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_benchmark(
        duration_s=args.duration,
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        fourcc=args.fourcc,
        buffer_size=args.buffer_size,
        window_s=args.window_seconds,
        output_path=args.output,
    )
    fm = report["frame_metrics"]
    lat = report["latency_metrics"]["camera_read_latency_ms"]
    res = report["resource_metrics"]
    rel = report["reliability_and_safety"]
    print("\n=== NRL_ARGUS P1 CAMERA BENCHMARK SUMMARY ===")
    print(f"Report saved to : {args.output}")
    print(f"Runtime         : {res['total_runtime_s']} s")
    print(f"Resolution      : {report['camera_info']['actual_captured_resolution']}")
    print(f"Frames (ok/fail): {fm['successful_reads']} / {fm['failed_reads']}")
    print(
        f"Measured FPS    : avg={fm['average_measured_fps']} | "
        f"min={fm['min_window_fps']} | max={fm['max_window_fps']}"
    )
    print(
        f"Read Latency ms : avg={lat['avg_ms']} | median={lat['median_ms']} | "
        f"p95={lat['p95_ms']}"
    )
    print(f"Process CPU/RAM : {res['process_cpu_percent']}% CPU | peak_rss={res['ram_peak_rss_mb']} MiB")
    print(
        f"Safety/Cleanup  : cleanup_ok={rel['cleanup_ok']} | "
        f"only_stop={rel['only_stop_emitted']} | final_cmd={rel['final_command']}"
    )
    return 1 if rel["camera_init_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
