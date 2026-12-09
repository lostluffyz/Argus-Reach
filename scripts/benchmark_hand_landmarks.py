"""Guided P2.1 hand landmark benchmark with strict dry-run STOP enforcement."""

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from scripts.benchmark_camera import (
    _latency_summary,
    _read_process_memory_mb,
)
from src.camera import CameraSource, OpenCVCamera
from src.control import SafetyConfig, SafetyController, WheelchairCommand
from src.fusion import FusionConfig, MultimodalInput, SafetyFusionEngine
from src.hand import (
    DEFAULT_HAND_MODEL_PATH,
    HAND_FEATURE_DIM,
    HandLandmarkerConfig,
    MediaPipeHandLandmarker,
    NUM_HAND_LANDMARKS,
    is_valid_normalized_feature,
)
from src.hardware import DryRunMotorDriver

DEFAULT_DURATION_S = 120.0
DEFAULT_WINDOW_S = 5.0
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "hand_landmark_benchmark.json"


@dataclass(frozen=True)
class GuidedStageSpec:
    """Definition of one guided benchmark time window (expected condition only)."""

    stage_id: int
    start_s: float
    end_s: float
    expected_condition: str
    instruction: str


GUIDED_STAGE_SPECS = (
    GuidedStageSpec(
        stage_id=1,
        start_s=0.0,
        end_s=20.0,
        expected_condition="no_hand",
        instruction="0-20s: Keep NO hand visible in front of the camera.",
    ),
    GuidedStageSpec(
        stage_id=2,
        start_s=20.0,
        end_s=40.0,
        expected_condition="right_hand",
        instruction="20-40s: Hold your RIGHT hand clearly in front of the camera.",
    ),
    GuidedStageSpec(
        stage_id=3,
        start_s=40.0,
        end_s=60.0,
        expected_condition="left_hand",
        instruction="40-60s: Hold your LEFT hand clearly in front of the camera.",
    ),
    GuidedStageSpec(
        stage_id=4,
        start_s=60.0,
        end_s=80.0,
        expected_condition="varied_finger_positions",
        instruction="60-80s: Show different finger positions (open palm, fist, pointing, thumbs).",
    ),
    GuidedStageSpec(
        stage_id=5,
        start_s=80.0,
        end_s=100.0,
        expected_condition="varied_distance_orientation",
        instruction="80-100s: Move your hand closer/farther and tilt orientations.",
    ),
    GuidedStageSpec(
        stage_id=6,
        start_s=100.0,
        end_s=120.0,
        expected_condition="loss_and_reacquisition",
        instruction="100-120s: Remove and reintroduce your hand repeatedly.",
    ),
)


@dataclass
class _StageAccumulator:
    spec: GuidedStageSpec
    frames_processed: int = 0
    successful_camera_reads: int = 0
    failed_camera_reads: int = 0
    frames_with_detected_hands: int = 0
    frames_without_detected_hands: int = 0
    frames_with_21_valid_landmarks: int = 0
    invalid_landmark_samples: int = 0
    valid_normalized_feature_vectors: int = 0
    handedness_distribution: Dict[str, int] = field(
        default_factory=lambda: {"Left": 0, "Right": 0, "Unknown": 0}
    )
    tracking_loss_events: int = 0
    reacquisition_events: int = 0
    inference_latencies_ms: List[float] = field(default_factory=list)
    first_seen_s: Optional[float] = None
    last_seen_s: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        duration = (
            max(self.last_seen_s - self.first_seen_s, 1e-9)
            if self.first_seen_s is not None and self.last_seen_s is not None
            else 0.0
        )
        avg_fps = self.successful_camera_reads / duration if duration > 0 else 0.0
        det_rate = (
            self.frames_with_detected_hands / self.successful_camera_reads
            if self.successful_camera_reads > 0
            else 0.0
        )
        return {
            "stage_id": self.spec.stage_id,
            "time_range_s": [round(self.spec.start_s, 2), round(self.spec.end_s, 2)],
            "expected_condition": self.spec.expected_condition,
            "expected_condition_note": (
                "Expected user instruction only; not independently verified ground truth."
            ),
            "instruction": self.spec.instruction,
            "frames_processed": self.frames_processed,
            "successful_camera_reads": self.successful_camera_reads,
            "failed_camera_reads": self.failed_camera_reads,
            "frames_with_detected_hands": self.frames_with_detected_hands,
            "frames_without_detected_hands": self.frames_without_detected_hands,
            "observed_detection_rate_not_accuracy": round(det_rate, 4),
            "frames_with_21_valid_landmarks": self.frames_with_21_valid_landmarks,
            "invalid_landmark_samples": self.invalid_landmark_samples,
            "valid_normalized_feature_vectors": self.valid_normalized_feature_vectors,
            "handedness_distribution": dict(self.handedness_distribution),
            "tracking_loss_events": self.tracking_loss_events,
            "reacquisition_events": self.reacquisition_events,
            "average_stage_fps": round(avg_fps, 3),
            "mediapipe_inference_latency_ms": _latency_summary(self.inference_latencies_ms),
        }


def build_stage_schedule(duration_s: float, guided: bool) -> List[_StageAccumulator]:
    """Scale the 6-stage guided sequence to the requested benchmark duration."""
    if not guided:
        return [
            _StageAccumulator(
                GuidedStageSpec(
                    stage_id=1,
                    start_s=0.0,
                    end_s=duration_s,
                    expected_condition="unguided",
                    instruction=f"0-{duration_s:.0f}s: Unguided hand landmark test.",
                )
            )
        ]

    scale = duration_s / 120.0
    stages = []
    for spec in GUIDED_STAGE_SPECS:
        scaled_spec = GuidedStageSpec(
            stage_id=spec.stage_id,
            start_s=spec.start_s * scale,
            end_s=spec.end_s * scale,
            expected_condition=spec.expected_condition,
            instruction=spec.instruction,
        )
        stages.append(_StageAccumulator(scaled_spec))
    return stages


def _select_stage(stages: List[_StageAccumulator], elapsed_s: float) -> _StageAccumulator:
    for stage in stages:
        if elapsed_s < stage.spec.end_s:
            return stage
    return stages[-1]


def run_hand_benchmark(
    *,
    duration_s: float = DEFAULT_DURATION_S,
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
    target_fps: float = 30.0,
    window_s: float = DEFAULT_WINDOW_S,
    model_path: Path = DEFAULT_HAND_MODEL_PATH,
    guided: bool = True,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    camera_factory: Optional[Callable[[], CameraSource]] = None,
    landmarker_factory: Optional[Callable[[], MediaPipeHandLandmarker]] = None,
) -> Dict[str, Any]:
    """Execute the P2.1 hand landmark benchmark while keeping wheelchair in STOP."""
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
        )
    )
    landmarker: MediaPipeHandLandmarker = (
        landmarker_factory()
        if landmarker_factory is not None
        else MediaPipeHandLandmarker(HandLandmarkerConfig(model_path=model_path, num_hands=1))
    )
    fusion = SafetyFusionEngine(FusionConfig())
    controller = SafetyController(SafetyConfig())
    driver = DryRunMotorDriver()

    stages = build_stage_schedule(duration_s, guided=guided)
    mem_start = _read_process_memory_mb()
    cpu_start = time.process_time()
    rusage_start = resource.getrusage(resource.RUSAGE_SELF)
    wall_start = time.monotonic()

    total_frames_processed = 0
    successful_camera_reads = 0
    failed_camera_reads = 0
    frames_with_detected_hands = 0
    frames_without_detected_hands = 0
    frames_with_21_valid_landmarks = 0
    invalid_landmark_samples = 0
    valid_normalized_feature_vectors = 0
    handedness_distribution = {"Left": 0, "Right": 0, "Unknown": 0}
    tracking_loss_events = 0
    reacquisition_events = 0
    stale_feature_violations = 0

    camera_read_latencies_ms: List[float] = []
    inference_latencies_ms: List[float] = []
    feature_latencies_ms: List[float] = []
    window_fps_samples: List[float] = []
    failure_reasons: List[str] = []

    init_failed = False
    interrupted = False
    only_stop_emitted = True
    cleanup_ok = False

    def record_failure(reason: str) -> None:
        if reason and reason not in failure_reasons and len(failure_reasons) < 25:
            failure_reasons.append(reason)

    def enforce_stop(packet, camera_ok: bool, now_s: float) -> None:
        nonlocal only_stop_emitted
        vetted = controller.evaluate(packet, camera_ok=camera_ok, now_s=now_s)
        if vetted.command != WheelchairCommand.STOP:
            only_stop_emitted = False
            vetted = controller.trigger_emergency_stop("p2_1_benchmark_movement_blocked", now_s=now_s)
        driver.send_command(vetted)
        if driver.current_command != WheelchairCommand.STOP:
            only_stop_emitted = False

    try:
        enforce_stop(controller.last_packet, camera_ok=True, now_s=wall_start)

        if not landmarker.initialize():
            init_failed = True
            record_failure(landmarker.last_error or "landmarker_init_failed")
            enforce_stop(None, camera_ok=False, now_s=time.monotonic())
        elif not camera.open():
            init_failed = True
            record_failure(getattr(camera, "last_error", None) or "camera_open_failed")
            enforce_stop(None, camera_ok=False, now_s=time.monotonic())
        else:
            deadline = wall_start + duration_s
            window_start = time.monotonic()
            window_frames = 0
            last_stage_id = -1
            next_progress_s = wall_start + 5.0
            prev_hand_detected: Optional[bool] = None
            ever_seen_hand = False

            while True:
                now_loop = time.monotonic()
                if now_loop >= deadline:
                    break

                elapsed_s = now_loop - wall_start
                stage = _select_stage(stages, elapsed_s)
                if stage.spec.stage_id != last_stage_id:
                    last_stage_id = stage.spec.stage_id
                    print(
                        f"\n[STAGE {stage.spec.stage_id}/{len(stages)}] "
                        f"{stage.spec.instruction}"
                    )

                t_cam0 = time.perf_counter()
                frame = camera.read()
                t_cam1 = time.perf_counter()
                cam_ms = (t_cam1 - t_cam0) * 1000.0

                now_s = time.monotonic()
                total_frames_processed += 1
                stage.frames_processed += 1
                if stage.first_seen_s is None:
                    stage.first_seen_s = now_s
                stage.last_seen_s = now_s

                if not frame.is_valid:
                    failed_camera_reads += 1
                    stage.failed_camera_reads += 1
                    record_failure(f"camera_read_{frame.status.value}")
                    fused = fusion.fuse(MultimodalInput(frame=frame, timestamp_s=now_s), now_s=now_s)
                    enforce_stop(fused, camera_ok=False, now_s=now_s)
                    continue

                successful_camera_reads += 1
                stage.successful_camera_reads += 1
                window_frames += 1
                camera_read_latencies_ms.append(cam_ms)

                hand_res = landmarker.process_frame(frame)
                # P2.1 safety invariant: no movement commands generated from landmarks.
                fused = fusion.fuse(
                    MultimodalInput(frame=frame, hand=None, eye=None, gaze=None, timestamp_s=now_s),
                    now_s=now_s,
                )
                enforce_stop(fused, camera_ok=frame.is_valid, now_s=now_s)

                if not hand_res.valid:
                    invalid_landmark_samples += 1
                    stage.invalid_landmark_samples += 1
                    frames_without_detected_hands += 1
                    stage.frames_without_detected_hands += 1
                    record_failure(hand_res.error or "invalid_landmark_sample")
                    if hand_res.landmarks is not None or hand_res.normalized_features is not None:
                        stale_feature_violations += 1
                    continue

                inference_latencies_ms.append(hand_res.inference_latency_ms)
                stage.inference_latencies_ms.append(hand_res.inference_latency_ms)

                if hand_res.hand_detected:
                    frames_with_detected_hands += 1
                    stage.frames_with_detected_hands += 1

                    has_21 = (
                        hand_res.landmarks is not None
                        and hand_res.landmarks.shape == (NUM_HAND_LANDMARKS, 3)
                    )
                    if has_21:
                        frames_with_21_valid_landmarks += 1
                        stage.frames_with_21_valid_landmarks += 1

                    if is_valid_normalized_feature(hand_res.normalized_features):
                        valid_normalized_feature_vectors += 1
                        stage.valid_normalized_feature_vectors += 1
                    else:
                        invalid_landmark_samples += 1
                        stage.invalid_landmark_samples += 1

                    feature_latencies_ms.append(hand_res.feature_latency_ms)

                    hand_label = hand_res.handedness if hand_res.handedness in ("Left", "Right") else "Unknown"
                    handedness_distribution[hand_label] += 1
                    stage.handedness_distribution[hand_label] += 1

                    if prev_hand_detected is False and ever_seen_hand:
                        reacquisition_events += 1
                        stage.reacquisition_events += 1
                    ever_seen_hand = True
                    prev_hand_detected = True
                else:
                    frames_without_detected_hands += 1
                    stage.frames_without_detected_hands += 1
                    if hand_res.landmarks is not None or hand_res.normalized_features is not None:
                        stale_feature_violations += 1
                    if prev_hand_detected is True:
                        tracking_loss_events += 1
                        stage.tracking_loss_events += 1
                    prev_hand_detected = False

                win_elapsed = now_s - window_start
                if win_elapsed >= window_s:
                    window_fps_samples.append(window_frames / win_elapsed)
                    window_start = now_s
                    window_frames = 0

                if now_s >= next_progress_s:
                    avg_so_far = successful_camera_reads / max(now_s - wall_start, 1e-9)
                    print(
                        f"  [t={now_s - wall_start:5.1f}s] stage={stage.spec.stage_id} | "
                        f"frames={successful_camera_reads} | detected={frames_with_detected_hands} | "
                        f"fps={avg_so_far:.1f} | cmd={controller.current_command.value}"
                    )
                    next_progress_s = now_s + 5.0

            trailing_elapsed = time.monotonic() - window_start
            if trailing_elapsed >= 1.0 and window_frames > 0:
                window_fps_samples.append(window_frames / trailing_elapsed)

    except KeyboardInterrupt:
        interrupted = True
        record_failure("keyboard_interrupt")
    except Exception as exc:
        record_failure(f"unexpected_exception: {exc}")
        controller.trigger_emergency_stop("hand_benchmark_unexpected_exception")
        driver.send_command(controller.last_packet)
    finally:
        try:
            driver.close()
            landmarker.close()
            camera.release()
            camera_released = not camera.is_opened()
            landmarker_closed = not landmarker.is_initialized
            driver_closed = driver.closed and driver.current_command == WheelchairCommand.STOP
            cleanup_ok = camera_released and landmarker_closed and driver_closed
        except Exception as cleanup_exc:
            camera_released = False
            landmarker_closed = False
            driver_closed = False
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
    overall_fps = successful_camera_reads / total_runtime_s

    report: Dict[str, Any] = {
        "project": "NRL_ARGUS",
        "phase": "P2_1_HAND_LANDMARK_BENCHMARK",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ground_truth_disclaimer": (
            "Guided stage labels represent expected user actions, NOT independently "
            "verified ground truth. Hand detection counts/rates are not accuracy."
        ),
        "configuration": {
            "camera_index": camera_index,
            "requested_width": width,
            "requested_height": height,
            "requested_fps": target_fps,
            "requested_duration_s": duration_s,
            "sampling_window_s": window_s,
            "guided_mode": guided,
            "model_path": str(model_path),
            "expected_feature_dim": HAND_FEATURE_DIM,
        },
        "frame_and_landmark_metrics": {
            "total_frames_processed": total_frames_processed,
            "successful_camera_reads": successful_camera_reads,
            "failed_camera_reads": failed_camera_reads,
            "frames_with_detected_hands": frames_with_detected_hands,
            "frames_without_detected_hands": frames_without_detected_hands,
            "frames_with_21_valid_landmarks": frames_with_21_valid_landmarks,
            "invalid_landmark_samples": invalid_landmark_samples,
            "valid_normalized_feature_vectors": valid_normalized_feature_vectors,
            "handedness_distribution": handedness_distribution,
            "hand_tracking_loss_events": tracking_loss_events,
            "hand_reacquisition_events": reacquisition_events,
            "overall_processing_fps": round(overall_fps, 3),
            "window_count": len(window_fps_samples),
            "min_window_fps": round(min(window_fps_samples), 3) if window_fps_samples else 0.0,
            "max_window_fps": round(max(window_fps_samples), 3) if window_fps_samples else 0.0,
        },
        "latency_metrics": {
            "latency_scope": (
                "software_processing_only: covers camera read, MediaPipe HandLandmarker "
                "inference, and 63D feature normalization; excludes physical end-to-end "
                "fusion dwell filtering, serial transport, and motor controller actuation."
            ),
            "camera_read_latency_ms": _latency_summary(camera_read_latencies_ms),
            "mediapipe_inference_latency_ms": _latency_summary(inference_latencies_ms),
            "feature_extraction_latency_ms": _latency_summary(feature_latencies_ms),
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
        "guided_stages": [s.to_dict() for s in stages],
        "safety_and_cleanup": {
            "init_failed": init_failed,
            "interrupted": interrupted,
            "failure_reasons": failure_reasons,
            "dry_run_mode": True,
            "only_stop_emitted": only_stop_emitted,
            "final_command": driver.current_command.value,
            "stale_feature_violations": stale_feature_violations,
            "images_saved": 0,
            "videos_saved": 0,
            "resource_cleanup_status": {
                "cleanup_ok": cleanup_ok,
                "camera_released": camera_released,
                "landmarker_closed": landmarker_closed,
                "driver_closed": driver_closed,
            },
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS P2.1 guided hand landmark benchmark")
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_S,
        help="Benchmark duration in seconds (default: 120)",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Video device index")
    parser.add_argument("--width", type=int, default=640, help="Requested frame width")
    parser.add_argument("--height", type=int, default=480, help="Requested frame height")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested target FPS")
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=DEFAULT_WINDOW_S,
        help="Sampling window seconds for min/max FPS (default: 5)",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_HAND_MODEL_PATH,
        help="Path to MediaPipe hand_landmarker.task",
    )
    parser.add_argument(
        "--no-guided",
        action="store_true",
        help="Disable 6-stage guided instructions and run unguided",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="JSON output path (default: reports/hand_landmark_benchmark.json)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_hand_benchmark(
        duration_s=args.duration,
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        window_s=args.window_seconds,
        model_path=args.model_path,
        guided=not args.no_guided,
        output_path=args.output,
    )
    fm = report["frame_and_landmark_metrics"]
    inf = report["latency_metrics"]["mediapipe_inference_latency_ms"]
    res = report["resource_metrics"]
    safe = report["safety_and_cleanup"]
    print("\n=== NRL_ARGUS P2.1 HAND LANDMARK BENCHMARK SUMMARY ===")
    print(f"Report saved to   : {args.output}")
    print(f"Runtime           : {res['total_runtime_s']} s | Overall FPS: {fm['overall_processing_fps']}")
    print(
        f"Reads (ok/fail)   : {fm['successful_camera_reads']} / {fm['failed_camera_reads']} | "
        f"Hand frames (yes/no): {fm['frames_with_detected_hands']} / {fm['frames_without_detected_hands']}"
    )
    print(
        f"Valid 21-LM/63D   : {fm['frames_with_21_valid_landmarks']} / {fm['valid_normalized_feature_vectors']} | "
        f"Invalid LM: {fm['invalid_landmark_samples']}"
    )
    print(f"Handedness        : {fm['handedness_distribution']}")
    print(f"Loss/Reacquire    : {fm['hand_tracking_loss_events']} / {fm['hand_reacquisition_events']}")
    print(
        f"Infer Latency ms  : avg={inf['avg_ms']} | median={inf['median_ms']} | "
        f"p95={inf['p95_ms']} | max={inf['max_ms']}"
    )
    print(f"Process CPU / RAM : {res['process_cpu_percent']}% CPU | peak_rss={res['ram_peak_rss_mb']} MiB")
    print(
        f"Safety / Cleanup  : cleanup_ok={safe['resource_cleanup_status']['cleanup_ok']} | "
        f"only_stop={safe['only_stop_emitted']} | final_cmd={safe['final_command']}"
    )
    return 1 if safe["init_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
