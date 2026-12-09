"""Guided P3 eye tracking & gaze validation benchmark (requires fresh head-compensated calibration)."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from scripts.benchmark_camera import _latency_summary, _read_process_memory_mb
from src.camera import OpenCVCamera
from src.control import CommandPacket, SafetyConfig, SafetyController, WheelchairCommand
from src.eye import (
    DEFAULT_FACE_MODEL_PATH,
    BlinkEvent,
    EyeState,
    FaceLandmarkerConfig,
    MediaPipeFaceLandmarker,
    TimestampBlinkDetector,
    extract_eye_geometry,
)
from src.fusion import FusionConfig, MultimodalInput, SafetyFusionEngine
from src.gaze import (
    DEFAULT_GAZE_CALIBRATION_PATH,
    FIVE_POINT_TARGETS,
    GazeCalibrationProfile,
    GazeCalibrator,
    GazeDirection,
    GeometricGazeEstimator,
    is_fresh_head_compensated_calibration,
)
from src.hardware import DryRunMotorDriver

DEFAULT_EYE_BENCHMARK_PATH = Path("reports/eye_gaze_benchmark.json")


@dataclass(frozen=True)
class EyeStageSpec:
    stage_id: int
    start_s: float
    end_s: float
    name: str
    instruction: str


EYE_STAGE_SPECS = (
    EyeStageSpec(1, 0.0, 10.0, "center_gaze", "0-10s: Look straight at CENTER; blink naturally."),
    EyeStageSpec(2, 10.0, 20.0, "user_left_gaze", "10-20s: Look toward YOUR physical LEFT."),
    EyeStageSpec(3, 20.0, 30.0, "user_right_gaze", "20-30s: Look toward YOUR physical RIGHT."),
    EyeStageSpec(4, 30.0, 40.0, "natural_blinks", "30-40s: Perform normal single & double blinks."),
    EyeStageSpec(5, 40.0, 50.0, "long_blink_estop", "40-50s: Hold eyes closed >=0.8s (LONG BLINK E-STOP)."),
    EyeStageSpec(6, 50.0, 60.0, "face_loss_recovery", "50-60s: Cover/turn away briefly (face loss), then return."),
)


def run_deterministic_eye_scenarios() -> Dict[str, Any]:
    """Run software-only deterministic checks of head-compensated gaze & blink logic."""
    from types import SimpleNamespace
    from src.eye import LEFT_EYE_EAR_INDICES, LEFT_IRIS_INDICES, RIGHT_EYE_EAR_INDICES, RIGHT_IRIS_INDICES

    def make_lms(ear_h: float = 0.020, ix: float = 0.0, iy: float = 0.0):
        lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
        for indices, cx, cy in ((LEFT_EYE_EAR_INDICES, 0.65, 0.40), (RIGHT_EYE_EAR_INDICES, 0.35, 0.40)):
            hw = 0.04
            coords = [
                (cx - hw, cy), (cx - hw * 0.4, cy - ear_h), (cx + hw * 0.4, cy - ear_h),
                (cx + hw, cy), (cx + hw * 0.4, cy + ear_h), (cx - hw * 0.4, cy + ear_h),
            ]
            for idx, (x, y) in zip(indices, coords):
                lms[idx] = SimpleNamespace(x=x, y=y, z=0.0)
        for indices, cx, cy in ((LEFT_IRIS_INDICES, 0.65 + ix, 0.40 + iy), (RIGHT_IRIS_INDICES, 0.35 + ix, 0.40 + iy)):
            for dx, dy, idx in zip((-0.004, 0.0, 0.004, 0.0), (0.0, -0.004, 0.0, 0.004), indices):
                lms[idx] = SimpleNamespace(x=cx + dx, y=cy + dy, z=0.0)
        return lms

    cal = GazeCalibrator(mode="5_point")
    for _ in range(5):
        cal.add_sample("CENTER", iris_rel_x=0.50, iris_rel_y=0.50, ear=0.31)
        cal.add_sample("USER_LEFT", iris_rel_x=0.72, iris_rel_y=0.50, ear=0.31)
        cal.add_sample("USER_RIGHT", iris_rel_x=0.28, iris_rel_y=0.50, ear=0.31)
        cal.add_sample("UP", iris_rel_x=0.50, iris_rel_y=0.25, ear=0.31)
        cal.add_sample("DOWN", iris_rel_x=0.50, iris_rel_y=0.75, ear=0.31)
    for _ in FIVE_POINT_TARGETS:
        cal.advance_target()
    profile = cal.finalize()
    est = GeometricGazeEstimator(profile)
    blink = TimestampBlinkDetector()

    checks = {
        "fresh_calibration_v2": is_fresh_head_compensated_calibration(profile),
        "gaze_center": est.estimate_from_geometry(extract_eye_geometry(make_lms(ix=0.0))).direction == GazeDirection.CENTER,
        "gaze_left": est.estimate_from_geometry(extract_eye_geometry(make_lms(ix=0.025))).direction == GazeDirection.LEFT,
        "gaze_right": est.estimate_from_geometry(extract_eye_geometry(make_lms(ix=-0.025))).direction == GazeDirection.RIGHT,
        "gaze_up": est.estimate_from_geometry(extract_eye_geometry(make_lms(iy=-0.015))).direction == GazeDirection.UP,
        "gaze_down": est.estimate_from_geometry(extract_eye_geometry(make_lms(iy=0.015))).direction == GazeDirection.DOWN,
        "face_loss_unknown": est.estimate_from_geometry(None).direction == GazeDirection.UNKNOWN,
    }
    blink.update_from_ear(0.30, 1.0)
    blink.update_from_ear(0.14, 1.05)
    m_single = blink.update_from_ear(0.30, 1.18)
    blink.update_from_ear(0.14, 1.35)
    m_double = blink.update_from_ear(0.30, 1.48)
    blink.update_from_ear(0.14, 2.0)
    m_long = blink.update_from_ear(0.14, 2.80)
    checks["natural_single_blink"] = m_single.blink_event == BlinkEvent.SINGLE_BLINK
    checks["natural_double_blink"] = m_double.blink_event == BlinkEvent.DOUBLE_BLINK
    checks["intentional_long_blink"] = m_long.blink_event == BlinkEvent.LONG_BLINK

    return {
        "evaluation_scope": "software_scenario_verification_only (no_live_human_camera)",
        "all_passed": all(checks.values()),
        "checks": checks,
        "physical_motor_command": WheelchairCommand.STOP.value,
    }


def run_live_eye_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    """Run guided live webcam eye tracking & gaze validation benchmark."""
    if not args.calibration.is_file():
        raise FileNotFoundError(
            f"Gaze calibration missing at {args.calibration}. "
            "Run `python scripts/test_eye_tracking.py` and press [C] for fresh calibration."
        )
    profile = GazeCalibrationProfile.from_json(args.calibration)
    fresh_ok = is_fresh_head_compensated_calibration(profile)
    if not fresh_ok and not args.allow_legacy_calibration:
        raise ValueError(
            f"Gaze calibration at {args.calibration} uses schema "
            f"{profile.calibration_schema_version!r}; fresh 'v2_head_compensated' calibration "
            "is required (`python scripts/test_eye_tracking.py` -> press [C])."
        )

    camera = OpenCVCamera(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        fourcc=args.fourcc,
        buffer_size=args.buffer_size,
    )
    face_landmarker = MediaPipeFaceLandmarker(
        FaceLandmarkerConfig(model_path=args.face_model, num_faces=1)
    )
    blink_detector = TimestampBlinkDetector()
    blink_detector.close_threshold = profile.calibrated_ear_threshold
    blink_detector.open_threshold = (
        profile.calibrated_ear_threshold + blink_detector.config.hysteresis_margin
    )
    gaze_estimator = GeometricGazeEstimator(profile)
    fusion = SafetyFusionEngine(FusionConfig())
    controller = SafetyController(SafetyConfig())
    driver = DryRunMotorDriver()

    mem_start = _read_process_memory_mb()
    cpu_start = time.process_time()
    wall_start = time.monotonic()

    read_latencies: List[float] = []
    face_latencies: List[float] = []
    direction_counts: Dict[str, int] = {d.value: 0 for d in GazeDirection}
    eye_state_counts: Dict[str, int] = {s.value: 0 for s in EyeState}
    face_loss_events = 0
    prev_face = None
    only_stop = True
    frames_ok = 0
    frames_fail = 0
    scale = args.duration / 60.0
    stages = [
        EyeStageSpec(s.stage_id, s.start_s * scale, s.end_s * scale, s.name, s.instruction)
        for s in EYE_STAGE_SPECS
    ]

    try:
        driver.send_command(controller.last_packet)
        if not face_landmarker.initialize() or not camera.open():
            raise RuntimeError("Failed to initialize camera or FaceLandmarker")

        deadline = wall_start + args.duration
        last_stage = -1
        while time.monotonic() < deadline:
            now_s = time.monotonic()
            elapsed = now_s - wall_start
            cur_stage = next((s for s in stages if elapsed < s.end_s), stages[-1])
            if cur_stage.stage_id != last_stage:
                last_stage = cur_stage.stage_id
                print(f"[EYE BENCH STAGE {cur_stage.stage_id}/{len(stages)}] {cur_stage.instruction}")

            t0 = time.perf_counter()
            frame = camera.read()
            read_latencies.append((time.perf_counter() - t0) * 1000.0)
            now_s = time.monotonic()

            if not frame.is_valid:
                frames_fail += 1
                controller.evaluate(None, camera_ok=False, now_s=now_s)
                driver.send_command(controller.last_packet)
                continue
            frames_ok += 1

            face_res = face_landmarker.process_frame(frame)
            if face_res.valid:
                face_latencies.append(face_res.inference_latency_ms)
            if prev_face is True and not face_res.face_detected:
                face_loss_events += 1
            prev_face = face_res.face_detected

            eye_m = blink_detector.update_from_face_result(face_res, now_s)
            gaze_est = gaze_estimator.estimate_from_face_result(
                face_res, eye_state=eye_m.state, timestamp_s=now_s
            )
            eye_state_counts[eye_m.state.value] += 1
            direction_counts[gaze_est.direction.value] += 1

            fused = fusion.fuse(
                MultimodalInput(frame=frame, eye=eye_m, gaze=gaze_est, timestamp_s=now_s),
                now_s=now_s,
            )
            vetted = controller.evaluate(
                controller.last_packet if fused.emergency_stop else None,
                camera_ok=True,
                now_s=now_s,
            )
            if fused.emergency_stop:
                vetted = controller.trigger_emergency_stop(fused.reason, now_s=now_s)
            if vetted.command != WheelchairCommand.STOP:
                only_stop = False
                vetted = controller.trigger_emergency_stop("eye_bench_stop_guard", now_s=now_s)
            driver.send_command(vetted)
            if driver.current_command != WheelchairCommand.STOP:
                only_stop = False
    finally:
        driver.close()
        face_landmarker.close()
        camera.release()

    total_s = max(time.monotonic() - wall_start, 1e-9)
    cpu_s = max(time.process_time() - cpu_start, 0.0)
    mem_end = _read_process_memory_mb()
    return {
        "project": "NRL_ARGUS",
        "phase": "P3_EYE_GAZE_BENCHMARK",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "calibration": {
            "path": str(args.calibration),
            "schema_version": profile.calibration_schema_version,
            "fresh_head_compensated": fresh_ok,
        },
        "frame_metrics": {
            "successful_reads": frames_ok,
            "failed_reads": frames_fail,
            "overall_fps": round(frames_ok / total_s, 3),
            "face_loss_events": face_loss_events,
            "eye_state_counts": eye_state_counts,
            "gaze_direction_counts": direction_counts,
            "blinks": {
                "single": blink_detector.single_blink_count,
                "double": blink_detector.double_blink_count,
                "long": blink_detector.long_blink_count,
            },
        },
        "latency_metrics": {
            "camera_read_latency_ms": _latency_summary(read_latencies),
            "face_inference_latency_ms": _latency_summary(face_latencies),
        },
        "resource_metrics": {
            "total_runtime_s": round(total_s, 3),
            "process_cpu_percent": round((cpu_s / total_s) * 100.0, 2),
            "ram_rss_start_mb": mem_start["rss_mb"],
            "ram_rss_end_mb": mem_end["rss_mb"],
            "ram_peak_rss_mb": mem_end["peak_rss_mb"],
        },
        "safety_outcomes": {
            "dry_run_mode": True,
            "only_stop_emitted": only_stop,
            "physical_motor_command": driver.current_command.value,
            "emergency_stop_triggered": controller.emergency_stop_active,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS guided eye & gaze benchmark")
    parser.add_argument("--mode", choices=("live", "deterministic"), default="live")
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_GAZE_CALIBRATION_PATH)
    parser.add_argument("--allow-legacy-calibration", action="store_true")
    parser.add_argument("--face-model", type=Path, default=DEFAULT_FACE_MODEL_PATH)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fourcc", type=str, default=None)
    parser.add_argument("--buffer-size", type=int, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_EYE_BENCHMARK_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.mode == "deterministic":
            report = run_deterministic_eye_scenarios()
        else:
            report = run_live_eye_benchmark(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] Eye benchmark aborted: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
