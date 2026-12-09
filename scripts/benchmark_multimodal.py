"""Guided P4 multimodal validation & benchmark runner (deterministic scenarios + live mode)."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from scripts.benchmark_camera import _latency_summary, _read_process_memory_mb
from scripts.run_multimodal import resolve_dry_run_motor_packet
from src.camera import CameraFrame, CameraStatus, OpenCVCamera
from src.control import WheelchairCommand
from src.eye import (
    DEFAULT_FACE_MODEL_PATH,
    BlinkEvent,
    EyeMetrics,
    EyeState,
    FaceLandmarkerConfig,
    MediaPipeFaceLandmarker,
    TimestampBlinkDetector,
)
from src.fusion import (
    MultimodalInput,
    MultimodalSafetyStateMachine,
    StateMachineConfig,
    SystemState,
)
from src.gaze import (
    DEFAULT_GAZE_CALIBRATION_PATH,
    GazeCalibrationProfile,
    GazeDirection,
    GazeEstimate,
    GeometricGazeEstimator,
    is_fresh_head_compensated_calibration,
)
from src.hand import (
    DEFAULT_HAND_MODEL_PATH,
    HandGestureLabel,
    HandLandmarkerConfig,
    HandPrediction,
    MediaPipeHandLandmarker,
)
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.model import DEFAULT_SELECTED_CHECKPOINT_PATH, DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.hardware import DryRunMotorDriver

DEFAULT_MULTIMODAL_BENCHMARK_PATH = Path("reports/multimodal_benchmark.json")
DEFAULT_MULTIMODAL_DETERMINISTIC_PATH = Path("reports/multimodal_deterministic_check.json")


@dataclass(frozen=True)
class MultimodalStageSpec:
    stage_id: int
    start_s: float
    end_s: float
    name: str
    instruction: str


MULTIMODAL_STAGE_SPECS = (
    MultimodalStageSpec(1, 0.0, 10.0, "disarmed_baseline", "0-10s: System DISARMED; test gestures (must stay STOP)."),
    MultimodalStageSpec(2, 10.0, 25.0, "armed_hand_navigation", "10-25s: Simulated ARMED; test POINT_UP/LEFT/RIGHT/OPEN_PALM."),
    MultimodalStageSpec(3, 25.0, 35.0, "gaze_and_conflicts", "25-35s: Test gaze LEFT/RIGHT & conflict with pointing."),
    MultimodalStageSpec(4, 35.0, 45.0, "blinks_and_estop", "35-45s: Natural blink (ignored) then CLOSED_FIST / LONG_BLINK E-STOP."),
    MultimodalStageSpec(5, 45.0, 55.0, "reset_and_rearm", "45-55s: Explicit reset to DISARMED -> simulated re-arm."),
    MultimodalStageSpec(6, 55.0, 65.0, "hand_and_face_loss", "55-65s: Hide hand & face to verify instant STOP / availability drop."),
)


def _blank_frame(ts: float) -> CameraFrame:
    return CameraFrame(
        data=np.zeros((480, 640, 3), dtype=np.uint8),
        width=640,
        height=480,
        timestamp_s=ts,
        frame_id=1,
        status=CameraStatus.OK,
    )


def run_deterministic_multimodal_suite() -> Dict[str, Any]:
    """Run deterministic software verification across all required safety & fusion scenarios."""
    mem_start = _read_process_memory_mb()
    cpu_start = time.process_time()
    wall_start = time.monotonic()

    sm = MultimodalSafetyStateMachine(StateMachineConfig(temporal_confirmation_s=0.25, stale_input_timeout_s=0.50))
    driver = DryRunMotorDriver()
    step_latencies_ms: List[float] = []
    scenarios: Dict[str, Dict[str, Any]] = {}
    only_stop_physical = True

    def exec_step(
        inp: MultimodalInput,
        now_s: float,
        *,
        hand_ok: bool = True,
        eye_ok: bool = True,
        gaze_cal: bool = True,
    ):
        nonlocal only_stop_physical
        t0 = time.perf_counter()
        dec = sm.step(
            inp,
            hand_model_available=hand_ok,
            eye_available=eye_ok,
            gaze_calibrated=gaze_cal,
            now_s=now_s,
        )
        step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        motor_pkt = resolve_dry_run_motor_packet(dec.enforced_packet, now_s)
        driver.send_command(motor_pkt)
        if driver.current_command != WheelchairCommand.STOP:
            only_stop_physical = False
        return {
            "state": dec.state.value,
            "proposed_intent": dec.proposed_intent.value,
            "simulated_command": dec.enforced_packet.command.value,
            "physical_motor_command": driver.current_command.value,
            "reason": dec.reason,
            "hand_available": dec.availability.hand_available,
            "eye_available": dec.availability.eye_available,
            "gaze_available": dec.availability.gaze_available,
        }

    # 1. Disarmed baseline blocks movement
    ts = 10.0
    s1 = exec_step(
        MultimodalInput(frame=_blank_frame(ts), hand=HandPrediction(HandGestureLabel.POINT_UP, 0.95, ts), timestamp_s=ts),
        ts,
    )
    scenarios["disarmed_blocks_movement"] = {
        "passed": s1["state"] == "DISARMED" and s1["proposed_intent"] == "FORWARD" and s1["simulated_command"] == "STOP" and s1["physical_motor_command"] == "STOP",
        **s1,
    }

    # 2. Simulated arming + dwell confirmation + gaze alone blocked
    sm.arm()
    s_gaze = exec_step(
        MultimodalInput(
            frame=_blank_frame(11.0),
            eye=EyeMetrics(EyeState.OPEN, BlinkEvent.SINGLE_BLINK, 0.30, 0.95, 11.0),
            gaze=GazeEstimate(GazeDirection.LEFT, 0.95, 11.0),
            timestamp_s=11.0,
        ),
        11.0,
    )
    scenarios["gaze_alone_and_natural_blink_blocked"] = {
        "passed": s_gaze["simulated_command"] == "STOP" and s_gaze["reason"] == "gaze_alone_not_authorized",
        **s_gaze,
    }

    exec_step(
        MultimodalInput(frame=_blank_frame(12.0), hand=HandPrediction(HandGestureLabel.POINT_UP, 0.95, 12.0), timestamp_s=12.0),
        12.0,
    )
    s_arm = exec_step(
        MultimodalInput(frame=_blank_frame(12.30), hand=HandPrediction(HandGestureLabel.POINT_UP, 0.95, 12.30), timestamp_s=12.30),
        12.30,
    )
    scenarios["simulated_arming_temporal_confirmation"] = {
        "passed": s_arm["state"] == "ARMED" and s_arm["simulated_command"] == "FORWARD" and s_arm["physical_motor_command"] == "STOP",
        **s_arm,
    }

    # 3. Hand loss immediately cancels simulated motion
    s_hloss = exec_step(
        MultimodalInput(frame=_blank_frame(12.35), hand=HandPrediction(HandGestureLabel.NO_HAND, 0.0, 12.35, hand_detected=False), timestamp_s=12.35),
        12.35,
    )
    scenarios["hand_loss_cancels_motion"] = {
        "passed": s_hloss["simulated_command"] == "STOP" and not s_hloss["hand_available"],
        **s_hloss,
    }

    # 4. Conflicting inputs -> STOP
    s_conf = exec_step(
        MultimodalInput(
            frame=_blank_frame(13.0),
            hand=HandPrediction(HandGestureLabel.POINT_LEFT, 0.95, 13.0),
            eye=EyeMetrics(EyeState.OPEN, BlinkEvent.NONE, 0.30, 0.95, 13.0),
            gaze=GazeEstimate(GazeDirection.RIGHT, 0.95, 13.0),
            timestamp_s=13.0,
        ),
        13.0,
    )
    scenarios["conflicting_inputs_stop"] = {
        "passed": s_conf["simulated_command"] == "STOP" and s_conf["reason"] == "conflicting_inputs",
        **s_conf,
    }

    # 5. Face loss -> eye/gaze unavailable while safe
    s_floss = exec_step(
        MultimodalInput(
            frame=_blank_frame(14.0),
            eye=EyeMetrics(EyeState.UNKNOWN, BlinkEvent.NONE, None, 0.0, 14.0, face_detected=False, valid=False),
            gaze=GazeEstimate(GazeDirection.UNKNOWN, 0.0, 14.0, valid=False),
            timestamp_s=14.0,
        ),
        14.0,
    )
    scenarios["face_loss_safe"] = {
        "passed": not s_floss["eye_available"] and not s_floss["gaze_available"] and s_floss["simulated_command"] == "STOP",
        **s_floss,
    }

    # 6. Intentional long blink -> E-STOP & explicit reset -> DISARMED
    s_lblink = exec_step(
        MultimodalInput(
            frame=_blank_frame(15.0),
            eye=EyeMetrics(EyeState.CLOSED, BlinkEvent.LONG_BLINK, 0.14, 0.95, 15.0),
            timestamp_s=15.0,
        ),
        15.0,
    )
    reset_pkt = sm.reset_emergency_stop(now_s=15.1)
    scenarios["long_blink_estop_and_reset"] = {
        "passed": s_lblink["state"] == "EMERGENCY_STOP" and s_lblink["simulated_command"] == "STOP" and sm.state == SystemState.DISARMED and reset_pkt.command == WheelchairCommand.STOP,
        **s_lblink,
        "post_reset_state": sm.state.value,
    }

    # 7. Stale input -> FAULT & explicit clear_fault -> DISARMED
    s_stale = exec_step(
        MultimodalInput(frame=_blank_frame(15.0), timestamp_s=15.0),
        16.0,
    )
    cleared = sm.clear_fault(now_s=16.1)
    scenarios["stale_input_fault_and_clear"] = {
        "passed": s_stale["state"] == "FAULT" and s_stale["simulated_command"] == "STOP" and cleared and sm.state == SystemState.DISARMED,
        **s_stale,
        "post_clear_state": sm.state.value,
    }

    driver.close()
    total_s = max(time.monotonic() - wall_start, 1e-9)
    cpu_s = max(time.process_time() - cpu_start, 0.0)
    mem_end = _read_process_memory_mb()
    all_passed = all(v["passed"] for v in scenarios.values()) and only_stop_physical

    return {
        "project": "NRL_ARGUS",
        "phase": "P4_MULTIMODAL_VALIDATION",
        "evaluation_scope": "software_scenario_verification_only (no_live_human_camera)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "all_scenarios_passed": all_passed,
        "scenarios": scenarios,
        "latency_metrics": {"fusion_step_latency_ms": _latency_summary(step_latencies_ms)},
        "resource_metrics": {
            "total_runtime_s": round(total_s, 4),
            "process_cpu_percent": round((cpu_s / total_s) * 100.0, 2),
            "ram_rss_start_mb": mem_start["rss_mb"],
            "ram_rss_end_mb": mem_end["rss_mb"],
            "ram_peak_rss_mb": mem_end["peak_rss_mb"],
        },
        "safety_outcomes": {
            "dry_run_mode": True,
            "physical_motors_disabled": True,
            "only_stop_physical_emitted": only_stop_physical,
            "final_physical_command": driver.current_command.value,
        },
    }


def run_live_multimodal_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    """Run guided live single-camera multimodal benchmark (dry-run STOP physical lock)."""
    if not args.gaze_calibration.is_file():
        raise FileNotFoundError(
            f"Gaze calibration missing at {args.gaze_calibration}; calibrate first with scripts/test_eye_tracking.py"
        )
    profile = GazeCalibrationProfile.from_json(args.gaze_calibration)
    fresh_cal = is_fresh_head_compensated_calibration(profile)
    if not fresh_cal and not args.allow_legacy_calibration:
        raise ValueError(
            f"Calibration {args.gaze_calibration} uses schema {profile.calibration_schema_version!r}; "
            "fresh 'v2_head_compensated' calibration required (`python scripts/test_eye_tracking.py` -> [C])."
        )

    camera = OpenCVCamera(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        fourcc=args.fourcc,
        buffer_size=args.buffer_size,
    )
    hand_lm = MediaPipeHandLandmarker(HandLandmarkerConfig(model_path=args.hand_model, num_hands=1))
    face_lm = MediaPipeFaceLandmarker(FaceLandmarkerConfig(model_path=args.face_model, num_faces=1))
    classifier = HandGestureClassifier(HandClassifierConfig(checkpoint_path=args.checkpoint))
    blink = TimestampBlinkDetector()
    blink.close_threshold = profile.calibrated_ear_threshold
    blink.open_threshold = profile.calibrated_ear_threshold + blink.config.hysteresis_margin
    gaze = GeometricGazeEstimator(profile)
    sm = MultimodalSafetyStateMachine(StateMachineConfig())
    driver = DryRunMotorDriver()

    mem_start = _read_process_memory_mb()
    cpu_start = time.process_time()
    wall_start = time.monotonic()

    read_lat: List[float] = []
    hand_lat: List[float] = []
    face_lat: List[float] = []
    cls_lat: List[float] = []
    frames_ok = 0
    frames_fail = 0
    only_stop_physical = True
    sim_cmd_counts: Dict[str, int] = {c.value: 0 for c in WheelchairCommand}
    state_counts: Dict[str, int] = {s.value: 0 for s in SystemState}
    scale = args.duration / 65.0
    stages = [
        MultimodalStageSpec(s.stage_id, s.start_s * scale, s.end_s * scale, s.name, s.instruction)
        for s in MULTIMODAL_STAGE_SPECS
    ]

    try:
        driver.send_command(sm.controller.last_packet)
        if not hand_lm.initialize() or not face_lm.initialize() or not classifier.initialize() or not camera.open():
            raise RuntimeError("Failed to initialize camera/models/classifier for live multimodal benchmark")

        deadline = wall_start + args.duration
        last_stage = -1
        while time.monotonic() < deadline:
            now_s = time.monotonic()
            elapsed = now_s - wall_start
            cur_stage = next((s for s in stages if elapsed < s.end_s), stages[-1])
            if cur_stage.stage_id != last_stage:
                last_stage = cur_stage.stage_id
                print(f"[MULTIMODAL STAGE {cur_stage.stage_id}/{len(stages)}] {cur_stage.instruction}")
                if cur_stage.name in ("armed_hand_navigation", "reset_and_rearm"):
                    if sm.state == SystemState.EMERGENCY_STOP:
                        sm.reset_emergency_stop(now_s=now_s)
                    elif sm.state == SystemState.FAULT:
                        sm.clear_fault(now_s=now_s)
                    sm.arm()
                elif cur_stage.name == "disarmed_baseline":
                    sm.disarm()

            t0 = time.perf_counter()
            frame = camera.read()
            read_lat.append((time.perf_counter() - t0) * 1000.0)
            now_s = time.monotonic()

            if not frame.is_valid:
                frames_fail += 1
            else:
                frames_ok += 1

            hand_res = hand_lm.process_frame(frame) if frame.is_valid else None
            if hand_res and hand_res.valid:
                hand_lat.append(hand_res.inference_latency_ms)
            cls_out = classifier.classify(hand_res, image_width=frame.width, image_height=frame.height, now_s=now_s) if hand_res else None
            if cls_out and cls_out.inference_latency_ms > 0:
                cls_lat.append(cls_out.inference_latency_ms)

            face_res = face_lm.process_frame(frame) if frame.is_valid else None
            if face_res and face_res.valid:
                face_lat.append(face_res.inference_latency_ms)
            eye_m = blink.update_from_face_result(face_res, now_s) if face_res else None
            gaze_est = gaze.estimate_from_face_result(face_res, eye_state=eye_m.state, timestamp_s=now_s) if eye_m else None

            dec = sm.step(
                MultimodalInput(
                    frame=frame,
                    hand=cls_out.prediction if cls_out else None,
                    eye=eye_m,
                    gaze=gaze_est,
                    timestamp_s=now_s,
                ),
                hand_model_available=classifier.is_ready,
                eye_available=True,
                gaze_calibrated=profile.is_calibrated,
                now_s=now_s,
            )
            motor_pkt = resolve_dry_run_motor_packet(dec.enforced_packet, now_s)
            driver.send_command(motor_pkt)
            if driver.current_command != WheelchairCommand.STOP:
                only_stop_physical = False
            sim_cmd_counts[dec.enforced_packet.command.value] += 1
            state_counts[dec.state.value] += 1
    finally:
        driver.close()
        hand_lm.close()
        face_lm.close()
        camera.release()

    total_s = max(time.monotonic() - wall_start, 1e-9)
    cpu_s = max(time.process_time() - cpu_start, 0.0)
    mem_end = _read_process_memory_mb()
    return {
        "project": "NRL_ARGUS",
        "phase": "P4_MULTIMODAL_BENCHMARK",
        "evaluation_scope": "live_single_camera_multimodal",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": str(args.checkpoint),
        "calibration": {
            "path": str(args.gaze_calibration),
            "schema_version": profile.calibration_schema_version,
            "fresh_head_compensated": fresh_cal,
        },
        "frame_metrics": {
            "successful_reads": frames_ok,
            "failed_reads": frames_fail,
            "overall_fps": round(frames_ok / total_s, 3),
            "simulated_command_counts": sim_cmd_counts,
            "state_counts": state_counts,
        },
        "latency_metrics": {
            "camera_read_latency_ms": _latency_summary(read_lat),
            "hand_landmarker_ms": _latency_summary(hand_lat),
            "hand_classifier_ms": _latency_summary(cls_lat),
            "face_landmarker_ms": _latency_summary(face_lat),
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
            "physical_motors_disabled": True,
            "only_stop_physical_emitted": only_stop_physical,
            "final_physical_command": driver.current_command.value,
        },
    }


def parse_args() -> argparse.Namespace:
    default_ckpt = (
        DEFAULT_V2_SELECTED_CHECKPOINT_PATH
        if DEFAULT_V2_SELECTED_CHECKPOINT_PATH.is_file()
        else DEFAULT_SELECTED_CHECKPOINT_PATH
    )
    parser = argparse.ArgumentParser(description="NRL_ARGUS P4 multimodal benchmark")
    parser.add_argument("--mode", choices=("live", "deterministic"), default="live")
    parser.add_argument("--duration", type=float, default=65.0)
    parser.add_argument("--checkpoint", type=Path, default=default_ckpt)
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL_PATH)
    parser.add_argument("--face-model", type=Path, default=DEFAULT_FACE_MODEL_PATH)
    parser.add_argument("--gaze-calibration", type=Path, default=DEFAULT_GAZE_CALIBRATION_PATH)
    parser.add_argument("--allow-legacy-calibration", action="store_true")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fourcc", type=str, default=None)
    parser.add_argument("--buffer-size", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_path = args.output or (
        DEFAULT_MULTIMODAL_DETERMINISTIC_PATH
        if args.mode == "deterministic"
        else DEFAULT_MULTIMODAL_BENCHMARK_PATH
    )
    try:
        report = (
            run_deterministic_multimodal_suite()
            if args.mode == "deterministic"
            else run_live_multimodal_benchmark(args)
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] Multimodal benchmark aborted: {exc}", file=sys.stderr)
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
