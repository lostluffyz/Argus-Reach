"""ARGUS Watch experimental replay & safety validation runner (SIMULATED / RECORDED only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.iot.protocol import LocalIoTStateStore
from src.reach.supervisor import SafetyEventSupervisor
from src.reach.watch import (
    ARGUSWatchMonitor,
    CameraHealthMonitor,
    NoResponseMonitor,
    PoseHeuristicFallDetector,
    ReplayWatchBackend,
    RepetitiveMotionAnalyzer,
    WatchCueLabel,
    WatchObservation,
    WatchSourceType,
    evaluate_recorded_video_watch,
    render_watch_diagnostic_frame,
)


def run_watch_replay_suite() -> Dict[str, Any]:
    """Execute deterministic P17 Watch & Supervisor validation scenarios and measure latencies."""
    t_start = time.perf_counter()
    store = LocalIoTStateStore(supervisor=SafetyEventSupervisor(dedup_window_s=8.0, escalation_timeout_s=30.0))

    # 1. Camera health checks (clear, dark/covered, frozen identical frames, offline)
    cam_mon = CameraHealthMonitor(frozen_frame_limit=5, frame_timeout_s=1.0, low_visibility_mean_thresh=18.0)
    rng = np.random.default_rng(1701)
    bright_frame = rng.integers(80, 180, size=(120, 160, 3), dtype=np.uint8)
    dark_frame = np.full((120, 160, 3), 4, dtype=np.uint8)
    frozen_frame = rng.integers(60, 200, size=(120, 160, 3), dtype=np.uint8)

    h_clear = cam_mon.assess(bright_frame, now_s=1.0)
    h_dark = cam_mon.assess(dark_frame, now_s=1.1)
    h_frozen = ("OK", "")
    for idx in range(6):
        h_frozen = cam_mon.assess(frozen_frame, now_s=2.0 + idx * 0.1)
    h_offline = cam_mon.assess(None, now_s=4.0)

    # 2. Fall detector: wheelchair transfer suppressed vs sustained rapid floor descent
    fall_det = PoseHeuristicFallDetector(confirm_frames=3, descent_vel_thresh=0.25)
    tr_ok, _, tr_msg = fall_det.update_from_pose(
        shoulder_xy=(0.5, 0.72), hip_xy=(0.65, 0.78), bbox_wh=(0.35, 0.22), timestamp_s=1.0, wheelchair_transfer_active=True
    )
    fall_det.reset()
    fall_det.update_from_pose(shoulder_xy=(0.5, 0.30), hip_xy=(0.5, 0.50), bbox_wh=(0.20, 0.45), timestamp_s=1.0)
    fall_confirmed = False
    for step_i in range(1, 5):
        fall_confirmed, fall_conf, fall_detail = fall_det.update_from_pose(
            shoulder_xy=(0.35, 0.75), hip_xy=(0.60, 0.82), bbox_wh=(0.45, 0.18), timestamp_s=1.0 + step_i * 0.2
        )

    # 3. Repetitive motion analyzer (non-diagnostic experimental cue)
    rep_mon = RepetitiveMotionAnalyzer(window_size=12, min_cycles=4, min_amp=0.05)
    osc_detected = False
    osc_score = 0.0
    for i in range(16):
        x_val = 0.5 + (0.09 if i % 2 == 0 else -0.09)
        osc_detected, osc_score, _ = rep_mon.update((x_val, 0.5))

    # 4. No-response monitor (blocked when camera unavailable -> UNKNOWN; triggers NO_RESPONSE when window expires)
    nr_mon = NoResponseMonitor(response_window_s=5.0)
    nr_mon.start_check(now_s=10.0)
    nr_cam_bad = nr_mon.step(now_s=16.0, camera_ok=False, tracking_available=False)
    nr_mon.start_check(now_s=20.0)
    nr_expired = nr_mon.step(now_s=26.0, camera_ok=True, tracking_available=True)

    # 5. Watch Monitor + Safety Supervisor replay & multiple simultaneous alerts
    backend = ReplayWatchBackend(
        observations=[
            WatchObservation(cue=WatchCueLabel.NONE, confidence=0.0, simulated=True, source_type=WatchSourceType.SIMULATED_STREAM.value, detail="Ordinary activity"),
            WatchObservation(cue=WatchCueLabel.POSSIBLE_FALL, confidence=0.88, simulated=True, source_type=WatchSourceType.SIMULATED_STREAM.value, detail="SIMULATED fall cue"),
            WatchObservation(cue=WatchCueLabel.POSSIBLE_SEIZURE, confidence=0.82, simulated=True, source_type=WatchSourceType.SIMULATED_STREAM.value, detail="SIMULATED repetitive motion cue"),
            WatchObservation(cue=WatchCueLabel.CAMERA_BLOCKED, camera_obstructed=True, confidence=1.0, simulated=True, detail="SIMULATED obstructed lens"),
        ],
        simulated=True,
    )
    watch = ARGUSWatchMonitor(supervisor=store.supervisor, health_registry=store.health_registry, backend=backend)

    t_obs0 = time.perf_counter()
    for i in range(4):
        obs = watch.step(bright_frame, timestamp_s=float(i), now_monotonic_s=100.0 + i)
        store.update_watch_status(obs.to_dict())
    # Inactivity alone must NEVER trigger unconsciousness alert
    obs_still = watch.step(bright_frame, timestamp_s=5.0, now_monotonic_s=105.0, patient_inactivity_only=True)
    alert_latency_ms = (time.perf_counter() - t_obs0) * 1000.0

    # Render diagnostic canvas check
    diag_canvas = render_watch_diagnostic_frame(bright_frame, watch.last_observation, store.supervisor.snapshot())
    sup_snap = store.supervisor.snapshot(now_monotonic_s=135.0)

    return {
        "scope": "SIMULATED_WATCH_REPLAY_ONLY (NOT_CLINICAL_DIAGNOSIS)",
        "camera_health_checks": {
            "clear": h_clear[0],
            "dark_covered": h_dark[0],
            "frozen_frames": h_frozen[0],
            "offline": h_offline[0],
        },
        "fall_heuristic": {
            "transfer_suppressed": (not tr_ok and tr_msg == "suppressed_wheelchair_transfer"),
            "rapid_descent_confirmed": fall_confirmed,
            "confidence": fall_conf,
        },
        "repetitive_motion_experimental": {
            "oscillation_detected": osc_detected,
            "score": osc_score,
        },
        "no_response_workflow": {
            "camera_unavailable_stays_unknown": nr_cam_bad[0].value == "NONE",
            "expired_checkin_cue": nr_expired[0].value,
        },
        "stillness_suppressed": obs_still.cue == WatchCueLabel.NONE,
        "supervisor_state": sup_snap["state"],
        "mobility_locked": sup_snap["mobility_locked"],
        "active_urgent_count": sup_snap["active_urgent_count"],
        "escalations_triggered": len(sup_snap["escalations"]),
        "diagnostic_frame_shape": list(diag_canvas.shape),
        "replay_alert_latency_ms": round(alert_latency_ms, 3),
        "total_runtime_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=None, help="Optional recorded video clip (.mp4/.avi) to evaluate with Watch")
    parser.add_argument("--annotations", type=Path, default=None, help="Optional JSON ground-truth annotations for precision/recall evaluation")
    parser.add_argument("--dashboard-url", default=None, help="Optional ARGUS Care URL to post Watch alerts (POST /api/watch)")
    parser.add_argument("--auth-token", default=None, help="Optional LAN bearer token for ARGUS Care")
    parser.add_argument("--min-confidence", type=float, default=0.65, help="Minimum cue confidence for safety alert escalation")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.video is not None:
        res = evaluate_recorded_video_watch(
            args.video,
            annotations_path=args.annotations,
            min_cue_confidence=args.min_confidence,
            dashboard_url=args.dashboard_url,
            auth_token=args.auth_token,
        )
    else:
        res = run_watch_replay_suite()
    text = json.dumps(res, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
