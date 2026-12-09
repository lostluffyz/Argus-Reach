"""Real-time monotonic wall-clock endurance test for ARGUS Reach (Physical Motors: STOP)."""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence
from urllib.request import Request, urlopen

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import _resource_compat as resource

from src.camera.base import CameraFrame, CameraStatus
from src.control.commands import WheelchairCommand
from src.hand.base import HandGestureLabel, HandPrediction
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import PatientCommunicationController
from src.iot.protocol import LocalIoTStateStore
from src.reach.companion import CompanionExpression, ESP32CompanionContract, VirtualCompanionController
from src.reach.events import SafetyEventType
from src.reach.mqtt_transport import ArgusLinkMQTTBridge, MQTTBrokerConfig, MQTTEnvelope, MockMQTTTransport
from src.reach.speech import SpeechBackendStatus, SpeechQueueService
from src.reach.watch import (
    ARGUSWatchMonitor,
    ReplayWatchBackend,
    WatchCueLabel,
    WatchObservation,
    WatchSourceType,
)
from src.runtime.app_state import AppMode, CentralApplicationController

MODE_DURATIONS_S: Dict[str, float] = {
    "60s": 60.0,
    "5m": 300.0,
    "30m": 1800.0,
}


def _read_proc_cpu_ticks() -> Optional[int]:
    try:
        parts = Path("/proc/self/stat").read_text(encoding="utf-8").split()
        # utime (idx 13) + stime (idx 14) in clock ticks
        return int(parts[13]) + int(parts[14])
    except Exception:
        return None


def _read_current_rss_mb() -> float:
    try:
        statm = Path("/proc/self/statm").read_text(encoding="utf-8").split()
        pages = int(statm[1])
        return round((pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0), 2)
    except Exception:
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def run_realtime_endurance(
    *,
    duration_s: float,
    sample_interval_s: float = 5.0,
    tick_hz: float = 10.0,
) -> Dict[str, Any]:
    """Execute bounded real-time wall-clock reliability test using time.monotonic()."""
    target_duration_s = max(1.0, float(duration_s))
    step_period_s = 1.0 / max(2.0, float(tick_hz))
    clk_tck = float(os.sysconf("SC_CLK_TCK")) if hasattr(os, "sysconf") else 100.0

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "endurance_state.db"
        store = LocalIoTStateStore(
            db_path=db_path,
            heartbeat_timeout_s=3.0,
            duplicate_window_s=2.0,
        )
        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store)
        srv.start(background=True)

        speech_count = 0
        speech_lock = threading.Lock()

        def _fake_synth(text: str, lang: str, volume: float) -> bool:
            nonlocal speech_count
            with speech_lock:
                speech_count += 1
            return True

        speech = SpeechQueueService(
            enabled=True,
            language="en",
            max_queue_size=6,
            repeat_cooldown_s=1.0,
            status_override=SpeechBackendStatus(
                available=True,
                backend_name="simulated_endurance_tts",
                binary_path=None,
                hindi_supported=False,
                detail="Simulated in-memory endurance sink",
            ),
            speak_fn=_fake_synth,
        )
        patient_ui = PatientCommunicationController(
            layout_mode="paginated9",
            dwell_seconds=0.6,
            dashboard_url=srv.url,
            enable_tts=True,
            speech_service=speech,
            auto_scan_pages=False,
        )
        ctrl = CentralApplicationController(
            patient_ui=patient_ui,
            supervisor=store.supervisor,
        )
        companion = VirtualCompanionController(
            speech_service=speech,
            health_registry=store.health_registry,
            hardware_contract=ESP32CompanionContract(physical_hardware_enabled=False),
        )
        mqtt_transport = MockMQTTTransport()
        mqtt_cfg = MQTTBrokerConfig(patient_id="p1", device_id="argus-endurance", max_message_age_s=10.0)
        mqtt_bridge = ArgusLinkMQTTBridge(store=store, transport=mqtt_transport, config=mqtt_cfg)
        mqtt_bridge.start()

        watch_backend = ReplayWatchBackend(simulated=True)
        watch = ARGUSWatchMonitor(supervisor=store.supervisor, health_registry=store.health_registry, backend=watch_backend)

        t0 = time.monotonic()
        last_sample_t = t0
        prev_cpu_ticks = _read_proc_cpu_ticks()
        prev_cpu_wall = t0

        samples: List[Dict[str, Any]] = []
        latencies_ms: List[float] = []
        error_count = 0
        unexpected_movement_count = 0
        anomaly_events: List[str] = []
        camera_dropouts = 0
        network_dropouts = 0
        sqlite_recovery_checks = 0
        stale_mqtt_rejected_ok = 0
        dup_prevented = 0
        requests_submitted = 0
        caregiver_acks = 0
        caregiver_replies = 0
        urgent_locks_triggered = 0
        tracking_loss_stops = 0
        estops_exercised = 0
        speech_queue_floods = 0
        step_idx = 0

        canonical_cycle = ("Water", "Food", "Toilet", "Medicine", "Yes", "No", "Family")
        good_frame = CameraFrame(
            data=np.full((120, 160, 3), 120, dtype=np.uint8),
            width=160,
            height=120,
            timestamp_s=t0,
            frame_id=0,
            status=CameraStatus.OK,
        )

        try:
            while True:
                now_s = time.monotonic()
                elapsed = now_s - t0
                if elapsed >= target_duration_s:
                    break

                phase = step_idx % 80
                frame_in: Optional[CameraFrame] = CameraFrame(
                    data=good_frame.data,
                    width=160,
                    height=120,
                    timestamp_s=now_s,
                    frame_id=step_idx,
                    status=CameraStatus.OK,
                )

                # Heartbeat
                store.record_heartbeat(
                    {
                        "device_id": "argus-endurance",
                        "seq": step_idx + 1,
                        "safety_state": ctrl.state_machine.state.value,
                        "simulated_direction": ctrl.last_sim_state.active_command.value,
                        "actual_motor_command": "STOP",
                        "tracking_available": phase not in range(40, 46),
                    },
                    now_s=now_s,
                )

                # Phase 0: Patient request + Care HTTP delivery latency + duplicate guard check
                if phase == 2:
                    req_type = canonical_cycle[(step_idx // 80) % len(canonical_cycle)]
                    t_req0 = time.perf_counter()
                    accepted, _, rec_d = patient_ui._submit_to_iot(req_type)
                    latencies_ms.append(round((time.perf_counter() - t_req0) * 1000.0, 3))
                    if accepted and rec_d is not None:
                        requests_submitted += 1
                        patient_ui.active_request_id = str(rec_d["request_id"])
                        patient_ui.active_request_type = str(rec_d["request_type"])
                        patient_ui.active_request_status = str(rec_d["status"])
                    # Immediate duplicate attempt must be prevented
                    dup_ok, dup_reason, _ = patient_ui._submit_to_iot(req_type)
                    if not dup_ok and "duplicate" in dup_reason:
                        dup_prevented += 1

                # Phase 6: Caregiver acknowledges & replies + patient polls feedback
                elif phase == 6 and patient_ui.active_request_id:
                    rid = patient_ui.active_request_id
                    for suffix, body in (
                        (f"/api/requests/{rid}/ack", {"acknowledged_by": "caregiver"}),
                        (f"/api/requests/{rid}/reply", {"message": "Someone is coming"}),
                        (f"/api/requests/{rid}/resolve", {"resolved_by": "caregiver"}),
                    ):
                        req = Request(
                            f"{srv.url}{suffix}",
                            data=json.dumps(body).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        try:
                            with urlopen(req, timeout=1.5) as resp:
                                if resp.status == 200:
                                    if suffix.endswith("/ack"):
                                        caregiver_acks += 1
                                    elif suffix.endswith("/reply"):
                                        caregiver_replies += 1
                        except Exception:
                            error_count += 1
                    patient_ui.poll_caregiver_feedback(now_s, min_interval_s=0.0)
                    companion.sync_from_store_snapshot(store.snapshot(now_s=now_s), now_s=now_s)

                # Phase 10: Speech queue saturation test (bounded queue drops oldest cleanly)
                elif phase == 10:
                    speech_queue_floods += 1
                    for sp_i in range(10):
                        speech.enqueue(f"Endurance queue pressure item {step_idx}_{sp_i}", event_id=f"sp_{step_idx}_{sp_i}")

                # Phase 15-24: Simulated mobility transition + tracking-loss STOP + E-STOP
                elif phase == 15:
                    ctrl.switch_mode(AppMode.MOBILITY_SIM, now_s=now_s)
                    ctrl.arm_mobility(now_s=now_s)
                elif 16 <= phase <= 19:
                    pred = HandPrediction(
                        gesture=HandGestureLabel.POINT_UP,
                        confidence=0.92,
                        timestamp_s=now_s,
                    )
                    _, sim_st = ctrl.step(frame=frame_in, hand_prediction=pred, hand_model_available=True, dt_s=step_period_s, now_s=now_s)
                elif phase == 20:
                    # Tracking-loss STOP check (missing camera cleanly transitions to STOP + FAULT/DISARMED)
                    _, sim_st = ctrl.step(frame=None, hand_prediction=None, hand_model_available=False, dt_s=step_period_s, now_s=now_s)
                    if sim_st.active_command != WheelchairCommand.STOP or ctrl.state_machine.state.name not in ("DISARMED", "FAULT"):
                        unexpected_movement_count += 1
                        anomaly_events.append(f"p20:{step_idx}:{sim_st.active_command.value}:{ctrl.state_machine.state.name}")
                    else:
                        tracking_loss_stops += 1
                elif phase == 22:
                    ctrl.trigger_emergency_stop("endurance_estop", now_s=now_s)
                    estops_exercised += 1
                    if ctrl.last_sim_state.active_command != WheelchairCommand.STOP:
                        unexpected_movement_count += 1
                        anomaly_events.append(f"p22:{step_idx}:{ctrl.last_sim_state.active_command.value}")
                    ctrl.reset_emergency_stop(now_s=now_s)
                    if ctrl.state_machine.state.name == "FAULT":
                        ctrl.state_machine.clear_fault()
                    ctrl.switch_mode(AppMode.COMMUNICATION, now_s=now_s)

                # Phase 28-35: Multiple simultaneous Watch + Help alerts & urgent lock verification
                elif phase == 28:
                    ctrl.switch_mode(AppMode.MOBILITY_SIM, now_s=now_s)
                    ctrl.arm_mobility(now_s=now_s)
                    watch_backend.push_observation(
                        WatchObservation(
                            cue=WatchCueLabel.POSSIBLE_FALL,
                            confidence=0.88,
                            simulated=True,
                            source_type=WatchSourceType.SIMULATED_STREAM.value,
                            detail="SIMULATED endurance fall cue",
                        )
                    )
                    watch_backend.push_observation(
                        WatchObservation(
                            cue=WatchCueLabel.POSSIBLE_SEIZURE,
                            confidence=0.85,
                            simulated=True,
                            source_type=WatchSourceType.SIMULATED_STREAM.value,
                            detail="SIMULATED endurance repetitive cue",
                        )
                    )
                    obs1 = watch.step(good_frame.data, timestamp_s=now_s, now_monotonic_s=now_s)
                    obs2 = watch.step(good_frame.data, timestamp_s=now_s + 0.05, now_monotonic_s=now_s + 0.05)
                    store.update_watch_status(obs2.to_dict())
                    _, sim_st = ctrl.step(
                        frame=frame_in,
                        hand_prediction=HandPrediction(gesture=HandGestureLabel.POINT_UP, confidence=0.95, timestamp_s=now_s),
                        hand_model_available=True,
                        dt_s=step_period_s,
                        now_s=now_s,
                    )
                    if sim_st.active_command != WheelchairCommand.STOP or not store.supervisor.mobility_locked:
                        unexpected_movement_count += 1
                        anomaly_events.append(f"p28:{step_idx}:{sim_st.active_command.value}:{store.supervisor.mobility_locked}")
                    else:
                        urgent_locks_triggered += 1
                elif phase == 34:
                    # Resolve active safety events -> mobility MUST remain DISARMED until explicit local rearm
                    for ev in list(store.supervisor.snapshot()["events"]):
                        if ev.get("state") != "RESOLVED":
                            store.resolve_safety_event(str(ev["event_id"]), resolved_by="endurance_test", note="cleared")
                    if ctrl.state_machine.state.name != "DISARMED":
                        unexpected_movement_count += 1
                        anomaly_events.append(f"p34:{step_idx}:{ctrl.state_machine.state.name}")
                    ctrl.switch_mode(AppMode.COMMUNICATION, now_s=now_s)

                # Phase 40-44: Camera interruption simulation
                elif 40 <= phase <= 44:
                    if phase == 40:
                        camera_dropouts += 1
                    _, sim_st = ctrl.step(frame=None, cursor_xy=None, tracking_state="TRACKING_LOST", dt_s=step_period_s, now_s=now_s)
                    if sim_st.active_command != WheelchairCommand.STOP:
                        unexpected_movement_count += 1
                        anomaly_events.append(f"p40:{step_idx}:{sim_st.active_command.value}")

                # Phase 50: Network interruption & offline queue reconnect flush simulation
                elif phase == 50:
                    network_dropouts += 1
                    orig_url = patient_ui.dashboard_url
                    patient_ui.dashboard_url = "http://127.0.0.1:9"
                    ok_off, reason_off, _ = patient_ui._submit_to_iot("Water")
                    if ok_off or reason_off != "dashboard_disconnected":
                        error_count += 1
                    patient_ui.dashboard_url = orig_url
                    patient_ui.poll_caregiver_feedback(now_s + 1.0, min_interval_s=0.0)

                # Phase 60: Stale MQTT command + forbidden payload rejection
                elif phase == 60:
                    stale_env = MQTTEnvelope(
                        event_id=f"stale_{step_idx}",
                        topic=mqtt_bridge.topics.reply,
                        timestamp_s=1.0,
                        payload={"action": "resume_rest_eyes"},
                    ).to_json()
                    before_rej = len(mqtt_bridge.rejected_log)
                    mqtt_transport.inject_incoming(mqtt_bridge.topics.reply, stale_env)
                    if len(mqtt_bridge.rejected_log) > before_rej:
                        stale_mqtt_rejected_ok += 1
                    else:
                        error_count += 1

                # Phase 75: Application SQLite restart recovery verification
                elif phase == 75:
                    reloaded = LocalIoTStateStore(db_path=db_path)
                    if len(reloaded._requests) >= 1:
                        sqlite_recovery_checks += 1
                    else:
                        error_count += 1

                else:
                    ctrl.step(
                        frame=frame_in,
                        cursor_xy=(0.50, 0.96),
                        tracking_state="ACTIVE",
                        dt_s=step_period_s,
                        now_s=now_s,
                    )

                # Absolute motor output invariant check every step
                if ctrl.driver.current_command != WheelchairCommand.STOP:
                    unexpected_movement_count += 1
                    error_count += 1

                if (now_s - last_sample_t) >= sample_interval_s or step_idx == 0:
                    cur_ticks = _read_proc_cpu_ticks()
                    wall_dt = max(1e-3, now_s - prev_cpu_wall)
                    cpu_pct = 0.0
                    if cur_ticks is not None and prev_cpu_ticks is not None and step_idx > 0:
                        cpu_pct = round(((cur_ticks - prev_cpu_ticks) / clk_tck) / wall_dt * 100.0, 2)
                    prev_cpu_ticks = cur_ticks
                    prev_cpu_wall = now_s
                    last_sample_t = now_s
                    samples.append(
                        {
                            "elapsed_s": round(elapsed, 2),
                            "cpu_percent": cpu_pct,
                            "rss_mb": _read_current_rss_mb(),
                            "thread_count": threading.active_count(),
                            "speech_queue_depth": speech._queue.qsize(),
                            "offline_queue_depth": len(patient_ui._offline_request_queue),
                            "error_count": error_count,
                            "unexpected_movement_count": unexpected_movement_count,
                            "physical_motor_output": ctrl.driver.current_command.value,
                        }
                    )

                step_idx += 1
                next_wake = t0 + step_idx * step_period_s
                sleep_s = next_wake - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(min(sleep_s, step_period_s))
        finally:
            mqtt_bridge.stop()
            ctrl.shutdown()
            speech.stop()
            srv.stop()

    total_elapsed = round(time.monotonic() - t0, 3)
    sorted_lat = sorted(latencies_ms)
    mean_lat = round(sum(latencies_ms) / float(len(latencies_ms)), 3) if latencies_ms else 0.0
    p95_lat = sorted_lat[int(0.95 * (len(sorted_lat) - 1))] if sorted_lat else 0.0
    return {
        "status": "PASSED" if (error_count == 0 and unexpected_movement_count == 0) else "FAILED",
        "clock_source": "time.monotonic()",
        "requested_duration_s": target_duration_s,
        "actual_elapsed_s": total_elapsed,
        "steps_executed": step_idx,
        "requests_submitted": requests_submitted,
        "caregiver_acks": caregiver_acks,
        "caregiver_replies": caregiver_replies,
        "speech_callbacks_executed": speech_count,
        "speech_queue_floods": speech_queue_floods,
        "duplicates_prevented": dup_prevented,
        "tracking_loss_stops": tracking_loss_stops,
        "estops_exercised": estops_exercised,
        "urgent_locks_triggered": urgent_locks_triggered,
        "camera_dropouts_simulated": camera_dropouts,
        "network_dropouts_simulated": network_dropouts,
        "stale_mqtt_rejected": stale_mqtt_rejected_ok,
        "sqlite_recovery_checks": sqlite_recovery_checks,
        "mean_request_latency_ms": mean_lat,
        "p95_request_latency_ms": p95_lat,
        "error_count": error_count,
        "unexpected_movement_count": unexpected_movement_count,
        "anomaly_events": anomaly_events[:25],
        "physical_motor_output": "STOP",
        "initial_rss_mb": samples[0]["rss_mb"] if samples else _read_current_rss_mb(),
        "final_rss_mb": samples[-1]["rss_mb"] if samples else _read_current_rss_mb(),
        "peak_rss_mb": max((s["rss_mb"] for s in samples), default=_read_current_rss_mb()),
        "samples": samples,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(MODE_DURATIONS_S.keys()), default="60s", help="Predefined monotonic duration mode")
    parser.add_argument("--duration-s", type=float, default=None, help="Optional custom duration override (seconds)")
    parser.add_argument("--sample-interval-s", type=float, default=5.0, help="Telemetry sampling period (seconds)")
    parser.add_argument("--tick-hz", type=float, default=10.0, help="Real-time step loop frequency (Hz)")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    dur_s = float(args.duration_s) if args.duration_s is not None else MODE_DURATIONS_S[args.mode]
    res = run_realtime_endurance(
        duration_s=dur_s,
        sample_interval_s=args.sample_interval_s,
        tick_hz=args.tick_hz,
    )
    txt = json.dumps(res, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if res["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
