# P25 Final Readiness Report

**Date:** 2026-12-08  
**Project:** NRL_ARGUS / ARGUS Reach  
**Physical Motor Output:** Strictly `STOP`

## 1. Summary of Changes

- **Architecture Simplification:** `bash scripts/launch_argus.sh assist` now runs with `--communication-only` and without `--watch` / `--companion`, preventing HandLandmarker, HandMLP, Watch, and Companion overhead in default Assist mode (still available via `gui`). `drive` remains isolated from Gaze/Face models.
- **Real-Time Optimization:** Rate-limited camera/window identity checks (`0.5 s`) and RSS checks (`0.5 s`), cached window geometry, and paced the GUI loop to ~60 Hz to prevent CPU contention with `AsyncGazeInferenceWorker`.
- **Eye Control & Calibration Fixes:** Fixed `BLINK_HOLD` unreachable guard in `step_cursor`, separated stale gaze observation handling from camera health, prevented single-frame ambiguity resets in `DiscreteTargetStabilizer`, enforced duplicate-frame rejection (`frame_id` + `duplicate_eps=1e-6`) during calibration, added post-calibration reset + Page 0 return + `GAZE READY`, and added deterministic `selection_state`.
- **Hand & Simulator:** Verified `MotionV4` (`0.056 ms`/step) immediate `STOP` / latched E-STOP and frame-rate-independent simulator kinematics; included `motion_v4.step` latency in `infer_ms`.

## 2. Verification Distinction

- **Automated Tests:** Full `unittest` suite + targeted `tests/test_p25_reliability.py` (see test run output).
- **Measured Live Hardware Benchmarks (Logitech C930e `640x480 MJPG`):** `30.1 FPS` capture, `26.7 Hz` unique gaze updates (`threads=2`), `46.4 ms` median / `63.4 ms` p95 observation age, `3.39 ms` median Care IoT HTTP delivery.
- **Operator-Confirmed Live Functionality:** **LIVE VALIDATION PENDING** — awaiting operator live confirmation of Assist calibration + 3-page eye selection/confirmation + Drive gestures.
- **Pending Hardware Validation:** Physical Raspberry Pi 4B (`aarch64`) deployment measurements.
