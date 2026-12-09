# P23.1 Performance and Safety Report

**Date:** 2026-12-08  
**Hardware Invariant:** Physical motor output strictly **`STOP`** (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`).

---

## 1. Safety Path Verification

- **Physical Output:** `STOP` across all CLI, GUI, Care V3, and simulator entrypoints.
- **Explicit Arming & Latched E-STOP:** Simulator starts `DISARMED`, requires explicit local arming, never auto-rearms, and latches `EMERGENCY_STOP` on `CLOSED_FIST` until explicit local reset (returning to `DISARMED`).
- **Zero-Delay STOP Triggers:** `OPEN_PALM` STOP, tracking loss (`TRACKING_LOST`), `UNKNOWN` gesture, 2-hand ambiguity (`hand_count == 2`), stale commands (`>0.3s`), and urgent-alert mobility lock (`Help`, `Pain`, `POSSIBLE_FALL`, `POSSIBLE_SEIZURE`, `NO_RESPONSE`, `CAMERA_BLOCKED`).
- **Gaze Isolation:** Gaze is strictly for communication; no gaze-authorized movement; no remote physical motor control (`/api/motor*` blocked).
- **Privacy & Camera Consent:** `--camera-consent` enforced for live Reach/Watch capture; local-only processing; no video recording by default; `CAMERA ACTIVE` indicator rendered in UI.

---

## 2. Real-Time Endurance (`scripts/run_realtime_endurance_test.py --mode 60s`)

- **Duration:** `60.114s` monotonic wall-clock (`600` steps)
- **Errors / Unexpected Movements:** `0` errors, `0` unexpected movements
- **Safety Events Exercised:** `8` E-STOPS, `8` tracking-loss stops, `8` urgent locks, `8` duplicate preventions, `7` simulated camera/network dropouts, `7` stale MQTT rejections
- **Latency & Memory:** `4.551 ms` mean request latency (`4.286 ms` p95), RSS `271.23 -> 273.63 MB`
- **Physical Motor Output:** `STOP`
