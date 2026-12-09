# Final Application Fix Report

**Date:** 2026-12-08  
**Scope:** Patient 4-option `reach3` layout fix, GazeNet V4 25-point calibration & sampling improvements, graphical launcher defaults, and simplified daily-use launch commands.

---

## 1. Root Cause & Fix: Patient 4-Option Interface (`reach3`)

- **Root Cause Identified:**
  1. In `scripts/run_argus.py`, `reach_layout_approvals()` was called with `continuous=layout_mat["continuous_2d_approved"]` instead of `focus4=layout_mat["focus4_approved"]`. Because V4 25-point calibration achieved `DISCRETE_4_QUADRANT` (`RMSE=0.1350`, `H=0.0460`, `V=0.1269`) rather than dense 9-tile `continuous_2d_approved` (`RMSE <= 0.070`), `reach_focus4_approved` evaluated to `False`.
  2. When closing the calibration summary, `scripts/run_argus.py` automatically switched `ctrl.patient_ui.set_layout_mode(rec_l)` to `"reach_horizontal"` (2 options) instead of keeping `reach3` visible!
- **Fix Applied:**
  - Updated `reach_layout_approvals()` in [reach_calibration.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/iot/reach_calibration.py) to accept `focus4` for `reach_focus4_approved` while still requiring `>= 90%` hit rate on every `REACH_2D_BOUNDS` quadrant (zero threshold weakening).
  - Updated [run_argus.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus.py) to keep `reach3` visible even when calibration fails; unreliable gaze activation is blocked with a clear warning (`"4-option gaze blocked (calibration insufficient). Press [C] Recalibrate, [M] Mouse, or [L] Horizontal."`).

---

## 2. GazeNet V4 Calibration Improvements (25-Point Default)

- Changed default calibration grid from `9`/`16` to **`25` points** across `run_argus.py`, `run_argus_launcher.py`, and `launch_argus.sh`.
- Increased per-target settle time (`0.95s` -> `1.05s`) and FIT sample count (`8` -> `10`) in `run_argus.py` so `aggregate_calibration_samples()` has cleaner post-saccade fixation samples.
- Preserved GazeNet V4 weights (`argus_gazenet_v4_best.onnx`) and `OneEuroConfidenceGazeFilter` (`69.02%` jitter reduction, `0.0088` low-conf burst drift).

---

## 3. Graphical Launcher & Simplified Daily Commands

- **Graphical Launcher ([run_argus_launcher.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus_launcher.py)):**
  - Defaults: Logitech C930e (persistent `/dev/v4l/by-id` identity), `gazenet_v4_onnx`, `reach3`, `25` calibration points, `1.5s` dwell, integrated IoT dashboard (`--lan`), fresh demo session (`--session-mode demo`), physical motors disabled (`STOP`).
  - Alternative models and camera selection preserved without silent fallback.
- **Simplified Daily Commands ([launch_argus.sh](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/launch_argus.sh)):**
  - `bash scripts/launch_argus.sh drive` -> Logitech C930e + Hand V2 + Motion V4 (`STOP` physical motor).
  - `bash scripts/launch_argus.sh assist` -> Logitech C930e + GazeNet V4 ONNX + `reach3` + 25-pt calib + integrated Care IoT + LAN + Companion + Watch.
  - `bash scripts/launch_argus.sh gui` -> Optional graphical launcher.

---

## 4. Validation Results

- `bash scripts/launch_argus.sh assist --headless --max-frames 5 --camera-consent`: **PASS** (opened Logitech C930e `/dev/v4l/by-id/...`, `gazenet_v4_onnx`, integrated Care HTTP server, `STOP`).
- `bash scripts/launch_argus.sh drive --headless --max-frames 5`: **PASS** (opened Logitech C930e `/dev/v4l/by-id/...`, Hand V2 + Motion V4, `STOP`).
- Full automated regression suite (`.venv/bin/python -m unittest discover -s tests -v`): **`234 / 234` passed** (`0` failures, `0` errors, `0` skipped).

---

## 5. Remaining Limitations

- Live human 25-point vs 16-point webcam calibration accuracy with the updated `1.05s` settle / `10`-sample collection awaits operator interactive run (`bash scripts/launch_argus.sh assist`).
- Physical Raspberry Pi 4B (`aarch64`) and physical ESP32 motor bench testing remain pending hardware execution; physical motor output stays `STOP`.
