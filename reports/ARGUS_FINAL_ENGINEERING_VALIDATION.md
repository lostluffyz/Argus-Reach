# ARGUS Reach — Final Engineering Validation Report

**Date:** 2026-12-09  
**Validation Status:** **AUTOMATED & INTEGRATION VERIFIED — LIVE OPERATOR VALIDATION PENDING**  
**Physical Motor Output:** Strictly `STOP` (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`)

---

## 1. Summary of Implemented Fixes

1. **Discrete 4-Target Classifier & Geometric Fallback (`src/gaze/discrete_four_target.py`, `scripts/run_argus.py`):**
   - Verified `GeometricOnlyHVFourTargetClassifier` in `select_and_evaluate_four_target_classifiers` (`[iris_rel_x, head_yaw]` and `[iris_rel_y, head_pitch]`) under the strict `>= 90%` held-out per-target validation gate.
   - Added clean post-calibration reset (`use_mouse=False`, `smoother.reset()`, `discrete_stabilizer.reset()`, `fixation_det.reset()`, `reset_eyes()`, Page 0 return) and `discrete_four_target_dict` persistence to the `continuous_2d_approved` path in `scripts/run_argus.py`.
2. **Confirmation Overlap Lock Release (`src/iot/patient_ui.py`):**
   - Fixed `PatientCommunicationController.step_cursor` so `_reach_departure_s` advances during `TRACKING_LOST` / `cursor_xy=None` / off-screen, releasing `_reach_release_target` after `0.12s` of looking away so `CONFIRM: Food` can be selected via gaze after selecting `Food`.
3. **16-Point Calibration Default & Launcher Parity (`scripts/run_argus_launcher.py`, `scripts/run_eye_diagnostic.py`, `tests/test_p24_optimizations.py`):**
   - Aligned GUI `assist` card in `scripts/run_argus_launcher.py` with `bash scripts/launch_argus.sh assist` (`--communication-only`, `--calib-points 16`, `--layout reach3`, `--dwell-seconds 1.5`, `--lan`, `--session-mode demo`).
   - Updated `scripts/run_eye_diagnostic.py` default `--calib-points` from `9` to `16`.
   - Updated `tests/test_p24_optimizations.py` assertions for `16`-point and `--communication-only` defaults.
4. **Targeted Regression Coverage (`tests/test_p25_reliability.py`):**
   - Added `test_reach3_look_away_releases_confirmation_overlap_and_dispatches_once` verifying overlap-lock protection while staring at `Food`, release after `>0.12s` look-away, and exactly-once IoT dispatch on `CONFIRM: Food`.

---

## 2. Automated Verification Results (Observed After Final Code Edit)

- **Python Bytecode Compile (`compileall`):** `.venv/bin/python -m compileall -q src scripts tests main.py` -> **exit 0**
- **Shell Syntax (`bash -n`):** `bash -n scripts/launch_argus.sh scripts/launch_intel_demo.sh` -> **exit 0**
- **Model Provisioning (`setup_models.py --check --strict`):** **`9/9` verified** (Face Landmarker, Hand Landmarker, DS-CNN ONNX/PT, MobileNetV3 ONNX, Hand V2, GazeNet V4 PT/ONNX/external data)
- **Platform Health (`scripts/run_p20_platform.py health`):** `gaze_primary: gazenet_v4_onnx`, `hand_primary: Hand V2 (104D MLP)`, `physical_motor_output: STOP (HARDWARE DISABLED)`
- **Full Unittest Suite (`.venv/bin/python -m unittest discover -s tests -q`):** **`246 / 246` passed in `147.690s`** (`0` failures, `0` errors, `0` skipped)

---

## 3. Remaining Live & Hardware Gates

- **Live Operator Validation (Required Before `LIVE VALIDATED`):**
  1. Run `bash scripts/launch_argus.sh assist` with the Logitech C930e webcam.
  2. Complete `[4]` (quick 4-target) or `[C]` (16-point) calibration and verify an approved layout (`reach3` / `FOCUS_4` / `HORIZONTAL-2`).
  3. Complete `Food` -> dwell (`1.5s`) -> look away briefly -> `CONFIRM: Food` -> verify **1** notification on Caregiver Smartphone -> Caregiver acknowledge.
  4. Verify all 9 requests (`Food`, `Water`, `Washroom`, `Medicine`, `Pain`, `Help`, `Yes`, `No`, `Family`), `Next`/`Home`, `Cancel`, `Reset Eyes`, `Pause/Resume`, and `bash scripts/launch_argus.sh drive`.
- **Physical Hardware (Out of Desktop Scope):** Raspberry Pi 4B ARM64 deployment, physical ESP32 motor controller bench tests, and clinical trials remain pending physical hardware and clinical sign-off.
