# ARGUS Reach — Complete Repository Audit & Requirements Matrix

**Date:** 2026-12-09  
**Project Root:** `.`  
**Backup Created:** `/tmp/argus_pre_p26_audit_backup_20261209.tar.gz` (30 MB, 849 entries, excluding `.venv`, `.git`, `datasets`, `data`)  
**Physical Motor Output:** Strictly `STOP` (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`)

---

## 1. Baseline Model Hashes (Verified Untouched)

| Component | Path | SHA-256 |
|---|---|---|
| GazeNet V4 ONNX | `models/gaze_net/v4/argus_gazenet_v4_best.onnx` | `073708f67a79d1e84fbd02438cf3b701c4cdf519e83d6305a120788f271abfe4` |
| GazeNet V4 PyTorch | `models/gaze_net/v4/argus_gazenet_v4_best.pt` | `ce882543aa2658126c1b237ed0bdfb1bad30e053b187754bca2bb8ffa3a19535` |
| GazeNet V1 DS-CNN ONNX | `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` | `78fe9393e6b095b815a7cfe7a72a32a1971d8c36d4238535365b66f651b7ad8f` |
| GazeNet V1 DS-CNN PyTorch | `models/gaze_net/ds_cnn_full/argus_gazenet_best.pt` | `ca5ed765deafb87292216be43ad6e4d57320a08cf8e4131a5d6aa579142e1e04` |
| Hand V2 MLP | `models/hand_v2/hand_mlp_v2_selected.pt` | `0a899e32140b61bc49bedfebe96a96e8a05cfa7f9de3135575bec53d2e74144b` |

---

## 2. Requirements-to-Implementation Matrix (`Argus-Reach-Project-Brief.md` / `.pdf`)

| Brief Section | Requirement | Status | Evidence / Notes |
|---|---|---|---|
| **1. Goals** | Eye-only patient requests | **Partially Implemented (Live Validation Pending)** | `scripts/run_argus.py`, `src/iot/patient_ui.py`, `src/gaze/discrete_four_target.py` |
| **1. Goals** | Hand-gesture wheelchair simulation | **Fully Implemented (Sim)** | `scripts/run_hand_simulator_live.py`, `src/hand/motion_v4.py`, `src/sim/simulator.py` |
| **3. Patient Screen** | 9 requests across 3 pages (`Food, Water, Washroom, Next`; `Medicine, Pain, Help, Next`; `Yes, No, Family, Home`) + EN/HI TTS + 1.0/1.5/2.5s dwell + `Rest eyes` + `"Someone is coming"` | **Fully Implemented (Code/Unit Tests)** | `src/iot/patient_ui.py` (`REACH_PAGES`, `DWELL_PRESETS_S`), `src/reach/speech.py` |
| **4. Wheelchair Gestures** | Hand V2 (`FORWARD, BACKWARD, LEFT, RIGHT, OPEN_PALM, CLOSED_FIST, UNKNOWN`) | **Fully Implemented (Sim)** | `src/hand/classifier.py`, `models/hand_v2/hand_mlp_v2_selected.pt` |
| **4. Alternative Gestures** | `p16_reach_exp` (`three_fingers` 2s unlock) & head control | **Experimental** | `src/hand/reach_vocabulary.py`, `src/eye/head_control_research.py` (`MOBILITY_INTEGRATION_ALLOWED=False`) |
| **5. Safety Rules** | Hold-to-move (0.50s), immediate STOP, 0.3s watchdog, slower reverse, urgent alert lock | **Fully Implemented (Sim)** | `src/hand/motion_v4.py`, `src/sim/simulator.py`, `src/reach/supervisor.py` |
| **5. Hardware Safety** | Physical E-STOP, front/back obstacle & drop sensors, physical motors | **Requires Physical Hardware** | `src/hardware/esp32_protocol.py` (`hardware_enabled=False`, physical output strictly `STOP`) |
| **6. Safety Monitoring** | Fall, possible seizure (first-aid steps + clinician disclaimer), no response, camera health, 30s escalation | **Experimental (SIMULATED)** | `src/reach/watch.py`, `src/reach/supervisor.py`, `src/iot/web/care.js` (not a medical diagnosis) |
| **7. Pet Robot (Companion)** | Expressive eyes, repeats requests/replies, reminders, multi-camera fusion | **Experimental (Virtual)** | `src/reach/companion.py`, `scripts/run_companion.py` |
| **8. IoT Messages (MQTT)** | `argus/p1/{request,safety,drive,chair,reply}`, timestamps, auth, ACLs, expiry, dedup | **Fully Implemented (Local/Optional Broker)** | `src/reach/mqtt_transport.py`, `src/iot/dashboard.py` |
| **9. Privacy** | Camera consent before capture, local processing, no recording by default | **Fully Implemented** | `--camera-consent` in `scripts/launch_argus.sh` and `scripts/run_argus.py` |
| **10. Clinical / Hardware** | Real patient trials, doctor sign-off, physical Pi 4B + ESP32 bench tests | **Requires Clinical or Safety Validation / Physical Hardware** | Outside desktop software recovery scope |

---

## 3. Confirmed Root Causes & Defects Found in Audit

1. **Cursor Snapped to Tile Centers While `d4_clf=NONE` and `allowed=False` (`scripts/run_argus.py`):**
   - `gazenet_v4_onnx` exhibited weak vertical sensitivity on saved `p001` calibrations (`vertical_rmse_norm = 0.2245–0.252`, `pitch_rad` std `0.0399` vs DS-CNN `0.0709`), causing `d4_clf` to fail `<90%` and remain `NONE`.
   - Meanwhile, `active_screen_calibrator` remained bound with `discrete_quadrant_fallback=True`, snapping `raw_xy` to `REACH3_TILE_CENTERS` (`(0.255, 0.41)`, `(0.745, 0.41)`, `(0.255, 0.78)`, `(0.745, 0.78)`) even though `active_discrete_classifier` was `None` and `reach_focus4_approved` was `False`.
   - **Resolution:** `GeometricOnlyHVFourTargetClassifier` is included in both `select_and_evaluate_four_target_classifiers` and `compare_four_target_classifiers` (`src/gaze/discrete_four_target.py`) under the strict `>= 90%` held-out per-target gate, and unapproved calibrators are cleared on `DIAGNOSTIC_ONLY`.
2. **Confirmation Overlap Lock Could Permanently Block `CONFIRM: Food` (`src/iot/patient_ui.py`):**
   - When selecting `Food` (TOP_LEFT), `_reach_release_target` was set to the `Food` button. On the confirmation screen, `CONFIRM: Food` occupies the left half (`x=[0.04..0.48]`).
   - If the user looked away (`TRACKING_LOST` / `cursor_xy=None` or off-screen) to break fixation and then looked back at `CONFIRM: Food` (`(0.255, 0.41)`), `step_cursor` returned early before advancing `_reach_departure_s`, leaving `_reach_release_target` stuck.
   - **Resolution:** Advance `_reach_departure_s` during `TRACKING_LOST` / `cursor_xy=None` / off-screen and clear `_reach_release_target` after `0.12s` of looking away.
3. **`continuous_2d_approved` Calibration Path Omitted Post-Calibration Reset & `d4_dict` (`scripts/run_argus.py`):**
   - Unlike the discrete/horizontal path, `continuous_2d_approved` did not pass `discrete_four_target_dict=d4_dict` to `_save_active_screen_cal(...)` and did not reset `use_mouse`, `smoother`, `discrete_stabilizer`, `fixation_det`, `reset_eyes()`, or return to Page 0.
   - **Resolution:** Added the same clean reset and `discrete_four_target_dict=d4_dict` persistence to `continuous_2d_approved`.
4. **GUI Launcher `assist` Card Mismatched CLI `launch_argus.sh assist` (`scripts/run_argus_launcher.py`):**
   - GUI `assist` passed `--companion --watch` without `--communication-only`, whereas `launch_argus.sh assist` runs `--communication-only` without Watch/Companion.
   - **Resolution:** Aligned GUI `assist` card in `scripts/run_argus_launcher.py` to use `--communication-only` (exact parity with `launch_argus.sh assist`).
5. **Calibration Default Inconsistency & Outdated Unit Assertion (`scripts/run_eye_diagnostic.py`, `tests/test_p24_optimizations.py`):**
   - `run_eye_diagnostic.py` still defaulted `--calib-points` to `9` instead of `16`, and `test_p24_optimizations.py` still asserted `"25"` for `assist` and `patient` cards.
   - **Resolution:** Set `--calib-points` default to `16` in `run_eye_diagnostic.py` and updated `test_p24_optimizations.py`.

---

## 4. Reviewed Source Areas

- `src/camera/`: `devices.py`, `opencv_camera.py`, `display.py`
- `src/eye/`: `features.py`, `blink.py`, `head_control_research.py`
- `src/gaze/`: `inference.py`, `gaze_net_v4.py`, `v4_release.py`, `datasets.py`, `discrete_four_target.py`, `screen_calibration.py`, `calibration.py`, `calibration_registry.py`, `patient_profiles.py`
- `src/hand/`: `classifier.py`, `motion_v4.py`, `reach_vocabulary.py`
- `src/iot/`: `patient_ui.py`, `reach_calibration.py`, `dashboard.py`, `protocol.py`, `sessions.py`
- `src/runtime/`: `async_gaze.py`, `core_runtime.py`, `unified_ui.py`, `pi_runtime.py`
- `src/sim/` & `src/hardware/`: `simulator.py`, `esp32_protocol.py`
- `scripts/` & `configs/`: `launch_argus.sh`, `run_argus.py`, `run_argus_launcher.py`, `run_eye_diagnostic.py`, `run_hand_simulator_live.py`, `argus_reach_profiles.json`
