# P26 Eye Control Recovery Report

**Backup Created:** `/tmp/p26_pre_recovery_backup_20261209.tar.gz`  
**Physical Motor Output:** Strictly `STOP`

## 1. Confirmed Calibration & Eye-Control Regressions

1. **V4 ONNX Vertical Sensitivity vs Geometric Features (`models/gaze_net/v4/argus_gazenet_v4_best.onnx`):**
   - Saved `p001` profiles showed `gazenet_ds_cnn_onnx` achieved `0.0339` H-RMSE and `100%` quadrant accuracy on Logitech C930e (`1222x917`), while `gazenet_v4_onnx` yielded `0.1724`–`0.430` combined RMSE and `50%` quadrant accuracy.
   - All 5 discrete 4-target classifiers in `select_and_evaluate_four_target_classifiers` relied on V4 neural `[yaw_rad, pitch_rad]` alongside geometric iris/head features, so noisy V4 vertical predictions caused `d4_clf=NONE` and `DIAGNOSTIC_ONLY`.
2. **Async Frame Capture Timestamp Drift During Settling (`scripts/run_argus.py`):**
   - Calibration sample collection checked wall time `now_s >= cal_settle_until` instead of `obs_now.frame.timestamp_s >= cal_settle_until`, allowing pre-settle frames from `AsyncGazeInferenceWorker` to be collected for the next target.
3. **Unapproved Calibrator Still Driving Cursor (`scripts/run_argus.py`):**
   - When calibration finished as `DIAGNOSTIC_ONLY`, `active_screen_calibrator` remained bound to the unapproved `0.430` RMSE calibrator while `d4_clf=NONE` and `allowed=False`.
4. **25-Point Default Calibration Fatigue:**
   - Updated default `--calib-points` from `25` to `16` across `scripts/launch_argus.sh`, `scripts/run_argus.py`, `scripts/run_argus_launcher.py`, `src/iot/patient_ui.py`, and `README.md`, and added `[P]` Pause/Rest Break during calibration.

## 2. Implemented Fixes

- **Added `GeometricOnlyHVFourTargetClassifier` (`src/gaze/discrete_four_target.py`):** Evaluates geometric iris + head-pose features `[iris_rel_x, head_yaw]` and `[iris_rel_y, head_pitch]` inside `select_and_evaluate_four_target_classifiers` alongside neural and fusion classifiers under the exact same strict `>= 90%` held-out per-target validation gate.
- **Async Frame Settle Gate (`scripts/run_argus.py`):** Requires `obs_now.frame.timestamp_s >= cal_settle_until` in async mode before recording any calibration sample.
- **Clean Unapproved State (`scripts/run_argus.py`):** Clears `active_screen_calibrator` and `active_discrete_classifier` when `DIAGNOSTIC_ONLY` fails all gates.
- **16-Point Default & Calibration Pause (`[P]`):** Switched default calibration grid to 16 points and added `[P]` rest break toggle during calibration.

## 3. Verification & Live Validation Status

- **Automated Tests:** `22/22` passed across `test_p25_reliability.py`, `test_p23_1_reach.py`, `test_p24_2_gaze_interaction.py`, `test_p24_3_multi_user_and_realtime.py`, and `test_v4_model_and_camera.py`; `compileall` and `bash -n scripts/launch_argus.sh` passed.
- **Live Operator Validation (Logitech C930e):** **LIVE VALIDATION PENDING** — ready for operator walkthrough (`[4]` or `[C]` calibration -> **Food** dwell -> **Confirm** -> Smartphone notification).
