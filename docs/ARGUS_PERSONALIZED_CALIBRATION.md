# NRL_ARGUS Personalized Adaptive Gaze Calibration Guide

Implementations: [src/gaze/screen_calibration.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/screen_calibration.py), [src/gaze/calibration.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/calibration.py), [src/gaze/calibration_registry.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/calibration_registry.py), [src/gaze/personalized_dataset.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/personalized_dataset.py).

## 1. Supported Calibration Grids & Validation
- **Grids:** `5`, `9`, `16`, and `25` normalized targets via `get_screen_calibration_targets(num_points, randomize=True)` plus `4` held-out off-grid validation targets (`INDEPENDENT_VALIDATION_TARGETS`).
- **Session Separation:** `evaluate_personalized_gaze_sessions()` strictly isolates fit sessions from held-out validation sessions.
- **Outlier Rejection:** `aggregate_calibration_samples()` removes per-target blink/saccade spikes using median + MAD z-score (`mad_z=2.5`).
- **Window & Backend Isolation:** Saved profiles record `(user_id, gaze_backend, camera_signature)` plus `window_width`, `window_height`, and `aspect_ratio`. `is_calibration_compatible_with_window()` flags incompatible aspect-ratio shifts for recalibration.
- **Strict Reliability Gate:**
  - `CONTINUOUS_CURSOR`: validation `RMSE <= 0.070`, proxy angular error `<= 4.0°`, selection hit rate `>= 75%`.
  - `DISCRETE_4_QUADRANT`: fallback only when 4-quadrant validation accuracy `>= 90%`.
  - `< 90%`: marked `DIAGNOSTIC_ONLY` and blocks gaze communication requests safely.

## 2. Calibrator Comparison & MLP Data Guard
`compare_screen_calibrators()` compares:
1. `LinearRidgeScreenCalibrator` (`linear_ridge`)
2. `RidgeScreenCalibrator` (`ridge_regression`, 2nd-order polynomial)
3. `RobustHuberScreenCalibrator` (`robust_regression`, IRLS Huber loss)
4. `ResidualPersonalizedCalibrator` (`residual_personalization`)
5. `LearnedScreenCalibrator` (`learned_calibration_layer`, PyTorch MLP) — **guarded by `MIN_MLP_CALIBRATION_SAMPLES = 36`** (`INSUFFICIENT_DATA_SKIPPED` on small 5/9-pt fits so small datasets cannot overfit).

## 3. Drift Monitoring & Explicit Refinement
- `CalibrationDriftMonitor` tracks rolling anchor error and emits `DRIFT_DETECTED_RECALIBRATE` when RMSE exceeds `0.085`.
- `apply_user_confirmed_refinement(..., user_confirmed=True)` backs up the existing profile first and never silently modifies saved calibrations.
