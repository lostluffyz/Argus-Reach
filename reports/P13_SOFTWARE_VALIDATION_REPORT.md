# NRL_ARGUS P13 Software Validation & Engineering Summary Report

**Validation Date:** `2026-12-07`  
**Automated Verification Status:** **`152 / 152` unit/integration tests passed in `71.784s`** (`compileall` exit `0`, zero skipped assertions).  
**Physical Motor Safety State:** **Hard-disabled (`STOP`)** (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`). Eye tracking is restricted solely to UI communication.

---

## 1. Delivered P13 Software Capabilities & Artifacts

1. **P13-A Fullscreen Accessible Patient Interaction ([patient_ui.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/iot/patient_ui.py), [display.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/camera/display.py), [P13_FULLSCREEN_UI_GUIDE.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/P13_FULLSCREEN_UI_GUIDE.md)):**
   - Added `--layout {focus4,horizontal2,diagnostic,legacy}` (`[L]` runtime cycling, `--scan-seconds`, `--no-auto-scan`, `[N]`/`[P]` page controls) across `run_argus.py`, `run_patient_ui.py`, and `DisplayViewportTransform`.
   - `focus4` provides 4 oversized targets (`>90%` focus area) with modal Confirm/Cancel and bilingual subtitles without webcam PIP/diagnostic clutter; `horizontal2` eliminates vertical gaze dependence via 4 two-target horizontal pages.
2. **P13-B Mobility Simulator V3 ([simulator.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/sim/simulator.py), [run_simulator.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_simulator.py), [P13_MOBILITY_SIMULATOR_GUIDE.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/P13_MOBILITY_SIMULATOR_GUIDE.md)):**
   - Top-down wheelchair animation with backrest, footrest, caster forks, rotating/glowing differential wheels, gradient path trail, `distance_traveled_m`, obstacle `[GUARD]` banner, webcam skeleton PIP, and separated Raw Prediction vs Accepted Command / Rejection Reason HUD.
3. **P13-C Gaze Pipeline Root-Cause Trace ([P13_VERTICAL_GAZE_ROOT_CAUSE.md](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/P13_VERTICAL_GAZE_ROOT_CAUSE.md), [replay_gaze_pipeline_p13.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/replay_gaze_pipeline_p13.py)):**
   - Isolated `NORM_RECT` warnings to `HandLandmarker` (`FaceLandmarker` emits `0`); confirmed exact deterministic PyTorch-vs-ONNX parity (`5.96e-08` rad DS-CNN, `1.97e-06` rad MobileNetV3, `0.0` calibrated XY diff); documented `p04`/`p11` (`n=229`) angular accuracy (`DS-CNN` pitch MAE `3.18°` vs `Geometric` `17.14°`) and MediaPipe-vs-OpenCV pose convention differences.
4. **P13-D Calibration V4 & Checkpoint Isolation ([screen_calibration.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/screen_calibration.py), [calibration_registry.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/calibration_registry.py)):**
   - Added `IndependentXYRidgeCalibrator` (grouped-target CV per axis), `validate_calibration_diversity()`, `horizontal_rmse_norm`/`vertical_rmse_norm`/per-region RMSE metrics, quality + `0.06s` sample-spacing gates, `include_geom_with_neural=True`, and checkpoint-SHA-256 + screen-geometry + preprocessing-version isolation via `CalibrationRegistry`.
5. **P13-E & P13-F Experimental Direct 2D & Discrete Target Classification ([screen_estimation.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/screen_estimation.py), [P13_CALIBRATION_COMPARISON.json](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/P13_CALIBRATION_COMPARISON.json), [P13_SCREEN_TARGET_EVALUATION.json](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/P13_SCREEN_TARGET_EVALUATION.json)):**
   - Grouped-by-target CV comparing `geometric_only`, `neural_angle`, `combined_neural_geom`, `frozen_encoder_residual` (`288D` dual-ridge residual on `ARGUSGazeNet.encode_features`), and `gaze_ray_screen_intersection_baseline`; plus `DiscreteTargetClassifier` (`ridge_softmax`, `mahalanobis_gaussian`, `guarded_mlp`) with `NEUTRAL` dead-zone & `UNKNOWN` rejection.
   - On offline `p04`/`p11` MPIIFaceGaze frames (`n=66`), `combined_neural_geom` achieved lowest overall RMSE (`0.3134` vs `0.3521` geometric), `neural_angle` lowered vertical RMSE (`0.1950` vs `0.2816`), and `mahalanobis_gaussian` (`horizontal2`) achieved `79.31%` accepted accuracy with `0.0%` false activations (`n_fit=33`, `n_val=33`).
6. **P13-G Temporal Cursor Stabilization ([temporal.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/temporal.py), [P13_CURSOR_FILTER_BENCHMARK.json](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/P13_CURSOR_FILTER_BENCHMARK.json)):**
   - Added `ConfidenceAdaptiveGazeFilter`, confidence gating in `VelocityFixationFilter`, H & V saccade step-latency metrics, `0.025` UI boundary hysteresis (`chatter_hover_resets`: `12 -> 0` in synthetic test), `<0.45` low-confidence blocking, and `0.60s` post-trigger re-arm cooldown.
7. **P13-H Research, GazeNet V3 Integration & Colab V4 Export ([P13_MODEL_RESEARCH_REPORT.md](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/P13_MODEL_RESEARCH_REPORT.md), [ARGUS_GazeNet_V4_Colab.zip](https://github.com/lostluffyz/Argus-Reach/blob/main/exports/ARGUS_GazeNet_V4_Colab.zip)):**
   - Integrated `gazenet_v3` as an explicit load-only `experimental_not_promoted` backend via `load_gazenet_v3_checkpoint()`, fixed `evaluate_gazenet_v3_bounded.py` CLI args, surveyed WebGazer/FAZE/GazeCapture/MobileGaze, and built the Colab GPU V4 package cleanly.
8. **P13-I Hand V2 Preservation, Motion V4 & Simulator Validation ([P13_HAND_SIMULATOR_VALIDATION.json](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/P13_HAND_SIMULATOR_VALIDATION.json)):**
   - Preserved Hand V2 (`models/hand_v2/hand_mlp_v2_selected.pt`, `91.00%` on `s06`), wired optional `--motion-v4` (`mirror_correct_landmarks`, OOD palm checks, `40ms` E-STOP/`open_palm` priority, `multi_hand_ambiguity_stop` on `hand_count > 1`), and validated 70-trial `s06` simulator execution (`0` false movement activations, `0` STOP violations).
9. **P13-J Pipeline Optimization, Registry & CLI Alignment ([gaze_model_registry.json](https://github.com/lostluffyz/Argus-Reach/blob/main/configs/gaze_model_registry.json), [P13_PIPELINE_BENCHMARK.json](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/P13_PIPELINE_BENCHMARK.json), [P13_LIVE_TESTING_GUIDE.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/P13_LIVE_TESTING_GUIDE.md)):**
   - Fixed ONNX `runtime_backend` entries (`gazenet_ds_cnn_onnx`, `gazenet_mobilenetv3_onnx`); switched `hybrid_gaze_v2` to prefer ONNX sub-engines (`7.197 ms` vs `23.768 ms` at 4t, `0` 33ms budget drops); unified `--checkpoint` / `--gazenet-checkpoint` and `--hand-checkpoint` / `--hand-model` backward-compatible flags; verified `ARGUS Care` telemetry (`calibration_mode`, `tracking_quality`, `actual_motor_command == STOP`).

---

## 2. Explicit Boundaries & Honest Pending Field Work

- **What was proven here:** Software correctness (`152/152` tests), PyTorch/ONNX numerical parity, offline `p04`/`p11` MPIIFaceGaze benchmarks, offline single-participant `p001` (`s05`/`s06`) hand/simulator safety invariants, Ryzen 5 5500U CPU inference timing, and safety interlock enforcement (`STOP`).
- **What remains pending / NOT claimed:**
  1. New **live human webcam calibration trials** using full GPU ONNX backends and `focus4`/`horizontal2` UI in actual user lighting/glassware conditions.
  2. **Multi-participant hand generalization sessions (`p002`/`p003`)** (`Hand V2` `91.0%` reflects single participant `p001` only).
  3. **Colab GPU training run** for `ARGUS_GazeNet_V4_Colab.zip`.
  4. **Raspberry Pi 4B (`aarch64`) + ESP32 hardware bench validation.**
