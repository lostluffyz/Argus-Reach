# P24 GazeNet V4 Optimization Report

**Date:** 2026-12-08  
**Preferred Final Model:** `gazenet_v4_onnx` (`models/gaze_net/v4/argus_gazenet_v4_best.onnx`)  
**Preserved Backups:** `gazenet_v4_pytorch`, `gazenet_ds_cnn_onnx` (V1), `geometric`

---

## 1. Model Contract & Integrity

- `verify_v4_artifact()` verifies exact file sizes and SHA-256 hashes for `argus_gazenet_v4_best.pt`, `argus_gazenet_v4_best.onnx`, and `argus_gazenet_v4_best.onnx.data` (9/9 manifest models verified via `scripts/setup_models.py --check`).
- Preprocessing (`prepare_v4_eye` in `src/gaze/v4_release.py`) preserves the exact trainer contract: `64x96` RGB `uint8` scaled by `1/255.0`, unmirrored `right_eye`, and 8D facial geometry `[head_yaw_rad, head_pitch_rad, head_roll_rad, face_cx_eye4, face_cy_eye4, inter_ocular_norm, left_eye_width_norm, right_eye_width_norm]`.
- Calibration is isolated per model checkpoint SHA-256, camera identity, resolution, and screen geometry (`CalibrationRegistry`).

---

## 2. Temporal Filter Evaluation (`benchmark_temporal_gaze_filters`)

Evaluated on the deterministic 6-second synthetic gaze trajectory (static fixation, horizontal/vertical saccades, blink hold, tracking loss, and low-confidence outlier burst):

| Filter | Static Jitter (px) | Jitter Reduction (%) | Saccade Delay (ms) | Overshoot (%) | Low-Conf Burst Drift (norm) | CPU (us/step) |
|---|---:|---:|---:|---:|---:|---:|
| Unfiltered | 21.07 | 0.00% | — | — | — | — |
| `adaptive_ema` | 8.29 | 60.68% | 40.0 | 2.46% | 0.8183 | 3.62 |
| `one_euro` | 6.50 | 69.15% | 40.0 | 1.77% | 0.8356 | 7.66 |
| `kalman_2d` | 5.77 | 72.59% | 240.0 | 1.48% | 0.0887 | 127.68 |
| `confidence_adaptive` | 12.53 | 40.51% | 40.0 | 4.19% | 0.0093 | 5.24 |
| `velocity_fixation` | 11.08 | 47.42% | 40.0 | 4.05% | 0.0108 | 5.04 |
| **`one_euro_confidence` (Selected)** | **6.53** | **69.02%** | **40.0** | **1.67%** | **0.0088** | **6.37** |

### Why `OneEuroConfidenceGazeFilter` Was Selected & Integrated into `GazeCursorSmoother`
- Achieves **`69.02%` jitter reduction** and lowest overshoot (**`1.67%`**) without the `240 ms` lag of `kalman_2d`.
- Eliminates plain `one_euro` vulnerability to low-confidence outlier bursts (`0.8356` -> **`0.0088`** drift).
- Preserves `40.0 ms` horizontal & vertical saccade response delay, `10.0 ms` blink/tracking recovery, and `0` false dwell activations.
- Supports 5/9/16/25-point calibration, `[T]` targeted weak-region recalibration, `[H]` horizontal-only calibration, and independent validation gates (`reach_layout_approvals`).
