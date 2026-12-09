# P24.2 Gaze Interaction and Selection Reliability Fix Report

**Date:** 2026-12-08  
**Scope:** Root-cause trace and fix for `reach3` `"GAZE BLOCKED: 4-option gaze blocked (calibration insufficient)."` and vertical gaze instability with GazeNet V4 ONNX.

---

## 1. Confirmed Root Causes

1. **Saved Profile Failure on `gazenet_v4_onnx` (`1222x917`):**
   - Inspected `models/gaze/registry/p001/gazenet_v4_onnx_640x480_MJPG_device_9620db6e87f50d706d3a23f3_ckpt_eecfe2c01330_1222x917.json`.
   - Verified V4 ONNX vs V4 PyTorch numerical parity (`max_abs_diff = 2.38e-7`), ruling out an ONNX export bug.
   - Continuous 2D regression failed vertically (`vertical_rmse_norm = 0.4478`, `axis_dynamic_range = [0.1382, 0.0595]`, `quadrant_accuracy = 0.5417`), so startup loaded `HORIZONTAL_ONLY` and blocked `reach3` while still rendering the raw cursor.
2. **Missing Discrete 4-Target Classifier & 4-Target Calibration for `reach3`:**
   - `reach3` relied on continuous 2D regression + `REACH_2D_BOUNDS` rectangle checks without a discrete 4-target classifier or dedicated 4-target calibration mode.
   - `scripts/run_argus.py` only snapped `focus4` (`layout_mode == "focus4"`), not `reach3`.
3. **Over-Sensitive Intra-Tile Fixation Reset (`src/iot/patient_ui.py`):**
   - `step_cursor` reset `dwell_elapsed_s` whenever the cursor moved `> 0.04` (4% of screen) even while remaining inside the same 47%×34% quadrant tile, preventing 1.5s dwell completion under natural webcam jitter.

---

## 2. Changes Implemented

- **Discrete Four-Target Gaze Pipeline ([discrete_four_target.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/discrete_four_target.py)):**
  - Implemented and benchmarked 5 lightweight classifiers on independent validation samples using the actual `REACH_2D_BOUNDS` tile centers (`(0.255, 0.410)`, `(0.745, 0.410)`, `(0.255, 0.780)`, `(0.745, 0.780)`):
    1. `independent_hv` (Independent Horizontal L/R + Vertical T/B logistic)
    2. `mahalanobis`
    3. `nearest_centroid`
    4. `logistic_l2`
    5. `geom_neural_fusion`
  - Enforces `min_per_target_accuracy >= 0.90` on all 4 tiles, outputs 4×4 confusion matrices, and rejects ambiguous / low-confidence inputs (`accepted=False`, `center_xy=None`).
- **Dedicated 4-Target Calibration (`[4]`) & Live Snapping ([run_argus.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus.py), [calibration_registry.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/calibration_registry.py), [screen_calibration.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/screen_calibration.py)):**
  - Added `[4]` Dedicated 4-Target Reach3 Calibration (randomized `REACH3_QUADRANT_TARGETS` for independent `FIT` and `VAL` passes).
  - Evaluates `compare_four_target_classifiers()` on both `[4]` and `[C]` (25-pt) calibrations on `reach3`, persists the approved classifier under the exact camera/model/checkpoint/window identity, and immediately enables `reach3` gaze selection on approval.
  - Snaps confident `reach3` predictions to `REACH3_TILE_CENTERS` and rejects ambiguous predictions.
- **Dwell Fixation Stability ([patient_ui.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/iot/patient_ui.py)):**
  - Relaxed intra-tile fixation drift reset from `0.04` to `0.12` (look-away outside the tile still cancels immediately), and updated the `reach3` footer to advertise `[4] 4-Target Cal`.

---

## 3. Independent Validation & Regression Results

| Classifier (Synthetic 7D V4+Geom Benchmark) | Overall Acc | Min Per-Target Acc | False Activation | Approved (>=90%) |
|---|---:|---:|---:|---|
| **`independent_hv` (Selected)** | **100.0%** | **100.0%** | **0.0%** | **True** |
| `mahalanobis` | 100.0% | 100.0% | 0.0% | True |
| `nearest_centroid` | 100.0% | 100.0% | 0.0% | True |
| `logistic_l2` | 97.5% | 90.0% | 0.0% | True |
| `geom_neural_fusion` | 72.5% | 40.0% | 0.0% | False (27.5% ambig rejected) |

- **P24.2 Functional Tests ([test_p24_2_gaze_interaction.py](https://github.com/lostluffyz/Argus-Reach/blob/main/tests/test_p24_2_gaze_interaction.py)):** Verified all 5 classifiers, ambiguity/low-confidence rejection, `CalibrationRegistry` persistence, all 9 patient requests (`Food`..`Family`) via 1.5s dwell + Confirm, `NEXT`/`HOME` navigation without IoT alerts, look-away & tracking-loss cancellation.
- **Full Regression Suite (`.venv/bin/python -m unittest discover -s tests -v`):** **`237 / 237` passed** (`0` failures, `0` errors, `0` skipped).
- **Physical Motor Safety:** Strictly **`STOP`**.

---

## 4. Operator Live Testing Procedure & Remaining Limitations

- **Live Human Calibration Required:** Because the existing `1222x917` profile on disk (`gazenet_v4_onnx_..._1222x917.json`) failed vertical calibration (`54.17%`), an operator must run one fresh **`[4]`** (4-Target) or **`[C]`** (25-pt) calibration inside `bash scripts/launch_argus.sh assist` to generate and save an approved discrete 4-target profile.
- **Live-human accuracy** is not claimed until the operator runs `[4]`/`[C]` and observes the reported `>= 90%` per-target validation result.
