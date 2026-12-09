# P24.4 Live Gaze Root Cause Report

**Date:** 2026-12-08  
**Scope:** Audit of P24.3 async integration and live `reach3` calibration-to-selection pipeline.

---

## 1. Confirmed Root Cause of Persistent `"GAZE BLOCKED"` After `[4]` Calibration

1. **Validation Target Filter Mismatch (`scripts/run_argus.py` lines 1125–1128):**
   - `[4]` Dedicated 4-Target Calibration collected `VAL` samples at `REACH3_QUADRANT_TARGETS` (`(0.255, 0.410)`, `(0.745, 0.410)`, `(0.255, 0.780)`, `(0.745, 0.780)`).
   - However, calibration completion filtered `val_xy` against `INDEPENDENT_VALIDATION_TARGETS` (`(0.22, 0.28)`, `(0.78, 0.28)`, `(0.22, 0.72)`, `(0.78, 0.72)`).
   - Because none of the `REACH3_QUADRANT_TARGETS` matched `INDEPENDENT_VALIDATION_TARGETS`, `base_xy` and `base_yaw_pitch` became empty `(0, 2)` / `(0, 7)` arrays, preventing `select_and_evaluate_four_target_classifiers()` from approving `reach3`!
2. **Fix Applied:**
   - Updated `initial_targets` selection in [run_argus.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus.py#L1125-L1132) to use `REACH3_QUADRANT_TARGETS` when `cal_four_target_mode` is active.
   - Added a live **`F3` / `[I]`** diagnostic overlay displaying all 15 pipeline fields (face detection, eye visibility, raw yaw/pitch, geometric iris X/Y, calibrated X/Y, active profile, calibration ID, discrete classifier status, predicted target, confidence, accepted/rejected status, rejection reason, prediction age, layout approval, and dwell elapsed time).

---

## 2. P24.3 Async Integration Audit

- **`AsyncGazeInferenceWorker` ([async_gaze.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/runtime/async_gaze.py)):** Verified monotonic `frame_id` deduplication (`frame.frame_id == self._last_frame_id`), `timestamp_s` freshness gating (`max_age_s=0.35s`), `eye_ready_now` gating in `run_argus.py` (`obs_now.timestamp_s != last_obs_ts`) so calibration and `DiscreteTargetStabilizer` only consume distinct inference observations, and `include_geom_with_neural=True` feature ordering consistency.
- **Pending Operator Validation:** Live-human `[4]` calibration, per-target focus check, and same-session V1 vs V4 vs Geometric comparison (`scripts/compare_gaze_backends_live.py`) require interactive operator participation.
