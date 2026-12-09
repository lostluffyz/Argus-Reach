# P25 Eye Interaction Validation

## 1. Confirmed Root Causes Fixed

1. **`BLINK_HOLD` Unreachable Guard (`src/iot/patient_ui.py`):** `tracking_state == "TRACKING_LOST" or cursor_xy is None` executed before `tracking_state == "BLINK_HOLD"`, wiping dwell whenever a natural blink produced `cursor_xy=None`. Moved `BLINK_HOLD` check first.
2. **Async Observation Staleness vs Camera Loss (`scripts/run_argus.py`):** Separated camera frame polling from `AsyncGazeInferenceWorker.get_latest(max_age_s=0.35)` so stale gaze observations never accumulate dwell while camera health stays accurate.
3. **Transient Ambiguity Dwell Reset (`src/gaze/discrete_four_target.py`):** Updated default `DiscreteTargetStabilizer(max_history=5)` with `drop_frames = max(2, max_history - 1)` so a single rejected frame does not drop focus, while 4 consecutive ambiguous frames cancel promptly.
4. **Classifier Confidence Propagation (`scripts/run_argus.py`):** Passed `max(eye_geom_conf, d4_pred.confidence)` when `active_discrete_classifier` accepts a prediction.
5. **Transient Geometry Invalidation (`scripts/run_argus.py`):** Required 2 consecutive >8 px mismatches before invalidating calibration, and cleared `active_discrete_classifier`, `active_screen_calibrator`, `layout_approvals`, and dwell/fixation state together.
6. **Calibration Duplicate-Frame Rejection & Post-Cal Reset (`scripts/run_argus.py`):** Enforced `frame_id` uniqueness + `duplicate_eps=1e-6`, reset temporary tracking state, returned to Page 0, and displayed `GAZE READY` on approval.
7. **Deterministic State Machine (`src/iot/patient_ui.py`):** Added `selection_state` (`IDLE`, `FOCUSED`, `DWELLING`, `CONFIRMING`, `SENDING`, `SENT`, `PAUSED`).

## 2. Validation Status

- **Automated Regression Suite:** Verified (see `tests/test_p25_reliability.py`, `tests/test_p24_2_gaze_interaction.py`, `tests/test_p23_1_reach.py`).
- **Live Human Operator Testing:** **LIVE VALIDATION PENDING** — awaiting operator completion of `[4]` calibration, Page 1–3 dwell selection, and eye-only confirmation in `bash scripts/launch_argus.sh assist`.
