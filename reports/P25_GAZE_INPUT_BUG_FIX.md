# ARGUS Gaze Input & Selection Bug Fix Report

## Confirmed Root Causes (Mouse vs Gaze Comparison)

1. **Mouse vs Gaze Path Divergence:** Mouse clicks in [run_argus.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus.py#L577-L580) directly invoked `ctrl.patient_ui.trigger_button(hit)`, whereas gaze passed through `AsyncGazeInferenceWorker` -> `DiscreteTargetStabilizer` -> `ctrl.step()` -> `PatientCommunicationController.step_cursor()` -> `trigger_button(hit)`.
2. **Diagnostic Overlay `AttributeError` (`F3` / `[I]`):** [run_argus.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus.py) referenced `ctrl.patient_ui.gaze_selection_allowed` instead of `ctrl.patient_ui.allow_gaze_selection`, crashing whenever the live diagnostic overlay was enabled.
3. **Hardcoded `DiscreteTargetStabilizer(max_history=3)` Override:** [run_argus.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus.py#L586) hardcoded `max_history=3` (cancelling focus after 2 rejected frames) instead of using the P25 default (`max_history=5`, `drop_frames=4`).
4. **Mouse Mode (`use_mouse`) Persisting After Calibration:** If `[M]` (mouse mode) was active before calibration, successful calibration did not set `use_mouse = False`, leaving `cursor_for_ui = mouse_xy["xy"]` and suppressing gaze input.
5. **Confirmation Target Overlap (`_reach_release_target`):** Selecting **Food** (`TOP_LEFT`) set `_reach_release_target` to the `Food` tile while placing `CONFIRM: Food` on the left half (`0.02..0.49`), blocking eye confirmation until the user looked away first. Replaced `_reach_release_target` on `pending_confirmation` with `0.70 s` rearm cooldown + fresh `1.50 s` dwell while preserving `_reach_release_target` for page navigation (`Next`/`Home`) and post-send.
6. **`BLINK_HOLD` Guard Ordering ([patient_ui.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/iot/patient_ui.py#L1440-L1458)):** `tracking_state == "TRACKING_LOST" or cursor_xy is None` ran before `tracking_state == "BLINK_HOLD"`, wiping dwell on blinks with `cursor_xy=None`.

## Verification

- `.venv/bin/python -m compileall -q src scripts tests main.py`: passed.
- `.venv/bin/python -m unittest tests/test_p25_reliability.py tests/test_p23_1_reach.py tests/test_p24_2_gaze_interaction.py tests/test_p24_3_multi_user_and_realtime.py -v`: `16/16` passed.
- Live operator test (`Food -> Eye dwell -> Eye confirmation -> Smartphone notification`): **READY FOR LIVE VALIDATION**.
