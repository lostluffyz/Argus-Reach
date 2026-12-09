# P24.3 Multi-User Calibration Report

**Date:** 2026-12-08  
**Scope:** Root-cause fix for second-user calibration failure, lightweight patient profiles, and nested-CV 4-target validation.

---

## 1. Root Causes Fixed

1. **Hardcoded `user_id="p001"` in `scripts/run_argus.py`:**
   - Startup `load_profile()` and `_save_active_screen_cal()` always used `"p001"`, causing a second user to overwrite or collide with the first user's normalization and classifier.
2. **Stale In-Memory Classifier on Failed/Rejected Calibration:**
   - When calibration was rejected or failed `< 90%` per-target accuracy, `active_discrete_classifier` was not cleared, leaving the previous user's classifier active in memory.
3. **No Profile-Switch State Reset:**
   - Switching users did not clear `pending_confirmation`, `hovered_label`, `candidate_label`, `dwell_elapsed_s`, `GazeCursorSmoother`, `FixationDetector`, or `DiscreteTargetStabilizer`.

---

## 2. Implemented Multi-User Solution

- **Lightweight Patient Profiles ([patient_profiles.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/patient_profiles.py)):**
  - Supports `p001` (Patient 1), `p002` (Patient 2), custom named profiles, and `guest` (ephemeral `TemporaryDirectory` cleaned up on exit).
  - Zero facial recognition and zero face-image retention.
  - Accessible via launcher dropdown ([run_argus_launcher.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus_launcher.py)), `--patient-profile`, and live `[U]` key inside Assist (`_switch_patient_profile()`).
- **Strict Isolation & State Reset:**
  - Switching profiles immediately blocks gaze selection, clears all in-memory calibrators/classifiers/smoothing/fixation/dwell/confirmation state (without deleting Caregiver requests), and loads the target profile's `(user_id, gaze_backend, camera_signature, checkpoint_sha256, screen_geometry, preprocessing_version)` calibration.
- **Nested-CV 4-Target Model Selection ([discrete_four_target.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/discrete_four_target.py)):**
  - `select_and_evaluate_four_target_classifiers()` selects the best classifier family via 3-fold CV **strictly inside `FIT`**, refits on `FIT`, and evaluates once on untouched held-out `VAL` (`>= 90%` per-target required, reporting `accepted_coverage` separately).
