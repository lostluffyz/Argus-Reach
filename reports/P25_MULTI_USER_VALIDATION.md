# P25 Multi-User Validation

## 1. Profile Isolation & Calibration Scoping

- Patient profiles are stored in `configs/patient_profiles.json` and isolated in `models/gaze/registry/<user_id>/` by:
  - User ID (`p001`, `p002`, ..., `guest`)
  - Camera device identity (`_device_<sha256>`)
  - Gaze model checkpoint SHA-256 (`_ckpt_<sha256>`)
  - Display geometry (`<W>x<H>`)
- Switching users (`[U]`) clears `active_screen_calibrator`, `active_discrete_classifier`, `discrete_stabilizer`, `smoother`, `fixation_det`, `layout_approvals`, and temporary patient UI state (`reset_eyes()`).
- Failed calibration clears previously active classifiers and sets `gaze_selection_allowed = False`.

## 2. Validation Status

- **Automated Multi-User Tests:** Passed (`test_p24_3_multi_user_and_realtime.py`).
- **Live Multi-Participant Testing (2+ participants):** **LIVE VALIDATION PENDING** — awaiting operator & second participant live calibration/selection runs.
