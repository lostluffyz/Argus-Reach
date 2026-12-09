# P25 Root Cause & Architecture Audit

**Date:** 2026-12-08  
**Project Root:** `.`  
**Backup Archive:** `/tmp/p25_pre_audit_backup_20261208.tar.gz` (42 MB, 1,523 entries, excluding `.venv`, `__pycache__`, `.pytest_cache`)

---

## 1. Baseline Model Checkpoints & SHA-256 Hashes

| Component | Path | SHA-256 |
|---|---|---|
| GazeNet V4 ONNX (preferred) | `models/gaze_net/v4/argus_gazenet_v4_best.onnx` | `073708f67a79d1e84fbd02438cf3b701c4cdf519e83d6305a120788f271abfe4` |
| GazeNet V1 DS-CNN ONNX | `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` | `78fe9393e6b095b815a7cfe7a72a32a1971d8c36d4238535365b66f651b7ad8f` |
| Hand V2 MLP | `models/hand_v2/hand_mlp_v2_selected.pt` | `0a899e32140b61bc49bedfebe96a96e8a05cfa7f9de3135575bec53d2e74144b` |
| MediaPipe Face Landmarker | `models/eye/face_landmarker.task` | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| MediaPipe Hand Landmarker | `models/hand/hand_landmarker.task` | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |

Existing user data and calibration profiles in `models/gaze/registry/` and `reports/` were preserved intact.

---

## 2. Confirmed Root Causes in Active Runtime (`scripts/launch_argus.sh` & `scripts/run_argus.py`)

1. **Unnecessary Modules Started by Default in `assist`** (`scripts/launch_argus.sh` line 99):
   - `assist` passed `--companion --watch` and omitted `--communication-only`.
   - As a result, `scripts/run_argus.py` initialized `MediaPipeHandLandmarker(num_hands=2)`, PyTorch `HandGestureClassifier`, `ARGUSWatchMonitor` (stepping every 0.2 s with SQLite/store updates), and `VirtualCompanionController` in the patient communication loop.
2. **Per-Frame Identity & Window Geometry Polling + Unsynchronized Calibration Clear** (`scripts/run_argus.py` lines 974–985):
   - Whenever `"_device_" in cam_sig` (always true for persistent `/dev/v4l/by-id/...` Logitech C930e capture), every single frame executed `capture_signature(...)` and `query_active_window_size(...)`.
   - Any transient mismatch between `current_geom` and `scr_geom` wiped `active_screen_calibrator = None` and `layout_approvals.clear()` without clearing `active_discrete_classifier` or resetting fixation/dwell/patient UI approval state.
3. **Async Observation Staleness Treated as Camera Frame Loss** (`scripts/run_argus.py` lines 936–969):
   - When `AsyncGazeInferenceWorker.get_latest(max_age_s=0.35)` returned `None` (during startup or any inference cycle > 350 ms), `frame` was left `None`, triggering lines 961–969 (`last_track_state = "TRACKING_LOST"`, resetting `smoother`, `discrete_stabilizer`, and `fixation_det`).
4. **Dwell Reset on Single Ambiguous/Rejected Discrete Frame** (`scripts/run_argus.py` lines 1476–1488, `src/iot/patient_ui.py` line 1423):
   - When `DiscreteTargetStabilizer.update(d_pred)` returned `None`, `last_cursor_xy` was set to `None` with `last_track_state = "ACTIVE"`. `PatientCommunicationUI.step_cursor` immediately cleared `hovered_label` and `dwell_elapsed_s = 0.0` whenever `cursor_xy is None`.
5. **Four-Target Calibration (`[4]`) Validation Target Mismatch (Fixed in P24.4 Pre-Audit)** (`scripts/run_argus.py` lines 1125–1128):
   - `cal_four_target_mode` previously used `INDEPENDENT_VALIDATION_TARGETS` instead of `REACH3_QUADRANT_TARGETS`, which produced 0 matching samples in `base_xy` during `[4]` calibration.
6. **Synchronous vs Asynchronous Diagnostic Comparison**:
   - Added `--sync-gaze` to `scripts/run_argus.py` to disable `AsyncGazeInferenceWorker` cleanly for controlled comparison.
