# NRL_ARGUS P12 Runtime Regression & Recovery Report

## 1. Root-Cause Bugs Identified & Resolved

| Issue | Location | Root Cause | Fix Implemented | Verification |
|---|---|---|---|---|
| Eye Lab live camera crash | [run_eye_diagnostic.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_eye_diagnostic.py#L349) | Called `camera.read_frame()`, which does not exist on `CameraSource`/`OpenCVCamera` (`read()` is canonical) | Replaced with `camera.read()` and added injectable `camera`/`face_landmarker` parameters | `test_eye_lab_frame_loop_with_injectable_camera_and_both_backends` |
| Eye Lab `EAR=0.000` bug | [run_eye_diagnostic.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_eye_diagnostic.py#L192-L193) | Read non-existent `eye_geom.avg_ear` instead of `EyeGeometryFeatures.mean_ear` | Changed to `getattr(eye_geom, "mean_ear", None)` | Verified in `render_eye_diagnostic_canvas` test |
| Pi runtime frozen cursor bug | [pi_runtime.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/runtime/pi_runtime.py#L349-L361) | Checked `eye_metrics.state.value == "OPEN"` (actual enum value is lowercase `"open"`), permanently forcing `BLINK_HOLD`; also used inverted horizontal yaw sign | Fixed to `eye_metrics.state == EyeState.OPEN` and `0.5 + yaw_rad / 0.16` | `test_temporal_7_metrics_hybrid_gaze_probe_and_pi_runtime_eye_open_fix` (`cursor_state == "ACTIVE"`) |
| Launcher ↔ `run_argus.py` CLI mismatch | [argus_launcher.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/argus_launcher.py), [run_argus.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus.py) | `assist` mode passed `--mode communication` (unsupported by `run_argus.py`) and consumed `--headless` without forwarding | Added `--mode {communication,mobility,diagnostics}` to `run_argus.py` and forwarded `--headless` in `argus_launcher.py` | Verified via `argus_launcher.py assist --headless --no-camera --demo --max-frames 3` |
| 5-calibrator metric lookup & `run_gaze_cursor.py` fallback flag | [run_argus.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus.py), [run_eye_diagnostic.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_eye_diagnostic.py), [run_gaze_cursor.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_gaze_cursor.py) | Only checked 3 of 5 calibrator metric keys (`robust_regression`/`residual_personalization` fell back to `learned_metrics`); `run_gaze_cursor.py` set `fallback_mode = True` even when `<90%` | Read `comp["best_metrics"]`; set `fallback_mode = q_ok` | Verified across unit & integration suite |
| Stage B GazeNet default resolution | [inference.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/inference.py#L48-L55) | `gazenet_ds_cnn` defaulted to 300-sample `argus_gazenet_ds_cnn_exp.pt` instead of Stage B `14,997`-sample checkpoint | Preferred `DEFAULT_STAGE_B_GAZENET_PATH` with fallback to `DEFAULT_EXP_GAZENET_PATH` | Verified `epoch=11`, `5.3556°` val loaded cleanly |
| Silent neural-to-geometric switching | [inference.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/inference.py), [model_registry.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/model_registry.py) | Missing landmarks/checkpoints silently emitted `geometric` predictions when fallback wasn't explicitly disabled on CLI | Added strict `allow_geometric_fallback=False` per-frame refusal + CLI `--allow-geometric-fallback` opt-in | `test_no_silent_neural_to_geometric_fallback` |
| `run_patient_ui.py` resize & backend parity | [run_patient_ui.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_patient_ui.py) | Limited `--gaze-backend` to 3 choices, skipped `cv2.getWindowImageRect`, omitted `is_diagnostic_mouse` | Updated to `SUPPORTED_GAZE_BACKENDS`, `getWindowImageRect`, and `is_diagnostic_mouse=(not use_gaze)` | `test_remaining_major_launch_scripts_frame_loops` |
| P11 test API drift | [test_p11_platform_suite.py](https://github.com/lostluffyz/Argus-Reach/blob/main/tests/test_p11_platform_suite.py) | Tested non-existent `EyeState.BLINK` and `TemporalSequenceRecorder.record_step`/`flush` | Updated to `EyeState.CLOSED`, `consent_granted`, `append()`, `flush_jsonl()` | All P11 tests pass |

## 2. Injectable-Camera Frame-Loop Coverage
Every major launch script now has automated frame-processing loop regression tests using real `OpenCVCamera(capture_factory=...)` fixtures (which expose `read()`, not `read_frame()`, and inject `CameraStatus.READ_FAILED` faults):
- `scripts/run_eye_diagnostic.py` (`geometric` + `gazenet_ds_cnn` Stage B)
- `scripts/run_argus.py` (`communication` + `mobility` with `LatestFrameSlot`)
- `scripts/run_hand_simulator_live.py` (`--mode ai` + `READ_FAILED`)
- `scripts/collect_personalized_gaze.py`
- `scripts/run_hand_recognition.py`
- `scripts/run_simulator.py` (`--mode ai`)
- `scripts/run_gaze_cursor.py` (`gazenet_ds_cnn`)
- `scripts/run_patient_ui.py`
- `scripts/test_eye_tracking.py`
- `scripts/run_multimodal.py`
- `scripts/run_pi_deployment.py` (`LatestFrameSlot`)
