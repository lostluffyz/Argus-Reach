# ARGUS V4 integration regression results

## Host and safety

Validation used the project’s existing CPU virtual environment on x86-64 Arch Linux. The broad suite ran in a disposable local copy with the established private deployment fixtures and loopback enabled. The original trained files and calibration records were preserved. Camera checks used frames in memory and did not save recordings. Simulated tests, live startup checks and direct driver checks kept physical output **STOP**.

## Results

| Check | Actual result |
| --- | --- |
| Python and shell syntax | `.venv/bin/python -m compileall -q src scripts tests main.py` and separate `bash -n` checks for the general launcher, Intel launcher and Pi installer passed. |
| Model release integrity | **9/9** release manifest entries verified. Four required baseline files and all three V4 files verified in the authorized private archive receiver. Existing V1/Hand V2 hashes were checked. |
| ONNX external data and private packaging | Optional Pi runtime inventory included the V4 graph and sidecar. A package missing the sidecar was rejected before writes. The public allowlist contained no weights, sidecar or imported release paths. |
| Registry and CLI | Both experimental IDs verified in the registry and appeared in Assist, Eye Lab and Pi help. Legacy geometric/V1 profiles retain their roles. The native Tk camera and model selectors passed the selected stable path and V4 ID to a mocked child launcher. |
| New targeted tests | Five tests cover RGB unit scaling/order, selector and launcher routing, metadata rejection, pinned recovery, scoped calibration and strict missing-model errors. |
| Full regression | **223 passed, zero failed, zero errors and zero skipped** in 133.839 s. |
| Bounded camera startup | Logitech stable-path Eye Lab runs exited 0 for V1 ONNX, V4 ONNX and V4 PyTorch. V4 ONNX Assist with dashboard disabled exited 0. Eye Lab reported CALIBRATION REQUIRED for the uncalibrated contexts. |
| Physical camera probe | The HP and Logitech each delivered 24/24 frames in separate 640×480 MJPG samples. Metadata and absent selectors correctly exited 1. Actual physical disconnect and replug was not tested. |
| Raspberry Pi software path | V4 lightweight runtime smoke exited 0 with simulated input on x86-64. Pi installer dry run, repaired check-only with the host interpreter, and loopback diagnostics passed. Physical Pi installation or thermal/latency performance was not tested. The calibration module loaded on isolated CPython 3.12.16 after the missing annotation import was fixed. |
| Care telemetry | Both V4 backends served their active backend, CALIBRATION REQUIRED and STOP through the real loopback Care API. |
| Safety and retained functionality | `main.py` passed default and missing-input STOP. Bounded camera-free keyboard Drive and the existing simulator, safety, calibration, IoT and Hand V2 regressions ran. |
| Model benchmarking | Four CPU backends verified finite output and within-generation PyTorch/ONNX parity. The V4 max crop-path difference was approximately `2.91e-7 rad`. |

The first full run had one failure out of 223 tests because an older registry test asserted exactly seven entries. The test now checks nine entries, requires both V4 IDs to be experimental and retains its V1 selection and rollback checks.

## Implementation files

- **Model and calibration** `src/gaze/gaze_net_v4.py`, `src/gaze/v4_release.py`, `src/gaze/inference.py`, `src/gaze/model_registry.py`, `src/gaze/calibration.py`, `src/gaze/calibration_registry.py`, `src/gaze/screen_calibration.py`, `src/gaze/vision_v2.py`, `configs/gaze_model_registry.json` and `models/MODEL_MANIFEST.json`.
- **Camera and application** `src/camera/devices.py`, `src/camera/opencv_camera.py`, `src/runtime/pi_runtime.py`, `src/runtime/unified_ui.py`, `scripts/{diagnose_cameras,run_argus,run_argus_launcher,run_eye_diagnostic,run_gaze_cursor,run_patient_ui,run_hand_recognition,run_hand_simulator_live,run_multimodal,run_simulator,run_pi_deployment,test_eye_tracking}.py` and both launcher shell scripts.
- **Release and deployment** `.gitignore`, `.github/workflows/ci.yml`, `configs/pi4_deployment.json`, `scripts/{setup_models,stage_public_release,package_pi_deployment,diagnose_pi_runtime}.py` and `scripts/install_raspberry_pi.sh`.
- **Testing and documentation** `scripts/benchmark_gazenet_v4.py`, `tests/test_v4_model_and_camera.py`, the updated registry expectation in `tests/test_p12_adaptive_intelligence_and_loops.py`, the V4 reports/guide, README and project checkpoints.

## Operator work still required

- Run fresh full and horizontal calibration in each intended camera/display/model context. Verify the saved approval before selecting Focus4, Horizontal2 or Paginated9.
- Observe accuracy and dwell stability in real use, including room lighting, blink pauses, camera obstruction and recovery after disconnect. Test actual contention by closing the competing camera application before a new capture attempt.
- Run the documented Pi 4B deployment procedure on a 64-bit image and collect actual CPU, RSS, temperature, camera and end-to-end latency measurements.
- Use a phone on the intended private network to validate the browser workflow and foreground alert behavior. This report records loopback verification rather than a separate physical smartphone test.

[Camera evidence](V4_CAMERA_BUG_FIX_REPORT.md) · [Benchmark table](V4_MODEL_COMPARISON_REPORT.md) · [Test commands](../docs/V4_COMPLETE_TESTING_GUIDE.md)
