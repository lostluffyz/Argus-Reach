# Session Checkpoint — NRL_ARGUS

## 2026-12-09 — Complete Repository Audit & Eye-Selection Recovery (`246/246` Tests Green; Live Operator Validation Pending)

- **Backup & Model Integrity:** Created `/tmp/argus_pre_p26_audit_backup_20261209.tar.gz` (30 MB, 849 entries). Verified `9/9` models via `scripts/setup_models.py --check --strict`; Hand V2 (`0a899e32...`), DS-CNN ONNX (`78fe9393...`), and GazeNet V4 ONNX (`073708f6...`) untouched.
- **Root-Cause Fixes Applied:**
  - `src/iot/patient_ui.py`: Advanced `_reach_departure_s` during `TRACKING_LOST` / `cursor_xy=None` / off-screen in `step_cursor` so looking away briefly (`>=0.12s`) cleanly releases `_reach_release_target` before `CONFIRM: Food`.
  - `scripts/run_argus.py`: Added `discrete_four_target_dict=d4_dict` persistence and post-calibration state/cursor/page reset to the `continuous_2d_approved` branch.
  - `scripts/run_argus_launcher.py`: Aligned GUI `assist` card with `bash scripts/launch_argus.sh assist` (`--communication-only`, `--calib-points 16`, no `--companion`/`--watch`).
  - `scripts/run_eye_diagnostic.py`: Set `--calib-points` default to `16`.
  - `tests/test_p24_optimizations.py` & `tests/test_p25_reliability.py`: Updated `16`-point / `--communication-only` assertions and added `test_reach3_look_away_releases_confirmation_overlap_and_dispatches_once`.
- **Verification (Observed After Final Edit):**
  - `compileall`, `bash -n scripts/launch_argus.sh scripts/launch_intel_demo.sh`, `setup_models.py --check --strict` (`9/9`), and `.venv/bin/python -m unittest discover -s tests -q` -> **`246 / 246` passed in `147.690s`**.
- **Deliverables Generated:** `reports/ARGUS_COMPLETE_REPOSITORY_AUDIT.md`, `reports/ARGUS_FINAL_ENGINEERING_VALIDATION.md`, `docs/ARGUS_FINAL_QUICKSTART.md`.
- **Status:** **`LIVE VALIDATION PENDING`** — ready for operator live webcam walkthrough of `bash scripts/launch_argus.sh assist` (`[4]` or `[C]` -> `Food` -> `Confirm` -> Smartphone notification) and `bash scripts/launch_argus.sh drive`. Physical motor output strictly **`STOP`**.

## 2026-12-08 — P25 Final Functionality, Real-Time Optimization & Reliability (Live Operator Validation Pending)

- **Audit & Backup:** Verified backup created at `/tmp/p25_pre_audit_backup_20261208.tar.gz` (42 MB, 1,523 entries); baseline SHA-256 hashes recorded in `reports/P25_ROOT_CAUSE_AUDIT.md`.
- **Architecture Simplification:** `bash scripts/launch_argus.sh assist` now runs with `--communication-only` and without `--watch` / `--companion` (preserving Watch & Companion in `gui`); `drive` remains isolated from Gaze/Face models.
- **Real-Time Optimization:** Rate-limited camera/window identity checks (`0.5 s`) and RSS checks (`0.5 s`), cached window geometry, and paced the GUI loop (~60 Hz) in `scripts/run_argus.py`. Measured Logitech C930e (`640x480 MJPG`): `30.1 FPS` capture, `26.7 Hz` unique gaze updates (`threads=2`), `46.4 / 63.4 ms` median/p95 observation age.
- **Eye Control, Calibration & IoT Fixes:** Fixed `BLINK_HOLD` unreachable guard in `src/iot/patient_ui.py`, separated stale async gaze observation handling from camera health in `scripts/run_argus.py`, increased `DiscreteTargetStabilizer` transient-ambiguity tolerance (`max_history=5`), enforced `frame_id` + `duplicate_eps=1e-6` duplicate-frame rejection in calibration, added post-calibration reset + Page 0 return + `GAZE READY`, and added deterministic `selection_state`. Measured 9-request Care IoT HTTP end-to-end latency: `3.39 ms` median, `23.66 ms` max.
- **Hand & Simulator:** Benchmarked `MotionV4` (`0.056 ms`/step) vs V2-only (`0.151 ms`/step) with immediate `STOP` / latched E-STOP; included `motion_v4.step` duration in `infer_ms` in `scripts/run_hand_simulator_live.py`.
- **Reports Added:** `reports/P25_ROOT_CAUSE_AUDIT.md`, `reports/P25_REALTIME_PERFORMANCE.md`, `reports/P25_BEFORE_AFTER_BENCHMARKS.md`, `reports/P25_EYE_INTERACTION_VALIDATION.md`, `reports/P25_MULTI_USER_VALIDATION.md`, `reports/P25_HAND_GESTURE_VALIDATION.md`, `reports/P25_IOT_END_TO_END_VALIDATION.md`, `reports/P25_FINAL_READINESS_REPORT.md`.
- **Status:** Automated tests & hardware-in-loop benchmarks verified; **LIVE VALIDATION PENDING** operator walkthrough of Assist & Drive. Physical motor output strictly **`STOP`**.

## 2026-12-08 — P24.3 Real-Time Optimization & Multi-User Gaze Reliability Complete (`240/240` Tests Green)

- **Real-Time Optimization:** Added `AsyncGazeInferenceWorker` ([async_gaze.py](file:///home/dipesh/Documents/Dipesh/NRL_Project/src/runtime/async_gaze.py)) with `LatestFrameSlot`, stale prediction rejection (`max_age_s=0.35s`), mode-specific inference suspension, decoupled 58.82 FPS UI rendering (`1.388 ms` median, `1.804 ms` p95), and `DiscreteTargetStabilizer` in [run_argus.py](file:///home/dipesh/Documents/Dipesh/NRL_Project/scripts/run_argus.py).
- **Multi-User Profiles & Calibration Isolation:** Added [patient_profiles.py](file:///home/dipesh/Documents/Dipesh/NRL_Project/src/gaze/patient_profiles.py) (`p001`, `p002`, `guest` temp cleanup), launcher profile selector ([run_argus_launcher.py](file:///home/dipesh/Documents/Dipesh/NRL_Project/scripts/run_argus_launcher.py)), live `[U]` profile switching with full state/classifier reset, and nested-CV 4-target model selection (`select_and_evaluate_four_target_classifiers`) in [discrete_four_target.py](file:///home/dipesh/Documents/Dipesh/NRL_Project/src/gaze/discrete_four_target.py).
- **Measured Live C930e Pipeline:** `29.96 FPS` capture (`640x480 MJPG`), `33.23 Hz` async gaze inference, `58.82 FPS` decoupled UI render.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` -> **`240 / 240` passed**; physical motor output strictly **`STOP`**.
- **Reports Added:** `reports/P24_3_PERFORMANCE_BASELINE.md`, `reports/P24_3_REALTIME_OPTIMIZATION.md`, `reports/P24_3_MULTI_USER_CALIBRATION.md`, `reports/P24_3_BEFORE_AFTER_BENCHMARKS.md`, `reports/P24_3_FINAL_VALIDATION.md`.

## 2026-12-08 — P23.1 Recovery & P24 Final Engineering Complete (`232/232` Tests Green)

- **Recovered & Completed P23.1:** Audited interrupted Codex CLI changes (`reports/P23_1_CODEX_RECOVERY_AUDIT.md`), preserved all 46 modified/untracked files, fixed `scripts/launch_argus.sh` (`--camera-consent` prompt/pass-through for `assist`, `gazenet_v4_onnx` default for `eye-lab`, `--motion-v4` on `drive`), updated `scripts/run_p20_platform.py` `gaze_primary` to `gazenet_v4_onnx`, and added Brief 4-step seizure first-aid checklist + clinician disclaimer to `POSSIBLE_SEIZURE` alerts in `src/iot/web/care.js`.
- **P24 Optimizations Implemented:**
  - **P24-A Real-Time:** Added 6-entry static-base LRU UI cache in `src/iot/patient_ui.py` (`1200x900` render `20.90 ms -> 1.63 ms` p95, `800x480` `9.22 ms -> 1.05 ms` p95) and wired `LatestFrameSlot` non-blocking capture into `scripts/run_hand_simulator_live.py` and `scripts/run_eye_diagnostic.py`.
  - **P24-B V4 Gaze:** Added `OneEuroConfidenceGazeFilter` (`69.02%` jitter reduction, `40.0 ms` saccade delay, `1.67%` overshoot, `0.0088` low-conf drift) and integrated it into `GazeCursorSmoother` (`src/gaze/screen_calibration.py`).
  - **P24-C Hand Motion:** Benchmarked Hand V2 vs `ARGUSMotionV4Hybrid` (`0.67%` false movement rate, `100.0%` stop safety rate on `p001` `s05`/`s06`) and enabled `--motion-v4` on `drive` in `scripts/launch_argus.sh` and `scripts/run_argus_launcher.py`.
- **Verification Results (Observed After Final Code Edit):**
  - `compileall`, `bash -n`, `node --check`, `scripts/setup_models.py --check` (`9/9` verified) -> clean.
  - `.venv/bin/python -m unittest discover -s tests -v` -> **`232 / 232` passed in `122.073s`** (`0` failures, `0` errors, `0` skipped).
  - Browser E2E (`bash /tmp/argus-p23-browser/run.sh`) -> **PASS** (`0` runtime errors, 390/1280px).
  - Real-time endurance (`scripts/run_realtime_endurance_test.py --mode 60s`) -> **PASS** (`60.114s`, `600` steps, `0` errors, `0` unexpected moves, RSS `271.23 -> 273.63 MB`, physical output `STOP`).
- **Reports & Guides Added:** `reports/P23_1_*.md`, `reports/P24_*.md`, `docs/P23_1_COMPLETE_TESTING_GUIDE.md`, `docs/P24_FINAL_APPLICATION_GUIDE.md`.
- **Hardware Safety Status:** Physical motor output strictly **`STOP`**.

## 2026-12-08 — Experimental GazeNet V4 and camera selection verified

- V4 ONNX and PyTorch use the verified private release and the trainer’s RGB unit scaling. V1 DS-CNN remains the normal neural default. The ONNX graph and sidecar are verified together.
- Stable capture paths, capture capability diagnostics and a launcher camera selector are integrated. V4, V1 and Assist opened the Logitech stable path in bounded live tests. HP and Logitech capture were verified independently.
- Camera/backend/screen calibration scopes and existing layout approvals remain enforced. The full isolated suite passed 223 tests. Physical motor output remained STOP.
- See `docs/V4_COMPLETE_TESTING_GUIDE.md` and the four V4 reports. Physical Pi testing and operator calibration remain pending.

## 2026-12-08 — ARGUS UI/UX frontend milestone

- The Tk launcher, OpenCV applications and ARGUS Care share the supplied ARGUS brand. Care prioritizes requests and alerts and supports keyboard navigation, labelled forms, status feedback and reduced motion.
- Tested native compact layouts and simulated STOP/E-STOP screens, browser layouts from 320 to 1280 px and loopback care workflows. The isolated regression suite passed 218 tests. Physical output remained STOP.
- The implementation report and synthetic captures are in `ARGUS_UI_UX_REDESIGN_REPORT.md` and `reports/argus_ui_screenshots/`. Physical Pi and representative operator accessibility checks remain pending.

## 2026-12-08T17:50+05:30 — Milestone P22 Complete (Public GitHub Release Engineering & Raspberry Pi 4B Deployment Prep)

- **Current Milestone:** **P22 Release Staging & Verification Complete (`PUBLIC_RELEASE_BLOCKED` pending only owner top-level `LICENSE` file selection; all technical/privacy/clean-staging gates passed).**
- **Release Engineering Implemented:**
  - Data classification, security & license governance: `.gitignore`, `.gitattributes`, `.env.example`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md` (`v0.1.0-alpha`), `THIRD_PARTY_NOTICES.md`, `docs/DATASET_LICENSES.md`, `docs/MODEL_LICENSES.md`, `docs/LICENSE_DECISION.md`.
  - Portable CWD-independent path resolution (`src/runtime/paths.py`) wired across registries, model/config loaders, and runners; removed hardcoded `/home/dipesh` path in `scripts/run_gazenet_cpu_experiment.py`.
  - SHA-256 model provisioning (`models/MODEL_MANIFEST.json`, `scripts/setup_models.py` with `--check`, `--download` for Apache-2.0 MediaPipe `.task` files, `--export-bundle`, safe `--from-archive` / `--from-dir`).
  - Raspberry Pi tooling & profiles: added `pi4_communication_only` to `configs/argus_reach_profiles.json`, hardened `requirements_pi.txt`, upgraded idempotent `scripts/install_raspberry_pi.sh` (`--dry-run`, `--check-only`, `--yes`, `--repair`), portable `scripts/launch_argus.sh`, `scripts/diagnose_pi_runtime.py`, and `scripts/benchmark_pi_performance.py`.
  - Public documentation & CI: updated `README.md`, `docs/QUICKSTART.md`, `docs/RASPBERRY_PI_INSTALLATION.md`, `docs/COMMAND_REFERENCE.md`, `docs/GITHUB_PUBLISHING_GUIDE.md`, and `.github/workflows/ci.yml`.
  - Clean release staging & P22 reports: `scripts/stage_public_release.py`, `reports/P22_RELEASE_MANIFEST.json`, `reports/P22_PRE_RELEASE_AUDIT.md`, `reports/P22_PUBLIC_DATA_CLASSIFICATION.md`, `reports/P22_ARM64_DEPENDENCY_REPORT.md`, `reports/P22_CLEAN_RELEASE_VALIDATION.md`, `reports/P22_GITHUB_RELEASE_READINESS_REPORT.md`, plus `tests/test_p22_release_engineering.py`.
- **Hardware Safety Status:** Physical motor output strictly **`STOP`**; `argus_gazenet_best.onnx` & `hand_mlp_v2_selected.pt` untouched.
- **Pending Owner/Hardware Actions:** Add chosen `LICENSE` file, review `/tmp/NRL-ARGUS-v0.1.0-alpha-staging`, push GitHub repo `NRL-ARGUS`, and run first-boot install + benchmark on physical Raspberry Pi 4B (`aarch64`).

## 2026-12-08T18:15+05:30 — Milestone P21.1 Complete (Live Usability, Calibration Gating, Dashboard Layout & Companion Fixes)

- **Current Milestone:** **P21.1 Complete (`211 / 211` automated tests passing).**
- **Fixes Applied:**
  - Enforced layout-specific calibration approval in [src/gaze/screen_calibration.py](file:///home/dipesh/Documents/Dipesh/NRL_Project/src/gaze/screen_calibration.py) and [scripts/run_argus.py](file:///home/dipesh/Documents/Dipesh/NRL_Project/scripts/run_argus.py): `DISCRETE_4_QUADRANT` unlocks `focus4` only (never `paginated9`), `evaluate_paginated9_reliability()` validates 3-col + nav geometry, `HORIZONTAL_2` unlocks via `>=90%` horizontal accuracy with all 9 canonical requests + `Rest Eyes` across `HORIZONTAL_PAGES`, and `<12`-cluster Ridge regularization prevents vertical overfitting.
  - Upgraded Fullscreen Calibration Wizard (`render_calibration_target_overlay`, `render_calibration_summary_overlay`, `select_weak_region_recalibration_targets`) with settle/capture phases, lighting/head guidance, per-region error tiles, and `[T]` targeted weak-region recalibration.
  - Eliminated patient UI header/warning banner overlap (`top_inset_px`, Band-2 `warning_banner_text`, `_fit_text_to_width`, visible `HOLD XX%` dwell bars).
  - Repaired `VirtualCompanionController` empty-baseline first-request bug (`__NONE__` sentinel), added `CONNECTING` state, automatic reconnect, `401` token guidance, animated eyes, clickable/hotkey `SIMULATED DEMO` controls, and updated local Assist+Companion launch configuration.
- **Verification Results (Observed After Final Code Edit):**
  - `.venv/bin/python -m compileall -q src scripts tests main.py` -> clean; `bash -n scripts/launch_argus.sh scripts/launch_intel_demo.sh` -> clean.
  - `.venv/bin/python -m unittest discover -s tests -v` -> **`211 / 211` passed in `118.228s`** (`0` failures, `0` errors, `0` skipped), including `tests/test_p21_1_live_integration.py` (real injectable `run_argus` loop + E2E dwell -> Confirm/Cancel -> Care -> Companion).
- **Deliverables Added:** `reports/P21_1_LIVE_BUG_FIX_REPORT.md`, `reports/P21_1_GAZE_SELECTION_VALIDATION.md`, `reports/P21_1_COMPANION_INTEGRATION_REPORT.md`, `docs/P21_1_LIVE_APPLICATION_GUIDE.md`, `docs/GAZENET_V4_COLAB_QUICKSTART.md`.
- **Hardware Safety Status:** Physical motor output strictly **`STOP`**.

## 2026-12-08T17:55+05:30 — Milestone P21 Complete (Live Validation, Integration Fixes & Readiness)

- **Current Milestone:** **P21 Complete (`206 / 206` automated tests passing).**
- **Integration & Usability Fixes Applied:**
  - Wired `configs/argus_reach_profiles.json` loader (`ReachDeploymentProfile`, `list_reach_profiles()`, `load_reach_profile()` in `src/runtime/pi_runtime.py`) into `scripts/run_argus.py --reach-profile` and `scripts/argus_launcher.py`.
  - Fixed live `[L]` layout cycling in `scripts/run_argus.py` (`cycle_layout_mode(include_experimental=True)`) so `paginated9` (all 9 requests) is reachable without passing CLI flags while preserving P13 default cycling and `--intel-demo` `focus4 <-> horizontal2` behavior.
  - Fixed `POST /api/patient/resume_rest` synchronization via `rest_eyes_resume_seq` (`src/iot/protocol.py`, `src/iot/patient_ui.py`) for both in-process and HTTP polling modes.
  - Wired `VirtualCompanionController` state sync, `update_camera_health(...)`, `ArgusLinkMQTTBridge` (`MQTTBrokerConfig(broker_host=..., broker_port=...)`), and remote `_remote_safety_locked` propagation (`src/runtime/app_state.py`) into `scripts/run_argus.py`; added `--auth-token` to `scripts/run_companion.py`; added `POST /api/watch` to `src/iot/dashboard.py`.
  - Fixed top navigation bar HUD overlap (`top_inset_px` in `src/runtime/unified_ui.py` & `src/iot/patient_ui.py`), added prominent `EYE TRACKING LOST` and `CAREGIVER REPLY` toast overlays, and fixed `800x480` Rest Eyes text centering.
  - Implemented frame-level `RecordedMotionWatchBackend` + `evaluate_recorded_video_watch()` (`src/reach/watch.py`, `scripts/run_watch_replay.py --video --annotations --dashboard-url`), optional Tkinter GUI launcher (`scripts/run_argus_launcher.py`), and monotonic wall-clock endurance runner (`scripts/run_realtime_endurance_test.py`).
- **Verification Results:**
  - `.venv/bin/python -m compileall -q src scripts tests main.py` -> clean; `bash -n scripts/launch_argus.sh scripts/launch_intel_demo.sh` -> clean; `node --check` Care V3 JS -> clean.
  - `.venv/bin/python -m unittest discover -s tests -v` -> **`206 / 206` passed in `123.976s`** (`0` failures, `0` errors, `0` skipped).
  - Real-time endurance (`--mode 60s`): **`60.121s`** elapsed, `600` steps, `0` errors, `0` unexpected movements, RSS `271.21 -> 273.42 MB` (`5m`/`30m` modes ready for standalone execution).
  - AI Benchmark (CPU `2t`): DS-CNN ONNX mean **`1.6389 ms`** (`p95=1.9121 ms`), Hand V2 model-only **`0.1082 ms`** (`1.3076 ms` w/ 104D extraction), `431.95 MB` peak RSS.
  - Colab V4 zip (`751225f9...`, `37` cells / `18` code) passed `--smoke-test`; Pi bundle (`116` files, `12.805 MB`) passed `verify_pi_bundle_completeness()`.
- **Reports & Guides Written:** `reports/P21_*.md` (6 reports), `docs/P21_COMPLETE_LIVE_TESTING_GUIDE.md`, `docs/P22_GAZENET_V4_COLAB_EXECUTION_GUIDE.md`, `docs/P25_RASPBERRY_PI_FIRST_BOOT_GUIDE.md`.
- **Hardware Safety Status:** Physical motor output strictly **`STOP`**.
- **Next Exact Action:** User execution of `--mode 30m` endurance test if desired, live human calibration & smartphone LAN rehearsal, Colab GPU V4 training, and physical Raspberry Pi 4B / ESP32 hardware tests.

## 2026-12-08T17:10+05:30 — Milestone P20 Complete (Full ARGUS Reach Autonomous Session Complete)

- **Current Milestone:** **P15-R through P20 Complete (`198 / 198` automated tests passing).**
- **Verification Results:**
  - `.venv/bin/python -m compileall -q src scripts tests main.py` -> clean.
  - `bash -n scripts/launch_intel_demo.sh` & `bash -n scripts/launch_argus.sh` -> clean.
  - `.venv/bin/python -m unittest discover -s tests -v` -> **`198 / 198` passed in `113.433s`** (`0` failures, `0` errors, `0` skipped).
  - `scripts/run_p20_platform.py health` / `demo` (`5/5` scenarios) / `stress --iterations 500` (`0` unintended movements, `+0.12 MB` RSS) -> passed.
- **Session Report & Remaining Gates:** `reports/ARGUS_REACH_AUTONOMOUS_DEVELOPMENT_SESSION_REPORT.md`, `reports/ARGUS_REACH_MASTER_VALIDATION_REPORT.md`, `reports/ARGUS_REACH_PERFORMANCE_REPORT.md`, `reports/ARGUS_REACH_REMAINING_WORK.md`.
- **Hardware Safety Status:** Physical motor output strictly **`STOP`** (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`).
- **Next Exact Action:** User live webcam calibration (`bash scripts/launch_argus.sh eye-lab`), smartphone LAN rehearsal (`bash scripts/launch_argus.sh assist`), Colab V4 GPU training (`exports/ARGUS_GazeNet_V4_Colab.zip`), and Raspberry Pi 4B physical deployment (`scripts/package_pi_deployment.py`).

## 2026-12-08T16:58+05:30 — Milestone P19 Complete (ARGUS Link, MQTT, ESP32 & Pi Packaging)

- **Current Milestone:** **P19 Complete -> Starting Milestone P20 (Unified Platform Integration & Validation).**
- **Files Created/Updated:** `src/reach/mqtt_transport.py` (`find_forbidden_keys_recursive`, `sequence_number`, `expires_at_s`, topic prefix ACL guard), `src/hardware/esp32_protocol.py` (`ESP32SensorTelemetry` obstacle/drop/battery overrides, duplicate/out-of-order `seq` & stale packet rejection in `MockESP32SerialDevice`), `configs/argus_reach_profiles.json` (all 9 desktop/Pi/companion profiles), `scripts/package_pi_deployment.py` (`verify_pi_bundle_completeness()`), `scripts/run_p19_edge_benchmark.py`, `tests/test_p19_link_and_edge.py`, plus all 8 P19 reports/docs (`reports/P19_*.md`, `docs/ARGUS_LINK_ARCHITECTURE.md`, `docs/ARGUS_RASPBERRY_PI_DEPLOYMENT.md`, `docs/ARGUS_ESP32_INTEGRATION.md`, `docs/ARGUS_HARDWARE_BENCH_TEST_PLAN.md`).
- **Verification Results:** `compileall` clean; `tests.test_p19_link_and_edge` + `tests.test_p14_advanced_suite` (`11 / 11` passed in `8.944s`); `tests.test_p13_1_hw_iot_and_quant` + `tests.test_simulator_iot_and_esp32` (`8 / 8` passed); Ryzen 5 thread sweep (`1/2/4` threads) recorded (`1.569 ms` DS-CNN ONNX @ 2t, `0.0986 ms` Hand V2, `328.79 MB` RSS).
- **Hardware Safety Status:** Physical motor output strictly **`STOP`**.
- **Next Exact Action:** Implement Milestone P20 (`scripts/run_p20_platform.py`, `scripts/launch_argus.sh`, `tests/test_p20_platform_e2e.py`, master architecture/catalog/manual/validation/session reports, full regression run).

## 2026-12-08T16:48+05:30 — Milestone P18 Complete (ARGUS Companion)

- **Current Milestone:** **P18 Complete -> Starting Milestone P19 (ARGUS Link, MQTT, ESP32 & Pi Packaging).**
- **Files Created/Updated:** `src/reach/companion.py` (`CompanionExpression` 10 states, `handle_event`, `sync_from_store_snapshot`, `MultiCameraWatchFusion`, `render_companion_window`, `ESP32CompanionContract`), `scripts/run_companion.py`, `tests/test_p18_companion.py`, `reports/P18_COMPANION_IMPLEMENTATION_REPORT.md`, `reports/P18_COMPANION_EVENT_VALIDATION.md`, `docs/ARGUS_COMPANION_USER_GUIDE.md`, `docs/ARGUS_COMPANION_HARDWARE_DESIGN.md`.
- **Verification Results:** `compileall` clean; `tests.test_p18_companion` (`4 / 4` passed in `0.854s`); `scripts/run_companion.py --demo --headless --max-frames 2` exited `0`.
- **Hardware Safety Status:** Physical motor output & ESP32 companion hardware strictly disabled (`STOP` / `HARDWARE_DISABLED`).
- **Next Exact Action:** Harden `src/reach/mqtt_transport.py` (recursive nested key check, topic ACL check, seq/expiry), expand `src/hardware/esp32_protocol.py` (duplicate/stale seq, obstacle/drop/battery sensor sim), update `configs/argus_reach_profiles.json` & `scripts/package_pi_deployment.py`, run P19 edge thread-sweep benchmarks, and create P19 tests/reports/docs.

## 2026-12-08T16:35+05:30 — Milestone P17 Complete (ARGUS Watch & Safety Supervisor)

- **Current Milestone:** **P17 Complete -> Starting Milestone P18 (ARGUS Companion).**
- **Files Created/Updated:** `src/reach/watch.py` (`WatchSourceType`, `WatchFrameSource`, `SimulatedWatchSource`, `RecordedVideoWatchSource`, `OpenCVWatchSource`, `CameraHealthMonitor` for frozen/dark/offline/latency/backoff, `PoseHeuristicFallDetector`, `RepetitiveMotionAnalyzer`, `NoResponseMonitor`, `render_watch_diagnostic_frame`), `src/reach/supervisor.py` (`CLINICIAN_CARE_PLAN_PLACEHOLDER`, `SIMULATED_LOCAL_ESCALATION_ONLY`), `src/iot/protocol.py` + `src/iot/dashboard.py` (`GET /api/watch`, Watch status panel, zero raw video on phone), `scripts/run_watch_replay.py`, `tests/test_p17_watch_and_supervisor.py`, plus all 7 P17 reports/guides (`reports/P17_*.md`, `docs/ARGUS_WATCH_*.md`).
- **Verification Results:**
  - `compileall` clean; `node --check` on Care V3 JS clean.
  - `scripts/run_watch_replay.py` passed (`0.672 ms` replay alert latency, `40.8 ms` total, `79.67 MB` RSS).
  - `tests.test_p17_watch_and_supervisor` (`4 / 4` passed in `0.598s`).
- **Pending User/Clinical Work:** Approved recorded wheelchair-user dataset evaluation and clinician sign-off on `clinician_care_plan_placeholder`.
- **Hardware Safety Status:** Physical motor output strictly **`STOP`**.
- **Next Exact Action:** Implement Milestone P18 (`VirtualCompanionController` full state machine & event subscription, expressive lightweight robot-face GUI `scripts/run_companion.py`, multi-camera Watch fusion interface, ESP32 disabled hardware contract & hardware design doc, P18 tests & reports).

## 2026-12-08T16:20+05:30 — Milestone P16 Complete (Gaze/Hand AI Software & Safety Filter)

- **Current Milestone:** **P16 Complete -> Starting Milestone P17 (ARGUS Watch & Safety Monitoring).**
- **Preserved Production Models:** DS-CNN ONNX (`models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx`, `78fe9393...`, `1.533 ms` 2t CPU), Hand V2 (`models/hand_v2/hand_mlp_v2_selected.pt`, `0a899e32...`, `91.00%` on `p001/s06`, `0.0725 ms` CPU), `configs/gaze_model_registry.json` (`7/7` ready).
- **Files Created/Updated:** `configs/gesture_vocabulary_p16_reach.json`, `src/hand/reach_vocabulary.py` (separate experimental Reach gestures + 2.0s Three-Finger unlock request guard), `src/hand/motion_v4.py` (configurable `hold_duration_s=0.50s` + mode/safety-lock gates + zero-delay STOP), `src/eye/head_control_research.py` (research-only head/mouth/eye-closure cues, `MOBILITY_INTEGRATION_ALLOWED=False`), `scripts/collect_hand_dataset.py` (`--vocabulary-version`, `--camera-meta`, manifest), `scripts/build_colab_v4_package.py` (18-step Colab V4 notebook + `--smoke-test`), `scripts/run_p16_benchmarks.py`, `tests/test_p16_ai_and_safety.py`, plus all 8 P16 reports/guides (`reports/P16_*.md`, `docs/P16_*.md`).
- **Pending User/External Work (Recorded):** Live multi-participant hand collection (`p002..p010+`), live human webcam gaze calibration trials, and Google Colab GPU training of `exports/ARGUS_GazeNet_V4_Colab.zip`.
- **Hardware Safety Status:** Physical motor output strictly **`STOP`**.
- **Next Exact Action:** Implement Milestone P17 (ARGUS Watch multi-source camera interface, camera health/freeze/darkness/reconnect, conservative pose-based fall/motion research detector with SIMULATED labels, no-response check-in workflow, Watch diagnostic dashboard, replay suite, P17 reports & guides).

## 2026-12-08T16:05+05:30 — Milestone P15 Complete (Assist V3 & Care V3)

- **Current Milestone:** **P15 Complete -> Starting Milestone P16 (Gaze & Hand AI Software Improvements).**
- **Files Changed:** `src/iot/protocol.py` (canonical 9-request schema, alias map, cross-alias dedup, `RESOLVED` state, caregiver replies, reminder/companion/camera state), `src/reach/speech.py` (reply/urgent/reminder speech, event-ID dedup), `src/iot/patient_ui.py` (confidence HUD, caregiver reply polling/single-speech), `src/iot/dashboard.py` (Care V3 HTML/API for resolve, quick replies, reminders, camera/companion status), `src/runtime/unified_ui.py` (Care & Diag summary), `tests/test_p15_reach_suite.py` (`8` tests), `docs/ARGUS_ASSIST_USER_GUIDE.md`, `docs/ARGUS_CARE_USER_GUIDE.md`, `reports/P15_ASSIST_IMPLEMENTATION_REPORT.md`, `reports/P15_CARE_VALIDATION_REPORT.md`.
- **Verification Results:**
  - `compileall` clean; `node --check` on Care V3 JS clean; targeted 5-module Assist/Care/IoT/P15 suite **`33 / 33` passed (`9.757s`)**; prior baseline **`175 / 175` passed**.
- **Hardware Safety Status:** Physical motor output strictly **`STOP`**.
- **Next Exact Action:** Execute Milestone P16 software tasks (preserve DS-CNN ONNX & Hand V2 checkpoints, improve gaze calibration/temporal diagnostics & Colab V4 package check, implement separate experimental P16 hand vocabulary & dataset collector checks, 0.5s motion safety filter, research-only head control landmarks, P16 reports & guides).

## 2026-12-08T15:50+05:30 — P15-R Recovery & Baseline Stabilization

- **Current Milestone:** **P15-R Complete -> Starting Milestone P15 (ARGUS Assist & Care V3).**
- **Files Changed:** `src/iot/protocol.py` (restored 8-item `SUPPORTED_CAREGIVER_REQUESTS` + 15-item `EXTENDED_CAREGIVER_REQUESTS`), `src/iot/patient_ui.py` (`_speak_caregiver_ack` compatibility), `reports/P15_RECOVERY_AND_BASELINE_REPORT.md`.
- **Verification Results:**
  - `.venv/bin/python -m compileall -q src scripts tests main.py` -> clean.
  - `.venv/bin/python -m unittest discover -s tests -v` -> **`175 / 175` passed (`100.695s`)**, including all 7 loopback HTTP/SQLite tests.
  - Headless entrypoints (`main.py`, `scripts/intel_demo_checks.py models|reach`, `scripts/argus_launcher.py diagnostics --headless`, `scripts/run_argus.py --no-camera --demo --headless --no-dashboard`, `scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --headless --max-frames 3`, `scripts/run_simulator.py --mode keyboard --no-camera --headless --max-frames 3`, `bash -n scripts/launch_intel_demo.sh`) all passed.
- **Hardware Safety Status:** Physical motor output strictly **`STOP`** (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`).
- **Next Exact Action:** Complete Milestone P15 (canonical 9-request schema + cross-alias dedup, Assist V3 accessibility & Care tab, bilingual TTS replies/alerts/reminders, Caregiver Dashboard V3 replies/resolution/Companion/reminder sections, P15 tests & reports).

## 2026-12-08 Codex takeover

- Intel launcher and headless demo paths prepared. See [readiness](reports/INTEL_DEMO_READINESS_REPORT.md) and the [live rehearsal guide](docs/INTEL_LIVE_DEMO_GUIDE.md).
- P15 recovery audit completed in place. Assist confirmation and urgent-lock persistence fixed. Hand V2, DS-CNN ONNX, the gaze registry and original 1200×900 calibration verified. Physical motor output stays STOP.
- Regression evidence is recorded in [Intel test results](reports/INTEL_DEMO_TEST_RESULTS.md). Socket-based tests and field rehearsal remain open.
- The archive remains available for inspection. P15 backlog is in the [takeover audit](reports/CODEX_TAKEOVER_AUDIT.md). P16 requires P15 validation and user approval.

## Historical P14.1 checkpoint

- **Checkpoint Timestamp:** `2026-12-08T10:15+05:30`
- **Session Status:** **P14.1 Complete & Verified (`171/171` Tests Passing).** Fixed Eye Lab calibration `horizontal_only` crash (`validate_calibration_diversity`) and P8 Ridge regression failure (`CosineAnnealingLR` + `0.01` RMSE simplicity tie-breaking), unified shared calibration target progress overlay & confidence-scaled smoothing, and generated P14.1 bug-fix, system validation, AI performance, and live testing reports.
- **Running Background Processes:** None (`0` active background tasks, `0` active subagents, `0` camera/simulator/dashboard processes).
- **Git Status:** Directory is not a Git repository (`git rev-parse` -> not inside a work tree; no commits, resets, deletions, or pushes performed).
- **Hardware Safety Status:** Physical motor output remains **`STOP`** (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`).

---

## 1. Latest Verified Status (P14.1 Bug Fixes, Refinements & Complete Verification)

- **Full P14.1 Suite Verified:** `python -m compileall -q src scripts tests main.py` clean; `python -m unittest discover -s tests -v` passed **`171 / 171` tests** (`0` failures, `0` errors, `0` skipped).
- **Generated P14.1 Deliverables:** `reports/P14_1_BUG_FIX_REPORT.md`, `reports/P14_1_SYSTEM_VALIDATION_REPORT.md`, `reports/P14_1_AI_PERFORMANCE_REPORT.md`, and `reports/P14_1_LIVE_TESTING_GUIDE.md`.
- **Previous P13.1 Baseline:** `160 / 160` tests passed (`76.724s`); P12.1 baseline `130 / 130` tests passed.
- **Negative Test Confirmation:** Observed `unittest` logs (`ONNX parity verification failed (max_abs_diff=0.407391): refusing to activate` in `test_p12_adaptive_intelligence_and_loops.py` and `Missing key(s) in state_dict` in `test_p6_unified_reliability_and_faults.py`) were confirmed to be **intentional negative safety tests**, not checkpoint defects.

---

## 2. Current Model Inventory, Paths, Verification & Known Limitations

| Model Slot / Architecture | Path | Params / Size | Verification & Accuracy | Known Limitations / Status |
| :--- | :--- | ---: | :--- | :--- |
| **`gazenet_ds_cnn_full`** (PyTorch, `weights_only=True`) | `models/gaze_net/ds_cnn_full/argus_gazenet_best.pt` | `97,146` / `430,149 B` | SHA-256 `ca5ed765...`; Colab val `4.941°`, test `5.1002°`; Local MPIIFaceGaze `p04/p11` (`n=160`) `4.0548°` (ann) / `6.0111°` (MediaPipe `n=154`); Ryzen 5 (`4t`) `5.613 ms` model / `23.889 ms` E2E (`0` drops) | **Provisional embedded candidate.** No live human webcam calibration recorded yet. |
| **`gazenet_ds_cnn_onnx`** (ONNX FP32, `CPUExecutionProvider`) | `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` | `97,146` / `420,446 B` | SHA-256 `78fe9393...`; Colab parity `2.68e-7` rad; Local genuine parity `3.58e-7` rad (`0.000021°`); Ryzen 5 (`4t`) `1.044 ms` model / `26.569 ms` E2E (`0` drops @ 30fps) | Inputs `['left_eye','right_eye','geometry']` -> `['gaze']` batch `1`; live human test & Pi 4B timing pending. |
| **`gazenet_mobilenetv3_full`** (PyTorch, `weights_only=True`) | `models/gaze_net/mobilenetv3_full/argus_gazenet_best.pt` | `1,048,162` / `4,340,307 B` | SHA-256 `a9057b83...`; Colab val `4.8989°`, test `6.652°`; Local `p04/p11` `4.2396°` (ann) / `5.1685°` (MediaPipe); Ryzen 5 (`4t`) `14.059 ms` model / `41.622 ms` E2E (`11` drops) | **Original val-selected research candidate.** Too heavy in PyTorch for 30fps CPU without ONNX; live test pending. |
| **`gazenet_mobilenetv3_onnx`** (ONNX FP32, `CPUExecutionProvider`) | `models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx` | `1,048,162` / `4,251,248 B` | SHA-256 `31a4ce68...`; Colab parity `3.87e-7` rad; Local genuine parity `1.13e-6` rad (`0.000076°`); Ryzen 5 (`2t`) `1.847 ms` model / `25.181 ms` E2E (`0` drops) | Requires `35`–`40%` more RAM (`562 MB` vs `461 MB`) than DS-CNN ONNX; live test pending. |
| **`gazenet_ds_cnn`** (Stage B Local) | `models/gaze_net_exp/stage_b_15000/argus_gazenet_stage_b_ds_cnn.pt` | `97,146` / `428,741 B` | SHA-256 `31aa1ad4...`; Val `5.3556°` / Test `5.9333°` (`epoch=11`) | Preserved baseline; `screen_calibration_gazenet_ds_cnn.json` exists (`0.145` RMSE, `DISCRETE_4_QUADRANT`). |
| **`hybrid_gaze_v2`** (Composite Ensemble) | Runs `geometric` + `gazenet_ds_cnn_full` + `gazenet_mobilenetv3_full` | Composite | Local `p04/p11` (`n=154`) `5.5238°`; Ryzen 5 (`4t`) `20.093 ms` model / `43.170 ms` E2E (`13` drops @ 30fps) | **`EXPERIMENTAL_NOT_PROMOTED`**. Uses PyTorch sub-engines rather than ONNX; drops frames at 30 FPS. |
| **`gazenet_v3`** (`se_ds_cnn_v3`) | `models/gaze_net_v3/argus_gazenet_v3_bounded_exp.pt` | `95,446` / `408.33 KB` | Bounded `2,250`-sample split: `8.7439°` val / `8.9181°` test (`r=0.2151` sigma) | **Research-only / NOT wired into live runtime.** Incompatible with `load_gazenet_checkpoint()`. |
| **Hand V2** (`104D` MLP default) | `models/hand_v2/hand_mlp_v2_selected.pt` | `22,151` / `95,721 B` | SHA-256 `0a899e32...`; `88.0%` val (`s05`), `91.0%` (`s06`) | Single-participant (`p001`) accuracy only; cross-user multi-participant accuracy unmeasured. |
| **Hand V3** (`104D` Exp MLP) | `models/hand_v3/hand_mlp_v3_exp.pt` | `v3_exp_aug_ls001_mlp128_64` | Dev LOSO `85.34%` / `s05` `88.0%` (`s06` untouched) | Preserves Hand V2 as default; compatible with `HandGestureClassifier` via `--checkpoint`. |

---

## 3. Latest Live User Testing Feedback (Baseline to Address in P13)

- Horizontal eye tracking has improved.
- **Vertical eye tracking remains inaccurate.**
- **Cursor stability requires improvement.**
- **Geometric calibration RMSE was `0.1445`.**
- **Existing calibration schema is stale** (`models/gaze/gaze_calibration.json` uses `v2_head_compensated` rather than `v3_canthal_corner_head_compensated`).
- **Full GPU neural backend live webcam testing is pending** (all imported V1 full models await live human evaluation).

---

## 4. Seven Blockers Identified During Pre-Live Testing Audit

1. **Experimental GazeNet V3 lacks live runtime integration:** Not in `SUPPORTED_GAZE_BACKENDS`; loading via `load_gazenet_checkpoint()` fails with `RuntimeError` (`state_dict` mismatch), and `scripts/evaluate_gazenet_v3_bounded.py` expects missing `/tmp/mpii_p11_v3_2250`.
2. **Screen calibration is keyed by backend name string only, not checkpoint SHA-256:** Custom `--checkpoint` / `--gazenet-checkpoint` files under generic `pytorch`/`onnx` or overridden named backends share `models/gaze/screen_calibration_<backend>.json`; `CalibrationRegistry` is not wired into `run_argus.py` / `run_eye_diagnostic.py`.
3. **Stale geometric calibration & missing neural screen calibrations:** `models/gaze/gaze_calibration.json` is `v2_head_compensated` (`NARROW_STALE`), and newly imported full/ONNX/hybrid backends require fresh live `[C]` calibration before gaze selection unlocks.
4. **`configs/gaze_model_registry.json` ONNX `runtime_backend` naming drift:** Saved JSON stores `"runtime_backend": "onnx"` for both ONNX entries instead of `"gazenet_ds_cnn_onnx"` and `"gazenet_mobilenetv3_onnx"`.
5. **CLI flag name collision for `--hand-model`:** `run_argus.py` uses `--hand-model` for the PyTorch `.pt` classifier, whereas `run_hand_simulator_live.py`, `run_simulator.py`, and `benchmark_multimodal.py` use `--hand-model` for `hand_landmarker.task` and `--checkpoint` for the `.pt` classifier.
6. **Optional `qrcode` package missing:** `--lan` displays smartphone URL and `/login` token in terminal without ASCII QR graphics.
7. **`Hybrid Gaze V2` uses PyTorch sub-engines & drops frames at 30 FPS:** Runs PyTorch DS-CNN + MobileNetV3 instead of ONNX variants, dropping `13`–`19` stale frames/45 on Ryzen 5 5500U.

---

## 5. Planned Next Development Milestone (Do Not Start Automatically)

- **P13 — Vertical Gaze Accuracy, Calibration and Cursor Stability Optimization:** Wait for user live-testing telemetry with full GPU neural backends (`gazenet_ds_cnn_full`/`onnx`, `gazenet_mobilenetv3_full`/`onnx`) and user instruction before starting P13 work (fixing vertical pitch sensitivity/calibration polynomial/ridge targets, temporal cursor stabilization tuning, checkpoint-hash calibration isolation, and registry/flag cleanup).

---

## 6. Exact Resume & Testing Commands

```bash
# Resume directory & verify environment
cd /home/dipesh/Documents/Dipesh/NRL_Project
.venv/bin/python -c "from src.gaze.model_registry import GazeModelRegistry; print(GazeModelRegistry().audit_all()['ready_count'])"

# Eye Lab: Full GPU DS-CNN PyTorch & ONNX
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_full --threads 4 --calib-points 9
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --threads 4 --calib-points 9

# Eye Lab: Full GPU MobileNetV3 PyTorch & ONNX
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_mobilenetv3_full --threads 4 --calib-points 9
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_mobilenetv3_onnx --threads 4 --calib-points 9

# Hand Gesture Testing (V2 Default & Experimental V3)
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --checkpoint models/hand_v2/hand_mlp_v2_selected.pt
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --guided --checkpoint models/hand_v2/hand_mlp_v2_selected.pt
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --checkpoint models/hand_v3/hand_mlp_v3_exp.pt

# Integrated Unified ARGUS Application (Fullscreen Focus4 + DS-CNN ONNX + LAN)
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --fullscreen --lan --calib-points 16

# Standalone Eye Lab (Fullscreen Focus4 + Calibration V5, [L] to switch Focus4/Horiz2/Diagnostic)
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --fullscreen --calib-points 16

# Standalone Eye Lab (Horizontal-only zero-vertical-sweep mode)
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --layout horizontal2 --horizontal-calib --fullscreen

# Genuine Hand Mobility Simulator V4 (V2 default & optional Motion V4)
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --checkpoint models/hand_v2/hand_mlp_v2_selected.pt
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --motion-v4 --checkpoint models/hand_v2/hand_mlp_v2_selected.pt

# Stage Lightweight 12.5 MB Raspberry Pi 4B Runtime Bundle
.venv/bin/python scripts/package_pi_deployment.py --out-dir /tmp/nrl_argus_pi4_bundle --overwrite
```

## Windows Desktop Preview Follow-up (2026-12-09)

- Added Windows display-size detection and aspect-preserving downscaling for oversized canvases.
- Mobility Sim and Diagnostics now receive the live camera preview without requiring Assist PiP; Windows capture tries DirectShow then Media Foundation using the same selected camera index.
- Verified Python compilation, 14 focused tests (11 passed, 3 Linux-only skipped), package consistency, and the headless seven-stage simulated demo. Physical motor output remained STOP. A live webcam preview still requires an operator run with camera consent.

## ARGUS Control Center Follow-up (2026-12-09)

- Expanded the existing branded Tk launcher into the desktop entry point with quick-open buttons for Assist, Eye Tracking, Hand Gestures, and Drive Sim, plus a separate Hand Gesture Lab card.
- Added `Launch_ARGUS_Control_Center.bat` as a double-click Windows entry point.
- Added non-probing Windows camera index selection and screen-sized launcher geometry/type. Existing module commands and runtime logic were preserved.
- Verification: compileall passed; 12 focused branding/readiness tests passed; launcher `--dry-run` resolved all 12 module scripts, including Eye Lab V4 and Hand Gesture Lab. Camera hardware was not opened during verification.

## Beginner Launcher View (2026-12-09)

- The default control-center view now shows four plain-language choices: Messages, Eye tracking, Hand signs, and Simulator. Technical module names and camera/model/session settings stay available under “More tools and settings.”
- Added short explanations and simple start/status wording. The mode selection still routes to the same existing scripts and process manager.
- Verified simple/advanced toggling, all four quick-mode selections, compileall, and the focused branding/readiness suite. No camera modules were started.

## Control Center Polish and Care URL (2026-12-09)

- Refined the beginner home view with a curved welcome banner, rounded mode cards, and a responsive Care dashboard panel displaying `http://127.0.0.1:8765/` as a clickable local link.
- Clicking the Care link starts the existing Care dashboard process if needed, then opens the localhost URL. It uses Care's normal database mode so this UI action does not create a demo-session folder.
- The existing Care site and application logic were not changed. Visual verification showed the link opens the browser; a full dashboard HTTP check could not complete in this sandbox because it blocks writes to the project's existing Care SQLite database.
- Focused branding/readiness tests and Python compilation passed. No camera or physical motor mode was started.

## Eye-Driven Message Screen Visual Refresh (2026-12-09)

- Updated the native patient message screen chrome with ARGUS-branded page hierarchy, progress indicators, rounded status and camera pills, rounded shadowed request cards, category accent colors, and a clear footer panel.
- Existing page titles, request wording, target rectangles, hit areas, dwell timing, confirmation steps, calibration controls, and request logic remain unchanged.
- Previewed the screen at 1200x900 and 480x320, including a gaze-blocked warning and dwell feedback. The targeted reach and patient interaction suites passed against the updated renderer. Camera and hardware were not started.

## Calibration Recommendation Activation Fix (2026-12-09)

- Fixed startup and the calibration summary Enter action: when the current layout fails validation but the saved profile or summary recommends an approved layout, ARGUS switches to that validated layout. Enter also resets gaze/dwell filters before enabling selection.
- If no layout passed calibration, gaze stays blocked. The current layout remains selected if it is already approved.
- Regression coverage verifies current-layout priority, validated fallback selection, and refusal of unapproved recommendations.
- Verification: syntax/whitespace checks passed; all 8 focused gaze-interaction and live integration tests passed with the patched module. The live integration test used an injected camera source; no physical webcam or motor was activated.
