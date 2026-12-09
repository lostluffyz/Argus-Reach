# Project Progress — NRL_ARGUS

## 2026-12-08 — Experimental V4 integration and camera fix complete

- The two V4 backends are opt-in for gaze communication. Camera capability checks, explicit stable selection, Camera/Face Landmarker diagnostics and V4 private provisioning are integrated across the primary applications and Pi workflow.
- Local benchmark, observed camera checks and parity measurements are documented. V1 remains the default neural model, and Hand V2 and physical STOP behavior were preserved. Regression result was 223 passed.

## 2026-12-08 — ARGUS branded UI/UX implementation complete

- Shipped an in-repository redesign for Launcher, Assist, Drive, Eye Lab, Diagnostics, Companion, Watch and Care. Brand tokens and assets are shared across native and web interfaces. Backend contracts, trained models and motor interlocks are preserved.
- Isolated regression checks passed 218 tests. Camera-free native smoke tests and the Care browser workflow passed. See `ARGUS_UI_UX_REDESIGN_REPORT.md` for launch commands, before/after captures, performance measurements and limitations.

## 2026-12-08T17:50+05:30 — P22 Public GitHub Release Engineering & Raspberry Pi 4B Deployment Complete

- **Audit, Licensing & Hygiene:** Completed `P22` audit (`0` existing Git commits, excluded `.venv`, `data/`, `backup/`, `caregiver_requests.db`, `p001` calibrations, legacy zips, and binary weights `.pt`/`.onnx`/`.task` due to `MPIIFaceGaze` `CC BY-NC-SA 4.0` / `p001` consent separation). Published `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `THIRD_PARTY_NOTICES.md`, `docs/DATASET_LICENSES.md`, `docs/MODEL_LICENSES.md`, `docs/LICENSE_DECISION.md`, `.gitignore`, `.gitattributes`, `.env.example`, and `.github/workflows/ci.yml`.
- **Portability, Model Provisioning & Pi Tooling:** Added `src/runtime/paths.py`, `models/MODEL_MANIFEST.json`, `scripts/setup_models.py`, updated `requirements_pi.txt`, `scripts/install_raspberry_pi.sh`, `scripts/launch_argus.sh`, `scripts/diagnose_pi_runtime.py`, `scripts/benchmark_pi_performance.py`, `configs/argus_reach_profiles.json` (`pi4_communication_only`), `README.md`, `docs/QUICKSTART.md`, `docs/RASPBERRY_PI_INSTALLATION.md`, `docs/COMMAND_REFERENCE.md`, and `docs/GITHUB_PUBLISHING_GUIDE.md`.
- **Clean Release Staging & Readiness:** Created `scripts/stage_public_release.py`, `tests/test_p22_release_engineering.py`, and all `reports/P22_*.md/.json` deliverables (`PUBLIC_RELEASE_BLOCKED` solely until user adds owner-selected `LICENSE` file before pushing `v0.1.0-alpha`).

## 2026-12-08T18:15+05:30 — P21.1 Live Usability, Calibration & Companion Integration Fixes Complete (`211/211` Tests Green)

- **Calibration, Eye Dwell & Dashboard UI (`src/gaze/screen_calibration.py`, `src/iot/patient_ui.py`, `src/runtime/unified_ui.py`, `scripts/run_argus.py`):** Root-caused `RMSE=0.231, quad=67%` and `paginated9` lockouts; enforced layout-specific validation (`DISCRETE_4_QUADRANT` isolated strictly to `focus4`, `evaluate_paginated9_reliability()` for 3x2 + nav, automatic `HORIZONTAL_2` recommendation with full 9-request access), built Fullscreen Calibration Wizard + Summary + `[T]` targeted weak-region recalibration, eliminated nav-bar/banner text collisions across `800x480`/`1200x900`, and made `HOLD XX%` dwell progress crisp.
- **ARGUS Companion & Validation (`src/reach/companion.py`, `scripts/run_companion.py`, `tests/test_p21_1_live_integration.py`):** Fixed empty-store first-request baseline bug, added `CONNECTING`, animated eyes, `401`/reconnect handling, and `SIMULATED DEMO` controls (`[1–9, 0]`). Full suite passed **`211 / 211` tests in `118.228s`**; physical motor output strictly **`STOP`**; added P21.1 reports & Colab V4 quickstart (`docs/GAZENET_V4_COLAB_QUICKSTART.md`).

## 2026-12-08T17:55+05:30 — P21 Live Validation, Integration & Readiness Complete (`206/206` Tests Green)

- **Audit, Integration & Watch Eval (`scripts/run_argus.py`, `src/reach/watch.py`, `src/iot/dashboard.py`, `src/iot/patient_ui.py`):** Wired `configs/argus_reach_profiles.json` into `run_argus.py --reach-profile`, exposed `paginated9` (all 9 requests) via live `[L]` layout cycling, fixed HTTP/local `Rest Eyes` caregiver resume sync (`rest_eyes_resume_seq`), added `POST /api/watch`, implemented `RecordedMotionWatchBackend` + honest ground-truth clip evaluation (`evaluate_recorded_video_watch`), added `top_inset_px` nav-bar anti-overlap & tracking-loss/reply banners, built Tkinter GUI launcher `scripts/run_argus_launcher.py`, and executed `60.121s` real-time monotonic endurance validation (`scripts/run_realtime_endurance_test.py`, `0` errors, `0` unexpected moves). Full regression passed **`206 / 206` tests in `123.976s`**; physical motor output remained strictly **`STOP`**.

## 2026-12-08T17:10+05:30 — P20 Unified ARGUS Reach Platform Complete (`198/198` Tests Green)

- **Unified Platform & Validation (`scripts/launch_argus.sh`, `scripts/run_p20_platform.py`, `tests/test_p20_platform_e2e.py`):** Delivered 9-option master launcher, genuine system health diagnostics, guided 5-scenario demonstration (`A–E`), 500-iteration reliability stress test (`0` unintended movements, `+0.12 MB` RSS), updated `docs/ARGUS_REACH_REQUIREMENTS_MATRIX.md`, master architecture/model/dataset/user/dev/demo/hardware docs, and final reports (`reports/ARGUS_REACH_*.md`). Full regression suite passed **`198 / 198` tests in `113.433s`**, keeping physical motor output strictly **`STOP`**.

## 2026-12-08T16:58+05:30 — P19 ARGUS Link, Edge Optimization & ESP32 Protocol Complete

- **MQTT & ESP32 (`src/reach/mqtt_transport.py`, `src/hardware/esp32_protocol.py`, `reports/P19_*.md`):** Added recursive nested forbidden-key inspection, topic-prefix ACLs, and expiry enforcement to `ArgusLinkMQTTBridge`; added duplicate/stale sequence validation and obstacle/drop sensor `STOP` overrides to `MockESP32SerialDevice`; expanded `configs/argus_reach_profiles.json` to all 9 desktop/Pi/companion profiles; added `verify_pi_bundle_completeness()` to `scripts/package_pi_deployment.py`; measured laptop CPU thread sweep (`1.569 ms` DS-CNN ONNX @ 2t, `0.0986 ms` Hand V2); `11/11` P19+P14 tests passed.

## 2026-12-08T16:48+05:30 — P18 ARGUS Companion Virtual Interface Complete

- **Virtual Companion & Event Sync (`src/reach/companion.py`, `scripts/run_companion.py`, `reports/P18_*.md`):** Implemented 10-state expressive `VirtualCompanionController`, lightweight OpenCV `800x480` robot-face GUI, typed `ReachEvent` + `LocalIoTStateStore` synchronization without stale replay, water/medicine schedule cues (zero dosage advice), privacy mode, `MultiCameraWatchFusion` (single-camera urgent pass-through), disabled `ESP32CompanionContract`, and `4/4` passing tests in `tests/test_p18_companion.py`.

## 2026-12-08T16:35+05:30 — P17 ARGUS Watch & Safety Supervisor Complete

- **Watch Monitoring & Health (`src/reach/watch.py`, `scripts/run_watch_replay.py`, `reports/P17_*.md`):** Added multi-source camera abstraction (`LIVE`/`RECORDED`/`SIMULATED` origin flags), `CameraHealthMonitor` (obstruction, darkness, frozen-frame BLAKE2b detection, timeout, high latency, backoff), experimental `PoseHeuristicFallDetector` (with wheelchair transfer suppression), non-diagnostic `RepetitiveMotionAnalyzer`, `NoResponseMonitor` check-in workflow, `GET /api/watch` event-only dashboard panel, and `4/4` passing tests in `tests/test_p17_watch_and_supervisor.py`.

## 2026-12-08T16:20+05:30 — P16 Gaze & Hand AI Software Improvements Complete

- **Gaze & Colab V4 (`reports/P16_GAZE_RESEARCH_REPORT.md`, `reports/P16_GAZE_CALIBRATION_BENCHMARK.md`, `docs/P16_COLAB_TRAINING_GUIDE.md`):** Preserved `gazenet_ds_cnn_onnx` (`1.533 ms` 2t CPU) and `gazenet_mobilenetv3_onnx` (`2.390 ms`), benchmarked 6 screen calibrators + `Direct2DScreenEstimator`, upgraded `exports/ARGUS_GazeNet_V4_Colab.zip` to the full 18-cell GPU workflow, and verified bounded CPU `--smoke-test` (`loss=0.2849`, `205,960` params).
- **Hand Audit, Vocabulary & Safety Filter (`reports/P16_HAND_DATASET_AUDIT.md`, `reports/P16_HAND_MODEL_COMPARISON.md`, `reports/P16_TEMPORAL_SAFETY_VALIDATION.md`):** Audited all `4,200` `p001` samples (`0` duplicates/invalid), preserved Hand V2 (`91.00%` on `s06`, `0.0725 ms`), added separate experimental `p16_reach_exp` vocabulary (`src/hand/reach_vocabulary.py`), upgraded `ARGUSMotionV4Hybrid` with `hold_duration_s=0.50s` + mode/safety-lock gates + zero-delay STOP, upgraded `scripts/collect_hand_dataset.py`, and implemented research-only `src/eye/head_control_research.py` (`docs/P16_HEAD_CONTROL_RESEARCH.md`).

## 2026-12-08T16:05+05:30 — P15-R Recovery & P15 Assist/Care V3 Complete

- **P15-R Baseline Recovery (`reports/P15_RECOVERY_AND_BASELINE_REPORT.md`):** Fixed 2 regressions exposed when running loopback HTTP/SQLite tests (`SUPPORTED_CAREGIVER_REQUESTS` length/alias separation in `src/iot/protocol.py` and custom TTS ack phrasing in `src/iot/patient_ui.py`). Full `175/175` suite verified passing (`100.695s`), including all 7 loopback HTTP tests.
- **P15 Assist V3 & Care V3 (`reports/P15_ASSIST_IMPLEMENTATION_REPORT.md`, `reports/P15_CARE_VALIDATION_REPORT.md`):** Implemented canonical 9-request schema (`Help`, `Pain`, `Water`, `Food`, `Toilet`, `Medicine`, `Yes`, `No`, `Family`) + P14 alias mapping & cross-alias deduplication, `RESOLVED` request lifecycle, caregiver quick replies delivered back to Assist UI & speech with event-ID deduplication, reminder settings, Camera/Companion telemetry panels, and expanded `tests/test_p15_reach_suite.py` (`33/33` targeted tests passing, Care V3 JS validated with `node --check`).

## 2026-12-08 Intel rehearsal milestone

- Completed the in-place P15 recovery audit and delivered `scripts/launch_intel_demo.sh` with separate Assist/Care, Drive, Eye Lab, model checks, synthetic Reach and offline manual modes.
- Fixed Assist confirmation mapping, safety-lock retention and Care reliability issues. Preserved the simulation-only motor boundary and added four Reach regression tests.
- Verified headless checks and preserved model inference. Live camera, phone, and Pi/ESP32 rehearsal remain open. See [test results](reports/INTEL_DEMO_TEST_RESULTS.md) and [remaining P15 work](reports/CODEX_TAKEOVER_AUDIT.md#p15-open-work).

## Historical P14.1 progress

- **Project Name:** NRL_ARGUS (AI-Powered Hand Gesture and Eye-Gaze Controlled Wheelchair)
- **Current Development Phase:** **P14.1 Complete & Verified (`171/171` Tests Passing)** — Resolved Eye Lab calibration `horizontal_only` crash (`validate_calibration_diversity`), resolved P8 Ridge regression failure (`CosineAnnealingLR` + `0.01` RMSE simplicity tie-breaking without changing assertions), unified shared calibration target progress overlay & confidence-scaled EMA smoothing, and documented all P14/P14.1 reports ([P14_1_BUG_FIX_REPORT.md](file:///home/dipesh/Documents/Dipesh/NRL_Project/reports/P14_1_BUG_FIX_REPORT.md), [P14_1_SYSTEM_VALIDATION_REPORT.md](file:///home/dipesh/Documents/Dipesh/NRL_Project/reports/P14_1_SYSTEM_VALIDATION_REPORT.md)).
- **Progress Estimate:**
  - **Software Architecture & Implementation Progress:** P0–P14.1 Complete (`171/171` automated regression tests green; unified `run_argus.py`, Eye Lab `focus4`/`horizontal2`/`diagnostic`, Simulator V4 + Handedness + E-STOP banner, Calibration V5, Target Selection Pipeline, Camera Quality Assistant, Colab V4 package, and `12.53 MB` Raspberry Pi 4B bundle).
  - **Physically Validated Progress:** Live `gazenet_ds_cnn_onnx` 16-pt calibration improved via P14 simplicity selection from `0.2532` (`V=0.2224`, `DIAGNOSTIC_ONLY`) to **`0.1170` (`H=0.0850`, `V=0.0804`, `3.329°`, `100%` quadrant & horizontal accuracy)**; Hand V2 `91.00%` on single-participant `p001` `s06`; Colab MPIIFaceGaze DS-CNN `4.941°` val / `5.1002°` test (`< 1e-5` rad ONNX parity); **controlled live P14.1 webcam Calibration V5 trials, `p002`/`p003` multi-participant hand data, and Raspberry Pi 4B (`aarch64`) + ESP32 hardware bench remain pending**.
- **Hardware Safety Status:** Physical motor output remains **`STOP`** (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`).

---

## Completed Milestones (P0–P12.1)

1. **P0–P11 Baseline & Research Preserved:** Modular `src/` stack, `DryRunMotorDriver` (`STOP`), 6-session `p001` hand dataset (`4,200` samples), Hand V2 (`models/hand_v2/hand_mlp_v2_selected.pt`), experimental Hand V3 (`models/hand_v3/hand_mlp_v3_exp.pt`), Motion V4 evaluation, Stage B DS-CNN (`models/gaze_net_exp/stage_b_15000/argus_gazenet_stage_b_ds_cnn.pt`), bounded GazeNet V3 (`models/gaze_net_v3/argus_gazenet_v3_bounded_exp.pt`, `8.7439°` val / `8.9181°` bounded test, unpromoted), 7-metric temporal filter suite, adaptive `5/9/16/25`-pt calibration, `ARGUS Assist`, and `ARGUS Care` LAN PWA.
2. **P12 Reliability, Registry & Frame-Loop Recovery ([P12_RUNTIME_REGRESSION_REPORT.md](file:///home/dipesh/Documents/Dipesh/NRL_Project/reports/P12_RUNTIME_REGRESSION_REPORT.md)):** Resolved `camera.read_frame()` / `avg_ear` / `EyeState.OPEN` / CLI forwarding regressions, added `GazeModelRegistry` + `import_deployment_zip_to_registry()` with explicit no-silent-fallback & rollback, and added injectable-camera frame-loop tests across all 11 major launch scripts.
3. **P12.1 Full GPU Model Import & Pre-Live Testing Audit ([P12_1_DEPLOYMENT_INTEGRATION_REPORT.md](file:///home/dipesh/Documents/Dipesh/NRL_Project/reports/P12_1_DEPLOYMENT_INTEGRATION_REPORT.md), [P12_1_BACKEND_BENCHMARK.json](file:///home/dipesh/Documents/Dipesh/NRL_Project/reports/P12_1_BACKEND_BENCHMARK.json)):** Verified `16/16` `manifest_sha256.json` hashes, staged `gazenet_ds_cnn_full`/`onnx` and `gazenet_mobilenetv3_full`/`onnx` cleanly, confirmed `p04`/`p11` ONNX parity, `130/130` tests green, and logged 7 Pre-Live blockers.
4. **P13 Milestone 1 (`P13-A` + `P13-B`) Accessible Interaction & Mobility Simulator V3:** Added `focus4` (`Water`/`Meal`/`Washroom`/`Assistance`, >=90% usable canvas with modal Confirm/Cancel), `horizontal2` (4 2-target horizontal pages with configurable auto-scan), `diagnostic`, and preserved `legacy` layouts backed by shared `DisplayViewportTransform` across `run_argus.py`, `run_patient_ui.py`, and `run_eye_diagnostic.py`; upgraded `DifferentialDriveSimulator` (`distance_traveled_m`) and `render_simulator_canvas` (top-down chassis, rotating/glowing wheels, gradient trajectory trail, obstacle `[GUARD]` flash, webcam skeleton PIP, raw vs accepted command panel).
5. **P13 Milestone 2 (`P13-C` + `P13-D`) Gaze Pipeline Root-Cause Trace & Calibration V4 ([P13_VERTICAL_GAZE_ROOT_CAUSE.md](file:///home/dipesh/Documents/Dipesh/NRL_Project/reports/P13_VERTICAL_GAZE_ROOT_CAUSE.md)):** Isolated MediaPipe `NORM_RECT` warnings to `HandLandmarker`, verified deterministic full-pipeline DS-CNN/MobileNetV3 PyTorch-vs-ONNX parity (`5.96e-08` / `1.97e-06` rad) via `scripts/replay_gaze_pipeline_p13.py` and `p04`/`p11` MPIIFaceGaze frames (`n=229`), added `IndependentXYRidgeCalibrator`, `validate_calibration_diversity()`, axis-separated/per-region Calibration V4 metrics, quality/spacing sample filtering, `include_geom_with_neural=True`, and checkpoint-SHA-256-isolated `CalibrationRegistry` wired into `run_argus.py` and `run_eye_diagnostic.py`.
6. **P13 Milestone 3 (`P13-E` + `P13-F`) Direct 2D Screen Gaze & Discrete Target Evaluation (`EXPERIMENTAL` — [P13_CALIBRATION_COMPARISON.json](file:///home/dipesh/Documents/Dipesh/NRL_Project/reports/P13_CALIBRATION_COMPARISON.json), [P13_SCREEN_TARGET_EVALUATION.json](file:///home/dipesh/Documents/Dipesh/NRL_Project/reports/P13_SCREEN_TARGET_EVALUATION.json)):** Added `ARGUSGazeNet.encode_features`, `Direct2DScreenEstimator`, `gaze_ray_screen_intersection_baseline`, and `DiscreteTargetClassifier` (`ridge_softmax`, `mahalanobis_gaussian`, `guarded_mlp` gated `<36` samples, `NEUTRAL` dead-zone + `UNKNOWN` rejection) with grouped-by-target CV (`src/gaze/screen_estimation.py`). On offline `p04`/`p11` MPIIFaceGaze frames (`n=66`), `combined_neural_geom` achieved lowest overall RMSE (`0.3134` vs `0.3521` geometric), `neural_angle` reduced vertical RMSE (`0.1950` vs `0.2816`), and `mahalanobis_gaussian` in `horizontal2` achieved `79.31%` accepted accuracy with `0.0%` false activations (`n_fit=33`, `n_val=33`).
7. **P13 Milestone 4 (`P13-G`) Temporal Cursor Filtering & Selection Stability ([P13_CURSOR_FILTER_BENCHMARK.json](file:///home/dipesh/Documents/Dipesh/NRL_Project/reports/P13_CURSOR_FILTER_BENCHMARK.json)):** Added `ConfidenceAdaptiveGazeFilter`, confidence-gated `VelocityFixationFilter`, H/V saccade delay benchmarking (`src/gaze/temporal.py`), and `PatientCommunicationController` `0.025` boundary hysteresis, `<0.45` low-confidence blocking, blink pause, immediate `TRACKING_LOST` cancellation, and `0.60s` post-trigger rearm cooldown (`src/iot/patient_ui.py`), eliminating boundary jitter chatter resets (`12 -> 0` synthetic resets) while preserving `40ms` H/V step response.
8. **P13 Milestone 5 (`P13-H`, `P13-I`, `P13-J`, Docs & QA — [P13_SOFTWARE_VALIDATION_REPORT.md](file:///home/dipesh/Documents/Dipesh/NRL_Project/reports/P13_SOFTWARE_VALIDATION_REPORT.md)):** Integrated load-only experimental `gazenet_v3`, surveyed WebGazer/FAZE/GazeCapture/MobileGaze, wired `--motion-v4` & `multi_hand_ambiguity_stop`, fixed ONNX `runtime_backend` registry fields, switched `hybrid_gaze_v2` to prefer ONNX, and passed `152/152` tests.
9. **P13.1 Personalized AI & Practical Prototype Readiness ([P13_1_PERSONALIZED_AI_REPORT.md](file:///home/dipesh/Documents/Dipesh/NRL_Project/reports/P13_1_PERSONALIZED_AI_REPORT.md)):** Fixed silent activation of stale `v2_head_compensated` schemas & untagged flat calibration files, added independent `horizontal2` calibration/validation (`HORIZONTAL_FIT_TARGETS`/`HORIZONTAL_VAL_TARGETS`), added 16D frozen DS-CNN feature storage in `collect_personalized_gaze.py` (`IndependentXYRidge` vs `PyTorch MLP` evaluated across 9/16/25-pt grids), verified all 7 external gaze repos/licenses (`MobileGaze`, `WebGazer`, `L2CS-Net`, `ETH-XGaze`, `Gaze360`, `GazeTR`, `RT-GENE`), upgraded `ARGUS_GazeNet_V4_Colab.zip` with dual-eye attention & participant-balanced sampling, diagnosed MediaPipe `HandLandmarker` `NORM_RECT` warning empirically, added Simulator V3 tracking-loss HUD & `--audit-only` hand inventory, added Pi hardware diagnostics (`diagnose_pi_runtime.py`), added `MockESP32SerialDevice` watchdog tests, upgraded Caregiver priority/backoff/offline sync, audited INT8 quantization, and passed **`160/160` tests in `76.724s`**.

---

## Pre-Live Blockers Resolution & Field Backlog

- **Software Blockers Resolved in P13:** Experimental `gazenet_v3` runtime integration & CLI args (`P13-H`), `CalibrationRegistry` checkpoint-SHA-256 isolation (`P13-D`), ONNX `gaze_model_registry.json` `runtime_backend` fields (`P13-J`), `--hand-checkpoint`/`--checkpoint` CLI aliases (`P13-J`), and `hybrid_gaze_v2` ONNX sub-engines (`P13-J`).
- **Remaining Field / Hardware Backlog:** Optional `qrcode` package for terminal ASCII QR display, live human webcam Calibration V5 sessions (`Focus4` & `Horizontal2` with improved front lighting), multi-participant `p002`/`p003` hand sessions, optional Colab GPU training for upgraded `ARGUS_GazeNet_V4_Colab.zip`, and Raspberry Pi 4B (`aarch64`) + ESP32 hardware bench testing.

---

## P14 Milestones Summary (A–J)

1. **Milestone A — ARGUS Assist UI V2 (`docs/P14_ACCESSIBLE_UI_GUIDE.md`):** Local CC0/MIT PNG pictograms (`assets/pictograms/water.png`, `meal.png`, `washroom.png`, `help.png`, `medicine.png`, `pain.png`, `repositioning.png`, `emergency.png`, `confirm.png`, `cancel.png`), LRU-cached icon/Devanagari rendering (`src/iot/ui_assets.py`), Dark/Light/High-Contrast themes, Focus4 + Horizontal2 + Diagnostic switchable modes in both `run_argus.py` and standalone `run_eye_diagnostic.py`, raw diamond + filtered cursor + `CANDIDATE` highlight, and optional webcam PiP (disabled by default).
2. **Milestone B — Vertical Gaze Root-Cause Audit (`reports/P14_VERTICAL_GAZE_ROOT_CAUSE.md`):** Traced end-to-end camera -> landmarks -> crops -> neural -> calibration -> viewport -> dwell chain; identified `LearnedScreenCalibrationLayer` 466-param overfitting & selection bias on 16-pt live runs (`0.2532` overall / `0.2224` V), fixed Eye Lab `v1_raw` stale schema display confusion, and verified vertical pixel SNR vs head-pose domain gap.
3. **Milestone C — Camera Quality Assistant (`src/camera/quality_assistant.py`, `reports/P14_CAMERA_QUALITY_REPORT.json`):** Real-time face/eye visibility, brightness/contrast/sharpness/backlighting, viewing distance, landmark stability, and setup-shift detection (`"Camera position changed. Recalibration required."`), plus preprocessing sensitivity proof (`gamma`/`clahe` shifted DS-CNN ONNX by `1.87°–2.33°` -> pretrained raw input normalization preserved).
4. **Milestone D & E — Calibration V5 & Target Selection (`src/gaze/calibration_v5.py`, `src/gaze/screen_estimation.py`, `reports/P14_PERSONALIZED_CALIBRATION_REPORT.json`):** Grouped-CV simplicity preference preventing MLP overfitting, adaptive high-error region refinement targets, 5-anchor `QuickOffsetRecalibrator`, WebGazer-style `Direct2DScreenEstimator.adapt_few_shot`, and `TargetSelectionPipeline` with `NEUTRAL` / `UNKNOWN` abstention.
5. **Milestones F, G & H — Simulator V4, Handedness & Emergency STOP (`scripts/run_simulator.py`, `docs/P14_MOBILITY_SIMULATOR_GUIDE.md`, `reports/P14_HAND_RECOGNITION_REPORT.json`):** Added heading compass dial, canonical movement blocker labels (`DISARMED`, `LOW CONFIDENCE`, `UNSTABLE GESTURE`, `HAND TRACKING LOST`, `AMBIGUOUS HANDS`, `STALE COMMAND`, `EMERGENCY STOP LATCHED`), confident-only handedness stabilization propagation, `num_hands=2` ambiguity protection, and persistent latched Emergency STOP recovery instructions returning strictly to `DISARMED`.
6. **Milestones I & J — GazeNet V4 & Raspberry Pi 4B Bundle (`scripts/build_colab_v4_package.py`, `scripts/package_pi_deployment.py`, `reports/P14_MODEL_PERFORMANCE_REPORT.md`, `reports/P14_PI_DEPLOYMENT_REPORT.md`):** Added blur/upper-eyelid occlusion augmentation and teacher distillation to `exports/ARGUS_GazeNet_V4_Colab.zip`; built lightweight `12.53 MB` (`98`-file) stripped Pi 4B runtime packager vs `1.6 GB` repo; benchmarked Ryzen 5 CPU thread sweep (`1, 2, 4`), confirming `threads=2` FP32 DS-CNN ONNX + Hand V2 baseline.

## Windows Desktop Preview Follow-up (2026-12-09)

- Added Windows active-display detection and aspect-preserving sizing for desktop windows.
- Mobility Sim and Diagnostics render valid live camera frames in their preview panel. Windows camera capture retries DirectShow and Media Foundation on the selected camera index.
- Validation: compileall passed; 14 focused tests passed (11 passed, 3 Linux V4L2-only skipped); package consistency and the seven-stage headless demo passed, with physical output STOP. Live webcam preview remains to be confirmed on the user’s camera after explicit consent.

## ARGUS Control Center Follow-up (2026-12-09)

- Extended the existing branded desktop launcher with prominent quick-open choices for Assist, Eye Tracking, Hand Gestures, and Drive Sim, while retaining the full module list and start/stop controls.
- Added a double-click Windows starter, `Launch_ARGUS_Control_Center.bat`.
- Added a Hand Gesture Lab entry and safe Windows camera-index choices that do not probe hardware until a selected module opens it after consent.
- The launcher now sizes its initial window and text from the available display. Runtime behavior and the Care website were left unchanged.
- Validation: compileall passed; 12 focused branding/readiness tests passed; `run_argus_launcher.py --dry-run` reported all 12 module scripts available. Webcam preview still needs operator confirmation on the target device.

## Beginner Launcher View (2026-12-09)

- The front screen now offers four simple choices—Messages, Eye tracking, Hand signs, and Simulator—with a brief explanation of each.
- Advanced modules and technical settings are hidden under “More tools and settings” and remain available there.
- The existing module scripts, camera-consent prompt, and process controls are retained. The launcher was visually checked in both simple and expanded views; no camera mode was launched.

## Control Center Polish and Care URL (2026-12-09)

- Updated the desktop launcher's home screen with a curved hero banner, rounded mode cards, and an always-visible Care dashboard panel linking to `http://127.0.0.1:8765/`.
- Selecting the link starts the existing Care dashboard process when it is not already running, then opens the local page. The normal Care database mode is retained; no website assets or main runtime logic were changed.
- Verification: Python compilation and focused UI/readiness tests passed. Visual inspection confirmed the new layout and browser launch. The isolated sandbox prevented the Care process from writing its SQLite database, so live page response needs confirmation in a normal user-launched run.

## Eye-Driven Message Screen Visual Refresh (2026-12-09)

- Restyled the native eye-driven request screen with an ARGUS page header, page progress bars, camera and status badges, rounded cards with category accents, clearer hover/dwell emphasis, and a compact footer bar.
- The existing page names, user instructions, target geometry, gaze navigation and confirmation logic were preserved.
- Validation: previewed at 1200x900 and 480x320 with calibration warning and dwell feedback; 9 targeted reach/patient tests passed against the refreshed renderer. No camera was opened.

## Calibration Recommendation Activation Fix (2026-12-09)

- Startup and calibration summary Enter now activate the recommended layout only when its validation gate passes. This fixes the prior mismatch where the summary said Enter would switch, but the handler rechecked only the currently selected layout and left gaze blocked.
- When the current layout is already approved it stays selected; when no option passed calibration selection remains blocked. Gaze and dwell filters reset on an approved switch.
- Regression coverage added for this layout choice.
- Validation: all 8 focused gaze interaction/live integration tests passed; syntax and whitespace checks passed. Tests used an injected camera source only; no physical camera or motor was activated.
