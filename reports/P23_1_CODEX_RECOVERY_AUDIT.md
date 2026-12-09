# P23.1 Codex Recovery Audit

**Audit Date:** 2026-12-08  
**Workspace:** `.`  
**Scope:** Phase R0 recovery and independent verification of uncommitted work from the interrupted Codex CLI session.

---

## 1. Git & Working Tree Inventory

- **Branch:** `main...origin/main`
- **Modified tracked files:** `46` files across `configs/`, `models/`, `scripts/`, `src/`, `tests/`, `.github/workflows/ci.yml`, `.gitignore`, `README.md`, `PROJECT_PROGRESS.md`, `SESSION_CHECKPOINT.md`.
- **Untracked new files:**
  - `src/camera/devices.py` (stable V4L2 `/dev/v4l/by-id` device discovery)
  - `src/gaze/gaze_net_v4.py`, `src/gaze/v4_release.py` (GazeNet V4 PyTorch/ONNX integration)
  - `src/iot/sessions.py` (isolated demo/persistent session lifecycle)
  - `src/iot/reach_calibration.py` (independent validation gates for `reach3` and `reach_horizontal`)
  - `src/iot/web/{care.html,care.css,care.js,login.html,login.js}` (Care V3 web UI)
  - `src/ui/brand.py`, `assets/brand/` (shared ARGUS branding)
  - `scripts/benchmark_gazenet_v4.py`, `scripts/diagnose_cameras.py`
  - `tests/test_argus_brand_ui.py`, `tests/test_p23_1_reach.py`, `tests/test_v4_model_and_camera.py`
  - `ARGUS_UI_UX_REDESIGN_REPORT.md`, `docs/V4_COMPLETE_TESTING_GUIDE.md`, `reports/V4_*.md`, `reports/argus_ui_screenshots/`
- **Preservation:** Zero destructive Git commands executed; all uncommitted changes preserved intact.

---

## 2. Independent Verification Results (Baseline)

| Check | Command | Observed Result |
|---|---|---|
| Bytecode compilation | `.venv/bin/python -m compileall -q src scripts tests main.py` | **PASS** (exit 0) |
| Full unit & integration suite | `.venv/bin/python -m unittest discover -s tests -v` | **PASS** (`228 / 228` tests in `136.797s`, 0 skipped) |
| Model SHA-256 verification | `.venv/bin/python scripts/setup_models.py --check` | **PASS** (4/4 required + 5/5 optional including V4 ONNX/PyTorch verified) |
| Shell & Web JS syntax | `bash -n scripts/launch_*.sh scripts/install_raspberry_pi.sh` + `node --check src/iot/web/*.js` | **PASS** (exit 0) |
| Browser E2E test | `bash /tmp/argus-p23-browser/run.sh` | **PASS** (fresh demo, sound dedup, urgent/recent limits, 9 history cards, refresh, 390px/1280px, 0 runtime errors) |
| Legacy CLI smoke | `main.py`, `run_argus.py --no-camera --demo --headless --no-dashboard --max-frames 3`, `run_simulator.py --mode keyboard --no-camera --headless --max-frames 3` | **PASS** (exit 0, physical motor `STOP`) |
| V4 Eye Lab headless | `run_eye_diagnostic.py --gaze-backend gazenet_v4_onnx --headless --max-frames 3` | **PASS** (opened HP TrueVision camera, `fallback=False`) |
| Unified platform health/demo | `run_p20_platform.py health` & `demo` | **PASS** (5/5 demo scenarios; health still reports `gaze_primary: gazenet_ds_cnn_onnx`) |

---

## 3. Classification of Existing Work

### Completed and Verified
- **GazeNet V4 Integration & Camera Selection:** `src/gaze/gaze_net_v4.py`, `src/gaze/v4_release.py`, `src/camera/devices.py`, `configs/gaze_model_registry.json`, `models/MODEL_MANIFEST.json`, `tests/test_v4_model_and_camera.py`.
- **Three-Page Patient Dashboard Core (`reach3` & `reach_horizontal`):** `REACH_PAGES` (Food/Water/Washroom/Next, Medicine/Pain/Help/Next, Yes/No/Family/Home), `Controls` (`Reset Eyes`, `Pause Selection`, `Recalibrate`, `Back`), `Resume Selection`, fresh-fixation & same-position rearm guards, auto-scan disabled by default, independent calibration gates (`src/iot/reach_calibration.py`), verified by `tests/test_p23_1_reach.py`.
- **IoT Session Isolation & Care V3 Core:** `src/iot/sessions.py`, `LocalIoTStateStore` (`session_mode="demo"|"persistent"`), `src/iot/web/care.{html,css,js}`, urgent/recent 4-card split, simulated 30s escalation, quick replies, theme/language toggle, mobile-responsive layout, verified by `tests/test_p23_1_reach.py` and `/tmp/argus-p23-browser/run.sh`.
- **ARGUS Brand & UI Redesign:** `src/ui/brand.py`, `assets/brand/`, `tests/test_argus_brand_ui.py`.

### Completed but Unverified (Needs Targeted Live/Integration Checks)
- **Complete ARGUS Reach Launcher Card:** `run_argus_launcher.py` launches `run_argus.py --layout reach3 --gaze-backend gazenet_v4_onnx --companion --watch --camera-consent`; live end-to-end execution with `--companion --watch` together needs explicit verification.
- **Physical Raspberry Pi 4B Deployment:** `scripts/install_raspberry_pi.sh`, `scripts/package_pi_deployment.py`, `configs/pi4_deployment.json` updated, but physical ARM64 hardware execution remains pending.

### Partially Implemented
- **Brief Compliance Details in Care V3:** `care.js` shows `POSSIBLE_SEIZURE` alerts and duration, but does not yet display the Brief's explicit 4-step seizure first-aid checklist + clinician-review disclaimer directly on active seizure cards.
- **Adjustable Dwell Duration UI:** `PatientCommunicationController` supports `dwell_s` (1.0 / 1.5 / 2.5s), but runtime/launcher exposure for easy patient/caregiver adjustment should be verified.
- **Pictogram Coverage:** `assets/pictograms/` coverage for all 9 Reach requests (`Food`, `Water`, `Washroom`, `Medicine`, `Pain`, `Help`, `Yes`, `No`, `Family`) should be verified.

### Broken or Regressed
1. **`scripts/launch_argus.sh assist` Missing `--camera-consent`:** `run_argus.py` rejects `reach3` live capture without `--camera-consent` (exit code 2), breaking `bash scripts/launch_argus.sh assist` unless manually overridden.
2. **`scripts/launch_argus.sh eye-lab` Default Backend:** Still hardcoded to `gazenet_ds_cnn_onnx` instead of `gazenet_v4_onnx`.
3. **`scripts/run_p20_platform.py health` Primary Gaze Reporting:** Still reports `"gaze_primary": "gazenet_ds_cnn_onnx"` instead of `"gazenet_v4_onnx"`.

### Not Implemented (Phase P24 Scope)
- **P24-A:** Full end-to-end real-time latency profiling (mean/median/p95/p99 across capture, landmarks, V4 ONNX, Hand V2, temporal, rendering, physics, 1/2/4 threads) and pipeline optimizations.
- **P24-B:** Systematic V4 eye-tracking filter evaluation (One Euro vs Adaptive EMA vs Velocity/Confidence-aware vs Fixation-aware) and calibration/vertical accuracy optimization.
- **P24-C:** Systematic Hand V2 + Standard vs Motion V4 comparison and landmark/confidence filtering optimization.
- **P24-D:** Simulator physics/rendering enhancements (frame-rate-independent smoothing, proposed vs accepted command clarity, zero-delay STOP override verification).
- **P24-E..H:** Final UI polish, complete Brief compliance audit, launcher/Pi finalization, and all P23.1 + P24 reports.

---

## 4. Next Action

Proceed to **Phase R1/R2/R3**: fix the identified regressions (`launch_argus.sh`, `run_p20_platform.py`, seizure first-aid steps in Care V3, pictogram/dwell/companion+watch checks) and verify all STOP and legacy demo paths.
