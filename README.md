# NRL_ARGUS (`v0.1.0-alpha`)

**Assistive Eye-Gaze Patient Communication, Accessible Bilingual UI, Hand-Gesture Wheelchair Simulator, Caregiver Smartphone Hub, and Experimental Edge Safety Monitoring Platform**

---

## 1. Project Overview

**NRL_ARGUS** (evolving into **ARGUS Reach**) is a modular Python assistive robotics software platform built for two strictly isolated responsibilities:
1. **Patient Communication (`ARGUS Assist` + `ARGUS Care` + `ARGUS Companion`):** Webcam-based eye-gaze dwell communication with English/Hindi (`Devanagari`) pictograms, two-step Confirm/Cancel verification, caregiver web dashboard acknowledgements/replies, and optional offline speech announcements.
2. **Wheelchair Mobility Simulation (`ARGUS Drive`):** Hand-gesture-controlled 2D differential-drive simulator featuring explicit local arming, temporal gesture confirmation, zero-delay emergency `STOP`, obstacle/tracking-loss disarms, and latched recovery.

---

## 2. Problem Addressed

Speech-impaired or motor-impaired individuals often struggle to trigger reliable digital alerts from affordable commodity webcams without false activations ("Midas touch" dwell errors) or rigid clinical hardware. Simultaneously, early-stage assistive mobility models require a strict software safety sandbox where physical actuators stay **completely disabled (`STOP`)** during algorithm, calibration, and caregiver IoT validation.

---

## 3. Intended Users

- **Experimental Research Patient / Operator:** Uses eye gaze (`Focus4`, `Horizontal2`, or `Paginated9`) or mouse fallback to send clear bilingual care requests and toggle `Rest Eyes`.
- **Caregivers / Family Members:** Receives prioritized requests on a trusted local Wi-Fi smartphone browser (`ARGUS Care`), acknowledges or resolves alerts, sends quick replies back to the patient UI, and schedules gentle reminders.
- **Robotics & Accessibility Researchers:** Evaluates computer-vision pipelines, per-layout screen calibration, edge CPU latency, and simulated human-in-the-loop safety state machines.

---

## 4. Prototype and Research Status

> [!CAUTION]
> **Experimental Research Prototype (`v0.1.0-alpha`):** NRL_ARGUS is **NOT a certified medical device**, has **NOT undergone clinical validation**, and is **NOT approved for unsupervised wheelchair driving**. Physical wheelchair motor outputs remain unconditionally **`STOP`** (`DryRunMotorDriver` / `SerialESP32MotorDriver(hardware_enabled=False)`). Live human eye calibration trials, multi-participant hand trials, and physical Raspberry Pi 4B (`aarch64`) hardware runs remain pending operator execution.

---

## 5. Main Features

- **9 Canonical Patient Intents + Rest Eyes:** `Help`, `Pain`, `Water`, `Food`, `Toilet`, `Medicine`, `Yes`, `No`, `Family`, plus safe pause/resume `Rest Eyes`.
- **Bilingual English + Hindi Pictograms:** Locally generated high-contrast PNG pictograms (`assets/pictograms/`) and Devanagari labels with `dark`, `light`, and `high_contrast` themes.
- **8-Step Gaze Dwell Selection:** Candidate highlighting -> live `HOLD XX%` dwell progress (`1.0s`, `1.5s`, `2.5s` presets) -> blink pause / tracking-loss & saccade reset -> 50/50 **`CONFIRM` / `Cancel`** -> deduplicated Care Hub transmission -> spoken caregiver reply.
- **Layout-Specific Calibration Gating:** Strict validation ensures 4-quadrant calibration unlocks `focus4` only (never `paginated9`), while `horizontal2` offers a full 9-request accessible fallback whenever vertical gaze error is too high (`RMSE > 0.070`).
- **Fullscreen Calibration Wizard:** Guided settle/capture phases, live face/eye/lighting/head pose checks, quadrant error tiles, and `[T]` targeted weak-region recalibration.
- **Hand-Only Mobility Simulator (`STOP` Physical Output):** Supports both desktop and bounded Raspberry Pi modes with zero-delay `OPEN_PALM`/`CLOSED_FIST` stops.

---

## 6. Six ARGUS Modules

| Module | Package / Entrypoint | Role |
| :--- | :--- | :--- |
| **1. ARGUS Assist** | `src/iot/patient_ui.py`, `scripts/run_argus.py` | Accessible eye-gaze & manual bilingual communication UI + Calibration Wizard |
| **2. ARGUS Drive** | `src/hand/`, `src/fusion/`, `src/sim/`, `scripts/run_hand_simulator_live.py` | Hand-only 2D wheelchair simulator (`STOP` physical hardware invariant) |
| **3. ARGUS Care V3** | `src/iot/dashboard.py`, `src/iot/protocol.py`, `scripts/run_dashboard.py` | Loopback/LAN-authenticated caregiver smartphone web dashboard + SQLite store |
| **4. ARGUS Watch** | `src/reach/watch.py`, `scripts/run_watch_replay.py` | **Experimental / Non-Diagnostic** camera health & replay cue monitoring (`SIMULATED`/`RECORDED`) |
| **5. ARGUS Companion** | `src/reach/companion.py`, `scripts/run_companion.py` | 11-state animated bedside virtual robot-face & speech companion (zero webcam contention) |
| **6. ARGUS Link** | `src/reach/mqtt_transport.py`, `src/hardware/esp32_protocol.py` | Hardened MQTT ACL/privacy bridge & disabled UART hardware contract |

---

## 7. System Architecture

- **Vision & Inference (`src/camera`, `src/eye`, `src/gaze`, `src/hand`):** OpenCV UVC capture (`640x480 MJPG`), MediaPipe Tasks (`FaceLandmarker`, `HandLandmarker`), ONNX Runtime / PyTorch gaze estimation, `104D` isotropic hand classifier, and per-checkpoint-SHA-256 screen calibration registry.
- **State, Safety & Simulation (`src/fusion`, `src/runtime`, `src/sim`):** Bounded CPU threading, `LatestFrameSlot` zero-backlog frame buffer, `CentralApplicationController`, `MultimodalSafetyStateMachine`, `DifferentialDriveSimulator`, and portable path resolution (`src/runtime/paths.py`).
- **Caregiver IoT & Reach Events (`src/iot`, `src/reach`):** Local SQLite state store, bearer-token LAN authentication, speech queue (`src/reach/speech.py`), typed `ReachEvent` bus, and Watch supervisor.

---

## 8. AI Models

Models are excluded from Git binary history and verified by SHA-256 via `models/MODEL_MANIFEST.json` and `scripts/setup_models.py`:
- **MediaPipe `FaceLandmarker` (`float16` v1):** `478` face/iris landmarks + facial transform matrix (**Apache-2.0**, downloaded from Google MediaPipe storage).
- **MediaPipe `HandLandmarker` (`float16` v1):** `21x3` hand keypoints + handedness (**Apache-2.0**, downloaded from Google MediaPipe storage).
- **ARGUS-GazeNet DS-CNN ONNX (`argus_gazenet_best.onnx`):** `97,146` params (`420,446 B`), dual `64x96` eye crops + `8D` facial geometry -> `[yaw_rad, pitch_rad]` (trained on `MPIIFaceGaze`, private non-commercial provisioning).
- **Hand V2 MLP (`hand_mlp_v2_selected.pt`):** `22,151` params (`95,721 B`), `104D` palm-anchored flexion/geometry classifier across 7 classes (`v2_7class`, private single-participant `p001` provisioning).

---

## 9. Verified Performance Metrics & Honest Limitations

- **Full Automated Suite (P23.1/P24 on Arch Linux Ryzen 5 5500U with provisioned local models):** **`232 / 232` tests passed** in **`122.073s`** (`0` failures, `0` errors, `0` skipped).
- **Clean Public Staging Suite (no private data or unapproved weights):** Verified cleanly via `.github/workflows/ci.yml` + `reports/P22_CLEAN_RELEASE_VALIDATION.md`.
- **Laptop CPU Microbenchmarks (Ryzen 5 5500U `x86_64`, `threads=2`, model-level inference — NOT full end-to-end live human FPS):**
  - `gazenet_ds_cnn_onnx` warm mean inference: **`1.6389 ms`** (model-level CPU measurement; MPIIFaceGaze independent test angular error `5.1002°`).
  - `Hand V2` classifier mean inference: **`0.1082 ms`** (`0.0986–0.1082 ms` model-only; `1.3076 ms` including 104D extraction).
  - Real-time synthetic endurance test (`scripts/run_realtime_endurance_test.py --mode 60s`): **`60.121s`** elapsed, `600` steps, `0` unintended moves, physical output **`STOP`** (full 30-minute endurance run remains pending).
- **Hand V2 Generalization Limitation:** Reported **`91.00%` accuracy** applies strictly to **single-participant (`p001`) held-out session (`s06`) evaluation** — it must **NOT** be cited as cross-participant accuracy across new users.
- **Raspberry Pi 4B Performance Status:** Not yet benchmarked on physical ARM64/BCM2711 hardware.

---

## 10. Supported Development & Target Platforms

- **Development Laptop:** Arch Linux (`x86_64`, KDE Plasma, AMD Ryzen 5 5500U, `8 GB RAM`, `.venv` Python `3.14` CPU PyTorch + ONNX Runtime + MediaPipe Tasks).
- **Target Edge Hardware:** Raspberry Pi 4 Model B (`4 GB RAM`, 64-bit Raspberry Pi OS `aarch64` Bookworm Python `3.11` or Trixie Python `3.13`, `.venv_pi`), USB MJPG webcam, HDMI monitor, private Wi-Fi.

---

## 11. Repository Structure

```text
NRL-ARGUS/
├── README.md                  # Public overview & verified instructions
├── CHANGELOG.md               # v0.1.0-alpha release notes
├── SECURITY.md                # Network, privacy, MQTT & safety security policy
├── CONTRIBUTING.md            # Development workflow & safety rules
├── THIRD_PARTY_NOTICES.md     # Third-party library & asset licenses
├── requirements.txt           # Desktop CPU runtime requirements
├── requirements_pi.txt        # Raspberry Pi 4B ARM64 lean runtime manifest
├── main.py                    # Offline dry-run safety verification entrypoint
├── configs/                   # Profiles, vocabularies & gaze registry metadata
├── assets/pictograms/         # Original high-contrast UI icons (CC0/MIT compatible)
├── models/MODEL_MANIFEST.json # SHA-256 model provisioning manifest (weights excluded)
├── src/                       # Core modules (camera, eye, gaze, hand, fusion, sim, iot, reach, runtime)
├── scripts/                   # Launchers, installers, model provisioning, diagnostics & benchmarks
├── tests/                     # Automated unit & integration tests
├── docs/                      # Quickstart, Pi guide, command reference & licensing docs
└── .github/workflows/ci.yml   # Public model-independent GitHub Actions CI
```

---

## 12. Installation on Arch Linux (Development Host)

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/NRL-ARGUS.git
cd NRL-ARGUS
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install onnxruntime pillow
```

---

## 13. Installation on Raspberry Pi OS 64-bit (`aarch64`)

Complete step-by-step instructions: [docs/RASPBERRY_PI_INSTALLATION.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/RASPBERRY_PI_INSTALLATION.md).

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/NRL-ARGUS.git
cd NRL-ARGUS
bash scripts/install_raspberry_pi.sh
source .venv_pi/bin/activate
```

---

## 14. Model Setup & Integrity Verification

```bash
# Download official Apache-2.0 MediaPipe landmarkers (face + hand)
python scripts/setup_models.py --download

# Transfer privately exported weights from dev laptop (.tar.gz / .zip) and verify SHA-256:
python scripts/setup_models.py --from-archive /path/to/argus_private_models.tar.gz --strict
```

---

## 15. Camera, Patient Display & Eye Calibration Setup

- Plug a single USB MJPG webcam (`/dev/video0`); only one vision application (`Assist`, `Drive`, or `Eye Lab`) may access the camera at once.
- Patient UI supports fullscreen `1200x900`, `1024x600`, and `800x480` displays with `QT_QPA_PLATFORM=xcb` on Arch KDE Plasma Wayland (`scripts/launch_argus.sh` detects desktop backend automatically).
- Inside Assist / Eye Lab, press **`[C]`** for Fullscreen Calibration (`9` or `16` points), **`[T]`** for Targeted Weak-Region recalibration, **`[H]`** for 3-point Horizontal calibration, or **`[M]`** for Mouse fallback.

---

## 16. Primary Launch Commands (Daily Use)

```bash
cd .

# 1. Eye-Controlled Patient Communication (GazeNet V4 ONNX, reach3, 16-pt calib, Care IoT + LAN, Logitech C930e)
bash scripts/launch_argus.sh assist

# 2. Hand-Gesture Wheelchair Simulator (Hand V2 + Motion V4, Logitech C930e, physical motor STOP)
bash scripts/launch_argus.sh drive

# 3. Optional Graphical Master Launcher
bash scripts/launch_argus.sh gui
```

### Advanced / Diagnostic Commands

Exact CLI reference: [docs/COMMAND_REFERENCE.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/COMMAND_REFERENCE.md) and [docs/P24_FINAL_APPLICATION_GUIDE.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/P24_FINAL_APPLICATION_GUIDE.md).

- **Standalone Eye Lab (V4 ONNX / V1 backup):** `bash scripts/launch_argus.sh eye-lab`
- **Standalone Caregiver Hub:** `bash scripts/launch_argus.sh care --lan --port 8765`
- **ARGUS Companion / Watch Replay:** `bash scripts/launch_argus.sh companion --dashboard-url http://127.0.0.1:8765 --tts`, `bash scripts/launch_argus.sh watch`
- **Diagnostics & Checks:** `bash scripts/launch_argus.sh health`, `bash scripts/launch_argus.sh cameras`, `bash scripts/launch_argus.sh models --check`, `bash scripts/launch_argus.sh demo`
- **Raspberry Pi Diagnostics & CPU Benchmark:**
  ```bash
  python scripts/diagnose_pi_runtime.py --config configs/pi4_deployment.json
  python scripts/benchmark_pi_performance.py --config configs/pi4_deployment.json --iters 20
  ```

---

## Experimental GazeNet V4 and camera selection

The launcher uses V1 DS-CNN ONNX by default. Use the camera selector and choose V4 ONNX or V4 PyTorch for experimental gaze communication. Run `bash scripts/launch_argus.sh cameras` to distinguish capture nodes from metadata nodes. The testing guide includes private provisioning, stable camera paths, calibration and Raspberry Pi steps. [GazeNet V4 testing guide](docs/V4_COMPLETE_TESTING_GUIDE.md)

---

## 17. Testing & Updating From GitHub

```bash
# Syntax + shell + unit tests:
python -m compileall -q src scripts tests main.py
bash -n scripts/launch_argus.sh scripts/launch_intel_demo.sh scripts/install_raspberry_pi.sh
python -m unittest discover -s tests -v

# Pull verified updates:
git pull --ff-only origin main
python scripts/setup_models.py --check --strict
```

---

## 18. Troubleshooting Summary

- **Companion shows `AUTH NEEDED (401)`:** Assist was started with `--lan`; relaunch Companion with `--prompt-auth-token` (or omit `--lan` for local loopback).
- **Headless Pi SSH GUI failure:** Connect an HDMI display (`DISPLAY=:0`) or pass `--headless` / run `care`, `health`, `diagnose`, or `demo`.
- **Missing model errors:** Run `python scripts/setup_models.py --check` to see which `.task`, `.onnx`, or `.pt` file needs provisioning.
- **Qt plugin error on Arch Plasma Wayland:** Keep `QT_QPA_PLATFORM=xcb` (handled automatically by `scripts/launch_argus.sh`).

---

## 19. Security, Privacy & Safety Constraints

See [SECURITY.md](https://github.com/lostluffyz/Argus-Reach/blob/main/SECURITY.md):
- Never expose unauthenticated `ARGUS Care` to the public internet.
- Physical wheelchair motors stay **`STOP`** everywhere; gaze cannot drive mobility; remote `/api/motor*` returns `HTTP 403`; raw camera frames and landmarks are never transmitted over Care HTTP or MQTT.

---

## 20. Model & Dataset Licensing

- **Public Git Policy:** Binary weights (`.pt`, `.onnx`, `.task`, `.npz`), raw participant `p001` files, calibration registries, and `MPIIFaceGaze` assets are excluded from public Git commits.
- **License Decision & Third-Party Attribution:** See [THIRD_PARTY_NOTICES.md](https://github.com/lostluffyz/Argus-Reach/blob/main/THIRD_PARTY_NOTICES.md), [docs/DATASET_LICENSES.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/DATASET_LICENSES.md), [docs/MODEL_LICENSES.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/MODEL_LICENSES.md), and [docs/LICENSE_DECISION.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/LICENSE_DECISION.md).

---

## 21. Research Limitations, Contributing & Roadmap

- **Limitations:** Single-participant (`p001`) hand data; vertical webcam gaze noise under poor lighting; no clinical validation or physical Pi 4B/ESP32 field benchmarking yet.
- **Contributing:** See [CONTRIBUTING.md](https://github.com/lostluffyz/Argus-Reach/blob/main/CONTRIBUTING.md).
- **Roadmap:** Owner source license decision -> physical Raspberry Pi 4B `aarch64` setup & benchmark -> live human calibration & smartphone LAN trial -> Google Colab GazeNet V4 GPU evaluation & gated promotion ([docs/GITHUB_PUBLISHING_GUIDE.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/GITHUB_PUBLISHING_GUIDE.md)) -> multi-participant (`p002..p010+`) hand dataset collection.
