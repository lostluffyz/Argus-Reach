# P24 Final Readiness Report

**Date:** 2026-12-08  
**Platform:** ARGUS Reach (`v0.1.0-alpha`)  
**Status:** Software & Simulation Ready (`STOP` Physical Motor Invariant Enforced)

---

## 1. Final Validation Summary

| Check | Scope | Result |
|---|---|---|
| Bytecode compilation (`compileall`) | `src scripts tests main.py` | **PASS** (exit 0) |
| Full automated test suite | `.venv/bin/python -m unittest discover -s tests -v` | **PASS (`232 / 232` in `122.073s`, 0 skipped)** |
| Model SHA-256 verification | `scripts/setup_models.py --check` | **PASS (9/9 verified)** |
| Shell & Web JS syntax | `bash -n` + `node --check` | **PASS** |
| Care V3 Browser E2E | `bash /tmp/argus-p23-browser/run.sh` (390px & 1280px) | **PASS (0 runtime errors)** |
| Real-time endurance (`60s`) | `scripts/run_realtime_endurance_test.py --mode 60s` | **PASS (`60.114s`, `0` errors, `0` unexpected moves)** |
| Pi runtime dry diagnostic | `scripts/diagnose_pi_runtime.py --probe-camera` | **PASS** (HP TrueVision `640x480`, `9/9` models, `STOP`) |

---

## 2. Final Model & Safety Decisions

- **Default Gaze Backend:** `gazenet_v4_onnx` (`1.155 ms` mean / `1.508 ms` p95 at 2 CPU threads), with `gazenet_v4_pytorch`, `gazenet_ds_cnn_onnx` (V1), and `geometric` preserved as explicit backups.
- **Hand Recognition:** `models/hand_v2/hand_mlp_v2_selected.pt` (`0.1485 ms` model-only mean / `0.3065 ms` p95) paired with `--motion-v4` (`0.67%` false movement rate, `100.0%` stop safety rate on `p001` `s05`/`s06`).
- **Physical Safety:** Physical motor output remains strictly **`STOP`** (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`).

---

## 3. Remaining Honest Limitations (Not Claimed as Completed)

1. **Physical Raspberry Pi 4B (`aarch64`) Hardware Run:** Not yet benchmarked on physical ARM64/BCM2711 hardware.
2. **Physical Wheelchair & ESP32 Bench:** Motor outputs remain disabled (`STOP`); physical E-STOP and drop/stair sensors are hardware-dependent.
3. **Live Human Calibration & 30-Minute Endurance:** Automated `60s` endurance passed; full `30m` operator run and live human V4 webcam calibration trials remain operator-executed.
4. **Clinical Readiness:** Prototype is NOT a certified medical device; seizure first-aid steps and care plans require qualified clinician review.
