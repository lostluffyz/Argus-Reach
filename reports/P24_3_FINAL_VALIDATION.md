# P24.3 Final Validation Report

**Date:** 2026-12-08  
**Hardware Safety Status:** Physical motor output strictly **`STOP`** (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`).

---

## 1. Automated & Live-Pipeline Validation Summary

| Check | Scope | Result |
|---|---|---|
| Bytecode compilation (`compileall`) | `src scripts tests main.py` | **PASS** |
| Multi-user & realtime tests (`test_p24_3_multi_user_and_realtime.py`) | Patient A/B isolation, guest cleanup, stabilizer, stale rejection | **PASS** |
| Gaze interaction tests (`test_p24_2_gaze_interaction.py`) | 5 discrete classifiers, registry persistence, 9 requests, dwell cancel | **PASS** |
| Full automated regression suite (`discover -s tests -v`) | All unit & integration tests | **PASS (`240 / 240`)** |
| Live C930e async pipeline benchmark (`p24_3_after_profile.json`) | Real Logitech C930e + FaceLandmarker + V4 ONNX + UI | **PASS** (`29.96 FPS` cam, `33.23 Hz` AI, `58.82 FPS` UI) |

---

## 2. Operator-Assisted Multi-User Live Test Procedure (2–5 Participants)

To validate live human usability across multiple people without fabricating live-human metrics:
1. Launch `bash scripts/launch_argus.sh assist` (starts Patient 1 `p001`, Logitech C930e, GazeNet V4 ONNX, `reach3`, Care IoT + LAN).
2. **Participant 1 (`p001`):** Press `[4]` (4-Target Calibration). Record calibration duration, per-target accuracy (`TL/TR/BL/BR >= 90%`), accepted coverage, and test selecting `Food`, `Water`, `Next`, `Medicine`, `Home` (1.5s dwell + Confirm).
3. **Switch to Participant 2 (`p002`):** Press `[U]` inside Assist (or select `Patient 2 (p002)` in `bash scripts/launch_argus.sh gui`). Verify gaze selection immediately blocks (`Calibrate [4]/[C]`) with zero reuse of Participant 1's state.
4. **Participant 2 (`p002`):** Press `[4]` to calibrate for Participant 2. Record per-target accuracy, accepted coverage, false activations, and selection completion rate.
5. **Switch Back to Participant 1 (`p001`) / Guest (`guest`):** Press `[U]` to verify `p001`'s saved calibration reloads immediately and `guest` cleans up on exit.

---

## 3. Remaining Limitations

- Live multi-participant human calibration metrics (Participants 1–5) await operator execution using the procedure above; only synthetic multi-user tests and live C930e pipeline benchmarks were executed in this session.
- Physical Raspberry Pi 4B (`aarch64`) and physical ESP32 motor bench tests remain pending hardware execution.
