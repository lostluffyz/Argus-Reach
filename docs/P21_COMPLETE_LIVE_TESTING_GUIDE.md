# P21 — Complete Live Operator Testing Guide

> **Authoritative Scope & Safety Reminder:**
> - Physical motor output MUST remain **`STOP`** (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`).
> - Gaze is strictly for communication — NEVER drives wheelchair motion.
> - Mobility always starts **`DISARMED`**, requires explicit local arming `[K]` inside `DRIVE`, locks immediately on urgent safety alerts (`Help`, `Pain`, or high-confidence Watch urgent cues), and resets from `EMERGENCY_STOP` back to **`DISARMED`** (never auto-rearms).
> - **ARGUS Watch** is **EXPERIMENTAL & NON-DIAGNOSTIC**. Never represent recorded/simulated cues as medical diagnosis.

---

## 1. Quick Verification Commands (Pre-Session Smoke)

Run these from `.` inside `.venv`:

```bash
.venv/bin/python -m compileall -q src scripts tests main.py
.venv/bin/python -m unittest discover -s tests -v
bash -n scripts/launch_argus.sh scripts/launch_intel_demo.sh
```

---

## 2. Launching ARGUS Reach Modules

### Option A: Terminal Menu Launcher
```bash
bash scripts/launch_argus.sh
```
Select options `1`–`9` (or subcommands: `assist`, `drive`, `care`, `watch`, `companion`, `eye-lab`, `health`, `demo`, `tests`, `gui`).

### Option B: Lightweight Tkinter Graphical Launcher
```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus_launcher.py
```
- Displays 9 module cards with model readiness, webcam conflict prevention (prevents launching `ARGUS Assist` + `ARGUS Drive` simultaneously on a single webcam), and Start/Stop process controls.
- For Intel competition offline demo mode, use `bash scripts/launch_intel_demo.sh`.

---

## 3. Live Session Rehearsal Workflow

1. **Eye Calibration & All 9 Patient Requests (`ARGUS Assist`):**
   ```bash
   QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py --reach-profile desktop_integrated_webcam --lan --prompt-auth-token
   ```
   - Press `[C]` to run 16-point eye gaze calibration (`FRESH_CONTINUOUS` target: validation RMSE `<= 0.070`).
   - Verify `[L]` cycles through `FOCUS_4 -> HORIZONTAL_2 -> PAGINATED_9 -> DIAGNOSTIC -> LEGACY`.
   - In `PAGINATED_9`, dwell on **Next Page** to verify gaze page navigation across Pages 1–3 covering all 9 canonical requests (`Help`, `Pain`, `Water`, `Food`, `Toilet`, `Medicine`, `Yes`, `No`, `Family`).
   - Dwell on **Rest Eyes** (or press `[Z]`): verify eye dwell selection pauses cleanly, and resume only via `[Z]`, `Space`, or Caregiver Dashboard **Resume Gaze** (`/api/patient/resume_rest`).
   - Toggle `[M]` for diagnostic mouse mode or enable `--tts` / `--companion` / `--mqtt` as needed.

2. **Caregiver Smartphone Pairing (`ARGUS Care`):**
   - Open the Care URL printed at startup (`http://<LAN_IP>:8765`), enter the generated bearer token at `/login`, test request receipt, audio chime toggle, **Acknowledge**, **Send Reply** (confirming patient toast + TTS announcement), and **Resolve**.
   - Test urgent safety lock: send `Help` or `Pain`, verify mobility simulator stays `DISARMED` even if `[K]` is pressed, acknowledge (still locked!), and resolve before testing `[K]`.

3. **Hand Gesture Mobility Simulator (`ARGUS Drive`):**
   ```bash
   QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_hand_simulator_live.py --mode ai --checkpoint models/hand_v2/hand_mlp_v2_selected.pt
   ```
   - Confirm simulator starts `DISARMED` and physical motor banner reads `STOP`.
   - Press `[K]` to explicitly arm simulation, test `open_palm`, `point_up`, `point_left`, `point_right`, `closed_fist` (`EMERGENCY_STOP`), and press `[R]` -> confirm it returns strictly to **`DISARMED`**.

4. **Recorded Watch Evaluation (`ARGUS Watch` — Experimental):**
   ```bash
   .venv/bin/python scripts/run_watch_replay.py --video <clip.mp4> --annotations <labels.json> --dashboard-url http://127.0.0.1:8765
   ```
   - Without `--video`, runs deterministic simulated replay (`SIMULATED`). With `--video` + `--annotations`, evaluates real frames (`RECORDED`) and computes honest clip metrics.

5. **Extended Real-Time Monotonic Endurance Test:**
   ```bash
   .venv/bin/python scripts/run_realtime_endurance_test.py --mode 5m --sample-interval-s 15
   .venv/bin/python scripts/run_realtime_endurance_test.py --mode 30m --sample-interval-s 30 --output /tmp/argus_endurance_30m.json
   ```
