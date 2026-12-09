# NRL_ARGUS — Unified Application & Demonstration Guide

> [!IMPORTANT]
> Physical wheelchair motors remain **strictly disabled (`STOP`)** across all workflows. Any keyboard, mouse, or `--demo` simulation inputs are explicitly labelled diagnostic/simulated and cannot trigger physical actuators.

---

## 1. Quick Launch Commands

From `.` (`source .venv/bin/activate`):

```bash
# 1. Unified Desktop App (Webcam + Integrated Localhost Dashboard at http://127.0.0.1:8765)
python scripts/run_argus.py

# 2. No-Camera Interactive Mouse / Keyboard Diagnostic Mode
python scripts/run_argus.py --no-camera

# 3. Competition Demonstration Mode (Interactive GUI or Headless Verification)
python scripts/run_argus.py --no-camera --demo
python scripts/run_argus.py --no-camera --headless --demo

# 4. Communication-Only Profile (for users who cannot perform hand gestures; locks mobility tab)
python scripts/run_argus.py --communication-only --fullscreen

# 5. Raspberry Pi 4B Target Profile (7-10 inch touchscreen, cpu_threads=2)
python scripts/run_argus.py --profile pi --fullscreen --window-width 1024 --window-height 600
```

---

## 2. Application Sections & Controls

- **Top Navigation Tabs:** `[Tab]` cycles sections, or click `[F1] COMMUNICATION` / `[F2] MOBILITY SIM` / `[F3] DIAGNOSTICS`.
- **Defaults at Startup:** Starts in stationary **`COMMUNICATION`** (`DISARMED`, `STOP`). Switching tabs always disarms mobility and clears pending commands.
- **Communication (`[F1]`):**
  - Dwell (`1.5s` default) or click/press `[1]–[8]` to select (`Water`, `Meal`, `Washroom`, `Medicine request`, `Assistance`, `Repositioning`, `Emergency help`, `Cancel`), confirm (`[Enter]` / second dwell), or cancel (`[Esc]`).
  - Caregiver opens **http://127.0.0.1:8765** to inspect connection status, SQLite-backed request history, and click **Acknowledge**.
- **Mobility Simulation (`[F2]`):**
  - Starts **`DISARMED`**. Press **`[K]`** to explicitly arm simulated mobility, **`[W/A/S/D]`** or hand gestures (`POINT_UP`, `POINT_DOWN`, `POINT_LEFT`, `POINT_RIGHT`, `OPEN_PALM`), **`[E]`** for E-STOP, **`[R]`** to reset E-STOP to `DISARMED`.
- **Diagnostics (`[F3]`):**
  - Shows Startup Health Check (`Camera`, `Hand V2 Model`, `Gaze Backend`, `Calibration Grade`, `Dashboard`, `Safety State`, `Physical Motor = STOP`), **`[M]`** to toggle Mouse/Gaze, **`[C]`** for eye calibration (`python scripts/test_eye_tracking.py`).

---

## 3. Benchmarking & Colab Model Import

```bash
# Deterministic no-camera runtime benchmark:
python scripts/benchmark_integrated_runtime.py --mode deterministic --duration-s 5.0

# Longer live webcam soak benchmark (manual desktop session):
python scripts/benchmark_integrated_runtime.py --mode live --duration-s 60.0 --output reports/integrated_live_benchmark.json

# Validate & safely import trained Colab export once available (never overwrites existing weights by default):
python -c "from pathlib import Path; from src.gaze import import_colab_gazenet_bundle; print(import_colab_gazenet_bundle(Path('exports/ARGUS_GazeNet_Trained_Export.zip')))"
```
