# NRL_ARGUS P12 Software Validation Report

## 1. Validation Scope & Honesty Statement
All automated unit tests, injectable-camera frame-loop integration tests, 1,000-frame bounded fault/stress runs, model registry audits, and CPU microbenchmarks were executed locally on **Arch Linux (`x86_64`, AMD Ryzen 5 5500U, bounded `<= 2–4` threads)** inside `.venv`.
- **Not Completed / Pending External Hardware or Artifacts:**
  - Live human webcam desktop validation in KDE XWayland (`screen_calibration_<backend>.json` not yet recorded live).
  - Full-dataset Colab deployment ZIP import (`gazenet_ds_cnn_full`, `gazenet_mobilenetv3_full`, and `.onnx` exports remain `AWAITING_IMPORT`; zero model files fabricated).
  - Actual Raspberry Pi 4 Model B (`aarch64`) on-device hardware timing and ESP32 physical bench wiring (`hardware_enabled=False`, physical motors strictly **`STOP`**).

## 2. Preserved Assets & Safety Invariant Verification
- **Hand V2 (`models/hand_v2/hand_mlp_v2_selected.pt`):** preserved & verified (`22,151` params, `104D` schema; `91.0%` accuracy on single-participant `p001` `s06` — NOT represented as cross-user accuracy).
- **Stage B GazeNet (`models/gaze_net_exp/stage_b_15000/argus_gazenet_stage_b_ds_cnn.pt`):** preserved & verified (`97,146` params, SHA-256 `31aa1ad483d213f38d38f47b41e37ea53f892e8b1653ab605b05b3e10be9ae77`, `5.3556°` val / `5.9333°` test).
- **Colab Packages & Calibration Backups:** `exports/ARGUS_GazeNet_Colab.zip`, `exports/ARGUS_GazeNet_V3_Colab.zip`, `models/gaze/gaze_calibration.json`, and `models/gaze/backups/` preserved untouched.
- **Physical Motor Invariant:** `DryRunMotorDriver` + `hardware_enabled=False` → **0 `STOP` violations across 1,000 stress frames and all test suites**.

## 3. Measured P12 Benchmark Results (Laptop CPU, `threads=2`)
From [P12_PERFORMANCE_BENCHMARK.json](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/P12_PERFORMANCE_BENCHMARK.json) and [P12_MODEL_INTEGRATION_REPORT.json](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/P12_MODEL_INTEGRATION_REPORT.json):

- **1,000-Frame Bounded Fault/Stress Test (`60` injected faults: frame drops, stale timestamps, `NaN` confidence):**
  - Unhandled exceptions: `0` | Physical `STOP` violations: `0`
  - Step latency: **`0.0466 ms`** mean / **`0.0687 ms`** p95 (`21,461.2` coordinator steps/s)
  - RSS memory: `304.133 MB` → `304.598 MB` (**`0.465 MB`** growth)
- **Temporal Gaze Stabilization (Deterministic Trajectory, unfiltered jitter `0.01987` norm):**
  - `one_euro`: **`6.62 px`** (`68.57%` reduction), `40.0 ms` acq, `2.59%` overshoot, `40.0 ms` settling, `10.0 ms` recovery, `0` false dwells, `760.0 ms` e2e selection, `6.51 us/step`.
  - `kalman_2d`: `5.95 px` (`71.78%` reduction), `200.0 ms` acq, `2.69%` overshoot, `240.0 ms` settling, `0` false dwells, `880.0 ms` e2e selection, `99.25 us/step`.
  - `adaptive_ema`: `8.29 px` (`60.68%` reduction), `40.0 ms` acq, `4.0%` overshoot, `80.0 ms` settling, `0` false dwells, `760.0 ms` e2e selection, `3.08 us/step`.
  - `velocity_fixation`: `12.09 px` (`42.64%` reduction), `40.0 ms` acq, `5.76%` overshoot, `40.0 ms` settling, `0` false dwells, `760.0 ms` e2e selection, `3.02 us/step`.
- **Stage B GazeNet FP32 vs Dynamic INT8 (`threads=2`, laptop x86 estimate):**
  - FP32: `5.998 ms` | INT8 Linear: `6.669 ms` | Mean parity diff: **`0.14945°`** (`max 0.25484°`, parity passed; not auto-promoted).
- **Hand V2 FP32 vs Dynamic INT8 (`threads=2`, laptop x86 estimate):**
  - FP32: `0.0716 ms` | INT8 Linear: `0.1895 ms` | Argmax agreement: `98.44%` (`mean_logit_abs_diff=0.00511`).
- **Motion V4 Transition Latency (`s06` 25 Hz stream):**
  - Movement onset hysteresis (`3` frames): `120.0 ms` | `open_palm` `STOP`: **`1` frame (`40.0 ms`)** | `closed_fist` `E-STOP`: **`1` frame (`40.0 ms`)**.
- **Hybrid Gaze Development Probe (Deterministic 40-sample outlier test, `promoted_as_default=False`):**
  - Single backends: `gazenet_ds_cnn=0.0378`, `geometric=0.0565`, `gazenet_mobilenetv3=0.1094` vs `hybrid_gaze_v2=0.0244` norm RMSE.
