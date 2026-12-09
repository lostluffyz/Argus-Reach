# NRL_ARGUS P11 Software Validation Report

## 1. Validation Scope
All automated unit/integration tests, 1,000-frame bounded fault/stress runs, offline launcher diagnostics, and benchmark scripts were executed inside `.` using `.venv/bin/python`. Live camera tracking validation with human subjects and physical Raspberry Pi 4B ARM64 deployment remain to be verified by the project owner.

## 2. Preserved Assets Verification
- Hand V2 baseline (`models/hand_v2/hand_mlp_v2_selected.pt`): **preserved & verified** (`checkpoint_verified`).
- GazeNet V2 Colab assets (`exports/ARGUS_GazeNet_Colab.zip`, `notebooks/ARGUS_GazeNet_Colab_Complete.ipynb`): **preserved unmodified**.
- Gaze calibration & raw datasets (`models/gaze/gaze_calibration.json`, `/home/dipesh/Downloads/MPIIFaceGaze.zip`): **preserved**.
- Physical actuation safety invariant: `DryRunMotorDriver` + `hardware_enabled=False` -> **100% STOP across all tests and stress frames**.

## 3. Bounded 1,000-Frame Stress & Fault-Injection Results
Executed via `scripts/run_p11_benchmark_and_qa.py` (`reports/P11_PERFORMANCE_BENCHMARK.json`):
- **Frames Executed**: `1,000`
- **Faults Injected**: `60` (periodic dropped camera frames `CameraStatus.READ_FAILED`, stale timestamps, and `NaN` confidence `HandPrediction` records)
- **Unhandled Exceptions**: `0`
- **Physical Motor `STOP` Violations**: `0`
- **Step Latency (Laptop CPU, 2 threads)**: `0.0415 ms` mean / `0.0526 ms` p95 (`24,074.9` effective coordinator steps/s)
- **Memory Usage (RSS)**: `263.883 MB` start -> `264.305 MB` peak/end (**`0.422 MB` growth over 1,000 frames**)

## 4. Hardened Core Runtime & Launcher Verification
- `scripts/argus_launcher.py diagnostics --headless --profile pi`: validates checkpoints, MediaPipe bundles, calibration files, CPU thermal reading (`44.0°C` on laptop test), and calibration registry count (`0` clean default), enforcing `num_threads=2` and `12.0 Hz` in `pi` profile.
- `scripts/argus_launcher.py config --profile pi`: verifies mode-aware isolation (`COMMUNICATION` pauses hand pipeline; `MOBILITY_SIM` disables eye/gaze pipeline).
- Fault recovery & corruption handling verified via unit tests covering empty/corrupted JSON calibrations, malformed NaN checkpoints, subsystem failure cooldowns, Simulator V2 course presets & fault safe-stops, ARGUS Assist EN/HI/keyboard/predictor workflows, and ARGUS Care priority/CSV/analytics endpoints.
