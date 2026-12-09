# P24 Before-and-After Benchmarks

**Hardware:** AMD Ryzen 5 5500U, 8 GB RAM, Arch Linux (`x86_64`), `.venv` Python 3.14  
**Data Files:** `reports/p24_before_benchmarks.json` & `reports/p24_after_benchmarks.json`

---

## 1. Component Latency Comparison (ms)

| Component | Before Mean | Before p95 | After Mean | After p95 | Target |
|---|---:|---:|---:|---:|---|
| **`patient_ui_1200x900` render** | 20.4362 | 20.8994 | **2.0988** | **1.6332** | 30–60 FPS (<16.7 ms) |
| **`patient_ui_800x480` render** | 8.9079 | 9.2206 | **1.3264** | **1.0454** | 30–60 FPS (<16.7 ms) |
| **`gazenet_v4_onnx` (`threads=1`)** | 1.9553 | 2.4472 | 1.3444 | 1.7619 | < 10 ms p95 |
| **`gazenet_v4_onnx` (`threads=2`)** | 1.6369 | 2.0293 | **1.1550** | **1.5081** | < 10 ms p95 |
| **`gazenet_v4_onnx` (`threads=4`)** | 1.3721 | 1.7498 | 1.0685 | 1.6299 | < 10 ms p95 |
| **`hand_v2` model-only** | 0.1988 | 0.3279 | **0.1485** | **0.3065** | < 2 ms p95 |
| **`hand_v2` 104D feature extraction** | 1.0673 | 1.3251 | 0.7376 | 0.9687 | — |
| **`face_landmarker_640x480`** | 19.7762 | 22.2947 | 16.6359 | 18.3374 | — |
| **`hand_landmarker_640x480`** | 30.9119 | 35.9426 | 24.4346 | 27.5254 | — |
| **`simulator_physics_step`** | 0.1023 | 0.1403 | 0.0987 | 0.1458 | < 1 ms |
| **`simulator_render_1024x640`** | 11.8009 | 12.1555 | 12.3446 | 12.7346 | 30–60 FPS (<33 ms) |
| **Process RSS (MB)** | 425.11 MB | — | **420.02 MB** | — | — |

---

## 2. Live Camera Baseline (`--with-camera`)

- **Device:** `/dev/v4l/by-id/usb-Chicony_Electronics_Co._Ltd._HP_TrueVision_HD_Camera_0001-video-index0`
- **Observed Capture:** `0` dropped frames, frame age `0.0452 ms` mean (`0.0700 ms` p95), synchronous read latency `99.99 ms` mean (low-light 10 FPS exposure; decoupled from UI/physics loops via `LatestFrameSlot` in `run_argus.py`, `run_eye_diagnostic.py`, and `run_hand_simulator_live.py`).

---

## 3. Gaze Temporal Filter Before vs After

- **Before (`GazeCursorSmoother` EMA):** No 1-Euro velocity adaptation or low-confidence burst rejection.
- **After (`OneEuroConfidenceGazeFilter`):** **`69.02%` jitter reduction** (`6.53 px`), **`40.0 ms` saccade delay**, **`1.67%` overshoot**, **`0.0088` low-conf burst drift** (`6.37 us/step`).
