# P24 Real-Time Optimization Report

**Date:** 2026-12-08  
**Host:** Arch Linux (`x86_64`), AMD Ryzen 5 5500U, 8 GB RAM, `.venv` Python 3.14

---

## 1. Bottlenecks Identified (Before Profiling)

1. **Patient UI Full-Frame Redraw (`render_patient_communication_screen`):** Reallocated and filled a `1200x900x3` canvas + alpha-blended cached PNG pictograms and Devanagari text strips every frame (`20.44 ms` mean, `20.90 ms` p95 at `1200x900`).
2. **Synchronous Blocking Capture in Eye Lab & Drive:** `scripts/run_eye_diagnostic.py` and `scripts/run_hand_simulator_live.py` called `camera.read()` synchronously in the main loop instead of decoupling capture via `LatestFrameSlot` (which `run_argus.py` already used). On low-light UVC capture (`100.0 ms` per frame on HP TrueVision), synchronous reads stalled UI/physics loops.

---

## 2. Optimizations Implemented

1. **Static-Base LRU UI Cache (`src/iot/patient_ui.py`):**
   - Added `_STATIC_UI_CACHE` (6-entry LRU) caching static background, card geometry, pictograms, and bilingual labels keyed by layout/theme/page/buttons.
   - Per-frame rendering copies the cached base (`base_canvas.copy()`) and redraws only active hover/candidate/pending buttons, progress bars, cursor, and status.
   - **Result (`1200x900`):** `20.44 ms` -> **`2.10 ms`** mean (`20.90 ms` -> **`1.63 ms`** p95, **12.8x faster at p95**).
   - **Result (`800x480`):** `8.91 ms` -> **`1.33 ms`** mean (`9.22 ms` -> **`1.05 ms`** p95, **8.8x faster at p95**).
2. **Non-Blocking Latest-Frame Capture (`LatestFrameSlot`):**
   - Wired `LatestFrameSlot` (`take_latest()`) into `scripts/run_hand_simulator_live.py` and `scripts/run_eye_diagnostic.py` for live cameras (while keeping deterministic direct `read()` for injected test cameras).
3. **Mode-Specific Inference & Bounded CPU Threading:**
   - `run_argus.py` runs FaceLandmarker + V4 ONNX only in `COMMUNICATION` mode and HandLandmarker + Hand V2 only in `MOBILITY_SIM` mode.
   - Benchmarked `gazenet_v4_onnx` across 1, 2, and 4 threads (`threads=2` default: `1.16 ms` mean, `1.51 ms` p95).

---

## 3. Memory & Safety Invariants

- Process RSS: `~420.0 MB` (down slightly from `425.1 MB`).
- Stale frames and tracking-loss events never authorize movement or gaze requests.
- Physical motor output remains **`STOP`**.
