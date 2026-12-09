# P24.3 Before-and-After Benchmarks

**Hardware:** AMD Ryzen 5 5500U, 8 GB RAM, Arch Linux (`x86_64`), Logitech Webcam C930e (`640x480 MJPG`)  
**Data Files:** `reports/p24_3_before_profile.json` & `reports/p24_3_after_profile.json`

---

## 1. Live Assist Pipeline Comparison

| Metric | Before (Synchronous Loop) | After (Async Worker + Decoupled UI) | Target |
|---|---:|---:|---|
| **Camera Capture FPS (C930e)** | 29.96 FPS | **29.96 FPS** | ~30 FPS |
| **Gaze Inference Rate** | 28.74 Hz (coupled, stalled UI) | **33.23 Hz** (async worker) | 20–30 Hz |
| **UI Render Rate (`1200x900`)** | 28.74 FPS (stalled on camera/AI) | **58.82 FPS** (`1.388 ms` med / `1.804 ms` p95) | >= 30 FPS |
| **Preview Copy Overhead (`--pip` off)** | Every frame (`640x480` copy+draw) | **0 ms** (skipped when PiP off) | Zero waste |
| **Stale Prediction Protection** | None on async obs | **`max_age_s = 0.35s` -> `TRACKING_LOST`** | Reject stale |

---

## 2. Logitech C930e Capture Modes

- `640x480_MJPG`: **29.90 FPS** (Selected default)
- `640x480_YUYV`: 30.05 FPS
- `1280x720_MJPG`: 30.04 FPS
- `1280x720_YUYV`: 10.00 FPS (avoided)
