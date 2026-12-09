# P24.3 Real-Time Optimization Report

**Date:** 2026-12-08  
**Hardware:** AMD Ryzen 5 5500U, 8 GB RAM, Arch Linux (`x86_64`), Logitech Webcam C930e

---

## 1. Architectural Optimizations Implemented

1. **Asynchronous Latest-Frame Gaze Inference (`src/runtime/async_gaze.py`):**
   - `AsyncGazeInferenceWorker` runs `MediaPipeFaceLandmarker`, `TimestampBlinkDetector`, `GazeInferenceEngine` (`gazenet_v4_onnx`, 2 threads), and 7D feature extraction off the UI thread.
   - Polls `LatestFrameSlot.take_latest()` (dropping outdated frames rather than building a queue backlog), respects MediaPipe monotonic timestamp ordering, and cleanly stops on shutdown.
   - `get_latest(max_age_s=0.35)` rejects stale gaze observations (`> 350 ms`) -> `TRACKING_LOST` (never authorizes requests on stale predictions).
2. **Decoupled 30–60 FPS UI Rendering (`scripts/run_argus.py`):**
   - Removed the `slot.take_latest() is None -> continue` UI stall so `render_patient_communication_screen`, dwell animations, and `cv2.waitKey(1)` run smoothly at **`58.82 FPS`** (`1.388 ms` median, `1.804 ms` p95 at `1200x900`).
   - Guarded `annotate_live_webcam_preview()` behind `if ctrl.patient_ui.show_pip` so disabled PiP incurs zero per-frame copy/draw overhead.
3. **Mode-Specific Resource Management:**
   - `gaze_worker.set_active(ctrl.app_mode in (AppMode.COMMUNICATION, AppMode.DIAGNOSTICS))` suspends gaze inference during `MOBILITY_SIM`, while `COMMUNICATION` mode suspends hand inference.
4. **Crisp Discrete Target Stabilization (`DiscreteTargetStabilizer`):**
   - Replaced sluggish `OneEuroConfidenceGazeFilter` cross-screen glide on snapped `reach3` targets with 2-frame majority/hysteresis (`DiscreteTargetStabilizer`) + instant cancellation on `TRACKING_LOST` or 2 consecutive ambiguous frames.
