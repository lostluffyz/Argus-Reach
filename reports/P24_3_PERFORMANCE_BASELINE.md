# P24.3 Performance Baseline Report

**Date:** 2026-12-08  
**Hardware:** AMD Ryzen 5 5500U, 8 GB RAM, Arch Linux (`x86_64`), Logitech Webcam C930e (`/dev/v4l/by-id/usb-046d_Logitech_Webcam_C930e_6522977E-video-index0`)  
**Raw Data:** `reports/p24_3_before_profile.json`

---

## 1. Logitech C930e Capture Format Benchmark

| Resolution & Format | Opened | Reported FOURCC | Measured Capture FPS |
|---|---|---|---:|
| `640x480_MJPG` (Selected) | Yes | `MJPG` | **29.90 FPS** |
| `640x480_YUYV` | Yes | `YUYV` | 30.05 FPS |
| `1280x720_MJPG` | Yes | `MJPG` | 30.04 FPS |
| `1280x720_YUYV` | Yes | `YUYV` | 10.00 FPS |

---

## 2. Live Assist Pipeline Baseline (90 Frames, Headless)

| Component | Median (ms) | p95 (ms) | Max (ms) |
|---|---:|---:|---:|
| `face_landmarker` (empty/no-face baseline; ~16.6 ms w/ face) | 5.492 | 6.454 | 37.159 |
| `gazenet_v4_e2e_incl_preprocess` (no-face skip; 1.155 ms model @ 2t) | 0.015 | 0.019 | 0.035 |
| `discrete_4target` | 0.001 | 0.002 | 0.002 |
| `filter_and_fixation` | 0.015 | 0.018 | 0.026 |
| `ui_render_1200x900` | 1.121 | 1.399 | 57.888 |
| `iot_telemetry_update` | 0.076 | 0.101 | 0.161 |
| `end_to_end_frame_age` | 0.987 | 2.032 | 8.633 |
| `loop_step_total` | 6.787 | 7.868 | 64.531 |

- **Camera Measured FPS:** `29.96 FPS` | **Effective Loop Hz:** `28.74 Hz` | **Peak RSS:** `429.04 MB`

---

## 3. Confirmed Runtime Bottlenecks in `scripts/run_argus.py`

1. **UI Loop Tied to Camera Frame Arrival (`slot.take_latest()`):** When no new frame was ready (`frame is None`), `run_argus.py` slept and `continue`d, stalling UI rendering, dwell progress bars, and `cv2.waitKey(1)` responsiveness.
2. **Synchronous Inference on UI Thread:** `FaceLandmarker` + `GazeNet V4 ONNX` ran synchronously inside the UI/event loop, blocking `cv2.imshow`/`waitKey` during every inference call (`~20 ms` when a face is present).
3. **Unconditional Webcam Preview Annotation:** `annotate_live_webcam_preview()` copied and drew on a `640x480` frame every loop iteration even when `--pip` was disabled.
4. **Synchronous IoT/Watch/Companion Work on UI Thread:** Heartbeat, snapshot, and Watch steps ran inline on the UI thread.
