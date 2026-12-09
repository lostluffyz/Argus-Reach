# P25 Real-Time Performance Profile

**Hardware:** Arch Linux, AMD Ryzen 5 5500U, 8 GB RAM, Logitech Webcam C930e (`640x480 MJPG`)

## 1. Measured Async Assist Pipeline (Logitech C930e + GazeNet V4 ONNX)

| Threads | Camera Capture FPS | Unique Gaze Updates (Hz) | UI Loop (Hz) | Obs Age Median / p95 (ms) | UI Render Median (ms) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 30.1 | 28.4 | 172.7 (unthrottled) | 45.2 / 60.3 | 1.34 | 428.9 |
| 2 | 30.1 | 26.7 | 171.2 (unthrottled) | 46.4 / 63.4 | 1.36 | 449.1 |
| 4 | 30.1 | 27.2 | 172.9 (unthrottled) | 44.7 / 65.6 | 1.41 | 449.1 |

## 2. Isolated Model & Component Latencies

- **MediaPipe FaceLandmarker (`640x480`):** median `22.72 ms`, p95 `25.44 ms`
- **GazeNet V4 ONNX (`models/gaze_net/v4/argus_gazenet_v4_best.onnx`):**
  - `threads=1`: median `1.999 ms`, p95 `2.611 ms`
  - `threads=2`: median `1.617 ms`, p95 `2.087 ms` (**selected default for `assist`**)
  - `threads=4`: median `1.378 ms`, p95 `1.942 ms`
- **`render_patient_communication_screen` (`1222x917`):** median `0.99 ms`, p95 `2.12 ms` (1.34–1.41 ms inside live loop)

## 3. Optimizations Applied in P25

- Removed HandLandmarker (`num_hands=2`), HandMLP, `ARGUSWatchMonitor`, and `VirtualCompanionController` from default `bash scripts/launch_argus.sh assist` (`--communication-only`).
- Rate-limited camera/window identity checks (`capture_signature`, `query_active_window_size`) from every frame to `0.5 s` intervals with cached window geometry and 2-check hysteresis (>8 px delta).
- Rate-limited `resource.getrusage` RSS polling to `0.5 s`.
- Paced the GUI event loop to ~60 Hz (`15 ms` frame budget after `cv2.imshow` / `cv2.waitKeyEx(1)`) to eliminate 170+ Hz CPU busy-spin contention with `AsyncGazeInferenceWorker`.
