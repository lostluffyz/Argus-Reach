# Camera Discovery and Selection Validation Report

**Date:** 2026-12-08  
**Environment:** Arch Linux (`x86_64`), `.venv` Python 3.14, Linux V4L2  
**Live Cameras Tested:**
- **Logitech Webcam C930e (`/dev/video2`):** `/dev/v4l/by-id/usb-046d_Logitech_Webcam_C930e_6522977E-video-index0` (`CAPTURE`, `640x480`, `cfg 30.0 / meas 29.7 FPS`)
- **HP TrueVision HD Camera (`/dev/video0`):** `/dev/v4l/by-id/usb-Chicony_Electronics_Co._Ltd._HP_TrueVision_HD_Camera_0001-video-index0` (`CAPTURE`, `640x480`, `cfg 30.0 / meas 10.4 FPS`)

---

## 1. Implementation Details

1. **Dynamic V4L2 Discovery & Persistent Identifiers (`src/camera/devices.py`):**
   - `enumerate_cameras()` queries V4L2 `VIDIOC_QUERYCAP` without opening video streams, prefers `/dev/v4l/by-id` and `/dev/v4l/by-path` symlinks over numeric `/dev/videoN` indices, and classifies `CAPTURE` vs `METADATA_ONLY` (`/dev/video1`, `/dev/video3`).
   - Added `preferred_name_hint` to `choose_camera()` so external-webcam profiles prefer Logitech C930e without ever silently falling back to an internal webcam if unavailable.
   - Updated `camera_label()` to display status (`CAPTURING` / `OFFLINE`), device name, resolution (`WxH`), configured FPS (`cfg`), measured capture FPS (`meas`), and persistent device source.
2. **Desktop External Webcam Profile (`configs/argus_reach_profiles.json`, `scripts/run_argus.py`):**
   - Added `"desktop_external_webcam"` profile (`camera_source: "external_logitech_c930e"`, `gaze_backend: "gazenet_v4_onnx"`, `assist_layout: "reach3"`, `physical_motors_enabled: false`).
   - Wired `preferred_name_hint="C930e"` in `scripts/run_argus.py` when `desktop_external_webcam` is active without an explicit `--camera-index` or `--camera-device`.
3. **Launcher Camera Selector (`scripts/run_argus_launcher.py`):**
   - Camera selector lists `"Auto · first capture camera"` plus each `CAPTURE` device (`{device.name} · video{device.index} (CAPTURE)`), excludes `METADATA_ONLY` nodes, supports live `Refresh`, and preserves unavailable selections without silent fallback.
4. **Disconnection, Reconnection & Safety (`src/camera/opencv_camera.py`, `src/gaze/calibration_registry.py`):**
   - `OpenCVCamera` retries only its original `device.source` / `device.identity` on USB disconnect and refuses identity changes.
   - Tracking loss suspends gaze dwell selection (`TRACKING_LOST`) and enforces `STOP` on mobility simulation.
   - `CalibrationRegistry` isolates profiles by camera identity, model checkpoint SHA-256, resolution, and screen geometry.
   - Both Arch Linux (`x86_64`) and Raspberry Pi OS (`aarch64` V4L2 `VIDIOC_QUERYCAP`) are supported.

---

## 2. LiteRT `ALREADY_EXISTS` Warning Investigation

- **Observed Warning:**
  `E0000 ... engine_factory.h:258] Failed to register engine: ALREADY_EXISTS: Engine type already exists: 3` (`third_party/odml/litert_lm/runtime/engine/engine_factory.h:170`).
- **Root Cause:** Triggered inside native C++ `MediaPipeFaceLandmarker.initialize()` (`mediapipe.tasks.python.vision.FaceLandmarker.create_from_options`) in the prebuilt `mediapipe` (`1.3.0`) wheel due to internal LiteRT-LM engine type `3` duplicate static registration.
- **Impact & Policy:** Nonfatal; both `FaceLandmarker` and `HandLandmarker` initialize (`True`) and run normally. Per policy, stderr/errors are NOT suppressed indiscriminately.

---

## 3. Validation Results

| Check | Result |
|---|---|
| `scripts/diagnose_cameras.py` | **PASS** — Detected `/dev/video0` & `/dev/video2` (`CAPTURE` + `/dev/v4l/by-id/*`) and excluded `/dev/video1` & `/dev/video3` (`METADATA_ONLY`) |
| Live `OpenCVCamera` probe (both webcams) | **PASS** — HP TrueVision `640x480 cfg 30.0 / meas 10.4 FPS`; Logitech C930e `640x480 cfg 30.0 / meas 29.7 FPS` |
| Live Eye Lab V4 (`--camera-device .../usb-046d_Logitech_Webcam_C930e_6522977E-video-index0`) | **PASS** — `cam_ok=True backend=gazenet_v4_onnx fallback=False` |
| Targeted camera/V4/launcher/P24 tests (`test_v4_model_and_camera`, `test_camera`, `test_p21_integration_and_readiness`, `test_p24_optimizations`) | **PASS (`28 / 28` in `10.962s`)** |
| Full `unittest` suite (`discover -s tests -v`) | **PASS (`233 / 233`)** |

---

## 4. Remaining Limitations

- Physical Raspberry Pi 4B (`aarch64`) hardware execution of `desktop_external_webcam` / `pi4_single_device` remains pending operator hardware testing.
- Physical motor output remains strictly **`STOP`**.
