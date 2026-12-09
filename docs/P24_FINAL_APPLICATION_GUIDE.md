# P24 Final Application Guide

**Platform:** ARGUS Reach (`v0.1.0-alpha`)  
**Default Gaze Backend:** `gazenet_v4_onnx` (opt-in V1 `gazenet_ds_cnn_onnx` and `geometric` preserved)  
**Hand Model:** `models/hand_v2/hand_mlp_v2_selected.pt` with `--motion-v4` safety gate  
**Hardware Invariant:** Physical motor output is strictly **`STOP`** (`DryRunMotorDriver` / `SerialESP32MotorDriver(hardware_enabled=False)`).

---

## Exact Executable Konsole Commands

```bash
cd .
```

### 1. Graphical Master Launcher (Recommended)
```bash
bash scripts/launch_argus.sh gui
```

### 2. Complete ARGUS Reach (Patient 3-Page + Care + Companion + Watch)
```bash
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_v4_onnx --threads 2 --calib-points 16 --layout reach3 --lan --companion --watch --camera-consent
```
*(Or `bash scripts/launch_argus.sh assist`, which prompts for camera consent interactively.)*

### 3. Standalone Caregiver Dashboard (`ARGUS Care`)
```bash
# Fresh Demo Session (empty start, isolated DB):
bash scripts/launch_argus.sh care --session-mode demo --lan --port 8765

# Persistent Care Session:
bash scripts/launch_argus.sh care --session-mode persistent --lan --port 8765
```

### 4. Hand Gesture Wheelchair Simulator (`ARGUS Drive` — Motion V4 + Hand V2)
```bash
bash scripts/launch_argus.sh drive
```

### 5. Advanced Eye Tracking Lab (V4 ONNX & V1 DS-CNN ONNX)
```bash
# V4 ONNX (default):
bash scripts/launch_argus.sh eye-lab

# V1 DS-CNN ONNX backup:
bash scripts/launch_argus.sh eye-lab --gaze-backend gazenet_ds_cnn_onnx
```

### 6. ARGUS Companion (Bedside Robot-Face + Speech)
```bash
bash scripts/launch_argus.sh companion --dashboard-url http://127.0.0.1:8765 --tts
```

### 7. ARGUS Watch Replay (`SIMULATED` / `RECORDED`)
```bash
bash scripts/launch_argus.sh watch
```

### 8. Diagnostics, Cameras, Models & Legacy Demo
```bash
bash scripts/launch_argus.sh health
bash scripts/launch_argus.sh cameras
bash scripts/launch_argus.sh models --check
bash scripts/launch_argus.sh demo
bash scripts/launch_intel_demo.sh
```

---

## Keyboard Shortcuts Inside Assist / Eye Lab
- `[C]` Fullscreen Calibration (5 / 9 / 16 / 25 points)
- `[T]` Targeted Weak-Region Recalibration / Theme Cycle (`dark` / `light` / `high_contrast`)
- `[H]` Horizontal-Only Calibration / Layout
- `[L]` Cycle Layout (`reach3` / `reach_horizontal` / `focus4` / `horizontal2` / `paginated9`)
- `[O]` Open Controls (`Reset Eyes`, `Pause Selection`, `Recalibrate`, `Back`)
- `[X]` Reset Eyes (clears smoothing & dwell; preserves calibration)
- `[Z]` / `[Space]` Pause / Resume Selection
- `[D]` Cycle Dwell Preset (`1.0s` -> `1.5s` -> `2.5s`)
- `[M]` Toggle Mouse Fallback
- `[Q]` Quit safely
