# NRL_ARGUS P14.1 — Live Physical Testing Guide

Run all commands from the project root in a KDE Plasma XWayland terminal (with webcam connected):
```bash
cd .
```

> [!IMPORTANT]
> Physical wheelchair motor output remains strictly **`STOP`** across every command below. Ensure even front illumination (avoid bright windows behind you) before starting gaze tests.

---

## 1. Standalone Eye Tracking Lab (P14.1 Fixed Calibration)

### Fullscreen Focus4 Pictorial Gaze Test (`16-point` Calibration)
```bash
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --fullscreen --calib-points 16
```
- Press **`[L]`** once to check `diagnostic` lighting/distance feedback (`Improve front lighting.` / `Move closer.`), then press **`[L]`** back to `focus4` or `horizontal2`.
- Press **`[C]`** to start calibration (look steadily at each target until the progress ring completes).
- Press **`[T]`** to cycle themes (`dark` / `light` / `high_contrast`), **`[I]`** to toggle optional webcam PiP, **`[` / `]`** to adjust dwell (`0.5s–4.0s`), **`[B]`** to cycle gaze backends.

### Horizontal-Only Zero-Vertical-Sweep Eye Lab
```bash
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --layout horizontal2 --horizontal-calib --fullscreen
```
- Press **`[C]`** for 3-point horizontal calibration + 2-point horizontal validation.
- **`[N]`** advances horizontal tile pages; **`[P]`** toggles auto-scan.

---

## 2. Unified Full ARGUS Application + Smartphone ARGUS Care

```bash
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --fullscreen --lan --calib-points 16
```
- **Caregiver Phone Pairing:** Open the printed `http://<LAN-IP>:8765` URL on a phone on the same Wi-Fi and enter the printed `/login` token.
- **Communication (`[F1]`):** Dwell or confirm tiles (`Water` / `Meal` / `Washroom` / `Help`) -> `[Enter]` Confirm / `[Esc]` Cancel.
- **Mobility Simulator (`[F2]` / `Tab`):** Press **`[K]`** to ARM/DISARM, **`[E]`** or `closed_fist` to latch Emergency STOP, **`[R]`** to reset E-STOP (returns strictly to `DISARMED`; press `[K]` again to rearm).

---

## 3. Standalone Live Hand Mobility Simulators (Hand V2 & Motion V4)

### Hand V2 Default (Validated `p001` Baseline)
```bash
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --checkpoint models/hand_v2/hand_mlp_v2_selected.pt
```

### Experimental Motion V4 Hybrid Safety Gate
```bash
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --motion-v4 --checkpoint models/hand_v2/hand_mlp_v2_selected.pt
```
- Show **`open_palm`** for normal `STOP`, **`point_up`/`down`/`left`/`right`** while ARMED (`[K]`) for movement, **`closed_fist`** for latched `EMERGENCY_STOP`, or hold **2 hands** in frame to verify `AMBIGUOUS HANDS` safe `STOP`.

---

## 4. Multi-Participant Hand Collection & Raspberry Pi Staging

```bash
# Collect new participant hand gestures for cross-user generalization testing
.venv/bin/python scripts/collect_hand_dataset.py --participant p002 --session s01

# Stage lightweight 12.53 MB Pi 4B bundle for ARM64 device transfer
.venv/bin/python scripts/package_pi_deployment.py --out-dir /tmp/nrl_argus_pi4_bundle --overwrite
```
