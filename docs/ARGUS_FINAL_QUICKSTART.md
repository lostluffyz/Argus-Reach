# ARGUS Reach — Final Quickstart & Operator Guide

**Physical Motor Output:** Strictly `STOP` (Simulation & Communication Only).

---

## 1. Essential Launch Commands

### ARGUS Assist (Eye Control + Patient Dashboard + Integrated Care IoT)
```bash
bash scripts/launch_argus.sh assist
```
Default configuration:
- External webcam (`Logitech C930e` preferred via persistent `/dev/v4l/by-id/...` path)
- `gazenet_v4_onnx` (`--threads 2`), communication-only (`--communication-only`)
- 16-point default calibration (`--calib-points 16`), 1.5 s dwell (`--dwell-seconds 1.5`)
- Three-page four-option Reach dashboard (`--layout reach3`) with integrated Care IoT (`--lan`, fresh `--session-mode demo`)

### ARGUS Drive (Hand-Gesture Wheelchair Simulator)
```bash
bash scripts/launch_argus.sh drive
```
Uses Hand V2 (`models/hand_v2/hand_mlp_v2_selected.pt`) + `MotionV4` (`--motion-v4`). Starts `DISARMED`; `OPEN_PALM` = STOP, `CLOSED_FIST` = latched E-STOP.

### Optional Graphical Launcher
```bash
bash scripts/launch_argus.sh gui
```
The GUI `Complete ARGUS Reach` (`assist`) card launches the exact same `--communication-only` 16-point configuration as `bash scripts/launch_argus.sh assist`.

---

## 2. Calibration & Eye-Control Walkthrough

1. **Positioning:** Sit centered `45–65 cm` from the Logitech C930e with even front lighting (avoid backlight glare).
2. **Start Calibration:**
   - Press **`[4]`** for **Quick 4-Target Calibration** (recommended first check on Reach3).
   - Press **`[C]`** for **16-Point Full Calibration** (default).
   - Press **`[H]`** for **Horizontal 2-Option Accessibility Calibration** (fallback if vertical separation is weak).
   - Press **`[P]`** during calibration to **Pause / Rest Eyes** at any time; press **`[Esc]`** to cancel.
3. **Verify Approval:** Ensure the summary shows an approved layout (`reach3` / `FOCUS_4` / `HORIZONTAL-2`) before attempting eye selection.
4. **Select & Confirm:**
   - Look at **Food** -> tile highlights and dwell bar fills (`1.5 s`).
   - Confirmation screen appears (**CONFIRM: Food** on left, **Cancel** on right).
   - Look away briefly (`>0.12 s`) or toward the target, then dwell on **CONFIRM: Food** (or **Cancel**).
   - Exactly **1** request is sent to the Caregiver Smartphone URL printed in the terminal.
5. **Other Controls:**
   - **`[U]`** Switch patient profile (`p001`, `p002`, `guest`).
   - **`[R]`** Reset Eyes / clear stuck dwell.
   - **`[M]`** Toggle manual mouse demonstration mode (labelled `MANUAL_DEMO`, never misrepresented as eye control).

---

## 3. Troubleshooting

- **`DIAGNOSTIC_ONLY` / Vertical RMSE high:** Improve front lighting, keep head steady, try **`[4]`** (4-target mode) or **`[T]`** (targeted weak-region recalibration), or **`[H]`** (horizontal-only fallback).
- **Cannot select `CONFIRM: Food` after selecting `Food`:** Look away briefly (`>0.12 s`) to clear the overlap guard, then fixate on **CONFIRM: Food**.
- **Camera not opening:** Check `bash scripts/launch_argus.sh cameras` to verify the persistent `/dev/v4l/by-id/...` Logitech C930e device path.
