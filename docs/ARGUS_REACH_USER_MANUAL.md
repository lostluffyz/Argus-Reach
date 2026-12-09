# ARGUS Reach User Manual

## Quick Launch (Project Root)
```bash
cd .

# Master interactive menu (1-9)
bash scripts/launch_argus.sh

# Or direct module commands:
bash scripts/launch_argus.sh assist     # Patient Assist + Care LAN
bash scripts/launch_argus.sh drive      # Hand Gesture Mobility Simulator
bash scripts/launch_argus.sh eye-lab    # Eye Tracking & Calibration Lab
bash scripts/launch_argus.sh care       # Caregiver Smartphone Dashboard
bash scripts/launch_argus.sh watch      # Experimental Watch Replay (SIMULATED)
bash scripts/launch_argus.sh companion  # Virtual Companion Window
bash scripts/launch_argus.sh health     # System Health Diagnostics
bash scripts/launch_argus.sh demo       # Complete Guided 5-Scenario Demo
bash scripts/launch_argus.sh tests      # Compile & Full Regression Suite
```

## Patient Communication (`ARGUS Assist`)
- **Layouts (`[L]`):** `focus4` (4 large quadrants), `horizontal2` (left/right zero-vertical sweep), `paginated9` (all 9 requests across 3 pages with dwell `Next Page` & `Rest Eyes`), `diagnostic`, `legacy`, and gated `grid9`.
- **Dwell (`[D]`):** Cycles `1.0s`, `1.5s`, `2.5s`. Looking off-tile or off-screen resets dwell; blinking pauses without resetting.
- **Rest Eyes (`[Z]`):** Pauses gaze selection until non-gaze resume (`[Z]`, `Space`, or Caregiver Dashboard).
- **Voice (`--tts`) & Themes (`[T]`):** Offline EN/HI speech via `espeak-ng`; Dark / Light / High-Contrast themes.

## Caregiver Dashboard (`ARGUS Care`)
- Open the printed URL (e.g., `http://<LAN_IP>:8765`), sign in with the private token, and view **Latest Request**, **Urgent Safety Alerts**, **Quick Replies** (`Someone is coming`, `Please wait`, `Request received`, `Assistance provided`), **Resolve**, **Reminders**, **Watch Status**, and **CSV Export**.

## Safety Rules
- Physical motors remain permanently **STOP** (`DryRunMotorDriver`, `hardware_enabled=False`).
- Mobility simulation starts `DISARMED`, requires explicit `[K]` arming inside Drive mode, and locks on urgent `Help` / `Pain` / Watch alerts until resolved.
