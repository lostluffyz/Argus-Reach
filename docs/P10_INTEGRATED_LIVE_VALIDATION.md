# NRL_ARGUS P10 — Supervised Integrated Live Human Validation Protocol

> [!IMPORTANT]
> **Physical Motors Strictly Disabled (`STOP`) & Eye/Hand Isolation Enforced**
> - **Eye Gaze:** screen cursor & caregiver communication requests ONLY.
> - **Hand Gestures:** 2D virtual wheelchair simulator ONLY (`[K]` explicit arming).
> - **ARGUS Care LAN:** read-only for mobility; use trusted local Wi-Fi only with synthetic non-sensitive requests when running plain HTTP.

## Pre-Flight Launch
```bash
cd .
# Standalone Eye Tracking Lab (recommended first for isolated cursor & dwell calibration):
.venv/bin/python scripts/run_eye_diagnostic.py --calib-points 9

# Optional Personal Eye Dataset Collection (16 targets x 2 repeats, numerical features only):
.venv/bin/python scripts/collect_personalized_gaze.py --grid-points 16 --repeats 2

# Standalone Hand Simulator (70-trial guided test):
.venv/bin/python scripts/run_hand_simulator_live.py --guided

# Full Unified System + ARGUS Care LAN Smartphone Server:
.venv/bin/python scripts/run_argus.py --lan --calib-points 9
```

## 12-Step Live Validation Checklist (Record Observed Outcomes Only)

1. **Launch ARGUS Care LAN Mode:** Start `scripts/run_argus.py --lan` and verify Startup Health JSON (`actual_motor_command="STOP"`), pairing URL, and one-time caregiver token in terminal.
2. **Connect Smartphone:** Open pairing URL on smartphone browser on the same local Wi-Fi, sign in at `/login` with the token, enable `Sound: ON (Foreground)` if desired, and confirm `LIVE` connection badge.
3. **Calibrate Eye Backend (`[C]`):** Press `[C]` in F1 Communication tab, hold head steady, and fixate each displayed dot cleanly. Verify pre-v3 backup saved in `models/gaze/backups/` and new `models/gaze/screen_calibration_geometric.json` created.
4. **Independent Gaze Validation Check:** Confirm off-grid validation passes (`CONTINUOUS_CURSOR` or `>= 90%` 4-quadrant accuracy). Note if `< 90%` triggers `DIAGNOSTIC_ONLY` (requests blocked safely).
5. **Select & Confirm `Water` Using Genuine Gaze:** Fixate `Water`, wait `1.5s` dwell ring -> hover confirm (`Pending: Water`), and verify request triggers cleanly without accidental repeat triggers.
6. **Verify Smartphone Request & Acknowledgement:** Confirm `Water` alert appears on smartphone `ARGUS Care`, foreground chime sounds once, tap **Acknowledge**, and verify acknowledgement badge appears on host UI.
7. **Enter Mobility Simulation (`F2`):** Press `[Tab]` or click `[F2] MOBILITY SIM`; confirm UI resets to `DISARMED` + `STOP` and smartphone shows `APP MODE: MOBILITY_SIM` (`Armed: NO`).
8. **Explicitly Arm Simulation (`[K]`):** Press `[K]`; verify simulator banner transitions to `ARMED [GENUINE HAND AI]` and smartphone reflects `Armed: YES` (`STOP` initially).
9. **Perform All 7 Hand Gestures:** Test `open_palm`, `closed_fist`, `point_up`, `point_left`, `point_right`, `point_down`, and `other_hand`; inspect HUD top-3 probabilities and rejection reason (`low_confidence`, `awaiting_temporal_stability`, etc.).
10. **Verify Smartphone Mobility Telemetry:** Confirm directional arrow (`▲ ▼ ◀ ▶ ■`), predicted vs stable gesture, confidence %, proposed vs accepted simulated command, model name, and `Physical Motor: STOP` update ~3 times/sec without playing chimes or creating request rows.
11. **Remove Hand & Verify Fail-Safe `STOP`:** Withdraw hand out of camera view; verify instant transition to `NO_HAND` and simulator/proposed commands halt to `STOP`.
12. **Test Latched Emergency Stop (`closed_fist` & `[E]`):** Hold `closed_fist` (or press `[E]`); verify `EMERGENCY_STOP` latches immediately, simulator stops, smartphone plays emergency transition alert cleanly, and movement stays blocked until `[R]` reset + explicit `[K]` arm.
