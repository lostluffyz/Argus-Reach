# P23.1 Three-Page Patient Dashboard Validation

**Date:** 2026-12-08  
**Scope:** Independent validation of the ARGUS Reach three-page patient communication layout (`reach3`) and horizontal fallback (`reach_horizontal`).

---

## 1. Verified Three-Page Layout (`REACH_PAGES`)

- **Page 1 — Essential Needs:** `Food` | `Water` | `Washroom` | `Next`
- **Page 2 — Health & Assistance:** `Medicine` | `Pain` | `Help` | `Next`
- **Page 3 — Communication:** `Yes` | `No` | `Family` | `Home` + secondary `Controls` entry (`REACH_PANEL_ENTRY_BOUNDS`)
- **Secondary Controls (`REACH_CONTROLS`):** `Reset Eyes`, `Pause Selection`, `Recalibrate`, `Back`
- **Paused State:** `Resume Selection` (requires explicit approval / caregiver or keyboard Space fallback)

---

## 2. Navigation, Dwell & Safety Gates Verified

| Requirement | Implementation | Verification |
|---|---|---|
| Fresh session starts on Page 1 | `PatientCommunicationController(layout_mode="reach3")` initializes `reach_page=0` | `tests/test_p23_1_reach.py` |
| `Next` & `Home` gaze dwell navigation | `_reach_navigate` transitions pages without emitting Caregiver requests | `tests/test_p23_1_reach.py` (`requests == []`) |
| Same-position rearm guard | `_reach_transition` clears dwell, sets `_reach_release_target` & `_rearm_cooldown_remaining_s` | `tests/test_p23_1_reach.py` (50 ticks on same coords stays on Page 2) |
| Auto-scan disabled by default | `auto_scan_pages = False` for `REACH_LAYOUTS` | `tests/test_p23_1_reach.py` |
| All 9 canonical requests + Confirm/Cancel | `Food, Water, Washroom, Medicine, Pain, Help, Yes, No, Family` | `tests/test_p23_1_reach.py` (both `reach3` and `reach_horizontal`) |
| `Reset Eyes` preserves calibration | `reset_eyes()` increments `tracking_reset_seq` & clears dwell/smoothing | `tests/test_p23_1_reach.py` |
| `Pause Selection` & `Resume Selection` | Blocks ordinary gaze requests; requires `reach_resume_approved` or Space/Caregiver | `tests/test_p23_1_reach.py` |
| Independent calibration gates | `reach_layout_approvals()` in `src/iot/reach_calibration.py` | `tests/test_p23_1_reach.py` |
| Multi-theme & multi-resolution render | `dark`, `light`, `high_contrast` at `480x320`, `800x480`, `1200x900` | `tests/test_p23_1_reach.py` |

---

## 3. Physical Safety Status

- Physical motor output remains **`STOP`** (`DryRunMotorDriver` / `SerialESP32MotorDriver(hardware_enabled=False)`).
- Gaze is strictly for communication; no gaze-authorized wheelchair movement is permitted.
