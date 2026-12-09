# P24 Hand Motion Optimization Report

**Date:** 2026-12-08  
**Preserved Hand Model:** `models/hand_v2/hand_mlp_v2_selected.pt` (104D MLP, 7 classes)  
**Evaluated Controllers:** Standard `HandGestureClassifier` vs `ARGUSMotionV4Hybrid`

---

## 1. Held-Out Session Comparison (`scripts/evaluate_motion_v4.py`, Participant `p001`)

| Controller | `s05` False Move Rate | `s05` Stop Safety | `s06` False Move Rate | `s06` Stop Safety | `s06` Dir Recall |
|---|---:|---:|---:|---:|---:|
| Standard Hand V2 (raw) | 14.33% | — | 1.33% | — | — |
| Standard Hand V2 (gated) | 2.00% | — | 1.00% | — | 91.00% (acc) |
| **Motion V4 (`strict_geo_agree`)** | **0.67%** | **100.0%** | **0.67%** | **100.0%** | **82.75%** |
| Motion V4 (`stop_priority_no_dir_agree`) | 1.33% | 99.0% | 1.00% | 100.0% | 85.75% |

*Note: `s05`/`s06` belong to single participant `p001` only and are NOT cited as cross-participant accuracy.*

---

## 2. Transition Latency & Safety Gates

- **Move onset hysteresis (Motion V4):** `0.50s` intentional hold (`hold_duration_s=0.50`, matching Brief Section 5 rule 3) + geometric/V2 agreement + palm-orientation OOD rejection.
- **OPEN_PALM STOP:** `1` frame (`40.0 ms` at 25 Hz stream, zero-delay STOP priority).
- **CLOSED_FIST E-STOP:** `1` frame (`40.0 ms`, latched until local reset returning to `DISARMED`).
- **2-Hand Ambiguity & Noisy Stream:** `30/30` frames forced to `STOP` on 2-hand ambiguity; `0/150` false movement frames on noisy random landmarks.
- **Launcher Integration:** Enabled `--motion-v4` on `drive` in `scripts/launch_argus.sh` and `scripts/run_argus_launcher.py`, while preserving `--checkpoint models/hand_v2/hand_mlp_v2_selected.pt` and backward-compatible CLI defaults.
