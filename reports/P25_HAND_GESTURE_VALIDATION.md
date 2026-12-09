# P25 Hand Gesture & Simulator Validation

## 1. Model & Controller Comparison (Hand V2 `hand_mlp_v2_selected.pt`)

| Metric | V2-Only (`HandGestureClassifier`) | Motion V4 Hybrid (`ARGUSMotionV4Hybrid`) |
|---|---:|---:|
| Average classification step latency | `0.151 ms` | `0.056 ms` |
| `OPEN_PALM -> STOP` | Subject to temporal hysteresis | Immediate `STOP` (0 streak delay) |
| `CLOSED_FIST -> E-STOP` | Latched via safety state machine | Immediate latched software E-STOP |
| `NO_HAND -> STOP` | Immediate `STOP` | Immediate `STOP` |

- `scripts/launch_argus.sh drive` launches `scripts/run_hand_simulator_live.py --mode ai --motion-v4 --prefer-external-camera --checkpoint models/hand_v2/hand_mlp_v2_selected.pt` with zero gaze/face model loading.
- `src/sim/simulator.py` uses frame-rate-independent `dt` clamping for smooth acceleration/turning and zeroes all wheel speeds immediately on `STOP`, `EMERGENCY_STOP`, `DISARMED`, or fault.
- `scripts/run_hand_simulator_live.py` now includes `motion_v4.step` duration in reported `infer_ms`.
- Physical motor output remains unconditionally **`STOP`**.

## 2. Validation Status

- **Automated Safety & Simulator Tests:** Passed (`test_p25_reliability.py`).
- **Live Gesture Operator Testing:** **LIVE VALIDATION PENDING** — awaiting operator live test of directional gestures, `OPEN_PALM`, `CLOSED_FIST`, hand disappearance, and transitions.
