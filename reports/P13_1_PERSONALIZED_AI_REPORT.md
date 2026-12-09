# NRL_ARGUS P13.1 — Personalized AI & Practical Prototype Readiness Report

**Validation Date:** `2026-12-07`  
**Automated Verification Status:** **`160 / 160` tests passed in `76.724s`** (`compileall` exit `0`, zero skipped assertions).  
**Safety State:** Physical motor output remains hard-disabled (`STOP`). Eyes control communication UI only; hands control simulated mobility only.

---

## 1. Root Fixes for Stale Calibration & Horizontal-Only Accessibility (Tasks 1–2)

- **Why `NARROW_STALE` / `v2_head_compensated` persisted on startup:**
  1. [inference.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/inference.py#L221-L234) previously called `self._estimator.set_profile(prof)` even when `is_current_canthal_calibration(prof)` returned `False`, silently activating stale `v2_head_compensated` bounds. It now refuses to set stale profiles onto `_estimator`.
  2. [run_argus.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus.py#L146-L159) (`_probe_calibration`) previously checked the geometric file `models/gaze/gaze_calibration.json` unconditionally regardless of active backend (`gazenet_ds_cnn_onnx` etc.). It now isolates probes by backend/registry and explicitly reports `STALE_REJECTED` (geometric) vs `NEURAL_REGISTRY` / `FRESH_*` / `HORIZONTAL_2_VALIDATED` (neural).
  3. [load_screen_calibration](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/screen_calibration.py#L891-L900) previously allowed legacy flat files with missing `checkpoint_sha256` (`None`) to pass check; when a non-geometric `expected_checkpoint_sha256` is supplied, untagged or hash-mismatched files are strictly rejected. Added `inspect_or_quarantine_stale_calibration()` in [calibration.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/calibration.py#L283-L303).
- **Independently Validated `HORIZONTAL-2` Communication:** Added `HORIZONTAL_FIT_TARGETS`, `HORIZONTAL_VAL_TARGETS`, `evaluate_horizontal_only_reliability()`, and `--horizontal-calib` cleanly across [screen_calibration.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/screen_calibration.py), [calibration_registry.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/calibration_registry.py), [run_argus.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus.py), and [run_eye_diagnostic.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_eye_diagnostic.py). Patients with weak vertical eye tracking unlock `horizontal2` (`>=90%` LEFT/RIGHT held-out accuracy & `<=0.12` horizontal RMSE) without weakening 2D/`focus4` validation gates.

---

## 2. Personalized 9/16/25-Target Collector & Direct Screen Estimator Comparison (Tasks 3–5)

- Extended [PersonalizedGazeSample](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/personalized_dataset.py) and [collect_personalized_gaze.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/collect_personalized_gaze.py) to record optional compact 16D frozen DS-CNN features (`compress_encoder_embedding`) + `checkpoint_sha256` alongside iris geometry and head pose (even when running `gazenet_ds_cnn_onnx` via lazy read-only `.pt` sibling encoder in [inference.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/inference.py#L690-L727)), enforce `0.06s` sample spacing, and benchmark `linear_ridge`, `independent_xy_ridge`, `poly_ridge`, and regularized `pytorch_mlp` ([P13_1_QUANT_AND_MLP_BENCHMARK.json](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/P13_1_QUANT_AND_MLP_BENCHMARK.json)):
  - **Small Sample Grid (`grid_9_rep_1`, `n_fit=27`, `n_val=12`):**
    - `7d`: `linear_ridge` held-out `rmse_norm=0.0280`, `independent_xy_ridge=0.0298`, `poly_ridge=0.0307` vs `pytorch_mlp=0.0843`.
    - `hybrid_ds_cnn` (`23D`): `linear_ridge` held-out `rmse_norm=0.0184` (`19.4 px`, `100%` hit), `independent_xy_ridge=0.0211`, whereas un-tuned `pytorch_mlp=0.1868` (`0%` hit) overfits `23D` at low sample counts -> justifies keeping Ridge / `IndependentXYRidge` default on `5–25` point calibrations!
  - **Larger Grid (`grid_25_rep_2`, `n_fit=96`):** `hybrid_ds_cnn` `independent_xy_ridge` held-out session RMSE **`0.0198`** (`21.1 px`) vs `poly_ridge=0.0241` vs `pytorch_mlp=0.0538`.

---

## 3. External Gaze Architecture & Dataset Survey (Task 6)

| Project | Official Repository | Code / Weight License | Input Representation | Raspberry Pi 4B Feasibility |
| :--- | :--- | :--- | :--- | :--- |
| **MobileGaze** | `yakhyo/gaze-estimation` | MIT code / CC-BY-4.0 weights | Full face crop (`224x224` / `448x448`, Gaze360 bins) | **High** (MobileNetV2 / MobileOne-S0 already integrated behind `mobilegaze_*`) |
| **WebGazer** | `brownhci/WebGazer` | GPLv3+ (LGPLv3 `<$10M`) | Eye patches + pointer clicks (`ridge`, `weightedRidge`) | Inspiration for Ridge screen mapping; browser JS stack unsuitable for Python embedded core |
| **L2CS-Net** | `Ahmednull/L2CS-Net` | MIT code / Gaze360 Non-Commercial weights | Tightly cropped `224x224`/`448x448` RGB face + 90 bins | Heavy ResNet-50/18 backbone + separate detector = **Medium/Low** on Pi 4B CPU |
| **ETH-XGaze** | `xucong-zhang/ETH-XGaze` | CC BY-NC-SA 4.0 (Non-Commercial) | Normalized `224x224`/`448x448` face patch (ResNet) | Research dataset for extreme poses; ResNet baseline heavy for Pi CPU |
| **Gaze360** | `erkil1452/gaze360` | Non-Commercial Research Only | **7-frame** sequence of head crops (backbone + Bi-LSTM) | **Medium** temporal compute + non-commercial data restriction |
| **GazeTR** | `yihuacheng/GazeTR` | CC BY-NC-SA 4.0 | Cropped face/eye patches (`ViT` / Hybrid Transformer) | **Low/Poor** for Pi 4B CPU real-time without GPU/NPU |
| **RT-GENE** | `Tobias-Fischer/rt_gene` | CC BY-NC-SA 4.0 (code + dataset) | Full face + bilateral eye crops (VGG-16) | **Low** (VGG-16 heavy for Pi 4B CPU) |

---

## 4. Colab V4 Package (`ARGUS_GazeNet_V4_Colab.zip`) & MediaPipe Warning Audit (Tasks 7–8)

- Upgraded [build_colab_v4_package.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/build_colab_v4_package.py) -> [ARGUS_GazeNet_V4_Colab.zip](https://github.com/lostluffyz/Argus-Reach/blob/main/exports/ARGUS_GazeNet_V4_Colab.zip) with:
  - `DualEyeAttentionFusion` (4-head MultiheadAttention over `[left, right, |L-R|, geom_token]`)
  - `geom_encoder` + `geom_prior` + `gaze_residual` + heteroscedastic `log_var_head`
  - Participant-balanced `WeightedRandomSampler`, `augment_eye_pair_photometric`, and optional distillation loss (`pitch_weighted_uncertainty_distill_loss`).
- **MediaPipe `NORM_RECT` Warning Investigation (Task 8):** Direct A/B testing of `mediapipe.tasks.python.vision.HandLandmarker.detect_for_video` on `(480, 640, 3)` vs strictly square `(640, 640, 3)` images confirmed the C++ MediaPipe `HandLandmarkerGraph` emits `W0000 ... landmark_projection_calculator.cc:81 Using NORM_RECT without IMAGE_DIMENSIONS is only supported for the square ROI` internally on its first frame **even on square `(640, 640, 3)` inputs** (`FaceLandmarker` emits zero such warnings). Our application coordinate scaling is unaffected and correct.

---

## 5. Simulator V3 Polish, Multi-Participant Hand Audit, Pi Diagnostics, Mock ESP32, IoT & INT8 Quant (Tasks 9–14)

- **Simulator V3 & Hand Inventory (Tasks 9–10):** Added breadcrumb trail nodes, chassis command status pills (`CMD: ...`), and prominent `HAND TRACKING LOST -> SAFE STOP` arena banners in [run_simulator.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_simulator.py). Added `--audit-only` to [collect_hand_dataset.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/collect_hand_dataset.py); observed inventory contains `4,200` samples across `1` participant (`p001`, 6 sessions x 700), confirming `cross_user_ready=false` until `p002`/`p003` are recorded.
- **Pi Hardware Diagnostics (Task 11):** Extended [diagnose_pi_runtime.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/diagnose_pi_runtime.py) (`cpu_temperature_c`, `/proc/meminfo`, `DISPLAY`/`WAYLAND_DISPLAY`/`/sys/class/drm`, `vcgencmd get_throttled` on Pi only, `/dev/ttyUSB*`/`ttyACM*` serial discovery, `--probe-camera`). Observed on local x86_64 host: `cpu_temperature_c=49.0`, `mem_total_mb=7248.5`, `power_throttling.status="NOT_ON_RASPBERRY_PI"`, `esp32_serial_candidates=[]`.
- **Mock ESP32 Watchdog & E-STOP (Task 12):** Added `MockESP32SerialDevice` in [esp32_protocol.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/hardware/esp32_protocol.py), verifying CRC-16 corruption rejection, watchdog expiry after `ttl_ms` -> `STOP`, `estop=True` latching, and `PermissionError` if `hardware_enabled=True` in [test_p13_1_hw_iot_and_quant.py](https://github.com/lostluffyz/Argus-Reach/blob/main/tests/test_p13_1_hw_iot_and_quant.py).
- **ARGUS Care Priorities, Reconnect & Offline Queue (Task 13):** Added `"Assistance"` to `HIGH_PRIORITY_REQUESTS`, priority-first pending request triage sorting in [protocol.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/iot/protocol.py), exponential-backoff reconnect (`350ms -> 3000ms`) in [dashboard.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/iot/dashboard.py), and persistent `_offline_request_queue` with automatic flush-on-reconnect in [patient_ui.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/iot/patient_ui.py).
- **Quantization Evaluation (Task 14):** Evaluated in [P13_1_QUANT_AND_MLP_BENCHMARK.json](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/P13_1_QUANT_AND_MLP_BENCHMARK.json):
  - **ONNX INT8:** `SKIPPED_MISSING_DEPENDENCY(No module named 'onnx')` -> **NOT promoted** (`onnx_fp32` `1.950 ms` @ 4t remains canonical).
  - **PyTorch Dynamic INT8 on offline `p04`/`p11` (`n=104`):** `fp32_mean_ang_deg=7.3452°` vs `pt_dynamic_int8_mean_ang_deg=7.3269°` (`delta=0.01825°`, `416.74 KB -> 236.91 KB`, `6.975 ms -> 6.594 ms`). Kept unpromoted because ONNX FP32 is already `~3.4x` faster (`1.950 ms`).

---

## 6. Exact Verified Live Testing Commands

```bash
# 1. Eye Tracking Lab (DS-CNN ONNX, Calibration V4 isolated by checkpoint SHA-256)
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --threads 4 --calib-points 9

# 2. Enlarged Fullscreen Communication UI + ARGUS Care LAN Dashboard
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --fullscreen --lan --threads 4

# 3. Independently Validated Horizontal-Only Mode (Zero Vertical Dependency)
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --layout horizontal2 --horizontal-calib --lan --threads 4

# 4. Guided Personalized Gaze Collector (9, 16, or 25 targets, saves numerical features + compact DS-CNN embeddings)
.venv/bin/python scripts/collect_personalized_gaze.py --participant-id p001 --grid-points 16 --repeats 2 --gaze-backend gazenet_ds_cnn_onnx

# 5. Live Hand Simulator V3 (Hand V2 default or optional --motion-v4) & Multi-Participant Collector Audit
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --checkpoint models/hand_v2/hand_mlp_v2_selected.pt
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --checkpoint models/hand_v2/hand_mlp_v2_selected.pt --motion-v4
.venv/bin/python scripts/collect_hand_dataset.py --audit-only
.venv/bin/python scripts/collect_hand_dataset.py --participant-id p002 --session-id 20261207_s01

# 6. Raspberry Pi / Host Hardware Diagnostic Utility
.venv/bin/python scripts/diagnose_pi_runtime.py --probe-camera
```
