# NRL_ARGUS P13 Model Research, V3 Integration & Colab V4 Architecture Report

**Date:** `2026-12-07`  
**Phase:** `P13-H`

---

## 1. Existing ARGUS Gaze Models: Honest Comparison

| Model / Backend | Params / Format | Measured Validation | Measured Test | Status in Runtime |
| :--- | :--- | :--- | :--- | :--- |
| **`gazenet_ds_cnn_full`** / **`_onnx`** | `97,146` / FP32 PT & ONNX | `4.941°` | `5.1002°` (Yaw `3.0428°`, Pitch `3.5948°`) | Active embedded ONNX/PT candidate |
| **`gazenet_mobilenetv3_full`** / **`_onnx`** | `1,048,162` / FP32 PT & ONNX | `4.8989°` | `6.652°` (Pitch MAE higher vs val) | Active ONNX/PT candidate (`35–40%` more RAM) |
| **`gazenet_ds_cnn` (Stage B)** | `97,146` / PT | `5.3556°` | `5.9333°` | Preserved Stage B baseline |
| **`gazenet_v3` (Bounded Exp)** | `95,446` (`408.33 KB`) / PT | `8.7439°` (bounded `2,250` split) | `8.9181°` (`r=0.2151` uncertainty) | **Integrated load-only (`experimental_not_promoted`)** via `load_gazenet_v3_checkpoint()` |
| **`hybrid_gaze_v2`** | Geometric + DS-CNN + MobileNetV3 | `p04/p11` offline `5.5238°` | Experimental composite | Optional ONNX sub-engine support added in P13-J |

> Bounded comparison detail from [gazenet_v3_bounded_comparison.json](https://github.com/lostluffyz/Argus-Reach/blob/main/reports/gazenet_v3_bounded_comparison.json): on identical `1,500`-train / `300`-val / `450`-test splits over `4` CPU epochs, `ARGUSGazeNetV3` (`8.9181°` test) outperformed an identically bounded `4`-epoch `V2 DS-CNN` (`10.9105°` test), **however** full-dataset Colab-trained V2 DS-CNN (`5.1002°` test) remains substantially more accurate because V3 has not yet been trained on the full `37,660`-sample MPIIFaceGaze dataset. `scripts/evaluate_gazenet_v3_bounded.py` was refactored to accept `--npz-path` / `--dataset-dir` instead of hardcoding `/tmp/mpii_p11_v3_2250`.

---

## 2. External Open-Source Eye/Gaze Literature Survey

| Framework / Paper | License | Inputs & Calibration Mechanism | Assessment for NRL_ARGUS (Ryzen 5 & Pi 4B) |
| :--- | :--- | :--- | :--- |
| **WebGazer** (`brownhci/WebGazer`, IJCAI 2016) | **GPLv3+** (LGPLv3 exception `< $10M`) | Webcam eye patches + click/cursor interactions with `ridge`, `weightedRidge`, `threadedRidge` screen mapping | Direct inspiration for our `Direct2DScreenEstimator` & weighted/recency personalization; JS browser stack itself is GPLv3 and outside our Python ONNX/Pi runtime |
| **FAZE** (`NVlabs/few_shot_gaze`, ICCV 2019 Oral) | **NVIDIA Source Code License (1-Way Commercial)** | Disentangling encoder-decoder + MAML few-shot adaptation (`<= 9` calibration samples) | License restricts commercial/distribution portability; validates our **frozen-encoder + regularized residual adaptation** direction (`P13-E`) cleanly in PyTorch |
| **GazeCapture / iTracker** (`CSAILVision/GazeCapture`, CVPR 2016) | **Non-commercial Research Only** | Left eye + right eye + face crop + 25x25 face grid predicting metric distance `(cm)` on mobile plane | Inspired dual-eye + facial spatial feature fusion; dataset/weights restricted to academic research |
| **MobileGaze** (`yakhyo/gaze-estimation`) | **MIT** code / **CC-BY-4.0** weights | Full face crop (`224x224` / `448x448`) using MobileNetV2 / MobileOne-S0 / ResNet binned logits | Already wired behind optional `mobilegaze_*` experimental slots in [inference.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/inference.py); full-face crops give higher Pi-4B latency when combined with separate MediaPipe crops |

---

## 3. Colab-Ready `ARGUS-GazeNet V4` Training Package (`exports/ARGUS_GazeNet_V4_Colab.zip`)

Built by [build_colab_v4_package.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/build_colab_v4_package.py) without executing heavy GPU training on laptop:
- **Inputs preserved for drop-in ARGUS compatibility:** `left_eye (3, 64, 96)`, `right_eye (3, 64, 96)` with `torch.flip(..., dims=[-1])` canonical nasal mirroring, `geometry (8,)`.
- **Architecture & Loss Enhancements (`argus_gazenet_v4.py`):**
  - Shared `LightweightEyeEncoder` (`128D`) + eye difference `(e_l - e_r)` + `geom_prior` anchor (`48D`) + `160D` fusion residual (`[eL, eR, eL - eR, geom_emb]`) + clamped heteroscedastic `log_var_head`.
  - Asymmetric vertical pitch loss weighting (`vertical_loss_weight=1.35`) combining geodesic angular loss, NLL uncertainty, and SmoothL1 to address vertical pitch under-sensitivity without overfitting.
- **Export (`train_colab_v4.py`):** Preserves `p00`/`p01`/`p10` held-out test split and exports SHA-256-indexed PT + ONNX (`['left_eye', 'right_eye', 'geometry'] -> ['gaze']`).
