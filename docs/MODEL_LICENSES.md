# Model Licenses & Provisioning Strategy — NRL_ARGUS

> **Key Rule:** Public availability of a URL or research paper does **not** imply permissive commercial/public GitHub redistribution. All `.pt`, `.onnx`, `.task`, and `.npz` binary weights are excluded from public Git history and verified via [models/MODEL_MANIFEST.json](https://github.com/lostluffyz/Argus-Reach/blob/main/models/MODEL_MANIFEST.json) + `scripts/setup_models.py`.

---

## 1. Runtime & Optional Model Matrix

| Model Artifact | Relative Path | Provenance | License Status | Public Git Status & Provisioning |
| :--- | :--- | :--- | :--- | :--- |
| **MediaPipe Face Landmarker** | `models/eye/face_landmarker.task` | Google MediaPipe official float16 task bundle | **Apache-2.0** (Google LLC) | Excluded from Git history; downloaded on demand from official Google Cloud Storage via `python scripts/setup_models.py --download` (`SHA-256` verified). |
| **MediaPipe Hand Landmarker** | `models/hand/hand_landmarker.task` | Google MediaPipe official float16 task bundle | **Apache-2.0** (Google LLC) | Excluded from Git history; downloaded on demand via `python scripts/setup_models.py --download`. |
| **ARGUS-GazeNet DS-CNN Full (ONNX FP32)** | `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` | Custom 97,146-param architecture trained on **MPIIFaceGaze** in Colab | **Non-Commercial Derivative Uncertainty (`CC BY-NC-SA 4.0` ShareAlike via MPIIFaceGaze)** | **Not committed to public Git.** Export from laptop/owner release (`setup_models.py --export-bundle`) and verify with `setup_models.py --from-archive`. |
| **Hand V2 MLP Selected (`104D`)** | `models/hand_v2/hand_mlp_v2_selected.pt` | Custom 22,151-param MLP trained on single-participant **`p001`** landmarks | **Owner / Participant `p001` Approval Pending** | **Not committed to public Git.** Provision privately via `setup_models.py --from-archive` alongside `argus_gazenet_best.onnx`. |
| **ARGUS-GazeNet MobileNetV3 / Stage B / V3 Exp** | `models/gaze_net/mobilenetv3_full/`, `models/gaze_net_exp/`, `models/gaze_net_v3/` | Research weights trained on **MPIIFaceGaze** | **CC BY-NC-SA 4.0 Non-Commercial Derivative** | **Excluded** from Pi bundle and public Git (`--include-optional` only in private laptop transfers). |
| **Optional MobileGaze (`yakhyo/gaze-estimation`)** | `models/mobilegaze/*.pt\|.onnx` | `https://github.com/yakhyo/gaze-estimation` (Gaze360 trained) | Upstream repo states **MIT**; verify Gaze360 derivative notices before commercial deployment | Downloaded only if explicitly invoked via `scripts/download_mobilegaze_weights.py`. |

---

## 2. Provisioning Instructions After `git clone`

1. Fetch official Apache-2.0 MediaPipe task models:
   ```bash
   python scripts/setup_models.py --download
   ```
2. On the development laptop (once, for private Raspberry Pi / local transfer):
   ```bash
   python scripts/setup_models.py --export-bundle argus_private_models.tar.gz
   ```
3. On the Raspberry Pi 4B or freshly cloned target host (after transferring `argus_private_models.tar.gz` over trusted LAN/`scp`/USB):
   ```bash
   python scripts/setup_models.py --from-archive argus_private_models.tar.gz --strict
   ```
