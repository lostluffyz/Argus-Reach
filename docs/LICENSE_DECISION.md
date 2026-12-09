# License Decision Record — NRL_ARGUS (`v0.1.0-alpha`)

> **Status:** **`OWNER_LICENSE_DECISION_REQUIRED`** — Per P22 release policy, no top-level `LICENSE` file (`MIT`, `Apache-2.0`, or `GPL`) has been auto-declared without explicit confirmation from the repository owner (`Alok Mishra` / project maintainer).

---

## 1. Compatibility Analysis

1. **Original Source Code (`src/`, `scripts/`, `tests/`, `configs/`, `assets/pictograms/`, `docs/`):**
   - Original Python/HTML/JS/shell modules written for NRL_ARGUS and original programmatic PNG pictograms (`assets/pictograms/LICENSE.md`).
   - Core library dependencies (`mediapipe` Apache-2.0, `opencv-contrib-python` Apache-2.0, `onnxruntime` MIT, `torch` BSD/Apache/MIT/BSL, `numpy` BSD-3-Clause, `pillow` MIT-CMU, `sounddevice` MIT, `pyserial` BSD-3-Clause, `qrcode` BSD-3-Clause, optional `paho-mqtt` EPL-2.0/EDL-1.0) are compatible with an open-source license such as **Apache License 2.0** or **MIT** (Apache-2.0 aligns cleanly with MediaPipe & OpenCV and includes an explicit patent grant).
2. **MPIIFaceGaze-Trained GazeNet Weights (`argus_gazenet_best.onnx`, `.pt`):**
   - MPIIFaceGaze is governed by **CC BY-NC-SA 4.0** (non-commercial research only + ShareAlike).
   - **Conflict Risk:** Bundling `MPIIFaceGaze`-derived weights directly inside an MIT or Apache-2.0 Git tree creates license ambiguity (`NonCommercial` + `ShareAlike` obligations vs permissive OSI definitions).
   - **Resolution Implemented in P22:** Keep all neural weights **out of the public Git tree**, enforce provenance + hashes via [models/MODEL_MANIFEST.json](https://github.com/lostluffyz/Argus-Reach/blob/main/models/MODEL_MANIFEST.json), and provision them out-of-band (`scripts/setup_models.py --export-bundle` / `--from-archive`).
3. **Single-Participant Hand V2 Checkpoint (`hand_mlp_v2_selected.pt`):**
   - Trained on single-participant (`p001`) landmarks (`data/raw/hand_landmarks/p001/`). Kept out of public Git until owner/participant consent for public weight release (or multi-participant retraining) is explicitly confirmed.

---

## 2. Recommended Action Before Making Repository Public

1. **Choose & Commit Top-Level Source License (`LICENSE`):**
   - **Recommended:** **Apache License 2.0** for original source code, scripts, UI assets, and documentation (matching Google MediaPipe and OpenCV), while keeping non-commercial MPIIFaceGaze-trained weights (`CC BY-NC-SA 4.0`) outside the repository under private/research-only distribution.
   - Alternative: Dual notice stating **MIT / Apache-2.0** for code and explicit **Non-Commercial Research Only** restriction on separately provisioned GazeNet checkpoints.
2. **Update `MODEL_MANIFEST.json` / Private Release Assets (Optional):** If you choose to upload `hand_mlp_v2_selected.pt` or non-commercial GazeNet ONNX to a private release mirror or academic storage, attach explicit license notices (`CC BY-NC-SA 4.0` for MPIIFaceGaze weights).
