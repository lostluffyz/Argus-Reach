# NRL_ARGUS Versioned Gaze Model Registry

Registry file: [configs/gaze_model_registry.json](https://github.com/lostluffyz/Argus-Reach/blob/main/configs/gaze_model_registry.json)  
Implementation: [src/gaze/model_registry.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/model_registry.py)

## Registered Backends & Provenance

| Model ID | Backend | Architecture | Params | Val Error | Independent Test Error | Status |
|---|---|---|---:|---:|---:|---|
| `geometric_canthal_v3` | `geometric` | Roll-aligned canthal iris + head pose | 0 | Live per-user | User/session dependent | `READY_BASELINE` |
| `gazenet_ds_cnn_stage_b` | `gazenet_ds_cnn` | `ARGUSGazeNet (ds_cnn)` | 97,146 | 5.3556° | 5.9333° (local Stage B 15k) | `READY_STAGE_B` |
| `gazenet_ds_cnn_full` | `gazenet_ds_cnn_full` | `ARGUSGazeNet (ds_cnn)` | 97,146 | 4.941° | 5.1002° (8,024 MPIIFaceGaze) | `AWAITING_IMPORT` |
| `gazenet_mobilenetv3_full` | `gazenet_mobilenetv3` | `ARGUSGazeNet (mobilenet_v3_small)` | 1,048,162 | 4.8989° | 6.652° (8,024 MPIIFaceGaze) | `AWAITING_IMPORT` |
| `gazenet_ds_cnn_onnx` | `onnx` | `ARGUSGazeNet (ds_cnn, ONNX)` | 97,146 | Parity checked on import | Pending export | `AWAITING_IMPORT` |
| `gazenet_mobilenetv3_onnx` | `onnx` | `ARGUSGazeNet (mobilenet_v3_small, ONNX)` | 1,048,162 | Parity checked on import | Pending export | `AWAITING_IMPORT` |
| `hybrid_gaze_v2` | `hybrid_gaze_v2` | Screen-space multi-backend fusion | N/A | Dev probe only | Pending live multi-user | `EXPERIMENTAL_NOT_PROMOTED` |

### Full-Dataset Colab Research Comparison (MPIIFaceGaze: 37,660 = 24,514 Train / 5,122 Val / 8,024 Test, 15 Participants)
- **Original Validation-Selected Research Candidate:** `MobileNetV3-Small` (`4.8989°` val, `6.652°` test, `6.4071°` median, `12.0848°` P95, `3.3584°` yaw MAE, `5.0752°` pitch MAE, `1.7531°` generalization gap, `32.154%` <= 5°, `11.281 ms` Colab CPU, `4.139 MB`).
- **Preferred Provisional Embedded Engineering Candidate:** `DS-CNN` (`4.941°` val, `5.1002°` test, `4.2476°` median, `11.5013°` P95, `3.0428°` yaw MAE, `3.5948°` pitch MAE, `0.1592°` generalization gap, `31.343%` <= 3°, `58.524%` <= 5°, `89.818%` <= 10°, `7.344 ms` Colab CPU, `0.410 MB`).

Both models and the original research selection are preserved without tuning against the exposed test split.

## Safety & Fallback Policy
- **No Silent Neural-to-Geometric Switch:** `GazeModelRegistry.select_backend(model_id, allow_explicit_fallback=False)` raises `RuntimeError` if a neural model is unavailable or fails architecture/SHA-256 verification.
- **CLI Strictness:** Passing `--gaze-backend <neural>` without `--allow-geometric-fallback` refuses silent geometric fallback.
- **Rollback:** `GazeModelRegistry.rollback()` reverts to `previous_model_id` only after verifying the target checkpoint passes integrity checks.
