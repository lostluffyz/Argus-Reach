# NRL_ARGUS Safe Deployment Model Import Guide

When the full-dataset Colab training export ZIP arrives, import it safely without overwriting existing Stage B or V2 baselines.

## 1. Pre-Import Verification Rules
The importer (`import_deployment_zip_to_registry` in [src/gaze/importer.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/gaze/importer.py)) enforces:
1. Archive extraction into an isolated temporary directory first (rejects `..` path traversal, absolute paths, and `.pkl`/`.pickle` files).
2. `weights_only=True` PyTorch loading (`nrl_argus_gazenet_ckpt_v1`), verifying `eye_height=64`, `eye_width=96`, `geom_dim=8`, backbone identity (`ds_cnn` or `mobilenet_v3_small`), and finite `(1, 2)` forward output.
3. Optional ONNX Runtime parity validation (`max_abs_diff < 1e-4`) if `.onnx` files and `onnxruntime` are present.
4. No silent overwriting (`overwrite=False` by default); computes SHA-256 and updates [configs/gaze_model_registry.json](https://github.com/lostluffyz/Argus-Reach/blob/main/configs/gaze_model_registry.json).

> [!NOTE]
> Local `.venv` intentionally excludes `torchvision` and `onnxruntime` for minimal footprint. PyTorch `ds_cnn` (`argus_gazenet_best.pt`) imports and runs with zero extra packages; PyTorch `mobilenet_v3_small` requires `torchvision` (or export MobileNetV3 to ONNX and run via `onnxruntime`).

## 2. Exact Import Command
```bash
cd .
.venv/bin/python -c "
from pathlib import Path
from src.gaze import import_deployment_zip_to_registry
res = import_deployment_zip_to_registry(Path('exports/ARGUS_GazeNet_Trained_Export.zip'))
print(res)
"
```

## 3. Post-Import Audit & Rollback
```bash
# Audit SHA-256 hashes and compatibility for all 7 registered models:
.venv/bin/python -c "import json; from src.gaze import GazeModelRegistry; print(json.dumps(GazeModelRegistry().audit_all(), indent=2))"

# Roll back if a newly selected model fails validation:
.venv/bin/python -c "from src.gaze import GazeModelRegistry; reg = GazeModelRegistry(); print(reg.rollback())"
```
