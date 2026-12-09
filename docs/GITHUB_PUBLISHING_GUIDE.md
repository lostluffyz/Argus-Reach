# GitHub Publishing & Future GazeNet V4 Update Guide — NRL_ARGUS (`v0.1.0-alpha`)

> [!IMPORTANT]
> **Do NOT run `git push` or make the repository public before reviewing `reports/P22_PRE_RELEASE_AUDIT.md`, `reports/P22_PUBLIC_DATA_CLASSIFICATION.md`, `docs/LICENSE_DECISION.md`, and the clean staging directory.**

---

## 1. Arch Linux Git & GitHub CLI Setup

```bash
# Install Git and GitHub CLI if missing
sudo pacman -S --needed git github-cli

# Verify versions
git --version
gh --version
```

Configure Git identity (once):
```bash
git config --global user.name "Your Name"
git config --global user.email "your-email@example.com"
```

Authenticate GitHub CLI interactively (never paste tokens into scripts or logs):
```bash
gh auth login
```

---

## 2. Create Private Model Transfer Archive (Before Cloning on Raspberry Pi)

Because private/non-commercial weights (`argus_gazenet_best.onnx` and `hand_mlp_v2_selected.pt`) and local `p001` files are excluded from public Git history, export a verified bundle once from your laptop:

```bash
cd .
.venv/bin/python scripts/setup_models.py --export-bundle /tmp/argus_private_models.tar.gz
```

Transfer `/tmp/argus_private_models.tar.gz` privately to your Raspberry Pi via `scp` or USB drive.

---

## 3. Publishing Workflow From Clean Release Staging Directory

Using the verified clean release staging copy (`/tmp/NRL-ARGUS-v0.1.0-alpha-staging`) keeps private local folders (`data/`, `models/gaze/registry/`, `models/gaze_net/`, `.venv/`, `caregiver_requests.db`, `backup/`) completely out of Git history:

```bash
# 1. Inspect staged files carefully
cd /tmp/NRL-ARGUS-v0.1.0-alpha-staging
ls -la
find . -maxdepth 3 | sort

# 2. Initialize Git repository inside clean staged copy (or add top-level LICENSE first!)
git init -b main
git status
git add .
git diff --cached --stat    # Verify NO .pt/.onnx/.task/.db/.env/data files are staged

# 3. Create initial release commit
git commit -m "Release v0.1.0-alpha: NRL_ARGUS public baseline and Raspberry Pi 4B installer"
git tag -a v0.1.0-alpha -m "NRL_ARGUS v0.1.0-alpha experimental prototype"

# 4. Create repository on GitHub (recommend --private first for final inspection, then toggle public!)
gh repo create NRL-ARGUS --private --source=. --remote=origin --push
git push origin v0.1.0-alpha
```

---

## 4. Future GazeNet V4 Model Promotion Workflow (Do Not Overwrite DS-CNN ONNX)

Once Google Colab T4 GPU training of `exports/ARGUS_GazeNet_V4_Colab.zip` completes:

1. **Stage Separately:** Extract downloaded `argus_gazenet_v4_best.pt`, `argus_gazenet_v4_best.onnx`, and `manifest_sha256.json` into `models/gaze_net_v4_exp/` (NEVER overwrite `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx`).
2. **Checkpoint & Hash Inspection:** Verify SHA-256 against Colab `manifest_sha256.json`.
3. **Held-Out Participant Evaluation:** Confirm held-out `p00`, `p01`, `p10` horizontal yaw and vertical pitch angular errors improve genuinely over DS-CNN (`5.1002°` MPIIFaceGaze baseline) — never promote on training loss alone.
4. **ONNX Numerical Parity & CPU Latency Comparison:** Verify PyTorch vs ONNX Runtime parity (`max_abs_diff < 1e-4` rad) and measure latency on both Arch Ryzen 5 and Raspberry Pi 4B `aarch64` (`cpu_threads=2`).
5. **Screen Calibration Validation:** Collect fresh per-participant `[C]` screen calibrations (isolated automatically by checkpoint SHA-256) and confirm improved vertical/full-layout accuracy without regressions.
6. **Separate Registry Entry & Rollback:** Register V4 as a new slot (`gazenet_v4_onnx`) in `configs/gaze_model_registry.json` (`GazeModelRegistry().register_entry(...)`) so instantaneous rollback to `gazenet_ds_cnn_onnx` remains intact.
7. **License Gate:** Keep MPIIFaceGaze-trained V4 weights **out of public GitHub commits** (CC BY-NC-SA 4.0).
