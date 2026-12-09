# Quickstart — NRL_ARGUS (`v0.1.0-alpha`)

> **Safety Invariant:** NRL_ARGUS is a research prototype (**NOT** a certified medical device). Physical wheelchair motor outputs remain strictly **`STOP`** (`DryRunMotorDriver` / `SerialESP32MotorDriver(hardware_enabled=False)`).

---

## 1. Clone Repository

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/NRL-ARGUS.git
cd NRL-ARGUS
```

---

## 2. Run Platform-Specific Installer

### On Arch Linux Development Laptop (`x86_64`)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### On Raspberry Pi 4B (`aarch64`, 64-bit Raspberry Pi OS)

```bash
bash scripts/install_raspberry_pi.sh
source .venv_pi/bin/activate
```

*(Preview without modifying your system using `bash scripts/install_raspberry_pi.sh --dry-run`.)*

---

## 3. Provision Approved Model Assets

Open-source Apache-2.0 MediaPipe landmarkers download directly from Google Cloud Storage; privately trained runtime weights (`argus_gazenet_best.onnx` and `hand_mlp_v2_selected.pt`) transfer from your development laptop bundle:

```bash
# 1. Download official MediaPipe face_landmarker.task & hand_landmarker.task
python scripts/setup_models.py --download

# 2. Import privately packaged weights (exported on laptop via --export-bundle)
python scripts/setup_models.py --from-archive argus_private_models.tar.gz --strict
```

---

## 4. Run Diagnostics

```bash
bash scripts/launch_argus.sh diagnose
bash scripts/launch_argus.sh health
python main.py
```

---

## 5. Launch ARGUS

```bash
# Headless offline verification (works anywhere without webcam or display)
python scripts/run_argus.py --no-camera --demo --headless --no-dashboard

# Live Patient Communication (ARGUS Assist + Embedded Care Hub)
bash scripts/launch_argus.sh assist

# Live Companion Window (in a second terminal — zero webcam contention)
bash scripts/launch_argus.sh companion --dashboard-url http://127.0.0.1:8765 --tts
```

- Detailed Raspberry Pi setup: [docs/RASPBERRY_PI_INSTALLATION.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/RASPBERRY_PI_INSTALLATION.md)
- Complete verified command list: [docs/COMMAND_REFERENCE.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/COMMAND_REFERENCE.md)
