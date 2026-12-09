# P22 Pre-Release Audit — NRL_ARGUS (`v0.1.0-alpha`)

**Project Root Audited:** `.`  
**Audit Date:** `2026-12-08`  
**Target Public Repo / Tag:** `NRL-ARGUS` / `v0.1.0-alpha`

---

## 1. Git History & Repository State Audit

- **Git Initialization Check:** `git status` & `git log` confirmed the workspace is **not** currently a Git repository (`fatal: not a git repository`).
- **Implication:** There is **zero existing Git commit history** containing accidental binary weights, `.venv`, or SQLite DBs, and no history rewriting is needed. Publishing should initialize Git inside the clean allowlist staging copy (`/tmp/NRL-ARGUS-v0.1.0-alpha-staging`).

---

## 2. Footprint, Large-File & Sensitive Artifact Audit

- **Total Workspace Disk Footprint:** **`1.6 GB`** (dominated by `.venv/` ~`1.5+ GB`, `models/` `27 MB`, `data/` `20 MB`, `src/` `3.0 MB`, `scripts/` `2.0 MB`, `tests/` `1.2 MB`).
- **Private / Sensitive / Runtime Items Found (Must Exclude from Public Git):**
  - `.venv/` (`~1.5 GB`) — Local Arch Linux x86_64 Python 3.14.8 virtual environment.
  - `data/raw/diagnostic_*.png` (3 local webcam PNGs) — Private camera snapshots (**privacy blocker if committed**).
  - `data/raw/hand_landmarks/p001/` (`6` session JSONLs) & `data/processed/` (`~5.8 MB`) — Single-participant `p001` training data.
  - `models/gaze/registry/p001/`, `models/gaze/backups/`, `models/gaze/*.json` — Personalized camera calibrations (`572 KB`).
  - `reports/caregiver_requests.db` (`32 KB`: `52` `caregiver_requests` rows, `5` `safety_events` rows) — Live SQLite runtime database.
  - `reports/mpiifacegaze_pilot_sample_grid.png` (`119 KB`) — MPIIFaceGaze participant face crop montage (`CC BY-NC-SA 4.0`).
  - `models/gaze_net/`, `models/gaze_net_exp/`, `models/gaze_net_v3/` — Trained on **MPIIFaceGaze (`CC BY-NC-SA 4.0`)**.
  - `models/hand_v2/`, `models/hand_v3/`, `models/hand/` — Owner `p001` hand checkpoints (`hand_mlp_v2_selected.pt`) and binary `.task` files.
  - `backup/`, `Eyes_hand_gestures(1).ipynb`, `eyes_hand_gestures.py`, `P14_TEST_RESULTS.log`, `dependency-report.json`, legacy `exports/ARGUS_GazeNet_Colab.zip`, `exports/ARGUS_GazeNet_V3_Colab.zip`.

---

## 3. Hardcoded Path, Credential & Brief Availability Audit

- **Credentials Scan:** Zero API keys, passwords, private `.pem`/`.key` certificates, or live tokens embedded in `src/`, `scripts/`, or `configs/`. (`src/iot/lan_security.py` generates ephemeral runtime tokens; `src/reach/mqtt_transport.py` reads `ARGUS_MQTT_PASSWORD` from env only.)
- **Absolute-Path Fix Applied:** `scripts/run_gazenet_cpu_experiment.py` previously referenced `/home/dipesh/Downloads/MPIIFaceGaze.zip` -> replaced with `ARGUS_MPII_ZIP` / `Path.home() / "Downloads" / "MPIIFaceGaze.zip"`. Added `src/runtime/paths.py` so `src/`, `scripts/`, `configs/`, and model loaders work cleanly from arbitrary working directories and Raspberry Pi usernames.
- **Missing Brief Record:** `Argus-Reach-Project-Brief.pdf` / `.md` remains absent locally; requirements traceability continues to follow `docs/ARGUS_REACH_REQUIREMENTS_MATRIX.md`.
- **Safety Invariant Check:** `DryRunMotorDriver` and `SerialESP32MotorDriver(hardware_enabled=False)` enforce physical motor output = **`STOP`** across all entrypoints.
