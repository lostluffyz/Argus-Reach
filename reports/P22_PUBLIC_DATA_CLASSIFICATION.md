# P22 Public Repository Data Classification — NRL_ARGUS

Every directory and artifact category in `.` is classified below for public GitHub (`NRL-ARGUS`) staging.

| Path / Pattern | Classification | Included in Public Git? | Provisioning / Handling Strategy |
| :--- | :--- | :---: | :--- |
| `src/`, `scripts/`, `tests/`, `configs/` | **Safe for public repository** | **Yes** | Core Python source, launchers, tests, registries (JSON metadata only), YAML CI. |
| `README.md`, `CHANGELOG.md`, `SECURITY.md`, `CONTRIBUTING.md`, `THIRD_PARTY_NOTICES.md`, `AGENTS.md`, `docs/`, `reports/*.md`, `reports/*.json` | **Safe for public repository** | **Yes** | Public documentation, benchmarks, architecture, license notices, P22 audits (zero DBs/secrets). |
| `assets/pictograms/*.png`, `assets/pictograms/LICENSE.md` | **Safe for public repository** | **Yes** | Original programmatic UI pictograms (`CC0`/`MIT` compatible). |
| `models/MODEL_MANIFEST.json`, `models/gaze_net/v1_deployment_reports/*.json\|.csv` | **Safe for public repository** | **Yes** | SHA-256 verification manifest and tabular training summary metadata. |
| `exports/ARGUS_GazeNet_V4_Colab.zip`, `notebooks/*.ipynb`, `requirements*.txt` | **Safe for public repository** | **Yes** | Colab V4 training code/notebook (`8.2 KB`, zero weights/datasets). |
| `models/eye/face_landmarker.task`, `models/hand/hand_landmarker.task` | **Required deployment asset (Apache-2.0)** | **No** (excluded via `.gitignore`) | Downloaded automatically via `python scripts/setup_models.py --download` from official MediaPipe GCS URLs. |
| `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` (and `.pt`, `mobilenetv3_full`) | **Restricted research derivative (`CC BY-NC-SA 4.0` MPIIFaceGaze)** | **No** | Excluded from public Git; provisioned via private laptop bundle (`setup_models.py --export-bundle` / `--from-archive`). |
| `models/hand_v2/hand_mlp_v2_selected.pt` (plus `hand/`, `hand_v3/`) | **Required deployment asset, owner `p001` approval pending** | **No** | Excluded from public Git; provisioned alongside private model bundle (`setup_models.py --from-archive`). |
| `data/raw/diagnostic_*.png` | **Private local development data** | **No** | Local webcam captures strictly excluded by `.gitignore`. |
| `data/raw/hand_landmarks/p001/`, `data/processed/` | **Private single-participant dataset** | **No** | Excluded by `.gitignore`. |
| `models/gaze/registry/p001/`, `models/gaze/backups/`, `models/gaze/*.json` | **Private calibration / host data** | **No** | Excluded; new users calibrate via `[C]` on first run. |
| `reports/caregiver_requests.db`, `logs/`, `*.log`, `P14_TEST_RESULTS.log` | **Generated runtime data** | **No** | Local SQLite DB (`52` rows) & logs strictly excluded by `.gitignore`. |
| `.venv/`, `.venv_pi/`, `__pycache__/`, `*.pyc` | **Machine-specific environment / cache** | **No** | Recreated via `requirements.txt` / `scripts/install_raspberry_pi.sh`. |
| `.env`, `*.pem`, `*.key`, `*token*.txt` | **Secret / authentication material** | **No** | Strictly excluded; only `.env.example` placeholder template committed. |
| `backup/`, `Eyes_hand_gestures(1).ipynb`, `eyes_hand_gestures.py`, `dependency-report.json`, legacy Colab zips, PNG plots in `reports/` & `v1_deployment_reports/` | **Unnecessary large / legacy artifact** | **No** | Retained locally only outside public release allowlist. |
