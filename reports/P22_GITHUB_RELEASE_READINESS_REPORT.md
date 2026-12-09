# P22 GitHub Release Readiness Report — NRL_ARGUS (`v0.1.0-alpha`)

**Final Release Status:** **`PUBLIC_RELEASE_BLOCKED`** *(Governance Gate Only — Missing Owner-Selected Top-Level `LICENSE` File; Clean Staging Technically Verified Ready)*

---

## 1. Release Readiness Scorecard

| Check Area | Result | Evidence |
| :--- | :---: | :--- |
| **Sensitive Data & Secret Scan** | **PASS** | Zero passwords, keys, `.db`, `p001` files, or webcam PNGs in allowlist staging; `.env.example` placeholder only. |
| **Portable Path Independence** | **PASS** | `src/runtime/paths.py` resolves project/model/config paths from arbitrary CWD; zero hardcoded `/home/dipesh` in `src/`, `scripts/`, `configs/`. |
| **Model Redistribution Hygiene** | **PASS** | Zero MPIIFaceGaze (`CC BY-NC-SA 4.0`) or `p001` binary weights committed to public tree; `setup_models.py` + `MODEL_MANIFEST.json` enforce SHA-256 provisioning. |
| **Clean Staging Isolation Validation** | **PASS** | `/tmp/NRL-ARGUS-v0.1.0-alpha-staging` (`~3.0 MB`): `compileall`, `bash -n`, `main.py`, `run_p20_platform.py demo`, and `70/70` Public CI tests passed cleanly. |
| **Full Local Regression Suite** | **PASS** | Verified in workspace (`215` tests total with P22 suite — confirmed after final edit). |
| **Safety & Model Preservation** | **PASS** | Physical motors strictly `STOP`; `argus_gazenet_best.onnx` & `hand_mlp_v2_selected.pt` untouched. |
| **Raspberry Pi 4B (`aarch64`) Hardware Test** | **PENDING** | No physical Pi connected locally; `install_raspberry_pi.sh` & Pi docs clearly mark ARM64 execution pending. |
| **Top-Level `LICENSE` Confirmation** | **BLOCKED** | Owner confirmation required (`docs/LICENSE_DECISION.md`) before declaring `Apache-2.0`/`MIT` publicly and pushing. |

---

## 2. How to Unblock & Publish Safely (`PUBLIC_RELEASE_BLOCKED` -> `PUBLIC_RELEASE_READY`)

1. Review `reports/P22_PRE_RELEASE_AUDIT.md`, `reports/P22_PUBLIC_DATA_CLASSIFICATION.md`, and `docs/LICENSE_DECISION.md`.
2. Add your chosen top-level `LICENSE` file (recommended: **Apache License 2.0** for NRL-ARGUS source/docs/assets, keeping `CC BY-NC-SA 4.0` MPIIFaceGaze weights outside public Git via `setup_models.py`) inside `/tmp/NRL-ARGUS-v0.1.0-alpha-staging/`.
3. Follow [docs/GITHUB_PUBLISHING_GUIDE.md](https://github.com/lostluffyz/Argus-Reach/blob/main/docs/GITHUB_PUBLISHING_GUIDE.md) (`git init`, `git commit`, `gh repo create NRL-ARGUS --private --push`, verify repo view cleanly on GitHub, then toggle visibility to public!).
