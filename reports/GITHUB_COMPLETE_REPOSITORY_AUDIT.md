# NRL-ARGUS GitHub repository audit

**Audit date:** 2026-12-08  
**Repository:** [lostShuKurenai/NRL-ARGUS](https://github.com/lostShuKurenai/NRL-ARGUS)  
**Branch and advertised version:** `main`, `v0.1.0-alpha)  
**Target:** Raspberry Pi 4 Model B, 4 GB, 64-bit Raspberry Pi OS  
**Verdict: NOT READY**

## 1. Executive summary

The public repository contains the application source, configuration, documentation, assets and validation code. Anonymous Git access works. The audited local and published tracked trees match. A fresh Pi clone cannot complete the published installation and launch sequence. The installer has an unconditional Python name error after successful dependency imports, and a separate import error affects Python 3.11–3.13 in the core gaze module. GitHub’s only Actions run failed on that core import. The diagnostic script also reports a false simulator failure.

Both official MediaPipe models downloaded and passed SHA-256 verification. Full neural Assist and AI Drive require two privately provisioned weights. All four baseline artifacts passed strict verification after an owner-side export and import into a disposable clone. No trained model, calibration or application file in the original checkout was changed. Physical motor commands remained `STOP` throughout software validation. Pi hardware was unavailable.

## 2. GitHub and commit comparison

| Check | Result |
| --- | --- |
| Authentication | Authenticated GitHub API request returned `lostShuKurenai`. The first sandboxed `gh auth status` could not resolve the host. A network-enabled authenticated request succeeded. |
| Visibility and access | API reported public, active and unarchived, with default branch `main`. Anonymous Git ref discovery and a fresh GitHub clone succeeded. |
| Origin | Fetch and push URLs both use `https://github.com/lostShuKurenai/NRL-ARGUS.git`. |
| Local `HEAD`, original cached `origin/main`, fetched clone `origin/main`, advertised remote `HEAD` | All were `59310bd7ec10fb4fde136eace7d06322867e5ff6`. |
| History and ahead/behind | One reachable commit. Zero local-only or remote-only commits. The clone fetched and pruned origin refs and tags. The original project's Git refs were left untouched. |
| Tracked files | 397 paths, matching tree entries, modes and content. Initial original checkout had no staged, unstaged, deleted or non-ignored untracked paths. |
| Ignored files | 27,664 before the audit report was written. Section 4 accounts for them by file or disjoint group. |

## 3. Repository completeness

| Area | Published contents and deployment impact |
| --- | --- |
| Core runtime | `main.py` and 76 `src/` files across camera, eye, gaze, hand, control, fusion, runtime, sim, hardware, IoT and Reach. Source exists for the normal and lightweight Pi runners. |
| Assist and calibration | Gaze inference, geometric and neural backends, gaze registry, fitting, layout reliability gates, screen calibration wizard and mouse fallback source are tracked. Calibration is performed locally for each operator, display and camera position. |
| Drive | Hand landmarks, feature preprocessing, gesture vocabularies, Hand V2 classifier architecture, Motion V4 research code, simulator and arming/STOP logic are tracked. Live AI mode needs the hand landmarker and private checkpoint. |
| Care | The dashboard server, in-source UI, SQLite schema and request store are tracked. Operational databases are created locally. No database seed is required for a new install. |
| Companion, Watch and Link | Companion renderer/client and speech infrastructure, Watch synthetic replay and optional recorded analysis, Link health/event/MQTT/serial contracts and tests are tracked. Link is integration and health tooling. Watch’s default replay is **SIMULATED**. |
| Assets and config | 13 PNG pictograms and their attribution file, nine config files, model registry and model manifest. Verify Hindi font rendering on target. |
| Tooling and research | 69 scripts, 42 test files, 64 docs, 89 reports, three notebooks, one V4 Colab source ZIP and three requirements files. Desktop, ARM Pi and Colab dependency sets cover different scopes. Full test discovery expects some intentionally unpublished model and research artifacts. |

## 4. Complete missing-file inventory

The P22 staging manifest enumerates 395 files while the public tree has 397. It omits two Hand comparison JSON files. The tracked synthetic P7 report differs from its listed digest, and the staging manifest lists a digest for a previous copy of itself. Regenerate the release inventory from the audited commit and exclude self-hashing. A full test run also regenerates the tracked synthetic report in its temporary working tree.

No tracked source, script, config, test, documentation or UI path in the original project was omitted from GitHub. The essential runtime gaps are deploy-time models and machine-generated calibration. The model categories below distinguish official downloads from private weights. A root `LICENSE` is an accidental **release deliverable omission** in both copies. The deployment requires no pre-existing patient database, dataset or personalized calibration file.

The following is the full workspace-only inventory by path or disjoint group. Legacy Colab bundles are development artifacts. Their absence breaks tests that assume they exist. Rebuild appropriate packages or gate those tests instead of publishing unchecked bundles.

| Classification | Workspace-only path or disjoint group | Files |
| --- | --- | ---: |
| Automatically downloadable dependency | `.venv/ (environment generated by dependency installation)` | 27278 |
| Automatically downloadable dependency | `models/eye/face_landmarker.task` | 1 |
| Automatically downloadable dependency | `models/hand/hand_landmarker.task` | 1 |
| Intentionally excluded for privacy, security or licensing | `Local root log or unreviewed notebook` | 2 |
| Intentionally excluded for privacy, security or licensing | `backup/ (local data or backup)` | 2 |
| Intentionally excluded for privacy, security or licensing | `data/ (local data or backup)` | 22 |
| Intentionally excluded for privacy, security or licensing | `models/ local calibration and registries (names withheld)` | 140 |
| Intentionally excluded for privacy, security or licensing | `reports/ (local database/log)` | 1 |
| Optional development or research file | `Generated Python bytecode by top-level path (__pycache__)` | 1 |
| Optional development or research file | `Generated Python bytecode by top-level path (scripts)` | 66 |
| Optional development or research file | `Generated Python bytecode by top-level path (src)` | 76 |
| Optional development or research file | `Generated Python bytecode by top-level path (tests)` | 42 |
| Optional development or research file | `dependency-report.json` | 1 |
| Optional development or research file | `exports/ local generated bundle (review content before distribution)` | 2 |
| Optional development or research file | `eyes_hand_gestures.py` | 1 |
| Optional development or research file | `models/gaze_net/v1_deployment_reports/reports/test_error_distribution.png` | 1 |
| Optional development or research file | `models/gaze_net/v1_deployment_reports/reports/training_curves.png` | 1 |
| Optional development or research file | `models/gaze_net_exp/stage_a_7500/training_history.json` | 1 |
| Optional development or research file | `models/gaze_net_exp/stage_b_15000/training_history.json` | 1 |
| Optional development or research file | `models/gaze_net_exp/training_history.json` | 1 |
| Intentionally excluded for privacy, security or licensing | `reports/mpiifacegaze_pilot_sample_grid.png` | 1 |
| Private model requiring separate provisioning | `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` | 1 |
| Private model requiring separate provisioning | `models/gaze_net/ds_cnn_full/argus_gazenet_best.pt` | 1 |
| Private model requiring separate provisioning | `models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx` | 1 |
| Private model requiring separate provisioning | `models/gaze_net/mobilenetv3_full/argus_gazenet_best.pt` | 1 |
| Private model requiring separate provisioning | `models/gaze_net_exp/argus_gazenet_ds_cnn_exp.pt` | 1 |
| Private model requiring separate provisioning | `models/gaze_net_exp/stage_a_7500/argus_gazenet_best.pt` | 1 |
| Private model requiring separate provisioning | `models/gaze_net_exp/stage_a_7500/argus_gazenet_resume_state.pt` | 1 |
| Private model requiring separate provisioning | `models/gaze_net_exp/stage_a_7500/argus_gazenet_stage_a_ds_cnn.pt` | 1 |
| Private model requiring separate provisioning | `models/gaze_net_exp/stage_b_15000/argus_gazenet_best.pt` | 1 |
| Private model requiring separate provisioning | `models/gaze_net_exp/stage_b_15000/argus_gazenet_resume_state.pt` | 1 |
| Private model requiring separate provisioning | `models/gaze_net_exp/stage_b_15000/argus_gazenet_stage_b_ds_cnn.pt` | 1 |
| Private model requiring separate provisioning | `models/gaze_net_v3/argus_gazenet_v3_bounded_exp.pt` | 1 |
| Private model requiring separate provisioning | `models/hand/hand_mlp_selected.pt` | 1 |
| Private model requiring separate provisioning | `models/hand/hand_mlp_v1_wrist_l2_63d.pt` | 1 |
| Private model requiring separate provisioning | `models/hand/hand_mlp_v2_isotropic_geom_84d.pt` | 1 |
| Private model requiring separate provisioning | `models/hand/hand_mlp_v2_isotropic_geom_86d.pt` | 1 |
| Private model requiring separate provisioning | `models/hand_v2/hand_mlp_v2_84d_std_mlp128_64.pt` | 1 |
| Private model requiring separate provisioning | `models/hand_v2/hand_mlp_v2_selected.pt` | 1 |
| Private model requiring separate provisioning | `models/hand_v2/hand_mlp_v3_104d_std_ln_mlp192_96.pt` | 1 |
| Private model requiring separate provisioning | `models/hand_v2/hand_mlp_v3_104d_std_mlp128_64.pt` | 1 |
| Private model requiring separate provisioning | `models/hand_v2/hand_mlp_v3_104d_std_mlp96_48.pt` | 1 |
| Private model requiring separate provisioning | `models/hand_v3/hand_mlp_v3_exp.pt` | 1 |
| **Total** | **All ignored regular/worktree entries enumerated by Git** | **27,664** |
Groups omit private identifying filenames and generated environment internals. Counts describe the original project before writing this audit.

## 5. AI model availability and integrity

Full digests and input/output contracts are in [the published manifest](https://github.com/lostShuKurenai/NRL-ARGUS/blob/59310bd7ec10fb4fde136eace7d06322867e5ff6/models/MODEL_MANIFEST.json).

| Artifact | Expected path | Bytes | Provisioning and observed result |
| --- | --- | ---: | --- |
| Google Face Landmarker float16 v1 | `models/eye/face_landmarker.task` | 3,758,596 | Official Apache-2.0 channel per manifest. Downloaded and verified. |
| Google Hand Landmarker float16 v1 | `models/hand/hand_landmarker.task` | 7,819,105 | Official Apache-2.0 channel per manifest. Downloaded and verified. |
| GazeNet DS-CNN ONNX | `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` | 420,446 | Private provisioning under project policy. Manifest records MPIIFaceGaze provenance and noncommercial restrictions. Local and imported copies verified. Gaze output is for communication. |
| Hand V2 selected MLP | `models/hand_v2/hand_mlp_v2_selected.pt` | 95,721 | Private, owner approval pending for public redistribution. Local and imported copies verified. Preserve the 104-feature, seven-class contract. |
| DS-CNN PyTorch | `models/gaze_net/ds_cnn_full/argus_gazenet_best.pt` | 430,149 | Optional private reference. Local copy verified. |
| MobileNetV3 ONNX | `models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx` | 4,251,248 | Optional private research model. Local copy verified. |

The empty clone had four required models missing and two optional models absent. `--download` fetched both official files and exited 0. Strict verification still exited 1 until the two private weights were installed. The default export includes the four required files available on disk and the manifest. It validates each included file and silently skips a missing file, so run `--check --strict` before exporting. The separate import test verified the default archive in a temporary, provisioned clone.

The public manifest does not cover every research backend in the registry or CLI. MobileNetV3 PyTorch, stage-B experimental DS-CNN, bounded GazeNet V3, old Hand MLPs and experimental Hand V3 require separately authorized and documented artifacts. Hybrid Gaze V2 depends on its component models and fresh calibration where applicable. Research training/resume states are unnecessary for deployment. Keep those weights and personalized calibration out of public releases. The public dataset record states CC BY-NC-SA 4.0. Treat the project's stated derivative-weight restrictions as the operational policy and obtain owner approval before any redistribution. [MPIIFaceGaze dataset record](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi%3A10.18419%2Fdarus-3240)

## 6. Raspberry Pi deployment readiness

| Stage | Finding |
| --- | --- |
| Clone | Verified against GitHub. Replace the placeholder URL in both installation guides. |
| ARM64 resolution | Binary-only metadata resolution succeeded for Linux `aarch64`, glibc 2.36 target, CPython 3.11 and 3.13. Both resolved 34 packages, including MediaPipe 1.3.0, ONNX Runtime 1.32.0, torch 2.15.0+cpu, OpenCV contrib 5.1.0.95, Pillow 13.0.0 and pure-Python MQTT/serial/QR packages. NumPy resolved to 2.4.6 on 3.11 and 2.5.5 on 3.13. This was cross-platform resolution, with no native ARM64 install or imports. |
| Installer | Project-relative root and dedicated `.venv_pi`, with an ARM64/Python gate and OS packages through apt. The final import verification imports `numpy` then references undefined `np`. Hence both installation and `--check-only` stop at step 4 after imports succeed. An actual `--check-only` run with the existing host interpreter delegated through a temporary `.venv_pi` wrapper reproduced this at the normal installer entry point. The script skips pip on reuse when six core modules import, so updated requirements and missing optional packages can go undetected. Check the Trixie GLib package name/alias, Tk availability for the graphical launcher, and PortAudio if optional audio is used. |
| Dependency claims | `--extra-index-url` also considers PyPI candidates. PyPI torch 2.15.0 metadata declares Linux CUDA dependencies. The observed cross-resolution selected the CPU wheel, and an unpinned future install can differ. Explicitly constrain the verified CPU wheel/source and lock dependencies per supported Python/architecture. MediaPipe currently declares OpenCV contrib, Matplotlib and sounddevice transitive dependencies. Keep one OpenCV distribution and avoid claiming a Matplotlib-free Pi installation. |
| Model provisioning | Verified on the host with official downloads and a private export/import round trip. Installer currently checks and tolerates missing models. Assist selects ONNX in the Pi launch profile, while lightweight `pi4_deployment.json` defaults to geometric gaze with fallback allowed. State which profile is being validated. |
| Diagnostics | With loopback available the clean-clone report was produced, flagged all four missing required models and showed null-input physical `STOP`. The simulator readiness probe passes keyword-only `dt_s` positionally and reports a false failure. It still returns 0. The LAN address probe can raise before JSON is emitted when socket creation is denied. Treat process exit alone as insufficient evidence. |
| Launch and camera | Host headless simulated runs exercise the portable launcher and lightweight Pi runner. The script selects `.venv_pi` first on ARM64 and guards GUI entry when neither display variable exists. Validate a single USB UVC/V4L2 webcam, camera permissions and an actual MJPG mode at the configured index. CSI/libcamera compatibility and reliable handling of an occupied camera require hardware testing. |
| Display and 4 GB RAM | Check XWayland/XCB or another supported window backend on the Pi desktop, XCB shared libraries, fullscreen behavior, Tk and Hindi glyphs. A display environment variable alone does not ensure usable Qt. Config requests two CPU threads, 640×480 MJPG, bounded histories and a latest-frame slot. Measure install disk/temp/cache, peak RSS, thermal throttling, capture latency and stability on a 4-GB board. The installer’s 2 GiB free-space gate is a lower bound. |
| Safety | Dry-run driver and enforced physical `STOP`. Gaze is communication-only. Drive is simulation-only, requires explicit local arming, and returns disarmed after local E-STOP reset. Keep hardware disconnected for the bench verification. |

Official Raspberry Pi OS currently lists Trixie for current 64-bit images. Google’s published Raspberry Pi support statement covers Pi 5 or newer for the current ARM64 MediaPipe wheel. The ARM64 tag alone leaves Pi 4 CPU/runtime compatibility unverified. [Raspberry Pi OS downloads](https://www.raspberrypi.com/software/operating-systems/) · [MediaPipe Python setup](https://developers.google.com/edge/mediapipe/solutions/setup_python) · [MediaPipe wheel metadata](https://pypi.org/project/mediapipe/1.3.0/) · [PyTorch CPU index](https://download.pytorch.org/whl/cpu/torch/) · [PyPI torch metadata](https://pypi.org/pypi/torch/2.15.0/json) · [Debian Trixie GLib package](https://packages.debian.org/en/trixie/libglib2.0-0t64)

## 7. README and documentation

| Topic | Audit result |
| --- | --- |
| Clone | Both README examples and the Pi guide use `<YOUR_GITHUB_USERNAME>`. The commands fail as pasted in a shell. Section 13 provides the repository URL. |
| Documentation links | README has nine workstation-only `file://` links spanning the Pi guide, command reference, security, license and attribution docs, contribution guide and publishing guide. The target files are tracked and should use repository-relative links. The scan found no unresolved relative Markdown file targets. Section-internal anchors and the full set of external links were outside that automated check. |
| Dependencies | Desktop instructions point to the four-package pinned developer requirements, which omit direct ONNX Runtime and Pillow requirements despite full-module examples. Existing desktop imports are evidence for the established environment only. Document interpreter/OS scope and separate public, full and optional dependency sets. |
| Pi setup and models | Commands use the intended `.venv_pi` and provisioning script. Installer errors prevent the documented sequence from completing. Explain that strict checks require both private baseline artifacts even when using a geometric or communication-only mode. |
| Module commands | Assist, Care, Drive, Eye Lab, Companion, Watch and GUI have explicit examples. Link lacks an equivalent standalone recipe in README. Document `bash scripts/launch_argus.sh health` and the optional broker/transport configuration, or link to `docs/ARGUS_LINK_ARCHITECTURE.md` and `docs/P15_MQTT_INTEGRATION_GUIDE.md`. |
| Eye calibration and hand use | Calibration keys, screen layouts and camera guidance exist. Put first-run uncalibrated state, local setup, Drive `K` arming and `R` reset with disarmed result beside their launch examples. |
| Smartphone | The Pi guide gives trusted-LAN and token login steps. The bare Care command prints an auto-generated token to terminal output. For integrated Assist, use the hidden prompt and keep network binding/TLS explicit. Companion needs its own token prompt when talking to authenticated LAN Care. Avoid showing credentials in terminal logs or screenshots. |
| Troubleshooting and updates | `git pull --ff-only origin main` is correct. README's full-suite invocation fails on missing artifacts and the multi-script `bash -n a b c` form checks only the first file. The guide’s installer rerun can skip dependency updates. Distinguish public CI from private research tests and use individual Bash syntax checks. |
| Milestone docs | Prior P22 readiness reports and checkpoints refer to pre-publication staging and older test outcomes. Use this commit’s Actions results, manifest checks and fresh-clone evidence when reporting status. |

## 8. Security, privacy and licensing

The audit scanned blobs reachable from the public advertised refs and the original refs at the same single commit, including the tracked ZIP and all tracked notebooks. The scan used token/key formats, password-like assignments, URL credentials, path and participant markers, SQLite signatures, notebook structure, archive member types and focused review of reports. No confirmed live credential, private key, patient SQLite database, raw recording, restricted model binary or dataset payload was found in that scope. Four files with password-like assignments were test fixtures. This was a targeted content review and pattern scan. It cannot establish the contents of provider caches, hidden or deleted refs, forks, artifacts outside the audited Git tree, or guarantee that arbitrary secrets are absent.

- **Public participant-linked information.** `reports/P14_PERSONALIZED_CALIBRATION_REPORT.json` exposes user-reported live calibration outcome fields alongside clearly separate synthetic results. `SESSION_CHECKPOINT.md`, `reports/P14_VERTICAL_GAZE_ROOT_CAUSE.md`, `reports/P13_1_PERSONALIZED_AI_REPORT.md` and related reports carry live-use observations, operator context, local paths or coded participant references. Review consent, necessity and reidentification risk. Remove or aggregate sensitive material only after approval. If history remediation is needed, coordinate it separately with the owner and account for copies already made.
- **Raw versus derived information.** No personalized calibration JSONs, registries/backups, operational Care DB, or raw datasets were tracked. `reports/P13_CALIBRATION_COMPARISON.json` includes synthetic and benchmark-participant-derived summaries. Reports and checkpoint notes can still disclose human performance context. Avoid copying their values into release or audit summaries.
- **Notebooks and ZIP.** Three notebooks plus the notebook inside the public V4 Colab ZIP had zero saved outputs and zero attachments. Notebook-level metadata held kernelspec and/or language information. The ZIP contained five source/document/manifest entries, without model, dataset or SQLite payloads. Review notebook source cells and the exported source before future releases. Legacy archives remain local.
- **Runtime security and privacy.** Care loopback is the safe default for local validation. LAN commands use authentication and optional TLS. Plain HTTP and printed tokens warrant explicit demo-only guidance for synthetic data. Do not use command-line credentials or record generated tokens. Keep Watch synthetic and recorded evidence clearly labelled. Preserve the disabled physical output and separate local simulator controls.
- **License.** No root project `LICENSE`, and GitHub's API returned no detected license. The available public source has no explicit repository-wide open-source grant. Third-party libraries/models have attributions in `THIRD_PARTY_NOTICES.md`, `docs/MODEL_LICENSES.md`, `docs/DATASET_LICENSES.md` and the pictogram notice. Verify coverage for generated distributions, transitive packages and upstream model/dataset terms before publishing. The project source license, artwork notice and weight/dataset permissions require separate owner decisions.

## 9. Validation results

Host was x86_64 Arch Linux. Software validation used the established Python 3.14.8 virtual environment against temporary clones, plus isolated Python 3.12.16 and ARM64 metadata checks. The original project working tree and GitHub were left read-only. The temporary clones used generated test DBs and synthetic requests only.

| Check | Observed result |
| --- | --- |
| Python syntax and shell syntax | `compileall -q src scripts tests main.py` passed. All three tracked shell scripts independently passed `bash -n`, including the Intel launcher. |
| Model-independent workflow subset | 70 passed, 0 failures, 0 errors, 0 skipped in 7.311 s with loopback enabled on Python 3.14.8. Restricted run gave 65 passed and five socket errors. |
| Full discovery, public checkout, loopback enabled | Ran 215 in 79.952 s. 180 passed, 34 assertion failures, one error, 0 skipped. Failure examples include missing official and private weights, experimental checkpoints and V1/V3 Colab ZIPs. The ONNX parity error occurs while opening an absent ONNX artifact. One synthetic test updates a tracked report in its disposable working tree. The sandbox run had 164 passes, 35 failures and 16 errors before loopback was allowed. |
| Dependency checks | Desktop `pip check` passed. NumPy, OpenCV, MediaPipe, ONNX Runtime, CPU Torch, Pillow and Tk imported. Optional `paho.mqtt.client`, `serial` and `qrcode` were absent in the host environment. Native Pi package install was blocked by lack of ARM64 hardware. |
| Manifest and archive | Empty clone strict check exited 1. Public download verified two models and still left strict check at 1. Workspace strict check verified all six entries. Private export/import in a separate disposable clone and post-import strict check exited 0 with four required models verified. |
| Installer | Dry-run exited 0. Direct install on x86_64 and check-only without `.venv_pi` both rejected the environment. Source and a direct check of the actual version-print command identify the distinct undefined-`np` failure after correct imports. No system dependencies were installed. |
| Launcher and platform smoke | Help and menu health selection succeeded, direct `main.py` reported physical STOP, and the P20 simulated demo exited 0 with its five scenarios passing. Parsed Assist, Drive, Care, Watch and Companion CLI help. A five-frame headless Companion demo completed. The lightweight Pi runner completed bounded synthetic frames with and without provisioned baseline models. |
| IoT, simulator and safety | Public suite covered Care request/reply/reconnect, Watch and Companion dashboard integrations, null-frame STOP, simulated state transitions and safety workflows. Loopback diagnostics could bind Care and reported physical STOP. The independent simulator readiness probe itself failed on the argument mismatch. |
| Physical/hardware checks | Pi 4 install and GUI, physical camera throughput, mobile phone on target Wi-Fi, audio, hardware thermals/RSS and human calibration were blocked. No physical motors or real riders were used. |

Additional host checks returned the following results.

- Evaluating the unchanged calibration module on isolated CPython 3.12.16 with NumPy reproduced `NameError: name 'Any' is not defined`. Running the installer's real `--check-only` entry point with the host imports available reproduced `NameError: name 'np' is not defined`.
- The provisioned clone ran bounded camera-free Assist, keyboard Drive, Companion standalone and ONNX communication-only Pi smoke checks with exit 0. The graphical launcher dry-run and synthetic Watch replay also exited 0. The Care CLI served dashboard HTML over loopback with HTTP 200.
- The three-iteration provisioned host benchmark exited 0 at about 468 MiB measured peak process RSS. It was a synthetic x86_64 benchmark and provides no Pi throughput measurement.
- The Intel guide’s software Reach check exited 0, showing simulated alert handling, independent E-STOP latch, explicit reset to DISARMED and physical STOP. Its model-and-calibration gate exited 1 on the absent operator-specific 1200×900 calibration. Private calibration was intentionally not imported.

## 10. GitHub Actions and release status

- `.github/workflows/ci.yml` is active and triggers on pushes and pull requests for `main` or `master`. It uses Ubuntu 24.04 and Python 3.12. The API returned one completed failed run for the audited commit. Checkout, dependency install, compile and repository integrity checks passed. The selected test step exited 1 loading `tests/test_safety_and_commands.py`, before the workflow test list could run. The traceback ends at `src/gaze/calibration.py:293`, where `Dict[str, Any]` uses an unimported `Any`. Python 3.14’s deferred annotation evaluation masks the import-time defect in the desktop test run. [GitHub Actions run](https://github.com/lostShuKurenai/NRL-ARGUS/actions/runs/48067304743)
- The fetched refs had no tags. The GitHub Releases API returned an empty array. `v0.1.0-alpha` is documented in project files only. The public source clone and a versioned release are distinct distribution channels. [GitHub releases](https://github.com/lostShuKurenai/NRL-ARGUS/releases)

## 11. Issues by priority

| Priority | Issue |
| --- | --- |
| Critical | Supported-Python import failure in `src/gaze/calibration.py` breaks core runtime and public CI. |
| Critical | The Pi installer aborts at the successful-import version report because `np` is undefined. |
| High | Public personalized/live evaluation summaries and contextual details require a consent and publication review. |
| High | Root license absent on a public repository, and no versioned release is available. |
| High | The only documented default neural/AI path needs private weights and separate owner-authorized transfer. The public flow needs a clearly validated fallback and an explicit readiness output. |
| High | Pi 4 runtime, display, camera and memory remain unverified. Diagnostics give a false simulator failure and succeed at process level with missing models. |
| Medium | Dependency ranges and extra index weaken reproducibility. Installer reuse bypasses updates. Trixie system packages and display dependencies need native verification. |
| Medium | Placeholder clone commands, workstation links and ambiguous standalone Care/Companion token handling make the documentation unreliable. |
| Medium | Full public test discovery assumes local research binaries/archives. CI has one Python version and no native Pi coverage. Bash syntax blocks cover only the first script in a multi-filename command. |
| Low | Public milestone documentation includes stale staging claims and internal paths. Consolidate public status and release metadata after the technical and privacy gates are satisfied. |

## 12. Recommended fixes for owner approval

1. Import `Any` or consistently postpone annotations and validate on Python 3.11, 3.12 and 3.13. Bind `np` in the installer import smoke. Pass `dt_s` as a keyword in diagnostics, make LAN probing tolerant of unavailable sockets, and expose a strict readiness check with explicit model/profile scope.
2. Lock ARM64 CPU wheels and validate system dependencies on the chosen Raspberry Pi OS. Resolve dependency updates on installer rerun, verify with `pip check`, and record package, GUI, camera, thermal and memory evidence on Pi 4B.
3. Run public CI on supported Python versions without private assets. Use clear skips or a separate private matrix for expected research files. Run each Bash syntax check separately. Add a release gate using the actual remote commit and an unmodified fresh checkout.
4. Correct clone URLs, relative links, missing prerequisites, auth guidance, module launch recipes and staged calibration instructions. Mark early STOP-only or manual modes and Watch replay appropriately.
5. Review public reports and notebook source for consent and provenance. Approve a source license and model-distribution policy. Once CI and the Pi bench pass, approve and publish the intended tag and release as separate actions.

## 13. Exact next deployment commands

These are owner-side commands for an authorized deployment. Run the installer and full application sequence **after** the installer and Python import fixes are approved and available on the chosen revision. The current revision supports cloning and the model download/hash operations.

### On the Pi

```bash
git clone --branch main https://github.com/lostShuKurenai/NRL-ARGUS.git "$HOME/NRL-ARGUS"
cd "$HOME/NRL-ARGUS"
git rev-parse HEAD
uname -m
python3 --version
bash scripts/install_raspberry_pi.sh --dry-run
python3 scripts/setup_models.py --download

# After the deployment fixes are available on the reviewed revision:
bash scripts/install_raspberry_pi.sh
.venv_pi/bin/python -m pip check
.venv_pi/bin/python scripts/setup_models.py --download
```

### On the authorized source workstation

Run from the project root. Use an SSH account and hostname you control. The bundle contains official tasks and the two private baseline files plus the model manifest. The transfer should go directly to your Pi over authenticated SSH.

```bash
.venv/bin/python scripts/setup_models.py --check --strict
umask 077
argus_bundle_dir=$(mktemp -d)
argus_bundle="$argus_bundle_dir/argus_private_models.tar.gz"
.venv/bin/python scripts/setup_models.py --export-bundle "$argus_bundle"
(
  cd "$argus_bundle_dir" &&
  sha256sum argus_private_models.tar.gz > argus_private_models.tar.gz.sha256
)
read -r -p 'Authorized Pi SSH destination (user@host): ' argus_pi_ssh
ssh "$argus_pi_ssh" 'umask 077; mkdir -p "$HOME/.argus-provision"; chmod 700 "$HOME/.argus-provision"'
scp -p "$argus_bundle" "$argus_bundle.sha256" "$argus_pi_ssh:.argus-provision/"
```

### On the Pi after transfer

```bash
(cd "$HOME/.argus-provision" && sha256sum -c argus_private_models.tar.gz.sha256)
cd "$HOME/NRL-ARGUS"
.venv_pi/bin/python scripts/setup_models.py --from-archive "$HOME/.argus-provision/argus_private_models.tar.gz" --strict
.venv_pi/bin/python scripts/setup_models.py --check --strict
sha256sum -c <<'ARGUS_SHA256'
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  models/eye/face_landmarker.task
fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  models/hand/hand_landmarker.task
78fe9393e6b095b815a7cfe7a72a32a1971d8c36d4238535365b66f651b7ad8f  models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx
0a899e32140b61bc49bedfebe96a96e8a05cfa7f9de3135575bec53d2e74144b  models/hand_v2/hand_mlp_v2_selected.pt
ARGUS_SHA256

.venv_pi/bin/python -m compileall -q src scripts tests main.py
bash -n scripts/install_raspberry_pi.sh
bash -n scripts/launch_argus.sh
bash -n scripts/launch_intel_demo.sh
.venv_pi/bin/python main.py
v4l2-ctl --list-devices
.venv_pi/bin/python scripts/diagnose_pi_runtime.py --config configs/pi4_deployment.json --probe-camera --output logs/pi-bench.json
.venv_pi/bin/python scripts/run_pi_deployment.py --config configs/pi4_deployment.json --mode communication_only --gaze-backend gazenet_ds_cnn_onnx --headless --max-frames 300
.venv_pi/bin/python scripts/benchmark_pi_performance.py --config configs/pi4_deployment.json --iters 20 --output logs/pi-benchmark.json
```

From the Pi desktop, run one camera application at a time. Use `C` to calibrate locally after setting the physical display and webcam position. Read the reported layout reliability before enabling gaze selection. Use simulated patient requests for network rehearsal and keep physical motor output `STOP`.

```bash
bash scripts/launch_argus.sh assist
bash scripts/launch_argus.sh drive
bash scripts/launch_argus.sh eye-lab
bash scripts/launch_argus.sh care --port 8765
bash scripts/launch_argus.sh companion --dashboard-url http://127.0.0.1:8765
bash scripts/launch_argus.sh watch
bash scripts/launch_argus.sh health
```

For authenticated smartphone testing, stop standalone Care before starting Assist on the same port, use the hidden token prompt and open `http://PI_LAN_IP:8765/login` from the same trusted private Wi-Fi. Use TLS for sensitive traffic and use synthetic data for this prototype bench run.

```bash
.venv_pi/bin/python scripts/run_argus.py --reach-profile pi4_single_device --lan --prompt-auth-token --fullscreen
# Separate terminal for Companion when using that authenticated Care instance:
bash scripts/launch_argus.sh companion --dashboard-url http://127.0.0.1:8765 --prompt-auth-token

# Future review-and-update:
git pull --ff-only origin main
bash scripts/install_raspberry_pi.sh
.venv_pi/bin/python scripts/setup_models.py --check --strict
```

## 14. Final verdict

**NOT READY** for the documented Raspberry Pi 4 clone-to-launch workflow at `59310bd7ec10fb4fde136eace7d06322867e5ff6`. The source tree can be cloned and exercised in headless host tests, and baseline model provisioning works with authorized owner access. Release readiness requires the verified code fixes, passing supported-Python CI, owner privacy/license decisions and a physical Pi 4 bench run with motors disconnected.
