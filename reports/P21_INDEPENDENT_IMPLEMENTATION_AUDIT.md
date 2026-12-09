# P21 Independent Implementation Audit Report

**Workspace:** `.`  
**Audit Scope:** Verification of P15–P20 runtime integration, UI accessibility, Watch evaluation, Companion/MQTT wiring, and deployment profiles.

---

## 1. Documentation & Project Brief Check

- **`Argus-Reach-Project-Brief.pdf` / `.md`:** Independently searched across project directories and parent folders — **absent**. Authoritative requirements continue to be tracked against `docs/ARGUS_REACH_REQUIREMENTS_MATRIX.md` without inventing missing brief contents.

---

## 2. Independent Findings vs Prior Reported Baseline

| Subsystem Check | Initial Audit Finding | P21 Remediation & Final Verified Behavior |
| :--- | :--- | :--- |
| **All 9 patient requests in live UI** | Default `--layout focus4` had 4 tiles; `[L]` called `cycle_layout_mode()` which cycled `SUPPORTED_UI_LAYOUTS` (`focus4`, `horizontal2`, `diagnostic`, `legacy`) and **skipped `paginated9`** unless passed explicitly via CLI. | Added `include_experimental: bool = False` option to `PatientCommunicationController.cycle_layout_mode()` (preserving P13 tests) and enabled `include_experimental=True` in `scripts/run_argus.py` (`[L]` now reaches `paginated9` covering all 9 canonical requests across Pages 1–3; `--intel-demo` remains `focus4 <-> horizontal2`). |
| **Gaze page navigation** | Functional via `Next Page` tile (`__NEXT_PAGE__`) in `paginated9` and idle `auto_scan_pages` in `horizontal2`. Top nav bar overlapped top HUD panel in `paginated9` / `horizontal2`. | Adjusted tile `top_margin=0.115` and added `top_inset_px` HUD offset in `render_patient_communication_screen` + `src/runtime/unified_ui.py` so `[Ask]/[Drive]/[Care]` tabs never overwrite headers or tiles. |
| **Rest Eyes & safe resume** | Gaze triggers were blocked properly (`exit_rest_eyes(trigger="gaze") == False`), **but** Care Dashboard `/api/patient/resume_rest` failed to resume over HTTP polling and was overwritten in local store mode by `update_communication_state(rest_eyes_mode=self.rest_eyes_mode)`. | Added monotonic `rest_eyes_resume_seq` counter in `LocalIoTStateStore` and synced `_last_rest_resume_seq` before state writes in `PatientCommunicationController.poll_caregiver_feedback()` (local + HTTP). |
| **Caregiver replies -> Assist UI** | Reached patient HUD but truncated to 26–28 chars inside header line and collided with top nav bar. | Added dedicated prominent high-contrast `CAREGIVER REPLY` toast pill above footer (`[:72]`) alongside `SpeechQueueService` dedup announcement. |
| **Speech on genuine events** | `SpeechQueueService` queued patient confirm/cancel, Care ack, Care reply, and `VirtualCompanionController` cues when `--tts` / Companion active. | Wired `SpeechQueueService`, optional `--companion`, and optional `--mqtt` (`ArgusLinkMQTTBridge`) directly into `scripts/run_argus.py` (`MQTTBrokerConfig(broker_host=..., broker_port=...)`). |
| **Urgent events lock Mobility Sim** | Local `iot_store` shared `SafetyEventSupervisor` locked mobility immediately; remote Care HTTP `--dashboard-url` locks did not propagate to `CentralApplicationController`. | Propagated `safety_supervisor.mobility_locked` (`_remote_safety_locked`) into `CentralApplicationController.arm_mobility()` and `step()`. |
| **Persistent locks across restarts** | Verified: `LocalIoTStateStore` saves unresolved `safety_events` to SQLite and reloads `mobility_locked=True` on restart (`sqlite_restart_lock_persisted=True`). | Verified intact in automated & IoT restart tests. |
| **Companion real-event sync** | `run_companion.py` worked standalone without `--auth-token` support for `--lan` Care servers, and `run_argus.py` did not update Care `companion_status` or `camera_health`. | Added `--auth-token` to `scripts/run_companion.py` and synced `VirtualCompanionController` + `iot_store.update_camera_health(...)` in `scripts/run_argus.py` (when `--companion` or profile enables it). |
| **Watch -> Care Dashboard** | `CaregiverDashboardServer` had `GET /api/watch` only; no `POST /api/watch` intake existed, and `Watch` only had replay mocks without a frame-level video analyzer. | Implemented `POST /api/watch` (auth + forbidden-key rejection + `SafetyEventSupervisor` escalation), `RecordedMotionWatchBackend`, and `evaluate_recorded_video_watch()` in `src/reach/watch.py` + `scripts/run_watch_replay.py`. |
| **MQTT operational vs mock** | `PahoMQTTTransport` & `ArgusLinkMQTTBridge` implemented; local `.venv` lacks `paho-mqtt` and `mosquitto`, so local desktop runs safely on `MockMQTTTransport` until Pi/broker install. | Fixed `MQTTBrokerConfig(broker_host=..., broker_port=...)` bug discovered in `run_argus.py` `--mqtt`; verified stale, nested forbidden keys, topic ACL, and bounded queue overflow (`4/4` messages). |
| **Deployment profiles (`configs/argus_reach_profiles.json`)** | All 9 profiles existed only in JSON (`package_pi_deployment.py` copied the file, zero runtime scripts loaded it). | Added typed `ReachDeploymentProfile` + `list_reach_profiles()` + `load_reach_profile()` in `src/runtime/pi_runtime.py` wired into `scripts/run_argus.py --reach-profile` and `scripts/argus_launcher.py`. |
| **Launcher scripts** | `scripts/launch_argus.sh` was terminal-only; `scripts/argus_launcher.py` lacked `watch`, `companion`, and GUI launcher modes. | Verified all bash launcher script targets exist; added `watch`/`companion`/`gui` to `argus_launcher.py` & `gui` to `launch_argus.sh`; built Tkinter `scripts/run_argus_launcher.py` with webcam mutual exclusion. |
| **Tracking-loss feedback & 800x480 readability** | Tracking loss showed only small `Track: TRACKING_LOST` HUD text; Rest Eyes text `width // 2 - 410` clipped on `800x480`. | Added high-contrast `"EYE TRACKING LOST"` banner in GAZE mode and centered Rest Eyes typography dynamically via `cv2.getTextSize`. |

---

## 3. Hardware Safety & Clinical Invariants

- Physical motor output remained strictly **`STOP`** across every test, live headless dry-run, Watch evaluation, and endurance run.
- Gaze remains strictly isolated to communication and never commands mobility.
- Recorded/simulated Watch cues (`POSSIBLE_FALL`, `POSSIBLE_SEIZURE`, `NO_RESPONSE`) remain **EXPERIMENTAL & NON-DIAGNOSTIC** and compute precision/recall only when explicit ground-truth annotations are supplied.
