# P23.1 Original Brief Compliance Audit

**Reference Documents:**
- `/home/dipesh/Downloads/Argus-Reach-Project-Brief.pdf` (4 pages, including mirror-view gesture illustrations)
- `/home/dipesh/Downloads/Argus-Reach-Project-Brief.md`

---

## Compliance Matrix

| Brief Section | Requirement | Status | Evidence / Notes |
|---|---|---|---|
| **1. Goals** | Eye-only patient requests, hand-gesture drive simulation, caregiver alerts | **Implemented (Software/Sim)** | `run_argus.py`, `run_hand_simulator_live.py`, `dashboard.py` |
| **3. Patient Screen** | 9 buttons (`Help, Pain, Water, Food, Toilet, Medicine, Yes, No, Family`), EN/HI spoken, 1/1.5/2.5s dwell, progress bar, look-away cancel, `Rest eyes`, `"Someone is coming"` reply | **Implemented & Verified** | `src/iot/patient_ui.py`, `src/reach/speech.py`, `tests/test_p23_1_reach.py` |
| **4. Wheelchair Gestures** | Hand V2 (`FORWARD, BACKWARD, LEFT, RIGHT, OPEN_PALM, CLOSED_FIST, UNKNOWN`) + experimental `p16_reach_exp` (`three_fingers` 2s unlock) + research-only head control | **Preserved & Labelled** | Hand V2 preserved; Brief alternative gestures kept experimental (`src/hand/reach_vocabulary.py`, `src/eye/head_control_research.py`) |
| **5. Safety Rules** | Move only while held; no hand/unclear = STOP; ~0.5s hold + immediate STOP; 0.3s watchdog; slower reverse; urgent alert locks drive; physical E-STOP & obstacle/drop sensors | **Implemented (Software/Sim)** | `ARGUSMotionV4Hybrid` (`0.50s` hold, 0-delay STOP), `SafetyStateMachine` (`0.3s` watchdog), `SafetySupervisor` lock. Physical E-STOP & drop sensors documented as hardware-dependent; physical motor stays `STOP`. |
| **6. Safety Monitoring & Seizure** | Fall, possible seizure (timer + 4 first-aid steps + clinician disclaimer), no response, camera blocked/offline, Help/Pain lock, 30s escalation | **Implemented (SIMULATED/RECORDED)** | `src/reach/watch.py`, `src/reach/supervisor.py`, `src/iot/web/care.js` |
| **7. Pet Robot (Companion)** | Animated eyes, repeats requests/replies, medicine/water reminders, multi-camera fusion (single-camera alarm never suppressed) | **Implemented (Virtual)** | `src/reach/companion.py`, `MultiCameraWatchFusion`, `scripts/run_companion.py` |
| **8. IoT Messages (MQTT)** | `argus/p1/{request,safety,drive,chair,reply}`, timestamps, auth, ACLs, expiry, duplicate rejection, TLS where configured | **Implemented** | `src/reach/mqtt_transport.py`, `tests/test_p19_link_and_edge.py` |
| **9. Privacy** | Camera consent before capture, local processing, no recording by default, camera-active indicator | **Implemented & Enforced** | `--camera-consent` gate in `run_argus.py` & `launch_argus.sh`, `CAMERA ACTIVE` HUD |
| **10. Build Plan** | Stages 1–3 software/simulation complete; Stages 4–7 require physical hardware & clinical trials | **Honest Scope Preserved** | Physical motor output strictly `STOP`; no clinical claims |
