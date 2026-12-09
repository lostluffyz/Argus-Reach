# P21.1 ARGUS Companion Integration & Readiness Report

**Modules Verified:** `src/reach/companion.py`, `scripts/run_companion.py`, `scripts/run_argus_launcher.py`, `scripts/run_argus.py`  
**Regression Suites Passing:** `tests/test_p18_companion.py` (`4/4`) and `tests/test_p21_1_live_integration.py` (`5/5`) within `211/211` total tests.

---

## 1. Fixes Applied for Live Companion Operation

1. **Empty-Dashboard First-Request Bug (`src/reach/companion.py`):** Previously, when Companion connected to a freshly started Care Hub with zero prior requests (`latest_request=None`), `_last_synced_req_id` remained `None`, causing the first real patient request to be baselined silently as "old history". Fixed by initializing `_last_synced_req_id = "__NONE__"` and `_last_synced_reply_id = "__NONE__"` on the first empty snapshot so every new request immediately triggers `REQUEST_RECEIVED` + spoken announcement.
2. **All 11 States + Animated Eyes + Interactive Demo Controls (`src/reach/companion.py`, `scripts/run_companion.py`):**
   - Added `CompanionExpression.CONNECTING` alongside `IDLE`, `LISTENING`, `REQUEST_RECEIVED`, `SPEAKING`, `CAREGIVER_REPLY_RECEIVED`, `REMINDER`, `ALERT`, `OFFLINE`, `PRIVACY_MODE`, and `RESTING`.
   - Added periodic blinking, smooth eye saccades, Care link & heartbeat age display (`HB Xs`), TTS status indicator (`TTS:<backend>` / `MUTED` / `FALLBACK_TEXT`), and HTTP `401 Auth Required` guidance (`--prompt-auth-token` / `ARGUS_CARE_TOKEN`).
   - Added 10 clickable buttons and keyboard hotkeys `[1..9, 0]` (`COMPANION_DEMO_CONTROLS`) explicitly badged **`SIMULATED DEMO`** (`demo_mode=True`) so operators can preview every state cleanly without mistaking simulated cues for live caregiver traffic.
   - Removed the misleading unconditional startup reminder message unless `--demo` or Care triggers a reminder.
3. **Zero Webcam Contention (`scripts/run_argus_launcher.py` & CLI):**
   - `ARGUS Companion` strictly keeps `uses_webcam=False`, `can_control_mobility=False`, and `ESP32CompanionContract(physical_hardware_enabled=False)`.
   - Default `assist` card in [scripts/run_argus_launcher.py](https://github.com/lostluffyz/Argus-Reach/blob/main/scripts/run_argus_launcher.py) starts Care on localhost loopback (`http://127.0.0.1:8765`) so Companion connects out of the box alongside Assist; `--lan --prompt-auth-token` remains documented for smartphone Wi-Fi pairing.
