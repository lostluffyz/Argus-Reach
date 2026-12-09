# P23.1 Complete Testing Guide

## 1. Automated Verification

```bash
cd .

# 1. Bytecode & syntax checks
.venv/bin/python -m compileall -q src scripts tests main.py
bash -n scripts/launch_argus.sh scripts/launch_intel_demo.sh scripts/install_raspberry_pi.sh
node --check src/iot/web/care.js src/iot/web/login.js

# 2. Full unit & integration test suite
.venv/bin/python -m unittest discover -s tests -v

# 3. Model SHA-256 verification
.venv/bin/python scripts/setup_models.py --check

# 4. Browser E2E test (Care V3)
bash /tmp/argus-p23-browser/run.sh
```

## 2. Targeted Feature Checks

- **Three-Page Patient Dashboard (`reach3`) & Horizontal Fallback (`reach_horizontal`):**
  `.venv/bin/python -m unittest tests/test_p23_1_reach.py -v`
- **V4 Model & Stable Camera Selection:**
  `.venv/bin/python -m unittest tests/test_v4_model_and_camera.py -v`
- **P24 Optimizations (1-Euro Confidence Filter, UI Cache, Launcher):**
  `.venv/bin/python -m unittest tests/test_p24_optimizations.py -v`
- **Short Real-Time Endurance Test (60s):**
  `.venv/bin/python scripts/run_realtime_endurance_test.py --mode 60s`
- **30-Minute Endurance Test (Operator Run):**
  `.venv/bin/python scripts/run_realtime_endurance_test.py --mode 30m`
