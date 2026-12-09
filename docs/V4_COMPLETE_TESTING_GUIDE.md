# ARGUS V4 model and camera testing guide

Run commands from the project root in Konsole. Keep one camera application open at a time. On the validated Arch desktop, use `QT_QPA_PLATFORM=xcb` from the active graphical session. V4 is experimental, and both V4 backends need fresh independent screen calibration. Drive is simulation only and physical output is always STOP.

## 1. Verify models and discover cameras

```bash
.venv/bin/python scripts/setup_models.py --verify-v4-release imports/gazenet_v4
.venv/bin/python scripts/setup_models.py --check --strict --require-v4
bash scripts/launch_argus.sh cameras
.venv/bin/python scripts/diagnose_cameras.py --camera-index 0 --probe --frames 24

CAM=$(find /dev/v4l/by-id -maxdepth 1 -name '*C930e*-video-index0' -print -quit)
test -n "$CAM" && .venv/bin/python scripts/diagnose_cameras.py --camera-device "$CAM" --probe --frames 24
```

If V4 is not installed, run `.venv/bin/python scripts/setup_models.py --from-v4-release imports/gazenet_v4 --check --strict --require-v4`. Use the detected HP `video-index0` alias or `/dev/video0` as `CAM` when the Logitech is disconnected. Keep the selected directory entry quoted. Numeric selections can change when USB devices are removed. A metadata node must never be passed as a capture device. A permissions failure should be checked against device ACLs and the active user's camera access.

## 2–4. Standalone Eye Lab comparisons

```bash
QT_QPA_PLATFORM=xcb bash scripts/launch_argus.sh eye-lab --camera-device "$CAM" --require-camera --gaze-backend gazenet_v4_onnx --threads 2 --layout diagnostic
QT_QPA_PLATFORM=xcb bash scripts/launch_argus.sh eye-lab --camera-device "$CAM" --require-camera --gaze-backend gazenet_v4_pytorch --threads 2 --layout diagnostic
QT_QPA_PLATFORM=xcb bash scripts/launch_argus.sh eye-lab --camera-device "$CAM" --require-camera --gaze-backend gazenet_ds_cnn_onnx --threads 2 --layout diagnostic
```

Exit with Q between runs. B cycles backends inside Eye Lab, keeping the previous active backend if the next model fails to initialize. Compare use with the same camera position, framing, lighting, display geometry, calibration points, two CPU threads and dwell duration. Compare gaze predictions only during stable open-eye frames. Independent camera-to-screen measurements need a consenting operator and approved calibration for each model. For a repeatable software-only comparison, use the benchmark command in the [comparison report](../reports/V4_MODEL_COMPARISON_REPORT.md).

## 5–6. Integrated Assist

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py --camera-device "$CAM" --gaze-backend gazenet_v4_onnx --threads 2 --layout focus4 --calib-points 16 --fullscreen --no-dashboard
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py --camera-device "$CAM" --gaze-backend gazenet_ds_cnn_onnx --threads 2 --layout focus4 --calib-points 16 --fullscreen --no-dashboard
```

C starts full calibration. Keep the physical screen size, window size, camera and seating consistent through independent validation. Supported grids are 5, 9, 16 and 25. Use T for target regions in the integrated calibration review. Paginated9 may require distinct layout calibration even when a Focus4 session is usable. After blink or tracking loss, hold still and let the cursor stabilize. The mouse is a local fallback through M.

## 7. Horizontal-only calibration

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py --camera-device "$CAM" --gaze-backend gazenet_v4_onnx --threads 2 --layout horizontal2 --horizontal-calib --fullscreen --no-dashboard
```

Press H or C to start horizontal-only capture. Test left and right selection and the center rest gap. N advances a page and P controls automatic page scanning in Horizontal2.

## 8. Smartphone Care dashboard

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py --camera-device "$CAM" --gaze-backend gazenet_v4_onnx --threads 2 --layout focus4 --communication-only --lan --prompt-auth-token
```

Connect the phone and computer to the same trusted local Wi-Fi. Open the URL printed by Assist and sign in with the privately entered session token. Use synthetic requests for plain HTTP testing. Verify a request, acknowledgement, reply and reconnect. Use TLS for sensitive traffic. The dashboard displays the chosen backend and calibration/connection state through telemetry.

## 9. Hand V2 simulator

```bash
QT_QPA_PLATFORM=xcb bash scripts/launch_argus.sh drive --camera-device "$CAM"
.venv/bin/python scripts/run_hand_simulator_live.py --mode keyboard --no-camera --headless --max-frames 5
```

Keep motor hardware disconnected. K is explicit local simulation arming. E latches E-STOP, and R clears it to DISARMED when the reset conditions are met. Gaze has no mobility authority.

## 10. Optional V4 Raspberry Pi deployment

On the authorized model owner’s workstation, package the installed models into a private transfer archive.

```bash
umask 077
ARGUS_PRIVATE_DIR=$(mktemp -d)
.venv/bin/python scripts/setup_models.py --export-bundle "$ARGUS_PRIVATE_DIR/argus-private-v4.tar.gz" --include-v4 --strict --require-v4
(
  cd "$ARGUS_PRIVATE_DIR" &&
  sha256sum argus-private-v4.tar.gz > argus-private-v4.tar.gz.sha256
)
read -r -p 'Authorized Pi destination (user@host): ' ARGUS_PI
ssh "$ARGUS_PI" 'umask 077; mkdir -p "$HOME/.argus-provision"; chmod 700 "$HOME/.argus-provision"'
scp -p "$ARGUS_PRIVATE_DIR/argus-private-v4.tar.gz" "$ARGUS_PRIVATE_DIR/argus-private-v4.tar.gz.sha256" "$ARGUS_PI:.argus-provision/"
```

The current changes are local. Use an authorized copy of this source tree on the Pi so the two new backend IDs and manifest exist. The public `main` branch does not yet contain them. On the Pi, enter that project directory.

```bash
uname -m
python3 --version
bash scripts/install_raspberry_pi.sh --dry-run
bash scripts/install_raspberry_pi.sh
(cd "$HOME/.argus-provision" && sha256sum -c argus-private-v4.tar.gz.sha256)
.venv_pi/bin/python scripts/setup_models.py --from-archive "$HOME/.argus-provision/argus-private-v4.tar.gz" --strict --require-v4
.venv_pi/bin/python scripts/diagnose_cameras.py
.venv_pi/bin/python scripts/diagnose_pi_runtime.py --probe-camera --output logs/pi-v4-diagnostics.json

# Software-only smoke before opening a live camera.
.venv_pi/bin/python scripts/run_pi_deployment.py --mode communication_only --gaze-backend gazenet_v4_onnx --headless --no-camera --max-frames 30

# Full Pi Assist with calibration wizard. Set CAM to the capture node you verified above.
CAM=$(find /dev/v4l/by-id -maxdepth 1 -name '*C930e*-video-index0' -print -quit 2>/dev/null)
# If no Logitech alias was listed, assign the verified HP or Pi capture path, for example CAM=/dev/video0.
test -n "$CAM"
.venv_pi/bin/python scripts/run_argus.py --reach-profile pi4_communication_only --gaze-backend gazenet_v4_onnx --camera-device "$CAM" --threads 2 --layout focus4 --fullscreen

# Lightweight Pi runner. V4 dwell requires a matching continuous Focus4 profile from Assist.
.venv_pi/bin/python scripts/run_pi_deployment.py --mode communication_only --gaze-backend gazenet_v4_onnx --camera-device "$CAM" --fullscreen
```

After the live bench, record the Pi OS, CPU, peak RAM, temperature, camera mode, input versus render FPS and physical STOP. The optional private lightweight bundle contains both V4 ONNX files. Use the model archive if PyTorch is also required.

```bash
ARGUS_PI_STAGING=$(mktemp -d)
.venv/bin/python scripts/package_pi_deployment.py --include-v4 --out-dir "$ARGUS_PI_STAGING/runtime"
```
