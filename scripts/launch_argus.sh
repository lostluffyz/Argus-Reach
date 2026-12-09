#!/usr/bin/env bash
# Portable NRL_ARGUS launcher for Linux, Raspberry Pi 4B, and Windows Git Bash.
set -u

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P) || exit 1
cd -- "$project_dir" || exit 1

arch="$(uname -m)"
os_name="$(uname -s)"

# Select appropriate virtualenv automatically (respect explicit ARGUS_PYTHON override)
python_exe="${ARGUS_PYTHON:-}"
if [[ -z "$python_exe" ]]; then
    if [[ "$os_name" == MINGW* || "$os_name" == MSYS* || "$os_name" == CYGWIN* ]] && [[ -x "$project_dir/.venv-win/Scripts/python.exe" ]]; then
        python_exe="$project_dir/.venv-win/Scripts/python.exe"
    elif [[ "$arch" == "aarch64" || "$arch" == "arm64" ]] && [[ -x "$project_dir/.venv_pi/bin/python" ]]; then
        python_exe="$project_dir/.venv_pi/bin/python"
    elif [[ -x "$project_dir/.venv/bin/python" ]]; then
        python_exe="$project_dir/.venv/bin/python"
    elif [[ -x "$project_dir/.venv_pi/bin/python" ]]; then
        python_exe="$project_dir/.venv_pi/bin/python"
    fi
fi

if [[ -z "$python_exe" || ! -x "$python_exe" ]]; then
    printf '[ERROR] No NRL_ARGUS virtual environment found (.venv or .venv_pi).\n' >&2
    if [[ "$arch" == "aarch64" || "$arch" == "arm64" ]]; then
        printf '        Run: bash scripts/install_raspberry_pi.sh\n' >&2
    else
        printf '        Create .venv and install dependencies before launching.\n' >&2
    fi
    exit 1
fi

# Display / Qt backend detection (preserve Arch KDE Plasma XCB workaround without hardcoding all OSes)
if [[ -n "${ARGUS_QT_QPA_PLATFORM:-}" ]]; then
    export QT_QPA_PLATFORM="$ARGUS_QT_QPA_PLATFORM"
elif [[ -z "${QT_QPA_PLATFORM:-}" ]]; then
    if [[ "$os_name" == "Linux" && -f /etc/arch-release ]]; then
        export QT_QPA_PLATFORM=xcb
    elif [[ -n "${DISPLAY:-}" ]]; then
        export QT_QPA_PLATFORM=xcb
    elif [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
        export QT_QPA_PLATFORM=wayland
    fi
fi

has_gui_display() {
    if [[ "$os_name" == MINGW* || "$os_name" == MSYS* || "$os_name" == CYGWIN* ]]; then
        return 0
    fi
    [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]]
}

check_gui_or_explain() {
    local subcmd="$1"
    shift || true
    for a in "$@"; do
        if [[ "$a" == "--headless" ]]; then
            return 0
        fi
    done
    if ! has_gui_display; then
        printf '[ERROR] GUI display not detected (DISPLAY and WAYLAND_DISPLAY are unset) for "%s".\n' "$subcmd" >&2
        printf '        If running over SSH on Raspberry Pi, pass DISPLAY=:0 on an attached monitor,\n' >&2
        printf '        run a headless command ("health", "demo", "care", "diagnose", "models"), or pass --headless.\n' >&2
        exit 1
    fi
}

check_models_warn() {
    if ! "$python_exe" scripts/setup_models.py --check --strict >/dev/null 2>&1; then
        printf '[WARN] Some required models are missing or unverified. Run: %s scripts/setup_models.py --check\n' "$python_exe" >&2
    fi
}

if [[ $# -ge 1 ]]; then
    subcmd="$1"
    shift
    case "$subcmd" in
        assist)
            check_gui_or_explain "$subcmd" "$@"
            check_models_warn
            if [[ "$arch" == "aarch64" || "$arch" == "arm64" ]]; then
                exec "$python_exe" scripts/run_argus.py --reach-profile pi4_single_device --gaze-backend gazenet_ds_cnn_onnx --threads 2 --calib-points 9 "$@"
            else
                consent_args=()
                has_consent=0
                for a in "$@"; do
                    if [[ "$a" == "--camera-consent" || "$a" == "--no-camera" ]]; then
                        has_consent=1
                        break
                    fi
                done
                if [[ "$has_consent" -eq 0 && -t 0 ]]; then
                    read -r -p "ARGUS Assist camera privacy: process video locally with no recording by default. Confirm patient/guardian consent? [y/N] " reply
                    if [[ "$reply" =~ ^[Yy]$ ]]; then
                        consent_args=(--camera-consent)
                    else
                        printf '[INFO] Launch cancelled without camera consent. Pass --no-camera for offline review.\n' >&2
                        exit 2
                    fi
                fi
                exec "$python_exe" scripts/run_argus.py --reach-profile desktop_external_webcam --gaze-backend gazenet_v4_onnx --threads 2 --calib-points 16 --dwell-seconds 1.5 --layout reach3 --lan --session-mode demo --communication-only "${consent_args[@]}" "$@"
            fi
            ;;
        drive)
            check_gui_or_explain "$subcmd" "$@"
            check_models_warn
            exec "$python_exe" scripts/run_hand_simulator_live.py --mode ai --motion-v4 --prefer-external-camera --checkpoint models/hand_v2/hand_mlp_v2_selected.pt "$@"
            ;;
        care)
            exec "$python_exe" scripts/run_dashboard.py "$@"
            ;;
        watch)
            exec "$python_exe" scripts/run_watch_replay.py "$@"
            ;;
        companion)
            check_gui_or_explain "$subcmd" "$@"
            exec "$python_exe" scripts/run_companion.py "$@"
            ;;
        eye-lab)
            check_gui_or_explain "$subcmd" "$@"
            check_models_warn
            exec "$python_exe" scripts/run_eye_diagnostic.py --gaze-backend gazenet_v4_onnx --threads 2 --calib-points 16 "$@"
            ;;
        health)
            exec "$python_exe" scripts/run_p20_platform.py health "$@"
            ;;
        cameras)
            exec "$python_exe" scripts/diagnose_cameras.py "$@"
            ;;
        diagnose)
            exec "$python_exe" scripts/diagnose_pi_runtime.py "$@"
            ;;
        models)
            exec "$python_exe" scripts/setup_models.py "$@"
            ;;
        demo)
            exec "$python_exe" scripts/run_p20_platform.py demo "$@"
            ;;
        tests)
            exec "$python_exe" -m unittest discover -s tests -v "$@"
            ;;
        gui)
            check_gui_or_explain "$subcmd" "$@"
            exec "$python_exe" scripts/run_argus_launcher.py "$@"
            ;;
        --help|-h)
            printf 'Usage: %s [assist|drive|care|watch|companion|eye-lab|health|cameras|diagnose|models|demo|tests|gui]\n' "$0"
            exit 0
            ;;
        *)
            printf 'Unknown subcommand: %s\n' "$subcmd" >&2
            printf 'Usage: %s [assist|drive|care|watch|companion|eye-lab|health|cameras|diagnose|models|demo|tests|gui]\n' "$0" >&2
            exit 2
            ;;
    esac
fi

while true; do
    cat <<'MENU'

ARGUS Reach — Master Application Launcher (Physical Motors: STOP)
1) ARGUS Assist (Patient Gaze/Mouse Communication + Care)
2) ARGUS Drive (Hand Gesture Wheelchair Simulator)
3) ARGUS Care (Caregiver Smartphone Dashboard)
4) ARGUS Watch (Experimental Safety Monitoring Replay - SIMULATED)
5) ARGUS Companion (Virtual Robot Interface)
6) ARGUS Link & System Health Diagnostics
7) Complete Demonstration (Guided 5-Scenario Walkthrough)
8) System Validation (Compile + Automated Test Suite)
9) Exit
MENU
    read -r -p 'Select 1-9: ' choice || exit 0
    case "$choice" in
        1) "$0" assist ;;
        2) "$0" drive ;;
        3) "$0" care ;;
        4) "$0" watch ;;
        5) "$0" companion --dashboard-url http://127.0.0.1:8765 ;;
        6) "$0" health ;;
        7) "$0" demo ;;
        8) "$python_exe" -m compileall -q src scripts tests main.py && "$python_exe" -m unittest discover -s tests -v ;;
        9) exit 0 ;;
        *) printf '%s\n' 'Choose a number from 1 to 9.' >&2 ;;
    esac
done
