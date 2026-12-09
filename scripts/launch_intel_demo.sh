#!/usr/bin/env bash
set -u

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P) || exit 1
cd -- "$project_dir" || exit 1
python="$project_dir/.venv/bin/python"
gaze_model=models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx
hand_model=models/hand_v2/hand_mlp_v2_selected.pt
face_task=models/eye/face_landmarker.task
hand_task=models/hand/hand_landmarker.task
gaze_args=(--gaze-backend gazenet_ds_cnn_onnx --threads 2 --calib-points 16)
camera_args=()
if [[ -n "${ARGUS_CAMERA_DEVICE:-}" ]]; then
    camera_args=(--camera-device "$ARGUS_CAMERA_DEVICE")
fi

if [[ ! -x "$python" ]] || ! command -v flock >/dev/null; then
    printf '%s\n' 'The project .venv and Linux flock are required.' >&2
    exit 1
fi
exec 9<"$project_dir"
if ! flock -n 9; then
    printf '%s\n' 'Another Intel demo launcher is active. Close it before starting another session.' >&2
    exit 1
fi
umask 077
demo_dir=$(mktemp -d "${TMPDIR:-/tmp}/argus-intel.XXXXXXXX") || exit 1
child=
cleanup() {
    if [[ -n "$child" ]]; then
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    rm -rf -- "$demo_dir"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export QT_QPA_PLATFORM=${QT_QPA_PLATFORM:-xcb}

require_files() {
    local path
    for path in "$@"; do
        if [[ ! -s "$path" || ! -r "$path" ]]; then
            printf 'Missing or unreadable model: %s\n' "$path" >&2
            return 1
        fi
    done
}

require_display() {
    if [[ -z "${DISPLAY:-}" ]]; then
        printf '%s\n' 'Open the launcher from a KDE desktop terminal with XWayland DISPLAY.' >&2
        return 1
    fi
}

run_demo() {
    local status=0
    "$python" -u -c '
import runpy
import signal
import sys

signal.signal(signal.SIGTERM, signal.default_int_handler)
signal.signal(signal.SIGINT, signal.default_int_handler)
sys.argv.pop(0)
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except KeyboardInterrupt:
    raise SystemExit(130)
' "$@" <&0 &
    child=$!
    wait "$child" || status=$?
    child=
    if (( status != 0 )); then
        printf 'Demo component exited with status %d. See the message above or use option 6.\n' "$status" >&2
    fi
    return "$status"
}

while true; do
    cat <<'MENU'

NRL_ARGUS | Intel Live Demo
1) ARGUS Assist + Caregiver Dashboard
2) Hand Gesture Wheelchair Simulator
3) Advanced Eye Tracking Lab
4) AI Model and System Diagnostics
5) Validated ARGUS Reach Features (synthetic safety walkthrough)
6) Offline Fallback Demo (manual mouse, no webcam or LAN)
7) Exit
MENU
    read -r -p 'Select 1–7: ' choice || exit 0
    case "$choice" in
        1)
            require_display && require_files "$gaze_model" "$face_task" || continue
            tls_args=()
            if [[ -n "${ARGUS_DEMO_TLS_CERT:-}${ARGUS_DEMO_TLS_KEY:-}" ]]; then
                if [[ ! -r "${ARGUS_DEMO_TLS_CERT:-}" || ! -r "${ARGUS_DEMO_TLS_KEY:-}" ]]; then
                    printf '%s\n' 'Provide both readable ARGUS_DEMO_TLS_CERT and ARGUS_DEMO_TLS_KEY paths.' >&2
                    continue
                fi
                tls_args=(--tls-cert "$ARGUS_DEMO_TLS_CERT" --tls-key "$ARGUS_DEMO_TLS_KEY")
            fi
            run_demo scripts/run_argus.py "${gaze_args[@]}" "${camera_args[@]}" --intel-demo --communication-only \
                --layout focus4 --fullscreen --lan --prompt-auth-token \
                --db-path "$demo_dir/requests.db" "${tls_args[@]}"
            ;;
        2)
            require_display && require_files "$hand_model" "$hand_task" || continue
            run_demo scripts/run_hand_simulator_live.py "${camera_args[@]}" --mode ai --checkpoint "$hand_model"
            ;;
        3)
            require_display && require_files "$gaze_model" "$face_task" || continue
            run_demo scripts/run_eye_diagnostic.py "${gaze_args[@]}" "${camera_args[@]}" --require-camera --layout diagnostic --fullscreen
            ;;
        4)
            require_files "$gaze_model" "$hand_model" "$face_task" "$hand_task" || continue
            run_demo scripts/intel_demo_checks.py models
            ;;
        5)
            run_demo scripts/intel_demo_checks.py reach
            ;;
        6)
            require_display || continue
            printf '%s\n' 'OFFLINE FALLBACK: manual mouse and local requests. No camera or network.'
            run_demo scripts/run_argus.py --intel-demo --communication-only --fullscreen \
                --layout focus4 --no-camera --no-dashboard --threads 2
            ;;
        7) exit 0 ;;
        *) printf '%s\n' 'Choose a number from 1 to 7.' >&2 ;;
    esac
done
