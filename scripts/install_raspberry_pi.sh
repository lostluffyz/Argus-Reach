#!/usr/bin/env bash
# NRL_ARGUS — Idempotent Raspberry Pi 4B (ARM64 / aarch64) Runtime Installer
# Supports: --dry-run (safe inspection even on non-ARM64), --check-only, --yes, --repair
# Never uses `sudo pip` or `--break-system-packages`. Never enables physical motors.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv_pi"
LOG_DIR="${REPO_ROOT}/logs"
LOG_FILE="${LOG_DIR}/pi_install.log"

DRY_RUN=0
CHECK_ONLY=0
AUTO_YES=0
REPAIR_VENV=0

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --check-only) CHECK_ONLY=1 ;;
    --yes|-y) AUTO_YES=1 ;;
    --repair) REPAIR_VENV=1 ;;
    --help|-h)
      cat <<'EOF'
Usage: bash scripts/install_raspberry_pi.sh [--dry-run] [--check-only] [--yes] [--repair]
  --dry-run     Inspect hardware/OS/disk/RAM/network without installing packages
  --check-only  Verify existing .venv_pi, imports, models, configs, and STOP safety check
  --yes         Skip interactive confirmation prompt for sudo apt-get system packages
  --repair      Recreate .venv_pi cleanly if damaged
EOF
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

ARCH="$(uname -m)"
OS_ID="$(awk -F= '/^PRETTY_NAME=/ {gsub(/"/, "", $2); print $2}' /etc/os-release 2>/dev/null || uname -s)"
PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")' 2>/dev/null || echo 'missing')"
RAM_MB="$(awk '/MemTotal:/ {printf "%d", $2/1024}' /proc/meminfo 2>/dev/null || echo 0)"
DISK_MB="$(df -Pm "${REPO_ROOT}" | awk 'NR==2 {print $4}' 2>/dev/null || echo 0)"

echo "=== NRL_ARGUS Raspberry Pi 4B Installer ==="
echo "Repo root  : ${REPO_ROOT}"
echo "OS         : ${OS_ID}"
echo "Arch       : ${ARCH}"
echo "Python3    : ${PY_VER}"
echo "RAM (MB)   : ${RAM_MB}"
echo "Disk free  : ${DISK_MB} MB"

if [[ "${DRY_RUN}" -eq 0 && "${CHECK_ONLY}" -eq 0 ]]; then
  if [[ "${ARCH}" != "aarch64" ]]; then
    echo "[ERROR] Expected ARM64 (aarch64) Raspberry Pi OS, detected '${ARCH}'." >&2
    echo "        Refusing to modify system or install ARM64 wheels on ${ARCH}." >&2
    echo "        Run with --dry-run to preview checks safely." >&2
    exit 1
  fi
fi

if [[ "${RAM_MB}" -gt 0 && "${RAM_MB}" -lt 3200 ]]; then
  echo "[WARN] Low RAM detected (${RAM_MB} MB). Raspberry Pi 4B 4 GB is recommended; consider swap >= 1 GB during pip wheel unpacking."
fi
if [[ "${DISK_MB}" -gt 0 && "${DISK_MB}" -lt 2048 ]]; then
  echo "[ERROR] Less than 2048 MB free disk space (${DISK_MB} MB available)." >&2
  exit 1
fi

if ! python3 -c 'import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 13), f"Python {sys.version}"' 2>/dev/null; then
  echo "[WARN] Recommended Pi OS Python is 3.11-3.13 (detected ${PY_VER})."
  if [[ "${ARCH}" == "aarch64" && "${DRY_RUN}" -eq 0 && "${CHECK_ONLY}" -eq 0 ]]; then
    echo "[ERROR] Unsupported Python version on aarch64 for prebuilt MediaPipe/PyTorch wheels." >&2
    exit 1
  fi
fi

APT_PACKAGES=(
  python3-venv python3-pip
  v4l-utils libgl1 libglib2.0-0
  libxcb-xinerama0 libxkbcommon-x11-0
  libxcb-cursor0 espeak-ng
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[DRY-RUN] Would verify internet reachability only if packages or MediaPipe tasks are missing."
  echo "[DRY-RUN] Required apt packages: ${APT_PACKAGES[*]}"
  echo "[DRY-RUN] Target virtualenv: ${VENV_DIR}"
  echo "[DRY-RUN] Target requirements: ${REPO_ROOT}/requirements_pi.txt"
  if [[ -x "${VENV_DIR}/bin/python" ]]; then
    echo "[DRY-RUN] .venv_pi already exists (would reuse idempotently)."
  elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    echo "[DRY-RUN] Host dev .venv present; checking models via dev interpreter:"
    "${REPO_ROOT}/.venv/bin/python" "${REPO_ROOT}/scripts/setup_models.py" --check || true
  fi
  echo "[DRY-RUN] Complete (no system changes made; physical motor output invariant: STOP)."
  exit 0
fi

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

if [[ "${CHECK_ONLY}" -eq 0 ]]; then
  MISSING_APT=()
  for pkg in "${APT_PACKAGES[@]}"; do
    if command -v dpkg >/dev/null 2>&1; then
      if [[ "${pkg}" == "libglib2.0-0" ]]; then
        if dpkg -s libglib2.0-0 >/dev/null 2>&1 || dpkg -s libglib2.0-0t64 >/dev/null 2>&1; then
          continue
        elif apt-cache show libglib2.0-0t64 >/dev/null 2>&1; then
          MISSING_APT+=("libglib2.0-0t64")
          continue
        fi
      fi
      if ! dpkg -s "${pkg}" >/dev/null 2>&1; then
        MISSING_APT+=("${pkg}")
      fi
    fi
  done

  if [[ ${#MISSING_APT[@]} -gt 0 ]]; then
    echo "[1/5] Missing OS packages: ${MISSING_APT[*]}"
    if [[ "${AUTO_YES}" -eq 0 ]]; then
      read -r -p "Install missing system packages using 'sudo apt-get install'? [y/N]: " ans
      if [[ ! "${ans}" =~ ^[Yy]$ ]]; then
        echo "[ABORTED] Install system dependencies manually: sudo apt-get install -y ${MISSING_APT[*]}"
        exit 1
      fi
    fi
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends "${MISSING_APT[@]}"
  else
    echo "[1/5] All required Raspberry Pi OS packages are already installed."
  fi

  if [[ "${REPAIR_VENV}" -eq 1 && -d "${VENV_DIR}" ]]; then
    echo "[2/5] --repair specified: removing existing ${VENV_DIR}..."
    rm -rf "${VENV_DIR}"
  fi

  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "[2/5] Creating dedicated virtualenv at ${VENV_DIR}..."
    python3 -m venv "${VENV_DIR}"
  else
    echo "[2/5] Reusing existing ${VENV_DIR} (idempotent)."
  fi

  # Check if runtime imports already succeed before demanding network
  if ! "${VENV_DIR}/bin/python" -c "import numpy, cv2, mediapipe, onnxruntime, torch, PIL" 2>/dev/null; then
    echo "[3/5] Installing ARM64 dependencies from requirements_pi.txt..."
    if ! "${VENV_DIR}/bin/python" -c "import urllib.request; urllib.request.urlopen('https://pypi.org', timeout=4)" >/dev/null 2>&1; then
      echo "[WARN] Network reachability check to pypi.org failed; attempting pip install anyway (may succeed if cached)."
    fi
    "${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
    "${VENV_DIR}/bin/python" -m pip install -r "${REPO_ROOT}/requirements_pi.txt"
  else
    echo "[3/5] Core ARM64 Python packages already installed in ${VENV_DIR}; skipping redundant pip downloads."
  fi
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "[ERROR] Virtual environment missing at ${VENV_DIR}. Run without --check-only first." >&2
  exit 1
fi

echo "[4/5] Verifying imports, models, configs, and headless STOP safety..."
"${VENV_DIR}/bin/python" -c "import numpy, cv2, mediapipe, onnxruntime, torch; print('Imports OK:', numpy.__version__, cv2.__version__, onnxruntime.__version__, torch.__version__)"
"${VENV_DIR}/bin/python" "${REPO_ROOT}/scripts/setup_models.py" --check || true
"${VENV_DIR}/bin/python" "${REPO_ROOT}/main.py"

echo "[5/5] Running Raspberry Pi runtime diagnostics..."
"${VENV_DIR}/bin/python" "${REPO_ROOT}/scripts/diagnose_pi_runtime.py" --config "${REPO_ROOT}/configs/pi4_deployment.json" --output "${REPO_ROOT}/logs/pi_install_diagnostic.json"

echo ""
echo "=== Installation & Verification Complete ==="
echo "Virtualenv : ${VENV_DIR}"
echo "Log file   : ${LOG_FILE}"
echo "Models     : Run 'python scripts/setup_models.py --download' for MediaPipe .task models"
echo "             and '--from-archive <bundle>' for argus_gazenet_best.onnx + hand_mlp_v2_selected.pt."
echo "Launch GUI : bash scripts/launch_argus.sh assist"
echo "Safety     : Physical wheelchair motors remain DISABLED (STOP)."
