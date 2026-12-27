#!/usr/bin/env bash
# Prepare a Debian/Ubuntu Linux host for running Redroid with piggy-lastwar-bot.
#
# What this script does:
#   1. Installs and loads required kernel modules (binder_linux, optional ashmem_linux)
#      and persists them across reboots.
#   2. Installs Docker Engine + Docker Compose plugin and adb if missing.
#   3. Probes /dev/dri/renderD* and host GPU driver (Intel/AMD vs NVIDIA vs CPU-only).
#   4. Generates deploy/redroid/.env from .env.example (if not already present).
#
# Usage:
#   chmod +x deploy/redroid/setup.sh
#   sudo ./deploy/redroid/setup.sh [--start] [--bind-ip <private-ip>]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
START_AFTER=0
BIND_IP=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --start)
            START_AFTER=1
            shift
            ;;
        --bind-ip)
            BIND_IP="${2:-}"
            if [[ -z "$BIND_IP" ]]; then
                echo "[-] --bind-ip requires an IP address argument." >&2
                exit 1
            fi
            shift 2
            ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *)
            echo "[-] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "[-] This setup script must be run on a Linux host." >&2
    exit 1
fi

if [[ $EUID -ne 0 ]]; then
    echo "[-] Please run with sudo: sudo $0 $*" >&2
    exit 1
fi

ARCH="$(uname -m)"
KVER="$(uname -r)"
echo "[*] Host: $(hostname) | Kernel: ${KVER} | Arch: ${ARCH}"

# ---------------------------------------------------------------------------
# 1. Kernel modules (binder_linux + optional ashmem_linux)
# ---------------------------------------------------------------------------
echo "[*] Checking Android binder kernel module..."
if ! modinfo binder_linux >/dev/null 2>&1; then
    if command -v apt-get >/dev/null 2>&1; then
        echo "[*] Installing linux-modules-extra-${KVER}..."
        apt-get update -y
        apt-get install -y "linux-modules-extra-${KVER}" || \
            echo "[!] linux-modules-extra-${KVER} not found; verify binder_linux is built into your kernel."
    else
        echo "[!] Non-Debian distro detected — ensure binder_linux is available in your kernel."
    fi
fi

modprobe binder_linux devices="binder,hwbinder,vndbinder" || {
    echo "[-] Failed to load binder_linux. Redroid requires Android binder support in the host kernel." >&2
    exit 1
}

# ashmem_linux was removed in newer kernels (5.18+); Redroid 12+ uses memfd automatically.
if modinfo ashmem_linux >/dev/null 2>&1; then
    modprobe ashmem_linux || true
fi

cat >/etc/modules-load.d/redroid.conf <<'EOF'
binder_linux
EOF
cat >/etc/modprobe.d/redroid.conf <<'EOF'
options binder_linux devices="binder,hwbinder,vndbinder"
EOF

if [[ ! -e /dev/binder ]]; then
    echo "[-] /dev/binder was not created after modprobe binder_linux." >&2
    exit 1
fi
echo "[+] Binder devices ready: $(ls /dev/*binder 2>/dev/null | tr '\n' ' ')"

# ---------------------------------------------------------------------------
# 2. Docker Engine + Compose plugin + ADB
# ---------------------------------------------------------------------------
if ! command -v docker >/dev/null 2>&1; then
    echo "[*] Installing Docker Engine..."
    if command -v apt-get >/dev/null 2>&1; then
        apt-get update -y
        apt-get install -y ca-certificates curl gnupg
        curl -fsSL https://get.docker.com | sh
        systemctl enable --now docker
    else
        echo "[-] Docker is not installed. Please install Docker Engine and re-run." >&2
        exit 1
    fi
fi

if ! docker compose version >/dev/null 2>&1; then
    if command -v apt-get >/dev/null 2>&1; then
        apt-get update -y
        apt-get install -y docker-compose-plugin
    else
        echo "[-] docker compose plugin is missing. Please install it and re-run." >&2
        exit 1
    fi
fi

if ! command -v adb >/dev/null 2>&1; then
    if command -v apt-get >/dev/null 2>&1; then
        echo "[*] Installing android-tools-adb..."
        apt-get update -y
        apt-get install -y android-tools-adb
    fi
fi

# ---------------------------------------------------------------------------
# 3. Detect GPU render node (Mesa DRM: Intel i915/xe or AMD amdgpu)
# ---------------------------------------------------------------------------
DETECTED_GPU_MODE="guest"
DETECTED_GPU_NODE="/dev/dri/renderD128"

if ls /dev/dri/renderD* >/dev/null 2>&1; then
    for node in /dev/dri/renderD*; do
        base="$(basename "$node")"
        driver_link="/sys/class/drm/${base}/device/driver"
        drv_name="unknown"
        if [[ -L "$driver_link" ]]; then
            drv_name="$(basename "$(readlink -f "$driver_link")")"
        fi
        echo "[*] Found DRM render node: ${node} (driver=${drv_name})"
        case "$drv_name" in
            i915|xe|amdgpu|radeon|panfrost|lima|msm|vc4|v3d|virtio-pci)
                DETECTED_GPU_MODE="host"
                DETECTED_GPU_NODE="$node"
                break
                ;;
            nvidia)
                echo "[!] NVIDIA proprietary driver detected on ${node}."
                echo "    Redroid gpu_mode=host requires Mesa DRM (Intel/AMD) and does NOT support NVIDIA directly."
                echo "    Falling back to REDROID_GPU_MODE=guest (CPU SwiftShader)."
                ;;
        esac
    done
else
    echo "[!] No /dev/dri/renderD* found — falling back to REDROID_GPU_MODE=guest (CPU SwiftShader)."
fi

# ---------------------------------------------------------------------------
# 4. Generate .env and data directory
# ---------------------------------------------------------------------------
ENV_FILE="${SCRIPT_DIR}/.env"
if [[ ! -f "$ENV_FILE" ]]; then
    cp "${SCRIPT_DIR}/.env.example" "$ENV_FILE"
    sed -i "s|^REDROID_GPU_MODE=.*|REDROID_GPU_MODE=${DETECTED_GPU_MODE}|" "$ENV_FILE"
    sed -i "s|^REDROID_GPU_NODE=.*|REDROID_GPU_NODE=${DETECTED_GPU_NODE}|" "$ENV_FILE"
    if [[ -n "$BIND_IP" ]]; then
        sed -i "s|^REDROID_ADB_BIND=.*|REDROID_ADB_BIND=${BIND_IP}|" "$ENV_FILE"
    fi
    echo "[+] Created ${ENV_FILE} (GPU_MODE=${DETECTED_GPU_MODE}, GPU_NODE=${DETECTED_GPU_NODE})"
else
    echo "[*] Keeping existing ${ENV_FILE}"
fi

mkdir -p "${SCRIPT_DIR}/data/redroid-main"

if [[ "$ARCH" == "x86_64" ]]; then
    echo ""
    echo "[!] x86_64 host detected:"
    echo "    Last War: Survival ships ARM64 (arm64-v8a) libraries."
    echo "    Build/set a Redroid image with libndk_translation + GApps in ${ENV_FILE}"
    echo "    (see deploy/redroid/README.md) before installing the game."
fi

COMPOSE_CMD="docker compose -f ${SCRIPT_DIR}/docker-compose.yml"
if [[ "$DETECTED_GPU_MODE" == "host" ]]; then
    COMPOSE_CMD="${COMPOSE_CMD} -f ${SCRIPT_DIR}/docker-compose.gpu.yml"
fi

if [[ $START_AFTER -eq 1 ]]; then
    echo "[*] Starting Redroid container..."
    # shellcheck disable=SC2086
    ${COMPOSE_CMD} --env-file "${ENV_FILE}" up -d
    echo "[+] Container started. Check status with: docker ps"
else
    echo ""
    echo "[+] Setup complete! Next steps:"
    echo "    1. Review ${ENV_FILE} (especially REDROID_IMAGE and REDROID_ADB_BIND)."
    echo "    2. Start Redroid:"
    echo "       ${COMPOSE_CMD} up -d"
    echo "    3. Verify ADB from the bot host:"
    echo "       adb connect <vm-ip>:5555 && adb -s <vm-ip>:5555 shell wm size"
fi
