# Redroid Cloud Deployment Guide for `piggy-lastwar-bot`

This directory contains Docker Compose files and a Linux host setup script to host Android (`900×1600` portrait) in Redroid containers and drive them remotely via `ScrcpyDriver`.

---

## 1. Host Prerequisites

- **OS**: Ubuntu / Debian Linux (kernel with `binder_linux` support).
- **GPU**:
  - **Recommended**: Intel iGPU (`i915`/`xe`) or AMD GPU (`amdgpu`) — supported natively by Redroid `gpu_mode=host` via Mesa DRM (`/dev/dri/renderD*`).
  - **Avoid**: NVIDIA proprietary GPUs (incompatible with direct Redroid `gpu_mode=host`).
  - **CPU-only**: Works with `REDROID_GPU_MODE=guest` (SwiftShader) for smoke tests, but 3D Unity games run slowly.

Run the setup script on each Redroid VM:

```bash
chmod +x deploy/redroid/setup.sh
# Single-VM (binds ADB to 127.0.0.1:5555):
sudo ./deploy/redroid/setup.sh

# Multi-VM (binds ADB to this VM's private VPC / Tailscale / WireGuard IP):
sudo ./deploy/redroid/setup.sh --bind-ip 10.0.0.11
```

> **Security:** Never bind ADB port `5555` to `0.0.0.0` on a public IP—Redroid ADB has no authentication by default. Always keep traffic on a private VPC subnet, Tailscale, WireGuard, or SSH tunnel.

---

## 2. ARM64 Translation & GApps (x86_64 Hosts)

*Last War: Survival* ships `arm64-v8a` native libraries:
- **ARM64 Linux hosts (`aarch64`)**: `redroid/redroid:13.0.0_64only-latest` runs `arm64-v8a` natively without translation.
- **x86_64 Linux hosts**: Build a custom image with `libndk_translation` and GApps (or MicroG) using [`redroid-script`](https://github.com/ayasa520/redroid-script):

```bash
git clone https://github.com/ayasa520/redroid-script.git
cd redroid-script
python3 redroid.py -a 13.0.0 -n -g   # Android 13 + libndk + GApps
```

Then set `REDROID_IMAGE=<your-built-image>` in `deploy/redroid/.env`.

---

## 3. Start Redroid

```bash
cd deploy/redroid

# With Intel/AMD GPU (/dev/dri):
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d

# Without GPU (CPU SwiftShader test):
docker compose up -d
```

Verify the container boots and reports `900x1600`:

```bash
adb connect 127.0.0.1:5555
adb -s 127.0.0.1:5555 shell wm size
# Expected: Physical size: 900x1600
```

To verify hardware GPU acceleration inside Redroid:

```bash
adb -s 127.0.0.1:5555 shell dumpsys SurfaceFlinger | grep -i GLES
```

---

## 4. Install *Last War: Survival*

Install from Google Play (interactive via `scrcpy -s <vm-ip>:5555`) or sideload split APKs:

```bash
adb -s 127.0.0.1:5555 install-multiple base.apk split_config.arm64_v8a.apk split_config.zh.apk
```

---

## 5. Connect `piggy-lastwar-bot` via `ScrcpyDriver`

On the **bot VM** (same host or another VM in the same VPC/Tailscale network):

1. Install `adb`, `scrcpy` (for `scrcpy-server`), and `av`:
   ```bash
   sudo apt-get install -y android-tools-adb scrcpy
   pip install av
   ```
2. Configure `config.py`:
   ```python
   ACCOUNTS = [
       {
           'user_id': 'player1',
           'driver': 'scrcpy',
           'device_id': '10.0.0.11:5555',  # Redroid VM private IP:5555
           'max_fps': 30,
           'bit_rate': 8_000_000,
           'game_package': 'com.fun.lastwar.gp',
           # ...
       },
   ]
   ```
3. Benchmark latency before starting the bot:
   ```bash
   python tools/perf_test.py --driver scrcpy --device 10.0.0.11:5555
   ```
