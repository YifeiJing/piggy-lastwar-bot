# -*- coding: utf-8 -*-
import argparse
import os
import subprocess
import sys
import time
import traceback

from config import LOG_DIR, TELEGRAM_BOT_TOKEN
from core.adb_driver import AdbDriver
from core.engine import BotEngine
from core.logger import cleanup_old_files, prune_activity_db, setup_file_logging
from telegram_controller import EXIT_REBOOT, EXIT_REBOOT_START, TelegramController

try:
    from config import ACCOUNTS
except ImportError:
    # Backward compat: config.py predates ACCOUNTS, has a bare DEVICE_ID.
    from config import DEVICE_ID
    ACCOUNTS = [{'user_id': 'default', 'device_id': DEVICE_ID}]


def build_driver(acc):
    """Instantiate the driver named by the account's 'driver' key (default 'adb').

    'adb'    — AdbDriver over a device_id (e.g. 172.29.160.1:5555)
    'mumu'   — MuMu12IPC over the emulator's simulator_index, no adb needed
    'scrcpy' — ScrcpyDriver over ADB/TCP + scrcpy-server (e.g. remote Redroid VMs)
    """
    kind = acc.get('driver', 'adb').lower()
    if kind == 'mumu':
        from core.mumu_driver import MuMu12IPC  # imported lazily: loads the renderer DLL
        return MuMu12IPC(simulator_index=acc.get('simulator_index', 0))
    if kind == 'adb':
        return AdbDriver(device_id=acc['device_id'])
    if kind == 'scrcpy':
        from core.scrcpy_driver import ScrcpyDriver
        device_id = acc.get('device_id', '')
        if not device_id:
            raise ValueError(
                f"Account {acc.get('user_id')!r} requires 'device_id' when driver == 'scrcpy'."
            )
        scrcpy_opts = {}
        for opt_key in (
            'server_jar',
            'server_version',
            'max_size',
            'max_fps',
            'bit_rate',
            'video_codec',
            'video_encoder',
            'adb_path',
        ):
            if opt_key in acc and acc[opt_key] is not None:
                scrcpy_opts[opt_key] = acc[opt_key]
        return ScrcpyDriver(device_id=device_id, **scrcpy_opts)
    raise ValueError(
        f"Unknown driver {kind!r} for account {acc.get('user_id')!r} — expected 'adb', 'mumu', or 'scrcpy'."
    )


def settings_path_for(uid: str) -> str:
    """Per-account JSON file holding settings changed at runtime via Telegram."""
    slug = str(uid or 'default').replace('/', '_').replace('\\', '_')
    return os.path.join(LOG_DIR, f'settings_{slug}.json')


def _shutdown(engines, drivers):
    """Cleanly stop engine threads, close SQLite loggers, and release drivers."""
    for eng in engines.values():
        eng.exit_event.set()
        eng.kill_event.set()
    alive_uids = set()
    for uid, eng in engines.items():
        if eng._thread and eng._thread.is_alive():
            eng._thread.join(timeout=5)
            if eng._thread.is_alive():
                alive_uids.add(uid)
                print(
                    f"[-] {uid}: engine thread still alive after 5s shutdown join "
                    "— skipping driver close."
                )
        try:
            eng.logger.close()
        except Exception as e:
            print(f"[-] {uid}: logger close error: {e}")
    for uid, drv in drivers.items():
        if uid in alive_uids:
            continue
        if hasattr(drv, 'close'):
            try:
                drv.close()
            except Exception as e:
                print(f"[-] {uid}: driver close error: {e}")


def _spawn_self_reboot(auto_start: bool):
    """Fallback self-respawn when main.py is launched directly (without supervisor.py)."""
    script_path = os.path.abspath(__file__)
    cmd = [sys.executable, script_path]
    if auto_start:
        cmd.append('-s')
    cwd = os.path.dirname(script_path)
    kwargs = {'cwd': cwd}
    if os.name == 'nt':
        kwargs['creationflags'] = getattr(subprocess, 'CREATE_NEW_CONSOLE', 0)
    else:
        kwargs['start_new_session'] = True
    print(f"[*] Spawning rebooted process: {' '.join(cmd)}")
    return subprocess.Popen(cmd, **kwargs)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Last War: Survival Bot Engine')
    parser.add_argument(
        '-s', '--start',
        action='store_true',
        help='Automatically start the auto-loop on launch once Telegram is ready.',
    )
    return parser.parse_args(argv)


def filter_main_accounts(accounts) -> list:
    """Return only accounts handled by main.py (omitting entries with mode == 'alt')."""
    return [
        acc for acc in (accounts or ())
        if isinstance(acc, dict) and str(acc.get('mode', 'main')).strip().lower() != 'alt'
    ]


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_file_logging()
    try:
        cleanup_old_files()
    except Exception as e:
        print(f"[-] Capture/dump cleanup error: {e}")
    try:
        prune_activity_db()
    except Exception as e:
        print(f"[-] Activity DB cleanup error: {e}")
    print("==========================================")
    print("       Last War: Survival Bot Engine       ")
    print("==========================================")

    engines = {}
    drivers = {}
    ocr_warmed = False

    for acc in filter_main_accounts(ACCOUNTS):
        uid = acc.get('user_id', '<unknown>')
        drv = None
        try:
            drv = build_driver(acc)
            print(f"[*] {uid}: using {type(drv).__name__} driver")
            eng = BotEngine(drv, cycle_interval=acc.get('cycle_interval', 3.0), user_id=uid,
                            enabled_tasks=acc.get('enabled_tasks'),
                            settings_path=settings_path_for(uid))
            if not ocr_warmed:
                eng.ocr_engine._engine()
                ocr_warmed = True
            engines[uid] = eng
            drivers[uid] = drv
        except Exception as e:
            print(f"[-] Failed to initialize account {uid!r}: {e}")
            print(traceback.format_exc())
            if drv is not None and hasattr(drv, 'close'):
                try:
                    drv.close()
                except Exception:
                    pass

    if not engines:
        print("[-] No accounts initialized successfully — exiting.")
        return 1

    exit_code = 0
    try:
        if TELEGRAM_BOT_TOKEN:
            controller = TelegramController(engines, drivers, auto_start=args.start)
            for uid, eng in engines.items():
                eng.set_notifier(lambda text, u=uid: controller.send_message(text, u))
                eng.set_photo_notifier(lambda name, capture, u=uid: controller.send_capture(u, capture, name))
                eng.set_image_notifier(lambda name, image, u=uid: controller.send_image(u, image, name))
                eng.start()
            exit_code = controller.run() or 0  # blocks (polling) until Ctrl+C or /reboot
        else:
            print("[!] TELEGRAM_BOT_TOKEN not set in config.py — running without remote control.")
            for eng in engines.values():
                eng.start()
                eng.start_loop()
            try:
                while any(eng._thread and eng._thread.is_alive() for eng in engines.values()):
                    time.sleep(1)
            except KeyboardInterrupt:
                print("\n[*] KeyboardInterrupt received — shutting down...")
    finally:
        _shutdown(engines, drivers)

    if exit_code in (EXIT_REBOOT, EXIT_REBOOT_START):
        if os.environ.get('BOT_SUPERVISED') == '1':
            return exit_code
        print("[*] BOT_SUPERVISED not set — self-respawning main.py directly...")
        _spawn_self_reboot(auto_start=(exit_code == EXIT_REBOOT_START))
        return 0
    return exit_code


if __name__ == '__main__':
    sys.exit(main() or 0)
