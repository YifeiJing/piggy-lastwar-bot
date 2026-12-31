# -*- coding: utf-8 -*-
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback

from config import LOG_DIR, TELEGRAM_BOT_TOKEN
from core.driver_factory import build_driver as _factory_build_driver
from core.atomic_io import (
    remove_file_retry,
    write_supervisor_busy,
)
from core.adb_driver import AdbDriver
from core.engine import BotEngine
from core.ipc import read_ipc_env
from core.logger import cleanup_old_files, prune_activity_db, setup_file_logging
from core.main_ipc import MainIPCBridge
from telegram_controller import (
    EXIT_REBOOT,
    EXIT_REBOOT_MAIN_ONLY,
    EXIT_REBOOT_MAIN_ONLY_START,
    EXIT_REBOOT_START,
    TelegramController,
)

try:
    from config import ACCOUNTS
except ImportError:
    # Backward compat: config.py predates ACCOUNTS, has a bare DEVICE_ID.
    from config import DEVICE_ID
    ACCOUNTS = [{'user_id': 'default', 'device_id': DEVICE_ID}]


def build_driver(acc):
    """Instantiate the driver named by the account's 'driver' key (default 'adb').

    'adb'  — AdbDriver over a device_id (e.g. 172.29.160.1:5555)
    'mumu' — MuMu12IPC over the emulator's simulator_index, no adb needed
    """
    return _factory_build_driver(
        acc,
        default_driver='adb',
        adb_cls=AdbDriver,
        missing_device_id_exc=KeyError,
        account_label='account',
    )


def settings_path_for(uid: str) -> str:
    """Per-account JSON file holding settings changed at runtime via Telegram."""
    slug = str(uid or 'default').replace('/', '_').replace('\\', '_')
    return os.path.join(LOG_DIR, f'settings_{slug}.json')


SUPERVISOR_PROTECTED_STOP_TIMEOUT = 480.0
_PROTECTED_SUPERVISOR_TASKS = frozenset({'dig', 'learn_squads', 'shield', 'dsb_records'})


def _supervisor_stop_flag_path() -> str:
    return os.path.join(LOG_DIR, '.supervisor_stop')


def _supervisor_busy_flag_path() -> str:
    return os.path.join(LOG_DIR, '.supervisor_busy')


def _is_engine_protected(eng) -> bool:
    fn = getattr(eng, 'is_in_protected_task', None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:
            pass
    return getattr(eng, 'current_task', None) in _PROTECTED_SUPERVISOR_TASKS


def _is_controller_capturing_screenshot(controller) -> bool:
    if controller is None:
        return False
    fn = getattr(controller, 'is_capturing_screenshot', None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _active_protected_phase(engines, controller=None):
    for eng in (engines or {}).values():
        if _is_engine_protected(eng):
            cur = getattr(eng, 'current_task', None)
            if cur == 'learn_squads':
                return 'screenshot'
            if cur == 'shield':
                return 'shield'
            if cur == 'dsb_records':
                return 'dsb_capture'
            return 'dig'
    if _is_controller_capturing_screenshot(controller):
        return 'screenshot'
    return None


def _write_supervisor_busy_flag(busy_path: str, phase: str) -> None:
    if not busy_path:
        return
    write_supervisor_busy(busy_path, phase)


def _clear_flag_file(path: str) -> None:
    remove_file_retry(path)


def _sync_supervisor_busy_flag(busy_path: str, engines, controller=None, state: dict = None) -> str:
    phase = _active_protected_phase(engines, controller)
    prev_phase = state.get('busy_phase') if isinstance(state, dict) else None
    if phase:
        if phase != prev_phase or not os.path.isfile(busy_path):
            try:
                _write_supervisor_busy_flag(busy_path, phase)
            except OSError:
                pass
    else:
        if prev_phase is not None or os.path.isfile(busy_path):
            _clear_flag_file(busy_path)
    if isinstance(state, dict):
        state['busy_phase'] = phase
    return phase


def _poll_supervisor_stop_and_busy(
    engines,
    controller=None,
    stop_path: str = None,
    busy_path: str = None,
    state: dict = None,
) -> bool:
    """Sync .supervisor_busy and handle .supervisor_stop without interrupting protected work.

    Returns True once a supervisor stop was requested AND all protected tasks/screenshots are idle.
    """
    eff_stop = stop_path if stop_path is not None else _supervisor_stop_flag_path()
    eff_busy = busy_path if busy_path is not None else _supervisor_busy_flag_path()
    if state is None:
        state = {}

    phase = _sync_supervisor_busy_flag(eff_busy, engines, controller=controller, state=state)
    stop_exists = bool(eff_stop) and os.path.isfile(eff_stop)
    if not stop_exists and not state.get('stop_seen'):
        return False

    if not state.get('stop_seen'):
        state['stop_seen'] = True
        print('[*] Supervisor stop requested — signaling engines to exit after active tasks finish.')
    for eng in (engines or {}).values():
        eng.exit_event.set()

    if phase is not None:
        return False

    if controller is not None and not state.get('controller_stopped'):
        req_stop = getattr(controller, 'request_stop', None)
        if callable(req_stop):
            try:
                req_stop()
            except Exception as exc:
                print(f'[-] Error requesting Telegram controller stop: {exc}')
        state['controller_stopped'] = True
    return True


def _shutdown(engines, drivers, graceful_supervisor_stop: bool = False, controller=None):
    """Cleanly stop engine threads, close SQLite loggers, and release drivers."""
    for eng in engines.values():
        eng.exit_event.set()
        if not graceful_supervisor_stop:
            eng.kill_event.set()

    if graceful_supervisor_stop:
        deadline = time.monotonic() + SUPERVISOR_PROTECTED_STOP_TIMEOUT
        while _is_controller_capturing_screenshot(controller) and time.monotonic() < deadline:
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
    else:
        deadline = time.monotonic() + 5.0

    alive_uids = set()
    for uid, eng in engines.items():
        if eng._thread and eng._thread.is_alive():
            remaining = max(0.0, deadline - time.monotonic())
            eng._thread.join(timeout=remaining)
            if eng._thread.is_alive():
                alive_uids.add(uid)
                timeout_label = (
                    f"{SUPERVISOR_PROTECTED_STOP_TIMEOUT:.0f}s"
                    if graceful_supervisor_stop
                    else "5s"
                )
                print(
                    f"[-] {uid}: engine thread still alive after {timeout_label} shutdown join "
                    "— skipping logger and driver close."
                )
        if uid in alive_uids:
            continue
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
    seen_uids = set()
    ocr_warmed = False

    for acc in filter_main_accounts(ACCOUNTS):
        uid = acc.get('user_id', '<unknown>')
        if uid in seen_uids:
            print(f"[!] Duplicate user_id {uid!r} in ACCOUNTS — skipping to avoid overwriting earlier engine/driver.")
            continue
        seen_uids.add(uid)
        drv = None
        try:
            drv = build_driver(acc)
            print(f"[*] {uid}: using {type(drv).__name__} driver")
            enabled_tasks_arg = None if isinstance(acc.get('tasks'), dict) else acc.get('enabled_tasks')
            eng = BotEngine(drv, cycle_interval=acc.get('cycle_interval', 3.0), user_id=uid,
                            enabled_tasks=enabled_tasks_arg,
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
    controller = None
    supervisor_state = {'stop_seen': False, 'controller_stopped': False, 'busy_phase': None}
    stop_flag_path = _supervisor_stop_flag_path()
    busy_flag_path = _supervisor_busy_flag_path()
    _clear_flag_file(busy_flag_path)
    watcher_stop = threading.Event()

    def _supervisor_watcher():
        while not watcher_stop.is_set():
            try:
                if _poll_supervisor_stop_and_busy(
                    engines,
                    controller=controller,
                    stop_path=stop_flag_path,
                    busy_path=busy_flag_path,
                    state=supervisor_state,
                ):
                    if controller is not None:
                        break
            except Exception as exc:
                print(f"[-] Supervisor watcher error: {exc}")
            watcher_stop.wait(0.25)

    watcher_thread = None
    ipc_cfg = read_ipc_env()
    use_ipc_gateway = bool(ipc_cfg['token'] and ipc_cfg['main_port'])
    try:
        if use_ipc_gateway:
            controller = MainIPCBridge(
                engines,
                drivers,
                ipc_token=ipc_cfg['token'],
                main_port=ipc_cfg['main_port'],
                tg_port=ipc_cfg['tg_port'],
                auto_start=args.start,
            )
            for uid, eng in engines.items():
                eng.set_notifier(lambda text, u=uid: controller.send_message(text, u))
                eng.set_photo_notifier(lambda name, capture, u=uid: controller.send_capture(u, capture, name))
                eng.set_image_notifier(lambda name, image, u=uid: controller.send_image(u, image, name))
                eng.start()
            watcher_thread = threading.Thread(
                target=_supervisor_watcher,
                name='supervisor-watcher',
                daemon=True,
            )
            watcher_thread.start()
            exit_code = controller.run() or 0
        elif TELEGRAM_BOT_TOKEN:
            controller = TelegramController(engines, drivers, auto_start=args.start)
            for uid, eng in engines.items():
                eng.set_notifier(lambda text, u=uid: controller.send_message(text, u))
                eng.set_photo_notifier(lambda name, capture, u=uid: controller.send_capture(u, capture, name))
                eng.set_image_notifier(lambda name, image, u=uid: controller.send_image(u, image, name))
                eng.start()
            watcher_thread = threading.Thread(
                target=_supervisor_watcher,
                name='supervisor-watcher',
                daemon=True,
            )
            watcher_thread.start()
            exit_code = controller.run() or 0  # blocks (polling) until Ctrl+C or /reboot
        else:
            print("[!] TELEGRAM_BOT_TOKEN not set in config.py — running without remote control.")
            for eng in engines.values():
                eng.start()
                eng.start_loop()
            try:
                while any(eng._thread and eng._thread.is_alive() for eng in engines.values()):
                    _poll_supervisor_stop_and_busy(
                        engines,
                        controller=None,
                        stop_path=stop_flag_path,
                        busy_path=busy_flag_path,
                        state=supervisor_state,
                    )
                    time.sleep(0.25)
            except KeyboardInterrupt:
                print("\n[*] KeyboardInterrupt received — shutting down...")
    finally:
        watcher_stop.set()
        if watcher_thread is not None:
            watcher_thread.join(timeout=1.0)
        graceful_stop = bool(supervisor_state.get('stop_seen'))
        if graceful_stop:
            _shutdown(
                engines,
                drivers,
                graceful_supervisor_stop=True,
                controller=controller,
            )
        else:
            _shutdown(engines, drivers)
        _clear_flag_file(busy_flag_path)
        if graceful_stop:
            _clear_flag_file(stop_flag_path)

    if exit_code in (EXIT_REBOOT, EXIT_REBOOT_START, EXIT_REBOOT_MAIN_ONLY, EXIT_REBOOT_MAIN_ONLY_START):
        if os.environ.get('BOT_SUPERVISED') == '1':
            return exit_code
        print("[*] BOT_SUPERVISED not set — self-respawning main.py directly...")
        _spawn_self_reboot(auto_start=(exit_code in (EXIT_REBOOT_START, EXIT_REBOOT_MAIN_ONLY_START)))
        return 0
    return exit_code


if __name__ == '__main__':
    sys.exit(main() or 0)
