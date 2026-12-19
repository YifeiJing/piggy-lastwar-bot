# -*- coding: utf-8 -*-
import time
import traceback

from config import TELEGRAM_BOT_TOKEN
from core.adb_driver import AdbDriver
from core.engine import BotEngine
from core.logger import setup_file_logging
from telegram_controller import TelegramController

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
    kind = acc.get('driver', 'adb').lower()
    if kind == 'mumu':
        from core.mumu_driver import MuMu12IPC  # imported lazily: loads the renderer DLL
        return MuMu12IPC(simulator_index=acc.get('simulator_index', 0))
    if kind == 'adb':
        return AdbDriver(device_id=acc['device_id'])
    raise ValueError(
        f"Unknown driver {kind!r} for account {acc.get('user_id')!r} — expected 'adb' or 'mumu'."
    )


def _shutdown(engines, drivers):
    """Cleanly stop engine threads, close SQLite loggers, and release drivers."""
    for eng in engines.values():
        eng.exit_event.set()
    for uid, eng in engines.items():
        if eng._thread and eng._thread.is_alive():
            eng._thread.join(timeout=5)
        try:
            eng.logger.close()
        except Exception as e:
            print(f"[-] {uid}: logger close error: {e}")
    for uid, drv in drivers.items():
        if hasattr(drv, 'close'):
            try:
                drv.close()
            except Exception as e:
                print(f"[-] {uid}: driver close error: {e}")


def main():
    setup_file_logging()
    print("==========================================")
    print("       Last War: Survival Bot Engine       ")
    print("==========================================")

    engines = {}
    drivers = {}
    ocr_warmed = False

    for acc in ACCOUNTS:
        uid = acc.get('user_id', '<unknown>')
        drv = None
        try:
            drv = build_driver(acc)
            print(f"[*] {uid}: using {type(drv).__name__} driver")
            eng = BotEngine(drv, cycle_interval=3.0, user_id=uid,
                            enabled_tasks=acc.get('enabled_tasks'))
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
        return

    try:
        if TELEGRAM_BOT_TOKEN:
            controller = TelegramController(engines, drivers)
            for uid, eng in engines.items():
                eng.set_notifier(lambda text, u=uid: controller.send_message(text, u))
                eng.set_photo_notifier(lambda name, capture, u=uid: controller.send_capture(u, capture, name))
                eng.set_image_notifier(lambda name, image, u=uid: controller.send_image(u, image, name))
                eng.start()
            controller.run()  # blocks (polling) until Ctrl+C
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


if __name__ == '__main__':
    main()
