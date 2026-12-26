# -*- coding: utf-8 -*-
import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import DEVICE_ID
from core.adb_driver import AdbDriver, get_driver_performance

try:
    from config import ACCOUNTS
except ImportError:
    ACCOUNTS = []


def _default_device_id() -> str:
    if ACCOUNTS and isinstance(ACCOUNTS[0], dict) and ACCOUNTS[0].get('device_id'):
        return ACCOUNTS[0]['device_id']
    return DEVICE_ID


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='ADB / Scrcpy driver performance benchmark')
    parser.add_argument('--driver', choices=('adb', 'scrcpy'), default='adb', help='Driver to benchmark (default: adb)')
    parser.add_argument('--device', default=None, help='ADB device_id override (default from config.ACCOUNTS[0]/DEVICE_ID)')
    parser.add_argument('--server-jar', default=None, help='Optional path to scrcpy-server binary (scrcpy driver only)')
    args = parser.parse_args()

    device_id = args.device or _default_device_id()
    if args.driver == 'scrcpy':
        from core.scrcpy_driver import ScrcpyDriver
        driver = ScrcpyDriver(device_id, server_jar=args.server_jar)
    else:
        driver = AdbDriver(device_id)
    try:
        if hasattr(driver, "connect") and args.driver != 'scrcpy':
            driver.connect()
        img = driver.screenshot()
        if img is None:
            print("[-] Screenshot failed; aborting performance test.")
            sys.exit(1)
        performance = get_driver_performance(driver)
        if performance:
            print(f"Performance Test Results ({type(driver).__name__}):")
            print(f"Average Screenshot Time: {performance['avg_screenshot_time']:.4f} seconds")
            print(f"Average Tap Time: {performance['avg_tap_time']:.4f} seconds")
            print(f"Average swipe time: {performance['avg_swipe_time']:.4f} seconds")
    finally:
        driver.close()