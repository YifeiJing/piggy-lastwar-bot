# -*- coding: utf-8 -*-
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import DEVICE_ID
from core.adb_driver import AdbDriver, get_driver_performance


if __name__ == "__main__":
    driver = AdbDriver(DEVICE_ID)
    try:
        if hasattr(driver, "connect"):
            driver.connect()
        img = driver.screenshot()
        if img is None:
            print("[-] Screenshot failed; aborting performance test.")
            sys.exit(1)
        performance = get_driver_performance(driver)
        if performance:
            print("Performance Test Results:")
            print(f"Average Screenshot Time: {performance['avg_screenshot_time']:.4f} seconds")
            print(f"Average Tap Time: {performance['avg_tap_time']:.4f} seconds")
            print(f"Average swipe time: {performance['avg_swipe_time']:.4f} seconds")
    finally:
        driver.close()