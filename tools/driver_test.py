# -*- coding: utf-8 -*-
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.mumu_driver import MuMu12IPC


def test_swipe_up(driver):
    start = time.perf_counter()
    ok = driver.swipe(450, 400, 450, 1200, 900, 30)
    end = time.perf_counter()
    print(f'Swipe finished in: {end - start:.3f}s (ok={ok})')


if __name__ == '__main__':
    driver = MuMu12IPC(simulator_index=0)
    try:
        driver.connect()
        test_swipe_up(driver)
    finally:
        driver.close()