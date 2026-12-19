# -*- coding: utf-8 -*-
import argparse
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.mumu_driver import MuMu12IPC

try:
    from config import ACCOUNTS
except ImportError:
    ACCOUNTS = []


def _default_simulator_index() -> int:
    if ACCOUNTS and isinstance(ACCOUNTS[0], dict):
        return int(ACCOUNTS[0].get('simulator_index', 0))
    return 0


def test_swipe_up(driver):
    start = time.perf_counter()
    ok = driver.swipe(450, 400, 450, 1200, 900, 30)
    end = time.perf_counter()
    print(f'Swipe finished in: {end - start:.3f}s (ok={ok})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MuMu12IPC swipe test utility')
    parser.add_argument('--sim', type=int, default=None, help='MuMu simulator_index override (default from config.ACCOUNTS[0])')
    args = parser.parse_args()

    sim_idx = _default_simulator_index() if args.sim is None else args.sim
    driver = MuMu12IPC(simulator_index=sim_idx)
    try:
        driver.connect()
        test_swipe_up(driver)
    finally:
        driver.close()