# -*- coding: utf-8 -*-
import argparse
import os
import sys
import time

import cv2

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import ASSETS_DIR, DEVICE_ID, DUMP_DIR
from core.adb_driver import AdbDriver
from core.mumu_driver import MuMu12IPC
from vision.matcher import TemplateMatcher, measure_template_matching_performance
from vision.ocr import measure_ocr_performance

try:
    from config import ACCOUNTS
except ImportError:
    ACCOUNTS = []


def _default_simulator_index() -> int:
    if ACCOUNTS and isinstance(ACCOUNTS[0], dict):
        return int(ACCOUNTS[0].get('simulator_index', 0))
    return 0


def main(simulator_index: int = None):
    sim_idx = _default_simulator_index() if simulator_index is None else int(simulator_index)
    print(f"[*] Capturing screen from MuMu12IPC(simulator_index={sim_idx})...")
    driver = MuMu12IPC(simulator_index=sim_idx)
    try:
        driver.connect()
        start_time = time.perf_counter()
        img = driver.screenshot()
        end_time = time.perf_counter()
        print(f"[*] Screenshot captured in {end_time - start_time:.6f} seconds.")
    finally:
        driver.close()

    if img is None:
        print("[-] Screenshot failed. Verify emulator connection.")
        return

    height, width = img.shape[:2]
    print(f'Screen size: Height: {height}, Width: {width}')

    os.makedirs(DUMP_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)
    timestamp = int(time.time())
    dump_filename = f"screen_{timestamp}.png"
    dump_path = os.path.join(DUMP_DIR, dump_filename)
    latest_path = os.path.join(ASSETS_DIR, 'latest_screen.png')

    ok_dump = cv2.imwrite(dump_path, img)
    ok_latest = cv2.imwrite(latest_path, img)
    if not (ok_dump and ok_latest):
        print("[-] Failed to write captured image(s) to disk.")
        return

    print("[+] Captured successfully!")
    print(f"    - {latest_path}")
    print(f"    - {dump_path}")


def capture_perf_estimation(device_id: str = None):
    driver = AdbDriver(device_id=device_id or DEVICE_ID)
    iterations = 10
    total_time = 0.0
    succeeded = 0

    try:
        for i in range(iterations):
            start_time = time.perf_counter()
            img = driver.screenshot()
            end_time = time.perf_counter()
            elapsed_time = end_time - start_time
            if img is None:
                print(f"Iteration {i + 1}: Screenshot failed ({elapsed_time:.6f} seconds).")
                continue
            total_time += elapsed_time
            succeeded += 1
            print(f"Iteration {i + 1}: Screenshot captured in {elapsed_time:.6f} seconds.")
    finally:
        driver.close()

    if succeeded == 0:
        print("[-] All screenshot iterations failed.")
        return
    average_time = total_time / succeeded
    print(f"Average screenshot capture time over {succeeded} iterations: {average_time:.6f} seconds.")


def measure_template_matching_performance_on_latest(template_path: str, threshold: float = 0.82, iterations: int = 10):
    latest_path = os.path.join(ASSETS_DIR, 'latest_screen.png')
    if not os.path.exists(latest_path):
        print(f"[-] Latest screen capture not found at {latest_path}. Please run the capture tool first.")
        return

    img = cv2.imread(latest_path)
    if img is None:
        print(f"[-] Failed to read the latest screen capture from {latest_path}.")
        return

    average_time = measure_template_matching_performance(img, template_path, threshold, iterations, scan_range=(708, 1450, 890, 1585))
    print(f"Average template matching time over {iterations} iterations: {average_time:.6f} seconds.")


def measure_ocr_performance_on_latest(iterations: int = 10):
    latest_path = os.path.join(ASSETS_DIR, 'latest_screen.png')
    if not os.path.exists(latest_path):
        print(f"[-] Latest screen capture not found at {latest_path}. Please run the capture tool first.")
        return

    img = cv2.imread(latest_path)
    if img is None:
        print(f"[-] Failed to read the latest screen capture from {latest_path}.")
        return

    average_time = measure_ocr_performance(img, iterations)
    print(f"Average OCR time over {iterations} iterations: {average_time:.6f} seconds.")


def measure_template_matching_tap_performance(
    template_path: str,
    threshold: float = 0.82,
    iterations: int = 5,
    scan_range=None,
    simulator_index: int = None,
):
    matcher = TemplateMatcher()
    total_time = 0.0
    completed = 0
    sim_idx = _default_simulator_index() if simulator_index is None else int(simulator_index)
    driver = MuMu12IPC(simulator_index=sim_idx)
    try:
        driver.connect()
        for i in range(iterations):
            start_time = time.perf_counter()
            img = driver.screenshot()
            if img is None:
                print(f"Iteration {i + 1}: Screenshot failed.")
                continue
            pos = matcher.find_template(img, template_path, threshold=threshold, scan_area=scan_range)
            if pos is not None:
                driver.tap(pos[0], pos[1], sleep_time=None)
            end_time = time.perf_counter()
            elapsed_time = end_time - start_time
            total_time += elapsed_time
            completed += 1
            print(f"Iteration {i + 1}: Match + tap completed in {elapsed_time:.6f} seconds. Position found: {pos}")
    finally:
        driver.close()

    return (total_time / completed) if completed > 0 else 0.0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Screen capture and vision benchmark utility')
    parser.add_argument('--sim', type=int, default=None, help='MuMu simulator_index override (default from config.ACCOUNTS[0])')
    parser.add_argument('--perf', action='store_true', help='Benchmark ADB screenshot capture')
    parser.add_argument('--match-perf', nargs='?', const=os.path.join(ASSETS_DIR, 'template.png'), help='Benchmark template matching on latest_screen.png')
    parser.add_argument('--ocr-perf', action='store_true', help='Benchmark OCR on latest_screen.png')
    parser.add_argument('--match-tap-perf', nargs='?', const=os.path.join(ASSETS_DIR, 'template.png'), help='Benchmark live match + tap')
    args = parser.parse_args()

    if args.perf:
        capture_perf_estimation()
    elif args.match_perf:
        measure_template_matching_performance_on_latest(args.match_perf)
    elif args.ocr_perf:
        measure_ocr_performance_on_latest()
    elif args.match_tap_perf:
        average_time = measure_template_matching_tap_performance(
            args.match_tap_perf, iterations=8, scan_range=(450, 800, 800, 1500), simulator_index=args.sim
        )
        print(f"Average template matching and tap time over iterations: {average_time:.6f} seconds.")
    else:
        main(simulator_index=args.sim)
