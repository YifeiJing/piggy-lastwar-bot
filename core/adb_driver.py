# -*- coding: utf-8 -*-
import os
import shlex
import time
import random
import subprocess
import threading
from typing import Optional, Tuple
import cv2
import numpy as np


DEFAULT_TIMEOUT = 10.0


class AdbDriver:
    def __init__(self, device_id: str, timeout: float = DEFAULT_TIMEOUT):
        self.device_id = device_id
        self.timeout = timeout
        self._lock = threading.RLock()
        self._screen_w: int = 0
        self._screen_h: int = 0
        self._ensure_connection()

    def _ensure_connection(self) -> bool:
        with self._lock:
            try:
                res = subprocess.run(
                    ['adb', 'connect', self.device_id],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                )
            except subprocess.TimeoutExpired:
                print(f"[-] ADB connect timed out after {self.timeout}s ({self.device_id})")
                return False
            except Exception as e:
                print(f"[-] ADB connect error ({self.device_id}): {e}")
                return False
            out = (res.stdout or '').strip()
            err = (res.stderr or '').strip()
            print(f"[*] ADB status ({self.device_id}): {out or err}")
            lower = f"{out} {err}".lower()
            if res.returncode != 0 or 'unable to connect' in lower or 'cannot connect' in lower:
                return False
            return True

    def _run_shell(self, cmd: str, timeout: Optional[float] = None, _retry: bool = True) -> Tuple[bool, str]:
        t = self.timeout if timeout is None else timeout
        with self._lock:
            command = ['adb', '-s', self.device_id, 'shell'] + shlex.split(cmd)
            try:
                res = subprocess.run(command, capture_output=True, text=True, timeout=t)
            except subprocess.TimeoutExpired:
                print(f"[-] ADB shell timed out after {t}s ({self.device_id}): {cmd}")
                if _retry and self._ensure_connection():
                    return self._run_shell(cmd, timeout=t, _retry=False)
                return False, ''
            except Exception as e:
                print(f"[-] ADB shell error ({self.device_id}): {cmd} -> {e}")
                return False, ''

            if res.returncode != 0:
                err = (res.stderr or res.stdout or '').strip()
                print(f"[-] ADB shell failed (rc={res.returncode}, {self.device_id}): {cmd} -> {err}")
                if _retry and self._ensure_connection():
                    return self._run_shell(cmd, timeout=t, _retry=False)
                return False, res.stdout
            return True, res.stdout

    def shell(self, cmd: str) -> str:
        _, out = self._run_shell(cmd)
        return out

    def screenshot(self) -> Optional[np.ndarray]:
        with self._lock:
            pipe = None
            try:
                pipe = subprocess.Popen(
                    ['adb', '-s', self.device_id, 'exec-out', 'screencap', '-p'],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                raw_data, err_data = pipe.communicate(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                print(f"[-] Screenshot timed out after {self.timeout}s ({self.device_id})")
                if pipe is not None:
                    try:
                        pipe.kill()
                    except Exception:
                        pass
                    try:
                        pipe.communicate(timeout=2)
                    except Exception:
                        try:
                            pipe.wait(timeout=2)
                        except Exception:
                            pass
                self._ensure_connection()
                return None
            except Exception as e:
                print(f"[-] Screenshot error ({self.device_id}): {e}")
                if pipe is not None:
                    try:
                        pipe.kill()
                    except Exception:
                        pass
                    try:
                        pipe.communicate(timeout=2)
                    except Exception:
                        try:
                            pipe.wait(timeout=2)
                        except Exception:
                            pass
                self._ensure_connection()
                return None
            except BaseException:
                if pipe is not None:
                    try:
                        pipe.kill()
                    except Exception:
                        pass
                    try:
                        pipe.wait(timeout=2)
                    except Exception:
                        pass
                raise
            finally:
                if pipe is not None:
                    for stream in (getattr(pipe, 'stdout', None), getattr(pipe, 'stderr', None)):
                        if stream is not None:
                            try:
                                stream.close()
                            except Exception:
                                pass

            if pipe.returncode != 0 or not raw_data:
                err = (err_data or b'').decode('utf-8', errors='replace').strip()
                print(f"[-] Screenshot failed (rc={pipe.returncode}, {self.device_id}): {err or 'empty output'}")
                self._ensure_connection()
                return None

            img = cv2.imdecode(np.frombuffer(raw_data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                print(f"[-] Screenshot decode failed ({self.device_id}): {len(raw_data)} bytes")
                self._ensure_connection()
                return None

            self._screen_h, self._screen_w = img.shape[:2]
            return img

    def tap(self, x: int, y: int, jitter: int = 4, sleep_time: float = 0.4,
            hold_time: Optional[float] = None) -> bool:
        j = max(0, int(jitter))
        actual_x = int(x + random.randint(-j, j))
        actual_y = int(y + random.randint(-j, j))
        if self._screen_w > 0 and self._screen_h > 0:
            actual_x = max(0, min(self._screen_w - 1, actual_x))
            actual_y = max(0, min(self._screen_h - 1, actual_y))
        else:
            actual_x = max(0, actual_x)
            actual_y = max(0, actual_y)
        if hold_time is not None:
            duration_ms = max(1, int(round(float(hold_time) * 1000.0)))
            ok, _ = self._run_shell(
                f"input swipe {actual_x} {actual_y} {actual_x} {actual_y} {duration_ms}"
            )
        else:
            ok, _ = self._run_shell(f"input tap {actual_x} {actual_y}")
        if ok and sleep_time:
            time.sleep(sleep_time + random.uniform(0.05, 0.15))
        return ok

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350, steps: int = 30) -> bool:
        ok, _ = self._run_shell(f"input swipe {x1} {y1} {x2} {y2} {duration_ms}")
        if ok:
            time.sleep(random.uniform(0.4, 0.6))
        return ok

    def press_back(self) -> bool:
        ok, _ = self._run_shell("input keyevent 4")
        if ok:
            time.sleep(0.5)
        return ok

    def close_app(self, package: str) -> bool:
        if not package:
            return False
        ok, _ = self._run_shell(f"am force-stop {package}")
        return ok

    def launch_app(self, package: str) -> bool:
        if not package:
            return False
        ok, _ = self._run_shell(f"monkey -p {package} -c android.intent.category.LAUNCHER 1")
        return ok

    def restart_app(self, package: str, delay: float = 2.0) -> bool:
        if not package:
            return False
        self.close_app(package)
        if delay and delay > 0:
            time.sleep(delay)
        return self.launch_app(package)

    def reconnect(self) -> bool:
        return self._ensure_connection()

    def close(self):
        """Release driver resources (no-op for ADB; parity with MuMu12IPC)."""
        pass

def get_driver_performance(driver):
    # screenshot performance test
    total_screenshot_time = 0
    iterations = 10
    for i in range(iterations):
        start_time = time.perf_counter()
        screen = driver.screenshot()
        if screen is None:
            print("[-] Screenshot failed during performance test.")
            return None
        end_time = time.perf_counter()
        total_screenshot_time += (end_time - start_time)
    avg_screenshot_time = total_screenshot_time / iterations
    total_tap_time = 0
    for i in range(iterations):
        start_time = time.perf_counter()
        driver.tap(450, 800)  # Tap at a fixed position for testing
        end_time = time.perf_counter()
        total_tap_time += (end_time - start_time)
    avg_tap_time = total_tap_time / iterations
    total_swipe_time = 0
    for i in range(iterations):
        start_time = time.perf_counter()
        driver.swipe(450, 800, 450, 800, 50)  # Swipe up for testing
        end_time = time.perf_counter()
        total_swipe_time += (end_time - start_time)
    avg_swipe_time = total_swipe_time / iterations
    return {
        'avg_screenshot_time': avg_screenshot_time,
        'avg_tap_time': avg_tap_time,
        'avg_swipe_time': avg_swipe_time
    }