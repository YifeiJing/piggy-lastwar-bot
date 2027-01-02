# -*- coding: utf-8 -*-
"""MuMu Player IPC driver.

Drives the bot through MuMu's external_renderer_ipc.dll instead of adb, exposing
the same surface AdbDriver does (screenshot/tap/swipe/press_back) so tasks, the
engine and the Telegram controller stay driver-agnostic.

Verified against MuMu Player nx (core_version 6.8.2.0, 900x1600 portrait):
  * nemu_connect() takes the emulator ROOT (the parent of nx_main), not nx_main
    itself; MuMuManager.exe and the DLL do live inside nx_main.
  * nemu_get_display_id() must be called with an empty package name — the
    Chinese display alias MuMu安卓设备 is rejected with -1. Display id 0 is valid,
    so "not bound yet" is tracked as -1.
  * the frame is RGBA and bottom-up; reversed to BGR and flipped upright it
    matches `adb exec-out screencap -p` at 0.04 mean abs diff.
  * the DLL exports no touch-move primitive, so drags step with repeated
    touch_down calls (the only mechanism this API offers).
  * nemu_input_event_key_down/up deliver nothing on the nx line (verified
    against keycodes 1/3/4/8/13/27/111), so BACK runs through MuMuManager's
    player shell instead.

Public methods preserved for compatibility:
  - connect(), get_display_id(), capture_display(), screenshot()
  - key_down(), key_up(), touch_down(), touch_up()
  - finger_touch_down(), finger_touch_up()
  - tap(), send_keyevent(), back(), press_back()
  - swipe()
"""
import ctypes
import json
import logging
import os
import random
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Fallbacks used when config.py has no MuMu settings (standalone tools, __main__).
SIMULATOR_FOLDER = r'E:\mumu\MuMuPlayer\nx_main'
SIMULATOR_INDEX = 0
SUBPROCESS_TIMEOUT = 10


def _config_get(key: str, default: Any) -> Any:
    """Read a setting from config.py, falling back when it is absent."""
    try:
        import config
    except ImportError:
        return default
    return getattr(config, key, default)


class MuMuIpcError(RuntimeError):
    pass


_mumu_log = logging.getLogger('mumu_ipc')


class Logger:

    def debug(self, msg: str):
        if _mumu_log.handlers:
            _mumu_log.debug(f"[DEBUG] {msg}")
        else:
            print(f"[DEBUG] {msg}")

    def info(self, msg: str):
        if _mumu_log.handlers:
            _mumu_log.info(f"[INFO] {msg}")
        else:
            print(f"[INFO] {msg}")

    def error(self, msg: str):
        if _mumu_log.handlers:
            _mumu_log.error(f"[ERROR] {msg}")
        else:
            print(f"[ERROR] {msg}")

logger = Logger()


class MuMu12IPC:
    """
    Drop-in replacement implementing display capture and input injection via MuMu
    12 external_renderer_ipc.dll.
    """

    def __init__(self, device=None, simulator_index: Optional[int] = None,
                 folder: Optional[str] = None):
        self.device = device
        # Normalize emulator folder from config (compatible with your project layout)
        norm = os.path.normpath(folder or _config_get('MUMU_SIMULATOR_FOLDER', SIMULATOR_FOLDER))
        # nemu_connect() wants the emulator root; the DLL and MuMuManager.exe sit
        # one level down, in nx_main.
        self._emu_root = (
            os.path.dirname(norm)
            if os.path.basename(norm).lower() in ["shell", "nx_main"]
            else norm
        )
        self._folder = norm
        self._manager = os.path.join(self._folder, "MuMuManager.exe")

        # MuMuManager.exe and nemu_connect() both use a 0-based instance index.
        if simulator_index is None:
            simulator_index = _config_get('SIMULATOR_INDEX', SIMULATOR_INDEX)
        self._index: int = int(simulator_index)
        self._app_index: int = 0  # 0 works for single-game bind; adjust if multi instance mapping needed

        self._conn: int = 0
        self._display_id: int = -1  # -1 = not bound yet (display id 0 is valid)
        self._lock = threading.RLock()  # engine thread and Telegram commands share one IPC handle

        # Capture size hint; the API reports the real size back and we adopt it.
        self._hint_w: int = int(_config_get('SCREEN_WIDTH', 900))
        self._hint_h: int = int(_config_get('SCREEN_HEIGHT', 1600))
        self._buf_w: int = 0
        self._buf_h: int = 0
        self._buffer = None  # single reusable framebuffer

        self._setting_info = None
        self._dll = None
        self._is_new_coord: Optional[bool] = None  # coord system flag (>= 4.1.21)

        self.device_id = f"mumu:{self._index}"  # AdbDriver parity for logs/tools

        # Preload to fail-fast with clear diagnostics
        self._load_renderer()

    # -----------------------
    # Loading / version logic
    # -----------------------
    def _load_renderer(self):
        """
        Load external_renderer_ipc.dll from typical MuMu 12 locations.
        """
        candidates = [
            os.path.join(self._folder, "sdk", "external_renderer_ipc.dll"),
            os.path.join(self._emu_root, "shell", "sdk", "external_renderer_ipc.dll"),
            os.path.join(self._emu_root, "nx_main", "sdk", "external_renderer_ipc.dll"),
            os.path.join(self._emu_root, "sdk", "external_renderer_ipc.dll"),
        ]
        last_err = None
        for path in candidates:
            try:
                self._dll = ctypes.CDLL(path)
                logger.debug(f"Loaded MuMu renderer DLL: {path}")
                break
            except OSError as e:
                last_err = e
                logger.debug(f"Failed to load renderer from {path}: {e}")
        if self._dll is None:
            msg = f"Cannot load external_renderer_ipc.dll. Checked: {candidates}. Last error: {last_err}"
            logger.error(msg)
            raise MuMuIpcError(msg)

        # Bind types only after successful load
        self._dll.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
        self._dll.nemu_connect.restype = ctypes.c_int

        self._dll.nemu_disconnect.argtypes = [ctypes.c_int]
        self._dll.nemu_disconnect.restype = None

        self._dll.nemu_get_display_id.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self._dll.nemu_get_display_id.restype = ctypes.c_int

        self._dll.nemu_capture_display.argtypes = [
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_ubyte),
        ]
        self._dll.nemu_capture_display.restype = ctypes.c_int

        self._dll.nemu_input_event_touch_down.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._dll.nemu_input_event_touch_down.restype = ctypes.c_int

        self._dll.nemu_input_event_touch_up.argtypes = [ctypes.c_int, ctypes.c_int]
        self._dll.nemu_input_event_touch_up.restype = ctypes.c_int

        self._dll.nemu_input_event_finger_touch_down.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._dll.nemu_input_event_finger_touch_down.restype = ctypes.c_int

        self._dll.nemu_input_event_finger_touch_up.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._dll.nemu_input_event_finger_touch_up.restype = ctypes.c_int

        self._dll.nemu_input_event_key_down.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._dll.nemu_input_event_key_down.restype = ctypes.c_int

        self._dll.nemu_input_event_key_up.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._dll.nemu_input_event_key_up.restype = ctypes.c_int

        if hasattr(self._dll, 'nemu_input_text'):
            self._dll.nemu_input_text.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_char_p,
            ]
            self._dll.nemu_input_text.restype = ctypes.c_int

    def get_setting_core_version(self) -> str:
        """获取模拟器 core_version 信息，只执行一次并缓存"""
        if self._setting_info is None:
            cmd = [
                self._manager,
                "setting",
                "-v",
                str(self._index),
                "get_key",
                "core_version",
            ]
            try:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, check=True, timeout=SUBPROCESS_TIMEOUT
                )
                self._setting_info = result.stdout.strip()
                logger.debug(f"MuMu core_version: {self._setting_info}")
            except Exception as e:
                logger.error(f"获取 MuMu setting 失败: {e}")
                raise
        return self._setting_info

    def _emu_version(self) -> tuple:
        """
        Returns (major, minor, patch) for decision-making. Caches coord mapping rule.
        """
        version = self.get_setting_core_version()
        try:
            parts = tuple(int(x) for x in version.split(".")[:3])
        except ValueError:
            logger.error(f"无法解析 MuMu core_version: {version!r}")
            parts = (0, 0, 0)
        if self._is_new_coord is None:
            # MuMu 12 changed coordinate arguments to logical x/y in 4.1.21; the
            # nx line (6.x) reports portrait frames and takes them as-is.
            self._is_new_coord = parts >= (4, 1, 21)
            logger.info(
                f"MuMu {version}: using {'logical' if self._is_new_coord else 'legacy'} coordinates."
            )
        return parts

    def get_emulator_info(self) -> Optional[str]:
        """获取模拟器运行状态（实时查询），无法解析时返回 None"""
        cmd = [self._manager, "api", "-v", str(self._index), "player_state"]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, check=True, timeout=SUBPROCESS_TIMEOUT
            )
        except Exception as e:
            logger.error(f"获取 MuMu 模拟器 info 失败: {e}")
            return None
        stdout = result.stdout
        match1 = re.search(r"player index: (\d+)(?:\r\n|\r|\n)", stdout)
        if not match1 or int(match1.group(1)) != self._index:
            logger.error(f"MuMu player index 不匹配: {stdout.strip()!r}")
            return None
        match2 = re.search(r"state: state=([^\s\r\n]+)(?:\r\n|\r|\n|$)", stdout)
        if not match2:
            logger.error(f"无法解析 MuMu state: {stdout.strip()!r}")
            return None
        return match2.group(1)

    def _emu_state(self) -> str:
        """
        'running' | 'launching' | 'stopped'
        """
        data = self.get_emulator_info()
        if data == "start_finished":
            return "running"
        if data in ("starting_vm", "starting_rom"):
            return "launching"
        return "stopped"

    # -----------------------
    # Connection & display
    # -----------------------
    def connect(self):
        """
        Establish IPC connection to emulator if running.
        """
        with self._lock:
            if self._emu_state() != "running":
                raise MuMuIpcError("模拟器未启动，请启动模拟器")
            self._conn = self._dll.nemu_connect(ctypes.c_wchar_p(self._emu_root), self._index)
            if self._conn == 0:
                raise MuMuIpcError("连接模拟器失败，请启动模拟器")
            logger.info(f"MuMu IPC connected (root={self._emu_root!r}, index={self._index}).")

    def get_display_id(self) -> int:
        """
        Bind to the emulator display. Display id 0 is valid, so failures are
        reported as negative values and -1 means "not bound yet".
        """
        with self._lock:
            last = -1
            for pkg in (b"", "MuMu安卓设备".encode("utf-8")):
                display_id = self._dll.nemu_get_display_id(self._conn, pkg, self._app_index)
                if display_id >= 0:
                    self._display_id = display_id
                    logger.debug(f"Display bound: id={display_id} (pkg={pkg!r})")
                    return display_id
                last = display_id
            raise MuMuIpcError(f"获取Display ID失败 (last={last})")

    def _ensure_ready(self):
        """
        Ensure connection and display id are valid; auto-recover if needed.
        """
        if self._conn == 0:
            self.connect()
        if self._display_id < 0:
            self.get_display_id()

    def _reset_connection(self):
        """Drop the IPC handle so the next call reconnects.

        A single dropped frame or rejected input must not take the bot down, so
        this recovers in place instead of signalling process exit."""
        if self._conn:
            try:
                self._dll.nemu_disconnect(self._conn)
            except Exception:
                pass
        self._conn = 0
        self._display_id = -1
        self._buf_w = self._buf_h = 0
        self._buffer = None

    def close(self):
        """Release the IPC connection cleanly (safe to call multiple times)."""
        with self._lock:
            self._reset_connection()

    def reconnect(self) -> bool:
        """Reset the IPC handle and re-establish connection + display binding."""
        with self._lock:
            self._reset_connection()
            try:
                self._ensure_ready()
                return True
            except Exception as e:
                logger.error(f"MuMu reconnect failed: {e}")
                self._reset_connection()
                return False

    # -----------------------
    # Capture
    # -----------------------
    def _grab(self, w: int, h: int) -> Tuple[int, int, int, Any]:
        """One raw framebuffer read. Returns (ret, w, h, buffer)."""
        size = max(1, w) * max(1, h) * 4
        if self._buffer is None or len(self._buffer) != size:
            self._buffer = (ctypes.c_ubyte * size)()
        buffer = self._buffer
        out_w = ctypes.c_int(w)
        out_h = ctypes.c_int(h)
        ret = self._dll.nemu_capture_display(
            self._conn,
            self._display_id,
            size,
            ctypes.byref(out_w),
            ctypes.byref(out_h),
            buffer,
        )

        return ret, out_w.value, out_h.value, buffer

    def capture_display(self) -> Optional[np.ndarray]:
        """
        Capture one frame as HxWx3 BGR numpy array, upside-up, or None on failure.

        The buffer is reused across calls; it is only reallocated when the
        emulator reports a size different from the cached one.
        """
        with self._lock:
            try:
                self._ensure_ready()

                ret, w, h, buffer = self._grab(self._buf_w or self._hint_w, self._buf_h or self._hint_h)
                if ret != 0:
                    # Size hint was wrong — retry once with whatever the API reported.
                    ret, w, h, buffer = self._grab(w or self._hint_w, h or self._hint_h)
                if ret != 0:
                    raise MuMuIpcError(f"capture failed: ret={ret}")
                if w <= 0 or h <= 0:
                    raise MuMuIpcError(f"invalid capture dimensions: {w}x{h}")
                needed = w * h * 4
                if len(buffer) < needed:
                    ret, w, h, buffer = self._grab(w, h)
                    if ret != 0 or w <= 0 or h <= 0 or len(buffer) < w * h * 4:
                        raise MuMuIpcError(f"capture buffer mismatch: ret={ret}, {w}x{h}")
                    needed = w * h * 4
                if (w, h) != (self._buf_w, self._buf_h):
                    logger.debug(f"Capture size adopted: {w}x{h}")
                    self._buf_w, self._buf_h = w, h

                # RGBA -> BGR (matches adb screencap), then flip upright. Copy so
                # the caller keeps a stable frame: the buffer is reused by the
                # next capture, and tasks hold a screen across later driver calls.
                rgba = np.frombuffer(buffer, dtype=np.uint8)[:needed].reshape((h, w, 4))
                bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
                cv2.flip(bgr, 0, dst=bgr)
                return bgr
            except Exception as e:
                logger.error(f"capture_display error: {e}")
                self._reset_connection()
                return None

    def screenshot(self) -> Optional[np.ndarray]:
        """AdbDriver-compatible capture: BGR frame, or None when it fails."""
        return self.capture_display()

    def _map_xy(self, x: int, y: int) -> Tuple[int, int]:
        """
        Map logical coordinates to MuMu IPC expected arguments depending on version.
        """
        if self._is_new_coord is None:
            self._emu_version()
        if self._is_new_coord:
            return int(x), int(y)
        return int((self._buf_h or self._hint_h) - y), int(x)

    # -----------------------
    # Input
    # -----------------------
    def _input_error(self, op: str, e: Exception):
        logger.error(f"{op} error: {e}")
        self._reset_connection()

    def key_down(self, key_code: int) -> bool:
        with self._lock:
            try:
                self._ensure_ready()
                rc = self._dll.nemu_input_event_key_down(
                    self._conn, self._display_id, int(key_code)
                )
                if rc != 0:
                    raise MuMuIpcError(f"key_down failed: {rc}")
                return True
            except Exception as e:
                self._input_error('key_down', e)
                return False

    def key_up(self, key_code: int) -> bool:
        with self._lock:
            try:
                self._ensure_ready()
                rc = self._dll.nemu_input_event_key_up(
                    self._conn, self._display_id, int(key_code)
                )
                if rc != 0:
                    raise MuMuIpcError(f"key_up failed: {rc}")
                return True
            except Exception as e:
                self._input_error('key_up', e)
                return False

    def touch_down(self, x: int, y: int) -> bool:
        with self._lock:
            try:
                self._ensure_ready()
                tx, ty = self._map_xy(x, y)
                rc = self._dll.nemu_input_event_touch_down(
                    self._conn, self._display_id, tx, ty
                )
                if rc != 0:
                    raise MuMuIpcError(f"touch_down failed: {rc}")
                return True
            except Exception as e:
                self._input_error('touch_down', e)
                return False

    def touch_up(self) -> bool:
        with self._lock:
            try:
                self._ensure_ready()
                rc = self._dll.nemu_input_event_touch_up(self._conn, self._display_id)
                if rc != 0:
                    raise MuMuIpcError(f"touch_up failed: {rc}")
                return True
            except Exception as e:
                self._input_error('touch_up', e)
                return False

    def finger_touch_down(self, finger_id: int, x: int, y: int) -> bool:
        with self._lock:
            try:
                self._ensure_ready()
                tx, ty = self._map_xy(x, y)
                rc = self._dll.nemu_input_event_finger_touch_down(
                    self._conn, self._display_id, int(finger_id), tx, ty
                )
                if rc != 0:
                    raise MuMuIpcError(f"finger_touch_down failed: {rc}")
                return True
            except Exception as e:
                self._input_error('finger_touch_down', e)
                return False

    def finger_touch_up(self, finger_id: int) -> bool:
        with self._lock:
            try:
                self._ensure_ready()
                rc = self._dll.nemu_input_event_finger_touch_up(
                    self._conn, self._display_id, int(finger_id)
                )
                if rc != 0:
                    raise MuMuIpcError(f"finger_touch_up failed: {rc}")
                return True
            except Exception as e:
                self._input_error('finger_touch_up', e)
                return False

    def tap(self, x: int, y: int, jitter: int = 4, sleep_time: float = 0.4,
            hold_time: float = 0.05) -> bool:
        """AdbDriver-compatible tap: jittered position, hold, then settle."""
        j = max(0, int(jitter))
        with self._lock:
            max_w = max(1, self._buf_w or self._hint_w)
            max_h = max(1, self._buf_h or self._hint_h)
            actual_x = max(0, min(max_w - 1, int(x + random.randint(-j, j))))
            actual_y = max(0, min(max_h - 1, int(y + random.randint(-j, j))))
            if not self.touch_down(actual_x, actual_y):
                return False
            time.sleep(hold_time)
            ok = self.touch_up()
        if ok and sleep_time:
            time.sleep(sleep_time + random.uniform(0.05, 0.15))
        return ok

    def send_keyevent(self, key_code: int, hold_time: float = 0.1) -> bool:
        with self._lock:
            if not self.key_down(key_code):
                return False
            time.sleep(hold_time)
            return self.key_up(key_code)

    def _run_manager(self, args: list, label: str) -> bool:
        """Run a MuMuManager.exe command under _lock with timeout & error check."""
        with self._lock:
            try:
                result = subprocess.run(
                    [self._manager] + args,
                    capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT,
                )
            except Exception as e:
                logger.error(f"MuMuManager {label} failed: {e}")
                return False
            stdout = result.stdout or ""
            has_nonzero_errcode = False
            if "errcode" in stdout:
                try:
                    payload = json.loads(stdout)
                except Exception:
                    has_nonzero_errcode = bool(re.search(r'"?errcode"?\s*[:=]\s*(?!0\b)', stdout))
                else:
                    if isinstance(payload, dict):
                        errcode = payload.get("errcode")
                        has_nonzero_errcode = errcode not in (None, 0, "0", False, "")
            if result.returncode != 0 or has_nonzero_errcode:
                details = " ".join(part for part in (stdout.strip(), (result.stderr or "").strip()) if part)
                logger.error(f"MuMuManager {label} failed: {details}")
                return False
            return True

    def _player_shell(self, cmd: str) -> bool:
        """Run a command in the player's Android shell via MuMuManager.

        MuMu documents this as the equivalent of `adb shell <cmd>`, and it needs
        no adb connection of our own.
        """
        return self._run_manager(["sh", "-v", str(self._index), "--cmd", cmd], f"sh {cmd!r}")

    def close_app(self, package: str) -> bool:
        """Force-close an Android app package via MuMuManager."""
        if not package:
            return False
        return self._run_manager(
            ["control", "-v", str(self._index), "app", "close", "-pkg", package],
            f"app close {package!r}",
        )

    def launch_app(self, package: str) -> bool:
        """Launch an Android app package via MuMuManager."""
        if not package:
            return False
        return self._run_manager(
            ["control", "-v", str(self._index), "app", "launch", "-pkg", package],
            f"app launch {package!r}",
        )

    def restart_app(self, package: str, delay: float = 2.0) -> bool:
        """Close, wait briefly, and relaunch an Android app package."""
        if not package:
            return False
        self.close_app(package)
        if delay and delay > 0:
            time.sleep(delay)
        return self.launch_app(package)

    def back(self) -> bool:
        """Press Android BACK.

        The renderer's key-event entry points accept key_down/key_up but deliver
        nothing on the nx line — keycodes 1/3/4/8/13/27/111 were all verified to
        leave the screen untouched — so BACK goes through the player shell
        (`go_back` == `adb shell input keyevent 4`) and only falls back to the
        IPC key event if that fails.
        """
        if self._player_shell("go_back"):
            return True
        logger.error("go_back 失败，尝试 IPC keyevent 4")
        return bool(self.send_keyevent(4))

    def press_back(self) -> bool:
        """AdbDriver-compatible back press (+ settle)."""
        ok = self.back()
        if ok:
            time.sleep(0.5)
        return ok

    def _swipe_path(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        duration: float = 0.5,
        steps: int = 30,
        fall: bool = True,
        lift: bool = True,
        interval: float = 0.0,
    ) -> bool:
        """Step a drag between two points.

        The DLL exposes no touch-move entry point, so each step re-issues
        touch_down at the interpolated position — that is the only drag
        mechanism the IPC API offers."""
        if steps <= 0:
            steps = 1

        touched_down = False
        try:
            if fall:
                if not self.touch_down(x0, y0):
                    return False
                touched_down = True

            # 每步耗时
            dt = duration / steps

            for i in range(1, steps + 1):
                tx = int(x0 + (x1 - x0) * (i / steps))
                ty = int(y0 + (y1 - y0) * (i / steps))
                if not self.touch_down(tx, ty):
                    return False
                touched_down = True
                time.sleep(dt)

            if lift:
                if interval:
                    time.sleep(interval)
                touched_down = False
                return self.touch_up()
            return True
        finally:
            if lift and touched_down:
                try:
                    self.touch_up()
                except Exception:
                    pass

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350,
              steps: int = 30) -> bool:
        """AdbDriver-compatible swipe: duration in milliseconds, then settle."""
        with self._lock:
            ok = self._swipe_path(
                x1, y1, x2, y2,
                duration=max(0.01, duration_ms / 1000.0),
                steps=steps,
                interval=0.45
            )
        if ok:
            time.sleep(random.uniform(0.4, 0.6))
        return ok

    @staticmethod
    def _validate_gallery_subdir(gallery_subdir: str) -> str:
        subdir = str(gallery_subdir or '').strip()
        if not subdir or not re.fullmatch(r'[A-Za-z0-9_-]+', subdir):
            raise ValueError(f'Invalid gallery_subdir: {gallery_subdir!r}')
        return subdir

    @staticmethod
    def resolve_shared_dir(shared_dir: Optional[str] = None) -> str:
        """Resolve MuMu shared folder path on Windows host."""
        if shared_dir:
            return os.path.expanduser(str(shared_dir))
        cfg_dir = _config_get('MUMU_SHARED_DIR', '')
        if cfg_dir:
            return os.path.expanduser(str(cfg_dir))
        candidates = (
            os.path.expanduser(r'~/Documents/MuMu共享文件夹'),
            os.path.expanduser(r'~/Documents/MuMuShared'),
        )
        for path in candidates:
            if os.path.isdir(path):
                return path
        return candidates[0]

    def _resolve_adb_exe(self) -> Optional[str]:
        emu_root = getattr(self, '_emu_root', '') or ''
        if emu_root:
            candidates = [
                os.path.join(emu_root, 'shell', 'adb.exe'),
                os.path.join(emu_root, 'nx_main', 'adb.exe'),
            ]
            nx_device_dir = os.path.join(emu_root, 'nx_device')
            if os.path.isdir(nx_device_dir):
                try:
                    for entry in sorted(os.listdir(nx_device_dir), reverse=True):
                        candidates.append(os.path.join(nx_device_dir, entry, 'shell', 'adb.exe'))
                except OSError:
                    pass
            for bundled in candidates:
                if os.path.isfile(bundled):
                    return bundled
        return shutil.which('adb')

    def _resolve_adb_target(self) -> Optional[str]:
        dev = str(getattr(self, 'device', '') or '').strip()
        if not dev.lower().startswith('mumu:') and re.fullmatch(r'[A-Za-z0-9._-]+:\d+', dev):
            return dev
        manager = getattr(self, '_manager', '') or ''
        if not manager:
            return None
        try:
            res = subprocess.run(
                [manager, 'info', '-v', str(getattr(self, '_index', 0))],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=SUBPROCESS_TIMEOUT,
            )
            if res.returncode != 0 or not res.stdout:
                return None
            info = json.loads(res.stdout)
            if info.get('is_android_started') is False:
                return None
            ip = info.get('adb_host_ip')
            port = info.get('adb_port')
            if ip and port:
                return f'{ip}:{port}'
        except Exception as e:
            logger.debug(f'_resolve_adb_target failed: {e}')
        return None

    def _purge_android_mediastore(self, subdir: str) -> bool:
        """Remove deleted vs_records entries from Android 15 MediaProvider/PhotoPicker via adb."""
        adb_exe = self._resolve_adb_exe()
        target = self._resolve_adb_target()
        if not adb_exe or not target:
            logger.debug(
                f'_purge_android_mediastore skipped (adb_exe={adb_exe!r}, target={target!r})'
            )
            return False
        try:
            subprocess.run(
                [adb_exe, 'connect', target],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=SUBPROCESS_TIMEOUT,
            )
            del_cmd = (
                'content delete --uri content://media/external/images/media '
                f'--where "_data LIKE \'/storage/emulated/0/Pictures/{subdir}/%\'"'
            )
            del_res = subprocess.run(
                [adb_exe, '-s', target, 'shell', del_cmd],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=SUBPROCESS_TIMEOUT,
            )
            scan_cmd = 'content call --uri content://media --method scan_volume --arg external_primary'
            scan_res = subprocess.run(
                [adb_exe, '-s', target, 'shell', scan_cmd],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=SUBPROCESS_TIMEOUT,
            )
        except Exception as e:
            logger.error(f'Android MediaStore purge failed ({target}, {subdir}): {e}')
            return False

        del_text = f'{del_res.stdout or ""} {del_res.stderr or ""}'.lower()
        # Android 15 app_process64 on MuMu may exit 139 (SIGSEGV) on teardown after completing the call.
        del_ok = del_res.returncode in (0, 139) and 'exception' not in del_text and 'error' not in del_text
        scan_out = (scan_res.stdout or '').lower()
        scan_ok = ('result: bundle' in scan_out) or (scan_res.returncode in (0, 139) and 'exception' not in scan_out and 'error' not in scan_out)
        logger.info(
            f'clear_gallery_dir media purge ({target}, {subdir}): '
            f'delete_ok={del_ok} (rc={del_res.returncode}), '
            f'scan_volume_ok={scan_ok} (rc={scan_res.returncode})'
        )
        return bool(del_ok and scan_ok)

    def _scan_android_media_volume(self) -> bool:
        """Trigger synchronous Android 15 MediaStore scan_volume via adb so PhotoPicker sees new files immediately."""
        adb_exe = self._resolve_adb_exe()
        target = self._resolve_adb_target()
        if not adb_exe or not target:
            logger.debug(
                f'_scan_android_media_volume skipped (adb_exe={adb_exe!r}, target={target!r})'
            )
            return False
        try:
            subprocess.run(
                [adb_exe, 'connect', target],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=SUBPROCESS_TIMEOUT,
            )
            scan_cmd = 'content call --uri content://media --method scan_volume --arg external_primary'
            scan_res = subprocess.run(
                [adb_exe, '-s', target, 'shell', scan_cmd],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=SUBPROCESS_TIMEOUT,
            )
        except Exception as e:
            logger.error(f'Android MediaStore scan_volume failed ({target}): {e}')
            return False
        scan_text = f'{scan_res.stdout or ""} {scan_res.stderr or ""}'.lower()
        scan_ok = ('result: bundle' in scan_text) or (
            scan_res.returncode in (0, 139)
            and 'exception' not in scan_text
            and 'error' not in scan_text
        )
        logger.info(
            f'push_images_to_gallery scan_volume ({target}): ok={scan_ok} (rc={scan_res.returncode})'
        )
        return bool(scan_ok)

    def clear_gallery_dir(
        self,
        gallery_subdir: str = 'vs_records',
        shared_dir: Optional[str] = None,
        notify_android: bool = True,
    ) -> bool:
        """Clear VS Records staging folder in Windows shared dir and Android gallery."""
        subdir = self._validate_gallery_subdir(gallery_subdir)
        resolved_shared = self.resolve_shared_dir(shared_dir)
        host_dir = os.path.join(resolved_shared, 'Pictures', subdir)
        host_ok = True
        if os.path.isdir(host_dir):
            try:
                entries = os.listdir(host_dir)
            except OSError as e:
                logger.error(f'清理共享相册目录失败 ({host_dir}): {e}')
                host_ok = False
                entries = []
            for entry in entries:
                entry_path = os.path.join(host_dir, entry)
                try:
                    if os.path.isdir(entry_path):
                        shutil.rmtree(entry_path)
                    else:
                        os.unlink(entry_path)
                except OSError as e:
                    logger.error(f'清理共享相册条目失败 ({entry_path}): {e}')
                    host_ok = False
        if notify_android:
            android_dir = f'/sdcard/Pictures/{subdir}'
            self._player_shell(f'rm -rf {android_dir}/*')
            self._purge_android_mediastore(subdir)
            self._player_shell(
                'am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE '
                f'-d file://{android_dir}'
            )
        return host_ok

    def push_images_to_gallery(
        self,
        local_paths: Sequence[str],
        gallery_subdir: str = 'vs_records',
        shared_dir: Optional[str] = None,
    ) -> List[str]:
        """Copy local images into MuMu shared Pictures/<subdir> and trigger Android media scan."""
        subdir = self._validate_gallery_subdir(gallery_subdir)
        resolved_shared = self.resolve_shared_dir(shared_dir)
        host_dir = os.path.join(resolved_shared, 'Pictures', subdir)
        os.makedirs(host_dir, exist_ok=True)
        android_paths: List[str] = []
        scan_ok = 0
        base_mtime = time.time()
        for idx, src in enumerate(local_paths):
            if not os.path.isfile(src):
                raise FileNotFoundError(f'Image to push does not exist: {src}')
            fname = os.path.basename(src)
            dst = os.path.join(host_dir, fname)
            shutil.copy2(src, dst)
            # Assign strictly descending mtime (2s steps) so newest-first PhotoPicker orders batch[0..3] left-to-right.
            ts = base_mtime - idx * 2.0
            try:
                os.utime(dst, (ts, ts))
            except OSError:
                pass
            android_path = f'/sdcard/Pictures/{subdir}/{fname}'
            if self._player_shell(
                'am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE '
                f'-d file://{android_path}'
            ):
                scan_ok += 1
            android_paths.append(android_path)
        vol_scan_ok = self._scan_android_media_volume()
        logger.info(
            f'push_images_to_gallery: shared_dir={resolved_shared!r}, host_dir={host_dir!r}, '
            f'pushed={len(android_paths)}, media_scan_ok={scan_ok}/{len(android_paths)}, '
            f'scan_volume_ok={vol_scan_ok}'
        )
        return android_paths

    @staticmethod
    def _encode_shell_input_text(text: str) -> str:
        """Encode ASCII text for MuMu sh `input_text` (spaces -> %s; no shell backslash escaping)."""
        # MuMuManager.exe invokes `sh -v <idx> --cmd "input_text ..."` via subprocess arg list
        # without /bin/sh parsing the text arg, so backslash-escaping `(` / `)` types literal `\`.
        return str(text).replace(' ', '%s')

    def input_unicode_text(self, text: str) -> bool:
        """Type UTF-8 / multiline text into focused Android field via nemu_input_text -> MuMu tool_cmd -> ASCII fallback."""
        if text is None:
            return False
        s = str(text)
        if not s:
            return True

        dll = getattr(self, '_dll', None)
        if dll is not None and hasattr(dll, 'nemu_input_text'):
            raw = s.encode('utf-8')
            try:
                lock = getattr(self, '_lock', None)
                if lock is not None:
                    with lock:
                        if not (getattr(self, '_conn', 0) or 0):
                            self._ensure_ready()
                        conn = getattr(self, '_conn', 0) or 0
                        rc = dll.nemu_input_text(conn, len(raw), raw) if conn > 0 else -1
                else:
                    if not (getattr(self, '_conn', 0) or 0):
                        self._ensure_ready()
                    conn = getattr(self, '_conn', 0) or 0
                    rc = dll.nemu_input_text(conn, len(raw), raw) if conn > 0 else -1
                if rc == 0:
                    time.sleep(0.4)
                    return True
                logger.error(f'nemu_input_text returned rc={rc}; trying MuMuManager tool_cmd fallback')
            except Exception as e:
                logger.error(f'nemu_input_text failed ({e}); trying MuMuManager tool_cmd fallback')

        if getattr(self, '_manager', None):
            ok = self._run_manager(
                ['control', '-v', str(getattr(self, '_index', 0)), 'tool', 'cmd', '--cmd', 'input_text', '--text', s],
                f'tool input_text ({len(s)} chars)',
            )
            if ok:
                time.sleep(0.4)
                return True

        sanitized = s.replace('\n', ' ').encode('ascii', 'replace').decode('ascii')
        encoded = self._encode_shell_input_text(sanitized)
        ok = self._player_shell(f'input_text {encoded}')
        if ok:
            time.sleep(0.4)
        return ok

    def input_text(self, text: str) -> bool:
        """Type ASCII or UTF-8/multiline text into the focused Android input field."""
        if text is None:
            return False
        s = str(text)
        if not s:
            return True
        if not s.isascii() or '\n' in s:
            return self.input_unicode_text(s)
        encoded = self._encode_shell_input_text(s)
        ok = self._player_shell(f'input_text {encoded}')
        if ok:
            time.sleep(0.4)
        return ok


if __name__ == "__main__":
    ipc = MuMu12IPC()
    ipc.connect()
    start = time.perf_counter()
    frame = ipc.screenshot()
    elapsed = time.perf_counter() - start
    if frame is None:
        raise SystemExit("capture failed")
    print(f"Captured frame shape: {frame.shape} in {elapsed:.4f}s")
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = _config_get('DUMP_DIR', os.path.join(here, 'dumps'))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'mumu_capture.png')
    cv2.imwrite(out_path, frame)
    print(f"Saved {out_path}")
