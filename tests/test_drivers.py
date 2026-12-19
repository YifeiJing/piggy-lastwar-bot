# -*- coding: utf-8 -*-
"""Regression tests for core/adb_driver.py and core/mumu_driver.py (fully mocked)."""
import ctypes
import subprocess
import threading
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from core.adb_driver import AdbDriver
from core.mumu_driver import MuMu12IPC


class TestAdbDriver(unittest.TestCase):
    def _make_driver(self):
        with patch('core.adb_driver.subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout='connected', stderr='')
            return AdbDriver('127.0.0.1:5555', timeout=1.0)

    def test_screenshot_timeout_kills_and_reaps_popen(self):
        drv = self._make_driver()
        fake_pipe = MagicMock()
        fake_pipe.communicate.side_effect = [
            subprocess.TimeoutExpired(cmd='adb', timeout=1.0),
            (b'', b''),
        ]
        with patch('core.adb_driver.subprocess.Popen', return_value=fake_pipe), \
             patch.object(drv, '_ensure_connection', return_value=True) as mock_reconn:
            result = drv.screenshot()

        self.assertIsNone(result)
        fake_pipe.kill.assert_called_once()
        self.assertEqual(fake_pipe.communicate.call_count, 2)
        mock_reconn.assert_called_once()

    def test_shell_timeout_retries_once_and_returns_false(self):
        drv = self._make_driver()
        with patch('core.adb_driver.subprocess.run', side_effect=subprocess.TimeoutExpired(cmd='adb', timeout=1.0)) as mock_run, \
             patch.object(drv, '_ensure_connection', return_value=True) as mock_reconn:
            ok, out = drv._run_shell('input tap 10 20')

        self.assertFalse(ok)
        self.assertEqual(out, '')
        self.assertEqual(mock_run.call_count, 2)
        mock_reconn.assert_called_once()

    def test_swipe_accepts_steps_argument(self):
        drv = self._make_driver()
        with patch.object(drv, '_run_shell', return_value=(True, '')) as mock_shell, \
             patch('core.adb_driver.time.sleep'):
            ok = drv.swipe(10, 20, 30, 40, 500, 30)
        self.assertTrue(ok)
        mock_shell.assert_called_once_with('input swipe 10 20 30 40 500')


class TestMuMuDriver(unittest.TestCase):
    def _make_mumu(self):
        m = object.__new__(MuMu12IPC)
        m._lock = threading.RLock()
        m._conn = 1
        m._display_id = 0
        m._hint_w = 100
        m._hint_h = 200
        m._buf_w = 100
        m._buf_h = 200
        m._buffer = (ctypes.c_ubyte * (100 * 200 * 4))()
        m._is_new_coord = True
        m._dll = MagicMock()
        m._manager = 'MuMuManager.exe'
        m._index = 0
        m._app_index = 0
        m._emu_root = '.'
        return m

    def test_capture_display_slices_smaller_frame_without_reshape_error(self):
        m = self._make_mumu()
        small_w, small_h = 20, 10
        big_buf = (ctypes.c_ubyte * (100 * 200 * 4))()
        # Write a known RGBA pixel at bottom-left of small frame -> top-left after flipud
        # Bottom-up RGBA (R=10, G=20, B=30, A=255) -> BGR (30, 20, 10)
        big_buf[0] = 10
        big_buf[1] = 20
        big_buf[2] = 30
        big_buf[3] = 255
        m._buffer = big_buf

        with patch.object(m, '_grab', return_value=(0, small_w, small_h, big_buf)):
            frame = m.capture_display()

        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (small_h, small_w, 3))
        # Row 0 of bottom-up buffer becomes last row after flipud
        self.assertTrue(np.array_equal(frame[small_h - 1, 0], np.array([30, 20, 10], dtype=np.uint8)))

    def test_capture_display_rejects_invalid_dimensions(self):
        m = self._make_mumu()
        with patch.object(m, '_grab', return_value=(0, 0, -5, m._buffer)):
            frame = m.capture_display()
        self.assertIsNone(frame)
        self.assertEqual(m._conn, 0)

    def test_swipe_path_aborts_on_first_error(self):
        m = self._make_mumu()
        calls = []

        def fake_touch_down(x, y):
            calls.append((x, y))
            return False

        with patch.object(m, 'touch_down', side_effect=fake_touch_down), \
             patch.object(m, 'touch_up', return_value=True) as mock_up:
            ok = m._swipe_path(0, 0, 100, 100, duration=0.01, steps=30)

        self.assertFalse(ok)
        self.assertEqual(len(calls), 1)
        mock_up.assert_not_called()

    def test_swipe_path_guards_zero_steps(self):
        m = self._make_mumu()
        with patch.object(m, 'touch_down', return_value=True), \
             patch.object(m, 'touch_up', return_value=True), \
             patch('core.mumu_driver.time.sleep'):
            self.assertTrue(m._swipe_path(0, 0, 50, 50, duration=0.01, steps=0))

    def test_tap_clamps_coordinates_and_skips_touch_up_on_down_failure(self):
        m = self._make_mumu()
        tapped = []

        def record_down(x, y):
            tapped.append((x, y))
            return True

        with patch.object(m, 'touch_down', side_effect=record_down), \
             patch.object(m, 'touch_up', return_value=True), \
             patch('core.mumu_driver.time.sleep'):
            self.assertTrue(m.tap(-50, 9999, jitter=0, sleep_time=0))
        self.assertEqual(tapped, [(0, 199)])

        with patch.object(m, 'touch_down', return_value=False), \
             patch.object(m, 'touch_up', return_value=True) as mock_up:
            self.assertFalse(m.tap(50, 50, jitter=0, sleep_time=0))
        mock_up.assert_not_called()

    def test_close_is_idempotent(self):
        m = self._make_mumu()
        m.close()
        m.close()
        m._dll.nemu_disconnect.assert_called_once_with(1)
        self.assertEqual(m._conn, 0)


if __name__ == '__main__':
    unittest.main()
