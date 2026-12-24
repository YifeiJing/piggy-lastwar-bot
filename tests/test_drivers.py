# -*- coding: utf-8 -*-
"""Regression tests for core/adb_driver.py and core/mumu_driver.py (fully mocked)."""
import ctypes
import os
import subprocess
import tempfile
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

    def test_screenshot_keyboard_interrupt_cleans_up_popen_and_pipes(self):
        drv = self._make_driver()
        fake_pipe = MagicMock()
        fake_pipe.stdout = MagicMock()
        fake_pipe.stderr = MagicMock()
        fake_pipe.communicate.side_effect = KeyboardInterrupt()
        with patch('core.adb_driver.subprocess.Popen', return_value=fake_pipe), \
             patch.object(drv, '_ensure_connection', return_value=True) as mock_reconn:
            with self.assertRaises(KeyboardInterrupt):
                drv.screenshot()

        fake_pipe.kill.assert_called_once()
        fake_pipe.wait.assert_called_once_with(timeout=2)
        fake_pipe.stdout.close.assert_called_once()
        fake_pipe.stderr.close.assert_called_once()
        mock_reconn.assert_not_called()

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

    def test_app_lifecycle_and_reconnect(self):
        drv = self._make_driver()
        with patch.object(drv, '_run_shell', return_value=(True, '')) as mock_shell, \
             patch('core.adb_driver.time.sleep'):
            self.assertTrue(drv.close_app('com.fun.lastwar.gp'))
            self.assertTrue(drv.launch_app('com.fun.lastwar.gp'))
            self.assertTrue(drv.restart_app('com.fun.lastwar.gp', delay=0))
            self.assertFalse(drv.close_app(''))
            self.assertFalse(drv.launch_app(''))
            self.assertFalse(drv.restart_app(''))
        cmds = [c.args[0] for c in mock_shell.call_args_list]
        self.assertEqual(cmds, [
            'am force-stop com.fun.lastwar.gp',
            'monkey -p com.fun.lastwar.gp -c android.intent.category.LAUNCHER 1',
            'am force-stop com.fun.lastwar.gp',
            'monkey -p com.fun.lastwar.gp -c android.intent.category.LAUNCHER 1',
        ])
        with patch.object(drv, '_ensure_connection', return_value=True) as mock_conn:
            self.assertTrue(drv.reconnect())
        mock_conn.assert_called_once()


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

    def test_capture_display_bit_exact_contiguous_writable_and_independent(self):
        rng = np.random.RandomState(2026)
        for w, h in ((23, 17), (20, 16), (5, 1)):
            m = self._make_mumu()
            raw_rgba = rng.randint(0, 256, (h, w, 4), dtype=np.uint8)
            raw_bytes = raw_rgba.tobytes()
            buf = (ctypes.c_ubyte * len(raw_bytes)).from_buffer_copy(raw_bytes)
            m._buffer = buf
            m._buf_w, m._buf_h = w, h

            with patch.object(m, '_grab', return_value=(0, w, h, buf)):
                frame = m.capture_display()

            expected = np.ascontiguousarray(np.flipud(raw_rgba[:, :, :3][:, :, ::-1]))
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape, (h, w, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertTrue(frame.flags['C_CONTIGUOUS'])
            self.assertTrue(frame.flags['WRITEABLE'])
            self.assertTrue(np.array_equal(frame, expected))

            # Mutating the underlying reusable buffer must not mutate the returned frame
            buf[0] = (buf[0] + 1) % 256
            self.assertTrue(np.array_equal(frame, expected))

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

    def test_app_lifecycle_and_reconnect(self):
        m = self._make_mumu()
        ok_proc = MagicMock(returncode=0, stdout='{"errcode": 0}', stderr='')
        with patch('core.mumu_driver.subprocess.run', return_value=ok_proc) as mock_run, \
             patch('core.mumu_driver.time.sleep'):
            self.assertTrue(m.close_app('com.fun.lastwar.gp'))
            self.assertTrue(m.launch_app('com.fun.lastwar.gp'))
            self.assertTrue(m.restart_app('com.fun.lastwar.gp', delay=0))
            self.assertFalse(m.close_app(''))
            self.assertFalse(m.launch_app(''))
            self.assertFalse(m.restart_app(''))
        invoked = [c.args[0] for c in mock_run.call_args_list]
        self.assertEqual(invoked, [
            ['MuMuManager.exe', 'control', '-v', '0', 'app', 'close', '-pkg', 'com.fun.lastwar.gp'],
            ['MuMuManager.exe', 'control', '-v', '0', 'app', 'launch', '-pkg', 'com.fun.lastwar.gp'],
            ['MuMuManager.exe', 'control', '-v', '0', 'app', 'close', '-pkg', 'com.fun.lastwar.gp'],
            ['MuMuManager.exe', 'control', '-v', '0', 'app', 'launch', '-pkg', 'com.fun.lastwar.gp'],
        ])

        with patch.object(m, '_reset_connection') as mock_reset, \
             patch.object(m, '_ensure_ready') as mock_ready:
            self.assertTrue(m.reconnect())
        mock_reset.assert_called_once()
        mock_ready.assert_called_once()

        with patch.object(m, '_reset_connection') as mock_reset, \
             patch.object(m, '_ensure_ready', side_effect=RuntimeError('down')):
            self.assertFalse(m.reconnect())
        self.assertEqual(mock_reset.call_count, 2)

    def test_mumu_back_fallback_returns_keyevent_bool_and_swipe_always_lifts(self):
        m = self._make_mumu()
        # back() returns bool(send_keyevent(4)) when _player_shell fails
        with patch.object(m, '_player_shell', return_value=False), \
             patch.object(m, 'send_keyevent', return_value=True):
            self.assertTrue(m.back())
        with patch.object(m, '_player_shell', return_value=False), \
             patch.object(m, 'send_keyevent', return_value=False):
            self.assertFalse(m.back())

        # _swipe_path calls touch_up() in finally when a mid-swipe touch_down fails
        td_results = [True, False]
        with patch.object(m, 'touch_down', side_effect=lambda *a: td_results.pop(0)), \
             patch.object(m, 'touch_up', return_value=True) as mock_up, \
             patch('core.mumu_driver.time.sleep'):
            self.assertFalse(m._swipe_path(100, 100, 300, 300, duration=0.1, steps=4, lift=True))
        mock_up.assert_called_once()

    def test_adb_tap_hold_time_and_negative_jitter_clamp(self):
        with patch.object(AdbDriver, '_ensure_connection', return_value=True):
            drv = AdbDriver('127.0.0.1:5555')
        shell_cmds = []
        with patch.object(drv, '_run_shell', side_effect=lambda *a: shell_cmds.append(a) or (True, '')):
            self.assertTrue(drv.tap(100, 200, jitter=-5, sleep_time=0, hold_time=0.025))
            self.assertTrue(drv.tap(100, 200, jitter=-3, sleep_time=0))
        self.assertEqual(shell_cmds[0], ('input swipe 100 200 100 200 25',))
        self.assertEqual(shell_cmds[1], ('input tap 100 200',))

    def test_input_text_no_backslash_escapes_for_parens_and_punctuation(self):
        m = self._make_mumu()
        ok_proc = MagicMock(returncode=0, stdout='{"errcode": 0}', stderr='')
        msg = '[TEST] Start sending daily (Saturday) VS records, 2026-12-22 01:52:00 / [1/5]'
        with patch('core.mumu_driver.subprocess.run', return_value=ok_proc) as mock_run, \
             patch('core.mumu_driver.time.sleep'):
            self.assertTrue(m.input_text(msg))
        mock_run.assert_called_once()
        cmd_list = mock_run.call_args.args[0]
        self.assertEqual(cmd_list[:4], ['MuMuManager.exe', 'sh', '-v', '0'])
        self.assertEqual(cmd_list[4], '--cmd')
        expected_encoded = (
            'input_text [TEST]%sStart%ssending%sdaily%s(Saturday)%sVS%srecords,%s'
            '2026-12-22%s01:52:00%s/%s[1/5]'
        )
        self.assertEqual(cmd_list[5], expected_encoded)
        self.assertNotIn('\\(', cmd_list[5])
        self.assertNotIn('\\)', cmd_list[5])

    def test_push_images_to_gallery_logs_shared_dir_and_scan_status(self):
        m = self._make_mumu()
        with tempfile.TemporaryDirectory() as tmp:
            shared = os.path.join(tmp, 'MuMuShared')
            src1 = os.path.join(tmp, 'shot_01.png')
            src2 = os.path.join(tmp, 'shot_02.png')
            for p in (src1, src2):
                with open(p, 'wb') as f:
                    f.write(b'fake-png')
            with patch.object(m, '_player_shell', return_value=True) as mock_sh, \
                 patch('core.mumu_driver.logger.info') as mock_info:
                pushed = m.push_images_to_gallery([src1, src2], gallery_subdir='vs_records', shared_dir=shared)
            self.assertEqual(
                pushed,
                [
                    '/sdcard/Pictures/vs_records/shot_01.png',
                    '/sdcard/Pictures/vs_records/shot_02.png',
                ],
            )
            dst1 = os.path.join(shared, 'Pictures', 'vs_records', 'shot_01.png')
            dst2 = os.path.join(shared, 'Pictures', 'vs_records', 'shot_02.png')
            self.assertTrue(os.path.isfile(dst1))
            self.assertTrue(os.path.isfile(dst2))
            self.assertGreaterEqual(os.path.getmtime(dst1) - os.path.getmtime(dst2), 1.9)
            self.assertEqual(mock_sh.call_count, 2)
            mock_info.assert_called_once()
            log_line = mock_info.call_args.args[0]
            self.assertIn('pushed=2', log_line)
            self.assertIn('media_scan_ok=2/2', log_line)
            self.assertIn('MuMuShared', log_line)

    def test_clear_gallery_dir_purges_android15_mediastore_via_adb(self):
        m = self._make_mumu()
        with tempfile.TemporaryDirectory() as tmp:
            shared = os.path.join(tmp, 'MuMuShared')
            vs_dir = os.path.join(shared, 'Pictures', 'vs_records')
            os.makedirs(vs_dir, exist_ok=True)
            stale = os.path.join(vs_dir, 'old_01.png')
            with open(stale, 'wb') as f:
                f.write(b'stale')
            fake_adb = os.path.join(tmp, 'shell', 'adb.exe')
            os.makedirs(os.path.dirname(fake_adb), exist_ok=True)
            with open(fake_adb, 'wb') as f:
                f.write(b'')
            m._emu_root = tmp

            def fake_subproc(cmd_list, **kw):
                if cmd_list[:4] == ['MuMuManager.exe', 'info', '-v', '0']:
                    return MagicMock(
                        returncode=0,
                        stdout='{"adb_host_ip": "127.0.0.1", "adb_port": 16384, "is_android_started": true}',
                        stderr='',
                    )
                if cmd_list == [fake_adb, 'connect', '127.0.0.1:16384']:
                    return MagicMock(returncode=0, stdout='connected to 127.0.0.1:16384', stderr='')
                if cmd_list[:4] == [fake_adb, '-s', '127.0.0.1:16384', 'shell'] and 'content delete' in cmd_list[4]:
                    return MagicMock(returncode=139, stdout='', stderr='Segmentation fault\n')
                if cmd_list[:4] == [fake_adb, '-s', '127.0.0.1:16384', 'shell'] and 'scan_volume' in cmd_list[4]:
                    return MagicMock(returncode=139, stdout='Result: Bundle[{}]\n', stderr='')
                return MagicMock(returncode=0, stdout='{}', stderr='')

            with patch('core.mumu_driver.subprocess.run', side_effect=fake_subproc) as mock_run, \
                 patch.object(m, '_player_shell', return_value=True) as mock_sh, \
                 patch('core.mumu_driver.logger.info') as mock_info:
                ok = m.clear_gallery_dir(gallery_subdir='vs_records', shared_dir=shared, notify_android=True)

            self.assertTrue(ok)
            self.assertEqual(os.listdir(vs_dir), [])
            sub_cmds = [c.args[0] for c in mock_run.call_args_list]
            self.assertTrue(any('content delete' in c[-1] and '/storage/emulated/0/Pictures/vs_records/%' in c[-1] for c in sub_cmds))
            self.assertTrue(any('scan_volume' in c[-1] for c in sub_cmds))
            mock_sh.assert_any_call('rm -rf /sdcard/Pictures/vs_records/*')
            mock_sh.assert_any_call(
                'am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE '
                '-d file:///sdcard/Pictures/vs_records'
            )
            mock_info.assert_called_once()
            self.assertIn('delete_ok=True', mock_info.call_args.args[0])
            self.assertIn('scan_volume_ok=True', mock_info.call_args.args[0])

    def test_input_unicode_text_uses_nemu_input_text_and_fallbacks(self):
        m = self._make_mumu()
        msg = 'VS daily (Mon) Summary:\n- Riverblue柄: 6,500,000'
        raw = msg.encode('utf-8')
        m._dll.nemu_input_text.return_value = 0
        with patch('core.mumu_driver.time.sleep'):
            self.assertTrue(m.input_text(msg))
        m._dll.nemu_input_text.assert_called_once_with(1, len(raw), raw)

        # Fallback 1: nemu_input_text fails -> MuMuManager control tool cmd
        m._dll.nemu_input_text.return_value = -1
        ok_proc = MagicMock(returncode=0, stdout='{"errcode": 0}', stderr='')
        with patch('core.mumu_driver.subprocess.run', return_value=ok_proc) as mock_run, \
             patch('core.mumu_driver.time.sleep'):
            self.assertTrue(m.input_unicode_text('玩家甲'))
        cmd_list = mock_run.call_args.args[0]
        self.assertEqual(
            cmd_list,
            ['MuMuManager.exe', 'control', '-v', '0', 'tool', 'cmd', '--cmd', 'input_text', '--text', '玩家甲'],
        )

        # Fallback 2: both DLL and tool_cmd fail -> sanitized ASCII _player_shell
        with patch.object(m, '_run_manager', return_value=False), \
             patch.object(m, '_player_shell', return_value=True) as mock_sh, \
             patch('core.mumu_driver.time.sleep'):
            self.assertTrue(m.input_unicode_text('玩家甲\nOK'))
        mock_sh.assert_called_once_with('input_text ???%sOK')

        # Disconnected handle (_conn == 0) calls _ensure_ready() under _lock before nemu_input_text
        m2 = self._make_mumu()
        m2._conn = 0
        m2._dll.nemu_input_text.return_value = 0

        def fake_ensure_ready():
            m2._conn = 7
            m2._display_id = 0

        with patch.object(m2, '_ensure_ready', side_effect=fake_ensure_ready) as mock_ready, \
             patch('core.mumu_driver.time.sleep'):
            self.assertTrue(m2.input_unicode_text('測試'))
        mock_ready.assert_called_once_with()
        raw2 = '測試'.encode('utf-8')
        m2._dll.nemu_input_text.assert_called_once_with(7, len(raw2), raw2)

    def test_run_manager_errcode_parsing_and_space_joined_error_output(self):
        m = self._make_mumu()

        # Success JSON payloads: non-dict JSON, missing/None/0/"0"/False/"" errcode
        for stdout in (
            '{"errcode": 0}',
            '{"errcode": "0"}',
            '{"errcode": false}',
            '{"errcode": ""}',
            '{"errcode": null}',
            '{"note": "errcode ok"}',
            '["errcode"]',
            '"errcode"',
        ):
            proc = MagicMock(returncode=0, stdout=stdout, stderr='')
            with patch('core.mumu_driver.subprocess.run', return_value=proc):
                self.assertTrue(m._run_manager(['sh'], 'ok-case'), stdout)

        # Failure JSON payloads: nonzero int/str or True errcode
        for stdout in (
            '{"errcode": 1}',
            '{"errcode": "1"}',
            '{"errcode": true}',
            '{"errcode": -5}',
        ):
            proc = MagicMock(returncode=0, stdout=stdout, stderr='')
            with patch('core.mumu_driver.subprocess.run', return_value=proc), \
                 patch('core.mumu_driver.logger.error'):
                self.assertFalse(m._run_manager(['sh'], 'fail-case'), stdout)

        # Non-empty stdout & stderr are joined with a space in logged error details
        fail_proc = MagicMock(returncode=1, stdout='out msg\n', stderr='err msg\n')
        with patch('core.mumu_driver.subprocess.run', return_value=fail_proc), \
             patch('core.mumu_driver.logger.error') as mock_err:
            self.assertFalse(m._run_manager(['sh'], 'join-case'))
        mock_err.assert_called_once()
        self.assertIn('out msg err msg', mock_err.call_args.args[0])

    def test_clear_gallery_dir_continues_after_locked_file_oserror(self):
        m = self._make_mumu()
        with tempfile.TemporaryDirectory() as tmp:
            shared = os.path.join(tmp, 'MuMuShared')
            vs_dir = os.path.join(shared, 'Pictures', 'vs_records')
            os.makedirs(vs_dir, exist_ok=True)
            f_a = os.path.join(vs_dir, 'a_ok.png')
            f_locked = os.path.join(vs_dir, 'b_locked.png')
            f_c = os.path.join(vs_dir, 'c_ok.png')
            for p in (f_a, f_locked, f_c):
                with open(p, 'wb') as f:
                    f.write(b'data')

            real_unlink = os.unlink

            def flaky_unlink(path):
                if os.path.basename(path) == 'b_locked.png':
                    raise PermissionError('file is locked')
                return real_unlink(path)

            with patch('core.mumu_driver.os.unlink', side_effect=flaky_unlink), \
                 patch('core.mumu_driver.logger.error') as mock_err:
                ok = m.clear_gallery_dir(gallery_subdir='vs_records', shared_dir=shared, notify_android=False)

            self.assertFalse(ok)
            self.assertFalse(os.path.exists(f_a))
            self.assertTrue(os.path.exists(f_locked))
            self.assertFalse(os.path.exists(f_c))
            mock_err.assert_called_once()


if __name__ == '__main__':
    unittest.main()
