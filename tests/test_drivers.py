# -*- coding: utf-8 -*-
"""Regression tests for core/adb_driver.py and core/mumu_driver.py (fully mocked)."""
import ctypes
import os
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from core.adb_driver import AdbDriver
from core.mumu_driver import MuMu12IPC
from core.scrcpy_driver import (
    ACTION_DOWN,
    ACTION_MOVE,
    ACTION_UP,
    KEY_ACTION_DOWN,
    KEY_ACTION_UP,
    KEYCODE_BACK,
    POINTER_ID_GENERIC_FINGER,
    TYPE_INJECT_KEYCODE,
    TYPE_INJECT_TEXT,
    TYPE_INJECT_TOUCH_EVENT,
    TYPE_SET_CLIPBOARD,
    ScrcpyDriver,
    pack_inject_text,
    pack_keycode_event,
    pack_set_clipboard,
    pack_touch_event,
)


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


class TestScrcpyDriver(unittest.TestCase):
    def _make_driver(self):
        drv = ScrcpyDriver('10.0.0.11:5555', timeout=1.0, auto_connect=False)
        drv._screen_w = 900
        drv._screen_h = 1600
        drv._control_sock = MagicMock()
        drv._stream_alive = True
        return drv

    def test_packet_builders_match_scrcpy_v2_wire_format(self):
        touch_down = pack_touch_event(ACTION_DOWN, 123, 456, 900, 1600)
        self.assertEqual(len(touch_down), 32)
        self.assertEqual(
            struct.unpack('>BBqiiHHHII', touch_down),
            (TYPE_INJECT_TOUCH_EVENT, ACTION_DOWN, POINTER_ID_GENERIC_FINGER, 123, 456, 900, 1600, 0xFFFF, 0, 0),
        )

        touch_up = pack_touch_event(ACTION_UP, 123, 456, 900, 1600)
        self.assertEqual(struct.unpack('>BBqiiHHHII', touch_up)[7], 0)

        key_pkt = pack_keycode_event(KEY_ACTION_DOWN, KEYCODE_BACK)
        self.assertEqual(len(key_pkt), 14)
        self.assertEqual(
            struct.unpack('>BBiii', key_pkt),
            (TYPE_INJECT_KEYCODE, KEY_ACTION_DOWN, KEYCODE_BACK, 0, 0),
        )

        txt_pkt = pack_inject_text('hello')
        self.assertEqual(txt_pkt, struct.pack('>BI', TYPE_INJECT_TEXT, 5) + b'hello')

        clip_pkt = pack_set_clipboard('玩家甲\nOK', paste=True, sequence=7)
        raw = '玩家甲\nOK'.encode('utf-8')
        self.assertEqual(clip_pkt, struct.pack('>Bq?I', TYPE_SET_CLIPBOARD, 7, True, len(raw)) + raw)

    def test_screenshot_returns_frame_copy_and_none_when_disconnected(self):
        drv = self._make_driver()
        frame = np.zeros((16, 9, 3), dtype=np.uint8)
        frame[0, 0] = [10, 20, 30]
        drv._latest_frame = frame
        drv._frame_ready.set()

        snap = drv.screenshot(wait_timeout=0.05)
        self.assertIsNotNone(snap)
        self.assertIsNot(snap, frame)
        self.assertTrue(np.array_equal(snap[0, 0], np.array([10, 20, 30], dtype=np.uint8)))

        drv._stream_alive = False
        self.assertIsNone(drv.screenshot(wait_timeout=0.0))

    def test_tap_clamps_coords_and_handles_down_failure(self):
        drv = self._make_driver()
        sent = []
        drv._control_sock.sendall.side_effect = lambda data: sent.append(data)

        with patch('core.scrcpy_driver.time.sleep'):
            self.assertTrue(drv.tap(-50, 9999, jitter=-3, sleep_time=0, hold_time=0.02))
        self.assertEqual(len(sent), 2)
        self.assertEqual(struct.unpack('>BBqiiHHHII', sent[0])[1:5], (ACTION_DOWN, POINTER_ID_GENERIC_FINGER, 0, 1599))
        self.assertEqual(struct.unpack('>BBqiiHHHII', sent[1])[1:5], (ACTION_UP, POINTER_ID_GENERIC_FINGER, 0, 1599))

        drv._control_sock.sendall.side_effect = OSError('broken pipe')
        with patch('core.scrcpy_driver.time.sleep'):
            self.assertFalse(drv.tap(100, 200, jitter=0, sleep_time=0))
        self.assertFalse(drv._stream_alive)

    def test_swipe_sends_down_move_up_and_always_lifts_on_error(self):
        drv = self._make_driver()
        actions = []
        drv._control_sock.sendall.side_effect = lambda data: actions.append(struct.unpack('>BBqiiHHHII', data)[1])

        with patch('core.scrcpy_driver.time.sleep'):
            self.assertTrue(drv.swipe(100, 100, 300, 500, duration_ms=100, steps=3))
        self.assertEqual(actions, [ACTION_DOWN, ACTION_MOVE, ACTION_MOVE, ACTION_MOVE, ACTION_UP])

        # Guards steps=0 -> at least 1 move step
        actions.clear()
        with patch('core.scrcpy_driver.time.sleep'):
            self.assertTrue(drv.swipe(10, 10, 20, 20, duration_ms=10, steps=0))
        self.assertEqual(actions, [ACTION_DOWN, ACTION_MOVE, ACTION_UP])

        # Mid-swipe failure still sends UP in finally
        results = [True, False]
        with patch.object(drv, 'touch_down', return_value=True), \
             patch.object(drv, 'touch_move', side_effect=lambda *a: results.pop(0)), \
             patch.object(drv, 'touch_up', return_value=True) as mock_up, \
             patch('core.scrcpy_driver.time.sleep'):
            self.assertFalse(drv.swipe(0, 0, 100, 100, duration_ms=50, steps=4))
        mock_up.assert_called_once()

    def test_press_back_and_input_text_routing(self):
        drv = self._make_driver()
        sent = []
        drv._control_sock.sendall.side_effect = lambda data: sent.append(data)

        with patch('core.scrcpy_driver.time.sleep'):
            self.assertTrue(drv.press_back())
            self.assertTrue(drv.input_text('VS Records'))
            self.assertTrue(drv.input_text('玩家甲\n第1行'))
            self.assertFalse(drv.input_text(None))
            self.assertTrue(drv.input_text(''))

        self.assertEqual(struct.unpack('>BBiii', sent[0])[:3], (TYPE_INJECT_KEYCODE, KEY_ACTION_DOWN, KEYCODE_BACK))
        self.assertEqual(struct.unpack('>BBiii', sent[1])[:3], (TYPE_INJECT_KEYCODE, KEY_ACTION_UP, KEYCODE_BACK))
        self.assertEqual(sent[2][0], TYPE_INJECT_TEXT)
        self.assertEqual(sent[3][0], TYPE_SET_CLIPBOARD)

    def test_parse_codec_header(self):
        drv = self._make_driver()
        fake_sock = MagicMock()
        fake_sock.recv.return_value = b'h264' + struct.pack('>II', 900, 1600)
        self.assertEqual(drv._parse_codec_header(fake_sock), ('h264', 900, 1600))

        fake_sock.recv.return_value = b'h265' + struct.pack('>II', 720, 1280)
        self.assertEqual(drv._parse_codec_header(fake_sock), ('hevc', 720, 1280))

    def test_app_lifecycle_close_and_gallery_push(self):
        drv = self._make_driver()
        with patch.object(drv, '_run_shell', return_value=(True, '')) as mock_sh, \
             patch('core.scrcpy_driver.time.sleep'):
            self.assertTrue(drv.close_app('com.fun.lastwar.gp'))
            self.assertTrue(drv.launch_app('com.fun.lastwar.gp'))
            self.assertTrue(drv.restart_app('com.fun.lastwar.gp', delay=0))
            self.assertFalse(drv.close_app(''))
            self.assertFalse(drv.launch_app(''))
            self.assertFalse(drv.restart_app(''))
        self.assertEqual(
            [c.args[0] for c in mock_sh.call_args_list],
            [
                'am force-stop com.fun.lastwar.gp',
                'monkey -p com.fun.lastwar.gp -c android.intent.category.LAUNCHER 1',
                'am force-stop com.fun.lastwar.gp',
                'monkey -p com.fun.lastwar.gp -c android.intent.category.LAUNCHER 1',
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            img1 = os.path.join(tmp, 'a.png')
            img2 = os.path.join(tmp, 'b.png')
            for p in (img1, img2):
                with open(p, 'wb') as f:
                    f.write(b'png')
            with patch.object(drv, '_run_shell', return_value=(True, '')) as mock_sh, \
                 patch.object(drv, '_run_adb', return_value=(True, '', '')) as mock_adb:
                pushed = drv.push_images_to_gallery([img1, img2], gallery_subdir='vs_records')
                self.assertEqual(pushed, ['/sdcard/Pictures/vs_records/a.png', '/sdcard/Pictures/vs_records/b.png'])
                self.assertEqual(mock_adb.call_count, 2)
                self.assertTrue(drv.clear_gallery_dir('vs_records'))

        # close() is idempotent
        drv._local_port = 27183
        with patch.object(drv, '_run_adb', return_value=(True, '', '')) as mock_adb:
            drv.close()
            drv.close()
        mock_adb.assert_called_once_with(['forward', '--remove', 'tcp:27183'], timeout=3.0)

    def test_build_driver_wiring_for_scrcpy(self):
        import importlib.util
        import sys

        if 'config' in sys.modules:
            patched_modules = {}
        else:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            spec = importlib.util.spec_from_file_location(
                'config', os.path.join(repo_root, 'config.example.py')
            )
            cfg_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cfg_mod)
            patched_modules = {'config': cfg_mod}

        with patch.dict(sys.modules, patched_modules):
            import main as main_mod
            import alt_main as alt_mod

            with patch('core.scrcpy_driver.ScrcpyDriver') as mock_cls:
                main_mod.build_driver({
                    'user_id': 'cloud1',
                    'driver': 'scrcpy',
                    'device_id': '10.0.0.11:5555',
                    'max_fps': 20,
                    'bit_rate': 4_000_000,
                })
                mock_cls.assert_called_once_with(
                    device_id='10.0.0.11:5555',
                    max_fps=20,
                    bit_rate=4_000_000,
                )

            with self.assertRaises(ValueError):
                main_mod.build_driver({'user_id': 'cloud1', 'driver': 'scrcpy'})

            with patch('core.scrcpy_driver.ScrcpyDriver') as mock_cls:
                alt_mod.build_alt_driver({
                    'user_id': 'alt_cloud',
                    'driver': 'scrcpy',
                    'device_id': '10.0.0.12:5555',
                    'video_codec': 'h264',
                })
                mock_cls.assert_called_once_with(
                    device_id='10.0.0.12:5555',
                    video_codec='h264',
                )

            with self.assertRaises(ValueError):
                alt_mod.build_alt_driver({'user_id': 'alt_cloud', 'driver': 'scrcpy'})


if __name__ == '__main__':
    unittest.main()
