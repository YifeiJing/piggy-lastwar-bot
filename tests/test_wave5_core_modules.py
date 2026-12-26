# -*- coding: utf-8 -*-
"""Unit tests for Wave 5a-5d extracted core modules, BaseTask primitives & logger contracts."""
from datetime import datetime, timedelta
import json
import os
import tempfile
import threading
import types
import unittest
from unittest import mock

from core.alt_schedule import (
    format_alt_stats_report_pure,
    skip_next_alt_cycle_pure,
)
from core.atomic_io import (
    PROTECTED_BUSY_PHASES,
    atomic_write_json,
    atomic_write_text,
    read_busy_phase,
    remove_file_retry,
    write_stop_flag,
    write_supervisor_busy,
)
from core.driver_factory import DriverProtocol, build_driver
from core.logger import CAPTURE_DIR, DIG_CAPTURE_DIR, ActivityLogger
from core.shield_schedule import JST
from core.telegram_iam import (
    all_authorized_chat_ids,
    can_access_user,
    get_accessible_users,
    is_chat_authorized,
    recipient_chat_ids_for_user,
)
from tasks.base_task import BaseTask


class TestWave5CoreModules(unittest.TestCase):
    def test_core_lazy_loading_preserves_adb_driver_and_excludes_mumu(self):
        import core

        self.assertIn('AdbDriver', core.__all__)
        self.assertNotIn('MuMu12IPC', core.__all__)
        self.assertIsNotNone(core.AdbDriver)
        with self.assertRaises(AttributeError):
            _ = core.NonExistentSymbol

    def test_atomic_io_permission_retry_and_busy_flags(self):
        self.assertEqual(PROTECTED_BUSY_PHASES, frozenset({'dig', 'screenshot', 'vs_capture', 'shield'}))
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, 'sub', 'data.json')
            orig_replace = os.replace
            attempts = [0]

            def flaky_replace(src, dst):
                attempts[0] += 1
                if attempts[0] < 3:
                    raise PermissionError('transient windows lock')
                return orig_replace(src, dst)

            with mock.patch('core.atomic_io.os.replace', side_effect=flaky_replace), \
                 mock.patch('core.atomic_io.time.sleep', lambda _s: None):
                atomic_write_json(target, {'k': 'v'})
            self.assertEqual(attempts[0], 3)
            with open(target, 'r', encoding='utf-8') as f:
                self.assertEqual(json.load(f), {'k': 'v'})

            busy_path = os.path.join(tmp, '.supervisor_busy')
            write_supervisor_busy(busy_path, 'shield')
            self.assertEqual(read_busy_phase(busy_path), 'shield')
            with open(busy_path, 'r', encoding='utf-8') as f:
                payload = json.load(f)
            self.assertEqual(payload['phase'], 'shield')
            self.assertIsInstance(payload['ts'], float)
            write_supervisor_busy(busy_path, None)
            self.assertFalse(os.path.exists(busy_path))
            self.assertIsNone(read_busy_phase(busy_path))

            stop_path = os.path.join(tmp, '.supervisor_stop')
            self.assertTrue(write_stop_flag(stop_path))
            with open(stop_path, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read(), 'stop\n')
            self.assertTrue(remove_file_retry(stop_path))
            self.assertFalse(os.path.exists(stop_path))

    def test_telegram_iam_empty_list_precedence_and_recipients(self):
        access = {100: 'admin', 200: ['p1'], 300: []}
        allowed = [300, 400]

        self.assertTrue(is_chat_authorized(100, access, allowed))
        self.assertTrue(is_chat_authorized(400, access, allowed))
        self.assertFalse(is_chat_authorized(999, access, allowed))

        self.assertIsNone(get_accessible_users(100, access, allowed))
        self.assertEqual(get_accessible_users(200, access, allowed), frozenset({'p1'}))
        # Empty list in chat_access MUST take precedence over legacy allowed_chats!
        self.assertEqual(get_accessible_users(300, access, allowed), frozenset())
        self.assertIsNone(get_accessible_users(400, access, allowed))

        self.assertTrue(can_access_user(200, 'p1', access, allowed))
        self.assertFalse(can_access_user(200, 'p2', access, allowed))
        self.assertFalse(can_access_user(300, 'p1', access, allowed))
        self.assertEqual(all_authorized_chat_ids(access, allowed), {100, 200, 300, 400})
        self.assertEqual(recipient_chat_ids_for_user('p1', access, allowed), [100, 200, 400])
        self.assertEqual(recipient_chat_ids_for_user('p2', access, allowed), [100, 400])

    def test_driver_factory_and_protocol(self):
        class FakeAdb:
            def __init__(self, device_id):
                self.device_id = device_id

        class FakeMuMu:
            def __init__(self, simulator_index=0, folder=None):
                self.simulator_index = simulator_index
                self.folder = folder

        d_adb = build_driver({'device_id': 'dev1'}, adb_cls=FakeAdb)
        self.assertEqual(d_adb.device_id, 'dev1')
        with self.assertRaises(KeyError):
            build_driver({}, adb_cls=FakeAdb, missing_device_id_exc=KeyError)
        with self.assertRaises(ValueError):
            build_driver({}, adb_cls=FakeAdb, missing_device_id_exc=ValueError)

        cfg = types.SimpleNamespace(MUMU_SIMULATOR_FOLDER='C:\\MuMu')
        d_mumu = build_driver(
            {'driver': 'mumu', 'simulator_index': 2},
            cfg=cfg,
            mumu_cls=FakeMuMu,
        )
        self.assertEqual((d_mumu.simulator_index, d_mumu.folder), (2, 'C:\\MuMu'))

        class ConformantDriver:
            def screenshot(self): return None
            def tap(self, x, y, *a, **kw): pass
            def swipe(self, x1, y1, x2, y2, duration_ms=300): pass
            def press_back(self): pass
            def is_app_running(self, package): return True
            def start_app(self, package): pass
            def close_app(self, package): pass
            def restart_app(self, package): pass

        self.assertIsInstance(ConformantDriver(), DriverProtocol)

    def test_pure_alt_schedule_stats_and_skip_without_alt_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = types.SimpleNamespace(
                BASE_DIR=tmp,
                ALT_LOG_DIR=os.path.join(tmp, 'logs_alt'),
                ACCOUNTS=[{'user_id': 'alt_pure', 'mode': 'alt', 'interval_hours': 2}],
            )
            now_dt = datetime(2026, 12, 22, 14, 0, 0, tzinfo=JST)
            now_ep = now_dt.timestamp()
            next_run = os.path.join(tmp, 'logs_alt', '.next_run')
            atomic_write_json(
                next_run,
                {
                    'merge_gap_seconds': 900.0,
                    'scheduled_entries': [
                        {'ts': now_ep + 1800.0, 'reason': 'Gather', 'pin': False},
                        {'ts': now_ep + 7200.0, 'reason': 'VS daily', 'pin': True},
                    ],
                },
            )
            stats_text = format_alt_stats_report_pure(cfg=cfg, now_epoch=now_ep)
            self.assertIn('Alt Stats (alt_pure)', stats_text)
            self.assertIn('Gather', stats_text)

            skip_res = skip_next_alt_cycle_pure(cfg=cfg, now_epoch=now_ep)
            self.assertEqual(skip_res['status'], 'skipped')
            self.assertIn('VS daily', skip_res['message'])

    def test_base_task_primitives_and_logger_contracts(self):
        class DummyDriver:
            def screenshot(self): return 'frame'
            def tap(self, x, y): pass

        class DummyMatcher:
            def __init__(self):
                self.color_calls = 0

            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                return (10, 20)

            def find_template_color(self, screen, path, threshold=0.82, scan_area=None):
                self.color_calls += 1
                return (30, 40)

        ev = threading.Event()
        task = BaseTask(DummyDriver(), kill_event=ev)
        task.matcher = DummyMatcher()
        self.assertTrue(task._asset('foo.png').endswith('foo.png'))
        self.assertIsNone(task.poll_template('Z:\\definitely_missing_xyz.png', require_file=True))
        self.assertEqual(task.poll_template('any.png', timeout=0.0, use_color=True), (30, 40))
        self.assertEqual(task.matcher.color_calls, 1)

        class SubNoKill:
            def __init__(self, driver):
                self.driver = driver

        sub = task._make_subtask(SubNoKill)
        self.assertIs(sub.driver, task.driver)

        # Logger CAPTURE_DIR alias & int return values
        self.assertEqual(CAPTURE_DIR, DIG_CAPTURE_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            logger = ActivityLogger(os.path.join(tmp, 'act.db'), user_id='u1')
            try:
                self.assertIsInstance(logger.log_help(), int)
                self.assertIsInstance(logger.log_dig(), int)
                self.assertIsInstance(logger.log_lucky_gift(), int)
                self.assertIsInstance(logger.log_congratulations(), int)
                self.assertIsInstance(logger.log_launch(), int)
                self.assertIsInstance(logger.log_rally('ZB'), int)
                self.assertIsInstance(logger.log_gather('Lv.10'), int)
                self.assertIsInstance(logger.log_donate('10'), int)
                self.assertIsInstance(logger.log_shield('24h'), int)
            finally:
                logger.close()


if __name__ == '__main__':
    unittest.main()
