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
    apply_alt_settings_to_account,
    format_alt_stats_report_pure,
    format_alt_status_report_pure,
    load_alt_settings,
    reconcile_alt_settings_baseline,
    set_alt_feature_enabled_pure,
    skip_next_alt_cycle_pure,
    strip_feature_from_entries,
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
        self.assertEqual(
            PROTECTED_BUSY_PHASES,
            frozenset({'dig', 'screenshot', 'vs_capture', 'dsb_capture', 'shield'}),
        )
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

    def test_alt_settings_override_schedule_sync_and_status_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Thu 2026-12-24 10:00 JST -> upcoming Thu 12:00 VS daily + DSB thu_members
            now_dt = datetime(2026, 12, 24, 10, 0, 0, tzinfo=JST)
            now_ep = now_dt.timestamp()
            thu_1200 = datetime(2026, 12, 24, 12, 0, 0, tzinfo=JST).timestamp()
            cfg = types.SimpleNamespace(
                BASE_DIR=tmp,
                ALT_LOG_DIR=os.path.join(tmp, 'logs_alt'),
                ACCOUNTS=[
                    {
                        'user_id': 'alt1',
                        'mode': 'alt',
                        'driver': 'mumu',
                        'simulator_index': 2,
                        'interval_hours': 5,
                        'gather_preference': {'squads': [2, 3], 'levels': [10, 9], 'pause_sat': True},
                        'gold_mine_pos': (115, 456),
                        'auto_shield': {'enabled': True, 'weekdays': [6], 'time': '11:04', 'priority': [24, 12]},
                        'vs_records': {'enabled': True, 'chat_name': 'VS Records'},
                        'dsb_records': {'enabled': False},
                    }
                ],
            )
            next_run = os.path.join(tmp, 'logs_alt', '.next_run')
            atomic_write_json(
                next_run,
                {
                    'merge_gap_seconds': 900.0,
                    'scheduled_entries': [
                        {'ts': thu_1200, 'reason': 'Gather + VS daily', 'pin': True},
                        {'ts': thu_1200 + 7200.0, 'reason': 'VS sat_weekly', 'pin': True},
                    ],
                },
            )

            # Initial /status alt reflects config.py values
            status_txt = format_alt_status_report_pure(cfg=cfg, now_epoch=now_ep)
            self.assertIn('Alt Settings (alt1)', status_txt)
            self.assertIn('Driver: mumu (#2) | Interval: 5h', status_txt)
            self.assertIn('Gather: squads [2, 3] | levels Lv.10→9 | pause_sat: ON', status_txt)
            self.assertIn('Auto Shield: ON', status_txt)
            self.assertIn('VS Records: ON', status_txt)
            self.assertIn('DSB Records: OFF', status_txt)
            self.assertNotIn('(override)', status_txt)

            # Range syntax [1, 12] displays highest->lowest as Lv.12→1
            cfg.ACCOUNTS[0]['gather_preference']['levels'] = [1, 12]
            status_rng = format_alt_status_report_pure(cfg=cfg, now_epoch=now_ep)
            self.assertIn('Gather: squads [2, 3] | levels Lv.12→1 | pause_sat: ON', status_rng)
            cfg.ACCOUNTS[0]['gather_preference']['levels'] = [10, 9]

            # Turn VS OFF: strips pure VS slot and unpins Gather + VS daily -> Gather (pin=False)
            res_vs_off = set_alt_feature_enabled_pure('vs', False, cfg=cfg, now_epoch=now_ep)
            self.assertEqual(res_vs_off['status'], 'updated')
            self.assertTrue(res_vs_off['changed'])
            self.assertTrue(res_vs_off['schedule_updated'])
            self.assertIn('Alt VS Records set to OFF (was ON)', res_vs_off['message'])

            with open(next_run, 'r', encoding='utf-8') as f:
                nr_after_vs_off = json.load(f)
            entries_after_vs_off = nr_after_vs_off['scheduled_entries']
            self.assertEqual(len(entries_after_vs_off), 1)
            self.assertEqual(entries_after_vs_off[0]['reason'], 'Gather')
            self.assertFalse(entries_after_vs_off[0]['pin'])

            # Turn DSB ON: adds pinned DSB thu_members at Thu 12:00 JST
            res_dsb_on = set_alt_feature_enabled_pure('dsb', True, cfg=cfg, now_epoch=now_ep)
            self.assertEqual(res_dsb_on['status'], 'updated')
            self.assertTrue(res_dsb_on['changed'])
            self.assertTrue(res_dsb_on['schedule_updated'])
            self.assertIn('Alt DSB Records set to ON (was OFF)', res_dsb_on['message'])
            self.assertIn('DSB thu_members', res_dsb_on['message'])

            with open(next_run, 'r', encoding='utf-8') as f:
                nr_after_dsb_on = json.load(f)
            reasons = [e['reason'] for e in nr_after_dsb_on['scheduled_entries']]
            self.assertTrue(any('DSB thu_members' in r for r in reasons), reasons)

            # /status alt now shows overrides
            status_after = format_alt_status_report_pure(cfg=cfg, now_epoch=now_ep)
            self.assertIn('VS Records: OFF (override)', status_after)
            self.assertIn('DSB Records: ON (override)', status_after)

            # Strip feature from combined pinned entry keeps remaining pinned feature
            stripped = strip_feature_from_entries(
                [{'ts': thu_1200, 'reason': 'VS daily + DSB thu_members', 'pin': True}],
                'vs',
            )
            self.assertEqual(stripped, [{'ts': thu_1200, 'reason': 'DSB thu_members', 'pin': True}])

            # Editing config.py flips baseline: config change wins and reconciles cleanly
            cfg.ACCOUNTS[0]['vs_records']['enabled'] = False
            reconciled = reconcile_alt_settings_baseline(cfg=cfg)
            self.assertNotIn('vs_records_enabled', reconciled)
            self.assertTrue(reconciled.get('dsb_records_enabled'))
            cfg.ACCOUNTS[0]['vs_records']['enabled'] = True
            eff = apply_alt_settings_to_account(
                cfg.ACCOUNTS[0], settings_path=os.path.join(tmp, 'logs_alt', 'alt_settings.json')
            )
            self.assertTrue(eff['vs_records']['enabled'])
            self.assertTrue(eff['dsb_records']['enabled'])

            # Disabling the only remaining pinned entry when both VS & DSB are OFF synthesizes a Cycle fallback
            cfg.ACCOUNTS[0]['vs_records']['enabled'] = False
            atomic_write_json(
                next_run,
                {
                    'merge_gap_seconds': 900.0,
                    'scheduled_entries': [
                        {'ts': thu_1200, 'reason': 'DSB thu_members', 'pin': True},
                    ],
                },
            )
            res_dsb_off = set_alt_feature_enabled_pure('dsb', False, cfg=cfg, now_epoch=now_ep)
            self.assertTrue(res_dsb_off['schedule_updated'])
            with open(next_run, 'r', encoding='utf-8') as f:
                nr_fallback = json.load(f)
            self.assertEqual(nr_fallback['scheduled_entries'][0]['reason'], 'Cycle')
            self.assertFalse(nr_fallback['scheduled_entries'][0]['pin'])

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

    def test_gather_levels_range_parsing_and_expansion(self):
        from core.gather_levels import (
            DEFAULT_GATHER_LEVELS,
            expand_gather_levels,
            extract_gather_levels,
            format_gather_level_range,
            parse_gather_level_range,
        )

        # Range inputs in either order expand highest -> lowest
        self.assertEqual(parse_gather_level_range([6, 12]), (6, 12))
        self.assertEqual(parse_gather_level_range([12, 6]), (6, 12))
        self.assertEqual(expand_gather_levels([6, 12]), [12, 11, 10, 9, 8, 7, 6])
        self.assertEqual(expand_gather_levels([12, 6]), [12, 11, 10, 9, 8, 7, 6])
        self.assertEqual(expand_gather_levels([1, 12]), list(range(12, 0, -1)))
        self.assertEqual(expand_gather_levels(10), [10])
        self.assertEqual(expand_gather_levels([10]), [10])
        self.assertEqual(expand_gather_levels([10, 10]), [10])
        self.assertEqual(expand_gather_levels('6-12'), [12, 11, 10, 9, 8, 7, 6])
        self.assertEqual(expand_gather_levels('12-6'), [12, 11, 10, 9, 8, 7, 6])
        self.assertEqual(expand_gather_levels('6,12'), [12, 11, 10, 9, 8, 7, 6])
        self.assertEqual(expand_gather_levels('6，12'), [12, 11, 10, 9, 8, 7, 6])
        self.assertEqual(expand_gather_levels('6 12'), [12, 11, 10, 9, 8, 7, 6])
        self.assertEqual(expand_gather_levels({'min_level': 6, 'max_level': 12}), [12, 11, 10, 9, 8, 7, 6])
        self.assertEqual(expand_gather_levels({'min': 8, 'max': 10}), [10, 9, 8])
        # Legacy explicit lists (ascending or descending) still expand highest -> lowest
        self.assertEqual(expand_gather_levels([12, 11, 10, 9, 8, 7, 6]), [12, 11, 10, 9, 8, 7, 6])
        self.assertEqual(expand_gather_levels([6, 7, 8, 9]), [9, 8, 7, 6])

        # Invalid inputs return None (or default)
        for bad in (None, [], [0], [16], [-1, 5], [True], [False, 10], ['bad'], '-5', 'foo', '6--12', True):
            self.assertIsNone(parse_gather_level_range(bad), bad)
            self.assertIsNone(expand_gather_levels(bad, default=None), bad)
            self.assertEqual(expand_gather_levels(bad), DEFAULT_GATHER_LEVELS, bad)

        # Dict extraction supports level_range, level, levels, and min_level/max_level
        self.assertEqual(extract_gather_levels({'levels': [6, 12]}), [12, 11, 10, 9, 8, 7, 6])
        self.assertEqual(extract_gather_levels({'level': [1, 5]}), [5, 4, 3, 2, 1])
        self.assertEqual(extract_gather_levels({'level_range': [9, 11]}), [11, 10, 9])
        self.assertEqual(extract_gather_levels({'min_level': 7, 'max_level': 9}), [9, 8, 7])
        self.assertEqual(extract_gather_levels({}), DEFAULT_GATHER_LEVELS)

        # Short formatting
        self.assertEqual(format_gather_level_range([12, 11, 10, 9, 8, 7, 6]), 'Lv.12→6')
        self.assertEqual(format_gather_level_range([10]), 'Lv.10')
        self.assertEqual(format_gather_level_range([]), '')

    def test_alt_donate_and_rmd_settings_override_baseline_and_status(self):
        from core.alt_schedule import (
            normalize_alt_donate_config,
            normalize_alt_feature_name,
            normalize_alt_rmd_setting_name,
            set_alt_donate_rmd_count_pure,
        )

        self.assertEqual(normalize_alt_feature_name('donate'), 'donate')
        self.assertEqual(normalize_alt_feature_name('donation'), 'donate')
        self.assertEqual(normalize_alt_rmd_setting_name('rmd'), 'rmd')
        self.assertEqual(normalize_alt_rmd_setting_name('rdm'), 'rmd')
        self.assertIsNone(normalize_alt_rmd_setting_name('vs'))

        self.assertEqual(
            normalize_alt_donate_config({'enabled': True, 'rdm_count': 0, 'rmd_interval': 1.2}),
            {'enabled': True, 'rmd_count': 0, 'rmd_interval': 1.2},
        )
        self.assertEqual(
            normalize_alt_donate_config(None),
            {'enabled': True, 'rmd_count': 20, 'rmd_interval': 0.8},
        )

        with tempfile.TemporaryDirectory() as tmp:
            now_ep = datetime(2026, 12, 24, 10, 0, 0, tzinfo=JST).timestamp()
            cfg = types.SimpleNamespace(
                BASE_DIR=tmp,
                ALT_LOG_DIR=os.path.join(tmp, 'logs_alt'),
                ACCOUNTS=[
                    {
                        'user_id': 'alt1',
                        'mode': 'alt',
                        'driver': 'mumu',
                        'simulator_index': 0,
                        'interval_hours': 2,
                        'donate': {'enabled': True, 'rmd_count': 15, 'rmd_interval': 0.9},
                    }
                ],
            )
            status_init = format_alt_status_report_pure(cfg=cfg, now_epoch=now_ep)
            self.assertIn('Alliance Tech Donate: ON | rmd: 15', status_init)
            self.assertNotIn('(override)', status_init)

            # Set rmd=0 via Telegram
            res_rmd0 = set_alt_donate_rmd_count_pure(0, cfg=cfg, now_epoch=now_ep)
            self.assertEqual(res_rmd0['status'], 'updated')
            self.assertEqual(res_rmd0['rmd_count'], 0)
            self.assertFalse(res_rmd0['schedule_updated'])
            self.assertIn('set to 0 (OFF) (was 15)', res_rmd0['message'])

            # Disable donate via Telegram
            res_don_off = set_alt_feature_enabled_pure('donate', False, cfg=cfg, now_epoch=now_ep)
            self.assertEqual(res_don_off['status'], 'updated')
            self.assertFalse(res_don_off['enabled'])
            self.assertFalse(res_don_off['schedule_updated'])
            self.assertIn('Alt Alliance Tech Donate set to OFF (was ON)', res_don_off['message'])

            status_after = format_alt_status_report_pure(cfg=cfg, now_epoch=now_ep)
            self.assertIn('Alliance Tech Donate: OFF (override) | rmd: OFF (0) (override)', status_after)

            eff = apply_alt_settings_to_account(
                cfg.ACCOUNTS[0], settings_path=os.path.join(tmp, 'logs_alt', 'alt_settings.json')
            )
            self.assertEqual(eff['donate'], {'enabled': False, 'rmd_count': 0, 'rmd_interval': 0.9})

            # Re-enabling rmd with None restores config value (15) and warns that donate is OFF
            res_rmd_on = set_alt_donate_rmd_count_pure(None, cfg=cfg, now_epoch=now_ep)
            self.assertEqual(res_rmd_on['rmd_count'], 15)
            self.assertIn('/set alt donate on', res_rmd_on['message'])

            # Editing config.py clears stale Telegram override on baseline reconciliation
            cfg.ACCOUNTS[0]['donate']['enabled'] = False
            reconciled = reconcile_alt_settings_baseline(cfg=cfg)
            self.assertNotIn('donate_enabled', reconciled)

    def test_audit_fixes_nan_post_base_delay_and_shield_state_mtime_cache(self):
        from core.shield_schedule import (
            DEFAULT_SHIELD_POST_BASE_DELAY,
            ShieldStateStore,
            normalize_shield_config,
        )

        # Low #8: NaN / Inf post_base_delay must fall back to default 7.0, not 0.0
        cfg_nan = normalize_shield_config({'post_base_delay': float('nan')})
        self.assertEqual(cfg_nan['post_base_delay'], DEFAULT_SHIELD_POST_BASE_DELAY)
        cfg_inf = normalize_shield_config({'post_base_delay': float('inf')})
        self.assertEqual(cfg_inf['post_base_delay'], DEFAULT_SHIELD_POST_BASE_DELAY)

        # Low #6: ShieldStateStore.load() caches by (mtime_ns, size, ino) and invalidates on save
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'shield_state.json')
            store = ShieldStateStore(state_path)
            store.mark_slot_completed('shield:2026-12-26', {'status': 'activated'})

            first = store.load()
            self.assertIn('shield:2026-12-26', first['completed_slots'])
            with mock.patch('builtins.open', side_effect=AssertionError('should hit mtime cache')):
                second = store.load()
            self.assertIn('shield:2026-12-26', second['completed_slots'])
            second['completed_slots']['mutated'] = {}
            self.assertNotIn('mutated', store.load()['completed_slots'])

            store.mark_slot_completed('shield:2026-12-27', {'status': 'activated'})
            third = store.load()
            self.assertIn('shield:2026-12-27', third['completed_slots'])

    def test_audit_fix_engine_cross_slot_cooldown_isolation(self):
        from core.engine import BotEngine
        import core.engine as engine_mod

        class StubDrv:
            def screenshot(self): return None
            def tap(self, x, y, *a, **kw): pass
            def swipe(self, *a, **kw): pass
            def press_back(self): pass
            def is_app_running(self, pkg): return True
            def start_app(self, pkg): pass
            def close_app(self, pkg): pass
            def restart_app(self, pkg): pass

        ran_keys = []

        class StubShield:
            def __init__(self, **kw): pass
            def set_notifier(self, fn): pass
            def set_photo_notifier(self, fn): pass
            def set_image_notifier(self, fn): pass
            def set_kill_event(self, ev): pass
            def run(self, slot=None):
                ran_keys.append(slot['slot_key'])
                return {'status': 'activated', 'duration_hours': 24}

        orig_cls = engine_mod.TASK_MAP['shield']
        engine_mod.TASK_MAP['shield'] = StubShield
        try:
            with tempfile.TemporaryDirectory() as tmp:
                logger = ActivityLogger(os.path.join(tmp, 'act.db'), user_id='u_cd')
                try:
                    sun_1200 = datetime(2026, 12, 27, 12, 0, 0, tzinfo=JST)
                    eng = BotEngine(
                        StubDrv(),
                        cycle_interval=0.1,
                        logger=logger,
                        user_id='u_cd',
                        enabled_tasks={'help'},
                        shield_config={'enabled': True, 'weekdays': [6, 7], 'time': '11:04'},
                        shield_state_path=os.path.join(tmp, 'sh.json'),
                        settings_path=os.path.join(tmp, 'set.json'),
                    )
                    eng._now_fn = lambda: sun_1200
                    eng._shield_fail_slot_key = 'shield:2026-12-26'
                    eng._shield_fail_attempts = 3
                    eng._shield_cooldown_until = 1e18
                    self.assertTrue(eng._run_scheduled_shield_check())
                    self.assertEqual(ran_keys, ['shield:2026-12-27'])
                finally:
                    logger.close()
        finally:
            engine_mod.TASK_MAP['shield'] = orig_cls


if __name__ == '__main__':
    unittest.main()
