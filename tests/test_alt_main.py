# -*- coding: utf-8 -*-
"""Unit tests for merged config.ACCOUNTS ('mode': 'alt'), main.py filtering,
alt_main.py, and isolated logs_alt/ + dumps_alt/ paths."""
from datetime import datetime, timedelta, timezone
import json
import logging
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

import alt_main
import config as main_config
from core.cancel import TaskKilled
import main as main_mod
from core.logger import ActivityLogger, read_recent_logs, setup_file_logging
from vision.ocr import OCREngine


class _NoOpOCREngine:
    verbose = False

    def extract_texts(self, image, scan_area=None, min_score=0.0, debug=False):
        return []

    def get_text_position(self, image, target_text, scan_area=None, min_score=0.0, debug=False, case_sensitive=True):
        return None

    def check_text_exists(self, image, target_text, scan_area=None):
        return False

    def _run_ocr(self, cropped):
        return None


_ORIG_OCR_INSTANCE = None


def setUpModule():
    global _ORIG_OCR_INSTANCE
    _ORIG_OCR_INSTANCE = OCREngine._instance
    OCREngine._instance = _NoOpOCREngine()


def tearDownModule():
    OCREngine._instance = _ORIG_OCR_INSTANCE


class _FakeDriver:
    def __init__(self, call_log, frames=None):
        self.call_log = call_log
        self.frames = list(frames) if frames is not None else [np.zeros((1600, 900, 3), dtype=np.uint8)]
        self.device_id = 'mumu:2'
        self.taps = []
        self.closed_packages = []
        self.launched_packages = []
        self.closed = False

    def screenshot(self):
        self.call_log.append('screenshot')
        if len(self.frames) > 1:
            return self.frames.pop(0)
        return self.frames[0] if self.frames else None

    def tap(self, x, y, jitter=4, sleep_time=0.4):
        self.call_log.append(('tap', int(x), int(y)))
        self.taps.append((int(x), int(y)))
        return True

    def launch_app(self, pkg):
        self.call_log.append(('launch_app', pkg))
        self.launched_packages.append(pkg)
        return True

    def close_app(self, pkg):
        self.call_log.append(('close_app', pkg))
        self.closed_packages.append(pkg)
        return True

    def reconnect(self):
        self.call_log.append('reconnect')
        return True

    def close(self):
        self.call_log.append('driver_close')
        self.closed = True


class _FakeMatcher:
    """Maps template basenames to returned coordinates."""

    def __init__(self, mapping):
        self.mapping = dict(mapping)

    def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
        name = os.path.basename(template_path)
        return self.mapping.get(name)


def _make_merged_cfg(tmp_dir, accounts=None, **overrides):
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if accounts is None:
        accounts = [
            {
                'user_id': 'main_player',
                'driver': 'mumu',
                'simulator_index': 1,
                'game_package': 'com.fun.lastwar.gp',
            },
            {
                'user_id': 'alt_test',
                'mode': 'alt',
                'driver': 'mumu',
                'simulator_index': 2,
                'game_package': 'com.fun.lastwar.gp',
                'interval_hours': 5,
                'launch_timeout': 5.0,
                'post_launch_delay': 0.0,
                'post_base_delay': 0.0,
                'post_mine_delay': 0.0,
                'post_gather_wait': 0.0,
                'gold_mine_pos': (512, 678),
                'gather_preference': {
                    'squads': [2, 4],
                    'levels': [9, 8],
                    'pause_sat': False,
                },
            },
        ]
    cfg = types.SimpleNamespace(
        ACCOUNTS=accounts,
        MUMU_SIMULATOR_FOLDER='E:\\mumu\\MuMuPlayer\\nx_main',
        SCREEN_WIDTH=900,
        SCREEN_HEIGHT=1600,
        BASE_DIR=tmp_dir,
        ASSETS_DIR=os.path.join(repo_root, 'assets'),
        LOG_DIR=os.path.join(tmp_dir, 'logs'),
        DUMP_DIR=os.path.join(tmp_dir, 'dumps'),
        CAPTURE_DIR=os.path.join(tmp_dir, 'captures'),
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class TestMergedConfigAndFiltering(unittest.TestCase):
    def test_get_alt_accounts_filters_mode_alt_and_applies_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(
                tmp,
                accounts=[
                    {'user_id': 'p1', 'driver': 'mumu', 'simulator_index': 0},
                    {'user_id': 'alt_min', 'mode': 'alt'},
                ],
            )
            alts = alt_main.get_alt_accounts(cfg)
            self.assertEqual(len(alts), 1)
            self.assertEqual(alts[0]['user_id'], 'alt_min')
            self.assertEqual(alts[0]['mode'], 'alt')
            self.assertEqual(alts[0]['simulator_index'], 2)
            self.assertEqual(alts[0]['interval_hours'], 5.0)
            self.assertEqual(alts[0]['driver'], 'mumu')
            self.assertEqual(alts[0]['game_package'], 'com.fun.lastwar.gp')
            self.assertEqual(alts[0]['post_launch_delay'], 3.0)
            self.assertEqual(alts[0]['post_base_delay'], 7.0)
            self.assertEqual(alts[0]['post_mine_delay'], 3.0)
            self.assertEqual(alts[0]['post_gather_wait'], 120.0)
            self.assertEqual(alts[0]['gather_return_buffer'], 120.0)
            self.assertEqual(alts[0]['min_schedule_delay'], 300.0)
            self.assertIsNone(alts[0]['gold_mine_pos'])

    def test_alt_paths_strictly_isolated_from_main_config(self):
        paths = alt_main.resolve_alt_paths(main_config)
        self.assertEqual(
            os.path.abspath(paths['log_dir']),
            os.path.abspath(os.path.join(main_config.BASE_DIR, 'logs_alt')),
        )
        self.assertEqual(
            os.path.abspath(paths['dump_dir']),
            os.path.abspath(os.path.join(main_config.BASE_DIR, 'dumps_alt')),
        )
        self.assertNotEqual(os.path.abspath(paths['log_dir']), os.path.abspath(main_config.LOG_DIR))
        self.assertNotEqual(os.path.abspath(paths['dump_dir']), os.path.abspath(main_config.DUMP_DIR))
        self.assertNotEqual(os.path.abspath(paths['capture_dir']), os.path.abspath(main_config.CAPTURE_DIR))
        self.assertTrue(paths['log_path'].endswith(os.path.join('logs_alt', 'alt_bot.log')))
        self.assertTrue(paths['log_db'].endswith(os.path.join('logs_alt', 'activity.db')))

    def test_main_filters_out_mode_alt_accounts(self):
        accounts = [
            {'user_id': 'main_a', 'device_id': 'fake_a'},
            {'user_id': 'alt_b', 'mode': 'alt', 'simulator_index': 2},
            {'user_id': 'main_c', 'mode': 'main', 'device_id': 'fake_c'},
        ]
        filtered = main_mod.filter_main_accounts(accounts)
        self.assertEqual([a['user_id'] for a in filtered], ['main_a', 'main_c'])

        built_uids = []

        class DummyOCR:
            def _engine(self):
                return None

        class DummyEngine:
            def __init__(self, drv, cycle_interval=3.0, user_id='', enabled_tasks=None, settings_path=None):
                self.ocr_engine = DummyOCR()
                self.user_id = user_id

            def set_notifier(self, fn):
                pass

            def set_photo_notifier(self, fn):
                pass

            def set_image_notifier(self, fn):
                pass

            def start(self):
                pass

        class DummyController:
            def __init__(self, engines, drivers, auto_start=False):
                pass

            def run(self):
                return 0

        def fake_build_driver(acc):
            built_uids.append(acc['user_id'])
            return _FakeDriver([])

        with (
            mock.patch.object(main_mod, 'setup_file_logging'),
            mock.patch.object(main_mod, 'cleanup_old_files', return_value=0),
            mock.patch.object(main_mod, 'prune_activity_db', return_value=0),
            mock.patch.object(main_mod, 'ACCOUNTS', accounts),
            mock.patch.object(main_mod, 'build_driver', side_effect=fake_build_driver),
            mock.patch.object(main_mod, 'BotEngine', DummyEngine),
            mock.patch.object(main_mod, 'TELEGRAM_BOT_TOKEN', 'dummy-token'),
            mock.patch.object(main_mod, 'TelegramController', DummyController),
            mock.patch.object(main_mod, '_shutdown'),
        ):
            rc = main_mod.main([])

        self.assertEqual(rc, 0)
        self.assertEqual(built_uids, ['main_a', 'main_c'])

    def test_build_alt_driver_supports_mumu_and_adb(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp, MUMU_SIMULATOR_FOLDER='D:\\CustomMuMu\\nx_main')
            acc_mumu = {'user_id': 'alt1', 'mode': 'alt', 'driver': 'mumu', 'simulator_index': 2}
            with mock.patch('core.mumu_driver.MuMu12IPC') as mumu_cls:
                alt_main.build_alt_driver(acc_mumu, cfg)
                mumu_cls.assert_called_once_with(
                    simulator_index=2,
                    folder='D:\\CustomMuMu\\nx_main',
                )

            acc_adb = {'user_id': 'alt1', 'mode': 'alt', 'driver': 'adb', 'device_id': '127.0.0.1:5555'}
            with mock.patch('alt_main.AdbDriver') as adb_cls:
                alt_main.build_alt_driver(acc_adb, cfg)
                adb_cls.assert_called_once_with(device_id='127.0.0.1:5555')

            with self.assertRaises(ValueError):
                alt_main.build_alt_driver({'user_id': 'alt1', 'driver': 'invalid'}, cfg)


class TestAltCycleAndFinally(unittest.TestCase):
    def test_cycle_order_launch_gather_base_mine_close_with_fallback_coord(self):
        call_log = []
        captured_gather_kwargs = {}

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = True

            def run(self, screen=None, allow_launch=True):
                call_log.append(('launch', allow_launch))
                return True

        class FakeGatherTask:
            def __init__(self, driver, gather_squads=None, gather_levels=None, on_avatar_learned=None, kill_event=None):
                captured_gather_kwargs['gather_squads'] = list(gather_squads)
                captured_gather_kwargs['gather_levels'] = gather_levels
                captured_gather_kwargs['on_avatar_learned'] = on_avatar_learned
                self.gather_squads = list(gather_squads)
                self.dispatched_squad = None
                self.last_gather_info = None
                self._calls = 0

            def run(self):
                self._calls += 1
                if self._calls > 1:
                    self.dispatched_squad = None
                    return False
                call_log.append('gather')
                self.dispatched_squad = 2
                self.last_gather_info = 'Squad 2 -> Gold Lv.9'
                avatar = np.arange(58 * 40 * 3, dtype=np.uint8).reshape((40, 58, 3))
                captured_gather_kwargs['on_avatar_learned'](2, avatar)
                return True

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            paths = alt_main.resolve_alt_paths(cfg)
            cfg.ACCOUNTS[1]['dispatch_settle_delay'] = 0.0
            cfg.ACCOUNTS[1]['gather_preference']['levels'] = [6, 12]
            driver = _FakeDriver(call_log)
            matcher = _FakeMatcher({'base_btn.png': (111, 222)})
            logger = ActivityLogger(db_path=paths['log_db'], user_id='alt_test')
            try:
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    activity_logger=logger,
                    matcher=matcher,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                )
                self.assertTrue(ok)
                self.assertEqual(captured_gather_kwargs['gather_squads'], [2, 4])
                self.assertEqual(captured_gather_kwargs['gather_levels'], [12, 11, 10, 9, 8, 7, 6])

                # Squad avatar saved strictly under logs_alt (not logs/)
                expected_avatar = os.path.join(paths['log_dir'], 'squad_alt_test_2.png')
                self.assertTrue(os.path.isfile(expected_avatar))
                self.assertFalse(os.path.exists(cfg.LOG_DIR))

                events = [r['event'] for r in logger.fetch_all()]
                self.assertEqual(events, ['launch', 'gather'])
            finally:
                logger.close()

        ordered = [
            x for x in call_log
            if x != 'screenshot' and x != ('ocr_sidebar', alt_main.ALT_MAINTENANCE_OCR_SCAN_AREA)
        ]
        self.assertEqual(
            ordered,
            [
                ('launch', True),
                'gather',
                ('tap', 111, 222),
                ('tap', 512, 678),
                ('close_app', 'com.fun.lastwar.gp'),
            ],
        )

    def test_cycle_direct_gold_mine_pos_and_missing_warning(self):
        call_log = []

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                call_log.append('launch')
                return True

        class FakeGatherTask:
            def __init__(self, driver, **kwargs):
                self.last_gather_info = None

            def run(self):
                call_log.append('gather')
                return False

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Legacy alias gold_mine_fallback_pos still works when gold_mine_pos omitted
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1].pop('gold_mine_pos', None)
            cfg.ACCOUNTS[1]['gold_mine_fallback_pos'] = (115, 530)

            driver = _FakeDriver(call_log)
            matcher = _FakeMatcher({'base_btn.png': (100, 200)})
            ok = alt_main.run_cycle(
                driver=driver,
                cfg=cfg,
                matcher=matcher,
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=FakeGatherTask,
            )
            self.assertTrue(ok)
            self.assertEqual(driver.taps, [(100, 200), (115, 530)])
            self.assertEqual(driver.closed_packages, ['com.fun.lastwar.gp'])

            # 2. Missing gold_mine_pos logs warning, skips mine tap, still closes app
            cfg2 = _make_merged_cfg(tmp)
            cfg2.ACCOUNTS[1]['gold_mine_pos'] = None
            driver2 = _FakeDriver([])
            with mock.patch('builtins.print') as print_mock:
                ok2 = alt_main.run_cycle(
                    driver=driver2,
                    cfg=cfg2,
                    matcher=matcher,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                )
            self.assertTrue(ok2)
            self.assertEqual(driver2.taps, [(100, 200)])
            self.assertEqual(driver2.closed_packages, ['com.fun.lastwar.gp'])
            self.assertTrue(
                any('No gold_mine_pos configured' in str(c) for c in print_mock.call_args_list)
            )

    def test_resolve_alt_account_supports_unified_tasks_gather(self):
        acc = alt_main.resolve_alt_account({
            'user_id': 'alt_unified',
            'mode': 'alt',
            'tasks': {
                'gather': {
                    'squads': [1, 2, 3, 4],
                    'levels': [10, 9, 8],
                    'pause_sat': True,
                },
            },
        })
        self.assertEqual(acc['gather_preference']['squads'], [1, 2, 3, 4])
        self.assertEqual(acc['gather_preference']['levels'], [10, 9, 8])
        self.assertTrue(acc['gather_preference']['pause_sat'])

    def test_cycle_uses_default_7s_base_and_3s_mine_wait_timings(self):
        call_log = []

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class FakeGatherTask:
            def __init__(self, driver, **kwargs):
                pass

            def run(self):
                return True

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
            cfg.ACCOUNTS[1].pop('post_base_delay', None)
            cfg.ACCOUNTS[1].pop('post_mine_delay', None)
            driver = _FakeDriver(call_log)
            matcher = _FakeMatcher({'base_btn.png': (100, 200)})
            sleeps = []

            def fake_sleep(sec, stop_event=None, sleep_fn=None):
                sleeps.append(sec)
                call_log.append(('sleep', sec))
                return False

            with mock.patch.object(alt_main, '_interruptible_sleep', side_effect=fake_sleep):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=matcher,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                )
            self.assertTrue(ok)
            self.assertEqual(sleeps, [7.0, 3.0])
            ordered = [
            x for x in call_log
            if x != 'screenshot' and x != ('ocr_sidebar', alt_main.ALT_MAINTENANCE_OCR_SCAN_AREA)
        ]
            self.assertEqual(
                ordered,
                [
                    ('tap', 100, 200),
                    ('sleep', 7.0),
                    ('tap', 512, 678),
                    ('sleep', 3.0),
                    ('close_app', 'com.fun.lastwar.gp'),
                ],
            )

    def test_cycle_uses_default_3s_post_launch_delay_and_interruptible_abort(self):
        call_log = []

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = True

            def run(self, screen=None, allow_launch=True):
                call_log.append('launch')
                return True

        class FakeGatherTask:
            def __init__(self, driver, **kwargs):
                pass

            def run(self):
                call_log.append('gather')
                return False

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
            cfg.ACCOUNTS[1].pop('post_launch_delay', None)
            driver = _FakeDriver(call_log)
            matcher = _FakeMatcher({'base_btn.png': (100, 200)})
            sleeps = []

            def fake_sleep(sec, stop_event=None, sleep_fn=None):
                sleeps.append(sec)
                call_log.append(('sleep', sec))
                return False

            with mock.patch.object(alt_main, '_interruptible_sleep', side_effect=fake_sleep):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=matcher,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                )
            self.assertTrue(ok)
            self.assertEqual(sleeps, [3.0])
            ordered = [
            x for x in call_log
            if x != 'screenshot' and x != ('ocr_sidebar', alt_main.ALT_MAINTENANCE_OCR_SCAN_AREA)
        ]
            self.assertEqual(
                ordered,
                [
                    'launch',
                    ('sleep', 3.0),
                    'gather',
                    ('tap', 100, 200),
                    ('tap', 512, 678),
                    ('close_app', 'com.fun.lastwar.gp'),
                ],
            )

            # Interrupted during post_launch_delay -> skips gather/base/mine and still closes app
            stop_ev = threading.Event()
            drv2 = _FakeDriver([])
            with mock.patch.object(
                alt_main,
                '_interruptible_sleep',
                side_effect=lambda sec, stop_event=None, sleep_fn=None: True,
            ):
                ok2 = alt_main.run_cycle(
                    driver=drv2,
                    cfg=cfg,
                    stop_event=stop_ev,
                    matcher=matcher,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                )
            self.assertFalse(ok2)
            self.assertEqual(drv2.taps, [])
            self.assertEqual(drv2.closed_packages, ['com.fun.lastwar.gp'])

    def test_cycle_fallback_direct_launch_app_when_launcher_icon_missing(self):
        call_log = []

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False
                self._calls = 0

            def run(self, screen=None, allow_launch=True):
                call_log.append('launch_task_run')
                return False

            def is_on_launcher(self, img):
                return False

            def _is_game_ready(self, img):
                self._calls += 1
                return self._calls >= 1

        class FakeGatherTask:
            def __init__(self, driver, **kwargs):
                pass

            def run(self):
                call_log.append('gather')
                return True

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
            cfg.ACCOUNTS[1]['gold_mine_pos'] = (400, 500)
            driver = _FakeDriver(call_log)
            matcher = _FakeMatcher({'base_btn.png': (10, 20)})
            ok = alt_main.run_cycle(
                driver=driver,
                cfg=cfg,
                matcher=matcher,
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=FakeGatherTask,
            )
            self.assertTrue(ok)

        self.assertEqual(driver.launched_packages, ['com.fun.lastwar.gp'])
        self.assertIn(('close_app', 'com.fun.lastwar.gp'), call_log)

    def test_cycle_dispatches_all_idle_configured_squads_and_shrinks_available_squads(self):
        seen_available = []
        seen_gather_squads = []
        sleeps = []

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class MultiGatherTask:
            def __init__(self, driver, gather_squads=None, gather_levels=None, on_avatar_learned=None, kill_event=None):
                self.gather_squads = list(gather_squads)
                self.dispatched_squad = None
                self.last_gather_info = None

            def run(self, available_squads=None):
                seen_available.append(list(available_squads))
                seen_gather_squads.append(list(self.gather_squads))
                sid = available_squads[0]
                self.dispatched_squad = sid
                self.last_gather_info = f'Squad {sid} -> Gold Lv.10'
                return True

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [1, 2, 3, 4]
            paths = alt_main.resolve_alt_paths(cfg)
            driver = _FakeDriver([])
            matcher = _FakeMatcher({'base_btn.png': (100, 200)})
            logger = ActivityLogger(db_path=paths['log_db'], user_id='alt_test')
            try:
                with mock.patch.object(
                    alt_main,
                    '_interruptible_sleep',
                    side_effect=lambda sec, stop_event=None, sleep_fn=None: sleeps.append(sec) or False,
                ):
                    ok = alt_main.run_cycle(
                        driver=driver,
                        cfg=cfg,
                        activity_logger=logger,
                        matcher=matcher,
                        launch_task_cls=FakeLaunchTask,
                        gather_task_cls=MultiGatherTask,
                    )
                self.assertTrue(ok)
                self.assertEqual(
                    seen_available,
                    [[1, 2, 3, 4], [2, 3, 4], [3, 4], [4]],
                )
                self.assertEqual(seen_gather_squads, seen_available)
                self.assertEqual(sleeps, [1.0, 1.0, 1.0])
                records = [r for r in logger.fetch_all() if r['event'] == 'gather']
                self.assertEqual(
                    [r['info'] for r in records],
                    [
                        'Squad 1 -> Gold Lv.10',
                        'Squad 2 -> Gold Lv.10',
                        'Squad 3 -> Gold Lv.10',
                        'Squad 4 -> Gold Lv.10',
                    ],
                )
            finally:
                logger.close()

    def test_cycle_stops_gather_early_on_false_and_skips_empty_squads(self):
        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        seen_calls = []

        class PartialGatherTask:
            def __init__(self, driver, gather_squads=None, **kwargs):
                self.gather_squads = list(gather_squads)
                self.dispatched_squad = None
                self.last_gather_info = None

            def run(self, available_squads=None):
                seen_calls.append(list(available_squads))
                if len(seen_calls) <= 2:
                    sid = available_squads[0]
                    self.dispatched_squad = sid
                    self.last_gather_info = f'Squad {sid} -> Gold Lv.9'
                    return True
                self.dispatched_squad = None
                return False

        with tempfile.TemporaryDirectory() as tmp:
            # Part 1: Stops early when run() returns False after 2 squads
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [1, 2, 3, 4]
            cfg.ACCOUNTS[1]['dispatch_settle_delay'] = 0.0
            paths = alt_main.resolve_alt_paths(cfg)
            driver = _FakeDriver([])
            matcher = _FakeMatcher({'base_btn.png': (100, 200)})
            logger = ActivityLogger(db_path=paths['log_db'], user_id='alt_test')
            try:
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    activity_logger=logger,
                    matcher=matcher,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=PartialGatherTask,
                )
                self.assertTrue(ok)
                self.assertEqual(seen_calls, [[1, 2, 3, 4], [2, 3, 4], [3, 4]])
                self.assertEqual(
                    [r['info'] for r in logger.fetch_all()],
                    ['Squad 1 -> Gold Lv.9', 'Squad 2 -> Gold Lv.9'],
                )
                self.assertEqual(driver.taps, [(100, 200), (512, 678)])
                self.assertEqual(driver.closed_packages, ['com.fun.lastwar.gp'])
            finally:
                logger.close()

            # Part 2: Empty squads list skips GatherGoldTask completely
            seen_calls.clear()
            cfg2 = _make_merged_cfg(tmp)
            cfg2.ACCOUNTS[1]['gather_preference']['squads'] = []
            driver2 = _FakeDriver([])

            class NeverCalledGatherTask:
                def __init__(self, *args, **kwargs):
                    raise AssertionError('GatherGoldTask should not be instantiated when squads is empty')

            ok2 = alt_main.run_cycle(
                driver=driver2,
                cfg=cfg2,
                matcher=matcher,
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=NeverCalledGatherTask,
            )
            self.assertTrue(ok2)
            self.assertEqual(driver2.taps, [(100, 200), (512, 678)])
            self.assertEqual(driver2.closed_packages, ['com.fun.lastwar.gp'])

    def test_cycle_pause_sat_window_and_legacy_fallback(self):
        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        gather_calls = []

        class TrackingGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None
                self.last_gather_info = None

            def run(self, available_squads=None):
                gather_calls.append(list(available_squads))
                self.dispatched_squad = available_squads[0]
                return True

        sat_1059 = datetime(2026, 12, 19, 10, 59)  # Saturday 10:59
        sat_1100 = datetime(2026, 12, 19, 11, 0)   # Saturday 11:00
        sat_1200 = datetime(2026, 12, 19, 12, 0)   # Saturday 12:00
        sun_1059 = datetime(2026, 12, 20, 10, 59)  # Sunday 10:59
        sun_1100 = datetime(2026, 12, 20, 11, 0)   # Sunday 11:00

        with tempfile.TemporaryDirectory() as tmp:
            matcher = _FakeMatcher({'base_btn.png': (100, 200)})

            # 1. pause_sat=True at Sat 11:00 and Sun 10:59 -> skips gather, still taps base/mine & closes
            for dt in (sat_1100, sun_1059):
                gather_calls.clear()
                cfg = _make_merged_cfg(tmp)
                cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
                cfg.ACCOUNTS[1]['gather_preference']['pause_sat'] = True
                driver = _FakeDriver([])
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=matcher,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=TrackingGatherTask,
                    now_fn=lambda d=dt: d,
                )
                self.assertTrue(ok)
                self.assertEqual(gather_calls, [], f"Expected gather skipped at {dt}")
                self.assertEqual(driver.taps, [(100, 200), (512, 678)])
                self.assertEqual(driver.closed_packages, ['com.fun.lastwar.gp'])

            # 2. pause_sat=True at Sat 10:59 and Sun 11:00 -> runs gather normally
            for dt in (sat_1059, sun_1100):
                gather_calls.clear()
                cfg = _make_merged_cfg(tmp)
                cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
                cfg.ACCOUNTS[1]['gather_preference']['pause_sat'] = True
                driver = _FakeDriver([])
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=matcher,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=TrackingGatherTask,
                    now_fn=lambda d=dt: d,
                )
                self.assertTrue(ok)
                self.assertEqual(gather_calls, [[2]], f"Expected gather to run at {dt}")

            # 3. pause_sat=False at Sat 12:00 -> runs gather normally (and overrides legacy pause_gather_sat)
            gather_calls.clear()
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
            cfg.ACCOUNTS[1]['gather_preference']['pause_sat'] = False
            cfg.ACCOUNTS[1]['pause_gather_sat'] = True
            driver = _FakeDriver([])
            ok = alt_main.run_cycle(
                driver=driver,
                cfg=cfg,
                matcher=matcher,
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=TrackingGatherTask,
                now_fn=lambda: sat_1200,
            )
            self.assertTrue(ok)
            self.assertEqual(gather_calls, [[2]])

            # 4. Legacy pause_gather_sat=True used when pause_sat omitted from gather_preference
            gather_calls.clear()
            cfg2 = _make_merged_cfg(tmp)
            cfg2.ACCOUNTS[1]['gather_preference'].pop('pause_sat', None)
            cfg2.ACCOUNTS[1]['pause_gather_sat'] = True
            driver2 = _FakeDriver([])
            ok2 = alt_main.run_cycle(
                driver=driver2,
                cfg=cfg2,
                matcher=matcher,
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=TrackingGatherTask,
                now_fn=lambda: sat_1200,
            )
            self.assertTrue(ok2)
            self.assertEqual(gather_calls, [])
            self.assertEqual(driver2.taps, [(100, 200), (512, 678)])
            self.assertEqual(driver2.closed_packages, ['com.fun.lastwar.gp'])

    def test_cycle_base_relocated_popup_shares_coords_returns_world_and_gathers(self):
        call_log = []
        f_reloc = np.full((1600, 900, 3), 10, dtype=np.uint8)
        f_ack = np.full((1600, 900, 3), 20, dtype=np.uint8)
        f_base = np.full((1600, 900, 3), 30, dtype=np.uint8)
        f_chat_world = np.full((1600, 900, 3), 40, dtype=np.uint8)
        f_chat_list = np.full((1600, 900, 3), 50, dtype=np.uint8)
        f_chat_dm = np.full((1600, 900, 3), 60, dtype=np.uint8)
        f_chat_plus = np.full((1600, 900, 3), 70, dtype=np.uint8)
        f_chat_confirm = np.full((1600, 900, 3), 80, dtype=np.uint8)
        f_world = np.full((1600, 900, 3), 90, dtype=np.uint8)

        frames = [
            f_reloc,        # initial screenshot
            f_reloc,        # reloc check after launch
            f_ack,          # after tapping confirm -> green 我知道了 dialog
            f_base,         # after tapping 我知道了 -> base view
            f_base,         # check if chat already open before tapping chat bar
            f_chat_world,   # after tapping chat bar -> OCR finds 私聊
            f_chat_list,    # after tapping 私聊 -> OCR finds Olivia小明
            f_chat_dm,      # after tapping Olivia小明 -> template finds chat_plus_btn
            f_chat_plus,    # after tapping chat_plus_btn -> template finds chat_share_location_btn
            f_chat_confirm, # after tapping chat_share_location_btn -> template finds chat_send_confirm_btn
            f_chat_dm,      # _return_to_world_map attempt 1 -> go_back_btn
            f_base,         # _return_to_world_map attempt 2 -> world_btn
            f_world,        # _tap_base_and_gold_mine -> base_btn
        ]

        class ScriptedMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if screen is f_reloc and name == 'base_relocated_popup.png':
                    return (450, 715)
                if screen is f_base and name == 'world_btn.png':
                    return (806, 1529)
                if screen is f_chat_dm and name == 'chat_plus_btn.png':
                    return (815, 1484)
                if screen is f_chat_plus and name == 'chat_share_location_btn.png':
                    return (144, 1457)
                if screen is f_chat_confirm and name == 'chat_send_confirm_btn.png':
                    return (598, 889)
                if screen is f_chat_dm and name == 'go_back_btn.png':
                    return (85, 1484)
                if screen is f_world and name == 'base_btn.png':
                    return (100, 200)
                return None

        class ScriptedOCR:
            def _run_ocr(self, cropped):
                # Match on whole/cropped frames based on pixel fill value
                val = int(cropped[0, 0, 0])
                if val == 20:
                    # cropped inside scan_area=(250, 950, 650, 1300)
                    return types.SimpleNamespace(txts=['我知道了'], boxes=[[[116, 191], [273, 191], [273, 243], [116, 243]]])
                if val == 40:
                    # cropped inside CHAT_TOP_TAB_AREA (off_y=115)
                    return types.SimpleNamespace(txts=['私聊'], boxes=[[[698, 17], [800, 17], [800, 78], [698, 78]]])
                if val == 50:
                    # cropped inside CHAT_PRIVATE_LIST_AREA (off_x=150, off_y=300)
                    return types.SimpleNamespace(txts=['(DGET)Olivia小明'], boxes=[[[23, 47], [306, 47], [306, 99], [23, 99]]])
                return types.SimpleNamespace(txts=[], boxes=[])

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                call_log.append('launch')
                return True

        class FakeGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None
                self.last_gather_info = None

            def run(self, available_squads=None):
                call_log.append('gather')
                self.dispatched_squad = available_squads[0]
                return True

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
            cfg.ACCOUNTS[1]['relocate_notify_target'] = 'Olivia小明'
            driver = _FakeDriver(call_log, frames=frames)
            with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=ScriptedMatcher(),
                    ocr_engine=ScriptedOCR(),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                )
            self.assertTrue(ok)

        ordered = [
            x for x in call_log
            if x != 'screenshot' and x != ('ocr_sidebar', alt_main.ALT_MAINTENANCE_OCR_SCAN_AREA)
        ]
        self.assertEqual(
            ordered,
            [
                ('tap', 449, 888),     # 确定 on base relocated popup
                ('tap', 444, 1167),    # 我知道了 secondary dialog
                ('tap', 400, 1500),    # open chat bar
                ('tap', 749, 162),     # OCR 私聊 tab
                ('tap', 314, 373),     # OCR Olivia小明
                ('tap', 815, 1484),    # chat_plus_btn.png
                ('tap', 144, 1457),    # chat_share_location_btn.png
                ('tap', 598, 889),     # chat_send_confirm_btn.png
                ('tap', 85, 1484),     # go_back_btn.png
                ('tap', 806, 1529),    # world_btn.png -> switch to World Map
                'gather',              # GatherGoldTask
                ('tap', 100, 200),     # base_btn.png
                ('tap', 512, 678),     # gold_mine_pos
                ('close_app', 'com.fun.lastwar.gp'),
            ],
        )

    def test_launch_and_wait_ready_detects_base_relocated_popup_immediately(self):
        f_launcher = np.full((1600, 900, 3), 1, dtype=np.uint8)
        f_reloc = np.full((1600, 900, 3), 2, dtype=np.uint8)
        assets_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets')

        class PopupOnlyMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                if screen is f_reloc and os.path.basename(template_path) == 'base_relocated_popup.png':
                    return (450, 715)
                return None

        # Case 1: Popup already on initial frame -> immediate True without running launcher
        drv1 = _FakeDriver([], frames=[f_reloc])
        ok1 = alt_main._launch_and_wait_ready(
            driver=drv1,
            screen=f_reloc,
            game_package='com.fun.lastwar.gp',
            launch_timeout=5.0,
            assets_dir=assets_dir,
            matcher=PopupOnlyMatcher(),
            stop_event=None,
            launch_task_cls=lambda *a, **kw: (_ for _ in ()).throw(AssertionError('Should return ready immediately')),
        )
        self.assertTrue(ok1)

        # Case 2: Direct launch_app poll loop sees base_relocated_popup -> breaks out immediately
        class NotOnLauncherTask:
            def __init__(self, driver, launch_timeout=5.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return False

            def is_on_launcher(self, img):
                return False

            def _is_game_ready(self, img):
                return False  # darkened world_btn didn't match

        drv2 = _FakeDriver([], frames=[f_reloc])
        ok2 = alt_main._launch_and_wait_ready(
            driver=drv2,
            screen=f_launcher,
            game_package='com.fun.lastwar.gp',
            launch_timeout=5.0,
            assets_dir=assets_dir,
            matcher=PopupOnlyMatcher(),
            stop_event=None,
            launch_task_cls=NotOnLauncherTask,
        )
        self.assertTrue(ok2)
        self.assertEqual(drv2.launched_packages, ['com.fun.lastwar.gp'])

    def test_normal_cycle_without_relocated_popup_skips_ocr_and_relocation(self):
        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class FakeGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None

            def run(self, available_squads=None):
                return False

        class ForbidOCR:
            def _run_ocr(self, *a, **kw):
                raise AssertionError('OCR must not run when base_relocated_popup is absent')

            def get_text_position(self, *a, **kw):
                raise AssertionError('OCR must not run when base_relocated_popup is absent')

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['relocate_notify_target'] = 'Olivia小明'
            driver = _FakeDriver([])
            ok = alt_main.run_cycle(
                driver=driver,
                cfg=cfg,
                matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                ocr_engine=ForbidOCR(),
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=FakeGatherTask,
            )
            self.assertTrue(ok)
            self.assertEqual(driver.taps, [(100, 200), (512, 678)])
            self.assertEqual(driver.closed_packages, ['com.fun.lastwar.gp'])

    def test_cycle_force_share_location_without_popup_skips_confirm_and_shares_coords(self):
        call_log = []
        f_world = np.full((1600, 900, 3), 90, dtype=np.uint8)
        f_chat_world = np.full((1600, 900, 3), 40, dtype=np.uint8)
        f_chat_list = np.full((1600, 900, 3), 50, dtype=np.uint8)
        f_chat_dm = np.full((1600, 900, 3), 60, dtype=np.uint8)
        f_chat_plus = np.full((1600, 900, 3), 70, dtype=np.uint8)
        f_chat_confirm = np.full((1600, 900, 3), 80, dtype=np.uint8)

        frames = [
            f_world,        # initial screenshot
            f_world,        # reloc check (absent) -> force_share_location triggers
            f_world,        # check if chat already open before tapping chat bar
            f_chat_world,   # after tapping chat bar -> OCR finds 私聊
            f_chat_list,    # after tapping 私聊 -> OCR finds Olivia小明
            f_chat_dm,      # after tapping Olivia小明 -> chat_plus_btn
            f_chat_plus,    # after tapping chat_plus_btn -> chat_share_location_btn
            f_chat_confirm, # after tapping chat_share_location_btn -> chat_send_confirm_btn
            f_chat_dm,      # _return_to_world_map -> go_back_btn
            f_world,        # _return_to_world_map -> base_btn (already World Map)
            f_world,        # _tap_base_and_gold_mine -> base_btn
        ]

        class ScriptedMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if screen is f_chat_dm and name == 'chat_plus_btn.png':
                    return (815, 1484)
                if screen is f_chat_plus and name == 'chat_share_location_btn.png':
                    return (144, 1457)
                if screen is f_chat_confirm and name == 'chat_send_confirm_btn.png':
                    return (598, 889)
                if screen is f_chat_dm and name == 'go_back_btn.png':
                    return (85, 1484)
                if screen is f_world and name == 'base_btn.png':
                    return (100, 200)
                return None

        class ScriptedOCR:
            def _run_ocr(self, cropped):
                val = int(cropped[0, 0, 0])
                if val == 40:
                    return types.SimpleNamespace(txts=['私聊'], boxes=[[[698, 17], [800, 17], [800, 78], [698, 78]]])
                if val == 50:
                    return types.SimpleNamespace(txts=['(DGET)Olivia小明'], boxes=[[[23, 47], [306, 47], [306, 99], [23, 99]]])
                return types.SimpleNamespace(txts=[], boxes=[])

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class FakeGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None

            def run(self, available_squads=None):
                call_log.append('gather')
                return False

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
            cfg.ACCOUNTS[1]['relocate_notify_target'] = 'Olivia小明'
            driver = _FakeDriver(call_log, frames=frames)
            with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=ScriptedMatcher(),
                    ocr_engine=ScriptedOCR(),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                    force_share_location=True,
                )
            self.assertTrue(ok)

        ordered = [
            x for x in call_log
            if x != 'screenshot' and x != ('ocr_sidebar', alt_main.ALT_MAINTENANCE_OCR_SCAN_AREA)
        ]
        self.assertNotIn(('tap', 449, 888), ordered)
        self.assertEqual(
            ordered,
            [
                ('tap', 400, 1500),
                ('tap', 749, 162),
                ('tap', 314, 373),
                ('tap', 815, 1484),
                ('tap', 144, 1457),
                ('tap', 598, 889),
                ('tap', 85, 1484),
                'gather',
                ('tap', 100, 200),
                ('tap', 512, 678),
                ('close_app', 'com.fun.lastwar.gp'),
            ],
        )

    def test_finally_always_closes_app_when_gather_raises(self):
        call_log = []

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class ExplodingGatherTask:
            def __init__(self, driver, **kwargs):
                pass

            def run(self):
                raise RuntimeError('simulated gather crash')

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            driver = _FakeDriver(call_log)
            ok = alt_main.run_cycle(
                driver=driver,
                cfg=cfg,
                matcher=_FakeMatcher({}),
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=ExplodingGatherTask,
            )
            self.assertFalse(ok)
            self.assertEqual(driver.closed_packages, ['com.fun.lastwar.gp'])

    def test_tap_base_and_gold_mine_presses_back_to_unwind_unrecognized_overlay(self):
        """When base_btn/world_btn are occluded and ExitStuckStateTask returns False,
        _tap_base_and_gold_mine falls back to press_back() before giving up."""
        call_log = []
        f_overlay = np.full((1600, 900, 3), 10, dtype=np.uint8)
        f_world = np.full((1600, 900, 3), 20, dtype=np.uint8)

        class BackDriver(_FakeDriver):
            def __init__(self, log, screens):
                super().__init__(log)
                self._screens = list(screens)

            def screenshot(self):
                self.call_log.append('screenshot')
                return self._screens.pop(0) if self._screens else f_world

            def press_back(self):
                self.call_log.append('press_back')

        class NoopStuckTask:
            def __init__(self, driver, kill_event=None):
                pass

            def run(self, screen=None):
                call_log.append('stuck_noop')
                return False

        class ScriptedMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if screen is f_world and name == 'base_btn.png':
                    return (802, 1530)
                return None

        driver = BackDriver(call_log, screens=[f_overlay, f_world])
        acc = {
            'post_base_delay': 0.0,
            'post_mine_delay': 0.0,
            'gold_mine_pos': (115, 456),
        }
        with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False):
            ok = alt_main._tap_base_and_gold_mine(
                driver=driver,
                acc=acc,
                assets_dir=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets'),
                matcher=ScriptedMatcher(),
                stop_event=None,
                stuck_task_cls=NoopStuckTask,
            )
        self.assertTrue(ok)
        self.assertEqual(
            [x for x in call_log if x != 'screenshot'],
            ['stuck_noop', 'press_back', ('tap', 802, 1530), ('tap', 115, 456)],
        )


class TestAltLoopAndLogging(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr

    def tearDown(self):
        sys.stdout = self._orig_stdout
        sys.stderr = self._orig_stderr
        for name in ('piggy_bot.file', 'mumu_ipc'):
            lg = logging.getLogger(name)
            for h in list(lg.handlers):
                lg.removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass
        self._tmp.cleanup()

    def test_interval_loop_immediate_first_cycle_error_survival_and_5h_sleep(self):
        cfg = _make_merged_cfg(self._tmp.name)
        driver = _FakeDriver([])
        stop_ev = threading.Event()
        sleep_calls = []
        cycle_calls = []

        def fake_cycle(driver, cfg, account=None, activity_logger=None, stop_event=None):
            cycle_calls.append(len(cycle_calls) + 1)
            if len(cycle_calls) == 1:
                raise RuntimeError('transient cycle exception')
            return True

        def fake_sleep(sec):
            sleep_calls.append(sec)
            if len(sleep_calls) >= 2:
                stop_ev.set()

        rc = alt_main.run_loop(
            driver=driver,
            cfg=cfg,
            stop_event=stop_ev,
            sleep_fn=fake_sleep,
            cycle_fn=fake_cycle,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(cycle_calls, [1, 2])
        self.assertEqual(len(sleep_calls), 2)
        self.assertAlmostEqual(sleep_calls[0], 18000.0, delta=0.5)
        self.assertAlmostEqual(sleep_calls[1], 18000.0, delta=0.5)

    def test_interruptible_sleep_exits_immediately_with_code_0(self):
        cfg = _make_merged_cfg(self._tmp.name)
        driver = _FakeDriver([])
        stop_ev = threading.Event()
        cycles_run = []

        def fake_cycle(driver, cfg, account=None, activity_logger=None, stop_event=None):
            cycles_run.append(1)
            t = threading.Timer(0.05, stop_ev.set)
            t.daemon = True
            t.start()
            return True

        t0 = time.monotonic()
        rc = alt_main.run_loop(
            driver=driver,
            cfg=cfg,
            stop_event=stop_ev,
            cycle_fn=fake_cycle,
        )
        elapsed = time.monotonic() - t0
        self.assertEqual(rc, 0)
        self.assertEqual(len(cycles_run), 1)
        self.assertLess(elapsed, 2.0)

    def test_main_exits_0_when_no_alt_accounts_configured(self):
        cfg = _make_merged_cfg(
            self._tmp.name,
            accounts=[{'user_id': 'main_only', 'driver': 'mumu', 'simulator_index': 0}],
        )
        called = []
        rc = alt_main.main(cfg=cfg, driver_builder=lambda acc, c: called.append(acc))
        self.assertEqual(rc, 0)
        self.assertEqual(called, [])

    def test_main_uses_separated_logs_dir_and_returns_1_on_driver_init_error(self):
        cfg = _make_merged_cfg(self._tmp.name)
        paths = alt_main.resolve_alt_paths(cfg)

        def failing_builder(acc, c):
            raise RuntimeError('emulator offline')

        rc = alt_main.main(cfg=cfg, driver_builder=failing_builder)
        self.assertEqual(rc, 1)
        self.assertTrue(os.path.isfile(paths['log_path']))
        self.assertFalse(os.path.exists(cfg.LOG_DIR))
        sys.stdout.flush()
        log_text = read_recent_logs(lines=20, log_path=paths['log_path'])
        self.assertIn('Failed to initialize alt bot', log_text)

    def test_main_only_starts_alt_accounts_creates_alt_db_and_closes_driver(self):
        cfg = _make_merged_cfg(self._tmp.name)
        paths = alt_main.resolve_alt_paths(cfg)
        built_uids = []
        driver = _FakeDriver([])
        stop_ev = threading.Event()
        stop_ev.set()

        def fake_builder(acc, c):
            built_uids.append(acc['user_id'])
            return driver

        rc = alt_main.main(
            cfg=cfg,
            driver_builder=fake_builder,
            stop_event=stop_ev,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(built_uids, ['alt_test'])
        self.assertTrue(driver.closed)
        self.assertTrue(os.path.isfile(paths['log_path']))
        self.assertTrue(os.path.isfile(paths['log_db']))
        self.assertTrue(os.path.isdir(paths['dump_dir']))
        self.assertFalse(os.path.exists(cfg.LOG_DIR))
        self.assertFalse(os.path.exists(cfg.DUMP_DIR))

    def test_setup_file_logging_supports_log_dir_and_filename_params(self):
        alt_dir = os.path.join(self._tmp.name, 'logs_alt')
        resolved = setup_file_logging(log_dir=alt_dir, filename='alt_bot.log')
        self.assertEqual(resolved, os.path.join(alt_dir, 'alt_bot.log'))
        print('alt_logger_param_test')
        sys.stdout.flush()
        content = read_recent_logs(lines=10, log_path=resolved)
        self.assertIn('alt_logger_param_test', content)

    def test_parse_args_and_run_loop_force_share_only_on_first_cycle(self):
        self.assertFalse(alt_main.parse_args([]).share_location)
        self.assertTrue(alt_main.parse_args(['--share-location']).share_location)

        cfg = _make_merged_cfg(self._tmp.name)
        driver = _FakeDriver([])
        stop_ev = threading.Event()
        seen_force = []

        def fake_cycle(
            driver,
            cfg,
            account=None,
            activity_logger=None,
            stop_event=None,
            force_share_location=False,
        ):
            seen_force.append(force_share_location)
            return True

        sleeps = []

        def fake_sleep(sec):
            sleeps.append(sec)
            if len(sleeps) >= 2:
                stop_ev.set()

        rc = alt_main.run_loop(
            driver=driver,
            cfg=cfg,
            stop_event=stop_ev,
            sleep_fn=fake_sleep,
            cycle_fn=fake_cycle,
            force_share_first_cycle=True,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(seen_force, [True, False])

        # Verify main(['--share-location'], ...) forwards force_share_first_cycle=True
        with mock.patch.object(alt_main, 'run_loop', return_value=0) as loop_mock:
            rc_main = alt_main.main(
                ['--share-location'],
                cfg=cfg,
                driver_builder=lambda acc, c: _FakeDriver([]),
            )
        self.assertEqual(rc_main, 0)
        self.assertTrue(loop_mock.call_args.kwargs['force_share_first_cycle'])


class TestAltTelegramReporting(unittest.TestCase):
    def test_resolve_telegram_report_chats_matches_iam_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(
                tmp,
                TELEGRAM_CHAT_ACCESS={
                    101: 'admin',
                    202: ['alt_test', 'other'],
                    303: ['other_only'],
                },
                TELEGRAM_ALLOWED_CHATS=[404, 303, 202, 101],
            )
            chats = alt_main._resolve_telegram_report_chats(cfg, 'alt_test')
            self.assertEqual(chats, [101, 202, 404])
            self.assertEqual(
                alt_main._resolve_telegram_report_chats(cfg, 'other_only'),
                [101, 303, 404],
            )

    def test_send_telegram_report_skips_when_token_or_chats_missing(self):
        called = []

        def fake_urlopen(req, timeout=None):
            called.append(req)
            return None

        with tempfile.TemporaryDirectory() as tmp:
            cfg_no_token = _make_merged_cfg(tmp, TELEGRAM_BOT_TOKEN='', TELEGRAM_ALLOWED_CHATS=[111])
            self.assertEqual(
                alt_main.send_telegram_report('hello', cfg=cfg_no_token, user_id='alt_test', urlopen_fn=fake_urlopen),
                0,
            )

            cfg_no_chats = _make_merged_cfg(
                tmp,
                TELEGRAM_BOT_TOKEN='123:ABC',
                TELEGRAM_CHAT_ACCESS={999: ['other']},
                TELEGRAM_ALLOWED_CHATS=[999],
            )
            self.assertEqual(
                alt_main.send_telegram_report('hello', cfg=cfg_no_chats, user_id='alt_test', urlopen_fn=fake_urlopen),
                0,
            )
        self.assertEqual(called, [])

    def test_send_telegram_report_posts_json_and_swallows_network_errors(self):
        requests_seen = []

        class _DummyResp:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        def fake_urlopen(req, timeout=None):
            requests_seen.append((req.full_url, req.get_method(), req.get_header('Content-type'), req.data, timeout))
            body = json.loads(req.data.decode('utf-8'))
            if body['chat_id'] == 101:
                raise OSError('simulated network timeout')
            return _DummyResp()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(
                tmp,
                TELEGRAM_BOT_TOKEN='999:SECRET',
                TELEGRAM_CHAT_ACCESS={101: 'admin', 202: ['alt_test']},
                TELEGRAM_ALLOWED_CHATS=[],
            )
            sent = alt_main.send_telegram_report(
                'cycle finished', cfg=cfg, user_id='alt_test', urlopen_fn=fake_urlopen
            )

        self.assertEqual(sent, 1)
        self.assertEqual(len(requests_seen), 2)
        self.assertEqual(requests_seen[0][0], 'https://api.telegram.org/bot999:SECRET/sendMessage')
        self.assertEqual(requests_seen[0][1], 'POST')
        self.assertEqual(requests_seen[0][2], 'application/json')
        self.assertEqual(requests_seen[0][4], 10)
        self.assertEqual(
            json.loads(requests_seen[0][3].decode('utf-8')),
            {'chat_id': 101, 'text': 'cycle finished'},
        )
        self.assertEqual(
            json.loads(requests_seen[1][3].decode('utf-8')),
            {'chat_id': 202, 'text': 'cycle finished'},
        )

    def test_run_cycle_sends_report_after_close_on_success_and_error_and_skips_on_kill(self):
        call_log = []
        reports = []

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                call_log.append('launch_home')
                return True

        class FakeGatherTask:
            def __init__(self, driver, gather_squads=None, gather_levels=None, **kwargs):
                self.gather_squads = list(gather_squads or [])
                self.dispatched_squad = None
                self.last_gather_info = None
                self.last_badge_diag = {}

            def run(self, available_squads=None):
                if available_squads and 2 in available_squads:
                    self.dispatched_squad = 2
                    self.last_gather_info = 'S2 Lv9 (300, 400)'
                    self.last_badge_diag = {2: (True, False)}
                    call_log.append('gather')
                    return True
                self.last_badge_diag = {4: (False, True)}
                return False

        def record_report(text):
            call_log.append('report')
            reports.append(text)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            driver = _FakeDriver(call_log)
            ok = alt_main.run_cycle(
                driver=driver,
                cfg=cfg,
                matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=FakeGatherTask,
                report_fn=record_report,
            )
        self.assertTrue(ok)
        self.assertEqual(len(reports), 1)
        self.assertLess(
            call_log.index(('close_app', 'com.fun.lastwar.gp')),
            call_log.index('report'),
        )
        self.assertIn('[AltBot: alt_test] Cycle Completed', reports[0])
        self.assertIn('Launch / Home: OK', reports[0])
        self.assertIn('Gather (1): S2 Lv9 (300, 400)', reports[0])
        self.assertIn('Gather Timers: none', reports[0])
        self.assertIn('Base Gold Mine: Tapped (512, 678)', reports[0])
        self.assertIn('App Closed: Yes', reports[0])
        self.assertIn('\nDuration: ', reports[0])
        self.assertIn('\nSchedule: ', reports[0])
        self.assertNotIn('\nNext: ', reports[0])

        # Error case: report still sent after close_app
        err_reports = []
        err_log = []

        class ExplodingGatherTask:
            def __init__(self, driver, **kwargs):
                pass

            def run(self, **kwargs):
                raise RuntimeError('gather exploded')

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            driver = _FakeDriver(err_log)
            ok_err = alt_main.run_cycle(
                driver=driver,
                cfg=cfg,
                matcher=_FakeMatcher({}),
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=ExplodingGatherTask,
                report_fn=lambda msg: (err_log.append('report'), err_reports.append(msg)),
            )
        self.assertFalse(ok_err)
        self.assertEqual(len(err_reports), 1)
        self.assertLess(
            err_log.index(('close_app', 'com.fun.lastwar.gp')),
            err_log.index('report'),
        )
        self.assertIn('[AltBot: alt_test] Cycle Failed', err_reports[0])
        self.assertIn('App Closed: Yes', err_reports[0])
        self.assertIn('Error: gather exploded', err_reports[0])

        # TaskKilled case: report is skipped
        kill_reports = []

        class KilledGatherTask:
            def __init__(self, driver, **kwargs):
                pass

            def run(self, **kwargs):
                raise TaskKilled('stop requested')

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            driver = _FakeDriver([])
            ok_kill = alt_main.run_cycle(
                driver=driver,
                cfg=cfg,
                matcher=_FakeMatcher({}),
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=KilledGatherTask,
                report_fn=kill_reports.append,
            )
        self.assertFalse(ok_kill)
        self.assertEqual(driver.closed_packages, ['com.fun.lastwar.gp'])
        self.assertEqual(kill_reports, [])

        # Report delivery error must not crash run_cycle
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            driver = _FakeDriver([])

            def failing_report(msg):
                raise RuntimeError('telegram down')

            ok_report_err = alt_main.run_cycle(
                driver=driver,
                cfg=cfg,
                matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=FakeGatherTask,
                report_fn=failing_report,
            )
        self.assertTrue(ok_report_err)


class TestAltDynamicRescheduling(unittest.TestCase):
    def test_extract_durations_seconds_formats_and_sub_minute_clamping(self):
        texts = [
            '採集中 02:12:05',
            '2h14m',
            '1h 05m 30s',
            '45:30',
            '00:45',       # < 60s -> clamped up to 60s (1 minute)
            '0m40s',       # < 60s -> clamped up to 60s (1 minute)
            '00:00:00',    # 0s -> ignored
            '15m',
            '01:10:00 03:00:00',
        ]
        vals = alt_main.extract_durations_seconds(texts)
        self.assertEqual(
            vals,
            [
                7925.0,   # 02:12:05
                8040.0,   # 2h14m
                3930.0,   # 1h 05m 30s
                2730.0,   # 45:30
                60.0,     # 00:45 clamped to 1m
                60.0,     # 0m40s clamped to 1m
                900.0,    # 15m
                4200.0,   # 01:10:00
                10800.0,  # 03:00:00
            ],
        )
        self.assertEqual(alt_main.parse_duration_seconds('2h 12m'), 7920.0)
        self.assertEqual(alt_main.parse_duration_seconds('01:02:03'), 3723.0)
        self.assertIsNone(alt_main.parse_duration_seconds('no timer here'))

    def test_compute_next_schedule_delay_bounds_and_fallback(self):
        # 1. min(Xi) + 120s < configInterval (5h = 18000s) -> min(Xi) + 120s
        delay, min_xi = alt_main.compute_next_schedule_delay(
            [12000.0, 7920.0], interval_hours=5.0
        )
        self.assertEqual(min_xi, 7920.0)
        self.assertEqual(delay, 8040.0)

        # 2. min(Xi) + 120s > configInterval -> clamped to configInterval
        delay, min_xi = alt_main.compute_next_schedule_delay(
            [21600.0], interval_hours=5.0
        )
        self.assertEqual(min_xi, 21600.0)
        self.assertEqual(delay, 18000.0)

        # 3. Empty Xi -> fallback to configInterval
        delay, min_xi = alt_main.compute_next_schedule_delay([], interval_hours=5.0)
        self.assertIsNone(min_xi)
        self.assertEqual(delay, 18000.0)

        # 4. Safety floor (300s) prevents rapid restart loops
        delay, min_xi = alt_main.compute_next_schedule_delay([60.0], interval_hours=5.0)
        self.assertEqual(min_xi, 60.0)
        self.assertEqual(delay, 300.0)

        # 5. If configInterval itself < floor, respect configInterval
        delay, min_xi = alt_main.compute_next_schedule_delay([60.0], interval_hours=0.05)
        self.assertEqual(delay, 180.0)

    def test_scan_sidebar_gather_remaining_avatar_and_fallback_roi(self):
        screen = np.zeros((1600, 900, 3), dtype=np.uint8)

        class FakeAvatarMatcher:
            def find_template_img(self, img, tmpl, threshold=0.8, scan_area=None):
                return (55, 420)

            def find_template(self, img, path, threshold=0.8, scan_area=None):
                return None

        class FakeOCR:
            def __init__(self, responses):
                self.responses = list(responses)
                self.areas = []

            def extract_texts(self, img, scan_area=None):
                self.areas.append(scan_area)
                return self.responses.pop(0) if self.responses else []

        # Learned avatar exists on disk -> read_sidebar_status_and_remaining scans row ROI
        with tempfile.TemporaryDirectory() as tmp:
            avatar_path = os.path.join(tmp, 'squad_alt_test_2.png')
            import cv2
            cv2.imwrite(avatar_path, np.full((40, 58, 3), 120, dtype=np.uint8))
            ocr1 = FakeOCR([['採集中', '02:12:00']])
            xis = alt_main._scan_sidebar_gather_remaining(
                screen=screen,
                ocr_engine=ocr1,
                alt_log_dir=tmp,
                user_id='alt_test',
                matcher=FakeAvatarMatcher(),
                expected_count=1,
            )
            self.assertEqual(xis, [7920.0])
            self.assertEqual(ocr1.areas, [(95, 378, 255, 468)])

        # Fallback when no avatars matched -> scans SIDEBAR_TIMER_SCAN_AREA
        # Sub-60s timer (00:25) is clamped up to 60s (1 minute).
        with tempfile.TemporaryDirectory() as tmp:
            ocr2 = FakeOCR([['採集中 03:00:00', '02:12:00', '00:25']])
            xis2 = alt_main._scan_sidebar_gather_remaining(
                screen=screen,
                ocr_engine=ocr2,
                alt_log_dir=tmp,
                user_id='alt_test',
                matcher=_FakeMatcher({}),
            )
            self.assertEqual(xis2, [10800.0, 7920.0, 60.0])
            self.assertEqual(ocr2.areas, [alt_main.SIDEBAR_TIMER_SCAN_AREA])

    def test_per_squad_schedule_queue_preserves_all_and_15min_select(self):
        # 1. Per-squad delays: sub-60s clamped to 60s + 120s buffer -> floor 300s;
        #    other squads keep their own buffered delays sorted ascending.
        delays = alt_main.compute_squad_schedule_delays(
            [10752.0, 4.0, 7046.0, 24.0],
            interval_hours=5.0,
            gather_return_buffer=120.0,
            min_schedule_delay=300.0,
        )
        self.assertEqual(delays, [300.0, 300.0, 7166.0, 10872.0])

        # Empty Xi falls back to configured interval
        self.assertEqual(
            alt_main.compute_squad_schedule_delays([], interval_hours=3.0),
            [10800.0],
        )

        # 2. Recording preserves ALL distinct future timestamps (no 15m merge on write);
        #    only past timestamps and <1s duplicates are dropped.
        now = 1000.0
        recorded = alt_main.merge_scheduled_runs(
            existing_runs=[900.0, 2000.0, 5000.0],
            new_runs=[1300.0, 1300.0, 2600.0, 5500.0, 7000.0],
            now_epoch=now,
        )
        self.assertEqual(recorded, [1300.0, 2000.0, 2600.0, 5000.0, 5500.0, 7000.0])

        # 3. Anchor-based 15-minute (900s) merge rule:
        #    [1300, 2000 (+700s < 900s), 2600 (+1300s >= 900s)] -> selects 2000 (NOT chained to 2600!)
        self.assertEqual(alt_main.select_next_run_timestamp(recorded), 2000.0)
        #    Exact user example: 0:01 (60s), 0:13 (780s), 0:26 (1560s) -> 780s, then 1560s
        self.assertEqual(alt_main.select_next_run_timestamp([60.0, 780.0, 1560.0]), 780.0)
        self.assertEqual(alt_main.select_next_run_timestamp([1560.0]), 1560.0)

        # 4. update_schedule_file writes post-merge launch timestamps to scheduled_runs,
        #    and run_at/delay_seconds reflect the 15-minute merged launch slot.
        with tempfile.TemporaryDirectory() as tmp:
            sched_path = os.path.join(tmp, '.next_run')
            q1 = alt_main.update_schedule_file(
                sched_path,
                [1300.0, 1900.0, 8166.0, 11872.0],
                now_epoch_fn=lambda: 1000.0,
            )
            self.assertEqual(q1, [1900.0, 8166.0, 11872.0])
            with open(sched_path, 'r', encoding='utf-8') as f:
                data1 = json.load(f)
            self.assertEqual(data1['scheduled_runs'], [1900.0, 8166.0, 11872.0])
            self.assertEqual(data1['run_at'], 1900.0)
            self.assertAlmostEqual(data1['delay_seconds'], 900.0)

            # Next run at t=1905: if timers were NOT scanned (e.g. launch failed),
            # existing future slots are preserved and merged with fallback (8166 + 8220 -> 8220).
            q2 = alt_main.update_schedule_file(
                sched_path,
                [8220.0, 15000.0],
                now_epoch_fn=lambda: 1905.0,
                replace_existing=False,
            )
            self.assertEqual(q2, [8220.0, 11872.0, 15000.0])

            # When a live sidebar scan succeeds (replace_existing=True), stale slots from
            # manual recalls/changes (like 8166 and 11872) are deleted and replaced cleanly.
            q2_live = alt_main.update_schedule_file(
                sched_path,
                [8220.0, 15000.0],
                now_epoch_fn=lambda: 1905.0,
                replace_existing=True,
            )
            self.assertEqual(q2_live, [8220.0, 15000.0])

            # 5. Restarting alt_main prunes expired entries while keeping future ones
            removed, remaining = alt_main.prune_expired_schedule_file(
                sched_path,
                now_epoch_fn=lambda: 12000.0,
            )
            self.assertEqual(removed, 1)
            self.assertEqual(remaining, [15000.0])
            with open(sched_path, 'r', encoding='utf-8') as f:
                data3 = json.load(f)
            self.assertEqual(data3['scheduled_runs'], [15000.0])

            # If all entries are expired on restart, file is removed
            removed2, remaining2 = alt_main.prune_expired_schedule_file(
                sched_path,
                now_epoch_fn=lambda: 20000.0,
            )
            self.assertEqual(removed2, 1)
            self.assertEqual(remaining2, [])
            self.assertFalse(os.path.exists(sched_path))

    def test_cycle_order_gather_wait_ocr_base_mine_close_and_report_with_xi(self):
        call_log = []
        reports = []
        sleep_waits = []
        schedule_out = {}

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                call_log.append('launch')
                return True

        class FakeGatherTask:
            def __init__(self, driver, gather_squads=None, gather_levels=None, **kwargs):
                self.gather_squads = list(gather_squads or [])
                self.dispatched_squad = None
                self.last_gather_info = None
                self.last_badge_diag = {}

            def run(self, available_squads=None):
                if available_squads and 2 in available_squads:
                    self.dispatched_squad = 2
                    self.last_gather_info = 'S2 Lv9 (300, 400)'
                    self.last_badge_diag = {2: (True, False)}
                    call_log.append('gather')
                    return True
                self.last_badge_diag = {4: (False, True)}
                return False

        class FakeSidebarOCR:
            def extract_texts(self, img, scan_area=None):
                call_log.append(('ocr_sidebar', scan_area))
                return ['採集中', '02:12:00', '04:00:00']

        def fake_interruptible_sleep(sec, stop_event=None, sleep_fn=None):
            call_log.append(('sleep', sec))
            sleep_waits.append(sec)
            return False

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['dispatch_settle_delay'] = 0.0
            cfg.ACCOUNTS[1].pop('post_gather_wait', None)  # Use default 120.0s
            driver = _FakeDriver(call_log)
            with mock.patch.object(alt_main, '_interruptible_sleep', side_effect=fake_interruptible_sleep):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    ocr_engine=FakeSidebarOCR(),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                    report_fn=lambda msg: (call_log.append('report'), reports.append(msg)),
                    schedule_out=schedule_out,
                )

        self.assertTrue(ok)
        self.assertIn(120.0, sleep_waits)
        self.assertEqual(schedule_out['gather_remaining_seconds'], [7920.0, 14400.0])
        self.assertEqual(schedule_out['min_remaining_seconds'], 7920.0)
        self.assertEqual(schedule_out['next_delay'], 8040.0)  # 2h 12m + 2m = 2h 14m

        ordered = [
            x for x in call_log
            if x != 'screenshot' and x != ('ocr_sidebar', alt_main.ALT_MAINTENANCE_OCR_SCAN_AREA)
        ]
        self.assertEqual(
            ordered,
            [
                'launch',
                ('ocr_sidebar', alt_main.SIDEBAR_TIMER_SCAN_AREA),
                'gather',
                ('sleep', 120.0),
                ('ocr_sidebar', alt_main.SIDEBAR_TIMER_SCAN_AREA),
                ('tap', 100, 200),
                ('tap', 512, 678),
                ('close_app', 'com.fun.lastwar.gp'),
                'report',
            ],
        )
        self.assertEqual(len(reports), 1)
        self.assertIn('Gather Timers: 2h 12m, 4h 0m (min=2h 12m)', reports[0])
        self.assertIn('\nSchedule: ', reports[0])
        self.assertNotIn('\nNext: ', reports[0])
        self.assertNotIn('(min Xi=', reports[0])

    def test_saturday_pause_skips_post_gather_wait_and_uses_config_interval(self):
        call_log = []
        schedule_out = {}

        class FakeLaunchTask:
            def __init__(self, driver, **kwargs):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class ExplodingOCR:
            def extract_texts(self, *a, **kw):
                raise AssertionError('Sidebar OCR should not run on Saturday gather pause')

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1].pop('post_gather_wait', None)
            cfg.ACCOUNTS[1]['gather_preference']['pause_sat'] = True
            sat_evening = datetime(2026, 4, 18, 15, 0)  # Saturday 15:00 -> paused
            driver = _FakeDriver(call_log)
            with mock.patch.object(alt_main, '_interruptible_sleep', side_effect=AssertionError('must not sleep')):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    ocr_engine=ExplodingOCR(),
                    launch_task_cls=FakeLaunchTask,
                    now_fn=lambda: sat_evening,
                    schedule_out=schedule_out,
                )
        self.assertTrue(ok)
        self.assertEqual(schedule_out['next_delay'], 18000.0)
        self.assertEqual(schedule_out['gather_remaining_seconds'], [])

    def test_supervised_mode_writes_next_run_and_exits_44_while_standalone_sleeps(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            paths = alt_main.resolve_alt_paths(cfg)
            driver = _FakeDriver([])

            def fake_cycle(
                driver,
                cfg,
                account=None,
                activity_logger=None,
                stop_event=None,
                schedule_out=None,
            ):
                if schedule_out is not None:
                    schedule_out['next_delay'] = 8040.0
                return True

            # 1. Supervised via BOT_SUPERVISED=1 -> writes logs_alt/.next_run and returns 44
            sleep_calls = []
            with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}):
                rc_sup = alt_main.run_loop(
                    driver=driver,
                    cfg=cfg,
                    sleep_fn=sleep_calls.append,
                    cycle_fn=fake_cycle,
                    clock_fn=lambda: 50.0,
                    now_epoch_fn=lambda: 1000.0,
                )
            self.assertEqual(rc_sup, alt_main.EXIT_ALT_RESCHEDULE)
            self.assertEqual(rc_sup, 44)
            self.assertEqual(sleep_calls, [])
            self.assertTrue(os.path.isfile(paths['next_run_path']))
            with open(paths['next_run_path'], 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.assertAlmostEqual(data['delay_seconds'], 8040.0)
            self.assertAlmostEqual(data['run_at'], 9040.0)

            # 2. Supervised stop_event set -> clean exit 0 (not 44)
            stop_ev = threading.Event()

            def stopping_cycle(driver, cfg, account=None, activity_logger=None, stop_event=None, schedule_out=None):
                stop_event.set()
                if schedule_out is not None:
                    schedule_out['next_delay'] = 1234.0
                return False

            rc_stop = alt_main.run_loop(
                driver=driver,
                cfg=cfg,
                stop_event=stop_ev,
                cycle_fn=stopping_cycle,
                supervised=True,
            )
            self.assertEqual(rc_stop, 0)

            # 3. Standalone mode (BOT_SUPERVISED unset) -> sleeps dynamic delay in-process
            standalone_sleeps = []
            stop_ev2 = threading.Event()

            def fake_sleep(sec):
                standalone_sleeps.append(sec)
                stop_ev2.set()

            env_no_sup = {k: v for k, v in os.environ.items() if k != 'BOT_SUPERVISED'}
            with mock.patch.dict(os.environ, env_no_sup, clear=True):
                rc_standalone = alt_main.run_loop(
                    driver=driver,
                    cfg=cfg,
                    stop_event=stop_ev2,
                    sleep_fn=fake_sleep,
                    cycle_fn=fake_cycle,
                )
            self.assertEqual(rc_standalone, 0)
            self.assertEqual(len(standalone_sleeps), 1)
            self.assertAlmostEqual(standalone_sleeps[0], 8040.0, delta=0.5)

    def test_scan_sidebar_diagnostics_supplement_merge_dedup_and_cap(self):
        import contextlib
        import io
        import cv2

        screen = np.full((1600, 900, 3), 20, dtype=np.uint8)
        # Distinct patch placed only inside SIDEBAR_SQUAD_SCAN_AREA for S3 below threshold testing
        patch = np.arange(40 * 58 * 3, dtype=np.uint8).reshape((40, 58, 3))
        screen[500:540, 30:88] = patch

        class PartialMatcher:
            def __init__(self, skip_y=None):
                self.skip_y = skip_y

            def find_template_img(self, img, tmpl, threshold=0.8, scan_area=None):
                marker = int(tmpl[0, 0, 0])
                # Map distinct templates by marker value 1..4 -> distinct y positions
                y_map = {10: 380, 20: 450, 30: 520, 40: 590}
                if marker == self.skip_y:
                    return None
                y = y_map.get(marker)
                return (55, y) if y is not None else None

            def find_template(self, img, path, threshold=0.8, scan_area=None):
                return None

        class ScriptedOCR:
            def __init__(self, by_area, roi_texts):
                self.by_area = dict(by_area)
                self.roi_texts = list(roi_texts)
                self.areas = []

            def extract_texts(self, img, scan_area=None):
                self.areas.append(scan_area)
                if scan_area == alt_main.SIDEBAR_TIMER_SCAN_AREA:
                    if self.roi_texts and isinstance(self.roi_texts[0], list):
                        return list(self.roi_texts.pop(0))
                    return list(self.roi_texts)
                return list(self.by_area.get(scan_area, []))

        with tempfile.TemporaryDirectory() as tmp:
            for sid, marker in ((1, 10), (2, 20), (3, 30), (4, 40)):
                img_t = np.full((40, 58, 3), marker, dtype=np.uint8)
                img_t[10:30, 10:48] = (marker * 3) % 255
                cv2.imwrite(os.path.join(tmp, f'squad_alt_test_{sid}.png'), img_t)

            # 1. S3 misses (3 avatars found < expected_count=4) -> ROI supplements 4th, dedups ±90s, caps at 4
            row_map = {
                (95, 338, 255, 428): ['采集 03:19:00'],
                (95, 408, 255, 498): ['采集 04:05:00'],
                (95, 548, 255, 638): ['采集 03:26:00'],
            }
            roi_texts = ['03:19:20', '04:05:10', '03:25:45', '02:50:00', '05:00:00']
            ocr1 = ScriptedOCR(row_map, roi_texts)
            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                xis1 = alt_main._scan_sidebar_gather_remaining(
                    screen=screen,
                    ocr_engine=ocr1,
                    alt_log_dir=tmp,
                    user_id='alt_test',
                    matcher=PartialMatcher(skip_y=30),
                    expected_count=4,
                )
            logs1 = buf1.getvalue()
            # 3 avatars + 1 non-duplicate ROI timer (02:50:00 = 10200s); 05:00:00 capped
            self.assertEqual(xis1, [11940.0, 14700.0, 12360.0, 10200.0])
            self.assertIn(alt_main.SIDEBAR_TIMER_SCAN_AREA, ocr1.areas)
            self.assertIn('Xi scan sq1: template=yes score=', logs1)
            self.assertIn('Xi scan sq3: template=yes score=', logs1)
            self.assertIn('pos=None -> skipped', logs1)
            self.assertIn("Xi ROI (90, 300, 270, 820) raw OCR=['03:19:20'", logs1)
            self.assertIn('Xi from avatars=3, from ROI=1, expected=4', logs1)

            # 2. All 4 avatars match -> ROI supplement is NOT called
            row_map_full = dict(row_map)
            row_map_full[(95, 478, 255, 568)] = ['采集 02:50:00']
            ocr2 = ScriptedOCR(row_map_full, roi_texts)
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                xis2 = alt_main._scan_sidebar_gather_remaining(
                    screen=screen,
                    ocr_engine=ocr2,
                    alt_log_dir=tmp,
                    user_id='alt_test',
                    matcher=PartialMatcher(skip_y=None),
                    expected_count=4,
                )
            logs2 = buf2.getvalue()
            self.assertEqual(xis2, [11940.0, 14700.0, 10200.0, 12360.0])
            self.assertNotIn(alt_main.SIDEBAR_TIMER_SCAN_AREA, ocr2.areas)
            self.assertIn('Xi from avatars=4, from ROI=0, expected=4', logs2)

    def test_run_cycle_expected_count_from_dispatched_plus_busy_and_fallback(self):
        import contextlib
        import io
        import cv2

        class FakeLaunchTask:
            def __init__(self, driver, **kwargs):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class PartialBusyGatherTask:
            def __init__(self, driver, gather_squads=None, gather_levels=None, **kwargs):
                self.dispatched_squad = None
                self.last_gather_info = None
                self.last_badge_diag = {}
                self._step = 0

            def run(self, available_squads=None):
                self._step += 1
                if self._step == 1:
                    self.dispatched_squad = 2
                    self.last_gather_info = 'Squad 2 -> Gold Lv.9'
                    self.last_badge_diag = {1: (False, True), 2: (True, False)}
                    return True
                if self._step == 2:
                    self.dispatched_squad = 4
                    self.last_gather_info = 'Squad 4 -> Gold Lv.9'
                    self.last_badge_diag = {4: (True, False)}
                    return True
                self.last_badge_diag = {1: (False, True)}
                return False

        class NoScreenGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None
                self.last_gather_info = None
                self.last_badge_diag = {}

            def run(self, available_squads=None):
                return False

        class AvatarOnlyMatcher:
            def find_template_img(self, img, tmpl, threshold=0.8, scan_area=None):
                marker = int(tmpl[0, 0, 0])
                y_map = {10: 380, 20: 450, 40: 590}
                y = y_map.get(marker)
                return (55, y) if y is not None else None

            def find_template(self, img, path, threshold=0.8, scan_area=None):
                return None

        class SpyOCR:
            def __init__(self, by_area, roi_texts):
                self.by_area = dict(by_area)
                self.roi_texts = list(roi_texts)
                self.areas = []

            def extract_texts(self, img, scan_area=None):
                self.areas.append(scan_area)
                if scan_area == alt_main.SIDEBAR_TIMER_SCAN_AREA:
                    if self.roi_texts and isinstance(self.roi_texts[0], list):
                        return list(self.roi_texts.pop(0))
                    return list(self.roi_texts)
                return list(self.by_area.get(scan_area, []))

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [1, 2, 3, 4]
            cfg.ACCOUNTS[1]['dispatch_settle_delay'] = 0.0
            paths = alt_main.resolve_alt_paths(cfg)
            os.makedirs(paths['log_dir'], exist_ok=True)
            for sid, marker in ((1, 10), (2, 20), (4, 40)):
                img_t = np.full((40, 58, 3), marker, dtype=np.uint8)
                cv2.imwrite(os.path.join(paths['log_dir'], f'squad_alt_test_{sid}.png'), img_t)

            # 1. dispatched=[2,4], busy=[1] -> expected=3; all 3 avatars read -> ROI NOT called
            row_map = {
                (95, 338, 255, 428): ['採集中 02:00:00'],
                (95, 408, 255, 498): ['採集中 03:00:00'],
                (95, 548, 255, 638): ['採集中 04:00:00'],
            }
            ocr1 = SpyOCR(row_map, ['01:00:00'])
            sched1 = {}
            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                ok1 = alt_main.run_cycle(
                    driver=_FakeDriver([]),
                    cfg=cfg,
                    matcher=AvatarOnlyMatcher(),
                    ocr_engine=ocr1,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=PartialBusyGatherTask,
                    schedule_out=sched1,
                )
            logs1 = buf1.getvalue()
            self.assertTrue(ok1)
            self.assertEqual(sched1['gather_remaining_seconds'], [7200.0, 10800.0, 14400.0])
            self.assertNotIn(alt_main.SIDEBAR_TIMER_SCAN_AREA, ocr1.areas)
            self.assertIn('Xi expected=3 (dispatched=[2, 4], busy=[1])', logs1)
            self.assertIn('Xi from avatars=3, from ROI=0, expected=3', logs1)

            # 2. Neither dispatched nor busy -> fallback to len(gather_squads)=3 (capped at 4)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2, 3, 4]
            for sid in (1, 2, 4):
                p = os.path.join(paths['log_dir'], f'squad_alt_test_{sid}.png')
                if os.path.exists(p):
                    os.remove(p)
            ocr2 = SpyOCR({}, [[], ['02:00:00', '03:00:00', '04:00:00', '05:00:00']])
            sched2 = {}
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                ok2 = alt_main.run_cycle(
                    driver=_FakeDriver([]),
                    cfg=cfg,
                    matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    ocr_engine=ocr2,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=NoScreenGatherTask,
                    schedule_out=sched2,
                )
            logs2 = buf2.getvalue()
            self.assertTrue(ok2)
            self.assertEqual(sched2['gather_remaining_seconds'], [7200.0, 10800.0, 14400.0])
            self.assertIn('Xi expected=3 (fallback=configured squads [2, 3, 4])', logs2)
            self.assertIn('Xi from avatars=0, from ROI=3, expected=3', logs2)

            # 3. Returning squads have (idle=False, busy=False) on Dispatch badge diag;
            #    they must still be included in expected_xi and never truncated from Xi!
            class ReturningSquadsGatherTask:
                def __init__(self, driver, **kwargs):
                    self.dispatched_squad = None
                    self.last_gather_info = None
                    self.last_badge_diag = {}

                def run(self, available_squads=None):
                    self.last_badge_diag = {
                        1: (False, True),
                        2: (False, False),
                        3: (False, False),
                        4: (False, False),
                    }
                    return False

            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [1, 2, 3, 4]
            for sid, marker in ((1, 10), (2, 20), (3, 30), (4, 40)):
                img_t = np.full((40, 58, 3), marker, dtype=np.uint8)
                cv2.imwrite(os.path.join(paths['log_dir'], f'squad_alt_test_{sid}.png'), img_t)

            class FourAvatarMatcher:
                def find_template_img(self, img, tmpl, threshold=0.8, scan_area=None):
                    marker = int(tmpl[0, 0, 0])
                    y_map = {10: 388, 20: 487, 30: 586, 40: 685}
                    y = y_map.get(marker)
                    return (59, y) if y is not None else None

                def find_template(self, img, path, threshold=0.8, scan_area=None):
                    return None

            row_map_ret = {
                (95, 346, 255, 436): ['采集中 01:43:28'],
                (95, 445, 255, 535): ['返回 00:05:06'],
                (95, 544, 255, 634): ['返回 00:04:53'],
                (95, 643, 255, 733): ['返回 00:04:54'],
            }
            ocr3 = SpyOCR(row_map_ret, [])
            sched3 = {}
            ok3 = alt_main.run_cycle(
                driver=_FakeDriver([]),
                cfg=cfg,
                matcher=FourAvatarMatcher(),
                ocr_engine=ocr3,
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=ReturningSquadsGatherTask,
                schedule_out=sched3,
            )
            self.assertTrue(ok3)
            self.assertEqual(
                sched3['gather_remaining_seconds'],
                [6208.0, 306.0, 293.0, 294.0],
            )
            self.assertEqual(sched3['min_remaining_seconds'], 293.0)

    def test_format_cycle_report_timers_and_jst_same_day_vs_rollover(self):
        jst = timezone(timedelta(hours=9))

        # 1. Same calendar day in JST + multiple gather timers with min=
        end_same = datetime(2026, 12, 20, 20, 32, tzinfo=jst).timestamp()
        txt_same = alt_main.format_cycle_report({
            'user_id': 'alt1',
            'outcome': 'success',
            'launch_ok': True,
            'gather_dispatched': ['Squad 2 -> Gold Lv.9'],
            'gather_remaining_seconds': [11940.0, 14700.0, 9540.0],
            'min_remaining_seconds': 9540.0,
            'next_delay_seconds': 7200.0,
            'base_gold_mine_tapped': True,
            'gold_mine_pos': (115, 456),
            'app_closed': True,
            'duration_s': 152.3,
            'ended_at_epoch': end_same,
        })
        lines_same = txt_same.splitlines()
        self.assertIn('Gather Timers: 3h 19m, 4h 5m, 2h 39m (min=2h 39m)', lines_same)
        self.assertIn('Duration: 152.3s', lines_same)
        self.assertIn('Schedule: 22:32', lines_same)
        self.assertNotIn('Next:', txt_same)
        self.assertNotIn('(min Xi=', txt_same)

        # 2. JST calendar date rollover -> MM-DD HH:MM + no timers -> Gather Timers: none
        end_roll = datetime(2026, 12, 20, 22, 5, tzinfo=jst).timestamp()
        txt_roll = alt_main.format_cycle_report({
            'user_id': 'alt1',
            'outcome': 'skipped',
            'launch_ok': False,
            'gather_status': 'Saturday pause',
            'gather_remaining_seconds': [],
            'next_delay_seconds': 7200.0,
            'app_closed': True,
            'duration_s': 4.2,
            'ended_at_epoch': end_roll,
        })
        lines_roll = txt_roll.splitlines()
        self.assertIn('Gather Timers: none', lines_roll)
        self.assertIn('Schedule: 12-21 00:05', lines_roll)

        # 3. Upcoming schedule list renders merged launch times in JST (same-day + rollover)
        base_dt = datetime(2026, 12, 21, 19, 20, tzinfo=jst)
        t0 = base_dt.timestamp()
        txt_sched = alt_main.format_cycle_report({
            'user_id': 'alt1',
            'outcome': 'success',
            'launch_ok': True,
            'gather_remaining_seconds': [306.0, 293.0, 6208.0, 18000.0],
            'min_remaining_seconds': 293.0,
            'next_delay_seconds': 426.0,
            'ended_at_epoch': t0,
            'scheduled_runs': [
                t0 + 413.0,    # 19:26:53 (anchor 1)
                t0 + 426.0,    # 19:27:06 (+13s < 15m -> merged to 19:27)
                t0 + 6328.0,   # 21:05:28 (anchor 2 -> 21:05)
                t0 + 18120.0,  # 12-22 00:22 (anchor 3 -> 12-22 00:22)
            ],
            'schedule_merge_gap_seconds': 900.0,
            'base_gold_mine_tapped': True,
            'app_closed': True,
            'duration_s': 45.0,
        })
        self.assertIn('Schedule: 19:27, 21:05, 12-22 00:22', txt_sched.splitlines())

    def test_pre_gather_sidebar_skip_and_zero_dispatch_skip_post_gather_wait(self):
        import cv2

        class FakeLaunchTask:
            def __init__(self, driver, **kwargs):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class ROITimerOCR:
            def __init__(self, roi_texts, by_area=None):
                self.roi_texts = list(roi_texts)
                self.by_area = dict(by_area or {})
                self.calls = []

            def extract_texts(self, img, scan_area=None):
                self.calls.append(scan_area)
                if scan_area == alt_main.SIDEBAR_TIMER_SCAN_AREA:
                    return list(self.roi_texts)
                return list(self.by_area.get(scan_area, []))

        # (a) All 4 squads active on pre-gather sidebar -> GatherGoldTask & 120s wait NOT called
        gather_called = []

        class ForbidGatherTask:
            def __init__(self, driver, **kwargs):
                pass

            def run(self, **kwargs):
                gather_called.append(True)
                return True

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1].pop('post_gather_wait', None)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2, 3, 4]
            call_log = []
            reports = []
            sched_a = {}
            ocr_a = ROITimerOCR(['03:00:00', '02:00:00', '04:00:00', '03:30:00'])
            driver = _FakeDriver(call_log)
            with mock.patch.object(
                alt_main, '_interruptible_sleep', side_effect=AssertionError('must not sleep')
            ):
                ok_a = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    ocr_engine=ocr_a,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=ForbidGatherTask,
                    report_fn=reports.append,
                    schedule_out=sched_a,
                )
            self.assertTrue(ok_a)
            self.assertEqual(gather_called, [])
            sidebar_calls = [c for c in ocr_a.calls if c == alt_main.SIDEBAR_TIMER_SCAN_AREA]
            self.assertEqual(sidebar_calls, [alt_main.SIDEBAR_TIMER_SCAN_AREA])  # single pre-check scan
            self.assertEqual(sched_a['gather_remaining_seconds'], [10800.0, 7200.0, 14400.0, 12600.0])
            self.assertEqual(sched_a['next_delay'], 7320.0)
            self.assertEqual(driver.taps, [(100, 200), (512, 678)])
            self.assertEqual(driver.closed_packages, ['com.fun.lastwar.gp'])
            self.assertIn('Gather Timers: 3h 0m, 2h 0m, 4h 0m, 3h 30m (min=2h 0m)', reports[0])
            self.assertIn('\nSchedule: ', reports[0])
            self.assertNotIn('\nNext: ', reports[0])

        # (a2) Configured subset confirmed by avatar matching -> also skips GatherGoldTask
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1].pop('post_gather_wait', None)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2, 3]
            paths = alt_main.resolve_alt_paths(cfg)
            os.makedirs(paths['log_dir'], exist_ok=True)
            for sid, marker in ((2, 20), (3, 30)):
                img_t = np.full((40, 58, 3), marker, dtype=np.uint8)
                cv2.imwrite(os.path.join(paths['log_dir'], f'squad_alt_test_{sid}.png'), img_t)

            class AvatarMatcher:
                def find_template_img(self, img, tmpl, threshold=0.8, scan_area=None):
                    m = int(tmpl[0, 0, 0])
                    return (55, 420) if m == 20 else ((55, 490) if m == 30 else None)

                def find_template(self, img, path, threshold=0.8, scan_area=None):
                    return (100, 200) if os.path.basename(path) == 'base_btn.png' else None

            ocr_sub = ROITimerOCR(
                ['02:10:00', '03:10:00'],
                by_area={(95, 378, 255, 468): ['02:10:00'], (95, 448, 255, 538): ['03:10:00']},
            )
            sched_a2 = {}
            with mock.patch.object(
                alt_main, '_interruptible_sleep', side_effect=AssertionError('must not sleep')
            ):
                ok_a2 = alt_main.run_cycle(
                    driver=_FakeDriver([]),
                    cfg=cfg,
                    matcher=AvatarMatcher(),
                    ocr_engine=ocr_sub,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=ForbidGatherTask,
                    schedule_out=sched_a2,
                )
            self.assertTrue(ok_a2)
            self.assertEqual(gather_called, [])
            self.assertEqual(sched_a2['gather_remaining_seconds'], [7800.0, 11400.0])

        # (b) Partial gather_squads=[2, 3] with 2 ROI-only timers -> does NOT skip GatherGoldTask
        # (c) GatherGoldTask dispatches 0 squads -> skips 120s post_gather_wait and scans sidebar
        gather_runs_b = []

        class BusyZeroDispatchGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None
                self.last_gather_info = None
                self.last_badge_diag = {}

            def run(self, available_squads=None):
                gather_runs_b.append(list(available_squads or []))
                self.last_badge_diag = {2: (False, True), 3: (False, True)}
                return False

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1].pop('post_gather_wait', None)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2, 3]
            ocr_bc = ROITimerOCR(['02:30:00', '03:00:00'])
            sched_bc = {}
            with mock.patch.object(
                alt_main, '_interruptible_sleep', side_effect=AssertionError('must not sleep 120s')
            ):
                ok_bc = alt_main.run_cycle(
                    driver=_FakeDriver([]),
                    cfg=cfg,
                    matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    ocr_engine=ocr_bc,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=BusyZeroDispatchGatherTask,
                    schedule_out=sched_bc,
                )
            self.assertTrue(ok_bc)
            self.assertEqual(gather_runs_b, [[2, 3]])  # NOT skipped despite 2 ROI-only timers
            sidebar_bc = [c for c in ocr_bc.calls if c == alt_main.SIDEBAR_TIMER_SCAN_AREA]
            self.assertEqual(len(sidebar_bc), 2)   # pre-gather check + post-gather scan
            self.assertEqual(sched_bc['gather_remaining_seconds'], [9000.0, 10800.0])

        # (d) GatherGoldTask dispatches >= 1 squad -> 120s post_gather_wait DOES run
        waits_d = []

        class OneDispatchGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None
                self.last_gather_info = None
                self.last_badge_diag = {}
                self._done = False

            def run(self, available_squads=None):
                if not self._done:
                    self._done = True
                    self.dispatched_squad = 2
                    self.last_gather_info = 'Squad 2 -> Gold Lv.9'
                    self.last_badge_diag = {2: (True, False)}
                    return True
                self.last_badge_diag = {3: (False, True)}
                return False

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1].pop('post_gather_wait', None)
            cfg.ACCOUNTS[1]['dispatch_settle_delay'] = 0.0
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2, 3]
            ocr_d = ROITimerOCR(['02:10:00', '03:00:00'])
            with mock.patch.object(
                alt_main,
                '_interruptible_sleep',
                side_effect=lambda sec, *a, **kw: (waits_d.append(sec), False)[1],
            ):
                ok_d = alt_main.run_cycle(
                    driver=_FakeDriver([]),
                    cfg=cfg,
                    matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    ocr_engine=ocr_d,
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=OneDispatchGatherTask,
                )
            self.assertTrue(ok_d)
            self.assertEqual(waits_d, [120.0])

    def test_join_alliance_after_relocation_and_normal_cycle(self):
        """join_alliance='DGET' runs after relocation+share, applies to DGET, returns to map, and continues normal cycle."""
        f_home = np.full((1600, 900, 3), 1, dtype=np.uint8)
        f_reloc = np.full((1600, 900, 3), 2, dtype=np.uint8)
        f_after_confirm = np.full((1600, 900, 3), 3, dtype=np.uint8)
        f_chat_tabs = np.full((1600, 900, 3), 4, dtype=np.uint8)
        f_chat_priv = np.full((1600, 900, 3), 5, dtype=np.uint8)
        f_chat_room = np.full((1600, 900, 3), 6, dtype=np.uint8)
        f_chat_plus = np.full((1600, 900, 3), 7, dtype=np.uint8)
        f_chat_confirm = np.full((1600, 900, 3), 8, dtype=np.uint8)
        f_world = np.full((1600, 900, 3), 9, dtype=np.uint8)
        f_alliance_list = np.full((1600, 900, 3), 10, dtype=np.uint8)

        class SeqDriver:
            def __init__(self, frames):
                self._frames = list(frames)
                self._idx = 0
                self.actions = []
                self.closed_packages = []

            def screenshot(self):
                if self._idx < len(self._frames):
                    f = self._frames[self._idx]
                    self._idx += 1
                    return f
                return self._frames[-1]

            def tap(self, x, y):
                self.actions.append(('tap', x, y))

            def swipe(self, x1, y1, x2, y2, dur=350):
                self.actions.append(('swipe', x1, y1, x2, y2, dur))

            def close_app(self, pkg):
                self.closed_packages.append(pkg)
                return True

        class FrameMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if screen is f_reloc and name == 'base_relocated_popup.png':
                    return (450, 800)
                if screen is f_chat_room and name == 'chat_plus_btn.png':
                    return (840, 1500)
                if screen is f_chat_plus and name == 'chat_share_location_btn.png':
                    return (144, 1457)
                if screen is f_chat_confirm and name == 'chat_send_confirm_btn.png':
                    return (580, 1100)
                if screen is f_world and name in ('base_btn.png', 'alliance_entry.png'):
                    return (100, 200) if name == 'base_btn.png' else (760, 1520)
                return None

        class _OCRRes:
            def __init__(self, txts, boxes):
                self.txts = txts
                self.boxes = boxes

        class FrameOCR:
            def _run_ocr(self, cropped):
                val = int(cropped[0, 0, 0])
                if val == 4:  # f_chat_tabs (crop off_x=0, off_y=115)
                    return _OCRRes(['私聊'], [[[500, 20], [560, 20], [560, 60], [500, 60]]])
                if val == 5:  # f_chat_priv (crop off_x=150, off_y=300)
                    return _OCRRes(['Olivia小明'], [[[100, 100], [260, 100], [260, 140], [100, 140]]])
                if val == 10:  # f_alliance_list (crop off_x=180, off_y=330)
                    # [DGET] at full y=366..406 -> local y=36..76; 申请 at full x=690..777, y=468..521 -> local x=510..597, y=138..191
                    return _OCRRes(
                        ['[DGET]莫忘Dont forget', '申请', '[NNN]test', '申请'],
                        [
                            [[47, 36], [406, 36], [406, 76], [47, 76]],
                            [[510, 138], [597, 138], [597, 191], [510, 191]],
                            [[46, 491], [347, 491], [347, 533], [46, 533]],
                            [[511, 593], [596, 593], [596, 647], [511, 647]],
                        ],
                    )
                return _OCRRes([], [])

            def extract_texts(self, screen, scan_area=None):
                return []

        class FakeLaunchTask:
            just_launched = False

            def __init__(self, driver, **kwargs):
                pass

            def run(self, screen=None, allow_launch=True):
                return True

        gather_calls = []

        class RecordingGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None
                self.last_gather_info = None
                self.last_badge_diag = {}

            def run(self, available_squads=None):
                gather_calls.append(list(available_squads or []))
                return False

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['relocate_notify_target'] = 'Olivia小明'
            cfg.ACCOUNTS[1]['post_gather_wait'] = 0.0
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
            for asset_name in (
                'base_relocated_popup.png',
                'chat_plus_btn.png',
                'chat_share_location_btn.png',
                'chat_send_confirm_btn.png',
                'alliance_entry.png',
                'base_btn.png',
                'world_btn.png',
                'go_back_btn.png',
            ):
                p = os.path.join(cfg.ASSETS_DIR, asset_name)
                if not os.path.exists(p):
                    cv2.imwrite(p, np.zeros((10, 10, 3), dtype=np.uint8))

            driver = SeqDriver([
                f_home,          # initial screenshot
                f_reloc,         # relocation check
                f_after_confirm, # after tapping 确定
                f_after_confirm, # chat check (not open yet)
                f_chat_tabs,     # poll 私聊
                f_chat_priv,     # poll Olivia小明
                f_chat_room,     # poll chat_plus_btn
                f_chat_plus,     # poll chat_share_location_btn
                f_chat_confirm,  # poll chat_send_confirm_btn
                f_world,         # _return_to_world_map after chat
                f_world,         # _join_alliance poll alliance_entry.png
                f_alliance_list, # _join_alliance OCR DGET + 申请
                f_world,         # _return_to_world_map after join_alliance
                f_world,         # pre-gather check
                f_world,         # timer scan
                f_world,         # base_btn tap
            ])
            reports = []
            with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=FrameMatcher(),
                    ocr_engine=FrameOCR(),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=RecordingGatherTask,
                    join_alliance='DGET',
                    report_fn=reports.append,
                )

            self.assertTrue(ok)
            # Relocation -> chat share -> alliance_entry -> DGET 申请 -> gather -> base_btn -> gold_mine
            self.assertIn(('tap', 449, 888), driver.actions)
            self.assertIn(('tap', 760, 1520), driver.actions)
            self.assertIn(('tap', 733, 494), driver.actions)
            idx_share = driver.actions.index(('tap', 580, 1100))
            idx_alliance = driver.actions.index(('tap', 760, 1520))
            idx_apply = driver.actions.index(('tap', 733, 494))
            idx_base = driver.actions.index(('tap', 100, 200))
            self.assertLess(idx_share, idx_alliance)
            self.assertLess(idx_alliance, idx_apply)
            self.assertLess(idx_apply, idx_base)
            self.assertEqual(gather_calls, [[2]])
            self.assertEqual(driver.closed_packages, ['com.fun.lastwar.gp'])
            self.assertIn('Join Alliance (DGET): Applied', reports[0])

    def test_parse_args_and_run_loop_join_alliance_first_cycle_only(self):
        args = alt_main.parse_args(['--join-alliance', 'DGET'])
        self.assertEqual(args.join_alliance, 'DGET')
        self.assertFalse(args.share_location)

        seen_join = []

        def fake_cycle(driver, cfg, account, activity_logger, stop_event, join_alliance='', **kwargs):
            seen_join.append(join_alliance)
            return True

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            rc = alt_main.run_loop(
                driver=_FakeDriver([]),
                cfg=cfg,
                sleep_fn=lambda _: None,
                cycle_fn=fake_cycle,
                max_cycles=2,
                join_alliance_first_cycle='DGET',
                supervised=False,
            )
        self.assertEqual(rc, 0)
        self.assertEqual(seen_join, ['DGET', ''])

    def test_join_alliance_scrolls_when_dget_is_below_fold_and_header_ocr_misses(self):
        """If DGET is not on page 1, list 申请 buttons still confirm join screen so it scrolls and re-OCRs."""
        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        f_page1 = np.full((1600, 900, 3), 2, dtype=np.uint8)
        f_page2 = np.full((1600, 900, 3), 3, dtype=np.uint8)

        class SeqDriver:
            def __init__(self, frames):
                self._frames = list(frames)
                self._idx = 0
                self.actions = []

            def screenshot(self):
                if self._idx < len(self._frames):
                    f = self._frames[self._idx]
                    self._idx += 1
                    return f
                return self._frames[-1]

            def tap(self, x, y):
                self.actions.append(('tap', x, y))

            def swipe(self, x1, y1, x2, y2, dur=350):
                self.actions.append(('swipe', x1, y1, x2, y2, dur))

        class FrameMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if screen is f_world and name in ('alliance_entry.png', 'base_btn.png'):
                    return (817, 1138) if name == 'alliance_entry.png' else (100, 200)
                return None

        class _OCRRes:
            def __init__(self, txts, boxes):
                self.txts = txts
                self.boxes = boxes

        class ScrollOCR:
            def _run_ocr(self, cropped):
                val = int(cropped[0, 0, 0])
                h = cropped.shape[0]
                if val == 2 and h > 500:  # page 1 list area: other alliances + 申请, no DGET
                    return _OCRRes(
                        ['[AAA]Alpha', '申请', '[BBB]Beta', '申请'],
                        [
                            [[47, 36], [300, 36], [300, 76], [47, 76]],
                            [[510, 138], [597, 138], [597, 191], [510, 191]],
                            [[47, 491], [300, 491], [300, 533], [47, 533]],
                            [[511, 593], [596, 593], [596, 647], [511, 647]],
                        ],
                    )
                if val == 3 and h > 500:  # page 2 list area after scroll: DGET + 申请
                    return _OCRRes(
                        ['[DGET]莫忘Dont forget', '申请'],
                        [
                            [[47, 100], [406, 100], [406, 140], [47, 140]],
                            [[510, 202], [597, 202], [597, 255], [510, 255]],
                        ],
                    )
                # Header OCR returns empty to prove list 申请 buttons alone suffice.
                return _OCRRes([], [])

        with tempfile.TemporaryDirectory() as tmp:
            for name in ('alliance_entry.png', 'base_btn.png', 'world_btn.png', 'go_back_btn.png'):
                with open(os.path.join(tmp, name), 'wb') as f:
                    f.write(b'')
            driver = SeqDriver([f_world, f_page1, f_page2, f_world])
            with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False):
                ok, status = alt_main._join_alliance(
                    driver=driver,
                    target_alliance='DGET',
                    assets_dir=tmp,
                    matcher=FrameMatcher(),
                    ocr_engine=ScrollOCR(),
                    stop_event=None,
                )

        self.assertTrue(ok)
        self.assertEqual(status, 'Applied')
        self.assertIn(('swipe', *alt_main.ALLIANCE_SCROLL_SWIPE), driver.actions)
        # off_x=180, off_y=330 -> apply center (180+553, 330+228) = (733, 558)
        self.assertIn(('tap', 733, 558), driver.actions)

    def test_join_alliance_skips_scrolling_when_already_in_alliance_menu(self):
        """If 同盟科技 is detected in alliance menu, skip without scrolling."""
        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        f_in_alliance = np.full((1600, 900, 3), 2, dtype=np.uint8)

        class SeqDriver:
            def __init__(self, frames):
                self._frames = list(frames)
                self._idx = 0
                self.actions = []

            def screenshot(self):
                if self._idx < len(self._frames):
                    f = self._frames[self._idx]
                    self._idx += 1
                    return f
                return self._frames[-1]

            def tap(self, x, y):
                self.actions.append(('tap', x, y))

            def swipe(self, x1, y1, x2, y2, dur=350):
                self.actions.append(('swipe', x1, y1, x2, y2, dur))

        class FrameMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if screen is f_world and name in ('alliance_entry.png', 'base_btn.png'):
                    return (817, 1138) if name == 'alliance_entry.png' else (100, 200)
                return None

        class _OCRRes:
            def __init__(self, txts, boxes):
                self.txts = txts
                self.boxes = boxes

        class InAllianceOCR:
            def _run_ocr(self, cropped):
                if int(cropped[0, 0, 0]) == 2:
                    return _OCRRes(['同盟科技', '同盟礼物'], [[[100, 100], [200, 100], [200, 140], [100, 140]], [[300, 100], [400, 100], [400, 140], [300, 140]]])
                return _OCRRes([], [])

        with tempfile.TemporaryDirectory() as tmp:
            for name in ('alliance_entry.png', 'base_btn.png', 'world_btn.png', 'go_back_btn.png'):
                with open(os.path.join(tmp, name), 'wb') as f:
                    f.write(b'')
            driver = SeqDriver([f_world, f_in_alliance, f_world])
            with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False):
                ok, status = alt_main._join_alliance(
                    driver=driver,
                    target_alliance='DGET',
                    assets_dir=tmp,
                    matcher=FrameMatcher(),
                    ocr_engine=InAllianceOCR(),
                    stop_event=None,
                )

        self.assertFalse(ok)
        self.assertEqual(status, 'Not on join screen')
        self.assertFalse(any(a[0] == 'swipe' for a in driver.actions))

    def test_run_cycle_priority_share_location_then_join_dget_then_vs_records(self):
        """After startup: share base location -> join_alliance (DGET) -> VS Records."""
        order = []
        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)

        class FakeLaunchTask:
            just_launched = False

            def __init__(self, driver, **kwargs):
                pass

            def run(self, screen=None, allow_launch=True):
                return True

        class RecordingVSTask:
            def __init__(self, **kwargs):
                pass

            def run(self, due_slot):
                order.append('vs_records')
                return {'slot_name': due_slot['slot_name'], 'status': 'completed', 'images_sent': 1}

        class RecordingGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None
                self.last_gather_info = None
                self.last_badge_diag = {}

            def run(self, available_squads=None):
                return False

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['relocate_notify_target'] = 'Olivia小明'
            cfg.ACCOUNTS[1]['post_gather_wait'] = 0.0
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
            cfg.ASSETS_DIR = tmp
            for asset_name in ('base_btn.png', 'world_btn.png', 'go_back_btn.png'):
                with open(os.path.join(cfg.ASSETS_DIR, asset_name), 'wb') as f:
                    f.write(b'')

            driver = _FakeDriver([f_world] * 8)

            def fake_share(**kwargs):
                order.append('share_location')
                return True

            def fake_join(**kwargs):
                order.append(f"join:{kwargs['target_alliance']}")
                return True, 'Applied'

            with (
                mock.patch.object(alt_main, '_interruptible_sleep', return_value=False),
                mock.patch.object(alt_main, '_is_base_relocated_popup', return_value=False),
                mock.patch.object(alt_main, '_share_location_via_chat', side_effect=fake_share),
                mock.patch.object(alt_main, '_join_alliance', side_effect=fake_join),
                mock.patch.object(
                    alt_main,
                    'resolve_due_vs_slot',
                    return_value={'slot_name': 'daily', 'wait_seconds': 0.0, 'target_weekday': 1},
                ),
            ):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=_FakeMatcher({}),
                    ocr_engine=types.SimpleNamespace(extract_texts=lambda *a, **kw: []),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=RecordingGatherTask,
                    vs_task_cls=RecordingVSTask,
                    force_share_location=True,
                    join_alliance='DGET',
                    report_fn=lambda _: None,
                )

        self.assertTrue(ok)
        self.assertEqual(order, ['share_location', 'join:DGET', 'vs_records'])

    def test_tap_base_and_gold_mine_also_taps_purple_mine_when_configured(self):
        class BaseMatcher:
            def find_template(self, screen, template_path, threshold=0.82, scan_area=None):
                if template_path.endswith('base_btn.png'):
                    return (100, 200)
                return None

        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        call_log = []
        driver = _FakeDriver(call_log, frames=[frame])
        acc = alt_main.resolve_alt_account({
            'user_id': 'alt1',
            'post_base_delay': 0.0,
            'post_mine_delay': 0.0,
            'gold_mine_pos': (115, 456),
            'purple_mine_pos': (227, 326),
        })
        with tempfile.TemporaryDirectory() as tmp:
            ok = alt_main._tap_base_and_gold_mine(
                driver=driver,
                acc=acc,
                assets_dir=tmp,
                matcher=BaseMatcher(),
                stop_event=None,
            )
        self.assertTrue(ok)
        self.assertEqual(
            driver.taps,
            [
                (100, 200),
                (115, 456),
                (227, 326),
            ],
        )

        # Report includes Base Purple Mine only when purple_mine_pos is configured
        report_with = alt_main.format_cycle_report({
            'user_id': 'alt1',
            'outcome': 'success',
            'launch_ok': True,
            'base_gold_mine_tapped': True,
            'gold_mine_pos': (115, 456),
            'purple_mine_pos': (227, 326),
            'app_closed': True,
            'duration_s': 10.0,
        })
        self.assertIn('Base Gold Mine: Tapped (115, 456)', report_with)
        self.assertIn('Base Purple Mine: Tapped (227, 326)', report_with)

        report_without = alt_main.format_cycle_report({
            'user_id': 'alt1',
            'outcome': 'success',
            'launch_ok': True,
            'base_gold_mine_tapped': True,
            'gold_mine_pos': (115, 456),
            'purple_mine_pos': None,
            'app_closed': True,
            'duration_s': 10.0,
        })
        self.assertIn('Base Gold Mine: Tapped (115, 456)', report_without)
        self.assertNotIn('Base Purple Mine', report_without)

    def test_parse_crystal_boss_remaining_attacks(self):
        self.assertEqual(
            alt_main._parse_crystal_boss_remaining_attacks(['今日剩余攻击次数3/3']),
            (3, 3),
        )
        self.assertEqual(
            alt_main._parse_crystal_boss_remaining_attacks(['今日剩餘攻擊次數 0/3']),
            (0, 3),
        )
        self.assertEqual(
            alt_main._parse_crystal_boss_remaining_attacks(['今日剩余攻击次数', '2 / 3']),
            (2, 3),
        )
        self.assertEqual(
            alt_main._parse_crystal_boss_remaining_attacks(['今日剩余攻击次数 1']),
            (1, None),
        )
        self.assertEqual(
            alt_main._parse_crystal_boss_remaining_attacks([]),
            (None, None),
        )
        self.assertEqual(
            alt_main._parse_crystal_boss_remaining_attacks(['无关文字']),
            (None, None),
        )

    def test_crystal_boss_full_3_attacks_before_gather_and_report(self):
        call_log = []
        sleeps = []

        # Distinct tagged frames so stateful fake driver & matcher model every screen cleanly.
        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        f_event = np.full((1600, 900, 3), 2, dtype=np.uint8)
        f_boss_map = np.full((1600, 900, 3), 3, dtype=np.uint8)
        f_boss_selected = np.full((1600, 900, 3), 4, dtype=np.uint8)
        f_dispatch = np.full((1600, 900, 3), 5, dtype=np.uint8)

        class StateDriver:
            def __init__(self):
                self.state = 'world'
                self.taps = []
                self.closed_packages = []

            def screenshot(self):
                return {
                    'world': f_world,
                    'event': f_event,
                    'boss_map': f_boss_map,
                    'boss_selected': f_boss_selected,
                    'dispatch': f_dispatch,
                }[self.state]

            def tap(self, x, y, jitter=4, sleep_time=0.4):
                pt = (int(x), int(y))
                self.taps.append(pt)
                call_log.append(('tap', pt[0], pt[1]))
                if pt == (381, 1252):
                    self.state = 'event'
                elif pt == (449, 1465):
                    self.state = 'boss_map'
                elif pt == (450, 750):
                    self.state = 'boss_selected'
                elif pt == (447, 966):
                    self.state = 'dispatch'
                elif pt == (450, 1400):
                    self.state = 'boss_map'
                return True

            def press_back(self):
                call_log.append('press_back')
                self.state = 'world'
                return True

            def close_app(self, pkg):
                call_log.append(('close_app', pkg))
                self.closed_packages.append(pkg)
                return True

        class StateMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                tag = int(screen[0, 0, 0])
                name = os.path.basename(template_path)
                if tag == 1:  # world
                    if name == 'base_btn.png':
                        return (810, 1520)
                    if name == 'crystal_boss_entry.png':
                        return (381, 1252)
                elif tag == 2:  # event
                    if name == 'crystal_boss_goto_btn.png':
                        return (449, 1465)
                    if name == 'go_back_btn.png':
                        return (80, 1490)
                elif tag == 3:  # boss_map (world map centered on boss)
                    if name == 'base_btn.png':
                        return (810, 1520)
                elif tag == 4:  # boss_selected
                    if name == 'crystal_boss_attack_btn.png':
                        return (447, 966)
                elif tag == 5:  # dispatch (Squad 1 busy, Squad 2 idle)
                    if name == 'send_out_btn.png':
                        return (450, 1400)
                    if name == 'squad_busy_arrow.png':
                        if scan_area == alt_main.DISPATCH_BADGES_AREA or (
                            scan_area is not None and scan_area[0] < 150
                        ):
                            return (110, 1410)
                    if name == 'squad_idle_zz.png':
                        if scan_area == alt_main.DISPATCH_BADGES_AREA or (
                            scan_area is not None and 250 <= scan_area[0] <= 310
                        ):
                            return (300, 1410)
                return None

        class FakeOCR:
            def extract_texts(self, screen, scan_area=None):
                tag = int(screen[0, 0, 0])
                if tag == 1 and scan_area == alt_main.SIDEBAR_TIMER_SCAN_AREA:
                    return ['00:09:08']  # 1/4 busy -> idle squads exist!
                if tag == 2 and scan_area == alt_main.CRYSTAL_BOSS_ATTEMPTS_OCR_AREA:
                    return ['今日剩余攻击次数3/3']
                return []

        class FakeLaunchTask:
            def __init__(self, driver, **kwargs):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                call_log.append('launch')
                return True

        class FakeGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None
                self.last_gather_info = None
                self.last_badge_diag = {}
                self._done = False

            def run(self, available_squads=None):
                if self._done:
                    return False
                self._done = True
                call_log.append('gather')
                self.dispatched_squad = 2
                self.last_gather_info = 'Squad 2 -> Gold Lv.9'
                return True

        reports = []
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [1, 2, 3, 4]
            cfg.ACCOUNTS[1]['dispatch_settle_delay'] = 0.0
            drv = StateDriver()
            with mock.patch.object(
                alt_main,
                '_interruptible_sleep',
                side_effect=lambda sec, *a, **kw: (sleeps.append(sec), False)[1],
            ):
                ok = alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    matcher=StateMatcher(),
                    ocr_engine=FakeOCR(),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                    report_fn=reports.append,
                )

        self.assertTrue(ok)
        # Verify exact sequence: launch -> entry -> goto -> 3x (boss -> attack -> select S2 -> send_out) -> gather -> base -> gold mine -> close
        expected_attack_seq = [
            ('tap', 450, 750),   # tap boss
            ('tap', 447, 966),   # tap red crossed-swords attack button
            ('tap', 357, 1445),  # select idle Squad 2 (Squad 1 was busy)
            ('tap', 450, 1400),  # tap send_out_btn
        ]
        self.assertEqual(
            call_log,
            [
                'launch',
                ('tap', 381, 1252),  # crystal_boss_entry
                ('tap', 449, 1465),  # 前往
                *expected_attack_seq,
                *expected_attack_seq,
                *expected_attack_seq,
                'gather',
                ('tap', 810, 1520),  # base_btn
                ('tap', 512, 678),   # gold_mine_pos
                ('close_app', 'com.fun.lastwar.gp'),
            ],
        )
        # 30.0s squad return wait occurred 3 times
        self.assertEqual(sleeps.count(30.0), 3)
        self.assertEqual(len(reports), 1)
        self.assertIn('Crystal Boss: 3/3 attacks', reports[0])

    def test_crystal_boss_skipped_when_zero_remaining_or_all_4_squads_busy(self):
        # Part 1: 0/3 attacks remaining -> taps entry, reads 0/3, taps blue chest, dismisses reward popup, exits without tapping 前往, then gathers
        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        f_event = np.full((1600, 900, 3), 2, dtype=np.uint8)
        f_reward = np.full((1600, 900, 3), 3, dtype=np.uint8)

        class ZeroRemainDriver:
            def __init__(self):
                self.state = 'world'
                self.taps = []

            def screenshot(self):
                return {'world': f_world, 'event': f_event, 'reward': f_reward}[self.state]

            def tap(self, x, y, jitter=4, sleep_time=0.4):
                pt = (int(x), int(y))
                self.taps.append(pt)
                if pt == (381, 1252):
                    self.state = 'event'
                elif pt == (818, 632):
                    self.state = 'reward'
                elif pt == (450, 200):
                    self.state = 'event'
                elif pt == (80, 1490):
                    self.state = 'world'
                return True

            def close_app(self, pkg):
                return True

        class ZeroRemainMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                tag = int(screen[0, 0, 0])
                name = os.path.basename(template_path)
                if tag == 1:
                    if name == 'base_btn.png':
                        return (810, 1520)
                    if name == 'crystal_boss_entry.png':
                        return (381, 1252)
                elif tag == 2:
                    if name == 'crystal_boss_goto_btn.png':
                        return (449, 1465)
                    if name == 'crystal_boss_chest_btn.png':
                        return (818, 632)
                    if name == 'go_back_btn.png':
                        return (80, 1490)
                return None

        class ZeroRemainOCR:
            def extract_texts(self, screen, scan_area=None):
                tag = int(screen[0, 0, 0])
                if tag == 1 and scan_area == alt_main.SIDEBAR_TIMER_SCAN_AREA:
                    return ['01:00:00']
                if tag == 2 and scan_area == alt_main.CRYSTAL_BOSS_ATTEMPTS_OCR_AREA:
                    return ['今日剩余攻击次数0/3']
                return []

        class FakeLaunchTask:
            def __init__(self, driver, **kwargs):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        gather_called = []

        class FakeGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None
                self.last_gather_info = None

            def run(self, available_squads=None):
                gather_called.append(True)
                return False

        reports = []
        sleeps = []
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            drv = ZeroRemainDriver()
            with mock.patch.object(
                alt_main,
                '_interruptible_sleep',
                side_effect=lambda sec, *a, **kw: (sleeps.append(sec), False)[1],
            ):
                ok = alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    matcher=ZeroRemainMatcher(),
                    ocr_engine=ZeroRemainOCR(),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                    report_fn=reports.append,
                )
        self.assertTrue(ok)
        self.assertNotIn((449, 1465), drv.taps)  # 前往 NOT tapped
        self.assertNotIn(30.0, sleeps)
        self.assertEqual(
            drv.taps,
            [(381, 1252), (818, 632), (450, 200), (80, 1490), (810, 1520), (512, 678)],
        )
        self.assertEqual(gather_called, [True])
        self.assertIn('Crystal Boss: 0/3 remaining (chest tapped)', reports[0])

        # Part 2: All 4 squads busy on sidebar -> entry button is NEVER tapped even if visible
        class AllBusyOCR:
            def extract_texts(self, screen, scan_area=None):
                if scan_area == alt_main.SIDEBAR_TIMER_SCAN_AREA:
                    return ['01:00:00', '02:00:00', '03:00:00', '04:00:00']
                return []

        gather_called.clear()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            drv2 = ZeroRemainDriver()
            with mock.patch.object(
                alt_main,
                '_interruptible_sleep',
                side_effect=AssertionError('must not sleep when all 4 squads busy'),
            ):
                ok2 = alt_main.run_cycle(
                    driver=drv2,
                    cfg=cfg,
                    matcher=ZeroRemainMatcher(),
                    ocr_engine=AllBusyOCR(),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                )
        self.assertTrue(ok2)
        self.assertEqual(drv2.taps, [(810, 1520), (512, 678)])
        self.assertEqual(gather_called, [])

    def test_crystal_boss_runs_on_saturday_pause_when_entry_present_and_idle(self):
        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        f_event = np.full((1600, 900, 3), 2, dtype=np.uint8)
        f_boss = np.full((1600, 900, 3), 3, dtype=np.uint8)
        f_atk = np.full((1600, 900, 3), 4, dtype=np.uint8)
        f_disp = np.full((1600, 900, 3), 5, dtype=np.uint8)

        class SatDriver:
            def __init__(self):
                self.state = 'world'
                self.taps = []

            def screenshot(self):
                return {
                    'world': f_world,
                    'event': f_event,
                    'boss': f_boss,
                    'atk': f_atk,
                    'disp': f_disp,
                }[self.state]

            def tap(self, x, y, jitter=4, sleep_time=0.4):
                pt = (int(x), int(y))
                self.taps.append(pt)
                if pt == (381, 1252):
                    self.state = 'event'
                elif pt == (449, 1465):
                    self.state = 'boss'
                elif pt == (450, 750):
                    self.state = 'atk'
                elif pt == (447, 966):
                    self.state = 'disp'
                elif pt == (450, 1400):
                    self.state = 'boss'
                return True

            def close_app(self, pkg):
                return True

        class SatMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                tag = int(screen[0, 0, 0])
                name = os.path.basename(template_path)
                if tag == 1:
                    return {'base_btn.png': (810, 1520), 'crystal_boss_entry.png': (381, 1252)}.get(name)
                if tag == 2:
                    return {'crystal_boss_goto_btn.png': (449, 1465)}.get(name)
                if tag == 3:
                    return {'base_btn.png': (810, 1520)}.get(name)
                if tag == 4:
                    return {'crystal_boss_attack_btn.png': (447, 966)}.get(name)
                if tag == 5:
                    return {'send_out_btn.png': (450, 1400), 'squad_idle_zz.png': (110, 1410)}.get(name)
                return None

        class SatOCR:
            def extract_texts(self, screen, scan_area=None):
                tag = int(screen[0, 0, 0])
                if tag == 2 and scan_area == alt_main.CRYSTAL_BOSS_ATTEMPTS_OCR_AREA:
                    return ['今日剩余攻击次数1/3']
                return []

        class FakeLaunchTask:
            def __init__(self, driver, **kwargs):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class NeverGatherTask:
            def __init__(self, *args, **kwargs):
                raise AssertionError('GatherGoldTask must not run during Saturday pause')

        reports = []
        sat_evening = datetime(2026, 4, 18, 15, 0)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['pause_sat'] = True
            drv = SatDriver()
            with mock.patch.object(
                alt_main, '_interruptible_sleep', side_effect=lambda *a, **kw: False
            ):
                ok = alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    matcher=SatMatcher(),
                    ocr_engine=SatOCR(),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=NeverGatherTask,
                    now_fn=lambda: sat_evening,
                    report_fn=reports.append,
                )
        self.assertTrue(ok)
        self.assertIn((447, 966), drv.taps)
        self.assertIn((450, 1400), drv.taps)
        self.assertIn('Crystal Boss: 1/1 attacks', reports[0])

    def test_crystal_boss_templates_exist_and_readable(self):
        import cv2

        assets_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets')
        for tmpl_name in (
            alt_main.CRYSTAL_BOSS_ENTRY_TEMPLATE,
            alt_main.CRYSTAL_BOSS_GOTO_TEMPLATE,
            alt_main.CRYSTAL_BOSS_ATTACK_TEMPLATE,
            alt_main.CRYSTAL_BOSS_CHEST_TEMPLATE,
            alt_main.CRYSTAL_BOSS_RECORD_CONFIRM_TEMPLATE,
        ):
            tmpl_path = os.path.join(assets_dir, tmpl_name)
            self.assertTrue(os.path.isfile(tmpl_path), f"Missing template: {tmpl_name}")
            img = cv2.imread(tmpl_path)
            self.assertIsNotNone(img, f"Unreadable template: {tmpl_name}")
            self.assertGreater(img.shape[0], 0)
            self.assertGreater(img.shape[1], 0)

    def test_crystal_boss_dismisses_record_confirm_popup_after_attack_return(self):
        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        f_event = np.full((1600, 900, 3), 2, dtype=np.uint8)
        f_boss = np.full((1600, 900, 3), 3, dtype=np.uint8)
        f_atk = np.full((1600, 900, 3), 4, dtype=np.uint8)
        f_disp = np.full((1600, 900, 3), 5, dtype=np.uint8)
        f_record = np.full((1600, 900, 3), 6, dtype=np.uint8)

        class RecordPopupDriver:
            def __init__(self):
                self.state = 'world'
                self.taps = []
                self.dispatches = 0

            def screenshot(self):
                return {
                    'world': f_world,
                    'event': f_event,
                    'boss': f_boss,
                    'atk': f_atk,
                    'disp': f_disp,
                    'record': f_record,
                }[self.state]

            def tap(self, x, y, jitter=4, sleep_time=0.4):
                pt = (int(x), int(y))
                self.taps.append(pt)
                if pt == (381, 1252):
                    self.state = 'event'
                elif pt == (449, 1465):
                    self.state = 'boss'
                elif pt == (450, 750) and self.state == 'boss':
                    self.state = 'atk'
                elif pt == (447, 966):
                    self.state = 'disp'
                elif pt == (450, 1400):
                    self.dispatches += 1
                    # After attack 1 returns, new-record popup appears!
                    self.state = 'record' if self.dispatches == 1 else 'boss'
                elif pt == (449, 1153):
                    self.state = 'boss'
                return True

        class RecordPopupMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                tag = int(screen[0, 0, 0])
                name = os.path.basename(template_path)
                if tag == 1:
                    return {'base_btn.png': (810, 1520), 'crystal_boss_entry.png': (381, 1252)}.get(name)
                if tag == 2:
                    return {'crystal_boss_goto_btn.png': (449, 1465)}.get(name)
                if tag == 3:
                    return {'base_btn.png': (810, 1520)}.get(name)
                if tag == 4:
                    return {'crystal_boss_attack_btn.png': (447, 966)}.get(name)
                if tag == 5:
                    return {'send_out_btn.png': (450, 1400), 'squad_idle_zz.png': (110, 1410)}.get(name)
                if tag == 6:
                    return {'crystal_boss_record_confirm_btn.png': (449, 1153)}.get(name)
                return None

        class RecordOCR:
            def extract_texts(self, screen, scan_area=None):
                if int(screen[0, 0, 0]) == 2 and scan_area == alt_main.CRYSTAL_BOSS_ATTEMPTS_OCR_AREA:
                    return ['今日剩余攻击次数2/3']
                return []

        repo_assets = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets')
        drv = RecordPopupDriver()
        acc = alt_main.resolve_alt_account({'user_id': 'alt1', 'crystal_boss_return_wait': 30.0})
        with mock.patch.object(alt_main, '_interruptible_sleep', side_effect=lambda *a, **kw: False):
            res = alt_main._attack_crystal_boss(
                driver=drv,
                acc=acc,
                assets_dir=repo_assets,
                matcher=RecordPopupMatcher(),
                ocr_engine=RecordOCR(),
                stop_event=None,
                pre_screen=f_world,
            )

        self.assertEqual(res['attacks_dispatched'], 2)
        self.assertEqual(res['status'], 'completed')
        self.assertEqual(
            drv.taps,
            [
                (381, 1252),  # entry
                (449, 1465),  # 前往
                (450, 750),   # boss (attack 1)
                (447, 966),   # attack btn
                (171, 1445),  # select Squad 1
                (450, 1400),  # send_out
                (449, 1153),  # 确定 on 历史新高 popup after attack 1 returns
                (450, 750),   # boss (attack 2)
                (447, 966),   # attack btn
                (171, 1445),  # select Squad 1
                (450, 1400),  # send_out
            ],
        )

    def test_crystal_boss_reopens_entry_taps_chest_and_returns_world_after_all_attacks(self):
        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        f_event = np.full((1600, 900, 3), 2, dtype=np.uint8)
        f_boss = np.full((1600, 900, 3), 3, dtype=np.uint8)
        f_atk = np.full((1600, 900, 3), 4, dtype=np.uint8)
        f_disp = np.full((1600, 900, 3), 5, dtype=np.uint8)
        f_chest_reward = np.full((1600, 900, 3), 6, dtype=np.uint8)

        class PostChestDriver:
            def __init__(self):
                self.state = 'world'
                self.taps = []

            def screenshot(self):
                return {
                    'world': f_world,
                    'event': f_event,
                    'boss': f_boss,
                    'atk': f_atk,
                    'disp': f_disp,
                    'chest_reward': f_chest_reward,
                }[self.state]

            def tap(self, x, y, jitter=4, sleep_time=0.4):
                pt = (int(x), int(y))
                self.taps.append(pt)
                if pt == (381, 1252):
                    self.state = 'event'
                elif pt == (449, 1465):
                    self.state = 'boss'
                elif pt == (450, 750) and self.state == 'boss':
                    self.state = 'atk'
                elif pt == (447, 966):
                    self.state = 'disp'
                elif pt == (450, 1400):
                    self.state = 'boss'
                elif pt == (822, 650):
                    self.state = 'chest_reward'
                elif pt == (450, 200):
                    self.state = 'event'
                elif pt == (80, 1490):
                    self.state = 'world'
                return True

        class PostChestMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                tag = int(screen[0, 0, 0])
                name = os.path.basename(template_path)
                if tag == 1:
                    return {'base_btn.png': (810, 1520), 'crystal_boss_entry.png': (381, 1252)}.get(name)
                if tag == 2:
                    if name == 'crystal_boss_goto_btn.png':
                        return (449, 1465)
                    if name == 'crystal_boss_chest_btn.png' and scan_area == alt_main.CRYSTAL_BOSS_CHEST_SCAN_AREA:
                        return (822, 650)
                    if name == 'go_back_btn.png':
                        return (80, 1490)
                if tag == 3:
                    return {'base_btn.png': (810, 1520), 'crystal_boss_entry.png': (381, 1252)}.get(name)
                if tag == 4:
                    return {'crystal_boss_attack_btn.png': (447, 966)}.get(name)
                if tag == 5:
                    return {'send_out_btn.png': (450, 1400), 'squad_idle_zz.png': (110, 1410)}.get(name)
                return None

        class OneAttackOCR:
            def extract_texts(self, screen, scan_area=None):
                if int(screen[0, 0, 0]) == 2 and scan_area == alt_main.CRYSTAL_BOSS_ATTEMPTS_OCR_AREA:
                    return ['今日剩余攻击次数1/3']
                return []

        repo_assets = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets')
        drv = PostChestDriver()
        acc = alt_main.resolve_alt_account({'user_id': 'alt1', 'crystal_boss_return_wait': 0.0})
        with mock.patch.object(alt_main, '_interruptible_sleep', side_effect=lambda *a, **kw: False):
            res = alt_main._attack_crystal_boss(
                driver=drv,
                acc=acc,
                assets_dir=repo_assets,
                matcher=PostChestMatcher(),
                ocr_engine=OneAttackOCR(),
                stop_event=None,
                pre_screen=f_world,
            )

        self.assertEqual(res['status'], 'completed')
        self.assertEqual(res['attacks_dispatched'], 1)
        self.assertTrue(res['chest_tapped'])
        self.assertEqual(drv.state, 'world')
        self.assertEqual(
            drv.taps,
            [
                (381, 1252),  # initial crystal_boss_entry
                (449, 1465),  # 前往
                (450, 750),   # tap boss
                (447, 966),   # attack btn
                (171, 1445),  # select Squad 1
                (450, 1400),  # send_out
                (381, 1252),  # re-open crystal_boss_entry after attacks finished
                (822, 650),   # tap right-side blue chest
                (450, 200),   # dismiss chest reward popup
                (80, 1490),   # go_back_btn -> return to World Map
            ],
        )
        rep = alt_main.format_cycle_report({
            'user_id': 'alt1',
            'outcome': 'success',
            'launch_ok': True,
            'crystal_boss_detected': True,
            'crystal_boss_attacks': 1,
            'crystal_boss_remaining_before': 1,
            'crystal_boss_total': 3,
            'crystal_boss_chest_tapped': True,
            'crystal_boss_status': 'completed',
        })
        self.assertIn('Crystal Boss: 1/1 attacks (chest tapped)', rep)

    def test_send_telegram_photo_posts_multipart_and_swallows_errors(self):
        img = np.full((60, 40, 3), 123, dtype=np.uint8)
        posted = []

        class _DummyResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=15):
            posted.append((req.full_url, req.get_header('Content-type'), req.data, timeout))
            return _DummyResp()

        cfg = types.SimpleNamespace(
            TELEGRAM_BOT_TOKEN='tok123',
            TELEGRAM_CHAT_ACCESS={101: 'admin', 202: ['alt1'], 303: ['other']},
            TELEGRAM_ALLOWED_CHATS=[],
        )
        sent = alt_main.send_telegram_photo(
            img,
            caption='[AltBot: alt1] Error screenshot: timeout',
            cfg=cfg,
            user_id='alt1',
            urlopen_fn=fake_urlopen,
        )
        self.assertEqual(sent, 2)
        self.assertEqual(len(posted), 2)
        for url, ctype, body, _ in posted:
            self.assertEqual(url, 'https://api.telegram.org/bottok123/sendPhoto')
            self.assertTrue(ctype.startswith('multipart/form-data; boundary='))
            self.assertIn(b'name="photo"; filename="alt_error.jpg"', body)
            self.assertIn(b'Content-Type: image/jpeg', body)
            self.assertIn(b'\xff\xd8', body)  # valid JPEG SOI marker
            self.assertIn(b'Error screenshot: timeout', body)

        # Missing token or empty image returns 0 without network call
        self.assertEqual(alt_main.send_telegram_photo(None, cfg=cfg, urlopen_fn=fake_urlopen), 0)
        cfg_no_tok = types.SimpleNamespace(TELEGRAM_BOT_TOKEN='', TELEGRAM_CHAT_ACCESS={101: 'admin'})
        self.assertEqual(alt_main.send_telegram_photo(img, cfg=cfg_no_tok, urlopen_fn=fake_urlopen), 0)

        # Network errors are swallowed
        def failing_urlopen(req, timeout=15):
            raise RuntimeError('network down')

        self.assertEqual(
            alt_main.send_telegram_photo(img, cfg=cfg, user_id='alt1', urlopen_fn=failing_urlopen),
            0,
        )

    def test_error_captures_screenshot_before_close_sends_after_report_and_exits_45(self):
        call_log = []
        reports = []
        photos = []
        err_frame = np.full((1600, 900, 3), 77, dtype=np.uint8)
        closed_frame = np.full((1600, 900, 3), 11, dtype=np.uint8)

        class ErrorCaptureDriver:
            def __init__(self):
                self.is_closed = False

            def screenshot(self):
                frame = closed_frame if self.is_closed else err_frame
                call_log.append(('screenshot', int(frame[0, 0, 0])))
                return frame

            def close_app(self, pkg):
                self.is_closed = True
                call_log.append(('close_app', pkg))
                return True

        class FailingLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                call_log.append('launch_failed')
                return False

            def is_on_launcher(self, screen):
                return True

        sched = {}
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            drv = ErrorCaptureDriver()
            ok = alt_main.run_cycle(
                driver=drv,
                cfg=cfg,
                matcher=_FakeMatcher({}),
                launch_task_cls=FailingLaunchTask,
                report_fn=lambda txt: (call_log.append('report'), reports.append(txt)),
                photo_report_fn=lambda img, cap: (call_log.append('photo'), photos.append((img, cap))),
                schedule_out=sched,
            )

        self.assertFalse(ok)
        self.assertEqual(sched['outcome'], 'error')
        self.assertEqual(sched['error_msg'], 'Game launch or home screen timeout')
        self.assertEqual(len(reports), 1)
        self.assertEqual(len(photos), 1)
        # Error screenshot must be captured BEFORE close_app (tag 77, not 11)
        self.assertEqual(int(photos[0][0][0, 0, 0]), 77)
        self.assertIn('Game launch or home screen timeout', photos[0][1])
        # Exact ordering: close_app -> report -> photo
        idx_close = call_log.index(('close_app', 'com.fun.lastwar.gp'))
        idx_report = call_log.index('report')
        idx_photo = call_log.index('photo')
        self.assertLess(idx_close, idx_report)
        self.assertLess(idx_report, idx_photo)

        # Supervised run_loop returns EXIT_ALT_ERROR_RETRY (45) when cycle outcome is 'error'
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            paths = alt_main.resolve_alt_paths(cfg)

            def error_cycle(driver, cfg, account=None, activity_logger=None, stop_event=None, schedule_out=None):
                if schedule_out is not None:
                    schedule_out['next_delay'] = 7200.0
                    schedule_out['outcome'] = 'error'
                    schedule_out['error_msg'] = 'Game launch or home screen timeout'
                return False

            rc = alt_main.run_loop(
                driver=_FakeDriver([]),
                cfg=cfg,
                cycle_fn=error_cycle,
                supervised=True,
                clock_fn=lambda: 10.0,
                now_epoch_fn=lambda: 1000.0,
            )
            self.assertEqual(rc, alt_main.EXIT_ALT_ERROR_RETRY)
            self.assertEqual(rc, 45)
            self.assertTrue(os.path.isfile(paths['next_run_path']))

    def test_crystal_boss_incomplete_and_gather_ui_error_mark_cycle_failed_with_screenshot(self):
        # Reproduces the exact 21:33 failure: Crystal Boss stops after 1/2 attacks (attack btn not found)
        # AND Gather fails with search_btn_not_found -> Cycle Failed, error screenshot captured
        # BEFORE base tap/close, existing .next_run preserved when Xi empty, and supervised exit 45.
        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        f_event = np.full((1600, 900, 3), 2, dtype=np.uint8)
        f_boss = np.full((1600, 900, 3), 3, dtype=np.uint8)
        f_atk = np.full((1600, 900, 3), 4, dtype=np.uint8)
        f_disp = np.full((1600, 900, 3), 5, dtype=np.uint8)
        f_stuck = np.full((1600, 900, 3), 88, dtype=np.uint8)
        f_base = np.full((1600, 900, 3), 9, dtype=np.uint8)

        class StuckBossDriver:
            def __init__(self):
                self.state = 'world'
                self.dispatches = 0
                self.closed = False

            def screenshot(self):
                return {
                    'world': f_world,
                    'event': f_event,
                    'boss': f_boss,
                    'atk': f_atk,
                    'disp': f_disp,
                    'stuck': f_stuck,
                    'base': f_base,
                }[self.state]

            def tap(self, x, y, jitter=4, sleep_time=0.4):
                pt = (int(x), int(y))
                if pt == (381, 1252):
                    self.state = 'event'
                elif pt == (449, 1465):
                    self.state = 'boss'
                elif pt == (450, 750) and self.state == 'boss':
                    self.state = 'atk'
                elif pt == (447, 966):
                    self.state = 'disp'
                elif pt == (450, 1400):
                    self.dispatches += 1
                    # Attack 1 leaves an unhandled popup covering boss/search_btn
                    self.state = 'stuck'
                elif pt == (810, 1520):
                    self.state = 'base'
                return True

            def close_app(self, pkg):
                self.closed = True
                return True

        class StuckBossMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                tag = int(screen[0, 0, 0])
                name = os.path.basename(template_path)
                if tag == 1:
                    return {'base_btn.png': (810, 1520), 'crystal_boss_entry.png': (381, 1252)}.get(name)
                if tag == 2:
                    return {'crystal_boss_goto_btn.png': (449, 1465)}.get(name)
                if tag == 3:
                    return {'base_btn.png': (810, 1520)}.get(name)
                if tag == 4:
                    return {'crystal_boss_attack_btn.png': (447, 966)}.get(name)
                if tag == 5:
                    return {'send_out_btn.png': (450, 1400), 'squad_idle_zz.png': (110, 1410)}.get(name)
                if tag == 88:
                    # base_btn still visible in bottom-right even while popup blocks middle/left
                    return {'base_btn.png': (810, 1520)}.get(name)
                return None

        class BossOCR:
            def extract_texts(self, screen, scan_area=None):
                if int(screen[0, 0, 0]) == 2 and scan_area == alt_main.CRYSTAL_BOSS_ATTEMPTS_OCR_AREA:
                    return ['今日剩余攻击次数2/3']
                return []

        class FakeLaunchTask:
            def __init__(self, driver, **kwargs):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class SearchBtnMissingGatherTask:
            def __init__(self, driver, **kwargs):
                self.dispatched_squad = None
                self.last_gather_info = None
                self.last_badge_diag = {}
                self.last_failure_reason = None

            def run(self, available_squads=None):
                self.last_failure_reason = 'search_btn_not_found'
                return False

        reports = []
        photos = []
        sched = {}
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            drv = StuckBossDriver()
            with mock.patch.object(
                alt_main, '_interruptible_sleep', side_effect=lambda *a, **kw: False
            ):
                ok = alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    matcher=StuckBossMatcher(),
                    ocr_engine=BossOCR(),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=SearchBtnMissingGatherTask,
                    report_fn=reports.append,
                    photo_report_fn=lambda img, cap: photos.append((img, cap)),
                    schedule_out=sched,
                )

        self.assertFalse(ok)
        self.assertEqual(sched['outcome'], 'error')
        self.assertFalse(sched['timers_scanned'])
        self.assertIn('Crystal Boss incomplete (1/2 attacks: attack_btn_not_found)', sched['error_msg'])
        self.assertIn('Gather failed (search_btn_not_found)', sched['error_msg'])
        self.assertEqual(len(reports), 1)
        self.assertIn('Cycle Failed', reports[0])
        self.assertNotIn('Cycle Completed', reports[0])
        self.assertIn('Gather: failed (search_btn_not_found)', reports[0])
        self.assertEqual(len(photos), 1)
        # Screenshot captured on stuck screen (tag 88), NOT base view (tag 9)
        self.assertEqual(int(photos[0][0][0, 0, 0]), 88)

    def test_gather_ui_error_vs_all_busy_and_no_mine_found_outcomes(self):
        f_world = np.full((1600, 900, 3), 42, dtype=np.uint8)
        f_base = np.full((1600, 900, 3), 99, dtype=np.uint8)

        class SimpleDriver:
            def __init__(self):
                self.in_base = False

            def screenshot(self):
                return f_base if self.in_base else f_world

            def tap(self, x, y, jitter=4, sleep_time=0.4):
                if (int(x), int(y)) == (810, 1520):
                    self.in_base = True
                return True

            def close_app(self, pkg):
                return True

        class FakeLaunchTask:
            def __init__(self, driver, **kwargs):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class EmptyOCR:
            def extract_texts(self, screen, scan_area=None):
                return []

        def _make_gather_cls(reason, dispatch_first=False):
            class _G:
                def __init__(self, driver, **kwargs):
                    self.dispatched_squad = None
                    self.last_gather_info = None
                    self.last_badge_diag = {}
                    self.last_failure_reason = None
                    self._calls = 0

                def run(self, available_squads=None):
                    self._calls += 1
                    if dispatch_first and self._calls == 1:
                        self.dispatched_squad = 2
                        self.last_gather_info = 'Squad 2 -> Gold Lv.9'
                        return True
                    self.dispatched_squad = None
                    self.last_failure_reason = reason
                    return False

            return _G

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2, 3]
            cfg.ACCOUNTS[1]['dispatch_settle_delay'] = 0.0
            cfg.ACCOUNTS[1]['post_gather_wait'] = 0.0

            # 1. all_busy -> Cycle Completed (not an error)
            r_busy, p_busy, s_busy = [], [], {}
            ok_busy = alt_main.run_cycle(
                driver=SimpleDriver(),
                cfg=cfg,
                matcher=_FakeMatcher({'base_btn.png': (810, 1520)}),
                ocr_engine=EmptyOCR(),
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=_make_gather_cls('all_busy'),
                report_fn=r_busy.append,
                photo_report_fn=lambda img, cap: p_busy.append((img, cap)),
                schedule_out=s_busy,
            )
            self.assertTrue(ok_busy)
            self.assertEqual(s_busy['outcome'], 'success')
            self.assertIn('Cycle Completed', r_busy[0])
            self.assertIn('Gather: all busy / none dispatched', r_busy[0])
            self.assertEqual(p_busy, [])

            # 2. no_mine_found -> Cycle Completed with explicit status (not an error)
            r_none, p_none, s_none = [], [], {}
            ok_none = alt_main.run_cycle(
                driver=SimpleDriver(),
                cfg=cfg,
                matcher=_FakeMatcher({'base_btn.png': (810, 1520)}),
                ocr_engine=EmptyOCR(),
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=_make_gather_cls('no_mine_found'),
                report_fn=r_none.append,
                photo_report_fn=lambda img, cap: p_none.append((img, cap)),
                schedule_out=s_none,
            )
            self.assertTrue(ok_none)
            self.assertEqual(s_none['outcome'], 'success')
            self.assertIn('Cycle Completed', r_none[0])
            self.assertIn('Gather: no gold mine found', r_none[0])
            self.assertEqual(p_none, [])

            # 3. UI error after 1st squad dispatched -> still marks Cycle Failed + captures world screenshot
            r_part, p_part, s_part = [], [], {}
            ok_part = alt_main.run_cycle(
                driver=SimpleDriver(),
                cfg=cfg,
                matcher=_FakeMatcher({'base_btn.png': (810, 1520)}),
                ocr_engine=EmptyOCR(),
                launch_task_cls=FakeLaunchTask,
                gather_task_cls=_make_gather_cls('search_popup_not_opened', dispatch_first=True),
                report_fn=r_part.append,
                photo_report_fn=lambda img, cap: p_part.append((img, cap)),
                schedule_out=s_part,
            )
            self.assertFalse(ok_part)
            self.assertEqual(s_part['outcome'], 'error')
            self.assertIn('Gather failed (search_popup_not_opened)', s_part['error_msg'])
            self.assertIn('Cycle Failed', r_part[0])
            self.assertEqual(len(p_part), 1)
            self.assertEqual(int(p_part[0][0][0, 0, 0]), 42)

    def test_crystal_boss_all_busy_on_dispatch_is_not_treated_as_cycle_error(self):
        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        f_event = np.full((1600, 900, 3), 2, dtype=np.uint8)
        f_boss = np.full((1600, 900, 3), 3, dtype=np.uint8)
        f_atk = np.full((1600, 900, 3), 4, dtype=np.uint8)
        f_disp = np.full((1600, 900, 3), 5, dtype=np.uint8)

        class BusyBossDriver:
            def __init__(self):
                self.state = 'world'

            def screenshot(self):
                return {
                    'world': f_world,
                    'event': f_event,
                    'boss': f_boss,
                    'atk': f_atk,
                    'disp': f_disp,
                }[self.state]

            def tap(self, x, y, jitter=4, sleep_time=0.4):
                pt = (int(x), int(y))
                if pt == (381, 1252):
                    self.state = 'event'
                elif pt == (449, 1465):
                    self.state = 'boss'
                elif pt == (450, 750):
                    self.state = 'atk'
                elif pt == (447, 966):
                    self.state = 'disp'
                return True

            def press_back(self):
                self.state = 'boss'
                return True

            def close_app(self, pkg):
                return True

        class BusyBossMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                tag = int(screen[0, 0, 0])
                name = os.path.basename(template_path)
                if tag == 1:
                    return {'base_btn.png': (810, 1520), 'crystal_boss_entry.png': (381, 1252)}.get(name)
                if tag == 2:
                    return {'crystal_boss_goto_btn.png': (449, 1465)}.get(name)
                if tag == 3:
                    return {'base_btn.png': (810, 1520)}.get(name)
                if tag == 4:
                    return {'crystal_boss_attack_btn.png': (447, 966)}.get(name)
                if tag == 5:
                    # All squads busy on Dispatch screen
                    return {'squad_busy_arrow.png': (110, 1410)}.get(name)
                return None

        class BossOCR:
            def extract_texts(self, screen, scan_area=None):
                if int(screen[0, 0, 0]) == 2 and scan_area == alt_main.CRYSTAL_BOSS_ATTEMPTS_OCR_AREA:
                    return ['今日剩余攻击次数2/3']
                return []

        class FakeLaunchTask:
            def __init__(self, driver, **kwargs):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class BusyGatherTask:
            def __init__(self, driver, **kwargs):
                self.last_failure_reason = None

            def run(self, available_squads=None):
                self.last_failure_reason = 'all_busy'
                return False

        reports = []
        photos = []
        sched = {}
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            with mock.patch.object(
                alt_main, '_interruptible_sleep', side_effect=lambda *a, **kw: False
            ):
                ok = alt_main.run_cycle(
                    driver=BusyBossDriver(),
                    cfg=cfg,
                    matcher=BusyBossMatcher(),
                    ocr_engine=BossOCR(),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=BusyGatherTask,
                    report_fn=reports.append,
                    photo_report_fn=lambda img, cap: photos.append((img, cap)),
                    schedule_out=sched,
                )
        self.assertTrue(ok)
        self.assertEqual(sched['outcome'], 'success')
        self.assertIn('Cycle Completed', reports[0])
        self.assertIn('Crystal Boss: all_busy', reports[0])
        self.assertEqual(photos, [])

    def test_report_crash_screenshot_and_cli_crash_report_mode(self):
        call_log = []
        reports = []
        photos = []
        crash_frame = np.full((1600, 900, 3), 66, dtype=np.uint8)
        closed_frame = np.full((1600, 900, 3), 12, dtype=np.uint8)

        class CrashDriver:
            def __init__(self):
                self.is_closed = False
                self.driver_closed = False

            def screenshot(self):
                frame = closed_frame if self.is_closed else crash_frame
                call_log.append(('screenshot', int(frame[0, 0, 0])))
                return frame

            def close_app(self, pkg):
                self.is_closed = True
                call_log.append(('close_app', pkg))
                return True

            def close(self):
                self.driver_closed = True
                call_log.append('driver_close')

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            drv = CrashDriver()
            n = alt_main.report_crash_screenshot(
                cfg=cfg,
                reason='exit code 139',
                driver_builder=lambda acc, c: drv,
                report_fn=lambda txt: (call_log.append('report'), reports.append(txt)),
                photo_report_fn=lambda img, cap: (call_log.append('photo'), photos.append((img, cap))),
            )

        self.assertEqual(n, 1)
        self.assertTrue(drv.driver_closed)
        self.assertEqual(len(reports), 1)
        self.assertIn('[AltBot: alt_test] Process Crashed', reports[0])
        self.assertIn('Error: exit code 139', reports[0])
        self.assertIn('App Closed: Yes', reports[0])
        self.assertEqual(len(photos), 1)
        # Screenshot captured BEFORE close_app
        self.assertEqual(int(photos[0][0][0, 0, 0]), 66)
        self.assertIn('Crash screenshot: exit code 139', photos[0][1])
        self.assertEqual(
            call_log,
            [
                ('screenshot', 66),
                ('close_app', 'com.fun.lastwar.gp'),
                'driver_close',
                'report',
                'photo',
            ],
        )

        # CLI --crash-report runs crash report and exits 0 without starting run_loop
        called_with = []
        orig_stdout, orig_stderr = sys.stdout, sys.stderr
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            try:
                with mock.patch.object(
                    alt_main,
                    'report_crash_screenshot',
                    side_effect=lambda **kw: called_with.append(kw) or 1,
                ), mock.patch.object(
                    alt_main,
                    'run_loop',
                    side_effect=AssertionError('run_loop must not run in --crash-report mode'),
                ):
                    rc = alt_main.main(['--crash-report', 'exit code 1'], cfg=cfg)
            finally:
                sys.stdout = orig_stdout
                sys.stderr = orig_stderr
                for name in ('piggy_bot.file', 'mumu_ipc'):
                    lg = logging.getLogger(name)
                    for h in list(lg.handlers):
                        lg.removeHandler(h)
                        try:
                            h.close()
                        except Exception:
                            pass
        self.assertEqual(rc, 0)
        self.assertEqual(len(called_with), 1)
        self.assertEqual(called_with[0]['reason'], 'exit code 1')


class TestAltAllianceTechAndGifts(unittest.TestCase):
    def test_parse_alliance_tech_donations(self):
        self.assertEqual(alt_main._parse_alliance_tech_donations(['捐献次数:14/30']), (14, 30))
        self.assertEqual(alt_main._parse_alliance_tech_donations(['捐献次数: 0 / 30']), (0, 30))
        self.assertEqual(alt_main._parse_alliance_tech_donations(['捐獻次數:5/20']), (5, 20))
        self.assertEqual(alt_main._parse_alliance_tech_donations(['捐献次数', '8']), (8, None))
        self.assertEqual(alt_main._parse_alliance_tech_donations(['次数：无限']), (None, None))
        self.assertEqual(alt_main._parse_alliance_tech_donations(['14/999']), (None, None))
        self.assertEqual(alt_main._parse_alliance_tech_donations(['00:01:40', '可捐獻']), (0, None))
        self.assertEqual(alt_main._parse_alliance_tech_donations(['00:15:54', '可捐献']), (0, None))
        self.assertEqual(alt_main._parse_alliance_tech_donations([]), (None, None))

    def test_full_alliance_tech_and_gifts_flow_before_exit(self):
        call_log = []
        state = {'screen': 'base'}

        def _frame_for(tag):
            code = {
                'base': 1,
                'alliance_menu': 2,
                'tech_page': 3,
                'tech_detail': 4,
                'gifts_normal': 5,
                'gifts_normal_after_claim': 6,
                'gifts_advanced': 7,
                'gifts_done': 8,
                'menu_after_gifts': 9,
                'base_after_alliance': 10,
            }[tag]
            return np.full((1600, 900, 3), code, dtype=np.uint8)

        class StateDriver:
            def screenshot(self):
                return _frame_for(state['screen'])

            def tap(self, x, y, jitter=4, sleep_time=0.4):
                pt = (int(x), int(y))
                call_log.append(('tap', pt[0], pt[1]))
                if pt == (817, 1138) and state['screen'] == 'base':
                    state['screen'] = 'alliance_menu'
                elif pt == (650, 1067) and state['screen'] == 'alliance_menu':
                    state['screen'] = 'tech_page'
                elif pt == (342, 699) and state['screen'] == 'tech_page':
                    state['screen'] = 'tech_detail'
                elif pt == (830, 278) and state['screen'] == 'tech_detail':
                    state['screen'] = 'tech_page'
                elif pt == (833, 194) and state['screen'] == 'tech_page':
                    state['screen'] = 'alliance_menu'
                elif pt == (232, 927) and state['screen'] == 'alliance_menu':
                    state['screen'] = 'gifts_normal'
                elif pt == (446, 1488) and state['screen'] == 'gifts_normal':
                    state['screen'] = 'gifts_normal_after_claim'
                elif pt == (665, 391) and state['screen'] == 'gifts_normal_after_claim':
                    state['screen'] = 'gifts_advanced'
                elif pt == (719, 1487) and state['screen'] == 'gifts_advanced':
                    state['screen'] = 'gifts_done'
                elif pt == (70, 1513) and state['screen'] == 'gifts_done':
                    state['screen'] = 'menu_after_gifts'
                elif pt == (73, 1491) and state['screen'] == 'menu_after_gifts':
                    state['screen'] = 'base_after_alliance'
                return True

            def close_app(self, pkg):
                call_log.append(('close_app', pkg))
                return True

        class StateMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                code = int(screen[0, 0, 0])
                if code == 1 and name == 'base_btn.png':
                    return (111, 222)
                if code == 1 and name == 'alliance_entry.png':
                    return (817, 1138)
                if code == 3 and name == 'alliance_tech_like_icon.png':
                    return (342, 699)
                if code == 4 and name == 'contribute_btn.png':
                    if scan_area == alt_main.ALLIANCE_TECH_CONTRIBUTE_BTN_AREA:
                        return (630, 1182)
                if code == 4 and name == 'general_close_btn.png':
                    if scan_area == alt_main.ALLIANCE_TECH_DETAIL_CLOSE_AREA:
                        return (830, 278)
                if code == 3 and name == 'general_close_btn.png':
                    if scan_area == alt_main.ALLIANCE_TECH_PAGE_CLOSE_AREA:
                        return (833, 194)
                if code == 5 and name == 'alliance_gift_claim_all_btn.png':
                    return (446, 1488)
                if code == 6 and name == 'alliance_gift_advanced_tab.png':
                    return (665, 391)
                if code == 7 and name == 'alliance_gift_claim_all_advanced_btn.png':
                    if scan_area == alt_main.ALLIANCE_GIFT_ADVANCED_CLAIM_AREA:
                        return (719, 1487)
                if code == 8 and name == 'go_back_btn.png':
                    return (70, 1513)
                if code == 9 and name == 'go_back_btn.png':
                    return (73, 1491)
                if code == 10 and name == 'world_btn.png':
                    return (806, 1529)
                if code == 10 and name == 'help_btn.png' and scan_area == alt_main.HELP_BTN_SCAN_AREA:
                    return (760, 1120)
                return None

        class StateOCR:
            def get_text_position(self, image, target_text, scan_area=None):
                code = int(image[0, 0, 0])
                if code == 2 and scan_area == alt_main.ALLIANCE_MENU_BUTTONS_AREA:
                    if target_text == '同盟科技':
                        return [565, 1038, 735, 1096]
                    if target_text == '同盟礼物':
                        return [150, 901, 315, 953]
                return None

            def extract_texts(self, image, scan_area=None):
                code = int(image[0, 0, 0])
                if code == 4 and scan_area == alt_main.ALLIANCE_TECH_COUNT_OCR_AREA:
                    return ['捐献次数:3/30']
                return []

        class FakeLaunchTask:
            def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        class FakeGatherTask:
            def __init__(self, driver, **kwargs):
                self.last_gather_info = None
                self.dispatched_squad = None

            def run(self, available_squads=None):
                return False

        reports = []
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = []
            with mock.patch.object(
                alt_main, '_interruptible_sleep', side_effect=lambda *a, **kw: False
            ):
                ok = alt_main.run_cycle(
                    driver=StateDriver(),
                    cfg=cfg,
                    matcher=StateMatcher(),
                    ocr_engine=StateOCR(),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=FakeGatherTask,
                    report_fn=reports.append,
                )

        self.assertTrue(ok)
        self.assertEqual(
            call_log,
            [
                ('tap', 111, 222),   # base_btn
                ('tap', 512, 678),   # gold_mine_pos
                ('tap', 817, 1138),  # alliance_entry
                ('tap', 650, 1067),  # 同盟科技 (OCR)
                ('tap', 342, 699),   # alliance_tech_like_icon
                ('tap', 630, 1182),  # contribute_btn #1
                ('tap', 630, 1182),  # contribute_btn #2
                ('tap', 630, 1182),  # contribute_btn #3
                ('tap', 830, 278),   # general_close_btn (detail)
                ('tap', 833, 194),   # general_close_btn (tech page)
                ('tap', 232, 927),   # 同盟礼物 (OCR)
                ('tap', 446, 1488),  # 一键领取 (normal)
                ('tap', 450, 800),   # center tap after normal claim
                ('tap', 665, 391),   # 高级 tab
                ('tap', 719, 1487),  # 全部领取 (advanced)
                ('tap', 450, 800),   # center tap after advanced claim
                ('tap', 70, 1513),   # go_back_btn (gifts -> alliance menu)
                ('tap', 73, 1491),   # go_back_btn (alliance menu -> base)
                ('tap', 760, 1120),  # help_btn before exit
                ('close_app', 'com.fun.lastwar.gp'),
            ],
        )
        self.assertIn('Alliance Tech: donated 3/30', reports[0])
        self.assertIn('Alliance Gifts: normal+advanced', reports[0])
        self.assertIn('Alliance Help: Tapped', reports[0])

    def test_alliance_routine_exits_immediately_when_tech_ocr_not_found(self):
        taps = []
        frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        class Driver:
            def screenshot(self):
                return frame

            def tap(self, x, y):
                taps.append((int(x), int(y)))
                return True

        class EmptyOCR:
            def get_text_position(self, image, target_text, scan_area=None):
                return None

            def extract_texts(self, image, scan_area=None):
                return []

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        assets_dir = os.path.join(repo_root, 'assets')
        matcher = _FakeMatcher({'alliance_entry.png': (817, 1138)})
        fake_clock = [0.0]

        def advance_sleep(sec, stop_event=None):
            fake_clock[0] += max(0.5, float(sec))
            return False

        with (
            mock.patch.object(alt_main, '_interruptible_sleep', side_effect=advance_sleep),
            mock.patch.object(alt_main.time, 'monotonic', side_effect=lambda: fake_clock[0]),
        ):
            res = alt_main._run_alliance_tech_and_gifts(
                driver=Driver(),
                assets_dir=assets_dir,
                matcher=matcher,
                ocr_engine=EmptyOCR(),
                stop_event=None,
            )

        self.assertTrue(res['entered'])
        self.assertFalse(res['tech_found'])
        self.assertEqual(res['tech_donated'], 0)
        self.assertFalse(res['gifts_opened'])
        self.assertEqual(taps, [(817, 1138)])

    def test_alliance_routine_zero_donations_skips_normal_claim_and_claims_advanced_template(self):
        taps = []
        state = {'screen': 'base'}

        def _frame(code):
            return np.full((1600, 900, 3), code, dtype=np.uint8)

        code_map = {
            'base': 1,
            'menu': 2,
            'tech': 3,
            'detail': 4,
            'gifts_norm': 5,
            'gifts_adv': 6,
            'gifts_done': 7,
        }

        class Driver:
            def screenshot(self):
                return _frame(code_map[state['screen']])

            def tap(self, x, y):
                pt = (int(x), int(y))
                taps.append(pt)
                if pt == (817, 1138):
                    state['screen'] = 'menu'
                elif pt == (650, 1067):
                    state['screen'] = 'tech'
                elif pt == (342, 699):
                    state['screen'] = 'detail'
                elif pt == (830, 278):
                    state['screen'] = 'tech'
                elif pt == (833, 194):
                    state['screen'] = 'menu'
                elif pt == (232, 927):
                    state['screen'] = 'gifts_norm'
                elif pt == (665, 391):
                    state['screen'] = 'gifts_adv'
                elif pt == (719, 1487):
                    state['screen'] = 'gifts_done'
                return True

        class Matcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                code = int(screen[0, 0, 0])
                if code == 1 and name == 'alliance_entry.png':
                    return (817, 1138)
                if code == 3 and name == 'alliance_tech_like_icon.png':
                    return (342, 699)
                if code == 4 and name == 'contribute_btn.png':
                    return (630, 1182)
                if code == 4 and name == 'general_close_btn.png' and scan_area == alt_main.ALLIANCE_TECH_DETAIL_CLOSE_AREA:
                    return (830, 278)
                if code == 3 and name == 'general_close_btn.png' and scan_area == alt_main.ALLIANCE_TECH_PAGE_CLOSE_AREA:
                    return (833, 194)
                if code == 5 and name == 'alliance_gift_advanced_tab.png':
                    return (665, 391)
                if code == 6 and name == 'alliance_gift_claim_all_advanced_btn.png' and scan_area == alt_main.ALLIANCE_GIFT_ADVANCED_CLAIM_AREA:
                    return (719, 1487)
                return None

        class OCR:
            def get_text_position(self, image, target_text, scan_area=None):
                code = int(image[0, 0, 0])
                if code == 2 and target_text == '同盟科技':
                    return [565, 1038, 735, 1096]
                if code == 2 and target_text == '同盟礼物':
                    return [150, 901, 315, 953]
                return None

            def extract_texts(self, image, scan_area=None):
                if int(image[0, 0, 0]) == 4:
                    return ['捐献次数:0/30']
                return []

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        assets_dir = os.path.join(repo_root, 'assets')
        fake_clock = [0.0]

        def advance_sleep(sec, stop_event=None):
            fake_clock[0] += max(0.5, float(sec))
            return False

        with (
            mock.patch.object(alt_main, '_interruptible_sleep', side_effect=advance_sleep),
            mock.patch.object(alt_main.time, 'monotonic', side_effect=lambda: fake_clock[0]),
        ):
            res = alt_main._run_alliance_tech_and_gifts(
                driver=Driver(),
                assets_dir=assets_dir,
                matcher=Matcher(),
                ocr_engine=OCR(),
                stop_event=None,
            )

        self.assertTrue(res['tech_found'])
        self.assertEqual(res['tech_remaining_before'], 0)
        self.assertEqual(res['tech_donated'], 0)
        self.assertNotIn((630, 1182), taps)
        self.assertFalse(res['gifts_normal_claimed'])
        self.assertTrue(res['gifts_advanced_claimed'])
        # No center tap for skipped normal claim; one center tap after advanced claim
        self.assertEqual(taps.count((450, 800)), 1)
        self.assertEqual(taps[-2:], [(719, 1487), (450, 800)])

    def test_alliance_routine_no_like_icon_closes_tech_page_once_and_continues_to_gifts(self):
        taps = []
        state = {'screen': 'base'}
        code_map = {
            'base': 1,
            'menu': 2,
            'tech': 3,
            'gifts_norm': 4,
            'gifts_adv': 5,
            'gifts_done': 6,
        }

        class Driver:
            def screenshot(self):
                return np.full((1600, 900, 3), code_map[state['screen']], dtype=np.uint8)

            def tap(self, x, y):
                pt = (int(x), int(y))
                taps.append(pt)
                if pt == (817, 1138):
                    state['screen'] = 'menu'
                elif pt == (650, 1067):
                    state['screen'] = 'tech'
                elif pt == (833, 194):
                    state['screen'] = 'menu'
                elif pt == (232, 927):
                    state['screen'] = 'gifts_norm'
                elif pt == (665, 391):
                    state['screen'] = 'gifts_adv'
                elif pt == (719, 1487):
                    state['screen'] = 'gifts_done'
                return True

        class Matcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                code = int(screen[0, 0, 0])
                if code == 1 and name == 'alliance_entry.png':
                    return (817, 1138)
                # No alliance_tech_like_icon.png on tech page (code == 3)
                if code == 3 and name == 'general_close_btn.png' and scan_area == alt_main.ALLIANCE_TECH_PAGE_CLOSE_AREA:
                    return (833, 194)
                if code == 4 and name == 'alliance_gift_advanced_tab.png':
                    return (665, 391)
                if code == 5 and name == 'alliance_gift_claim_all_advanced_btn.png' and scan_area == alt_main.ALLIANCE_GIFT_ADVANCED_CLAIM_AREA:
                    return (719, 1487)
                return None

        class OCR:
            def get_text_position(self, image, target_text, scan_area=None):
                code = int(image[0, 0, 0])
                if code == 2 and target_text == '同盟科技':
                    return [565, 1038, 735, 1096]
                if code == 2 and target_text == '同盟礼物':
                    return [150, 901, 315, 953]
                return None

            def extract_texts(self, image, scan_area=None):
                return []

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        assets_dir = os.path.join(repo_root, 'assets')
        fake_clock = [0.0]

        def advance_sleep(sec, stop_event=None):
            fake_clock[0] += max(0.5, float(sec))
            return False

        with (
            mock.patch.object(alt_main, '_interruptible_sleep', side_effect=advance_sleep),
            mock.patch.object(alt_main.time, 'monotonic', side_effect=lambda: fake_clock[0]),
        ):
            res = alt_main._run_alliance_tech_and_gifts(
                driver=Driver(),
                assets_dir=assets_dir,
                matcher=Matcher(),
                ocr_engine=OCR(),
                stop_event=None,
            )

        self.assertTrue(res['tech_found'])
        self.assertEqual(res['tech_donated'], 0)
        self.assertTrue(res['gifts_opened'])
        self.assertTrue(res['gifts_advanced_claimed'])
        self.assertEqual(
            taps,
            [
                (817, 1138),  # alliance_entry
                (650, 1067),  # 同盟科技
                (833, 194),   # general_close_btn clicked once to exit tech page
                (232, 927),   # 同盟礼物
                (665, 391),   # 高级
                (719, 1487),  # 全部领取
                (450, 800),   # center tap
            ],
        )

    def test_alliance_routine_loops_contribute_btn_rmd_20_times_after_donations(self):
        taps = []
        rmd_calls = [0]
        match_on_calls = {1, 3, 5, 10, 20}
        state = {'screen': 'base'}
        code_map = {
            'base': 1,
            'menu': 2,
            'tech': 3,
            'detail': 4,
        }

        class Driver:
            def screenshot(self):
                return np.full((1600, 900, 3), code_map[state['screen']], dtype=np.uint8)

            def tap(self, x, y):
                pt = (int(x), int(y))
                taps.append(pt)
                if pt == (817, 1138):
                    state['screen'] = 'menu'
                elif pt == (650, 1067):
                    state['screen'] = 'tech'
                elif pt == (342, 699):
                    state['screen'] = 'detail'
                elif pt == (830, 278):
                    state['screen'] = 'tech'
                elif pt == (833, 194):
                    state['screen'] = 'menu'
                return True

        class Matcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                code = int(screen[0, 0, 0])
                if code == 1 and name == 'alliance_entry.png':
                    return (817, 1138)
                if code == 3 and name == 'alliance_tech_like_icon.png':
                    return (342, 699)
                if code == 4 and name == 'contribute_btn.png' and scan_area == alt_main.ALLIANCE_TECH_CONTRIBUTE_BTN_AREA:
                    return (630, 1182)
                if code == 4 and name == 'general_close_btn.png' and scan_area == alt_main.ALLIANCE_TECH_DETAIL_CLOSE_AREA:
                    return (830, 278)
                if code == 3 and name == 'general_close_btn.png' and scan_area == alt_main.ALLIANCE_TECH_PAGE_CLOSE_AREA:
                    return (833, 194)
                return None

            def find_template_color(self, screen, template_path, threshold=0.82, scan_area=None, scale=1.0):
                name = os.path.basename(template_path)
                code = int(screen[0, 0, 0])
                if code == 4 and name == 'contribute_btn_rmd.png':
                    rmd_calls[0] += 1
                    if rmd_calls[0] in match_on_calls:
                        return (630, 1185)
                return None

        class OCR:
            def get_text_position(self, image, target_text, scan_area=None):
                code = int(image[0, 0, 0])
                if code == 2 and target_text == '同盟科技':
                    return [565, 1038, 735, 1096]
                return None

            def extract_texts(self, image, scan_area=None):
                if int(image[0, 0, 0]) == 4:
                    return ['捐献次数:3/30']
                return []

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        assets_dir = os.path.join(repo_root, 'assets')
        fake_clock = [0.0]

        def advance_sleep(sec, stop_event=None):
            fake_clock[0] += max(0.5, float(sec))
            return False

        with (
            mock.patch.object(alt_main, '_interruptible_sleep', side_effect=advance_sleep),
            mock.patch.object(alt_main.time, 'monotonic', side_effect=lambda: fake_clock[0]),
        ):
            res = alt_main._run_alliance_tech_and_gifts(
                driver=Driver(),
                assets_dir=assets_dir,
                matcher=Matcher(),
                ocr_engine=OCR(),
                stop_event=None,
            )

        self.assertEqual(rmd_calls[0], 20)
        self.assertEqual(res['tech_donated'], 3)
        self.assertEqual(res['tech_rmd_tapped'], 5)
        self.assertEqual(
            taps,
            [
                (817, 1138),  # alliance_entry
                (650, 1067),  # 同盟科技
                (342, 699),   # alliance_tech_like_icon
                (630, 1182),  # contribute_btn #1
                (630, 1182),  # contribute_btn #2
                (630, 1182),  # contribute_btn #3
                (630, 1185),  # contribute_btn_rmd #1
                (630, 1185),  # contribute_btn_rmd #2
                (630, 1185),  # contribute_btn_rmd #3
                (630, 1185),  # contribute_btn_rmd #4
                (630, 1185),  # contribute_btn_rmd #5
                (830, 278),   # general_close_btn (detail)
                (833, 194),   # general_close_btn (tech page)
            ],
        )

    def test_alliance_routine_rmd_count_zero_skips_rmd_and_custom_interval_slows_taps(self):
        taps = []
        rmd_calls = [0]
        sleep_calls = []
        state = {'screen': 'base'}
        code_map = {'base': 1, 'menu': 2, 'tech': 3, 'detail': 4}

        class Driver:
            def screenshot(self):
                return np.full((1600, 900, 3), code_map[state['screen']], dtype=np.uint8)

            def tap(self, x, y):
                pt = (int(x), int(y))
                taps.append(pt)
                if pt == (817, 1138):
                    state['screen'] = 'menu'
                elif pt == (650, 1067):
                    state['screen'] = 'tech'
                elif pt == (342, 699):
                    state['screen'] = 'detail'
                elif pt == (830, 278):
                    state['screen'] = 'tech'
                elif pt == (833, 194):
                    state['screen'] = 'menu'
                return True

        class Matcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                code = int(screen[0, 0, 0])
                if code == 1 and name == 'alliance_entry.png':
                    return (817, 1138)
                if code == 3 and name == 'alliance_tech_like_icon.png':
                    return (342, 699)
                if code == 4 and name == 'contribute_btn.png' and scan_area == alt_main.ALLIANCE_TECH_CONTRIBUTE_BTN_AREA:
                    return (630, 1182)
                if code == 4 and name == 'general_close_btn.png' and scan_area == alt_main.ALLIANCE_TECH_DETAIL_CLOSE_AREA:
                    return (830, 278)
                if code == 3 and name == 'general_close_btn.png' and scan_area == alt_main.ALLIANCE_TECH_PAGE_CLOSE_AREA:
                    return (833, 194)
                return None

            def find_template_color(self, screen, template_path, threshold=0.82, scan_area=None, scale=1.0):
                if int(screen[0, 0, 0]) == 4 and os.path.basename(template_path) == 'contribute_btn_rmd.png':
                    rmd_calls[0] += 1
                    return (630, 1185) if rmd_calls[0] in (1, 3) else None
                return None

        class OCR:
            def get_text_position(self, image, target_text, scan_area=None):
                if int(image[0, 0, 0]) == 2 and target_text == '同盟科技':
                    return [565, 1038, 735, 1096]
                return None

            def extract_texts(self, image, scan_area=None):
                return ['捐献次数:2/30'] if int(image[0, 0, 0]) == 4 else []

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        assets_dir = os.path.join(repo_root, 'assets')
        fake_clock = [0.0]

        def advance_sleep(sec, stop_event=None):
            sleep_calls.append(float(sec))
            fake_clock[0] += max(0.5, float(sec))
            return False

        # 1) rmd_count=0 -> normal donations run, contribute_btn_rmd is NEVER queried or tapped
        with (
            mock.patch.object(alt_main, '_interruptible_sleep', side_effect=advance_sleep),
            mock.patch.object(alt_main.time, 'monotonic', side_effect=lambda: fake_clock[0]),
        ):
            res0 = alt_main._run_alliance_tech_and_gifts(
                driver=Driver(),
                assets_dir=assets_dir,
                matcher=Matcher(),
                ocr_engine=OCR(),
                stop_event=None,
                donate_enabled=True,
                rmd_count=0,
            )
        self.assertEqual(res0['tech_donated'], 2)
        self.assertEqual(res0['tech_rmd_tapped'], 0)
        self.assertEqual(rmd_calls[0], 0)
        self.assertNotIn((630, 1185), taps)

        # 2) rmd_count=4, rmd_interval=0.8 -> 4 checks, 2 taps use 0.8s sleep, 2 misses use 0.35s sleep
        taps.clear()
        sleep_calls.clear()
        state['screen'] = 'base'
        with (
            mock.patch.object(alt_main, '_interruptible_sleep', side_effect=advance_sleep),
            mock.patch.object(alt_main.time, 'monotonic', side_effect=lambda: fake_clock[0]),
        ):
            res4 = alt_main._run_alliance_tech_and_gifts(
                driver=Driver(),
                assets_dir=assets_dir,
                matcher=Matcher(),
                ocr_engine=OCR(),
                stop_event=None,
                donate_enabled=True,
                rmd_count=4,
                rmd_interval=0.8,
            )
        self.assertEqual(rmd_calls[0], 4)
        self.assertEqual(res4['tech_rmd_tapped'], 2)
        self.assertGreaterEqual(sleep_calls.count(0.8), 2)
        self.assertEqual(sleep_calls.count(0.35), 2)

    def test_alliance_routine_donate_disabled_skips_tech_but_claims_gifts_and_reports(self):
        taps = []
        state = {'screen': 'base'}
        code_map = {'base': 1, 'menu': 2, 'gifts_norm': 3, 'gifts_adv': 4, 'gifts_done': 5}

        class Driver:
            def screenshot(self):
                return np.full((1600, 900, 3), code_map[state['screen']], dtype=np.uint8)

            def tap(self, x, y):
                pt = (int(x), int(y))
                taps.append(pt)
                if pt == (817, 1138):
                    state['screen'] = 'menu'
                elif pt == (232, 927):
                    state['screen'] = 'gifts_norm'
                elif pt == (665, 391):
                    state['screen'] = 'gifts_adv'
                elif pt == (719, 1487):
                    state['screen'] = 'gifts_done'
                return True

        class Matcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                code = int(screen[0, 0, 0])
                if code == 1 and name == 'alliance_entry.png':
                    return (817, 1138)
                if code == 3 and name == 'alliance_gift_advanced_tab.png':
                    return (665, 391)
                if code == 4 and name == 'alliance_gift_claim_all_advanced_btn.png' and scan_area == alt_main.ALLIANCE_GIFT_ADVANCED_CLAIM_AREA:
                    return (719, 1487)
                return None

        class OCR:
            def get_text_position(self, image, target_text, scan_area=None):
                if int(image[0, 0, 0]) == 2 and target_text == '同盟礼物':
                    return [150, 901, 315, 953]
                if int(image[0, 0, 0]) == 2 and target_text == '同盟科技':
                    raise AssertionError('同盟科技 OCR should not be called when donate_enabled=False')
                return None

            def extract_texts(self, image, scan_area=None):
                return []

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        assets_dir = os.path.join(repo_root, 'assets')
        fake_clock = [0.0]

        def advance_sleep(sec, stop_event=None):
            fake_clock[0] += max(0.5, float(sec))
            return False

        with (
            mock.patch.object(alt_main, '_interruptible_sleep', side_effect=advance_sleep),
            mock.patch.object(alt_main.time, 'monotonic', side_effect=lambda: fake_clock[0]),
        ):
            res = alt_main._run_alliance_tech_and_gifts(
                driver=Driver(),
                assets_dir=assets_dir,
                matcher=Matcher(),
                ocr_engine=OCR(),
                stop_event=None,
                donate_enabled=False,
                rmd_count=20,
            )

        self.assertTrue(res['tech_disabled'])
        self.assertFalse(res['tech_found'])
        self.assertTrue(res['gifts_opened'])
        self.assertTrue(res['gifts_advanced_claimed'])
        report = alt_main.format_cycle_report({
            'user_id': 'alt1',
            'outcome': 'success',
            'launch_ok': True,
            'alliance_tech_disabled': True,
            'alliance_tech_found': False,
            'alliance_gifts_opened': True,
            'alliance_gifts_normal_claimed': False,
            'alliance_gifts_advanced_claimed': True,
            'app_closed': True,
        })
        self.assertIn('Alliance Tech: disabled', report)
        self.assertIn('Alliance Gifts: advanced', report)

    def test_find_template_color_distinguishes_contribute_btn_and_rmd(self):
        import cv2
        from vision.matcher import TemplateMatcher

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        btn_path = os.path.join(repo_root, 'assets', 'contribute_btn.png')
        rmd_path = os.path.join(repo_root, 'assets', 'contribute_btn_rmd.png')
        btn_img = cv2.imread(btn_path)
        rmd_img = cv2.imread(rmd_path)
        self.assertIsNotNone(btn_img)
        self.assertIsNotNone(rmd_img)

        # Canvas with only green contribute_btn -> must NOT match yellow contribute_btn_rmd
        green_canvas = np.zeros((1600, 900, 3), dtype=np.uint8)
        gh, gw = btn_img.shape[:2]
        green_canvas[1150:1150 + gh, 500:500 + gw] = btn_img
        self.assertIsNone(
            TemplateMatcher.find_template_color(green_canvas, rmd_path, threshold=0.85)
        )

        # Canvas with yellow contribute_btn_rmd -> must match at expected center
        rmd_canvas = np.zeros((1600, 900, 3), dtype=np.uint8)
        rh, rw = rmd_img.shape[:2]
        rmd_canvas[1150:1150 + rh, 500:500 + rw] = rmd_img
        pos = TemplateMatcher.find_template_color(rmd_canvas, rmd_path, threshold=0.85)
        self.assertEqual(pos, (500 + rw // 2, 1150 + rh // 2))


class TestVSPinScheduleAndCycleIntegration(unittest.TestCase):
    def test_pinned_vs_entries_never_skipped_or_pushed_forward(self):
        jst = timezone(timedelta(hours=9))
        base = datetime(2026, 12, 27, 10, 0, tzinfo=jst).timestamp()
        t1042 = base + 42 * 60
        t1050 = base + 50 * 60
        t1054 = base + 54 * 60
        t1058 = base + 58 * 60

        # 1. Pinned 10:50 + unpinned 10:58 -> launches at 10:50, keeps 10:58
        e1 = [
            {'ts': t1050, 'reason': 'VS sun_close', 'pin': True},
            {'ts': t1058, 'reason': 'Gather', 'pin': False},
        ]
        self.assertEqual(alt_main.select_next_run_timestamp(e1, 900.0), t1050)
        merged1 = alt_main.compute_merged_schedule_entries(e1, 900.0)
        self.assertEqual([e['ts'] for e in merged1], [t1050, t1058])

        # 2. Unpinned 10:42 + pinned 10:50 -> merges forward into 10:50
        e2 = [
            {'ts': t1042, 'reason': 'Gather', 'pin': False},
            {'ts': t1050, 'reason': 'VS sun_close', 'pin': True},
        ]
        self.assertEqual(alt_main.select_next_run_timestamp(e2, 900.0), t1050)

        # 3. 10:42 [Gather] + 10:50 [VS, pin=True] + 10:54 [Gather] -> stops at 10:50, keeps 10:54
        e3 = [
            {'ts': t1042, 'reason': 'Gather', 'pin': False},
            {'ts': t1050, 'reason': 'VS sun_close', 'pin': True},
            {'ts': t1054, 'reason': 'Gather', 'pin': False},
        ]
        merged3 = alt_main.compute_merged_schedule_entries(e3, 900.0)
        self.assertEqual([e['ts'] for e in merged3], [t1050, t1054])

        # Persistence roundtrip stores ONLY post-merge entries with combined reasons + pin
        with tempfile.TemporaryDirectory() as tmp:
            nxt_path = os.path.join(tmp, '.next_run')
            alt_main.update_schedule_file(
                nxt_path,
                [],
                now_epoch_fn=lambda: base,
                merge_gap_seconds=900.0,
                new_entries=e3,
            )
            with open(nxt_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.assertEqual(data['run_at'], t1050)
            self.assertEqual(len(data['scheduled_entries']), 2)
            self.assertEqual(data['scheduled_entries'][0]['ts'], t1050)
            self.assertEqual(data['scheduled_entries'][0]['reason'], 'Gather + VS sun_close')
            self.assertTrue(data['scheduled_entries'][0]['pin'])
            self.assertEqual(data['scheduled_entries'][1]['ts'], t1054)
            self.assertEqual(data['scheduled_entries'][1]['reason'], 'Gather')

            removed, remaining = alt_main.prune_expired_schedule_file(
                nxt_path,
                now_epoch_fn=lambda: t1050 + 60,
            )
            self.assertEqual(removed, 1)
            self.assertEqual(remaining, [t1054])

    def test_format_cycle_report_vs_line_and_schedule_format(self):
        jst = timezone(timedelta(hours=9))
        end_dt = datetime(2026, 12, 27, 10, 0, tzinfo=jst)
        t_end = end_dt.timestamp()
        rep = alt_main.format_cycle_report({
            'user_id': 'alt1',
            'outcome': 'success',
            'launch_ok': True,
            'join_alliance_target': 'DGET',
            'join_alliance_status': 'Applied',
            'vs_records_ran': True,
            'vs_records_slot': 'sun_close',
            'vs_records_status': 'cutoff_partial',
            'vs_records_counts': {'daily': 2, 'weekly': 1},
            'vs_records_images_sent': 3,
            'vs_records_images_total': 3,
            'vs_records_target_weekday': 6,
            'vs_records_chat_name': 'VS Records',
            'crystal_boss_detected': True,
            'crystal_boss_attacks': 1,
            'crystal_boss_remaining_before': 1,
            'gather_status': 'Saturday pause',
            'base_gold_mine_tapped': True,
            'app_closed': True,
            'duration_s': 12.0,
            'ended_at_epoch': t_end,
            'scheduled_entries': [
                {'ts': datetime(2026, 12, 27, 10, 50, tzinfo=jst).timestamp(), 'reason': 'VS sun_close', 'pin': True},
                {'ts': datetime(2026, 12, 27, 12, 0, tzinfo=jst).timestamp(), 'reason': 'VS daily', 'pin': True},
                {'ts': datetime(2026, 12, 27, 14, 15, tzinfo=jst).timestamp(), 'reason': 'Gather', 'pin': False},
            ],
        })
        lines = rep.splitlines()
        join_idx = lines.index('Join Alliance (DGET): Applied')
        vs_idx = lines.index('VS Records (Saturday) — Daily 2, Weekly 1 (3/3 sent to VS Records, partial - cutoff)')
        cb_idx = lines.index('Crystal Boss: 1/1 attacks')
        self.assertLess(join_idx, vs_idx)
        self.assertLess(vs_idx, cb_idx)
        self.assertIn('Schedule: 10:50 [VS sun_close], 12:00 [VS daily], 14:15 [Gather]', lines)
        self.assertNotIn('Schedule (JST):', rep)
        self.assertNotIn('Next Run', rep)

    def test_parse_args_run_vs_records_and_cycle_integration(self):
        ns_auto = alt_main.parse_args(['--run-vs-records'])
        self.assertEqual(ns_auto.run_vs_records, 'auto')
        ns_slot = alt_main.parse_args(['--run-vs-records', 'sun_close'])
        self.assertEqual(ns_slot.run_vs_records, 'sun_close')

        # Integration in run_cycle: pre-launch clear_gallery_dir -> VS task runs -> cutoff partial is NOT cycle error
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = []
            cfg.ACCOUNTS[1]['vs_records'] = {'enabled': True}
            call_log = []
            drv = _FakeDriver(call_log)
            drv.clear_gallery_dir = lambda **kw: call_log.append(('clear_gallery', kw.get('notify_android'))) or True

            class FakeLaunch:
                def __init__(self, driver, **kw):
                    self.just_launched = False

                def run(self, screen=None, allow_launch=True):
                    call_log.append('launch_home')
                    return True

            class FakeVS:
                def __init__(self, driver, **kw):
                    pass

                def run(self, slot):
                    call_log.append(('vs_run', slot['slot_name']))
                    return {
                        'slot_name': slot['slot_name'],
                        'status': 'cutoff_partial',
                        'counts': {'weekly': 1},
                        'images_sent': 1,
                    }

            sat_1051 = datetime(2026, 12, 26, 10, 51, tzinfo=timezone(timedelta(hours=9)))
            reports = []
            ok = alt_main.run_cycle(
                driver=drv,
                cfg=cfg,
                launch_task_cls=FakeLaunch,
                vs_task_cls=FakeVS,
                now_fn=lambda: sat_1051,
                matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                report_fn=reports.append,
            )
            self.assertTrue(ok)
            self.assertLess(
                call_log.index(('clear_gallery', True)),
                call_log.index('launch_home'),
            )
            self.assertIn(('vs_run', 'sat_weekly'), call_log)
            self.assertIn('VS Records (Friday) — Weekly 1 (1/1 sent to VS Records, partial - cutoff)', reports[0])

    def test_saturday_gather_pause_uses_explicit_jst(self):
        utc_sat_0205 = datetime(2026, 12, 19, 2, 5, tzinfo=timezone.utc)  # 11:05 JST Saturday
        self.assertTrue(alt_main._is_saturday_gather_pause(utc_sat_0205))
        utc_sat_0155 = datetime(2026, 12, 19, 1, 55, tzinfo=timezone.utc)  # 10:55 JST Saturday
        self.assertFalse(alt_main._is_saturday_gather_pause(utc_sat_0155))

    def test_run_loop_supervised_does_not_duplicate_empty_reason_entry_across_clock_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['interval_hours'] = 2
            paths = alt_main.resolve_alt_paths(cfg)
            os.makedirs(paths['log_dir'], exist_ok=True)
            t_end = 1797873063.709 - 7200.0
            # Simulate 1.043s elapsed between run_cycle() end_ep and run_loop() now_epoch_fn() calls
            ep_calls = [0]

            def drifted_now():
                ep_calls[0] += 1
                return t_end if ep_calls[0] == 1 else t_end + 1.043

            def fake_cycle(driver=None, cfg=None, account=None, activity_logger=None, stop_event=None, schedule_out=None, **_kw):
                schedule_out['next_delay'] = 7200.0
                schedule_out['scheduled_delays'] = [7200.0]
                schedule_out['scheduled_entries'] = [
                    {'ts': t_end + 7200.0, 'reason': 'Gather', 'pin': False},
                ]
                schedule_out['timers_scanned'] = True
                schedule_out['outcome'] = 'success'
                return True

            rc = alt_main.run_loop(
                cfg=cfg,
                entries=[(alt_main.resolve_alt_account(cfg.ACCOUNTS[1], cfg), None, None)],
                cycle_fn=fake_cycle,
                supervised=True,
                now_epoch_fn=drifted_now,
            )
            self.assertEqual(rc, alt_main.EXIT_ALT_RESCHEDULE)
            with open(paths['next_run_path'], 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.assertEqual(
                data['scheduled_entries'],
                [{'ts': t_end + 7200.0, 'reason': 'Gather', 'pin': False}],
            )

    def test_vs_target_day_current_day_with_run_vs_records_daily(self):
        ns = alt_main.parse_args(['--run-vs-records', 'daily', '--vs-target-day', 'current_day', '--vs-test'])
        self.assertEqual(ns.run_vs_records, 'daily')
        self.assertEqual(ns.vs_target_day, 'current_day')
        self.assertTrue(ns.vs_test)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = []
            cfg.ACCOUNTS[1]['vs_records'] = {'enabled': False}
            call_log = []
            drv = _FakeDriver(call_log)
            seen_slots = []
            reports = []

            class FakeLaunch:
                def __init__(self, driver, **kw):
                    self.just_launched = False

                def run(self, screen=None, allow_launch=True):
                    return True

            class FakeVS:
                def __init__(self, driver, **kw):
                    pass

                def run(self, slot):
                    seen_slots.append(dict(slot))
                    return {
                        'slot_name': slot['slot_name'],
                        'is_test': slot.get('is_test', False),
                        'status': 'completed',
                        'counts': {'daily': 1},
                        'images_sent': 1,
                    }

            mon_1500 = datetime(2026, 12, 21, 15, 0, tzinfo=timezone(timedelta(hours=9)))
            ok = alt_main.run_cycle(
                driver=drv,
                cfg=cfg,
                launch_task_cls=FakeLaunch,
                vs_task_cls=FakeVS,
                run_vs_records_slot='daily',
                vs_target_day='current_day',
                vs_test=True,
                now_fn=lambda: mon_1500,
                matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                report_fn=reports.append,
            )
            self.assertTrue(ok)
            self.assertEqual(len(seen_slots), 1)
            self.assertEqual(seen_slots[0]['slot_name'], 'daily')
            self.assertEqual(seen_slots[0]['target_day_mode'], 'current_day')
            self.assertEqual(seen_slots[0]['target_weekday'], 1)
            self.assertTrue(seen_slots[0]['forced'])
            self.assertTrue(seen_slots[0]['is_test'])
            self.assertTrue(seen_slots[0]['slot_key'].startswith('test:daily:'))
            self.assertIsNone(seen_slots[0]['cutoff_dt'])
            self.assertIn('[TEST] VS Records (Monday) — Daily 1 (1/1 sent to VS Records)', reports[0])

    def test_vs_error_unwinds_back_to_world_map_before_gather(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = []
            cfg.ACCOUNTS[1]['vs_records'] = {'enabled': True}
            call_log = []
            drv = _FakeDriver(call_log)

            class FakeLaunch:
                def __init__(self, driver, **kw):
                    self.just_launched = False

                def run(self, screen=None, allow_launch=True):
                    return True

            class FailingVS:
                def __init__(self, driver, **kw):
                    pass

                def run(self, slot):
                    raise alt_main.VSRecordsError('Opened chat mismatch')

            sat_1051 = datetime(2026, 12, 26, 10, 51, tzinfo=timezone(timedelta(hours=9)))
            reports = []
            with mock.patch.object(
                alt_main,
                '_return_to_world_map',
                side_effect=lambda **_kw: call_log.append('unwind_world') or True,
            ):
                ok = alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    launch_task_cls=FakeLaunch,
                    vs_task_cls=FailingVS,
                    now_fn=lambda: sat_1051,
                    matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    report_fn=reports.append,
                )
            self.assertFalse(ok)
            self.assertIn('unwind_world', call_log)
            self.assertIn('VS Records (Friday) (failed)', reports[0])

    def test_format_cycle_report_vs_records_all_variants(self):
        base = {
            'user_id': 'alt1',
            'outcome': 'success',
            'launch_ok': True,
            'vs_records_ran': True,
            'vs_records_chat_name': 'VS Records',
        }

        # 1. Single daily, all >= 7.2M (no other stages, 0 images)
        rep_all_ok = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'daily',
            'vs_records_status': 'completed',
            'vs_records_target_weekday': 1,
            'vs_records_counts': {'daily': 0},
            'vs_records_images_sent': 0,
            'vs_records_images_total': 0,
            'vs_records_daily_all_reached': True,
            'vs_records_daily_below_count': 0,
            'vs_records_threshold_label': '7.2M',
        })
        self.assertIn('VS Records (Monday) — Daily: all >= 7.2M', rep_all_ok.splitlines())

        # 2. Single daily, some < 7.2M
        rep_some_below = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'daily',
            'vs_records_status': 'completed',
            'vs_records_target_weekday': 3,
            'vs_records_counts': {'daily': 2},
            'vs_records_images_sent': 2,
            'vs_records_images_total': 2,
            'vs_records_daily_all_reached': False,
            'vs_records_daily_below_count': 3,
            'vs_records_threshold_label': '7.2M',
        })
        self.assertIn(
            'VS Records (Wednesday) — Daily 2 (3 < 7.2M, 2/2 sent to VS Records)',
            rep_some_below.splitlines(),
        )

        # 3. Multi-stage without daily (sat_weekly, Friday)
        rep_sat_weekly = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'sat_weekly',
            'vs_records_status': 'completed',
            'vs_records_target_weekday': 5,
            'vs_records_counts': {'weekly': 6, 'contribute': 6},
            'vs_records_images_sent': 12,
            'vs_records_images_total': 12,
        })
        self.assertIn(
            'VS Records (Friday) — Weekly 6, Contribute 6 (12/12 sent to VS Records)',
            rep_sat_weekly.splitlines(),
        )

        # 3b. Manual contribute (Top + < 40K) and combined 4-stage sun_close
        rep_sun_contrib_below = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'contribute',
            'vs_records_status': 'completed',
            'vs_records_target_weekday': 7,
            'vs_records_counts': {'contribute': 2, 'contribute_unqualified': 3},
            'vs_records_images_sent': 5,
            'vs_records_images_total': 5,
            'vs_records_contribute_unqualified_all_reached': False,
            'vs_records_contribute_unqualified_below_count': 4,
            'vs_records_contribute_threshold_label': '40K',
        })
        self.assertIn(
            'Contribution Records (Sunday) — Contribute 2, Contribute (< 40K) 3 (4 < 40K, 5/5 sent to VS Records)',
            rep_sun_contrib_below.splitlines(),
        )

        rep_sun_contrib_ok = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'contribute_unqualified',
            'vs_records_status': 'completed',
            'vs_records_target_weekday': 7,
            'vs_records_counts': {'contribute_unqualified': 0},
            'vs_records_images_sent': 0,
            'vs_records_images_total': 0,
            'vs_records_contribute_unqualified_all_reached': True,
            'vs_records_contribute_unqualified_below_count': 0,
            'vs_records_contribute_threshold_label': '40K',
        })
        self.assertIn(
            'Contribution Records (Sunday) — Contribute: all >= 40K',
            rep_sun_contrib_ok.splitlines(),
        )

        rep_sun_contrib_failed = alt_main.format_cycle_report({
            **base,
            'outcome': 'error',
            'vs_records_slot': 'contribute',
            'vs_records_status': 'failed',
            'vs_records_target_weekday': 7,
        })
        self.assertIn(
            'Contribution Records (Sunday) (failed)',
            rep_sun_contrib_failed.splitlines(),
        )

        rep_sun_close_4stage = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'sun_close',
            'vs_records_status': 'completed',
            'vs_records_target_weekday': 6,
            'vs_records_counts': {
                'daily': 2,
                'weekly': 9,
                'contribute': 2,
                'contribute_unqualified': 3,
            },
            'vs_records_images_sent': 16,
            'vs_records_images_total': 16,
            'vs_records_daily_all_reached': False,
            'vs_records_daily_below_count': 3,
            'vs_records_threshold_label': '7.2M',
            'vs_records_contribute_unqualified_all_reached': False,
            'vs_records_contribute_unqualified_below_count': 4,
            'vs_records_contribute_threshold_label': '40K',
        })
        self.assertIn(
            'VS Records (Saturday) — Daily 2, Weekly 9, Contribute 2, Contribute (< 40K) 3 (3 < 7.2M, 4 < 40K, 16/16 sent to VS Records)',
            rep_sun_close_4stage.splitlines(),
        )

        # 4. Multi-stage with daily all >= 7.2M (sun_close, Saturday)
        rep_sun_all_ok = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'sun_close',
            'vs_records_status': 'completed',
            'vs_records_target_weekday': 6,
            'vs_records_counts': {'daily': 0, 'weekly': 6, 'contribute': 6},
            'vs_records_images_sent': 12,
            'vs_records_images_total': 12,
            'vs_records_daily_all_reached': True,
            'vs_records_daily_below_count': 0,
            'vs_records_threshold_label': '7.2M',
        })
        self.assertIn(
            'VS Records (Saturday) — Daily: all >= 7.2M, Weekly 6, Contribute 6 (12/12 sent to VS Records)',
            rep_sun_all_ok.splitlines(),
        )

        # 5. Multi-stage with daily some < 7.2M (sun_close, Saturday)
        rep_sun_some = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'sun_close',
            'vs_records_status': 'completed',
            'vs_records_target_weekday': 6,
            'vs_records_counts': {'daily': 2, 'weekly': 6, 'contribute': 6},
            'vs_records_images_sent': 14,
            'vs_records_images_total': 14,
            'vs_records_daily_all_reached': False,
            'vs_records_daily_below_count': 3,
            'vs_records_threshold_label': '7.2M',
        })
        self.assertIn(
            'VS Records (Saturday) — Daily 2, Weekly 6, Contribute 6 (3 < 7.2M, 14/14 sent to VS Records)',
            rep_sun_some.splitlines(),
        )

        # 6. Test mode prefix
        rep_test = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'sun_close',
            'vs_records_status': 'completed',
            'vs_records_target_weekday': 6,
            'vs_records_counts': {'daily': 0, 'weekly': 6, 'contribute': 6},
            'vs_records_images_sent': 12,
            'vs_records_images_total': 12,
            'vs_records_daily_all_reached': True,
            'vs_records_is_test': True,
        })
        self.assertIn(
            '[TEST] VS Records (Saturday) — Daily: all >= 7.2M, Weekly 6, Contribute 6 (12/12 sent to VS Records)',
            rep_test.splitlines(),
        )

        # 7. Missing weekday fallback + uploaded_resume + cutoff_partial with below count
        rep_no_wd = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'resume',
            'vs_records_status': 'uploaded_resume',
            'vs_records_target_weekday': None,
            'vs_records_images_sent': 2,
            'vs_records_images_total': 2,
        })
        self.assertIn(
            'VS Records: resume — resumed (2/2 sent to VS Records)',
            rep_no_wd.splitlines(),
        )

        rep_resume_wd = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'daily',
            'vs_records_status': 'uploaded_resume',
            'vs_records_target_weekday': 3,
            'vs_records_images_sent': 2,
            'vs_records_images_total': 2,
        })
        self.assertIn(
            'VS Records (Wednesday) — resumed (2/2 sent to VS Records)',
            rep_resume_wd.splitlines(),
        )

        rep_cutoff_below = alt_main.format_cycle_report({
            **base,
            'vs_records_slot': 'sun_close',
            'vs_records_status': 'cutoff_partial',
            'vs_records_target_weekday': 6,
            'vs_records_counts': {'daily': 2, 'weekly': 1},
            'vs_records_images_sent': 3,
            'vs_records_images_total': 3,
            'vs_records_daily_below_count': 4,
            'vs_records_threshold_label': '7.2M',
        })
        self.assertIn(
            'VS Records (Saturday) — Daily 2, Weekly 1 (4 < 7.2M, 3/3 sent to VS Records, partial - cutoff)',
            rep_cutoff_below.splitlines(),
        )

    def test_run_cycle_propagates_vs_daily_threshold_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = []
            cfg.ACCOUNTS[1]['vs_records'] = {'enabled': True}
            call_log = []
            drv = _FakeDriver(call_log)

            class FakeLaunch:
                def __init__(self, driver, **kw):
                    self.just_launched = False

                def run(self, screen=None, allow_launch=True):
                    return True

            class FakeVSAllReached:
                def __init__(self, driver, **kw):
                    pass

                def run(self, slot):
                    return {
                        'slot_name': slot['slot_name'],
                        'status': 'completed',
                        'counts': {'daily': 0},
                        'images_sent': 0,
                        'images_captured': 0,
                        'target_weekday': 1,
                        'daily_all_reached': True,
                        'daily_below_count': 0,
                        'threshold_label': '7.2M',
                    }

            tue_1201 = datetime(2026, 12, 22, 12, 1, tzinfo=timezone(timedelta(hours=9)))
            reports = []
            ok = alt_main.run_cycle(
                driver=drv,
                cfg=cfg,
                launch_task_cls=FakeLaunch,
                vs_task_cls=FakeVSAllReached,
                now_fn=lambda: tue_1201,
                matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                report_fn=reports.append,
            )
            self.assertTrue(ok)
            self.assertIn('VS Records (Monday) — Daily: all >= 7.2M', reports[0].splitlines())

            class FakeVSSomeBelow:
                def __init__(self, driver, **kw):
                    pass

                def run(self, slot):
                    return {
                        'slot_name': slot['slot_name'],
                        'status': 'completed',
                        'counts': {'daily': 2},
                        'images_sent': 2,
                        'images_captured': 2,
                        'target_weekday': 3,
                        'daily_all_reached': False,
                        'daily_below_count': 3,
                        'threshold_label': '7.2M',
                    }

            thu_1201 = datetime(2026, 12, 24, 12, 1, tzinfo=timezone(timedelta(hours=9)))
            reports2 = []
            ok2 = alt_main.run_cycle(
                driver=drv,
                cfg=cfg,
                launch_task_cls=FakeLaunch,
                vs_task_cls=FakeVSSomeBelow,
                now_fn=lambda: thu_1201,
                matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                report_fn=reports2.append,
            )
            self.assertTrue(ok2)
            self.assertIn(
                'VS Records (Wednesday) — Daily 2 (3 < 7.2M, 2/2 sent to VS Records)',
                reports2[0].splitlines(),
            )

    def test_cleanup_alt_storage_isolates_from_main_and_runs_every_24h_in_loop(self):
        import sqlite3
        from tasks.vs_records_task import VSRecordsStateStore

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            paths = alt_main.resolve_alt_paths(cfg)
            os.makedirs(paths['log_dir'], exist_ok=True)
            os.makedirs(paths['dump_dir'], exist_ok=True)
            os.makedirs(paths['capture_dir'], exist_ok=True)
            os.makedirs(os.path.join(paths['vs_output_dir'], 'week_2026-10-01'), exist_ok=True)
            # Also create main's dirs to prove main is untouched
            main_dumps = os.path.join(tmp, 'dumps')
            main_logs = os.path.join(tmp, 'logs')
            os.makedirs(main_dumps, exist_ok=True)
            os.makedirs(main_logs, exist_ok=True)

            now_ep = datetime(2026, 12, 22, 12, 0, tzinfo=timezone(timedelta(hours=9))).timestamp()
            old_ep = now_ep - 35 * 86400.0
            new_ep = now_ep - 2 * 86400.0

            alt_old_dump = os.path.join(paths['dump_dir'], 'old_err.png')
            alt_old_cap = os.path.join(paths['capture_dir'], 'old_cap.jpg')
            alt_new_cap = os.path.join(paths['capture_dir'], 'new_cap.jpg')
            alt_old_vs = os.path.join(paths['vs_output_dir'], 'week_2026-10-01', 'daily_mon_01.png')
            main_old_dump = os.path.join(main_dumps, 'main_old.png')
            for p, mtime in (
                (alt_old_dump, old_ep),
                (alt_old_cap, old_ep),
                (alt_new_cap, new_ep),
                (alt_old_vs, old_ep),
                (main_old_dump, old_ep),
            ):
                with open(p, 'wb') as f:
                    f.write(b'x')
                os.utime(p, (mtime, mtime))

            act = ActivityLogger(db_path=paths['log_db'], user_id='alt_test')
            act.close()
            conn = sqlite3.connect(paths['log_db'])
            conn.execute("INSERT INTO activity (time, user_id, event) VALUES ('2026-10-01 00:00:00', 'alt_test', 'gather')")
            conn.execute("INSERT INTO activity (time, user_id, event) VALUES ('2026-12-21 00:00:00', 'alt_test', 'gather')")
            conn.commit()
            conn.close()

            st = VSRecordsStateStore(paths['vs_state_path'])
            st.save({
                'version': 1,
                'active_slot': None,
                'completed_slots': {
                    'daily:2026-10-01': {'completed_at': '2026-10-01T12:05:00+09:00'},
                    'daily:2026-12-21': {'completed_at': '2026-12-21T12:05:00+09:00'},
                },
            })

            alt_main._cleanup_alt_storage(paths, max_age_days=30, now=now_ep)
            self.assertFalse(os.path.exists(alt_old_dump))
            self.assertFalse(os.path.exists(alt_old_cap))
            self.assertTrue(os.path.isfile(alt_new_cap))
            self.assertFalse(os.path.exists(os.path.join(paths['vs_output_dir'], 'week_2026-10-01')))
            self.assertTrue(os.path.isfile(main_old_dump))
            conn = sqlite3.connect(paths['log_db'])
            rows = conn.execute('SELECT time FROM activity').fetchall()
            conn.close()
            self.assertEqual(rows, [('2026-12-21 00:00:00',)])
            self.assertEqual(list(st.load()['completed_slots'].keys()), ['daily:2026-12-21'])

            # Standalone run_loop triggers _cleanup_alt_storage when >= 86400s elapses
            ep_box = [now_ep]

            def fake_cycle(driver=None, cfg=None, account=None, activity_logger=None, stop_event=None, schedule_out=None, **_kw):
                schedule_out['next_delay'] = 86400.0
                schedule_out['outcome'] = 'success'
                ep_box[0] += 86400.0
                return True

            with mock.patch.object(alt_main, '_cleanup_alt_storage') as clean_mock:
                alt_main.run_loop(
                    cfg=cfg,
                    entries=[(alt_main.resolve_alt_account(cfg.ACCOUNTS[1], cfg), None, None)],
                    cycle_fn=fake_cycle,
                    sleep_fn=lambda _s: None,
                    max_cycles=2,
                    supervised=False,
                    now_epoch_fn=lambda: ep_box[0],
                )
            clean_mock.assert_called_once()

    def test_vs_will_retry_on_error_env_wiring(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = []
            cfg.ACCOUNTS[1]['vs_records'] = {'enabled': True}
            seen_flags = []

            class FakeLaunch:
                def __init__(self, driver, **kw):
                    self.just_launched = False

                def run(self, screen=None, allow_launch=True):
                    return True

            class FakeVS:
                def __init__(self, driver, **kw):
                    seen_flags.append(kw.get('will_retry_on_error'))

                def run(self, slot):
                    return {'slot_name': slot['slot_name'], 'status': 'completed', 'counts': {'daily': 1}, 'images_sent': 1}

            tue = datetime(2026, 12, 22, 12, 1, tzinfo=timezone(timedelta(hours=9)))
            with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1', 'BOT_ALT_RETRY_NUM': '0'}):
                alt_main.run_cycle(
                    driver=_FakeDriver([]), cfg=cfg, launch_task_cls=FakeLaunch, vs_task_cls=FakeVS,
                    now_fn=lambda: tue, matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    report_fn=lambda _m: True,
                )
            with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1', 'BOT_ALT_RETRY_NUM': '1'}):
                alt_main.run_cycle(
                    driver=_FakeDriver([]), cfg=cfg, launch_task_cls=FakeLaunch, vs_task_cls=FakeVS,
                    now_fn=lambda: tue, matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    report_fn=lambda _m: True,
                )
            self.assertEqual(seen_flags, [True, False])

    def test_ensure_world_map_screen_switches_from_base_and_dismisses_modal_for_crystal_boss(self):
        f_modal = np.full((1600, 900, 3), 10, dtype=np.uint8)
        f_base = np.full((1600, 900, 3), 20, dtype=np.uint8)
        f_world = np.full((1600, 900, 3), 30, dtype=np.uint8)

        class ModalToWorldMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if screen is f_modal and name == 'general_close_btn.png':
                    return (830, 278)
                if screen is f_base and name == 'world_btn.png':
                    return (806, 1529)
                if screen is f_world and name == 'base_btn.png':
                    return (802, 1530)
                if screen is f_world and name == 'crystal_boss_entry.png':
                    return (483, 1252)
                return None

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            assets_dir = alt_main.resolve_alt_paths(cfg)['assets_dir']
            call_log = []
            drv = _FakeDriver(call_log, frames=[f_modal, f_base, f_world, f_world])
            with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False):
                out = alt_main._ensure_world_map_screen(
                    driver=drv,
                    assets_dir=assets_dir,
                    matcher=ModalToWorldMatcher(),
                    stop_event=None,
                    world_switch_timeout=1.0,
                    settle_delay=0.1,
                )
            self.assertIs(out, f_world)
            self.assertEqual(drv.taps, [(830, 278), (806, 1529)])

    def test_ensure_world_map_screen_retries_when_world_btn_transiently_missing(self):
        f_blank = np.full((1600, 900, 3), 5, dtype=np.uint8)
        f_base = np.full((1600, 900, 3), 20, dtype=np.uint8)
        f_world = np.full((1600, 900, 3), 30, dtype=np.uint8)

        class TransientOccludedMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if screen is f_base and name == 'world_btn.png':
                    return (806, 1529)
                if screen is f_world and name == 'base_btn.png':
                    return (802, 1530)
                return None

        stuck_calls = []

        class FakeStuckTask:
            def __init__(self, driver, kill_event=None):
                self.driver = driver

            def run(self, screen=None):
                stuck_calls.append(screen)
                return False

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            assets_dir = alt_main.resolve_alt_paths(cfg)['assets_dir']
            # Frame 1: transient occlusion (no world_btn/base_btn) -> wait retry_delay (no stuck_task yet)
            # Frame 2: still occluded -> stuck_task checked, wait retry_delay
            # Frame 3: f_base -> taps world_btn -> polls base_btn -> f_world -> settle -> f_world
            drv = _FakeDriver([], frames=[f_blank, f_blank, f_base, f_world, f_world])
            with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False):
                out = alt_main._ensure_world_map_screen(
                    driver=drv,
                    assets_dir=assets_dir,
                    matcher=TransientOccludedMatcher(),
                    stop_event=None,
                    max_attempts=4,
                    world_switch_timeout=1.0,
                    settle_delay=0.1,
                    retry_delay=0.2,
                    stuck_task_cls=FakeStuckTask,
                )
            self.assertIs(out, f_world)
            self.assertEqual(drv.taps, [(806, 1529)])
            self.assertEqual(len(stuck_calls), 1)

    def test_cycle_switches_base_to_world_before_crystal_boss_and_pre_gather_scan(self):
        f_base = np.full((1600, 900, 3), 20, dtype=np.uint8)
        f_world = np.full((1600, 900, 3), 30, dtype=np.uint8)
        captured_pre_screens = []

        class BaseThenWorldMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if screen is f_base and name == 'world_btn.png':
                    return (806, 1529)
                if screen is f_world and name == 'base_btn.png':
                    return (802, 1530)
                if screen is f_world and name == 'crystal_boss_entry.png':
                    return (483, 1252)
                return None

        class FakeLaunch:
            def __init__(self, driver, **kw):
                self.just_launched = True

            def run(self, screen=None, allow_launch=True):
                return True

        class FakeGather:
            def __init__(self, driver, **kw):
                self.dispatched_squad = None

            def run(self, available_squads=None):
                return False

        def fake_attack_cb(**kw):
            captured_pre_screens.append(kw.get('pre_screen'))
            return {
                'detected': True,
                'attacks_dispatched': 3,
                'remaining_before': 3,
                'total': 3,
                'chest_tapped': True,
                'status': 'completed',
            }

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            # Frame sequence:
            # 1) initial screenshot before launch -> f_base
            # 2) reloc check -> f_base
            # 3) _ensure_world_map_screen initial check -> f_base (taps world_btn)
            # 4) _ensure_world_map_screen poll base_btn -> f_world
            # 5) _ensure_world_map_screen post-settle -> f_world
            # 6+) rest of cycle -> f_world
            drv = _FakeDriver([], frames=[f_base, f_base, f_base, f_world, f_world, f_world])
            reports = []
            with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False), \
                 mock.patch.object(alt_main, '_attack_crystal_boss', side_effect=fake_attack_cb):
                ok = alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    matcher=BaseThenWorldMatcher(),
                    launch_task_cls=FakeLaunch,
                    gather_task_cls=FakeGather,
                    report_fn=lambda msg: reports.append(msg) or True,
                )
            self.assertTrue(ok)
            self.assertEqual(len(captured_pre_screens), 1)
            self.assertIs(captured_pre_screens[0], f_world)
            self.assertIn((806, 1529), drv.taps)
            self.assertTrue(any('Crystal Boss: 3/3 attacks (chest tapped)' in r for r in reports))

    def test_saturday_pause_switches_base_to_world_before_crystal_boss(self):
        f_base = np.full((1600, 900, 3), 20, dtype=np.uint8)
        f_world = np.full((1600, 900, 3), 30, dtype=np.uint8)
        captured_pre_screens = []

        class BaseThenWorldMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if screen is f_base and name == 'world_btn.png':
                    return (806, 1529)
                if screen is f_world and name == 'base_btn.png':
                    return (802, 1530)
                if screen is f_world and name == 'crystal_boss_entry.png':
                    return (483, 1252)
                return None

        class FakeLaunch:
            def __init__(self, driver, **kw):
                self.just_launched = True

            def run(self, screen=None, allow_launch=True):
                return True

        def fake_attack_cb(**kw):
            captured_pre_screens.append(kw.get('pre_screen'))
            return {
                'detected': True,
                'attacks_dispatched': 3,
                'remaining_before': 3,
                'total': 3,
                'chest_tapped': False,
                'status': 'completed',
            }

        sat = datetime(2026, 12, 26, 14, 0, tzinfo=timezone(timedelta(hours=9)))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['pause_sat'] = True
            drv = _FakeDriver([], frames=[f_base, f_base, f_base, f_world, f_world, f_world])
            with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False), \
                 mock.patch.object(alt_main, '_attack_crystal_boss', side_effect=fake_attack_cb):
                ok = alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    matcher=BaseThenWorldMatcher(),
                    launch_task_cls=FakeLaunch,
                    now_fn=lambda: sat,
                    report_fn=lambda _m: True,
                )
            self.assertTrue(ok)
            self.assertEqual(len(captured_pre_screens), 1)
            self.assertIs(captured_pre_screens[0], f_world)
            self.assertIn((806, 1529), drv.taps)

    def test_record_alt_cycle_stats_increment_rollover_and_persistence(self):
        jst = timezone(timedelta(hours=9))
        with tempfile.TemporaryDirectory() as tmp:
            stats_path = os.path.join(tmp, 'logs_alt', alt_main.ALT_STATS_FILENAME)

            # Day 1 at 11:05 JST -> game day 2026-12-22
            t1 = datetime(2026, 12, 22, 11, 5, 10, tzinfo=jst).timestamp()
            r1 = alt_main.record_alt_cycle_stats(stats_path, user_id='alt1', outcome='success', ended_at_epoch=t1)
            self.assertEqual(r1['today_key'], '2026-12-22')
            self.assertEqual(r1['today_cycles'], 1)
            self.assertEqual(r1['total_cycles'], 1)
            self.assertEqual(r1['last_outcome'], 'OK')
            self.assertEqual(r1['last_cycle_at'], '2026-12-22 11:05:10')
            self.assertTrue(os.path.isfile(stats_path))

            # Next calendar day at 10:59 JST -> still game day 2026-12-22 (no rollover)
            t2 = datetime(2026, 12, 23, 10, 59, 0, tzinfo=jst).timestamp()
            r2 = alt_main.record_alt_cycle_stats(stats_path, user_id='alt1', outcome='error', ended_at_epoch=t2)
            self.assertEqual(r2['today_key'], '2026-12-22')
            self.assertEqual(r2['today_cycles'], 2)
            self.assertEqual(r2['total_cycles'], 2)
            self.assertEqual(r2['last_outcome'], 'ERROR')
            self.assertEqual(r2['last_cycle_at'], '2026-12-23 10:59:00')

            # 11:00 JST -> rolls over to game day 2026-12-23
            t3 = datetime(2026, 12, 23, 11, 0, 0, tzinfo=jst).timestamp()
            r3 = alt_main.record_alt_cycle_stats(stats_path, user_id='alt1', outcome='success', ended_at_epoch=t3)
            self.assertEqual(r3['today_key'], '2026-12-23')
            self.assertEqual(r3['today_cycles'], 1)
            self.assertEqual(r3['total_cycles'], 3)
            self.assertEqual(r3['last_outcome'], 'OK')

            with open(stats_path, 'r', encoding='utf-8') as f:
                persisted = json.load(f)
            self.assertEqual(persisted['total_cycles'], 3)
            self.assertEqual(persisted['today_cycles'], 1)

            # Corrupt file recovers safely
            with open(stats_path, 'w', encoding='utf-8') as f:
                f.write('{corrupt json')
            r4 = alt_main.record_alt_cycle_stats(stats_path, user_id='alt1', outcome='success', ended_at_epoch=t3 + 60)
            self.assertEqual(r4['today_cycles'], 1)
            self.assertEqual(r4['total_cycles'], 1)

    def test_run_cycle_records_alt_stats_when_not_killed(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = []
            paths = alt_main.resolve_alt_paths(cfg)
            self.assertEqual(
                paths['stats_path'],
                os.path.join(paths['log_dir'], alt_main.ALT_STATS_FILENAME),
            )
            drv = _FakeDriver([])

            class FakeLaunch:
                def __init__(self, driver, **kw):
                    self.just_launched = False

                def run(self, screen=None, allow_launch=True):
                    return True

            ok = alt_main.run_cycle(
                driver=drv,
                cfg=cfg,
                launch_task_cls=FakeLaunch,
                matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                report_fn=lambda _m: True,
            )
            self.assertTrue(ok)
            self.assertTrue(os.path.isfile(paths['stats_path']))
            with open(paths['stats_path'], 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.assertEqual(data['user_id'], 'alt_test')
            self.assertEqual(data['today_cycles'], 1)
            self.assertEqual(data['total_cycles'], 1)
            self.assertEqual(data['last_outcome'], 'OK')

            # Killed cycle must NOT increment stats
            stop_ev = threading.Event()
            stop_ev.set()
            ok_killed = alt_main.run_cycle(
                driver=drv,
                cfg=cfg,
                launch_task_cls=FakeLaunch,
                stop_event=stop_ev,
                matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                report_fn=lambda _m: True,
            )
            self.assertFalse(ok_killed)
            with open(paths['stats_path'], 'r', encoding='utf-8') as f:
                data2 = json.load(f)
            self.assertEqual(data2['total_cycles'], 1)

    def test_format_alt_stats_report_variants(self):
        jst = timezone(timedelta(hours=9))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            paths = alt_main.resolve_alt_paths(cfg)
            now_dt = datetime(2026, 12, 22, 13, 0, 0, tzinfo=jst)
            now_ep = now_dt.timestamp()

            # 1. Missing stats file & missing next_run file
            rep_missing = alt_main.format_alt_stats_report(cfg=cfg, now_epoch=now_ep)
            self.assertEqual(
                rep_missing,
                '\n'.join([
                    '📊 Alt Stats (alt_test)',
                    'Cycles (Today, 11:00–10:59): 0',
                    'Cycles (Total): 0',
                    'Last Cycle: none',
                    'Alliance Tech Donations: normal 0 (total 0) | rmd 0 (total 0)',
                    'Crystal Boss: none',
                    'Last VS Record: none',
                    '',
                    '📅 Next Schedule:',
                    '• Next run: none scheduled',
                ]),
            )

            # 2. Normal queue with reasons + past entry filtered + merge window
            t_last = datetime(2026, 12, 22, 12, 30, 0, tzinfo=jst).timestamp()
            alt_main.record_alt_cycle_stats(
                paths['stats_path'], user_id='alt_test', outcome='success', ended_at_epoch=t_last
            )
            os.makedirs(os.path.dirname(paths['next_run_path']), exist_ok=True)
            t_past = now_ep - 600.0
            t_q1 = now_ep + 5100.0  # 1h 25m -> 14:25:00
            t_q2 = now_ep + 9000.0  # 2h 30m -> 15:30:00
            with open(paths['next_run_path'], 'w', encoding='utf-8') as f:
                json.dump({
                    'merge_gap_seconds': 900.0,
                    'scheduled_entries': [
                        {'ts': t_past, 'reason': 'Expired', 'pin': False},
                        {'ts': t_q1, 'reason': 'Gather', 'pin': False},
                        {'ts': t_q2, 'reason': 'VS daily', 'pin': True},
                    ],
                }, f)
            rep_normal = alt_main.format_alt_stats_report(cfg=cfg, now_epoch=now_ep)
            self.assertEqual(
                rep_normal,
                '\n'.join([
                    '📊 Alt Stats (alt_test)',
                    'Cycles (Today, 11:00–10:59): 1',
                    'Cycles (Total): 1',
                    'Last Cycle: 2026-12-22 12:30:00 (OK)',
                    'Alliance Tech Donations: normal 0 (total 0) | rmd 0 (total 0)',
                    'Crystal Boss: none',
                    'Last VS Record: none',
                    '',
                    '📅 Next Schedule:',
                    '• Next run: 2026-12-22 14:25:00 (in 1h 25m) — Gather',
                    '• Upcoming queue (1):',
                    '  1. 12-22 15:30:00 — VS daily',
                ]),
            )

            # 3. > 5 remaining queue truncation + < 1m duration + next game day rollover display
            next_day_now = datetime(2026, 12, 23, 11, 5, 0, tzinfo=jst).timestamp()
            many_entries = [
                {'ts': next_day_now + 30.0, 'reason': 'Gather', 'pin': False},
                {'ts': next_day_now + 3600.0, 'reason': 'VS daily', 'pin': True},
                {'ts': next_day_now + 7200.0, 'reason': 'Gather', 'pin': False},
                {'ts': next_day_now + 10800.0, 'reason': 'Cycle', 'pin': False},
                {'ts': next_day_now + 14400.0, 'reason': 'Gather', 'pin': False},
                {'ts': next_day_now + 18000.0, 'reason': 'Gather', 'pin': False},
                {'ts': next_day_now + 21600.0, 'reason': 'VS daily', 'pin': True},
            ]
            with open(paths['next_run_path'], 'w', encoding='utf-8') as f:
                json.dump({'merge_gap_seconds': 60.0, 'scheduled_entries': many_entries}, f)
            rep_many = alt_main.format_alt_stats_report(cfg=cfg, now_epoch=next_day_now)
            rep_many_lines = rep_many.splitlines()
            self.assertIn('Cycles (Today, 11:00–10:59): 0', rep_many_lines)
            self.assertIn('Cycles (Total): 1', rep_many_lines)
            self.assertIn('• Next run: 2026-12-23 11:05:30 (in < 1m) — Gather', rep_many_lines)
            self.assertIn('• Upcoming queue (6):', rep_many_lines)
            self.assertIn('  1. 12-23 12:05:00 — VS daily', rep_many_lines)
            self.assertIn('  ... and 1 more', rep_many_lines)

            # 4. Legacy .next_run without reason (single entry) -> fallback to 'Scheduled', no duplicate queue block
            with open(paths['next_run_path'], 'w', encoding='utf-8') as f:
                json.dump({'scheduled_runs': [now_ep + 720.0]}, f)
            rep_legacy = alt_main.format_alt_stats_report(cfg=cfg, now_epoch=now_ep)
            self.assertIn(
                '• Next run: 2026-12-22 13:12:00 (in 12m) — Scheduled',
                rep_legacy.splitlines(),
            )
            self.assertNotIn('Upcoming queue', rep_legacy)

    def test_alt_stats_tracks_donations_crystal_boss_and_last_vs_and_telegram_report(self):
        jst = timezone(timedelta(hours=9))
        # Telegram cycle report includes (+N rmd) when rmd donations occurred
        cycle_msg = alt_main.format_cycle_report({
            'user_id': 'alt_test',
            'outcome': 'success',
            'alliance_tech_found': True,
            'alliance_tech_donated': 14,
            'alliance_tech_rmd_tapped': 5,
            'alliance_tech_remaining_before': 14,
            'alliance_tech_total': 30,
        })
        self.assertIn('Alliance Tech: donated 14/30 (+5 rmd)', cycle_msg)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            paths = alt_main.resolve_alt_paths(cfg)
            stats_path = paths['stats_path']

            # Cycle 1 (Day 1, 12:00 JST): normal 14 + rmd 5, Crystal Boss 2/5 partial, VS daily OK
            t1 = datetime(2026, 12, 22, 12, 0, 0, tzinfo=jst).timestamp()
            alt_main.record_alt_cycle_stats(
                stats_path,
                user_id='alt_test',
                outcome='success',
                ended_at_epoch=t1,
                summary={
                    'alliance_tech_donated': 14,
                    'alliance_tech_rmd_tapped': 5,
                    'crystal_boss_detected': True,
                    'crystal_boss_attacks': 2,
                    'crystal_boss_remaining_before': 5,
                    'crystal_boss_total': 5,
                    'crystal_boss_chest_tapped': False,
                    'crystal_boss_status': 'partial',
                    'vs_records_ran': True,
                    'vs_records_slot': 'daily',
                    'vs_records_status': 'completed',
                },
            )
            rep1 = alt_main.format_alt_stats_report(cfg=cfg, now_epoch=t1 + 60)
            self.assertIn(
                'Alliance Tech Donations: normal 14 (total 14) | rmd 5 (total 5)',
                rep1,
            )
            self.assertIn('Crystal Boss: 2/5 (partial)', rep1)
            self.assertIn('Last VS Record: 2026-12-22 12:00:00 (OK — daily)', rep1)

            # Cycle 2 (same day, 15:00 JST): normal 10 + rmd 3, Crystal Boss finished 5/5 + chest, no VS
            t2 = datetime(2026, 12, 22, 15, 0, 0, tzinfo=jst).timestamp()
            alt_main.record_alt_cycle_stats(
                stats_path,
                user_id='alt_test',
                outcome='success',
                ended_at_epoch=t2,
                summary={
                    'alliance_tech_donated': 10,
                    'alliance_tech_rmd_tapped': 3,
                    'crystal_boss_detected': True,
                    'crystal_boss_attacks': 3,
                    'crystal_boss_remaining_before': 3,
                    'crystal_boss_total': 5,
                    'crystal_boss_chest_tapped': True,
                    'crystal_boss_status': 'completed',
                    'vs_records_ran': False,
                },
            )
            rep2 = alt_main.format_alt_stats_report(cfg=cfg, now_epoch=t2 + 60)
            self.assertIn(
                'Alliance Tech Donations: normal 24 (total 24) | rmd 8 (total 8)',
                rep2,
            )
            self.assertIn('Crystal Boss: 5/5 (chest tapped)', rep2)
            # Last VS Record preserved from Cycle 1
            self.assertIn('Last VS Record: 2026-12-22 12:00:00 (OK — daily)', rep2)

            # Cycle 3 (same day, 18:00 JST): Crystal Boss not detected, VS failed
            t3 = datetime(2026, 12, 22, 18, 0, 0, tzinfo=jst).timestamp()
            alt_main.record_alt_cycle_stats(
                stats_path,
                user_id='alt_test',
                outcome='error',
                ended_at_epoch=t3,
                summary={
                    'alliance_tech_donated': 0,
                    'alliance_tech_rmd_tapped': 0,
                    'crystal_boss_detected': False,
                    'vs_records_ran': True,
                    'vs_records_slot': 'sun_close',
                    'vs_records_status': 'failed',
                },
            )
            rep3 = alt_main.format_alt_stats_report(cfg=cfg, now_epoch=t3 + 60)
            # Same-day Crystal Boss progress preserved even when not detected in Cycle 3
            self.assertIn('Crystal Boss: 5/5 (chest tapped)', rep3)
            self.assertIn('Last VS Record: 2026-12-22 18:00:00 (FAILED — sun_close)', rep3)

            # Next game day (after 11:00 JST): today donations & Crystal Boss reset, totals & Last VS persist
            next_day = datetime(2026, 12, 23, 11, 5, 0, tzinfo=jst).timestamp()
            rep_next = alt_main.format_alt_stats_report(cfg=cfg, now_epoch=next_day)
            self.assertIn(
                'Alliance Tech Donations: normal 0 (total 24) | rmd 0 (total 8)',
                rep_next,
            )
            self.assertIn('Crystal Boss: none', rep_next)
            self.assertIn('Last VS Record: 2026-12-22 18:00:00 (FAILED — sun_close)', rep_next)

    def test_schedule_merge_combines_reasons_and_strips_stale_reboot(self):
        jst = timezone(timedelta(hours=9))
        self.assertEqual(
            alt_main._combine_schedule_reasons('Gather', 'VS daily', 'gather'),
            'Gather + VS daily',
        )
        self.assertEqual(
            alt_main._combine_schedule_reasons('reboot + Gather', 'Gather', 'VS daily'),
            'reboot + Gather + VS daily',
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            paths = alt_main.resolve_alt_paths(cfg)
            os.makedirs(os.path.dirname(paths['next_run_path']), exist_ok=True)
            now_dt = datetime(2026, 12, 22, 15, 10, 0, tzinfo=jst)
            now_ep = now_dt.timestamp()

            # 1. Merged entries in .next_run store only the single merged timestamp with combined reasons
            t_gather = datetime(2026, 12, 23, 11, 52, 0, tzinfo=jst).timestamp()
            t_vs = datetime(2026, 12, 23, 12, 0, 0, tzinfo=jst).timestamp()
            runs = alt_main.update_schedule_file(
                paths['next_run_path'],
                [],
                now_epoch_fn=lambda: now_ep,
                merge_gap_seconds=900.0,
                new_entries=[
                    {'ts': t_gather, 'reason': 'Gather', 'pin': False},
                    {'ts': t_vs, 'reason': 'VS daily', 'pin': True},
                ],
            )
            self.assertEqual(runs, [t_vs])
            with open(paths['next_run_path'], 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.assertEqual(
                data['scheduled_entries'],
                [{'ts': t_vs, 'reason': 'Gather + VS daily', 'pin': True}],
            )

            # 2. format_alt_stats_report displays combined reasons cleanly (reboot + Gather, Gather + VS daily)
            t_reboot = datetime(2026, 12, 22, 15, 19, 50, tzinfo=jst).timestamp()
            with open(paths['next_run_path'], 'w', encoding='utf-8') as f:
                json.dump({
                    'merge_gap_seconds': 900.0,
                    'scheduled_entries': [
                        {'ts': t_reboot, 'reason': 'reboot + Gather', 'pin': True},
                        {'ts': t_vs, 'reason': 'Gather + VS daily', 'pin': True},
                    ],
                }, f)
            rep = alt_main.format_alt_stats_report(cfg=cfg, now_epoch=now_ep)
            rep_lines = rep.splitlines()
            self.assertIn('• Next run: 2026-12-22 15:19:50 (in 9m) — reboot + Gather', rep_lines)
            self.assertIn('  1. 12-23 12:00:00 — Gather + VS daily', rep_lines)

            # 3. Stale 'reboot' entries are stripped when update_schedule_file writes fresh schedules
            t_pure_reboot = datetime(2026, 12, 22, 16, 0, 0, tzinfo=jst).timestamp()
            t_combined_reboot = datetime(2026, 12, 22, 18, 0, 0, tzinfo=jst).timestamp()
            with open(paths['next_run_path'], 'w', encoding='utf-8') as f:
                json.dump({
                    'merge_gap_seconds': 900.0,
                    'scheduled_entries': [
                        {'ts': t_pure_reboot, 'reason': 'reboot', 'pin': True},
                        {'ts': t_combined_reboot, 'reason': 'reboot + Gather', 'pin': True},
                    ],
                }, f)
            alt_main.update_schedule_file(
                paths['next_run_path'],
                [],
                now_epoch_fn=lambda: now_ep,
                merge_gap_seconds=900.0,
                replace_existing=False,
                new_entries=[{'ts': t_vs, 'reason': 'VS daily', 'pin': True}],
            )
            with open(paths['next_run_path'], 'r', encoding='utf-8') as f:
                cleaned_data = json.load(f)
            self.assertEqual(
                cleaned_data['scheduled_entries'],
                [
                    {'ts': t_combined_reboot, 'reason': 'Gather', 'pin': True},
                    {'ts': t_vs, 'reason': 'VS daily', 'pin': True},
                ],
            )

            # 4. Stale 'reboot' entries are stripped when run_cycle completes without scanning timers
            with open(paths['next_run_path'], 'w', encoding='utf-8') as f:
                json.dump({
                    'merge_gap_seconds': 900.0,
                    'scheduled_entries': [
                        {'ts': now_ep + 3600.0, 'reason': 'reboot', 'pin': True},
                        {'ts': now_ep + 7200.0, 'reason': 'reboot + Gather', 'pin': False},
                    ],
                }, f)
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = []
            drv = _FakeDriver([])

            class FakeLaunch:
                def __init__(self, driver, **kw):
                    self.just_launched = False

                def run(self, screen=None, allow_launch=True):
                    return True

            sched_out = {}
            with mock.patch.object(alt_main.time, 'time', return_value=now_ep):
                ok = alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    launch_task_cls=FakeLaunch,
                    matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    schedule_out=sched_out,
                    report_fn=lambda _m: True,
                )
            self.assertTrue(ok)
            reasons = [e['reason'] for e in sched_out['scheduled_entries']]
            self.assertFalse(any('reboot' in r.lower() for r in reasons), f"Stale reboot remained: {reasons}")
            self.assertIn('Gather', reasons)

    def test_clamped_interval_delay_uses_cycle_reason_not_gather(self):
        jst = timezone(timedelta(hours=9))
        # Monday 15:00 JST -> no due VS slot on Monday; next VS daily is Tuesday 12:00 JST (21h away, > 2h)
        now_dt = datetime(2026, 12, 21, 15, 0, 0, tzinfo=jst)
        now_ep = now_dt.timestamp()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['interval_hours'] = 2
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2, 4]
            cfg.ACCOUNTS[1]['gather_return_buffer'] = 60.0
            cfg.ACCOUNTS[1]['vs_records'] = {'enabled': True}

            class FakeLaunch:
                def __init__(self, driver, **kw):
                    self.just_launched = False

                def run(self, screen=None, allow_launch=True):
                    return True

            class FakeGather:
                def __init__(self, *a, **kw):
                    self.last_dispatched = None
                    self.last_reason = 'all_busy'

                def run(self, **kw):
                    return False

            # Case 1: All squad gather timers > 2h (3h and 4h) -> clamped to 2h -> reason MUST be 'Cycle'
            sched_clamped = {}
            with mock.patch.object(alt_main.time, 'time', return_value=now_ep), \
                 mock.patch.object(alt_main, '_interruptible_sleep', return_value=False), \
                 mock.patch.object(
                     alt_main,
                     '_scan_sidebar_gather_remaining',
                     side_effect=lambda **kw: ([10800.0, 14400.0], {2, 4}) if kw.get('return_matched_sids') else [10800.0, 14400.0],
                 ):
                ok1 = alt_main.run_cycle(
                    driver=_FakeDriver([]),
                    cfg=cfg,
                    launch_task_cls=FakeLaunch,
                    gather_task_cls=FakeGather,
                    now_fn=lambda: now_dt,
                    matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    schedule_out=sched_clamped,
                    report_fn=lambda _m: True,
                )
            self.assertTrue(ok1)
            first_entry = sched_clamped['scheduled_entries'][0]
            self.assertAlmostEqual(first_entry['ts'], now_ep + 7200.0, delta=1.0)
            self.assertEqual(first_entry['reason'], 'Cycle')

            # Case 2: Squad 1 = 45m (2700s < 2h), Squad 2 = 4h (14400s > 2h)
            # -> ONLY the 45m+60s 'Gather' entry (NO 2h 'Cycle' entry)
            sched_mixed = {}
            with mock.patch.object(alt_main.time, 'time', return_value=now_ep), \
                 mock.patch.object(alt_main, '_interruptible_sleep', return_value=False), \
                 mock.patch.object(
                     alt_main,
                     '_scan_sidebar_gather_remaining',
                     side_effect=lambda **kw: ([2700.0, 14400.0], {2, 4}) if kw.get('return_matched_sids') else [2700.0, 14400.0],
                 ):
                ok2 = alt_main.run_cycle(
                    driver=_FakeDriver([]),
                    cfg=cfg,
                    launch_task_cls=FakeLaunch,
                    gather_task_cls=FakeGather,
                    now_fn=lambda: now_dt,
                    matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    schedule_out=sched_mixed,
                    report_fn=lambda _m: True,
                )
            self.assertTrue(ok2)
            reasons_mixed = [e['reason'] for e in sched_mixed['scheduled_entries']]
            self.assertIn('Gather', reasons_mixed)
            self.assertNotIn('Cycle', reasons_mixed)
            gather_entry = next(e for e in sched_mixed['scheduled_entries'] if e['reason'] == 'Gather')
            self.assertAlmostEqual(gather_entry['ts'], now_ep + 2760.0, delta=1.0)

            # Case 3: All squads > 2h (3h, 4h) AND VS daily slot in 1h (Tue 11:00 JST -> VS daily at 12:00 JST)
            # -> ONLY the 1h 'VS daily' slot (NO 2h 'Cycle' entry)
            tue_1100 = datetime(2026, 12, 22, 11, 0, 0, tzinfo=jst)
            tue_1100_ep = tue_1100.timestamp()
            sched_vs_near = {}
            with mock.patch.object(alt_main.time, 'time', return_value=tue_1100_ep), \
                 mock.patch.object(alt_main, '_interruptible_sleep', return_value=False), \
                 mock.patch.object(
                     alt_main,
                     '_scan_sidebar_gather_remaining',
                     side_effect=lambda **kw: ([10800.0, 14400.0], {2, 4}) if kw.get('return_matched_sids') else [10800.0, 14400.0],
                 ):
                ok3 = alt_main.run_cycle(
                    driver=_FakeDriver([]),
                    cfg=cfg,
                    launch_task_cls=FakeLaunch,
                    gather_task_cls=FakeGather,
                    now_fn=lambda: tue_1100,
                    matcher=_FakeMatcher({'base_btn.png': (100, 200)}),
                    schedule_out=sched_vs_near,
                    report_fn=lambda _m: True,
                )
            self.assertTrue(ok3)
            reasons_vs_near = [e['reason'] for e in sched_vs_near['scheduled_entries']]
            self.assertIn('VS daily', reasons_vs_near)
            self.assertNotIn('Cycle', reasons_vs_near)

            # Case 4: All squads > 2h (3h, 4h) AND VS slot in 12h (Tue 00:00 JST -> VS daily at 12:00 JST)
            # AND stale 'Cycle' already in .next_run -> exactly ONE 2h 'Cycle' + 12h 'VS daily'
            tue_0000 = datetime(2026, 12, 22, 0, 0, 0, tzinfo=jst)
            tue_0000_ep = tue_0000.timestamp()
            paths = alt_main.resolve_alt_paths(cfg)
            os.makedirs(os.path.dirname(paths['next_run_path']), exist_ok=True)
            with open(paths['next_run_path'], 'w', encoding='utf-8') as f:
                json.dump({
                    'merge_gap_seconds': 900.0,
                    'scheduled_entries': [
                        {'ts': tue_0000_ep + 18000.0, 'reason': 'Cycle', 'pin': False},
                    ],
                }, f)
            alt_main.update_schedule_file(
                paths['next_run_path'],
                [],
                now_epoch_fn=lambda: tue_0000_ep,
                merge_gap_seconds=900.0,
                replace_existing=False,
                new_entries=[
                    {'ts': tue_0000_ep + 7200.0, 'reason': 'Cycle', 'pin': False},
                    {'ts': tue_0000_ep + 43200.0, 'reason': 'VS daily', 'pin': True},
                ],
            )
            with open(paths['next_run_path'], 'r', encoding='utf-8') as f:
                persisted = json.load(f)
            cycle_entries = [e for e in persisted['scheduled_entries'] if 'cycle' in e['reason'].lower()]
            self.assertEqual(len(cycle_entries), 1)
            self.assertAlmostEqual(cycle_entries[0]['ts'], tue_0000_ep + 7200.0, delta=1.0)
            self.assertEqual([e['reason'] for e in persisted['scheduled_entries']], ['Cycle', 'VS daily'])

    def test_startup_maintenance_check_before_relocated_and_defers_30m(self):
        self.assertEqual(alt_main.ALT_MAINTENANCE_DELAY_SECONDS, 1800.0)
        self.assertEqual(alt_main.ALT_MAINTENANCE_CONFIRM_WAIT_SECONDS, 120.0)
        jst = alt_main.JST
        with tempfile.TemporaryDirectory() as tmp:
            cfg = types.SimpleNamespace(
                BASE_DIR=tmp,
                ASSETS_DIR=tmp,
                ALT_LOG_DIR=os.path.join(tmp, 'logs_alt'),
                ALT_DUMP_DIR=os.path.join(tmp, 'dumps_alt'),
                ACCOUNTS=[{
                    'user_id': 'alt_maint',
                    'mode': 'alt',
                    'driver': 'mumu',
                    'simulator_index': 0,
                    'game_package': 'com.fun.lastwar.gp',
                    'interval_hours': 2,
                    'post_launch_delay': 0.0,
                }],
            )
            now_dt = datetime(2026, 12, 23, 16, 30, 0, tzinfo=jst)
            now_ep = now_dt.timestamp()
            with open(os.path.join(tmp, alt_main.BASE_RELOCATED_POPUP_TEMPLATE), 'wb') as f:
                f.write(b'fake')
            paths = alt_main.resolve_alt_paths(cfg)
            os.makedirs(os.path.dirname(paths['next_run_path']), exist_ok=True)
            # Pre-seed an earlier gather slot (in 10m) and a later gather slot (in 60m)
            with open(paths['next_run_path'], 'w', encoding='utf-8') as f:
                json.dump({
                    'merge_gap_seconds': 900.0,
                    'scheduled_entries': [
                        {'ts': now_ep + 600.0, 'reason': 'Gather', 'pin': False},
                        {'ts': now_ep + 3600.0, 'reason': 'Gather', 'pin': False},
                    ],
                }, f)

            class FakeLaunchReady:
                def __init__(self, driver, **kw):
                    self.driver = driver
                    self.just_launched = False

                def run(self, screen=None, allow_launch=True):
                    return True

            class FakeOCR:
                def __init__(self, seq, confirm_box=None):
                    self._seq = list(seq)
                    self._confirm_box = confirm_box

                def extract_texts(self, img, scan_area=None):
                    if len(self._seq) > 1:
                        return self._seq.pop(0)
                    return list(self._seq[0]) if self._seq else []

                def get_text_position(self, img, target_text, scan_area=None):
                    if self._confirm_box and target_text in ('確定', '确定'):
                        return self._confirm_box
                    return None

            reloc_called = []
            reports = []
            sched_out = {}
            sleeps_1 = []

            # Case 1: Maintenance popup detected after launch BEFORE base_relocated_popup.
            # Taps Confirm (440, 960), waits 120s, still maintenance -> defers 30m without running relocated handler.
            with mock.patch.object(alt_main.time, 'time', return_value=now_ep), \
                 mock.patch.object(alt_main, '_interruptible_sleep', side_effect=lambda s, *a, **kw: (sleeps_1.append(s) or False)), \
                 mock.patch.object(alt_main, '_handle_base_relocated', side_effect=lambda **kw: reloc_called.append(True)):
                drv1 = _FakeDriver([])
                alt_main.run_cycle(
                    driver=drv1,
                    cfg=cfg,
                    launch_task_cls=FakeLaunchReady,
                    now_fn=lambda: now_dt,
                    matcher=_FakeMatcher({
                        'base_btn.png': (100, 200),
                        'base_relocated_popup.png': (450, 800),
                    }),
                    ocr_engine=FakeOCR(
                        [[], ['伺服器維護更新中'], ['伺服器維護更新中']],
                        confirm_box=(400, 940, 480, 980),
                    ),
                    schedule_out=sched_out,
                    report_fn=reports.append,
                )

            self.assertEqual(reloc_called, [])
            self.assertIn((440, 960), drv1.taps)
            self.assertIn(120.0, sleeps_1)
            self.assertEqual(sched_out['outcome'], 'skipped')
            self.assertTrue(sched_out['replace_schedule'])
            self.assertAlmostEqual(sched_out['next_delay'], 1800.0, delta=1.0)
            self.assertEqual([e['reason'] for e in sched_out['scheduled_entries']], ['Maintenance', 'Gather'])
            self.assertAlmostEqual(sched_out['scheduled_entries'][0]['ts'], now_ep + 1800.0, delta=1.0)
            self.assertTrue(any('deferred 30m' in r for r in reports))

            # Case 2: Maintenance detected on initial launch screen; after Confirm + 120s wait, game is NOT ready -> defers 30m
            sched_launch = {}
            sleeps_2 = []
            with mock.patch.object(alt_main.time, 'time', return_value=now_ep), \
                 mock.patch.object(alt_main, '_interruptible_sleep', side_effect=lambda s, *a, **kw: (sleeps_2.append(s) or False)), \
                 mock.patch.object(alt_main, '_handle_base_relocated', side_effect=lambda **kw: reloc_called.append(True)):
                drv2 = _FakeDriver([])
                alt_main.run_cycle(
                    driver=drv2,
                    cfg=cfg,
                    launch_task_cls=FakeLaunchReady,
                    now_fn=lambda: now_dt,
                    matcher=_FakeMatcher({}),  # neither base_btn nor world_btn -> not ready
                    ocr_engine=FakeOCR([['Server under maintenance'], []]),
                    schedule_out=sched_launch,
                    report_fn=lambda _m: True,
                )
            self.assertEqual(reloc_called, [])
            self.assertIn(alt_main.DEFAULT_ALT_MAINTENANCE_CONFIRM_POS, drv2.taps)
            self.assertIn(120.0, sleeps_2)
            self.assertEqual(sched_launch['outcome'], 'skipped')
            self.assertAlmostEqual(sched_launch['next_delay'], 1800.0, delta=1.0)

            # Case 3: Maintenance detected on launch -> taps Confirm -> waits 120s -> game IS ready -> continues cycle!
            class FakeGatherNoop:
                def __init__(self, driver, **kw):
                    self.dispatched_squads = []
                    self.last_dispatch_info = ''
                    self.last_failure_reason = None

                def run(self, available_squads=None):
                    return True

            sched_recovered = {}
            sleeps_3 = []
            with mock.patch.object(alt_main.time, 'time', return_value=now_ep), \
                 mock.patch.object(alt_main, '_interruptible_sleep', side_effect=lambda s, *a, **kw: (sleeps_3.append(s) or False)), \
                 mock.patch.object(alt_main, '_handle_base_relocated', side_effect=lambda **kw: reloc_called.append(True)):
                drv3 = _FakeDriver([])
                ok3 = alt_main.run_cycle(
                    driver=drv3,
                    cfg=cfg,
                    launch_task_cls=FakeLaunchReady,
                    gather_task_cls=FakeGatherNoop,
                    now_fn=lambda: now_dt,
                    matcher=_FakeMatcher({
                        'base_btn.png': (100, 200),
                        'base_relocated_popup.png': (450, 800),
                    }),
                    ocr_engine=FakeOCR(
                        [['發現新版本更新'], [], []],
                        confirm_box=(400, 940, 480, 980),
                    ),
                    schedule_out=sched_recovered,
                    report_fn=lambda _m: True,
                )
            self.assertTrue(ok3)
            self.assertIn((440, 960), drv3.taps)
            self.assertIn(120.0, sleeps_3)
            self.assertEqual(reloc_called, [True])
            self.assertEqual(sched_recovered['outcome'], 'success')

    def test_skip_next_alt_cycle_skips_non_vs_and_blocks_vs_or_merged_vs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = types.SimpleNamespace(
                BASE_DIR=tmp,
                ACCOUNTS=[{'user_id': 'alt_test', 'mode': 'alt', 'interval_hours': 5.0}],
            )
            now_ep = 1_700_000_000.0
            next_run_path = os.path.join(tmp, 'logs_alt', '.next_run')

            # 1. Missing .next_run -> status='empty'
            res_empty = alt_main.skip_next_alt_cycle(
                cfg=cfg, now_epoch=now_ep, next_run_path=next_run_path
            )
            self.assertEqual(res_empty['status'], 'empty')
            self.assertIn('/skip_alt_cycle', res_empty['message'])

            # 2. Pure VS slot next -> blocked_vs, file untouched
            alt_main.update_schedule_file(
                next_run_path,
                [],
                now_epoch_fn=lambda: now_ep,
                merge_gap_seconds=900.0,
                replace_existing=True,
                new_entries=[
                    {'ts': now_ep + 1800.0, 'reason': 'VS daily', 'pin': True},
                    {'ts': now_ep + 7200.0, 'reason': 'Gather', 'pin': False},
                ],
            )
            before_pure_vs = alt_main.load_scheduled_entries(next_run_path)
            res_vs = alt_main.skip_next_alt_cycle(
                cfg=cfg, now_epoch=now_ep, next_run_path=next_run_path
            )
            self.assertEqual(res_vs['status'], 'blocked_vs')
            self.assertIn('VS', res_vs['message'])
            self.assertEqual(alt_main.load_scheduled_entries(next_run_path), before_pure_vs)

            # 3. Merged slot containing VS (Gather + VS daily) -> blocked_vs, file untouched
            alt_main.update_schedule_file(
                next_run_path,
                [],
                now_epoch_fn=lambda: now_ep,
                merge_gap_seconds=900.0,
                replace_existing=True,
                new_entries=[
                    {'ts': now_ep + 1500.0, 'reason': 'Gather', 'pin': False},
                    {'ts': now_ep + 1800.0, 'reason': 'VS daily', 'pin': True},
                    {'ts': now_ep + 7200.0, 'reason': 'Gather', 'pin': False},
                ],
            )
            before_merged_vs = alt_main.load_scheduled_entries(next_run_path)
            res_merged_vs = alt_main.skip_next_alt_cycle(
                cfg=cfg, now_epoch=now_ep, next_run_path=next_run_path
            )
            self.assertEqual(res_merged_vs['status'], 'blocked_vs')
            self.assertIn('Gather + VS daily', res_merged_vs['message'])
            self.assertEqual(alt_main.load_scheduled_entries(next_run_path), before_merged_vs)

            # 4. Regular Gather slot followed by VS daily -> skips Gather, preserves VS daily
            alt_main.update_schedule_file(
                next_run_path,
                [],
                now_epoch_fn=lambda: now_ep,
                merge_gap_seconds=900.0,
                replace_existing=True,
                new_entries=[
                    {'ts': now_ep + 1800.0, 'reason': 'Gather', 'pin': False},
                    {'ts': now_ep + 7200.0, 'reason': 'VS daily', 'pin': True},
                ],
            )
            res_skip = alt_main.skip_next_alt_cycle(
                cfg=cfg, now_epoch=now_ep, next_run_path=next_run_path
            )
            self.assertEqual(res_skip['status'], 'skipped')
            self.assertEqual(res_skip['skipped']['reason'], 'Gather')
            self.assertEqual(res_skip['next_entry']['reason'], 'VS daily')
            self.assertTrue(res_skip['next_entry']['pin'])
            self.assertEqual(
                alt_main.load_scheduled_entries(next_run_path),
                [{'ts': now_ep + 7200.0, 'reason': 'VS daily', 'pin': True}],
            )

            # 5. Only one non-VS slot in queue -> synthesizes fallback Cycle at skipped_ts + interval
            alt_main.update_schedule_file(
                next_run_path,
                [],
                now_epoch_fn=lambda: now_ep,
                merge_gap_seconds=900.0,
                replace_existing=True,
                new_entries=[
                    {'ts': now_ep + 1800.0, 'reason': 'Gather', 'pin': False},
                ],
            )
            res_only = alt_main.skip_next_alt_cycle(
                cfg=cfg, now_epoch=now_ep, next_run_path=next_run_path
            )
            self.assertEqual(res_only['status'], 'skipped')
            after_only = alt_main.load_scheduled_entries(next_run_path)
            self.assertEqual(len(after_only), 1)
            self.assertEqual(after_only[0]['reason'], 'Cycle')
            self.assertAlmostEqual(
                after_only[0]['ts'],
                now_ep + 1800.0 + alt_main.DEFAULT_ALT_INTERVAL_HOURS * 3600.0,
                delta=1.0,
            )

    def test_save_and_read_squad_template_with_non_ascii_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            unicode_dir = os.path.join(tmp, '小號日誌_日本語')
            uid = '測試小號1'
            # High-contrast synthetic portrait (std >> SQUAD_TEMPLATE_MIN_STD)
            rng = np.random.RandomState(42)
            tmpl = rng.randint(0, 255, size=(40, 58, 3), dtype=np.uint8)

            alt_main._save_alt_squad_template(unicode_dir, uid, 2, tmpl)
            saved_path = os.path.join(unicode_dir, f'squad_{uid}_2.png')
            self.assertTrue(os.path.isfile(saved_path))

            decoded = alt_main._read_image_unicode(saved_path)
            self.assertIsNotNone(decoded)
            self.assertTrue(np.array_equal(decoded, tmpl))

            # Verify _scan_sidebar_gather_remaining reads the non-ASCII template path cleanly
            screen = np.zeros((1600, 900, 3), dtype=np.uint8)
            screen[420:460, 20:78] = tmpl

            class FakeSidebarMatcher:
                def find_template_img(self, scr, img, threshold=0.80, scan_area=None):
                    self.last_img = img
                    return (49, 440)

            class FakeSidebarOCR:
                def extract_texts(self, scr, scan_area=None):
                    return ['採集中', '01:00:00']

            matcher = FakeSidebarMatcher()
            durations, matched_sids = alt_main._scan_sidebar_gather_remaining(
                screen=screen,
                ocr_engine=FakeSidebarOCR(),
                alt_log_dir=unicode_dir,
                user_id=uid,
                matcher=matcher,
                assets_dir='',
                expected_count=1,
                return_matched_sids=True,
            )
            self.assertEqual(matched_sids, {2})
            self.assertEqual(durations, [3600.0])
            self.assertTrue(np.array_equal(matcher.last_img, tmpl))

    def test_finally_return_to_world_map_guards_errors_and_propagates_task_killed(self):
        frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        class MinimalDriver:
            def screenshot(self):
                return frame

            def tap(self, *a, **kw):
                pass

            def swipe(self, *a, **kw):
                pass

        class EntryOnlyMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                if os.path.basename(path) == alt_main.CRYSTAL_BOSS_ENTRY_TEMPLATE:
                    return (800, 500)
                return None

        class EmptyOCR:
            def extract_texts(self, *a, **kw):
                return []

        drv = MinimalDriver()
        matcher = EntryOnlyMatcher()
        ocr = EmptyOCR()
        acc = {'relocate_notify_target': 'TargetFriend'}

        with tempfile.TemporaryDirectory() as tmp:
            entry_file = os.path.join(tmp, alt_main.CRYSTAL_BOSS_ENTRY_TEMPLATE)
            with open(entry_file, 'wb') as f:
                f.write(b'stub')

            # 1. Non-TaskKilled exception in finally _return_to_world_map must NOT escape
            calls = []

            def boom_cleanup(*a, **kw):
                calls.append(True)
                raise RuntimeError('cleanup boom')

            with mock.patch.object(
                alt_main, '_return_to_world_map', side_effect=boom_cleanup
            ), mock.patch.object(
                alt_main, '_poll_template_pos', return_value=None
            ), mock.patch.object(
                alt_main, '_poll_ocr_target_center', return_value=None
            ), mock.patch.object(
                alt_main, '_poll_template_with_screen', return_value=(None, None)
            ), mock.patch.object(
                alt_main, '_interruptible_sleep', return_value=False
            ):
                ok_share = alt_main._share_location_via_chat(
                    driver=drv, acc=acc, assets_dir=tmp, matcher=matcher, ocr_engine=ocr, stop_event=None
                )
                self.assertFalse(ok_share)

                ok_join, reason_join = alt_main._join_alliance(
                    driver=drv, target_alliance='DGET', assets_dir=tmp, matcher=matcher, ocr_engine=ocr, stop_event=None
                )
                self.assertFalse(ok_join)
                self.assertIsInstance(reason_join, str)

                cb_res = alt_main._attack_crystal_boss(
                    driver=drv, acc=acc, assets_dir=tmp, matcher=matcher, ocr_engine=ocr, stop_event=None
                )
                self.assertIsInstance(cb_res, dict)
                self.assertTrue(cb_res['detected'])
            self.assertEqual(len(calls), 3)

            # 2. TaskKilled in finally _return_to_world_map MUST still propagate
            with mock.patch.object(
                alt_main, '_return_to_world_map', side_effect=alt_main.TaskKilled('killed in cleanup')
            ), mock.patch.object(
                alt_main, '_poll_template_pos', return_value=None
            ), mock.patch.object(
                alt_main, '_poll_ocr_target_center', return_value=None
            ), mock.patch.object(
                alt_main, '_poll_template_with_screen', return_value=(None, None)
            ), mock.patch.object(
                alt_main, '_interruptible_sleep', return_value=False
            ):
                with self.assertRaises(alt_main.TaskKilled):
                    alt_main._share_location_via_chat(
                        driver=drv, acc=acc, assets_dir=tmp, matcher=matcher, ocr_engine=ocr, stop_event=None
                    )
                with self.assertRaises(alt_main.TaskKilled):
                    alt_main._join_alliance(
                        driver=drv, target_alliance='DGET', assets_dir=tmp, matcher=matcher, ocr_engine=ocr, stop_event=None
                    )
                with self.assertRaises(alt_main.TaskKilled):
                    alt_main._attack_crystal_boss(
                        driver=drv, acc=acc, assets_dir=tmp, matcher=matcher, ocr_engine=ocr, stop_event=None
                    )

    def test_w4_find_any_ocr_target_center_4_tier_fallback(self):
        frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        # Tier 1: find_any_keyword_center
        t1_calls = []

        class Tier1OCR:
            def find_any_keyword_center(self, img, keywords, scan_area=None, case_sensitive=False):
                t1_calls.append((tuple(keywords), scan_area, case_sensitive))
                return (300, 400)

        self.assertEqual(
            alt_main._find_any_ocr_target_center(Tier1OCR(), frame, (' 確定 ', 'OK'), scan_area=(10, 20, 500, 600)),
            (300, 400),
        )
        self.assertEqual(t1_calls, [(('確定', 'ok'), (10, 20, 500, 600), False)])

        # Tier 2: extract_items (preserves keyword priority order over item order)
        class Tier2OCR:
            def extract_items(self, img, scan_area=None):
                return [
                    ('OK', [100, 100, 140, 140], 0.99),
                    ('確定', [200, 200, 240, 240], 0.99),
                ]

        self.assertEqual(
            alt_main._find_any_ocr_target_center(Tier2OCR(), frame, ('確定', 'OK')),
            (220, 220),
        )

        # Tier 3: _run_ocr
        class _Res:
            txts = ['Confirm']
            boxes = [[[50, 60], [150, 60], [150, 100], [50, 100]]]

        class Tier3OCR:
            def _run_ocr(self, cropped):
                return _Res()

        self.assertEqual(
            alt_main._find_any_ocr_target_center(Tier3OCR(), frame, ('確定', 'confirm'), scan_area=(100, 200, 500, 600)),
            (200, 280),
        )

        # Tier 4: get_text_position fallback
        class Tier4OCR:
            def get_text_position(self, img, target_text, scan_area=None):
                if target_text == '首領':
                    return (300, 400, 380, 440)
                return None

        self.assertEqual(
            alt_main._find_any_ocr_target_center(Tier4OCR(), frame, ('首领', '首領')),
            (340, 420),
        )

    def test_w4_launch_and_wait_ready_dedupes_same_frame_maintenance_ocr(self):
        frame0 = np.zeros((1600, 900, 3), dtype=np.uint8)
        frame1 = np.ones((1600, 900, 3), dtype=np.uint8)
        maint_frames = []

        class TrackOCR:
            def extract_texts(self, img, scan_area=None):
                maint_frames.append(img)
                return []

        class ReadyOnSecondLaunch:
            def __init__(self, driver, **kw):
                self.driver = driver
                self.just_launched = False

            def _is_game_ready(self, img):
                return img is frame1

            def run(self, screen=None, allow_launch=True):
                # Calls _is_game_ready on initial `screen` (already checked!), then on new `frame1`
                self._is_game_ready(screen)
                return self._is_game_ready(frame1)

        with tempfile.TemporaryDirectory() as tmp:
            ok = alt_main._launch_and_wait_ready(
                driver=_FakeDriver([frame1]),
                screen=frame0,
                game_package='com.fun.lastwar.gp',
                launch_timeout=5.0,
                assets_dir=tmp,
                matcher=_FakeMatcher({}),
                stop_event=None,
                launch_task_cls=ReadyOnSecondLaunch,
                ocr_engine=TrackOCR(),
                maintenance_out={},
            )
        self.assertTrue(ok)
        # frame0 checked ONCE (not twice!), frame1 checked ONCE
        self.assertEqual(len(maint_frames), 2)
        self.assertIs(maint_frames[0], frame0)
        self.assertIs(maint_frames[1], frame1)

    def test_w4_sidebar_single_matchtemplate_dual_thresholds_and_4ch_gray(self):
        with tempfile.TemporaryDirectory() as tmp:
            alt_dir = os.path.join(tmp, 'logs_alt')
            assets_dir = os.path.join(tmp, 'assets')
            os.makedirs(alt_dir, exist_ok=True)
            os.makedirs(assets_dir, exist_ok=True)

            # Build deterministic textured BGRA screen (4-channel) and plant sq1 (leader) + sq2 (learned)
            rng = np.random.default_rng(42)
            screen_bgra = rng.integers(0, 255, size=(1600, 900, 4), dtype=np.uint8)
            screen_bgra[:, :, 3] = 255
            leader_patch = screen_bgra[360:400, 30:70, :3].copy()
            sq2_patch = screen_bgra[460:500, 30:70, :3].copy()
            alt_main.cv2.imwrite(os.path.join(assets_dir, 'quad_leader.png'), leader_patch)
            alt_main.cv2.imwrite(os.path.join(alt_dir, 'squad_alt1_2.png'), sq2_patch)

            match_calls = [0]
            orig_match = alt_main.cv2.matchTemplate

            def counting_match(*a, **kw):
                match_calls[0] += 1
                return orig_match(*a, **kw)

            class DummyOCR:
                def extract_texts(self, img, scan_area=None):
                    return ['01:00:00']

            with mock.patch.object(alt_main.cv2, 'matchTemplate', side_effect=counting_match), \
                 mock.patch.object(alt_main, 'read_sidebar_status_and_remaining', return_value=('01:00:00', 3600.0)):
                durs, sids = alt_main._scan_sidebar_gather_remaining(
                    screen=screen_bgra,
                    ocr_engine=DummyOCR(),
                    alt_log_dir=alt_dir,
                    user_id='alt1',
                    matcher=alt_main.TemplateMatcher(),
                    assets_dir=assets_dir,
                    return_matched_sids=True,
                )
            self.assertEqual(sids, {1, 2})
            self.assertEqual(len(durs), 2)
            # Exactly 1 cv2.matchTemplate call per present template (2 total, not 4!)
            self.assertEqual(match_calls[0], 2)

    def test_w4_single_next_run_read_in_prune_skip_and_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            next_run = os.path.join(tmp, '.next_run')
            now_ep = 1_770_000_000.0
            with open(next_run, 'w', encoding='utf-8') as f:
                json.dump({
                    'merge_gap_seconds': 600.0,
                    'scheduled_entries': [
                        {'ts': now_ep - 100.0, 'reason': 'Gather', 'pin': False},
                        {'ts': now_ep + 1800.0, 'reason': 'Gather', 'pin': False},
                        {'ts': now_ep + 5400.0, 'reason': 'Gather', 'pin': False},
                    ],
                }, f)

            real_open = open
            reads = []

            def spy_open(file, mode='r', *a, **kw):
                if 'r' in mode and os.path.abspath(str(file)) == os.path.abspath(next_run):
                    reads.append(str(file))
                return real_open(file, mode, *a, **kw)

            with mock.patch('builtins.open', side_effect=spy_open):
                removed, remaining = alt_main.prune_expired_schedule_file(next_run, now_epoch_fn=lambda: now_ep)
            self.assertEqual(removed, 1)
            self.assertEqual(len(remaining), 2)
            self.assertEqual(len(reads), 1)

            reads.clear()
            with mock.patch('builtins.open', side_effect=spy_open):
                res = alt_main.skip_next_alt_cycle(now_epoch=now_ep, next_run_path=next_run)
            self.assertEqual(res['status'], 'skipped')
            self.assertEqual(len(reads), 1)


class TestAltUnifiedShieldIntegration(unittest.TestCase):
    def test_resolve_alt_account_normalizes_auto_shield_and_unified_tasks(self):
        acc_default = alt_main.resolve_alt_account({'user_id': 'alt_def', 'mode': 'alt'})
        sh_def = acc_default['auto_shield']
        self.assertFalse(sh_def['enabled'])
        self.assertEqual(sh_def['priority'], [24])
        self.assertEqual(sh_def['duration_hours'], 24)
        self.assertFalse(sh_def['allow_diamond_buy'])
        self.assertTrue(sh_def['overwrite_active'])
        self.assertEqual(sh_def['base_heart_pos'], (704, 550))

        acc_unified = alt_main.resolve_alt_account({
            'user_id': 'alt_uni',
            'mode': 'alt',
            'auto_shield': {'enabled': False, 'duration_hours': 24, 'overwrite_active': True},
            'tasks': {
                'shield': {
                    'enabled': True,
                    'priority': [72, 24, 12],
                    'allow_diamond_buy': True,
                    'overwrite_active': False,
                    'base_heart_pos': (695, 545),
                },
            },
        })
        sh_uni = acc_unified['auto_shield']
        self.assertTrue(sh_uni['enabled'])
        self.assertEqual(sh_uni['priority'], [72, 24, 12])
        self.assertEqual(sh_uni['duration_hours'], 72)
        self.assertTrue(sh_uni['allow_diamond_buy'])
        self.assertFalse(sh_uni['overwrite_active'])
        self.assertEqual(sh_uni['base_heart_pos'], (695, 545))

    def test_run_cycle_strict_order_share_join_shield_vs_scheduled_and_forced(self):
        from tasks.shield_task import JST

        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        sat_1104 = datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST)
        sun_1400 = datetime(2026, 12, 27, 14, 0, 0, tzinfo=JST)

        for mode_label, now_dt, force_shield, shield_enabled in (
            ('scheduled', sat_1104, False, True),
            ('forced', sun_1400, True, False),
        ):
            order = []

            class FakeLaunchTask:
                just_launched = False

                def __init__(self, driver, **kwargs):
                    pass

                def run(self, screen=None, allow_launch=True):
                    return True

            class RecordingShieldTask:
                def __init__(self, **kwargs):
                    pass

                def run(self, slot):
                    order.append(('shield', bool(slot.get('forced'))))
                    return {
                        'status': 'activated',
                        'duration_hours': 12,
                        'active_shield_detected': False,
                        'overwrote_existing': False,
                        'kept_existing': False,
                        'bought_with_diamonds': False,
                        'owned_after': 2,
                    }

            class RecordingVSTask:
                def __init__(self, **kwargs):
                    pass

                def run(self, due_slot):
                    order.append(('vs_records', due_slot['slot_name']))
                    return {'slot_name': due_slot['slot_name'], 'status': 'completed', 'images_sent': 1}

            class RecordingGatherTask:
                def __init__(self, driver, **kwargs):
                    self.dispatched_squad = None
                    self.last_gather_info = None
                    self.last_badge_diag = {}

                def run(self, available_squads=None):
                    return False

            with tempfile.TemporaryDirectory() as tmp:
                cfg = _make_merged_cfg(tmp)
                cfg.ACCOUNTS[1]['relocate_notify_target'] = 'Olivia小明'
                cfg.ACCOUNTS[1]['post_gather_wait'] = 0.0
                cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
                cfg.ACCOUNTS[1]['auto_shield'] = {
                    'enabled': shield_enabled,
                    'weekdays': [6],
                    'time': '11:04',
                    'valid_until': '12:00',
                    'priority': [24, 12],
                    'overwrite_active': True,
                }
                cfg.ASSETS_DIR = tmp
                for asset_name in ('base_btn.png', 'world_btn.png', 'go_back_btn.png'):
                    with open(os.path.join(cfg.ASSETS_DIR, asset_name), 'wb') as f:
                        f.write(b'')

                call_log = []
                driver = _FakeDriver(call_log, [f_world] * 8)

                def fake_share(**kwargs):
                    order.append(('share_location', True))
                    return True

                def fake_join(**kwargs):
                    order.append(('join_alliance', kwargs['target_alliance']))
                    return True, 'Applied'

                with (
                    mock.patch.object(alt_main.time, 'time', return_value=now_dt.timestamp()),
                    mock.patch.object(alt_main, '_interruptible_sleep', return_value=False),
                    mock.patch.object(alt_main, '_is_base_relocated_popup', return_value=False),
                    mock.patch.object(alt_main, '_share_location_via_chat', side_effect=fake_share),
                    mock.patch.object(alt_main, '_join_alliance', side_effect=fake_join),
                    mock.patch.object(
                        alt_main,
                        'resolve_due_vs_slot',
                        return_value={'slot_name': 'daily', 'wait_seconds': 0.0, 'target_weekday': 1},
                    ),
                ):
                    ok = alt_main.run_cycle(
                        driver=driver,
                        cfg=cfg,
                        matcher=_FakeMatcher({}),
                        ocr_engine=types.SimpleNamespace(extract_texts=lambda *a, **kw: []),
                        launch_task_cls=FakeLaunchTask,
                        gather_task_cls=RecordingGatherTask,
                        shield_task_cls=RecordingShieldTask,
                        vs_task_cls=RecordingVSTask,
                        force_share_location=True,
                        join_alliance='DGET',
                        force_activate_shield=force_shield,
                        now_fn=lambda: now_dt,
                        report_fn=lambda _: None,
                    )

            self.assertTrue(ok, mode_label)
            self.assertEqual(
                order,
                [
                    ('share_location', True),
                    ('join_alliance', 'DGET'),
                    ('shield', force_shield),
                    ('vs_records', 'daily'),
                ],
                mode_label,
            )

    def test_kept_existing_treated_as_success_and_reports_overwrite_vs_kept(self):
        from tasks.shield_task import JST

        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        sat_1104 = datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST)

        class FakeLaunchTask:
            just_launched = False

            def __init__(self, driver, **kwargs):
                pass

            def run(self, screen=None, allow_launch=True):
                return True

        class KeptShieldTask:
            def __init__(self, **kwargs):
                pass

            def run(self, slot):
                return {
                    'status': 'kept_existing',
                    'duration_hours': 24,
                    'active_shield_detected': True,
                    'overwrote_existing': False,
                    'kept_existing': True,
                    'bought_with_diamonds': False,
                }

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['post_gather_wait'] = 0.0
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = []
            cfg.ACCOUNTS[1]['auto_shield'] = {
                'enabled': True,
                'weekdays': [6],
                'time': '11:04',
                'valid_until': '12:00',
                'priority': [24],
                'overwrite_active': False,
            }
            cfg.ASSETS_DIR = tmp
            for asset_name in ('base_btn.png', 'world_btn.png', 'go_back_btn.png'):
                with open(os.path.join(cfg.ASSETS_DIR, asset_name), 'wb') as f:
                    f.write(b'')

            driver = _FakeDriver([], [f_world] * 4)
            reports = []
            photos = []
            sched_out = {}

            with (
                mock.patch.object(alt_main.time, 'time', return_value=sat_1104.timestamp()),
                mock.patch.object(alt_main, '_interruptible_sleep', return_value=False),
                mock.patch.object(alt_main, '_is_base_relocated_popup', return_value=False),
            ):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=_FakeMatcher({'world_btn.png': (806, 1529)}),
                    ocr_engine=types.SimpleNamespace(extract_texts=lambda *a, **kw: []),
                    launch_task_cls=FakeLaunchTask,
                    shield_task_cls=KeptShieldTask,
                    now_fn=lambda: sat_1104,
                    report_fn=reports.append,
                    photo_report_fn=lambda img, cap: photos.append((img, cap)),
                    schedule_out=sched_out,
                )

            self.assertTrue(ok)
            self.assertEqual(sched_out['outcome'], 'success')
            self.assertEqual(photos, [])
            self.assertIn(
                'Shield: Active shield already present — kept without overwriting',
                reports[0],
            )
            stats_txt = alt_main.format_alt_stats_report(cfg=cfg, now_epoch=sat_1104.timestamp())
            self.assertIn('OK (active shield kept)', stats_txt)

        # Direct format_cycle_report check for overwritten + diamond-bought shield
        overwrite_report = alt_main.format_cycle_report({
            'user_id': 'alt1',
            'outcome': 'success',
            'launch_ok': True,
            'shield_ran': True,
            'shield_status': 'activated',
            'shield_duration_hours': 24,
            'shield_active_detected': True,
            'shield_overwrote': True,
            'shield_bought_with_diamonds': True,
            'shield_owned_after': 0,
        })
        self.assertIn('Shield: Activated (24h, overwrote existing, bought with diamonds, left: 0)', overwrite_report)
        self.assertIn('Active Shield: Detected — existing shield was overwritten', overwrite_report)

    def test_scheduled_shield_honors_pre_wait_and_marks_scheduled_slot_completed(self):
        from tasks.shield_task import JST, ShieldStateStore

        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        sat_1059_30 = datetime(2026, 12, 26, 10, 59, 30, tzinfo=JST)
        clock = {'now': sat_1059_30}
        sleeps = []
        seen_slots = []

        class FakeLaunchTask:
            just_launched = False

            def __init__(self, driver, **kwargs):
                pass

            def run(self, screen=None, allow_launch=True):
                return True

        class RecordingShieldTask:
            def __init__(self, **kwargs):
                self.state_path = kwargs['state_path']

            def run(self, slot):
                seen_slots.append(dict(slot))
                ShieldStateStore(self.state_path).mark_slot_completed(slot['slot_key'])
                return {
                    'status': 'activated',
                    'duration_hours': 24,
                    'overwrote_existing': False,
                    'kept_existing': False,
                    'bought_with_diamonds': False,
                }

        def fake_sleep(secs, ev=None):
            sleeps.append(secs)
            clock['now'] = clock['now'] + timedelta(seconds=secs)
            return False

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['post_gather_wait'] = 0.0
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = []
            cfg.ACCOUNTS[1]['auto_shield'] = {
                'enabled': True,
                'weekdays': [6],
                'time': '11:04',
                'pre_wait_minutes': 5,
                'priority': [24],
            }
            cfg.ASSETS_DIR = tmp
            for asset_name in ('base_btn.png', 'world_btn.png', 'go_back_btn.png'):
                with open(os.path.join(cfg.ASSETS_DIR, asset_name), 'wb') as f:
                    f.write(b'')

            driver = _FakeDriver([], [f_world] * 4)
            with (
                mock.patch.object(alt_main.time, 'time', side_effect=lambda: clock['now'].timestamp()),
                mock.patch.object(alt_main, '_interruptible_sleep', side_effect=fake_sleep),
                mock.patch.object(alt_main, '_is_base_relocated_popup', return_value=False),
            ):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=_FakeMatcher({'world_btn.png': (806, 1529)}),
                    ocr_engine=types.SimpleNamespace(extract_texts=lambda *a, **kw: []),
                    launch_task_cls=FakeLaunchTask,
                    shield_task_cls=RecordingShieldTask,
                    force_activate_shield=False,
                    now_fn=lambda: clock['now'],
                    report_fn=lambda _: None,
                )

            self.assertTrue(ok)
            self.assertEqual(sleeps, [270.0])
            self.assertEqual(len(seen_slots), 1)
            self.assertEqual(seen_slots[0]['slot_key'], 'shield:2026-12-26')
            self.assertFalse(seen_slots[0]['forced'])
            paths = alt_main.resolve_alt_paths(cfg)
            self.assertTrue(ShieldStateStore(paths['shield_state_path']).is_slot_completed('shield:2026-12-26'))

    def test_pre_wait_shield_defers_to_due_sat_weekly_vs_before_sleeping_to_1104(self):
        from tasks.shield_task import JST, ShieldStateStore

        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        sat_1059_10 = datetime(2026, 12, 26, 10, 59, 10, tzinfo=JST)
        clock = {'now': sat_1059_10}
        events = []

        class FakeLaunchTask:
            just_launched = False

            def __init__(self, driver, **kwargs):
                pass

            def run(self, screen=None, allow_launch=True):
                return True

        class RecordingVSTask:
            def __init__(self, **kwargs):
                pass

            def run(self, due_slot, **kwargs):
                events.append(('vs_records', due_slot['slot_name']))
                clock['now'] = clock['now'] + timedelta(seconds=20)  # 10:59:30 JST after VS finishes
                return {'slot_name': due_slot['slot_name'], 'status': 'completed', 'images_sent': 2}

        class RecordingShieldTask:
            def __init__(self, **kwargs):
                self.state_path = kwargs['state_path']

            def run(self, slot):
                events.append(('shield', slot['slot_key']))
                ShieldStateStore(self.state_path).mark_slot_completed(slot['slot_key'])
                return {'status': 'activated', 'duration_hours': 24}

        def fake_sleep(secs, ev=None):
            events.append(('sleep', round(secs, 1)))
            clock['now'] = clock['now'] + timedelta(seconds=secs)
            return False

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['post_gather_wait'] = 0.0
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = []
            cfg.ACCOUNTS[1]['auto_shield'] = {
                'enabled': True,
                'weekdays': [6],
                'time': '11:04',
                'pre_wait_minutes': 5,
                'priority': [24],
            }
            cfg.ASSETS_DIR = tmp
            for asset_name in ('base_btn.png', 'world_btn.png', 'go_back_btn.png'):
                with open(os.path.join(cfg.ASSETS_DIR, asset_name), 'wb') as f:
                    f.write(b'')

            driver = _FakeDriver([], [f_world] * 4)
            with (
                mock.patch.object(alt_main.time, 'time', side_effect=lambda: clock['now'].timestamp()),
                mock.patch.object(alt_main, '_interruptible_sleep', side_effect=fake_sleep),
                mock.patch.object(alt_main, '_is_base_relocated_popup', return_value=False),
                mock.patch.object(
                    alt_main,
                    'resolve_due_vs_slot',
                    return_value={'slot_name': 'sat_weekly', 'wait_seconds': 0.0, 'target_weekday': 5},
                ),
            ):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=_FakeMatcher({'world_btn.png': (806, 1529)}),
                    ocr_engine=types.SimpleNamespace(extract_texts=lambda *a, **kw: []),
                    launch_task_cls=FakeLaunchTask,
                    shield_task_cls=RecordingShieldTask,
                    vs_task_cls=RecordingVSTask,
                    now_fn=lambda: clock['now'],
                    report_fn=lambda _: None,
                )

        self.assertTrue(ok)
        self.assertEqual(
            events,
            [
                ('vs_records', 'sat_weekly'),
                ('sleep', 270.0),  # 10:59:30 -> 11:04:00 JST
                ('shield', 'shield:2026-12-26'),
            ],
        )

    def test_supervisor_stop_defers_during_screenshot_and_vs_and_breaks_on_vs_yield(self):
        from tasks.shield_task import JST

        f_world = np.full((1600, 900, 3), 1, dtype=np.uint8)
        tue_1205 = datetime(2026, 12, 22, 12, 5, 0, tzinfo=JST)

        class FakeLaunchTask:
            just_launched = False

            def __init__(self, driver, **kwargs):
                pass

            def run(self, screen=None, allow_launch=True):
                return True

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_merged_cfg(tmp)
            cfg.ACCOUNTS[1]['post_gather_wait'] = 0.0
            cfg.ACCOUNTS[1]['gather_preference']['squads'] = [2]
            cfg.ACCOUNTS[1]['gold_mine_pos'] = (115, 456)
            cfg.ASSETS_DIR = tmp
            for asset_name in ('base_btn.png', 'world_btn.png', 'go_back_btn.png'):
                with open(os.path.join(cfg.ASSETS_DIR, asset_name), 'wb') as f:
                    f.write(b'')

            stop_flag_path = os.path.join(tmp, '.supervisor_stop')
            busy_flag_path = os.path.join(tmp, '.supervisor_busy')

            # Case 1: .supervisor_stop arrives during VSRecordsTask capture; stop_event stays unset
            # during VS capture, .supervisor_busy records 'vs_capture', VS yields before upload,
            # and run_cycle breaks cleanly skipping Gather & Base mine!
            observed = {'gather_called': False, 'busy_during_vs': None, 'stop_during_vs': None}
            stop_ev = threading.Event()
            sup_stop_ev = threading.Event()

            class YieldingVSTask:
                def __init__(self, supervisor_stop_fn=None, phase_cb=None, **kwargs):
                    self.supervisor_stop_fn = supervisor_stop_fn
                    self.phase_cb = phase_cb

                def run(self, due_slot):
                    self.phase_cb('vs_capture')
                    with open(stop_flag_path, 'w', encoding='utf-8') as f:
                        f.write('stop\n')
                    sup_stop_ev.set()
                    if os.path.isfile(busy_flag_path):
                        with open(busy_flag_path, 'r', encoding='utf-8') as f:
                            observed['busy_during_vs'] = json.load(f)
                    observed['stop_during_vs'] = stop_ev.is_set()
                    self.phase_cb(None)
                    return {
                        'slot_name': due_slot['slot_name'],
                        'status': 'yielded_before_upload',
                        'yielded': True,
                        'counts': {'daily': 2},
                        'images_captured': 2,
                        'images_sent': 0,
                    }

            class ForbiddenGatherTask:
                def __init__(self, driver, **kwargs):
                    self.dispatched_squad = None
                    self.last_gather_info = None
                    self.last_badge_diag = {}

                def run(self, available_squads=None):
                    observed['gather_called'] = True
                    return True

            driver = _FakeDriver([], [f_world] * 4)
            reports = []
            with (
                mock.patch.object(alt_main.time, 'time', return_value=tue_1205.timestamp()),
                mock.patch.object(alt_main, '_interruptible_sleep', return_value=False),
                mock.patch.object(alt_main, '_is_base_relocated_popup', return_value=False),
                mock.patch.object(
                    alt_main,
                    'resolve_due_vs_slot',
                    return_value={'slot_name': 'daily', 'wait_seconds': 0.0, 'target_weekday': 1},
                ),
            ):
                ok = alt_main.run_cycle(
                    driver=driver,
                    cfg=cfg,
                    matcher=_FakeMatcher({}),
                    ocr_engine=types.SimpleNamespace(extract_texts=lambda *a, **kw: []),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=ForbiddenGatherTask,
                    vs_task_cls=YieldingVSTask,
                    stop_event=stop_ev,
                    supervisor_stop_event=sup_stop_ev,
                    supervisor_stop_path=stop_flag_path,
                    supervisor_busy_path=busy_flag_path,
                    now_fn=lambda: tue_1205,
                    report_fn=reports.append,
                )

            self.assertTrue(ok)
            self.assertEqual((observed['busy_during_vs'] or {}).get('phase'), 'vs_capture')
            self.assertFalse(observed['stop_during_vs'])
            self.assertFalse(observed['gather_called'])
            self.assertNotIn((115, 456), driver.taps)  # Base gold mine skipped
            self.assertTrue(stop_ev.is_set())
            self.assertFalse(os.path.exists(busy_flag_path))
            self.assertIn('yielded - resume next cycle', reports[0])

            # Case 2: Standalone screenshot protection (report_crash_screenshot writes 'screenshot' busy flag)
            busy_during_shot = []

            class ShotDriver:
                def screenshot(self):
                    if os.path.isfile(busy_flag_path):
                        with open(busy_flag_path, 'r', encoding='utf-8') as f:
                            busy_during_shot.append(json.load(f))
                    return f_world

                def close_app(self, pkg):
                    return True

            alt_main.report_crash_screenshot(
                driver=ShotDriver(),
                cfg=cfg,
                supervisor_busy_path=busy_flag_path,
                report_fn=lambda _: None,
                photo_report_fn=lambda *_a: None,
            )
            self.assertEqual([d.get('phase') for d in busy_during_shot], ['screenshot'])
            self.assertFalse(os.path.exists(busy_flag_path))

            # Case 3: Outside protected phases, .supervisor_stop propagates to stop_ev
            os.remove(stop_flag_path) if os.path.exists(stop_flag_path) else None
            stop_ev3 = threading.Event()
            sup_stop_ev3 = threading.Event()
            with open(stop_flag_path, 'w', encoding='utf-8') as f:
                f.write('stop\n')
            ok3 = alt_main.run_cycle(
                driver=_FakeDriver([], [f_world]),
                cfg=cfg,
                matcher=_FakeMatcher({}),
                ocr_engine=types.SimpleNamespace(extract_texts=lambda *a, **kw: []),
                launch_task_cls=FakeLaunchTask,
                stop_event=stop_ev3,
                supervisor_stop_event=sup_stop_ev3,
                supervisor_stop_path=stop_flag_path,
                supervisor_busy_path=busy_flag_path,
                now_fn=lambda: tue_1205,
                report_fn=lambda _: None,
            )
            self.assertFalse(ok3)
            self.assertTrue(stop_ev3.is_set())

    def test_wave45_forced_shield_during_sat_pre_wait_runs_immediately_and_protects_stop(self):
        from datetime import datetime, timedelta, timezone

        jst = timezone(timedelta(hours=9))
        sat_1100 = datetime(2026, 12, 26, 11, 0, 0, tzinfo=jst)  # inside pre_wait_minutes=5 for 11:04
        f_world = np.zeros((1600, 900, 3), dtype=np.uint8)

        class FakeLaunchTask:
            def __init__(self, driver, **kwargs):
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

        events = []
        observed = {'busy_during_shield': None, 'stop_during_shield': None}
        sleeps = []

        with tempfile.TemporaryDirectory() as tmp:
            stop_flag_path = os.path.join(tmp, '.supervisor_stop')
            busy_flag_path = os.path.join(tmp, '.supervisor_busy')
            cfg = types.SimpleNamespace(
                BASE_DIR=tmp,
                ASSETS_DIR=tmp,
                ALT_LOG_DIR=os.path.join(tmp, 'logs_alt'),
                ALT_DUMP_DIR=os.path.join(tmp, 'dumps_alt'),
                ALT_VS_OUTPUT_DIR=os.path.join(tmp, 'vs_records'),
                ACCOUNTS=[{
                    'user_id': 'alt_w45',
                    'mode': 'alt',
                    'pause_gather_sat': True,
                    'auto_shield': {'enabled': True, 'weekdays': [6], 'time': '11:04', 'pre_wait_minutes': 5},
                    'vs_records': {'enabled': True, 'chat_name': 'VSChat', 'sat_weekly_time': '11:00'},
                }],
                TELEGRAM_BOT_TOKEN='',
                TELEGRAM_ALLOWED_USERS=[],
            )

            stop_ev = threading.Event()
            sup_stop_ev = threading.Event()

            class OrderShieldTask:
                def __init__(self, **kwargs):
                    self.stop_event = kwargs.get('stop_event')

                def run(self, slot):
                    events.append(('shield', slot.get('forced'), slot.get('wait_seconds')))
                    if os.path.isfile(busy_flag_path):
                        with open(busy_flag_path, 'r', encoding='utf-8') as f:
                            observed['busy_during_shield'] = json.load(f)
                    # Trigger supervisor stop mid-shield: must be deferred until shield returns!
                    with open(stop_flag_path, 'w', encoding='utf-8') as f:
                        f.write('stop\n')
                    sup_stop_ev.set()
                    observed['stop_during_shield'] = bool(self.stop_event and self.stop_event.is_set())
                    return {'status': 'activated', 'duration_hours': 24}

            class OrderVSTask:
                def __init__(self, **kwargs):
                    pass

                def run(self, slot):
                    events.append(('vs', slot.get('slot_name')))
                    return {'status': 'completed'}

            reports = []
            with mock.patch.object(
                alt_main,
                '_interruptible_sleep',
                side_effect=lambda sec, *a, **kw: (sleeps.append(sec), False)[1],
            ):
                ok = alt_main.run_cycle(
                    driver=_FakeDriver([], [f_world]),
                    cfg=cfg,
                    matcher=_FakeMatcher({'base_btn.png': (806, 1529)}),
                    ocr_engine=types.SimpleNamespace(extract_texts=lambda *a, **kw: []),
                    launch_task_cls=FakeLaunchTask,
                    shield_task_cls=OrderShieldTask,
                    vs_task_cls=OrderVSTask,
                    force_activate_shield=True,
                    stop_event=stop_ev,
                    supervisor_stop_event=sup_stop_ev,
                    supervisor_stop_path=stop_flag_path,
                    supervisor_busy_path=busy_flag_path,
                    now_fn=lambda: sat_1100,
                    report_fn=reports.append,
                )

            self.assertTrue(ok)
            # Shield ran FIRST with forced=True and wait_seconds=0.0 (NO 240s pre-wait sleep, NO VS first!)
            self.assertEqual(events, [('shield', True, 0.0)])
            self.assertFalse(any(s >= 60.0 for s in sleeps), sleeps)
            self.assertEqual((observed['busy_during_shield'] or {}).get('phase'), 'shield')
            self.assertFalse(observed['stop_during_shield'])
            self.assertTrue(stop_ev.is_set())
            self.assertFalse(os.path.exists(busy_flag_path))

    def test_alt_settings_override_honored_by_get_alt_accounts_and_run_cycle(self):
        from core.alt_schedule import set_alt_feature_enabled_pure

        with tempfile.TemporaryDirectory() as tmp:
            # Thu 2026-12-24 12:05 JST: both VS daily (12:00) and DSB thu_members (12:00) are in active window
            thu_1205 = datetime(2026, 12, 24, 12, 5, 0, tzinfo=alt_main.JST)
            cfg = _make_merged_cfg(
                tmp,
                accounts=[
                    {
                        'user_id': 'alt1',
                        'mode': 'alt',
                        'driver': 'mumu',
                        'simulator_index': 2,
                        'interval_hours': 5.0,
                        'post_launch_delay': 0.0,
                        'post_base_delay': 0.0,
                        'post_mine_delay': 0.0,
                        'post_gather_wait': 0.0,
                        'vs_records': {'enabled': True},
                        'dsb_records': {'enabled': False},
                    }
                ],
            )
            # Flip VS -> OFF, DSB -> ON via Telegram helper
            set_alt_feature_enabled_pure('vs', False, cfg=cfg, now_epoch=thu_1205.timestamp())
            set_alt_feature_enabled_pure('dsb', True, cfg=cfg, now_epoch=thu_1205.timestamp())

            alts = alt_main.get_alt_accounts(cfg)
            self.assertEqual(len(alts), 1)
            self.assertFalse(alts[0]['vs_records']['enabled'])
            self.assertTrue(alts[0]['dsb_records']['enabled'])

            # Verify run_cycle honors overrides: skips VS, runs DSB, and only schedules future DSB (not VS)
            ran = []

            class FakeLaunchTask:
                def __init__(self, *a, **kw):
                    pass

                def run(self, *a, **kw):
                    return True

            class NoopGatherTask:
                def __init__(self, *a, **kw):
                    pass

                def run(self, *a, **kw):
                    return False

            class TrackingVSTask:
                def __init__(self, **kwargs):
                    pass

                def run(self, slot):
                    ran.append(('vs', slot['slot_name']))
                    return {'status': 'completed'}

            class TrackingDSBTask:
                def __init__(self, **kwargs):
                    pass

                def run(self, slot):
                    ran.append(('dsb', slot['slot_name']))
                    return {
                        'status': 'completed',
                        'slot_name': slot['slot_name'],
                        'images_captured': 1,
                        'rows_parsed': 10,
                        'teams': {'A': 5, 'B': 5},
                    }

            f_world = np.zeros((1600, 900, 3), dtype=np.uint8)
            sched_out = {}
            with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False):
                ok = alt_main.run_cycle(
                    driver=_FakeDriver([], [f_world]),
                    cfg=cfg,
                    matcher=_FakeMatcher({'base_btn.png': (806, 1529)}),
                    ocr_engine=types.SimpleNamespace(extract_texts=lambda *a, **kw: []),
                    launch_task_cls=FakeLaunchTask,
                    gather_task_cls=NoopGatherTask,
                    vs_task_cls=TrackingVSTask,
                    dsb_task_cls=TrackingDSBTask,
                    now_fn=lambda: thu_1205,
                    report_fn=lambda _m: None,
                    schedule_out=sched_out,
                )
            self.assertTrue(ok)
            self.assertEqual(ran, [('dsb', 'thu_members')])
            sched_reasons = [e.get('reason', '') for e in sched_out.get('scheduled_entries', [])]
            self.assertFalse(any('VS ' in r for r in sched_reasons), sched_reasons)

    def test_wave55b_step5_honors_runtime_alt_settings_donate_and_rmd(self):
        with tempfile.TemporaryDirectory() as tmp:
            alt_log = os.path.join(tmp, 'logs_alt')
            os.makedirs(alt_log, exist_ok=True)
            with open(os.path.join(alt_log, 'alt_settings.json'), 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'version': 1,
                        'donate_enabled': False,
                        'donate_rmd_count': 4,
                        'config_baseline': {
                            'donate_enabled': True,
                            'donate_rmd_count': 20,
                        },
                    },
                    f,
                )

            cfg = types.SimpleNamespace(
                ACCOUNTS=[
                    {
                        'user_id': 'alt1',
                        'mode': 'alt',
                        'driver': 'mumu',
                        'simulator_index': 2,
                        'game_package': 'com.fun.lastwar.gp',
                        'donate': {'enabled': True, 'rmd_count': 20},
                    }
                ],
                ASSETS_DIR=tmp,
                ALT_LOG_DIR=alt_log,
                ALT_DUMP_DIR=os.path.join(tmp, 'dumps_alt'),
                VS_RECORDS_DIR=os.path.join(tmp, 'vs'),
                DSB_RECORDS_DIR=os.path.join(tmp, 'dsb'),
            )

            seen_donate = {}

            def fake_alliance_step(**kwargs):
                seen_donate['donate_enabled'] = kwargs.get('donate_enabled')
                seen_donate['rmd_count'] = kwargs.get('rmd_count')
                return {'tech_found': False, 'tech_disabled': True, 'tech_donated': 0, 'tech_rmd_tapped': 0}

            class FakeLaunch:
                def __init__(self, *a, **kw):
                    pass

                def run(self, *a, **kw):
                    return True

            class FakeGather:
                def __init__(self, *a, **kw):
                    pass

                def run(self, *a, **kw):
                    return False

            f_world = np.zeros((1600, 900, 3), dtype=np.uint8)
            with mock.patch.object(alt_main, '_interruptible_sleep', return_value=False), \
                 mock.patch.object(alt_main, '_run_alliance_tech_and_gifts', side_effect=fake_alliance_step), \
                 mock.patch.object(alt_main, '_tap_base_and_gold_mine', return_value=True):
                ok = alt_main.run_cycle(
                    driver=_FakeDriver([], [f_world]),
                    cfg=cfg,
                    matcher=_FakeMatcher({'base_btn.png': (806, 1529)}),
                    ocr_engine=types.SimpleNamespace(extract_texts=lambda *a, **kw: []),
                    launch_task_cls=FakeLaunch,
                    gather_task_cls=FakeGather,
                    now_fn=lambda: datetime(2026, 12, 22, 15, 0, tzinfo=alt_main.JST),
                    report_fn=lambda _m: None,
                )
            self.assertTrue(ok)
            self.assertEqual(seen_donate, {'donate_enabled': False, 'rmd_count': 4})


if __name__ == '__main__':
    unittest.main()
