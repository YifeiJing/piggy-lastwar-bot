# -*- coding: utf-8 -*-
"""Unit tests for merged config.ACCOUNTS ('mode': 'alt'), main.py filtering,
alt_main.py, and isolated logs_alt/ + dumps_alt/ paths."""
from datetime import datetime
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
import main as main_mod
from core.logger import ActivityLogger, read_recent_logs, setup_file_logging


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
        DIG_CAPTURE_DIR=os.path.join(tmp_dir, 'dig_captures'),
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
            self.assertEqual(alts[0]['post_base_delay'], 5.0)
            self.assertEqual(alts[0]['post_mine_delay'], 3.0)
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
        self.assertNotEqual(os.path.abspath(paths['capture_dir']), os.path.abspath(main_config.DIG_CAPTURE_DIR))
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
                self.assertEqual(captured_gather_kwargs['gather_levels'], [9, 8])

                # Squad avatar saved strictly under logs_alt (not logs/)
                expected_avatar = os.path.join(paths['log_dir'], 'squad_alt_test_2.png')
                self.assertTrue(os.path.isfile(expected_avatar))
                self.assertFalse(os.path.exists(cfg.LOG_DIR))

                events = [r['event'] for r in logger.fetch_all()]
                self.assertEqual(events, ['launch', 'gather'])
            finally:
                logger.close()

        ordered = [x for x in call_log if x != 'screenshot']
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

    def test_cycle_uses_default_5s_base_and_3s_mine_wait_timings(self):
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
            self.assertEqual(sleeps, [5.0, 3.0])
            ordered = [x for x in call_log if x != 'screenshot']
            self.assertEqual(
                ordered,
                [
                    ('tap', 100, 200),
                    ('sleep', 5.0),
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
            ordered = [x for x in call_log if x != 'screenshot']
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


if __name__ == '__main__':
    unittest.main()
