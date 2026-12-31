# -*- coding: utf-8 -*-
"""Unit tests for weekly Saturday 11:04 JST Base Shield automation in AltBot."""
import asyncio
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
import tempfile
import threading
import types
import unittest
from unittest import mock

import numpy as np

import alt_main
import supervisor
from tasks.shield_task import (
    ActivateShieldTask,
    DEFAULT_SHIELD_PRE_WAIT_MINUTES,
    DEFAULT_SHIELD_VALID_UNTIL,
    JST,
    SHIELD_CONFIRM_MODAL_AREA,
    SHIELD_LIST_SCAN_AREA,
    SHIELD_LIST_SCROLL_SWIPE,
    SHIELD_LIST_SCROLL_UP_SWIPE,
    SHIELD_PANEL_HEADER_AREA,
    ShieldStateStore,
    _find_cancel_dialog_button,
    _find_confirm_dialog_button,
    _find_duration_card_and_button,
    _matches_duration_title,
    compute_next_shield_entries,
    extract_account_shield_config,
    normalize_shield_config,
    resolve_due_shield_slot,
)


class _ScriptedDriver:
    def __init__(self, frames=None):
        self.frames = list(frames) if frames else [np.zeros((1600, 900, 3), dtype=np.uint8)]
        self.taps = []
        self.swipes = []
        self.closed_packages = []
        self.back_count = 0

    def screenshot(self):
        if len(self.frames) > 1:
            return self.frames.pop(0)
        return self.frames[0] if self.frames else None

    def tap(self, x, y, jitter=2, sleep_time=0.3):
        self.taps.append((int(x), int(y)))
        return True

    def swipe(self, x1, y1, x2, y2, duration_ms=350):
        self.swipes.append((int(x1), int(y1), int(x2), int(y2), int(duration_ms)))
        return True

    def press_back(self):
        self.back_count += 1
        return True

    def close_app(self, pkg):
        self.closed_packages.append(pkg)
        return True


class _SequenceMatcher:
    """Returns per-template coordinate sequences (last value repeats)."""

    def __init__(self, mapping):
        self.mapping = {k: list(v) if isinstance(v, list) else [v] for k, v in mapping.items()}

    def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
        name = os.path.basename(template_path)
        seq = self.mapping.get(name)
        if not seq:
            return None
        if len(seq) > 1:
            return seq.pop(0)
        return seq[0]


class _FakeOCRResult:
    def __init__(self, items):
        self.txts = [t for t, _ in items]
        # Convert (x1, y1, x2, y2) into 4-point quad
        self.boxes = [
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            for _, (x1, y1, x2, y2) in items
        ]


class _ScriptedOCR:
    """Returns full-screen OCR items adjusted for crop offset (each call pops next frame)."""

    def __init__(self, frames_items):
        # frames_items: list of lists of (text, (x1, y1, x2, y2)) in full-screen coords
        self.frames_items = list(frames_items)
        self.calls = 0

    def _run_ocr(self, cropped):
        idx = min(self.calls, len(self.frames_items) - 1)
        self.calls += 1
        return _FakeOCRResult(self.frames_items[idx])


def _make_shield_list_items(
    *,
    owned_24h: int = 4,
    use_24h: bool = True,
    y_shift: int = 0,
):
    """Build OCR items matching MuMu-20261225-223337-912.png relative to SHIELD_LIST_SCAN_AREA=(80,410,...)."""
    # Offsets relative to scan_area (80, 410)
    ox, oy = 80, 410
    btn_text = '使用' if use_24h else '购买并使用'
    return [
        ('8小时防护罩', (188 - ox, 459 - oy + y_shift, 371 - ox, 496 - oy + y_shift)),
        ('购买并使用', (665 - ox, 524 - oy + y_shift, 797 - ox, 561 - oy + y_shift)),
        ('拥有：0', (187 - ox, 642 - oy + y_shift, 265 - ox, 674 - oy + y_shift)),
        ('12小时防护罩', (189 - ox, 704 - oy + y_shift, 381 - ox, 738 - oy + y_shift)),
        ('购买并使用', (665 - ox, 769 - oy + y_shift, 798 - ox, 806 - oy + y_shift)),
        ('24小时防护罩', (188 - ox, 946 - oy + y_shift, 390 - ox, 983 - oy + y_shift)),
        (btn_text, (693 - ox, 1016 - oy + y_shift, 778 - ox, 1073 - oy + y_shift)),
        (f'拥有：{owned_24h}', (187 - ox, 1129 - oy + y_shift, 266 - ox, 1160 - oy + y_shift)),
    ]


class TestShieldScheduleAndState(unittest.TestCase):
    def test_saturday_11_04_schedule_due_idempotency_and_pin_entries(self):
        cfg = normalize_shield_config({
            'enabled': True,
            'weekdays': [6],
            'time': '11:04',
            'valid_until': '12:00',
            'duration_hours': 24,
        })
        with tempfile.TemporaryDirectory() as tmp:
            store = ShieldStateStore(os.path.join(tmp, 'shield_state.json'))

            # Saturday 10:54:00 JST -> outside 5m pre_wait_minutes, not due yet, pinned entry at 11:04 JST
            sat_1054 = datetime(2026, 12, 26, 10, 54, 0, tzinfo=JST)
            self.assertIsNone(resolve_due_shield_slot(sat_1054, cfg, state_store=store))

            # Saturday 10:59:30 JST (inside pre_wait_minutes=5) -> pre-wait due (wait_seconds=270), pinned entry at 11:04 JST
            sat_1059 = datetime(2026, 12, 26, 10, 59, 30, tzinfo=JST)
            pre_due = resolve_due_shield_slot(sat_1059, cfg, state_store=store)
            self.assertIsNotNone(pre_due)
            self.assertEqual(pre_due['wait_seconds'], 270.0)
            self.assertIsNone(resolve_due_shield_slot(sat_1059, cfg, state_store=store, allow_pre_wait=False))
            entries = compute_next_shield_entries(sat_1059, cfg, state_store=store)
            self.assertEqual(len(entries), 1)
            self.assertTrue(entries[0]['pin'])
            self.assertEqual(entries[0]['reason'], 'Shield')
            expected_dt = datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST)
            self.assertEqual(entries[0]['ts'], expected_dt.timestamp())

            # Saturday 11:04:00 JST -> due!
            sat_1104 = datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST)
            due = resolve_due_shield_slot(sat_1104, cfg, state_store=store)
            self.assertIsNotNone(due)
            self.assertEqual(due['slot_key'], 'shield:2026-12-26')
            self.assertEqual(due['duration_hours'], 24)
            self.assertEqual(due['wait_seconds'], 0.0)

            # Delayed Saturday 11:25 JST -> still due inside valid_until (12:00)
            sat_1125 = datetime(2026, 12, 26, 11, 25, 0, tzinfo=JST)
            self.assertIsNotNone(resolve_due_shield_slot(sat_1125, cfg, state_store=store))

            # After completion -> idempotent (not due again same Saturday)
            store.mark_slot_completed('shield:2026-12-26', {'status': 'activated'})
            self.assertIsNone(resolve_due_shield_slot(sat_1125, cfg, state_store=store))
            self.assertEqual(compute_next_shield_entries(sat_1125, cfg, state_store=store), [])

            # Forced run ignores completion & disabled config
            forced = resolve_due_shield_slot(
                sat_1125, {'enabled': False, 'duration_hours': 24}, state_store=store, forced=True
            )
            self.assertIsNotNone(forced)
            self.assertTrue(forced['forced'])

            # Saturday 12:00:00 JST (without completion) -> outside valid_until
            store2 = ShieldStateStore(os.path.join(tmp, 'shield_state2.json'))
            sat_1200 = datetime(2026, 12, 26, 12, 0, 0, tzinfo=JST)
            self.assertIsNone(resolve_due_shield_slot(sat_1200, cfg, state_store=store2))

            # Prune removes slots older than 30 days
            store.mark_slot_completed('shield:2026-11-01', {'completed_at': '2026-11-01T11:04:00+09:00'})
            pruned = store.prune_old_slots(max_age_days=30, now_jst=sat_1125)
            self.assertEqual(pruned, 1)
            self.assertFalse(store.is_slot_completed('shield:2026-11-01'))
            self.assertTrue(store.is_slot_completed('shield:2026-12-26'))

    def test_pinned_shield_entry_survives_15m_merge_window(self):
        sat_1059 = datetime(2026, 12, 26, 10, 59, 0, tzinfo=JST).timestamp()
        sat_1104 = datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST).timestamp()
        sat_1110 = datetime(2026, 12, 26, 11, 10, 0, tzinfo=JST).timestamp()
        merged = alt_main.compute_merged_schedule_entries(
            [
                {'ts': sat_1059, 'reason': 'Gather', 'pin': False},
                {'ts': sat_1104, 'reason': 'Shield', 'pin': True},
                {'ts': sat_1110, 'reason': 'Gather', 'pin': False},
            ],
            merge_gap_seconds=900.0,
        )
        # Gather at 10:59 collapses onto pinned 11:04 and stops (never pushes past 11:04 to 11:10)
        self.assertEqual(merged[0]['ts'], sat_1104)
        self.assertTrue(merged[0]['pin'])
        self.assertIn('Shield', merged[0]['reason'])
        self.assertEqual(merged[1]['ts'], sat_1110)

    def test_ocr_helpers_distinguish_use_buy_and_confirm_modal(self):
        items = [
            ('24小时防护罩', (188, 946, 390, 983)),
            ('使用', (693, 1016, 778, 1073)),
            ('拥有：4', (187, 1129, 266, 1160)),
            ('3天防护罩', (187, 1189, 338, 1226)),
            ('购买并使用', (665, 1255, 797, 1292)),
        ]
        info = _find_duration_card_and_button(items, 24)
        self.assertTrue(info['found'])
        self.assertEqual(info['owned_count'], 4)
        self.assertEqual(info['use_pos'], (735, 1044))
        self.assertIsNone(info['buy_pos'])
        self.assertIsNone(_find_confirm_dialog_button(items))

        modal_items = [
            ('当前已开启防护罩，是否覆盖？', (160, 740, 740, 820)),
            ('取消', (210, 1010, 350, 1070)),
            ('确定', (550, 1010, 690, 1070)),
        ]
        self.assertEqual(_find_confirm_dialog_button(modal_items), (620, 1040))


class TestActivateShieldTaskUI(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.assets_dir = os.path.join(self._tmp.name, 'assets')
        os.makedirs(self.assets_dir, exist_ok=True)
        for tpl in (
            'shield_entry.png',
            'base_btn.png',
            'world_btn.png',
            'general_close_btn.png',
            'go_back_btn.png',
        ):
            with open(os.path.join(self.assets_dir, tpl), 'wb') as f:
                f.write(b'fake')
        self.state_path = os.path.join(self._tmp.name, 'shield_state.json')

    def tearDown(self):
        self._tmp.cleanup()

    def test_full_flow_from_world_map_with_overwrite_confirm(self):
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [(806, 1529), None],
            'world_btn.png': [None, (806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        # OCR calls:
        # 1. header check (SHIELD_PANEL_HEADER_AREA=(40,220,...))
        # 2. ensure shield tab list check (SHIELD_LIST_SCAN_AREA=(80,410,...))
        # 3. 24h card search (SHIELD_LIST_SCAN_AREA)
        # 4. overwrite modal check (SHIELD_CONFIRM_MODAL_AREA=(100,620,...))
        # 5. after-use owned count check (SHIELD_LIST_SCAN_AREA)
        ocr = _ScriptedOCR([
            [('增益效果', (343 - 40, 252 - 220, 556 - 40, 318 - 220))],
            _make_shield_list_items(owned_24h=4, use_24h=True),
            _make_shield_list_items(owned_24h=4, use_24h=True),
            [
                ('当前防护罩将被覆盖', (150 - 100, 760 - 620, 740 - 100, 820 - 620)),
                ('取消', (200 - 100, 1020 - 620, 360 - 100, 1080 - 620)),
                ('确定', (540 - 100, 1020 - 620, 700 - 100, 1080 - 620)),
            ],
            _make_shield_list_items(owned_24h=3, use_24h=True),
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True, 'base_heart_pos': (704, 550), 'duration_hours': 24},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
            now_fn=lambda: datetime(2026, 12, 26, 11, 4, 5, tzinfo=JST),
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'shield:2026-12-26', 'duration_hours': 24, 'forced': False})

        self.assertEqual(res['status'], 'activated')
        self.assertTrue(res['overwrote_existing'])
        self.assertEqual(res['owned_before'], 4)
        self.assertEqual(res['owned_after'], 3)
        # Tap sequence: base_btn -> pink base heart -> shield_entry -> 使用 -> 确定 -> close X -> world_btn
        self.assertEqual(
            drv.taps,
            [(806, 1529), (704, 550), (580, 660), (735, 1044), (620, 1050), (831, 287), (806, 1529)],
        )
        self.assertTrue(ShieldStateStore(self.state_path).is_slot_completed('shield:2026-12-26'))

    def test_out_of_stock_refuses_diamond_buy_by_default(self):
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        ocr = _ScriptedOCR([
            [('增益效果', (343 - 40, 252 - 220, 556 - 40, 318 - 220))],
            _make_shield_list_items(owned_24h=0, use_24h=False),
            _make_shield_list_items(owned_24h=0, use_24h=False),
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True, 'allow_diamond_buy': False},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'shield:2026-12-26', 'duration_hours': 24, 'forced': False})

        self.assertEqual(res['status'], 'failed')
        self.assertIn('diamond buy disabled', res['error_detail'])
        self.assertIsNotNone(res['error_screenshot'])
        # Never tapped the 购买并使用 button at (735, 1044)
        self.assertNotIn((735, 1044), drv.taps)
        self.assertFalse(ShieldStateStore(self.state_path).is_slot_completed('shield:2026-12-26'))


class TestAltMainShieldIntegration(unittest.TestCase):
    def _make_cfg(self, tmp_dir, shield_enabled=True):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return types.SimpleNamespace(
            BASE_DIR=repo_root,
            ASSETS_DIR=os.path.join(repo_root, 'assets'),
            ALT_LOG_DIR=os.path.join(tmp_dir, 'logs_alt'),
            ALT_DUMP_DIR=os.path.join(tmp_dir, 'dumps_alt'),
            ALT_CAPTURE_DIR=os.path.join(tmp_dir, 'dumps_alt', 'captures'),
            ALT_VS_OUTPUT_DIR=os.path.join(tmp_dir, 'vs_records'),
            ALT_VS_STATE_PATH=os.path.join(tmp_dir, 'logs_alt', 'vs_records_state.json'),
            ALT_SHIELD_STATE_PATH=os.path.join(tmp_dir, 'logs_alt', 'shield_state.json'),
            TELEGRAM_BOT_TOKEN='',
            TELEGRAM_CHAT_ACCESS={},
            TELEGRAM_ALLOWED_CHATS=[],
            ACCOUNTS=[
                {
                    'user_id': 'alt_test',
                    'mode': 'alt',
                    'driver': 'mumu',
                    'simulator_index': 0,
                    'game_package': 'com.fun.lastwar.gp',
                    'interval_hours': 2,
                    'post_launch_delay': 0.0,
                    'post_base_delay': 0.0,
                    'post_mine_delay': 0.0,
                    'post_gather_wait': 0.0,
                    'gather_preference': {'squads': [1, 2], 'levels': [10], 'pause_sat': True},
                    'gold_mine_pos': (115, 456),
                    'auto_shield': {
                        'enabled': shield_enabled,
                        'weekdays': [6],
                        'time': '11:04',
                        'valid_until': '12:00',
                        'duration_hours': 24,
                        'base_heart_pos': (704, 550),
                    },
                }
            ],
        )

    def test_run_cycle_runs_shield_at_sat_11_04_and_schedules_pin_before_11_04(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(tmp, shield_enabled=True)
            paths = alt_main.resolve_alt_paths(cfg)
            drv = _ScriptedDriver()
            matcher = _SequenceMatcher({'world_btn.png': [(806, 1529)]})

            class _FakeLaunchTask:
                just_launched = False

                def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                    pass

                def _is_game_ready(self, img):
                    return True

                def run(self, screen=None, allow_launch=True):
                    return True

            class _FakeGatherTask:
                def __init__(self, driver, gather_squads=None, gather_levels=None, **kwargs):
                    self.dispatched_squad = None
                    self.last_gather_info = None
                    self.last_failure_reason = None
                    self.last_badge_diag = {}

                def run(self, available_squads=None):
                    return False

            shield_calls = []

            class _FakeShieldTask:
                def __init__(self, **kwargs):
                    self.state_path = kwargs['state_path']

                def run(self, slot):
                    shield_calls.append(slot)
                    ShieldStateStore(self.state_path).mark_slot_completed(slot['slot_key'])
                    return {
                        'status': 'activated',
                        'duration_hours': 24,
                        'overwrote_existing': True,
                        'owned_before': 4,
                        'owned_after': 3,
                    }

            reports = []
            sched_out = {}

            # 1. At Sat 10:54 JST (outside 5m pre_wait_minutes) -> shield does NOT run yet, 11:04 pinned entry IS scheduled
            sat_1054 = datetime(2026, 12, 26, 10, 54, 0, tzinfo=JST)
            with mock.patch.object(alt_main.time, 'time', return_value=sat_1054.timestamp()):
                ok1 = alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    matcher=matcher,
                    ocr_engine=_ScriptedOCR([[]]),
                    launch_task_cls=_FakeLaunchTask,
                    gather_task_cls=_FakeGatherTask,
                    shield_task_cls=_FakeShieldTask,
                    now_fn=lambda: sat_1054,
                    report_fn=reports.append,
                    schedule_out=sched_out,
                )
            self.assertTrue(ok1)
            self.assertEqual(len(shield_calls), 0)
            sat_1104_ts = datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST).timestamp()
            pinned_shield = [
                e for e in sched_out['scheduled_entries']
                if e.get('pin') and e.get('reason') == 'Shield'
            ]
            self.assertEqual(len(pinned_shield), 1)
            self.assertEqual(pinned_shield[0]['ts'], sat_1104_ts)

            # Reset skip_next_alt_cycle target time
            sat_1059 = datetime(2026, 12, 26, 10, 59, 0, tzinfo=JST)

            # 2. At Sat 11:04 JST -> shield runs, report includes Shield line, stats record last_shield
            sat_1104 = datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST)
            reports.clear()
            with mock.patch.object(alt_main.time, 'time', return_value=sat_1104.timestamp()):
                ok2 = alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    matcher=matcher,
                    ocr_engine=_ScriptedOCR([[]]),
                    launch_task_cls=_FakeLaunchTask,
                    shield_task_cls=_FakeShieldTask,
                    now_fn=lambda: sat_1104,
                    report_fn=reports.append,
                )
            self.assertTrue(ok2)
            self.assertEqual(len(shield_calls), 1)
            self.assertIn('Shield: Activated (24h, overwrote existing, left: 3)', reports[0])
            stats_txt = alt_main.format_alt_stats_report(cfg=cfg, now_epoch=sat_1104.timestamp())
            self.assertIn('Last Shield:', stats_txt)
            self.assertIn('OK (24h)', stats_txt)

            # 3. At Sat 11:20 JST -> already completed, does not re-run
            sat_1120 = datetime(2026, 12, 26, 11, 20, 0, tzinfo=JST)
            with mock.patch.object(alt_main.time, 'time', return_value=sat_1120.timestamp()):
                alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    matcher=matcher,
                    ocr_engine=_ScriptedOCR([[]]),
                    launch_task_cls=_FakeLaunchTask,
                    shield_task_cls=_FakeShieldTask,
                    now_fn=lambda: sat_1120,
                    report_fn=reports.append,
                )
            self.assertEqual(len(shield_calls), 1)

            # 4. skip_next_alt_cycle protects pinned Shield slot
            alt_main.update_schedule_file(
                paths['next_run_path'],
                [],
                now_epoch_fn=lambda: sat_1059.timestamp(),
                merge_gap_seconds=900.0,
                replace_existing=True,
                new_entries=[{'ts': sat_1104_ts, 'reason': 'Shield', 'pin': True}],
            )
            skip_res = alt_main.skip_next_alt_cycle(
                cfg=cfg, now_epoch=sat_1059.timestamp(), next_run_path=paths['next_run_path']
            )
            self.assertEqual(skip_res['status'], 'blocked_vs')
            self.assertIn('pinned slot', skip_res['message'])
            self.assertIn('Shield', skip_res['message'])

    def test_run_cycle_shield_failure_marks_error_and_sends_screenshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(tmp, shield_enabled=True)
            drv = _ScriptedDriver()
            matcher = _SequenceMatcher({'world_btn.png': [(806, 1529)]})

            class _FakeLaunchTask:
                just_launched = False

                def __init__(self, driver, launch_timeout=90.0, kill_event=None):
                    pass

                def _is_game_ready(self, img):
                    return True

                def run(self, screen=None, allow_launch=True):
                    return True

            class _FailingShieldTask:
                def __init__(self, **kwargs):
                    pass

                def run(self, slot):
                    return {
                        'status': 'failed',
                        'duration_hours': 24,
                        'error_detail': '24h shield out of stock (diamond buy disabled)',
                        'error_screenshot': np.zeros((1600, 900, 3), dtype=np.uint8),
                    }

            reports = []
            photos = []
            sched_out = {}
            sat_1104 = datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST)
            with mock.patch.object(alt_main.time, 'time', return_value=sat_1104.timestamp()):
                ok = alt_main.run_cycle(
                    driver=drv,
                    cfg=cfg,
                    matcher=matcher,
                    ocr_engine=_ScriptedOCR([[]]),
                    launch_task_cls=_FakeLaunchTask,
                    shield_task_cls=_FailingShieldTask,
                    now_fn=lambda: sat_1104,
                    report_fn=reports.append,
                    photo_report_fn=lambda img, cap: photos.append((img, cap)),
                    schedule_out=sched_out,
                )
            self.assertFalse(ok)
            self.assertEqual(sched_out['outcome'], 'error')
            self.assertIn('Shield: Failed (24h shield out of stock', reports[0])
            self.assertEqual(len(photos), 1)
            self.assertIn('Shield failed', photos[0][1])

    def test_cli_arg_supervisor_trigger_and_telegram_shield_alt(self):
        args = alt_main.parse_args(['--activate-shield'])
        self.assertTrue(args.activate_shield)
        self.assertEqual(supervisor._parse_alt_trigger_args('activate_shield'), ['--activate-shield'])

        child = supervisor._ChildState('alt', 'alt_main.py', False, False, 5.0)
        child.last_launch_args = ['--activate-shield']
        supervisor._prepare_alt_retry_args(child)
        self.assertEqual(child.next_launch_args, ['--activate-shield'])

        import telegram_controller as tg_mod

        class _DummyMsg:
            def __init__(self):
                self.replies = []

            async def reply_text(self, text, **kwargs):
                self.replies.append(text)

        ctrl = object.__new__(tg_mod.TelegramController)
        ctrl.engines = {}
        ctrl.drivers = {}
        ctrl._selected_user = {}
        ctrl._get_accessible_users = lambda cid: None if cid == 100 else ['a']

        with tempfile.TemporaryDirectory() as tmp:
            trig = os.path.join(tmp, 'logs_alt', '.reboot_alt')
            with mock.patch.object(tg_mod, '_reboot_alt_trigger_path', return_value=trig):
                # Non-admin denied
                m1 = _DummyMsg()
                asyncio.run(ctrl._dispatch('/shield_alt', [], m1, 200))
                self.assertIn('Admin access required', m1.replies[0])

                # Unsupervised rejected
                with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '0'}):
                    m2 = _DummyMsg()
                    asyncio.run(ctrl._dispatch('/shield_alt', [], m2, 100))
                    self.assertIn('BOT_SUPERVISED=1', m2.replies[0])

                # Admin + supervised writes activate_shield trigger
                with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}):
                    m3 = _DummyMsg()
                    asyncio.run(ctrl._dispatch('/shield_alt', [], m3, 100))
                    self.assertIn('base shield', m3.replies[0])
                    with open(trig, 'r', encoding='utf-8') as f:
                        self.assertEqual(f.read().strip(), 'activate_shield')


def _rel_item(text, x1, y1, x2, y2, area=SHIELD_LIST_SCAN_AREA):
    ox, oy = area[0], area[1]
    return (text, (x1 - ox, y1 - oy, x2 - ox, y2 - oy))


def _card_items(title, y_top, btn_text, owned=0, trad=False):
    owned_lbl = f'擁有：{owned}' if trad else f'拥有：{owned}'
    return [
        _rel_item(title, 188, y_top, 385, y_top + 37),
        _rel_item(btn_text, 665, y_top + 65, 797, y_top + 102),
        _rel_item(owned_lbl, 187, y_top + 170, 266, y_top + 201),
    ]


class TestUnifiedShieldConfigAndBehavior(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.assets_dir = os.path.join(self._tmp.name, 'assets')
        os.makedirs(self.assets_dir, exist_ok=True)
        for tpl in (
            'shield_entry.png',
            'base_btn.png',
            'world_btn.png',
            'general_close_btn.png',
            'go_back_btn.png',
        ):
            with open(os.path.join(self.assets_dir, tpl), 'wb') as f:
                f.write(b'fake')
        self.state_path = os.path.join(self._tmp.name, 'shield_state.json')

    def tearDown(self):
        self._tmp.cleanup()

    def test_normalize_and_extract_account_shield_config_defaults_and_config_example(self):
        # Defaults
        dflt = normalize_shield_config(None)
        self.assertFalse(dflt['enabled'])
        self.assertEqual(dflt['weekdays'], [6])
        self.assertEqual(dflt['time'], '11:04')
        self.assertIsNone(dflt['valid_until'])
        self.assertEqual(dflt['pre_wait_minutes'], 5)
        self.assertEqual(dflt['priority'], [24])
        self.assertEqual(dflt['duration_hours'], 24)
        self.assertEqual(dflt['base_heart_pos'], (704, 550))
        self.assertFalse(dflt['allow_diamond_buy'])
        self.assertTrue(dflt['overwrite_active'])

        # Priority parsing, aliases, deduplication, legacy duration_hours & invalid/bool rejection
        for raw, expected_pri in (
            ({'priority': [24, 12, 8, 12, True, -5, 0]}, [24, 12, 8]),
            ({'duration_priority': '72，24, 8 24, bad'}, [72, 24, 8]),
            ({'durations': ('12', '8', '12')}, [12, 8]),
            ({'duration_hours': 12}, [12]),
            ({'duration_hours': True, 'priority': [False, 0]}, [24]),
        ):
            cfg = normalize_shield_config(raw)
            self.assertEqual(cfg['priority'], expected_pri)
            self.assertEqual(cfg['duration_hours'], expected_pri[0])

        # extract_account_shield_config: main tasks['shield'], alt auto_shield, precedence & bool form
        main_cfg = extract_account_shield_config({
            'user_id': 'player1',
            'tasks': {
                'shield': {
                    'enabled': True,
                    'priority': [72, 24, 12],
                    'allow_diamond_buy': True,
                    'overwrite_active': False,
                    'base_heart_pos': [690, 540],
                },
            },
        })
        self.assertTrue(main_cfg['enabled'])
        self.assertEqual(main_cfg['priority'], [72, 24, 12])
        self.assertEqual(main_cfg['duration_hours'], 72)
        self.assertTrue(main_cfg['allow_diamond_buy'])
        self.assertFalse(main_cfg['overwrite_active'])
        self.assertEqual(main_cfg['base_heart_pos'], (690, 540))

        alt_cfg = extract_account_shield_config({
            'user_id': 'alt1',
            'mode': 'alt',
            'auto_shield': {
                'enabled': True,
                'duration_hours': 12,
                'overwrite_active': False,
            },
        })
        self.assertTrue(alt_cfg['enabled'])
        self.assertEqual(alt_cfg['priority'], [12])
        self.assertFalse(alt_cfg['overwrite_active'])
        self.assertFalse(alt_cfg['allow_diamond_buy'])
        self.assertEqual(alt_cfg['base_heart_pos'], (704, 550))

        precedence_cfg = extract_account_shield_config({
            'shield': {'enabled': False, 'priority': [8]},
            'auto_shield': {'priority': [12], 'overwrite_active': False},
            'tasks': {'auto_shield': {'priority': [24]}, 'shield': True},
        })
        self.assertTrue(precedence_cfg['enabled'])
        self.assertEqual(precedence_cfg['priority'], [24])
        self.assertFalse(precedence_cfg['overwrite_active'])

        # config.example.py documents unified shield config for both main and alt
        example_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config.example.py')
        spec = importlib.util.spec_from_file_location('_cfg_example_shield', example_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        main_shield = mod.ACCOUNTS[0]['tasks']['shield']
        for key in ('enabled', 'weekdays', 'time', 'pre_wait_minutes', 'priority', 'allow_diamond_buy', 'overwrite_active', 'base_heart_pos'):
            self.assertIn(key, main_shield)
        self.assertNotIn('valid_until', main_shield)
        self.assertEqual(main_shield['pre_wait_minutes'], 5)
        self.assertEqual(main_shield['priority'], [24, 12, 8])
        self.assertFalse(main_shield['allow_diamond_buy'])
        self.assertTrue(main_shield['overwrite_active'])
        self.assertEqual(main_shield['base_heart_pos'], (704, 550))

        with open(example_path, 'r', encoding='utf-8') as f:
            example_text = f.read()
        self.assertIn("'auto_shield':", example_text)
        self.assertIn("'pre_wait_minutes': 5", example_text)
        self.assertNotIn("'valid_until': '12:00'", example_text)
        for field in ("'priority': [24, 12, 8]", "'allow_diamond_buy': False", "'overwrite_active': True", "'base_heart_pos': (704, 550)"):
            self.assertGreaterEqual(example_text.count(field), 2, f'Missing {field} in both main and alt docs')

    def test_two_pass_priority_fallback_across_scroll_and_scroll_up_recovery(self):
        # Case A: priority [24, 12, 8], allow_diamond_buy=True.
        # Scroll 0 has 24h (购买并使用), Scroll 1 has 12h (使用) and 8h (使用).
        # Pass 1 must choose 12h inventory shield, NOT diamond-buy 24h.
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        scroll0 = _card_items('24小时防护罩', 460, '购买并使用', owned=0)
        scroll1 = (
            _card_items('12小时防护罩', 460, '使用', owned=2)
            + _card_items('8小时防护罩', 710, '使用', owned=5)
        )
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            scroll0,  # _ensure_shield_tab
            scroll0,  # scroll 0 scan
            scroll1,  # scroll 1 scan
            [],       # overwrite modal check (no active shield)
            _card_items('12小时防护罩', 460, '使用', owned=1),  # owned_after
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True, 'priority': [24, 12, 8], 'allow_diamond_buy': True},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'forced:1', 'priority': [24, 12, 8], 'forced': True})

        self.assertEqual(res['status'], 'activated')
        self.assertEqual(res['duration_hours'], 12)
        self.assertFalse(res['bought_with_diamonds'])
        self.assertEqual(res['owned_before'], 2)
        self.assertEqual(res['owned_after'], 1)
        self.assertEqual(drv.swipes, [SHIELD_LIST_SCROLL_SWIPE[:5]])

        # Case B: Scroll-up recovery when 8h (使用) was on scroll 0, while 24h & 12h (购买并使用) are on scroll 1.
        drv_up = _ScriptedDriver()
        matcher_up = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        s0_with_8h = _card_items('8小时防护罩', 460, '使用', owned=3)
        s1_buy_only = (
            _card_items('12小时防护罩', 460, '购买并使用', owned=0)
            + _card_items('24小时防护罩', 710, '购买并使用', owned=0)
        )
        ocr_up = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            s0_with_8h,   # _ensure_shield_tab
            s0_with_8h,   # scroll 0 scan
            s1_buy_only,  # scroll 1 scan
            s0_with_8h,   # scroll-up recovery re-locates 8h card on scroll 0
            [],           # no overwrite modal
            _card_items('8小时防护罩', 460, '使用', owned=2),
        ])
        task_up = ActivateShieldTask(
            driver=drv_up,
            shield_cfg={'enabled': True, 'priority': [24, 12, 8], 'allow_diamond_buy': True},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher_up,
            ocr_engine=ocr_up,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res_up = task_up.run({'slot_key': 'forced:2', 'priority': [24, 12, 8], 'forced': True})

        self.assertEqual(res_up['status'], 'activated')
        self.assertEqual(res_up['duration_hours'], 8)
        self.assertFalse(res_up['bought_with_diamonds'])
        self.assertEqual(res_up['owned_before'], 3)
        self.assertEqual(res_up['owned_after'], 2)
        self.assertEqual(drv_up.swipes, [SHIELD_LIST_SCROLL_SWIPE[:5], SHIELD_LIST_SCROLL_UP_SWIPE[:5]])

    def test_diamond_buy_fallback_only_when_all_priority_inventory_empty(self):
        all_buy_list = (
            _card_items('8小时防护罩', 460, '购买并使用', owned=0)
            + _card_items('12小时防护罩', 710, '购买并使用', owned=0)
            + _card_items('24小时防护罩', 960, '购买并使用', owned=0)
        )
        for allow_buy in (False, True):
            drv = _ScriptedDriver()
            matcher = _SequenceMatcher({
                'general_close_btn.png': [None, (831, 287), None],
                'base_btn.png': [None],
                'world_btn.png': [(806, 1529), (806, 1529)],
                'shield_entry.png': [(580, 660)],
            })
            frames = [
                [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
                all_buy_list,
                all_buy_list,
            ]
            if allow_buy:
                frames.extend([[], all_buy_list])
            task = ActivateShieldTask(
                driver=drv,
                shield_cfg={'enabled': True, 'priority': [24, 12, 8], 'allow_diamond_buy': allow_buy},
                assets_dir=self.assets_dir,
                state_path=self.state_path,
                matcher=matcher,
                ocr_engine=_ScriptedOCR(frames),
                post_base_delay=0.0,
            )
            with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
                res = task.run({'slot_key': 'forced:buy', 'priority': [24, 12, 8], 'forced': True})

            if not allow_buy:
                self.assertEqual(res['status'], 'failed')
                self.assertIn('diamond buy disabled', res['error_detail'])
                self.assertFalse(res['bought_with_diamonds'])
                # Heart + shield_entry + cleanup close + world_btn; never tapped buy button (731, 1043)
                self.assertNotIn((731, 1043), drv.taps)
            else:
                self.assertEqual(res['status'], 'activated')
                self.assertEqual(res['duration_hours'], 24)
                self.assertTrue(res['bought_with_diamonds'])
                self.assertIn((731, 1043), drv.taps)

    def test_bilingual_simplified_and_traditional_ocr_and_3day_description_guard(self):
        # _matches_duration_title bilingual + 3天 card vs description guard
        for text, hrs, expected in (
            ('3天防护罩', 72, True),
            ('3天防護罩', 72, True),
            ('3天保護罩', 72, True),
            ('3天', 72, True),
            ('72小时防护罩', 72, True),
            ('3天的和平状态', 72, False),
            ('开启3天的和平狀態，避免被攻擊', 72, False),
            ('24小時防護罩', 24, True),
            ('24小時保護罩', 24, True),
            ('24小时防护罩', 24, True),
        ):
            self.assertEqual(_matches_duration_title(text, hrs), expected, f'text={text!r}, hrs={hrs}')

        # End-to-end Traditional Chinese UI with 3天防護罩 (72h), 擁有：2, 購買並使用, 確定
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [(806, 1529), None],
            'world_btn.png': [None, (806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        trad_list = (
            _card_items('24小時防護罩', 460, '購買並使用', owned=0, trad=True)
            + _card_items('3天防護罩', 710, '使用', owned=2, trad=True)
            + [_rel_item('開啟3天的和平狀態', 188, 760, 460, 795)]
        )
        trad_list_after = (
            _card_items('24小時防護罩', 460, '購買並使用', owned=0, trad=True)
            + _card_items('3天防護罩', 710, '使用', owned=1, trad=True)
        )
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            trad_list,
            trad_list,
            [
                _rel_item('當前已開啟防護罩，是否覆蓋？', 150, 760, 740, 820, SHIELD_CONFIRM_MODAL_AREA),
                _rel_item('取消', 200, 1020, 360, 1080, SHIELD_CONFIRM_MODAL_AREA),
                _rel_item('確定', 540, 1020, 700, 1080, SHIELD_CONFIRM_MODAL_AREA),
            ],
            trad_list_after,
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True, 'priority': [24, 72], 'overwrite_active': True},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'forced:trad', 'priority': [24, 72], 'forced': True})

        self.assertEqual(res['status'], 'activated')
        self.assertEqual(res['duration_hours'], 72)
        self.assertTrue(res['active_shield_detected'])
        self.assertTrue(res['overwrote_existing'])
        self.assertFalse(res['kept_existing'])
        self.assertFalse(res['bought_with_diamonds'])
        self.assertEqual(res['owned_before'], 2)
        self.assertEqual(res['owned_after'], 1)
        self.assertIn((620, 1050), drv.taps)

    def test_active_shield_overwrite_true_missing_confirm_raises_and_fails(self):
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            _card_items('24小时防护罩', 460, '使用', owned=2),
            _card_items('24小时防护罩', 460, '使用', owned=2),
            [
                _rel_item('当前已开启防护罩，是否覆盖？', 150, 760, 740, 820, SHIELD_CONFIRM_MODAL_AREA),
                _rel_item('取消', 200, 1020, 360, 1080, SHIELD_CONFIRM_MODAL_AREA),
                # Confirm button missing!
            ],
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True, 'priority': [24], 'overwrite_active': True},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'shield:2026-12-26', 'priority': [24], 'forced': False})

        self.assertEqual(res['status'], 'failed')
        self.assertTrue(res['active_shield_detected'])
        self.assertFalse(res['overwrote_existing'])
        self.assertIn('confirm button not found', res['error_detail'])
        self.assertFalse(ShieldStateStore(self.state_path).is_slot_completed('shield:2026-12-26'))

    def test_active_shield_overwrite_false_cancels_keeps_existing_and_marks_slot_complete(self):
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        modal_items = [
            _rel_item('当前防护罩将被覆盖', 150, 760, 740, 820, SHIELD_CONFIRM_MODAL_AREA),
            _rel_item('取消', 200, 1020, 360, 1080, SHIELD_CONFIRM_MODAL_AREA),
            _rel_item('确定', 540, 1020, 700, 1080, SHIELD_CONFIRM_MODAL_AREA),
        ]
        self.assertEqual(
            _find_cancel_dialog_button([
                ('取消', (200, 1020, 360, 1080)),
                ('确定', (540, 1020, 700, 1080)),
            ]),
            (280, 1050),
        )
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            _card_items('24小时防护罩', 460, '购买并使用', owned=0),
            _card_items('24小时防护罩', 460, '购买并使用', owned=0),
            modal_items,
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={
                'enabled': True,
                'priority': [24],
                'allow_diamond_buy': True,
                'overwrite_active': False,
            },
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
            now_fn=lambda: datetime(2026, 12, 26, 11, 4, 5, tzinfo=JST),
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'shield:2026-12-26', 'priority': [24], 'forced': False})

        self.assertEqual(res['status'], 'kept_existing')
        self.assertTrue(res['active_shield_detected'])
        self.assertTrue(res['kept_existing'])
        self.assertFalse(res['overwrote_existing'])
        self.assertFalse(res['bought_with_diamonds'])
        # Tapped 取消 (280, 1050), NEVER tapped 确定 (620, 1050), then cleanup X + world_btn
        self.assertIn((280, 1050), drv.taps)
        self.assertNotIn((620, 1050), drv.taps)
        self.assertIn((831, 287), drv.taps)
        self.assertIn((806, 1529), drv.taps)
        store = ShieldStateStore(self.state_path)
        self.assertTrue(store.is_slot_completed('shield:2026-12-26'))
        self.assertEqual(store.load()['completed_slots']['shield:2026-12-26']['status'], 'kept_existing')

    def test_normalize_shield_config_rejects_bool_base_heart_pos(self):
        for bad_pos in ((True, False), [True, 550], (704, False)):
            cfg = normalize_shield_config({'base_heart_pos': bad_pos})
            self.assertEqual(cfg['base_heart_pos'], (704, 550), f'bad_pos={bad_pos!r}')

    def test_shield_state_store_concurrent_threads_and_permission_error_retry(self):
        num_threads = 6
        iters_per_thread = 10
        barrier = threading.Barrier(num_threads)
        errors = []

        def worker(tid: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                for i in range(iters_per_thread):
                    store = ShieldStateStore(self.state_path)
                    store.mark_slot_completed(f'shield:t{tid}:{i}', {'tid': tid, 'idx': i})
                    loaded = store.load()
                    if not isinstance(loaded.get('completed_slots'), dict):
                        raise AssertionError(f'Corrupt state loaded: {loaded!r}')
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            self.assertFalse(t.is_alive())

        self.assertEqual(errors, [])
        final_slots = ShieldStateStore(self.state_path).load()['completed_slots']
        self.assertEqual(len(final_slots), num_threads * iters_per_thread)
        for tid in range(num_threads):
            for i in range(iters_per_thread):
                self.assertIn(f'shield:t{tid}:{i}', final_slots)

        # Transient PermissionError retry on os.replace during save()
        retry_path = os.path.join(self._tmp.name, 'retry_state.json')
        store_retry = ShieldStateStore(retry_path)
        real_replace = os.replace
        replace_calls = [0]

        def flaky_replace(src, dst):
            replace_calls[0] += 1
            if replace_calls[0] <= 2:
                raise PermissionError(5, 'simulated transient lock')
            return real_replace(src, dst)

        with mock.patch('tasks.shield_task.os.replace', side_effect=flaky_replace), \
             mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            store_retry.mark_slot_completed('shield:2026-12-26', {'status': 'activated'})

        self.assertEqual(replace_calls[0], 3)
        self.assertTrue(store_retry.is_slot_completed('shield:2026-12-26'))
        leftover_tmps = [fn for fn in os.listdir(self._tmp.name) if fn.startswith('retry_state.json.') and fn.endswith('.tmp')]
        self.assertEqual(leftover_tmps, [])

    def test_open_ended_post_1104_window_allow_pre_wait_and_adjacent_weekday_cap(self):
        self.assertEqual(DEFAULT_SHIELD_PRE_WAIT_MINUTES, 5)
        self.assertIsNone(DEFAULT_SHIELD_VALID_UNTIL)

        cfg = normalize_shield_config({'enabled': True})
        store = ShieldStateStore(self.state_path)

        # Before pre-wait (Sat 10:58:59 JST) -> None
        self.assertIsNone(
            resolve_due_shield_slot(datetime(2026, 12, 26, 10, 58, 59, tzinfo=JST), cfg, state_store=store)
        )
        # Inside 5m pre-wait (Sat 10:59:00 JST) -> allow_pre_wait=True vs False
        sat_1059 = datetime(2026, 12, 26, 10, 59, 0, tzinfo=JST)
        due_pre = resolve_due_shield_slot(sat_1059, cfg, state_store=store, allow_pre_wait=True)
        self.assertIsNotNone(due_pre)
        self.assertEqual(due_pre['wait_seconds'], 300.0)
        self.assertIsNone(resolve_due_shield_slot(sat_1059, cfg, state_store=store, allow_pre_wait=False))

        # Open-ended window: Sat 15:00 JST, Sat 23:30 JST, Sun 10:59:59 JST all remain due; closes Sun 11:00 JST
        for dt in (
            datetime(2026, 12, 26, 15, 0, 0, tzinfo=JST),
            datetime(2026, 12, 26, 23, 30, 0, tzinfo=JST),
            datetime(2026, 12, 27, 10, 59, 59, tzinfo=JST),
        ):
            due = resolve_due_shield_slot(dt, cfg, state_store=store, allow_pre_wait=False)
            self.assertIsNotNone(due, dt.isoformat())
            self.assertEqual(due['slot_key'], 'shield:2026-12-26')
            self.assertEqual(due['wait_seconds'], 0.0)
        self.assertIsNone(
            resolve_due_shield_slot(datetime(2026, 12, 27, 11, 0, 0, tzinfo=JST), cfg, state_store=store)
        )

        # Adjacent weekdays [6, 7] at 08:00 cap Saturday end_dt at Sunday 08:00 (never overlapping)
        adj_cfg = normalize_shield_config({'enabled': True, 'weekdays': [6, 7], 'time': '08:00'})
        due_sun = resolve_due_shield_slot(datetime(2026, 12, 27, 8, 5, 0, tzinfo=JST), adj_cfg, state_store=store)
        self.assertIsNotNone(due_sun)
        self.assertEqual(due_sun['slot_key'], 'shield:2026-12-27')

    def test_forced_shield_activation_marks_active_uncompleted_scheduled_slot_completed(self):
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        sat_1400 = datetime(2026, 12, 26, 14, 0, 0, tzinfo=JST)
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            _card_items('24小时防护罩', 460, '使用', owned=3),
            _card_items('24小时防护罩', 460, '使用', owned=3),
            [],
            _card_items('24小时防护罩', 460, '使用', owned=2),
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True, 'priority': [24]},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
            now_fn=lambda: sat_1400,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'forced:2026-12-26_140000', 'priority': [24], 'forced': True})

        self.assertEqual(res['status'], 'activated')
        store = ShieldStateStore(self.state_path)
        self.assertTrue(store.is_slot_completed('shield:2026-12-26'))
        self.assertIsNone(resolve_due_shield_slot(sat_1400, {'enabled': True}, state_store=store))

    def test_insufficient_diamonds_layer1_pre_tap_and_layer2_modal_detection(self):
        from tasks.shield_task import SHIELD_DIAMOND_BALANCE_AREA, SHIELD_LIST_SCAN_AREA, SHIELD_CONFIRM_MODAL_AREA

        def _priced_card(title, y_top, price):
            return _card_items(title, y_top, '购买并使用', owned=0) + [
                _rel_item(str(price), 710, y_top + 100, 790, y_top + 132, SHIELD_LIST_SCAN_AREA)
            ]

        # 1. Layer 1: balance 1000 < 5000 (24h) and < 2500 (12h) -> fails with insufficient_diamonds=True without tapping buy
        drv1 = _ScriptedDriver()
        matcher1 = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        list_both = _priced_card('24小时防护罩', 460, 5000) + _priced_card('12小时防护罩', 705, 2500)
        ocr1 = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            list_both,
            list_both,
            [_rel_item('1,000', 760, 48, 880, 96, SHIELD_DIAMOND_BALANCE_AREA)],
        ])
        task1 = ActivateShieldTask(
            driver=drv1,
            shield_cfg={'enabled': True, 'priority': [24, 12], 'allow_diamond_buy': True},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher1,
            ocr_engine=ocr1,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res1 = task1.run({'slot_key': 'shield:2026-12-26', 'priority': [24, 12], 'forced': False})
        self.assertEqual(res1['status'], 'failed')
        self.assertTrue(res1['insufficient_diamonds'])
        self.assertEqual(res1['diamond_balance'], 1000)
        self.assertEqual(res1['diamond_cost'], 5000)
        self.assertFalse(res1['bought_with_diamonds'])
        self.assertNotIn((731, 543), drv1.taps)
        self.assertNotIn((731, 788), drv1.taps)

        # 2. Layer 1 fallback: balance 3000 < 5000 (24h) but >= 2500 (12h) -> buys 12h with diamond_cost=2500
        drv2 = _ScriptedDriver()
        matcher2 = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        ocr2 = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            list_both,
            list_both,
            [_rel_item('3,000', 760, 48, 880, 96, SHIELD_DIAMOND_BALANCE_AREA)],
            [],
            [],
        ])
        task2 = ActivateShieldTask(
            driver=drv2,
            shield_cfg={'enabled': True, 'priority': [24, 12], 'allow_diamond_buy': True},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher2,
            ocr_engine=ocr2,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res2 = task2.run({'slot_key': 'shield:2026-12-26', 'priority': [24, 12], 'forced': True})
        self.assertEqual(res2['status'], 'activated')
        self.assertEqual(res2['duration_hours'], 12)
        self.assertTrue(res2['bought_with_diamonds'])
        self.assertEqual(res2['diamond_cost'], 2500)
        self.assertIn((731, 788), drv2.taps)

        # 3. Layer 2: post-tap 钻石不足 modal dismissed without tapping confirm
        drv3 = _ScriptedDriver()
        matcher3 = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        ocr3 = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            _card_items('24小时防护罩', 460, '购买并使用', owned=0),
            _card_items('24小时防护罩', 460, '购买并使用', owned=0),
            [
                _rel_item('钻石不足，是否前往充值？', 160, 760, 740, 820, SHIELD_CONFIRM_MODAL_AREA),
                _rel_item('取消', 210, 1020, 350, 1080, SHIELD_CONFIRM_MODAL_AREA),
                _rel_item('前往充值', 550, 1020, 700, 1080, SHIELD_CONFIRM_MODAL_AREA),
            ],
        ])
        task3 = ActivateShieldTask(
            driver=drv3,
            shield_cfg={'enabled': True, 'priority': [24], 'allow_diamond_buy': True},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher3,
            ocr_engine=ocr3,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res3 = task3.run({'slot_key': 'shield:2026-12-26', 'priority': [24], 'forced': False})
        self.assertEqual(res3['status'], 'failed')
        self.assertTrue(res3['insufficient_diamonds'])
        self.assertFalse(res3['bought_with_diamonds'])
        self.assertIn((280, 1050), drv3.taps)  # tapped 取消
        self.assertNotIn((625, 1050), drv3.taps)  # did NOT tap 前往充值

    def test_telegram_alerts_for_no_shield_diamond_buy_and_insufficient_diamonds(self):
        from core.engine import BotEngine

        # Test BotEngine._handle_shield_result for all 3 cases
        notifs = []
        eng = object.__new__(BotEngine)
        eng._config_lock = __import__('threading').RLock()
        eng._shield_cfg = {'duration_hours': 24}
        eng._consecutive_stuck = 0
        eng._shield_cooldown_until = 0.0
        eng.logger = types.SimpleNamespace(log_shield=lambda _info: None)
        eng._notify = notifs.append
        eng._image_notify = lambda _k, _img: None

        eng._handle_shield_result({'status': 'failed', 'no_usable_shield': True, 'duration_hours': 24, 'error_detail': 'out of stock'})
        self.assertTrue(notifs[-1].startswith('⚠️ Shield Alert: no usable shield'))

        eng._handle_shield_result({'status': 'failed', 'insufficient_diamonds': True, 'duration_hours': 24, 'error_detail': 'balance=100'})
        self.assertTrue(notifs[-1].startswith('🚨 Shield Alert: insufficient diamonds'))

        eng._handle_shield_result({'status': 'activated', 'bought_with_diamonds': True, 'diamond_cost': 2500, 'duration_hours': 12})
        self.assertIn('💎🛡️', notifs[-1])
        self.assertIn('bought with diamonds: 2500', notifs[-1])

        # Test alt_main.run_cycle emits dedicated alert after cycle report
        with tempfile.TemporaryDirectory() as tmp:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            cfg = types.SimpleNamespace(
                BASE_DIR=repo_root,
                ASSETS_DIR=os.path.join(repo_root, 'assets'),
                ALT_LOG_DIR=os.path.join(tmp, 'logs_alt'),
                ALT_DUMP_DIR=os.path.join(tmp, 'dumps_alt'),
                ALT_CAPTURE_DIR=os.path.join(tmp, 'dumps_alt', 'captures'),
                ALT_VS_OUTPUT_DIR=os.path.join(tmp, 'vs_records'),
                ALT_VS_STATE_PATH=os.path.join(tmp, 'logs_alt', 'vs_records_state.json'),
                ALT_SHIELD_STATE_PATH=os.path.join(tmp, 'logs_alt', 'shield_state.json'),
                TELEGRAM_BOT_TOKEN='',
                TELEGRAM_CHAT_ACCESS={},
                TELEGRAM_ALLOWED_CHATS=[],
                ACCOUNTS=[{
                    'user_id': 'alt_alert',
                    'mode': 'alt',
                    'driver': 'mumu',
                    'simulator_index': 0,
                    'game_package': 'com.fun.lastwar.gp',
                    'interval_hours': 2,
                    'post_launch_delay': 0.0,
                    'post_base_delay': 0.0,
                    'post_mine_delay': 0.0,
                    'post_gather_wait': 0.0,
                    'gather_preference': {'squads': [1], 'levels': [10], 'pause_sat': True},
                    'auto_shield': {'enabled': True, 'weekdays': [6], 'time': '11:04', 'priority': [24]},
                }],
            )

            class _FakeLaunch:
                just_launched = False
                def __init__(self, *a, **kw): pass
                def _is_game_ready(self, img): return True
                def run(self, screen=None, allow_launch=True): return True

            for payload, expected_substr in (
                ({'status': 'failed', 'no_usable_shield': True, 'duration_hours': 24, 'error_detail': 'out of stock'}, '⚠️ [AltBot: alt_alert] Shield Alert: no usable shield'),
                ({'status': 'failed', 'insufficient_diamonds': True, 'duration_hours': 24, 'error_detail': 'balance=100'}, '🚨 [AltBot: alt_alert] Shield Alert: insufficient diamonds'),
                ({'status': 'activated', 'bought_with_diamonds': True, 'diamond_cost': 2500, 'duration_hours': 12}, '💎🛡️ [AltBot: alt_alert] Shield purchased with diamonds'),
            ):
                if os.path.exists(cfg.ALT_SHIELD_STATE_PATH):
                    os.remove(cfg.ALT_SHIELD_STATE_PATH)

                class _StubShield:
                    def __init__(self, **kw): pass
                    def run(self, slot, _p=payload): return dict(_p)

                reps = []
                sat_1104 = datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST)
                with mock.patch.object(alt_main.time, 'time', return_value=sat_1104.timestamp()):
                    alt_main.run_cycle(
                        driver=_ScriptedDriver(),
                        cfg=cfg,
                        matcher=_SequenceMatcher({'world_btn.png': [(806, 1529)]}),
                        ocr_engine=_ScriptedOCR([[]]),
                        launch_task_cls=_FakeLaunch,
                        shield_task_cls=_StubShield,
                        now_fn=lambda: sat_1104,
                        report_fn=reps.append,
                    )
                self.assertGreaterEqual(len(reps), 2)
                self.assertIn(expected_substr, reps[-1])
                if payload.get('no_usable_shield') or payload.get('insufficient_diamonds'):
                    self.assertTrue(
                        ShieldStateStore(cfg.ALT_SHIELD_STATE_PATH).is_slot_suppressed(
                            'shield:2026-12-26', now_jst=sat_1104
                        )
                    )

    def test_saturday_pause_recall_after_11_04_runs_strictly_after_shield(self):
        # Window boundary checks
        self.assertFalse(alt_main._is_saturday_gather_recall_window(datetime(2026, 12, 26, 11, 3, 59, tzinfo=JST)))
        self.assertTrue(alt_main._is_saturday_gather_recall_window(datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST)))
        self.assertTrue(alt_main._is_saturday_gather_recall_window(datetime(2026, 12, 26, 15, 0, 0, tzinfo=JST)))
        self.assertTrue(alt_main._is_saturday_gather_recall_window(datetime(2026, 12, 27, 10, 59, 59, tzinfo=JST)))
        self.assertFalse(alt_main._is_saturday_gather_recall_window(datetime(2026, 12, 27, 11, 0, 0, tzinfo=JST)))

        # Execution order: Shield runs BEFORE Saturday pause gather recall
        with tempfile.TemporaryDirectory() as tmp:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            cfg = types.SimpleNamespace(
                BASE_DIR=repo_root,
                ASSETS_DIR=os.path.join(repo_root, 'assets'),
                ALT_LOG_DIR=os.path.join(tmp, 'logs_alt'),
                ALT_DUMP_DIR=os.path.join(tmp, 'dumps_alt'),
                ALT_CAPTURE_DIR=os.path.join(tmp, 'dumps_alt', 'captures'),
                ALT_VS_OUTPUT_DIR=os.path.join(tmp, 'vs_records'),
                ALT_VS_STATE_PATH=os.path.join(tmp, 'logs_alt', 'vs_records_state.json'),
                ALT_SHIELD_STATE_PATH=os.path.join(tmp, 'logs_alt', 'shield_state.json'),
                TELEGRAM_BOT_TOKEN='',
                TELEGRAM_CHAT_ACCESS={},
                TELEGRAM_ALLOWED_CHATS=[],
                ACCOUNTS=[{
                    'user_id': 'alt_recall',
                    'mode': 'alt',
                    'driver': 'mumu',
                    'simulator_index': 0,
                    'game_package': 'com.fun.lastwar.gp',
                    'interval_hours': 2,
                    'post_launch_delay': 0.0,
                    'post_base_delay': 0.0,
                    'post_mine_delay': 0.0,
                    'post_gather_wait': 0.0,
                    'gather_preference': {'squads': [1, 2, 3, 4], 'levels': [10], 'pause_sat': True},
                    'auto_shield': {'enabled': True, 'weekdays': [6], 'time': '11:04', 'priority': [24]},
                }],
            )
            order = []

            class _FakeLaunch:
                just_launched = False
                def __init__(self, *a, **kw): pass
                def _is_game_ready(self, img): return True
                def run(self, screen=None, allow_launch=True): return True

            class _OrderShield:
                def __init__(self, **kw):
                    self.state_path = kw['state_path']
                def run(self, slot):
                    order.append('shield')
                    ShieldStateStore(self.state_path).mark_slot_completed(slot['slot_key'])
                    return {'status': 'activated', 'duration_hours': 24}

            def _fake_recall(**kw):
                order.append('recall')
                return [1, 2]

            reps = []
            sat_1104 = datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST)
            with mock.patch.object(alt_main, '_recall_gathering_squads_on_world_map', side_effect=_fake_recall), \
                 mock.patch.object(alt_main.time, 'time', return_value=sat_1104.timestamp()):
                ok = alt_main.run_cycle(
                    driver=_ScriptedDriver(),
                    cfg=cfg,
                    matcher=_SequenceMatcher({'world_btn.png': [(806, 1529)]}),
                    ocr_engine=_ScriptedOCR([[]]),
                    launch_task_cls=_FakeLaunch,
                    shield_task_cls=_OrderShield,
                    now_fn=lambda: sat_1104,
                    report_fn=reps.append,
                )
            self.assertTrue(ok)
            self.assertEqual(order, ['shield', 'recall'])
            self.assertIn('Gather: Saturday pause (recalled sq1, sq2)', reps[0])

            # Before 11:04 (Sat 11:02) -> pause_sat skips gather, does NOT recall yet
            order.clear()
            sat_1102 = datetime(2026, 12, 26, 11, 2, 0, tzinfo=JST)
            with mock.patch.object(alt_main, '_recall_gathering_squads_on_world_map', side_effect=_fake_recall), \
                 mock.patch.object(alt_main.time, 'time', return_value=sat_1102.timestamp()):
                alt_main.run_cycle(
                    driver=_ScriptedDriver(),
                    cfg=cfg,
                    matcher=_SequenceMatcher({'world_btn.png': [(806, 1529)]}),
                    ocr_engine=_ScriptedOCR([[]]),
                    launch_task_cls=_FakeLaunch,
                    shield_task_cls=_OrderShield,
                    now_fn=lambda: sat_1102,
                    report_fn=reps.append,
                )
            self.assertNotIn('recall', order)

    def test_one_off_shield_priority_override_across_telegram_main_alt_and_supervisor(self):
        import queue
        import threading
        import telegram_controller as tg_mod
        from core.engine import BotEngine

        # 1. Telegram /shield <main|alt> <priority> & /shield_alt <priority> + invalid priority rejection
        self.assertEqual(tg_mod.TelegramController._parse_shield_priority_arg('12,8,24'), [12, 8, 24])
        self.assertEqual(tg_mod.TelegramController._parse_shield_priority_arg('12h, 3d, 8h'), [12, 72, 8])
        self.assertIsNone(tg_mod.TelegramController._parse_shield_priority_arg('99'))
        self.assertIsNone(tg_mod.TelegramController._parse_shield_priority_arg('12,,8'))

        class _DummyMsg:
            def __init__(self):
                self.replies = []
            async def reply_text(self, text, **kwargs):
                self.replies.append(text)

        queued_calls = []
        fake_eng = types.SimpleNamespace(
            user_id='olivia01',
            _notifier=None,
            queue_task=lambda name, **kw: queued_calls.append((name, kw)),
        )
        ctrl = object.__new__(tg_mod.TelegramController)
        ctrl.engines = {'olivia01': fake_eng}
        ctrl.drivers = {}
        ctrl.driver_map = {}
        ctrl._selected_user = {100: 'olivia01'}
        ctrl._get_accessible_users = lambda cid: None
        ctrl._can_access_user = lambda cid, uid: True
        ctrl._get_alt_user_ids = lambda: {'alt1'}

        # /shield main 12,8,24
        m_main = _DummyMsg()
        asyncio.run(ctrl._dispatch('/shield', ['main', '12,8,24'], m_main, 100))
        self.assertEqual(queued_calls[-1], ('shield', {'shield_priority': [12, 8, 24]}))
        self.assertIn('12h→8h→24h', m_main.replies[0])

        # /shield main 99 (invalid)
        m_bad = _DummyMsg()
        asyncio.run(ctrl._dispatch('/shield', ['main', '99'], m_bad, 100))
        self.assertIn('Invalid shield priority', m_bad.replies[0])

        # /shield alt 12,8,24 and /shield_alt 8,24
        with tempfile.TemporaryDirectory() as tmp:
            trig = os.path.join(tmp, 'logs_alt', '.reboot_alt')
            with mock.patch.object(tg_mod, '_reboot_alt_trigger_path', return_value=trig), \
                 mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}):
                m_alt = _DummyMsg()
                asyncio.run(ctrl._dispatch('/shield', ['alt', '12,8,24'], m_alt, 100))
                self.assertIn('12h→8h→24h', m_alt.replies[0])
                with open(trig, 'r', encoding='utf-8') as f:
                    self.assertEqual(f.read().strip(), 'activate_shield:12,8,24')

                m_alt2 = _DummyMsg()
                asyncio.run(ctrl._dispatch('/shield_alt', ['8,24'], m_alt2, 100))
                with open(trig, 'r', encoding='utf-8') as f:
                    self.assertEqual(f.read().strip(), 'activate_shield:8,24')

        # 2. Supervisor trigger parsing & retry preservation
        self.assertEqual(
            supervisor._parse_alt_trigger_args('activate_shield:12,8,24'),
            ['--activate-shield', '--shield-priority', '12,8,24'],
        )
        child = supervisor._ChildState('alt', 'alt_main.py', False, False, 5.0)
        child.last_launch_args = ['--activate-shield', '--shield-priority', '12,8,24']
        supervisor._prepare_alt_retry_args(child)
        self.assertEqual(child.next_launch_args, ['--activate-shield', '--shield-priority', '12,8,24'])

        # 3. alt_main CLI + run_cycle override
        parsed_cli = alt_main.parse_args(['--activate-shield', '--shield-priority', '12,8,24'])
        self.assertTrue(parsed_cli.activate_shield)
        self.assertEqual(parsed_cli.shield_priority, '12,8,24')

        seen_alt_slots = []
        with tempfile.TemporaryDirectory() as tmp:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            cfg = types.SimpleNamespace(
                BASE_DIR=repo_root,
                ASSETS_DIR=os.path.join(repo_root, 'assets'),
                ALT_LOG_DIR=os.path.join(tmp, 'logs_alt'),
                ALT_DUMP_DIR=os.path.join(tmp, 'dumps_alt'),
                ALT_CAPTURE_DIR=os.path.join(tmp, 'dumps_alt', 'captures'),
                ALT_VS_OUTPUT_DIR=os.path.join(tmp, 'vs_records'),
                ALT_VS_STATE_PATH=os.path.join(tmp, 'logs_alt', 'vs_records_state.json'),
                ALT_SHIELD_STATE_PATH=os.path.join(tmp, 'logs_alt', 'shield_state.json'),
                TELEGRAM_BOT_TOKEN='',
                TELEGRAM_CHAT_ACCESS={},
                TELEGRAM_ALLOWED_CHATS=[],
                ACCOUNTS=[{
                    'user_id': 'alt_prio',
                    'mode': 'alt',
                    'driver': 'mumu',
                    'simulator_index': 0,
                    'game_package': 'com.fun.lastwar.gp',
                    'interval_hours': 2,
                    'post_launch_delay': 0.0,
                    'post_base_delay': 0.0,
                    'post_mine_delay': 0.0,
                    'post_gather_wait': 0.0,
                    'gather_preference': {'squads': [], 'levels': [10], 'pause_sat': True},
                    'auto_shield': {'enabled': True, 'priority': [24]},
                }],
            )

            class _FakeLaunch:
                just_launched = False
                def __init__(self, *a, **kw): pass
                def _is_game_ready(self, img): return True
                def run(self, screen=None, allow_launch=True): return True

            class _CaptureShield:
                def __init__(self, **kw): pass
                def run(self, slot):
                    seen_alt_slots.append(dict(slot))
                    return {'status': 'activated', 'duration_hours': slot['priority'][0]}

            alt_main.run_cycle(
                driver=_ScriptedDriver(),
                cfg=cfg,
                matcher=_SequenceMatcher({'world_btn.png': [(806, 1529)]}),
                ocr_engine=_ScriptedOCR([[]]),
                launch_task_cls=_FakeLaunch,
                shield_task_cls=_CaptureShield,
                force_activate_shield=True,
                shield_priority='12,8,24',
                report_fn=lambda _m: None,
            )
        self.assertEqual(len(seen_alt_slots), 1)
        self.assertEqual(seen_alt_slots[0]['priority'], [12, 8, 24])
        self.assertEqual(seen_alt_slots[0]['duration_hours'], 12)

        # 4. main BotEngine queue_task + _drain_commands preserves config default while overriding one-off slot
        seen_main_slots = []
        notifs = []
        eng = object.__new__(BotEngine)
        eng.user_id = 'olivia01'
        eng.driver = _ScriptedDriver()
        eng.command_queue = queue.Queue()
        eng.exit_event = threading.Event()
        eng.kill_event = threading.Event()
        eng.stop_event = threading.Event()
        eng.pause_event = threading.Event()
        eng._config_lock = threading.RLock()
        eng._rally_preference = []
        eng._dig_strategy = 'check_and_tap'
        eng._shield_cfg = {'enabled': False, 'priority': [24], 'duration_hours': 24}
        eng._shield_state_store = ShieldStateStore(os.path.join(self._tmp.name, 'main_sh.json'))
        eng._consecutive_stuck = 0
        eng._shield_cooldown_until = 0.0
        eng.current_task = None
        eng.logger = types.SimpleNamespace(log_shield=lambda _s: None)
        eng._notify = notifs.append
        eng._image_notify = lambda _k, _img: None
        eng._wire_task_notifiers = lambda _t: None
        eng._reset_frozen_watchdog = lambda: None
        eng._now_jst = lambda: datetime(2026, 12, 26, 15, 0, 0, tzinfo=JST)
        eng._build_task_instance = lambda _n: types.SimpleNamespace(
            run=lambda slot=None: (seen_main_slots.append(dict(slot)), {'status': 'activated', 'duration_hours': slot['priority'][0]})[1]
        )

        eng.queue_task('shield', shield_priority=[12, 8, 24])
        self.assertIn('12h→8h→24h', notifs[0])
        eng._drain_commands()
        self.assertEqual(len(seen_main_slots), 1)
        self.assertEqual(seen_main_slots[0]['priority'], [12, 8, 24])
        # Default config unchanged
        self.assertEqual(eng._shield_cfg['priority'], [24])

    def test_wave45_clipped_72h_card_scrolls_to_read_full_price(self):
        from tasks.shield_task import SHIELD_DIAMOND_BALANCE_AREA

        def _priced_card(title, y_top, price):
            return _card_items(title, y_top, '购买并使用', owned=0) + [
                _rel_item(str(price), 710, y_top + 100, 790, y_top + 132, SHIELD_LIST_SCAN_AREA)
            ]

        # Scroll 0: 72h card button is clipped at bottom (cy=1273 > 1250), no price visible yet
        clipped_72 = [
            _rel_item('3天防护罩', 188, 1208, 385, 1245),
            _rel_item('购买并使用', 665, 1255, 797, 1291),
        ]
        # Scroll 1: full 72h card with price=5000
        full_72 = _priced_card('3天防护罩', 900, 5000)

        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            clipped_72,  # tab verify
            clipped_72,  # scroll 0 -> clipped, must swipe!
            full_72,     # scroll 1 -> complete card with price=5000!
            [_rel_item('20,342', 763, 48, 899, 105, SHIELD_DIAMOND_BALANCE_AREA)],
            [],          # no modal
            full_72,     # after tap
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True, 'priority': [72], 'allow_diamond_buy': True},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'forced:72h', 'priority': [72], 'forced': True})
        self.assertEqual(res['status'], 'activated')
        self.assertEqual(res['duration_hours'], 72)
        self.assertTrue(res['bought_with_diamonds'])
        self.assertEqual(res['diamond_cost'], 5000)
        self.assertTrue(drv.swipes)

    def test_wave45_diamond_purchase_confirm_modal_not_misclassified_as_overwrite(self):
        from tasks.shield_task import SHIELD_CONFIRM_MODAL_AREA, SHIELD_DIAMOND_BALANCE_AREA

        card_24 = _card_items('24小时防护罩', 460, '购买并使用', owned=0) + [
            _rel_item('5000', 710, 560, 790, 592, SHIELD_LIST_SCAN_AREA)
        ]
        purchase_modal = [
            _rel_item('消耗5000钻石购买并使用', 220, 760, 680, 810, SHIELD_CONFIRM_MODAL_AREA),
            _rel_item('取消', 240, 1020, 360, 1080, SHIELD_CONFIRM_MODAL_AREA),
            _rel_item('确定', 560, 1020, 680, 1080, SHIELD_CONFIRM_MODAL_AREA),
        ]
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            card_24,
            card_24,
            [_rel_item('20,000', 763, 48, 899, 105, SHIELD_DIAMOND_BALANCE_AREA)],
            purchase_modal,  # round 1: purchase confirm (NOT overwrite!)
            [],              # round 2: no overwrite modal after confirming purchase
            card_24,
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={
                'enabled': True,
                'priority': [24],
                'allow_diamond_buy': True,
                'overwrite_active': False,
            },
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'forced:buy', 'priority': [24], 'forced': True})
        self.assertEqual(res['status'], 'activated')
        self.assertTrue(res['bought_with_diamonds'])
        self.assertFalse(res['overwrote_existing'])
        self.assertFalse(res['kept_existing'])
        self.assertIn((620, 1050), drv.taps)

    def test_wave45_war_fever_and_unchanged_owned_count_fail_cleanly(self):
        from tasks.shield_task import SHIELD_CONFIRM_MODAL_AREA

        # Part A: War Fever modal fails activation
        drv1 = _ScriptedDriver()
        matcher1 = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        war_fever_modal = [
            _rel_item('战争狂热状态无法开启防护罩', 210, 760, 690, 810, SHIELD_CONFIRM_MODAL_AREA),
            _rel_item('确定', 410, 1020, 510, 1080, SHIELD_CONFIRM_MODAL_AREA),
        ]
        ocr1 = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            _card_items('24小时防护罩', 460, '使用', owned=3),
            _card_items('24小时防护罩', 460, '使用', owned=3),
            war_fever_modal,
        ])
        task1 = ActivateShieldTask(
            driver=drv1,
            shield_cfg={'enabled': True, 'priority': [24]},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher1,
            ocr_engine=ocr1,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res1 = task1.run({'slot_key': 'shield:2026-12-26', 'priority': [24], 'forced': False})
        self.assertEqual(res1['status'], 'failed')
        self.assertIn('War Fever', res1['error_detail'])
        self.assertFalse(ShieldStateStore(self.state_path).is_slot_completed('shield:2026-12-26'))

        # Part B: Inventory 使用 with owned_after == owned_before fails activation
        drv2 = _ScriptedDriver()
        matcher2 = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        ocr2 = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            _card_items('24小时防护罩', 460, '使用', owned=3),
            _card_items('24小时防护罩', 460, '使用', owned=3),
            [],
            _card_items('24小时防护罩', 460, '使用', owned=3),  # unchanged!
        ])
        task2 = ActivateShieldTask(
            driver=drv2,
            shield_cfg={'enabled': True, 'priority': [24]},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher2,
            ocr_engine=ocr2,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res2 = task2.run({'slot_key': 'shield:2026-12-26', 'priority': [24], 'forced': False})
        self.assertEqual(res2['status'], 'failed')
        self.assertIn('inventory did not decrease', res2['error_detail'])
        self.assertFalse(ShieldStateStore(self.state_path).is_slot_completed('shield:2026-12-26'))

    def test_wave45_layer2_insufficient_diamonds_falls_back_to_lower_priority(self):
        from tasks.shield_task import SHIELD_CONFIRM_MODAL_AREA

        list_both = (
            _card_items('24小时防护罩', 460, '购买并使用', owned=0)
            + _card_items('12小时防护罩', 705, '购买并使用', owned=0)
        )
        insuff_modal = [
            _rel_item('钻石不足，请前往充值', 210, 760, 690, 810, SHIELD_CONFIRM_MODAL_AREA),
            _rel_item('取消', 240, 1020, 360, 1080, SHIELD_CONFIRM_MODAL_AREA),
        ]
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            list_both,
            list_both,
            insuff_modal,  # 24h buy hits Layer 2 insufficient diamonds -> dismiss & try 12h
            [],            # 12h buy has no modal -> succeeds!
            list_both,
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True, 'priority': [24, 12], 'allow_diamond_buy': True},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'forced:l2fallback', 'priority': [24, 12], 'forced': True})
        self.assertEqual(res['status'], 'activated')
        self.assertEqual(res['duration_hours'], 12)
        self.assertTrue(res['bought_with_diamonds'])
        self.assertIn((731, 543), drv.taps)  # tried 24h
        self.assertIn((731, 788), drv.taps)  # fell back to 12h

    def test_wave45_task_killed_skips_cleanup_panel_and_normalizes_bad_time(self):
        import threading
        from core.cancel import TaskKilled

        # 1. Invalid time / valid_until in normalize_shield_config falls back cleanly
        cfg = normalize_shield_config({'enabled': True, 'time': '99:99', 'valid_until': 'bad-time'})
        self.assertEqual(cfg['time'], '11:04')
        self.assertIsNone(cfg['valid_until'])

        # 2. Out-of-window Mon-Fri skips ShieldStateStore.load() completely
        store = ShieldStateStore(self.state_path)
        tue_1400 = datetime(2026, 12, 22, 14, 0, 0, tzinfo=JST)
        with mock.patch.object(store, 'load', side_effect=AssertionError('must not read disk outside window')):
            self.assertIsNone(resolve_due_shield_slot(tue_1400, {'enabled': True, 'weekdays': [6]}, state_store=store))

        # 3. _read_diamond_balance picks rightmost token ignoring gem-icon '1' noise
        from tasks.shield_task import _read_diamond_balance
        ocr_noise = _ScriptedOCR([[
            ('1', (25, 11, 56, 54)),
            ('4,627', (55, 11, 146, 54)),
        ]])
        self.assertEqual(_read_diamond_balance(ocr_noise, np.zeros((1600, 900, 3), dtype=np.uint8)), 4627)

        # 4. TaskKilled mid-run skips _cleanup_panel()
        stop_ev = threading.Event()
        stop_ev.set()
        drv = _ScriptedDriver()
        task_kill = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=_SequenceMatcher({'general_close_btn.png': [(831, 287)]}),
            ocr_engine=_ScriptedOCR([]),
            stop_event=stop_ev,
            post_base_delay=0.0,
        )
        with mock.patch.object(task_kill, '_cleanup_panel', side_effect=AssertionError('must not cleanup on kill')):
            with self.assertRaises(TaskKilled):
                task_kill.run({'slot_key': 'forced:kill', 'priority': [24], 'forced': True})

    def test_wave45_terminal_failure_suppresses_scheduled_slot(self):
        sat_1400 = datetime(2026, 12, 26, 14, 0, 0, tzinfo=JST)
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        out_of_stock = _card_items('24小时防护罩', 460, '购买并使用', owned=0)
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            out_of_stock,
            out_of_stock,
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True, 'priority': [24, 12], 'allow_diamond_buy': False},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
            now_fn=lambda: sat_1400,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'shield:2026-12-26', 'priority': [24, 12], 'forced': False})
        self.assertEqual(res['status'], 'failed')
        self.assertTrue(res['no_usable_shield'])
        self.assertIn('24h/12h', res['error_detail'])
        store = ShieldStateStore(self.state_path)
        self.assertTrue(store.is_slot_suppressed('shield:2026-12-26', now_jst=sat_1400))
        self.assertIsNone(
            resolve_due_shield_slot(sat_1400, {'enabled': True, 'weekdays': [6]}, state_store=store)
        )
        # Manual forced trigger still works despite suppression
        forced = resolve_due_shield_slot(sat_1400, {'enabled': True, 'weekdays': [6]}, state_store=store, forced=True)
        self.assertIsNotNone(forced)
        self.assertTrue(forced['forced'])

    def test_audit_fix_purchase_modal_with_shield_word_not_false_overwrite(self):
        """Regression for audit Medium #1: purchase confirm mentioning '防护罩' must not trigger kept_existing."""
        from tasks.shield_task import SHIELD_CONFIRM_MODAL_AREA, SHIELD_DIAMOND_BALANCE_AREA

        card_24 = _card_items('24小时防护罩', 460, '购买并使用', owned=0) + [
            _rel_item('2000', 710, 560, 790, 592, SHIELD_LIST_SCAN_AREA)
        ]
        purchase_modal_with_shield_word = [
            _rel_item('确认花费2000钻石购买24小时防护罩？', 180, 760, 720, 810, SHIELD_CONFIRM_MODAL_AREA),
            _rel_item('取消', 240, 1020, 360, 1080, SHIELD_CONFIRM_MODAL_AREA),
            _rel_item('确定', 560, 1020, 680, 1080, SHIELD_CONFIRM_MODAL_AREA),
        ]
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            card_24,
            card_24,
            [_rel_item('10,000', 763, 48, 899, 105, SHIELD_DIAMOND_BALANCE_AREA)],
            purchase_modal_with_shield_word,
            [],
            card_24,
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={
                'enabled': True,
                'priority': [24],
                'allow_diamond_buy': True,
                'overwrite_active': False,
            },
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'shield:2026-12-26', 'priority': [24], 'forced': False})
        self.assertEqual(res['status'], 'activated')
        self.assertTrue(res['bought_with_diamonds'])
        self.assertFalse(res['active_shield_detected'])
        self.assertFalse(res['kept_existing'])
        self.assertIn((620, 1050), drv.taps)

    def test_audit_fix_bottom_clipped_price_scrolls_and_enforces_layer1_balance(self):
        """Regression for audit Medium #2: buy_pos=(735,1240) with buy_price=None must scroll down."""
        from tasks.shield_task import SHIELD_DIAMOND_BALANCE_AREA

        # Scroll 0: button at y=1240 (<=1250 but >=1100) with price clipped off
        clipped_price_72 = [
            _rel_item('3天防护罩', 188, 1175, 385, 1212),
            _rel_item('购买并使用', 670, 1222, 800, 1258),
        ]
        # Scroll 1: full card with price=5000
        full_72 = _card_items('3天防护罩', 900, '购买并使用', owned=0) + [
            _rel_item('5000', 710, 1000, 790, 1032, SHIELD_LIST_SCAN_AREA)
        ]
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            clipped_price_72,
            clipped_price_72,  # scroll 0 -> price missing near bottom, MUST swipe!
            full_72,           # scroll 1 -> price=5000 visible
            [_rel_item('100', 763, 48, 899, 105, SHIELD_DIAMOND_BALANCE_AREA)],
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True, 'priority': [72], 'allow_diamond_buy': True},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'shield:2026-12-26', 'priority': [72], 'forced': False})
        self.assertEqual(res['status'], 'failed')
        self.assertTrue(res['insufficient_diamonds'])
        self.assertEqual(res['diamond_cost'], 5000)
        self.assertEqual(res['diamond_balance'], 100)
        self.assertTrue(drv.swipes)

    def test_audit_fix_forced_shield_in_pre_wait_marks_imminent_slot_completed(self):
        """Regression for audit Low #11b: forced /shield at Sat 11:01 marks Sat 11:04 slot completed."""
        sat_1101 = datetime(2026, 12, 26, 11, 1, 0, tzinfo=JST)
        drv = _ScriptedDriver()
        matcher = _SequenceMatcher({
            'general_close_btn.png': [None, (831, 287), None],
            'base_btn.png': [None],
            'world_btn.png': [(806, 1529), (806, 1529)],
            'shield_entry.png': [(580, 660)],
        })
        ocr = _ScriptedOCR([
            [_rel_item('增益效果', 343, 252, 556, 318, SHIELD_PANEL_HEADER_AREA)],
            _card_items('24小时防护罩', 460, '使用', owned=2),
            _card_items('24小时防护罩', 460, '使用', owned=2),
            [],
            _card_items('24小时防护罩', 460, '使用', owned=1),
        ])
        task = ActivateShieldTask(
            driver=drv,
            shield_cfg={'enabled': True, 'weekdays': [6], 'time': '11:04', 'pre_wait_minutes': 5, 'priority': [24]},
            assets_dir=self.assets_dir,
            state_path=self.state_path,
            matcher=matcher,
            ocr_engine=ocr,
            post_base_delay=0.0,
            now_fn=lambda: sat_1101,
        )
        with mock.patch('tasks.shield_task.time.sleep', lambda _s: None):
            res = task.run({'slot_key': 'forced:2026-12-26_110100', 'priority': [24], 'forced': True})
        self.assertEqual(res['status'], 'activated')
        self.assertTrue(ShieldStateStore(self.state_path).is_slot_completed('shield:2026-12-26'))


if __name__ == '__main__':
    unittest.main()
