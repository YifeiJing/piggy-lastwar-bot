# -*- coding: utf-8 -*-
import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from config import ASSETS_DIR
import core.engine as engine_mod
from core.engine import BotEngine, GatherKind, TeamState, normalize_account_tasks_config
from core.logger import ActivityLogger
from tasks.daily_tasks import (
    ALLIANCE_GATHER_BTN_AREA,
    ALLIANCE_GATHER_BTN_THRESHOLD,
    AllianceGatherTask,
    DISPATCH_SQUAD_SLOTS,
    DISPATCH_TIME_OCR_AREA,
    DigTask,
    extract_dispatch_march_seconds,
)
from vision.matcher import TemplateMatcher


def _blank_canvas(h=1600, w=900, value=30):
    return np.full((h, w, 3), value, dtype=np.uint8)


def _paste(canvas, asset_name, x, y):
    tpl = cv2.imread(os.path.join(ASSETS_DIR, asset_name), cv2.IMREAD_COLOR)
    assert tpl is not None, f'missing asset: {asset_name}'
    th, tw = tpl.shape[:2]
    canvas[y:y + th, x:x + tw] = tpl
    return (x + tw // 2, y + th // 2)


class _ScriptedDriver:
    """Minimal scripted driver returning pre-built frames in sequence."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.idx = 0
        self.taps = []
        self.backs = 0

    def screenshot(self):
        if not self.frames:
            return None
        frame = self.frames[min(self.idx, len(self.frames) - 1)]
        if self.idx < len(self.frames) - 1:
            self.idx += 1
        return frame

    def tap(self, x, y, jitter=0, sleep_time=0.0, **kwargs):
        self.taps.append((int(x), int(y)))
        return True

    def press_back(self):
        self.backs += 1
        return True


class TestAllianceGatherTemplate(unittest.TestCase):
    def test_template_matches_only_when_shortcut_present(self):
        matcher = TemplateMatcher()
        btn_path = os.path.join(ASSETS_DIR, 'alliance_gather_btn.png')
        self.assertTrue(os.path.isfile(btn_path))

        img1 = os.path.join(ASSETS_DIR, 'tmp', 'MuMu-20261229-011723-636.png')
        img2 = os.path.join(ASSETS_DIR, 'tmp', 'MuMu-20261229-011731-873.png')
        img3 = os.path.join(ASSETS_DIR, 'tmp', 'MuMu-20261229-011736-324.png')
        if not (os.path.isfile(img1) and os.path.isfile(img2) and os.path.isfile(img3)):
            self.skipTest('Sample screenshots not present in assets/tmp/')

        pos1 = matcher.find_template(
            cv2.imread(img1), btn_path,
            threshold=ALLIANCE_GATHER_BTN_THRESHOLD, scan_area=ALLIANCE_GATHER_BTN_AREA,
        )
        pos2 = matcher.find_template(
            cv2.imread(img2), btn_path,
            threshold=ALLIANCE_GATHER_BTN_THRESHOLD, scan_area=ALLIANCE_GATHER_BTN_AREA,
        )
        pos3 = matcher.find_template(
            cv2.imread(img3), btn_path,
            threshold=ALLIANCE_GATHER_BTN_THRESHOLD, scan_area=ALLIANCE_GATHER_BTN_AREA,
        )
        self.assertIsNotNone(pos1)
        self.assertIsNone(pos2)
        self.assertIsNone(pos3)


class TestAllianceGatherTask(unittest.TestCase):
    def _build_dispatch_frame(self, idle_squads=(), busy_squads=()):
        frame = _blank_canvas()
        _paste(frame, 'send_out_btn.png', 360, 1180)
        for sid in idle_squads:
            sx1, _ = DISPATCH_SQUAD_SLOTS[sid]
            _paste(frame, 'squad_idle_zz.png', sx1, 1395)
        for sid in busy_squads:
            sx1, _ = DISPATCH_SQUAD_SLOTS[sid]
            _paste(frame, 'squad_busy_arrow.png', sx1, 1395)
        return frame

    def test_happy_path_taps_center_and_dispatches_configured_idle_squad(self):
        # Frame 1: jumped to alliance dig tile (no green gather_mine_btn yet)
        jumped = _blank_canvas()
        # Frame 2: after tapping screen center, green gather_mine_btn appears
        mine_popup = _blank_canvas()
        gather_center = _paste(mine_popup, 'gather_mine_btn.png', 412, 925)
        # Frame 3 & 4: dispatch screen (sq2 busy, sq3 idle) + settle frame
        disp = self._build_dispatch_frame(idle_squads=(3,), busy_squads=(2,))
        # Frame 5: after tapping sq3 card + send_out_btn
        disp_after = disp.copy()
        # Frame 6: post-send_out world map (no conflict modal)
        world_clean = _blank_canvas()
        _paste(world_clean, 'base_btn.png', 700, 1450)

        drv = _ScriptedDriver([jumped, mine_popup, disp, disp, disp_after, disp_after, world_clean])
        task = AllianceGatherTask(drv, alliance_gather_squads=[2, 3])
        with patch.object(task, '_sleep', return_value=None):
            ok = task.run(trigger_pos=(279, 1242))

        self.assertTrue(ok)
        self.assertEqual(task.dispatched_squad, 3)
        self.assertEqual(task.last_gather_info, 'Squad 3 -> Alliance Gather')
        # Verify tap sequence: trigger -> screen center (450, 800) -> gather_mine_btn -> sq3 card -> send_out
        self.assertEqual(drv.taps[0], (279, 1242))
        self.assertEqual(drv.taps[1], (450, 800))
        self.assertEqual(drv.taps[2], gather_center)
        self.assertEqual(drv.taps[3], (DISPATCH_SQUAD_SLOTS[3][1], 1445))

    def test_screen_center_calculated_from_frame_dimensions(self):
        frame = np.zeros((1200, 600, 3), dtype=np.uint8)
        self.assertEqual(AllianceGatherTask._screen_center(frame), (300, 600))
        self.assertEqual(AllianceGatherTask._screen_center(None), (450, 800))

    def test_all_configured_squads_busy_aborts_and_cleans_up(self):
        jumped = _blank_canvas()
        mine_popup = _blank_canvas()
        _paste(mine_popup, 'gather_mine_btn.png', 412, 925)
        # Squad 1 is idle, but only squads [2, 3] are configured and both are busy
        disp = self._build_dispatch_frame(idle_squads=(1,), busy_squads=(2, 3))
        world_clean = _blank_canvas()
        _paste(world_clean, 'base_btn.png', 700, 1450)

        drv = _ScriptedDriver([jumped, mine_popup, disp, disp, world_clean])
        task = AllianceGatherTask(drv, alliance_gather_squads=[2, 3])
        with patch.object(task, '_sleep', return_value=None):
            ok = task.run(trigger_pos=(279, 1242))

        self.assertFalse(ok)
        self.assertEqual(task.last_failure_reason, 'all_busy')
        self.assertIsNone(task.dispatched_squad)

    def test_gather_btn_missing_after_center_taps_returns_false(self):
        blank = _blank_canvas()
        world_clean = _blank_canvas()
        _paste(world_clean, 'base_btn.png', 700, 1450)
        drv = _ScriptedDriver([blank, blank, world_clean])
        task = AllianceGatherTask(drv, alliance_gather_squads=[2, 3])
        with patch.object(task, '_sleep', return_value=None), \
             patch.object(task, '_poll_template', return_value=None):
            ok = task.run(trigger_pos=(279, 1242))

        self.assertFalse(ok)
        self.assertEqual(task.last_failure_reason, 'gather_btn_not_found')
        # Tapped trigger once + center twice
        self.assertEqual(drv.taps.count((450, 800)), 2)

    def test_extract_dispatch_march_seconds(self):
        self.assertEqual(
            extract_dispatch_march_seconds(['採集時間', '04:30:00', '出征', '00:01:25']),
            85,
        )
        # Even if gather time OCR is garbled, final HH:MM:SS (march) is still parsed
        self.assertEqual(
            extract_dispatch_march_seconds(['採集時間', '97:00:00', '出征', '00:00:42']),
            42,
        )
        # Single valid march timer fallback
        self.assertEqual(extract_dispatch_march_seconds(['出征', '00:00:55']), 55)
        # Rejects implausibly large march duration
        self.assertIsNone(extract_dispatch_march_seconds(['採集時間', '04:00:00', '出征', '97:00:00']))
        self.assertIsNone(extract_dispatch_march_seconds(['預計於2026-12-30 10:06結束']))

    def test_no_idle_redirects_gathering_squad_with_shortest_march_time(self):
        jumped = _blank_canvas()
        mine_popup = _blank_canvas()
        _paste(mine_popup, 'gather_mine_btn.png', 412, 925)
        # All configured squads [2, 3, 4] are busy (gathering)
        disp = self._build_dispatch_frame(idle_squads=(), busy_squads=(2, 3, 4))
        world_clean = _blank_canvas()
        _paste(world_clean, 'base_btn.png', 700, 1450)

        # Frames: jumped -> mine_popup -> disp(wait) -> disp(settle)
        # -> inspect sq2 -> inspect sq3 -> inspect sq4 -> wait_and_click(send_out) -> world_clean
        drv = _ScriptedDriver([jumped, mine_popup, disp, disp, disp, disp, disp, disp, world_clean])
        task = AllianceGatherTask(drv, alliance_gather_squads=[2, 3, 4])

        ocr_seq = iter([
            ['採集時間', '04:00:00', '出征', '00:01:40'],  # sq2: 100s
            ['採集時間', '04:00:00', '出征', '00:00:35'],  # sq3: 35s (shortest!)
            ['採集時間', '04:00:00', '出征', '00:02:10'],  # sq4: 130s
        ])
        task.ocr_engine = type(
            'FakeOCR', (),
            {'extract_texts': lambda self, scr, area=None: next(ocr_seq) if area == DISPATCH_TIME_OCR_AREA else []},
        )()

        with patch.object(task, '_sleep', return_value=None):
            ok = task.run(trigger_pos=(279, 1242), gathering_squads=[2, 3, 4])

        self.assertTrue(ok)
        self.assertEqual(task.dispatched_squad, 3)
        self.assertIn('redirected', task.last_gather_info)
        self.assertIn('35s', task.last_gather_info)
        # Verify sq2, sq3, sq4 were all tapped to inspect, then sq3 re-tapped before send_out
        sq_taps = [t[0] for t in drv.taps if t[1] == 1445]
        self.assertEqual(
            sq_taps,
            [
                DISPATCH_SQUAD_SLOTS[2][1],
                DISPATCH_SQUAD_SLOTS[3][1],
                DISPATCH_SQUAD_SLOTS[4][1],
                DISPATCH_SQUAD_SLOTS[3][1],
            ],
        )

    def test_no_idle_shortest_is_last_checked_avoids_redundant_retap(self):
        jumped = _blank_canvas()
        mine_popup = _blank_canvas()
        _paste(mine_popup, 'gather_mine_btn.png', 412, 925)
        disp = self._build_dispatch_frame(idle_squads=(), busy_squads=(2, 3))
        world_clean = _blank_canvas()
        _paste(world_clean, 'base_btn.png', 700, 1450)

        drv = _ScriptedDriver([jumped, mine_popup, disp, disp, disp, disp, disp, world_clean])
        task = AllianceGatherTask(drv, alliance_gather_squads=[2, 3])
        ocr_seq = iter([
            ['採集時間', '04:00:00', '出征', '00:01:20'],  # sq2: 80s
            ['採集時間', '04:00:00', '出征', '00:00:25'],  # sq3: 25s (last checked & shortest)
        ])
        task.ocr_engine = type(
            'FakeOCR', (),
            {'extract_texts': lambda self, scr, area=None: next(ocr_seq) if area == DISPATCH_TIME_OCR_AREA else []},
        )()

        with patch.object(task, '_sleep', return_value=None):
            ok = task.run(trigger_pos=(279, 1242), gathering_squads=[2, 3])

        self.assertTrue(ok)
        self.assertEqual(task.dispatched_squad, 3)
        sq_taps = [t[0] for t in drv.taps if t[1] == 1445]
        self.assertEqual(sq_taps, [DISPATCH_SQUAD_SLOTS[2][1], DISPATCH_SQUAD_SLOTS[3][1]])


class TestAllianceGatherEngineIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.logger = ActivityLogger(
            db_path=os.path.join(self.tmp.name, 'activity.db'),
            user_id='adig_test',
        )

    def tearDown(self):
        self.logger.close()
        self.tmp.cleanup()

    def test_normalize_config_defaults_and_custom_squads(self):
        default_norm = normalize_account_tasks_config({'tasks': {'help': {'enabled': True}}})
        self.assertNotIn('alliance_gather', default_norm['enabled_tasks'])
        self.assertEqual(default_norm['alliance_gather_squads'], [2, 3, 4])

        custom_norm = normalize_account_tasks_config({
            'tasks': {
                'alliance_gather': {'enabled': True, 'squads': [4, 2, 1]},
            }
        })
        self.assertIn('alliance_gather', custom_norm['enabled_tasks'])
        self.assertEqual(custom_norm['alliance_gather_squads'], [4, 2, 1])

    def test_independent_of_rally_and_gather_mutual_exclusion(self):
        drv = _ScriptedDriver([_blank_canvas()])
        eng = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_test',
            enabled_tasks={'help', 'gather', 'alliance_gather'},
            alliance_gather_squads=[4, 3],
        )
        eng.enable_task('de')
        self.assertIn('rally', eng.enabled_tasks)
        self.assertNotIn('gather', eng.enabled_tasks)
        self.assertIn('alliance_gather', eng.enabled_tasks)

        eng.enable_task('gather')
        self.assertIn('gather', eng.enabled_tasks)
        self.assertNotIn('rally', eng.enabled_tasks)
        self.assertIn('alliance_gather', eng.enabled_tasks)

        eng.disable_task('alliance_gather')
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        self.assertIn('gather', eng.enabled_tasks)

        # Telegram short alias 'alli_gather' works for enable, disable, and run_task
        eng.enable_task('alli_gather')
        self.assertIn('alliance_gather', eng.enabled_tasks)
        eng.run_task('alli_gather')
        queued = []
        while not eng.command_queue.empty():
            queued.append(eng.command_queue.get_nowait())
        self.assertIn(('run', 'alliance_gather'), queued)
        eng.disable_task('alli_gather')
        self.assertNotIn('alliance_gather', eng.enabled_tasks)

    def test_cycle_triggers_when_idle_and_skips_when_all_configured_busy(self):
        canvas = _blank_canvas()
        _paste(canvas, 'base_btn.png', 700, 1450)
        _paste(canvas, 'alliance_gather_btn.png', 250, 1218)

        class FakeAllianceGatherTask:
            def __init__(self, driver, alliance_gather_squads=None, on_avatar_learned=None):
                self.driver = driver
                self.alliance_gather_squads = list(alliance_gather_squads or [2, 3])
                self.dispatched_squad = None
                self.last_gather_info = None
                self.calls = 0

            def run(self, trigger_pos=None):
                self.calls += 1
                self.dispatched_squad = 4
                self.last_gather_info = 'Squad 4 -> Alliance Gather'
                return True

        orig_cls = engine_mod.TASK_MAP['alliance_gather']
        engine_mod.TASK_MAP['alliance_gather'] = FakeAllianceGatherTask
        try:
            from datetime import datetime
            drv = _ScriptedDriver([canvas])
            eng = BotEngine(
                drv, cycle_interval=0.1, logger=self.logger, user_id='adig_test',
                enabled_tasks={'alliance_gather'},
                alliance_gather_squads=[4],
            )
            eng._now_fn = lambda: datetime(2026, 12, 23, 14, 0, 0)
            # Mark configured squad 4 rallying (non-preemptable) -> cycle must NOT trigger alliance_gather
            eng.squad_states[4] = TeamState.RALLYING
            eng._cycle_tasks()
            self.assertEqual(eng._task_instances['alliance_gather'].calls, 0)
            self.assertEqual(eng.stats.alliance_gather_count, 0)

            # Mark squad 4 idle -> cycle MUST trigger alliance_gather
            eng.squad_states[4] = TeamState.IDLE
            eng._cycle_tasks()
            self.assertEqual(eng._task_instances['alliance_gather'].calls, 1)
            self.assertEqual(eng.stats.alliance_gather_count, 1)
            self.assertEqual(eng.stats.today_alliance_gather_count, 1)
            self.assertIs(eng.squad_states[4], TeamState.MOVING)
        finally:
            engine_mod.TASK_MAP['alliance_gather'] = orig_cls

    def test_cycle_passes_gathering_squads_when_gather_enabled_and_none_idle(self):
        canvas = _blank_canvas()
        _paste(canvas, 'base_btn.png', 700, 1450)
        _paste(canvas, 'alliance_gather_btn.png', 250, 1218)

        captured = []

        class FakeAllianceGatherTask:
            def __init__(self, driver, alliance_gather_squads=None, on_avatar_learned=None):
                self.driver = driver
                self.alliance_gather_squads = list(alliance_gather_squads or [2, 3])
                self.dispatched_squad = None
                self.last_gather_info = None

            def run(self, trigger_pos=None, gathering_squads=None):
                captured.append(list(gathering_squads or []))
                self.dispatched_squad = 3
                self.last_gather_info = 'Squad 3 -> Alliance Gather (redirected, march 35s)'
                return True

        orig_cls = engine_mod.TASK_MAP['alliance_gather']
        engine_mod.TASK_MAP['alliance_gather'] = FakeAllianceGatherTask
        try:
            from datetime import datetime
            drv = _ScriptedDriver([canvas])
            eng = BotEngine(
                drv, cycle_interval=0.1, logger=self.logger, user_id='adig_test',
                enabled_tasks={'gather', 'alliance_gather'},
                alliance_gather_squads=[2, 3, 4],
            )
            eng._now_fn = lambda: datetime(2026, 12, 23, 14, 0, 0)
            # Squad 2 & 3 gathering, Squad 4 rallying (not gathering) -> only [2, 3] passed
            eng.squad_states[2] = TeamState.GATHERING
            eng.squad_states[3] = TeamState.GATHERING
            eng.squad_states[4] = TeamState.RALLYING
            eng._cycle_tasks()
            self.assertEqual(captured, [[2, 3]])
            self.assertEqual(eng.stats.alliance_gather_count, 1)
            self.assertIs(eng.squad_states[3], TeamState.MOVING)
            self.assertIs(eng.squad_gather_kinds[3], GatherKind.ALLIANCE_GATHER)
        finally:
            engine_mod.TASK_MAP['alliance_gather'] = orig_cls

    def test_gather_kind_priority_tiers_and_dig_preemption(self):
        drv = _ScriptedDriver([_blank_canvas()])
        eng = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_test',
            enabled_tasks={'dig', 'alliance_gather', 'gather'},
            alliance_gather_squads=[1, 2, 3, 4],
        )
        # sq1: rallying, sq2: normal gather, sq3: alliance_gather, sq4: dig
        eng.squad_states[1] = TeamState.RALLYING
        eng.squad_gather_kinds[1] = None
        eng.squad_states[2] = TeamState.GATHERING
        eng.squad_gather_kinds[2] = GatherKind.NORMAL
        eng.squad_states[3] = TeamState.GATHERING
        eng.squad_gather_kinds[3] = GatherKind.ALLIANCE_GATHER
        eng.squad_states[4] = TeamState.DIGGING
        eng.squad_gather_kinds[4] = GatherKind.DIG

        # Alliance Gather can ONLY preempt normal gather (sq2), NEVER alliance_gather (sq3) or dig (sq4)
        idle_adig, tiers_adig = eng._get_preemptable_squad_tiers(GatherKind.ALLIANCE_GATHER)
        self.assertEqual(idle_adig, [])
        self.assertEqual(tiers_adig, [[2]])

        # Dig compares normal (sq2) + alliance_gather (sq3) together by march time, NEVER dig (sq4) or rally (sq1)
        idle_dig, tiers_dig = eng._get_preemptable_squad_tiers(GatherKind.DIG)
        self.assertEqual(idle_dig, [])
        self.assertEqual(tiers_dig, [[2, 3]])

        # format_squads shows [alliance_gather] tag for sq3 without breaking sq2 normal format
        sq_txt = eng.format_squads(refresh=False)
        self.assertIn('[alliance_gather]', sq_txt)

    def test_fresh_startup_unknown_gathering_defaults_to_normal(self):
        drv = _ScriptedDriver([_blank_canvas()])
        eng = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_test',
            enabled_tasks={'dig', 'alliance_gather', 'gather'},
            alliance_gather_squads=[2, 3],
        )
        # Simulate fresh startup: sidebar shows Squad 2 gathering, but bot didn't dispatch it (kind=None)
        eng.squad_states[2] = TeamState.GATHERING
        eng.squad_gather_kinds[2] = None
        eng.squad_states[3] = TeamState.RALLYING
        eng.squad_gather_kinds[3] = None

        idle_adig, tiers_adig = eng._get_preemptable_squad_tiers(
            GatherKind.ALLIANCE_GATHER, allowed_squads=[2, 3]
        )
        self.assertEqual(idle_adig, [])
        self.assertEqual(tiers_adig, [[2]])

        idle_dig, tiers_dig = eng._get_preemptable_squad_tiers(
            GatherKind.DIG, allowed_squads=[2, 3]
        )
        self.assertEqual(idle_dig, [])
        self.assertEqual(tiers_dig, [[2]])

    def test_returning_squad_eligible_for_all_gather_tasks_and_moving_rallying_protected(self):
        drv = _ScriptedDriver([_blank_canvas()])
        eng = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_test',
            enabled_tasks={'dig', 'alliance_gather', 'gather'},
            gather_squads=[2, 3, 4],
            alliance_gather_squads=[1, 2, 3, 4],
        )
        # sq1: MOVING (行军中), sq2: RETURNING (返回中), sq3: GATHERING (normal), sq4: GATHERING (alliance_gather)
        eng.squad_states[1] = TeamState.MOVING
        eng.squad_gather_kinds[1] = GatherKind.NORMAL
        eng.squad_states[2] = TeamState.RETURNING
        eng.squad_gather_kinds[2] = None
        eng.squad_states[3] = TeamState.GATHERING
        eng.squad_gather_kinds[3] = GatherKind.NORMAL
        eng.squad_states[4] = TeamState.GATHERING
        eng.squad_gather_kinds[4] = GatherKind.ALLIANCE_GATHER

        # 1. Normal gather: RETURNING sq2 is eligible; MOVING sq1 is protected; GATHERING sq3/sq4 not preempted
        idle_g, tiers_g = eng._get_preemptable_squad_tiers(GatherKind.NORMAL, allowed_squads=[1, 2, 3, 4])
        self.assertEqual(idle_g, [])
        self.assertEqual(tiers_g, [[2]])

        # 2. Alliance dig: Tier 1 = RETURNING [2], Tier 2 = NORMAL [3]; MOVING [1] and ALLIANCE_GATHER [4] protected
        idle_a, tiers_a = eng._get_preemptable_squad_tiers(GatherKind.ALLIANCE_GATHER, allowed_squads=[1, 2, 3, 4])
        self.assertEqual(idle_a, [])
        self.assertEqual(tiers_a, [[2], [3]])

        # 3. Dig: Tier 1 = RETURNING [2], Tier 2 = NORMAL + ALLIANCE_GATHER [3, 4]; MOVING [1] protected
        idle_d, tiers_d = eng._get_preemptable_squad_tiers(GatherKind.DIG, allowed_squads=[1, 2, 3, 4])
        self.assertEqual(idle_d, [])
        self.assertEqual(tiers_d, [[2], [3, 4]])

        # Also verify RALLYING is protected
        eng.squad_states[2] = TeamState.RALLYING
        _, tiers_rally = eng._get_preemptable_squad_tiers(GatherKind.DIG, allowed_squads=[1, 2])
        self.assertEqual(tiers_rally, [])

    def test_cycle_triggers_normal_gather_for_returning_squad(self):
        canvas = _blank_canvas()
        _paste(canvas, 'base_btn.png', 700, 1450)
        _paste(canvas, 'search_btn.png', 20, 1200)

        captured_returning = []

        class FakeGatherTask:
            def __init__(self, driver, gather_squads=None, gather_levels=None, on_avatar_learned=None):
                self.driver = driver
                self.dispatched_squad = None
                self.last_gather_info = None

            def run(self, returning_squads=None):
                captured_returning.append(list(returning_squads or []))
                self.dispatched_squad = 2
                self.last_gather_info = 'Squad 2 -> Gold Lv.10'
                return True

        orig_cls = engine_mod.TASK_MAP['gather']
        engine_mod.TASK_MAP['gather'] = FakeGatherTask
        try:
            drv = _ScriptedDriver([canvas])
            eng = BotEngine(
                drv, cycle_interval=0.1, logger=self.logger, user_id='adig_test',
                enabled_tasks={'gather'},
                gather_squads=[2, 3],
                pause_gather_sat=False,
                daily_gather_recall=False,
                daily_dw_enabled=False,
                daily_de_enabled=False,
            )
            eng.squad_states[2] = TeamState.RETURNING
            eng.squad_states[3] = TeamState.GATHERING
            eng._cycle_tasks()
            self.assertEqual(captured_returning, [[2]])
            self.assertEqual(eng.stats.gather_count, 1)
            self.assertIs(eng.squad_states[2], TeamState.MOVING)
            self.assertIs(eng.squad_gather_kinds[2], GatherKind.NORMAL)
        finally:
            engine_mod.TASK_MAP['gather'] = orig_cls

    def test_alliance_gather_skips_when_only_alliance_gather_squads_busy(self):
        canvas = _blank_canvas()
        _paste(canvas, 'base_btn.png', 700, 1450)
        _paste(canvas, 'alliance_gather_btn.png', 250, 1218)

        calls = []

        class FakeAllianceGatherTask:
            def __init__(self, driver, alliance_gather_squads=None, on_avatar_learned=None):
                self.driver = driver
                self.dispatched_squad = None

            def run(self, trigger_pos=None, gathering_squads=None):
                calls.append(gathering_squads)
                return True

        orig_cls = engine_mod.TASK_MAP['alliance_gather']
        engine_mod.TASK_MAP['alliance_gather'] = FakeAllianceGatherTask
        try:
            drv = _ScriptedDriver([canvas])
            eng = BotEngine(
                drv, cycle_interval=0.1, logger=self.logger, user_id='adig_test',
                enabled_tasks={'gather', 'alliance_gather'},
                alliance_gather_squads=[2, 3],
            )
            # Both sq2 and sq3 are ALREADY on alliance_gather -> must NOT preempt each other
            eng.squad_states[2] = TeamState.GATHERING
            eng.squad_gather_kinds[2] = GatherKind.ALLIANCE_GATHER
            eng.squad_states[3] = TeamState.GATHERING
            eng.squad_gather_kinds[3] = GatherKind.ALLIANCE_GATHER
            eng._cycle_tasks()
            self.assertEqual(calls, [])
        finally:
            engine_mod.TASK_MAP['alliance_gather'] = orig_cls

    def test_dig_task_preempts_normal_tier_before_alliance_gather_tier(self):
        disp = _blank_canvas()
        _paste(disp, 'send_out_btn.png', 360, 1180)
        for sid in (1, 2, 3, 4):
            sx1, _ = DISPATCH_SQUAD_SLOTS[sid]
            _paste(disp, 'squad_busy_arrow.png', sx1, 1395)

        drv = _ScriptedDriver([disp, disp, disp, disp])
        with patch.object(DigTask, '__init__', lambda self, d: (
            super(DigTask, self).__init__(d),
            setattr(self, 'dispatched_squad', None),
        ) and None):
            task = DigTask(drv)

        ocr_seq = iter([
            ['採集時間', '04:00:00', '出征', '00:01:30'],  # sq2 (tier 1): 90s
            ['採集時間', '04:00:00', '出征', '00:00:20'],  # sq3 (tier 1): 20s (shortest)
        ])
        task.ocr_engine = type(
            'FakeOCR', (),
            {'extract_texts': lambda self, scr, area=None: next(ocr_seq) if area == DISPATCH_TIME_OCR_AREA else []},
        )()

        send_out_path = os.path.join(ASSETS_DIR, 'send_out_btn.png')
        with patch.object(task, '_sleep', return_value=None):
            ok = task._dispatch_dig_with_preemption(
                send_out_path,
                deadline=10**9,
                preempt_tiers=[[2, 3], [4]],
            )

        self.assertTrue(ok)
        self.assertEqual(task.dispatched_squad, 3)
        # Squad 4 (tier 2 alliance_gather) was NEVER tapped because tier 1 (normal) succeeded
        sq_taps = [t[0] for t in drv.taps if t[1] == 1445]
        self.assertEqual(sq_taps, [DISPATCH_SQUAD_SLOTS[2][1], DISPATCH_SQUAD_SLOTS[3][1]])

    def test_dig_task_preempts_alliance_gather_tier_when_no_normal_tier(self):
        disp = _blank_canvas()
        _paste(disp, 'send_out_btn.png', 360, 1180)
        for sid in (1, 2, 3, 4):
            sx1, _ = DISPATCH_SQUAD_SLOTS[sid]
            _paste(disp, 'squad_busy_arrow.png', sx1, 1395)

        drv = _ScriptedDriver([disp, disp, disp, disp])
        with patch.object(DigTask, '__init__', lambda self, d: (
            super(DigTask, self).__init__(d),
            setattr(self, 'dispatched_squad', None),
        ) and None):
            task = DigTask(drv)

        ocr_seq = iter([
            ['採集時間', '00:40:00', '出征', '00:00:50'],  # sq3 (alliance_gather): 50s
            ['採集時間', '00:40:00', '出征', '00:00:18'],  # sq4 (alliance_gather): 18s
        ])
        task.ocr_engine = type(
            'FakeOCR', (),
            {'extract_texts': lambda self, scr, area=None: next(ocr_seq) if area == DISPATCH_TIME_OCR_AREA else []},
        )()

        send_out_path = os.path.join(ASSETS_DIR, 'send_out_btn.png')
        with patch.object(task, '_sleep', return_value=None):
            ok = task._dispatch_dig_with_preemption(
                send_out_path,
                deadline=10**9,
                preempt_tiers=[[3, 4]],
            )

        self.assertTrue(ok)
        self.assertEqual(task.dispatched_squad, 4)

    def test_settings_persistence_and_format_tasks(self):
        settings_path = os.path.join(self.tmp.name, 'settings_adig.json')
        drv = _ScriptedDriver([_blank_canvas()])
        eng = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_test',
            enabled_tasks={'help'},
            alliance_gather_squads=[2, 3],
            settings_path=settings_path,
        )
        self.assertTrue(eng.set_alliance_gather_squads([4, 2]))
        eng.enable_task('alliance_gather')
        tasks_txt = eng.format_tasks()
        self.assertIn('✅ alliance_gather  - Squads 4,2', tasks_txt)
        task_lines = tasks_txt.splitlines()
        gather_idx = next(i for i, ln in enumerate(task_lines) if ' gather ' in ln)
        agather_idx = next(i for i, ln in enumerate(task_lines) if ' alliance_gather ' in ln)
        self.assertEqual(agather_idx, gather_idx + 1)

        # Reload into fresh engine
        eng2 = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_test',
            enabled_tasks={'help'},
            alliance_gather_squads=[2, 3],
            settings_path=settings_path,
        )
        self.assertIn('alliance_gather', eng2.enabled_tasks)
        self.assertEqual(eng2._alliance_gather_squads, [4, 2])
        self.assertIn('Squads 4,2', eng2.format_alliance_gather_status())

    def test_telegram_setalli_gather_command(self):
        import asyncio
        from telegram_controller import TelegramController

        class FakeMsg:
            def __init__(self):
                self.replies = []

            async def reply_text(self, text, **kwargs):
                self.replies.append(text)

        drv = _ScriptedDriver([_blank_canvas()])
        eng = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_test',
            enabled_tasks={'help'},
            alliance_gather_squads=[2, 3],
        )
        import telegram_controller as tg_mod
        with patch.object(tg_mod, 'TELEGRAM_CHAT_ACCESS', {100: 'admin'}):
            ctrl = TelegramController({'adig_test': eng}, {'adig_test': drv})

            # No args -> prints status & usage
            m0 = FakeMsg()
            asyncio.run(ctrl._dispatch('/setalli_gather', [], m0, 100))
            self.assertIn('Alliance Gather (alli_gather): OFF', m0.replies[0])
            self.assertIn('Squads 2,3', m0.replies[0])

            # Set squads via 'squads 2,3,4'
            m1 = FakeMsg()
            asyncio.run(ctrl._dispatch('/setalli_gather', ['squads', '2,3,4'], m1, 100))
            self.assertEqual(eng._alliance_gather_squads, [2, 3, 4])

            # Set squads directly via '1,2,3,4' and toggle on/off
            m2 = FakeMsg()
            asyncio.run(ctrl._dispatch('/setalli_gather', ['1,2,3,4'], m2, 100))
            self.assertEqual(eng._alliance_gather_squads, [1, 2, 3, 4])

            m3 = FakeMsg()
            asyncio.run(ctrl._dispatch('/setalli_gather', ['on'], m3, 100))
            self.assertIn('alliance_gather', eng.enabled_tasks)

            m4 = FakeMsg()
            asyncio.run(ctrl._dispatch('/setalli_gather', ['off'], m4, 100))
            self.assertNotIn('alliance_gather', eng.enabled_tasks)

    def test_paused_during_daily_recall_and_daily_dw_then_restored_on_dw_join(self):
        from datetime import datetime
        from tasks.daily_tasks import MonsterType

        canvas = _blank_canvas()
        _paste(canvas, 'base_btn.png', 700, 1450)
        _paste(canvas, 'alliance_gather_btn.png', 250, 1218)

        class FakeAllianceGatherTask:
            def __init__(self, driver, alliance_gather_squads=None, on_avatar_learned=None):
                self.driver = driver
                self.alliance_gather_squads = list(alliance_gather_squads or [1, 2, 3, 4])
                self.dispatched_squad = None
                self.last_gather_info = None
                self.calls = 0

            def run(self, trigger_pos=None, preempt_tiers=None):
                self.calls += 1
                self.dispatched_squad = 1
                self.last_gather_info = 'Squad 1 -> Alliance Gather'
                return True

        orig_cls = engine_mod.TASK_MAP['alliance_gather']
        engine_mod.TASK_MAP['alliance_gather'] = FakeAllianceGatherTask
        try:
            cur_time = [datetime(2026, 12, 23, 10, 56, 0)]  # Wednesday 10:56 (daily recall window)
            drv = _ScriptedDriver([canvas])
            eng = BotEngine(
                drv, cycle_interval=0.1, logger=self.logger, user_id='adig_daily',
                enabled_tasks={'gather', 'alliance_gather'},
                alliance_gather_squads=[1, 2, 3, 4],
                daily_gather_recall=True,
                daily_dw_enabled=True,
                daily_de_enabled=False,
            )
            eng._now_fn = lambda: cur_time[0]
            eng.set_monday_gather(False)

            # 10:56: daily recall active -> alliance_gather temporarily disabled before CYCLE_DETECTORS
            eng._cycle_tasks()
            self.assertNotIn('alliance_gather', eng.enabled_tasks)
            self.assertTrue(eng._alliance_gather_restore_needed)
            self.assertEqual(eng._alliance_gather_paused_reason, 'daily_recall')
            self.assertEqual(eng._task_instances['alliance_gather'].calls, 0)
            self.assertIn('[paused: daily recall]', eng.format_tasks())
            self.assertIn('OFF (paused: daily recall)', eng.format_alliance_gather_status())

            # 11:00: daily DW activates -> alliance_gather stays disabled with reason daily_dw
            cur_time[0] = datetime(2026, 12, 23, 11, 0, 0)
            eng._cycle_tasks()
            self.assertIn('rally', eng.enabled_tasks)
            self.assertNotIn('gather', eng.enabled_tasks)
            self.assertNotIn('alliance_gather', eng.enabled_tasks)
            self.assertEqual(eng._alliance_gather_paused_reason, 'daily_dw')
            self.assertEqual(eng._task_instances['alliance_gather'].calls, 0)
            self.assertIn('[paused: daily DW]', eng.format_tasks())
            self.assertIn('OFF (paused: daily DW)', eng.format_alliance_gather_status())

            # 11:04: DW joined -> both gather and alliance_gather restored immediately
            cur_time[0] = datetime(2026, 12, 23, 11, 4, 0)
            eng._on_rally_joined_for_daily_dw(MonsterType.DW, 'Lv.220')
            self.assertIn('gather', eng.enabled_tasks)
            self.assertIn('alliance_gather', eng.enabled_tasks)
            self.assertFalse(eng._alliance_gather_restore_needed)
            self.assertIsNone(eng._alliance_gather_paused_reason)

            # Next cycle at 11:04: alliance_gather now dispatches normally
            eng._cycle_tasks()
            self.assertEqual(eng._task_instances['alliance_gather'].calls, 1)
        finally:
            engine_mod.TASK_MAP['alliance_gather'] = orig_cls

    def test_paused_during_daily_recall_only_and_restored_at_1130_or_early_resume(self):
        from datetime import datetime

        cur_time = [datetime(2026, 12, 23, 10, 56, 0)]
        drv = _ScriptedDriver([_blank_canvas()])
        eng = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_recall_only',
            enabled_tasks={'gather', 'alliance_gather'},
            daily_gather_recall=True,
            daily_dw_enabled=False,
            daily_de_enabled=False,
        )
        eng._now_fn = lambda: cur_time[0]
        eng.set_monday_gather(False)

        eng._sync_alliance_gather_daily_pause()
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        self.assertTrue(eng._alliance_gather_restore_needed)

        # 11:30: daily recall ends -> alliance_gather restored
        cur_time[0] = datetime(2026, 12, 23, 11, 30, 0)
        eng._sync_alliance_gather_daily_pause()
        self.assertIn('alliance_gather', eng.enabled_tasks)
        self.assertFalse(eng._alliance_gather_restore_needed)

        # Next day 10:57: paused, then manual /enable gather resumes immediately
        cur_time[0] = datetime(2026, 12, 24, 10, 57, 0)
        eng._sync_alliance_gather_daily_pause()
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        eng.enable_task('gather')
        self.assertIn('alliance_gather', eng.enabled_tasks)
        self.assertFalse(eng._alliance_gather_restore_needed)

        # Next day 10:57: paused, then disabling daily_gather_recall restores immediately
        cur_time[0] = datetime(2026, 12, 25, 10, 57, 0)
        eng._sync_alliance_gather_daily_pause()
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        eng.set_daily_gather_recall(False)
        self.assertIn('alliance_gather', eng.enabled_tasks)
        self.assertFalse(eng._alliance_gather_restore_needed)

    def test_originally_disabled_alliance_gather_stays_disabled(self):
        from datetime import datetime
        from tasks.daily_tasks import MonsterType

        cur_time = [datetime(2026, 12, 23, 10, 56, 0)]
        drv = _ScriptedDriver([_blank_canvas()])
        eng = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_off',
            enabled_tasks={'gather'},
            daily_gather_recall=True,
            daily_dw_enabled=True,
            daily_de_enabled=False,
        )
        eng._now_fn = lambda: cur_time[0]

        eng._sync_alliance_gather_daily_pause()
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        self.assertFalse(eng._alliance_gather_restore_needed)

        cur_time[0] = datetime(2026, 12, 23, 11, 0, 0)
        eng._run_daily_dw_check()
        eng._sync_alliance_gather_daily_pause()
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        self.assertFalse(eng._alliance_gather_restore_needed)

        cur_time[0] = datetime(2026, 12, 23, 11, 5, 0)
        eng._on_rally_joined_for_daily_dw(MonsterType.DW, 'Lv.220')
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        self.assertIn('gather', eng.enabled_tasks)

    def test_monday_gather_pauses_alliance_gather_at_1100_not_1055_and_restores_after_dw(self):
        from datetime import datetime
        from tasks.daily_tasks import MonsterType

        # 2026-12-21 is Monday
        cur_time = [datetime(2026, 12, 21, 10, 56, 0)]
        drv = _ScriptedDriver([_blank_canvas()])
        eng = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_mon',
            enabled_tasks={'gather', 'alliance_gather'},
            daily_gather_recall=False,  # Even with daily_recall OFF, Mon post-11:00 recall runs for daily_dw
            daily_dw_enabled=True,
            daily_de_enabled=False,
        )
        eng._now_fn = lambda: cur_time[0]
        eng.set_monday_gather(True)

        # Mon 10:56: NOT paused (monday_gather skips pre-11:00 recall)
        eng._sync_alliance_gather_daily_pause()
        self.assertIn('alliance_gather', eng.enabled_tasks)

        # Mon 11:00 while Squad 2 is still GATHERING (not all IDLE yet):
        # alliance_gather MUST be paused immediately so it cannot block _all_squads_idle()
        cur_time[0] = datetime(2026, 12, 21, 11, 0, 0)
        eng.squad_states[2] = TeamState.GATHERING
        eng._run_daily_dw_check()
        eng._sync_alliance_gather_daily_pause()
        self.assertIsNone(eng._daily_dw_active_date)
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        self.assertEqual(eng._alliance_gather_paused_reason, 'daily_recall')

        # Mon 11:03 all squads IDLE -> DW activates; alliance_gather stays paused (daily_dw)
        cur_time[0] = datetime(2026, 12, 21, 11, 3, 0)
        eng.squad_states[2] = TeamState.IDLE
        eng._run_daily_dw_check()
        eng._sync_alliance_gather_daily_pause()
        self.assertEqual(eng._daily_dw_active_date, '2026-12-21')
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        self.assertEqual(eng._alliance_gather_paused_reason, 'daily_dw')

        # Mon 11:05 DW joined -> alliance_gather restored
        cur_time[0] = datetime(2026, 12, 21, 11, 5, 0)
        eng._on_rally_joined_for_daily_dw(MonsterType.DW, 'Lv.220')
        self.assertIn('alliance_gather', eng.enabled_tasks)
        self.assertIn('gather', eng.enabled_tasks)

    def test_dw_chaining_to_de_restores_alliance_gather_when_dw_ends(self):
        from datetime import datetime
        from tasks.daily_tasks import MonsterType

        cur_time = [datetime(2026, 12, 23, 11, 0, 0)]
        drv = _ScriptedDriver([_blank_canvas()])
        eng = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_dw_de',
            enabled_tasks={'gather', 'alliance_gather'},
            daily_gather_recall=False,
            daily_dw_enabled=True,
            daily_de_enabled=True,
            daily_de_target=40,
        )
        eng._now_fn = lambda: cur_time[0]

        eng._run_daily_dw_check()
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        self.assertEqual(eng._daily_dw_active_date, '2026-12-23')

        # DW joined -> chains into DE; daily DW has ended so alliance_gather is restored
        cur_time[0] = datetime(2026, 12, 23, 11, 4, 0)
        eng._on_rally_joined_for_daily_dw(MonsterType.DW, 'Lv.220')
        self.assertIsNone(eng._daily_dw_active_date)
        self.assertEqual(eng._daily_de_active_date, '2026-12-23')
        self.assertIn('alliance_gather', eng.enabled_tasks)
        # Subsequent sync during DE keeps alliance_gather enabled
        eng._sync_alliance_gather_daily_pause()
        self.assertIn('alliance_gather', eng.enabled_tasks)

    def test_manual_overrides_cancellations_and_restart_recovery(self):
        from datetime import datetime

        settings_path = os.path.join(self.tmp.name, 'settings_adig_pause.json')
        cur_time = [datetime(2026, 12, 23, 11, 1, 0)]
        drv = _ScriptedDriver([_blank_canvas()])
        eng = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_override',
            enabled_tasks={'gather', 'alliance_gather'},
            daily_gather_recall=True,
            daily_dw_enabled=True,
            daily_de_enabled=False,
            settings_path=settings_path,
        )
        eng._now_fn = lambda: cur_time[0]

        # Start daily DW -> alliance_gather transiently disabled & persisted with transient_auto_overrides
        eng._run_daily_dw_check()
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        snap = eng._settings_snapshot()
        self.assertTrue(snap['transient_auto_overrides']['restore_alliance_gather'])

        # Crash/restart recovery: reloading saved settings restores alliance_gather
        eng_reloaded = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger, user_id='adig_override',
            enabled_tasks={'gather', 'alliance_gather'},
            settings_path=settings_path,
        )
        self.assertIn('alliance_gather', eng_reloaded.enabled_tasks)

        # Manual /disable dw cancels active auto-DW -> immediately restores alliance_gather
        eng.disable_task('dw')
        self.assertIn('alliance_gather', eng.enabled_tasks)
        self.assertFalse(eng._alliance_gather_restore_needed)

        # Next day 10:56: manual /disable alliance_gather during pause keeps it OFF after 11:30
        cur_time[0] = datetime(2026, 12, 24, 10, 56, 0)
        eng.enable_task('gather')
        eng._daily_recall_resumed_date = None
        eng._sync_alliance_gather_daily_pause()
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        eng.disable_task('alliance_gather')
        cur_time[0] = datetime(2026, 12, 24, 11, 30, 0)
        eng._sync_alliance_gather_daily_pause()
        self.assertNotIn('alliance_gather', eng.enabled_tasks)

        # Next day 10:56: manual /enable alliance_gather overrides pause for today
        eng.enable_task('alliance_gather')
        cur_time[0] = datetime(2026, 12, 25, 10, 56, 0)
        eng._sync_alliance_gather_daily_pause()
        self.assertNotIn('alliance_gather', eng.enabled_tasks)
        eng.enable_task('alliance_gather')
        self.assertIn('alliance_gather', eng.enabled_tasks)
        eng._sync_alliance_gather_daily_pause()
        self.assertIn('alliance_gather', eng.enabled_tasks)
        # Following day 10:56: override expired, pauses normally again
        cur_time[0] = datetime(2026, 12, 26, 10, 56, 0)
        eng._sync_alliance_gather_daily_pause()
        self.assertNotIn('alliance_gather', eng.enabled_tasks)


if __name__ == '__main__':
    unittest.main()
