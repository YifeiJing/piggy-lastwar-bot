# -*- coding: utf-8 -*-
"""Unit tests for VS Records task, JST schedule/cutoff, state persistence, and MuMu gallery/text helpers."""
from datetime import datetime, timedelta, timezone
import json
import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from core.mumu_driver import MuMu12IPC
from tasks.vs_records_task import (
    JST,
    VSBaseRelocatedError,
    VSCutoffReached,
    VSRecordsError,
    VSRecordsStateStore,
    VSRecordsTask,
    cleanup_old_vs_records,
    compute_next_vs_entries,
    format_vs_score_millions,
    is_in_vs_gather_guard,
    normalize_vs_config,
    parse_rank_number,
    parse_vs_score,
    resolve_due_vs_slot,
    resolve_target_vs_weekday,
)
from vision.matcher import TemplateMatcher


class TestVSRecordsParsingAndSchedule(unittest.TestCase):
    def test_parse_vs_score_and_rank_variants(self):
        self.assertEqual(parse_vs_score('62,030,320'), 62_030_320.0)
        self.assertEqual(parse_vs_score('7.2M'), 7_200_000.0)
        self.assertEqual(parse_vs_score('6.95m'), 6_950_000.0)
        self.assertEqual(parse_vs_score('950K'), 950_000.0)
        self.assertEqual(parse_vs_score('720万'), 7_200_000.0)
        self.assertEqual(parse_vs_score('650.5萬'), 6_505_000.0)
        self.assertIsNone(parse_vs_score('Elbo1971'))
        self.assertEqual(parse_rank_number('30'), 30)
        self.assertIsNone(parse_rank_number('未上榜'))

    def test_real_assets_match_tmp_screenshots(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        assets_dir = os.path.join(repo_root, 'assets')
        tmp_dir = os.path.join(assets_dir, 'tmp')
        if not os.path.isdir(tmp_dir):
            self.skipTest('assets/tmp not present')

        tm = TemplateMatcher()
        d_unchecked = cv2.imread(os.path.join(tmp_dir, 'daily_rank_page.png'))
        d_checked = cv2.imread(os.path.join(tmp_dir, 'daily_rank_alliance_only.png'))
        league_home = cv2.imread(os.path.join(tmp_dir, 'MuMu-20261220-134615-874.png'))
        normal_home = cv2.imread(os.path.join(tmp_dir, 'MuMu-20261221-131025-819.png'))
        chat_drawer = cv2.imread(os.path.join(tmp_dir, 'MuMu-20261221-231006-961.png'))
        album_confirm = cv2.imread(os.path.join(tmp_dir, 'MuMu-20261221-231050-811.png'))
        chat_focused = cv2.imread(os.path.join(tmp_dir, 'MuMu-20261221-231157-094.png'))

        self.assertIsNotNone(tm.find_template(league_home, os.path.join(assets_dir, 'vs_entry_league.png'), threshold=0.85))
        self.assertIsNotNone(tm.find_template(normal_home, os.path.join(assets_dir, 'vs_entry_normal.png'), threshold=0.80))
        self.assertIsNotNone(tm.find_template(d_checked, os.path.join(assets_dir, 'vs_my_alliance_checked.png'), threshold=0.85))
        self.assertIsNone(tm.find_template(d_unchecked, os.path.join(assets_dir, 'vs_my_alliance_checked.png'), threshold=0.80))
        self.assertIsNotNone(tm.find_template(chat_drawer, os.path.join(assets_dir, 'chat_album_btn.png'), threshold=0.90))
        # chat_send_confirm_btn.png and chat_input_box.png were updated to Traditional Chinese
        # in acd4ab7; Dec 21 Simplified Chinese tmp screenshots match them at ~0.73 / ~0.68.
        self.assertIsNotNone(tm.find_template(album_confirm, os.path.join(assets_dir, 'chat_send_confirm_btn.png'), threshold=0.65))
        self.assertIsNotNone(tm.find_template(chat_focused, os.path.join(assets_dir, 'chat_input_box.png'), threshold=0.65))

    def test_jst_slot_resolution_and_guard(self):
        cfg = normalize_vs_config({'enabled': True})

        # Tue 12:00 JST -> daily slot targeting Mon (weekday 1)
        tue_1200 = datetime(2026, 12, 22, 12, 0, tzinfo=JST)
        due_tue = resolve_due_vs_slot(tue_1200, cfg)
        self.assertEqual(due_tue['slot_name'], 'daily')
        self.assertEqual(due_tue['target_weekday'], 1)
        self.assertEqual(due_tue['wait_seconds'], 0.0)

        # Wed 09:00 JST -> previous day's daily (2026-12-22) still valid until 10:50
        wed_0900 = datetime(2026, 12, 23, 9, 0, tzinfo=JST)
        due_wed_early = resolve_due_vs_slot(wed_0900, cfg)
        self.assertEqual(due_wed_early['slot_key'], 'daily:2026-12-22')
        self.assertEqual(due_wed_early['target_weekday'], 1)

        # Sat 10:42 JST (with Fri daily already completed) -> blocked by 15-min guard for sat_weekly (10:50)
        with tempfile.TemporaryDirectory() as tmp:
            st = VSRecordsStateStore(os.path.join(tmp, 'vs_state.json'))
            root_s = st.load()
            root_s['completed_slots']['daily:2026-12-25'] = {'completed_at': '2026-12-25T12:05:00+09:00'}
            st.save(root_s)

            sat_1042 = datetime(2026, 12, 26, 10, 42, tzinfo=JST)
            self.assertIsNone(resolve_due_vs_slot(sat_1042, cfg, state_store=st))
            guard = is_in_vs_gather_guard(sat_1042, cfg, state_store=st)
            self.assertIsNotNone(guard)
            self.assertEqual(guard['slot_name'], 'sat_weekly')

            # Sat 10:47 JST -> within 5-min pre_wait_minutes (wait 180s until 10:50)
            sat_1047 = datetime(2026, 12, 26, 10, 47, tzinfo=JST)
            due_sat_pre = resolve_due_vs_slot(sat_1047, cfg, state_store=st)
            self.assertEqual(due_sat_pre['slot_name'], 'sat_weekly')
            self.assertEqual(due_sat_pre['wait_seconds'], 180.0)

        # Sun 10:50 JST -> sun_close targeting current game day (Saturday = 6) with 4 stages
        sun_1050 = datetime(2026, 12, 27, 10, 50, tzinfo=JST)
        due_sun = resolve_due_vs_slot(sun_1050, cfg)
        self.assertEqual(due_sun['slot_name'], 'sun_close')
        self.assertEqual(
            due_sun['stages'],
            ['daily', 'weekly', 'contribute', 'contribute_unqualified'],
        )
        self.assertEqual(due_sun['target_weekday'], 6)
        self.assertEqual(resolve_target_vs_weekday(sun_1050, 'current_day'), 6)
        self.assertEqual(due_sun['week_monday'], '2026-12-21')

        # Upcoming pinned entries from Sun 10:30 include sun_close at 10:50 (and no separate Sun 21:00 slot)
        sun_1030 = datetime(2026, 12, 27, 10, 30, tzinfo=JST)
        entries = compute_next_vs_entries(sun_1030, cfg)
        self.assertTrue(entries)
        self.assertEqual(entries[0]['reason'], 'VS sun_close')
        self.assertTrue(entries[0]['pin'])
        self.assertFalse(any(e['reason'] == 'VS sun_contribute' for e in entries))

        # Manual-only forced slot 'contribute' runs both Top N and unqualified (<40K)
        sun_2100 = datetime(2026, 12, 27, 21, 0, tzinfo=JST)
        forced_contrib_both = resolve_due_vs_slot(sun_2100, cfg, forced_slot='contribute')
        self.assertIsNotNone(forced_contrib_both)
        self.assertEqual(forced_contrib_both['slot_name'], 'contribute')
        self.assertEqual(forced_contrib_both['stages'], ['contribute', 'contribute_unqualified'])
        self.assertEqual(forced_contrib_both['target_weekday'], 7)
        self.assertEqual(forced_contrib_both['week_monday'], '2026-12-21')

        # Legacy manual alias 'contribute_unqualified' still resolves cleanly on demand
        forced_contrib = resolve_due_vs_slot(sun_2100, cfg, forced_slot='contribute_unqualified')
        self.assertIsNotNone(forced_contrib)
        self.assertEqual(forced_contrib['slot_name'], 'contribute_unqualified')
        self.assertEqual(forced_contrib['stages'], ['contribute_unqualified'])
        self.assertEqual(forced_contrib['target_weekday'], 7)
        self.assertEqual(forced_contrib['week_monday'], '2026-12-21')


class TestMuMuGalleryAndInputText(unittest.TestCase):
    def _make_ipc(self, shell_calls):
        ipc = MuMu12IPC.__new__(MuMu12IPC)
        ipc._index = 0
        ipc._player_shell = lambda cmd: shell_calls.append(cmd) or True
        return ipc

    def test_clear_push_and_input_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            shared = os.path.join(tmp, 'MuMuShared')
            src_dir = os.path.join(tmp, 'src')
            os.makedirs(src_dir, exist_ok=True)
            img1 = os.path.join(src_dir, 'daily_mon_01.png')
            img2 = os.path.join(src_dir, 'daily_mon_02.png')
            cv2.imwrite(img1, np.zeros((20, 20, 3), dtype=np.uint8))
            cv2.imwrite(img2, np.ones((20, 20, 3), dtype=np.uint8))

            # Pre-seed stale file in Pictures/vs_records
            stale_dir = os.path.join(shared, 'Pictures', 'vs_records')
            os.makedirs(stale_dir, exist_ok=True)
            with open(os.path.join(stale_dir, 'stale.png'), 'wb') as f:
                f.write(b'x')

            shell_calls = []
            ipc = self._make_ipc(shell_calls)
            self.assertTrue(ipc.clear_gallery_dir(gallery_subdir='vs_records', shared_dir=shared, notify_android=False))
            self.assertEqual(os.listdir(stale_dir), [])
            self.assertEqual(shell_calls, [])

            pushed = ipc.push_images_to_gallery([img1, img2], gallery_subdir='vs_records', shared_dir=shared)
            self.assertEqual(
                pushed,
                [
                    '/sdcard/Pictures/vs_records/daily_mon_01.png',
                    '/sdcard/Pictures/vs_records/daily_mon_02.png',
                ],
            )
            dst1 = os.path.join(stale_dir, 'daily_mon_01.png')
            dst2 = os.path.join(stale_dir, 'daily_mon_02.png')
            self.assertGreater(os.path.getmtime(dst1), os.path.getmtime(dst2))
            self.assertEqual(
                shell_calls,
                [
                    'am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d file:///sdcard/Pictures/vs_records/daily_mon_01.png',
                    'am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d file:///sdcard/Pictures/vs_records/daily_mon_02.png',
                ],
            )

            shell_calls.clear()
            with mock.patch('core.mumu_driver.time.sleep'):
                self.assertTrue(ipc.input_text('VS Daily 2026-12-21 12:00 JST (2p)'))
            self.assertEqual(
                shell_calls,
                ['input_text VS%sDaily%s2026-12-21%s12:00%sJST%s(2p)'],
            )

            with self.assertRaises(ValueError):
                ipc.clear_gallery_dir(gallery_subdir='../escape', shared_dir=shared)
            with mock.patch.object(ipc, 'input_unicode_text', return_value=True) as mock_uni:
                self.assertTrue(ipc.input_text('中文'))
            mock_uni.assert_called_once_with('中文')


class _DummyVSDriver:
    def __init__(self, screens_by_state, on_tap=None, on_swipe=None):
        self.state = 'world'
        self.screens_by_state = screens_by_state
        self.on_tap = on_tap
        self.on_swipe = on_swipe
        self.taps = []
        self.swipes = []
        self.cleared = []
        self.pushed = []
        self.texts = []

    def screenshot(self):
        return self.screens_by_state[self.state].copy()

    def tap(self, x, y):
        pt = (int(x), int(y))
        self.taps.append(pt)
        if self.on_tap:
            self.on_tap(self, pt)
        return True

    def swipe(self, x1, y1, x2, y2, duration_ms=350):
        sw = (x1, y1, x2, y2)
        self.swipes.append(sw)
        if self.on_swipe:
            self.on_swipe(self, sw)
        return True

    def press_back(self):
        return True

    def clear_gallery_dir(self, gallery_subdir='vs_records', shared_dir=None, notify_android=True):
        self.cleared.append((gallery_subdir, shared_dir, notify_android))
        return True

    def push_images_to_gallery(self, local_paths, gallery_subdir='vs_records', shared_dir=None):
        self.pushed.append(list(local_paths))
        return [f'/sdcard/Pictures/{gallery_subdir}/{os.path.basename(p)}' for p in local_paths]

    def input_text(self, text):
        self.texts.append(text)
        return True


class _StubMatcher:
    def __init__(self, match_fn):
        self.match_fn = match_fn

    def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
        return self.match_fn(screen, os.path.basename(template_path), scan_area)


class _StubOCR:
    def __init__(self, boxes_fn):
        self.boxes_fn = boxes_fn

    def _run_ocr(self, cropped):
        boxes, txts = self.boxes_fn(cropped)
        arr_boxes = np.array(boxes, dtype=np.float32) if boxes else np.empty((0, 4, 2), dtype=np.float32)
        return mock.Mock(boxes=arr_boxes, txts=txts, scores=np.ones(len(txts), dtype=np.float32))


def _box(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class TestVSRecordsTaskFlows(unittest.TestCase):
    def test_daily_and_upload_full_flow_with_resume_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            out_dir = os.path.join(tmp, 'vs_records')
            screens = {
                name: np.full((1600, 900, 3), idx, dtype=np.uint8)
                for idx, name in enumerate([
                    'world', 'vs_main', 'daily_unchk', 'daily_bottom', 'daily_top',
                    'chat_list', 'chat_room', 'chat_drawer', 'album_grid', 'album_confirm',
                ], start=1)
            }
            # Make daily_bottom & daily_top differ inside DAILY_LIST_AREA so bottom detection triggers after 2 swipes
            screens['daily_top'][500:600, 200:400] = 200

            def on_tap(drv, pt):
                if drv.state == 'world' and pt == (800, 400):
                    drv.state = 'vs_main'
                elif drv.state == 'world' and pt == (400, 1500):
                    drv.state = 'chat_list'
                elif drv.state == 'vs_main' and pt == (750, 300):
                    drv.state = 'daily_unchk'
                elif drv.state == 'daily_unchk' and pt == (825, 1480):
                    drv.state = 'daily_bottom'
                elif drv.state in ('daily_bottom', 'daily_top') and pt == (60, 1500):
                    drv.state = 'world'
                elif drv.state == 'chat_list' and pt == (550, 720):
                    drv.state = 'chat_room'
                elif drv.state == 'chat_room' and pt == (795, 1290):
                    drv.state = 'chat_drawer'
                elif drv.state == 'chat_drawer' and pt == (140, 1440):
                    drv.state = 'album_grid'
                elif drv.state == 'album_grid' and pt in ((110, 1143), (337, 1143)):
                    drv.state = 'album_confirm'
                elif drv.state == 'album_confirm' and pt == (600, 890):
                    drv.state = 'chat_room'
                elif drv.state == 'chat_room' and pt == (60, 1500):
                    drv.state = 'world'

            def on_swipe(drv, sw):
                _, y1, _, y2 = sw
                if y2 < y1 and drv.state == 'daily_bottom':
                    # Swiping up to scroll down: stays on daily_bottom (stable bottom)
                    drv.state = 'daily_bottom'
                elif y2 > y1 and drv.state == 'daily_bottom':
                    drv.state = 'daily_top'

            def match_fn(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'base_btn.png':
                    return (830, 1520)
                if code == 1 and tpl == 'vs_entry_normal.png':
                    return (800, 400)
                if code == 2 and tpl == 'vs_rank_entry.png':
                    return (750, 300)
                if code == 3 and tpl == 'vs_my_alliance_unchecked.png':
                    return (825, 1480)
                if code in (4, 5) and tpl == 'vs_my_alliance_checked.png':
                    return (825, 1480)
                if code in (4, 5, 7) and tpl == 'go_back_btn.png':
                    return (60, 1500)
                if code == 7 and tpl == 'chat_plus_btn.png':
                    return (795, 1290)
                if code == 7 and tpl == 'chat_input_box.png':
                    return (280, 1290)
                if code == 7 and tpl == 'send_msg_btn.png':
                    return (810, 1290)
                if code == 8 and tpl == 'chat_album_btn.png':
                    return (140, 1440)
                if code == 10 and tpl == 'chat_send_confirm_btn.png':
                    return (600, 890)
                return None

            def boxes_fn(cropped):
                code = int(cropped[0, 0, 0])
                if code in (3, 4, 5) and cropped.shape[0] < 150:
                    return [_box(80, 10, 200, 50), _box(30, 10, 140, 50)], ['当日排名', '星期一']
                if code == 4:  # bottom page -> scores < 7.2M
                    return [_box(690, 60, 830, 90), _box(690, 260, 830, 290)], ['6,900,000', '5,100,000']
                if code == 5:  # top page -> top >= 7.2M, bottom < 7.2M
                    return [_box(690, 60, 830, 90), _box(690, 260, 830, 290)], ['12,000,000', '7,100,000']
                if code == 6:
                    if cropped.shape[0] > 200:
                        return [_box(350, 470, 550, 530)], ['VS Records']
                    return [_box(620, 40, 740, 80)], ['私聊']
                if code == 7:
                    return [_box(350, 20, 550, 60)], ['VS Records']
                return [], []

            drv = _DummyVSDriver(screens, on_tap=on_tap, on_swipe=on_swipe)
            cfg = normalize_vs_config({'enabled': True})
            tue = datetime(2026, 12, 22, 12, 1, tzinfo=JST)
            slot = resolve_due_vs_slot(tue, cfg)
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: tue,
            )
            res = task.run(slot)
            self.assertEqual(res['status'], 'completed')
            self.assertEqual(res['counts'], {'daily': 2})
            self.assertIn((450, 1180, 450, 360), drv.swipes)
            self.assertIn((450, 390, 450, 1170), drv.swipes)
            self.assertEqual(res['images_sent'], 2)
            self.assertEqual(len(drv.pushed), 1)
            self.assertEqual(len(drv.pushed[0]), 2)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, 'week_2026-12-21', 'daily_mon_01.png')))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, 'week_2026-12-21', 'daily_mon_02.png')))
            self.assertEqual(
                drv.texts,
                [
                    'Starting VS daily (Monday) records capture',
                    'Finished sending daily (Monday) screenshots (2/2), captured time 2026-12-22 12:01:00 JST',
                    'VS daily (Monday) Summary (< 7.2M):\n(no rows extracted)',
                ],
            )
            self.assertFalse(res['daily_all_reached'])
            self.assertEqual(res['daily_below_count'], 0)
            self.assertEqual(res['threshold_label'], '7.2M')
            store = VSRecordsStateStore(state_path)
            self.assertTrue(store.is_slot_completed('daily:2026-12-22'))
            self.assertFalse(store.has_pending_uploads())

    def test_cutoff_stops_captures_and_uploads_partial_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            out_dir = os.path.join(tmp, 'vs_records')
            screens = {
                name: np.full((1600, 900, 3), idx, dtype=np.uint8)
                for idx, name in enumerate([
                    'world', 'vs_main', 'weekly_page', 'chat_list', 'chat_room',
                    'chat_drawer', 'album_grid', 'album_confirm',
                ], start=1)
            }
            clock_box = [datetime(2026, 12, 26, 10, 59, 40, tzinfo=JST)]

            def on_tap(drv, pt):
                if drv.state == 'world' and pt == (800, 400):
                    drv.state = 'vs_main'
                elif drv.state == 'world' and pt == (400, 1500):
                    drv.state = 'chat_list'
                elif drv.state == 'vs_main' and pt == (750, 300):
                    drv.state = 'weekly_page'
                elif drv.state in ('daily_page', 'weekly_page') and pt == (60, 1500):
                    drv.state = 'world'
                elif drv.state == 'chat_list' and pt == (550, 720):
                    drv.state = 'chat_room'
                elif drv.state == 'chat_room' and pt == (795, 1290):
                    drv.state = 'chat_drawer'
                elif drv.state == 'chat_drawer' and pt == (140, 1440):
                    drv.state = 'album_grid'
                elif drv.state == 'album_grid':
                    drv.state = 'album_confirm'
                elif drv.state == 'album_confirm' and pt == (600, 890):
                    drv.state = 'chat_room'
                elif drv.state == 'chat_room' and pt == (60, 1500):
                    drv.state = 'world'

            def on_swipe(drv, sw):
                # Advance past 10:59:45 cutoff after first capture
                clock_box[0] = datetime(2026, 12, 26, 10, 59, 46, tzinfo=JST)

            def match_fn(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'base_btn.png':
                    return (830, 1520)
                if code == 1 and tpl == 'vs_entry_league.png':
                    return (800, 400)
                if code == 2 and tpl == 'vs_rank_entry.png':
                    return (750, 300)
                if code == 3 and tpl == 'vs_my_alliance_checked.png':
                    return (825, 1480)
                if code in (3, 5) and tpl == 'go_back_btn.png':
                    return (60, 1500)
                if code == 5 and tpl == 'chat_plus_btn.png':
                    return (795, 1290)
                if code == 5 and tpl == 'chat_input_box.png':
                    return (280, 1290)
                if code == 5 and tpl == 'send_msg_btn.png':
                    return (810, 1290)
                if code == 6 and tpl == 'chat_album_btn.png':
                    return (140, 1440)
                if code == 8 and tpl == 'chat_send_confirm_btn.png':
                    return (600, 890)
                return None

            def boxes_fn(cropped):
                code = int(cropped[0, 0, 0])
                if code == 3 and cropped.shape[0] < 150:
                    return [_box(360, 10, 500, 50)], ['本周排名']
                if code == 3:
                    return [_box(100, 100, 140, 140)], ['5']
                if code == 4:
                    if cropped.shape[0] > 200:
                        return [_box(350, 470, 550, 530)], ['VS Records']
                    return [_box(620, 40, 740, 80)], ['私聊']
                if code == 5:
                    return [_box(350, 20, 550, 60)], ['VS Records']
                return [], []

            drv = _DummyVSDriver(screens, on_tap=on_tap, on_swipe=on_swipe)
            cfg = normalize_vs_config({'enabled': True})
            slot = resolve_due_vs_slot(datetime(2026, 12, 26, 10, 59, 40, tzinfo=JST), cfg)
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: clock_box[0],
            )
            res = task.run(slot)
            self.assertEqual(res['status'], 'cutoff_partial')
            self.assertTrue(res['incomplete_due_to_cutoff'])
            self.assertEqual(res['counts']['weekly'], 1)
            self.assertEqual(res['counts']['contribute'], 0)
            self.assertEqual(res['images_sent'], 1)
            self.assertEqual(
                drv.texts,
                [
                    'Starting VS weekly Top 30 (end of Friday) records capture',
                    'Finished sending weekly Top 30 (end of Friday) screenshots (1/1), captured time 2026-12-26 10:59:40 JST (cutoff)',
                    'VS weekly Top 30 (end of Friday) Summary:\n(no rows extracted)',
                ],
            )

    def test_base_relocated_popup_raises_without_saving_dirty_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            out_dir = os.path.join(tmp, 'vs_records')
            drv = _DummyVSDriver({'world': np.zeros((1600, 900, 3), dtype=np.uint8)})
            cfg = normalize_vs_config({'enabled': True})
            slot = resolve_due_vs_slot(datetime(2026, 12, 22, 12, 0, tzinfo=JST), cfg)
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(lambda _s, tpl, _a: (450, 880) if tpl == 'base_relocated_popup.png' else None),
                ocr_engine=_StubOCR(lambda _c: ([], [])),
                sleep_fn=lambda _s: False,
            )
            with self.assertRaises(VSBaseRelocatedError):
                task.run(slot)
            self.assertFalse(os.path.exists(out_dir))

    def test_sat_weekly_step2_and_step4_contribute_and_resume_pending_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            out_dir = os.path.join(tmp, 'vs_records')
            screens = {
                name: np.full((1600, 900, 3), idx, dtype=np.uint8)
                for idx, name in enumerate([
                    'world', 'vs_main', 'weekly_page', 'alliance_menu',
                    'power_rank', 'contrib_rank', 'contrib_weekly',
                    'chat_list', 'chat_room', 'chat_drawer', 'album_grid', 'album_confirm',
                ], start=1)
            }

            def on_tap(drv, pt):
                if drv.state == 'world' and pt == (800, 400):
                    drv.state = 'vs_main'
                elif drv.state == 'vs_main' and pt == (750, 300):
                    drv.state = 'weekly_page'
                elif drv.state in ('daily_page', 'weekly_page') and pt == (60, 1500):
                    drv.state = 'world'
                elif drv.state == 'world' and pt == (820, 1140):
                    drv.state = 'alliance_menu'
                elif drv.state == 'alliance_menu' and pt == (650, 1205):
                    drv.state = 'power_rank'
                elif drv.state == 'power_rank' and pt == (300, 400):
                    drv.state = 'contrib_rank'
                elif drv.state == 'contrib_rank' and pt == (500, 200):
                    drv.state = 'contrib_weekly'
                elif drv.state == 'contrib_weekly' and pt == (60, 1500):
                    drv.state = 'world'
                elif drv.state == 'world' and pt == (400, 1500):
                    drv.state = 'chat_list'
                elif drv.state == 'chat_list' and pt == (550, 720):
                    drv.state = 'chat_room'
                elif drv.state == 'chat_room' and pt == (795, 1290):
                    drv.state = 'chat_drawer'
                elif drv.state == 'chat_drawer' and pt == (140, 1440):
                    drv.state = 'album_grid'
                elif drv.state == 'album_grid':
                    drv.state = 'album_confirm'
                elif drv.state == 'album_confirm' and pt == (600, 890):
                    drv.state = 'chat_room'
                elif drv.state == 'chat_room' and pt == (60, 1500):
                    drv.state = 'world'

            def match_fn(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'base_btn.png':
                    return (830, 1520)
                if code == 1 and tpl == 'vs_entry_league.png':
                    return (800, 400)
                if code == 1 and tpl == 'alliance_entry.png':
                    return (820, 1140)
                if code == 2 and tpl == 'vs_rank_entry.png':
                    return (750, 300)
                if code == 3 and tpl == 'vs_my_alliance_checked.png':
                    return (825, 1480)
                if code in (3, 7, 9) and tpl == 'go_back_btn.png':
                    return (60, 1500)
                if code == 9 and tpl == 'chat_plus_btn.png':
                    return (795, 1290)
                if code == 9 and tpl == 'chat_input_box.png':
                    return (280, 1290)
                if code == 9 and tpl == 'send_msg_btn.png':
                    return (810, 1290)
                if code == 10 and tpl == 'chat_album_btn.png':
                    return (140, 1440)
                if code == 12 and tpl == 'chat_send_confirm_btn.png':
                    return (600, 890)
                return None

            def boxes_fn(cropped):
                code = int(cropped[0, 0, 0])
                if code == 3 and cropped.shape[0] < 150:
                    return [_box(360, 10, 500, 50)], ['本周排名']
                if code == 3:
                    return [_box(100, 100, 140, 140)], ['30']
                if code == 4:
                    return [_box(520, 480, 700, 530)], ['实力排行']
                if code == 5:
                    return [_box(250, 380, 350, 420)], ['捐献']
                if code == 6:
                    return [_box(450, 180, 550, 220)], ['每周']
                if code == 7:
                    return [_box(100, 100, 140, 140)], ['31']
                if code == 8:
                    if cropped.shape[0] > 200:
                        return [_box(350, 470, 550, 530)], ['VS Records']
                    return [_box(620, 40, 740, 80)], ['私聊']
                if code == 9:
                    return [_box(350, 20, 550, 60)], ['VS Records']
                return [], []

            drv = _DummyVSDriver(screens, on_tap=on_tap)
            cfg = normalize_vs_config({'enabled': True})
            sat_1050 = datetime(2026, 12, 26, 10, 50, tzinfo=JST)
            slot = resolve_due_vs_slot(sat_1050, cfg)
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: sat_1050,
            )
            res = task.run(slot)
            self.assertEqual(res['status'], 'completed')
            self.assertEqual(res['counts'], {'weekly': 1, 'contribute': 1})
            self.assertEqual(res['images_sent'], 2)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, 'week_2026-12-21', 'weekly_sat_01.png')))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, 'week_2026-12-21', 'weekly_contribute_sat_01.png')))
            self.assertEqual(
                drv.texts,
                [
                    'Starting VS weekly Top 30 (end of Friday) records capture',
                    'Finished sending weekly Top 30 (end of Friday) screenshots (1/1), captured time 2026-12-26 10:50:00 JST',
                    'VS weekly Top 30 (end of Friday) Summary:\n(no rows extracted)',
                    'Finished sending alliance contribute Top 30 screenshots (1/1), captured time 2026-12-26 10:50:00 JST',
                    'Alliance contribute Top 30 Summary:\n(no rows extracted)',
                ],
            )

    def test_state_store_has_pending_uploads_stage_specific_and_ndarray_ocr_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            store = VSRecordsStateStore(state_path)
            store.save({
                'version': 1,
                'active_slot': {
                    'slot_key': 'sun_close:2026-12-27',
                    'stages': {
                        'daily': {'status': 'done', 'count': 0},
                        'weekly': {'status': 'done', 'count': 1},
                    },
                    'images': [
                        {'index': 1, 'stage': 'weekly', 'path': 'w1.png', 'sent': True, 'sent_at': 'x'},
                    ],
                    'text_messages': {
                        'capture_start_sent': True,
                        'daily_start_sent': False,
                        'daily_finish_sent': False,
                        'weekly_start_sent': True,
                        'weekly_finish_sent': True,
                    },
                },
                'completed_slots': {},
            })
            self.assertFalse(store.has_pending_uploads())

            task = VSRecordsTask(
                driver=_DummyVSDriver({'world': np.zeros((1600, 900, 3), dtype=np.uint8)}),
                vs_cfg=normalize_vs_config({'enabled': True}),
                assets_dir=tmp,
                vs_output_dir=tmp,
                state_path=state_path,
                matcher=_StubMatcher(lambda *_a: None),
                ocr_engine=_StubOCR(lambda _c: ([], [])),
            )
            self.assertEqual(task._ocr_boxes(np.zeros((100, 100, 3), dtype=np.uint8)), [])

    def test_progress_notifications_order_and_notify_failure_resilience(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            out_dir = os.path.join(tmp, 'vs_records')
            screens = {
                name: np.full((1600, 900, 3), idx, dtype=np.uint8)
                for idx, name in enumerate([
                    'world', 'vs_main', 'daily_page', 'weekly_page',
                    'alliance_menu', 'power_rank', 'contrib_rank', 'contrib_weekly',
                    'chat_list', 'chat_room', 'chat_drawer', 'album_grid', 'album_confirm',
                ], start=1)
            }

            def on_tap(drv, pt):
                if drv.state == 'world' and pt == (800, 400):
                    drv.state = 'vs_main'
                elif drv.state == 'vs_main' and pt == (750, 300):
                    drv.state = 'daily_page'
                elif drv.state == 'daily_page' and pt == (400, 135):
                    drv.state = 'weekly_page'
                elif drv.state in ('daily_page', 'weekly_page') and pt == (60, 1500):
                    drv.state = 'world'
                elif drv.state == 'world' and pt == (820, 1140):
                    drv.state = 'alliance_menu'
                elif drv.state == 'alliance_menu' and pt == (650, 1205):
                    drv.state = 'power_rank'
                elif drv.state == 'power_rank' and pt == (300, 400):
                    drv.state = 'contrib_rank'
                elif drv.state == 'contrib_rank' and pt == (500, 200):
                    drv.state = 'contrib_weekly'
                elif drv.state == 'contrib_weekly' and pt == (60, 1500):
                    drv.state = 'world'
                elif drv.state == 'world' and pt == (400, 1500):
                    drv.state = 'chat_list'
                elif drv.state == 'chat_list' and pt == (550, 720):
                    drv.state = 'chat_room'
                elif drv.state == 'chat_room' and pt == (795, 1290):
                    drv.state = 'chat_drawer'
                elif drv.state == 'chat_drawer' and pt == (140, 1440):
                    drv.state = 'album_grid'
                elif drv.state == 'album_grid':
                    drv.state = 'album_confirm'
                elif drv.state == 'album_confirm' and pt == (600, 890):
                    drv.state = 'chat_room'
                elif drv.state == 'chat_room' and pt == (60, 1500):
                    drv.state = 'world'

            def match_fn(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'base_btn.png':
                    return (830, 1520)
                if code == 1 and tpl == 'vs_entry_league.png':
                    return (800, 400)
                if code == 1 and tpl == 'alliance_entry.png':
                    return (820, 1140)
                if code == 2 and tpl == 'vs_rank_entry.png':
                    return (750, 300)
                if code in (3, 4) and tpl == 'vs_my_alliance_checked.png':
                    return (825, 1480)
                if code in (3, 4, 8, 10) and tpl == 'go_back_btn.png':
                    return (60, 1500)
                if code == 10 and tpl == 'chat_plus_btn.png':
                    return (795, 1290)
                if code == 10 and tpl == 'chat_input_box.png':
                    return (280, 1290)
                if code == 10 and tpl == 'send_msg_btn.png':
                    return (810, 1290)
                if code == 11 and tpl == 'chat_album_btn.png':
                    return (140, 1440)
                if code == 13 and tpl == 'chat_send_confirm_btn.png':
                    return (600, 890)
                return None

            def boxes_fn(cropped):
                code = int(cropped[0, 0, 0])
                if code == 3 and cropped.shape[0] < 150:
                    return [
                        _box(80, 10, 200, 50),
                        _box(340, 10, 440, 60),
                        _box(30, 10, 130, 50),
                        _box(750, 10, 850, 50),
                    ], ['当日排名', '本周排名', '星期一', '星期六']
                if code == 3:
                    return [_box(690, 60, 830, 90), _box(690, 260, 830, 290)], ['12,000,000', '5,100,000']
                if code == 4 and cropped.shape[0] < 150:
                    return [_box(340, 10, 440, 60)], ['本周排名']
                if code == 4:
                    return [_box(100, 100, 140, 140)], ['30']
                if code == 5:
                    return [_box(520, 480, 700, 530)], ['实力排行']
                if code == 6:
                    return [_box(250, 380, 350, 420)], ['捐献']
                if code == 7:
                    return [_box(450, 180, 550, 220)], ['每周']
                if code == 8:
                    return (
                        [_box(100, 100, 140, 140), _box(690, 60, 830, 90), _box(690, 260, 830, 290)],
                        ['31', '50000', '20000'],
                    )
                if code == 9:
                    if cropped.shape[0] > 200:
                        return [_box(350, 470, 550, 530)], ['VS Records']
                    return [_box(620, 40, 740, 80)], ['私聊']
                if code == 10:
                    # Simulate RapidOCR splitting 'VS Records' into two boxes across CHAT_TITLE_AREA
                    return [_box(350, 20, 410, 60), _box(420, 20, 550, 60)], ['VS', 'Records']
                return [], []

            cfg = normalize_vs_config({'enabled': True})
            sun_1050 = datetime(2026, 12, 27, 10, 50, tzinfo=JST)
            slot = resolve_due_vs_slot(sun_1050, cfg)

            # 1. Combined sun_close emits 16 Telegram progress notifications AND exact interleaved chat texts + images
            #    and reuses the already-open Weekly Contribution screen for contribute_unqualified.
            events = []
            chat_timeline = []

            class _ChatTrackingDriver(_DummyVSDriver):
                def tap(self, x, y):
                    prev_state = self.state
                    ok = super().tap(x, y)
                    if prev_state == 'album_confirm' and (int(x), int(y)) == (600, 890):
                        chat_timeline.append('IMAGE')
                    return ok

                def input_text(self, text):
                    chat_timeline.append(('TEXT', text))
                    return super().input_text(text)

            drv1 = _ChatTrackingDriver(screens, on_tap=on_tap)
            task1 = VSRecordsTask(
                driver=drv1,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: sun_1050,
                user_id='alt1',
                notify_fn=events.append,
            )
            res1 = task1.run(slot)
            self.assertEqual(res1['status'], 'completed')
            # Alliance entry (820, 1140) should only be tapped ONCE across contribute + contribute_unqualified
            self.assertEqual(drv1.taps.count((820, 1140)), 1)
            self.assertEqual(
                events,
                [
                    '[AltBot: alt1] Starting VS daily (Saturday) capture...',
                    '[AltBot: alt1] VS daily (Saturday) capture complete (1 image(s))',
                    '[AltBot: alt1] Starting VS weekly Top 30 (end of Saturday) capture...',
                    '[AltBot: alt1] VS weekly Top 30 (end of Saturday) capture complete (1 image(s))',
                    '[AltBot: alt1] Starting Alliance contribute Top 30 capture...',
                    '[AltBot: alt1] Alliance contribute Top 30 capture complete (1 image(s))',
                    '[AltBot: alt1] Starting Alliance contribute unqualified (< 40K) capture...',
                    '[AltBot: alt1] Alliance contribute unqualified (< 40K) capture complete (1 image(s))',
                    '[AltBot: alt1] Sending VS daily (Saturday) screenshots to VS Records (1 image(s))...',
                    '[AltBot: alt1] VS daily (Saturday) screenshots sent -> VS Records (1/1 image(s))',
                    '[AltBot: alt1] Sending VS weekly Top 30 (end of Saturday) screenshots to VS Records (1 image(s))...',
                    '[AltBot: alt1] VS weekly Top 30 (end of Saturday) screenshots sent -> VS Records (1/1 image(s))',
                    '[AltBot: alt1] Sending Alliance contribute Top 30 screenshots to VS Records (1 image(s))...',
                    '[AltBot: alt1] Alliance contribute Top 30 screenshots sent -> VS Records (1/1 image(s))',
                    '[AltBot: alt1] Sending Alliance contribute unqualified (< 40K) screenshots to VS Records (1 image(s))...',
                    '[AltBot: alt1] Alliance contribute unqualified (< 40K) screenshots sent -> VS Records (1/1 image(s))',
                ],
            )
            self.assertEqual(
                chat_timeline,
                [
                    ('TEXT', 'Starting VS daily (Saturday) + weekly Top 30 (end of Saturday) records capture'),
                    'IMAGE',
                    ('TEXT', 'Finished sending daily (Saturday) screenshots (1/1), captured time 2026-12-27 10:50:00 JST'),
                    ('TEXT', 'VS daily (Saturday) Summary (< 7.2M):\n(no rows extracted)'),
                    'IMAGE',
                    ('TEXT', 'Finished sending weekly Top 30 (end of Saturday) screenshots (1/1), captured time 2026-12-27 10:50:00 JST'),
                    ('TEXT', 'VS weekly Top 30 (end of Saturday) Summary:\n(no rows extracted)'),
                    'IMAGE',
                    ('TEXT', 'Finished sending alliance contribute Top 30 screenshots (1/1), captured time 2026-12-27 10:50:00 JST'),
                    ('TEXT', 'Alliance contribute Top 30 Summary:\n(no rows extracted)'),
                    'IMAGE',
                    ('TEXT', 'Finished sending alliance contribute unqualified (< 40K) screenshots (1/1), captured time 2026-12-27 10:50:00 JST'),
                    ('TEXT', 'Alliance contribute unqualified (< 40K) Summary:\n(no rows extracted)'),
                ],
            )

            # 2. Raising notify_fn does not abort the task
            def boom(_msg):
                raise RuntimeError('telegram timeout')

            task2 = VSRecordsTask(
                driver=_DummyVSDriver(screens, on_tap=on_tap),
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=os.path.join(tmp, 'vs_state2.json'),
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: sun_1050,
                user_id='alt1',
                notify_fn=boom,
            )
            res2 = task2.run(slot)
            self.assertEqual(res2['status'], 'completed')

            # 3. Test-mode run writes isolated test: slot_key, prefixes [TEST] logs & chat texts, and does NOT mark real daily:{date} completed
            tue_1201 = datetime(2026, 12, 22, 12, 1, tzinfo=JST)
            test_state_path = os.path.join(tmp, 'vs_state_test.json')
            test_slot = resolve_due_vs_slot(tue_1201, cfg, forced_slot='daily', is_test=True)
            self.assertTrue(test_slot['slot_key'].startswith('test:daily:2026-12-22_'))
            self.assertTrue(test_slot['is_test'])
            test_events = []
            drv3 = _DummyVSDriver(screens, on_tap=on_tap)
            task3 = VSRecordsTask(
                driver=drv3,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=test_state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: tue_1201,
                user_id='alt1',
                notify_fn=test_events.append,
            )
            res3 = task3.run(test_slot)
            self.assertTrue(res3['is_test'])
            self.assertEqual(
                test_events,
                [
                    '[AltBot: alt1] [TEST] Starting VS daily (Monday) capture...',
                    '[AltBot: alt1] [TEST] VS daily (Monday) capture complete (1 image(s))',
                    '[AltBot: alt1] [TEST] Sending VS daily (Monday) screenshots to VS Records (1 image(s))...',
                    '[AltBot: alt1] [TEST] VS daily (Monday) screenshots sent -> VS Records (1/1 image(s))',
                ],
            )
            self.assertEqual(
                drv3.texts,
                [
                    '[TEST] Starting VS daily (Monday) records capture',
                    '[TEST] Finished sending daily (Monday) screenshots (1/1), captured time 2026-12-22 12:01:00 JST',
                    '[TEST] VS daily (Monday) Summary (< 7.2M):\n(no rows extracted)',
                ],
            )
            self.assertTrue(os.path.isfile(os.path.join(out_dir, 'week_2026-12-21_test', 'daily_mon_01.png')))
            self.assertFalse(os.path.exists(os.path.join(out_dir, 'week_2026-12-21', 'daily_mon_01.png')))

            # 4. Resume idempotency: capture_start_sent + daily_start_sent + image sent, only finish text left
            resume_state_path = os.path.join(tmp, 'vs_state_resume.json')
            img_resume = os.path.join(out_dir, 'week_2026-12-21', 'daily_mon_01.png')
            resume_store = VSRecordsStateStore(resume_state_path)
            resume_store.save({
                'version': 1,
                'active_slot': {
                    'slot_key': 'daily:2026-12-22',
                    'slot_name': 'daily',
                    'is_test': False,
                    'target_weekday': 1,
                    'stages': {'daily': {'status': 'done', 'count': 1, 'captured_at': '2026-12-22T12:01:00+09:00'}},
                    'images': [{'index': 1, 'stage': 'daily', 'path': img_resume, 'sent': True, 'sent_at': 'x'}],
                    'text_messages': {
                        'capture_start_sent': True,
                        'daily_start_sent': True,
                        'daily_finish_sent': False,
                    },
                },
                'completed_slots': {},
            })
            drv_resume = _DummyVSDriver(screens, on_tap=on_tap)
            task_resume = VSRecordsTask(
                driver=drv_resume,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=resume_state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: tue_1201,
                user_id='alt1',
            )
            res_resume = task_resume.flush_pending_uploads()
            self.assertEqual(res_resume['images_sent'], 0)
            self.assertEqual(drv_resume.pushed, [])
            self.assertEqual(
                drv_resume.texts,
                [
                    'Finished sending daily (Monday) screenshots (1/1), captured time 2026-12-22 12:01:00 JST',
                    'VS daily (Monday) Summary (< 7.2M):\n(no rows extracted)',
                ],
            )
            self.assertFalse(resume_store.has_pending_uploads())
            st3 = VSRecordsStateStore(test_state_path)
            self.assertFalse(st3.is_slot_completed('daily:2026-12-22'))
            scheduled_due = resolve_due_vs_slot(tue_1201, cfg, state_store=st3)
            self.assertIsNotNone(scheduled_due)
            self.assertEqual(scheduled_due['slot_key'], 'daily:2026-12-22')
            entries = compute_next_vs_entries(datetime(2026, 12, 22, 11, 0, tzinfo=JST), cfg, state_store=st3)
            self.assertEqual(entries[0]['reason'], 'VS daily')

    def test_cleanup_old_vs_records_and_prune_old_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            vs_dir = os.path.join(tmp, 'vs_records')
            old_week = os.path.join(vs_dir, 'week_2026-10-05')
            mixed_week = os.path.join(vs_dir, 'week_2026-12-07')
            os.makedirs(old_week, exist_ok=True)
            os.makedirs(mixed_week, exist_ok=True)

            old_img1 = os.path.join(old_week, 'daily_mon_01.png')
            old_img2 = os.path.join(mixed_week, 'daily_mon_01.png')
            recent_img = os.path.join(mixed_week, 'daily_tue_01.png')
            dot_keep = os.path.join(mixed_week, '.keep')
            for p in (old_img1, old_img2, recent_img, dot_keep):
                with open(p, 'wb') as f:
                    f.write(b'png')

            now_ep = datetime(2026, 12, 22, 12, 0, tzinfo=JST).timestamp()
            old_mtime = now_ep - 35 * 86400.0
            recent_mtime = now_ep - 5 * 86400.0
            os.utime(old_img1, (old_mtime, old_mtime))
            os.utime(old_img2, (old_mtime, old_mtime))
            os.utime(dot_keep, (old_mtime, old_mtime))
            os.utime(recent_img, (recent_mtime, recent_mtime))

            removed = cleanup_old_vs_records(vs_dir, max_age_days=30, now=now_ep)
            self.assertEqual(removed, 2)
            self.assertFalse(os.path.exists(old_week))
            self.assertFalse(os.path.exists(old_img2))
            self.assertTrue(os.path.isfile(recent_img))
            self.assertTrue(os.path.isfile(dot_keep))

            # State store pruning preserves recent completed and pending active_slot
            st_path = os.path.join(tmp, 'vs_records_state.json')
            store = VSRecordsStateStore(st_path)
            store.save({
                'version': 1,
                'active_slot': {
                    'slot_key': 'daily:2026-10-01',
                    'started_at': '2026-10-01T12:00:00+09:00',
                    'stages': {'daily': {'status': 'done', 'count': 1}},
                    'images': [{'index': 1, 'stage': 'daily', 'path': 'x.png', 'sent': False, 'sent_at': None}],
                    'text_messages': {},
                },
                'completed_slots': {
                    'daily:2026-10-10': {'completed_at': '2026-10-10T12:05:00+09:00'},
                    'daily:2026-12-20': {'completed_at': '2026-12-20T12:05:00+09:00'},
                },
            })
            pruned = store.prune_old_slots(max_age_days=30, now_jst=datetime(2026, 12, 22, 12, 0, tzinfo=JST))
            self.assertEqual(pruned, 1)
            loaded = store.load()
            self.assertNotIn('daily:2026-10-10', loaded['completed_slots'])
            self.assertIn('daily:2026-12-20', loaded['completed_slots'])
            self.assertIsNotNone(loaded['active_slot'])

    def test_open_vs_chat_retries_swallowed_tap_and_direct_room_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            screens = {
                name: np.full((1600, 900, 3), idx, dtype=np.uint8)
                for idx, name in enumerate(['world', 'chat_list', 'chat_room'], start=1)
            }
            chat_bar_taps = [0]

            def on_tap(drv, pt):
                if drv.state == 'world' and pt == (400, 1500):
                    chat_bar_taps[0] += 1
                    # 1st tap swallowed -> stay on world; 2nd tap opens chat_list
                    if chat_bar_taps[0] >= 2:
                        drv.state = 'chat_list'
                elif drv.state == 'chat_list' and pt == (550, 720):
                    drv.state = 'chat_room'

            def match_fn(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'base_btn.png':
                    return (830, 1520)
                return None

            def boxes_fn(cropped):
                code = int(cropped[0, 0, 0])
                if code == 2:
                    if cropped.shape[0] > 200:
                        return [_box(350, 470, 550, 530)], ['VS Records']
                    return [_box(620, 40, 740, 80)], ['私聊']
                if code == 3:
                    return [_box(350, 20, 550, 60)], ['VS Records']
                return [], []

            drv = _DummyVSDriver(screens, on_tap=on_tap)
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=normalize_vs_config({'enabled': True}),
                assets_dir=tmp,
                vs_output_dir=os.path.join(tmp, 'vs'),
                state_path=os.path.join(tmp, 'state.json'),
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
            )
            task._open_vs_chat()
            self.assertEqual(chat_bar_taps[0], 2)
            self.assertEqual(drv.state, 'chat_room')

            # Case 2: tapping CHAT_BAR_POS lands directly in 'VS Records' -> returns immediately without '私聊'
            chat_bar_taps[0] = 0
            drv.state = 'world'
            def on_tap_direct(d, pt):
                if d.state == 'world' and pt == (400, 1500):
                    chat_bar_taps[0] += 1
                    d.state = 'chat_room'
            drv.on_tap = on_tap_direct
            task._open_vs_chat()
            self.assertEqual(chat_bar_taps[0], 1)
            self.assertEqual(drv.state, 'chat_room')

            # Case 3: all 3 attempts fail -> raises OCR target not found: '私聊'
            chat_bar_taps[0] = 0
            drv.state = 'world'
            def on_tap_swallowed(d, pt):
                if d.state == 'world' and pt == (400, 1500):
                    chat_bar_taps[0] += 1
            drv.on_tap = on_tap_swallowed
            with self.assertRaises(VSRecordsError) as ctx:
                task._open_vs_chat()
            self.assertEqual(chat_bar_taps[0], 3)
            self.assertIn("'私聊'", str(ctx.exception))

            # Case 4: tapping '私聊' restores directly into 'VS Records' room -> returns immediately without swiping
            screens_4 = {
                'world': np.full((1600, 900, 3), 1, dtype=np.uint8),
                'alliance_tab': np.full((1600, 900, 3), 2, dtype=np.uint8),
                'chat_room': np.full((1600, 900, 3), 3, dtype=np.uint8),
                'other_room': np.full((1600, 900, 3), 4, dtype=np.uint8),
                'private_list_split': np.full((1600, 900, 3), 5, dtype=np.uint8),
            }
            swipes = []

            def on_tap_4(d, pt):
                if d.state == 'world' and pt == (400, 1500):
                    d.state = 'alliance_tab'
                elif d.state == 'alliance_tab' and pt == (680, 175):
                    d.state = 'chat_room'
                elif d.state == 'other_room' and pt == (70, 140):
                    d.state = 'private_list_split'
                elif d.state == 'private_list_split' and 350 <= pt[0] <= 650 and 680 <= pt[1] <= 760:
                    d.state = 'chat_room'

            def match_fn_4(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'base_btn.png':
                    return (830, 1520)
                if code == 4 and tpl == 'go_back_btn.png':
                    return (70, 140)
                return None

            def boxes_fn_4(cropped):
                code = int(cropped[0, 0, 0])
                if code == 2:
                    if cropped.shape[0] <= 200:
                        return [_box(620, 40, 740, 80)], ['私聊']
                    return [], []
                if code == 3:
                    if cropped.shape[0] <= 200:
                        return [_box(350, 20, 550, 60)], ['VS Records']
                    return [_box(120, 300, 420, 340)], ['some old chat message']
                if code == 4:
                    if cropped.shape[0] <= 200:
                        return [_box(350, 20, 550, 60)], ['Other Friend']
                    return [], []
                if code == 5:
                    if cropped.shape[0] > 200:
                        # Split across two boxes + lowercase to verify multi-box case-insensitive list matching
                        return [_box(280, 480, 330, 520), _box(345, 482, 520, 520)], ['vs', 'records']
                    return [_box(620, 40, 740, 80)], ['私聊']
                return [], []

            drv4 = _DummyVSDriver(screens_4, on_tap=on_tap_4)
            orig_swipe = drv4.swipe
            def track_swipe(*args, **kwargs):
                swipes.append(args)
                return orig_swipe(*args, **kwargs)
            drv4.swipe = track_swipe

            task4 = VSRecordsTask(
                driver=drv4,
                vs_cfg=normalize_vs_config({'enabled': True}),
                assets_dir=tmp,
                vs_output_dir=os.path.join(tmp, 'vs'),
                state_path=os.path.join(tmp, 'state4.json'),
                matcher=_StubMatcher(match_fn_4),
                ocr_engine=_StubOCR(boxes_fn_4),
                sleep_fn=lambda _s: False,
            )
            task4._open_vs_chat()
            self.assertEqual(drv4.state, 'chat_room')
            self.assertEqual(swipes, [])

            # Case 5: tapping '私聊' lands in a different private room -> backs out to list and matches split 'vs' + 'records'
            drv4.state = 'world'
            def on_tap_5(d, pt):
                if d.state == 'world' and pt == (400, 1500):
                    d.state = 'alliance_tab'
                elif d.state == 'alliance_tab' and pt == (680, 175):
                    d.state = 'other_room'
                else:
                    on_tap_4(d, pt)
            drv4.on_tap = on_tap_5
            task4._open_vs_chat()
            self.assertEqual(drv4.state, 'chat_room')
            self.assertEqual(swipes, [])

    def test_single_image_slot0_upload_across_more_than_8_images_and_weekly_rank_100_scroll_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            out_dir = os.path.join(tmp, 'vs_records')
            os.makedirs(out_dir, exist_ok=True)
            img_paths = []
            for idx in range(1, 11):
                p = os.path.join(out_dir, f'daily_mon_{idx:02d}.png')
                cv2.imwrite(p, np.full((20, 20, 3), idx, dtype=np.uint8))
                img_paths.append(p)

            screens = {
                name: np.full((1600, 900, 3), idx, dtype=np.uint8)
                for idx, name in enumerate([
                    'world', 'chat_room', 'chat_drawer', 'album_grid', 'album_confirm',
                ], start=1)
            }
            album_taps = []

            def on_tap(drv, pt):
                if drv.state == 'world' and pt == (400, 1500):
                    drv.state = 'chat_room'
                elif drv.state == 'chat_room' and pt == (795, 1290):
                    drv.state = 'chat_drawer'
                elif drv.state == 'chat_drawer' and pt == (140, 1440):
                    drv.state = 'album_grid'
                elif drv.state == 'album_grid':
                    album_taps.append(pt)
                    if pt in ((110, 1143), (337, 1143), (564, 1143), (791, 1143)):
                        drv.state = 'album_confirm'
                elif drv.state == 'album_confirm' and pt == (600, 890):
                    drv.state = 'chat_room'
                elif drv.state == 'chat_room' and pt == (60, 1500):
                    drv.state = 'world'

            def match_fn(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'base_btn.png':
                    return (830, 1520)
                if code == 2 and tpl == 'go_back_btn.png':
                    return (60, 1500)
                if code == 2 and tpl == 'chat_plus_btn.png':
                    return (795, 1290)
                if code == 2 and tpl == 'chat_input_box.png':
                    return (280, 1290)
                if code == 2 and tpl == 'send_msg_btn.png':
                    return (810, 1290)
                if code == 3 and tpl == 'chat_album_btn.png':
                    return (140, 1440)
                if code == 5 and tpl == 'chat_send_confirm_btn.png':
                    return (600, 890)
                return None

            def boxes_fn(cropped):
                code = int(cropped[0, 0, 0])
                if code == 2:
                    return [_box(350, 20, 550, 60)], ['VS Records']
                return [], []

            drv = _DummyVSDriver(screens, on_tap=on_tap)
            cfg = normalize_vs_config({'enabled': True, 'weekly_top_rank': 100})
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
            )
            store = VSRecordsStateStore(state_path)
            root_s = store.load()
            slot_s = {
                'slot_key': 'daily:2026-12-22',
                'slot_name': 'daily',
                'slot_weekday': 2,
                'target_weekday': 1,
                'week': '2026-12-21',
                'stages': {'daily': {'status': 'done', 'count': 10, 'captured_at': '2026-12-22T12:01:00+09:00'}},
                'images': [
                    {'index': i, 'stage': 'daily', 'path': p, 'sent': False, 'sent_at': None}
                    for i, p in enumerate(img_paths, start=1)
                ],
                'text_messages': {},
            }
            root_s['active_slot'] = slot_s
            store.save(root_s)

            sent_count = task._upload_pending_to_chat(root_s, slot_s)
            self.assertEqual(sent_count, 10)
            # 10 images -> 3 batches (4 + 4 + 2), Row 0 slots 0..3 / 0..3 / 0..1 with zero album swipes
            self.assertEqual(len(drv.pushed), 3)
            self.assertEqual(drv.pushed, [img_paths[0:4], img_paths[4:8], img_paths[8:10]])
            self.assertEqual(
                album_taps,
                [
                    (110, 1143), (337, 1143), (564, 1143), (791, 1143),
                    (110, 1143), (337, 1143), (564, 1143), (791, 1143),
                    (110, 1143), (337, 1143),
                ],
            )
            self.assertEqual(drv.swipes, [])
            # 3 per-batch clears (notify_android=True) + 1 final clear (notify_android=True)
            self.assertEqual(len(drv.cleared), 4)
            self.assertTrue(all(item[2] is True for item in drv.cleared))

            # Verify _scroll_top_down_capture scales past 12 pages when target_rank=100 (e.g. 20 pages @ 5/page)
            page_counter = [0]
            weekly_screens = {'scroll': np.full((1600, 900, 3), 9, dtype=np.uint8)}
            def on_weekly_swipe(d, sw):
                page_counter[0] += 1
                fresh = np.full((1600, 900, 3), (page_counter[0] * 17) % 250, dtype=np.uint8)
                weekly_screens['scroll'] = fresh

            wdrv = _DummyVSDriver(weekly_screens, on_swipe=on_weekly_swipe)
            wdrv.state = 'scroll'
            def w_boxes(cropped):
                start_r = page_counter[0] * 5 + 1
                return [_box(100, 100 + i * 20, 140, 115 + i * 20) for i in range(5)], [
                    str(start_r + i) for i in range(5)
                ]

            wtask = VSRecordsTask(
                driver=wdrv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(lambda *a: None),
                ocr_engine=_StubOCR(w_boxes),
                sleep_fn=lambda _s: False,
            )
            wslot = {
                'slot_key': 'sat_weekly:2026-12-26',
                'slot_name': 'sat_weekly',
                'slot_weekday': 6,
                'target_weekday': 5,
                'week': '2026-12-21',
                'stages': {'weekly': {'status': 'pending', 'count': 0, 'captured_at': None}},
                'images': [],
                'text_messages': {},
            }
            wroot = {'version': 1, 'active_slot': wslot, 'completed_slots': {}}
            wtask._scroll_top_down_capture(
                wroot, wslot, 'weekly', 'weekly_sat_t100',
                (40, 300, 860, 1380), target_rank=100, cutoff_dt=None,
            )
            self.assertEqual(wslot['stages']['weekly']['count'], 20)
            self.assertTrue(wdrv.swipes)
            self.assertTrue(all(sw == (450, 1170, 450, 390) for sw in wdrv.swipes))

    def test_capture_daily_stage_skips_daily_tab_when_weekday_visible_and_retries_rank_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            out_dir = os.path.join(tmp, 'vs_records')
            screens = {
                name: np.full((1600, 900, 3), idx, dtype=np.uint8)
                for idx, name in enumerate(['world', 'vs_main', 'daily_page'], start=1)
            }
            rank_taps = [0]

            def on_tap(drv, pt):
                if drv.state == 'world' and pt == (800, 400):
                    drv.state = 'vs_main'
                elif drv.state == 'vs_main' and pt == (750, 300):
                    rank_taps[0] += 1
                    # 1st tap swallowed -> stay on vs_main; 2nd tap lands directly on daily_page
                    if rank_taps[0] >= 2:
                        drv.state = 'daily_page'

            def match_fn(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'vs_entry_normal.png':
                    return (800, 400)
                if code == 2 and tpl == 'vs_rank_entry.png':
                    return (750, 300)
                if code == 3 and tpl == 'vs_my_alliance_checked.png':
                    return (825, 1480)
                return None

            def boxes_fn(cropped):
                code = int(cropped[0, 0, 0])
                # Notice: '当日排名' is NEVER returned — only '星期一' in VS_WEEKDAY_TABS_AREA (height 75)
                if code == 3 and cropped.shape[0] < 150:
                    return [_box(30, 10, 140, 50)], ['星期一']
                if code == 3:
                    return [_box(690, 60, 830, 90), _box(690, 160, 830, 190)], ['12,000,000', '5,000,000']
                return [], []

            drv = _DummyVSDriver(screens, on_tap=on_tap)
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=normalize_vs_config({'enabled': True}),
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
            )
            slot_s = {
                'slot_key': 'daily:2026-12-22',
                'slot_name': 'daily',
                'slot_weekday': 2,
                'target_weekday': 1,
                'week': '2026-12-21',
                'stages': {'daily': {'status': 'pending', 'count': 0, 'captured_at': None}},
                'images': [],
                'text_messages': {},
            }
            root_s = {'version': 1, 'active_slot': slot_s, 'completed_slots': {}}
            task._capture_daily_stage(root_s, slot_s, cutoff_dt=None)
            self.assertEqual(rank_taps[0], 2)
            self.assertEqual(slot_s['stages']['daily']['status'], 'done')
            self.assertGreaterEqual(slot_s['stages']['daily']['count'], 1)

            # Sub-case: Ranking page ALREADY open (vs_rank_entry gone), tabs still rendering on attempt 1, appear on attempt 2
            screens2 = {
                name: np.full((1600, 900, 3), idx, dtype=np.uint8)
                for idx, name in enumerate(['world', 'vs_main', 'daily_loading', 'daily_ready'], start=1)
            }
            tab_ocr_checks = [0]

            def on_tap2(d, pt):
                if d.state == 'world' and pt == (800, 400):
                    d.state = 'vs_main'
                elif d.state == 'vs_main' and pt == (750, 300):
                    d.state = 'daily_loading'

            def match_fn2(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'vs_entry_normal.png':
                    return (800, 400)
                if code == 2 and tpl == 'vs_rank_entry.png':
                    return (750, 300)
                if code == 4 and tpl == 'vs_my_alliance_checked.png':
                    return (825, 1480)
                # Notice: code == 3 (daily_loading) does NOT have vs_rank_entry.png!
                return None

            def boxes_fn2(cropped):
                code = int(cropped[0, 0, 0])
                if code == 3:
                    # First full-check cycle (weekday + daily + weekly OCR) returns empty, then transitions to daily_ready
                    tab_ocr_checks[0] += 1
                    if tab_ocr_checks[0] >= 3:
                        drv2.state = 'daily_ready'
                    return [], []
                if code == 4 and cropped.shape[0] < 150:
                    return [_box(30, 10, 140, 50)], ['星期一']
                if code == 4:
                    return [_box(690, 60, 830, 90), _box(690, 160, 830, 190)], ['12,000,000', '5,000,000']
                return [], []

            drv2 = _DummyVSDriver(screens2, on_tap=on_tap2)
            task2 = VSRecordsTask(
                driver=drv2,
                vs_cfg=normalize_vs_config({'enabled': True}),
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=os.path.join(tmp, 'vs_state2.json'),
                matcher=_StubMatcher(match_fn2),
                ocr_engine=_StubOCR(boxes_fn2),
                sleep_fn=lambda _s: False,
            )
            slot2 = {
                'slot_key': 'daily:2026-12-23',
                'slot_name': 'daily',
                'slot_weekday': 3,
                'target_weekday': 1,
                'week': '2026-12-21',
                'stages': {'daily': {'status': 'pending', 'count': 0, 'captured_at': None}},
                'images': [],
                'text_messages': {},
            }
            root2 = {'version': 1, 'active_slot': slot2, 'completed_slots': {}}
            task2._capture_daily_stage(root2, slot2, cutoff_dt=None)
            self.assertEqual(slot2['stages']['daily']['status'], 'done')
            self.assertGreaterEqual(slot2['stages']['daily']['count'], 1)

    def test_row_ocr_dedupe_and_telegram_summaries_including_chunking(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            out_dir = os.path.join(tmp, 'vs_records')
            os.makedirs(out_dir, exist_ok=True)

            # Create distinct pixel tags for disk PNGs so OCR stub returns per-page rows
            d1 = os.path.join(out_dir, 'daily_mon_01.png')
            d2 = os.path.join(out_dir, 'daily_mon_02.png')
            w1 = os.path.join(out_dir, 'weekly_sat_01.png')
            w2 = os.path.join(out_dir, 'weekly_sat_02.png')
            c1 = os.path.join(out_dir, 'weekly_contribute_sat_01.png')
            for tag, p in [(21, d1), (22, d2), (23, w1), (24, w2), (25, c1)]:
                cv2.imwrite(p, np.full((1600, 900, 3), tag, dtype=np.uint8))

            screens = {
                name: np.full((1600, 900, 3), idx, dtype=np.uint8)
                for idx, name in enumerate([
                    'world', 'chat_room', 'chat_drawer', 'album_grid', 'album_confirm',
                ], start=1)
            }

            def on_tap(d, pt):
                if d.state == 'world' and pt == (400, 1500):
                    d.state = 'chat_room'
                elif d.state == 'chat_room' and pt == (795, 1290):
                    d.state = 'chat_drawer'
                elif d.state == 'chat_drawer' and pt == (140, 1440):
                    d.state = 'album_grid'
                elif d.state == 'album_grid' and pt in ((110, 1143), (337, 1143)):
                    d.state = 'album_confirm'
                elif d.state == 'album_confirm' and pt == (600, 890):
                    d.state = 'chat_room'
                elif d.state == 'chat_room' and pt == (60, 1500):
                    d.state = 'world'

            def match_fn(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'base_btn.png':
                    return (830, 1520)
                if code == 2 and tpl == 'go_back_btn.png':
                    return (60, 1500)
                if code == 2 and tpl == 'chat_plus_btn.png':
                    return (795, 1290)
                if code == 2 and tpl == 'chat_input_box.png':
                    return (280, 1290)
                if code == 2 and tpl == 'send_msg_btn.png':
                    return (810, 1290)
                if code == 3 and tpl == 'chat_album_btn.png':
                    return (140, 1440)
                if code == 5 and tpl == 'chat_send_confirm_btn.png':
                    return (600, 890)
                return None

            def boxes_fn(cropped):
                code = int(cropped[0, 0, 0])
                if code == 2:
                    return [_box(350, 20, 550, 60)], ['VS Records']
                # Daily page 1 (code 21): PlayerB (4.12M) listed BEFORE 玩家甲 (6.5M) to verify descending score sort!
                if code == 21:
                    return (
                        [
                            _box(295, 37, 450, 70), _box(680, 64, 840, 95), _box(295, 87, 650, 120),
                            _box(295, 191, 450, 224), _box(680, 223, 840, 253), _box(295, 242, 650, 284),
                        ],
                        ['PlayerB', '4,120,000', '[DGET] 莫忘Dont forget', '玩家甲', '6,500,000', '[DGET] 莫忘Dont forget'],
                    )
                # Daily page 2 (code 22): duplicate overlap with 玩家甲 & PlayerB plus 8.5M row (>= 7.2M) -> should be skipped!
                if code == 22:
                    return (
                        [
                            _box(295, 37, 450, 70), _box(680, 64, 840, 95),
                            _box(295, 191, 450, 224), _box(680, 223, 840, 253),
                            _box(295, 355, 450, 386), _box(680, 380, 840, 411),
                        ],
                        ['玩家甲', '6,500,000', 'PlayerB', '4,120,000', 'HighScorer', '8,500,000'],
                    )
                # Weekly page 1 (code 23): Ranks 1..3 (medal icons, NO rank digits!) + Rank 4 explicit
                if code == 23:
                    return (
                        [
                            _box(293, 45, 465, 85), _box(680, 74, 843, 110), _box(292, 96, 654, 138),
                            _box(296, 211, 425, 242), _box(685, 236, 844, 269), _box(296, 263, 653, 293),
                            _box(290, 366, 410, 406), _box(694, 396, 843, 430), _box(294, 418, 653, 457),
                            _box(99, 550, 141, 598), _box(295, 531, 364, 563), _box(683, 556, 844, 589),
                        ],
                        [
                            'Riverblue柄', '62,030,320', '[DGET] 莫忘Dont forget',
                            'Elbo1971', '60,761,656', '[FAW] From Ash and Water',
                            'VAN', '58,171,837', '[DGET] 莫忘Dont forget',
                            '4', 'MCa', '54,444,102',
                        ],
                    )
                # Weekly page 2 (code 24): exact overlap Ranks 2..4 -> duplicate, must be skipped!
                if code == 24:
                    return (
                        [
                            _box(99, 50, 141, 90), _box(296, 30, 425, 65),
                            _box(99, 210, 141, 250), _box(290, 190, 410, 225),
                            _box(99, 370, 141, 410), _box(295, 350, 364, 385),
                        ],
                        ['2', 'Elbo1971', '3', 'VAN', '4', 'MCa'],
                    )
                # Contribute page 1 (code 25): Rank 1 & Rank 2 (no scores, medal + explicit 2)
                if code == 25:
                    return (
                        [
                            _box(295, 40, 450, 80),
                            _box(99, 215, 141, 255), _box(295, 195, 450, 235),
                        ],
                        ['LeaderOne', '2', 'HelperTwo'],
                    )
                return [], []

            events = []
            drv = _DummyVSDriver(screens, on_tap=on_tap)
            cfg = normalize_vs_config({
                'enabled': True,
                'weekly_top_rank': 100,
                'contribute_top_rank': 50,
            })
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 27, 10, 50, tzinfo=JST),
                user_id='alt1',
                notify_fn=events.append,
            )
            store = VSRecordsStateStore(state_path)
            root_s = store.load()
            slot_s = {
                'slot_key': 'test:sun_close:2026-12-27_01',
                'slot_name': 'sun_close',
                'is_test': True,
                'slot_weekday': 7,
                'target_weekday': 6,
                'week': '2026-12-21',
                'stages': {
                    'daily': {'status': 'done', 'count': 2, 'captured_at': '2026-12-27T10:50:00+09:00'},
                    'weekly': {'status': 'done', 'count': 2, 'captured_at': '2026-12-27T10:51:00+09:00'},
                    'contribute': {'status': 'done', 'count': 1, 'captured_at': '2026-12-27T10:52:00+09:00'},
                },
                'images': [
                    {'index': 1, 'stage': 'daily', 'path': d1, 'sent': False, 'sent_at': None},
                    {'index': 2, 'stage': 'daily', 'path': d2, 'sent': False, 'sent_at': None},
                    {'index': 3, 'stage': 'weekly', 'path': w1, 'sent': False, 'sent_at': None},
                    {'index': 4, 'stage': 'weekly', 'path': w2, 'sent': False, 'sent_at': None},
                    {'index': 5, 'stage': 'contribute', 'path': c1, 'sent': False, 'sent_at': None},
                ],
                'parsed_rows': {},
                'text_messages': {'capture_start_sent': True},
            }
            root_s['active_slot'] = slot_s
            store.save(root_s)

            sent_count = task._upload_pending_to_chat(root_s, slot_s)
            # Only d1, w1, c1 were pushed & uploaded; d2 and w2 skipped as duplicates!
            self.assertEqual(sent_count, 3)
            self.assertEqual(drv.pushed, [[d1], [w1], [c1]])
            self.assertTrue(slot_s['images'][1].get('skipped_duplicate'))
            self.assertTrue(slot_s['images'][3].get('skipped_duplicate'))
            self.assertIn('[TEST] Finished sending daily (Saturday) screenshots (1/1), captured time 2026-12-27 10:50:00 JST', drv.texts)
            self.assertIn('[TEST] Finished sending weekly Top 100 (end of Saturday) screenshots (1/1), captured time 2026-12-27 10:51:00 JST', drv.texts)
            self.assertIn('[TEST] Finished sending alliance contribute Top 50 screenshots (1/1), captured time 2026-12-27 10:52:00 JST', drv.texts)

            # Verify summaries sent to in-game group chat (sorted descending for daily, rounded x.xxM) and daily count TG log
            self.assertIn(
                '[TEST] VS daily (Saturday) Summary (< 7.2M, 2 members):\n- 玩家甲: 6.50M\n- PlayerB: 4.12M',
                drv.texts,
            )
            self.assertIn(
                '[TEST] VS Weekly Merged (< 7.2M, Sat, 2 members):\n- PlayerB: Sat(4.12M)\n- 玩家甲: Sat(6.5M)',
                drv.texts,
            )
            self.assertIn(
                '[TEST] VS weekly Top 100 (end of Saturday) Summary:\n'
                '1: Riverblue柄 62.03M\n2: Elbo1971 60.76M\n3: VAN 58.17M\n4: MCa 54.44M',
                drv.texts,
            )
            self.assertIn(
                '[TEST] Alliance contribute Top 50 Summary:\n'
                '1: LeaderOne\n2: HelperTwo',
                drv.texts,
            )
            self.assertIn(
                '[AltBot: alt1] [TEST] VS daily (Saturday) summary sent: 2 member(s) < 7.2M (week-to-date: 2 unique)',
                events,
            )
            # Verify all 3 local JSON files written under week_2026-12-21_test/
            test_week_dir = os.path.join(out_dir, 'week_2026-12-21_test')
            with open(os.path.join(test_week_dir, 'daily_below_threshold.json'), 'r', encoding='utf-8') as f:
                daily_json = json.load(f)
            self.assertEqual(daily_json['days']['6']['members'][0], {'name': '玩家甲', 'score': 6500000, 'score_fmt': '6.50M'})
            with open(os.path.join(test_week_dir, 'weekly_ranking.json'), 'r', encoding='utf-8') as f:
                weekly_json = json.load(f)
            self.assertEqual(
                weekly_json['snapshots']['6']['members'][0],
                {'rank': 1, 'name': 'Riverblue柄', 'score': 62030320, 'score_fmt': '62.03M'},
            )
            with open(os.path.join(test_week_dir, 'contribute_ranking.json'), 'r', encoding='utf-8') as f:
                contrib_json = json.load(f)
            self.assertEqual(
                contrib_json['snapshots']['6']['members'],
                [{'rank': 1, 'name': 'LeaderOne'}, {'rank': 2, 'name': 'HelperTwo'}],
            )

            # Verify idempotency: calling _send_stage_summary again does NOT duplicate chat summary
            texts_before = len(drv.texts)
            task._send_stage_summary(root_s, slot_s, 'daily')
            self.assertEqual(len(drv.texts), texts_before)
            self.assertTrue(slot_s['text_messages']['daily_summary_sent'])

            # Verify in-game chat summary chunking <= 900 chars & <= 900 UTF-8 bytes (chunk 2+ omit header)
            chunk_events = []
            drv_chunk = _DummyVSDriver(screens, on_tap=on_tap)
            drv_chunk.state = 'chat_room'
            task_chunk = VSRecordsTask(
                driver=drv_chunk,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                user_id='alt1',
                notify_fn=chunk_events.append,
            )
            long_slot = {
                'slot_key': 'sat_weekly:2026-12-26',
                'is_test': False,
                'target_weekday': 5,
                'parsed_rows': {
                    'weekly': [
                        {'rank': r, 'name': f'Player_{r:03d}_名称测试中文'}
                        for r in range(1, 51)
                    ]
                },
                'text_messages': {},
            }
            task_chunk._send_stage_summary({'version': 1, 'active_slot': long_slot, 'completed_slots': {}}, long_slot, 'weekly')
            self.assertEqual(chunk_events, [])
            self.assertGreaterEqual(len(drv_chunk.texts), 2)
            self.assertTrue(all(len(msg) <= 900 and len(msg.encode('utf-8')) <= 900 for msg in drv_chunk.texts))
            self.assertTrue(drv_chunk.texts[0].startswith('VS weekly Top 100 (end of Friday) Summary:\n1: '))
            self.assertFalse(drv_chunk.texts[1].startswith('VS weekly'))
            self.assertRegex(drv_chunk.texts[1], r'^\d+: Player_\d{3}_名称测试中文')
            self.assertIn('50: Player_050_名称测试中文', drv_chunk.texts[-1])

    def test_error_notice_sent_to_group_chat_and_never_masks_original_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, 'vs_records')
            screens = {
                name: np.full((1600, 900, 3), idx, dtype=np.uint8)
                for idx, name in enumerate(['world', 'chat_list', 'chat_room'], start=1)
            }

            def on_tap(d, pt):
                if d.state == 'world' and pt == (400, 1500):
                    d.state = 'chat_list'
                elif d.state == 'chat_list' and pt == (550, 720):
                    d.state = 'chat_room'
                elif d.state == 'chat_room' and pt == (60, 1500):
                    d.state = 'world'

            def match_fn(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'base_btn.png':
                    return (830, 1520)
                if code == 3 and tpl == 'go_back_btn.png':
                    return (60, 1500)
                if code == 3 and tpl == 'chat_input_box.png':
                    return (280, 1290)
                if code == 3 and tpl == 'send_msg_btn.png':
                    return (810, 1290)
                return None

            def boxes_fn(cropped):
                code = int(cropped[0, 0, 0])
                if code == 2:
                    if cropped.shape[0] > 200:
                        return [_box(350, 470, 550, 530)], ['VS Records']
                    return [_box(620, 40, 740, 80)], ['私聊']
                if code == 3:
                    return [_box(350, 20, 550, 60)], ['VS Records']
                return [], []

            cfg = normalize_vs_config({'enabled': True})

            # 1. will_retry_on_error=True (not past cutoff) -> 'VS records error, will retry shortly.'
            drv1 = _DummyVSDriver(screens, on_tap=on_tap)
            t1 = VSRecordsTask(
                driver=drv1, vs_cfg=cfg, assets_dir=tmp, vs_output_dir=out_dir,
                state_path=os.path.join(tmp, 's1.json'),
                matcher=_StubMatcher(match_fn), ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 22, 12, 1, tzinfo=JST),
                will_retry_on_error=True,
            )
            slot_daily = resolve_due_vs_slot(datetime(2026, 12, 22, 12, 1, tzinfo=JST), cfg)
            with mock.patch.object(t1, '_capture_daily_stage', side_effect=VSRecordsError('boom1')):
                with self.assertRaises(VSRecordsError) as ctx1:
                    t1.run(slot_daily)
            self.assertIn('boom1', str(ctx1.exception))
            self.assertEqual(drv1.texts[-1], 'VS records error, will retry shortly.')

            # 2. Past cutoff (or sat_weekly/sun_close >= 11:00 JST) -> 'VS records error, too late to retry.'
            drv2 = _DummyVSDriver(screens, on_tap=on_tap)
            sun_1102 = datetime(2026, 12, 27, 11, 2, tzinfo=JST)
            t2 = VSRecordsTask(
                driver=drv2, vs_cfg=cfg, assets_dir=tmp, vs_output_dir=out_dir,
                state_path=os.path.join(tmp, 's2.json'),
                matcher=_StubMatcher(match_fn), ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False, now_fn=lambda: sun_1102,
                will_retry_on_error=True,
            )
            slot_sun = resolve_due_vs_slot(datetime(2026, 12, 27, 10, 50, tzinfo=JST), cfg)
            with mock.patch.object(t2, '_capture_daily_stage', side_effect=VSRecordsError('boom2')):
                with self.assertRaises(VSRecordsError):
                    t2.run(slot_sun)
            self.assertEqual(drv2.texts[-1], 'VS records error, too late to retry.')

            # 3. will_retry_on_error=False & not too late (with is_test=True) -> '[TEST] VS records error.'
            drv3 = _DummyVSDriver(screens, on_tap=on_tap)
            t3 = VSRecordsTask(
                driver=drv3, vs_cfg=cfg, assets_dir=tmp, vs_output_dir=out_dir,
                state_path=os.path.join(tmp, 's3.json'),
                matcher=_StubMatcher(match_fn), ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 22, 12, 1, tzinfo=JST),
                will_retry_on_error=False,
            )
            slot_test = resolve_due_vs_slot(datetime(2026, 12, 22, 12, 1, tzinfo=JST), cfg, forced_slot='daily', is_test=True)
            with mock.patch.object(t3, '_capture_daily_stage', side_effect=VSRecordsError('boom3')):
                with self.assertRaises(VSRecordsError):
                    t3.run(slot_test)
            self.assertEqual(drv3.texts[-1], '[TEST] VS records error.')

            # 4. Zero images captured on cutoff -> 'VS records capture incomplete, too late to retry.'
            drv4 = _DummyVSDriver(screens, on_tap=on_tap)
            clock4 = [datetime(2026, 12, 27, 10, 59, 40, tzinfo=JST)]
            t4 = VSRecordsTask(
                driver=drv4, vs_cfg=cfg, assets_dir=tmp, vs_output_dir=out_dir,
                state_path=os.path.join(tmp, 's4.json'),
                matcher=_StubMatcher(match_fn), ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False, now_fn=lambda: clock4[0],
                will_retry_on_error=True,
            )
            def hit_cutoff_immediately(*_a, **_kw):
                clock4[0] = datetime(2026, 12, 27, 10, 59, 46, tzinfo=JST)
                raise VSCutoffReached('cutoff reached')
            with mock.patch.object(t4, '_capture_daily_stage', side_effect=hit_cutoff_immediately):
                res4 = t4.run(slot_sun)
            self.assertEqual(res4['status'], 'cutoff_partial')
            self.assertEqual(res4['images_captured'], 0)
            self.assertEqual(drv4.texts[-1], 'VS records capture incomplete, too late to retry.')

            # 5. If _open_vs_chat raises while sending the error notice, original error propagates cleanly
            drv5 = _DummyVSDriver(screens, on_tap=on_tap)
            t5 = VSRecordsTask(
                driver=drv5, vs_cfg=cfg, assets_dir=tmp, vs_output_dir=out_dir,
                state_path=os.path.join(tmp, 's5.json'),
                matcher=_StubMatcher(match_fn), ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 22, 12, 1, tzinfo=JST),
                will_retry_on_error=True,
            )
            # Test #5 with capture_start_sent=True so only the error notice calls _open_vs_chat
            st5 = VSRecordsStateStore(os.path.join(tmp, 's5b.json'))
            t5b = VSRecordsTask(
                driver=drv5, vs_cfg=cfg, assets_dir=tmp, vs_output_dir=out_dir,
                state_path=os.path.join(tmp, 's5b.json'),
                matcher=_StubMatcher(match_fn), ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 22, 12, 1, tzinfo=JST),
                will_retry_on_error=True,
            )
            st5.save({
                'version': 1,
                'active_slot': {
                    'slot_key': slot_daily['slot_key'],
                    'slot_name': 'daily',
                    'is_test': False,
                    'slot_weekday': 2,
                    'week': '2026-12-21',
                    'target_weekday': 1,
                    'target_date': '2026-12-21',
                    'stages': {'daily': {'status': 'pending', 'count': 0, 'captured_at': None}},
                    'images': [],
                    'parsed_rows': {},
                    'text_messages': {'capture_start_sent': True},
                },
                'completed_slots': {},
            })
            with mock.patch.object(t5b, '_capture_daily_stage', side_effect=VSBaseRelocatedError('relocated')), \
                 mock.patch.object(t5b, '_open_vs_chat', side_effect=RuntimeError('chat broke')) as open_mock:
                with self.assertRaises(VSBaseRelocatedError) as ctx5:
                    t5b.run(slot_daily)
            self.assertIn('relocated', str(ctx5.exception))
            open_mock.assert_called_once()

    def test_format_vs_score_millions_rounding_and_threshold_edge_cases(self):
        # Standard daily rounding (< 7.2M)
        self.assertEqual(format_vs_score_millions(6_501_200, 7_200_000), '6.50M')
        self.assertEqual(format_vs_score_millions(4_123_000, 7_200_000), '4.12M')
        self.assertEqual(format_vs_score_millions(850_000, 7_200_000), '0.85M')
        self.assertEqual(format_vs_score_millions(0, 7_200_000), '0.00M')
        # Near-threshold edge cases must never round up to 7.20M
        self.assertEqual(format_vs_score_millions(7_194_999, 7_200_000), '7.19M')
        self.assertEqual(format_vs_score_millions(7_195_000, 7_200_000), '7.195M')
        self.assertEqual(format_vs_score_millions(7_196_000, 7_200_000), '7.196M')
        self.assertEqual(format_vs_score_millions(7_198_500, 7_200_000), '7.199M')
        self.assertEqual(format_vs_score_millions(7_199_500, 7_200_000), '7.1995M')
        self.assertEqual(format_vs_score_millions(7_199_950, 7_200_000), '7.19995M')
        self.assertEqual(format_vs_score_millions(7_199_999, 7_200_000), '7.199999M')
        # Weekly (no threshold edge case)
        self.assertEqual(format_vs_score_millions(35_421_800), '35.42M')
        self.assertEqual(format_vs_score_millions(7_198_500), '7.20M')
        self.assertEqual(format_vs_score_millions(850_000), '0.85M')

    def test_daily_all_members_reached_7_2m_both_paths_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            out_dir = os.path.join(tmp, 'vs_records')
            screens = {
                name: np.full((1600, 900, 3), idx, dtype=np.uint8)
                for idx, name in enumerate([
                    'world', 'vs_main', 'daily_all_pass', 'chat_list', 'chat_room',
                ], start=1)
            }

            def on_tap(drv, pt):
                if drv.state == 'world' and pt == (800, 400):
                    drv.state = 'vs_main'
                elif drv.state == 'world' and pt == (400, 1500):
                    drv.state = 'chat_list'
                elif drv.state == 'vs_main' and pt == (750, 300):
                    drv.state = 'daily_all_pass'
                elif drv.state == 'daily_all_pass' and pt == (60, 1500):
                    drv.state = 'world'
                elif drv.state == 'chat_list' and pt == (550, 720):
                    drv.state = 'chat_room'
                elif drv.state == 'chat_room' and pt == (60, 1500):
                    drv.state = 'world'

            def match_fn(screen, tpl, scan_area):
                code = int(screen[0, 0, 0])
                if code == 1 and tpl == 'base_btn.png':
                    return (830, 1520)
                if code == 1 and tpl == 'vs_entry_normal.png':
                    return (800, 400)
                if code == 2 and tpl == 'vs_rank_entry.png':
                    return (750, 300)
                if code == 3 and tpl == 'vs_my_alliance_checked.png':
                    return (825, 1480)
                if code in (3, 5) and tpl == 'go_back_btn.png':
                    return (60, 1500)
                if code == 5 and tpl == 'chat_input_box.png':
                    return (280, 1290)
                if code == 5 and tpl == 'send_msg_btn.png':
                    return (810, 1290)
                return None

            def boxes_fn(cropped):
                code = int(cropped[0, 0, 0])
                if code == 3 and cropped.shape[0] < 150:
                    return [_box(30, 10, 140, 50)], ['星期一']
                if code == 3:
                    return [_box(690, 60, 830, 90), _box(690, 260, 830, 290)], ['8,500,000', '7,200,000']
                if code == 4:
                    if cropped.shape[0] > 200:
                        return [_box(350, 470, 550, 530)], ['VS Records']
                    return [_box(620, 40, 740, 80)], ['私聊']
                if code == 5:
                    return [_box(350, 20, 550, 60)], ['VS Records']
                return [], []

            # Pre-seed stale Monday entry to verify all_reached clears it to []
            week_dir = os.path.join(out_dir, 'week_2026-12-21')
            os.makedirs(week_dir, exist_ok=True)
            daily_json_path = os.path.join(week_dir, 'daily_below_threshold.json')
            with open(daily_json_path, 'w', encoding='utf-8') as f:
                json.dump({'week': '2026-12-21', 'days': {'1': {'members': [{'name': 'Stale', 'score': 1000}]}}}, f)

            events = []
            drv = _DummyVSDriver(screens, on_tap=on_tap)
            cfg = normalize_vs_config({'enabled': True})
            tue = datetime(2026, 12, 22, 12, 1, tzinfo=JST)
            slot = resolve_due_vs_slot(tue, cfg)
            task = VSRecordsTask(
                driver=drv, vs_cfg=cfg, assets_dir=tmp, vs_output_dir=out_dir,
                state_path=state_path, matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn), sleep_fn=lambda _s: False,
                now_fn=lambda: tue, user_id='alt1', notify_fn=events.append,
            )
            res = task.run(slot)
            self.assertEqual(res['status'], 'completed')
            self.assertTrue(res['daily_all_reached'])
            self.assertEqual(res['daily_below_count'], 0)
            self.assertEqual(res['threshold_label'], '7.2M')
            self.assertEqual(res['images_captured'], 0)
            self.assertEqual(res['images_sent'], 0)
            self.assertEqual(drv.pushed, [])
            # Only pre-capture notice + single all-reached message in chat
            self.assertEqual(
                drv.texts,
                [
                    'Starting VS daily (Monday) records capture',
                    'VS daily (Monday): All members reached 7.2M!',
                ],
            )
            # Only Starting capture + single all-reached notification in TG (no capture complete / sending / sent)
            self.assertEqual(
                events,
                [
                    '[AltBot: alt1] Starting VS daily (Monday) capture...',
                    '[AltBot: alt1] VS daily (Monday): All members reached 7.2M!',
                ],
            )
            with open(daily_json_path, 'r', encoding='utf-8') as f:
                daily_data = json.load(f)
            self.assertEqual(daily_data['days']['1']['members'], [])

            # Path B: Screenshot was captured, OCR parses >=1 row and all are >= 7.2M -> skip upload & send single notice
            img_p = os.path.join(week_dir, 'daily_tue_01.png')
            cv2.imwrite(img_p, np.full((1600, 900, 3), 33, dtype=np.uint8))

            def boxes_fn_post(cropped):
                code = int(cropped[0, 0, 0])
                if code == 33:
                    return (
                        [_box(295, 37, 450, 70), _box(680, 64, 840, 95)],
                        ['StrongPlayer', '7,200,000'],
                    )
                return boxes_fn(cropped)

            events2 = []
            drv2 = _DummyVSDriver(screens, on_tap=on_tap)
            st2_path = os.path.join(tmp, 'vs_state_post.json')
            store2 = VSRecordsStateStore(st2_path)
            store2.save({
                'version': 1,
                'active_slot': {
                    'slot_key': 'daily:2026-12-23',
                    'slot_name': 'daily',
                    'is_test': False,
                    'slot_weekday': 3,
                    'week': '2026-12-21',
                    'target_weekday': 2,
                    'target_date': '2026-12-22',
                    'stages': {'daily': {'status': 'done', 'count': 1, 'captured_at': '2026-12-23T12:01:00+09:00'}},
                    'images': [{'index': 1, 'stage': 'daily', 'path': img_p, 'sent': False, 'sent_at': None}],
                    'parsed_rows': {},
                    'text_messages': {'capture_start_sent': True},
                },
                'completed_slots': {},
            })
            self.assertTrue(store2.has_pending_uploads())
            task2 = VSRecordsTask(
                driver=drv2, vs_cfg=cfg, assets_dir=tmp, vs_output_dir=out_dir,
                state_path=st2_path, matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn_post), sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 23, 12, 1, tzinfo=JST),
                user_id='alt1', notify_fn=events2.append,
            )
            res2 = task2.flush_pending_uploads()
            self.assertTrue(res2['daily_all_reached'])
            self.assertEqual(res2['daily_below_count'], 0)
            self.assertEqual(res2['images_captured'], 0)
            self.assertEqual(res2['images_sent'], 0)
            self.assertEqual(drv2.pushed, [])
            self.assertEqual(drv2.texts, ['VS daily (Tuesday): All members reached 7.2M!'])
            self.assertEqual(events2, ['[AltBot: alt1] VS daily (Tuesday): All members reached 7.2M!'])
            self.assertFalse(store2.has_pending_uploads())

            # Path C: Resume when all_reached=True with 0 images and daily_all_reached_sent=False
            st3_path = os.path.join(tmp, 'vs_state_all_resume.json')
            store3 = VSRecordsStateStore(st3_path)
            store3.save({
                'version': 1,
                'active_slot': {
                    'slot_key': 'daily:2026-12-24',
                    'slot_name': 'daily',
                    'is_test': False,
                    'slot_weekday': 4,
                    'week': '2026-12-21',
                    'target_weekday': 3,
                    'target_date': '2026-12-23',
                    'stages': {'daily': {'status': 'done', 'count': 0, 'all_reached': True}},
                    'images': [],
                    'parsed_rows': {},
                    'text_messages': {'capture_start_sent': True, 'daily_all_reached_sent': False},
                },
                'completed_slots': {},
            })
            self.assertTrue(store3.has_pending_uploads())
            drv3 = _DummyVSDriver(screens, on_tap=on_tap)
            task3 = VSRecordsTask(
                driver=drv3, vs_cfg=cfg, assets_dir=tmp, vs_output_dir=out_dir,
                state_path=st3_path, matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn), sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 24, 12, 1, tzinfo=JST),
                user_id='alt1',
            )
            res3 = task3.flush_pending_uploads()
            self.assertTrue(res3['daily_all_reached'])
            self.assertEqual(res3['daily_below_count'], 0)
            self.assertEqual(drv3.texts, ['VS daily (Wednesday): All members reached 7.2M!'])
            self.assertFalse(store3.has_pending_uploads())

    def test_multi_day_merged_summary_sorting_chunking_and_json_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            out_dir = os.path.join(tmp, 'vs_records')
            screens = {'chat_room': np.full((1600, 900, 3), 2, dtype=np.uint8)}
            drv = _DummyVSDriver(screens)
            drv.state = 'chat_room'

            def match_fn(screen, tpl, scan_area):
                if tpl == 'chat_input_box.png':
                    return (280, 1290)
                if tpl == 'send_msg_btn.png':
                    return (810, 1290)
                return None

            events = []
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=normalize_vs_config({'enabled': True}),
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(lambda _c: ([], [])),
                sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 24, 12, 5, tzinfo=JST),
                user_id='alt1',
                notify_fn=events.append,
            )

            # Seed Monday & Tuesday into week_2026-12-21/daily_below_threshold.json
            week_dir = os.path.join(out_dir, 'week_2026-12-21')
            os.makedirs(week_dir, exist_ok=True)
            with open(os.path.join(week_dir, 'daily_below_threshold.json'), 'w', encoding='utf-8') as f:
                json.dump({
                    'week': '2026-12-21',
                    'threshold': 7200000,
                    'days': {
                        '1': {
                            'weekday_en': 'Monday', 'weekday_zh': '星期一',
                            'members': [
                                {'name': '玩家A', 'score': 6500000, 'score_fmt': '6.50M'},
                                {'name': '玩家B', 'score': 4120000, 'score_fmt': '4.12M'},
                            ],
                        },
                        '2': {
                            'weekday_en': 'Tuesday', 'weekday_zh': '星期二',
                            'members': [
                                {'name': '玩家B', 'score': 5000000, 'score_fmt': '5.00M'},
                                {'name': '玩家D', 'score': 3000000, 'score_fmt': '3.00M'},
                            ],
                        },
                    },
                }, f, ensure_ascii=False)

            # Wednesday summary runs with 玩家A (7,198,500 -> 7.199M), 玩家B (6,500,000 -> 6.50M), 玩家C (850,000 -> 0.85M)
            slot_wed = {
                'slot_key': 'daily:2026-12-24',
                'is_test': False,
                'week': '2026-12-21',
                'target_weekday': 3,
                'target_date': '2026-12-23',
                'stages': {'daily': {'status': 'done', 'count': 1, 'captured_at': '2026-12-24T12:00:00+09:00'}},
                'parsed_rows': {
                    'daily': [
                        {'name': '玩家C', 'score': 850000.0, 'score_str': '850,000'},
                        {'name': '玩家A', 'score': 7198500.0, 'score_str': '7,198,500'},
                        {'name': '玩家B', 'score': 6500000.0, 'score_str': '6,500,000'},
                    ],
                },
                'text_messages': {'daily_summary_sent': False, 'daily_merged_summary_sent': False},
            }
            root_s = {'version': 1, 'active_slot': slot_wed, 'completed_slots': {}}
            task._send_stage_summary(root_s, slot_wed, 'daily')

            self.assertEqual(
                drv.texts,
                [
                    'VS daily (Wednesday) Summary (< 7.2M, 3 members):\n'
                    '- 玩家A: 7.199M\n'
                    '- 玩家B: 6.50M\n'
                    '- 玩家C: 0.85M',
                    'VS Weekly Merged (< 7.2M, Mon-Wed, 4 members):\n'
                    '- 玩家B: Mon(4.12M), Tue(5M), Wed(6.5M)\n'
                    '- 玩家A: Mon(6.5M), Wed(7.199M)\n'
                    '- 玩家D: Tue(3M)\n'
                    '- 玩家C: Wed(0.85M)',
                ],
            )
            self.assertEqual(
                events,
                ['[AltBot: alt1] VS daily (Wednesday) summary sent: 3 member(s) < 7.2M (week-to-date: 4 unique)'],
            )

            # Verify weekly_ranking.json and contribute_ranking.json support multiple snapshots ("5" and "6")
            for wd_num, target_d in ((5, '2026-12-25'), (6, '2026-12-26')):
                s_snap = {
                    'slot_key': f'snap:{wd_num}',
                    'is_test': False,
                    'week': '2026-12-21',
                    'target_weekday': wd_num,
                    'target_date': target_d,
                    'stages': {
                        'weekly': {'status': 'done', 'count': 1, 'captured_at': '2026-12-26T10:50:00+09:00'},
                        'contribute': {'status': 'done', 'count': 1, 'captured_at': '2026-12-26T10:51:00+09:00'},
                    },
                    'parsed_rows': {
                        'weekly': [{'rank': 1, 'name': f'Top_{wd_num}', 'score': 35_421_800.0, 'score_str': '35,421,800'}],
                        'contribute': [{'rank': 1, 'name': f'Contrib_{wd_num}', 'score': 120_000.0, 'score_str': '120,000'}],
                    },
                    'text_messages': {'weekly_summary_sent': False, 'contribute_summary_sent': False},
                }
                task._send_stage_summary({'version': 1, 'active_slot': s_snap, 'completed_slots': {}}, s_snap, 'weekly')
                task._send_stage_summary({'version': 1, 'active_slot': s_snap, 'completed_slots': {}}, s_snap, 'contribute')

            with open(os.path.join(week_dir, 'weekly_ranking.json'), 'r', encoding='utf-8') as f:
                w_data = json.load(f)
            self.assertEqual(sorted(w_data['snapshots'].keys()), ['5', '6'])
            self.assertEqual(w_data['snapshots']['5']['members'][0]['score_fmt'], '35.42M')

            with open(os.path.join(week_dir, 'contribute_ranking.json'), 'r', encoding='utf-8') as f:
                c_data = json.load(f)
            self.assertEqual(sorted(c_data['snapshots'].keys()), ['5', '6'])
            self.assertEqual(c_data['snapshots']['6']['members'][0], {'rank': 1, 'name': 'Contrib_6', 'score': 120000})
            # Contribute chat summary still omits score
            self.assertIn('Alliance contribute Top 30 Summary:\n1: Contrib_6', drv.texts)
            # Weekly chat summary includes rounded score
            self.assertIn('VS weekly Top 30 (end of Saturday) Summary:\n1: Top_6 35.42M', drv.texts)

    def test_extract_daily_rows_merges_split_name_and_rescans_zero_score(self):
        class _Res:
            def __init__(self, boxes, txts):
                self.boxes = boxes
                self.txts = txts
                self.scores = [0.99] * len(txts)

        class _FakeOCR:
            def _run_ocr(self, cropped):
                h, w = cropped.shape[:2]
                # Full DAILY_LIST_AREA scan (900x850): 'D pra' split into 'pra' + 'D', and 'JK Kang' missing '0'
                if w >= 800:
                    return _Res(
                        boxes=[
                            _box(315, 603 - 355, 380, 644 - 355),
                            _box(299, 612 - 355, 322, 635 - 355),
                            _box(697, 630 - 355, 843, 664 - 355),
                            _box(294, 653 - 355, 651, 689 - 355),
                            _box(293, 1076 - 355, 417, 1117 - 355),
                            _box(294, 1124 - 355, 654, 1166 - 355),
                        ],
                        txts=[
                            'pra',
                            'D',
                            '4,597,750',
                            '[DGET] Alliance',
                            'JK Kang',
                            '[DGET] Alliance',
                        ],
                    )
                # Tight right-side score cell crop (180x100) detects single-digit '0'
                return _Res(boxes=[_box(120, 30, 150, 65)], txts=['0'])

        img = np.zeros((1600, 900, 3), dtype=np.uint8)
        rows = VSRecordsTask._extract_daily_rows(img, _FakeOCR())
        self.assertEqual(
            rows,
            [
                ('D pra', 4597750.0, '4,597,750'),
                ('JK Kang', 0.0, '0'),
            ],
        )

    def test_w4_ocr_items_uses_extract_items_and_chat_title_single_ocr(self):
        from tasks.vs_records_task import CHAT_TITLE_AREA
        calls = []

        class _ExtractItemsOCR:
            def extract_items(self, image, scan_area=None):
                calls.append(scan_area)
                return [
                    ('Records', [220, 90, 320, 120], 0.95),
                    ('VS', [140, 88, 200, 120], 0.98),
                ]

        img = np.zeros((1600, 900, 3), dtype=np.uint8)
        items = VSRecordsTask._ocr_items_for_engine(img, CHAT_TITLE_AREA, _ExtractItemsOCR())
        # Sorted by (y1, x1): VS (y1=88) before Records (y1=90)
        self.assertEqual(
            items,
            [
                ([140, 88, 200, 120], 'VS', 0.98),
                ([220, 90, 320, 120], 'Records', 0.95),
            ],
        )
        self.assertEqual(calls, [CHAT_TITLE_AREA])

        # _chat_title_matches runs OCR only ONCE even when split across tokens (exact substring fails, joined matches)
        calls.clear()
        with tempfile.TemporaryDirectory() as tmp:
            task = VSRecordsTask(
                driver=_DummyVSDriver({'s': img}),
                vs_cfg=normalize_vs_config({'enabled': True, 'chat_name': 'VS Records'}),
                assets_dir=tmp,
                vs_output_dir=tmp,
                state_path=os.path.join(tmp, 'state.json'),
                matcher=_StubMatcher(lambda *a: None),
                ocr_engine=_ExtractItemsOCR(),
                sleep_fn=lambda _s: False,
            )
            matched, raw_txts = task._chat_title_matches(img, 'VS Records')
            self.assertTrue(matched)
            self.assertEqual(raw_txts, ['VS', 'Records'])
            self.assertEqual(len(calls), 1)

    def test_w4_png_ocr_cache_pop_invalidation_and_daily_zero_score_lazy_load(self):
        from tasks.vs_records_task import DAILY_LIST_AREA, WEEKLY_LIST_AREA
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, 'out')
            os.makedirs(out_dir, exist_ok=True)
            img = np.zeros((1600, 900, 3), dtype=np.uint8)
            png_path = os.path.join(out_dir, 'daily_mon_01.png')
            cv2.imwrite(png_path, img)

            ocr_calls = []

            class _CountingOCR:
                def extract_items(self, image, scan_area=None):
                    ocr_calls.append(scan_area)
                    # Tight single-row score cell crop returns '0'
                    if scan_area is not None and scan_area[0] >= 680:
                        return [('0', [740, scan_area[1] + 20, 770, scan_area[1] + 55], 0.99)]
                    return [
                        ('Alpha', [300, 500, 420, 535], 0.99),
                        ('5,000,000', [700, 520, 830, 555], 0.99),
                    ]

            task = VSRecordsTask(
                driver=_DummyVSDriver({'s': img}),
                vs_cfg=normalize_vs_config({'enabled': True, 'alliance_score_max': 7_200_000}),
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=os.path.join(tmp, 'state.json'),
                matcher=_StubMatcher(lambda *a: None),
                ocr_engine=_CountingOCR(),
                sleep_fn=lambda _s: False,
            )
            cached_items = [
                ([300, 500, 420, 535], 'Alpha', 0.99),
                ([700, 520, 830, 555], '5,000,000', 0.99),
                ([300, 720, 420, 755], 'ZeroUser', 0.99),
            ]
            task._cache_put_ocr_items(png_path, DAILY_LIST_AREA, cached_items)

            slot_state = {
                'stages': {'daily': {'status': 'done', 'count': 1}},
                'images': [{'index': 1, 'stage': 'daily', 'path': png_path, 'sent': False}],
                'parsed_rows': {},
                'text_messages': {},
            }
            root_state = {'version': 1, 'active_slot': slot_state, 'completed_slots': {}}

            read_calls = []
            orig_read = task._read_image_file

            def spy_read(p):
                read_calls.append(p)
                return orig_read(p)

            task._read_image_file = spy_read
            to_upload = task._filter_and_parse_stage_images(
                root_state, slot_state, 'daily', list(slot_state['images'])
            )
            self.assertEqual(len(to_upload), 1)
            # ZeroUser triggered lazy _read_image_file + single-row rescan, NOT full-list OCR
            self.assertEqual(read_calls, [png_path])
            self.assertEqual(len(ocr_calls), 1)
            self.assertGreaterEqual(ocr_calls[0][0], 680)
            self.assertEqual(
                slot_state['parsed_rows']['daily'],
                [
                    {'name': 'Alpha', 'score': 5000000.0, 'score_str': '5,000,000'},
                    {'name': 'ZeroUser', 'score': 0.0, 'score_str': '0'},
                ],
            )
            # Entry was popped on consume
            self.assertIsNone(task._cache_pop_ocr_items(png_path, DAILY_LIST_AREA))

            # Cache invalidates when ocr_engine changes or file is modified
            task._cache_put_ocr_items(png_path, DAILY_LIST_AREA, cached_items)
            task.ocr_engine = _CountingOCR()
            self.assertIsNone(task._cache_pop_ocr_items(png_path, DAILY_LIST_AREA))

            task._cache_put_ocr_items(png_path, DAILY_LIST_AREA, cached_items)
            # Stage-scoped reset preserves other stage cache entries
            weekly_path = os.path.join(out_dir, 'weekly_mon_01.png')
            cv2.imwrite(weekly_path, img)
            task._cache_put_ocr_items(weekly_path, WEEKLY_LIST_AREA, [])
            task._reset_stage_partial_captures(slot_state, 'daily')
            self.assertIsNone(task._cache_pop_ocr_items(png_path, DAILY_LIST_AREA))
            self.assertEqual(task._cache_pop_ocr_items(weekly_path, WEEKLY_LIST_AREA), [])

    def test_w4_data_has_pending_uploads_eliminates_duplicate_state_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'vs_state.json')
            store = VSRecordsStateStore(state_path)
            store.save({
                'version': 1,
                'active_slot': {
                    'slot_key': '2026-01-01_daily',
                    'started_at': '2026-01-01T12:00:00+09:00',
                    'stages': {'daily': {'status': 'done', 'count': 1}},
                    'images': [{'index': 1, 'stage': 'daily', 'path': 'a.png', 'sent': True}],
                    'text_messages': {
                        'daily_start_sent': True,
                        'daily_finish_sent': True,
                        'daily_summary_sent': True,
                        'daily_merged_summary_sent': True,
                    },
                },
                'completed_slots': {},
            })
            load_count = [0]
            orig_load = store.load

            def spy_load():
                load_count[0] += 1
                return orig_load()

            store.load = spy_load
            pruned = store.prune_old_slots(
                max_age_days=30,
                now_jst=datetime(2026, 4, 1, 12, 0, tzinfo=JST),
            )
            self.assertEqual(pruned, 1)
            self.assertEqual(load_count[0], 1)

    def test_filter_and_parse_retry_after_failed_upload_keeps_unsent_images(self):
        """Regression: if upload fails after OCR parses rows into state, retry must not skip unsent images as duplicates."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, 'vs_records')
            os.makedirs(out_dir, exist_ok=True)
            state_path = os.path.join(tmp, 'vs_state.json')

            d1 = os.path.join(out_dir, 'daily_mon_01.png')
            d2_dup = os.path.join(out_dir, 'daily_mon_02.png')
            d3 = os.path.join(out_dir, 'daily_mon_03.png')
            for idx, p in enumerate((d1, d2_dup, d3), start=1):
                img = np.full((1600, 900, 3), idx * 30, dtype=np.uint8)
                cv2.imwrite(p, img)

            ocr_calls = [0]

            def boxes_fn(img):
                ocr_calls[0] += 1
                val = int(img[0, 0, 0])
                if val in (30, 60):  # d1 and d2_dup have the same player
                    return (
                        [_box(150, 60, 320, 95), _box(540, 60, 700, 95)],
                        ['PlayerA', '3,191,250'],
                    )
                if val == 90:  # d3 has a distinct player
                    return (
                        [_box(150, 60, 320, 95), _box(540, 60, 700, 95)],
                        ['PlayerB', '1,719,508'],
                    )
                return ([], [])

            cfg = normalize_vs_config({'enabled': True, 'alliance_score_max': 7_200_000})
            task = VSRecordsTask(
                driver=_DummyVSDriver({'init': np.zeros((1600, 900, 3), dtype=np.uint8)}),
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(lambda _img, _name, _th: None),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 29, 12, 4, tzinfo=JST),
                user_id='alt1',
            )
            store = VSRecordsStateStore(state_path)
            root_s = store.load()
            slot_s = {
                'slot_key': 'daily:2026-12-29',
                'slot_name': 'daily',
                'is_test': False,
                'slot_weekday': 2,
                'target_weekday': 1,
                'week': '2026-12-28',
                'stages': {'daily': {'status': 'done', 'count': 3}},
                'images': [
                    {'index': 1, 'stage': 'daily', 'path': d1, 'sent': False, 'sent_at': None},
                    {'index': 2, 'stage': 'daily', 'path': d2_dup, 'sent': False, 'sent_at': None},
                    {'index': 3, 'stage': 'daily', 'path': d3, 'sent': False, 'sent_at': None},
                ],
                'parsed_rows': {},
                'text_messages': {'capture_start_sent': True},
            }
            root_s['active_slot'] = slot_s
            store.save(root_s)

            # Attempt 1: d1 and d3 are kept for upload, d2_dup is skipped as duplicate
            first_pass = task._filter_and_parse_stage_images(root_s, slot_s, 'daily', list(slot_s['images']))
            self.assertEqual([img['path'] for img in first_pass], [d1, d3])
            self.assertTrue(slot_s['images'][0].get('parsed'))
            self.assertTrue(slot_s['images'][1].get('skipped_duplicate'))
            self.assertTrue(slot_s['images'][1].get('sent'))
            self.assertTrue(slot_s['images'][2].get('parsed'))
            self.assertEqual(len(slot_s['parsed_rows']['daily']), 2)
            calls_after_first = ocr_calls[0]

            # Attempt 2 (retry after failed upload): reload persisted state and filter remaining unsent images
            reloaded_root = store.load()
            reloaded_slot = reloaded_root['active_slot']
            unsent = [img for img in reloaded_slot['images'] if not img.get('sent')]
            self.assertEqual([img['path'] for img in unsent], [d1, d3])

            retry_pass = task._filter_and_parse_stage_images(reloaded_root, reloaded_slot, 'daily', unsent)
            self.assertEqual([img['path'] for img in retry_pass], [d1, d3])
            self.assertFalse(any(img.get('skipped_duplicate') for img in retry_pass))
            self.assertFalse(any(img.get('sent') for img in retry_pass))
            # Already-parsed images should not trigger redundant OCR on retry
            self.assertEqual(ocr_calls[0], calls_after_first)


class TestVSSafeYieldAndPhaseProtection(unittest.TestCase):
    def _make_upload_env(self, tmp):
        out_dir = os.path.join(tmp, 'vs_records')
        os.makedirs(out_dir, exist_ok=True)
        screens = {
            name: np.full((1600, 900, 3), idx, dtype=np.uint8)
            for idx, name in enumerate([
                'world', 'chat_list', 'chat_room', 'chat_drawer', 'album_grid', 'album_confirm',
            ], start=1)
        }

        def on_tap(drv, pt):
            if drv.state == 'world' and pt == (400, 1500):
                drv.state = 'chat_list'
            elif drv.state == 'chat_list' and pt == (550, 720):
                drv.state = 'chat_room'
            elif drv.state == 'chat_room' and pt == (795, 1290):
                drv.state = 'chat_drawer'
            elif drv.state == 'chat_drawer' and pt == (140, 1440):
                drv.state = 'album_grid'
            elif drv.state == 'album_grid' and pt in ((110, 1143), (337, 1143), (564, 1143)):
                drv.state = 'album_confirm'
            elif drv.state == 'album_confirm' and pt == (600, 890):
                drv.state = 'chat_room'
            elif drv.state == 'chat_room' and pt == (60, 1500):
                drv.state = 'world'

        def match_fn(screen, tpl, scan_area):
            code = int(screen[0, 0, 0])
            if code == 1 and tpl == 'base_btn.png':
                return (830, 1520)
            if code == 3 and tpl == 'chat_plus_btn.png':
                return (795, 1290)
            if code == 3 and tpl == 'chat_input_box.png':
                return (280, 1290)
            if code == 3 and tpl == 'send_msg_btn.png':
                return (810, 1290)
            if code == 3 and tpl == 'go_back_btn.png':
                return (60, 1500)
            if code == 4 and tpl == 'chat_album_btn.png':
                return (140, 1440)
            if code == 6 and tpl == 'chat_send_confirm_btn.png':
                return (600, 890)
            return None

        def boxes_fn(cropped):
            code = int(cropped[0, 0, 0])
            if code == 2:
                if cropped.shape[0] > 200:
                    return [_box(350, 470, 550, 530)], ['VS Records']
                return [_box(620, 40, 740, 80)], ['私聊']
            if code == 3:
                return [_box(350, 20, 550, 60)], ['VS Records']
            return [], []

        return out_dir, screens, on_tap, match_fn, boxes_fn

    def test_vs_run_ignores_supervisor_stop_during_capture_and_yields_before_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, screens, on_tap, match_fn, boxes_fn = self._make_upload_env(tmp)
            state_path = os.path.join(tmp, 'vs_state.json')
            cfg = normalize_vs_config({'enabled': True})
            drv = _DummyVSDriver(screens, on_tap=on_tap)

            sup_stop = [False]
            phases = []
            captured_stages = []

            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 27, 10, 51, tzinfo=JST),
                supervisor_stop_fn=lambda: sup_stop[0],
                phase_cb=phases.append,
            )

            def fake_stage(stage_name, root_state, slot_state, cutoff_dt):
                # Trigger supervisor stop during the VERY FIRST capture stage!
                if stage_name == 'daily':
                    sup_stop[0] = True
                captured_stages.append((stage_name, phases[-1] if phases else None))
                p = os.path.join(out_dir, f'{stage_name}_01.png')
                cv2.imwrite(p, np.zeros((20, 20, 3), dtype=np.uint8))
                slot_state['stages'][stage_name] = {
                    'status': 'done',
                    'count': 1,
                    'captured_at': '2026-12-27T10:52:00+09:00',
                }
                slot_state['images'].append({
                    'stage': stage_name,
                    'path': p,
                    'sent': False,
                })
                task._persist_slot(root_state, slot_state)

            sun_slot = resolve_due_vs_slot(datetime(2026, 12, 27, 10, 51, tzinfo=JST), cfg)
            with (
                mock.patch.object(task, '_capture_daily_stage', side_effect=lambda r, s, c: fake_stage('daily', r, s, c)),
                mock.patch.object(task, '_capture_weekly_stage', side_effect=lambda r, s, c: fake_stage('weekly', r, s, c)),
                mock.patch.object(task, '_capture_contribute_stage', side_effect=lambda r, s, c: fake_stage('contribute', r, s, c)),
                mock.patch.object(task, '_capture_contribute_unqualified_stage', side_effect=lambda r, s, c: fake_stage('contribute_unqualified', r, s, c)),
                mock.patch.object(task, '_return_to_world_map', side_effect=lambda **_kw: captured_stages.append(('world_map', phases[-1] if phases else None))) as mock_wmap,
            ):
                res = task.run(sun_slot)

            # All 4 capture stages completed under phase='vs_capture', followed by phase=None before Gate A
            self.assertEqual(
                [st for st in captured_stages if st[0] != 'world_map'],
                [
                    ('daily', 'vs_capture'),
                    ('weekly', 'vs_capture'),
                    ('contribute', 'vs_capture'),
                    ('contribute_unqualified', 'vs_capture'),
                ],
            )
            self.assertEqual(phases, ['vs_capture', None])
            self.assertGreaterEqual(mock_wmap.call_count, 1)
            self.assertEqual(res['status'], 'yielded_before_upload')
            self.assertTrue(res['yielded'])
            self.assertEqual(res['images_captured'], 4)
            self.assertEqual(res['images_sent'], 0)
            self.assertEqual(drv.pushed, [])  # Never pushed or uploaded to album!

            store = VSRecordsStateStore(state_path)
            saved = store.load()
            self.assertIsNotNone(saved['active_slot'])
            self.assertEqual(saved['completed_slots'], {})
            self.assertTrue(store.has_pending_uploads())
            self.assertEqual(len(saved['active_slot']['images']), 4)
            self.assertTrue(all(not img['sent'] for img in saved['active_slot']['images']))

    def test_vs_run_and_flush_yield_mid_upload_preserving_remaining_pending_uploads(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, screens, on_tap, match_fn, boxes_fn = self._make_upload_env(tmp)
            state_path = os.path.join(tmp, 'vs_state.json')
            cfg = normalize_vs_config({'enabled': True})
            drv = _DummyVSDriver(screens, on_tap=on_tap)

            sup_stop = [False]
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 22, 12, 1, tzinfo=JST),
                supervisor_stop_fn=lambda: sup_stop[0],
            )

            # Flip supervisor_stop after the 1st image's chat_album_send_btn tap inside upload
            orig_on_tap = drv.on_tap
            send_count = [0]

            def flip_after_first_send(d, pt):
                orig_on_tap(d, pt)
                if pt == (600, 890):
                    send_count[0] += 1
                    if send_count[0] == 1:
                        sup_stop[0] = True

            drv.on_tap = flip_after_first_send

            def fake_daily_2imgs(root_state, slot_state, cutoff_dt):
                for idx in (1, 2):
                    p = os.path.join(out_dir, f'daily_{idx:02d}.png')
                    cv2.imwrite(p, np.zeros((20, 20, 3), dtype=np.uint8))
                    slot_state['images'].append({'stage': 'daily', 'path': p, 'sent': False})
                slot_state['stages']['daily'] = {
                    'status': 'done',
                    'count': 2,
                    'captured_at': '2026-12-22T12:01:00+09:00',
                }
                task._persist_slot(root_state, slot_state)

            daily_slot = resolve_due_vs_slot(datetime(2026, 12, 22, 12, 1, tzinfo=JST), cfg)
            with mock.patch.object(task, '_capture_daily_stage', side_effect=fake_daily_2imgs):
                res1 = task.run(daily_slot)

            self.assertEqual(res1['status'], 'yielded_during_upload')
            self.assertTrue(res1['yielded'])
            self.assertEqual(res1['images_captured'], 2)
            self.assertEqual(res1['images_sent'], 1)

            store = VSRecordsStateStore(state_path)
            saved1 = store.load()
            self.assertIsNotNone(saved1['active_slot'])
            self.assertEqual(saved1['completed_slots'], {})
            self.assertEqual([img['sent'] for img in saved1['active_slot']['images']], [True, False])
            self.assertTrue(store.has_pending_uploads())

            # Next cycle calls flush_pending_uploads with stop still signaled BEFORE upload -> yields immediately
            res_flush_yield = task.flush_pending_uploads(supervisor_stop_fn=lambda: True)
            self.assertEqual(res_flush_yield['status'], 'yielded_during_upload')
            self.assertTrue(res_flush_yield['yielded'])
            self.assertEqual(res_flush_yield['images_sent'], 0)
            self.assertTrue(store.has_pending_uploads())

            # Next cycle with stop cleared finishes remaining upload and completes slot
            res_flush_done = task.flush_pending_uploads(supervisor_stop_fn=lambda: False)
            self.assertEqual(res_flush_done['status'], 'uploaded_resume')
            self.assertEqual(res_flush_done['images_sent'], 1)
            saved2 = store.load()
            self.assertIsNone(saved2['active_slot'])
            self.assertIn(daily_slot['slot_key'], saved2['completed_slots'])
            self.assertFalse(store.has_pending_uploads())


class TestSunContributeUnqualified(unittest.TestCase):
    def _make_contribute_env(self, tmp, *, all_reached=False):
        out_dir = os.path.join(tmp, 'vs_records')
        names = [
            'world', 'alliance_menu', 'rank_power', 'rank_contrib_daily',
            'contrib_bottom', 'contrib_top',
            'chat_list', 'chat_room', 'chat_drawer', 'album_grid', 'album_confirm',
        ]
        screens = {
            name: np.full((1600, 900, 3), idx, dtype=np.uint8)
            for idx, name in enumerate(names, start=1)
        }
        screens['contrib_top'][400:520, 200:450] = 210

        def on_tap(drv, pt):
            if drv.state == 'world' and pt == (720, 1480):
                drv.state = 'alliance_menu'
            elif drv.state == 'world' and pt == (400, 1500):
                drv.state = 'chat_list'
            elif drv.state == 'alliance_menu' and pt == (450, 980):
                drv.state = 'rank_power'
            elif drv.state == 'rank_power' and pt == (740, 180):
                drv.state = 'rank_contrib_daily'
            elif drv.state == 'rank_contrib_daily' and pt == (410, 220):
                drv.state = 'contrib_bottom'
            elif drv.state in ('contrib_bottom', 'contrib_top') and pt == (60, 1500):
                drv.state = 'world'
            elif drv.state == 'chat_list' and pt == (550, 720):
                drv.state = 'chat_room'
            elif drv.state == 'chat_room' and pt == (795, 1290):
                drv.state = 'chat_drawer'
            elif drv.state == 'chat_drawer' and pt == (140, 1440):
                drv.state = 'album_grid'
            elif drv.state == 'album_grid' and pt in ((110, 1143), (337, 1143)):
                drv.state = 'album_confirm'
            elif drv.state == 'album_confirm' and pt == (600, 890):
                drv.state = 'chat_room'
            elif drv.state == 'chat_room' and pt == (60, 1500):
                drv.state = 'world'

        def on_swipe(drv, sw):
            _, y1, _, y2 = sw
            if y2 < y1 and drv.state == 'contrib_bottom':
                drv.state = 'contrib_bottom'
            elif y2 > y1 and drv.state == 'contrib_bottom':
                drv.state = 'contrib_top'

        def match_fn(screen, tpl, scan_area):
            code = int(screen[0, 0, 0])
            if code == 1 and tpl == 'base_btn.png':
                return (830, 1520)
            if code == 1 and tpl == 'alliance_entry.png':
                return (720, 1480)
            if code in (5, 6, 8) and tpl == 'go_back_btn.png':
                return (60, 1500)
            if code == 8 and tpl == 'chat_plus_btn.png':
                return (795, 1290)
            if code == 8 and tpl == 'chat_input_box.png':
                return (280, 1290)
            if code == 8 and tpl == 'send_msg_btn.png':
                return (815, 1290)
            if code == 9 and tpl == 'chat_album_btn.png':
                return (140, 1440)
            if code == 11 and tpl == 'chat_send_confirm_btn.png':
                return (600, 890)
            return None

        def boxes_fn(cropped):
            h, w = cropped.shape[:2]
            code = int(cropped[0, 0, 0])
            if code == 2:
                return [_box(350, 260, 470, 300)], ['实力排行']
            if code == 3:
                return [_box(700, 160, 780, 200)], ['捐献']
            if code == 4:
                return [_box(370, 200, 450, 240)], ['每周']
            if code == 5:
                # Tight right-side cell crop for single-digit '0' fallback rescan
                if w <= 220 and h <= 120:
                    return [_box(60, 20, 90, 50)], ['0']
                if all_reached:
                    return (
                        [
                            _box(70, 80, 120, 120), _box(290, 80, 330, 120), _box(350, 80, 520, 120), _box(720, 80, 830, 120),
                            _box(70, 220, 120, 260), _box(290, 220, 330, 260), _box(350, 220, 520, 260), _box(720, 220, 830, 260),
                        ],
                        ['88', 'R3', 'ActiveA', '45000', '89', 'R3', 'ActiveB', '40000'],
                    )
                # Bottom page: rank 88 (12000), rank 89 (4600), rank 90 (missing '0' caught by rescan!)
                return (
                    [
                        _box(70, 80, 120, 120), _box(290, 80, 330, 120), _box(350, 80, 520, 120), _box(720, 80, 830, 120),
                        _box(70, 220, 120, 260), _box(290, 220, 330, 260), _box(350, 220, 520, 260), _box(720, 220, 830, 260),
                        _box(70, 360, 120, 400), _box(290, 360, 330, 400), _box(350, 360, 520, 400),
                    ],
                    [
                        '88', 'R2', 'ExampleC', '12000',
                        '89', 'R1', 'Olivia小小明', '4600',
                        '90', 'R1', 'ZeroGuy',
                    ],
                )
            if code == 6:
                # Top transition page: rank 85 >= 40K (stops scroll), rank 86 < 40K, rank 88 overlaps bottom page
                return (
                    [
                        _box(70, 80, 120, 120), _box(290, 80, 330, 120), _box(350, 80, 520, 120), _box(720, 80, 830, 120),
                        _box(70, 220, 120, 260), _box(290, 220, 330, 260), _box(350, 220, 520, 260), _box(720, 220, 830, 260),
                        _box(70, 360, 120, 400), _box(290, 360, 330, 400), _box(350, 360, 520, 400), _box(720, 360, 830, 400),
                    ],
                    [
                        '85', 'R3', 'QualifiedTop', '42000',
                        '86', 'R3', 'ExampleA', '38500',
                        '88', 'R2', 'ExampleC', '12000',
                    ],
                )
            if code == 7:
                if h <= 120:
                    return [_box(300, 30, 380, 70)], ['私聊']
                return [_box(350, 480, 550, 520)], ['VS Records']
            if code == 8:
                return [_box(250, 40, 450, 80)], ['VS Records']
            return [], []

        return out_dir, screens, on_tap, on_swipe, match_fn, boxes_fn

    def test_sun_contribute_unqualified_full_flow_json_chat_and_notifications(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, screens, on_tap, on_swipe, match_fn, boxes_fn = self._make_contribute_env(tmp)
            state_path = os.path.join(tmp, 'vs_state.json')
            cfg = normalize_vs_config({'enabled': True, 'contribute_score_min': 40_000})
            drv = _DummyVSDriver(screens, on_tap=on_tap, on_swipe=on_swipe)
            notifications = []
            now_dt = datetime(2026, 12, 27, 21, 0, 18, tzinfo=JST)
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: now_dt,
                notify_fn=notifications.append,
            )

            slot = resolve_due_vs_slot(now_dt, cfg, forced_slot='contribute_unqualified')
            self.assertEqual(slot['slot_name'], 'contribute_unqualified')
            res = task.run(slot)

            self.assertEqual(res['status'], 'completed')
            self.assertEqual(res['target_weekday'], 7)
            self.assertEqual(res['images_captured'], 2)
            self.assertEqual(res['images_sent'], 2)
            self.assertFalse(res['contribute_unqualified_all_reached'])
            self.assertEqual(res['contribute_unqualified_below_count'], 4)
            self.assertEqual(res['contribute_threshold_label'], '40K')

            week_dir = os.path.join(out_dir, 'week_2026-12-21')
            self.assertTrue(os.path.isfile(os.path.join(week_dir, 'weekly_contribute_unqualified_01.png')))
            self.assertTrue(os.path.isfile(os.path.join(week_dir, 'weekly_contribute_unqualified_02.png')))

            json_path = os.path.join(week_dir, 'weekly_contribute_unqualified.json')
            self.assertTrue(os.path.isfile(json_path))
            with open(json_path, 'r', encoding='utf-8') as f:
                saved_json = json.load(f)
            self.assertEqual(saved_json['week'], '2026-12-21')
            self.assertEqual(saved_json['threshold'], 40000)
            self.assertEqual(saved_json['count'], 4)
            self.assertEqual(
                saved_json['members'],
                [
                    {'rank': 86, 'name': 'R3 ExampleA', 'score': 38500},
                    {'rank': 88, 'name': 'R2 ExampleC', 'score': 12000},
                    {'rank': 89, 'name': 'R1 Olivia小小明', 'score': 4600},
                    {'rank': 90, 'name': 'R1 ZeroGuy', 'score': 0},
                ],
            )

            # In-game VS Records chat texts: pre-capture, finish, summary (R1/R2/R3 prefix, NO #rank)
            self.assertEqual(
                drv.texts[0],
                'Starting Alliance contribute unqualified (< 40K) records capture',
            )
            self.assertEqual(
                drv.texts[1],
                'Finished sending alliance contribute unqualified (< 40K) screenshots (2/2), captured time 2026-12-27 21:00:18 JST',
            )
            self.assertEqual(
                drv.texts[2],
                '\n'.join([
                    'Alliance contribute unqualified (< 40K, 4 members) Summary:',
                    '- R3 ExampleA: 38,500',
                    '- R2 ExampleC: 12,000',
                    '- R1 Olivia小小明: 4,600',
                    '- R1 ZeroGuy: 0',
                ]),
            )

            # Telegram notifications sequence
            self.assertEqual(
                notifications,
                [
                    '[AltBot: alt1] Starting Alliance contribute unqualified (< 40K) capture...',
                    '[AltBot: alt1] Alliance contribute unqualified (< 40K) capture complete (2 image(s))',
                    '[AltBot: alt1] Sending Alliance contribute unqualified (< 40K) screenshots to VS Records (2 image(s))...',
                    '[AltBot: alt1] Alliance contribute unqualified (< 40K) screenshots sent -> VS Records (2/2 image(s))',
                    '[AltBot: alt1] Alliance contribute unqualified (< 40K) summary sent: 4 member(s) < 40K',
                ],
            )

    def test_sun_contribute_all_reached_skips_upload_and_writes_empty_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, screens, on_tap, on_swipe, match_fn, boxes_fn = self._make_contribute_env(
                tmp, all_reached=True
            )
            state_path = os.path.join(tmp, 'vs_state.json')
            cfg = normalize_vs_config({'enabled': True, 'contribute_score_min': 40_000})
            drv = _DummyVSDriver(screens, on_tap=on_tap, on_swipe=on_swipe)
            notifications = []
            now_dt = datetime(2026, 12, 27, 21, 0, 18, tzinfo=JST)
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: now_dt,
                notify_fn=notifications.append,
            )

            slot = resolve_due_vs_slot(now_dt, cfg, forced_slot='contribute_unqualified')
            res = task.run(slot)

            self.assertEqual(res['status'], 'completed')
            self.assertEqual(res['images_captured'], 0)
            self.assertEqual(res['images_sent'], 0)
            self.assertTrue(res['contribute_unqualified_all_reached'])
            self.assertEqual(res['contribute_unqualified_below_count'], 0)
            self.assertEqual(drv.pushed, [])

            json_path = os.path.join(out_dir, 'week_2026-12-21', 'weekly_contribute_unqualified.json')
            with open(json_path, 'r', encoding='utf-8') as f:
                saved_json = json.load(f)
            self.assertEqual(saved_json['count'], 0)
            self.assertEqual(saved_json['members'], [])

            self.assertEqual(
                drv.texts,
                [
                    'Starting Alliance contribute unqualified (< 40K) records capture',
                    'Alliance contribute weekly: All members reached 40K!',
                ],
            )
            self.assertEqual(
                notifications,
                [
                    '[AltBot: alt1] Starting Alliance contribute unqualified (< 40K) capture...',
                    '[AltBot: alt1] Alliance contribute weekly: All members reached 40K!',
                ],
            )

    def test_manual_contribute_slot_runs_top_and_unqualified_reusing_screen(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, screens, on_tap, on_swipe, match_fn, boxes_fn = self._make_contribute_env(tmp)
            state_path = os.path.join(tmp, 'vs_state.json')
            cfg = normalize_vs_config({
                'enabled': True,
                'contribute_top_rank': 2,
                'contribute_score_min': 40_000,
            })

            # Add a Top-2 page when first opening 每周; swiping down transitions to contrib_bottom
            screens['contrib_rank_top'] = np.full((1600, 900, 3), 12, dtype=np.uint8)
            screens['contrib_rank_top'][300:360, 150:350] = 180

            def on_tap_both(drv, pt):
                if drv.state == 'rank_contrib_daily' and pt == (410, 220):
                    drv.state = 'contrib_rank_top'
                    return
                if drv.state == 'contrib_rank_top' and pt == (60, 1500):
                    drv.state = 'world'
                    return
                on_tap(drv, pt)

            def on_swipe_both(drv, sw):
                _, y1, _, y2 = sw
                if y2 < y1 and drv.state == 'contrib_rank_top':
                    drv.state = 'contrib_bottom'
                    return
                on_swipe(drv, sw)

            def match_fn_both(screen, tpl, scan_area):
                if int(screen[0, 0, 0]) == 12 and tpl == 'go_back_btn.png':
                    return (60, 1500)
                return match_fn(screen, tpl, scan_area)

            def boxes_fn_both(cropped):
                if int(cropped[0, 0, 0]) == 12:
                    return (
                        [
                            _box(70, 80, 120, 120), _box(290, 80, 330, 120), _box(350, 80, 520, 120), _box(720, 80, 830, 120),
                            _box(70, 220, 120, 260), _box(290, 220, 330, 260), _box(350, 220, 520, 260), _box(720, 220, 830, 260),
                        ],
                        ['1', 'R3', 'TopOne', '109900', '2', 'R4', 'TopTwo', '98000'],
                    )
                return boxes_fn(cropped)

            drv = _DummyVSDriver(screens, on_tap=on_tap_both, on_swipe=on_swipe_both)
            now_dt = datetime(2026, 12, 27, 12, 30, 0, tzinfo=JST)
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn_both),
                ocr_engine=_StubOCR(boxes_fn_both),
                sleep_fn=lambda _s: False,
                now_fn=lambda: now_dt,
            )

            slot = resolve_due_vs_slot(now_dt, cfg, forced_slot='contribute')
            res = task.run(slot)

            self.assertEqual(res['status'], 'completed')
            self.assertEqual(res['counts'], {'contribute': 1, 'contribute_unqualified': 2})
            self.assertEqual(res['images_sent'], 3)
            # Alliance entry tapped only ONCE (screen reused for contribute_unqualified)
            self.assertEqual(drv.taps.count((720, 1480)), 1)

            week_dir = os.path.join(out_dir, 'week_2026-12-21')
            self.assertTrue(os.path.isfile(os.path.join(week_dir, 'weekly_contribute_sun_01.png')))
            self.assertTrue(os.path.isfile(os.path.join(week_dir, 'weekly_contribute_unqualified_01.png')))
            self.assertTrue(os.path.isfile(os.path.join(week_dir, 'weekly_contribute_unqualified_02.png')))

            with open(os.path.join(week_dir, 'contribute_ranking.json'), 'r', encoding='utf-8') as f:
                top_json = json.load(f)
            self.assertEqual(top_json['snapshots']['7']['weekday_en'], 'Sunday')
            self.assertEqual(top_json['snapshots']['7']['weekday_zh'], '星期日')
            self.assertEqual(
                [m['name'] for m in top_json['snapshots']['7']['members']],
                ['R3 TopOne', 'R4 TopTwo'],
            )

            with open(os.path.join(week_dir, 'weekly_contribute_unqualified.json'), 'r', encoding='utf-8') as f:
                unq_json = json.load(f)
            self.assertEqual(unq_json['count'], 4)

            self.assertEqual(
                drv.texts[0],
                'Starting Alliance contribute Top 2 + unqualified (< 40K) records capture',
            )
            self.assertIn('Alliance contribute Top 2 Summary:\n1: R3 TopOne\n2: R4 TopTwo', drv.texts)
            self.assertIn(
                'Alliance contribute unqualified (< 40K, 4 members) Summary:\n'
                '- R3 ExampleA: 38,500\n'
                '- R2 ExampleC: 12,000\n'
                '- R1 Olivia小小明: 4,600\n'
                '- R1 ZeroGuy: 0',
                drv.texts,
            )

    def test_contribute_error_notice_says_contribution_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, screens, on_tap, on_swipe, match_fn, boxes_fn = self._make_contribute_env(tmp)
            state_path = os.path.join(tmp, 'vs_state.json')
            cfg = normalize_vs_config({'enabled': True})
            drv = _DummyVSDriver(screens, on_tap=on_tap, on_swipe=on_swipe)
            now_dt = datetime(2026, 12, 27, 12, 55, 0, tzinfo=JST)
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: now_dt,
                will_retry_on_error=True,
            )
            slot = resolve_due_vs_slot(now_dt, cfg, forced_slot='contribute', is_test=True)
            with mock.patch.object(
                task,
                '_capture_contribute_stage',
                side_effect=VSRecordsError("OCR target not found: '实力排行'"),
            ):
                with self.assertRaises(VSRecordsError):
                    task.run(slot)
            self.assertIn('[TEST] Contribution records error, will retry shortly.', drv.texts)

            # Also verify non-retry plain error notice on contribute_unqualified failure during sun_close
            drv2 = _DummyVSDriver(screens, on_tap=on_tap, on_swipe=on_swipe)
            task2 = VSRecordsTask(
                driver=drv2,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=os.path.join(tmp, 'out2'),
                state_path=os.path.join(tmp, 'vs_state2.json'),
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn),
                sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 27, 10, 52, 0, tzinfo=JST),
                will_retry_on_error=False,
            )
            sun_slot = resolve_due_vs_slot(datetime(2026, 12, 27, 10, 52, 0, tzinfo=JST), cfg)
            with (
                mock.patch.object(task2, '_capture_daily_stage'),
                mock.patch.object(task2, '_capture_weekly_stage'),
                mock.patch.object(task2, '_capture_contribute_stage'),
                mock.patch.object(
                    task2,
                    '_capture_contribute_unqualified_stage',
                    side_effect=VSRecordsError('scroll error'),
                ),
            ):
                with self.assertRaises(VSRecordsError):
                    task2.run(sun_slot)
            self.assertIn('Contribution records error.', drv2.texts)

    def test_open_weekly_contribute_scrolls_alliance_menu_when_power_rank_hidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, screens, on_tap, on_swipe, match_fn, boxes_fn = self._make_contribute_env(tmp)
            screens['alliance_menu_scrolled'] = np.full((1600, 900, 3), 13, dtype=np.uint8)
            state_path = os.path.join(tmp, 'vs_state.json')
            cfg = normalize_vs_config({'enabled': True})

            def on_tap_scroll(drv, pt):
                if drv.state == 'alliance_menu_scrolled' and pt == (450, 980):
                    drv.state = 'rank_power'
                    return
                on_tap(drv, pt)

            def on_swipe_scroll(drv, sw):
                _, y1, _, y2 = sw
                if drv.state == 'alliance_menu' and y2 < y1:
                    drv.state = 'alliance_menu_scrolled'
                    return
                on_swipe(drv, sw)

            def boxes_fn_scroll(cropped):
                code = int(cropped[0, 0, 0])
                if code == 2:
                    # Initial alliance menu has no '实力排行' visible yet
                    return [_box(200, 200, 360, 240)], ['同盟科技']
                if code == 13:
                    # Revealed after scrolling down
                    return [_box(350, 260, 470, 300)], ['实力排行']
                return boxes_fn(cropped)

            drv = _DummyVSDriver(screens, on_tap=on_tap_scroll, on_swipe=on_swipe_scroll)
            task = VSRecordsTask(
                driver=drv,
                vs_cfg=cfg,
                assets_dir=tmp,
                vs_output_dir=out_dir,
                state_path=state_path,
                matcher=_StubMatcher(match_fn),
                ocr_engine=_StubOCR(boxes_fn_scroll),
                sleep_fn=lambda _s: False,
                now_fn=lambda: datetime(2026, 12, 27, 13, 0, tzinfo=JST),
            )
            task._open_weekly_contribute_ranking(cutoff_dt=None)
            self.assertEqual(drv.state, 'contrib_bottom')
            self.assertIn((300, 1120, 300, 760), drv.swipes)
            self.assertTrue(task._on_weekly_contribute_screen)

    def test_contrib_badge_rescan_recovers_missing_r1_to_r5_and_normalizes_space(self):
        img = np.zeros((1600, 900, 3), dtype=np.uint8)
        precomputed_top = [
            ([80, 420, 120, 460], '4', 1.0),
            ([284, 415, 326, 445], 'R4', 1.0),
            ([335, 415, 450, 450], 'ψ魔靈Ψ', 1.0),
            ([715, 415, 825, 445], '71700', 1.0),
            ([80, 580, 120, 620], '5', 1.0),
            ([338, 575, 505, 610], '随心Mitsui', 1.0),
            ([715, 575, 825, 608], '69850', 1.0),
        ]

        class _BadgeOCR:
            def __init__(self, badge_text):
                self.badge_text = badge_text
                self.calls = 0

            def extract_items(self, image, scan_area=None):
                self.calls += 1
                return [(self.badge_text, [10, 10, 50, 40], 1.0)]

        badge_ocr = _BadgeOCR('R4')
        top_rows = VSRecordsTask._extract_ranked_rows(
            img=None,
            list_area=(0, 260, 900, 1220),
            ocr_engine=badge_ocr,
            precomputed_items=precomputed_top,
            img_loader=lambda: img,
            rescan_contrib_badge=True,
        )
        self.assertEqual(
            [(r, n, s) for r, n, s, _sr in top_rows],
            [(4, 'R4 ψ魔靈Ψ', 71700.0), (5, 'R4 随心Mitsui', 69850.0)],
        )
        self.assertEqual(badge_ocr.calls, 1)  # Only rescanned row 5 (row 4 already had R4)

        precomputed_unq = [
            ([80, 420, 120, 460], '88', 1.0),
            ([338, 415, 480, 450], 'Imstew2k', 1.0),
            ([715, 415, 825, 445], '7300', 1.0),
        ]
        badge_ocr_r1 = _BadgeOCR('R1')
        unq_rows = VSRecordsTask._extract_contribute_unqualified_rows(
            img=None,
            ocr_engine=badge_ocr_r1,
            precomputed_items=precomputed_unq,
            img_loader=lambda: img,
        )
        self.assertEqual(
            [(r, n, s) for r, n, s, _sr in unq_rows],
            [(88, 'R1 Imstew2k', 7300.0)],
        )
        self.assertEqual(badge_ocr_r1.calls, 1)

    def test_fuzzy_dedupe_handles_special_glyphs_and_protects_distinct_similar_names(self):
        # Same rank -> duplicate even with special-glyph OCR wobble
        self.assertTrue(
            VSRecordsTask._is_duplicate_member_row(
                {'rank': 83, 'name': 'R3 øつきはなę', 'score': 26350.0},
                'R3 ａつきはなę',
                26350.0,
                83,
            )
        )
        # Missing rank + same non-zero score + Latin lookalike wobble -> duplicate
        self.assertTrue(
            VSRecordsTask._is_duplicate_member_row(
                {'rank': 88, 'name': 'R1 Imstew2k', 'score': 7300.0},
                'Imctow2k',
                7300.0,
                None,
            )
        )
        # VS daily (no rank) + same score + 1-char special-glyph wobble -> duplicate
        self.assertTrue(
            VSRecordsTask._is_duplicate_member_row(
                {'name': 'øつきはなę', 'score': 3_250_000.0},
                'ａつきはなę',
                3_250_000.0,
                None,
            )
        )
        # Distinct zero-score accounts with similar names MUST NOT be merged
        self.assertFalse(
            VSRecordsTask._is_duplicate_member_row(
                {'name': 'R4 Olivia小明', 'score': 0.0},
                'R1 Olivia小小明',
                0.0,
                None,
            )
        )
        self.assertFalse(
            VSRecordsTask._is_duplicate_member_row(
                {'name': 'Imstew2k', 'score': 0.0},
                'notstew2k',
                0.0,
                None,
            )
        )
        # Different known ranks with same score MUST NOT be merged
        self.assertFalse(
            VSRecordsTask._is_duplicate_member_row(
                {'rank': 65, 'name': 'R3 wyn3', 'score': 38000.0},
                'R3 NOTcabbage',
                38000.0,
                66,
            )
        )

    def test_shifted_right_name_rescan_recovers_dropped_leading_prefix(self):
        img = np.zeros((1600, 900, 3), dtype=np.uint8)
        loaded_count = {'n': 0}

        def _loader():
            loaded_count['n'] += 1
            return img

        class _NameRescanOCR:
            def __init__(self):
                self.calls = 0

            def extract_items(self, image, scan_area=None):
                self.calls += 1
                # Tight padded name strip (~88px tall, center_y ~ 44)
                return [('D pra', [18, 26, 117, 62], 1.0)]

        # Daily: 'pra' at x1=319 triggers tight-crop rescan -> 'D pra'; 'KAC4NG' at x1=295 does not
        precomputed_daily = [
            ([319, 447, 379, 485], 'pra', 1.0),
            ([700, 471, 844, 507], '2,140,750', 1.0),
            ([295, 495, 653, 534], '[DGET] Alliance', 0.99),
            ([295, 606, 418, 636], 'KAC4NG', 1.0),
            ([698, 628, 844, 664], '1,380,000', 1.0),
            ([295, 653, 651, 689], '[DGET] Alliance', 0.99),
        ]
        ocr_daily = _NameRescanOCR()
        daily_rows = VSRecordsTask._extract_daily_rows(
            img=None,
            ocr_engine=ocr_daily,
            precomputed_items=precomputed_daily,
            img_loader=_loader,
        )
        self.assertEqual(
            daily_rows,
            [
                ('D pra', 2140750.0, '2,140,750'),
                ('KAC4NG', 1380000.0, '1,380,000'),
            ],
        )
        self.assertEqual(ocr_daily.calls, 1)
        self.assertEqual(loaded_count['n'], 1)

        # Weekly ranked: same shifted-right rescan works on WEEKLY_LIST_AREA
        precomputed_weekly = [
            ([77, 460, 159, 519], '25', 1.0),
            ([319, 447, 379, 485], 'pra', 1.0),
            ([700, 471, 844, 507], '21,407,500', 1.0),
            ([77, 618, 161, 677], '26', 1.0),
            ([295, 606, 418, 636], 'KAC4NG', 1.0),
            ([698, 628, 844, 664], '13,800,000', 1.0),
        ]
        ocr_weekly = _NameRescanOCR()
        weekly_rows = VSRecordsTask._extract_ranked_rows(
            img=None,
            list_area=(0, 270, 900, 1215),
            ocr_engine=ocr_weekly,
            precomputed_items=precomputed_weekly,
            img_loader=lambda: img,
            rescan_contrib_badge=False,
        )
        self.assertEqual(
            [(r, n, s) for r, n, s, _sr in weekly_rows],
            [(25, 'D pra', 21407500.0), (26, 'KAC4NG', 13800000.0)],
        )
        self.assertEqual(ocr_weekly.calls, 1)


if __name__ == '__main__':
    unittest.main()
