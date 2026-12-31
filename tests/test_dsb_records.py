# -*- coding: utf-8 -*-
"""Unit and offline OCR regression tests for DSB Records (tasks/dsb_records_task.py)."""
import csv
from datetime import datetime, timedelta
import json
import os
import tempfile
import threading
import types
import unittest

import cv2
import numpy as np

import alt_main
from core.alt_schedule import (
    collapse_merged_entries,
    format_alt_stats_report_pure,
    is_vs_schedule_entry,
    merge_scheduled_entries,
    skip_next_alt_cycle_pure,
)
from core.atomic_io import PROTECTED_BUSY_PHASES
from core.cancel import TaskKilled
from tasks.dsb_records_task import (
    DSB_EMAIL_CATEGORY_AREA,
    DSB_EMAIL_LIST_AREA,
    DSB_MAIL_TIMESTAMP_AREA,
    DSB_RESULTS_LIST_AREA,
    DSBRecordsError,
    DSBRecordsStateStore,
    DSBRecordsTask,
    build_dsb_slot_instances_around,
    build_forced_dsb_slot,
    cleanup_old_dsb_records,
    compute_next_dsb_entries,
    is_in_dsb_gather_guard,
    normalize_dsb_config,
    parse_mail_timestamp,
    resolve_due_dsb_slot,
    strip_alliance_tag,
    validate_result_mail_timestamp,
    write_dsb_csv_atomic,
)
from tasks.vs_records_task import (
    JST,
    VSRecordsError,
    compute_next_vs_entries,
    normalize_vs_config,
)
from vision.ocr import OCREngine


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(REPO_ROOT, 'assets')
ASSETS_TMP_DIR = os.path.join(ASSETS_DIR, 'tmp')


def _read_img(path: str) -> np.ndarray:
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert img is not None, f'Failed to decode image: {path}'
    return img


class TestDSBConfigAndHelpers(unittest.TestCase):
    def test_protected_busy_phase_includes_dsb_capture(self):
        self.assertIn('dsb_capture', PROTECTED_BUSY_PHASES)

    def test_normalize_dsb_config_defaults_and_overrides(self):
        cfg = normalize_dsb_config({'enabled': True})
        self.assertTrue(cfg['enabled'])
        self.assertEqual(cfg['schedule']['members']['weekdays'], [4])
        self.assertEqual(cfg['schedule']['members']['time'], '12:00')
        self.assertEqual(cfg['schedule']['members']['teams'], ['A', 'B'])
        self.assertEqual(cfg['schedule']['fri_results']['weekdays'], [5])
        self.assertEqual(cfg['schedule']['fri_results']['time'], '20:30')
        self.assertEqual(cfg['schedule']['fri_results']['teams'], ['A'])
        self.assertEqual(cfg['schedule']['sat_results']['weekdays'], [6])
        self.assertEqual(cfg['schedule']['sat_results']['time'], '10:30')
        self.assertEqual(cfg['schedule']['sat_results']['teams'], ['B'])

        # Custom time and swapped teams using single 'team' key
        custom = normalize_dsb_config({
            'enabled': True,
            'max_age_days': None,
            'schedule': {
                'fri_results': {'time': '21:15', 'team': 'B'},
                'sat_results': {'time': '09:45', 'teams': ['A']},
            },
        })
        self.assertIsNone(custom['max_age_days'])
        self.assertEqual(custom['schedule']['fri_results']['time'], '21:15')
        self.assertEqual(custom['schedule']['fri_results']['teams'], ['B'])
        self.assertEqual(custom['schedule']['sat_results']['time'], '09:45')
        self.assertEqual(custom['schedule']['sat_results']['teams'], ['A'])

    def test_strip_alliance_tag_edge_cases(self):
        self.assertEqual(strip_alliance_tag('[DGET]Kryvial'), 'Kryvial')
        self.assertEqual(strip_alliance_tag('[DGET] Volare XIX'), 'Volare XIX')
        self.assertEqual(strip_alliance_tag('【TEST】Player'), 'Player')
        self.assertEqual(strip_alliance_tag('[DGET]ψ魔靈Ψ'), 'ψ魔靈Ψ')
        self.assertEqual(strip_alliance_tag('[DGET]V A N 亗'), 'V A N 亗')
        self.assertEqual(strip_alliance_tag('NoTag[JP]'), 'NoTag[JP]')
        self.assertEqual(strip_alliance_tag('[ONLYTAG]'), '[ONLYTAG]')
        self.assertEqual(strip_alliance_tag(''), '')

    def test_validate_result_mail_timestamp_window_and_cross_team_guard(self):
        # Friday 20:30 JST slot; mail timestamp at 19:30:05 (e.g. UTC+8 clock 1h behind) -> valid
        fri_slot_start = datetime(2026, 12, 25, 20, 30, 0, tzinfo=JST)
        ok, reason = validate_result_mail_timestamp(
            '2026-12-25 19:30:05',
            fri_slot_start,
            lookback_hours=4.0,
            lookahead_hours=24.0,
        )
        self.assertTrue(ok, reason)

        # Saturday 10:30 JST slot; Friday mail (14h earlier) -> rejected by lookback window AND prev_mail_ts
        sat_slot_start = datetime(2026, 12, 26, 10, 30, 0, tzinfo=JST)
        ok2, reason2 = validate_result_mail_timestamp(
            '2026-12-25 19:30:05',
            sat_slot_start,
            lookback_hours=4.0,
            lookahead_hours=24.0,
            prev_mail_ts_str='2026-12-25 19:30:05',
        )
        self.assertFalse(ok2)
        self.assertIn('before_slot_window', reason2)

        # Even if lookback were huge (20h), monotonic prev_mail_ts_str still blocks Friday mail
        ok3, reason3 = validate_result_mail_timestamp(
            '2026-12-25 19:30:05',
            sat_slot_start,
            lookback_hours=20.0,
            lookahead_hours=24.0,
            prev_mail_ts_str='2026-12-25 19:30:05',
        )
        self.assertFalse(ok3)
        self.assertIn('not_newer_than_prev', reason3)

        # Saturday 09:30:05 mail (real screenshot timestamp!) -> accepted for Sat 10:30 slot
        ok4, reason4 = validate_result_mail_timestamp(
            '2026-12-26 09:30:05',
            sat_slot_start,
            lookback_hours=4.0,
            lookahead_hours=24.0,
            prev_mail_ts_str='2026-12-25 19:30:05',
        )
        self.assertTrue(ok4, reason4)

        # Last week's mail -> rejected
        ok5, _ = validate_result_mail_timestamp(
            '2026-12-19 09:30:05',
            sat_slot_start,
        )
        self.assertFalse(ok5)

    def test_write_dsb_csv_atomic_utf8_sig(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'teamA_results.csv')
            rows = [
                {'rank': 1, 'name': 'Kryvial', 'score': 3363755},
                {'rank': 2, 'name': 'ψ魔靈Ψ', 'score': 3235767},
            ]
            write_dsb_csv_atomic(csv_path, ['rank', 'name', 'score'], rows)
            with open(csv_path, 'rb') as fb:
                raw = fb.read()
            self.assertTrue(raw.startswith(b'\xef\xbb\xbf'))
            self.assertNotIn(b'\r\n', raw)
            with open(csv_path, 'r', encoding='utf-8-sig', newline='') as f:
                parsed = list(csv.DictReader(f))
            self.assertEqual(parsed, [
                {'rank': '1', 'name': 'Kryvial', 'score': '3363755'},
                {'rank': '2', 'name': 'ψ魔靈Ψ', 'score': '3235767'},
            ])


class TestDSBScheduleMergingAndGuard(unittest.TestCase):
    def test_thu_1200_merges_with_vs_daily_into_single_pinned_slot(self):
        # Wednesday 2026-12-23 15:00 JST -> next 28h includes Thu 2026-12-24 12:00 JST
        now_jst = datetime(2026, 12, 23, 15, 0, 0, tzinfo=JST)
        vs_cfg = normalize_vs_config({'enabled': True})
        dsb_cfg = normalize_dsb_config({'enabled': True})

        vs_entries = compute_next_vs_entries(now_jst, vs_cfg, horizon_hours=28.0)
        dsb_entries = compute_next_dsb_entries(now_jst, dsb_cfg, horizon_hours=28.0)
        self.assertEqual(len(vs_entries), 1)
        self.assertEqual(len(dsb_entries), 1)
        self.assertEqual(vs_entries[0]['ts'], dsb_entries[0]['ts'])

        merged = merge_scheduled_entries(
            [],
            vs_entries + dsb_entries,
            now_epoch=now_jst.timestamp(),
            merge_gap_seconds=1.0,
        )
        collapsed = collapse_merged_entries(merged, merge_gap_seconds=900.0, pin_tie_window=0.0)
        self.assertEqual(len(collapsed), 1)
        self.assertTrue(collapsed[0]['pin'])
        self.assertEqual(collapsed[0]['reason'], 'VS daily + DSB members')
        self.assertTrue(is_vs_schedule_entry(collapsed[0]))

    def test_skip_next_alt_cycle_blocks_dsb_slot_and_preserves_after_skipping_gather(self):
        with tempfile.TemporaryDirectory() as tmp:
            next_run_path = os.path.join(tmp, '.next_run')
            now_jst = datetime(2026, 12, 25, 19, 0, 0, tzinfo=JST)
            fri_ts = datetime(2026, 12, 25, 20, 30, 0, tzinfo=JST).timestamp()
            cfg = types.SimpleNamespace(
                BASE_DIR=tmp,
                ALT_LOG_DIR=tmp,
                ALT_NEXT_RUN_PATH=next_run_path,
                ACCOUNTS=[{
                    'user_id': 'alt1',
                    'mode': 'alt',
                    'interval_hours': 5,
                    'dsb_records': {'enabled': True},
                }],
            )
            # Case 1: Next slot is DSB -> blocked
            with open(next_run_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'run_at': fri_ts,
                    'merge_gap_seconds': 900.0,
                    'scheduled_entries': [{'ts': fri_ts, 'reason': 'DSB fri_results', 'pin': True}],
                }, f)
            res = skip_next_alt_cycle_pure(cfg=cfg, now_epoch=now_jst.timestamp(), next_run_path=next_run_path)
            self.assertEqual(res['status'], 'blocked_vs')
            self.assertIn('DSB slot', res['message'])

            # Case 2: Only a Gather slot in queue -> skipping it synthesizes fallback + DSB fri_results
            gather_ts = (now_jst + timedelta(minutes=20)).timestamp()
            with open(next_run_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'run_at': gather_ts,
                    'merge_gap_seconds': 900.0,
                    'scheduled_entries': [{'ts': gather_ts, 'reason': 'Gather', 'pin': False}],
                }, f)
            res2 = skip_next_alt_cycle_pure(cfg=cfg, now_epoch=now_jst.timestamp(), next_run_path=next_run_path)
            self.assertEqual(res2['status'], 'skipped')
            self.assertEqual(res2['next_entry']['reason'], 'DSB fri_results')
            self.assertEqual(res2['next_entry']['ts'], fri_ts)

    def test_gather_guard_and_cleanup(self):
        dsb_cfg = normalize_dsb_config({'enabled': True, 'guard_minutes': 15})
        now_jst = datetime(2026, 12, 25, 20, 20, 0, tzinfo=JST)
        guarded = is_in_dsb_gather_guard(now_jst, dsb_cfg)
        self.assertIsNotNone(guarded)
        self.assertEqual(guarded['slot_name'], 'fri_results')

        with tempfile.TemporaryDirectory() as tmp:
            old_dir = os.path.join(tmp, 'week_2026-01-05')
            os.makedirs(old_dir, exist_ok=True)
            old_file = os.path.join(old_dir, 'teamA_results.csv')
            with open(old_file, 'w', encoding='utf-8') as f:
                f.write('rank,name,score\n')
            old_mtime = 1_700_000_000.0
            os.utime(old_file, (old_mtime, old_mtime))
            # max_age_days=None skips cleanup
            self.assertEqual(cleanup_old_dsb_records(tmp, max_age_days=None, now=old_mtime + 100 * 86400), 0)
            self.assertTrue(os.path.exists(old_file))
            # max_age_days=90 removes old file and empty week dir
            self.assertEqual(cleanup_old_dsb_records(tmp, max_age_days=90, now=old_mtime + 100 * 86400), 1)
            self.assertFalse(os.path.exists(old_dir))


class TestDSBResultsOCROfflineAndRecovery(unittest.TestCase):
    def test_templates_copied_to_assets(self):
        for name in ('email_entry.png', 'special_event_entry.png'):
            p = os.path.join(ASSETS_DIR, name)
            self.assertTrue(os.path.isfile(p), f'Missing template {p}')
            img = _read_img(p)
            self.assertGreater(img.shape[0], 20)
            self.assertGreater(img.shape[1], 20)

    def test_real_screenshots_mail_navigation_and_results_ocr(self):
        required = (
            'email_list.png',
            'MuMu-20261226-234516-373.png',
            'MuMu-20261226-234541-204.png',
            'MuMu-20261226-234545-282.png',
        )
        for name in required:
            if not os.path.isfile(os.path.join(ASSETS_TMP_DIR, name)):
                self.skipTest(f'Reference screenshot not found: {name}')

        ocr = OCREngine.shared()

        # 1) email_list.png -> hits 活動
        img_cat = _read_img(os.path.join(ASSETS_TMP_DIR, 'email_list.png'))
        cat_items = alt_main.VSRecordsTask._ocr_items_for_engine(img_cat, DSB_EMAIL_CATEGORY_AREA, ocr)
        act_pt = DSBRecordsTask._match_activity_category(cat_items)
        self.assertIsNotNone(act_pt)
        self.assertTrue(160 <= act_pt[0] <= 500 and 480 <= act_pt[1] <= 600)

        # 2) MuMu-20261226-234516-373.png -> hits 「沙漠風暴」戰鬥結果！ (not 成就獎勵)
        img_list = _read_img(os.path.join(ASSETS_TMP_DIR, 'MuMu-20261226-234516-373.png'))
        list_items = alt_main.VSRecordsTask._ocr_items_for_engine(img_list, DSB_EMAIL_LIST_AREA, ocr)
        mail_pt = DSBRecordsTask._match_result_mail_row(list_items)
        self.assertIsNotNone(mail_pt)
        self.assertTrue(550 <= mail_pt[1] <= 640, f'Expected battle result row y~595, got {mail_pt}')

        # 3) MuMu-20261226-234541-204.png -> timestamp 2026-12-26 09:30:05
        img_detail = _read_img(os.path.join(ASSETS_TMP_DIR, 'MuMu-20261226-234541-204.png'))
        ts_items = alt_main.VSRecordsTask._ocr_items_for_engine(img_detail, DSB_MAIL_TIMESTAMP_AREA, ocr)
        ts_str = ' '.join(t for _, t, _ in ts_items)
        parsed_dt = parse_mail_timestamp(ts_str)
        self.assertIsNotNone(parsed_dt)
        self.assertEqual(parsed_dt.strftime('%Y-%m-%d %H:%M:%S'), '2026-12-26 09:30:05')

        # 4) MuMu-20261226-234545-282.png -> 7 consecutive rows 1..7 with [DGET] stripped
        img_board = _read_img(os.path.join(ASSETS_TMP_DIR, 'MuMu-20261226-234545-282.png'))
        rows = DSBRecordsTask.parse_results_page(img_board, ocr_engine=ocr, is_first_page=True)
        self.assertEqual([r['rank'] for r in rows], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(rows[0]['name'], 'Kryvial')
        self.assertEqual(rows[0]['score'], 3363755)
        self.assertEqual(rows[1]['score'], 3235767)
        self.assertEqual(rows[2]['score'], 3010677)
        self.assertEqual(rows[3]['score'], 2914580)
        self.assertEqual(rows[4]['name'], 'JNSH')
        self.assertEqual(rows[4]['score'], 2714417)
        self.assertEqual(rows[5]['name'], 'Volare XIX')
        self.assertEqual(rows[5]['score'], 2461792)
        self.assertEqual(rows[6]['name'], 'Jintomang')
        self.assertEqual(rows[6]['score'], 2407360)
        for r in rows:
            self.assertFalse(r['name'].startswith('[DGET]'))

    def test_layer3_rank_recovery_missing_medals_and_page2_top_overlap_not_clipped(self):
        # Simulate page 1 where ranks 1,2,3 and 6 are all missing from OCR
        p1_items = [
            ([383, 383, 514, 431], '個人積分', 0.99),
            ([353, 465, 580, 495], '[DGET]Kryvial', 0.99),
            ([355, 505, 480, 530], '3363755', 0.99),
            ([353, 596, 580, 626], '[DGET]ψ魔靈Ψ', 0.99),
            ([355, 636, 480, 661], '3235767', 0.99),
            ([353, 727, 600, 757], '[DGET]Riverblue柄', 0.99),
            ([355, 767, 480, 792], '3010677', 0.99),
            ([85, 870, 115, 905], '4', 0.99),
            ([353, 858, 580, 888], '[DGET]V A N 亗', 0.99),
            ([355, 898, 480, 923], '2914580', 0.99),
            ([85, 1001, 115, 1036], '5', 0.99),
            ([353, 989, 520, 1019], '[DGET]JNSH', 0.99),
            ([355, 1029, 480, 1054], '2714417', 0.99),
            # Rank 6 missing!
            ([353, 1120, 610, 1150], '[DGET]Volare XIX', 0.99),
            ([355, 1160, 480, 1185], '2461792', 0.99),
            ([85, 1263, 115, 1298], '7', 0.99),
            ([353, 1251, 610, 1281], '[DGET]Jintomang', 0.99),
            ([355, 1291, 480, 1316], '2407360', 0.99),
        ]
        p1 = DSBRecordsTask.parse_results_page(None, ocr_items=p1_items, is_first_page=True)
        self.assertEqual([r['rank'] for r in p1], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([r['name'] for r in p1], [
            'Kryvial', 'ψ魔靈Ψ', 'Riverblue柄', 'V A N 亗', 'JNSH', 'Volare XIX', 'Jintomang',
        ])

        # Page 2: top overlap row sits at y=383..456 (within DSB_RESULTS_LIST_AREA y1=375),
        # with ranks 6 and 7 overlapping and 8, 9 new (and rank 7 missing on page 2)
        p2_items = [
            ([353, 383, 610, 413], '[DGET]Volare XIX', 0.99),
            ([355, 423, 480, 456], '2461792', 0.99),
            ([353, 514, 610, 544], '[DGET]Jintomang', 0.99),
            ([355, 554, 480, 587], '2407360', 0.99),
            ([85, 655, 115, 690], '8', 0.99),
            ([353, 645, 560, 675], '[DGET]AlphaEight', 0.99),
            ([355, 685, 480, 710], '2100000', 0.99),
            ([85, 786, 115, 821], '9', 0.99),
            ([353, 776, 560, 806], '[DGET]BetaNine', 0.99),
            ([355, 816, 480, 841], '1950000', 0.99),
        ]
        p2 = DSBRecordsTask.parse_results_page(
            None, ocr_items=p2_items, is_first_page=False, prev_rows=p1
        )
        self.assertEqual([r['rank'] for r in p2], [6, 7, 8, 9])

        merged = DSBRecordsTask.merge_results_pages([p1, p2])
        self.assertEqual([r['rank'] for r in merged], [1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(len(merged), 9)
        self.assertEqual(merged[7]['name'], 'AlphaEight')
        self.assertEqual(merged[8]['name'], 'BetaNine')


class _FakeDriver:
    def __init__(self, screens):
        self.screens = list(screens)
        self.idx = 0
        self.clicks = []
        self.swipes = []
        self.backs = 0

    def screenshot(self):
        if self.idx < len(self.screens):
            return self.screens[self.idx]
        return self.screens[-1]

    def tap(self, x, y, *a, **kw):
        self.clicks.append((x, y))
        if self.idx + 1 < len(self.screens):
            self.idx += 1

    def swipe(self, x1, y1, x2, y2, dur):
        self.swipes.append((x1, y1, x2, y2, dur))
        if self.idx + 1 < len(self.screens):
            self.idx += 1

    def press_back(self):
        self.backs += 1
        if self.idx + 1 < len(self.screens):
            self.idx += 1

    def close_app(self, pkg):
        return True


class _FakeMatcher:
    def find_template(self, screen, tpl_path, threshold=0.8, scan_area=None):
        tag = int(screen[0, 0, 0])
        base = os.path.basename(tpl_path)
        if base == 'base_btn.png' and tag in (0, 6):
            return (100, 100)
        if base == 'email_entry.png' and tag == 0:
            return (800, 1200)
        return None


class _FakeOCR:
    def extract_items(self, image, scan_area=None, min_score=0.0, debug=False):
        tag = int(image[0, 0, 0])
        if tag == 1:  # mail category
            return [('活動', [218, 517, 325, 581], 0.99)]
        if tag == 2:  # activity mail list
            return [
                ('「沙漠風暴」戰鬥結果！', [228, 576, 588, 619], 0.99),
                ('「沙漠風暴」成就獎勵！', [228, 760, 588, 800], 0.99),
            ]
        if tag == 3:  # mail detail top
            if scan_area == DSB_MAIL_TIMESTAMP_AREA:
                return [('2026-12-25 19:30:05', [323, 1362, 576, 1391], 0.99)]
            return [('「沙漠風暴」戰鬥結果！', [167, 76, 526, 122], 0.99)]
        if tag == 4:  # board page 1
            return [
                ('個人積分', [383, 383, 514, 431], 0.99),
                ('1', [85, 480, 115, 515], 0.99),
                ('[DGET]Kryvial', [353, 465, 580, 495], 0.99),
                ('3363755', [355, 505, 480, 530], 0.99),
                ('2', [85, 610, 115, 645], 0.99),
                ('[DGET]JNSH', [353, 596, 520, 626], 0.99),
                ('2714417', [355, 636, 480, 661], 0.99),
            ]
        if tag == 5:  # board page 2 (overlap rank 2 + new rank 3)
            return [
                ('2', [85, 400, 115, 435], 0.99),
                ('[DGET]JNSH', [353, 385, 520, 415], 0.99),
                ('2714417', [355, 425, 480, 450], 0.99),
                ('3', [85, 530, 115, 565], 0.99),
                ('[DGET]Volare XIX', [353, 516, 610, 546], 0.99),
                ('2461792', [355, 556, 480, 581], 0.99),
            ]
        return []


def _tagged_frame(tag: int) -> np.ndarray:
    img = np.zeros((1600, 900, 3), dtype=np.uint8)
    img[:, :, 0] = tag
    img[:, :, 1] = (tag * 37) % 255
    return img


class TestDSBEndToEndAndAltMainIntegration(unittest.TestCase):
    def test_dsb_results_task_end_to_end_and_state_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, 'dsb_records')
            state_path = os.path.join(tmp, 'dsb_records_state.json')
            # Screens: 0=home, 1=mail_cat, 2=activity_list, 3=detail_top, 4=board_p1, 5=board_p2, 5=board_p2(dup), 6=home
            screens = [
                _tagged_frame(0),
                _tagged_frame(1),
                _tagged_frame(2),
                _tagged_frame(3),
                _tagged_frame(4),
                _tagged_frame(5),
                _tagged_frame(5),
                _tagged_frame(6),
            ]
            drv = _FakeDriver(screens)
            now_jst = datetime(2026, 12, 25, 20, 30, 5, tzinfo=JST)
            dsb_cfg = normalize_dsb_config({'enabled': True})
            slot = resolve_due_dsb_slot(now_jst, dsb_cfg, state_store=DSBRecordsStateStore(state_path))
            self.assertIsNotNone(slot)
            self.assertEqual(slot['slot_name'], 'fri_results')
            self.assertEqual(slot['teams'], ['A'])

            task = DSBRecordsTask(
                driver=drv,
                dsb_cfg=dsb_cfg,
                assets_dir=ASSETS_DIR,
                dsb_output_dir=out_dir,
                state_path=state_path,
                matcher=_FakeMatcher(),
                ocr_engine=_FakeOCR(),
                sleep_fn=lambda _s: False,
                now_fn=lambda: now_jst,
            )
            res = task.run(slot)
            self.assertEqual(res['status'], 'completed')
            self.assertEqual(res['images_captured'], 2)
            self.assertEqual(res['rows_parsed'], 3)
            self.assertEqual(res['mail_timestamp'], '2026-12-25 19:30:05')

            week_dir = os.path.join(out_dir, 'week_2026-12-21')
            self.assertTrue(os.path.isfile(os.path.join(week_dir, 'teamA_results_01.png')))
            self.assertTrue(os.path.isfile(os.path.join(week_dir, 'teamA_results_02.png')))
            csv_path = os.path.join(week_dir, 'teamA_results.csv')
            self.assertTrue(os.path.isfile(csv_path))
            with open(csv_path, 'r', encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows, [
                {'rank': '1', 'name': 'Kryvial', 'score': '3363755'},
                {'rank': '2', 'name': 'JNSH', 'score': '2714417'},
                {'rank': '3', 'name': 'Volare XIX', 'score': '2461792'},
            ])

            # State store persists mail_timestamp and marks fri_results completed
            store = DSBRecordsStateStore(state_path)
            self.assertTrue(store.is_slot_completed('fri_results:2026-12-25'))
            self.assertEqual(
                store.get_latest_week_results_mail_timestamp('2026-12-21'),
                '2026-12-25 19:30:05',
            )

    def test_alt_main_execution_order_and_vs_error_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            order = []

            class _FakeLaunch:
                def __init__(self, *a, **kw):
                    pass

                def run(self):
                    return True

            class _FakeShield:
                def __init__(self, *a, **kw):
                    pass

                def run(self, *a, **kw):
                    order.append('shield')
                    return {'status': 'activated', 'duration_hours': 24}

            class _FailingVS:
                def __init__(self, *a, **kw):
                    pass

                def run(self, slot):
                    order.append('vs')
                    raise VSRecordsError('simulated VS UI failure')

            class _FakeDSB:
                def __init__(self, *a, **kw):
                    pass

                def run(self, slot):
                    order.append('dsb')
                    return {
                        'slot_name': slot['slot_name'],
                        'status': 'completed',
                        'is_test': False,
                        'images_captured': 2,
                        'rows_parsed': 15,
                        'teams': {'A': {'images': 2, 'rows': 15, 'csv': 'teamA_results.csv'}},
                    }

            class _FakeGather:
                def __init__(self, *a, **kw):
                    pass

                def run(self):
                    order.append('gather')
                    return True

            class _MinimalDriver:
                def screenshot(self):
                    return _tagged_frame(0)

                def tap(self, x, y, *a, **kw):
                    pass

                def swipe(self, *a):
                    pass

                def press_back(self):
                    pass

                def close_app(self, pkg):
                    return True

            cfg = types.SimpleNamespace(
                BASE_DIR=tmp,
                ASSETS_DIR=ASSETS_DIR,
                ALT_LOG_DIR=os.path.join(tmp, 'logs_alt'),
                ALT_DUMP_DIR=os.path.join(tmp, 'dumps_alt'),
                ALT_VS_OUTPUT_DIR=os.path.join(tmp, 'vs_records'),
                ALT_DSB_OUTPUT_DIR=os.path.join(tmp, 'dsb_records'),
                ACCOUNTS=[{
                    'user_id': 'alt1',
                    'mode': 'alt',
                    'gather_preference': {'squads': []},
                    'vs_records': {'enabled': True},
                    'dsb_records': {'enabled': True},
                    'auto_shield': {'enabled': False},
                }],
            )
            os.makedirs(cfg.ALT_LOG_DIR, exist_ok=True)
            os.makedirs(cfg.ALT_DUMP_DIR, exist_ok=True)
            reports = []
            now_thu = datetime(2026, 12, 24, 12, 0, 5, tzinfo=JST)

            class _NullMatcher:
                def find_template(self, *a, **kw):
                    return None

                def find_template_color(self, *a, **kw):
                    return None

            orig_launch = alt_main._launch_and_wait_ready
            orig_ret = alt_main._return_to_world_map
            orig_sleep = alt_main._interruptible_sleep
            try:
                alt_main._launch_and_wait_ready = lambda **kw: True
                alt_main._return_to_world_map = lambda **kw: True
                alt_main._interruptible_sleep = lambda _s, _ev=None: False

                alt_main.run_cycle(
                    driver=_MinimalDriver(),
                    cfg=cfg,
                    account=cfg.ACCOUNTS[0],
                    matcher=_NullMatcher(),
                    ocr_engine=_FakeOCR(),
                    now_fn=lambda: now_thu,
                    force_activate_shield=True,
                    shield_task_cls=_FakeShield,
                    run_vs_records_slot='daily',
                    vs_task_cls=_FailingVS,
                    run_dsb_records_slot='fri_results',
                    dsb_task_cls=_FakeDSB,
                    gather_task_cls=_FakeGather,
                    report_fn=reports.append,
                )
            finally:
                alt_main._launch_and_wait_ready = orig_launch
                alt_main._return_to_world_map = orig_ret
                alt_main._interruptible_sleep = orig_sleep

            # Shield -> VS (fails) -> DSB (still runs!)
            self.assertEqual(order, ['shield', 'vs', 'dsb'])
            self.assertTrue(any('DSB Records (fri_results): 15 rows (2 page(s))' in r for r in reports))

            # Verify /stats alt shows Last DSB Record
            stats_report = format_alt_stats_report_pure(
                cfg=cfg,
                now_epoch=now_thu.timestamp(),
                stats_path=os.path.join(cfg.ALT_LOG_DIR, 'alt_stats.json'),
                next_run_path=os.path.join(cfg.ALT_LOG_DIR, '.next_run'),
            )
            self.assertIn('Last DSB Record:', stats_report)
            self.assertIn('OK — fri_results', stats_report)


class TestDSBTelegramMainAndSupervisor(unittest.TestCase):
    def test_supervisor_dsb_flag_and_retry_args(self):
        import supervisor

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.run_dsb_records')
            with open(flag_path, 'w', encoding='utf-8') as f:
                json.dump({'slot': 'fri_results', 'test': True}, f)
            parsed = supervisor._consume_run_dsb_flag(flag_path)
            self.assertEqual(parsed, ('fri_results', True, None))
            self.assertFalse(os.path.exists(flag_path))

            # With optional teams list
            with open(flag_path, 'w', encoding='utf-8') as f:
                json.dump({'slot': 'signup', 'teams': ['A'], 'test': True}, f)
            parsed2 = supervisor._consume_run_dsb_flag(flag_path)
            self.assertEqual(parsed2, ('signup', True, ['A']))

        dsb_args, slot = supervisor._extract_dsb_launch_args(
            ['--share-location', '--run-dsb-records', 'signup', '--dsb-teams', 'A', '--dsb-test']
        )
        self.assertEqual(dsb_args, ['--run-dsb-records', 'signup', '--dsb-teams', 'A', '--dsb-test'])
        self.assertEqual(slot, 'signup')

        child = supervisor._ChildState(
            name='alt',
            script_path='alt_main.py',
            handles_reboot_codes=False,
            auto_start=False,
            backoff=1.0,
        )
        child.last_launch_args = ['--run-dsb-records', 'sat_results', '--dsb-test']
        child.error_retry_count = 1
        supervisor._prepare_alt_retry_args(child)
        self.assertEqual(child.next_launch_args, ['--run-dsb-records', 'sat_results', '--dsb-test'])

    def test_main_engine_dsb_records_is_oneshot_only_and_not_in_cycle(self):
        from core.engine import BotEngine, CYCLE_TASKS, TASK_MAP

        self.assertIn('dsb_records', TASK_MAP)
        self.assertNotIn('dsb_records', CYCLE_TASKS)

        eng = BotEngine.__new__(BotEngine)
        eng.driver = _FakeDriver([_tagged_frame(0)])
        eng.user_id = 'player1'
        eng.matcher = _FakeMatcher()
        eng.ocr_engine = _FakeOCR()
        eng.kill_event = threading.Event()
        eng._config_lock = threading.Lock()
        eng._rally_preference = []
        eng._dig_strategy = 'check_and_tap'
        eng._notifier = None
        eng._photo_notifier = None
        eng._image_notifier = None
        eng.current_task = None
        eng._now_jst = lambda: datetime(2026, 12, 25, 20, 30, 5, tzinfo=JST)
        eng._reset_frozen_watchdog = lambda: None
        notices = []
        eng._notify = notices.append

        class _StubDSBTask:
            def __init__(self):
                self.cfg = normalize_dsb_config({'enabled': True})
                self.received_slot = None

            def run(self, slot):
                self.received_slot = slot
                return {
                    'slot_name': slot['slot_name'],
                    'status': 'completed',
                    'images_captured': 2,
                    'rows_parsed': 12,
                }

        stub_task = _StubDSBTask()
        eng._build_task_instance = lambda name: stub_task
        eng._run_task_once('dsb_records', dsb_slot='fri_results', dsb_test=True)

        self.assertIsNotNone(stub_task.received_slot)
        self.assertEqual(stub_task.received_slot['slot_name'], 'fri_results')
        self.assertTrue(stub_task.received_slot['is_test'])
        self.assertTrue(any('[TEST] DSB Records (fri_results) complete: 12 rows (2 page(s))' in n for n in notices))

    def test_telegram_record_dsb_routes_to_alt_and_main(self):
        import asyncio
        import telegram_controller as tc

        class _FakeMsg:
            def __init__(self, text):
                self.text = text
                self.replies = []

            async def reply_text(self, text, **kw):
                self.replies.append(text)

        class _FakeEngine:
            def __init__(self, uid='player1'):
                self.user_id = uid
                self._notifier = None
                self.queued = []

            def queue_task(self, name, **kwargs):
                self.queued.append((name, kwargs))

        eng = _FakeEngine('player1')
        ctrl = tc.TelegramController({'player1': eng})
        ctrl._is_authorized = lambda _cid: True
        ctrl._get_accessible_users = lambda _cid: None
        ctrl._can_access_user = lambda _cid, _uid: True

        # 1) /record_dsb main members test -> queues one-shot members on main engine (inside Thu 11:00~Fri 20:20)
        ctrl._dsb_now_jst = lambda: datetime(2027, 1, 1, 12, 0, tzinfo=JST)  # Fri 12:00
        msg_main = _FakeMsg('/record_dsb main members test')
        update_main = types.SimpleNamespace(
            effective_chat=types.SimpleNamespace(id=123),
            effective_message=msg_main,
            message=msg_main,
        )
        asyncio.run(ctrl._on_message(update_main, None))
        self.assertEqual(eng.queued, [('dsb_records', {'dsb_slot': 'members', 'dsb_test': True})])
        self.assertTrue(any('members' in r and 'TEST' in r for r in msg_main.replies))

        # 2) /record_dsb alt signup test -> writes .run_dsb_records trigger file (inside Tue 11:00~Thu 10:50)
        ctrl._dsb_now_jst = lambda: datetime(2026, 12, 30, 20, 0, tzinfo=JST)  # Wed 20:00
        with tempfile.TemporaryDirectory() as tmp:
            trig = os.path.join(tmp, '.run_dsb_records')
            orig_fn = tc._run_dsb_records_trigger_path
            orig_sup = os.environ.get('BOT_SUPERVISED')
            try:
                tc._run_dsb_records_trigger_path = lambda: trig
                os.environ['BOT_SUPERVISED'] = '1'
                msg_alt = _FakeMsg('/record_dsb alt signup test')
                update_alt = types.SimpleNamespace(
                    effective_chat=types.SimpleNamespace(id=123),
                    effective_message=msg_alt,
                    message=msg_alt,
                )
                asyncio.run(ctrl._on_message(update_alt, None))
                self.assertTrue(os.path.isfile(trig))
                with open(trig, 'r', encoding='utf-8') as f:
                    payload = json.load(f)
                self.assertEqual(payload, {'slot': 'signup', 'test': True})
                self.assertTrue(any('Launching alt_main.py for DSB Records' in r for r in msg_alt.replies))
            finally:
                tc._run_dsb_records_trigger_path = orig_fn
                if orig_sup is None:
                    os.environ.pop('BOT_SUPERVISED', None)
                else:
                    os.environ['BOT_SUPERVISED'] = orig_sup

    def test_main_schedule_defaults_and_shared_state_with_alt(self):
        from core.engine import BotEngine
        from tasks.dsb_records_task import extract_account_dsb_config

        main_acc = {
            'user_id': 'player1',
            'mode': 'main',
            'tasks': {
                'dsb_records': {'enabled': True},
            },
        }
        main_cfg = extract_account_dsb_config(main_acc, mode='main')
        self.assertTrue(main_cfg['enabled'])
        self.assertEqual(main_cfg['mail_lookback_hours'], 20.0)
        self.assertEqual(main_cfg['schedule']['members']['weekdays'], [5])
        self.assertEqual(main_cfg['schedule']['members']['time'], '04:30')
        self.assertEqual(main_cfg['schedule']['fri_results']['weekdays'], [6])
        self.assertEqual(main_cfg['schedule']['fri_results']['time'], '04:30')
        self.assertEqual(main_cfg['schedule']['sat_results']['weekdays'], [7])
        self.assertEqual(main_cfg['schedule']['sat_results']['time'], '04:30')

        # Shared state: if alt completed fri_results on Friday 2026-12-25,
        # main on Saturday 2026-12-26 04:30 sees it as already completed!
        with tempfile.TemporaryDirectory() as tmp:
            shared_state_path = os.path.join(tmp, 'dsb_records_state.json')
            store = DSBRecordsStateStore(shared_state_path)
            store.save({
                'version': 1,
                'active_slot': None,
                'completed_slots': {
                    'fri_results:2026-12-25': {
                        'slot_name': 'fri_results',
                        'completed_at': '2026-12-25T20:31:00+09:00',
                        'kind': 'results',
                        'week': '2026-12-21',
                        'mail_timestamp': '2026-12-25 19:30:05',
                    },
                },
            })
            sat_0430 = datetime(2026, 12, 26, 4, 30, 5, tzinfo=JST)
            self.assertIsNone(resolve_due_dsb_slot(sat_0430, main_cfg, state_store=store))

            # Sunday 04:30 -> sat_results (Team B) is still due, same week_2026-12-21,
            # and accepts Saturday 09:30:05 mail (~19h earlier) within 20h lookback!
            sun_0430 = datetime(2026, 12, 27, 4, 30, 5, tzinfo=JST)
            due_sun = resolve_due_dsb_slot(sun_0430, main_cfg, state_store=store)
            self.assertIsNotNone(due_sun)
            self.assertEqual(due_sun['slot_name'], 'sat_results')
            self.assertEqual(due_sun['teams'], ['B'])
            self.assertEqual(due_sun['week_monday'], '2026-12-21')
            ok, reason = validate_result_mail_timestamp(
                '2026-12-26 09:30:05',
                due_sun['start_dt'],
                lookback_hours=main_cfg['mail_lookback_hours'],
                prev_mail_ts_str=store.get_latest_week_results_mail_timestamp('2026-12-21'),
            )
            self.assertTrue(ok, reason)

            # BotEngine._run_scheduled_dsb_check triggers due_sun once and notifies
            eng = BotEngine.__new__(BotEngine)
            eng._config_lock = threading.Lock()
            eng._dsb_cfg = main_cfg
            eng._dsb_state_path = shared_state_path
            eng._dsb_state_store = store
            eng._dsb_cooldown_until = 0.0
            eng._dsb_fail_slot_key = ''
            eng._dsb_fail_attempts = 0
            eng._now_jst = lambda: sun_0430
            eng._reset_frozen_watchdog = lambda: None
            eng._wire_task_notifiers = lambda _t: None
            eng.current_task = None
            notices = []
            eng._notify = notices.append

            ran_slots = []

            class _StubMainScheduledDSB:
                def run(self, slot):
                    ran_slots.append(slot['slot_key'])
                    data = store.load()
                    data['completed_slots'][slot['slot_key']] = {
                        'slot_name': slot['slot_name'],
                        'completed_at': sun_0430.isoformat(),
                        'kind': 'results',
                        'week': slot['week_monday'],
                        'mail_timestamp': '2026-12-26 09:30:05',
                    }
                    store.save(data)
                    return {'status': 'completed', 'images_captured': 3, 'rows_parsed': 20}

            eng._build_task_instance = lambda name: _StubMainScheduledDSB()
            self.assertTrue(eng._run_scheduled_dsb_check())
            self.assertEqual(ran_slots, ['sat_results:2026-12-27'])
            self.assertTrue(any('Scheduled DSB Records (sat_results) complete: 20 rows (3 page(s))' in n for n in notices))
            # Second check immediately sees completed state and returns False
            self.assertFalse(eng._run_scheduled_dsb_check())


class TestDSBSignupUnitAndOfflineOCR(unittest.TestCase):
    def test_signup_config_once_per_and_partial_manual_isolation(self):
        cfg = normalize_dsb_config({'enabled': True})
        self.assertEqual(cfg['signup_time_slots'], {'A': 1, 'B': 3})
        self.assertFalse(cfg['schedule']['signup']['enabled'])

        # Enable signup on Tue & Wed with once_per='day' and custom time slots (inside Tue 11:00 ~ Thu 10:50)
        cfg2 = normalize_dsb_config({
            'enabled': True,
            'signup_time_slots': {'A': 2, 'B': 1},
            'schedule': {
                'signup': {
                    'enabled': True,
                    'weekdays': [2, 3],
                    'time': '20:00',
                    'once_per': 'day',
                },
            },
        })
        self.assertEqual(cfg2['signup_time_slots'], {'A': 2, 'B': 1})
        self.assertTrue(cfg2['schedule']['signup']['enabled'])

        # Partial manual run (only A when default is A,B) uses manual: key & skip_completed_mark=True
        now_wed = datetime(2026, 12, 30, 20, 5, 0, tzinfo=JST)
        forced_a = build_forced_dsb_slot(now_wed, cfg2, forced_slot='signup', is_test=False, teams_override=['A'])
        self.assertEqual(forced_a['teams'], ['A'])
        self.assertTrue(forced_a['skip_completed_mark'])
        self.assertTrue(forced_a['slot_key'].startswith('manual:signup:A:'))

        # Full manual run (A,B) does NOT skip completed mark
        forced_ab = build_forced_dsb_slot(now_wed, cfg2, forced_slot='signup', is_test=False, teams_override=['A', 'B'])
        self.assertFalse(forced_ab['skip_completed_mark'])

        # once_per='day' allows Wednesday after Tuesday completed
        with tempfile.TemporaryDirectory() as tmp:
            store = DSBRecordsStateStore(os.path.join(tmp, 'dsb_state.json'))
            store.save({
                'version': 1,
                'active_slot': None,
                'completed_slots': {
                    'signup:2026-12-29': {
                        'slot_name': 'signup',
                        'week': '2026-12-28',
                        'kind': 'signup',
                    },
                },
            })
            wed_2005 = datetime(2026, 12, 30, 20, 5, 0, tzinfo=JST)
            due_wed = resolve_due_dsb_slot(wed_2005, cfg2, state_store=store)
            self.assertIsNotNone(due_wed)
            self.assertEqual(due_wed['slot_name'], 'signup')

    def test_signup_merge_dedup_and_rank_order(self):
        p1 = [
            {'rank': 'R5', 'name': 'BossOne', 'power': '130.5'},
            {'rank': 'R4', 'name': 'ψ魔靈Ψ', 'power': '111.5'},
            {'rank': 'R4', 'name': '随心Mitsui', 'power': '105.2'},
        ]
        # Page 2 has overlap + 1-char OCR wobble on 随心Mitsui + new R3
        p2 = [
            {'rank': 'R4', 'name': '随心Mitsu1', 'power': '105.2'},
            {'rank': 'R3', 'name': 'Kryvial', 'power': '98'},
        ]
        merged = DSBRecordsTask.merge_signup_pages([p1, p2])
        self.assertEqual(len(merged), 4)
        self.assertEqual([r['rank'] for r in merged], ['R5', 'R4', 'R4', 'R3'])
        self.assertEqual(merged[2]['name'], '随心Mitsui')

        # Unified signup.csv merge across Team A and Team B -> team in {'A', 'B', 'A|B'}
        team_b = [
            {'rank': 'R4', 'name': '随心Mitsui', 'power': '105.2'},
            {'rank': 'R3', 'name': 'OnlyB', 'power': '70.5'},
        ]
        unified = DSBRecordsTask.merge_signup_teams({'A': merged, 'B': team_b})
        by_name = {r['name']: r for r in unified}
        self.assertEqual(by_name['BossOne']['team'], 'A')
        self.assertEqual(by_name['随心Mitsui']['team'], 'A|B')
        self.assertEqual(by_name['OnlyB']['team'], 'B')
        self.assertEqual(by_name['OnlyB']['power'], '70.5')

    def test_real_signup_screenshots_triangle_dropdown_and_ocr(self):
        req = (
            'MuMu-20261226-234926-729.png',
            'MuMu-20261229-012526-753.png',
            'MuMu-20261229-012536-883.png',
            'MuMu-20261229-012551-648.png',
            'MuMu-20261229-012616-060.png',
        )
        for name in req:
            if not os.path.isfile(os.path.join(ASSETS_TMP_DIR, name)):
                self.skipTest(f'Reference screenshot missing: {name}')

        ocr = OCREngine.shared()
        with tempfile.TemporaryDirectory() as tmp:
            task = DSBRecordsTask(
                driver=_FakeDriver([_tagged_frame(0)]),
                dsb_cfg={'enabled': True},
                assets_dir=ASSETS_DIR,
                dsb_output_dir=tmp,
                state_path=os.path.join(tmp, 'state.json'),
                ocr_engine=ocr,
            )

            # 1) 729 -> Special Event page with 沙漠戰場 tab
            img_729 = _read_img(os.path.join(ASSETS_TMP_DIR, 'MuMu-20261226-234926-729.png'))
            self.assertTrue(task._is_on_special_event_page(img_729))
            tab_pt = task._find_dsb_tab_in_special_event(img_729)
            self.assertIsNotNone(tab_pt)
            self.assertTrue(300 <= tab_pt[0] <= 520 and 120 <= tab_pt[1] <= 200)

            # 2) 753 -> Welcome popup detected
            img_753 = _read_img(os.path.join(ASSETS_TMP_DIR, 'MuMu-20261229-012526-753.png'))
            self.assertTrue(task._is_welcome_popup_visible(img_753))

            # 3) 883 -> DSB event page detected
            img_883 = _read_img(os.path.join(ASSETS_TMP_DIR, 'MuMu-20261229-012536-883.png'))
            self.assertTrue(task._is_on_dsb_event_page(img_883))

            # 4) 648 -> R5 collapsed (▲) detected, R4 expanded (▼) NOT detected; OCR parses R4 members
            img_648 = _read_img(os.path.join(ASSETS_TMP_DIR, 'MuMu-20261229-012551-648.png'))
            self.assertTrue(task._is_on_signup_modal(img_648))
            collapsed = task._detect_collapsed_triangles(img_648)
            self.assertEqual(len(collapsed), 1, f'Expected only R5 collapsed ▲, got {collapsed}')
            self.assertTrue(670 <= collapsed[0][1] <= 725)

            rows, active_rk = DSBRecordsTask.parse_signup_page(img_648, ocr_engine=ocr)
            self.assertEqual(active_rk, 'R4')
            self.assertGreaterEqual(len(rows), 2)
            for r in rows:
                self.assertEqual(r['rank'], 'R4')
                self.assertGreater(float(r['power']), 0.0)

            # 5) 060 -> 3 dropdown time slots detected in top-to-bottom order
            img_060 = _read_img(os.path.join(ASSETS_TMP_DIR, 'MuMu-20261229-012616-060.png'))
            self.assertTrue(task._is_time_dropdown_open(img_060))
            opts = task._extract_time_dropdown_options(img_060)
            self.assertEqual(len(opts), 3, f'Expected 3 time options, got {opts}')
            self.assertTrue(opts[0][1] < opts[1][1] < opts[2][1])

    def test_real_members_registration_screenshots_and_merge(self):
        """Offline calibration test for thu_members (registration) on real Thu 11:00~Fri 20:00 screenshots."""
        from tasks.dsb_records_task import (
            DSB_MEMBERS_BTN_AREA,
            DSB_MEMBERS_TRIANGLE_COL_AREA,
            TEMPLATE_DSB_MEMBERS_BTN,
        )

        # Unit test merge_members_pages (dedup + main before sub)
        merged = DSBRecordsTask.merge_members_pages([
            [
                {'rank': 'R4', 'name': '随心Mitsui', 'power': '101.3', 'role': 'main'},
                {'rank': 'R3', 'name': 'SubPlayer', 'power': '77.1', 'role': 'sub'},
            ],
            [
                {'rank': 'R4', 'name': '随心Mitsui', 'power': '101.3', 'role': 'main'},
                {'rank': 'R3', 'name': 'MainR3', 'power': '85.0', 'role': 'main'},
            ],
        ])
        self.assertEqual(
            merged,
            [
                {'name': '随心Mitsui', 'power': '101.3', 'role': 'main'},
                {'name': 'MainR3', 'power': '85.0', 'role': 'main'},
                {'name': 'SubPlayer', 'power': '77.1', 'role': 'sub'},
            ],
        )

        files = [
            'MuMu-20261231-120031-676.png',
            'MuMu-20261231-120037-210.png',
            'MuMu-20261231-120043-416.png',
        ]
        if not all(os.path.isfile(os.path.join(ASSETS_TMP_DIR, f)) for f in files):
            self.skipTest('Real registration screenshots not present in assets/tmp')

        from vision.ocr import OCREngine
        ocr = OCREngine.shared()
        with tempfile.TemporaryDirectory() as tmp:
            task = DSBRecordsTask(
                driver=None,
                dsb_cfg={'enabled': True},
                assets_dir=ASSETS_DIR,
                dsb_output_dir=tmp,
                state_path=os.path.join(tmp, 'state.json'),
                ocr_engine=ocr,
            )

            # 1) 676 -> Team B selected; 210 -> Team A selected; 人員 button template matches on both
            img_b = _read_img(os.path.join(ASSETS_TMP_DIR, 'MuMu-20261231-120031-676.png'))
            img_a = _read_img(os.path.join(ASSETS_TMP_DIR, 'MuMu-20261231-120037-210.png'))
            self.assertEqual(DSBRecordsTask._detect_selected_team_on_event_page(img_b), 'B')
            self.assertEqual(DSBRecordsTask._detect_selected_team_on_event_page(img_a), 'A')
            btn_tpl = os.path.join(ASSETS_DIR, TEMPLATE_DSB_MEMBERS_BTN)
            self.assertTrue(os.path.isfile(btn_tpl))
            self.assertIsNotNone(task.matcher.find_template(img_b, btn_tpl, threshold=0.78, scan_area=DSB_MEMBERS_BTN_AREA))
            self.assertIsNotNone(task.matcher.find_template(img_a, btn_tpl, threshold=0.78, scan_area=DSB_MEMBERS_BTN_AREA))

            # 2) 416 -> R5 collapsed ▲ detected, R4 expanded ▼ NOT detected; 3 R4 main cards parsed
            img_m = _read_img(os.path.join(ASSETS_TMP_DIR, 'MuMu-20261231-120043-416.png'))
            self.assertTrue(task._is_on_signup_modal(img_m))
            collapsed = task._detect_collapsed_triangles(
                img_m,
                triangle_col_area=DSB_MEMBERS_TRIANGLE_COL_AREA,
                safe_y_range=(535, 1365),
            )
            self.assertEqual(len(collapsed), 1, f'Expected only R5 collapsed ▲, got {collapsed}')
            self.assertTrue(545 <= collapsed[0][1] <= 605)

            rows, active_rk = DSBRecordsTask.parse_members_page(img_m, ocr_engine=ocr)
            self.assertEqual(active_rk, 'R4')
            self.assertEqual(len(rows), 3, f'Expected 3 R4 main members, got {rows}')
            self.assertEqual([r['role'] for r in rows], ['main', 'main', 'main'])
            self.assertEqual([r['power'] for r in rows], ['101.3', '86.8', '86.2'])

    def test_telegram_record_dsb_unified_tasks_and_results_time_window(self):
        import asyncio
        import telegram_controller as tc
        from tasks.dsb_records_task import DEFAULT_RESULTS_MAX_PAGES, resolve_results_slot_for_time

        # Verify 20-page results limit default
        self.assertEqual(DEFAULT_RESULTS_MAX_PAGES, 20)
        self.assertEqual(normalize_dsb_config({'enabled': True})['results_max_pages'], 20)

        # Verify strict weekly JST windows for all 4 slots:
        # signup: Tue 11:00 ~ Thu 10:50 | members: Thu 11:00 ~ Fri 20:20
        # fri_results: Fri 20:30 ~ Sat 10:20 | sat_results: Sat 10:30 ~ Mon 11:00
        from core.alt_schedule import (
            is_dsb_datetime_in_window,
            resolve_dsb_results_slot_for_time,
            validate_dsb_schedule_windows,
        )
        # 2026-12-29=Tue, 12-30=Wed, 12-31=Thu, 2027-01-01=Fri, 01-02=Sat, 01-03=Sun, 01-04=Mon
        self.assertFalse(is_dsb_datetime_in_window('signup', datetime(2026, 12, 29, 10, 59, tzinfo=JST)))
        self.assertTrue(is_dsb_datetime_in_window('signup', datetime(2026, 12, 29, 11, 0, tzinfo=JST)))
        self.assertTrue(is_dsb_datetime_in_window('signup', datetime(2026, 12, 31, 10, 50, tzinfo=JST)))
        self.assertFalse(is_dsb_datetime_in_window('signup', datetime(2026, 12, 31, 10, 51, tzinfo=JST)))

        self.assertFalse(is_dsb_datetime_in_window('members', datetime(2026, 12, 31, 10, 59, tzinfo=JST)))
        self.assertTrue(is_dsb_datetime_in_window('members', datetime(2026, 12, 31, 11, 0, tzinfo=JST)))
        self.assertTrue(is_dsb_datetime_in_window('members', datetime(2027, 1, 1, 20, 20, tzinfo=JST)))
        self.assertFalse(is_dsb_datetime_in_window('members', datetime(2027, 1, 1, 20, 21, tzinfo=JST)))

        self.assertIsNone(resolve_dsb_results_slot_for_time(datetime(2027, 1, 1, 20, 29, tzinfo=JST)))
        self.assertEqual(resolve_dsb_results_slot_for_time(datetime(2027, 1, 1, 20, 30, tzinfo=JST)), 'fri_results')
        self.assertEqual(resolve_dsb_results_slot_for_time(datetime(2027, 1, 2, 10, 20, tzinfo=JST)), 'fri_results')
        self.assertIsNone(resolve_dsb_results_slot_for_time(datetime(2027, 1, 2, 10, 25, tzinfo=JST)))
        self.assertEqual(resolve_dsb_results_slot_for_time(datetime(2027, 1, 2, 10, 30, tzinfo=JST)), 'sat_results')
        self.assertEqual(resolve_dsb_results_slot_for_time(datetime(2027, 1, 4, 11, 0, tzinfo=JST)), 'sat_results')
        self.assertIsNone(resolve_dsb_results_slot_for_time(datetime(2027, 1, 4, 11, 1, tzinfo=JST)))

        # Schedule config validation catches out-of-window schedules
        bad_errs = validate_dsb_schedule_windows(
            {
                'enabled': True,
                'schedule': {
                    'members': {'weekdays': [4], 'time': '04:30'},  # before Thu 11:00!
                },
            },
            mode='alt',
            account_label='alt1',
        )
        self.assertEqual(len(bad_errs), 1)
        self.assertIn('members', bad_errs[0])
        # Default alt & main schedules are all valid
        self.assertEqual(validate_dsb_schedule_windows({'enabled': True}, mode='alt'), [])
        self.assertEqual(validate_dsb_schedule_windows({'enabled': True}, mode='main'), [])

        # build_forced_dsb_slot with forced_slot='results' resolves Team A vs Team B cleanly
        cfg = normalize_dsb_config({'enabled': True})
        slot_a = build_forced_dsb_slot(datetime(2027, 1, 1, 21, 0, tzinfo=JST), cfg, forced_slot='results')
        self.assertEqual(slot_a['slot_name'], 'fri_results')
        self.assertEqual(slot_a['teams'], ['A'])
        slot_b = build_forced_dsb_slot(datetime(2027, 1, 2, 10, 30, tzinfo=JST), cfg, forced_slot='results')
        self.assertEqual(slot_b['slot_name'], 'sat_results')
        self.assertEqual(slot_b['teams'], ['B'])

        class _FakeMsg:
            def __init__(self, text):
                self.text = text
                self.replies = []

            async def reply_text(self, text, **kw):
                self.replies.append(text)

        class _FakeEngine:
            def __init__(self, uid='player1'):
                self.user_id = uid
                self._notifier = None
                self.queued = []

            def queue_task(self, name, **kwargs):
                self.queued.append((name, kwargs))

        eng = _FakeEngine('player1')
        ctrl = tc.TelegramController({'player1': eng})
        ctrl._is_authorized = lambda _cid: True
        ctrl._get_accessible_users = lambda _cid: None
        ctrl._can_access_user = lambda _cid, _uid: True

        # Missing task -> prints usage
        msg_missing = _FakeMsg('/record_dsb main')
        upd_missing = types.SimpleNamespace(
            effective_chat=types.SimpleNamespace(id=123),
            effective_message=msg_missing,
            message=msg_missing,
        )
        asyncio.run(ctrl._on_message(upd_missing, None))
        self.assertEqual(eng.queued, [])
        self.assertTrue(any('signup|members|results' in r for r in msg_missing.replies))

        # Out-of-window one-off /record_dsb signup on Friday -> immediate error, nothing queued
        ctrl._dsb_now_jst = lambda: datetime(2027, 1, 1, 12, 0, tzinfo=JST)  # Fri 12:00
        msg_oow = _FakeMsg('/record_dsb main signup test')
        upd_oow = types.SimpleNamespace(
            effective_chat=types.SimpleNamespace(id=123),
            effective_message=msg_oow,
            message=msg_oow,
        )
        asyncio.run(ctrl._on_message(upd_oow, None))
        self.assertEqual(eng.queued, [])
        self.assertTrue(any('Cannot run /record_dsb signup' in r for r in msg_oow.replies))

        # main signup test (inside Tue 11:00 ~ Thu 10:50)
        ctrl._dsb_now_jst = lambda: datetime(2026, 12, 30, 20, 0, tzinfo=JST)  # Wed 20:00
        msg_m = _FakeMsg('/record_dsb main signup test')
        upd_m = types.SimpleNamespace(
            effective_chat=types.SimpleNamespace(id=123),
            effective_message=msg_m,
            message=msg_m,
        )
        asyncio.run(ctrl._on_message(upd_m, None))
        self.assertEqual(eng.queued, [('dsb_records', {'dsb_slot': 'signup', 'dsb_test': True})])

        # alt members test (inside Thu 11:00 ~ Fri 20:20)
        ctrl._dsb_now_jst = lambda: datetime(2027, 1, 1, 12, 0, tzinfo=JST)  # Fri 12:00
        with tempfile.TemporaryDirectory() as tmp:
            trig = os.path.join(tmp, '.run_dsb_records')
            orig_fn = tc._run_dsb_records_trigger_path
            orig_sup = os.environ.get('BOT_SUPERVISED')
            try:
                tc._run_dsb_records_trigger_path = lambda: trig
                os.environ['BOT_SUPERVISED'] = '1'
                msg_a = _FakeMsg('/record_dsb alt members test')
                upd_a = types.SimpleNamespace(
                    effective_chat=types.SimpleNamespace(id=123),
                    effective_message=msg_a,
                    message=msg_a,
                )
                asyncio.run(ctrl._on_message(upd_a, None))
                with open(trig, 'r', encoding='utf-8') as f:
                    payload = json.load(f)
                self.assertEqual(payload, {'slot': 'members', 'test': True})
            finally:
                tc._run_dsb_records_trigger_path = orig_fn
                if orig_sup is None:
                    os.environ.pop('BOT_SUPERVISED', None)
                else:
                    os.environ['BOT_SUPERVISED'] = orig_sup

    def test_wave55b_main_dsb_windows_not_extended_plus_24h(self):
        main_cfg = normalize_dsb_config({'enabled': True}, mode='main')
        self.assertIsNone(main_cfg['schedule']['fri_results']['valid_until_next_day'])
        self.assertIsNone(main_cfg['schedule']['sat_results']['valid_until_next_day'])

        # Sat 09:00 JST -> fri_results is active
        sat_0900 = datetime(2026, 12, 26, 9, 0, tzinfo=JST)
        due_sat = resolve_due_dsb_slot(sat_0900, main_cfg)
        self.assertIsNotNone(due_sat)
        self.assertEqual(due_sat['slot_name'], 'fri_results')

        # Sat 12:00 JST (after 10:30 cutoff) -> fri_results MUST be expired (NOT extended to Sun 10:30!)
        sat_1200 = datetime(2026, 12, 26, 12, 0, tzinfo=JST)
        self.assertIsNone(resolve_due_dsb_slot(sat_1200, main_cfg))

        # Mon 08:00 JST -> sat_results MUST be expired (NOT extended to Mon 10:30!)
        mon_0800 = datetime(2026, 12, 28, 8, 0, tzinfo=JST)
        self.assertIsNone(resolve_due_dsb_slot(mon_0800, main_cfg))

    def test_wave55b_layer3_first_row_outlier_and_empty_prev_ranks(self):
        rows = [
            {'rank': 10, 'name': 'Alpha', 'score': 900, 'name_ym': 400.0},
            {'rank': 2, 'name': 'Beta', 'score': 800, 'name_ym': 500.0},
            {'rank': 3, 'name': 'Gamma', 'score': 700, 'name_ym': 600.0},
            {'rank': 4, 'name': 'Delta', 'score': 600, 'name_ym': 700.0},
        ]
        DSBRecordsTask._resolve_missing_ranks_layer3(rows, is_first_page=True, prev_rows=None)
        self.assertEqual([r['rank'] for r in rows], [1, 2, 3, 4])

        # prev_rows with all rank=None must not crash with ValueError
        rows2 = [{'rank': None, 'name': 'E', 'score': 500, 'name_ym': 600.0}]
        DSBRecordsTask._resolve_missing_ranks_layer3(
            rows2, is_first_page=False, prev_rows=[{'rank': None, 'name': 'X', 'score': 999}]
        )
        self.assertEqual(rows2[0]['rank'], 1)

    def test_wave55b_signup_incremental_csv_preserves_team_a_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, 'dsb_state.json')
            cfg = normalize_dsb_config({'enabled': True}, mode='alt')
            slot = {
                'slot_key': 'signup:2026-12-23',
                'slot_name': 'signup',
                'kind': 'signup',
                'teams': ['A', 'B'],
                'once_per': 'week',
                'date': datetime(2026, 12, 23, 12, 0, tzinfo=JST).date(),
                'start_dt': datetime(2026, 12, 23, 12, 0, tzinfo=JST),
                'early_dt': datetime(2026, 12, 23, 11, 55, tzinfo=JST),
                'end_dt': datetime(2026, 12, 23, 23, 59, tzinfo=JST),
                'week_monday': '2026-12-21',
                'wait_seconds': 0.0,
                'forced': False,
                'is_test': False,
            }

            class DummyDriver:
                def screenshot(self):
                    return np.zeros((1600, 900, 3), dtype=np.uint8)

            task = DSBRecordsTask(
                driver=DummyDriver(),
                dsb_cfg=cfg,
                assets_dir=tmp,
                dsb_output_dir=tmp,
                state_path=state_path,
                now_fn=lambda: datetime(2026, 12, 23, 12, 5, tzinfo=JST),
            )
            task._open_dsb_signup_page = lambda: None
            task._exit_dsb_signup_page = lambda: None

            fail_b = [True]

            def fake_capture(slot_arg, team, out_dir, is_first_team=True):
                if team == 'A':
                    return {
                        'images': ['a1.png'],
                        'rows': [{'rank': 'R4', 'name': 'PlayerA', 'power': '120.5', 'team': 'A'}],
                        'row_count': 1,
                    }
                if fail_b[0]:
                    raise RuntimeError('simulated Team B failure')
                return {
                    'images': ['b1.png'],
                    'rows': [{'rank': 'R3', 'name': 'PlayerB', 'power': '98.0', 'team': 'B'}],
                    'row_count': 1,
                }

            task._capture_signup_for_team = fake_capture

            # Run 1: Team A succeeds, Team B crashes
            with self.assertRaises(RuntimeError):
                task.run(slot)

            # Run 2: Resume skips Team A and runs Team B -> signup.csv MUST contain BOTH A and B!
            fail_b[0] = False
            res = task.run(slot)
            self.assertEqual(res['status'], 'completed')
            csv_path = os.path.join(tmp, 'week_2026-12-21', 'signup.csv')
            self.assertTrue(os.path.isfile(csv_path))
            with open(csv_path, 'r', encoding='utf-8-sig') as f:
                content = f.read()
            self.assertIn('PlayerA', content)
            self.assertIn('PlayerB', content)

    def test_wave55b_forced_slot_inherits_start_dt_and_members_scroll_swipe_preserved(self):
        cfg = normalize_dsb_config(
            {'enabled': True, 'members_scroll_swipe': (450, 1050, 450, 720, 400)},
            mode='alt',
        )
        self.assertEqual(cfg['members_scroll_swipe'], (450, 1050, 450, 720, 400))

        # Saturday 08:00 JST manual /record_dsb fri_results should inherit Friday 20:30 start_dt
        sat_0800 = datetime(2026, 12, 26, 8, 0, tzinfo=JST)
        forced = build_forced_dsb_slot(sat_0800, cfg, forced_slot='fri_results')
        self.assertIsNotNone(forced)
        self.assertEqual(forced['start_dt'], datetime(2026, 12, 25, 20, 30, tzinfo=JST))


if __name__ == '__main__':
    unittest.main()
