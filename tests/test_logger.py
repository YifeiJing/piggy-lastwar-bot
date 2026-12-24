# -*- coding: utf-8 -*-
"""Unit tests for the SQLite activity logger and dig captures."""
import logging
import os
import sqlite3
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np

from core.logger import (
    ActivityLogger,
    CAPTURE_RETENTION_DAYS,
    cleanup_old_files,
    prune_activity_db,
    read_recent_logs,
    save_capture,
    setup_file_logging,
)


class TestActivityLogger(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logger = ActivityLogger(os.path.join(self._tmp.name, 'activity.db'))

    def tearDown(self):
        self.logger.close()
        self._tmp.cleanup()

    def test_help_event_recorded(self):
        self.logger.log_help()
        records = self.logger.fetch_all()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['event'], 'help')
        self.assertIn('time', records[0])
        self.assertIsNone(records[0]['capture'])

    def test_dig_event_includes_capture_id(self):
        self.logger.log_dig('dig_20260908_120000_000000.jpg')
        records = self.logger.fetch_all()
        self.assertEqual(records[0]['event'], 'dig')
        self.assertEqual(records[0]['capture'], 'dig_20260908_120000_000000.jpg')

    def test_events_append_in_order(self):
        self.logger.log_help()
        self.logger.log_dig('a.jpg')
        self.logger.log_help()
        self.assertEqual([r['event'] for r in self.logger.fetch_all()], ['help', 'dig', 'help'])

    def test_records_persist_across_instances(self):
        self.logger.log_help()
        self.logger.close()
        second = ActivityLogger(self.logger.db_path)
        try:
            self.assertEqual([r['event'] for r in second.fetch_all()], ['help'])
        finally:
            second.close()

    def test_fetch_all_limit_returns_most_recent(self):
        self.logger.log_help()
        self.logger.log_dig('a.jpg')
        self.logger.log_help()
        self.assertEqual([r['event'] for r in self.logger.fetch_all(limit=2)], ['dig', 'help'])

    def test_fetch_all_empty_db(self):
        self.assertEqual(self.logger.fetch_all(), [])

    def test_fetch_by_id(self):
        self.logger.log_help()
        self.logger.log_dig('a.jpg')
        records = self.logger.fetch_all()

        second = self.logger.fetch_by_id(records[1]['id'])
        self.assertEqual(second['event'], 'dig')
        self.assertEqual(second['capture'], 'a.jpg')
        self.assertIsNone(self.logger.fetch_by_id(999))

    def test_lucky_gift_event_recorded(self):
        self.logger.log_lucky_gift('lucky_gift_20260908_120000_000000.jpg')
        records = self.logger.fetch_all()
        self.assertEqual(records[0]['event'], 'lucky_gift')
        self.assertEqual(records[0]['capture'], 'lucky_gift_20260908_120000_000000.jpg')

    def test_launch_event_recorded(self):
        self.logger.log_launch()
        records = self.logger.fetch_all()
        self.assertEqual(records[0]['event'], 'launch')
        self.assertIsNone(records[0]['capture'])


class TestCapture(unittest.TestCase):
    def test_save_capture_returns_id_and_writes_jpg(self):
        img = np.random.RandomState(1).randint(0, 256, (900, 1600, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            file_name = save_capture(img, capture_dir=tmp)
            self.assertIsNotNone(file_name)
            self.assertTrue(file_name.startswith('dig_'), file_name)
            self.assertTrue(file_name.endswith('.jpg'), file_name)

            saved = cv2.imread(os.path.join(tmp, file_name))
            self.assertIsNotNone(saved)
            self.assertEqual(saved.shape, img.shape)

    def test_save_capture_with_custom_prefix(self):
        img = np.random.RandomState(1).randint(0, 256, (90, 160, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            file_name = save_capture(img, prefix='lucky_gift', capture_dir=tmp)
            self.assertIsNotNone(file_name)
            self.assertTrue(file_name.startswith('lucky_gift_'), file_name)

    def test_save_capture_none_image(self):
        self.assertIsNone(save_capture(None))

    def test_capture_filename_has_no_literal_percent_f(self):
        img = np.random.RandomState(1).randint(0, 256, (90, 160, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            file_name = save_capture(img, capture_dir=tmp)
            self.assertIsNotNone(file_name)
            self.assertNotIn('%f', file_name)
            self.assertRegex(file_name, r'^dig_\d{8}_\d{6}_\d{6}\.jpg$')


class TestFileLogging(unittest.TestCase):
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

    def test_setup_file_logging_is_idempotent_and_writes_timestamped_lines(self):
        log_path = os.path.join(self._tmp.name, 'bot.log')
        setup_file_logging(log_path=log_path, max_bytes=4096, backup_count=2)
        first_stdout = sys.stdout
        setup_file_logging(log_path=log_path, max_bytes=4096, backup_count=2)
        # Idempotent: does not double-wrap sys.stdout
        self.assertIs(sys.stdout, first_stdout)

        print('hello_phase2_log_line')
        sys.stdout.flush()

        content = read_recent_logs(lines=10, log_path=log_path)
        self.assertIn('hello_phase2_log_line', content)
        self.assertRegex(content, r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} hello_phase2_log_line')

    def test_read_recent_logs_missing_clamp_and_truncation(self):
        missing = os.path.join(self._tmp.name, 'missing.log')
        self.assertEqual(read_recent_logs(lines=10, log_path=missing), 'No logs recorded yet.')

        log_path = os.path.join(self._tmp.name, 'many.log')
        with open(log_path, 'w', encoding='utf-8') as f:
            for i in range(150):
                f.write(f'line_{i:03d}_payload\n')

        # Clamp upper bound to 100 and lower bound to 1
        out_max = read_recent_logs(lines=500, log_path=log_path, max_chars=100000)
        self.assertEqual(len(out_max.splitlines()), 100)
        self.assertIn('line_050_payload', out_max)
        self.assertNotIn('line_049_payload', out_max)

        out_min = read_recent_logs(lines=0, log_path=log_path)
        self.assertEqual(out_min.splitlines(), ['line_149_payload'])

        # Truncation when exceeding max_chars
        out_trunc = read_recent_logs(lines=50, log_path=log_path, max_chars=80)
        self.assertTrue(out_trunc.startswith('...(truncated)\n'))
        self.assertLessEqual(len(out_trunc), 80)
        self.assertIn('line_149_payload', out_trunc)

    def test_read_recent_logs_multibyte_utf8_crlf_trailing_newlines_and_large_file(self):
        from collections import deque

        def _ref_read(path, n, max_chars=3800):
            with open(path, 'r', encoding='utf-8', errors='replace') as f:
                recent = list(deque(f, maxlen=n))
            content = ''.join(recent).strip()
            return content if content else 'No logs recorded yet.'

        # 1. Multibyte UTF-8 (Chinese + 4-byte emoji) straddling 8192-byte chunk boundaries
        utf8_path = os.path.join(self._tmp.name, 'utf8_chunks.log')
        with open(utf8_path, 'wb') as f:
            # Pad so a 3-byte CJK char and 4-byte emoji sit right across 8192-byte boundaries
            filler = ('A' * 80 + '中文測試🚀\n').encode('utf-8')
            for i in range(400):
                f.write(f'{i:04d} '.encode('ascii') + filler)
            # Final lines with multi-byte chars and emoji
            tail_lines = [
                '最後一行中文測試🎯🎉\n',
                '第二行🔥伺服器維護更新中\n',
                '第三行✅完成\n',
            ]
            for line in tail_lines:
                f.write(line.encode('utf-8'))

        for n in (1, 3, 25, 100):
            self.assertEqual(
                read_recent_logs(lines=n, log_path=utf8_path, max_chars=100000),
                _ref_read(utf8_path, n),
                f'utf8 mismatch for n={n}',
            )
            self.assertNotIn('\ufffd', read_recent_logs(lines=n, log_path=utf8_path, max_chars=100000))

        # 2. CRLF (\r\n) straddling 8192-byte chunk boundary and standalone CR (\r)
        crlf_path = os.path.join(self._tmp.name, 'crlf.log')
        with open(crlf_path, 'wb') as f:
            # Construct lines so \r and \n straddle the 8192-byte offset from EOF
            for i in range(250):
                f.write(f'crlf_line_{i:04d}_'.encode('ascii') + b'x' * 50 + b'\r\n')
        for n in (1, 5, 50, 100):
            self.assertEqual(
                read_recent_logs(lines=n, log_path=crlf_path, max_chars=100000),
                _ref_read(crlf_path, n),
                f'crlf mismatch for n={n}',
            )

        cr_only_path = os.path.join(self._tmp.name, 'cr_only.log')
        with open(cr_only_path, 'wb') as f:
            f.write(b'first\rsecond\rthird\r')
        for n in (1, 2, 5):
            self.assertEqual(
                read_recent_logs(lines=n, log_path=cr_only_path, max_chars=100000),
                _ref_read(cr_only_path, n),
            )

        # 3. Trailing \n, \n\n (n=1 -> 'No logs recorded yet.'), no trailing newline, empty file
        for name, payload in (
            ('empty.log', b''),
            ('single_nl.log', b'\n'),
            ('trailing_double_nl.log', b'alpha\nbeta\n\n'),
            ('trailing_double_crlf.log', b'alpha\r\nbeta\r\n\r\n'),
            ('no_trailing_nl.log', b'one\ntwo\nthree'),
        ):
            p = os.path.join(self._tmp.name, name)
            with open(p, 'wb') as f:
                f.write(payload)
            for n in (1, 2, 5):
                self.assertEqual(
                    read_recent_logs(lines=n, log_path=p, max_chars=100000),
                    _ref_read(p, n),
                    f'edge case {name} n={n}',
                )

        # 4. Large file (> 200KB) returns exact tail without leading partial line
        large_path = os.path.join(self._tmp.name, 'large.log')
        with open(large_path, 'wb') as f:
            for i in range(5000):
                f.write(f'2026-12-24 12:00:00 [INFO] entry_{i:05d}_payload_data\n'.encode('utf-8'))
        got_large = read_recent_logs(lines=15, log_path=large_path, max_chars=100000)
        self.assertEqual(got_large, _ref_read(large_path, 15))
        self.assertEqual(len(got_large.splitlines()), 15)
        self.assertTrue(got_large.splitlines()[0].endswith('entry_04985_payload_data'))
        self.assertTrue(got_large.splitlines()[-1].endswith('entry_04999_payload_data'))

    def test_log_gather_stores_event_info_and_returns_row_id(self):
        db_path = os.path.join(self._tmp.name, 'gather.db')
        logger = ActivityLogger(db_path, user_id='player1')
        try:
            row_id = logger.log_gather('Squad 2 -> Gold Lv.10')
            self.assertIsInstance(row_id, int)
            self.assertGreater(row_id, 0)
            rec = logger.fetch_by_id(row_id)
            self.assertIsNotNone(rec)
            self.assertEqual(rec['event'], 'gather')
            self.assertEqual(rec['info'], 'Squad 2 -> Gold Lv.10')
            self.assertIsNone(rec['capture'])
        finally:
            logger.close()

    def test_tee_stream_isolates_partial_writes_across_threads(self):
        import logging
        import threading
        from core.logger import _TeeStream

        logged = []

        class ListHandler(logging.Handler):
            def emit(self, record):
                logged.append(record.getMessage())

        lg = logging.getLogger('test_tee_thread_local')
        lg.handlers.clear()
        lg.setLevel(logging.INFO)
        lg.propagate = False
        lg.addHandler(ListHandler())

        tee = _TeeStream(None, lg)
        barrier = threading.Barrier(2)

        def worker(tag):
            for i in range(25):
                tee.write(f'{tag}_{i}')
                barrier.wait()
                tee.write('\n')

        t1 = threading.Thread(target=worker, args=('T1',))
        t2 = threading.Thread(target=worker, args=('T2',))
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        expected = {f'T1_{i}' for i in range(25)} | {f'T2_{i}' for i in range(25)}
        self.assertEqual(set(logged), expected)
        self.assertEqual(len(logged), 50)


class TestCaptureCleanup(unittest.TestCase):
    def test_cleanup_old_files_retention_dotfiles_subdirs_and_missing_dirs(self):
        self.assertEqual(CAPTURE_RETENTION_DAYS, 30)
        fixed_now = 1_800_000_000.0

        with tempfile.TemporaryDirectory() as tmp:
            cap_dir = os.path.join(tmp, 'dig_captures')
            dump_dir = os.path.join(tmp, 'dumps')
            missing_dir = os.path.join(tmp, 'does_not_exist')
            os.makedirs(cap_dir)
            os.makedirs(dump_dir)

            def _touch(path, age_days):
                with open(path, 'wb') as f:
                    f.write(b'data')
                ts = fixed_now - age_days * 86400.0
                os.utime(path, (ts, ts))

            old_cap = os.path.join(cap_dir, 'dig_old.jpg')
            recent_cap = os.path.join(cap_dir, 'dig_recent.jpg')
            dotfile = os.path.join(cap_dir, '.gitkeep')
            nested_dir = os.path.join(cap_dir, 'nested')
            os.makedirs(nested_dir)
            nested_old = os.path.join(nested_dir, 'nested_old.jpg')
            old_dump = os.path.join(dump_dir, 'dump_old.jpg')
            fresh_dump = os.path.join(dump_dir, 'dump_fresh.jpg')

            _touch(old_cap, 31.0)
            _touch(recent_cap, 29.0)
            _touch(dotfile, 60.0)
            _touch(nested_old, 60.0)
            _touch(old_dump, 45.0)
            _touch(fresh_dump, 0.0)

            removed = cleanup_old_files(
                directories=(cap_dir, dump_dir, missing_dir),
                max_age_days=CAPTURE_RETENTION_DAYS,
                now=fixed_now,
            )

            self.assertEqual(removed, 2)
            self.assertFalse(os.path.exists(old_cap))
            self.assertFalse(os.path.exists(old_dump))
            self.assertTrue(os.path.exists(recent_cap))
            self.assertTrue(os.path.exists(fresh_dump))
            self.assertTrue(os.path.exists(dotfile))
            self.assertTrue(os.path.isdir(nested_dir))
            self.assertTrue(os.path.exists(nested_old))

    def test_cleanup_old_files_isolates_oserror_on_remove(self):
        from unittest import mock

        fixed_now = 1_800_000_000.0
        with tempfile.TemporaryDirectory() as tmp:
            f1 = os.path.join(tmp, 'a_locked.jpg')
            f2 = os.path.join(tmp, 'b_removable.jpg')
            for p in (f1, f2):
                with open(p, 'wb') as f:
                    f.write(b'x')
                ts = fixed_now - 40.0 * 86400.0
                os.utime(p, (ts, ts))

            real_remove = os.remove

            def flaky_remove(path):
                if os.path.basename(path) == 'a_locked.jpg':
                    raise PermissionError('simulated lock')
                real_remove(path)

            with mock.patch('core.logger.os.remove', side_effect=flaky_remove):
                removed = cleanup_old_files(directories=(tmp,), max_age_days=30, now=fixed_now)

            self.assertEqual(removed, 1)
            self.assertTrue(os.path.exists(f1))
            self.assertFalse(os.path.exists(f2))

    def test_activity_logger_prune_old_records_and_closed_safety(self):
        fixed_now = 1_800_000_000.0
        ts_old = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(fixed_now - 31 * 86400.0))
        ts_exact = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(fixed_now - 30 * 86400.0))
        ts_recent = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(fixed_now - 10 * 86400.0))

        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, 'activity.db')
            logger = ActivityLogger(db_path)
            try:
                with logger._lock:
                    logger._conn.executemany(
                        'INSERT INTO activity (time, user_id, event, capture, info) VALUES (?, ?, ?, ?, ?)',
                        [
                            (ts_old, 'u1', 'help', None, 'old'),
                            (ts_exact, 'u1', 'dig', None, 'boundary'),
                            (ts_recent, 'u1', 'gather', None, 'recent'),
                        ],
                    )
                    logger._conn.commit()

                deleted = logger.prune_old_records(max_age_days=CAPTURE_RETENTION_DAYS, now=fixed_now)
                self.assertEqual(deleted, 1)
                remaining = [r['info'] for r in logger.fetch_all()]
                self.assertEqual(remaining, ['boundary', 'recent'])
            finally:
                logger.close()

            # Closed logger must return 0 safely without raising
            self.assertEqual(logger.prune_old_records(max_age_days=30, now=fixed_now), 0)

    def test_prune_activity_db_deletes_old_and_handles_missing_or_empty_db(self):
        fixed_now = 1_800_000_000.0
        ts_old = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(fixed_now - 45 * 86400.0))
        ts_recent = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(fixed_now - 5 * 86400.0))

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Missing DB -> returns 0 and does not create file
            missing_db = os.path.join(tmp, 'missing.db')
            self.assertEqual(prune_activity_db(missing_db, max_age_days=30, now=fixed_now), 0)
            self.assertFalse(os.path.exists(missing_db))

            # 2. Uninitialized DB without activity table -> returns 0 safely
            empty_db = os.path.join(tmp, 'empty.db')
            conn = sqlite3.connect(empty_db)
            conn.close()
            self.assertEqual(prune_activity_db(empty_db, max_age_days=30, now=fixed_now), 0)

            # 3. Populated DB -> deletes >30d rows, keeps <=30d rows
            db_path = os.path.join(tmp, 'populated.db')
            logger = ActivityLogger(db_path)
            with logger._lock:
                logger._conn.executemany(
                    'INSERT INTO activity (time, user_id, event, capture, info) VALUES (?, ?, ?, ?, ?)',
                    [
                        (ts_old, 'u1', 'help', None, 'old1'),
                        (ts_old, 'u2', 'dig', None, 'old2'),
                        (ts_recent, 'u1', 'gather', None, 'fresh'),
                    ],
                )
                logger._conn.commit()
            logger.close()

            deleted = prune_activity_db(db_path, max_age_days=30, now=fixed_now)
            self.assertEqual(deleted, 2)

            logger2 = ActivityLogger(db_path)
            try:
                self.assertEqual([r['info'] for r in logger2.fetch_all()], ['fresh'])
            finally:
                logger2.close()

    def test_closed_logger_guards_insert_and_fetch(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = ActivityLogger(os.path.join(tmp, 'closed_guard.db'), user_id='u1')
            try:
                rec_id = logger._insert('help', None)
                self.assertGreater(rec_id, 0)
            finally:
                logger.close()
            self.assertEqual(logger._insert('help', None), 0)
            self.assertEqual(logger.fetch_all(), [])
            self.assertIsNone(logger.fetch_by_id(rec_id))

    def test_activity_logger_creates_indexes_on_fresh_and_legacy_db_and_prune_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Fresh DB has both expected indexes
            fresh_path = os.path.join(tmp, 'fresh.db')
            lg = ActivityLogger(fresh_path)
            try:
                rows = lg._conn.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type='index' AND tbl_name='activity'"
                ).fetchall()
                idx_names = {r['name'] for r in rows}
                self.assertIn('idx_activity_user_id_id', idx_names)
                self.assertIn('idx_activity_time', idx_names)
            finally:
                lg.close()

            # 2. Legacy DB without user_id/info columns migrates first, then creates both indexes
            legacy_path = os.path.join(tmp, 'legacy.db')
            conn = sqlite3.connect(legacy_path)
            conn.execute(
                'CREATE TABLE activity (id INTEGER PRIMARY KEY AUTOINCREMENT, '
                'time TEXT NOT NULL, event TEXT NOT NULL, capture TEXT)'
            )
            conn.execute(
                "INSERT INTO activity (time, event, capture) VALUES ('2026-01-01 00:00:00', 'help', NULL)"
            )
            conn.commit()
            conn.close()

            # prune_activity_db must NOT create indexes on legacy DB
            prune_activity_db(legacy_path, max_age_days=1000, now=1_800_000_000.0)
            conn = sqlite3.connect(legacy_path)
            pre_idx = {
                r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='activity'"
                ).fetchall()
            }
            conn.close()
            self.assertNotIn('idx_activity_user_id_id', pre_idx)
            self.assertNotIn('idx_activity_time', pre_idx)

            # Opening with ActivityLogger adds user_id/info and creates both indexes
            lg_legacy = ActivityLogger(legacy_path)
            try:
                rows = lg_legacy._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='activity'"
                ).fetchall()
                idx_names = {r['name'] for r in rows}
                self.assertIn('idx_activity_user_id_id', idx_names)
                self.assertIn('idx_activity_time', idx_names)
                self.assertEqual(len(lg_legacy.fetch_all()), 1)
            finally:
                lg_legacy.close()


if __name__ == '__main__':
    unittest.main()
