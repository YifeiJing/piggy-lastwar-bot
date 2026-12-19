# -*- coding: utf-8 -*-
"""Unit tests for the SQLite activity logger and dig captures."""
import logging
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

from core.logger import ActivityLogger, read_recent_logs, save_capture, setup_file_logging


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


if __name__ == '__main__':
    unittest.main()
