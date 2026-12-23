# -*- coding: utf-8 -*-
"""Tests for cooperative task cancellation (kill_event / TaskKilled)."""
import unittest

import numpy as np

from core.cancel import TaskKilled, kill_event
from tasks.base_task import BaseTask


class DummyDriver:
    def screenshot(self):
        return np.zeros((10, 10, 3), np.uint8)


class TestTaskCancellation(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def test_check_exists_raises_when_killed(self):
        task = BaseTask(DummyDriver())
        kill_event.set()
        with self.assertRaises(TaskKilled):
            task.check_exists('whatever.png')

    def test_wait_and_click_raises_when_killed(self):
        task = BaseTask(DummyDriver())
        kill_event.set()
        with self.assertRaises(TaskKilled):
            task.wait_and_click('whatever.png', timeout=2)

    def test_helpers_work_normally_when_not_killed(self):
        task = BaseTask(DummyDriver())
        # Noise screen + missing template: no match, but no exception either
        self.assertIsNone(task.check_exists('whatever.png'))
        self.assertFalse(task.wait_and_click('whatever.png', timeout=0.2))

    def test_check_text_exists_raises_when_killed(self):
        task = BaseTask(DummyDriver())
        kill_event.set()
        with self.assertRaises(TaskKilled):
            task.check_text_exists('whatever')

    def test_sleep_wakes_immediately_when_killed(self):
        import threading
        import time

        task = BaseTask(DummyDriver())

        def trigger():
            time.sleep(0.05)
            kill_event.set()

        t = threading.Thread(target=trigger, daemon=True)
        start = time.monotonic()
        t.start()
        with self.assertRaises(TaskKilled):
            task._sleep(5.0)
        elapsed = time.monotonic() - start
        t.join(timeout=1)
        self.assertLess(elapsed, 1.0)

    def test_per_task_kill_event_is_isolated_from_global(self):
        import threading

        ev_a = threading.Event()
        ev_b = threading.Event()
        task_a = BaseTask(DummyDriver(), kill_event=ev_a)
        task_b = BaseTask(DummyDriver(), kill_event=ev_b)

        ev_a.set()
        with self.assertRaises(TaskKilled):
            task_a._raise_if_killed()
        # Task B and global kill_event are unaffected
        task_b._raise_if_killed()
        self.assertFalse(kill_event.is_set())


if __name__ == '__main__':
    unittest.main()
