# -*- coding: utf-8 -*-
"""Dry-run tests: engine control plane + full game loop, no device, no Telegram.

Run from the project root:
    venv/bin/python -m unittest discover -s tests -v
"""
import os
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

import core.engine as engine_mod
from config import ASSETS_DIR
from core.cancel import TaskKilled, kill_event
from core.engine import BotEngine
from core.logger import ActivityLogger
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


class FakeDriver:
    """Mimics AdbDriver without adb: random-noise fake screen, records inputs.

    Default shape (900, 1600, 3) is a "home screen"; pass (1600, 900, 3) for
    a game screen (GameLaunchTask's "game running" check)."""

    def __init__(self, screen_shape=(900, 1600, 3)):
        self._rng = np.random.RandomState(42)
        self._shape = screen_shape
        self.taps = []
        self.screenshots = 0
        self.backs = 0

    def screenshot(self):
        self.screenshots += 1
        return self._rng.randint(0, 256, self._shape, dtype=np.uint8)

    def tap(self, x, y, **kwargs):
        self.taps.append((x, y))

    def swipe(self, *args, **kwargs):
        pass

    def press_back(self):
        self.backs += 1


class QuietEngine(BotEngine):
    """Engine whose game cycle is a no-op — for testing the control plane only."""

    def __init__(self, driver, logger=None):
        super().__init__(driver, cycle_interval=0.2, logger=logger)

    def _game_cycle(self):
        pass


class FakeResultTask:
    """Stand-in for a real task class: returns a fixed result instantly."""

    def __init__(self, driver, result=False):
        self.driver = driver
        self.result = result
        self._notifier = None

    def set_notifier(self, fn):
        self._notifier = fn

    def run(self, *args, **kwargs):
        return self.result


def make_task_class(result):
    return lambda driver: FakeResultTask(driver, result)


def wait_for(predicate, timeout=10.0, interval=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


class EngineTestCase(unittest.TestCase):
    def setUp(self):
        kill_event.clear()
        self.driver = FakeDriver()
        self.messages = []
        self._tmp = tempfile.TemporaryDirectory()
        self.logger = ActivityLogger(os.path.join(self._tmp.name, 'activity.db'))
        self.engine = self.make_engine()
        self.engine.set_notifier(self.messages.append)
        self._orig_tasks = {
            name: getattr(engine_mod, name)
            for name in ('AllianceHelpTask', 'DigTask', 'ExitStuckStateTask', 'LuckyGiftTask', 'GameLaunchTask', 'JoinRallyTask')
        }

    def make_engine(self):
        return QuietEngine(self.driver, logger=self.logger)

    def tearDown(self):
        self.engine.exit_event.set()
        if self.engine._thread:
            self.engine._thread.join(timeout=5)
        for name, cls in self._orig_tasks.items():
            setattr(engine_mod, name, cls)
        engine_mod.TASK_MAP['help'] = self._orig_tasks['AllianceHelpTask']
        engine_mod.TASK_MAP['dig'] = self._orig_tasks['DigTask']
        engine_mod.TASK_MAP['lucky_gift'] = self._orig_tasks['LuckyGiftTask']
        engine_mod.TASK_MAP['launch'] = self._orig_tasks['GameLaunchTask']
        engine_mod.TASK_MAP['rally'] = self._orig_tasks['JoinRallyTask']
        kill_event.clear()
        self.logger.close()
        self._tmp.cleanup()


class TestStateMachine(EngineTestCase):
    def test_status_and_guard_transitions(self):
        e = self.engine
        e.start()
        self.assertEqual(e.status, 'STOPPED')  # starts stopped

        e.start_loop()
        self.assertEqual(e.status, 'RUNNING')
        e.start_loop()     # guard: already running
        e.pause()
        self.assertEqual(e.status, 'PAUSED')
        e.pause()          # guard: already paused
        e.resume()
        self.assertEqual(e.status, 'RUNNING')
        e.resume()         # guard: not paused
        e.stop_loop()
        self.assertEqual(e.status, 'STOPPED')
        e.stop_loop()      # guard: already stopped
        e.start_loop()
        self.assertEqual(e.status, 'RUNNING')

        # Filter out the dynamic settings summary emitted after each start_loop()
        non_settings = [m for m in self.messages if not m.startswith('User ID:')]
        settings_msgs = [m for m in self.messages if m.startswith('User ID:')]
        self.assertEqual(len(settings_msgs), 2)
        self.assertTrue(all('Status: RUNNING' in m for m in settings_msgs))
        self.assertEqual(non_settings, [
            '▶️ Auto loop started.',
            'ℹ️ Auto loop is already running.',
            '⏸️ Paused. Send /resume to continue.',
            'ℹ️ Auto loop is not running.',
            '▶️ Resumed.',
            'ℹ️ Auto loop is not paused.',
            '⏹️ Auto loop stopped. Send /start to resume.',
            'ℹ️ Auto loop is already stopped.',
            '▶️ Auto loop started.',
        ])

    def test_run_task_queued_and_executed(self):
        e = self.engine
        e.start()
        engine_mod.TASK_MAP['help'] = make_task_class(True)

        e.run_task('help')
        self.assertIn("🕒 Task 'help' queued — it will run when the current task finishes.", self.messages)

        # The engine thread drains the queue even while running.
        self.assertTrue(wait_for(
            lambda: any("✅ Task 'help' succeeded." == m for m in self.messages), timeout=5))

        e.run_task('nope')
        self.assertIn(
            f"❓ Unknown task 'nope'. Available: {', '.join(engine_mod.TASK_MAP)}",
            self.messages,
        )

    def test_run_task_reports_failure(self):
        e = self.engine
        e.start()
        engine_mod.TASK_MAP['help'] = make_task_class(False)

        e.run_task('help')
        self.assertTrue(wait_for(
            lambda: any("❌ Task 'help' failed." == m for m in self.messages), timeout=5))


class StuckEngine(BotEngine):
    """Real loop flow, but logout detection is controlled."""

    def __init__(self, driver, logout=False, logger=None, recover_mode='off'):
        super().__init__(driver, cycle_interval=0.2, logger=logger, recover_mode=recover_mode)
        self._logout = logout

    def _detect_logout(self, screen, check_ocr=False):
        return self._logout


class TestLoopRecovery(EngineTestCase):
    def make_engine(self):
        return StuckEngine(self.driver, logger=self.logger)

    def _patch_tasks(self):
        engine_mod.AllianceHelpTask = make_task_class(False)
        engine_mod.DigTask = make_task_class(False)
        engine_mod.ExitStuckStateTask = make_task_class(False)

    def test_stuck_detection_stops_loop_and_notifies(self):
        self._patch_tasks()
        e = self.engine
        e.start()
        e.start_loop()

        self.assertTrue(wait_for(e.stop_event.is_set, timeout=10))
        self.assertIn('⚠️ Stuck state detected and recovery failed — auto loop stopped. Send /start to resume.', self.messages)
        self.assertEqual(e.status, 'STOPPED')
        self.assertEqual(e.stats.alliance_help_count, 0)
        # The loop thread stays alive so manual /run and /start keep working.
        self.assertTrue(e._thread.is_alive())

    def test_logout_detection_stops_loop_and_notifies(self):
        # Logout detection runs on game screens only, so use a game-shaped
        # driver (home-screen frames skip detection and stop via stuck check).
        game_driver = FakeDriver(screen_shape=(1600, 900, 3))
        e = StuckEngine(game_driver, logout=True, logger=self.logger)
        e.set_notifier(self.messages.append)
        self.engine = e
        self._patch_tasks()
        e.start()
        e.start_loop()

        self.assertTrue(wait_for(e.stop_event.is_set, timeout=10))
        self.assertIn(
            '⚠️ Logout / other-device login detected — auto loop hard-stopped '
            '(recovery disabled). Send /start to resume.',
            self.messages,
        )
        self.assertTrue(e._logout_locked)
        self.assertEqual(game_driver.taps, [(450, 900)])
        self.assertEqual(e.status, 'STOPPED')


class TestKillTask(EngineTestCase):
    def test_kill_rescues_dead_loop_task(self):
        class DeadLoopTask:
            def __init__(self, driver):
                self._kill_event = kill_event

            def set_kill_event(self, ev):
                self._kill_event = ev

            def run(self):
                while True:
                    if self._kill_event.is_set():
                        raise TaskKilled('killed by user')
                    time.sleep(0.01)

        engine_mod.TASK_MAP['help'] = DeadLoopTask
        e = self.engine
        e.start()

        e.run_task('help')
        self.assertTrue(wait_for(
            lambda: any('▶️ Starting task: help' == m for m in self.messages), timeout=5))

        e.kill_task()
        self.assertTrue(wait_for(
            lambda: any("🗡️ Task 'help' killed." == m for m in self.messages), timeout=5))

        # The engine thread survives the kill; loop remains in stopped state
        # (engine started stopped — only /start changes that).
        self.assertTrue(e._thread.is_alive())
        self.assertIsNone(e.current_task)
        self.assertEqual(e.status, 'STOPPED')

    def test_kill_with_no_running_task_reports_idle(self):
        e = self.engine
        e.start()
        e.kill_task()
        self.assertIn('ℹ️ No task is currently running.', self.messages)
        self.assertFalse(e.kill_event.is_set())


class TestFullDryRun(EngineTestCase):
    """End-to-end: real engine, real tasks, real template matcher, fake screen."""

    def make_engine(self):
        return BotEngine(self.driver, cycle_interval=0.5, logger=self.logger, recover_mode='off')

    def test_real_cycle_on_fake_screen_terminates_cleanly(self):
        e = self.engine
        e.start()
        e.start_loop()

        # On a noise screen no template ever matches: the cycle should detect
        # the "stuck" state, fail to recover, stop the loop — and never crash.
        self.assertTrue(wait_for(e.stop_event.is_set, timeout=30))
        self.assertGreater(self.driver.screenshots, 0)
        self.assertIn('⚠️ Stuck state detected and recovery failed — auto loop stopped. Send /start to resume.', self.messages)
        self.assertTrue(e._thread.is_alive())

        # A /start resumes the cycle after the stop.
        e.start_loop()
        self.assertEqual(e.status, 'RUNNING')


class CanvasDriver:
    """FakeDriver variant returning a fixed game canvas; counts screenshots.

    Canvas shape (1600, 900, 3) = "game running" per GameLaunchTask's check."""

    def __init__(self, canvas):
        self.canvas = canvas
        self.taps = []
        self.screenshots = 0

    def screenshot(self):
        self.screenshots += 1
        return self.canvas

    def tap(self, x, y, **kwargs):
        self.taps.append((x, y))

    def swipe(self, *args, **kwargs):
        pass

    def press_back(self):
        pass


def paste_template(canvas, asset_name, x, y):
    """Paste a real template asset onto the canvas and return it.

    Default cv2.imread (3-channel) matches how TemplateMatcher reads templates."""
    img = cv2.imread(os.path.join(ASSETS_DIR, asset_name))
    h, w = img.shape[:2]
    canvas[y:y + h, x:x + w] = img
    return img


class TestSingleScreenshotCycle(unittest.TestCase):
    """One cycle = one screenshot: launch check, logout check, trigger
    detection, the action itself and the stuck check all share a single frame
    (see BotEngine._cycle_tasks)."""

    def setUp(self):
        kill_event.clear()
        self._tmp = tempfile.TemporaryDirectory()
        self.logger = ActivityLogger(os.path.join(self._tmp.name, 'activity.db'))

    def tearDown(self):
        kill_event.clear()
        self.logger.close()
        self._tmp.cleanup()

    @staticmethod
    def _blank_canvas():
        return np.zeros((1600, 900, 3), dtype=np.uint8)

    def _engine(self, driver):
        e = BotEngine(driver, cycle_interval=1.0, logger=self.logger, recover_mode='off')
        e.set_notifier(lambda text: None)
        e.stop_event.clear()  # engines start in STOPPED state
        return e

    def test_idle_canvas_uses_one_screenshot(self):
        driver = CanvasDriver(self._blank_canvas())
        e = self._engine(driver)
        e._cycle_tasks()
        self.assertEqual(driver.screenshots, 1)
        self.assertEqual(driver.taps, [])
        self.assertTrue(e.stop_event.is_set())  # stuck stop on a blank frame

    def test_help_trigger_taps_with_one_screenshot(self):
        # Paste base_btn (active game indicator) + help_btn inside its scan area (645, 1060, 960, 1190).
        driver = CanvasDriver(self._blank_canvas())
        paste_template(driver.canvas, 'base_btn.png', 50, 50)
        img = paste_template(driver.canvas, 'help_btn.png', 645, 1060)
        e = self._engine(driver)
        e._cycle_tasks()
        self.assertEqual(driver.screenshots, 1)
        self.assertEqual(driver.taps, [(645 + img.shape[1] // 2, 1060 + img.shape[0] // 2)])
        self.assertEqual(e.stats.alliance_help_count, 1)
        self.assertFalse(e.stop_event.is_set())  # no stuck re-check after an action

    def test_first_detector_wins(self):
        # CYCLE_DETECTORS order is dig > lucky_gift > rally > congratulations > help:
        # with both triggers on screen, dig acts and the rest wait for the next cycle.
        driver = CanvasDriver(self._blank_canvas())
        paste_template(driver.canvas, 'base_btn.png', 50, 50)
        paste_template(driver.canvas, 'extravacator_notification.png', 600, 1300)
        paste_template(driver.canvas, 'help_btn.png', 645, 1060)
        orig_dig = engine_mod.TASK_MAP['dig']
        engine_mod.TASK_MAP['dig'] = make_task_class(True)
        try:
            e = self._engine(driver)
            e._cycle_tasks()
        finally:
            engine_mod.TASK_MAP['dig'] = orig_dig
        self.assertEqual(e.stats.dig_count, 1)
        self.assertEqual(e.stats.alliance_help_count, 0)
        self.assertEqual(driver.taps, [])  # fake dig task acts without tapping
        self.assertEqual(driver.screenshots, 1)


class TestRallyWiring(EngineTestCase):
    """JoinRallyTask integration: DB records, toggle control, manual run."""

    def test_rally_success_recorded_with_info(self):
        class FakeRallyTask:
            last_join_info = 'DE Lv.26'

            def __init__(self, driver, rally_preference):
                self.driver = driver
                self.rally_preference = rally_preference

            def run(self, *args, **kwargs):
                return ('DE', 26, True)

        engine_mod.TASK_MAP['rally'] = FakeRallyTask
        e = self.engine
        e.start()

        e.run_task('rally')
        self.assertTrue(wait_for(
            lambda: any("✅ Task 'rally' succeeded." == m for m in self.messages), timeout=5))

        records = self.logger.fetch_all()
        self.assertEqual([r['event'] for r in records], ['rally'])
        self.assertEqual(records[0]['info'], 'DE Lv.26')
        self.assertIsNone(records[0]['capture'])

    def test_run_task_receives_rally_preference(self):
        seen = []

        class FakeRallyTask:
            def __init__(self, driver, rally_preference):
                seen.append(rally_preference)

            def run(self, *args, **kwargs):
                return False

        engine_mod.TASK_MAP['rally'] = FakeRallyTask
        e = self.engine
        e.start()

        e.run_task('rally')
        self.assertTrue(wait_for(
            lambda: any("❌ Task 'rally' failed." == m for m in self.messages), timeout=5))
        self.assertEqual(seen, [e._rally_preference])

    def test_rally_toggle_control(self):
        e = self.engine
        e.disable_task('rally')
        self.assertTrue(any("Cycle task 'rally' disabled" in m for m in self.messages), self.messages)
        self.assertIn('❌ rally', e.format_tasks())
        # Direct enable_task('rally') is rejected without enabling rally or disabling gather
        e.enable_task('rally')
        self.assertTrue(any("Direct '/enable rally' is disabled" in m for m in self.messages), self.messages)
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertIn('gather', e.enabled_tasks)
        # Enabling a specific rally sub-task (or via set_DE_preference) activates rally & disables gather
        self.assertTrue(e.set_DE_preference(True, 15, 30))
        self.assertNotIn('gather', e.enabled_tasks)
        self.assertIn('✅ rally  - DE (Lv 15-30, sq2/3) enabled', e.format_tasks())


class TestActivityRecording(EngineTestCase):
    def _read_records(self):
        return self.logger.fetch_all()

    def test_queued_help_and_dig_are_recorded_with_capture(self):
        class FakeDigTask:
            last_capture_id = 'dig_20260908_120000_000000.jpg'

            def __init__(self, driver):
                pass

            def run(self):
                return True

        engine_mod.TASK_MAP['help'] = make_task_class(True)
        engine_mod.TASK_MAP['dig'] = FakeDigTask
        e = self.engine
        e.start()

        e.run_task('help')
        e.run_task('dig')
        self.assertTrue(wait_for(
            lambda: any("✅ Task 'dig' succeeded." == m for m in self.messages), timeout=5))

        records = self._read_records()
        self.assertEqual([r['event'] for r in records], ['help', 'dig'])
        self.assertIn('time', records[0])
        self.assertEqual(records[1]['capture'], 'dig_20260908_120000_000000.jpg')

    def test_failed_task_is_not_recorded(self):
        engine_mod.TASK_MAP['help'] = make_task_class(False)
        e = self.engine
        e.start()

        e.run_task('help')
        self.assertTrue(wait_for(
            lambda: any("❌ Task 'help' failed." == m for m in self.messages), timeout=5))

        self.assertEqual(self._read_records(), [])

    def test_lucky_gift_recorded_with_capture(self):
        class FakeLuckyTask:
            last_capture_id = 'lucky_gift_20260908_120000_000000.jpg'

            def __init__(self, driver):
                pass

            def run(self):
                return True

        engine_mod.TASK_MAP['lucky_gift'] = FakeLuckyTask
        e = self.engine
        e.start()

        e.run_task('lucky_gift')
        self.assertTrue(wait_for(
            lambda: any("✅ Task 'lucky_gift' succeeded." == m for m in self.messages), timeout=5))

        records = self._read_records()
        self.assertEqual([r['event'] for r in records], ['lucky_gift'])
        self.assertEqual(records[0]['capture'], 'lucky_gift_20260908_120000_000000.jpg')

    def test_launch_recorded_only_when_game_was_started(self):
        class FakeLaunchTask:
            def __init__(self, driver, just_launched):
                self.just_launched = just_launched

            def run(self):
                return True

        e = self.engine
        e.start()

        # Game already running: task succeeds but nothing is recorded
        engine_mod.TASK_MAP['launch'] = lambda d: FakeLaunchTask(d, False)
        e.run_task('launch')
        self.assertTrue(wait_for(
            lambda: any("✅ Task 'launch' succeeded." == m for m in self.messages), timeout=5))
        self.assertEqual(self._read_records(), [])

        # Game actually launched: a 'launch' record is appended
        engine_mod.TASK_MAP['launch'] = lambda d: FakeLaunchTask(d, True)
        e.run_task('launch')
        self.assertTrue(wait_for(
            lambda: len(self._read_records()) == 1, timeout=5))
        records = self._read_records()
        self.assertEqual(records[0]['event'], 'launch')
        self.assertIsNone(records[0]['capture'])

    def test_photo_notifier_fired_on_successful_capture_tasks(self):
        class FakeCaptureTask:
            last_capture_id = 'fake.jpg'

            def __init__(self, driver):
                pass

            def run(self):
                return True

        engine_mod.TASK_MAP['dig'] = FakeCaptureTask
        engine_mod.TASK_MAP['lucky_gift'] = FakeCaptureTask
        photos = []
        self.engine.set_photo_notifier(lambda name, capture: photos.append((name, capture)))
        e = self.engine
        e.start()

        e.run_task('dig')
        e.run_task('lucky_gift')
        self.assertTrue(wait_for(lambda: len(photos) == 2, timeout=5))
        self.assertEqual(photos, [('dig', 'fake.jpg'), ('lucky_gift', 'fake.jpg')])

    def test_photo_notifier_not_fired_on_failure(self):
        class FakeFailTask:
            last_capture_id = 'fake.jpg'

            def __init__(self, driver):
                pass

            def run(self):
                return False

        engine_mod.TASK_MAP['dig'] = FakeFailTask
        photos = []
        self.engine.set_photo_notifier(lambda name, capture: photos.append((name, capture)))
        e = self.engine
        e.start()

        e.run_task('dig')
        self.assertTrue(wait_for(
            lambda: any("❌ Task 'dig' failed." == m for m in self.messages), timeout=5))
        time.sleep(0.3)
        self.assertEqual(photos, [])


class TestPhase1EngineRegressions(EngineTestCase):
    def make_engine(self):
        e = BotEngine(self.driver, cycle_interval=0.1, logger=self.logger)
        e._sleep = lambda _seconds: None  # instant backoff in unit tests
        return e

    def test_logout_detected_even_when_home_buttons_hidden_and_no_tap_when_stopping(self):
        driver = CanvasDriver(np.zeros((1600, 900, 3), dtype=np.uint8))
        e = StuckEngine(driver, logout=True, logger=self.logger)
        e.set_notifier(self.messages.append)
        e.stop_event.clear()
        e.is_fresh_start = False  # steady-state logout -> stop WITHOUT tapping (450, 900)
        e._cycle_tasks()
        self.assertTrue(e.stop_event.is_set())
        self.assertTrue(e._logout_locked)
        self.assertEqual(driver.taps, [])
        self.assertIn(
            '⚠️ Logout / other-device login detected — auto loop hard-stopped '
            '(recovery disabled). Send /start to resume.',
            self.messages,
        )

    def test_consecutive_screenshot_none_triggers_circuit_breaker(self):
        class NoneDriver:
            def screenshot(self):
                return None

        e = BotEngine(NoneDriver(), cycle_interval=0.1, logger=self.logger, recover_mode='off')
        e._sleep = lambda _seconds: None
        e.set_notifier(self.messages.append)
        e.stop_event.clear()

        for _ in range(BotEngine.MAX_CONSECUTIVE_SCREENSHOT_FAILURES - 1):
            e._cycle_tasks()
            self.assertFalse(e.stop_event.is_set())

        e._cycle_tasks()
        self.assertTrue(e.stop_event.is_set())
        self.assertTrue(any('Screenshot failed' in m for m in self.messages))

    def test_consecutive_cycle_exceptions_trigger_circuit_breaker(self):
        class ExplodingDriver:
            def screenshot(self):
                raise RuntimeError('boom')

        e = BotEngine(ExplodingDriver(), cycle_interval=0.1, logger=self.logger)
        e._sleep = lambda _seconds: None
        e.set_notifier(self.messages.append)
        e.stop_event.clear()

        for _ in range(BotEngine.MAX_CONSECUTIVE_ERRORS - 1):
            e._game_cycle()
            self.assertFalse(e.stop_event.is_set())

        e._game_cycle()
        self.assertTrue(e.stop_event.is_set())
        self.assertTrue(any('consecutive cycle errors' in m for m in self.messages))

    def test_set_image_notifier_propagates_to_task_instances_and_manual_run(self):
        e = self.engine
        received = []
        fn = lambda name, img: received.append((name, img))
        e.set_image_notifier(fn)
        self.assertIs(e._task_instances['dig']._image_notifier, fn)

        seen_notifiers = []

        class InspectTask:
            def __init__(self, driver):
                self._img_fn = None

            def set_image_notifier(self, cb):
                self._img_fn = cb

            def run(self):
                seen_notifiers.append(self._img_fn)
                return True

        engine_mod.TASK_MAP['help'] = InspectTask
        e._run_task_once('help')
        self.assertEqual(seen_notifiers, [fn])


class RecoverDriver:
    """Fake driver supporting press_back, restart_app, reconnect, and scripted frames."""

    def __init__(self, frames=None):
        self._default = np.zeros((1600, 900, 3), dtype=np.uint8)
        self._frames = list(frames) if frames is not None else []
        self.taps = []
        self.backs = 0
        self.restarts = []
        self.reconnects = 0

    def screenshot(self):
        if self._frames:
            return self._frames.pop(0)
        return self._default

    def tap(self, x, y, **kwargs):
        self.taps.append((x, y))
        return True

    def press_back(self):
        self.backs += 1
        return True

    def restart_app(self, package, delay=2.0):
        self.restarts.append(package)
        return True

    def reconnect(self):
        self.reconnects += 1
        return True


class FakeOCRTexts:
    def __init__(self, seq):
        self._seq = list(seq)
        self.calls = 0

    def extract_texts(self, image, scan_area=None):
        self.calls += 1
        if len(self._seq) > 1:
            return self._seq.pop(0)
        return list(self._seq[0]) if self._seq else []

    def check_text_exists(self, image, target_text, scan_area=None):
        return any(target_text in t for t in self.extract_texts(image, scan_area))

    def get_text_position(self, image, target_text, scan_area=None):
        return None


class TestRecoverAndLogoutGuards(EngineTestCase):
    def make_engine(self):
        return BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, recover_mode='safe')

    def _build(self, driver, mode='safe', ocr_seq=None, game_package='com.fun.lastwar.gp'):
        e = BotEngine(
            driver,
            cycle_interval=0.1,
            logger=self.logger,
            recover_mode=mode,
            game_package=game_package,
        )
        e._sleep = lambda _seconds: None
        e.set_notifier(self.messages.append)
        e.ocr_engine = FakeOCRTexts(ocr_seq if ocr_seq is not None else [[]])
        e.stop_event.clear()
        e.is_fresh_start = False
        return e

    def test_recover_mode_api_and_status_icons(self):
        e = self._build(RecoverDriver(), mode='safe')
        self.assertEqual(e.recover_mode, 'safe')
        self.assertIn('✅ Recover: safe', e.format_recover_status())
        self.assertIn('✅ recover: safe', e.format_tasks())

        self.assertTrue(e.set_recover_mode('FULL'))
        self.assertEqual(e.recover_mode, 'full')
        self.assertFalse(e.set_recover_mode('bogus'))
        self.assertEqual(e.recover_mode, 'full')
        status = e.format_recover_status()
        self.assertIn('✅ Recover: full', status)
        self.assertIn('0/3', status)
        self.assertIn('✅ recover: full', e.format_tasks())

        self.assertTrue(e.set_recover_mode('off'))
        self.assertEqual(e.recover_mode, 'off')
        self.assertIn('❌ Recover: off', e.format_recover_status())
        self.assertIn('❌ recover: off', e.format_tasks())

    def test_stuck_escalation_off_vs_safe_vs_full(self):
        engine_mod.ExitStuckStateTask = make_task_class(False)

        # 1. 'off': immediate stop, 0 backs, 0 restarts
        drv_off = RecoverDriver()
        e_off = self._build(drv_off, mode='off')
        e_off._handle_stuck_recovery(drv_off.screenshot())
        self.assertTrue(e_off.stop_event.is_set())
        self.assertEqual(drv_off.backs, 0)
        self.assertEqual(drv_off.restarts, [])

        # 2. 'safe': attempt 1 wait -> attempts 2..4 press_back (3x) -> attempt 5 stop (0 restarts)
        drv_safe = RecoverDriver()
        e_safe = self._build(drv_safe, mode='safe')
        frame = drv_safe.screenshot()
        e_safe._handle_stuck_recovery(frame)  # attempt 1: wait
        self.assertEqual(drv_safe.backs, 0)
        self.assertFalse(e_safe.stop_event.is_set())
        for expected_backs in (1, 2, 3):
            e_safe._handle_stuck_recovery(frame)
            self.assertEqual(drv_safe.backs, expected_backs)
            self.assertFalse(e_safe.stop_event.is_set())
        e_safe._handle_stuck_recovery(frame)  # attempt 5: stop in safe mode
        self.assertTrue(e_safe.stop_event.is_set())
        self.assertEqual(drv_safe.restarts, [])
        self.assertTrue(any("exhausted in 'safe' mode" in m for m in self.messages))

        # 3. 'full': attempt 5 restarts app and resumes when _is_game_ready returns True
        drv_full = RecoverDriver()
        e_full = self._build(drv_full, mode='full')
        e_full._consecutive_stuck = 1 + BotEngine.MAX_STUCK_BACK_ATTEMPTS  # next call is attempt 5

        class ReadyLaunch:
            def __init__(self, driver):
                pass

            def _is_game_ready(self, img):
                return True

        engine_mod.GameLaunchTask = ReadyLaunch
        e_full._handle_stuck_recovery(frame)
        self.assertEqual(drv_full.restarts, ['com.fun.lastwar.gp'])
        self.assertFalse(e_full.stop_event.is_set())
        self.assertEqual(e_full._consecutive_stuck, 0)
        self.assertTrue(any('Game restarted and recovered' in m for m in self.messages))

    def test_ocr_logout_blocks_exit_stuck_press_back_and_restart(self):
        # 1. OCR keyword ('其他裝置') blocks ExitStuckStateTask from tapping before stuck recovery
        drv = RecoverDriver()
        e = self._build(drv, mode='full', ocr_seq=[['您的帳號已在其他裝置登入']])
        exit_called = []

        class SpyExitStuck:
            def __init__(self, driver):
                pass

            def run(self, screen=None):
                exit_called.append(True)
                return True

        engine_mod.GameLaunchTask = make_task_class(False)
        engine_mod.ExitStuckStateTask = SpyExitStuck
        e._cycle_tasks()
        self.assertTrue(e.stop_event.is_set())
        self.assertTrue(e._logout_locked)
        self.assertEqual(exit_called, [])
        self.assertEqual(drv.taps, [])
        self.assertEqual(drv.backs, 0)
        self.assertEqual(drv.restarts, [])

        # 2. OCR keyword ('another device') blocks press_back even if is_fresh_start=True
        drv2 = RecoverDriver()
        e2 = self._build(drv2, mode='safe', ocr_seq=[[], ['Logged in on another device']])
        e2.is_fresh_start = True
        e2._consecutive_stuck = 1  # next call is attempt 2 (press_back)
        e2._handle_stuck_recovery(drv2.screenshot())
        self.assertTrue(e2.stop_event.is_set())
        self.assertTrue(e2._logout_locked)
        self.assertEqual(drv2.taps, [])
        self.assertEqual(drv2.backs, 0)

        # 3. OCR keyword blocks restart_app AND aborts mid-boot polling without tapping/restarting
        drv3 = RecoverDriver()
        e3 = self._build(drv3, mode='full', ocr_seq=[[], ['其他裝置登入']])
        e3.is_fresh_start = True
        e3._consecutive_stuck = 1 + BotEngine.MAX_STUCK_BACK_ATTEMPTS
        e3._handle_stuck_recovery(drv3.screenshot())
        self.assertTrue(e3.stop_event.is_set())
        self.assertTrue(e3._logout_locked)
        self.assertEqual(drv3.taps, [])
        self.assertEqual(drv3.restarts, [])

        # 4. Mid-boot polling catches logout OCR and hard-stops without tapping
        drv4 = RecoverDriver()
        e4 = self._build(drv4, mode='full', ocr_seq=[[], [], ['您的帳號已在其他設備登入']])
        e4.is_fresh_start = True
        e4._consecutive_stuck = 1 + BotEngine.MAX_STUCK_BACK_ATTEMPTS

        class NotReadyLaunch:
            def __init__(self, driver):
                pass

            def _is_game_ready(self, img):
                return False

        engine_mod.GameLaunchTask = NotReadyLaunch
        e4._handle_stuck_recovery(drv4.screenshot())
        self.assertEqual(drv4.restarts, ['com.fun.lastwar.gp'])
        self.assertTrue(e4.stop_event.is_set())
        self.assertTrue(e4._logout_locked)
        self.assertEqual(drv4.taps, [])

        # 5. Once _logout_locked, _cycle_tasks() immediately stops without touching driver
        drv5 = RecoverDriver()
        e5 = self._build(drv5, mode='full')
        e5._logout_locked = True
        e5._cycle_tasks()
        self.assertTrue(e5.stop_event.is_set())
        self.assertEqual(drv5.taps, [])

    def test_safe_mode_launcher_guard_vs_fresh_start_and_full_mode(self):
        seen_allow = []

        class SpyLauncherTask:
            def __init__(self, driver):
                self.just_launched = False

            def is_on_launcher(self, img):
                return True

            def run(self, screen=None, allow_launch=True):
                seen_allow.append(allow_launch)
                if allow_launch:
                    self.just_launched = True
                    return True
                return False

        engine_mod.GameLaunchTask = SpyLauncherTask

        # Steady-state 'safe': allow_launch=False -> stops cleanly without relaunching
        drv = RecoverDriver()
        e = self._build(drv, mode='safe')
        e.is_fresh_start = False
        e._cycle_tasks()
        self.assertEqual(seen_allow[-1], False)
        self.assertTrue(e.stop_event.is_set())
        self.assertTrue(any("relaunch skipped in 'safe' mode" in m for m in self.messages))

        # Fresh start in 'safe': allow_launch=True
        e2 = self._build(RecoverDriver(), mode='safe')
        e2.is_fresh_start = True
        e2._cycle_tasks()
        self.assertEqual(seen_allow[-1], True)
        self.assertFalse(e2.stop_event.is_set())

        # Steady-state 'full': allow_launch=True
        e3 = self._build(RecoverDriver(), mode='full')
        e3.is_fresh_start = False
        e3._cycle_tasks()
        self.assertEqual(seen_allow[-1], True)
        self.assertFalse(e3.stop_event.is_set())

    def test_full_mode_enforces_hourly_restart_cap(self):
        drv = RecoverDriver()
        e = self._build(drv, mode='full')
        now = time.time()
        e._restart_timestamps = [now - 100, now - 50, now - 10]  # 3/hr already used
        e._consecutive_stuck = 1 + BotEngine.MAX_STUCK_BACK_ATTEMPTS
        e._handle_stuck_recovery(drv.screenshot())
        self.assertTrue(e.stop_event.is_set())
        self.assertEqual(drv.restarts, [])
        self.assertTrue(any('Restart limit reached' in m for m in self.messages))

    def test_safe_mode_reconnects_on_none_screenshot_and_notifies_recovery(self):
        valid_frame = np.zeros((1600, 900, 3), dtype=np.uint8)
        frames = [None] * BotEngine.MAX_CONSECUTIVE_SCREENSHOT_FAILURES + [valid_frame]
        drv = RecoverDriver(frames=frames)
        e = self._build(drv, mode='safe')
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        for _ in range(BotEngine.MAX_CONSECUTIVE_SCREENSHOT_FAILURES):
            e._cycle_tasks()
            self.assertFalse(e.stop_event.is_set())
        self.assertEqual(drv.reconnects, BotEngine.MAX_CONSECUTIVE_SCREENSHOT_FAILURES)
        self.assertTrue(any('driver disconnected' in m for m in self.messages))

        # Next valid frame clears disconnect state and emits recovery notice
        e._cycle_tasks()
        self.assertTrue(any('Driver reconnected' in m for m in self.messages))
        self.assertEqual(e._consecutive_screenshot_failures, 0)


class TestPhase2EngineFeatures(EngineTestCase):
    def make_engine(self):
        return BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, recover_mode='safe')

    def test_two_engine_kill_event_isolation(self):
        started_a = threading.Event()
        started_b = threading.Event()
        release_b = threading.Event()
        killed_by = []

        class BlockingTask:
            def __init__(self, driver):
                self.driver = driver
                self._kill_event = None

            def set_kill_event(self, ev):
                self._kill_event = ev

            def run(self):
                tag = self.driver.tag
                (started_a if tag == 'A' else started_b).set()
                while not (tag == 'B' and release_b.is_set()):
                    if self._kill_event is not None and self._kill_event.is_set():
                        killed_by.append(tag)
                        raise TaskKilled(f'{tag} killed')
                    time.sleep(0.01)
                return True

        drv_a = RecoverDriver()
        drv_a.tag = 'A'
        drv_b = RecoverDriver()
        drv_b.tag = 'B'
        msgs_a, msgs_b = [], []
        eng_a = BotEngine(drv_a, cycle_interval=0.2, logger=self.logger, user_id='acctA')
        eng_b = BotEngine(drv_b, cycle_interval=0.2, logger=self.logger, user_id='acctB')
        eng_a.set_notifier(msgs_a.append)
        eng_b.set_notifier(msgs_b.append)
        self.assertIsNot(eng_a.kill_event, eng_b.kill_event)

        engine_mod.TASK_MAP['help'] = BlockingTask
        try:
            eng_a.start()
            eng_b.start()
            eng_a.run_task('help')
            eng_b.run_task('help')
            self.assertTrue(started_a.wait(timeout=5))
            self.assertTrue(started_b.wait(timeout=5))

            # Kill Engine A only: Engine B must NOT be killed, and clearing B's event must not affect A
            eng_a.kill_task()
            self.assertTrue(wait_for(lambda: any("Task 'help' killed." in m for m in msgs_a), timeout=5))
            self.assertEqual(killed_by, ['A'])
            self.assertFalse(eng_b.kill_event.is_set())
            self.assertEqual(eng_b.current_task, 'help')

            # Now release Engine B cleanly and verify it finishes normally
            release_b.set()
            self.assertTrue(wait_for(lambda: any("Task 'help' succeeded." in m for m in msgs_b), timeout=5))
        finally:
            release_b.set()
            eng_a.exit_event.set()
            eng_b.exit_event.set()
            if eng_a._thread:
                eng_a._thread.join(timeout=5)
            if eng_b._thread:
                eng_b._thread.join(timeout=5)

    def test_black_frame_watchdog_threshold_and_dark_ui_exemption(self):
        all_black = np.zeros((1600, 900, 3), dtype=np.uint8)
        dark_with_icon = np.zeros((1600, 900, 3), dtype=np.uint8)
        dark_with_icon[50:80, 50:80] = 255  # mean < 1.0, max == 255

        drv = RecoverDriver(frames=[all_black, all_black, all_black])
        e = BotEngine(drv, cycle_interval=0.1, logger=self.logger, recover_mode='safe')
        e._sleep = lambda _s: None
        e.set_notifier(self.messages.append)
        e.ocr_engine = FakeOCRTexts([[]])
        e.stop_event.clear()

        self.assertTrue(e._is_black_frame(all_black))
        self.assertFalse(e._is_black_frame(dark_with_icon))

        recovery_calls = []
        e._handle_stuck_recovery = lambda scr: recovery_calls.append(True)
        engine_mod.GameLaunchTask = make_task_class(False)
        exit_calls = []

        class SpyExit:
            def __init__(self, driver):
                pass

            def run(self, screen=None):
                exit_calls.append(True)
                return False

        engine_mod.ExitStuckStateTask = SpyExit

        # Frames 1 & 2 do not escalate yet; frame 3 triggers _handle_stuck_recovery
        e._cycle_tasks()
        e._cycle_tasks()
        self.assertEqual(recovery_calls, [])
        self.assertEqual(exit_calls, [])
        e._cycle_tasks()
        self.assertEqual(len(recovery_calls), 1)
        self.assertEqual(exit_calls, [])

    def test_frozen_screen_watchdog_full_safe_and_logout_guard(self):
        static_frame = np.full((200, 120, 3), 120, dtype=np.uint8)
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        # 1. 'full' mode: triggers recovery starting at press_back
        drv_full = RecoverDriver(frames=[static_frame, static_frame, static_frame])
        e_full = BotEngine(
            drv_full, cycle_interval=0.1, logger=self.logger,
            recover_mode='full', frozen_screen_timeout=0.05,
        )
        e_full._sleep = lambda _s: None
        e_full.set_notifier(self.messages.append)
        e_full.ocr_engine = FakeOCRTexts([[]])
        e_full.enabled_tasks = set()
        e_full.stop_event.clear()
        e_full._cycle_tasks()  # baseline thumb
        time.sleep(0.06)
        e_full._cycle_tasks()  # frozen -> escalates to press_back
        self.assertEqual(drv_full.backs, 1)
        self.assertTrue(any('Frozen screen detected — initiating recovery' in m for m in self.messages))

        # 2. 'safe' mode: alerts + sends screenshot without stopping/tapping/backing
        drv_safe = RecoverDriver(frames=[static_frame, static_frame])
        e_safe = BotEngine(
            drv_safe, cycle_interval=0.1, logger=self.logger,
            recover_mode='safe', frozen_screen_timeout=0.05,
        )
        e_safe._sleep = lambda _s: None
        safe_msgs, safe_imgs = [], []
        e_safe.set_notifier(safe_msgs.append)
        e_safe.set_image_notifier(lambda name, img: safe_imgs.append(name))
        e_safe.ocr_engine = FakeOCRTexts([[]])
        e_safe.enabled_tasks = set()
        e_safe.stop_event.clear()
        e_safe._cycle_tasks()
        time.sleep(0.06)
        e_safe._cycle_tasks()
        self.assertFalse(e_safe.stop_event.is_set())
        self.assertEqual(drv_safe.backs, 0)
        self.assertEqual(drv_safe.restarts, [])
        self.assertEqual(safe_imgs, ['frozen'])
        self.assertTrue(any('Frozen screen detected (screen unchanged)' in m for m in safe_msgs))

        # 3. Frozen screen with OCR logout keyword hard-stops without press_back/tap/restart
        drv_lo = RecoverDriver(frames=[static_frame, static_frame])
        e_lo = BotEngine(
            drv_lo, cycle_interval=0.1, logger=self.logger,
            recover_mode='full', frozen_screen_timeout=0.05,
        )
        e_lo._sleep = lambda _s: None
        e_lo.set_notifier(self.messages.append)
        e_lo.ocr_engine = FakeOCRTexts([['已在其他裝置登入']])
        e_lo.enabled_tasks = set()
        e_lo.stop_event.clear()
        e_lo._cycle_tasks()
        time.sleep(0.06)
        e_lo._cycle_tasks()
        self.assertTrue(e_lo.stop_event.is_set())
        self.assertTrue(e_lo._logout_locked)
        self.assertEqual(drv_lo.taps, [])
        self.assertEqual(drv_lo.backs, 0)
        self.assertEqual(drv_lo.restarts, [])

    def test_frozen_chat_probe_and_maintenance_retry(self):
        static_frame = np.full((200, 120, 3), 120, dtype=np.uint8)
        self.assertEqual(BotEngine.DEFAULT_FROZEN_SCREEN_TIMEOUT, 600.0)
        self.assertEqual(BotEngine.MAINTENANCE_RETRY_INTERVAL_SECONDS, 600.0)

        # 1. Chat probe succeeds (go_back_btn appears): taps chat, taps go_back, no frozen alert or restart
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)
        drv_ok = RecoverDriver(frames=[static_frame, static_frame, static_frame])
        e_ok = BotEngine(
            drv_ok, cycle_interval=0.1, logger=self.logger,
            recover_mode='full', frozen_screen_timeout=0.05,
        )
        e_ok._sleep = lambda _s: None
        ok_msgs = []
        e_ok.set_notifier(ok_msgs.append)
        e_ok.ocr_engine = FakeOCRTexts([[]])

        class ChatOpenMatcher:
            def find_template(self, screen, path, **kw):
                if os.path.basename(path) == 'go_back_btn.png':
                    return (70, 1510)
                return None

        e_ok.matcher = ChatOpenMatcher()
        e_ok.enabled_tasks = set()
        e_ok.stop_event.clear()
        e_ok._cycle_tasks()  # baseline thumb
        time.sleep(0.06)
        e_ok._cycle_tasks()  # frozen -> chat probe opens chat -> returns to map
        self.assertEqual(drv_ok.taps, [BotEngine.FROZEN_CHAT_PROBE_POS, (70, 1510)])
        self.assertEqual(drv_ok.backs, 0)
        self.assertEqual(drv_ok.restarts, [])
        self.assertFalse(any('Frozen screen' in m for m in ok_msgs))

        # 2. Chat probe fails + center OCR detects maintenance -> retries without consuming MAX_RESTARTS_PER_HOUR
        ready_checks = {'n': 0}

        class MaintLaunchTask:
            def __init__(self, driver):
                self.driver = driver
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

            def _is_game_ready(self, frame):
                ready_checks['n'] += 1
                return True

        engine_mod.GameLaunchTask = MaintLaunchTask
        engine_mod.ExitStuckStateTask = make_task_class(True)
        drv_m = RecoverDriver(frames=[static_frame] * 6)
        e_m = BotEngine(
            drv_m, cycle_interval=0.1, logger=self.logger,
            recover_mode='full', frozen_screen_timeout=0.05,
            game_package='com.fun.lastwar.gp',
        )
        e_m.MAINTENANCE_CONFIRM_WAIT_SECONDS = 0.0
        e_m.MAINTENANCE_RETRY_INTERVAL_SECONDS = 0.01
        e_m._sleep = lambda _s: None
        m_msgs, m_imgs = [], []
        e_m.set_notifier(m_msgs.append)
        e_m.set_image_notifier(lambda name, img: m_imgs.append(name))
        # Call sequence (same-frame logout + maintenance share 1 center OCR pass):
        # 1) pre-probe logout check (screen) -> []
        # 2) post-probe logout + maintenance check (check_frame) -> ['伺服器維護更新中'] (hits maintenance!)
        # 3) pre-restart logout check (pre_frame) -> []
        # 4) post-restart logout + maintenance check (frame) -> [] (cleared!)
        e_m.ocr_engine = FakeOCRTexts([
            [], ['伺服器維護更新中'], [], [],
        ])
        e_m.enabled_tasks = set()
        e_m.stop_event.clear()
        # Pre-fill crash restart quota to prove maintenance retry does NOT count toward MAX_RESTARTS_PER_HOUR
        now_ts = time.time()
        e_m._restart_timestamps = [now_ts, now_ts, now_ts]

        e_m._cycle_tasks()  # baseline thumb
        time.sleep(0.06)
        e_m._cycle_tasks()  # frozen -> chat probe fails -> maintenance detected -> tap Confirm -> restart & recover
        self.assertEqual(e_m.ocr_engine.calls, 4)
        self.assertIn(BotEngine.MAINTENANCE_CONFIRM_FALLBACK_POS, drv_m.taps)
        self.assertEqual(drv_m.restarts, ['com.fun.lastwar.gp'])
        self.assertEqual(len(e_m._restart_timestamps), 3)  # unchanged!
        self.assertFalse(e_m.stop_event.is_set())
        self.assertIn('maintenance', m_imgs)
        self.assertTrue(any('tapped Confirm' in m for m in m_msgs))
        self.assertTrue(any('recovered after maintenance' in m for m in m_msgs))

        # 3. Startup LearnSquads fails + maintenance OCR -> skips Squad status broadcast, taps Confirm & recovers
        drv_su = RecoverDriver(frames=[static_frame] * 6)
        e_su = BotEngine(
            drv_su, cycle_interval=0.1, logger=self.logger,
            recover_mode='full', game_package='com.fun.lastwar.gp',
        )
        e_su.MAINTENANCE_CONFIRM_WAIT_SECONDS = 0.05
        e_su._sleep = lambda _s: None
        su_msgs = []
        e_su.set_notifier(su_msgs.append)

        class WorldAndSearchMatcher:
            def find_template(self, screen, path, **kw):
                b = os.path.basename(path)
                if b in ('base_btn.png', 'search_btn.png'):
                    return (100, 1200)
                return None

        class FailLearnTask:
            def run(self):
                return False

        class ConfirmOCR(FakeOCRTexts):
            def get_text_position(self, image, target_text, scan_area=None):
                if target_text == '確定':
                    return (400, 940, 480, 980)
                return None

        e_su.matcher = WorldAndSearchMatcher()
        e_su._task_instances['learn_squads'] = FailLearnTask()
        # 1) maintenance check after LearnSquads fails -> ['伺服器更新中']
        # 2) logout + maintenance check during confirm wait (same frame, 1 OCR pass) -> [] (cleared!)
        e_su.ocr_engine = ConfirmOCR([['伺服器更新中'], []])
        e_su.enabled_tasks = set()
        e_su.stop_event.clear()
        e_su._pending_squad_confirm = True
        e_su._cycle_tasks()

        self.assertEqual(e_su.ocr_engine.calls, 2)
        self.assertIn((440, 960), drv_su.taps)
        self.assertEqual(drv_su.restarts, [])  # recovered directly after tapping Confirm
        self.assertTrue(e_su._pending_squad_confirm)  # preserved so next cycle learns real squads
        self.assertFalse(any('Squad status:' in m for m in su_msgs))
        self.assertTrue(any('recovered after tapping Confirm' in m for m in su_msgs))


class TestSquadTrackingAndGatherScheduling(EngineTestCase):
    def setUp(self):
        super().setUp()
        self._orig_log_dir = engine_mod.LOG_DIR
        engine_mod.LOG_DIR = self._tmp.name

    def tearDown(self):
        engine_mod.LOG_DIR = self._orig_log_dir
        super().tearDown()

    def make_engine(self):
        return BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='squad_test_user', recover_mode='safe',
            gather_squads=[2, 3], gather_levels=[10, 9, 8, 7],
        )

    def test_unified_squad_states_persistence_and_team_state_sync(self):
        from unittest import mock

        rng = np.random.RandomState(42)
        t1 = rng.randint(0, 256, (47, 58, 3), dtype=np.uint8)
        t2 = rng.randint(0, 256, (47, 58, 3), dtype=np.uint8)
        t3 = rng.randint(0, 256, (47, 58, 3), dtype=np.uint8)
        t4 = rng.randint(0, 256, (47, 58, 3), dtype=np.uint8)

        e = self.make_engine()
        self.assertEqual(BotEngine.SQUAD_IDS, (1, 2, 3, 4))
        self.assertEqual(BotEngine.SQUAD_SCAN_AREA, (10, 340, 115, 760))
        e.set_squad_template(1, t1)
        e.set_squad_template(2, t2)
        e.set_squad_template(3, t3)
        e.set_squad_template(4, t4)

        # Persisted PNGs reload on a fresh engine for the same user_id
        e_reload = self.make_engine()
        self.assertEqual(set(e_reload._squad_templates.keys()), {1, 2, 3, 4})

        # Place Squad 1 & Squad 2 portraits inside sidebar ROI (10, 340, 115, 760),
        # and place a decoy Squad 3 portrait at x=180..238 (outside x2=115) which MUST NOT match
        TeamState = engine_mod.TeamState
        screen1 = np.zeros((1600, 900, 3), dtype=np.uint8)
        screen1[350:397, 25:83] = t1
        screen1[440:487, 25:83] = t2
        screen1[440:487, 180:238] = t3
        with mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', return_value=('', None)):
            e_reload._update_squad_state(screen1)
            self.assertEqual(e_reload.squad_states[1], TeamState.RALLYING)
            self.assertEqual(e_reload.squad_states[2], TeamState.MOVING)
            self.assertEqual(e_reload.squad_states[3], TeamState.IDLE)
            self.assertEqual(e_reload.squad_states[4], TeamState.IDLE)
            self.assertEqual(e_reload.team_state, TeamState.RALLYING)

            # Next frame: Squad 3 + Squad 4 appear; 1st miss on S1/S2 keeps previous busy states (A3 2-miss rule)
            screen2 = np.zeros((1600, 900, 3), dtype=np.uint8)
            screen2[510:557, 25:83] = t3
            screen2[680:727, 25:83] = t4
            e_reload._update_squad_state(screen2)
            self.assertEqual(e_reload.squad_states[1], TeamState.RALLYING)
            self.assertEqual(e_reload.squad_states[2], TeamState.MOVING)
            self.assertEqual(e_reload.squad_states[3], TeamState.MOVING)
            self.assertEqual(e_reload.squad_states[4], TeamState.MOVING)

            # 2nd consecutive miss on S1/S2 transitions them to IDLE
            e_reload._update_squad_state(screen2)
            self.assertEqual(e_reload.squad_states[1], TeamState.IDLE)
            self.assertEqual(e_reload.squad_states[2], TeamState.IDLE)
            self.assertEqual(e_reload.squad_states[3], TeamState.MOVING)
            self.assertEqual(e_reload.squad_states[4], TeamState.MOVING)
            self.assertEqual(e_reload.team_state, TeamState.IDLE)

        txt = e_reload.format_squads()
        self.assertIn('Squad 1 (DW/ZB): IDLE [tracked]', txt)
        self.assertIn('Squad 2 (DE/DS/Gather): IDLE [tracked]', txt)
        self.assertIn('Squad 3 (DE/DS/Gather): MOVING [tracked]', txt)
        self.assertIn('Squad 4 (Reserve): MOVING [tracked]', txt)
        self.assertIn('Gather config (✅): Gold Lv.10→7, Squads 2,3', txt)
        # Reconfigure gather squads to [2, 4] -> verifies DE/DS vs DE/DS/Gather vs Gather labels
        self.assertTrue(e_reload.set_gather_squads([2, 4]))
        txt_alt = e_reload.format_squads()
        self.assertIn('Squad 1 (DW/ZB): IDLE [tracked]', txt_alt)
        self.assertIn('Squad 2 (DE/DS/Gather): IDLE [tracked]', txt_alt)
        self.assertIn('Squad 3 (DE/DS): MOVING [tracked]', txt_alt)
        self.assertIn('Squad 4 (Gather): MOVING [tracked]', txt_alt)
        preview = e_reload.build_squad_preview()
        self.assertIsNotNone(preview)
        self.assertEqual(preview.shape, (130, 480, 3))

    def test_post_start_squad_confirm_sends_once_on_first_world_map_frame(self):
        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame, frame, frame])
        e = BotEngine(drv, cycle_interval=0.1, logger=self.logger, user_id='confirm_user', enabled_tasks=set())
        e._sleep = lambda _s: None
        msgs, imgs = [], []
        e.set_notifier(msgs.append)
        e.set_image_notifier(lambda name, img: imgs.append(name))
        rng = np.random.RandomState(11)
        e.set_squad_template(1, rng.randint(0, 256, (40, 58, 3), dtype=np.uint8))

        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        world_flag = {'on_world': False}

        class WorldFlagMatcher:
            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                if os.path.basename(path) == 'base_btn.png' and world_flag['on_world']:
                    return (60, 1500)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = WorldFlagMatcher()
        e.start_loop()
        self.assertTrue(e._pending_squad_confirm)

        # Cycle 1: not on World Map -> no squad confirm yet
        e._cycle_tasks()
        self.assertTrue(e._pending_squad_confirm)
        self.assertEqual(imgs, [])

        # Cycle 2: on World Map -> sends squad status + preview once
        world_flag['on_world'] = True
        e._cycle_tasks()
        self.assertFalse(e._pending_squad_confirm)
        self.assertEqual(imgs, ['squads'])
        self.assertTrue(any('Squad status:' in m for m in msgs))

        # Cycle 3: still on World Map -> does NOT resend
        e._cycle_tasks()
        self.assertEqual(imgs, ['squads'])

    def test_post_start_auto_learns_all_4_squads_once_when_search_btn_visible(self):
        rng = np.random.RandomState(99)
        templates = {sid: rng.randint(0, 256, (47, 58, 3), dtype=np.uint8) for sid in (1, 2, 3, 4)}
        frame_before = np.full((1600, 900, 3), 80, dtype=np.uint8)
        frame_after = np.full((1600, 900, 3), 80, dtype=np.uint8)
        frame_after[680:727, 20:78] = templates[4]  # Squad 4 visible on refreshed World Map

        drv = RecoverDriver(frames=[frame_before, frame_after, frame_after])
        e = BotEngine(drv, cycle_interval=0.1, logger=self.logger, user_id='autolearn_user', enabled_tasks=set())
        e._sleep = lambda _s: None
        msgs, imgs = [], []
        e.set_notifier(msgs.append)
        e.set_image_notifier(lambda name, img: imgs.append((name, img.shape)))

        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        learn_calls = []

        class SpyLearnSquads:
            def run(self):
                learn_calls.append(True)
                for sid, tmpl in templates.items():
                    e.set_squad_template(sid, tmpl)
                return dict(templates)

        e._task_instances['learn_squads'] = SpyLearnSquads()

        from vision.matcher import TemplateMatcher

        class WorldAndSearchMatcher:
            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                name = os.path.basename(path)
                if name == 'base_btn.png':
                    return (60, 1500)
                if name == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, screen, tmpl, threshold=0.80, scan_area=None):
                return TemplateMatcher.find_template_img(screen, tmpl, threshold=threshold, scan_area=scan_area)

        e.matcher = WorldAndSearchMatcher()
        e.start_loop()

        # Cycle 1: auto-learns Squads 1..4 once, refreshes _update_squad_state, sends 4-tile preview
        e._cycle_tasks()
        self.assertEqual(len(learn_calls), 1)
        self.assertFalse(e._pending_squad_confirm)
        self.assertEqual(e.squad_states[4], engine_mod.TeamState.MOVING)
        self.assertEqual(imgs, [('squads', (130, 480, 3))])
        squad_msgs = [m for m in msgs if 'Squad status:' in m]
        self.assertEqual(len(squad_msgs), 1)
        for sid in (1, 2, 3, 4):
            self.assertIn(f'Squad {sid} ', squad_msgs[0])
            self.assertIn('[tracked]', squad_msgs[0])

        # Cycle 2: does NOT re-run learn_squads or resend preview
        e._cycle_tasks()
        self.assertEqual(len(learn_calls), 1)
        self.assertEqual(len(imgs), 1)

    def _make_base_view_engine(self, user_id, learn_results, world_nav_succeeds=True):
        """Engine starting in Base (city) view; tapping world_btn switches to World Map if world_nav_succeeds."""
        state = {'on_world': False, 'world_nav_calls': 0}

        class SwitchingDriver(RecoverDriver):
            def tap(self, x, y, **kw):
                super().tap(x, y, **kw)
                if (int(x), int(y)) == (840, 1500) and world_nav_succeeds:
                    state['on_world'] = True

        drv = SwitchingDriver()
        e = BotEngine(drv, cycle_interval=0.1, logger=self.logger, user_id=user_id, enabled_tasks=set())
        e._sleep = lambda _s: None
        msgs = []
        e.set_notifier(msgs.append)
        e.set_image_notifier(lambda name, img: None)
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)
        learn_calls = []
        results = list(learn_results)

        orig_ensure_world = e._ensure_world_map

        def spy_ensure_world(screen):
            state['world_nav_calls'] += 1
            return orig_ensure_world(screen)

        e._ensure_world_map = spy_ensure_world

        class SpyLearnSquads:
            def run(self):
                learn_calls.append(state['on_world'])
                return results.pop(0) if results else {}

        e._task_instances['learn_squads'] = SpyLearnSquads()

        class BaseOrWorldMatcher:
            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                name = os.path.basename(path)
                if state['on_world']:
                    if name == 'base_btn.png':
                        return (60, 1500)
                    if name == 'search_btn.png':
                        return (65, 1245)
                elif name == 'world_btn.png':
                    return (840, 1500)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = BaseOrWorldMatcher()
        return e, msgs, learn_calls, state

    def test_post_start_auto_learns_from_base_view_navigates_to_world_first(self):
        # From Base view, _pending_squad_confirm must navigate to on_world via _ensure_world_map
        # BEFORE calling learn_squads.run().
        rng = np.random.RandomState(5)
        learned = {sid: rng.randint(0, 256, (47, 58, 3), dtype=np.uint8) for sid in (1, 2, 3, 4)}
        e, msgs, learn_calls, state = self._make_base_view_engine('base_learn_user', [learned], world_nav_succeeds=True)
        e.start_loop()
        # Disable initial _pending_world_nav so _pending_squad_confirm itself exercises _ensure_world_map
        e._pending_world_nav = False

        e._cycle_tasks()
        self.assertEqual(state['world_nav_calls'], 1)
        self.assertEqual(learn_calls, [True])  # on_world was True when learn_squads.run() was called
        self.assertFalse(e._pending_squad_confirm)
        self.assertEqual(len([m for m in msgs if 'Squad status:' in m]), 1)

        e._cycle_tasks()
        self.assertEqual(len(learn_calls), 1)

    def test_post_start_base_view_world_nav_failure_never_runs_learn_and_retries_3_times(self):
        e, msgs, learn_calls, state = self._make_base_view_engine('base_nav_fail_user', [{1: True}], world_nav_succeeds=False)
        e.start_loop()
        e._pending_world_nav = False
        limit = BotEngine.MAX_SQUAD_CONFIRM_BASE_ATTEMPTS

        for attempt in range(1, limit):
            e._cycle_tasks()
            self.assertEqual(learn_calls, [])
            self.assertEqual(state['world_nav_calls'], attempt)
            self.assertTrue(e._pending_squad_confirm)
            self.assertFalse(any('Squad status:' in m for m in msgs))

        # 3rd failed navigation attempt -> still never calls learn_squads, gives up and notifies squad status once
        e._cycle_tasks()
        self.assertEqual(learn_calls, [])
        self.assertEqual(state['world_nav_calls'], limit)
        self.assertFalse(e._pending_squad_confirm)
        self.assertEqual(len([m for m in msgs if 'Squad status:' in m]), 1)

        # Next cycle does not retry again
        e._cycle_tasks()
        self.assertEqual(state['world_nav_calls'], limit)

    def test_post_start_on_world_learn_retries_and_succeeds_on_third_attempt(self):
        rng = np.random.RandomState(11)
        learned = {sid: rng.randint(0, 256, (47, 58, 3), dtype=np.uint8) for sid in (1, 2, 3, 4)}
        e, msgs, learn_calls, state = self._make_base_view_engine(
            'world_retry_ok_user', [{}, False, learned], world_nav_succeeds=True
        )
        state['on_world'] = True
        e.start_loop()

        # Attempt 1 & 2 fail -> stays pending, no squad status sent yet
        e._cycle_tasks()
        self.assertEqual(len(learn_calls), 1)
        self.assertTrue(e._pending_squad_confirm)
        self.assertFalse(any('Squad status:' in m for m in msgs))

        e._cycle_tasks()
        self.assertEqual(len(learn_calls), 2)
        self.assertTrue(e._pending_squad_confirm)
        self.assertFalse(any('Squad status:' in m for m in msgs))

        # Attempt 3 succeeds -> clears pending and sends squad status once
        e._cycle_tasks()
        self.assertEqual(len(learn_calls), 3)
        self.assertFalse(e._pending_squad_confirm)
        self.assertEqual(len([m for m in msgs if 'Squad status:' in m]), 1)

        # Cycle 4 does not re-run learn_squads
        e._cycle_tasks()
        self.assertEqual(len(learn_calls), 3)

    def test_post_start_on_world_learn_failure_retries_3_times_then_gives_up(self):
        e, msgs, learn_calls, state = self._make_base_view_engine(
            'world_retry_fail_user', [{}, {}, {}, {}], world_nav_succeeds=True
        )
        state['on_world'] = True
        e.start_loop()
        limit = BotEngine.MAX_SQUAD_CONFIRM_BASE_ATTEMPTS

        for attempt in range(1, limit):
            e._cycle_tasks()
            self.assertEqual(len(learn_calls), attempt)
            self.assertTrue(e._pending_squad_confirm)
            self.assertFalse(any('Squad status:' in m for m in msgs))

        # Last attempt fails too -> give up and still report squad status once
        e._cycle_tasks()
        self.assertEqual(len(learn_calls), limit)
        self.assertFalse(e._pending_squad_confirm)
        self.assertEqual(len([m for m in msgs if 'Squad status:' in m]), 1)

        e._cycle_tasks()
        self.assertEqual(len(learn_calls), limit)

        # A new /start resets the attempt budget
        e.stop_loop()
        e.start_loop()
        e._cycle_tasks()
        self.assertEqual(len(learn_calls), limit + 1)

    def test_runtime_settings_persist_across_engine_restart(self):
        import json

        path = os.path.join(self._tmp.name, 'settings_persist_user.json')
        e1 = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='persist_user', settings_path=path,
        )
        e1.set_notifier(lambda _m: None)
        self.assertIn('gather', e1.enabled_tasks)
        e1.enable_task('de')               # rally on, gather auto-disabled
        e1.set_gather_levels([9, 8])
        e1.set_gather_squads([3, 4])
        e1.set_recover_mode('off')
        e1.set_dig_strategy('pre_tap')
        e1.set_pause_gather_sat(False)
        e1.set_monday_gather(True)
        e1.disable_task('help')
        self.assertTrue(os.path.exists(path))
        with open(path, encoding='utf-8') as f:
            saved = json.load(f)
        self.assertIn('rally', saved['enabled_tasks'])
        self.assertNotIn('gather', saved['enabled_tasks'])

        # Simulated /reboot: brand-new engine built from config + saved file
        e2 = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='persist_user', settings_path=path,
        )
        self.assertIn('rally', e2.enabled_tasks)
        self.assertNotIn('gather', e2.enabled_tasks)
        self.assertNotIn('help', e2.enabled_tasks)
        de = [p for p in e2._rally_preference if p.get('name') == 'DE']
        self.assertTrue(de and de[0]['enabled'])
        self.assertIs(e2._task_instances['rally']._rally_preference, e2._rally_preference)
        self.assertEqual(e2._gather_levels, [9, 8])
        self.assertEqual(e2._task_instances['gather'].gather_levels, [9, 8])
        self.assertEqual(e2._gather_squads, [3, 4])
        self.assertEqual(e2.recover_mode, 'off')
        self.assertEqual(e2._task_instances['dig'].dig_strategy, 'pre_tap')
        self.assertFalse(e2.pause_gather_sat)
        self.assertTrue(e2.monday_gather_enabled)
        self.assertIn('✅ rally', e2.format_tasks())

    def test_runtime_settings_ignore_corrupt_file_and_no_path_means_no_file(self):
        path = os.path.join(self._tmp.name, 'settings_corrupt.json')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('{not json')
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='corrupt_user', settings_path=path, enabled_tasks={'help'},
        )
        self.assertEqual(e.enabled_tasks, {'help'})

        # Invalid values are dropped field by field
        import json
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'enabled_tasks': ['help', 'bogus'], 'gather_levels': [99],
                       'recover_mode': 'nope', 'monday_gather': 'yes'}, f)
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='corrupt_user', settings_path=path, recover_mode='safe',
            gather_levels=[10, 9],
        )
        self.assertEqual(e.enabled_tasks, {'help'})
        self.assertEqual(e._gather_levels, [10, 9])
        self.assertEqual(e.recover_mode, 'safe')

        before = set(os.listdir(self._tmp.name))
        e_nopath = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='nopath_user')
        e_nopath.set_notifier(lambda _m: None)
        e_nopath.disable_task('help')
        self.assertEqual(set(os.listdir(self._tmp.name)), before)

    def test_runtime_settings_cycle_interval_and_config_baseline_override(self):
        import json

        path = os.path.join(self._tmp.name, 'settings_baseline.json')
        e1 = BotEngine(
            RecoverDriver(), cycle_interval=3.0, logger=self.logger,
            user_id='baseline_user', settings_path=path,
            gather_levels=[10, 9, 8], recover_mode='safe',
        )
        e1.set_notifier(lambda _m: None)
        e1.set_cycle_interval(1.5)
        e1.set_gather_levels([7, 6])
        e1.set_recover_mode('off')

        # Unchanged config.py -> runtime overrides (including cycle_interval) persist
        e2 = BotEngine(
            RecoverDriver(), cycle_interval=3.0, logger=self.logger,
            user_id='baseline_user', settings_path=path,
            gather_levels=[10, 9, 8], recover_mode='safe',
        )
        self.assertEqual(e2.get_cycle_interval(), 1.5)
        self.assertEqual(e2._gather_levels, [7, 6])
        self.assertEqual(e2.recover_mode, 'off')

        # User edits config.py: changes cycle_interval (3.0 -> 5.0) and gather_levels ([10,9,8] -> [10]),
        # while recover_mode stays 'safe' in config.py.
        # Changed fields adopt config.py; unchanged field keeps cached runtime override ('off').
        e3 = BotEngine(
            RecoverDriver(), cycle_interval=5.0, logger=self.logger,
            user_id='baseline_user', settings_path=path,
            gather_levels=[10], recover_mode='safe',
        )
        self.assertEqual(e3.get_cycle_interval(), 5.0)
        self.assertEqual(e3._gather_levels, [10])
        self.assertEqual(e3.recover_mode, 'off')

        # Baseline on disk was refreshed to the new config.py values
        with open(path, encoding='utf-8') as f:
            saved = json.load(f)
        self.assertEqual(saved['cycle_interval'], 5.0)
        self.assertEqual(saved['config_baseline']['cycle_interval'], 5.0)
        self.assertEqual(saved['config_baseline']['gather_levels'], [10])

        # Subsequent runtime edit persists again across restart with the new config.py
        e3.set_cycle_interval(2.0)
        e4 = BotEngine(
            RecoverDriver(), cycle_interval=5.0, logger=self.logger,
            user_id='baseline_user', settings_path=path,
            gather_levels=[10], recover_mode='safe',
        )
        self.assertEqual(e4.get_cycle_interval(), 2.0)
        self.assertEqual(e4._gather_levels, [10])
        self.assertEqual(e4.recover_mode, 'off')

    def test_runtime_settings_legacy_v1_backfills_config_baseline(self):
        import json

        path = os.path.join(self._tmp.name, 'settings_legacy_v1.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'version': 1,
                'recover_mode': 'off',
                'gather_levels': [8, 7],
            }, f)

        # First load from legacy v1 file still honors cached runtime values and backfills baseline
        e1 = BotEngine(
            RecoverDriver(), cycle_interval=3.0, logger=self.logger,
            user_id='legacy_user', settings_path=path,
            recover_mode='safe', gather_levels=[10, 9],
        )
        self.assertEqual(e1.recover_mode, 'off')
        self.assertEqual(e1._gather_levels, [8, 7])
        with open(path, encoding='utf-8') as f:
            migrated = json.load(f)
        self.assertEqual(migrated['version'], 3)
        self.assertEqual(migrated['config_baseline']['recover_mode'], 'safe')
        self.assertEqual(migrated['config_baseline']['gather_levels'], [10, 9])

        # Subsequent edit to config.py is now detected
        e2 = BotEngine(
            RecoverDriver(), cycle_interval=3.0, logger=self.logger,
            user_id='legacy_user', settings_path=path,
            recover_mode='full', gather_levels=[10, 9],
        )
        self.assertEqual(e2.recover_mode, 'full')
        self.assertEqual(e2._gather_levels, [8, 7])

    def test_squad_template_rejects_flat_gray_and_ignores_corrupted_cache_on_load(self):
        import cv2

        rng = np.random.RandomState(77)
        valid_t3 = rng.randint(0, 256, (40, 58, 3), dtype=np.uint8)
        flat_gray = np.full((40, 58, 3), 128, dtype=np.uint8)

        e = self.make_engine()
        self.assertTrue(BotEngine._is_valid_squad_template(valid_t3))
        self.assertFalse(BotEngine._is_valid_squad_template(flat_gray))
        self.assertFalse(BotEngine._is_valid_squad_template(None))

        # Saving valid template works; subsequent flat-gray update is rejected without overwrite
        e.set_squad_template(3, valid_t3)
        e.set_squad_template(3, flat_gray)
        self.assertTrue(np.array_equal(e._squad_templates[3], valid_t3))

        # Overwrite persisted cache on disk with flat gray -> fresh engine must ignore it
        # and fall back to assets/squad_3_leader.png
        corrupt_path = e._squad_template_path(3)
        cv2.imwrite(corrupt_path, flat_gray)
        asset_dir = os.path.join(self._tmp.name, 'fake_assets')
        os.makedirs(asset_dir, exist_ok=True)
        asset_t3 = np.random.RandomState(88).randint(0, 256, (40, 58, 3), dtype=np.uint8)
        cv2.imwrite(os.path.join(asset_dir, 'squad_3_leader.png'), asset_t3)
        orig_assets = engine_mod.ASSETS_DIR
        engine_mod.ASSETS_DIR = asset_dir
        try:
            e_reload = self.make_engine()
            self.assertIn(3, e_reload._squad_templates)
            self.assertTrue(np.array_equal(e_reload._squad_templates[3], asset_t3))
        finally:
            engine_mod.ASSETS_DIR = orig_assets

    def test_gather_strictly_lower_priority_than_cycle_detectors(self):
        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='prio_user', enabled_tasks={'help', 'gather'},
        )
        e._sleep = lambda _s: None
        e.stop_event.clear()
        engine_mod.GameLaunchTask = make_task_class(True)

        ran = []

        class SpyHelp:
            def run(self, trigger_pos=None):
                ran.append('help')
                return True

        class SpyGather:
            dispatched_squad = 2
            last_gather_info = 'Squad 2 -> Gold Lv.10'

            def run(self, trigger_pos=None):
                ran.append('gather')
                return True

        e._task_instances['help'] = SpyHelp()
        e._task_instances['gather'] = SpyGather()

        class BothVisibleMatcher:
            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                name = os.path.basename(path)
                if name == 'help_btn.png':
                    return (700, 1100)
                if name == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = BothVisibleMatcher()
        e._cycle_tasks()
        self.assertEqual(ran, ['help'])
        self.assertEqual(e.stats.alliance_help_count, 1)
        self.assertEqual(e.stats.gather_count, 0)

    def test_gather_triggers_on_world_map_when_idle_and_respects_cooldowns(self):
        from datetime import datetime

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='gather_sched_user', enabled_tasks={'gather'},
            gather_squads=[2, 3], gather_levels=[10, 9, 8, 7],
        )
        e._sleep = lambda _s: None
        e._now_fn = lambda: datetime(2026, 12, 16, 14, 0, 0)  # Wednesday (outside Sat 11:00-Sun 11:00 pause)
        e.stop_event.clear()
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        gather_results = [True, False]
        gather_calls = []

        class SpyGather:
            def __init__(self):
                self.dispatched_squad = None
                self.last_gather_info = None

            def run(self, trigger_pos=None):
                gather_calls.append(True)
                ok = gather_results.pop(0)
                if ok:
                    self.dispatched_squad = 2
                    self.last_gather_info = 'Squad 2 -> Gold Lv.10'
                else:
                    self.dispatched_squad = None
                    self.last_gather_info = None
                return ok

        e._task_instances['gather'] = SpyGather()
        # Keep manual squad_states control by making _update_squad_state a no-op here
        e._update_squad_state = lambda _scr: None

        world_visible = {'search': False}

        class SearchMatcher:
            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                if os.path.basename(path) == 'search_btn.png' and world_visible['search']:
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = SearchMatcher()

        # 1. Not on World Map -> does not run
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 0)

        # 2. On World Map, but both Squad 2 & 3 are MOVING -> does not run
        TeamState = engine_mod.TeamState
        world_visible['search'] = True
        e.squad_states[2] = TeamState.MOVING
        e.squad_states[3] = TeamState.MOVING
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 0)

        # 3. Squad 2 IDLE -> runs, succeeds, marks S2 MOVING, logs DB, sets 15s cooldown
        e.squad_states[2] = TeamState.IDLE
        e.squad_states[3] = TeamState.IDLE
        before = time.monotonic()
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 1)
        self.assertEqual(e.stats.gather_count, 1)
        self.assertEqual(e.squad_states[2], TeamState.MOVING)
        self.assertGreater(e._gather_cooldown_until - before, 10.0)
        self.assertLess(e._gather_cooldown_until - before, 30.0)
        recs = self.logger.fetch_all()
        self.assertTrue(any(r['event'] == 'gather' and r['info'] == 'Squad 2 -> Gold Lv.10' for r in recs))

        # 4. Still within 15s cooldown (even though S3 is IDLE) -> skipped
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 1)

        # 5. Cooldown expired & gather fails -> sets 600s (10 min) backoff
        self.assertEqual(BotEngine.GATHER_SUCCESS_COOLDOWN, 15.0)
        self.assertEqual(BotEngine.GATHER_FAIL_COOLDOWN, 600.0)
        e._gather_cooldown_until = 0.0
        before_fail = time.monotonic()
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 2)
        self.assertGreater(e._gather_cooldown_until - before_fail, 550.0)
        self.assertLess(e._gather_cooldown_until - before_fail, 650.0)

    def test_saturday_gather_pause_window_notices_priority_and_override(self):
        from datetime import datetime

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='sat_pause_user', enabled_tasks={'help', 'gather'},
            gather_squads=[2, 3], gather_levels=[10, 9, 8, 7],
            pause_gather_sat=True,
            daily_gather_recall=False, daily_dw_enabled=False, daily_de_enabled=False,
        )
        e._sleep = lambda _s: None
        msgs = []
        e.set_notifier(msgs.append)
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        gather_calls = []
        help_calls = []

        class SpyGather:
            dispatched_squad = 2
            last_gather_info = 'Squad 2 -> Gold Lv.10'

            def run(self, trigger_pos=None):
                gather_calls.append(True)
                return True

        e._task_instances['gather'] = SpyGather()
        e._task_instances['help'] = type(
            'SpyHelp', (), {'run': lambda self, trigger_pos=None: help_calls.append(True) or True}
        )()

        flags = {'help': False}

        class SatMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                name = os.path.basename(path)
                if name == 'help_btn.png' and flags['help']:
                    return (700, 1100)
                if name == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = SatMatcher()
        # 2026-12-19 = Saturday, 2026-12-20 = Sunday
        clock = {'now': datetime(2026, 12, 19, 10, 59, 0)}
        e._now_fn = lambda: clock['now']

        # 1. Saturday 10:59 -> normal gather runs; not marked paused
        self.assertNotIn('[paused Sat 11:00–Sun 11:00]', e.format_tasks())
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 1)

        # 2. Saturday 11:00 -> paused, one-time notice, format_tasks() shows paused tag
        clock['now'] = datetime(2026, 12, 19, 11, 0, 0)
        e._gather_cooldown_until = 0.0
        e.squad_states[2] = engine_mod.TeamState.IDLE
        self.assertIn('[paused Sat 11:00–Sun 11:00]', e.format_tasks())
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 1)
        self.assertEqual(len([m for m in msgs if 'auto gather paused' in m]), 1)

        # 3. Sunday 10:59 -> still paused, no duplicate pause notice, CYCLE_DETECTORS still runs
        clock['now'] = datetime(2026, 12, 20, 10, 59, 0)
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 1)
        self.assertEqual(len([m for m in msgs if 'auto gather paused' in m]), 1)
        flags['help'] = True
        e._cycle_tasks()
        self.assertEqual(len(help_calls), 1)
        flags['help'] = False

        # 4. Sunday 11:00 -> resumes, emits resume notice ONCE, format_tasks() clears paused tag
        clock['now'] = datetime(2026, 12, 20, 11, 0, 0)
        e._gather_cooldown_until = 0.0
        e.squad_states[2] = engine_mod.TeamState.IDLE
        self.assertNotIn('[paused Sat 11:00–Sun 11:00]', e.format_tasks())
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 2)
        self.assertEqual(len([m for m in msgs if 'auto gather resumed' in m]), 1)
        e._gather_cooldown_until = 0.0
        e.squad_states[2] = engine_mod.TeamState.IDLE
        e._cycle_tasks()
        self.assertEqual(len([m for m in msgs if 'auto gather resumed' in m]), 1)

        # 5. set_pause_gather_sat(False) allows gather even during Saturday 12:00
        clock['now'] = datetime(2026, 12, 26, 12, 0, 0)
        self.assertTrue(e.set_pause_gather_sat(False))
        self.assertFalse(e.pause_gather_sat)
        self.assertNotIn('[paused Sat 11:00–Sun 11:00]', e.format_tasks())
        e._gather_cooldown_until = 0.0
        e.squad_states[2] = engine_mod.TeamState.IDLE
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 4)


class TestMondayGatherScheduling(EngineTestCase):
    def setUp(self):
        super().setUp()
        self._orig_log_dir = engine_mod.LOG_DIR
        self._orig_monday_cls = engine_mod.MondayGatherTask
        self._orig_recall_cls = engine_mod.RecallGatheringSquadTask
        self._orig_read_status = engine_mod.read_sidebar_status_and_remaining
        engine_mod.LOG_DIR = self._tmp.name

    def tearDown(self):
        engine_mod.LOG_DIR = self._orig_log_dir
        engine_mod.MondayGatherTask = self._orig_monday_cls
        engine_mod.RecallGatheringSquadTask = self._orig_recall_cls
        engine_mod.read_sidebar_status_and_remaining = self._orig_read_status
        super().tearDown()

    def make_engine(self):
        return BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='monday_user', recover_mode='safe',
            gather_squads=[2, 3, 4], gather_levels=[10, 9, 8, 7],
        )

    def test_weekly_phases_toggle_and_status_formatting(self):
        from datetime import datetime

        e = self.make_engine()
        msgs = []
        e.set_notifier(msgs.append)
        self.assertFalse(e.monday_gather_enabled)
        self.assertNotIn('monday_gather', e.format_tasks())
        self.assertIn('❌ Monday Gather: OFF', e.format_monday_gather_status())

        # Calendar: 2026-12-20 = Sunday, 2026-12-21 = Monday, 2026-12-22 = Tuesday
        self.assertEqual(
            e._get_monday_gather_phase(datetime(2026, 12, 20, 23, 30, 0)),
            ('phase1_prep', datetime(2026, 12, 21, 11, 0, 0)),
        )
        self.assertEqual(
            e._get_monday_gather_phase(datetime(2026, 12, 21, 3, 0, 0)),
            ('phase1_prep', datetime(2026, 12, 21, 11, 0, 0)),
        )
        self.assertEqual(
            e._get_monday_gather_phase(datetime(2026, 12, 21, 11, 5, 0)),
            ('waiting', datetime(2026, 12, 27, 23, 0, 0)),
        )
        self.assertEqual(
            e._get_monday_gather_phase(datetime(2026, 12, 22, 10, 52, 0)),
            ('waiting', datetime(2026, 12, 27, 23, 0, 0)),
        )
        self.assertEqual(
            e._get_monday_gather_phase(datetime(2026, 12, 22, 10, 55, 0)),
            ('tuesday_recall', datetime(2026, 12, 22, 11, 0, 0)),
        )
        self.assertEqual(
            e._get_monday_gather_phase(datetime(2026, 12, 22, 11, 5, 0)),
            ('waiting', datetime(2026, 12, 27, 23, 0, 0)),
        )

        # Toggle ON on Sunday 23:30 -> inline on gather line, no standalone monday_gather footer
        clock = {'now': datetime(2026, 12, 20, 23, 30, 0)}
        e._now_fn = lambda: clock['now']
        self.assertTrue(e.set_monday_gather(True))
        self.assertTrue(e.monday_gather_enabled)
        tasks_txt = e.format_tasks()
        gather_line = [ln for ln in tasks_txt.splitlines() if ' gather ' in ln][0]
        self.assertIn('monday_gather (phase1_prep)', gather_line)
        self.assertTrue(tasks_txt.splitlines()[-1].startswith('✅ recover:'))
        self.assertIn('✅ Monday Gather: ON (phase1_prep)', e.format_monday_gather_status())
        self.assertIn('2026-12-21 11:00', e.format_monday_gather_status())

        # start_loop() preserves enabled flag while resetting cooldown
        e._monday_gather_cooldown_until = time.monotonic() + 500.0
        e.start_loop()
        self.assertTrue(e.monday_gather_enabled)
        self.assertEqual(e._monday_gather_cooldown_until, 0.0)

        # Disable clears enabled flag and removes inline monday_gather tag
        self.assertTrue(e.set_monday_gather(False))
        self.assertFalse(e.monday_gather_enabled)
        self.assertNotIn('monday_gather', e.format_tasks())

    def test_weekly_repeating_schedule_full_lifecycle(self):
        from datetime import datetime

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='mg_weekly', enabled_tasks={'gather'},
            gather_squads=[2, 3, 4], gather_levels=[10, 9, 8, 7],
            daily_gather_recall=False, daily_dw_enabled=False, daily_de_enabled=False,
        )
        e._sleep = lambda _s: None
        msgs = []
        e.set_notifier(msgs.append)
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        # Start on Sunday 2026-12-20 23:30 (11.5h before Monday 11:00)
        clock = {'now': datetime(2026, 12, 20, 23, 30, 0)}
        e._now_fn = lambda: clock['now']
        self.assertTrue(e.set_monday_gather(True))

        class WorldSearchMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                if os.path.basename(path) == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = WorldSearchMatcher()
        e.squad_positions = {1: None, 2: (58, 440), 3: (58, 520), 4: (58, 600)}

        # Map avatar y -> (status_txt, rem_sec)
        sidebar_by_y = {
            440: ('採集中 12:00:00', 12 * 3600),  # finishes Mon 11:30 (>= 11:00)
            520: ('採集中 06:00:00', 6 * 3600),   # finishes Mon 05:30 (< 11:00!)
            600: ('採集中 12:00:00', 12 * 3600),  # finishes Mon 11:30 (>= 11:00)
        }
        engine_mod.read_sidebar_status_and_remaining = lambda scr, pos, ocr: sidebar_by_y.get(pos[1], ('', None))

        dispatched = []
        run_results = [True, False, True]

        class SpyMondayTask:
            def __init__(self, driver, target_squad, target_dt, **kwargs):
                self.target_squad = target_squad
                self.target_dt = target_dt
                self.dispatched_squad = None
                self.last_gather_info = None

            def set_notifier(self, fn):
                pass

            def set_kill_event(self, ev):
                pass

            def run(self):
                dispatched.append((self.target_squad, self.target_dt))
                ok = run_results.pop(0)
                if ok:
                    self.dispatched_squad = self.target_squad
                    self.last_gather_info = f'Monday Squad {self.target_squad} -> Gold Lv.9'
                return ok

        recalled = []
        recalled_reasons = []

        class SpyRecallTask:
            def __init__(self, driver, squad_id, avatar_pos, screen=None, **kwargs):
                self.squad_id = squad_id
                self.avatar_pos = avatar_pos
                self.reason = kwargs.get('reason')

            def set_notifier(self, fn):
                pass

            def set_kill_event(self, ev):
                pass

            def run(self):
                recalled.append(self.squad_id)
                recalled_reasons.append(self.reason)
                return True

        regular_gather_calls = []

        class SpyRegularGather:
            dispatched_squad = 2
            last_gather_info = 'Squad 2 -> Gold Lv.10'

            def run(self):
                regular_gather_calls.append(True)
                return True

        engine_mod.MondayGatherTask = SpyMondayTask
        engine_mod.RecallGatheringSquadTask = SpyRecallTask
        e._task_instances['gather'] = SpyRegularGather()

        # 1. Sun 23:30 (phase1_prep -> Mon 11:00): dispatches Squad 3, 15s cooldown, suppresses regular gather
        before_ok = time.monotonic()
        e._cycle_tasks()
        self.assertEqual(dispatched, [(3, datetime(2026, 12, 21, 11, 0, 0))])
        self.assertEqual(e.stats.gather_count, 1)
        self.assertGreater(e._monday_gather_cooldown_until - before_ok, 10.0)
        self.assertLess(e._monday_gather_cooldown_until - before_ok, 30.0)
        self.assertEqual(regular_gather_calls, [])

        # 2. Mon 03:00 (phase1_prep): failure sets 900s retry cooldown AND falls through to normal gather for IDLE Squad 2
        clock['now'] = datetime(2026, 12, 21, 3, 0, 0)
        e._monday_gather_cooldown_until = 0.0
        e._gather_cooldown_until = 0.0
        e.squad_states[2] = engine_mod.TeamState.IDLE
        before_fail = time.monotonic()
        e._cycle_tasks()
        self.assertEqual(len(dispatched), 2)
        self.assertGreater(e._monday_gather_cooldown_until - before_fail, 850.0)
        self.assertLess(e._monday_gather_cooldown_until - before_fail, 950.0)
        self.assertEqual(len(regular_gather_calls), 1)

        # 2b. While still in phase1_prep 900s cooldown, an IDLE squad still runs normal gather
        e._gather_cooldown_until = 0.0
        e.squad_states[2] = engine_mod.TeamState.IDLE
        e._cycle_tasks()
        self.assertEqual(len(dispatched), 2)  # MondayGatherTask still on 900s cooldown
        self.assertEqual(len(regular_gather_calls), 2)

        # 3. Mon 11:05 (waiting): emits one-time Phase 1 end notice, stays ON, allows regular gather!
        clock['now'] = datetime(2026, 12, 21, 11, 5, 0)
        e._gather_cooldown_until = 0.0
        e.squad_states[2] = engine_mod.TeamState.IDLE
        e._cycle_tasks()
        self.assertTrue(e.monday_gather_enabled)
        self.assertEqual(len([m for m in msgs if 'Phase 1 ended' in m]), 1)
        self.assertEqual(len(regular_gather_calls), 3)
        # Next waiting cycle does NOT duplicate Phase 1 end notice
        e._gather_cooldown_until = 0.0
        e._cycle_tasks()
        self.assertEqual(len([m for m in msgs if 'Phase 1 ended' in m]), 1)

        # 4. Tue 10:56 (tuesday_recall): recalls ONLY '採集中' Squad 3 (skips '返回'/'行軍中'), suppresses regular gather
        clock['now'] = datetime(2026, 12, 22, 10, 56, 0)
        e._gather_cooldown_until = 0.0
        e.squad_states[2] = engine_mod.TeamState.IDLE
        sidebar_by_y[440] = ('返回 00:02:00', 120)
        sidebar_by_y[520] = ('採集中 04:00:00', 14400)
        sidebar_by_y[600] = ('行軍中 00:03:00', 180)
        reg_before_tue = len(regular_gather_calls)
        e._cycle_tasks()
        self.assertEqual(recalled, [3])
        self.assertEqual(recalled_reasons, ['Tue pre-11:00'])
        self.assertEqual(len(regular_gather_calls), reg_before_tue)

        # Next cycle after Squad 3 is returning: all recalled notice ONCE, 60s cooldown, STILL suppresses regular gather
        sidebar_by_y[520] = ('返回 00:01:30', 90)
        e._cycle_tasks()
        self.assertEqual(len([m for m in msgs if 'All gathering Squads 2/3/4 recalled' in m]), 1)
        self.assertEqual(len(regular_gather_calls), reg_before_tue)
        e._tuesday_recall_cooldown_until = 0.0
        e._cycle_tasks()
        self.assertEqual(len([m for m in msgs if 'All gathering Squads 2/3/4 recalled' in m]), 1)
        self.assertEqual(len(regular_gather_calls), reg_before_tue)

        # 5. Tue 11:05 (waiting): stays ON, allows regular gather again!
        clock['now'] = datetime(2026, 12, 22, 11, 5, 0)
        e._gather_cooldown_until = 0.0
        e.squad_states[2] = engine_mod.TeamState.IDLE
        e._cycle_tasks()
        self.assertTrue(e.monday_gather_enabled)
        self.assertEqual(len(regular_gather_calls), reg_before_tue + 1)

        # 6. Next Sun 2026-12-27 23:05 (new week's phase1_prep -> Mon 2026-12-28 11:00): resets per-week state & activates!
        clock['now'] = datetime(2026, 12, 27, 23, 5, 0)
        sidebar_by_y[440] = ('採集中 12:00:00', 12 * 3600)
        sidebar_by_y[520] = ('採集中 05:00:00', 5 * 3600)
        sidebar_by_y[600] = ('採集中 12:00:00', 12 * 3600)
        e._cycle_tasks()
        self.assertEqual(dispatched[-1], (3, datetime(2026, 12, 28, 11, 0, 0)))
        self.assertEqual(e._monday_gather_active_week_key, '2026-12-28')

    def test_tuesday_1055_deduplicates_when_both_daily_recall_and_monday_gather_enabled(self):
        from datetime import datetime

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='tue_dedup', enabled_tasks={'gather', 'alliance_gather'},
            gather_squads=[2, 3, 4], gather_levels=[10, 9],
            daily_gather_recall=True, daily_dw_enabled=False, daily_de_enabled=False,
        )
        e._sleep = lambda _s: None
        msgs = []
        e.set_notifier(msgs.append)
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)
        e.set_monday_gather(True)

        class WorldSearchMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                if os.path.basename(path) == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = WorldSearchMatcher()
        e.squad_positions = {1: (58, 360), 2: (58, 440), 3: (58, 520), 4: None}
        sidebar_by_y = {
            360: ('採集中 01:00:00', 3600),
            440: ('返回 00:01:00', 60),
            520: ('採集中 02:00:00', 7200),
        }
        engine_mod.read_sidebar_status_and_remaining = lambda scr, pos, ocr: sidebar_by_y.get(pos[1], ('', None))

        recalled = []

        class SpyRecallTask:
            def __init__(self, driver, squad_id, avatar_pos, screen=None, **kwargs):
                self.squad_id = squad_id
                self.reason = kwargs.get('reason')

            def set_notifier(self, fn):
                pass

            def set_kill_event(self, ev):
                pass

            def run(self):
                recalled.append((self.squad_id, self.reason))
                return True

        engine_mod.RecallGatheringSquadTask = SpyRecallTask

        # Tue 10:56 with BOTH daily_recall and monday_gather ON:
        # tuesday_recall defers to daily_recall, so only daily_recall runs (covers Squad 1 & 3)
        clock = {'now': datetime(2026, 12, 22, 10, 56, 0)}
        e._now_fn = lambda: clock['now']
        e._cycle_tasks()
        self.assertEqual(recalled, [(1, 'daily 10:55 recall')])
        self.assertNotIn('alliance_gather', e.enabled_tasks)

        sidebar_by_y[360] = ('返回 00:01:00', 60)
        e._cycle_tasks()
        self.assertEqual(recalled, [(1, 'daily 10:55 recall'), (3, 'daily 10:55 recall')])

        sidebar_by_y[520] = ('返回 00:01:00', 60)
        e._cycle_tasks()
        self.assertEqual(len([m for m in msgs if 'Daily 10:55 recall' in m]), 1)
        self.assertEqual(len([m for m in msgs if 'Monday Gather (Tue recall)' in m]), 0)

        # If daily_recall is OFF on Tue 10:56, tuesday_recall runs alone and pauses alliance_gather until 11:00
        e.enable_task('gather')
        e.set_daily_gather_recall(False)
        self.assertIn('alliance_gather', e.enabled_tasks)
        recalled.clear()
        sidebar_by_y[520] = ('採集中 02:00:00', 7200)
        e._cycle_tasks()
        self.assertEqual(recalled, [(3, 'Tue pre-11:00')])
        self.assertNotIn('alliance_gather', e.enabled_tasks)

        clock['now'] = datetime(2026, 12, 22, 11, 0, 0)
        e._sync_alliance_gather_daily_pause()
        self.assertIn('alliance_gather', e.enabled_tasks)

    def test_monday_gather_strictly_lower_priority_than_cycle_detectors(self):
        from datetime import datetime

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='mg_prio', enabled_tasks={'help', 'gather'},
        )
        e._sleep = lambda _s: None
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        e._now_fn = lambda: datetime(2026, 12, 21, 3, 0, 0)  # Monday 03:00 (phase1_prep)
        e.set_monday_gather(True)
        engine_mod.GameLaunchTask = make_task_class(True)

        ran = []
        e._task_instances['help'] = type('SpyHelp', (), {'run': lambda self, trigger_pos=None: ran.append('help') or True})()

        class ExplodingMondayTask:
            def __init__(self, *a, **kw):
                raise AssertionError('MondayGatherTask must NOT run when CYCLE_DETECTORS matched')

        engine_mod.MondayGatherTask = ExplodingMondayTask

        class HelpAndSearchMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                name = os.path.basename(path)
                if name == 'help_btn.png':
                    return (700, 1100)
                if name == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = HelpAndSearchMatcher()
        e._cycle_tasks()
        self.assertEqual(ran, ['help'])
        self.assertEqual(e.stats.alliance_help_count, 1)

    def test_phase1_prep_never_interrupts_non_gathering_busy_squads_and_waits_30s(self):
        from datetime import datetime

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='mg_busy_guard', enabled_tasks={'gather'},
        )
        e._sleep = lambda _s: None
        msgs = []
        e.set_notifier(msgs.append)
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        e._now_fn = lambda: datetime(2026, 12, 21, 3, 0, 0)  # Monday 03:00 (phase1_prep)
        e.set_monday_gather(True)
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        class WorldSearchMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                return (65, 1245) if os.path.basename(path) == 'search_btn.png' else None

            def find_template_img(self, *a, **kw):
                return None

        class ExplodingMondayTask:
            def __init__(self, *a, **kw):
                raise AssertionError('Must NOT interrupt non-gathering busy squads')

        e.matcher = WorldSearchMatcher()
        engine_mod.MondayGatherTask = ExplodingMondayTask
        e.squad_positions = {1: None, 2: (58, 440), 3: (58, 520), 4: (58, 600)}

        # S2 gathering >= 11:00, S3 returning ('返回'), S4 rallying ('集結中')
        sidebar_by_y = {
            440: ('採集中 09:00:00', 9 * 3600),
            520: ('返回 00:02:00', 120),
            600: ('集結中 00:04:00', 240),
        }
        engine_mod.read_sidebar_status_and_remaining = lambda scr, pos, ocr: sidebar_by_y[pos[1]]

        before_wait = time.monotonic()
        e._cycle_tasks()
        # Did not interrupt S3/S4, did NOT emit premature all-done notice, set 30s re-check cooldown
        self.assertEqual([m for m in msgs if 'all finish after' in m], [])
        self.assertGreater(e._monday_gather_cooldown_until - before_wait, 15.0)
        self.assertLess(e._monday_gather_cooldown_until - before_wait, 45.0)

        # Once S3 & S4 are also confirmed '採集中' >= 11:00 -> emits all-done notice ONCE + 900s cooldown
        sidebar_by_y[520] = ('採集中 09:00:00', 9 * 3600)
        sidebar_by_y[600] = ('採集中 09:00:00', 9 * 3600)
        e._monday_gather_cooldown_until = 0.0
        before_done = time.monotonic()
        e._cycle_tasks()
        self.assertEqual(len([m for m in msgs if 'all finish after 11:00' in m]), 1)
        self.assertGreater(e._monday_gather_cooldown_until - before_done, 850.0)

    def test_gather_preference_and_legacy_config_loading(self):
        orig_accounts = engine_mod.ACCOUNTS
        engine_mod.ACCOUNTS = [
            {
                'user_id': 'unified_acc',
                'gather_preference': {
                    'squads': [2, 4],
                    'levels': [9, 8],
                    'monday_gather': True,
                    'pause_sat': False,
                },
            },
            {
                'user_id': 'legacy_acc',
                'gather_squads': [3, 4],
                'gather_levels': [10, 8],
                'monday_gather': True,
                'pause_gather_sat': False,
            },
        ]
        try:
            e_uni = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='unified_acc')
            self.assertEqual(e_uni._gather_squads, [2, 4])
            self.assertEqual(e_uni._gather_levels, [9, 8])
            self.assertTrue(e_uni.monday_gather_enabled)
            self.assertFalse(e_uni.pause_gather_sat)

            e_leg = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='legacy_acc')
            self.assertEqual(e_leg._gather_squads, [3, 4])
            self.assertEqual(e_leg._gather_levels, [10, 9, 8])  # [10, 8] range expands highest -> lowest
            self.assertTrue(e_leg.monday_gather_enabled)
            self.assertFalse(e_leg.pause_gather_sat)
        finally:
            engine_mod.ACCOUNTS = orig_accounts

    def test_master_gather_toggle_gates_normal_monday_and_sat_pause_preserving_prefs(self):
        from datetime import datetime

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='master_gate', enabled_tasks={'gather'},
            gather_squads=[2, 4], gather_levels=[9, 8], pause_gather_sat=True,
        )
        e._sleep = lambda _s: None
        msgs = []
        e.set_notifier(msgs.append)
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        e.set_monday_gather(True)
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        class WorldSearchMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                return (65, 1245) if os.path.basename(path) == 'search_btn.png' else None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = WorldSearchMatcher()
        reg_calls = []
        e._task_instances['gather'] = type('SpyReg', (), {'run': lambda self: reg_calls.append(True) or True})()

        class ExplodingMondayTask:
            def __init__(self, *a, **kw):
                raise AssertionError('MondayGatherTask must NOT run when gather is disabled')

        engine_mod.MondayGatherTask = ExplodingMondayTask

        # Disable master gather -> suppresses monday_gather, Sat pause notices, AND normal gather
        e.disable_task('gather')
        msgs.clear()
        e._now_fn = lambda: datetime(2026, 12, 21, 3, 0, 0)  # Monday 03:00 (phase1_prep)
        e._cycle_tasks()
        e._now_fn = lambda: datetime(2026, 12, 19, 12, 0, 0)  # Saturday 12:00 (Sat pause)
        e._cycle_tasks()
        self.assertEqual(reg_calls, [])
        self.assertEqual([m for m in msgs if 'auto gather paused' in m], [])

        # Re-enabling gather preserves all saved sub-options and re-activates Sat pause notice
        e.enable_task('gather')
        self.assertTrue(e.monday_gather_enabled)
        self.assertTrue(e.pause_gather_sat)
        self.assertEqual(e._gather_squads, [2, 4])
        self.assertEqual(e._gather_levels, [9, 8])
        e._cycle_tasks()
        self.assertEqual(len([m for m in msgs if 'auto gather paused' in m]), 1)

    def test_set_gather_squads_levels_and_format_gather_status(self):
        from datetime import datetime

        e = self.make_engine()
        msgs = []
        e.set_notifier(msgs.append)

        # set_gather_squads deduplicates valid {2,3,4} and syncs task instance
        self.assertTrue(e.set_gather_squads([2, 3, 4, 3]))
        self.assertEqual(e._gather_squads, [2, 3, 4])
        self.assertEqual(e._task_instances['gather'].gather_squads, [2, 3, 4])
        # Rejects Squad 1, empty, out-of-range, bool
        for bad in ([1, 2], [], [5], [True], ['nope']):
            self.assertFalse(e.set_gather_squads(bad))
        self.assertEqual(e._gather_squads, [2, 3, 4])

        # set_gather_levels validates 1..15, expands ranges highest->lowest, syncs gather & learn_squads
        self.assertTrue(e.set_gather_levels([10, 9, 8, 9]))
        self.assertEqual(e._gather_levels, [10, 9, 8])
        self.assertEqual(e._task_instances['gather'].gather_levels, [10, 9, 8])
        self.assertEqual(e._task_instances['learn_squads'].gather_levels, [10, 9, 8])
        # Range syntax ([min, max], [max, min], 'min-max') expands highest -> lowest up to Lv.15
        self.assertTrue(e.set_gather_levels([6, 12]))
        self.assertEqual(e._gather_levels, [12, 11, 10, 9, 8, 7, 6])
        self.assertEqual(e._task_instances['gather'].gather_levels, [12, 11, 10, 9, 8, 7, 6])
        self.assertTrue(e.set_gather_levels('8-10'))
        self.assertEqual(e._gather_levels, [10, 9, 8])
        for bad in ([], [0], [16], [False], ['bad']):
            self.assertFalse(e.set_gather_levels(bad))
        self.assertEqual(e._gather_levels, [10, 9, 8])

        # format_gather_status & consolidated inline format_tasks()
        e._now_fn = lambda: datetime(2026, 12, 19, 12, 0, 0)  # Saturday 12:00 (Sat pause active)
        e.set_monday_gather(True)
        status = e.format_gather_status()
        self.assertIn('✅ gather: enabled', status)
        self.assertIn('Gold levels: 10→9→8 | Squads: 2,3,4', status)
        self.assertIn('Monday gather: ON (waiting)', status)
        self.assertIn('Sat pause (Sat 11:00–Sun 11:00): ON (active now)', status)

        self.assertIn('Daily 10:55 recall (10:55–11:30): ON', status)

        tasks_txt = e.format_tasks()
        lines = tasks_txt.splitlines()
        gather_line = [ln for ln in lines if ' gather ' in ln][0]
        self.assertIn('Gold Lv.10→8, Squads 2,3,4, monday_gather (waiting), sat_pause, daily_recall [paused Sat 11:00–Sun 11:00]', gather_line)
        self.assertFalse(any(ln.strip().startswith(('✅ monday_gather', '❌ monday_gather')) for ln in lines))


class TestPeriodicCaptureCleanup(EngineTestCase):
    def test_maybe_cleanup_old_captures_24h_interval_and_error_isolation(self):
        from unittest import mock

        self.assertEqual(BotEngine.CAPTURE_CLEANUP_INTERVAL_SECONDS, 86400.0)
        now = [1000.0]
        file_cleanup_calls = []
        db_prune_calls = []

        def fake_cleanup():
            file_cleanup_calls.append(now[0])
            if len(file_cleanup_calls) == 2:
                raise RuntimeError('simulated disk error')
            return 0

        def fake_prune():
            db_prune_calls.append(now[0])
            if len(db_prune_calls) == 3:
                raise RuntimeError('simulated db error')
            return 0

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        with (
            mock.patch.object(engine_mod.time, 'monotonic', side_effect=lambda: now[0]),
            mock.patch.object(engine_mod, 'cleanup_old_files', side_effect=fake_cleanup),
        ):
            e = BotEngine(
                drv, cycle_interval=0.1, logger=self.logger,
                user_id='cleanup_user', enabled_tasks=set(), recover_mode='safe',
            )
            e.logger.prune_old_records = fake_prune
            e._update_squad_state = lambda _scr: None
            e._sleep = lambda _s: None
            e.stop_event.clear()
            self.assertEqual(e._last_capture_cleanup_ts, 1000.0)

            # Before 24h elapsed -> both skipped
            now[0] = 1000.0 + 86399.0
            e._cycle_tasks()
            self.assertEqual(file_cleanup_calls, [])
            self.assertEqual(db_prune_calls, [])
            self.assertEqual(e._last_capture_cleanup_ts, 1000.0)

            # At 24h elapsed -> both run once and update timestamp
            now[0] = 1000.0 + 86400.0
            e._cycle_tasks()
            self.assertEqual(file_cleanup_calls, [87400.0])
            self.assertEqual(db_prune_calls, [87400.0])
            self.assertEqual(e._last_capture_cleanup_ts, 87400.0)

            # Immediately after -> both skipped
            now[0] = 87410.0
            e._cycle_tasks()
            self.assertEqual(file_cleanup_calls, [87400.0])
            self.assertEqual(db_prune_calls, [87400.0])

            # Next 24h -> cleanup_old_files raises, but prune_old_records STILL runs and _cycle_tasks survives
            now[0] = 87400.0 + 86400.0
            e._cycle_tasks()
            self.assertEqual(file_cleanup_calls, [87400.0, 173800.0])
            self.assertEqual(db_prune_calls, [87400.0, 173800.0])
            self.assertEqual(e._last_capture_cleanup_ts, 173800.0)
            self.assertFalse(e.stop_event.is_set())

            # Third 24h -> prune_old_records raises, but cleanup_old_files ran and _cycle_tasks survives
            now[0] = 173800.0 + 86400.0
            e._cycle_tasks()
            self.assertEqual(file_cleanup_calls, [87400.0, 173800.0, 260200.0])
            self.assertEqual(db_prune_calls, [87400.0, 173800.0, 260200.0])
            self.assertFalse(e.stop_event.is_set())


class TestSquadSidebarClassification(EngineTestCase):
    def setUp(self):
        super().setUp()
        self._orig_log_dir = engine_mod.LOG_DIR
        engine_mod.LOG_DIR = self._tmp.name

    def tearDown(self):
        engine_mod.LOG_DIR = self._orig_log_dir
        super().tearDown()

    def test_classify_sidebar_state_all_categories_timer_dedup_and_fallback(self):
        from unittest import mock

        TeamState = engine_mod.TeamState
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='classify_u', enabled_tasks=set(), recover_mode='safe',
        )
        frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        cases = [
            (1, ('採集中 02:45:10', 9910), TeamState.GATHERING, '採集中 02:45:10'),
            (1, ('採集中', 9910), TeamState.GATHERING, '採集中 02:45:10'),
            (2, ('挖掘中', 120), TeamState.DIGGING, '挖掘中 00:02:00'),
            (1, ('集結中', 60), TeamState.RALLYING, '集結中 00:01:00'),
            (2, ('行軍中', 35), TeamState.MOVING, '行軍中 00:00:35'),
            (3, ('返回', 20), TeamState.RETURNING, '返回 00:00:20'),
            (4, ('駐守中', None), TeamState.BUSY, '駐守中'),
            (1, ('', None), TeamState.RALLYING, ''),
            (2, ('', None), TeamState.MOVING, ''),
        ]
        for sid, ocr_ret, expected_state, expected_detail in cases:
            with mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', return_value=ocr_ret):
                st, detail = e._classify_sidebar_state(frame, sid, (58, 420))
            self.assertEqual(st, expected_state, (sid, ocr_ret))
            self.assertEqual(detail, expected_detail, (sid, ocr_ret))

        # OCR exception falls back safely without raising
        with mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', side_effect=RuntimeError('ocr boom')):
            self.assertEqual(e._classify_sidebar_state(frame, 1, (58, 420)), (TeamState.RALLYING, ''))
            self.assertEqual(e._classify_sidebar_state(frame, 2, (58, 420)), (TeamState.MOVING, ''))

    def test_update_squad_state_steady_no_ocr_moving_20s_recheck_and_format_squads_refresh(self):
        from unittest import mock

        TeamState = engine_mod.TeamState
        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='sidebar_u', enabled_tasks=set(), recover_mode='safe',
            gather_squads=[2, 3], gather_levels=[10, 9, 8, 7],
        )

        # Register high-contrast templates for Squad 1 and Squad 2
        rng = np.random.RandomState(42)
        t1 = rng.randint(0, 256, (40, 58, 3), dtype=np.uint8)
        t2 = rng.randint(0, 256, (40, 58, 3), dtype=np.uint8)
        e.set_squad_template(1, t1)
        e.set_squad_template(2, t2)
        self.assertIn(1, e._squad_templates)
        self.assertIn(2, e._squad_templates)

        visible_positions = {1: (58, 420), 2: (58, 520)}

        class PosMatcher:
            def find_template_img(self, scr, tmpl, threshold=0.80, scan_area=None):
                if np.array_equal(tmpl, t1):
                    return visible_positions.get(1)
                if np.array_equal(tmpl, t2):
                    return visible_positions.get(2)
                return None

            def find_template(self, *a, **kw):
                return None

        e.matcher = PosMatcher()

        now = [100.0]
        ocr_by_y = {
            420: ('採集中 02:45:10', 9910),
            520: ('行軍中', 15),
        }
        ocr_calls = []

        def fake_read(scr, pos, ocr_engine):
            ocr_calls.append((pos[1], now[0]))
            return ocr_by_y[pos[1]]

        with (
            mock.patch.object(engine_mod.time, 'monotonic', side_effect=lambda: now[0]),
            mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', side_effect=fake_read),
        ):
            # 1. IDLE -> busy transition runs OCR once per busy squad
            e._update_squad_state(frame)
            self.assertEqual(e.squad_states[1], TeamState.GATHERING)
            self.assertEqual(e.team_state, TeamState.GATHERING)
            self.assertEqual(e.squad_states[2], TeamState.MOVING)
            self.assertEqual([y for y, _ in ocr_calls], [420, 520])
            txt1 = e.format_squads(refresh=False)
            self.assertIn('🟠 Squad 1 (DW/ZB): GATHERING (採集中 02:45:10) [tracked]', txt1)
            self.assertIn('🟠 Squad 2 (DE/DS/Gather): MOVING (行軍中 00:00:15) [tracked]', txt1)

            # 2. Steady 3s cycle -> ZERO extra OCR calls
            now[0] = 103.0
            e._update_squad_state(frame)
            self.assertEqual(len(ocr_calls), 2)

            # 3. After 20s -> ONLY MOVING Squad 2 re-checks OCR (Squad 1 GATHERING skipped)
            now[0] = 121.0
            ocr_by_y[520] = ('採集中 05:00:00', 18000)
            e._update_squad_state(frame)
            self.assertEqual([y for y, _ in ocr_calls], [420, 520, 520])
            self.assertEqual(e.squad_states[2], TeamState.GATHERING)
            self.assertEqual(e.squad_status_details[2], '採集中 05:00:00')

            # 4. Both GATHERING -> ZERO extra OCR even after 30s
            now[0] = 151.0
            e._update_squad_state(frame)
            self.assertEqual(len(ocr_calls), 3)

            # 5. format_squads(refresh=True) takes live screenshot and forces OCR on all busy squads
            now[0] = 152.0
            ocr_by_y[420] = ('採集中 02:44:19', 9859)
            live_shots = []
            orig_shot = drv.screenshot
            drv.screenshot = lambda: (live_shots.append(True) or orig_shot())
            txt_live = e.format_squads(refresh=True)
            self.assertEqual(len(live_shots), 1)
            self.assertEqual([y for y, _ in ocr_calls[3:]], [420, 520])
            self.assertIn('🟠 Squad 1 (DW/ZB): GATHERING (採集中 02:44:19) [tracked]', txt_live)
            self.assertIn('🟠 Squad 2 (DE/DS/Gather): GATHERING (採集中 05:00:00) [tracked]', txt_live)

            # 6. Squad 1 disappears -> requires 2 consecutive misses (A3) before becoming IDLE & clearing stale detail
            visible_positions[1] = None
            e._update_squad_state(frame)
            self.assertEqual(e.squad_states[1], TeamState.GATHERING)
            e._update_squad_state(frame)
            self.assertEqual(e.squad_states[1], TeamState.IDLE)
            self.assertEqual(e.team_state, TeamState.IDLE)
            self.assertEqual(e.squad_status_details[1], '')
            self.assertIn('🟢 Squad 1 (DW/ZB): IDLE [tracked]', e.format_squads(refresh=False))


class TestRallyDEAndMutualExclusion(EngineTestCase):
    def test_stats_rally_breakdown_format_and_reset_in_cycle_and_manual_run(self):
        from tasks.daily_tasks import MonsterType

        TeamState = engine_mod.TeamState
        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='stats_rally_u', enabled_tasks={'rally'}, recover_mode='safe',
        )
        e.set_rally_preference([
            {'name': 'DE', 'enabled': True, 'level': [20, 30], 'whitelist': []},
            {'name': 'ZB', 'enabled': True, 'level': 70, 'whitelist': []},
        ])
        e._update_squad_state = lambda _scr: None
        e.stop_event.clear()
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        class RallyTriggerMatcher:
            def find_template(self, scr, path, threshold=0.8, scan_area=None):
                if os.path.basename(path) == 'party_notification_btn.png':
                    return (820, 1020)
                return None

        e.matcher = RallyTriggerMatcher()

        # 1. Cycle DE rally dispatched on Squad 3 -> increments DE, marks Squad 3 RALLYING, keeps Squad 1 IDLE
        seen_avail = []

        class FakeCycleDERally:
            def __init__(self):
                self.dispatched_squad = 3
                self.last_joined_type = MonsterType.DE
                self.last_join_info = 'Doom Elite Lv.30'

            def run(self, trigger_pos=None, available_squads=None):
                seen_avail.append(set(available_squads) if available_squads is not None else None)
                return (MonsterType.DE, 30, True, 'Lead')

        e._task_instances['rally'] = FakeCycleDERally()
        e._cycle_tasks()
        self.assertEqual(seen_avail, [{1, 2, 3, 4}])
        self.assertEqual(e.stats.rally_de_count, 1)
        self.assertEqual(e.squad_states[3], TeamState.RALLYING)
        self.assertEqual(e.squad_states[1], TeamState.IDLE)
        self.assertEqual(e.team_state, TeamState.IDLE)

        # 2. Manual _run_task_once('rally') joining ZB on Squad 1 -> increments ZB & marks Squad 1 RALLYING
        class FakeManualZBRally:
            def __init__(self, driver, rally_pref=None):
                self.dispatched_squad = 1
                self.last_joined_type = MonsterType.ZB
                self.last_join_info = 'Zombie Boss Lv.65'

            def run(self):
                return (MonsterType.ZB, 65, True, 'LeadZB')

        orig_rally = engine_mod.TASK_MAP['rally']
        engine_mod.TASK_MAP['rally'] = FakeManualZBRally
        try:
            e._run_task_once('rally')
        finally:
            engine_mod.TASK_MAP['rally'] = orig_rally

        self.assertEqual(e.stats.rally_zb_count, 1)
        self.assertEqual(e.squad_states[1], TeamState.RALLYING)
        self.assertEqual(e.team_state, TeamState.RALLYING)

        # String recording + format_stats + reset
        e.stats.record_rally('dw')
        formatted = e.stats.format_stats()
        self.assertIn('📊 Stats (Today 11:00–10:59 | Total)', formatted)
        self.assertIn('Rallies Joined (Today): 3 (DE: 1, DS: 0, DW: 1, ZB: 1)', formatted)
        self.assertIn('Rallies Joined (Total): 3 (DE: 1, DS: 0, DW: 1, ZB: 1)', formatted)
        e.reset_stats()
        cleared = e.stats.format_stats()
        self.assertIn('Rallies Joined (Today): 0 (DE: 0, DS: 0, DW: 0, ZB: 0)', cleared)
        self.assertIn('Rallies Joined (Total): 0 (DE: 0, DS: 0, DW: 0, ZB: 0)', cleared)

    def test_set_de_preference_ranges_validation_and_format_tasks_subtask_awareness(self):
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='de_pref_u', enabled_tasks={'rally', 'gather'}, recover_mode='safe',
        )
        # B1 startup reconciliation: no rally sub-task enabled -> drops 'rally', keeps 'gather'
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertIn('gather', e.enabled_tasks)
        # Explicitly verify format_tasks() when 'rally' is enabled with all sub-tasks off
        e.enabled_tasks.add('rally')
        e.set_rally_preference([{'name': 'DE', 'enabled': False, 'level': [30, 30], 'whitelist': []}])
        self.assertIn('❌ rally  - disabled (all sub-tasks off)', e.format_tasks())

        # Range formats
        self.assertTrue(e.set_DE_preference(True, 15, 30))
        self.assertEqual(e._rally_preference[0]['level'], [15, 30])
        self.assertIn('✅ rally  - DE (Lv 15-30, sq2/3) enabled', e.format_tasks())

        self.assertTrue(e.set_DE_preference(True, [20, 25]))
        self.assertEqual(e._rally_preference[0]['level'], [20, 25])

        self.assertTrue(e.set_DE_preference(True, '10，20'))
        self.assertEqual(e._rally_preference[0]['level'], [10, 20])

        self.assertTrue(e.set_DE_preference(True, 30))
        self.assertEqual(e._rally_preference[0]['level'], 30)

        # Invalid inputs rejected without mutating stored value
        for args in ((True, 30, 15), (True, 0, 10), (True, True, 30), (True, 'bad')):
            self.assertFalse(e.set_DE_preference(*args), args)
        self.assertEqual(e._rally_preference[0]['level'], 30)

        # Gather with all sub-tasks empty/off -> ❌ gather - disabled (all sub-tasks off)
        e.enable_task('gather')
        e._gather_squads = []
        e._gather_levels = []
        e._monday_gather_enabled = False
        self.assertIn('❌ gather  - disabled (all sub-tasks off)', e.format_tasks())

    def test_enable_rally_and_gather_mutual_exclusion_and_queued_recall(self):
        from unittest import mock

        TeamState = engine_mod.TeamState
        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='mutex_u', enabled_tasks={'gather'}, recover_mode='safe',
        )
        msgs = []
        e.set_notifier(msgs.append)

        # 1. Direct enable_task('rally') is rejected without touching gather
        e.enable_task('rally')
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertIn('gather', e.enabled_tasks)
        self.assertTrue(e.command_queue.empty())

        # 2. enable_task('de') enables DE + rally, auto-disables gather, and queues recall_gathering
        e.set_rally_preference([{'name': 'DE', 'enabled': False, 'level': [20, 30], 'whitelist': ['Lead']}])
        msgs.clear()
        e.enable_task('de')
        self.assertIn('rally', e.enabled_tasks)
        self.assertNotIn('gather', e.enabled_tasks)
        self.assertTrue(any("Auto-disabled 'gather'" in m and 'Queued recall' in m for m in msgs), msgs)

        # Drain queued recall_gathering: Squad 1 is RALLYING (skipped), Squad 2 & 3 are GATHERING (recalled)
        recalled_sids = []

        def fake_update(scr, force_ocr=False):
            e.squad_positions = {1: (58, 380), 2: (58, 450), 3: (58, 520), 4: None}
            if not recalled_sids:
                e.squad_states = {
                    1: TeamState.RALLYING,
                    2: TeamState.GATHERING,
                    3: TeamState.GATHERING,
                    4: TeamState.IDLE,
                }
            elif len(recalled_sids) == 1:
                e.squad_states[2] = TeamState.RETURNING

        recalled_reasons = []

        class FakeRecallTask:
            def __init__(self, driver, squad_id, pos, screen=None, avatar_template=None, reason=''):
                self.squad_id = squad_id
                self.reason = reason

            def run(self):
                recalled_sids.append(self.squad_id)
                recalled_reasons.append(self.reason)
                return True

        e._update_squad_state = fake_update
        e.stop_event.clear()  # running -> drain executes recall immediately (A4 defers while stopped/paused)
        with mock.patch.object(engine_mod, 'RecallGatheringSquadTask', FakeRecallTask):
            e._drain_commands()

        self.assertEqual(recalled_sids, [2, 3])
        self.assertEqual(recalled_reasons, ['switching to rally', 'switching to rally'])
        self.assertEqual(e.squad_states[2], TeamState.RETURNING)
        self.assertEqual(e.squad_states[3], TeamState.RETURNING)
        self.assertTrue(any('Recalled gathering squad(s): Squad 2, Squad 3' in m for m in msgs), msgs)

        # 3. enable_task('gather') auto-disables rally AND all DE/DW/ZB sub-tasks (keeping saved level/whitelist)
        msgs.clear()
        e.enable_task('gather')
        self.assertIn('gather', e.enabled_tasks)
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertFalse(e._rally_preference[0]['enabled'])
        self.assertEqual(e._rally_preference[0]['level'], [20, 30])
        self.assertEqual(e._rally_preference[0]['whitelist'], ['Lead'])
        self.assertTrue(any("Auto-disabled 'rally'" in m for m in msgs), msgs)

    def test_eligible_rally_check_gates_de_on_squad_2_3_and_dw_zb_on_squad_1(self):
        TeamState = engine_mod.TeamState
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='elig_u', enabled_tasks={'rally'}, recover_mode='safe',
        )

        # DE only: needs Squad 2 or 3 IDLE (Squad 1 & 4 IDLE is NOT enough)
        e.set_rally_preference([{'name': 'DE', 'enabled': True, 'level': [20, 30], 'whitelist': []}])
        e.squad_states = {1: TeamState.IDLE, 2: TeamState.GATHERING, 3: TeamState.GATHERING, 4: TeamState.IDLE}
        e.team_state = TeamState.IDLE
        self.assertEqual(e._eligible_rally_check(), (False, {1, 4}))

        e.squad_states[3] = TeamState.IDLE
        self.assertEqual(e._eligible_rally_check(), (True, {1, 3, 4}))

        # DW only: strictly needs configured Squad 1 IDLE
        e.set_rally_preference([{'name': 'DW', 'enabled': True, 'level': [210, 220], 'squads': [1], 'whitelist': []}])
        e.squad_states = {1: TeamState.RALLYING, 2: TeamState.IDLE, 3: TeamState.IDLE, 4: TeamState.IDLE}
        e.team_state = TeamState.RALLYING
        self.assertEqual(e._eligible_rally_check(), (False, {2, 3, 4}))

        e.squad_states[1] = TeamState.IDLE
        e.team_state = TeamState.IDLE
        self.assertEqual(e._eligible_rally_check(), (True, {1, 2, 3, 4}))

        # ZB only: Lv. <= 60 allows ANY idle squad -> eligible when {2, 3, 4} idle, False only when all 4 busy
        e.set_rally_preference([{'name': 'ZB', 'enabled': True, 'level': 70, 'squads': [1], 'whitelist': []}])
        e.squad_states = {1: TeamState.RALLYING, 2: TeamState.IDLE, 3: TeamState.IDLE, 4: TeamState.IDLE}
        e.team_state = TeamState.RALLYING
        self.assertEqual(e._eligible_rally_check(), (True, {2, 3, 4}))

        e.squad_states = {1: TeamState.RALLYING, 2: TeamState.GATHERING, 3: TeamState.GATHERING, 4: TeamState.MOVING}
        e.team_state = TeamState.RALLYING
        self.assertEqual(e._eligible_rally_check(), (False, set()))

        # Both DE & ZB enabled with Squad 1 busy and Squad 2 idle -> eligible with {2, 4}
        e.set_rally_preference([
            {'name': 'DE', 'enabled': True, 'level': [20, 30], 'whitelist': []},
            {'name': 'ZB', 'enabled': True, 'level': 70, 'whitelist': []},
        ])
        e.squad_states = {1: TeamState.RALLYING, 2: TeamState.IDLE, 3: TeamState.GATHERING, 4: TeamState.IDLE}
        e.team_state = TeamState.RALLYING
        self.assertEqual(e._eligible_rally_check(), (True, {2, 4}))

    def test_enabling_de_dw_or_zb_auto_enables_rally_only_when_rally_was_off(self):
        # 1. Each of DE, DW, ZB auto-enables rally, disables gather, queues recall, and shows ✅ rally
        for label, setter in (
            ('DE', lambda eng: eng.set_DE_preference(True, 15, 30)),
            ('DW', lambda eng: eng.set_DW_preference(True, 170)),
            ('ZB', lambda eng: eng.set_ZB_preference(True, 70)),
        ):
            e = BotEngine(
                RecoverDriver(), cycle_interval=0.1, logger=self.logger,
                user_id=f'auto_rally_{label}', enabled_tasks={'gather'}, recover_mode='safe',
            )
            e.set_rally_preference([])
            msgs = []
            e.set_notifier(msgs.append)

            setter(e)

            self.assertIn('rally', e.enabled_tasks, label)
            self.assertNotIn('gather', e.enabled_tasks, label)
            self.assertIn('✅ rally', e.format_tasks(), label)
            self.assertEqual(e.command_queue.get_nowait(), ('recall_gathering', None), label)
            self.assertTrue(any("Cycle task 'rally' enabled." in m for m in msgs), (label, msgs))

            # 2. Enabling a second sub-task while rally is ALREADY active does NOT re-queue recall or re-emit
            msgs.clear()
            if label == 'DE':
                e.set_DW_preference(True, 180)
            else:
                e.set_DE_preference(True, 20, 30)
            self.assertTrue(e.command_queue.empty(), label)
            self.assertFalse(any("Cycle task 'rally' enabled." in m for m in msgs), (label, msgs))

        # 3. Disabling a sub-task (enabled=False) does NOT enable rally or disable gather
        e_off = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='auto_rally_off', enabled_tasks={'gather'}, recover_mode='safe',
        )
        e_off.set_rally_preference([])
        e_off.set_DE_preference(False, 15, 30)
        e_off.set_DW_preference(False, 170)
        e_off.set_ZB_preference(False, 70)
        self.assertNotIn('rally', e_off.enabled_tasks)
        self.assertIn('gather', e_off.enabled_tasks)
        self.assertTrue(e_off.command_queue.empty())

    def test_set_dw_preference_ranges_validation_and_format_tasks(self):
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='dw_pref_u', enabled_tasks={'rally'}, recover_mode='safe',
        )
        e.set_rally_preference([
            {'name': 'DE', 'enabled': True, 'level': [30, 30], 'whitelist': []},
            {'name': 'DW', 'enabled': False, 'level': 170, 'whitelist': []},
        ])

        self.assertTrue(e.set_DW_preference(True, 210, 220))
        dw_pref = [p for p in e._rally_preference if p['name'] == 'DW'][0]
        self.assertEqual(dw_pref['level'], [210, 220])
        tasks_txt = e.format_tasks()
        self.assertIn('DE (Lv 30-30, sq2/3)', tasks_txt)
        self.assertIn('DW (Lv 210-220, sq1)', tasks_txt)

        self.assertTrue(e.set_DW_preference(True, [200, 215]))
        self.assertEqual(dw_pref['level'], [200, 215])

        self.assertTrue(e.set_DW_preference(True, '190，205'))
        self.assertEqual(dw_pref['level'], [190, 205])

        self.assertTrue(e.set_DW_preference(True, 210))
        self.assertEqual(dw_pref['level'], 210)

        # Invalid ranges/types rejected without mutating stored value
        for bad in ((True, 220, 210), (True, 0, 10), (True, True, 220), (True, 'bad')):
            self.assertFalse(e.set_DW_preference(*bad), bad)
        self.assertEqual(dw_pref['level'], 210)

    def test_enable_disable_rally_subtasks_preserves_saved_settings_and_rejects_direct_rally(self):
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='subtask_toggle_u', enabled_tasks={'gather'}, recover_mode='safe',
        )
        e.set_rally_preference([
            {'name': 'DE', 'enabled': False, 'level': [18, 28], 'whitelist': ['LeadDE']},
            {'name': 'DW', 'enabled': False, 'level': [205, 215], 'whitelist': ['LeadDW']},
            {'name': 'ZB', 'enabled': False, 'level': 68, 'whitelist': ['VIP']},
        ])
        msgs = []
        e.set_notifier(msgs.append)

        # 1. Direct enable_task('rally') rejected with zero state mutation
        e.enable_task('rally')
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertIn('gather', e.enabled_tasks)
        self.assertTrue(e.command_queue.empty())
        self.assertTrue(all(not p['enabled'] for p in e._rally_preference))

        # 2. enable_task('de') activates rally, preserves saved level & whitelist, disables gather & queues recall
        e.enable_task('de')
        self.assertIn('rally', e.enabled_tasks)
        self.assertNotIn('gather', e.enabled_tasks)
        self.assertEqual(e.command_queue.get_nowait(), ('recall_gathering', None))
        de_p = [p for p in e._rally_preference if p['name'] == 'DE'][0]
        self.assertTrue(de_p['enabled'])
        self.assertEqual(de_p['level'], [18, 28])
        self.assertEqual(de_p['whitelist'], ['LeadDE'])

        # 3. enable_task('dw') & enable_task('zb') while rally is already active preserve settings & do NOT re-queue recall
        e.enable_task('dw')
        e.enable_task('zb')
        self.assertTrue(e.command_queue.empty())
        dw_p = [p for p in e._rally_preference if p['name'] == 'DW'][0]
        zb_p = [p for p in e._rally_preference if p['name'] == 'ZB'][0]
        self.assertTrue(dw_p['enabled'])
        self.assertEqual(dw_p['level'], [205, 215])
        self.assertEqual(dw_p['whitelist'], ['LeadDW'])
        self.assertTrue(zb_p['enabled'])
        self.assertEqual(zb_p['level'], 68)
        self.assertEqual(zb_p['whitelist'], ['VIP'])

        # 4. disable_task('de') and ('dw') keep rally ON while ZB remains enabled
        e.disable_task('de')
        self.assertFalse(de_p['enabled'])
        self.assertIn('rally', e.enabled_tasks)
        e.disable_task('dw')
        self.assertFalse(dw_p['enabled'])
        self.assertIn('rally', e.enabled_tasks)

        # 5. disable_task('zb') turns off last sub-task -> discards 'rally' while keeping saved settings
        e.disable_task('zb')
        self.assertFalse(zb_p['enabled'])
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertEqual(zb_p['level'], 68)
        self.assertEqual(zb_p['whitelist'], ['VIP'])

        # 6. disable_task('rally') turns off rally AND all DE/DW/ZB sub-tasks keeping saved levels & whitelists
        e.enable_task('de')
        e.enable_task('zb')
        self.assertIn('rally', e.enabled_tasks)
        self.assertTrue(de_p['enabled'] and zb_p['enabled'])
        e.disable_task('rally')
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertTrue(all(not p['enabled'] for p in e._rally_preference))
        self.assertEqual(de_p['level'], [18, 28])
        self.assertEqual(de_p['whitelist'], ['LeadDE'])
        self.assertEqual(dw_p['level'], [205, 215])
        self.assertEqual(zb_p['level'], 68)
        self.assertEqual(zb_p['whitelist'], ['VIP'])

    def test_set_rally_squads_dynamic_roles_format_tasks_and_eligible_check(self):
        TeamState = engine_mod.TeamState
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='rally_sq_u', enabled_tasks={'rally'}, recover_mode='safe',
            gather_squads=[2, 3], gather_levels=[10, 9, 8, 7],
        )
        e.set_rally_preference([
            {'name': 'DE', 'enabled': True, 'level': [30, 30], 'squads': [2, 3], 'whitelist': []},
            {'name': 'DW', 'enabled': True, 'level': [210, 220], 'squads': [1], 'whitelist': []},
            {'name': 'ZB', 'enabled': True, 'level': 70, 'squads': [1], 'whitelist': []},
        ])

        # Valid updates (dedup, Chinese comma, case-insensitive rally name)
        self.assertTrue(e.set_rally_squads('de', [2, 4, 2]))
        self.assertTrue(e.set_rally_squads('DW', '1，4'))
        self.assertTrue(e.set_rally_squads('zb', [3]))
        by_name = {p['name']: p for p in e._rally_preference}
        self.assertEqual(by_name['DE']['squads'], [2, 4])
        self.assertEqual(by_name['DW']['squads'], [1, 4])
        self.assertEqual(by_name['ZB']['squads'], [3])

        # Invalid inputs rejected without mutating saved squads
        for bad_name, bad_sq in (
            ('BAD', [1]),
            ('DE', []),
            ('DE', [0]),
            ('DE', [5]),
            ('DE', [True]),
            ('DE', 2),
        ):
            self.assertFalse(e.set_rally_squads(bad_name, bad_sq), (bad_name, bad_sq))
        self.assertEqual(by_name['DE']['squads'], [2, 4])

        # Dynamic format_squads() role labels reflect custom rally + gather squads
        sq_txt = e.format_squads(refresh=False)
        self.assertIn('Squad 1 (DW):', sq_txt)
        self.assertIn('Squad 2 (DE/DS/Gather):', sq_txt)
        self.assertIn('Squad 3 (ZB/DS/Gather):', sq_txt)
        self.assertIn('Squad 4 (DW/DE):', sq_txt)

        # format_tasks() renders sq... suffixes (with / ≤60:any on ZB when < 4 squads configured)
        tasks_txt = e.format_tasks()
        self.assertIn('DE (Lv 30-30, sq2/4)', tasks_txt)
        self.assertIn('DW (Lv 210-220, sq1/4)', tasks_txt)
        self.assertIn('ZB (Lv 70, sq3 / ≤60:any)', tasks_txt)

        # When ZB already configures all 4 squads, / ≤60:any is omitted
        self.assertTrue(e.set_rally_squads('ZB', [1, 2, 3, 4]))
        tasks_all4 = e.format_tasks()
        self.assertIn('ZB (Lv 70, sq1/2/3/4)', tasks_all4)
        self.assertNotIn('≤60:any', tasks_all4)

        # _eligible_rally_check() respects custom squads (DW=[1,4] only)
        e.set_rally_preference([{'name': 'DW', 'enabled': True, 'level': [210, 220], 'squads': [1, 4], 'whitelist': []}])
        e.squad_states = {1: TeamState.RALLYING, 2: TeamState.IDLE, 3: TeamState.IDLE, 4: TeamState.GATHERING}
        e.team_state = TeamState.RALLYING
        self.assertEqual(e._eligible_rally_check(), (False, {2, 3}))
        e.squad_states[4] = TeamState.IDLE
        self.assertEqual(e._eligible_rally_check(), (True, {2, 3, 4}))

    def test_resume_resets_frozen_watchdog_without_pending_squad_confirm(self):
        from unittest import mock

        now = [1000.0]
        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        with mock.patch.object(engine_mod.time, 'monotonic', side_effect=lambda: now[0]):
            e = BotEngine(
                RecoverDriver(frames=[frame]), cycle_interval=0.1, logger=self.logger,
                user_id='resume_wd_u', enabled_tasks=set(), recover_mode='safe',
            )
            e.stop_event.clear()
            e._pending_squad_confirm = False
            # Prime frozen watchdog thumbnail at t=1000
            self.assertFalse(e._update_frozen_watchdog(frame))
            self.assertIsNotNone(e._last_frame_thumb)

            # Pause for > 20 minutes (3600s > DEFAULT_FROZEN_SCREEN_TIMEOUT=1200s)
            e.pause()
            self.assertTrue(e.pause_event.is_set())
            now[0] = 4600.0

            # Resume resets frozen watchdog without setting _pending_squad_confirm
            e.resume()
            self.assertFalse(e.pause_event.is_set())
            self.assertIsNone(e._last_frame_thumb)
            self.assertEqual(e._last_frame_change_ts, 4600.0)
            self.assertFalse(e._pending_squad_confirm)

            # Next identical frame immediately after resume must NOT trip the frozen watchdog
            self.assertFalse(e._update_frozen_watchdog(frame))

    def test_stats_daily_rollover_at_11am_and_today_only_reset(self):
        from datetime import date, datetime

        now = [datetime(2026, 4, 20, 11, 0, 0)]
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='daily_stats_u', enabled_tasks=set(), recover_mode='safe',
        )
        e._now_fn = lambda: now[0]
        e.reset_stats()  # sync _day_key to 2026-04-20

        # Boundary checks: 10:59 belongs to previous calendar day; 11:00 starts new game day
        self.assertEqual(e.stats.game_day_key(datetime(2026, 4, 21, 10, 59, 59)), date(2026, 4, 20))
        self.assertEqual(e.stats.game_day_key(datetime(2026, 4, 21, 11, 0, 0)), date(2026, 4, 21))

        # Record all counter categories during game day 2026-04-20
        e.stats.record_help()
        e.stats.record_dig()
        e.stats.record_lucky_gift()
        e.stats.record_congratulations()
        e.stats.record_gather()
        e.stats.record_rally('DE')
        e.stats.record_rally('DW')
        e.stats.record_rally('ZB')

        # At 10:59:59 next morning -> still same game day, no rollover
        now[0] = datetime(2026, 4, 21, 10, 59, 59)
        before_rollover = e.stats.format_stats()
        self.assertIn('Alliance Help Executed: 1 | Total: 1', before_rollover)
        self.assertIn('Digging Executed: 1 | Total: 1', before_rollover)
        self.assertIn('Lucky Gift Collected: 1 | Total: 1', before_rollover)
        self.assertIn('Congratulations Gifts Collected: 1 | Total: 1', before_rollover)
        self.assertIn('Gold Mines Gathered: 1 | Total: 1', before_rollover)
        self.assertIn('Rallies Joined (Today): 3 (DE: 1, DS: 0, DW: 1, ZB: 1)', before_rollover)
        self.assertIn('Rallies Joined (Total): 3 (DE: 1, DS: 0, DW: 1, ZB: 1)', before_rollover)

        # Crossing 11:00 -> format_stats() rolls over all today_* to 0 while preserving totals
        now[0] = datetime(2026, 4, 21, 11, 0, 0)
        after_rollover = e.stats.format_stats()
        self.assertIn('Alliance Help Executed: 0 | Total: 1', after_rollover)
        self.assertIn('Digging Executed: 0 | Total: 1', after_rollover)
        self.assertIn('Lucky Gift Collected: 0 | Total: 1', after_rollover)
        self.assertIn('Congratulations Gifts Collected: 0 | Total: 1', after_rollover)
        self.assertIn('Gold Mines Gathered: 0 | Total: 1', after_rollover)
        self.assertIn('Rallies Joined (Today): 0 (DE: 0, DS: 0, DW: 0, ZB: 0)', after_rollover)
        self.assertIn('Rallies Joined (Total): 3 (DE: 1, DS: 0, DW: 1, ZB: 1)', after_rollover)

        # Record a dig on day 2, then advance to day 3 and call record_help() directly (no format_stats first)
        now[0] = datetime(2026, 4, 21, 12, 0, 0)
        e.stats.record_dig()
        self.assertEqual(e.stats.today_dig_count, 1)
        self.assertEqual(e.stats.dig_count, 2)

        now[0] = datetime(2026, 4, 22, 11, 0, 0)
        e.stats.record_help()
        self.assertEqual(e.stats.today_dig_count, 0)
        self.assertEqual(e.stats.dig_count, 2)
        self.assertEqual(e.stats.today_alliance_help_count, 1)
        self.assertEqual(e.stats.alliance_help_count, 2)

        # reset_stats(today_only=True) clears only today_* while preserving totals
        e.reset_stats(today_only=True)
        self.assertEqual(e.stats.today_alliance_help_count, 0)
        self.assertEqual(e.stats.alliance_help_count, 2)
        self.assertEqual(e.stats.dig_count, 2)
        self.assertEqual(e.stats.rally_de_count, 1)
        self.assertEqual(e.stats.rally_dw_count, 1)
        self.assertEqual(e.stats.rally_zb_count, 1)

        # reset_stats() clears both today & total
        e.reset_stats()
        self.assertEqual(e.stats.alliance_help_count, 0)
        self.assertEqual(e.stats.dig_count, 0)
        self.assertEqual(e.stats.rally_de_count, 0)
        self.assertEqual(e.stats.rally_dw_count, 0)
        self.assertEqual(e.stats.rally_zb_count, 0)

    def test_returning_squad_15s_reocr_eligibility_and_cycle_dispatch(self):
        from unittest import mock
        from tasks.daily_tasks import MonsterType

        TeamState = engine_mod.TeamState
        frame = np.full((1600, 900, 3), 70, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='ret_rally_u', enabled_tasks={'rally'}, recover_mode='safe',
        )
        self.assertEqual(e.SQUAD_MOVING_RECHECK_SECONDS, 15.0)

        # 1. RALLYING squad skips OCR before 15s and re-OCRs at 15s -> transitions to RETURNING
        rng = np.random.RandomState(7)
        t2 = rng.randint(0, 256, (40, 58, 3), dtype=np.uint8)
        e.set_squad_template(2, t2)

        class S2Matcher:
            def find_template_img(self, scr, tmpl, threshold=0.80, scan_area=None):
                return (58, 450) if np.array_equal(tmpl, t2) else None

            def find_template(self, scr, path, threshold=0.8, scan_area=None):
                return (820, 1010) if os.path.basename(path) == 'party_notification_btn.png' else None

        e.matcher = S2Matcher()
        now = [500.0]
        ocr_text = [('集結中', 90)]
        ocr_calls = []

        def fake_ocr(scr, pos, ocr_engine):
            ocr_calls.append(now[0])
            return ocr_text[0]

        with (
            mock.patch.object(engine_mod.time, 'monotonic', side_effect=lambda: now[0]),
            mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', side_effect=fake_ocr),
        ):
            e._update_squad_state(frame)
            self.assertEqual(e.squad_states[2], TeamState.RALLYING)
            self.assertEqual(len(ocr_calls), 1)

            # At +10s (< 15s) -> no re-OCR
            now[0] = 510.0
            ocr_text[0] = ('返回', 25)
            e._update_squad_state(frame)
            self.assertEqual(e.squad_states[2], TeamState.RALLYING)
            self.assertEqual(len(ocr_calls), 1)

            # At +15s -> re-OCRs and transitions to TeamState.RETURNING
            now[0] = 515.0
            e._update_squad_state(frame)
            self.assertEqual(e.squad_states[2], TeamState.RETURNING)
            self.assertEqual(len(ocr_calls), 2)

        # 2. _eligible_rally_check(): DE allows RETURNING on configured Squad 2/3, rejects RETURNING-only Squad 1
        e.set_rally_preference([{'name': 'DE', 'enabled': True, 'level': [20, 30], 'squads': [2, 3], 'whitelist': []}])
        e.squad_states = {1: TeamState.RETURNING, 2: TeamState.GATHERING, 3: TeamState.RALLYING, 4: TeamState.BUSY}
        e.team_state = TeamState.RETURNING
        self.assertEqual(e._eligible_rally_check(), (False, set()))

        e.squad_states[2] = TeamState.RETURNING
        self.assertEqual(e._eligible_rally_check(), (True, set()))

        # ZB allows any squad 1-4 RETURNING (for ZB <= 60 rule)
        e.set_rally_preference([{'name': 'ZB', 'enabled': True, 'level': 60, 'squads': [1], 'whitelist': []}])
        e.squad_states = {1: TeamState.RALLYING, 2: TeamState.GATHERING, 3: TeamState.RETURNING, 4: TeamState.BUSY}
        e.team_state = TeamState.RALLYING
        self.assertEqual(e._eligible_rally_check(), (True, set()))

        # DW strictly requires IDLE (RETURNING is NOT eligible)
        e.set_rally_preference([{'name': 'DW', 'enabled': True, 'level': [210, 220], 'squads': [1], 'whitelist': []}])
        e.squad_states = {1: TeamState.RETURNING, 2: TeamState.RETURNING, 3: TeamState.IDLE, 4: TeamState.IDLE}
        e.team_state = TeamState.RETURNING
        self.assertEqual(e._eligible_rally_check(), (False, {3, 4}))

        # 3. _cycle_tasks() passes returning_squads alongside available_squads to JoinRallyTask.run()
        e.set_rally_preference([{'name': 'DE', 'enabled': True, 'level': [20, 30], 'squads': [2, 3], 'whitelist': []}])
        e.squad_states = {1: TeamState.RALLYING, 2: TeamState.RETURNING, 3: TeamState.GATHERING, 4: TeamState.IDLE}
        e.team_state = TeamState.RALLYING
        seen_calls = []

        class RecordingRallyTask:
            def __init__(self):
                self.dispatched_squad = 2
                self.last_joined_type = MonsterType.DE
                self.last_join_info = 'Doom Elite Lv.30'

            def run(self, trigger_pos=None, available_squads=None, returning_squads=None):
                seen_calls.append((trigger_pos, set(available_squads), set(returning_squads)))
                return (MonsterType.DE, 30, True, 'LeadDE')

        e._task_instances['rally'] = RecordingRallyTask()
        e._update_squad_state = lambda _scr: None
        e.stop_event.clear()
        e._pending_squad_confirm = False
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)
        e._cycle_tasks()
        self.assertEqual(seen_calls, [((820, 1010), {4}, {2})])
        self.assertEqual(e.squad_states[2], TeamState.RALLYING)

    def test_set_zb_any_squad_level_format_tasks_and_eligibility(self):
        TeamState = engine_mod.TeamState
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='zb_any_u', enabled_tasks={'rally'}, recover_mode='safe',
        )
        e.set_rally_preference([
            {'name': 'ZB', 'enabled': True, 'level': 80, 'squads': [1], 'whitelist': []},
        ])

        # Default renders ≤60:any
        self.assertIn('ZB (Lv 80, sq1 / ≤60:any)', e.format_tasks())

        # Valid update to 40 -> renders ≤40:any and syncs rally task instance
        self.assertTrue(e.set_ZB_any_squad_level(40))
        self.assertEqual(e._rally_preference[0]['any_squad_max_level'], 40)
        self.assertEqual(e._task_instances['rally']._rally_preference[0]['any_squad_max_level'], 40)
        self.assertIn('ZB (Lv 80, sq1 / ≤40:any)', e.format_tasks())

        # Invalid inputs rejected without mutating saved value
        for bad in (-1, True, False, 'bad', None):
            self.assertFalse(e.set_ZB_any_squad_level(bad), bad)
        self.assertEqual(e._rally_preference[0]['any_squad_max_level'], 40)

        # Setting to 0 disables any-squad: omits ≤...:any and gates strictly on configured IDLE squads
        self.assertTrue(e.set_ZB_any_squad_level(0))
        tasks_txt = e.format_tasks()
        self.assertIn('ZB (Lv 80, sq1)', tasks_txt)
        self.assertNotIn(':any', tasks_txt)

        # Squad 1 RETURNING or Squad 2 IDLE -> NOT eligible when any_squad_max_level == 0
        e.squad_states = {1: TeamState.RETURNING, 2: TeamState.IDLE, 3: TeamState.IDLE, 4: TeamState.IDLE}
        e.team_state = TeamState.RETURNING
        self.assertEqual(e._eligible_rally_check(), (False, {2, 3, 4}))

        # Squad 1 IDLE -> eligible
        e.squad_states[1] = TeamState.IDLE
        e.team_state = TeamState.IDLE
        self.assertEqual(e._eligible_rally_check(), (True, {1, 2, 3, 4}))

        # Per-lead any-squad map enables eligibility even when any_squad_max_level == 0
        e.set_rally_preference([
            {
                'name': 'ZB',
                'enabled': True,
                'level': 80,
                'squads': [1],
                'any_squad_max_level': 0,
                'any_squad_lead_levels': {'随心': 85, '魔靈': 90},
                'whitelist': [],
            },
        ])
        self.assertIn('ZB (Lv 80, sq1 / 2 leads:any)', e.format_tasks())
        e.squad_states = {1: TeamState.BUSY, 2: TeamState.IDLE, 3: TeamState.BUSY, 4: TeamState.BUSY}
        e.team_state = TeamState.BUSY
        self.assertEqual(e._eligible_rally_check(), (True, {2}))

        # With both any_squad_max_level > 0 and lead map, renders both
        self.assertTrue(e.set_ZB_any_squad_level(65))
        self.assertIn('ZB (Lv 80, sq1 / ≤65:any (+2 leads))', e.format_tasks())

    def test_ensure_world_map_on_start_and_resume_paths_and_give_up(self):
        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(drv, cycle_interval=0.1, logger=self.logger, user_id='wnav_u', enabled_tasks=set(), recover_mode='safe')
        e._sleep = lambda _s: None
        self.assertFalse(e._pending_world_nav)

        # start_loop sets BOTH _pending_world_nav and _pending_squad_confirm; resume sets _pending_world_nav ONLY
        e.start_loop()
        self.assertTrue(e._pending_world_nav)
        self.assertTrue(e._pending_squad_confirm)
        e._pending_squad_confirm = False
        e._pending_world_nav = False
        e.pause()
        e.resume()
        self.assertTrue(e._pending_world_nav)
        self.assertFalse(e._pending_squad_confirm)

        # 1. Already on World Map (base_btn visible) -> 0 taps, clears flag
        e.matcher = type('M', (), {'find_template': lambda self, scr, p, **kw: (800, 1450) if os.path.basename(p) == 'base_btn.png' else None})()
        e._ensure_world_map(frame)
        self.assertEqual(drv.taps, [])
        self.assertFalse(e._pending_world_nav)

        # 2. On Base View (world_btn visible) -> taps world_btn, sees base_btn on re-screenshot
        e._pending_world_nav = True
        stage = [0]
        orig_tap = drv.tap

        def tap_track(x, y, **kw):
            stage[0] += 1
            return orig_tap(x, y, **kw)

        drv.tap = tap_track

        class BaseToWorldMatcher:
            def find_template(self, scr, p, **kw):
                name = os.path.basename(p)
                if stage[0] == 0 and name == 'world_btn.png':
                    return (800, 1450)
                if stage[0] >= 1 and name == 'base_btn.png':
                    return (800, 1450)
                return None

        e.matcher = BaseToWorldMatcher()
        e._ensure_world_map(frame)
        self.assertEqual(drv.taps, [(800, 1450)])
        self.assertFalse(e._pending_world_nav)

        # 3. Popup with go_back_btn -> taps go_back_btn, then world_btn -> base_btn
        drv2 = RecoverDriver(frames=[frame])
        e2 = BotEngine(drv2, cycle_interval=0.1, logger=self.logger, user_id='wnav_u2', enabled_tasks=set(), recover_mode='safe')
        e2._sleep = lambda _s: None
        e2.stop_event.clear()
        e2._pending_world_nav = True
        st2 = [0]

        def tap2(x, y, **kw):
            st2[0] += 1
            drv2.taps.append((x, y))
            return True

        drv2.tap = tap2

        class PopupToWorldMatcher:
            def find_template(self, scr, p, **kw):
                name = os.path.basename(p)
                if st2[0] == 0 and name == 'go_back_btn.png':
                    return (60, 1500)
                if st2[0] == 1 and name == 'world_btn.png':
                    return (800, 1450)
                if st2[0] >= 2 and name == 'base_btn.png':
                    return (800, 1450)
                return None

        e2.matcher = PopupToWorldMatcher()
        e2._ensure_world_map(frame)
        self.assertEqual(drv2.taps, [(60, 1500), (800, 1450)])
        self.assertFalse(e2._pending_world_nav)

        # 4. Nothing matches -> press_back() up to MAX_WORLD_NAV_ATTEMPTS (4), gives up cleanly & clears flag
        drv3 = RecoverDriver(frames=[frame])
        e3 = BotEngine(drv3, cycle_interval=0.1, logger=self.logger, user_id='wnav_u3', enabled_tasks=set(), recover_mode='safe')
        e3._sleep = lambda _s: None
        e3.stop_event.clear()
        e3._pending_world_nav = True
        e3.matcher = type('EmptyM', (), {'find_template': lambda self, *a, **kw: None})()
        e3._ensure_world_map(frame)
        self.assertEqual(drv3.backs, e3.MAX_WORLD_NAV_ATTEMPTS)
        self.assertFalse(e3._pending_world_nav)

    def test_a3_skip_update_squad_state_off_map_and_two_miss_rule(self):
        TeamState = engine_mod.TeamState
        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(drv, cycle_interval=0.1, logger=self.logger, user_id='a3_u', enabled_tasks=set(), recover_mode='safe')
        e.stop_event.clear()
        e._pending_world_nav = False
        e._pending_squad_confirm = False
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        # Off-map popup (neither base_btn nor world_btn) -> _cycle_tasks skips _update_squad_state, preserving busy state
        e.squad_states[2] = TeamState.GATHERING
        update_calls = []
        orig_update = e._update_squad_state
        e._update_squad_state = lambda *a, **kw: (update_calls.append(True) or orig_update(*a, **kw))
        e.matcher = type('OffMap', (), {'find_template': lambda self, *a, **kw: None, 'find_template_img': lambda self, *a, **kw: None})()
        e._cycle_tasks()
        self.assertEqual(update_calls, [])
        self.assertEqual(e.squad_states[2], TeamState.GATHERING)

        # 2-miss rule: 1st miss keeps GATHERING, match resets miss count, then 2 consecutive misses -> IDLE
        from unittest import mock
        rng = np.random.RandomState(11)
        t2 = rng.randint(0, 256, (40, 58, 3), dtype=np.uint8)
        e.set_squad_template(2, t2)
        visible = [False]
        e.matcher = type('ToggleM', (), {
            'find_template': lambda self, *a, **kw: None,
            'find_template_img': lambda self, scr, tmpl, **kw: (58, 450) if (visible[0] and np.array_equal(tmpl, t2)) else None,
        })()
        with mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', return_value=('採集中 01:00:00', 3600)):
            orig_update(frame)  # miss #1
            self.assertEqual(e.squad_states[2], TeamState.GATHERING)
            visible[0] = True
            orig_update(frame)  # match -> resets miss count
            self.assertEqual(e._squad_miss_counts[2], 0)
            visible[0] = False
            orig_update(frame)  # miss #1 again
            self.assertEqual(e.squad_states[2], TeamState.GATHERING)
            orig_update(frame)  # miss #2 -> IDLE
            self.assertEqual(e.squad_states[2], TeamState.IDLE)

    def test_a4_deferred_recall_while_paused_serviced_when_running_and_exception_safety(self):
        from unittest import mock

        TeamState = engine_mod.TeamState
        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(drv, cycle_interval=0.1, logger=self.logger, user_id='a4_u', enabled_tasks={'gather'}, recover_mode='safe')
        msgs = []
        e.set_notifier(msgs.append)
        e.set_rally_preference([{'name': 'DE', 'enabled': False, 'level': [20, 30], 'whitelist': []}])

        # 1. While paused/stopped, _drain_commands defers recall_gathering without touching emulator
        shot_calls = []
        orig_shot = drv.screenshot
        drv.screenshot = lambda: (shot_calls.append(True) or orig_shot())
        e.enable_task('de')
        e._drain_commands()
        self.assertTrue(e._pending_recall_gathering)
        self.assertEqual(shot_calls, [])

        # 2. When running, _cycle_tasks services _pending_recall_gathering and sets current_task='recall_gathering'
        seen_current_task = []

        class InspectRecallTask:
            def __init__(self, driver, squad_id, pos, screen=None, avatar_template=None, reason=''):
                self.squad_id = squad_id

            def run(self):
                seen_current_task.append(e.current_task)
                raise TaskKilled('user killed recall')

        e._update_squad_state = lambda scr, force_ocr=False: (
            e.squad_positions.__setitem__(2, (58, 450)),
            e.squad_states.__setitem__(2, TeamState.GATHERING),
        )
        e.stop_event.clear()
        e._pending_world_nav = False
        e._pending_squad_confirm = False
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)
        with mock.patch.object(engine_mod, 'RecallGatheringSquadTask', InspectRecallTask):
            e._cycle_tasks()
        self.assertFalse(e._pending_recall_gathering)
        self.assertEqual(seen_current_task, ['recall_gathering'])
        self.assertIsNone(e.current_task)
        self.assertTrue(any('killed' in m.lower() for m in msgs), msgs)

        # 3. Unexpected exception inside _drain_commands is caught and never kills _loop()
        e.command_queue.put(('run', 'help'))
        orig_run_once = e._run_task_once
        e._run_task_once = lambda _n: (_ for _ in ()).throw(RuntimeError('boom'))
        try:
            e._drain_commands()  # must NOT raise
        finally:
            e._run_task_once = orig_run_once

    def test_b1_startup_reconciliation_and_b2_manual_run_stats_and_squad_sync(self):
        import json
        from tasks.daily_tasks import MonsterType

        TeamState = engine_mod.TeamState
        # B1: persisted enabled DE + both rally & gather -> drops gather, keeps rally
        sp = os.path.join(self._tmp.name, 'settings_b1.json')
        with open(sp, 'w', encoding='utf-8') as f:
            json.dump({
                'enabled_tasks': ['rally', 'gather', 'help'],
                'rally_preference': [{'name': 'DE', 'enabled': True, 'level': [20, 30], 'squads': [2, 3], 'whitelist': []}],
            }, f)
        e = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='b1_u', settings_path=sp)
        self.assertIn('rally', e.enabled_tasks)
        self.assertNotIn('gather', e.enabled_tasks)

        # B2: _run_task_once records stats for help/dig/lucky_gift/congratulations, sets MOVING on gather, deepcopies pref & passes squads on rally
        for name in ('help', 'dig', 'lucky_gift', 'congratulations'):
            orig_cls = engine_mod.TASK_MAP[name]
            engine_mod.TASK_MAP[name] = make_task_class(True)
            try:
                e._run_task_once(name)
            finally:
                engine_mod.TASK_MAP[name] = orig_cls
        self.assertEqual(e.stats.alliance_help_count, 1)
        self.assertEqual(e.stats.dig_count, 1)
        self.assertEqual(e.stats.lucky_gift_count, 1)
        self.assertEqual(e.stats.congratulations_count, 1)

        # Manual gather sets MOVING + _squad_ocr_checked_at
        class FakeManualGather:
            def __init__(self, *a, **kw):
                self.dispatched_squad = 3
                self.last_gather_info = 'Squad 3 -> Gold Lv.10'

            def run(self):
                return True

        orig_build = e._build_task_instance
        e._build_task_instance = lambda n: FakeManualGather() if n == 'gather' else orig_build(n)
        try:
            e._run_task_once('gather')
        finally:
            e._build_task_instance = orig_build
        self.assertEqual(e.squad_states[3], TeamState.MOVING)
        self.assertGreater(e._squad_ocr_checked_at[3], 0.0)

        # Manual rally gets deepcopied rally_pref and current available/returning squads
        captured = {}

        class FakeManualRally:
            def __init__(self, drv, pref=None):
                captured['is_same_obj'] = (pref is e._rally_preference)
                self.dispatched_squad = 2
                self.last_joined_type = MonsterType.DE
                self.last_join_info = 'DE Lv.30'

            def run(self, trigger_pos=None, available_squads=None, returning_squads=None):
                captured['avail'] = set(available_squads)
                captured['ret'] = set(returning_squads)
                return (MonsterType.DE, 30, True, 'Lead')

        e.squad_states = {1: TeamState.RALLYING, 2: TeamState.RETURNING, 3: TeamState.MOVING, 4: TeamState.IDLE}
        e.team_state = TeamState.RALLYING
        orig_rally = engine_mod.TASK_MAP['rally']
        engine_mod.TASK_MAP['rally'] = FakeManualRally
        try:
            e._run_task_once('rally')
        finally:
            engine_mod.TASK_MAP['rally'] = orig_rally
        self.assertFalse(captured['is_same_obj'])
        self.assertEqual(captured['avail'], {4})
        self.assertEqual(captured['ret'], {2})

    def test_b3_busy_and_gathering_reocr_and_b4_squad_lock_concurrency(self):
        from unittest import mock

        TeamState = engine_mod.TeamState
        frame = np.full((1600, 900, 3), 60, dtype=np.uint8)
        e = BotEngine(RecoverDriver(frames=[frame]), cycle_interval=0.1, logger=self.logger, user_id='b3_u', enabled_tasks=set(), recover_mode='safe')
        rng = np.random.RandomState(23)
        t1 = rng.randint(0, 256, (40, 58, 3), dtype=np.uint8)
        t2 = rng.randint(0, 256, (40, 58, 3), dtype=np.uint8)
        e.set_squad_template(1, t1)
        e.set_squad_template(2, t2)
        e.matcher = type('M', (), {
            'find_template_img': lambda self, scr, tmpl, **kw: (58, 420) if np.array_equal(tmpl, t1) else ((58, 520) if np.array_equal(tmpl, t2) else None),
            'find_template': lambda self, *a, **kw: None,
        })()

        now = [100.0]
        ocr_map = {420: ('駐守中', None), 520: ('採集中 02:00:00', 7200)}
        calls = []

        def fake_ocr(scr, pos, ocr_engine):
            calls.append((pos[1], now[0]))
            return ocr_map[pos[1]]

        with (
            mock.patch.object(engine_mod.time, 'monotonic', side_effect=lambda: now[0]),
            mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', side_effect=fake_ocr),
        ):
            e._update_squad_state(frame)
            self.assertEqual(e.squad_states[1], TeamState.BUSY)
            self.assertEqual(e.squad_states[2], TeamState.GATHERING)
            self.assertEqual(len(calls), 2)

            # +15s: BUSY Squad 1 re-OCRs; GATHERING Squad 2 does NOT yet
            now[0] = 115.0
            ocr_map[420] = ('返回 00:00:10', 10)
            e._update_squad_state(frame)
            self.assertEqual([y for y, _ in calls[2:]], [420])
            self.assertEqual(e.squad_states[1], TeamState.RETURNING)

            # +60s from 100.0 -> GATHERING Squad 2 re-OCRs and detects transition to RETURNING
            now[0] = 160.0
            ocr_map[520] = ('返回 00:00:15', 15)
            e._update_squad_state(frame)
            self.assertEqual([y for y, _ in calls[3:]], [520])
            self.assertEqual(e.squad_states[2], TeamState.RETURNING)

        # B4: concurrent format_squads + _eligible_rally_check + _update_squad_state under _squad_lock without deadlock
        errors = []

        def reader():
            try:
                for _ in range(25):
                    e.format_squads(refresh=False)
                    e._eligible_rally_check()
                    e._get_returning_squads()
            except Exception as exc:
                errors.append(exc)

        with mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', return_value=('返回', 10)):
            th = threading.Thread(target=reader)
            th.start()
            for _ in range(25):
                e._update_squad_state(frame)
            th.join(timeout=5)
        self.assertFalse(th.is_alive())
        self.assertEqual(errors, [])


class TestDailyRecallAndAutoDW(EngineTestCase):
    """Tests for daily 10:55 gather recall (resume at 11:30 or /enable gather)
    and daily 11:00 auto-DW (disable DW & resume gather after 1 DW join or at 11:30),
    including Monday-skip when monday_gather is ON."""

    def test_daily_1055_recall_pause_manual_resume_and_1130_auto_resume(self):
        from datetime import datetime
        import core.engine as engine_mod

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='daily_recall_u', enabled_tasks={'gather'},
            gather_squads=[2, 3, 4], gather_levels=[10, 9, 8, 7],
            pause_gather_sat=False,
            daily_gather_recall=True, daily_dw_enabled=False, daily_de_enabled=False,
        )
        e._sleep = lambda _s: None
        msgs = []
        e.set_notifier(msgs.append)
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        class WorldSearchMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                if os.path.basename(path) == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = WorldSearchMatcher()
        e.squad_positions = {1: (58, 360), 2: (58, 440), 3: (58, 520), 4: None}
        sidebar_by_y = {
            360: ('行軍中 00:02:00', 120),
            440: ('採集中 03:00:00', 10800),
            520: ('採集中 04:00:00', 14400),
        }

        recalled = []

        class SpyRecall:
            def __init__(self, driver, squad_id, avatar_pos, screen=None, avatar_template=None, reason='daily 10:55 recall'):
                self.squad_id = squad_id
                self.reason = reason

            def set_notifier(self, _cb): pass
            def set_photo_notifier(self, _cb): pass
            def set_image_notifier(self, _cb): pass
            def set_kill_event(self, _ev): pass

            def run(self, trigger_pos=None):
                recalled.append((self.squad_id, self.reason))
                return True

        gather_calls = []

        class SpyGather:
            dispatched_squad = 4
            last_gather_info = 'Squad 4 -> Gold Lv.10'

            def run(self, trigger_pos=None):
                gather_calls.append(True)
                return True

        e._task_instances['gather'] = SpyGather()

        from unittest import mock
        with (
            mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', side_effect=lambda scr, pos, ocr: sidebar_by_y.get(pos[1], ('', None))),
            mock.patch.object(engine_mod, 'RecallGatheringSquadTask', SpyRecall),
        ):
            # Wednesday 10:54 -> outside window, normal gather runs freely
            clock = {'now': datetime(2026, 12, 23, 10, 54, 0)}
            e._now_fn = lambda: clock['now']
            self.assertNotIn('[paused 10:55–11:30]', e.format_tasks())
            e._cycle_tasks()
            self.assertEqual(len(gather_calls), 1)
            self.assertEqual(recalled, [])

            # Wednesday 10:55 -> recalls gathering Squad 2 (skips non-gathering Squad 1), suppresses gather
            clock['now'] = datetime(2026, 12, 23, 10, 55, 0)
            e._gather_cooldown_until = 0.0
            e.squad_states[4] = engine_mod.TeamState.IDLE
            self.assertIn('[paused 10:55–11:30]', e.format_tasks())
            self.assertIn('Daily 10:55 recall (10:55–11:30): ON (active now)', e.format_gather_status())
            e._cycle_tasks()
            self.assertEqual(recalled, [(2, 'daily 10:55 recall')])
            self.assertEqual(e.squad_states[2], engine_mod.TeamState.RETURNING)
            self.assertEqual(len(gather_calls), 1)

            # Next cycle: Squad 2 returning -> recalls Squad 3
            sidebar_by_y[440] = ('返回 00:01:00', 60)
            e._cycle_tasks()
            self.assertEqual(recalled, [(2, 'daily 10:55 recall'), (3, 'daily 10:55 recall')])
            self.assertEqual(len(gather_calls), 1)

            # Next cycle: all recalled -> one-time notice, still suppresses gather at 11:10
            sidebar_by_y[520] = ('返回 00:01:00', 60)
            e._cycle_tasks()
            self.assertEqual(len([m for m in msgs if 'Daily 10:55 recall: All gathering squads recalled' in m]), 1)
            self.assertEqual(len(gather_calls), 1)

            clock['now'] = datetime(2026, 12, 23, 11, 10, 0)
            e._daily_recall_cooldown_until = 0.0
            e._cycle_tasks()
            self.assertEqual(len([m for m in msgs if 'Daily 10:55 recall: All gathering squads recalled' in m]), 1)
            self.assertEqual(len(gather_calls), 1)

            # Wednesday 11:30 -> auto-resumes normal gather with one-time notice
            clock['now'] = datetime(2026, 12, 23, 11, 30, 0)
            e._gather_cooldown_until = 0.0
            e.squad_states[4] = engine_mod.TeamState.IDLE
            self.assertNotIn('[paused 10:55–11:30]', e.format_tasks())
            e._cycle_tasks()
            self.assertEqual(len(gather_calls), 2)
            self.assertEqual(len([m for m in msgs if '11:30 — daily gather recall window ended' in m]), 1)
            # No duplicate 11:30 resume notice
            e._gather_cooldown_until = 0.0
            e.squad_states[4] = engine_mod.TeamState.IDLE
            e._cycle_tasks()
            self.assertEqual(len([m for m in msgs if '11:30 — daily gather recall window ended' in m]), 1)

            # Thursday 10:56 -> manual /enable gather immediately resumes gather before 11:30
            clock['now'] = datetime(2026, 12, 24, 10, 56, 0)
            e._daily_recall_cooldown_until = 0.0
            e._gather_cooldown_until = 0.0
            e.squad_states[4] = engine_mod.TeamState.IDLE
            before_thu = len(gather_calls)
            e._cycle_tasks()
            self.assertEqual(len(gather_calls), before_thu)  # suppressed
            e.enable_task('gather')
            self.assertNotIn('[paused 10:55–11:30]', e.format_tasks())
            e._cycle_tasks()
            self.assertEqual(len(gather_calls), before_thu + 1)  # resumed immediately!

    def test_daily_1100_auto_dw_join_once_resumes_gather_immediately(self):
        from datetime import datetime
        import core.engine as engine_mod
        from tasks.daily_tasks import MonsterType

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='daily_dw_join', enabled_tasks={'gather'},
            gather_squads=[2, 3, 4], gather_levels=[10, 9, 8, 7],
            pause_gather_sat=False,
            daily_gather_recall=True, daily_dw_enabled=True, daily_de_enabled=False,
        )
        e._rally_preference = [
            {'name': 'DW', 'enabled': False, 'level': [210, 220], 'squads': [1], 'daily_auto': True, 'whitelist': ['Alice']},
        ]
        e._task_instances['rally']._rally_preference = e._rally_preference
        e._sleep = lambda _s: None
        msgs = []
        e.set_notifier(msgs.append)
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        flags = {'rally_icon': False}

        class DwMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                name = os.path.basename(path)
                if name == 'party_notification_btn.png' and flags['rally_icon']:
                    return (810, 1020)
                if name == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = DwMatcher()
        e.squad_positions = {1: None, 2: None, 3: None, 4: None}

        rally_calls = []
        gather_calls = []

        class SpyRally:
            def __init__(self):
                self._rally_preference = e._rally_preference
                self.dispatched_squad = 1
                self.last_joined_type = None
                self.last_join_info = None

            def run(self, trigger_pos=None, available_squads=None, returning_squads=None):
                rally_calls.append(True)
                self.last_joined_type = MonsterType.DW
                self.last_join_info = '末日行者 Lv.210'
                return (MonsterType.DW, 210, 'p', 'Alice')

        class SpyGather:
            dispatched_squad = 2
            last_gather_info = 'Squad 2 -> Gold Lv.10'

            def run(self, trigger_pos=None):
                gather_calls.append(True)
                return True

        e._task_instances['rally'] = SpyRally()
        e._task_instances['gather'] = SpyGather()

        # Wednesday 10:55 -> daily recall suppresses gather; DW still off
        clock = {'now': datetime(2026, 12, 23, 10, 55, 0)}
        e._now_fn = lambda: clock['now']
        e._cycle_tasks()
        self.assertEqual(gather_calls, [])
        self.assertIn('gather', e.enabled_tasks)
        self.assertNotIn('rally', e.enabled_tasks)

        # Wednesday 11:00 -> auto-enables DW preserving [210, 220] & whitelist ['Alice']
        clock['now'] = datetime(2026, 12, 23, 11, 0, 0)
        e._cycle_tasks()
        self.assertIn('rally', e.enabled_tasks)
        self.assertNotIn('gather', e.enabled_tasks)
        dw_pref = e._rally_preference[0]
        self.assertTrue(dw_pref['enabled'])
        self.assertEqual(dw_pref['level'], [210, 220])
        self.assertEqual(dw_pref['whitelist'], ['Alice'])
        self.assertIn('[daily 11:00 auto-DW]', e.format_tasks())
        self.assertIn('Daily 11:00 auto-DW (11:00–11:30): ON (active now)', e.format_dw_status())

        # Wednesday 11:05 -> joins ONE DW rally (Lv.210) -> immediately disables DW & restores gather!
        clock['now'] = datetime(2026, 12, 23, 11, 5, 0)
        flags['rally_icon'] = True
        e._cycle_tasks()
        self.assertEqual(len(rally_calls), 1)
        self.assertFalse(e._rally_preference[0]['enabled'])
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertIn('gather', e.enabled_tasks)
        self.assertTrue(any('Daily DW joined' in m and 'resumed gather' in m for m in msgs))

        # Wednesday 11:06 -> normal gather runs IMMEDIATELY (without waiting for 11:30) and DW stays off!
        clock['now'] = datetime(2026, 12, 23, 11, 6, 0)
        flags['rally_icon'] = False
        e.squad_states[2] = engine_mod.TeamState.IDLE
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 1)
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertFalse(e._rally_preference[0]['enabled'])

    def test_daily_1100_auto_dw_timeout_at_1130_resumes_gather_no_dup_notice(self):
        from datetime import datetime
        import core.engine as engine_mod

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='daily_dw_timeout', enabled_tasks={'gather'},
            gather_squads=[2, 3], gather_levels=[10, 9, 8, 7],
            pause_gather_sat=False,
            daily_gather_recall=True, daily_dw_enabled=True, daily_de_enabled=False,
        )
        e._rally_preference = [
            {'name': 'DW', 'enabled': False, 'level': [210, 220], 'squads': [1], 'daily_auto': True, 'whitelist': []},
        ]
        e._task_instances['rally']._rally_preference = e._rally_preference
        e._sleep = lambda _s: None
        msgs = []
        e.set_notifier(msgs.append)
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        class WorldMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                if os.path.basename(path) == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = WorldMatcher()
        e.squad_positions = {1: None, 2: None, 3: None, 4: None}

        gather_calls = []

        class SpyGather:
            dispatched_squad = 2
            last_gather_info = 'Squad 2 -> Gold Lv.10'

            def run(self, trigger_pos=None):
                gather_calls.append(True)
                return True

        e._task_instances['gather'] = SpyGather()

        # 10:55 recall -> 11:00 auto-DW -> 11:29 still waiting
        clock = {'now': datetime(2026, 12, 24, 10, 55, 0)}
        e._now_fn = lambda: clock['now']
        e._cycle_tasks()
        clock['now'] = datetime(2026, 12, 24, 11, 0, 0)
        e._cycle_tasks()
        self.assertIn('rally', e.enabled_tasks)
        self.assertTrue(e._rally_preference[0]['enabled'])

        clock['now'] = datetime(2026, 12, 24, 11, 29, 0)
        e._cycle_tasks()
        self.assertIn('rally', e.enabled_tasks)
        self.assertEqual(gather_calls, [])

        # 11:30 -> timeout disables DW, restores gather, runs gather, NO duplicate 11:30 resume notice
        clock['now'] = datetime(2026, 12, 24, 11, 30, 0)
        e.squad_states[2] = engine_mod.TeamState.IDLE
        e._cycle_tasks()
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertFalse(e._rally_preference[0]['enabled'])
        self.assertIn('gather', e.enabled_tasks)
        self.assertEqual(len(gather_calls), 1)
        self.assertEqual(len([m for m in msgs if '11:30 reached without joining DW' in m]), 1)
        self.assertEqual(len([m for m in msgs if 'daily gather recall window ended' in m]), 0)

    def test_monday_gather_recalls_after_1100_and_waits_all_idle_before_dw(self):
        from datetime import datetime
        import core.engine as engine_mod

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='mon_post11_u', enabled_tasks={'gather'},
            gather_squads=[2, 3, 4], gather_levels=[10, 9, 8, 7],
            pause_gather_sat=False,
            daily_gather_recall=True, daily_dw_enabled=True, daily_de_enabled=True,
        )
        e.set_monday_gather(True)
        e._rally_preference = [
            {'name': 'DW', 'enabled': False, 'level': [210, 220], 'squads': [1], 'daily_auto': True, 'whitelist': []},
            {'name': 'DE', 'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'daily_auto': True, 'daily_target': 40, 'whitelist': []},
        ]
        e._task_instances['rally']._rally_preference = e._rally_preference
        e._sleep = lambda _s: None
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        class WorldMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                if os.path.basename(path) == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = WorldMatcher()
        e.squad_positions = {1: None, 2: (58, 440), 3: (58, 520), 4: (58, 600)}
        e.squad_states = {
            1: engine_mod.TeamState.IDLE,
            2: engine_mod.TeamState.GATHERING,
            3: engine_mod.TeamState.GATHERING,
            4: engine_mod.TeamState.GATHERING,
        }
        sidebar_by_y = {
            440: ('採集中 02:00:00', 7200),
            520: ('採集中 02:00:00', 7200),
            600: ('採集中 02:00:00', 7200),
        }

        recalled = []
        gather_calls = []

        class SpyRecall:
            def __init__(self, driver, squad_id, avatar_pos, screen=None, avatar_template=None, reason=''):
                self.squad_id = squad_id
                self.reason = reason

            def set_notifier(self, _cb): pass
            def set_photo_notifier(self, _cb): pass
            def set_image_notifier(self, _cb): pass
            def set_kill_event(self, _ev): pass

            def run(self, trigger_pos=None):
                recalled.append((self.squad_id, self.reason))
                return True

        class SpyGather:
            dispatched_squad = 2
            last_gather_info = 'Squad 2 -> Gold Lv.10'

            def run(self, trigger_pos=None):
                gather_calls.append(True)
                return True

        e._task_instances['gather'] = SpyGather()

        from unittest import mock
        with (
            mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', side_effect=lambda scr, pos, ocr: sidebar_by_y.get(pos[1], ('', None))),
            mock.patch.object(engine_mod, 'RecallGatheringSquadTask', SpyRecall),
        ):
            # Monday 2026-12-21 10:55 -> pre-11:00 skipped! Does NOT recall Monday Gather squads
            clock = {'now': datetime(2026, 12, 21, 10, 55, 0)}
            e._now_fn = lambda: clock['now']
            self.assertIn('Mon: recall after 11:00', e.format_gather_status())
            self.assertIn('Mon: after post-11:00 recall & all idle', e.format_dw_status())
            self.assertNotIn('[paused 10:55–11:30]', e.format_tasks())
            e._cycle_tasks()
            self.assertEqual(recalled, [])
            self.assertNotIn('rally', e.enabled_tasks)

            # Monday 11:00 -> post-11:00 recall starts (one squad per cycle); DW waits while squads not IDLE
            clock['now'] = datetime(2026, 12, 21, 11, 0, 0)
            self.assertIn('[Mon post-11:00 recall]', e.format_tasks())
            e._cycle_tasks()
            self.assertEqual(recalled, [(2, 'Mon post-11:00 recall')])
            self.assertEqual(e.squad_states[2], engine_mod.TeamState.RETURNING)
            self.assertNotIn('rally', e.enabled_tasks)

            sidebar_by_y[440] = ('返回 00:01:00', 60)
            e._cycle_tasks()
            self.assertEqual(recalled[-1], (3, 'Mon post-11:00 recall'))
            sidebar_by_y[520] = ('返回 00:01:00', 60)
            e._cycle_tasks()
            self.assertEqual(recalled[-1], (4, 'Mon post-11:00 recall'))
            sidebar_by_y[600] = ('返回 00:01:00', 60)

            # Squad 2 arrives IDLE while Squads 3 & 4 still RETURNING -> normal gather STILL suppressed & DW STILL waits!
            clock['now'] = datetime(2026, 12, 21, 11, 2, 0)
            e.squad_states[2] = engine_mod.TeamState.IDLE
            e._cycle_tasks()
            self.assertEqual(gather_calls, [])
            self.assertNotIn('rally', e.enabled_tasks)
            self.assertFalse(e._rally_preference[0]['enabled'])

            # All squads (1..4) become IDLE at Mon 11:03 -> DW activates!
            clock['now'] = datetime(2026, 12, 21, 11, 3, 0)
            e.squad_states[3] = engine_mod.TeamState.IDLE
            e.squad_states[4] = engine_mod.TeamState.IDLE
            e._cycle_tasks()
            self.assertIn('rally', e.enabled_tasks)
            self.assertTrue(e._rally_preference[0]['enabled'])
            self.assertNotIn('gather', e.enabled_tasks)

    def test_daily_pipeline_dw_to_de_40_joins_and_1230_cutoff(self):
        from datetime import datetime
        import core.engine as engine_mod
        from tasks.daily_tasks import MonsterType

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='daily_pipe_u', enabled_tasks={'gather'},
            gather_squads=[2, 3, 4], gather_levels=[10, 9, 8, 7],
            pause_gather_sat=False,
            daily_gather_recall=True, daily_dw_enabled=True,
            daily_de_enabled=True, daily_de_target=40,
        )
        e._rally_preference = [
            {'name': 'DW', 'enabled': False, 'level': [220, 220], 'squads': [1], 'daily_auto': True, 'whitelist': []},
            {'name': 'DE', 'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'daily_auto': True, 'daily_target': 40, 'whitelist': []},
        ]
        e._task_instances['rally']._rally_preference = e._rally_preference
        e._sleep = lambda _s: None
        msgs = []
        e.set_notifier(msgs.append)
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        flags = {'rally_icon': False, 'next_monster': MonsterType.DW}

        class PipeMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                name = os.path.basename(path)
                if name == 'party_notification_btn.png' and flags['rally_icon']:
                    return (810, 1020)
                if name == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = PipeMatcher()
        e.squad_positions = {1: None, 2: None, 3: None, 4: None}

        gather_calls = []

        class SpyRally:
            def __init__(self):
                self._rally_preference = e._rally_preference
                self.dispatched_squad = 1
                self.last_joined_type = None
                self.last_join_info = None

            def run(self, trigger_pos=None, available_squads=None, returning_squads=None):
                mt = flags['next_monster']
                self.dispatched_squad = 1 if mt is MonsterType.DW else 2
                self.last_joined_type = mt
                self.last_join_info = '末日行者 Lv.220' if mt is MonsterType.DW else '末日菁英 Lv.30'
                return (mt, 220 if mt is MonsterType.DW else 30, 'p', 'Lead')

        class SpyGather:
            dispatched_squad = 2
            last_gather_info = 'Squad 2 -> Gold Lv.10'

            def run(self, trigger_pos=None):
                gather_calls.append(True)
                return True

        e._task_instances['rally'] = SpyRally()
        e._task_instances['gather'] = SpyGather()

        # --- Day 1 (Wed): 11:00 DW -> 1 DW join -> auto-DE -> 40 DE joins -> gather resumes ---
        clock = {'now': datetime(2026, 12, 23, 11, 0, 0)}
        e._now_fn = lambda: clock['now']
        e._cycle_tasks()
        self.assertTrue(e._rally_preference[0]['enabled'])   # DW ON
        self.assertFalse(e._rally_preference[1]['enabled'])  # DE OFF

        # Join 1 DW at 11:04 -> DW turns OFF, DE turns ON (0/40)
        clock['now'] = datetime(2026, 12, 23, 11, 4, 0)
        flags['rally_icon'] = True
        flags['next_monster'] = MonsterType.DW
        e._cycle_tasks()
        self.assertFalse(e._rally_preference[0]['enabled'])  # DW OFF
        self.assertTrue(e._rally_preference[1]['enabled'])   # DE ON
        self.assertIn('rally', e.enabled_tasks)
        self.assertNotIn('gather', e.enabled_tasks)
        self.assertIn('[daily DE 0/40, ≤12:30]', e.format_tasks())
        self.assertIn('ON (active 0/40, cutoff 12:30)', e.format_de_status())

        # Join 39 DE rallies -> still in auto-DE
        flags['next_monster'] = MonsterType.DE
        clock['now'] = datetime(2026, 12, 23, 11, 20, 0)
        for i in range(39):
            e.squad_states[2] = engine_mod.TeamState.IDLE
            e._cycle_tasks()
        self.assertTrue(e._rally_preference[1]['enabled'])
        self.assertEqual(e._daily_de_joined_count, 39)
        self.assertIn('[daily DE 39/40, ≤12:30]', e.format_tasks())

        # 40th DE join -> immediately disables DE & rally, resumes gather!
        e.squad_states[2] = engine_mod.TeamState.IDLE
        e._cycle_tasks()
        self.assertFalse(e._rally_preference[1]['enabled'])
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertIn('gather', e.enabled_tasks)
        self.assertTrue(any('Daily DE completed (40/40)' in m and 'resumed gather' in m for m in msgs))

        # Immediately dispatches gather at 11:21 (even before 11:30!) without re-enabling DE
        flags['rally_icon'] = False
        clock['now'] = datetime(2026, 12, 23, 11, 21, 0)
        e.squad_states[2] = engine_mod.TeamState.IDLE
        e._cycle_tasks()
        self.assertEqual(len(gather_calls), 1)
        self.assertNotIn('rally', e.enabled_tasks)

        # --- Day 2 (Thu): 11:00 DW -> 11:30 timeout -> auto-DE -> 12:30 cutoff (< 40) -> gather resumes ---
        clock['now'] = datetime(2026, 12, 24, 11, 0, 0)
        e._cycle_tasks()
        self.assertTrue(e._rally_preference[0]['enabled'])   # DW ON
        self.assertFalse(e._rally_preference[1]['enabled'])  # DE OFF

        clock['now'] = datetime(2026, 12, 24, 11, 30, 0)
        e._cycle_tasks()
        self.assertFalse(e._rally_preference[0]['enabled'])  # DW OFF (11:30 timeout)
        self.assertTrue(e._rally_preference[1]['enabled'])   # DE ON!
        self.assertTrue(any('11:30 reached without joining DW' in m and 'enabled daily DE' in m for m in msgs))

        # Join 2 DE rallies, still active at 12:29
        flags['rally_icon'] = True
        flags['next_monster'] = MonsterType.DE
        clock['now'] = datetime(2026, 12, 24, 12, 10, 0)
        for _ in range(2):
            e.squad_states[2] = engine_mod.TeamState.IDLE
            e._cycle_tasks()
        self.assertEqual(e._daily_de_joined_count, 2)
        flags['rally_icon'] = False
        clock['now'] = datetime(2026, 12, 24, 12, 29, 0)
        e._cycle_tasks()
        self.assertTrue(e._rally_preference[1]['enabled'])

        # 12:30 cutoff -> disables DE & restores gather, runs gather!
        clock['now'] = datetime(2026, 12, 24, 12, 30, 0)
        e.squad_states[2] = engine_mod.TeamState.IDLE
        e._cycle_tasks()
        self.assertFalse(e._rally_preference[1]['enabled'])
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertIn('gather', e.enabled_tasks)
        self.assertEqual(len(gather_calls), 2)
        self.assertTrue(any('12:30 reached (DE 2/40)' in m and 'resumed gather' in m for m in msgs))

        # --- Day 3 (Fri): daily_dw=False, daily_de=True -> 11:00 starts DE directly ---
        e.set_daily_dw(False)
        e.set_daily_de(enabled=True, target=2)
        clock['now'] = datetime(2026, 12, 25, 11, 0, 0)
        e._cycle_tasks()
        self.assertFalse(e._rally_preference[0]['enabled'])
        self.assertTrue(e._rally_preference[1]['enabled'])
        flags['rally_icon'] = True
        flags['next_monster'] = MonsterType.DE
        for _ in range(2):
            e.squad_states[2] = engine_mod.TeamState.IDLE
            e._cycle_tasks()
        self.assertFalse(e._rally_preference[1]['enabled'])
        self.assertIn('gather', e.enabled_tasks)

    def test_daily_recall_and_daily_dw_config_persistence_manual_override_and_sat_pause(self):
        from datetime import datetime
        import core.engine as engine_mod
        from tasks.daily_tasks import MonsterType

        settings_path = os.path.join(self._tmp.name, 'settings_daily_test.json')
        orig_accounts = engine_mod.ACCOUNTS
        try:
            engine_mod.ACCOUNTS = [{
                'user_id': 'daily_cfg',
                'gather_preference': {
                    'squads': [2, 3, 4],
                    'levels': [10, 9],
                    'daily_recall': False,
                },
                'rally_preference': [
                    {'name': 'DW', 'enabled': False, 'level': [210, 220], 'squads': [1], 'daily_auto': False, 'whitelist': []},
                    {'name': 'DE', 'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'daily_auto': False, 'daily_target': 25, 'whitelist': []},
                ],
            }]
            e1 = BotEngine(
                FakeDriver(), cycle_interval=0.1, logger=self.logger,
                user_id='daily_cfg', settings_path=settings_path,
            )
            self.assertFalse(e1.daily_gather_recall)
            self.assertFalse(e1.daily_dw_enabled)
            self.assertFalse(e1.daily_de_enabled)
            self.assertEqual(e1.daily_de_target, 25)
            self.assertFalse(e1.set_daily_de(enabled=True, target=0))
            self.assertEqual(e1.daily_de_target, 25)

            # Toggle all ON + change DE target -> persisted across restart
            self.assertTrue(e1.set_daily_gather_recall(True))
            self.assertTrue(e1.set_daily_dw(True))
            self.assertTrue(e1.set_daily_de(enabled=True, target=40))
            e2 = BotEngine(
                FakeDriver(), cycle_interval=0.1, logger=self.logger,
                user_id='daily_cfg', settings_path=settings_path,
            )
            self.assertTrue(e2.daily_gather_recall)
            self.assertTrue(e2.daily_dw_enabled)
            self.assertTrue(e2.daily_de_enabled)
            self.assertEqual(e2.daily_de_target, 40)

            # Manual /enable dw before 11:00 is NOT hijacked/auto-closed after 1 DW join
            e2._now_fn = lambda: datetime(2026, 12, 23, 10, 50, 0)
            e2.enable_task('dw')
            e2._now_fn = lambda: datetime(2026, 12, 23, 11, 1, 0)
            e2._run_daily_dw_check()
            self.assertIsNone(e2._daily_dw_active_date)
            e2._on_rally_joined_for_daily_dw(MonsterType.DW, 'Lv.220')
            self.assertIn('rally', e2.enabled_tasks)
            self.assertTrue(e2._rally_preference[0]['enabled'])

            # Saturday 11:00 auto-DW -> auto-DE -> completion restores 'gather' while sat_pause still suppresses gather
            e2.set_daily_de(enabled=True, target=1)
            e2.enable_task('gather')
            e2._daily_dw_triggered_date = None
            e2._daily_de_triggered_date = None
            e2._now_fn = lambda: datetime(2026, 12, 19, 11, 0, 0)  # Saturday 11:00
            e2._run_daily_dw_check()
            self.assertIn('rally', e2.enabled_tasks)
            self.assertTrue(e2._rally_preference[0]['enabled'])
            e2._on_rally_joined_for_daily_dw(MonsterType.DW, 'Lv.220')
            self.assertFalse(e2._rally_preference[0]['enabled'])
            self.assertTrue(e2._rally_preference[1]['enabled'])
            e2.stats.record_rally(MonsterType.DE)
            e2._on_rally_joined_for_daily_dw(MonsterType.DE, 'Lv.30')
            self.assertIn('gather', e2.enabled_tasks)
            self.assertNotIn('rally', e2.enabled_tasks)
            self.assertTrue(e2._is_saturday_gather_pause(datetime(2026, 12, 19, 11, 5, 0)))

            # Manual /disable rally during 11:00–12:29 cancels today's auto-rally pipeline
            e2._daily_dw_triggered_date = None
            e2._daily_de_triggered_date = None
            e2._now_fn = lambda: datetime(2026, 12, 26, 11, 5, 0)
            e2._run_daily_dw_check()
            self.assertTrue(e2._rally_preference[0]['enabled'])
            e2.disable_task('rally')
            e2._now_fn = lambda: datetime(2026, 12, 26, 11, 35, 0)
            e2._run_daily_dw_check()
            self.assertNotIn('rally', e2.enabled_tasks)
            self.assertFalse(e2._rally_preference[1]['enabled'])
        finally:
            engine_mod.ACCOUNTS = orig_accounts

    def test_manual_de_auto_closes_and_enables_gather_when_today_limit_reached(self):
        from datetime import datetime
        import core.engine as engine_mod
        from tasks.daily_tasks import MonsterType

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='manual_de_cap', enabled_tasks={'gather'},
            gather_squads=[2, 3, 4], gather_levels=[10, 9, 8, 7],
            pause_gather_sat=False,
            daily_gather_recall=False, daily_dw_enabled=False,
            daily_de_enabled=False, daily_de_target=3,
        )
        e._rally_preference = [
            {'name': 'DE', 'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'daily_auto': False, 'daily_target': 3, 'whitelist': []},
        ]
        e._task_instances['rally']._rally_preference = e._rally_preference
        e._sleep = lambda _s: None
        msgs = []
        e.set_notifier(msgs.append)
        e.stop_event.clear()
        e._update_squad_state = lambda _scr: None
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        flags = {'rally_icon': True}

        class CapMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                name = os.path.basename(path)
                if name == 'party_notification_btn.png' and flags['rally_icon']:
                    return (810, 1020)
                if name == 'search_btn.png':
                    return (65, 1245)
                return None

            def find_template_img(self, *a, **kw):
                return None

        e.matcher = CapMatcher()

        class SpyDE:
            def __init__(self):
                self._rally_preference = e._rally_preference
                self.dispatched_squad = 2
                self.last_joined_type = None
                self.last_join_info = None

            def run(self, trigger_pos=None, available_squads=None, returning_squads=None):
                self.last_joined_type = MonsterType.DE
                self.last_join_info = '末日菁英 Lv.30'
                return (MonsterType.DE, 30, 'p', 'Lead')

        e._task_instances['rally'] = SpyDE()

        # Manually enable DE at 18:00 (even with daily_de_enabled=False) -> joins 3 DE across same game day
        clock = {'now': datetime(2026, 12, 23, 18, 0, 0)}
        e._now_fn = lambda: clock['now']
        e.enable_task('de')
        self.assertIn('rally', e.enabled_tasks)
        self.assertNotIn('gather', e.enabled_tasks)

        # 2 joins at 18:05 -> still enabled
        for _ in range(2):
            e.squad_states[2] = engine_mod.TeamState.IDLE
            e._cycle_tasks()
        self.assertTrue(e._rally_preference[0]['enabled'])
        self.assertEqual(e.stats.today_rally_de_count, 2)

        # Next morning 09:30 (still same 11:00–10:59 game day!): 3rd join hits limit (3/3) -> disables DE & opens gather!
        clock['now'] = datetime(2026, 12, 24, 9, 30, 0)
        e.squad_states[2] = engine_mod.TeamState.IDLE
        e._cycle_tasks()
        self.assertEqual(e.stats.today_rally_de_count, 3)
        self.assertFalse(e._rally_preference[0]['enabled'])
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertIn('gather', e.enabled_tasks)
        self.assertTrue(any("Today's DE limit reached (3/3" in m and 'enabled gather' in m for m in msgs))

        # Trying /enable de or /setde yes 30,30 while already at 3/3 keeps DE disabled and does NOT disable gather/recall!
        while not e.command_queue.empty():
            e.command_queue.get_nowait()
        e.enable_task('de')
        self.assertFalse(e._rally_preference[0]['enabled'])
        self.assertIn('gather', e.enabled_tasks)
        self.assertTrue(e.command_queue.empty())

        e.set_DE_preference(True, 20, 30)
        self.assertFalse(e._rally_preference[0]['enabled'])
        self.assertEqual(e._rally_preference[0]['level'], [20, 30])
        self.assertIn('gather', e.enabled_tasks)
        self.assertTrue(e.command_queue.empty())

        # After 11:00 AM rollover -> new game day (0/3), manual /enable de works again!
        clock['now'] = datetime(2026, 12, 24, 11, 0, 0)
        e.enable_task('de')
        self.assertTrue(e._rally_preference[0]['enabled'])
        self.assertIn('rally', e.enabled_tasks)
        self.assertNotIn('gather', e.enabled_tasks)
        self.assertEqual(e._get_today_de_count(), 0)

    def test_ds_rally_preference_enable_disable_squads_stats_and_returning_eligible(self):
        TeamState = engine_mod.TeamState
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='ds_pref_u', enabled_tasks={'gather'}, recover_mode='safe',
        )
        # set_DS_preference enables rally, auto-disables gather, queues recall
        self.assertTrue(e.set_DS_preference(True, 15, 30))
        self.assertIn('rally', e.enabled_tasks)
        self.assertNotIn('gather', e.enabled_tasks)
        self.assertIn('DS (Lv 15-30, sq2/3)', e.format_tasks())
        self.assertIn('DS (鐵血戰車): enabled', e.format_ds_status())

        # set_rally_squads('ds', ...) works
        self.assertTrue(e.set_rally_squads('ds', [2, 4]))
        self.assertIn('DS (Lv 15-30, sq2/4)', e.format_tasks())

        # _eligible_rally_check allows RETURNING squads for DS (same as DE)
        e.squad_states = {1: TeamState.RALLYING, 2: TeamState.RETURNING, 3: TeamState.GATHERING, 4: TeamState.BUSY}
        e.team_state = TeamState.RALLYING
        self.assertEqual(e._eligible_rally_check(), (True, set()))

        # disable_task('ds') disables DS and rally (since no other rally subtask enabled), keeping saved settings
        e.disable_task('ds')
        self.assertNotIn('rally', e.enabled_tasks)
        self.assertIn('DS (鐵血戰車): disabled', e.format_ds_status())

        # enable_task('ds') re-enables DS with saved level/squads
        e.enable_task('ds')
        self.assertIn('rally', e.enabled_tasks)
        self.assertIn('DS (Lv 15-30, sq2/4)', e.format_tasks())

        # Stats tracks DS joins
        e.stats.record_rally('DS')
        self.assertEqual(e.stats.rally_ds_count, 1)
        self.assertEqual(e.stats.today_rally_ds_count, 1)
        self.assertIn('Rallies Joined (Today): 1 (DE: 0, DS: 1, DW: 0, ZB: 0)', e.stats.format_stats())

    def test_ds_daily_limit_enforcement_and_persistence(self):
        from datetime import datetime
        from tasks.daily_tasks import MonsterType
        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame])
        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, 'ds_settings.json')
            e = BotEngine(
                drv, cycle_interval=0.1, logger=self.logger,
                user_id='manual_ds_cap', enabled_tasks={'gather'},
                gather_squads=[2, 3, 4], gather_levels=[10, 9, 8, 7],
                pause_gather_sat=False,
                daily_gather_recall=False, daily_dw_enabled=False,
                daily_de_enabled=False, daily_ds_target=2,
                settings_path=sp,
            )
            e._rally_preference = [
                {'name': 'DS', 'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'daily_target': 2, 'whitelist': []},
            ]
            e._task_instances['rally']._rally_preference = e._rally_preference
            e._sleep = lambda _s: None
            msgs = []
            e.set_notifier(msgs.append)
            e.stop_event.clear()
            e._update_squad_state = lambda _scr: None
            engine_mod.GameLaunchTask = make_task_class(True)
            engine_mod.ExitStuckStateTask = make_task_class(True)

            class CapMatcher:
                def find_template(self, scr, path, threshold=0.80, scan_area=None):
                    name = os.path.basename(path)
                    if name == 'party_notification_btn.png':
                        return (810, 1020)
                    if name == 'search_btn.png':
                        return (65, 1245)
                    return None

                def find_template_img(self, *a, **kw):
                    return None

            e.matcher = CapMatcher()

            class SpyDS:
                def __init__(self):
                    self._rally_preference = e._rally_preference
                    self.dispatched_squad = 2
                    self.last_joined_type = None
                    self.last_join_info = None

                def run(self, trigger_pos=None, available_squads=None, returning_squads=None):
                    self.last_joined_type = MonsterType.DS
                    self.last_join_info = '鐵血戰車 Lv.30'
                    return (MonsterType.DS, 30, 'p', 'Lead')

            e._task_instances['rally'] = SpyDS()

            clock = {'now': datetime(2026, 12, 23, 18, 0, 0)}
            e._now_fn = lambda: clock['now']
            e.enable_task('ds')
            self.assertIn('rally', e.enabled_tasks)
            self.assertNotIn('gather', e.enabled_tasks)
            self.assertIn('Daily limit: 0/2 (11:00–10:59)', e.format_ds_status())
            self.assertIn('[daily DS 0/2]', e.format_tasks())

            # 1st join -> still enabled
            e.squad_states[2] = engine_mod.TeamState.IDLE
            e._cycle_tasks()
            self.assertEqual(e.stats.today_rally_ds_count, 1)
            self.assertTrue(e._rally_preference[0]['enabled'])

            # 2nd join hits limit (2/2) -> disables DS and enables gather
            clock['now'] = datetime(2026, 12, 24, 9, 30, 0)
            e.squad_states[2] = engine_mod.TeamState.IDLE
            e._cycle_tasks()
            self.assertEqual(e.stats.today_rally_ds_count, 2)
            self.assertFalse(e._rally_preference[0]['enabled'])
            self.assertNotIn('rally', e.enabled_tasks)
            self.assertIn('gather', e.enabled_tasks)
            self.assertTrue(any("Today's DS limit reached (2/2" in m and 'enabled gather' in m for m in msgs))

            # Trying /enable ds or /setds yes 20,30 while at 2/2 keeps DS disabled
            while not e.command_queue.empty():
                e.command_queue.get_nowait()
            e.enable_task('ds')
            self.assertFalse(e._rally_preference[0]['enabled'])
            self.assertIn('gather', e.enabled_tasks)
            self.assertTrue(e.command_queue.empty())

            e.set_DS_preference(True, 20, 30)
            self.assertFalse(e._rally_preference[0]['enabled'])
            self.assertEqual(e._rally_preference[0]['level'], [20, 30])
            self.assertIn('gather', e.enabled_tasks)

            # Invalid target rejected
            self.assertFalse(e.set_daily_ds(-1))
            self.assertFalse(e.set_daily_ds(True))
            self.assertEqual(e.daily_ds_target, 2)

            # Raising limit allows re-enabling DS, and lowering it back to <= today's count immediately disables DS
            self.assertTrue(e.set_daily_ds(5))
            self.assertEqual(e.daily_ds_target, 5)
            e.enable_task('ds')
            self.assertTrue(e._rally_preference[0]['enabled'])
            self.assertTrue(e.set_daily_ds(2))
            self.assertFalse(e._rally_preference[0]['enabled'])
            self.assertIn('gather', e.enabled_tasks)

            # Turning off daily limit (0) allows enabling DS even at 2 joins
            self.assertTrue(e.set_daily_ds(0))
            self.assertEqual(e.daily_ds_target, 0)
            self.assertIn('Daily limit: OFF (today 2)', e.format_ds_status())
            e.enable_task('ds')
            self.assertTrue(e._rally_preference[0]['enabled'])

            # Persist non-zero limit and verify reload
            self.assertTrue(e.set_daily_ds(15))
            e2 = BotEngine(
                drv, cycle_interval=0.1, logger=self.logger,
                user_id='manual_ds_cap', enabled_tasks={'gather'},
                daily_ds_target=2,
                settings_path=sp,
            )
            self.assertEqual(e2.daily_ds_target, 15)

            # After 11:00 AM rollover -> new game day (0/15), manual /enable ds works again
            clock['now'] = datetime(2026, 12, 24, 11, 0, 0)
            e.set_daily_ds(2)
            e.enable_task('ds')
            self.assertTrue(e._rally_preference[0]['enabled'])
            self.assertEqual(e._get_today_ds_count(), 0)

    def test_daily_0500_alliance_donate_schedule_retry_toggle_and_persistence(self):
        from datetime import datetime
        from unittest import mock

        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)

        class StaticDriver(FakeDriver):
            def screenshot(self):
                self.screenshots += 1
                return frame

        donate_calls = []

        class FakeDonateTask:
            def __init__(self, driver):
                self.driver = driver
                self.calls = donate_calls
                self.next_result = True
                self.last_donated_count = 12
                self.last_donate_info = '12/30'

            def set_notifier(self, fn):
                pass

            def set_photo_notifier(self, fn):
                pass

            def set_image_notifier(self, fn):
                pass

            def set_kill_event(self, ev):
                pass

            def run(self, trigger_pos=None):
                self.calls.append(trigger_pos)
                return self.next_result

        class DonateMatcher:
            def __init__(self):
                self.show_help = False
                self.show_alliance = True

            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'base_btn.png':
                    return (100, 1500)
                if name == 'alliance_entry.png' and self.show_alliance:
                    return (820, 1510)
                if name == 'help_btn.png' and self.show_help:
                    return (750, 1120)
                return None

        sp = os.path.join(self._tmp.name, 'settings_donate.json')
        drv = StaticDriver()
        clock = {'now': datetime(2026, 12, 23, 4, 59, 0)}

        orig_donate_cls = engine_mod.TASK_MAP['donate']
        orig_help_cls = engine_mod.TASK_MAP['help']
        help_runs = []

        class CountingHelpTask(FakeResultTask):
            def run(self, *args, **kwargs):
                help_runs.append(1)
                return True

        engine_mod.TASK_MAP['donate'] = FakeDonateTask
        engine_mod.TASK_MAP['help'] = CountingHelpTask
        try:
            e = BotEngine(
                drv, cycle_interval=0.1, logger=self.logger,
                user_id='donate_test', enabled_tasks={'help'},  # gather disabled -> donate still runs!
                settings_path=sp,
            )
            msgs = []
            e.set_notifier(msgs.append)
            e._now_fn = lambda: clock['now']
            e.is_fresh_start = False
            e._pending_world_nav = False
            e._pending_squad_confirm = False
            matcher = DonateMatcher()
            e.matcher = matcher
            donate_task = e._task_instances['donate']

            with mock.patch.object(engine_mod, 'GameLaunchTask', lambda d: FakeResultTask(d, True)), \
                 mock.patch.object(engine_mod, 'ExitStuckStateTask', lambda d: FakeResultTask(d, True)):
                # 1. 04:59 -> before window, does NOT run
                e._cycle_tasks()
                self.assertEqual(donate_task.calls, [])
                self.assertIn('✅ daily_donate (05:00): ON', e.format_tasks())

                # 2. 05:00 with live help trigger -> help wins priority over daily donate
                clock['now'] = datetime(2026, 12, 23, 5, 0, 0)
                matcher.show_help = True
                e._cycle_tasks()
                self.assertEqual(len(help_runs), 1)
                self.assertEqual(donate_task.calls, [])

                # 3. 05:00 with no live trigger -> daily donate runs ONCE, records stats & DB
                matcher.show_help = False
                e._cycle_tasks()
                self.assertEqual(donate_task.calls, [(820, 1510)])
                self.assertEqual(e.stats.today_alliance_donate_count, 12)
                self.assertEqual(e.stats.alliance_donate_count, 12)
                self.assertIn('Alliance Tech Donated (Normal): 12 | Total: 12', e.stats.format_stats())
                self.assertIn('[done today]', e.format_tasks())
                recs = self.logger.fetch_all()
                self.assertTrue(any(r['event'] == 'donate' and r['info'] == '12/30' for r in recs))

                # 4. Still 05:05 same day -> does NOT run a second time
                clock['now'] = datetime(2026, 12, 23, 5, 5, 0)
                e._cycle_tasks()
                self.assertEqual(len(donate_task.calls), 1)

                # 5. Next day 05:00 with failure -> retries up to 3 times with cooldown, then stops for day
                clock['now'] = datetime(2026, 12, 24, 5, 0, 0)
                donate_task.next_result = False
                e._cycle_tasks()
                self.assertEqual(len(donate_task.calls), 2)
                # Cooldown blocks immediate retry
                e._cycle_tasks()
                self.assertEqual(len(donate_task.calls), 2)
                # Expire cooldown for attempts 2 and 3
                e._daily_donate_cooldown_until = 0.0
                e._cycle_tasks()
                self.assertEqual(len(donate_task.calls), 3)
                e._daily_donate_cooldown_until = 0.0
                e._cycle_tasks()
                self.assertEqual(len(donate_task.calls), 4)
                self.assertTrue(any('failed after 3 attempts' in m for m in msgs))
                # Marked done for 2026-12-24 -> no 4th attempt
                e._daily_donate_cooldown_until = 0.0
                e._cycle_tasks()
                self.assertEqual(len(donate_task.calls), 4)

                # 6. 06:00 on new day -> outside window, does NOT run
                clock['now'] = datetime(2026, 12, 25, 6, 0, 0)
                donate_task.next_result = True
                e._cycle_tasks()
                self.assertEqual(len(donate_task.calls), 4)

                # 7. /disable donate persists and suppresses 05:00 run
                e.disable_task('donate')
                self.assertFalse(e.daily_alliance_donate)
                self.assertIn('❌ daily_donate (05:00): OFF', e.format_tasks())
                clock['now'] = datetime(2026, 12, 26, 5, 0, 0)
                e._cycle_tasks()
                self.assertEqual(len(donate_task.calls), 4)

                # Reload from persisted settings_path -> stays False
                e2 = BotEngine(
                    drv, cycle_interval=0.1, logger=self.logger,
                    user_id='donate_test', enabled_tasks={'help'},
                    settings_path=sp,
                )
                self.assertFalse(e2.daily_alliance_donate)

                # Re-enable via /enable donate -> persists True and runs at 05:00
                e.enable_task('donate')
                self.assertTrue(e.daily_alliance_donate)
                e._cycle_tasks()
                self.assertEqual(len(donate_task.calls), 5)

                # 8. Manual /run donate works anytime (even outside 05:00)
                clock['now'] = datetime(2026, 12, 26, 15, 0, 0)
                e._run_task_once('donate')
                self.assertEqual(len(donate_task.calls), 6)
                self.assertEqual(e.stats.alliance_donate_count, 36)
        finally:
            engine_mod.TASK_MAP['donate'] = orig_donate_cls
            engine_mod.TASK_MAP['help'] = orig_help_cls

    def test_daily_0500_alliance_donate_count_limit_only_applies_to_auto_donate(self):
        from datetime import datetime
        from unittest import mock

        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)

        class StaticDriver(FakeDriver):
            def screenshot(self):
                self.screenshots += 1
                return frame

        recorded_calls = []

        class CapFakeDonateTask:
            def __init__(self, driver):
                self.driver = driver
                self.last_donated_count = 0
                self.last_donate_info = None

            def set_notifier(self, fn):
                pass

            def set_photo_notifier(self, fn):
                pass

            def set_image_notifier(self, fn):
                pass

            def set_kill_event(self, ev):
                pass

            def run(self, trigger_pos=None, max_count=None):
                recorded_calls.append((trigger_pos, max_count))
                self.last_donated_count = max_count if max_count is not None else 25
                self.last_donate_info = f'{self.last_donated_count}/30'
                return True

        class DonateMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'base_btn.png':
                    return (100, 1500)
                if name == 'alliance_entry.png':
                    return (820, 1510)
                return None

        drv = StaticDriver()
        clock = {'now': datetime(2026, 12, 24, 5, 0, 0)}

        orig_donate_cls = engine_mod.TASK_MAP['donate']
        orig_accounts = engine_mod.ACCOUNTS
        engine_mod.TASK_MAP['donate'] = CapFakeDonateTask
        engine_mod.ACCOUNTS = [
            {'user_id': 'donate_cap_test', 'daily_alliance_donate': True, 'daily_alliance_donate_count': 10},
        ]
        try:
            e = BotEngine(
                drv, cycle_interval=0.1, logger=self.logger,
                user_id='donate_cap_test', enabled_tasks={'help'},
            )
            e._now_fn = lambda: clock['now']
            e.is_fresh_start = False
            e._pending_world_nav = False
            e._pending_squad_confirm = False
            e.matcher = DonateMatcher()

            self.assertEqual(e.daily_alliance_donate_count, 10)
            self.assertIn('✅ daily_donate (05:00, max 10): ON', e.format_tasks())

            with mock.patch.object(engine_mod, 'GameLaunchTask', lambda d: FakeResultTask(d, True)), \
                 mock.patch.object(engine_mod, 'ExitStuckStateTask', lambda d: FakeResultTask(d, True)):
                # Daily 05:00 auto-donate passes max_count=10
                e._cycle_tasks()
                self.assertEqual(recorded_calls, [((820, 1510), 10)])
                self.assertEqual(e.stats.today_alliance_donate_count, 10)

                # Manual /run donate does NOT pass max_count (donates all remaining)
                clock['now'] = datetime(2026, 12, 24, 15, 0, 0)
                e._run_task_once('donate')
                self.assertEqual(recorded_calls, [((820, 1510), 10), (None, None)])
                self.assertEqual(e.stats.alliance_donate_count, 35)
        finally:
            engine_mod.TASK_MAP['donate'] = orig_donate_cls
            engine_mod.ACCOUNTS = orig_accounts

    def test_format_squads_includes_rally_config_and_zb_any_squad_lead_map(self):
        e = BotEngine(FakeDriver(), cycle_interval=0.1, logger=self.logger, enabled_tasks={'gather'})
        e.set_rally_preference([
            {'name': 'DW', 'enabled': False, 'level': [210, 220], 'squads': [1], 'whitelist': []},
            {
                'name': 'ZB',
                'enabled': True,
                'level': 80,
                'squads': [1],
                'any_squad_max_level': 65,
                'any_squad_lead_levels': {
                    '随心': 85,
                    '魔靈': 90,
                    'invalid_zero': 0,
                    'invalid_bool': True,
                    '': 70,
                },
                'whitelist': [],
            },
            {'name': 'DE', 'enabled': False, 'level': [15, 30], 'squads': [2, 3], 'whitelist': []},
            {'name': 'DS', 'enabled': False, 'level': [15, 30], 'squads': [2, 3], 'whitelist': []},
        ])
        txt = e.format_squads(refresh=False)
        self.assertIn('\n\nGather config (✅): Gold Lv.10→7, Squads 2,3', txt)
        self.assertIn('Rally config (❌):', txt)
        self.assertIn('• DW (❌): Lv 210-220, sq1', txt)
        self.assertIn('• ZB (✅): Lv 80, sq1 / ≤65:any (+2 leads, ≤85-90)', txt)
        self.assertNotIn('随心', txt)
        self.assertNotIn('invalid_zero', txt)
        self.assertNotIn('invalid_bool', txt)
        self.assertIn('• DE (❌): Lv 15-30, sq2/3', txt)
        self.assertIn('• DS (❌): Lv 15-30, sq2/3', txt)

        # When any_squad_max_level is 0, lead map summary still renders cleanly
        self.assertTrue(e.set_ZB_any_squad_level(0))
        txt_no_base_any = e.format_squads(refresh=False)
        self.assertIn('• ZB (✅): Lv 80, sq1 / 2 leads:any (≤85-90)', txt_no_base_any)

        # Enabling rally flips Rally config header to ✅ and Gather config to ❌
        e.enable_task('zb')
        txt_rally_on = e.format_squads(refresh=False)
        self.assertIn('Gather config (❌): Gold Lv.10→7, Squads 2,3', txt_rally_on)
        self.assertIn('Rally config (✅):', txt_rally_on)

        # Configuring all 4 squads for ZB omits any-squad suffix and lead map summary
        self.assertTrue(e.set_rally_squads('ZB', [1, 2, 3, 4]))
        txt_all4 = e.format_squads(refresh=False)
        self.assertIn('• ZB (✅): Lv 80, sq1/2/3/4', txt_all4)
        self.assertNotIn(':any', txt_all4)
        self.assertNotIn('leads', txt_all4)

    def test_save_settings_snapshots_inside_save_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = os.path.join(tmp, 'settings.json')
            e = BotEngine(FakeDriver(), cycle_interval=3.0, logger=self.logger, settings_path=settings_path)
            lock_states = []
            orig_snapshot = e._settings_snapshot

            def checked_snapshot():
                # _settings_save_lock must already be held while snapshotting
                acquired = e._settings_save_lock.acquire(blocking=False)
                if acquired:
                    e._settings_save_lock.release()
                lock_states.append(not acquired)
                return orig_snapshot()

            e._settings_snapshot = checked_snapshot
            e._save_settings()
            self.assertEqual(lock_states, [True])

    def test_tap_maintenance_confirm_matches_english_ok_case_insensitively(self):
        from vision.ocr import OCREngine as RealOCREngine

        drv = FakeDriver()
        e = BotEngine(drv, cycle_interval=0.1, logger=self.logger)

        class StubResult:
            txts = ('OK',)
            boxes = ([[10, 20], [90, 20], [90, 60], [10, 60]],)
            scores = (0.99,)

        real_ocr = RealOCREngine.__new__(RealOCREngine)
        real_ocr.verbose = False
        real_ocr._run_ocr = lambda _crop: StubResult()
        e.ocr_engine = real_ocr

        screen = np.zeros((1600, 900, 3), dtype=np.uint8)
        pos = e._tap_maintenance_confirm(screen)
        # scan_area=(150, 700, 750, 1250) + box center (50, 40) -> (200, 740), NOT fallback (450, 960)
        self.assertEqual(pos, (200, 740))
        self.assertEqual(drv.taps, [(200, 740)])

    def test_set_zb_lead_level_upsert_remove_persist_and_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = os.path.join(tmp, 'settings_zblead.json')
            rally_cfg = [
                {
                    'name': 'ZB',
                    'enabled': True,
                    'level': 80,
                    'squads': [1],
                    'any_squad_max_level': 65,
                    'any_squad_lead_levels': {'Volare': 80},
                    'whitelist': [],
                },
            ]
            e = BotEngine(
                FakeDriver(),
                cycle_interval=3.0,
                logger=self.logger,
                settings_path=settings_path,
            )
            e.set_rally_preference(rally_cfg)
            notices = []
            e.set_notifier(notices.append)

            # Add new multi-word lead (copy-on-write: swaps a new dict, old ref untouched)
            zb_pref = [p for p in e._rally_preference if p['name'] == 'ZB'][0]
            old_map_before_add = zb_pref['any_squad_lead_levels']
            self.assertTrue(e.set_ZB_lead_level('Mini Hades', 85))
            map_after_add = zb_pref['any_squad_lead_levels']
            self.assertIsNot(map_after_add, old_map_before_add)
            self.assertEqual(old_map_before_add, {'Volare': 80})

            # Update existing lead case-insensitively (keeps original key 'Volare', copy-on-write)
            self.assertTrue(e.set_ZB_lead_level('volare', 90))
            map_after_update = zb_pref['any_squad_lead_levels']
            self.assertIsNot(map_after_update, map_after_add)
            self.assertEqual(map_after_add, {'Volare': 80, 'Mini Hades': 85})
            self.assertEqual(map_after_update, {'Volare': 90, 'Mini Hades': 85})
            # Synced to live rally task instance
            task_zb = [p for p in e._task_instances['rally']._rally_preference if p['name'] == 'ZB'][0]
            self.assertEqual(task_zb['any_squad_lead_levels'], {'Volare': 90, 'Mini Hades': 85})

            # Format output includes both base threshold and leads
            fmt = e.format_zb_lead_levels()
            self.assertIn('ZB any-squad default: <= 65', fmt)
            self.assertIn('• Volare: <= 90', fmt)
            self.assertIn('• Mini Hades: <= 85', fmt)

            # Invalid inputs rejected
            self.assertFalse(e.set_ZB_lead_level('', 80))
            self.assertFalse(e.set_ZB_lead_level('Mini Hades', -5))
            self.assertFalse(e.set_ZB_lead_level('Mini Hades', True))

            # Reloading engine preserves persisted lead map
            e2 = BotEngine(
                FakeDriver(),
                cycle_interval=3.0,
                logger=self.logger,
                settings_path=settings_path,
            )
            zb_pref2 = [p for p in e2._rally_preference if p['name'] == 'ZB'][0]
            self.assertEqual(zb_pref2['any_squad_lead_levels'], {'Volare': 90, 'Mini Hades': 85})

            # Remove with level=0 (case-insensitive, copy-on-write) and reject missing removal
            old_map_before_rm = zb_pref2['any_squad_lead_levels']
            self.assertTrue(e2.set_ZB_lead_level('mini hades', 0))
            map_after_rm = zb_pref2['any_squad_lead_levels']
            self.assertIsNot(map_after_rm, old_map_before_rm)
            self.assertEqual(old_map_before_rm, {'Volare': 90, 'Mini Hades': 85})
            self.assertEqual(map_after_rm, {'Volare': 90})
            self.assertFalse(e2.set_ZB_lead_level('NoSuchLead', 0))

    def test_wave2_rally_case_insensitive_zb_validation_cycle_interval_and_stats_lock(self):
        # 1. Case-insensitive rally preference lookup (lowercase 'de' & 'zb' updated in place, no duplicates)
        e = BotEngine(FakeDriver(), cycle_interval=3.0, logger=self.logger)
        e.set_rally_preference([
            {'name': 'de', 'enabled': False, 'level': [20, 30], 'squads': [2, 3], 'whitelist': []},
            {'name': 'zb', 'enabled': False, 'level': 70, 'squads': [1], 'whitelist': []},
        ])
        self.assertTrue(e.set_DE_preference(True, 25, 30))
        self.assertEqual(len([p for p in e._rally_preference if p['name'].upper() == 'DE']), 1)
        e.disable_task('de')
        self.assertFalse([p for p in e._rally_preference if p['name'].upper() == 'DE'][0]['enabled'])

        # 2. set_ZB_whitelist calls _notify OUTSIDE _config_lock & creates ZB pref if absent
        e_empty = BotEngine(FakeDriver(), cycle_interval=3.0, logger=self.logger)
        e_empty.set_rally_preference([])
        lock_free_in_notify = []

        def check_lock_notify(_msg):
            acq = e_empty._config_lock.acquire(blocking=False)
            if acq:
                e_empty._config_lock.release()
            lock_free_in_notify.append(acq)

        e_empty.set_notifier(check_lock_notify)
        e_empty.set_ZB_whitelist(True, 'LeadX')
        self.assertEqual(lock_free_in_notify, [True])
        zb_created = [p for p in e_empty._rally_preference if p['name'] == 'ZB'][0]
        self.assertEqual(zb_created['whitelist'], ['LeadX'])

        # 3. set_ZB_preference rejects invalid levels
        for bad_lv in (0, -10, True, 'abc', None):
            self.assertFalse(e_empty.set_ZB_preference(True, bad_lv), bad_lv)
        self.assertTrue(e_empty.set_ZB_preference(True, 85))

        # 4. set_cycle_interval validates finite positive non-bool float
        for bad_iv in (0, -1.5, float('nan'), float('inf'), True, 'bad'):
            self.assertFalse(e_empty.set_cycle_interval(bad_iv), bad_iv)
        self.assertEqual(e_empty.get_cycle_interval(), 3.0)
        self.assertTrue(e_empty.set_cycle_interval(1.5))
        self.assertEqual(e_empty.get_cycle_interval(), 1.5)

        # 5. Stats thread-safety under concurrent increments & formatting
        st = engine_mod.Stats()
        errors = []

        def inc_worker():
            try:
                for _ in range(100):
                    st.record_dig()
                    st.record_rally('ZB')
                    st.format_stats()
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=inc_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(st.dig_count, 400)
        self.assertEqual(st.rally_zb_count, 400)

    def test_dead_squad_detection_state_exclusion_formatting_and_recovery_to_idle(self):
        import cv2
        from unittest import mock
        from config import ASSETS_DIR
        from tasks.daily_tasks import build_squad_preview_image

        TeamState = engine_mod.TeamState
        e = BotEngine(
            RecoverDriver(), cycle_interval=0.1, logger=self.logger,
            user_id='dead_sq_u', enabled_tasks={'rally'}, recover_mode='safe',
        )
        e.set_ZB_preference(True, 80)
        e.set_rally_squads('ZB', [1])
        e.set_ZB_any_squad_level(60)
        e.set_DE_preference(True, 20, 30)
        e.set_rally_squads('DE', [2])

        # Load real Carlie (Squad 1) & Kane (Squad 2) alive 40x58 templates
        ca_full = cv2.resize(cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_carlie_alive.png')), (70, 70))
        ka_full = cv2.resize(cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_kane_alive.png')), (70, 70))
        cd_full = cv2.resize(cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_carlie_die.png')), (70, 70))
        kd_full = cv2.resize(cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_kane_die.png')), (70, 70))
        e._squad_templates = {
            1: ca_full[1:41, 7:65].copy(),
            2: ka_full[0:40, 6:64].copy(),
        }

        # Frame 1: Squad 1 dead (skull over Carlie) at y=360, Squad 2 alive (Kane) at y=460
        frame_dead = np.full((1600, 900, 3), 40, dtype=np.uint8)
        frame_dead[360:430, 25:95] = cd_full
        frame_dead[460:530, 25:95] = ka_full

        def fake_sidebar_ocr(_screen, pos, _ocr):
            if pos and pos[1] < 440:
                return '返回中', 45
            return '行軍中', 20

        with mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', side_effect=fake_sidebar_ocr):
            e._update_squad_state(frame_dead)

        self.assertIs(e.squad_states[1], TeamState.DEAD)
        self.assertIs(e.team_state, TeamState.DEAD)
        self.assertIn('返回中', e.squad_status_details[1])
        self.assertIn('00:00:45', e.squad_status_details[1])
        self.assertIs(e.squad_states[2], TeamState.MOVING)

        # DEAD squad is NOT idle, NOT returning, and NOT eligible for rally or _all_squads_idle
        self.assertNotIn(1, e._get_returning_squads())
        self.assertFalse(e._all_squads_idle())
        e.squad_states[2] = TeamState.DEAD
        e.squad_states[3] = TeamState.BUSY
        e.squad_states[4] = TeamState.BUSY
        self.assertEqual(e._eligible_rally_check(), (False, set()))

        # format_squads shows skull icon and DEAD label
        e.squad_states[2] = TeamState.MOVING
        txt = e.format_squads(refresh=False)
        self.assertIn('💀 Squad 1', txt)
        self.assertIn('DEAD (返回中 00:00:45)', txt)

        # build_squad_preview_image renders red accent border for DEAD state
        preview = build_squad_preview_image(e._squad_templates, e.squad_states, squad_ids=(1, 2))
        self.assertIsNotNone(preview)
        self.assertTrue(np.array_equal(preview[14, 22], np.array([70, 70, 235], dtype=np.uint8)))

        # Frame 2 & 3: Squad 1 returns home (skull disappears) -> after 2 misses transitions DEAD -> IDLE
        frame_home = np.full((1600, 900, 3), 40, dtype=np.uint8)
        frame_home[460:530, 25:95] = ka_full
        with mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', side_effect=fake_sidebar_ocr):
            e._update_squad_state(frame_home)
            self.assertIs(e.squad_states[1], TeamState.DEAD)  # 1st miss holds DEAD
            e._update_squad_state(frame_home)
            self.assertIs(e.squad_states[1], TeamState.IDLE)  # 2nd miss -> IDLE
            self.assertIs(e.team_state, TeamState.IDLE)
            self.assertEqual(e.squad_status_details[1], '')

        # Simultaneous 2 dead squads (Squad 1 Carlie + Squad 2 Kane) both identified cleanly
        frame_both_dead = np.full((1600, 900, 3), 40, dtype=np.uint8)
        frame_both_dead[360:430, 25:95] = cd_full
        frame_both_dead[500:570, 25:95] = kd_full
        with mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', return_value=('返回中', 30)):
            e._update_squad_state(frame_both_dead)
        self.assertIs(e.squad_states[1], TeamState.DEAD)
        self.assertIs(e.squad_states[2], TeamState.DEAD)

    def test_sleep_uses_monotonic_and_wakes_on_exit_stop_pause_kill(self):
        from unittest import mock

        e = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger)
        e.stop_event.clear()

        # Non-positive sleep returns immediately without waiting
        with mock.patch.object(e.exit_event, 'wait', side_effect=AssertionError('should not wait')):
            e._sleep(0)
            e._sleep(-3.0)

        # Uses time.monotonic(), never wall-clock time.time() (immune to clock jumps)
        with mock.patch.object(engine_mod.time, 'time', side_effect=AssertionError('wall clock used')):
            e._sleep(0.03)

        # Wakes promptly when exit_event is set during a long sleep
        def _set_exit_soon():
            time.sleep(0.05)
            e.exit_event.set()

        t = threading.Thread(target=_set_exit_soon)
        t.start()
        t0 = time.monotonic()
        e._sleep(10.0)
        elapsed = time.monotonic() - t0
        t.join(timeout=2)
        self.assertLess(elapsed, 0.5)

        # Preserves immediate return when stop / pause / kill events are set
        for ev_name in ('stop_event', 'pause_event', 'kill_event'):
            e2 = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger)
            e2.stop_event.clear()
            getattr(e2, ev_name).set()
            with mock.patch.object(e2.exit_event, 'wait', side_effect=AssertionError('should exit early')):
                e2._sleep(5.0)

    def test_squad_template_persistence_with_non_ascii_user_id(self):
        from unittest import mock

        rng = np.random.RandomState(123)
        tmpl = rng.randint(0, 256, (40, 58, 3), dtype=np.uint8)
        unicode_uid = '測試玩家_中文帳號'
        with tempfile.TemporaryDirectory() as tmp_log, tempfile.TemporaryDirectory() as tmp_assets:
            with (
                mock.patch.object(engine_mod, 'LOG_DIR', tmp_log),
                mock.patch.object(engine_mod, 'ASSETS_DIR', tmp_assets),
            ):
                e = BotEngine(
                    RecoverDriver(),
                    cycle_interval=0.1,
                    logger=self.logger,
                    user_id=unicode_uid,
                )
                e.set_squad_template(2, tmpl)
                saved_path = e._squad_template_path(2)
                self.assertIn(unicode_uid, saved_path)
                self.assertTrue(os.path.isfile(saved_path))
                self.assertGreater(os.path.getsize(saved_path), 0)

                e_reload = BotEngine(
                    RecoverDriver(),
                    cycle_interval=0.1,
                    logger=self.logger,
                    user_id=unicode_uid,
                )
                self.assertIn(2, e_reload._squad_templates)
                self.assertTrue(np.array_equal(e_reload._squad_templates[2], tmpl))

    def test_rally_preference_fine_grained_config_merge_preserves_enable_zb(self):
        import copy
        import json
        from unittest import mock

        path = os.path.join(self._tmp.name, 'settings_rally_merge.json')

        cfg_v1 = [{
            'user_id': 'merge_u',
            'rally_preference': [
                {
                    'name': 'DE',
                    'enabled': False,
                    'level': [30, 30],
                    'squads': [2, 3],
                    'whitelist': [],
                },
                {
                    'name': 'DW',
                    'enabled': False,
                    'level': [220, 220],
                    'squads': [1],
                    'whitelist': ['LeadA'],
                },
                {
                    'name': 'ZB',
                    'enabled': False,
                    'level': 80,
                    'squads': [1],
                    'whitelist': ['LeadA'],
                    'any_squad_max_level': 65,
                    'any_squad_lead_levels': {
                        'Alice': 80,
                        'Bob': 75,
                        'RemovedAtRuntime': 70,
                    },
                },
            ],
        }]

        # 1. Start with cfg_v1 and make runtime changes (including /enable zb)
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v1):
            e1 = BotEngine(
                RecoverDriver(), cycle_interval=0.1, logger=self.logger,
                user_id='merge_u', settings_path=path,
            )
            e1.set_notifier(lambda _m: None)
            e1.enable_task('zb')
            e1.set_ZB_lead_level('Charlie', 85)          # runtime-only lead added
            e1.set_ZB_lead_level('Bob', 82)              # runtime edit on existing lead
            e1.set_ZB_lead_level('RemovedAtRuntime', 0)  # runtime removal of config lead
            e1.set_DE_preference(False, 25, 30)          # runtime DE level edit

        # 2. Edit config.py: add Dave, remove Alice in ZB any_squad_lead_levels,
        #    while leaving ZB.enabled=False and DE.level=[30, 30].
        cfg_v2 = copy.deepcopy(cfg_v1)
        zb_cfg_v2 = [p for p in cfg_v2[0]['rally_preference'] if p['name'] == 'ZB'][0]
        del zb_cfg_v2['any_squad_lead_levels']['Alice']
        zb_cfg_v2['any_squad_lead_levels']['Dave'] = 75

        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v2):
            e2 = BotEngine(
                RecoverDriver(), cycle_interval=0.1, logger=self.logger,
                user_id='merge_u', settings_path=path,
            )
            e2.set_notifier(lambda _m: None)

        by_name = {p['name']: p for p in e2._rally_preference}
        self.assertTrue(by_name['ZB']['enabled'])
        self.assertIn('rally', e2.enabled_tasks)
        self.assertNotIn('gather', e2.enabled_tasks)
        self.assertEqual(
            by_name['ZB']['any_squad_lead_levels'],
            {'Bob': 82, 'Charlie': 85, 'Dave': 75},
        )
        self.assertEqual(by_name['DE']['level'], [25, 30])
        self.assertFalse(by_name['DE']['enabled'])

        # Baseline on disk must be refreshed to cfg_v2
        with open(path, encoding='utf-8') as f:
            saved = json.load(f)
        saved_zb_base = [p for p in saved['config_baseline']['rally_preference'] if p['name'] == 'ZB'][0]
        self.assertNotIn('Alice', saved_zb_base['any_squad_lead_levels'])
        self.assertEqual(saved_zb_base['any_squad_lead_levels']['Dave'], 75)

        # 3. Edit config.py again: change DE.level, ZB.whitelist, add DS, remove DW,
        #    and update Bob's lead level in config.py (75 -> 90).
        cfg_v3 = copy.deepcopy(cfg_v2)
        prefs_v3 = [p for p in cfg_v3[0]['rally_preference'] if p['name'] != 'DW']
        for p in prefs_v3:
            if p['name'] == 'DE':
                p['level'] = [28, 30]
            elif p['name'] == 'ZB':
                p['whitelist'] = ['LeadA', 'LeadB']
                p['any_squad_lead_levels']['Bob'] = 90
        prefs_v3.append({
            'name': 'DS',
            'enabled': False,
            'level': [30, 30],
            'squads': [2, 3],
            'whitelist': [],
        })
        cfg_v3[0]['rally_preference'] = prefs_v3

        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v3):
            e3 = BotEngine(
                RecoverDriver(), cycle_interval=0.1, logger=self.logger,
                user_id='merge_u', settings_path=path,
            )

        by_name3 = {p['name']: p for p in e3._rally_preference}
        self.assertTrue(by_name3['ZB']['enabled'])
        self.assertEqual(by_name3['ZB']['whitelist'], ['LeadA', 'LeadB'])
        self.assertEqual(
            by_name3['ZB']['any_squad_lead_levels'],
            {'Bob': 90, 'Charlie': 85, 'Dave': 75},
        )
        self.assertEqual(by_name3['DE']['level'], [28, 30])
        self.assertIn('DS', by_name3)
        self.assertNotIn('DW', by_name3)

        # 4. Reordering rally_preference entries in config.py keeps runtime settings & refreshes baseline
        cfg_v4 = copy.deepcopy(cfg_v3)
        cfg_v4[0]['rally_preference'] = list(reversed(cfg_v4[0]['rally_preference']))
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v4):
            e4 = BotEngine(
                RecoverDriver(), cycle_interval=0.1, logger=self.logger,
                user_id='merge_u', settings_path=path,
            )
        by_name4 = {p['name']: p for p in e4._rally_preference}
        self.assertTrue(by_name4['ZB']['enabled'])
        with open(path, encoding='utf-8') as f:
            saved4 = json.load(f)
        self.assertEqual(
            [p['name'] for p in saved4['config_baseline']['rally_preference']],
            [p['name'] for p in cfg_v4[0]['rally_preference']],
        )

    def test_rally_preference_merge_preserves_runtime_only_subtask(self):
        from unittest import mock

        path = os.path.join(self._tmp.name, 'settings_rally_rt_only.json')
        cfg_v1 = [{'user_id': 'rt_only_u', 'rally_preference': []}]
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v1):
            e1 = BotEngine(
                RecoverDriver(), cycle_interval=0.1, logger=self.logger,
                user_id='rt_only_u', settings_path=path,
            )
            e1.set_notifier(lambda _m: None)
            e1.enable_task('zb')

        # Adding DE in config.py must not drop runtime-created ZB
        cfg_v2 = [{
            'user_id': 'rt_only_u',
            'rally_preference': [{'name': 'DE', 'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'whitelist': []}],
        }]
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v2):
            e2 = BotEngine(
                RecoverDriver(), cycle_interval=0.1, logger=self.logger,
                user_id='rt_only_u', settings_path=path,
            )
        by_name = {p['name']: p for p in e2._rally_preference}
        self.assertIn('ZB', by_name)
        self.assertTrue(by_name['ZB']['enabled'])
        self.assertIn('DE', by_name)
        self.assertFalse(by_name['DE']['enabled'])

    def test_stats_get_today_rally_count_thread_safe_and_rollover(self):
        from datetime import datetime
        from tasks.daily_tasks import MonsterType

        clock = {'now': datetime(2026, 12, 23, 12, 0, 0)}
        e = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger)
        e._now_fn = lambda: clock['now']
        e.stats._day_key = e.stats.game_day_key(clock['now'])

        e.stats.record_rally(MonsterType.DE)
        e.stats.record_rally('de')
        e.stats.record_rally(MonsterType.DS)
        e.stats.record_rally('DW')
        e.stats.record_rally('ZB')

        self.assertEqual(e.stats.get_today_rally_count('DE'), 2)
        self.assertEqual(e.stats.get_today_rally_count(MonsterType.DS), 1)
        self.assertEqual(e.stats.get_today_rally_count('dw'), 1)
        self.assertEqual(e.stats.get_today_rally_count('zb'), 1)
        self.assertEqual(e.stats.get_today_rally_count('UNKNOWN'), 0)
        self.assertEqual(e.stats.get_today_rally_count(None), 0)
        self.assertEqual(e._get_today_de_count(), 2)
        self.assertEqual(e._get_today_ds_count(), 1)

        # Rollover at next day 11:00 resets today counts atomically inside get_today_rally_count
        clock['now'] = datetime(2026, 12, 24, 11, 0, 0)
        self.assertEqual(e._get_today_de_count(), 0)
        self.assertEqual(e._get_today_ds_count(), 0)

    def test_tap_maintenance_confirm_uses_find_any_keyword_center_single_pass_and_fallback(self):
        drv = RecoverDriver()
        e = BotEngine(drv, cycle_interval=0.1, logger=self.logger)
        screen = np.zeros((1600, 900, 3), dtype=np.uint8)

        # 1. Single-pass find_any_keyword_center hit -> 1 OCR call, get_text_position never called
        class SinglePassOCR:
            def __init__(self, result):
                self.result = result
                self.find_any_calls = []
                self.get_pos_calls = 0

            def find_any_keyword_center(self, image, keywords, scan_area=None, case_sensitive=False, min_score=0.0):
                self.find_any_calls.append((tuple(keywords), scan_area, case_sensitive))
                return self.result

            def get_text_position(self, *args, **kwargs):
                self.get_pos_calls += 1
                return [100, 100, 200, 200]

        ocr_hit = SinglePassOCR((430, 955))
        e.ocr_engine = ocr_hit
        pos = e._tap_maintenance_confirm(screen)
        self.assertEqual(pos, (430, 955))
        self.assertEqual(len(ocr_hit.find_any_calls), 1)
        self.assertEqual(
            ocr_hit.find_any_calls[0],
            (BotEngine.MAINTENANCE_CONFIRM_KEYWORDS, BotEngine.MAINTENANCE_CONFIRM_SCAN_AREA, False),
        )
        self.assertEqual(ocr_hit.get_pos_calls, 0)

        # 2. Single-pass find_any_keyword_center miss -> falls straight to fallback pos (no 6-pass get_text_position)
        ocr_miss = SinglePassOCR(None)
        e.ocr_engine = ocr_miss
        pos_miss = e._tap_maintenance_confirm(screen)
        self.assertEqual(pos_miss, BotEngine.MAINTENANCE_CONFIRM_FALLBACK_POS)
        self.assertEqual(len(ocr_miss.find_any_calls), 1)
        self.assertEqual(ocr_miss.get_pos_calls, 0)

        # 3. Legacy 3-arg get_text_position stub (no find_any_keyword_center) -> integer // 2 midpoint
        class Legacy3ArgOCR:
            def get_text_position(self, image, target_text, scan_area=None):
                if target_text == '确定':
                    return (401, 941, 480, 980)
                return None

        e.ocr_engine = Legacy3ArgOCR()
        pos_legacy = e._tap_maintenance_confirm(screen)
        self.assertEqual(pos_legacy, ((401 + 480) // 2, (941 + 980) // 2))

    def test_same_frame_logout_maintenance_ocr_sharing_respects_overrides_and_template(self):
        # 1. Subclass overriding _detect_logout (StuckEngine) does NOT share OCR with _detect_maintenance
        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        se = StuckEngine(RecoverDriver(frames=[frame]), logout=False, logger=self.logger, recover_mode='full')
        se.ocr_engine = FakeOCRTexts([['伺服器維護更新中']])
        is_lo, shared = se._check_logout_and_center_ocr(frame)
        self.assertFalse(is_lo)
        self.assertIsNone(shared)
        self.assertEqual(se.ocr_engine.calls, 0)
        self.assertTrue(se._check_maintenance(frame, ocr_texts=shared))
        self.assertEqual(se.ocr_engine.calls, 1)

        # 2. Standard BotEngine shares single OCR pass when logout template misses
        e = BotEngine(RecoverDriver(frames=[frame]), cycle_interval=0.1, logger=self.logger, recover_mode='full')
        e.ocr_engine = FakeOCRTexts([['系統維護中']])
        is_lo2, shared2 = e._check_logout_and_center_ocr(frame)
        self.assertFalse(is_lo2)
        self.assertEqual(shared2, ['系統維護中'])
        self.assertEqual(e.ocr_engine.calls, 1)
        self.assertTrue(e._check_maintenance(frame, ocr_texts=shared2))
        self.assertEqual(e.ocr_engine.calls, 1)  # zero extra OCR calls!

        # 3. When logout_notification.png template matches, returns logout immediately with 0 OCR calls
        e.matcher = type('LogoutTmplMatcher', (), {
            'find_template': lambda self, scr, path, **kw: (450, 800) if os.path.basename(path) == 'logout_notification.png' else None,
        })()
        e.ocr_engine = FakeOCRTexts([['系統維護中']])
        is_lo3, shared3 = e._check_logout_and_center_ocr(frame)
        self.assertTrue(is_lo3)
        self.assertIsNone(shared3)
        self.assertEqual(e.ocr_engine.calls, 0)

    def test_cycle_tasks_frame_cache_reuses_invalidates_and_never_leaks_across_cycles(self):
        from datetime import datetime
        from unittest import mock

        reused_frame = np.full((1600, 900, 3), 75, dtype=np.uint8)
        drv = RecoverDriver(frames=[reused_frame])
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            user_id='frame_cache_u', enabled_tasks={'gather'},
            gather_squads=[2, 3, 4], gather_levels=[10, 9, 8, 7],
            pause_gather_sat=False, daily_gather_recall=True,
            daily_dw_enabled=False, daily_de_enabled=False,
        )
        e.set_monday_gather(True)
        e._sleep = lambda _s: None
        e.set_notifier(lambda _m: None)
        e.stop_event.clear()
        engine_mod.GameLaunchTask = make_task_class(True)
        engine_mod.ExitStuckStateTask = make_task_class(True)

        t2 = np.random.RandomState(202).randint(0, 256, (40, 58, 3), dtype=np.uint8)
        e.set_squad_template(2, t2)

        match_log = []
        state_flags = {'base': True, 'search': True, 'sidebar_text': '採集中 00:30:00', 'sidebar_rem': 1800}

        class SpyCustomMatcher:
            def find_template(self, scr, path, threshold=0.82, scan_area=None):
                # Custom non-TemplateMatcher stub MUST always receive 3-channel BGR screen!
                assert scr.ndim == 3 and scr.shape[2] == 3, f'expected BGR, got shape={scr.shape}'
                name = os.path.basename(path)
                match_log.append(name)
                if name == 'base_btn.png' and state_flags['base']:
                    return (800, 1450)
                if name == 'search_btn.png' and state_flags['search']:
                    return (65, 1245)
                return None

            def find_template_img(self, scr, tmpl, threshold=0.80, scan_area=None):
                assert scr.ndim == 3 and scr.shape[2] == 3, f'expected BGR, got shape={scr.shape}'
                if np.array_equal(tmpl, t2):
                    return (58, 440)
                return None

        e.matcher = SpyCustomMatcher()
        sidebar_calls = []

        def fake_sidebar(scr, pos, ocr):
            sidebar_calls.append(pos)
            return (state_flags['sidebar_text'], state_flags['sidebar_rem'])

        # 1. Single frame: _update_squad_state + _run_monday_gather_check (phase1_prep) + normal gather
        #    When MondayGatherTask.run() returns False, frame cache MUST invalidate before normal gather's search_btn check!
        mg_runs = []

        class FailingMondayGather:
            def __init__(self, *a, **kw):
                pass
            def set_notifier(self, _cb): pass
            def set_photo_notifier(self, _cb): pass
            def set_image_notifier(self, _cb): pass
            def set_kill_event(self, _ev): pass
            def run(self):
                mg_runs.append(True)
                # Simulate UI navigated off World Map during failed MondayGatherTask
                state_flags['search'] = False
                return False

        gather_runs = []

        class SpyGather:
            def run(self):
                gather_runs.append(True)
                return True

        e._task_instances['gather'] = SpyGather()
        # Sunday 23:30 -> phase1_prep (target Mon 11:00); Squad 2 gathering rem=1800s finishes before Mon 11:00
        e._now_fn = lambda: datetime(2026, 12, 20, 23, 30, 0)
        with (
            mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', side_effect=fake_sidebar),
            mock.patch.object(engine_mod, 'MondayGatherTask', FailingMondayGather),
        ):
            e._cycle_tasks()

        # Sidebar OCR for Squad 2 (58, 440) was computed in _update_squad_state and REUSED in _run_monday_gather_check!
        self.assertEqual(sidebar_calls, [(58, 440)])
        self.assertEqual(len(mg_runs), 1)
        # Because MondayGatherTask.run() returned False and invalidated frame_cache, normal gather re-checked search_btn
        # (now False!) and did NOT run gather on stale cached search_btn!
        self.assertEqual(match_log.count('search_btn.png'), 2)
        self.assertEqual(gather_runs, [])

        # 2. Next cycle reusing the EXACT SAME np.ndarray object: cache must NOT leak across cycles
        match_log.clear()
        sidebar_calls.clear()
        e._monday_gather_cooldown_until = 0.0
        state_flags['search'] = True
        state_flags['sidebar_text'] = '返回 00:01:00'
        state_flags['sidebar_rem'] = 60
        e._pending_squad_confirm = True  # triggers base_btn check twice in same frame -> cached to 1!
        e._squad_ocr_checked_at[2] = 0.0  # force re-OCR in _update_squad_state
        e._task_instances['learn_squads'] = make_task_class(True)(drv)

        # On same frame before learn_squads: base_btn checked for on_home_view AND _pending_squad_confirm -> only 1 call!
        with mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', side_effect=fake_sidebar):
            e._cycle_tasks()
        self.assertEqual(match_log.count('base_btn.png'), 1)
        self.assertEqual(e.squad_states[2], engine_mod.TeamState.RETURNING)

    def test_update_squad_state_lock_split_epoch_guard_and_dead_recovery(self):
        from unittest import mock
        from core.engine import TeamState

        frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
        e = BotEngine(RecoverDriver(frames=[frame]), cycle_interval=0.1, logger=self.logger)
        t1 = np.random.RandomState(101).randint(0, 256, (40, 58, 3), dtype=np.uint8)
        t2 = np.random.RandomState(202).randint(0, 256, (40, 58, 3), dtype=np.uint8)
        e.set_squad_template(1, t1)
        e.set_squad_template(2, t2)
        e.matcher = type('TwoSquadMatcher', (), {
            'find_template_img': lambda self, scr, tmpl, **kw: (
                (58, 420) if np.array_equal(tmpl, t1) else ((58, 520) if np.array_equal(tmpl, t2) else None)
            ),
            'find_template': lambda self, *a, **kw: None,
        })()

        entered_ocr = threading.Event()
        release_ocr = threading.Event()
        lock_free_during_ocr = []

        def slow_sidebar_ocr(scr, pos, ocr_engine):
            if pos == (58, 520):
                # Prove _squad_lock is NOT held during OCR!
                entered_ocr.set()
                release_ocr.wait(timeout=5.0)
                return ('採集中 02:00:00', 7200)
            return ('行軍 00:01:00', 60)

        with mock.patch.object(engine_mod, 'read_sidebar_status_and_remaining', side_effect=slow_sidebar_ocr):
            scan_thread = threading.Thread(target=e._update_squad_state, args=(frame, True))
            scan_thread.start()
            self.assertTrue(entered_ocr.wait(timeout=5.0))

            # Concurrent reader & dispatch writer must NOT block while OCR is running
            acquired = e._squad_lock.acquire(blocking=False)
            lock_free_during_ocr.append(acquired)
            if acquired:
                # Simulate concurrent gather dispatch updating Squad 2 and bumping its epoch
                e.squad_states[2] = TeamState.MOVING
                e.squad_status_details[2] = 'dispatched'
                e._squad_state_epoch[2] += 1
                e._squad_lock.release()

            # format_squads(refresh=False) and _eligible_rally_check() also run freely
            self.assertIn('Squad 2', e.format_squads(refresh=False))
            e._eligible_rally_check()

            release_ocr.set()
            scan_thread.join(timeout=5.0)

        self.assertEqual(lock_free_during_ocr, [True])
        self.assertFalse(scan_thread.is_alive())
        # Squad 2 epoch changed mid-scan -> stale scan commit MUST NOT clobber MOVING!
        self.assertEqual(e.squad_states[2], TeamState.MOVING)
        self.assertEqual(e.squad_status_details[2], 'dispatched')
        # Squad 1 epoch did NOT change -> committed cleanly!
        self.assertEqual(e.squad_states[1], TeamState.MOVING)
        self.assertIn('行軍', e.squad_status_details[1])

        # Verify DEAD -> IDLE 2-miss recovery semantics preserved under split lock
        e.squad_states[1] = TeamState.DEAD
        e._squad_miss_counts[1] = 0
        e.matcher = type('MissAllMatcher', (), {
            'find_template_img': lambda self, *a, **kw: None,
            'find_template': lambda self, *a, **kw: None,
        })()
        e._update_squad_state(frame)
        self.assertEqual(e.squad_states[1], TeamState.DEAD)
        self.assertEqual(e._squad_miss_counts[1], 1)
        e._update_squad_state(frame)
        self.assertEqual(e.squad_states[1], TeamState.IDLE)
        self.assertEqual(e._squad_miss_counts[1], 0)


class TestUnifiedTasksConfigSchema(EngineTestCase):
    """Wave 7: Unified per-task `tasks` schema, v3 3-way merge, and gather/rally arbitration."""

    def test_normalize_unified_tasks_schema_and_shorthands(self):
        acc = {
            'user_id': 'u_unified',
            'tasks': {
                'help': {'enabled': True},
                'dig': {'enabled': False, 'strategy': 'pre_tap'},
                'lucky_gift': False,
                'congratulations': True,
                'donate': {'enabled': False, 'daily_count': 12},
                'gather': {
                    'enabled': False,
                    'squads': [2, 3, 4],
                    'levels': [10, 9],
                    'monday_gather': True,
                    'pause_sat': False,
                    'daily_recall': False,
                },
                'rally': {
                    'de': {'enabled': False, 'level': [25, 30], 'squads': [2, 3], 'daily_auto': False, 'daily_target': 35, 'whitelist': []},
                    'ds': {'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'daily_target': 50, 'whitelist': []},
                    'dw': {'enabled': False, 'level': [210, 220], 'squads': [1], 'daily_auto': False, 'whitelist': ['Lead']},
                    'zb': {
                        'enabled': True,
                        'level': 80,
                        'squads': [1],
                        'any_squad_max_level': 65,
                        'any_squad_lead_levels': {'Alice': 85},
                        'whitelist': ['VIP'],
                    },
                },
            },
        }
        norm = engine_mod.normalize_account_tasks_config(acc)
        self.assertTrue(norm['uses_unified_tasks'])
        self.assertEqual(norm['enabled_tasks'], {'help', 'congratulations', 'rally'})
        self.assertEqual(norm['dig_strategy'], 'pre_tap')
        self.assertFalse(norm['daily_alliance_donate'])
        self.assertEqual(norm['daily_alliance_donate_count'], 12)
        self.assertEqual(norm['gather_squads'], [2, 3, 4])
        self.assertEqual(norm['gather_levels'], [10, 9])
        self.assertTrue(norm['monday_gather'])
        self.assertFalse(norm['pause_gather_sat'])
        self.assertFalse(norm['daily_gather_recall'])
        self.assertFalse(norm['daily_de_enabled'])
        self.assertEqual(norm['daily_de_target'], 35)
        self.assertEqual(norm['daily_ds_target'], 50)
        self.assertFalse(norm['daily_dw_enabled'])
        by_name = {p['name']: p for p in norm['rally_preference']}
        self.assertEqual(set(by_name.keys()), {'DE', 'DS', 'DW', 'ZB'})
        self.assertTrue(by_name['ZB']['enabled'])
        self.assertEqual(by_name['ZB']['any_squad_lead_levels'], {'Alice': 85})

        # Gather level ranges: [min, max], [max, min], 'level' alias, and min_level/max_level
        for gather_cfg, expected in (
            ({'levels': [6, 12]}, [12, 11, 10, 9, 8, 7, 6]),
            ({'levels': [12, 6]}, [12, 11, 10, 9, 8, 7, 6]),
            ({'level': [1, 12]}, list(range(12, 0, -1))),
            ({'min_level': 8, 'max_level': 11}, [11, 10, 9, 8]),
            ({'levels': '7-10'}, [10, 9, 8, 7]),
            ({'levels': 12}, [12]),
        ):
            norm_g = engine_mod.normalize_account_tasks_config({'tasks': {'gather': gather_cfg}})
            self.assertEqual(norm_g['gather_levels'], expected, gather_cfg)

    def test_normalize_rally_bool_shorthand_and_enabled_false_guard(self):
        norm_bool = engine_mod.normalize_account_tasks_config({
            'tasks': {
                'gather': {'enabled': False},
                'rally': {'zb': True, 'de': False},
            },
        })
        by_name = {p['name']: p for p in norm_bool['rally_preference']}
        self.assertIn('ZB', by_name)
        self.assertTrue(by_name['ZB']['enabled'])
        self.assertEqual(by_name['ZB']['level'], 70)
        self.assertEqual(by_name['ZB']['squads'], [1])
        self.assertIn('rally', norm_bool['enabled_tasks'])

        # Accidental top-level 'enabled': False inside tasks['rally'] must not create an 'ENABLED' monster
        norm_guard = engine_mod.normalize_account_tasks_config({
            'tasks': {
                'gather': {'enabled': False},
                'rally': {'enabled': False, 'ZB': {'enabled': True, 'level': 80}},
            },
        })
        names = [p['name'] for p in norm_guard['rally_preference']]
        self.assertNotIn('ENABLED', names)
        self.assertFalse(norm_guard['rally_preference'][0]['enabled'])
        self.assertNotIn('rally', norm_guard['enabled_tasks'])

    def test_normalize_mixed_config_prefers_unified_tasks_over_legacy(self):
        acc = {
            'user_id': 'u_mixed',
            'enabled_tasks': ['help', 'gather'],
            'dig_strategy': 'check_and_tap',
            'daily_alliance_donate': True,
            'daily_alliance_donate_count': 5,
            'gather_preference': {'squads': [2], 'levels': [10], 'pause_sat': True},
            'tasks': {
                'help': {'enabled': False},
                'dig': {'enabled': True, 'strategy': 'pre_tap'},
                'donate': {'enabled': False, 'daily_count': 15},
                'gather': {'enabled': False, 'squads': [2, 3, 4], 'pause_sat': False},
                'rally': {'ZB': {'enabled': True, 'level': 75, 'squads': [1], 'whitelist': []}},
            },
        }
        norm = engine_mod.normalize_account_tasks_config(acc)
        self.assertNotIn('help', norm['enabled_tasks'])
        self.assertIn('dig', norm['enabled_tasks'])
        self.assertIn('rally', norm['enabled_tasks'])
        self.assertNotIn('gather', norm['enabled_tasks'])
        self.assertEqual(norm['dig_strategy'], 'pre_tap')
        self.assertFalse(norm['daily_alliance_donate'])
        self.assertEqual(norm['daily_alliance_donate_count'], 15)
        self.assertEqual(norm['gather_squads'], [2, 3, 4])
        self.assertFalse(norm['pause_gather_sat'])

    def test_engine_startup_with_unified_tasks_and_initial_reconciliation(self):
        from unittest import mock

        # 1. Both gather and ZB enabled on fresh start -> rally wins, gather disabled
        cfg_both = [{
            'user_id': 'u_both',
            'tasks': {
                'help': {'enabled': True},
                'dig': {'enabled': True, 'strategy': 'pre_tap'},
                'lucky_gift': {'enabled': False},
                'congratulations': {'enabled': True},
                'donate': {'enabled': True, 'daily_count': 9},
                'gather': {'enabled': True, 'squads': [2, 3, 4], 'levels': [10, 9]},
                'rally': {'ZB': {'enabled': True, 'level': 80, 'squads': [1], 'whitelist': []}},
            },
        }]
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_both):
            e_both = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_both')
        self.assertEqual(e_both.enabled_tasks, {'help', 'dig', 'congratulations', 'rally'})
        self.assertEqual(e_both._dig_strategy, 'pre_tap')
        self.assertEqual(e_both._daily_alliance_donate_count, 9)

        # 2. Both gather and rally disabled -> both remain off
        cfg_none = [{
            'user_id': 'u_none',
            'tasks': {
                'help': {'enabled': True},
                'dig': {'enabled': False},
                'lucky_gift': {'enabled': False},
                'congratulations': {'enabled': False},
                'gather': {'enabled': False},
                'rally': {'ZB': {'enabled': False, 'level': 80, 'squads': [1], 'whitelist': []}},
            },
        }]
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_none):
            e_none = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_none')
        self.assertEqual(e_none.enabled_tasks, {'help'})

    def test_v3_per_task_three_way_merge_and_gather_rally_arbitration(self):
        import copy
        import json
        from unittest import mock

        path = os.path.join(self._tmp.name, 'settings_v3_merge.json')
        cfg_v1 = [{
            'user_id': 'u_v3',
            'tasks': {
                'help': {'enabled': True},
                'dig': {'enabled': True, 'strategy': 'pre_tap'},
                'lucky_gift': {'enabled': True},
                'congratulations': {'enabled': True},
                'donate': {'enabled': True, 'daily_count': 10},
                'gather': {'enabled': False, 'squads': [2, 3, 4], 'levels': [10, 9, 8, 7]},
                'rally': {
                    'DE': {'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'whitelist': []},
                    'ZB': {'enabled': True, 'level': 80, 'squads': [1], 'whitelist': [], 'any_squad_max_level': 65},
                },
            },
        }]

        # 1. Start with cfg_v1, then at runtime: /disable help and /enable gather
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v1):
            e1 = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_v3', settings_path=path)
            e1.set_notifier(lambda _m: None)
            e1.disable_task('help')
            e1.enable_task('gather')

        with open(path, encoding='utf-8') as f:
            saved1 = json.load(f)
        self.assertEqual(saved1['version'], 3)

        # 2. Edit config.py: disable ONLY dig (and change donate.daily_count 10 -> 15).
        #    Runtime /disable help and /enable gather MUST stay intact!
        cfg_v2 = copy.deepcopy(cfg_v1)
        cfg_v2[0]['tasks']['dig']['enabled'] = False
        cfg_v2[0]['tasks']['donate']['daily_count'] = 15
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v2):
            e2 = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_v3', settings_path=path)
            e2.set_notifier(lambda _m: None)
        self.assertNotIn('dig', e2.enabled_tasks)
        self.assertNotIn('help', e2.enabled_tasks)
        self.assertIn('gather', e2.enabled_tasks)
        self.assertNotIn('rally', e2.enabled_tasks)
        self.assertEqual(e2._daily_alliance_donate_count, 15)

        # 3. Edit config.py: flip ONLY rally.DE.enabled False -> True (leaving gather.enabled=False).
        #    Rally wins arbitration: activates rally, disables runtime gather!
        cfg_v3 = copy.deepcopy(cfg_v2)
        cfg_v3[0]['tasks']['rally']['DE']['enabled'] = True
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v3):
            e3 = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_v3', settings_path=path)
            e3.set_notifier(lambda _m: None)
        self.assertIn('rally', e3.enabled_tasks)
        self.assertNotIn('gather', e3.enabled_tasks)
        by_name3 = {p['name']: p for p in e3._rally_preference}
        self.assertTrue(by_name3['DE']['enabled'])
        self.assertFalse(by_name3['ZB']['enabled'])  # runtime gather had turned ZB off; ZB.enabled unchanged in config

        # 4. Edit config.py: flip ONLY gather.enabled False -> True (forgetting to turn DE off).
        #    Gather wins arbitration: activates gather, turns off rally & all rally sub-tasks!
        cfg_v4 = copy.deepcopy(cfg_v3)
        cfg_v4[0]['tasks']['gather']['enabled'] = True
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v4):
            e4 = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_v3', settings_path=path)
            e4.set_notifier(lambda _m: None)
        self.assertIn('gather', e4.enabled_tasks)
        self.assertNotIn('rally', e4.enabled_tasks)
        self.assertTrue(all(not p['enabled'] for p in e4._rally_preference))

        # 5. Edit config.py: flip rally.ZB.enabled True -> False (no sub-task enabled), then flip BOTH
        #    gather.enabled (False -> True) and rally.DE.enabled (False -> True) simultaneously -> rally wins tie!
        cfg_v5 = copy.deepcopy(cfg_v4)
        cfg_v5[0]['tasks']['gather']['enabled'] = False
        cfg_v5[0]['tasks']['rally']['DE']['enabled'] = False
        cfg_v5[0]['tasks']['rally']['ZB']['enabled'] = False
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v5):
            e5 = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_v3', settings_path=path)
        self.assertNotIn('gather', e5.enabled_tasks)
        self.assertNotIn('rally', e5.enabled_tasks)

        cfg_v6 = copy.deepcopy(cfg_v5)
        cfg_v6[0]['tasks']['gather']['enabled'] = True
        cfg_v6[0]['tasks']['rally']['DE']['enabled'] = True
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v6):
            e6 = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_v3', settings_path=path)
        self.assertIn('rally', e6.enabled_tasks)
        self.assertNotIn('gather', e6.enabled_tasks)
        by_name6 = {p['name']: p for p in e6._rally_preference}
        self.assertTrue(by_name6['DE']['enabled'])

    def test_v3_disabling_one_rally_subtask_in_config_preserves_other_runtime_subtask(self):
        import copy
        from unittest import mock

        path = os.path.join(self._tmp.name, 'settings_v3_partial_rally.json')
        cfg_v1 = [{
            'user_id': 'u_part',
            'tasks': {
                'gather': {'enabled': False},
                'rally': {
                    'DE': {'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'whitelist': []},
                    'ZB': {'enabled': True, 'level': 80, 'squads': [1], 'whitelist': []},
                },
            },
        }]
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v1):
            e1 = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_part', settings_path=path)
            e1.set_notifier(lambda _m: None)
            e1.enable_task('de')  # runtime now has both DE=True and ZB=True

        # Disable ONLY ZB in config.py -> runtime DE must remain enabled AND 'rally' stays active
        cfg_v2 = copy.deepcopy(cfg_v1)
        cfg_v2[0]['tasks']['rally']['ZB']['enabled'] = False
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v2):
            e2 = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_part', settings_path=path)
            e2.set_notifier(lambda _m: None)
        by_name2 = {p['name']: p for p in e2._rally_preference}
        self.assertFalse(by_name2['ZB']['enabled'])
        self.assertTrue(by_name2['DE']['enabled'])
        self.assertIn('rally', e2.enabled_tasks)

        # Now if runtime only has ZB=True and config disables ZB -> 'rally' is discarded cleanly
        e2.disable_task('de')
        e2.enable_task('zb')
        cfg_v3 = copy.deepcopy(cfg_v1)
        cfg_v3[0]['tasks']['rally']['ZB']['enabled'] = True
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v3):
            BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_part', settings_path=path)
        cfg_v4 = copy.deepcopy(cfg_v3)
        cfg_v4[0]['tasks']['rally']['ZB']['enabled'] = False
        with mock.patch.object(engine_mod, 'ACCOUNTS', cfg_v4):
            e4 = BotEngine(RecoverDriver(), cycle_interval=0.1, logger=self.logger, user_id='u_part', settings_path=path)
        self.assertNotIn('rally', e4.enabled_tasks)
        self.assertTrue(all(not p['enabled'] for p in e4._rally_preference))

    def test_v2_to_v3_lossless_migration_when_config_switches_to_unified_tasks(self):
        import json
        from unittest import mock

        path = os.path.join(self._tmp.name, 'settings_v2_to_v3.json')
        legacy_cfg = [{
            'user_id': 'u_mig',
            'cycle_interval': 3.0,
            'enabled_tasks': ['help', 'dig', 'lucky_gift', 'rally', 'congratulations'],
            'dig_strategy': 'pre_tap',
            'recover': 'full',
            'daily_alliance_donate_count': 10,
            'gather_preference': {
                'squads': [2, 3, 4],
                'levels': [10, 9, 8, 7],
                'monday_gather': True,
                'pause_sat': True,
                'daily_recall': True,
            },
            'rally_preference': [
                {'name': 'DE', 'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'daily_auto': True, 'daily_target': 40, 'whitelist': []},
                {'name': 'DS', 'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'whitelist': []},
                {'name': 'ZB', 'enabled': True, 'level': 80, 'squads': [1], 'whitelist': ['VIP'], 'any_squad_max_level': 65, 'any_squad_lead_levels': {'Alice': 85}},
            ],
        }]

        # Simulate pre-existing v2 settings file with runtime /enable de, /enable ds, daily_de_target=25, daily_ds_target=150
        v2_baseline = {
            'enabled_tasks': ['congratulations', 'dig', 'help', 'lucky_gift', 'rally'],
            'rally_preference': legacy_cfg[0]['rally_preference'],
            'dig_strategy': 'pre_tap',
            'recover_mode': 'full',
            'cycle_interval': 3.0,
            'gather_squads': [2, 3, 4],
            'gather_levels': [10, 9, 8, 7],
            'monday_gather': True,
            'pause_gather_sat': True,
            'daily_gather_recall': True,
            'daily_dw_enabled': True,
            'daily_de_enabled': True,
            'daily_de_target': 40,
            'daily_ds_target': 0,
            'daily_alliance_donate': True,
        }
        v2_runtime = dict(v2_baseline)
        v2_runtime['version'] = 2
        v2_runtime['daily_de_target'] = 25
        v2_runtime['daily_ds_target'] = 150
        v2_runtime['rally_preference'] = [
            {'name': 'DE', 'enabled': True, 'level': [30, 30], 'squads': [2, 3], 'daily_auto': True, 'daily_target': 40, 'whitelist': []},
            {'name': 'DS', 'enabled': True, 'level': [30, 30], 'squads': [2, 3], 'whitelist': []},
            {'name': 'ZB', 'enabled': True, 'level': 80, 'squads': [1], 'whitelist': ['VIP'], 'any_squad_max_level': 65, 'any_squad_lead_levels': {'Alice': 85}},
        ]
        v2_runtime['config_baseline'] = v2_baseline
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(v2_runtime, f, ensure_ascii=False, indent=2)

        # Now user migrates config.py to logically identical unified 'tasks' schema
        unified_cfg = [{
            'user_id': 'u_mig',
            'cycle_interval': 3.0,
            'recover': 'full',
            'tasks': {
                'help': {'enabled': True},
                'dig': {'enabled': True, 'strategy': 'pre_tap'},
                'lucky_gift': {'enabled': True},
                'congratulations': {'enabled': True},
                'donate': {'enabled': True, 'daily_count': 10},
                'gather': {
                    'enabled': False,
                    'squads': [2, 3, 4],
                    'levels': [10, 9, 8, 7],
                    'monday_gather': True,
                    'pause_sat': True,
                    'daily_recall': True,
                },
                'rally': {
                    'DE': {'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'daily_auto': True, 'daily_target': 40, 'whitelist': []},
                    'DS': {'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'whitelist': []},
                    'ZB': {'enabled': True, 'level': 80, 'squads': [1], 'whitelist': ['VIP'], 'any_squad_max_level': 65, 'any_squad_lead_levels': {'Alice': 85}},
                },
            },
        }]
        with mock.patch.object(engine_mod, 'ACCOUNTS', unified_cfg):
            e = BotEngine(RecoverDriver(), cycle_interval=3.0, logger=self.logger, user_id='u_mig', settings_path=path)

        # Zero false overrides: all runtime Telegram settings preserved & file migrated to v3
        by_name = {p['name']: p for p in e._rally_preference}
        self.assertTrue(by_name['DE']['enabled'])
        self.assertTrue(by_name['DS']['enabled'])
        self.assertTrue(by_name['ZB']['enabled'])
        self.assertEqual(e._daily_de_target, 25)
        self.assertEqual(e._daily_ds_target, 150)
        self.assertEqual(e._daily_alliance_donate_count, 10)
        self.assertIn('rally', e.enabled_tasks)
        self.assertNotIn('gather', e.enabled_tasks)

        with open(path, encoding='utf-8') as f:
            upgraded = json.load(f)
        self.assertEqual(upgraded['version'], 3)

    def test_config_example_and_main_wiring_with_unified_tasks(self):
        import importlib.util
        from unittest import mock
        import main as main_mod

        example_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'config.example.py',
        )
        spec = importlib.util.spec_from_file_location('_cfg_example_wave7', example_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        main_acc = mod.ACCOUNTS[0]
        self.assertIn('tasks', main_acc)
        norm = engine_mod.normalize_account_tasks_config(main_acc)
        self.assertTrue(norm['uses_unified_tasks'])
        self.assertIn('gather', norm['enabled_tasks'])
        self.assertNotIn('rally', norm['enabled_tasks'])
        self.assertEqual(norm['dig_strategy'], 'check_and_tap')
        self.assertTrue(norm['daily_alliance_donate'])
        self.assertIsNone(norm['daily_alliance_donate_count'])

        # main.py must pass enabled_tasks=None when acc defines 'tasks' (even if legacy 'enabled_tasks' lingers)
        seen_kwargs = []

        class DummyEngine:
            def __init__(self, drv, **kwargs):
                seen_kwargs.append(kwargs)
                self.ocr_engine = type('O', (), {'_engine': lambda self: None})()
                self._thread = None

            def set_notifier(self, fn):
                pass

            def set_photo_notifier(self, fn):
                pass

            def set_image_notifier(self, fn):
                pass

            def start(self):
                pass

            def stop(self):
                pass

        class DummyController:
            def __init__(self, engines, drivers, auto_start=False):
                pass

            def run(self):
                return 0

        accounts = [
            {
                'user_id': 'u_new',
                'driver': 'mumu',
                'simulator_index': 0,
                'enabled_tasks': ['help'],  # lingering legacy key
                'tasks': {'help': {'enabled': False}, 'dig': {'enabled': True}},
            },
            {
                'user_id': 'u_old',
                'driver': 'mumu',
                'simulator_index': 1,
                'enabled_tasks': ['help', 'dig'],
            },
        ]
        with (
            mock.patch.object(main_mod, 'setup_file_logging'),
            mock.patch.object(main_mod, 'cleanup_old_files', return_value=0),
            mock.patch.object(main_mod, 'prune_activity_db', return_value=0),
            mock.patch.object(main_mod, 'ACCOUNTS', accounts),
            mock.patch.object(main_mod, 'build_driver', return_value=RecoverDriver()),
            mock.patch.object(main_mod, 'BotEngine', DummyEngine),
            mock.patch.object(main_mod, 'TELEGRAM_BOT_TOKEN', 'dummy-token'),
            mock.patch.object(main_mod, 'TelegramController', DummyController),
            mock.patch.object(main_mod, '_shutdown'),
        ):
            rc = main_mod.main([])
        self.assertEqual(rc, 0)
        self.assertEqual(len(seen_kwargs), 2)
        self.assertIsNone(seen_kwargs[0]['enabled_tasks'])
        self.assertEqual(seen_kwargs[1]['enabled_tasks'], ['help', 'dig'])


class TestMainShieldIntegration(EngineTestCase):
    def test_normalize_account_tasks_config_populates_shield_config(self):
        norm_default = engine_mod.normalize_account_tasks_config({
            'user_id': 'u_default',
            'driver': 'mumu',
            'simulator_index': 0,
        })
        self.assertIn('shield_config', norm_default)
        self.assertFalse(norm_default['shield_config']['enabled'])
        self.assertEqual(norm_default['shield_config']['priority'], [24])
        self.assertTrue(norm_default['shield_config']['overwrite_active'])
        self.assertFalse(norm_default['shield_config']['allow_diamond_buy'])
        self.assertEqual(norm_default['shield_config']['base_heart_pos'], (704, 550))

        norm_custom = engine_mod.normalize_account_tasks_config({
            'user_id': 'u_custom',
            'driver': 'mumu',
            'simulator_index': 0,
            'tasks': {
                'help': {'enabled': True},
                'shield': {
                    'enabled': True,
                    'priority': [72, 24, 12],
                    'allow_diamond_buy': True,
                    'overwrite_active': False,
                    'base_heart_pos': (710, 560),
                },
            },
        })
        sc = norm_custom['shield_config']
        self.assertTrue(sc['enabled'])
        self.assertEqual(sc['priority'], [72, 24, 12])
        self.assertEqual(sc['duration_hours'], 72)
        self.assertTrue(sc['allow_diamond_buy'])
        self.assertFalse(sc['overwrite_active'])
        self.assertEqual(sc['base_heart_pos'], (710, 560))

    def test_scheduled_saturday_1104_jst_runs_once_and_notifies_overwrite_vs_kept(self):
        from datetime import datetime
        from unittest import mock
        from tasks.shield_task import JST, ShieldStateStore

        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)

        class StaticDriver(FakeDriver):
            def screenshot(self):
                self.screenshots += 1
                return frame

        class ReadyMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                if os.path.basename(path) == 'base_btn.png':
                    return (100, 1500)
                return None

        orig_shield_cls = engine_mod.TASK_MAP['shield']
        try:
            # 1. overwrite_active=True -> activates & overwrites once per Saturday window
            shield_runs = []

            class OverwriteShieldTask:
                def __init__(self, **kwargs):
                    self.state_path = kwargs['state_path']

                def set_notifier(self, fn):
                    pass

                def set_photo_notifier(self, fn):
                    pass

                def set_image_notifier(self, fn):
                    pass

                def set_kill_event(self, ev):
                    pass

                def run(self, slot=None):
                    shield_runs.append(slot)
                    ShieldStateStore(self.state_path).mark_slot_completed(
                        slot['slot_key'], {'status': 'activated'}
                    )
                    return {
                        'status': 'activated',
                        'duration_hours': 24,
                        'active_shield_detected': True,
                        'overwrote_existing': True,
                        'kept_existing': False,
                        'bought_with_diamonds': False,
                        'owned_after': 3,
                    }

            engine_mod.TASK_MAP['shield'] = OverwriteShieldTask
            clock = {'now': datetime(2026, 12, 26, 11, 3, 0, tzinfo=JST)}
            e1 = BotEngine(
                StaticDriver(),
                cycle_interval=0.1,
                logger=self.logger,
                user_id='main_sh1',
                enabled_tasks={'help'},
                shield_config={'enabled': True, 'priority': [24, 12], 'overwrite_active': True},
                shield_state_path=os.path.join(self._tmp.name, 'sh_state_1.json'),
                settings_path=os.path.join(self._tmp.name, 'settings_sh1.json'),
            )
            msgs1 = []
            e1.set_notifier(msgs1.append)
            e1._now_fn = lambda: clock['now']
            e1.is_fresh_start = False
            e1._pending_world_nav = False
            e1._pending_squad_confirm = False
            e1.matcher = ReadyMatcher()

            with mock.patch.object(engine_mod, 'GameLaunchTask', lambda d: FakeResultTask(d, True)), \
                 mock.patch.object(engine_mod, 'ExitStuckStateTask', lambda d: FakeResultTask(d, True)):
                # 11:03 JST -> not due yet
                e1._cycle_tasks()
                self.assertEqual(len(shield_runs), 0)

                # 11:04 JST -> due, runs and notifies overwrite
                clock['now'] = datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST)
                e1._cycle_tasks()
                self.assertEqual(len(shield_runs), 1)
                self.assertEqual(shield_runs[0]['slot_key'], 'shield:2026-12-26')
                self.assertTrue(
                    any('Active shield detected — existing shield overwritten with 24h shield' in m for m in msgs1),
                    msgs1,
                )
                self.assertTrue(
                    any(r['event'] == 'shield' and 'overwrote_existing' in (r.get('info') or '') for r in self.logger.fetch_all())
                )

                # 11:10 JST -> already completed, does not re-run
                clock['now'] = datetime(2026, 12, 26, 11, 10, 0, tzinfo=JST)
                e1._cycle_tasks()
                self.assertEqual(len(shield_runs), 1)

            # 2. overwrite_active=False -> kept_existing notification, idempotent, no error
            kept_runs = []

            class KeptShieldTask:
                def __init__(self, **kwargs):
                    self.state_path = kwargs['state_path']

                def set_notifier(self, fn):
                    pass

                def set_photo_notifier(self, fn):
                    pass

                def set_image_notifier(self, fn):
                    pass

                def set_kill_event(self, ev):
                    pass

                def run(self, slot=None):
                    kept_runs.append(slot)
                    ShieldStateStore(self.state_path).mark_slot_completed(
                        slot['slot_key'], {'status': 'kept_existing'}
                    )
                    return {
                        'status': 'kept_existing',
                        'duration_hours': 24,
                        'active_shield_detected': True,
                        'overwrote_existing': False,
                        'kept_existing': True,
                        'bought_with_diamonds': False,
                    }

            engine_mod.TASK_MAP['shield'] = KeptShieldTask
            e2 = BotEngine(
                StaticDriver(),
                cycle_interval=0.1,
                logger=self.logger,
                user_id='main_sh2',
                enabled_tasks={'help'},
                shield_config={'enabled': True, 'priority': [24], 'overwrite_active': False},
                shield_state_path=os.path.join(self._tmp.name, 'sh_state_2.json'),
                settings_path=os.path.join(self._tmp.name, 'settings_sh2.json'),
            )
            msgs2 = []
            e2.set_notifier(msgs2.append)
            e2._now_fn = lambda: datetime(2026, 12, 26, 11, 5, 0, tzinfo=JST)
            e2.is_fresh_start = False
            e2._pending_world_nav = False
            e2._pending_squad_confirm = False
            e2.matcher = ReadyMatcher()

            with mock.patch.object(engine_mod, 'GameLaunchTask', lambda d: FakeResultTask(d, True)), \
                 mock.patch.object(engine_mod, 'ExitStuckStateTask', lambda d: FakeResultTask(d, True)):
                e2._cycle_tasks()
                e2._cycle_tasks()
            self.assertEqual(len(kept_runs), 1)
            self.assertTrue(
                any('Active shield already present — kept without overwriting' in m for m in msgs2),
                msgs2,
            )

            # 3. Failure sets cooldown and emits error + image notification
            fail_runs = []

            class FailingShieldTask:
                def __init__(self, **kwargs):
                    pass

                def set_notifier(self, fn):
                    pass

                def set_photo_notifier(self, fn):
                    pass

                def set_image_notifier(self, fn):
                    pass

                def set_kill_event(self, ev):
                    pass

                def run(self, slot=None):
                    fail_runs.append(slot)
                    return {
                        'status': 'failed',
                        'duration_hours': 24,
                        'error_detail': '24h shield out of stock (diamond buy disabled)',
                        'error_screenshot': frame,
                    }

            engine_mod.TASK_MAP['shield'] = FailingShieldTask
            e3 = BotEngine(
                StaticDriver(),
                cycle_interval=0.1,
                logger=self.logger,
                user_id='main_sh3',
                enabled_tasks={'help'},
                shield_config={'enabled': True, 'priority': [24]},
                shield_state_path=os.path.join(self._tmp.name, 'sh_state_3.json'),
                settings_path=os.path.join(self._tmp.name, 'settings_sh3.json'),
            )
            msgs3 = []
            imgs3 = []
            e3.set_notifier(msgs3.append)
            e3.set_image_notifier(lambda name, img: imgs3.append((name, img)))
            e3._now_fn = lambda: datetime(2026, 12, 26, 11, 4, 0, tzinfo=JST)
            e3.is_fresh_start = False
            e3._pending_world_nav = False
            e3._pending_squad_confirm = False
            e3.matcher = ReadyMatcher()

            with mock.patch.object(engine_mod, 'GameLaunchTask', lambda d: FakeResultTask(d, True)), \
                 mock.patch.object(engine_mod, 'ExitStuckStateTask', lambda d: FakeResultTask(d, True)):
                e3._cycle_tasks()
                e3._cycle_tasks()  # blocked by 300s cooldown
            self.assertEqual(len(fail_runs), 1)
            self.assertGreater(e3._shield_cooldown_until, time.monotonic())
            self.assertTrue(any('Base shield activation failed' in m for m in msgs3), msgs3)
            self.assertEqual(len(imgs3), 1)
            self.assertEqual(imgs3[0][0], 'shield_failed')
        finally:
            engine_mod.TASK_MAP['shield'] = orig_shield_cls

    def test_queued_shield_does_not_interrupt_running_task_runs_next_and_resumes_loop(self):
        from unittest import mock

        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)

        class StaticDriver(FakeDriver):
            def screenshot(self):
                self.screenshots += 1
                return frame

        class HelpMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'base_btn.png':
                    return (100, 1500)
                if name == 'help_btn.png':
                    return (750, 1120)
                return None

        events = []
        help_started = threading.Event()
        help_release = threading.Event()
        second_cycle_seen = threading.Event()

        class BlockingHelpTask:
            def __init__(self, driver):
                self.driver = driver
                self._kill_event = None

            def set_notifier(self, fn):
                pass

            def set_photo_notifier(self, fn):
                pass

            def set_image_notifier(self, fn):
                pass

            def set_kill_event(self, ev):
                self._kill_event = ev

            def run(self, trigger_pos=None):
                idx = sum(1 for ev in events if ev.startswith('help_start:')) + 1
                events.append(f'help_start:{idx}')
                if idx == 1:
                    help_started.set()
                    help_release.wait(timeout=5.0)
                    events.append(f'help_end:{idx}:killed={bool(self._kill_event and self._kill_event.is_set())}')
                else:
                    events.append(f'help_end:{idx}')
                    second_cycle_seen.set()
                return True

        shield_results = [
            {
                'status': 'activated',
                'duration_hours': 12,
                'active_shield_detected': True,
                'overwrote_existing': True,
                'kept_existing': False,
                'bought_with_diamonds': False,
                'owned_after': 1,
            },
            {
                'status': 'kept_existing',
                'duration_hours': 12,
                'active_shield_detected': True,
                'overwrote_existing': False,
                'kept_existing': True,
                'bought_with_diamonds': False,
            },
        ]

        class ScriptedShieldTask:
            def __init__(self, **kwargs):
                pass

            def set_notifier(self, fn):
                pass

            def set_photo_notifier(self, fn):
                pass

            def set_image_notifier(self, fn):
                pass

            def set_kill_event(self, ev):
                pass

            def run(self, slot=None):
                events.append(f"shield_run:forced={bool(slot and slot.get('forced'))}")
                return shield_results.pop(0)

        orig_shield_cls = engine_mod.TASK_MAP['shield']
        engine_mod.TASK_MAP['help'] = BlockingHelpTask
        engine_mod.TASK_MAP['shield'] = ScriptedShieldTask
        e = None
        try:
            e = BotEngine(
                StaticDriver(),
                cycle_interval=60.0,  # Large interval proves queued shield & loop resumption do not sleep 60s
                logger=self.logger,
                user_id='main_queue_sh',
                enabled_tasks={'help'},
                shield_config={'enabled': False, 'priority': [12, 8], 'overwrite_active': True},
                shield_state_path=os.path.join(self._tmp.name, 'sh_state_q.json'),
                settings_path=os.path.join(self._tmp.name, 'settings_q.json'),
            )
            msgs = []
            e.set_notifier(msgs.append)
            e.is_fresh_start = False
            e._pending_world_nav = False
            e._pending_squad_confirm = False
            e.matcher = HelpMatcher()

            with mock.patch.object(engine_mod, 'GameLaunchTask', lambda d: FakeResultTask(d, True)), \
                 mock.patch.object(engine_mod, 'ExitStuckStateTask', lambda d: FakeResultTask(d, True)):
                e.start()
                e.start_loop()
                self.assertTrue(help_started.wait(timeout=5.0))

                # Queue /shield while 'help' sub-task is mid-execution
                e.queue_task('shield')
                self.assertFalse(e.kill_event.is_set())
                self.assertNotIn('shield_run:forced=True', events)

                # Release 'help' -> 'shield' runs immediately after help finishes, then cycle 2 resumes
                help_release.set()
                self.assertTrue(second_cycle_seen.wait(timeout=5.0))
                e.stop_loop()
                self.assertTrue(wait_for(lambda: e.status == 'STOPPED', timeout=5.0))

            self.assertEqual(
                events[:4],
                ['help_start:1', 'help_end:1:killed=False', 'shield_run:forced=True', 'help_start:2'],
            )
            self.assertTrue(
                any('Active shield detected — existing shield overwritten with 12h shield' in m for m in msgs),
                msgs,
            )

            # Also verify one-off kept_existing notification when overwrite_active=False
            msgs.clear()
            e._run_task_once('shield')
            self.assertTrue(
                any('Active shield already present — kept without overwriting' in m for m in msgs),
                msgs,
            )
            # Audit fix #3: no duplicate generic completion message after rich shield notification
            self.assertFalse(any("✅ Task 'shield' succeeded." == m for m in msgs), msgs)
        finally:
            engine_mod.TASK_MAP['shield'] = orig_shield_cls
            if e is not None:
                e.exit_event.set()
                if e._thread:
                    e._thread.join(timeout=5)

    def test_scheduled_shield_check_uses_allow_pre_wait_false_and_open_ended_window(self):
        from datetime import datetime
        from tasks.shield_task import JST, ShieldStateStore

        ran_slots = []

        class StubShieldTask:
            def __init__(self, **kwargs):
                self.state_path = kwargs['state_path']

            def set_notifier(self, fn):
                pass

            def set_photo_notifier(self, fn):
                pass

            def set_image_notifier(self, fn):
                pass

            def set_kill_event(self, ev):
                pass

            def run(self, slot=None):
                ran_slots.append(slot)
                ShieldStateStore(self.state_path).mark_slot_completed(slot['slot_key'])
                return {'status': 'activated', 'duration_hours': 24}

        orig_shield_cls = engine_mod.TASK_MAP['shield']
        engine_mod.TASK_MAP['shield'] = StubShieldTask
        try:
            clock = {'now': datetime(2026, 12, 26, 10, 59, 0, tzinfo=JST)}
            e = BotEngine(
                FakeDriver(),
                cycle_interval=0.1,
                logger=self.logger,
                user_id='main_prewait_off',
                enabled_tasks={'help'},
                shield_config={'enabled': True, 'pre_wait_minutes': 5},  # valid_until=None
                shield_state_path=os.path.join(self._tmp.name, 'sh_pre.json'),
                settings_path=os.path.join(self._tmp.name, 'settings_pre.json'),
            )
            e._now_fn = lambda: clock['now']

            # 10:59 JST (inside pre_wait_minutes=5) -> allow_pre_wait=False does NOT trigger
            self.assertFalse(e._run_scheduled_shield_check())
            self.assertEqual(ran_slots, [])

            # 15:30 JST (after old 12:00 cutoff, valid_until=None) -> DOES trigger!
            clock['now'] = datetime(2026, 12, 26, 15, 30, 0, tzinfo=JST)
            self.assertTrue(e._run_scheduled_shield_check())
            self.assertEqual(len(ran_slots), 1)
            self.assertEqual(ran_slots[0]['slot_key'], 'shield:2026-12-26')

            # Fresh state at Sun 11:00 JST -> closed
            e2 = BotEngine(
                FakeDriver(),
                cycle_interval=0.1,
                logger=self.logger,
                user_id='main_prewait_sun',
                enabled_tasks={'help'},
                shield_config={'enabled': True},
                shield_state_path=os.path.join(self._tmp.name, 'sh_sun.json'),
                settings_path=os.path.join(self._tmp.name, 'settings_sun.json'),
            )
            e2._now_fn = lambda: datetime(2026, 12, 27, 11, 0, 0, tzinfo=JST)
            self.assertFalse(e2._run_scheduled_shield_check())
        finally:
            engine_mod.TASK_MAP['shield'] = orig_shield_cls

    def test_is_in_protected_task_and_exit_event_stops_after_dig_or_learn_squads_without_kill(self):
        from unittest import mock

        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)

        class StaticDriver(FakeDriver):
            def screenshot(self):
                self.screenshots += 1
                return frame

        class DigMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'base_btn.png':
                    return (100, 1500)
                if name == 'search_btn.png':
                    return (50, 1240)
                if name == 'extravacator_notification.png':
                    return (600, 1350)
                if name == 'help_btn.png':
                    return (750, 1120)
                return None

        dig_started = threading.Event()
        dig_release = threading.Event()
        dig_killed_flag = []
        help_calls = []

        class BlockingDigTask:
            def __init__(self, driver):
                self.driver = driver
                self._kill_event = None
                self.dig_strategy = 'check_and_tap'

            def set_notifier(self, fn):
                pass

            def set_photo_notifier(self, fn):
                pass

            def set_image_notifier(self, fn):
                pass

            def set_kill_event(self, ev):
                self._kill_event = ev

            def run(self, trigger_pos=None):
                dig_started.set()
                dig_release.wait(timeout=5.0)
                dig_killed_flag.append(bool(self._kill_event and self._kill_event.is_set()))
                return True

        class SpyHelpTask(FakeResultTask):
            def run(self, *args, **kwargs):
                help_calls.append(1)
                return True

        orig_dig = engine_mod.TASK_MAP['dig']
        orig_help = engine_mod.TASK_MAP['help']
        orig_learn = engine_mod.TASK_MAP['learn_squads']
        engine_mod.TASK_MAP['dig'] = BlockingDigTask
        engine_mod.TASK_MAP['help'] = SpyHelpTask
        try:
            e = BotEngine(
                StaticDriver(),
                cycle_interval=0.1,
                logger=self.logger,
                user_id='prot_dig',
                enabled_tasks={'dig', 'help'},
                settings_path=os.path.join(self._tmp.name, 'settings_prot.json'),
            )
            self.assertFalse(e.is_in_protected_task())
            e.current_task = 'help'
            self.assertFalse(e.is_in_protected_task())
            e.current_task = 'dig'
            self.assertTrue(e.is_in_protected_task())
            e.current_task = 'learn_squads'
            self.assertTrue(e.is_in_protected_task())
            e.current_task = None

            e.is_fresh_start = False
            e._pending_world_nav = False
            e._pending_squad_confirm = False
            e.matcher = DigMatcher()

            def _run_cycle():
                with mock.patch.object(engine_mod, 'GameLaunchTask', lambda d: FakeResultTask(d, True)), \
                     mock.patch.object(engine_mod, 'ExitStuckStateTask', lambda d: FakeResultTask(d, True)):
                    e._cycle_tasks()

            t = threading.Thread(target=_run_cycle, daemon=True)
            t.start()
            self.assertTrue(dig_started.wait(timeout=5.0))
            self.assertTrue(e.is_in_protected_task())
            # Signal supervisor exit_event while dig is active -> does NOT set kill_event
            e.exit_event.set()
            self.assertFalse(e.kill_event.is_set())
            dig_release.set()
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
            self.assertFalse(e.is_in_protected_task())
            self.assertEqual(dig_killed_flag, [False])
            self.assertEqual(help_calls, [])

            # Verify learn_squads protection + early exit_event return before CYCLE_DETECTORS
            learn_states = []

            class RecordingLearnTask:
                def __init__(self, driver, **kwargs):
                    pass

                def set_notifier(self, fn):
                    pass

                def set_photo_notifier(self, fn):
                    pass

                def set_image_notifier(self, fn):
                    pass

                def set_kill_event(self, ev):
                    pass

                def run(self):
                    learn_states.append((e2.current_task, e2.is_in_protected_task()))
                    e2.exit_event.set()
                    return True

            engine_mod.TASK_MAP['learn_squads'] = RecordingLearnTask
            e2 = BotEngine(
                StaticDriver(),
                cycle_interval=0.1,
                logger=self.logger,
                user_id='prot_learn',
                enabled_tasks={'help'},
                settings_path=os.path.join(self._tmp.name, 'settings_prot2.json'),
            )
            e2.is_fresh_start = False
            e2._pending_world_nav = False
            e2._pending_squad_confirm = True
            e2.matcher = DigMatcher()
            with mock.patch.object(engine_mod, 'GameLaunchTask', lambda d: FakeResultTask(d, True)), \
                 mock.patch.object(engine_mod, 'ExitStuckStateTask', lambda d: FakeResultTask(d, True)):
                ret = e2._cycle_tasks()
            self.assertTrue(ret)
            self.assertEqual(learn_states, [('learn_squads', True)])
            self.assertFalse(e2.is_in_protected_task())
            self.assertEqual(help_calls, [])
        finally:
            engine_mod.TASK_MAP['dig'] = orig_dig
            engine_mod.TASK_MAP['help'] = orig_help
            engine_mod.TASK_MAP['learn_squads'] = orig_learn

    def test_main_supervisor_stop_and_busy_lifecycle_and_shutdown_protection(self):
        import json
        import main as main_mod

        class DummyEng:
            def __init__(self):
                self.exit_event = threading.Event()
                self.kill_event = threading.Event()
                self.current_task = 'dig'
                self._thread = None
                self.logger = type('L', (), {'closed': False, 'close': lambda s: setattr(s, 'closed', True)})()

            def is_in_protected_task(self):
                return self.current_task in ('dig', 'learn_squads')

        class DummyCtrl:
            def __init__(self):
                self.capturing = False
                self.stop_calls = 0

            def is_capturing_screenshot(self):
                return self.capturing

            def request_stop(self):
                self.stop_calls += 1

        class DummyDrv:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        stop_path = os.path.join(self._tmp.name, '.supervisor_stop')
        busy_path = os.path.join(self._tmp.name, '.supervisor_busy')
        eng = DummyEng()
        ctrl = DummyCtrl()
        drv = DummyDrv()
        state = {'stop_seen': False, 'controller_stopped': False, 'busy_phase': None}

        # 1. Dig active -> busy flag has 'dig'; stop flag sets exit_event (NOT kill_event) and defers controller stop
        with open(stop_path, 'w', encoding='utf-8') as f:
            f.write('stop\n')
        done = main_mod._poll_supervisor_stop_and_busy(
            {'a': eng}, controller=ctrl, stop_path=stop_path, busy_path=busy_path, state=state
        )
        self.assertFalse(done)
        self.assertTrue(eng.exit_event.is_set())
        self.assertFalse(eng.kill_event.is_set())
        self.assertEqual(ctrl.stop_calls, 0)
        with open(busy_path, 'r', encoding='utf-8') as f:
            busy_data = json.load(f)
            self.assertEqual(busy_data.get('phase'), 'dig')
            self.assertIn('ts', busy_data)

        # 2. Dig finishes, screenshot active -> busy flag switches to 'screenshot', still deferred
        eng.current_task = None
        ctrl.capturing = True
        done2 = main_mod._poll_supervisor_stop_and_busy(
            {'a': eng}, controller=ctrl, stop_path=stop_path, busy_path=busy_path, state=state
        )
        self.assertFalse(done2)
        self.assertEqual(ctrl.stop_calls, 0)
        with open(busy_path, 'r', encoding='utf-8') as f:
            busy_data2 = json.load(f)
            self.assertEqual(busy_data2.get('phase'), 'screenshot')
            self.assertIn('ts', busy_data2)

        # 3. Screenshot finishes -> busy flag removed, controller.request_stop() called once, returns True
        ctrl.capturing = False
        done3 = main_mod._poll_supervisor_stop_and_busy(
            {'a': eng}, controller=ctrl, stop_path=stop_path, busy_path=busy_path, state=state
        )
        self.assertTrue(done3)
        self.assertEqual(ctrl.stop_calls, 1)
        self.assertFalse(os.path.exists(busy_path))

        # 4. _shutdown(..., graceful_supervisor_stop=True) never sets kill_event and closes cleanly
        eng2 = DummyEng()
        eng2.current_task = None
        release_worker = threading.Event()
        eng2._thread = threading.Thread(target=lambda: release_worker.wait(timeout=5.0), daemon=True)
        eng2._thread.start()
        release_worker.set()
        main_mod._shutdown(
            {'a': eng2}, {'a': drv}, graceful_supervisor_stop=True, controller=ctrl
        )
        self.assertTrue(eng2.exit_event.is_set())
        self.assertFalse(eng2.kill_event.is_set())
        self.assertTrue(eng2.logger.closed)
        self.assertTrue(drv.closed)

    def test_wave45_shield_backoff_suppression_world_nav_format_tasks_and_prune(self):
        from datetime import datetime
        from tasks.shield_task import JST, ShieldStateStore

        results = []

        class ScriptedShieldTask:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def set_notifier(self, fn):
                pass

            def set_photo_notifier(self, fn):
                pass

            def set_image_notifier(self, fn):
                pass

            def set_kill_event(self, ev):
                pass

            def run(self, slot=None):
                return results.pop(0)

        orig_shield_cls = engine_mod.TASK_MAP['shield']
        engine_mod.TASK_MAP['shield'] = ScriptedShieldTask
        try:
            sat_1400 = datetime(2026, 12, 26, 14, 0, 0, tzinfo=JST)
            state_path = os.path.join(self._tmp.name, 'sh_w45.json')
            e = BotEngine(
                FakeDriver(),
                cycle_interval=0.1,
                logger=self.logger,
                user_id='main_w45',
                enabled_tasks={'help'},
                shield_config={'enabled': True, 'weekdays': [6], 'time': '11:04', 'priority': [24, 12]},
                shield_state_path=state_path,
                settings_path=os.path.join(self._tmp.name, 'settings_w45.json'),
            )
            e._now_fn = lambda: sat_1400
            msgs = []
            e.set_notifier(msgs.append)

            # 1. 'shield' is NOT eagerly instantiated in _task_instances; format_tasks shows shield line
            self.assertNotIn('shield', e._task_instances)
            ft = e.format_tasks()
            self.assertIn('✅ shield (Sat 11:04, 24h/12h): ON', ft)

            # 2. Scheduled transient failures: sets _pending_world_nav=True, exponential backoff, caps at 3 attempts
            e._pending_world_nav = False
            results.extend([
                {'status': 'failed', 'duration_hours': 24, 'error_detail': 'ui timeout 1'},
                {'status': 'failed', 'duration_hours': 24, 'error_detail': 'ui timeout 2'},
                {'status': 'failed', 'duration_hours': 24, 'error_detail': 'ui timeout 3'},
            ])
            fake_mono = [1000.0]
            with unittest.mock.patch.object(engine_mod.time, 'monotonic', side_effect=lambda: fake_mono[0]):
                self.assertTrue(e._run_scheduled_shield_check())
                self.assertTrue(e._pending_world_nav)
                self.assertAlmostEqual(e._shield_cooldown_until, 1300.0, delta=0.1)  # 5m
                # Within 5m cooldown -> does not run
                fake_mono[0] = 1200.0
                self.assertFalse(e._run_scheduled_shield_check())
                # After 5m -> attempt 2 -> 15m backoff
                fake_mono[0] = 1301.0
                self.assertTrue(e._run_scheduled_shield_check())
                self.assertAlmostEqual(e._shield_cooldown_until, 2201.0, delta=0.1)  # +15m
                # After 15m -> attempt 3 -> suppressed in state store!
                fake_mono[0] = 2202.0
                self.assertTrue(e._run_scheduled_shield_check())
                self.assertTrue(
                    e._shield_state_store.is_slot_suppressed('shield:2026-12-26', now_jst=sat_1400)
                )
                self.assertTrue(any('paused after 3 attempts' in m for m in msgs), msgs)
                # Even after 2 hours, suppressed slot does not re-trigger
                fake_mono[0] = 10000.0
                self.assertFalse(e._run_scheduled_shield_check())

            # 3. Terminal failure (no_usable_shield) suppresses immediately on attempt 1
            state_path2 = os.path.join(self._tmp.name, 'sh_w45_term.json')
            e._shield_state_store = ShieldStateStore(state_path2)
            e._shield_cooldown_until = 0.0
            e._shield_fail_slot_key = ''
            e._shield_fail_attempts = 0
            e._pending_world_nav = False
            results.append({
                'status': 'failed',
                'duration_hours': 24,
                'no_usable_shield': True,
                'error_detail': 'out of stock',
            })
            self.assertTrue(e._run_scheduled_shield_check())
            self.assertTrue(e._pending_world_nav)
            self.assertTrue(
                e._shield_state_store.is_slot_suppressed('shield:2026-12-26', now_jst=sat_1400)
            )
            self.assertFalse(e._run_scheduled_shield_check())

            # 4. _maybe_cleanup_old_captures invokes shield_state_store.prune_old_slots()
            e._last_capture_cleanup_ts = 0.0
            with unittest.mock.patch.object(engine_mod, 'cleanup_old_files'), \
                 unittest.mock.patch.object(e._shield_state_store, 'prune_old_slots') as mock_prune:
                e._maybe_cleanup_old_captures()
                mock_prune.assert_called_once()
        finally:
            engine_mod.TASK_MAP['shield'] = orig_shield_cls

    def test_per_account_rally_ds_name_persistence_isolation_and_config_override(self):
        from unittest import mock
        settings_a = os.path.join(self._tmp.name, 'settings_acc_a.json')
        settings_b = os.path.join(self._tmp.name, 'settings_acc_b.json')
        accounts = [
            {
                'user_id': 'acc_a',
                'tasks': {
                    'rally': {
                        'DS': {'enabled': True, 'monster_name': '原始A怪', 'level': [1, 30]},
                    }
                },
            },
            {
                'user_id': 'acc_b',
                'tasks': {
                    'rally': {
                        'DS': {'enabled': True, 'level': [1, 30]},
                    }
                },
            },
        ]
        with mock.patch.object(engine_mod, 'ACCOUNTS', accounts):
            eng_a = BotEngine(FakeDriver(), user_id='acc_a', logger=self.logger, settings_path=settings_a)
            eng_b = BotEngine(FakeDriver(), user_id='acc_b', logger=self.logger, settings_path=settings_b)

            self.assertEqual(eng_a.rally_ds_name, '原始A怪')
            self.assertEqual(eng_a._task_instances['rally']._get_ds_name(), '原始A怪')
            self.assertEqual(eng_b.rally_ds_name, engine_mod.get_rally_ds_name())

            # Updating acc_a does NOT affect acc_b
            self.assertTrue(eng_a.set_rally_ds_name('暴虐戰車'))
            self.assertEqual(eng_a.rally_ds_name, '暴虐戰車')
            self.assertEqual(eng_a._task_instances['rally']._get_ds_name(), '暴虐戰車')
            self.assertIn('DS (暴虐戰車)', eng_a.format_ds_status())
            self.assertEqual(eng_b.rally_ds_name, engine_mod.get_rally_ds_name())

            # Rejects invalid values
            self.assertFalse(eng_a.set_rally_ds_name('   '))
            self.assertFalse(eng_a.set_rally_ds_name('bad\nname'))
            self.assertFalse(eng_a.set_rally_ds_name('x' * 65))
            self.assertEqual(eng_a.rally_ds_name, '暴虐戰車')

            # Restart preserves saved per-account DS name
            eng_a2 = BotEngine(FakeDriver(), user_id='acc_a', logger=self.logger, settings_path=settings_a)
            self.assertEqual(eng_a2.rally_ds_name, '暴虐戰車')
            self.assertEqual(eng_a2._task_instances['rally']._get_ds_name(), '暴虐戰車')

            # Reset restores account config default
            self.assertTrue(eng_a2.set_rally_ds_name(None))
            self.assertEqual(eng_a2.rally_ds_name, '原始A怪')

            # Manual config.py edit wins over saved override
            self.assertTrue(eng_a2.set_rally_ds_name('手動臨時名'))
            accounts[0]['tasks']['rally']['DS']['monster_name'] = '配置新怪'
            eng_a3 = BotEngine(FakeDriver(), user_id='acc_a', logger=self.logger, settings_path=settings_a)
            self.assertEqual(eng_a3.rally_ds_name, '配置新怪')

    def test_stuck_attempt2_maintenance_shortcut_and_idle_liveness_probe(self):
        from unittest import mock

        # 1. Stuck attempt 2 detects disconnect/maintenance dialog directly via shared OCR pass
        #    and calls _handle_maintenance_retry without pressing back or burning restart quota.
        frame = np.full((200, 120, 3), 80, dtype=np.uint8)
        for mode in ('safe', 'full'):
            with self.subTest(recover_mode=mode):
                drv = RecoverDriver(frames=[frame] * 6)
                eng = BotEngine(
                    drv, cycle_interval=0.1, logger=self.logger,
                    recover_mode=mode, game_package='com.fun.lastwar.gp',
                )
                eng.MAINTENANCE_CONFIRM_WAIT_SECONDS = 0.0
                eng.MAINTENANCE_RETRY_INTERVAL_SECONDS = 0.01
                eng._sleep = lambda _s: None
                msgs = []
                eng.set_notifier(msgs.append)
                # Step 0 logout OCR -> []; Attempt 2 shared OCR -> disconnect text;
                # (full mode) pre-restart -> [], post-restart -> []
                eng.ocr_engine = FakeOCRTexts([
                    [], ['已與伺服器斷開連接，請重新啟動遊戲'], [], [],
                ])
                eng.stop_event.clear()
                eng._consecutive_stuck = 1  # next call is attempt 2

                class ReadyAfterReload:
                    def __init__(self, driver):
                        self.driver = driver
                    def _is_game_ready(self, f):
                        return True

                with mock.patch.object(engine_mod, 'GameLaunchTask', ReadyAfterReload):
                    eng._handle_stuck_recovery(frame)

                self.assertEqual(drv.backs, 0)
                self.assertIn(BotEngine.MAINTENANCE_CONFIRM_FALLBACK_POS, drv.taps)
                self.assertTrue(any('Server maintenance/update detected' in m for m in msgs))
                self.assertEqual(len(eng._restart_timestamps), 0)

        # 2. Idle liveness probe fires even when background animations keep pixel diff >= 1.0
        anim_a = np.full((200, 120, 3), 60, dtype=np.uint8)
        anim_b = np.full((200, 120, 3), 90, dtype=np.uint8)
        with (
            mock.patch.object(engine_mod, 'GameLaunchTask', make_task_class(True)),
            mock.patch.object(engine_mod, 'ExitStuckStateTask', make_task_class(True)),
        ):
            # 2a. Healthy quiet screen: chat probe opens & closes chat cleanly, no alert/back/restart
            drv_ok = RecoverDriver(frames=[anim_a, anim_b, anim_a, anim_b])
            eng_ok = BotEngine(
                drv_ok, cycle_interval=0.1, logger=self.logger,
                recover_mode='full', frozen_screen_timeout=600.0,
                idle_liveness_timeout=0.05,
            )
            eng_ok._sleep = lambda _s: None
            ok_msgs = []
            eng_ok.set_notifier(ok_msgs.append)
            eng_ok.ocr_engine = FakeOCRTexts([[]])
            eng_ok.matcher = type('ChatAliveMatcher', (), {
                'find_template': lambda self, scr, path, **kw: (70, 1510)
                if os.path.basename(path) == 'go_back_btn.png' else None,
            })()
            eng_ok.enabled_tasks = set()
            eng_ok.stop_event.clear()
            eng_ok._cycle_tasks()
            time.sleep(0.06)
            eng_ok._cycle_tasks()
            self.assertEqual(drv_ok.taps, [BotEngine.FROZEN_CHAT_PROBE_POS, (70, 1510)])
            self.assertEqual(drv_ok.backs, 0)
            self.assertEqual(ok_msgs, [])

            # 2b. Unresponsive screen with live background animation: chat fails -> escalates
            drv_dead = RecoverDriver(frames=[anim_a, anim_b, anim_a, anim_b, anim_a])
            eng_dead = BotEngine(
                drv_dead, cycle_interval=0.1, logger=self.logger,
                recover_mode='full', frozen_screen_timeout=600.0,
                idle_liveness_timeout=0.05,
            )
            eng_dead._sleep = lambda _s: None
            dead_msgs = []
            eng_dead.set_notifier(dead_msgs.append)
            eng_dead.ocr_engine = FakeOCRTexts([[], [], [], []])
            eng_dead.enabled_tasks = set()
            eng_dead.stop_event.clear()
            eng_dead._cycle_tasks()
            time.sleep(0.06)
            eng_dead._cycle_tasks()
            self.assertEqual(drv_dead.backs, 1)
            self.assertTrue(any('Unresponsive screen detected' in m for m in dead_msgs))

            # 2c. recover_mode='off' never runs idle chat probe
            drv_off = RecoverDriver(frames=[anim_a, anim_b])
            eng_off = BotEngine(
                drv_off, cycle_interval=0.1, logger=self.logger,
                recover_mode='off', frozen_screen_timeout=600.0,
                idle_liveness_timeout=0.05,
            )
            eng_off._sleep = lambda _s: None
            eng_off.enabled_tasks = set()
            eng_off.stop_event.clear()
            eng_off._cycle_tasks()
            time.sleep(0.06)
            eng_off._cycle_tasks()
            self.assertEqual(drv_off.taps, [])
            self.assertEqual(drv_off.backs, 0)

    def test_format_squads_shows_alliance_gather_config_and_role_when_enabled(self):
        e = BotEngine(FakeDriver(), cycle_interval=0.1, logger=self.logger, enabled_tasks={'gather'})
        e.set_alliance_gather_squads([2, 4])
        txt_off = e.format_squads(refresh=False)
        self.assertIn('Alliance Gather config (❌): Squads 2,4', txt_off)
        self.assertNotIn('AlliGather', txt_off)

        e.enable_task('alliance_gather')
        txt_on = e.format_squads(refresh=False)
        self.assertIn('Alliance Gather config (✅): Squads 2,4', txt_on)
        self.assertIn('Squad 2 (DE/DS/Gather/AlliGather):', txt_on)
        self.assertIn('Squad 4 (AlliGather):', txt_on)

    def test_logout_in_rally_ocr_and_return_to_home_aborts_without_tapping_and_hard_stops_engine(self):
        from unittest import mock
        from tasks.base_task import BaseTask
        from tasks.daily_tasks import JoinRallyTask

        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)

        # 1. BaseTask.return_to_home() never taps go_back_btn if logout_notification.png is visible
        taps = []

        class TapRecDriver:
            def screenshot(self):
                return frame

            def tap(self, x, y, *a, **kw):
                taps.append((x, y))

        bt = BaseTask(TapRecDriver())
        bt.matcher = type('M', (), {
            'find_template': staticmethod(
                lambda _img, path, **kw: (450, 800) if os.path.basename(path) in ('logout_notification.png', 'go_back_btn.png') else None
            )
        })()
        self.assertFalse(bt.return_to_home())
        self.assertTrue(bt.logout_detected)
        self.assertEqual(taps, [])

        # 2. JoinRallyTask detects Traditional Chinese logout OCR mid-scan, skips return_to_home()
        rally_taps = []

        class RallyDriver:
            def screenshot(self):
                return frame

            def tap(self, x, y, *a, **kw):
                rally_taps.append((x, y))

        rt = JoinRallyTask(
            RallyDriver(),
            rally_preference=[{'name': 'DE', 'enabled': True, 'level': [1, 30], 'squads': [1], 'whitelist': []}],
        )
        rt._sleep = lambda _s: None
        rt.matcher = type('RM', (), {
            'find_template': staticmethod(
                lambda _img, path, **kw: (70, 1513) if os.path.basename(path) == 'go_back_btn.png' else None
            )
        })()
        rt.ocr_engine = type('RO', (), {
            'extract_texts': staticmethod(lambda _img, _area=None: ['此帳號已在其他裝置上登入！', '確定'])
        })()
        res = rt.run(trigger_pos=(819, 1010))
        self.assertFalse(res)
        self.assertTrue(rt.logout_detected)
        # Only initial trigger tap occurred — NEVER tapped go_back_btn at (70, 1513)
        self.assertEqual(rally_taps, [(819, 1010)])

        # 3. BotEngine hard-stops immediately when a cycle task sets logout_detected=True
        e = BotEngine(
            RecoverDriver(frames=[frame]),
            cycle_interval=0.1,
            logger=self.logger,
            enabled_tasks={'rally'},
            recover_mode='full',
        )
        e.set_rally_preference([{'name': 'DE', 'enabled': True, 'level': [1, 30], 'squads': [1], 'whitelist': []}])
        e.enabled_tasks.add('rally')
        e.is_fresh_start = False
        e.stop_event.clear()
        e._task_instances['rally'] = rt
        notes = []
        e.set_notifier(notes.append)
        with mock.patch.object(e, '_check_logout', return_value=False), \
             mock.patch.object(engine_mod, 'GameLaunchTask') as mock_glt:
            mock_glt.return_value.run.return_value = True
            mock_glt.return_value.just_launched = False
            e._pending_world_nav = False
            e._pending_squad_confirm = False
            with mock.patch.object(
                e.matcher,
                'find_template',
                side_effect=lambda _img, path, **kw: (819, 1010) if os.path.basename(path) == 'party_notification_btn.png' else None,
            ), \
                 mock.patch.object(e, '_update_squad_state'), \
                 mock.patch.object(e, '_run_daily_dw_check'):
                e._cycle_tasks()
        self.assertTrue(e._logout_locked)
        self.assertTrue(e.stop_event.is_set())
        self.assertTrue(any('hard-stopped' in n for n in notes), notes)

    def test_wave55c_frozen_full_escalates_to_restart_app(self):
        from unittest import mock
        static_frame = np.full((200, 120, 3), 120, dtype=np.uint8)
        drv = RecoverDriver(frames=[static_frame] * 25)
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            recover_mode='full', frozen_screen_timeout=0.05,
            game_package='com.fun.lastwar.gp',
        )
        e._sleep = lambda _s: None
        e.set_notifier(self.messages.append)
        e.ocr_engine = FakeOCRTexts([[]] * 30)
        e.enabled_tasks = set()
        e.stop_event.clear()

        class ReadyLaunchTask:
            def __init__(self, driver):
                self.driver = driver
                self.just_launched = False

            def run(self, screen=None, allow_launch=True):
                return True

            def _is_game_ready(self, _frame):
                return True

        with mock.patch.object(engine_mod, 'GameLaunchTask', ReadyLaunchTask), \
             mock.patch.object(engine_mod, 'ExitStuckStateTask', make_task_class(True)):
            e._cycle_tasks()  # baseline thumb
            time.sleep(0.06)
            for _ in range(5):
                if drv.restarts:
                    break
                e._cycle_tasks()
        self.assertEqual(drv.backs, 3)
        self.assertEqual(drv.restarts, ['com.fun.lastwar.gp'])
        self.assertFalse(e._frozen_recovery_active)

    def test_wave55c_gather_and_run_task_once_logout_hard_stops_and_clears_flag(self):
        from unittest import mock
        frame = np.full((200, 120, 3), 100, dtype=np.uint8)
        drv = RecoverDriver(frames=[frame] * 6)
        e = BotEngine(
            drv, cycle_interval=0.1, logger=self.logger,
            enabled_tasks={'gather'}, recover_mode='full',
        )
        e.stop_event.clear()
        e.is_fresh_start = False

        class LogoutGather:
            logout_detected = False
            logout_screen = None

            def run(self, returning_squads=None):
                self.logout_detected = True
                self.logout_screen = frame
                return False

        g_task = LogoutGather()
        e._task_instances['gather'] = g_task
        e.squad_states[2] = engine_mod.TeamState.IDLE
        with mock.patch.object(e, '_check_logout', return_value=False), \
             mock.patch.object(engine_mod, 'GameLaunchTask', make_task_class(True)), \
             mock.patch.object(e, '_update_squad_state'), \
             mock.patch.object(e, '_run_daily_dw_check'), \
             mock.patch.object(e, '_run_daily_donate_check', return_value=False), \
             mock.patch.object(e, '_run_monday_gather_check', return_value=(False, False)), \
             mock.patch.object(e, '_run_daily_recall_check', return_value=(False, False)), \
             mock.patch.object(e, '_is_saturday_gather_pause', return_value=False), \
             mock.patch.object(
                 e.matcher, 'find_template',
                 side_effect=lambda _img, path, **kw: (50, 1200) if os.path.basename(path) == 'search_btn.png' else None,
             ):
            e._pending_world_nav = False
            e._pending_squad_confirm = False
            e._cycle_tasks()
        self.assertTrue(e._logout_locked)
        self.assertTrue(e.stop_event.is_set())
        self.assertFalse(g_task.logout_detected)

    def test_wave55c_manual_run_rally_ds_name_and_dsb_cross_slot_cooldown(self):
        from unittest import mock
        e = BotEngine(FakeDriver(), cycle_interval=0.1, logger=self.logger)
        e.set_rally_ds_name('暴虐戰車')
        captured_ds_name = []

        class StubRally:
            def __init__(self, driver, pref):
                self._ds_name = None

            def run(self, **kw):
                captured_ds_name.append(self._ds_name)
                return False

        with mock.patch.dict(engine_mod.TASK_MAP, {'rally': StubRally}):
            e._run_task_once('rally')
        self.assertEqual(captured_ds_name, ['暴虐戰車'])

        # Cross-slot DSB cooldown isolation: cooldown on slot A must NOT block slot B
        e._dsb_cfg = {'enabled': True}
        e._dsb_fail_slot_key = 'fri_results:2026-12-26'
        e._dsb_cooldown_until = time.monotonic() + 3600.0
        ran_slots = []

        class StubDSBTask:
            def run(self, slot):
                ran_slots.append(slot['slot_key'])
                return {'status': 'completed', 'images_captured': 1, 'rows_parsed': 10}

        with mock.patch.object(
            engine_mod, 'resolve_due_dsb_slot',
            return_value={'slot_key': 'sat_results:2026-12-27', 'slot_name': 'sat_results', 'wait_seconds': 0.0},
        ), mock.patch.object(e, '_build_task_instance', return_value=StubDSBTask()):
            ok = e._run_scheduled_dsb_check()
        self.assertTrue(ok)
        self.assertEqual(ran_slots, ['sat_results:2026-12-27'])


if __name__ == '__main__':
    unittest.main()
