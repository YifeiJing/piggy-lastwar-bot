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
            lambda: any("✅ Task 'help' failed." == m for m in self.messages), timeout=5))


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
            lambda: any("✅ Task 'rally' failed." == m for m in self.messages), timeout=5))
        self.assertEqual(seen, [e._rally_preference])

    def test_rally_toggle_control(self):
        e = self.engine
        e.disable_task('rally')
        self.assertIn("⏸️ Cycle task 'rally' disabled.", self.messages)
        self.assertIn('❌ rally', e.format_tasks())
        e.enable_task('rally')
        self.assertIn("✅ Cycle task 'rally' enabled.", self.messages)
        self.assertIn('✅ rally', e.format_tasks())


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
            lambda: any("✅ Task 'help' failed." == m for m in self.messages), timeout=5))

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
            lambda: any("✅ Task 'dig' failed." == m for m in self.messages), timeout=5))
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
        self.assertIn('✅ Recover: safe', e.format_tasks())

        self.assertTrue(e.set_recover_mode('FULL'))
        self.assertEqual(e.recover_mode, 'full')
        self.assertFalse(e.set_recover_mode('bogus'))
        self.assertEqual(e.recover_mode, 'full')
        status = e.format_recover_status()
        self.assertIn('✅ Recover: full', status)
        self.assertIn('0/3', status)
        self.assertIn('✅ Recover: full', e.format_tasks())

        self.assertTrue(e.set_recover_mode('off'))
        self.assertEqual(e.recover_mode, 'off')
        self.assertIn('❌ Recover: off', e.format_recover_status())
        self.assertIn('❌ Recover: off', e.format_tasks())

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


if __name__ == '__main__':
    unittest.main()
