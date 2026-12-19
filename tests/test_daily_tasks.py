# -*- coding: utf-8 -*-
"""Focused tests for LuckyGiftTask's screen sequence (scripted, no device)."""
import os
import unittest

import numpy as np

import tasks.daily_tasks as dt_mod
from core.cancel import TaskKilled, kill_event
from tasks.daily_tasks import (
    AllianceHelpTask,
    DigTask,
    DigType,
    ExitStuckStateTask,
    GameLaunchTask,
    JoinRallyTask,
    LuckyGiftTask,
    MonsterType,
    SendChatFlowerTask,
)


class FakeDriver:
    _NOISE = np.zeros((90, 160, 3), dtype=np.uint8)

    def __init__(self, screen=_NOISE):
        self.backs = 0
        self.taps = []
        self.screenshots = 0
        self.screen = screen

    def screenshot(self):
        self.screenshots += 1
        return self.screen

    def press_back(self):
        self.backs += 1

    def tap(self, x, y, **kwargs):
        self.taps.append((x, y))


class ScriptedLuckyGiftTask(LuckyGiftTask):
    """wait_and_click follows a script of (template_file, result) entries."""

    def __init__(self, driver, script):
        super().__init__(driver)
        self._script = list(script)

    def wait_and_click(self, template_path, timeout=10, interval=0.8):
        if not self._script:
            return False
        expected, result = self._script.pop(0)
        name = os.path.basename(template_path)
        if name != expected:
            raise AssertionError(f"expected click on {expected}, got {name}")
        return result


class TestLuckyGiftTask(unittest.TestCase):
    def setUp(self):
        self.driver = FakeDriver()
        self.captured_prefixes = []
        self._orig_save_capture = dt_mod.save_capture

        def fake_save_capture(img, prefix='dig', capture_dir=None):
            self.captured_prefixes.append(prefix)
            return 'fake_capture.jpg'

        dt_mod.save_capture = fake_save_capture

    def tearDown(self):
        dt_mod.save_capture = self._orig_save_capture

    def _full_script(self, like_result):
        return [
            ('lucky_gift_notification.png', True),
            ('lucky_gift_share_frame.png', True),
            ('gift_open_btn.png', True),
            ('like_btn.png', like_result),
            ('lucky_gift_list_exit.jpg', True),
            ('go_back_btn.png', True),
        ]

    def test_gift_recorded_even_when_like_button_missing(self):
        task = ScriptedLuckyGiftTask(self.driver, self._full_script(like_result=False))
        self.assertTrue(task.run())
        self.assertEqual(task.last_capture_id, 'fake_capture.jpg')
        self.assertEqual(self.captured_prefixes, ['lucky_gift'])
        self.assertEqual(task._script, [])  # whole exit sequence consumed

    def test_gift_recorded_when_like_succeeds(self):
        task = ScriptedLuckyGiftTask(self.driver, self._full_script(like_result=True))
        self.assertTrue(task.run())
        self.assertEqual(task.last_capture_id, 'fake_capture.jpg')
        self.assertEqual(self.captured_prefixes, ['lucky_gift'])
        self.assertEqual(task._script, [])

    def test_no_notification_means_no_action(self):
        task = ScriptedLuckyGiftTask(self.driver, [('lucky_gift_notification.png', False)])
        self.assertFalse(task.run())
        self.assertIsNone(task.last_capture_id)
        self.assertEqual(self.captured_prefixes, [])
        self.assertEqual(self.driver.backs, 0)

    def test_share_frame_missing_means_no_action(self):
        task = ScriptedLuckyGiftTask(self.driver, [
            ('lucky_gift_notification.png', True),
            ('lucky_gift_share_frame.png', False),
        ])
        self.assertFalse(task.run())
        self.assertIsNone(task.last_capture_id)
        self.assertEqual(self.captured_prefixes, [])


class FakeMatcher:
    def __init__(self, result):
        self.result = result

    def find_template(self, *args, **kwargs):
        return self.result


class FakeMatcherByTemplate:
    """find_template keyed on the template file basename; records searches."""

    def __init__(self, positions):
        self.positions = positions  # basename -> (x, y) or None
        self.searches = []

    def find_template(self, screen, template_path, threshold=0.82, scan_area=None):
        name = os.path.basename(template_path)
        self.searches.append(name)
        return self.positions.get(name)


class TestExitStuckStateTask(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def _make_task(self, driver, positions):
        task = ExitStuckStateTask(driver)
        task.matcher = FakeMatcherByTemplate(positions)
        return task

    def test_healthy_screen_uses_one_screenshot(self):
        driver = FakeDriver()
        task = self._make_task(driver, {'base_btn.png': (100, 100)})
        self.assertTrue(task.run())
        self.assertEqual(driver.screenshots, 1)
        self.assertEqual(driver.taps, [])
        # base_btn found: world/shop/distance checks are short-circuited
        self.assertNotIn('shop_btn.png', task.matcher.searches)

    def test_healthy_screen_dismisses_distance_hud(self):
        driver = FakeDriver()
        task = self._make_task(driver, {
            'base_btn.png': (100, 100),
            'base_distance_btn.png': (400, 800),
        })
        self.assertTrue(task.run())
        self.assertEqual(driver.screenshots, 1)
        self.assertEqual(driver.taps, [(400, 800)])

    def test_chat_stuck_taps_go_back_from_same_frame(self):
        driver = FakeDriver()
        task = self._make_task(driver, {'go_back_btn.png': (60, 1500)})
        self.assertTrue(task.run())
        self.assertEqual(driver.screenshots, 1)
        self.assertEqual(driver.taps, [(60, 1500)])

    def test_gather_stuck_taps_cancel_from_same_frame(self):
        driver = FakeDriver()
        task = self._make_task(driver, {
            'gather_location_confirm_frame.png': (200, 200),
            'gather_location_cancel_btn.png': (400, 700),
        })
        self.assertTrue(task.run())
        self.assertEqual(driver.screenshots, 1)
        self.assertEqual(driver.taps, [(400, 700)])

    def test_gather_stuck_without_cancel_returns_false(self):
        driver = FakeDriver()
        task = self._make_task(driver, {'gather_location_confirm_frame.png': (200, 200)})
        self.assertFalse(task.run())
        self.assertEqual(driver.screenshots, 1)
        self.assertEqual(driver.taps, [])

    def test_base_stuck_opens_and_exits_shop(self):
        driver = FakeDriver()
        task = self._make_task(driver, {
            'shop_btn.png': (300, 400),
            'shop_exit_btn.png': (800, 800),
        })
        self.assertTrue(task.run())
        # one detection frame + one fresh frame for the shop exit wait
        self.assertEqual(driver.screenshots, 2)
        self.assertEqual(driver.taps, [(300, 400), (800, 800)])

    def test_base_stuck_without_shop_returns_false(self):
        driver = FakeDriver()
        task = self._make_task(driver, {})
        self.assertFalse(task.run())
        self.assertEqual(driver.screenshots, 1)
        self.assertEqual(driver.taps, [])

    def test_screenshot_none_returns_false(self):
        task = ExitStuckStateTask(FakeDriver(screen=None))
        self.assertFalse(task.run())

    def test_kill_event_aborts(self):
        kill_event.set()
        task = ExitStuckStateTask(FakeDriver())
        with self.assertRaises(TaskKilled):
            task.run()


class TestGameLaunchTask(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def test_game_already_running(self):
        # Game is ready when world_btn or base_btn is visible: success, nothing tapped
        driver = FakeDriver(screen=np.zeros((1600, 900, 3), dtype=np.uint8))
        task = GameLaunchTask(driver)
        task.matcher = FakeMatcherByTemplate({'world_btn.png': (100, 100)})
        self.assertTrue(task.run())
        self.assertFalse(task.just_launched)
        self.assertEqual(driver.taps, [])

    def test_launches_game_from_home_screen(self):
        driver = FakeDriver(screen=np.zeros((900, 1600, 3), dtype=np.uint8))
        task = GameLaunchTask(driver)
        task.matcher = FakeMatcher((100, 100))
        self.assertTrue(task.run())
        self.assertTrue(task.just_launched)
        self.assertEqual(driver.taps, [(100, 100)])

    def test_launch_accepts_base_btn_and_resets_just_launched(self):
        driver = FakeDriver(screen=np.zeros((900, 1600, 3), dtype=np.uint8))
        task = GameLaunchTask(driver, launch_timeout=1.0)
        task.matcher = FakeMatcherByTemplate({
            'game_app_large.png': (200, 200),
            'base_btn.png': (50, 50),
        })
        self.assertTrue(task.run())
        self.assertTrue(task.just_launched)
        # Re-running when already in-game resets just_launched to False
        task.matcher = FakeMatcherByTemplate({'base_btn.png': (50, 50)})
        self.assertTrue(task.run())
        self.assertFalse(task.just_launched)

    def test_launch_respects_timeout(self):
        driver = FakeDriver(screen=np.zeros((900, 1600, 3), dtype=np.uint8))
        task = GameLaunchTask(driver, launch_timeout=0.05)
        task.matcher = FakeMatcherByTemplate({'game_app_large.png': (200, 200)})
        self.assertFalse(task.run())
        self.assertFalse(task.just_launched)

    def test_game_icon_not_found(self):
        driver = FakeDriver(screen=np.zeros((900, 1600, 3), dtype=np.uint8))
        task = GameLaunchTask(driver)
        task.matcher = FakeMatcher(None)
        self.assertFalse(task.run())
        self.assertFalse(task.just_launched)
        self.assertEqual(driver.taps, [])

    def test_screenshot_failed(self):
        driver = FakeDriver(screen=None)
        task = GameLaunchTask(driver)
        self.assertFalse(task.run())
        self.assertFalse(task.just_launched)

    def test_is_on_launcher_and_allow_launch_false(self):
        frame = np.zeros((1600, 900, 3), dtype=np.uint8)
        driver = FakeDriver(screen=frame)
        task = GameLaunchTask(driver)
        task.matcher = FakeMatcherByTemplate({'game_app_large.png': (200, 300)})
        self.assertTrue(task.is_on_launcher(frame))
        self.assertFalse(task.is_on_launcher(None))
        # allow_launch=False must NOT tap the launcher icon
        self.assertFalse(task.run(screen=frame, allow_launch=False))
        self.assertFalse(task.just_launched)
        self.assertEqual(driver.taps, [])

        # When game is already ready, allow_launch=False still returns True
        task.matcher = FakeMatcherByTemplate({'base_btn.png': (100, 100)})
        self.assertFalse(task.is_on_launcher(frame))
        self.assertTrue(task.run(screen=frame, allow_launch=False))
        self.assertFalse(task.just_launched)
        self.assertEqual(driver.taps, [])


class TestPreDetectedInputs(unittest.TestCase):
    """Cycle pre-detection paths: run() reuses the frame/position the engine
    already found instead of taking its own screenshot."""

    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def test_help_trigger_taps_without_screenshot(self):
        driver = FakeDriver()
        task = AllianceHelpTask(driver)
        self.assertTrue(task.run(trigger_pos=(111, 222)))
        self.assertEqual(driver.taps, [(111, 222)])
        self.assertEqual(driver.screenshots, 0)

    def test_exit_stuck_reuses_given_frame(self):
        driver = FakeDriver()
        task = ExitStuckStateTask(driver)
        task.matcher = FakeMatcherByTemplate({'base_btn.png': (100, 100)})
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        self.assertTrue(task.run(screen=frame))
        self.assertEqual(driver.screenshots, 0)
        self.assertEqual(driver.taps, [])

    def test_game_launch_reuses_given_frame(self):
        driver = FakeDriver()
        task = GameLaunchTask(driver)
        task.matcher = FakeMatcherByTemplate({'world_btn.png': (100, 100)})
        self.assertTrue(task.run(screen=np.zeros((1600, 900, 3), dtype=np.uint8)))
        self.assertFalse(task.just_launched)
        self.assertEqual(driver.screenshots, 0)

    def test_lucky_gift_trigger_taps_then_follows_script(self):
        driver = FakeDriver()
        self._orig_save_capture = dt_mod.save_capture
        dt_mod.save_capture = lambda img, prefix='dig', capture_dir=None: 'fake_capture.jpg'
        try:
            task = ScriptedLuckyGiftTask(driver, [
                ('lucky_gift_share_frame.png', True),
                ('gift_open_btn.png', True),
                ('like_btn.png', True),
                ('lucky_gift_list_exit.jpg', True),
                ('go_back_btn.png', True),
            ])
            self.assertTrue(task.run(trigger_pos=(10, 10)))
        finally:
            dt_mod.save_capture = self._orig_save_capture
        self.assertEqual(driver.taps[0], (10, 10))  # notification tap, no screenshot first
        self.assertEqual(task._script, [])  # whole flow consumed
        self.assertEqual(task.last_capture_id, 'fake_capture.jpg')


class ScriptedFlowerTask(SendChatFlowerTask):
    """wait_and_click follows a script of (template_file, result) entries."""

    def __init__(self, driver, script):
        super().__init__(driver)
        self._script = list(script)

    def check_exists(self, template_path, threshold=0.82):
        return None  # no alliance-chat button on the fake screen

    def wait_and_click(self, template_path, timeout=10, interval=0.8):
        if not self._script:
            return False
        expected, result = self._script.pop(0)
        name = os.path.basename(template_path)
        if name != expected:
            raise AssertionError(f"expected click on {expected}, got {name}")
        return result


class TestSendChatFlowerTask(unittest.TestCase):
    def setUp(self):
        self.driver = FakeDriver()
        self._orig_go_to_chat = dt_mod.GoToChatTask

    def tearDown(self):
        dt_mod.GoToChatTask = self._orig_go_to_chat

    def _make_task(self, script, chat_opens=True):
        class FakeGoToChat:
            def __init__(self, driver):
                pass

            def run(self):
                return chat_opens

        dt_mod.GoToChatTask = FakeGoToChat
        return ScriptedFlowerTask(self.driver, script)

    def test_flower_sent_successfully(self):
        task = self._make_task([
            ('send_emoji_btn.png', True),
            ('send_flower_emoji.png', True),
            ('send_msg_btn.png', True),
            ('go_back_btn.png', True),
        ])
        self.assertTrue(task.run())

    def test_flower_button_missing_returns_false(self):
        task = self._make_task([
            ('send_emoji_btn.png', True),
            ('send_flower_emoji.png', False),
        ])
        self.assertFalse(task.run())

    def test_chat_failed_to_open_returns_false(self):
        task = self._make_task([], chat_opens=False)
        self.assertFalse(task.run())


class FakeOCR:
    def __init__(self, texts=None, positions=None):
        self.texts = texts or []
        self.positions = positions or {}
        self.calls = 0

    def extract_texts(self, image, scan_area=None):
        self.calls += 1
        return list(self.texts)

    def check_text_exists(self, image, target_text, scan_area=None):
        self.calls += 1
        return any(target_text in t for t in self.texts)

    def get_text_position(self, image, target_text, scan_area=None):
        self.calls += 1
        return self.positions.get(target_text)


class FakeDetector:
    def __init__(self, detections=None):
        self.detections = detections if detections is not None else []

    def detect(self, img):
        return list(self.detections)


class TestExitStuckPhase1Regressions(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def test_story_skip_taps_bbox_center(self):
        driver = FakeDriver()
        task = ExitStuckStateTask(driver)
        task.matcher = FakeMatcherByTemplate({})
        task.ocr_engine = FakeOCR(positions={'跳過': [700, 40, 820, 90]})
        self.assertTrue(task.run())
        self.assertEqual(driver.taps, [(760, 65)])

    def test_healthy_screen_skips_ocr_completely(self):
        driver = FakeDriver()
        task = ExitStuckStateTask(driver)
        task.matcher = FakeMatcherByTemplate({'base_btn.png': (100, 100)})
        task.ocr_engine = FakeOCR()
        self.assertTrue(task.run())
        self.assertEqual(task.ocr_engine.calls, 0)


class TestDigTaskRegressions(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def _make_dig(self, driver=None, strategy='pre_tap', detections=None):
        task = object.__new__(DigTask)
        task.driver = driver or FakeDriver()
        task.matcher = FakeMatcherByTemplate({})
        task.ocr_engine = FakeOCR()
        task._notifier = None
        task._photo_notifier = None
        task._image_notifier = None
        task.last_capture_id = None
        task.dig_strategy = strategy
        task.capture_dump_dir = '.'
        task.dig_detector = FakeDetector(detections)
        return task

    def test_extract_digits_from_txts_parses_hms_ms_plain_and_invalid(self):
        task = self._make_dig()
        self.assertEqual(task.extract_digits_from_txts(['00:01:23']), 83)
        self.assertEqual(task.extract_digits_from_txts(['00:04']), 4)
        self.assertEqual(task.extract_digits_from_txts(['01 : 05']), 65)
        self.assertEqual(task.extract_digits_from_txts(['12']), 12)
        self.assertEqual(task.extract_digits_from_txts(['12', '34']), -1)
        self.assertEqual(task.extract_digits_from_txts(['no digits here']), -1)
        self.assertEqual(task.extract_digits_from_txts([]), -1)

    def test_run_new_returns_false_when_trigger_missing(self):
        task = self._make_dig()
        nav_called = []
        task.navigate_to_dig_location = lambda: nav_called.append(True) or True
        self.assertFalse(task.run_new(trigger_pos=None))
        self.assertEqual(nav_called, [])

    def test_run_new_aborts_on_step_failures(self):
        task = self._make_dig()
        task.navigate_to_dig_location = lambda: True
        task.go_to_dig = lambda: False
        wait_called = []
        task.wait_and_collect_gift = lambda: wait_called.append(True) or True
        self.assertFalse(task.run_new(trigger_pos=(10, 10)))
        self.assertEqual(wait_called, [])

        task.go_to_dig = lambda: True
        task.wait_and_collect_gift = lambda: True
        task.determine_result = lambda: False
        self.assertFalse(task.run_new(trigger_pos=(10, 10)))

    def test_go_to_dig_taps_yolo_center_and_bounds_retries(self):
        driver = FakeDriver()
        task = self._make_dig(
            driver=driver,
            detections=[{'class_id': 1, 'confidence': 0.9, 'box': [200, 300, 400, 500]}],
        )
        # Never finds dig_btn -> must hit timeout and return False (no infinite recursion)
        self.assertFalse(task.go_to_dig(max_attempts=1, timeout=0.05))
        self.assertEqual(driver.taps, [(300, 400)])

    def test_go_to_dig_and_wait_and_collect_respect_kill_and_deadline(self):
        task = self._make_dig(strategy='pre_tap')
        kill_event.set()
        with self.assertRaises(TaskKilled):
            task.go_to_dig(max_attempts=1, timeout=1.0)
        with self.assertRaises(TaskKilled):
            task.wait_and_collect_gift(timeout=1.0)
        kill_event.clear()

        # Pre-tap deadline exits cleanly
        task.dig_detector = FakeDetector([{'class_id': 1, 'confidence': 0.9, 'box': [10, 10, 20, 20]}])
        self.assertFalse(task.wait_and_collect_gift(timeout=0.05))

        # Check-and-tap deadline exits cleanly
        task.dig_strategy = 'check_and_tap'
        self.assertFalse(task.wait_and_collect_gift(timeout=0.05))

    def test_navigate_to_dig_location_bounded_and_killable(self):
        driver = FakeDriver()
        task = self._make_dig(driver=driver)
        task.gather_captures = lambda: None
        kill_event.set()
        with self.assertRaises(TaskKilled):
            task.navigate_to_dig_location(max_nav_attempts=1, timeout=1.0)
        kill_event.clear()
        self.assertFalse(task.navigate_to_dig_location(max_nav_attempts=1, timeout=0.05))


class TestJoinRallyTaskRegressions(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def test_none_or_disabled_preference_short_circuits_without_tapping(self):
        driver = FakeDriver()
        task = JoinRallyTask(driver, rally_preference=None)
        self.assertFalse(task.run(trigger_pos=(100, 100)))
        self.assertEqual(driver.taps, [])

        disabled_prefs = [{'name': 'DE', 'enabled': False, 'level': 30}]
        task2 = JoinRallyTask(driver, rally_preference=disabled_prefs)
        self.assertFalse(task2.run(trigger_pos=(100, 100)))
        self.assertEqual(driver.taps, [])

    def test_analyze_rally_info_regex_and_single_token_and_slot0_preserved(self):
        driver = FakeDriver()
        task = JoinRallyTask(driver, rally_preference=[{'name': 'DE', 'enabled': True, 'level': 30}])
        task.matcher = FakeMatcherByTemplate({'join_party_btn.png': (500, 450)})

        # Slot 0 returns a single merged token (len==1, no 'Lv.' dot); slot 1 returns empty -> slot 0 preserved
        seq = [['末日精英 Lv26'], []]

        class SeqOCR:
            def extract_texts(self, screen, scan_area=None):
                return seq.pop(0) if seq else []

        task.ocr_engine = SeqOCR()
        res = task.analyze_rally_info()
        self.assertEqual(res, [(MonsterType.DE, 26, True, '')])
        self.assertEqual(task._last_join_positions, [(500, 450)])

    def test_de_level_cap_missing_whitelist_and_go_back_on_failure(self):
        driver = FakeDriver()
        # Omit 'whitelist' key (matches config.example.py) and set DE level cap to 20
        prefs = [{'name': 'DE', 'enabled': True, 'level': 20}]
        task = JoinRallyTask(driver, rally_preference=prefs)
        task.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})

        # DE Lv.26 exceeds cap of 20 -> must NOT join, must tap go_back_btn
        task.analyze_rally_info = lambda: [(MonsterType.DE, 26, True, 'LeaderA')]
        self.assertFalse(task.run(trigger_pos=(800, 1000)))
        self.assertIn((60, 1500), driver.taps)

        # DE Lv.18 within cap, but send_out_btn missing -> taps matched join btn then go_back_btn
        driver2 = FakeDriver()
        task2 = JoinRallyTask(driver2, rally_preference=prefs)
        task2.ocr_engine = FakeOCR()
        task2.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})
        task2._last_join_positions = [(512, 468)]
        task2.analyze_rally_info = lambda: [(MonsterType.DE, 18, True, 'LeaderA')]
        orig_wac = task2.wait_and_click

        def fake_wac(path, timeout=10, interval=0.8, **kwargs):
            if os.path.basename(path) == 'send_out_btn.png':
                return False
            return orig_wac(path, timeout=0.05, interval=0.01)

        task2.wait_and_click = fake_wac
        self.assertFalse(task2.run(trigger_pos=(800, 1000)))
        self.assertIn((512, 468), driver2.taps)
        self.assertIn((60, 1500), driver2.taps)

    def test_analyze_rally_info_raises_on_kill_event(self):
        task = JoinRallyTask(FakeDriver(), rally_preference=[{'name': 'DE', 'enabled': True, 'level': 30}])
        kill_event.set()
        with self.assertRaises(TaskKilled):
            task.analyze_rally_info()

    def test_aborts_without_ocr_when_war_page_does_not_open(self):
        driver = FakeDriver()
        prefs = [{'name': 'DE', 'enabled': True, 'level': 30}]
        task = JoinRallyTask(driver, rally_preference=prefs)
        task.matcher = FakeMatcherByTemplate({})  # go_back_btn.png never appears
        task.ocr_engine = FakeOCR(texts=['World Map'])
        task._sleep = lambda _s: None
        orig_wait = task._wait_for_war_page
        task._wait_for_war_page = lambda timeout=2.0: orig_wait(timeout=0.05)

        analyze_called = []
        orig_analyze = task.analyze_rally_info
        task.analyze_rally_info = lambda: analyze_called.append(True) or orig_analyze()

        self.assertFalse(task.run(trigger_pos=(800, 1000)))
        self.assertEqual(driver.taps, [(800, 1000)])
        self.assertEqual(analyze_called, [])
        self.assertEqual(task.ocr_engine.calls, 0)


class TestPhase2TaskFeatures(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def _make_dig(self, driver=None, detections=None):
        task = object.__new__(DigTask)
        task.driver = driver or FakeDriver()
        task.matcher = FakeMatcherByTemplate({})
        task.ocr_engine = FakeOCR()
        task._notifier = None
        task._photo_notifier = None
        task._image_notifier = None
        task._kill_event = None
        task.last_capture_id = None
        task.dig_strategy = 'pre_tap'
        task.dig_site_present = False
        task.capture_dump_dir = '.'
        task.dig_detector = FakeDetector(detections)
        return task

    def test_dig_camps_at_site_when_no_squad_available(self):
        # 1. go_to_dig() sets dig_site_present=True and dismisses popup when send_out_btn times out
        driver = FakeDriver()
        task = self._make_dig(
            driver=driver,
            detections=[{'class_id': 1, 'confidence': 0.9, 'box': [200, 300, 400, 500]}],
        )
        notes = []
        task.set_notifier(notes.append)
        task.gather_captures = lambda: None
        task._sleep = lambda _s: None
        task.matcher = FakeMatcherByTemplate({'dig_btn.png': (450, 900)})
        task.wait_and_click = lambda path, **kw: False  # send_out_btn.png times out

        self.assertFalse(task.go_to_dig(max_attempts=1, timeout=1.0))
        self.assertTrue(task.dig_site_present)
        self.assertEqual(driver.backs, 1)
        self.assertTrue(any('staying at dig site' in n for n in notes))

        # 2. run_new() proceeds to wait_and_collect_gift + determine_result when dig_site_present=True
        task2 = self._make_dig()
        steps = []
        task2.navigate_to_dig_location = lambda: steps.append('nav') or True

        def fake_go_to_dig():
            steps.append('go_to_dig')
            task2.dig_site_present = True
            return False

        task2.go_to_dig = fake_go_to_dig
        task2.wait_and_collect_gift = lambda: steps.append('wait') or True
        task2.determine_result = lambda: steps.append('result') or True

        orig_flower = dt_mod.SendChatFlowerTask

        class FakeFlower:
            def __init__(self, d):
                pass

            def set_kill_event(self, ev):
                pass

            def run(self):
                steps.append('flower')
                return True

        dt_mod.SendChatFlowerTask = FakeFlower
        try:
            self.assertTrue(task2.run_new(trigger_pos=(10, 10)))
        finally:
            dt_mod.SendChatFlowerTask = orig_flower
        self.assertEqual(steps, ['nav', 'go_to_dig', 'wait', 'result', 'flower'])

        # 3. When dig_site_present=False, run_new() aborts before wait_and_collect_gift
        task3 = self._make_dig()
        task3.navigate_to_dig_location = lambda: True

        def fake_missing():
            task3.dig_site_present = False
            return False

        task3.go_to_dig = fake_missing
        wait_called = []
        task3.wait_and_collect_gift = lambda: wait_called.append(True) or True
        task3.return_to_home = lambda: True
        self.assertFalse(task3.run_new(trigger_pos=(10, 10)))
        self.assertEqual(wait_called, [])

    def test_try_finally_return_to_home_unwind_across_tasks(self):
        # DigTask: unwinds on TaskKilled after navigation, skips on pre-tap short-circuit
        dig = self._make_dig()
        unwinds = []
        dig.return_to_home = lambda: unwinds.append('dig') or True
        self.assertFalse(dig.run_new(trigger_pos=None))
        self.assertEqual(unwinds, [])  # short-circuited before navigation

        def explode_nav():
            raise TaskKilled('killed mid-dig')

        dig.navigate_to_dig_location = explode_nav
        with self.assertRaises(TaskKilled):
            dig.run_new(trigger_pos=(10, 10))
        self.assertEqual(unwinds, ['dig'])

        # JoinRallyTask: unwinds on TaskKilled after tapping trigger_pos; skips when disabled
        rally_disabled = JoinRallyTask(FakeDriver(), rally_preference=[])
        rally_disabled.return_to_home = lambda: unwinds.append('rally_disabled') or True
        self.assertFalse(rally_disabled.run(trigger_pos=(800, 1000)))
        self.assertEqual(unwinds, ['dig'])

        rally = JoinRallyTask(FakeDriver(), rally_preference=[{'name': 'DE', 'enabled': True, 'level': 30}])
        rally._sleep = lambda _s: None
        rally.return_to_home = lambda: unwinds.append('rally') or True
        rally._wait_for_war_page = lambda timeout=2.0: (_ for _ in ()).throw(TaskKilled('killed'))
        with self.assertRaises(TaskKilled):
            rally.run(trigger_pos=(800, 1000))
        self.assertEqual(unwinds, ['dig', 'rally'])

        # LuckyGiftTask: unwinds on exception after navigation
        lucky = LuckyGiftTask(FakeDriver())
        lucky.return_to_home = lambda: unwinds.append('lucky') or True
        lucky.wait_and_click = lambda *a, **kw: (_ for _ in ()).throw(TaskKilled('killed'))
        with self.assertRaises(TaskKilled):
            lucky.run(trigger_pos=(10, 10))
        self.assertEqual(unwinds, ['dig', 'rally', 'lucky'])

        # SendChatFlowerTask: unwinds on TaskKilled after chat opens
        orig_chat = dt_mod.GoToChatTask

        class OkChat:
            def __init__(self, driver):
                pass

            def set_kill_event(self, ev):
                pass

            def run(self):
                return True

        dt_mod.GoToChatTask = OkChat
        try:
            flower = SendChatFlowerTask(FakeDriver())
            flower.return_to_home = lambda: unwinds.append('flower') or True
            flower.check_exists = lambda *a, **kw: (_ for _ in ()).throw(TaskKilled('killed'))
            with self.assertRaises(TaskKilled):
                flower.run()
        finally:
            dt_mod.GoToChatTask = orig_chat
        self.assertEqual(unwinds, ['dig', 'rally', 'lucky', 'flower'])

    def test_return_to_home_works_even_when_kill_event_is_set(self):
        driver = FakeDriver()
        task = LuckyGiftTask(driver)
        # First screenshot shows go_back_btn; second shows base_btn -> stops cleanly
        frames = [
            {'go_back_btn.png': (50, 1500)},
            {'base_btn.png': (100, 100)},
        ]

        class StepMatcher:
            def __init__(self):
                self._idx = 0

            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                cur = frames[min(self._idx, len(frames) - 1)]
                name = os.path.basename(path)
                pos = cur.get(name)
                if name == 'go_back_btn.png' and pos is not None:
                    self._idx += 1
                return pos

        task.matcher = StepMatcher()
        kill_event.set()
        # Must NOT raise TaskKilled while unwinding!
        self.assertTrue(task.return_to_home(max_clicks=3))
        self.assertEqual(driver.taps, [(50, 1500)])

    def test_subtask_kill_event_propagation(self):
        import threading

        custom_ev = threading.Event()
        seen_ev = []
        orig_chat = dt_mod.GoToChatTask

        class CaptureChat:
            def __init__(self, driver):
                pass

            def set_kill_event(self, ev):
                seen_ev.append(ev)

            def run(self):
                return False

        dt_mod.GoToChatTask = CaptureChat
        try:
            flower = SendChatFlowerTask(FakeDriver())
            flower.set_kill_event(custom_ev)
            self.assertFalse(flower.run())
        finally:
            dt_mod.GoToChatTask = orig_chat
        self.assertEqual(seen_ev, [custom_ev])


if __name__ == '__main__':
    unittest.main()
