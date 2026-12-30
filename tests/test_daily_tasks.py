# -*- coding: utf-8 -*-
"""Focused tests for LuckyGiftTask's screen sequence (scripted, no device)."""
import os
import unittest

import numpy as np

import tasks.daily_tasks as dt_mod
from core.cancel import TaskKilled, kill_event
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
        from unittest import mock

        class FailingChat:
            def __init__(self, driver):
                pass

            def run(self):
                return False

        task = ScriptedLuckyGiftTask(self.driver, [
            ('lucky_gift_notification.png', True),
            ('lucky_gift_share_frame.png', False),
        ])
        task._sleep = lambda _s: None
        with mock.patch.object(dt_mod, 'GoToChatTask', FailingChat):
            self.assertFalse(task.run())
        self.assertIsNone(task.last_capture_id)
        self.assertEqual(self.captured_prefixes, [])

    def test_lucky_gift_zero_sleep_fast_match_and_alliance_chat_fallback(self):
        from unittest import mock

        # Part A: Fast 1s match after zero-sleep notification tap — GoToChatTask NEVER called
        taps_a = []

        class SpyDriverA(FakeDriver):
            def tap(self, x, y, jitter=3, sleep_time=0.5):
                taps_a.append((x, y, jitter, sleep_time))
                return True

        task_a = ScriptedLuckyGiftTask(SpyDriverA(), [
            ('lucky_gift_share_frame.png', True),
            ('gift_open_btn.png', True),
            ('like_btn.png', True),
            ('lucky_gift_list_exit.jpg', True),
            ('go_back_btn.png', True),
        ])
        chat_inits_a = []

        class ForbiddenChat:
            def __init__(self, driver):
                chat_inits_a.append(True)

        with mock.patch.object(dt_mod, 'GoToChatTask', ForbiddenChat):
            self.assertTrue(task_a.run(trigger_pos=(650, 1380)))
        self.assertEqual(taps_a[0], (650, 1380, 3, 0.3))
        self.assertEqual(chat_inits_a, [])
        self.assertEqual(task_a.last_capture_id, 'fake_capture.jpg')

        # Part B: Step 1 misses -> Step 2 opens Alliance Chat, dismisses banner (no scroll), scrolls up, matches & opens
        scrolls_b = []
        opened_b = []

        class FallbackChat:
            def __init__(self, driver):
                pass

            def run(self):
                opened_b.append(True)
                return True

            def scrollUp(self):
                scrolls_b.append(True)
                return True

        task_b = ScriptedLuckyGiftTask(FakeDriver(), [
            ('lucky_gift_share_frame.png', False),   # Step 1 fast 1s miss
            ('lucky_gift_share_frame.png', False),   # Step 2 iter 1: miss
            ('notification_close_btn.jpg', True),    # Step 2 iter 1: dismiss broadcast banner (NO scroll)
            ('lucky_gift_share_frame.png', False),   # Step 2 iter 2: miss
            ('notification_close_btn.jpg', False),   # Step 2 iter 2: no banner -> scrollUp()
            ('lucky_gift_share_frame.png', True),    # Step 2 iter 3: match after scroll!
            ('gift_open_btn.png', True),
            ('like_btn.png', True),
            ('lucky_gift_list_exit.jpg', True),
            ('go_back_btn.png', True),
        ])
        task_b._sleep = lambda _s: None
        with mock.patch.object(dt_mod, 'GoToChatTask', FallbackChat):
            self.assertTrue(task_b.run(trigger_pos=(650, 1380)))
        self.assertEqual(opened_b, [True])
        self.assertEqual(len(scrolls_b), 1)
        self.assertEqual(task_b.last_capture_id, 'fake_capture.jpg')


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

    def test_gather_conflict_taps_cancel_from_same_frame(self):
        driver = FakeDriver()
        task = self._make_task(driver, {
            'gather_conflict_cancel_btn.png': (296, 1103),
        })
        self.assertTrue(task.run())
        self.assertEqual(driver.screenshots, 1)
        self.assertEqual(driver.taps, [(296, 1103)])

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

    def test_modal_close_buttons_dismissed_even_when_dimmed_base_btn_matches(self):
        for tmpl, coord in (
            ('dig_result_page_close_btn.png', (845, 213)),
            ('general_close_btn.png', (830, 306)),
            ('lucky_gift_list_exit.jpg', (829, 190)),
        ):
            with self.subTest(template=tmpl):
                driver = FakeDriver()
                task = self._make_task(driver, {
                    'base_btn.png': (802, 1530),
                    tmpl: coord,
                })
                self.assertTrue(task.run())
                self.assertEqual(driver.screenshots, 1)
                self.assertEqual(driver.taps, [coord])

    def test_kill_event_aborts(self):
        kill_event.set()
        task = ExitStuckStateTask(FakeDriver())
        with self.assertRaises(TaskKilled):
            task.run()

    def test_dimmed_scrim_base_and_shop_btn_rejected_as_stuck(self):
        import cv2
        from config import ASSETS_DIR
        from vision.matcher import TemplateMatcher

        base_tpl = cv2.imread(os.path.join(ASSETS_DIR, 'base_btn.png'))
        shop_tpl = cv2.imread(os.path.join(ASSETS_DIR, 'shop_btn.png'))
        self.assertIsNotNone(base_tpl)
        self.assertIsNotNone(shop_tpl)

        def _make_canvas(scale_brightness: float):
            canvas = np.zeros((1600, 900, 3), dtype=np.uint8)
            bh, bw = base_tpl.shape[:2]
            sh, sw = shop_tpl.shape[:2]
            canvas[1450:1450 + bh, 680:680 + bw] = np.clip(
                base_tpl.astype(np.float32) * scale_brightness, 0, 255
            ).astype(np.uint8)
            canvas[10:10 + sh, 700:700 + sw] = np.clip(
                shop_tpl.astype(np.float32) * scale_brightness, 0, 255
            ).astype(np.uint8)
            return canvas

        # Unobstructed HUD buttons -> healthy (returns True without tapping)
        bright_drv = FakeDriver(screen=_make_canvas(1.0))
        bright_task = ExitStuckStateTask(bright_drv)
        bright_task.matcher = TemplateMatcher()
        bright_task.ocr_engine = type(
            'StubOCR', (), {'get_text_position': lambda *a, **k: None, 'check_text_exists': lambda *a, **k: False}
        )()
        self.assertTrue(bright_task.run())
        self.assertEqual(bright_drv.taps, [])

        # Dimmed behind 40% modal scrim -> rejected as stuck (returns False, never blind-taps shop_btn)
        dim_drv = FakeDriver(screen=_make_canvas(0.4))
        dim_task = ExitStuckStateTask(dim_drv)
        dim_task.matcher = TemplateMatcher()
        dim_task.ocr_engine = type(
            'StubOCR', (), {'get_text_position': lambda *a, **k: None, 'check_text_exists': lambda *a, **k: False}
        )()
        self.assertFalse(dim_task.run())
        self.assertEqual(dim_drv.taps, [])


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

    def test_is_game_ready_rejects_dimmed_modal_scrim_buttons(self):
        import cv2
        from config import ASSETS_DIR
        from vision.matcher import TemplateMatcher

        for asset in ('base_btn.png', 'world_btn.png'):
            tpl = cv2.imread(os.path.join(ASSETS_DIR, asset))
            self.assertIsNotNone(tpl)
            th, tw = tpl.shape[:2]

            bright = np.zeros((1600, 900, 3), dtype=np.uint8)
            bright[1450:1450 + th, 680:680 + tw] = tpl

            dimmed = np.zeros((1600, 900, 3), dtype=np.uint8)
            dimmed[1450:1450 + th, 680:680 + tw] = np.clip(
                tpl.astype(np.float32) * 0.4, 0, 255
            ).astype(np.uint8)

            task = GameLaunchTask(FakeDriver(screen=bright))
            task.matcher = TemplateMatcher()
            self.assertTrue(task._is_game_ready(bright), msg=f'{asset} should be ready when bright')
            self.assertFalse(task._is_game_ready(dimmed), msg=f'{asset} should NOT be ready behind modal scrim')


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
        task = ScriptedFlowerTask(self.driver, script)
        task._sleep = lambda _s: None
        task.return_to_home = lambda: True
        return task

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

    def test_go_to_dig_polls_while_loading_and_handles_share_btn_or_timeout(self):
        from unittest import mock

        # Case 1: Map still loading at first, dig object renders at +2.0s -> detects and sends squad
        now = [100.0]
        detect_times = []

        class DelayedDigDetector:
            def detect(self, img):
                detect_times.append(now[0])
                if now[0] >= 102.0:
                    return [{'class_id': 1, 'confidence': 0.92, 'box': [200, 300, 400, 500]}]
                return []

        driver = FakeDriver()
        task = self._make_dig(driver=driver)
        task.dig_detector = DelayedDigDetector()
        task.matcher = FakeMatcherByTemplate({'dig_btn.png': (450, 900)})
        task.wait_and_click = lambda path, timeout=7: path.endswith('send_out_btn.png')
        task._sleep = lambda sec: now.__setitem__(0, now[0] + sec)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            ok = task.go_to_dig(max_attempts=1, timeout=45.0, detect_timeout=6.0)

        self.assertTrue(ok)
        self.assertTrue(task.dig_site_present)
        self.assertEqual(detect_times[-1], 102.0)
        self.assertEqual(driver.taps[0], (300, 400))

        # Case 2: share_btn present -> exits immediately without waiting detect_timeout
        now2 = [200.0]
        notices2 = []
        task2 = self._make_dig(driver=FakeDriver(), detections=[])
        task2.matcher = FakeMatcherByTemplate({'share_btn.png': (450, 900)})
        task2._sleep = lambda sec: now2.__setitem__(0, now2[0] + sec)
        task2._notify = lambda msg: notices2.append(msg)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now2[0]):
            ok2 = task2.go_to_dig(max_attempts=1, timeout=45.0, detect_timeout=6.0)

        self.assertFalse(ok2)
        self.assertEqual(now2[0], 200.0)
        self.assertTrue(any('Already collected' in m for m in notices2))

        # Case 3: Never appears -> polls up to detect_timeout (6.0s), notifies failure once
        now3 = [300.0]
        notices3 = []
        img_notices3 = []
        task3 = self._make_dig(driver=FakeDriver(), detections=[])
        task3._sleep = lambda sec: now3.__setitem__(0, now3[0] + sec)
        task3._notify = lambda msg: notices3.append(msg)
        task3._image_notify = lambda title, img: img_notices3.append(title)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now3[0]):
            ok3 = task3.go_to_dig(max_attempts=1, timeout=45.0, detect_timeout=6.0)

        self.assertFalse(ok3)
        self.assertAlmostEqual(now3[0] - 300.0, 6.0, places=5)
        self.assertTrue(any('No dig object found in go_to_dig' in m for m in notices3))
        self.assertEqual(len(img_notices3), 1)

    def test_dig_target_select_popup_handled_in_go_to_dig_pre_tap_and_determine_result(self):
        from unittest import mock

        # 1. go_to_dig: tapping dig object pops up '您想選擇?' -> taps Excavator option -> dig_btn appears -> succeeds
        driver1 = FakeDriver()
        task1 = self._make_dig(
            driver=driver1,
            detections=[{'class_id': 1, 'confidence': 0.95, 'box': [350, 650, 550, 850]}],
        )
        popup_cleared = [False]

        class PopupThenDigBtnMatcher:
            def find_template(self, img, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if not popup_cleared[0]:
                    if name == 'dig_select_popup_title.png':
                        return (440, 718)
                    if name == 'dig_select_option_excavator.png':
                        popup_cleared[0] = True
                        return (219, 796)
                    return None
                if name == 'dig_btn.png':
                    return (450, 950)
                return None

        task1.matcher = PopupThenDigBtnMatcher()
        task1.wait_and_click = lambda path, timeout=7: path.endswith('send_out_btn.png')
        task1._sleep = lambda _sec: None
        self.assertTrue(task1.go_to_dig(max_attempts=1, timeout=10.0))
        # Tapped YOLO center (450, 750), then Excavator option (219+120=339, 796), then dig_btn (450, 950)
        self.assertEqual(driver1.taps, [(450, 750), (339, 796), (450, 950)])

        # 2. OCR fallback for Drone ('試飛故障') when icon template doesn't match
        driver2 = FakeDriver()
        task2 = self._make_dig(driver=driver2)
        task2.matcher = FakeMatcherByTemplate({'dig_select_popup_title.png': (440, 718)})
        ocr_queries = []

        class DroneOCR:
            def get_text_position(self, img, text):
                ocr_queries.append(text)
                if text == '試飛':
                    return [80, 40, 220, 80]
                return None

        task2.ocr_engine = DroneOCR()
        dummy_screen = np.zeros((1600, 900, 3), dtype=np.uint8)
        self.assertTrue(task2._handle_target_select_popup(dummy_screen, allow_ocr_fallback=True))
        self.assertIn('試飛', ocr_queries)
        # x = 170 + (80+220)//2 = 320, y = (718+20) + (40+80)//2 = 798
        self.assertEqual(driver2.taps, [(320, 798)])

        # 3. Fast path inside pre_tap (allow_ocr_fallback=False, fast_tap=True) never runs OCR, taps Row 1
        driver3 = FakeDriver()
        task3 = self._make_dig(driver=driver3)
        task3.matcher = FakeMatcherByTemplate({'dig_select_popup_title.png': (440, 718)})
        ocr_called = [False]

        class ForbiddenOCR:
            def get_text_position(self, img, text):
                ocr_called[0] = True
                return None

        task3.ocr_engine = ForbiddenOCR()
        with mock.patch.object(dt_mod, 'save_capture') as mock_save:
            self.assertTrue(
                task3._handle_target_select_popup(dummy_screen, allow_ocr_fallback=False, fast_tap=True)
            )
            self.assertTrue(mock_save.called)
        self.assertFalse(ocr_called[0])
        self.assertEqual(driver3.taps, [(440, 796)])

        # 4. determine_result handles '您想選擇?' and then detects reward popup
        driver4 = FakeDriver()
        task4 = self._make_dig(driver=driver4)
        cleared4 = [False]

        class PopupThenResultMatcher:
            def find_template(self, img, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if not cleared4[0]:
                    if name == 'dig_select_popup_title.png':
                        return (440, 718)
                    if name == 'dig_select_option_excavator.png':
                        cleared4[0] = True
                        return (219, 796)
                    return None
                if name == 'dig_result_normal.png':
                    return (450, 500)
                return None

        task4.matcher = PopupThenResultMatcher()
        task4._sleep = lambda _sec: None
        with mock.patch.object(dt_mod, 'save_capture', return_value='cap-1'):
            self.assertTrue(task4.determine_result())
        self.assertEqual(driver4.taps, [(339, 796)])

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

    def test_navigate_to_dig_location_polls_up_to_6s_and_returns_early_on_detect(self):
        from unittest import mock

        now = [100.0]
        detect_times = []

        class DelayedDigDetector:
            def detect(self, img):
                detect_times.append(now[0])
                # Dig object renders at ~4.5s (past old 3.0s cutoff, within new 6.0s load_timeout)
                if now[0] >= 104.5:
                    return [{'class_id': 1, 'confidence': 0.92, 'box': [350, 650, 550, 850]}]
                return []

        task = self._make_dig(driver=FakeDriver())
        task.dig_detector = DelayedDigDetector()
        task.gather_captures = lambda: None
        task.matcher = FakeMatcherByTemplate({'dig_excavator_share_frame.png': (450, 700)})
        task._sleep = lambda sec: now.__setitem__(0, now[0] + sec)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            ok = task.navigate_to_dig_location(max_nav_attempts=1, timeout=90.0)

        self.assertTrue(ok)
        # Kept polling past 3.0s and returned immediately at 4.5s (did NOT wait full 6.0s)
        self.assertEqual(detect_times[-1], 104.5)
        self.assertEqual(now[0], 104.5)
        self.assertGreater(len(detect_times), 6)

        # If dig object never renders in Step 1 (6.0s) and Step 2 chat cannot open, stops cleanly and returns False
        now2 = [200.0]
        detect_times2 = []

        class EmptyDigDetector:
            def detect(self, img):
                detect_times2.append(now2[0])
                return []

        class FailingChat:
            def __init__(self, driver):
                pass

            def run(self):
                return False

        task2 = self._make_dig(driver=FakeDriver())
        task2.dig_detector = EmptyDigDetector()
        task2.gather_captures = lambda: None
        task2.matcher = FakeMatcherByTemplate({'dig_excavator_share_frame.png': (450, 700)})
        task2._sleep = lambda sec: now2.__setitem__(0, now2[0] + sec)

        notes2 = []
        task2.set_notifier(notes2.append)
        with (
            mock.patch.object(dt_mod, 'GoToChatTask', FailingChat),
            mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now2[0]),
        ):
            ok2 = task2.navigate_to_dig_location(max_nav_attempts=1, timeout=90.0)

        self.assertFalse(ok2)
        self.assertAlmostEqual(detect_times2[-1] - 200.0, 6.0, places=5)
        self.assertTrue(any('no excavator/drone detected' in m for m in notes2), notes2)

        # When no share frame is ever found in chat, still reports 'failed to find location share frame'
        class OkChatNoMatch:
            def __init__(self, driver):
                pass

            def run(self):
                return True

            def scrollUp(self):
                return False

        notes3 = []
        task3 = self._make_dig(driver=FakeDriver())
        task3.dig_detector = EmptyDigDetector()
        task3.gather_captures = lambda: None
        task3.matcher = FakeMatcherByTemplate({})
        task3._sleep = lambda _s: None
        task3.set_notifier(notes3.append)
        with mock.patch.object(dt_mod, 'GoToChatTask', OkChatNoMatch):
            ok3 = task3.navigate_to_dig_location(max_nav_attempts=1, timeout=0.05)
        self.assertFalse(ok3)
        self.assertTrue(any('failed to find location share frame' in m for m in notes3), notes3)

    def test_dig_zero_sleep_notification_fast_match_and_alliance_chat_fallback(self):
        from unittest import mock

        # Part A: run_new taps notification with sleep_time=0; Step 1 fast 1s match hits dig_drone_share_frame.png
        # inside CHAT_SHARE_SCAN_AREA WITHOUT ever instantiating GoToChatTask
        taps_a = []
        seen_areas_a = []
        now_a = [100.0]

        class SpyDriverA(FakeDriver):
            def tap(self, x, y, jitter=3, sleep_time=0.5):
                taps_a.append((x, y, jitter, sleep_time))
                return True

        class DroneFastMatcher:
            def find_template(self, img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name in dt_mod.DIG_SHARE_FRAME_TEMPLATES:
                    seen_areas_a.append(scan_area)
                if name == 'dig_drone_share_frame.png':
                    return (420, 680)
                return None

        task_a = self._make_dig(
            driver=SpyDriverA(),
            detections=[{'class_id': 0, 'confidence': 0.95, 'box': [350, 650, 550, 850]}],
        )
        task_a.matcher = DroneFastMatcher()
        task_a._sleep = lambda sec: now_a.__setitem__(0, now_a[0] + sec)
        task_a.go_to_dig = lambda: False  # stop right after navigate_to_dig_location succeeds
        task_a.return_to_home = lambda: True

        chat_inits_a = []

        class ForbiddenChat:
            def __init__(self, driver):
                chat_inits_a.append(True)

        with (
            mock.patch.object(dt_mod, 'GoToChatTask', ForbiddenChat),
            mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now_a[0]),
        ):
            task_a.run_new(trigger_pos=(660, 1390))

        self.assertEqual(taps_a[0], (660, 1390, 3, 0.3))
        self.assertIn((420, 680, 3, 0.2), taps_a)
        self.assertEqual(chat_inits_a, [])
        self.assertTrue(all(a == dt_mod.CHAT_SHARE_SCAN_AREA for a in seen_areas_a), seen_areas_a)

        # Part B: Step 1 fast match misses -> Step 2 opens Alliance Chat, dismisses notification_close_btn.jpg
        # without scrolling, scrolls up, matches dig_excavator_share_frame.png, and loads Excavator
        now_b = [200.0]
        scrolls_b = []
        banners_dismissed = []

        class FallbackChat:
            def __init__(self, driver):
                pass

            def run(self):
                return True

            def scrollUp(self):
                scrolls_b.append(True)
                return True

        class FallbackMatcher:
            def find_template(self, img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                # Only match excavator after 1 scrollUp
                if name == 'dig_excavator_share_frame.png' and len(scrolls_b) >= 1:
                    return (430, 710)
                return None

        task_b = self._make_dig(
            driver=FakeDriver(),
            detections=[{'class_id': 1, 'confidence': 0.93, 'box': [350, 650, 550, 850]}],
        )
        task_b.matcher = FallbackMatcher()
        task_b.gather_captures = lambda: None
        task_b._sleep = lambda sec: now_b.__setitem__(0, now_b[0] + sec)

        def fake_wac(path, timeout=1.0, **kw):
            if os.path.basename(path) == 'notification_close_btn.jpg' and not banners_dismissed:
                banners_dismissed.append(True)
                return True
            return False

        task_b.wait_and_click = fake_wac

        with (
            mock.patch.object(dt_mod, 'GoToChatTask', FallbackChat),
            mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now_b[0]),
        ):
            ok_b = task_b.navigate_to_dig_location(max_nav_attempts=1, timeout=90.0)

        self.assertTrue(ok_b)
        self.assertEqual(banners_dismissed, [True])
        self.assertEqual(len(scrolls_b), 1)
        self.assertIn((430, 710), task_b.driver.taps)

    def test_search_chat_for_share_frame_checks_current_page_then_20_scrolls_and_banner_cap(self):
        from unittest import mock

        # 1. Exhausts 1 initial check + 20 scrollUp() calls = 21 page checks, with 2 banner dismisses NOT consuming scrolls
        poll_checks = []
        scrolls = []
        banners = [0]

        class CountingChat:
            def scrollUp(self):
                scrolls.append(len(poll_checks))
                return True

        task = self._make_dig(driver=FakeDriver())

        def fake_poll(t, paths, timeout=1.0, interval=0.1, scan_area=None):
            poll_checks.append(len(scrolls))
            return False

        def fake_wac(path, timeout=0.5, **kw):
            if os.path.basename(path) == 'notification_close_btn.jpg' and banners[0] < 2:
                banners[0] += 1
                return True
            return False

        task.wait_and_click = fake_wac
        with mock.patch.object(dt_mod, '_poll_and_click_any', side_effect=fake_poll):
            res = dt_mod._search_chat_for_share_frame(
                task, CountingChat(), ['fake_a.png', 'fake_b.png'], max_scrolls=20
            )

        self.assertFalse(res)
        self.assertEqual(len(scrolls), 20)
        self.assertEqual(banners[0], 2)
        # 1 initial check + 2 re-checks after banner dismisses + 20 post-scroll checks = 23 polls,
        # spanning scrolls_done 0..20 (all 21 distinct pages checked!)
        self.assertEqual(len(poll_checks), 23)
        self.assertEqual(poll_checks[0], 0)
        self.assertEqual(poll_checks[-1], 20)

        # 2. Succeeds on the 21st page (right after the 20th scrollUp)
        scrolls2 = []

        class CountingChat2:
            def scrollUp(self):
                scrolls2.append(True)
                return True

        task2 = self._make_dig(driver=FakeDriver())
        task2.wait_and_click = lambda *a, **kw: False
        with mock.patch.object(
            dt_mod, '_poll_and_click_any', side_effect=lambda *a, **kw: len(scrolls2) == 20
        ):
            ok2 = dt_mod._search_chat_for_share_frame(
                task2, CountingChat2(), ['fake_a.png'], max_scrolls=20
            )
        self.assertTrue(ok2)
        self.assertEqual(len(scrolls2), 20)

    def test_pre_tap_compensates_ocr_latency_and_starts_immediately_when_past_lead(self):
        from unittest import mock

        for ocr_text, ocr_delay, expected_pre_sleep in (
            ('00:04', 0.8, 1.7),  # 4.0 - 1.5 - 0.8 = 1.7s
            ('00:04', 2.5, 0.0),  # elapsed (2.5) >= seconds - lead (2.5) -> immediate
            ('00:01', 0.1, 0.0),  # seconds (1) <= lead (1.5) -> immediate
        ):
            now = [1000.0]
            events = []

            class TimingDriver(FakeDriver):
                def tap(self, x, y, jitter=3, sleep_time=0.5):
                    events.append(('tap', x, y, jitter, sleep_time))
                    now[0] += 0.05
                    return True

            class DelayedOCR:
                def extract_texts(self, image, scan_area=None):
                    now[0] += ocr_delay
                    return [ocr_text]

            task = self._make_dig(driver=TimingDriver(), strategy='pre_tap')
            task.ocr_engine = DelayedOCR()
            task._last_counter_snap_ts = None
            notices = []
            task._notifier = notices.append

            def fake_sleep(sec):
                events.append(('sleep', sec))
                now[0] += sec

            task._sleep = fake_sleep

            with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
                ok = task.wait_and_collect_gift(timeout=30.0)

            self.assertTrue(ok, (ocr_text, ocr_delay))
            self.assertTrue(any('4.0s' in n and 'lead 1.5s' in n for n in notices), notices)
            first_tap_idx = next(i for i, e in enumerate(events) if e[0] == 'tap')
            pre_sleeps = [e[1] for e in events[:first_tap_idx] if e[0] == 'sleep']
            if expected_pre_sleep > 0:
                self.assertGreater(len(pre_sleeps), 0)
                self.assertAlmostEqual(sum(pre_sleeps), expected_pre_sleep, places=5)
            else:
                # Must start tapping immediately with zero pre-sleep
                self.assertEqual(first_tap_idx, 0, f'Unexpected pre-sleep for {(ocr_text, ocr_delay)}: {events[:2]}')

    def test_pre_tap_burst_taps_with_human_cadence_and_stops_on_kill(self):
        from unittest import mock

        # 1. MuMu-like driver accepting hold_time: verifies 35-45ms hold_time + 25-55ms gaps at (449, 701) jitter=4
        now = [500.0]
        tap_calls = []
        burst_sleeps = []

        class MuMuBurstDriver(FakeDriver):
            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                tap_calls.append((x, y, jitter, sleep_time, hold_time))
                now[0] += hold_time
                return True

        task = self._make_dig(driver=MuMuBurstDriver(), strategy='pre_tap')
        task._last_counter_snap_ts = None
        task.get_counter_seconds = lambda max_wait=60.0: 1  # immediate burst

        def fake_sleep(sec):
            burst_sleeps.append(sec)
            now[0] += sec

        task._sleep = fake_sleep

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            ok = task.wait_and_collect_gift(timeout=30.0, pre_tap_lead=2.0, pre_tap_duration=4.0)

        self.assertTrue(ok)
        self.assertGreaterEqual(len(tap_calls), 40)
        self.assertTrue(
            all(
                (x, y, j, st) == (dt_mod.DIG_PRE_TAP_DEFAULT_POS[0], dt_mod.DIG_PRE_TAP_DEFAULT_POS[1], dt_mod.DIG_PRE_TAP_JITTER, 0)
                and dt_mod.DIG_PRE_TAP_HOLD_RANGE[0] <= ht <= dt_mod.DIG_PRE_TAP_HOLD_RANGE[1]
                for x, y, j, st, ht in tap_calls
            ),
            tap_calls[:5],
        )
        self.assertTrue(all(0.0 < s <= dt_mod.DIG_PRE_TAP_GAP_RANGE[1] for s in burst_sleeps), burst_sleeps)
        # All sleeps before the last one come strictly from random.uniform(*DIG_PRE_TAP_GAP_RANGE)
        self.assertTrue(
            all(dt_mod.DIG_PRE_TAP_GAP_RANGE[0] <= s <= dt_mod.DIG_PRE_TAP_GAP_RANGE[1] for s in burst_sleeps[:-1]),
            burst_sleeps,
        )
        self.assertGreater(len(set(round(s, 5) for s in burst_sleeps[:-1])), 1)
        # Total burst duration covered >= 4.0s
        self.assertGreaterEqual(now[0] - 500.0, 4.0)

        # 2. TypeError fallback for drivers without hold_time (e.g., AdbDriver)
        adb_calls = []

        class AdbLikeDriver(FakeDriver):
            def tap(self, x, y, jitter=3, sleep_time=0.5):
                adb_calls.append((x, y, jitter, sleep_time))
                return True

        task_adb = self._make_dig(driver=AdbLikeDriver(), strategy='pre_tap')
        self.assertTrue(task_adb._fast_tap(449, 701, jitter=4))
        self.assertEqual(adb_calls, [(449, 701, 4, 0)])

        # 3. Mid-burst kill aborts immediately via _raise_if_killed()
        now2 = [600.0]
        kill_taps = []

        class KillMidBurstDriver(FakeDriver):
            def tap(self, x, y, jitter=3, sleep_time=0.5):
                kill_taps.append((x, y))
                now2[0] += 0.025
                if len(kill_taps) == 3:
                    kill_event.set()
                return True

        task2 = self._make_dig(driver=KillMidBurstDriver(), strategy='pre_tap')
        task2._last_counter_snap_ts = None
        task2.get_counter_seconds = lambda max_wait=60.0: 1

        def killable_sleep(sec):
            if kill_event.is_set():
                raise TaskKilled()
            now2[0] += sec

        task2._sleep = killable_sleep

        try:
            with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now2[0]):
                with self.assertRaises(TaskKilled):
                    task2.wait_and_collect_gift(timeout=30.0, pre_tap_lead=2.0, pre_tap_duration=4.0)
        finally:
            kill_event.clear()

        self.assertEqual(len(kill_taps), 3)

    def test_pre_tap_early_stops_on_reward_popup_with_zero_cadence_overhead(self):
        from unittest import mock

        # seconds=4, elapsed=0, pre_tap_lead=2.0 -> wait_before_tap=2.0, time_to_zero=2.0,
        # check_result_after = tap_start + 1.5
        now = [1000.0]
        tap_times = []
        shot_times = []
        checked_areas = []
        sleep_records = []
        frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        class EarlyStopDriver(FakeDriver):
            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                tap_times.append(now[0])
                now[0] += hold_time
                return True

            def screenshot(self):
                shot_times.append(now[0])
                now[0] += 0.012  # simulate 12ms MuMu capture + ROI match latency
                return frame

        class PopupOnThirdCheckMatcher:
            def __init__(self):
                self.checks = 0

            def find_template(self, img, path, threshold=0.8, scan_area=None):
                checked_areas.append(scan_area)
                if os.path.basename(path) == 'dig_result_normal.png':
                    self.checks += 1
                    if self.checks >= 3:
                        return (448, 491)
                return None

        task = self._make_dig(driver=EarlyStopDriver(), strategy='pre_tap')
        task.matcher = PopupOnThirdCheckMatcher()
        task._last_counter_snap_ts = None
        task.get_counter_seconds = lambda max_wait=60.0: 4

        def fake_sleep(sec):
            sleep_records.append((now[0], sec))
            now[0] += sec

        task._sleep = fake_sleep

        # Pin random.uniform: hold_time=0.038, gap=0.025
        def fake_uniform(a, b):
            return 0.038 if (a, b) == dt_mod.DIG_PRE_TAP_HOLD_RANGE else 0.025

        with (
            mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]),
            mock.patch.object(dt_mod.random, 'uniform', side_effect=fake_uniform),
        ):
            ok = task.wait_and_collect_gift(timeout=30.0, pre_tap_lead=2.0, pre_tap_duration=4.0)

        self.assertTrue(ok)
        self.assertIs(task._pre_tap_result_img, frame)
        tap_start = 1002.0  # after 2.0s pre-wait polling
        check_after = tap_start + 1.5  # 1003.5
        # 1. Zero result-popup screenshots taken during the burst before check_result_after
        burst_shots = [ts for ts in shot_times if ts >= tap_start]
        self.assertEqual(len(burst_shots), 3)
        self.assertTrue(all(ts >= check_after for ts in burst_shots), burst_shots)
        # 2. Every result check during the burst used the tight DIG_RESULT_SCAN_AREA ROI
        result_checked_areas = [a for a in checked_areas if a == dt_mod.DIG_RESULT_SCAN_AREA]
        self.assertGreaterEqual(len(result_checked_areas), 3)
        # 3. Check latency (0.012s) was subtracted from gap (0.025s) -> sleep after non-matching checks is ~0.013s
        post_check_sleeps = [sec for t_before, sec in sleep_records if t_before >= check_after]
        self.assertEqual(len(post_check_sleeps), 2)
        for s in post_check_sleeps:
            self.assertAlmostEqual(s, 0.013, places=5)
        # 4. Burst stopped immediately on 3rd check — well before tap_start + 4.0s, with zero taps after popup
        self.assertLess(now[0], tap_start + 2.5)
        self.assertLess(tap_times[-1], burst_shots[-1])

    def test_pre_tap_dismisses_target_select_popup_and_reuses_early_stop_frame_in_determine_result(self):
        from unittest import mock

        now = [3000.0]
        tap_coords = []
        popup_frame = np.full((1600, 900, 3), 77, dtype=np.uint8)
        select_frame = np.full((1600, 900, 3), 11, dtype=np.uint8)
        clean_frame = np.full((1600, 900, 3), 22, dtype=np.uint8)

        class PopupBurstDriver(FakeDriver):
            def __init__(self):
                super().__init__()
                self.post_burst_shots = 0

            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                tap_coords.append((x, y))
                now[0] += hold_time
                return True

            def screenshot(self):
                self.screenshots += 1
                if self.screenshots == 1:
                    return select_frame  # check 1: '您想選擇?' target select popup appears
                if self.screenshots == 2:
                    return popup_frame   # check 2: dig_result_normal appears -> early stop!
                self.post_burst_shots += 1
                return clean_frame       # determine_result overlay unwind

        class SelectThenPopupMatcher:
            def find_template(self, img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if img is select_frame:
                    if name == 'dig_select_popup_title.png':
                        return (440, 718)
                    if name == 'dig_select_option_excavator.png':
                        return (219, 796)
                if name == 'dig_result_normal.png' and img is popup_frame:
                    return (448, 491)
                return None

        drv = PopupBurstDriver()
        task = self._make_dig(driver=drv, strategy='pre_tap')
        task.matcher = SelectThenPopupMatcher()
        task._last_counter_snap_ts = None
        task.get_counter_seconds = lambda max_wait=60.0: 0  # immediate check_result_after=tap_start
        task._sleep = lambda sec: now.__setitem__(0, now[0] + sec)

        # Ensure OCR is NEVER invoked inside pre_tap burst or when cached early-stop frame is reused
        class ForbidOCR:
            def extract_texts(self, *a, **kw):
                raise AssertionError('OCR must not run during pre_tap popup dismiss or cached frame reuse')

            def get_text_position(self, *a, **kw):
                raise AssertionError('OCR must not run during pre_tap popup dismiss')

        task.ocr_engine = ForbidOCR()

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            self.assertTrue(task.wait_and_collect_gift(timeout=10.0, pre_tap_lead=1.5, pre_tap_duration=4.0))

        # Tap 1 used default (449, 701); check 1 dismissed '您想選擇?' by tapping Excavator option (339, 796);
        # Tap 3 resumed default (449, 701) -> check 2 detected reward popup and stopped early
        self.assertEqual(tap_coords[0], dt_mod.DIG_PRE_TAP_DEFAULT_POS)
        self.assertEqual(tap_coords[1], (339, 796))
        self.assertEqual(tap_coords[2], dt_mod.DIG_PRE_TAP_DEFAULT_POS)
        self.assertIs(task._pre_tap_result_img, popup_frame)

        saved_imgs = []
        with mock.patch.object(dt_mod, 'save_capture', side_effect=lambda im, *a, **kw: saved_imgs.append(im) or 'cap-ok'):
            self.assertTrue(task.determine_result())

        # determine_result saved the exact popup_frame from early_stop, cleared cache, and ran overlay cleanup
        self.assertEqual(len(saved_imgs), 1)
        self.assertIs(saved_imgs[0], popup_frame)
        self.assertIsNone(task._pre_tap_result_img)
        self.assertEqual(drv.post_burst_shots, 1)

    def test_pre_tap_mocked_get_counter_seconds_falls_back_to_zero_elapsed(self):
        from unittest import mock

        now = [2000.0]
        sleeps = []

        class FastDriver(FakeDriver):
            def tap(self, x, y, jitter=3, sleep_time=0.5):
                now[0] += 0.5
                return True

        task = self._make_dig(driver=FastDriver(), strategy='pre_tap')
        # Stale timestamp from a previous cycle must be cleared before calling get_counter_seconds
        task._last_counter_snap_ts = 100.0
        task.get_counter_seconds = lambda max_wait=60.0: 4

        def fake_sleep(sec):
            sleeps.append(sec)
            now[0] += sec

        task._sleep = fake_sleep

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            ok = task.wait_and_collect_gift(timeout=30.0, pre_tap_duration=1.0)

        self.assertTrue(ok)
        self.assertIsNone(task._last_counter_snap_ts)
        # Fallback elapsed=0.0 -> wait_before_tap = 4 - 1.5 = 2.5s (polled in 50ms slices)
        self.assertGreater(len(sleeps), 1)
        self.assertAlmostEqual(now[0] - 2000.0, 2.5 + 1.0, delta=0.55)

    def test_determine_result_rescues_gift_available_before_closing_and_succeeds(self):
        from unittest import mock

        frame_gift = np.full((1600, 900, 3), 10, dtype=np.uint8)
        frame_result = np.full((1600, 900, 3), 20, dtype=np.uint8)
        frame_clean = np.full((1600, 900, 3), 30, dtype=np.uint8)
        frames = [frame_gift, frame_result, frame_clean]
        actions = []

        class RescueDriver(FakeDriver):
            def screenshot(self):
                self.screenshots += 1
                return frames.pop(0) if frames else frame_clean

            def tap(self, x, y, jitter=3, sleep_time=0.5):
                actions.append(('tap', x, y, jitter, sleep_time))
                return True

            def press_back(self):
                actions.append(('press_back',))
                return True

        class RescueMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                val = int(screen[0, 0, 0])
                if val == 10:
                    if name == 'gift_available.png':
                        return (440, 680)
                    if name == 'dig_result_page_close_btn.png':
                        return (830, 190)  # must NOT be tapped before rescue!
                    return None
                if val == 20 and name == 'dig_result_normal.png':
                    return (450, 500)
                return None

        task = self._make_dig(driver=RescueDriver(), strategy='pre_tap')
        task.matcher = RescueMatcher()
        task._sleep = lambda _s: None
        notices = []
        task._notifier = notices.append

        with mock.patch.object(dt_mod, 'save_capture', return_value='rescued_capture.jpg'):
            ok = task.determine_result()

        self.assertTrue(ok)
        self.assertEqual(task.last_capture_id, 'rescued_capture.jpg')
        # First action MUST be tapping gift_available.png (not close or back), then press_back after result
        self.assertEqual(actions, [('tap', 440, 680, 4, 0.2), ('press_back',)])
        self.assertTrue(any('gift_available still present' in n for n in notices), notices)
        self.assertTrue(any('Gift collected successfully' in n for n in notices), notices)

    def test_determine_result_fails_cleanly_without_spurious_taps_when_no_gift_or_result(self):
        from unittest import mock

        now = [100.0]

        class QuietDriver(FakeDriver):
            def __init__(self):
                super().__init__()
                self.back_presses = 0

            def press_back(self):
                self.back_presses += 1
                return True

        driver = QuietDriver()
        task = self._make_dig(driver=driver, strategy='pre_tap')
        task.matcher = FakeMatcherByTemplate({})
        notices = []
        task._notifier = notices.append

        def fake_sleep(sec):
            now[0] += sec

        task._sleep = fake_sleep

        img_notices = []
        task._image_notifier = lambda text, img: img_notices.append((text, img))

        with (
            mock.patch('tasks.base_task.time.monotonic', side_effect=lambda: now[0]),
            mock.patch.object(dt_mod, 'save_capture', return_value='dig_fail_test.jpg') as mock_save,
        ):
            ok = task.determine_result()

        self.assertFalse(ok)
        self.assertIsNone(task.last_capture_id)
        self.assertEqual(driver.taps, [])
        self.assertEqual(driver.back_presses, 0)
        self.assertIn('[Dig Task] Gift collect failed', notices)
        mock_save.assert_called_once()
        self.assertEqual(mock_save.call_args[0][1], 'dig_fail')
        self.assertEqual(len(img_notices), 1)

    def test_determine_result_dismisses_stacked_overlays_on_failure(self):
        from unittest import mock

        frame_fail = np.full((1600, 900, 3), 10, dtype=np.uint8)
        frame_layer1 = np.full((1600, 900, 3), 20, dtype=np.uint8)
        frame_layer2 = np.full((1600, 900, 3), 30, dtype=np.uint8)
        frame_layer3 = np.full((1600, 900, 3), 40, dtype=np.uint8)
        frame_clean = np.full((1600, 900, 3), 50, dtype=np.uint8)
        frames = [frame_fail, frame_layer1, frame_layer2, frame_layer3, frame_clean]

        class SeqDriver(FakeDriver):
            def __init__(self):
                super().__init__()
                self.back_presses = 0

            def screenshot(self):
                self.screenshots += 1
                return frames.pop(0) if frames else frame_clean

            def press_back(self):
                self.back_presses += 1
                return True

        class StackedMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                val = int(screen[0, 0, 0])
                if val in (20, 30, 40) and name == 'general_close_btn.png':
                    return (830, 306)
                return None

        driver = SeqDriver()
        task = self._make_dig(driver=driver, strategy='pre_tap')
        task.matcher = StackedMatcher()
        task._try_rescue_gift = lambda img=None, timeout=1.5: False
        task._sleep = lambda _s: None

        with mock.patch.object(dt_mod, 'save_capture', return_value='dig_fail_stacked.jpg'):
            ok = task.determine_result()

        self.assertFalse(ok)
        self.assertEqual(driver.taps, [(830, 306), (830, 306), (830, 306)])
        self.assertEqual(driver.back_presses, 0)
        self.assertEqual(frames, [])

    def test_determine_result_close_loop_respects_kill_event(self):
        from unittest import mock

        driver = FakeDriver()
        task = self._make_dig(driver=driver, strategy='pre_tap')
        task.matcher = FakeMatcherByTemplate({'general_close_btn.png': (830, 306)})
        task._try_rescue_gift = lambda img=None, timeout=1.5: False

        def kill_on_first_tap(x, y, jitter=3, sleep_time=0.5):
            driver.taps.append((x, y))
            kill_event.set()
            return True

        driver.tap = kill_on_first_tap

        with (
            mock.patch.object(dt_mod, 'save_capture', return_value='dig_fail_kill.jpg'),
            self.assertRaises(TaskKilled),
        ):
            task.determine_result()
        self.assertEqual(driver.taps, [(830, 306)])

    def test_determine_result_returns_true_and_warns_when_save_capture_fails(self):
        from unittest import mock

        driver = FakeDriver()
        task = self._make_dig(driver=driver, strategy='pre_tap')
        task.matcher = FakeMatcherByTemplate({'dig_result_normal.png': (450, 500)})
        notices = []
        task.set_notifier(notices.append)

        with mock.patch.object(dt_mod, 'save_capture', return_value=None):
            ok = task.determine_result()

        self.assertTrue(ok)
        self.assertIsNone(task.last_capture_id)
        self.assertIn('[Dig Task] Gift collected successfully', notices)
        self.assertTrue(any('failed to save reward screenshot' in n for n in notices), notices)

    def test_determine_result_confirms_share_modal_and_already_claimed_toast_via_ocr_fallback(self):
        from unittest import mock

        class ScriptOCR:
            def __init__(self, texts):
                self.texts = texts

            def extract_texts(self, img, scan_area=None):
                return list(self.texts)

        # 1. Share modal ('分享') WITH general_close_btn -> confirmed collected
        drv1 = FakeDriver()
        t1 = self._make_dig(driver=drv1, strategy='pre_tap')
        t1.matcher = FakeMatcherByTemplate({'general_close_btn.png': (830, 306)})
        t1.ocr_engine = ScriptOCR(['分享', '[DGET] 莫忘Dont forget'])
        t1._try_rescue_gift = lambda img=None, timeout=1.5: False
        notices1 = []
        t1.set_notifier(notices1.append)
        with mock.patch.object(dt_mod, 'save_capture', return_value='share_cap.jpg'):
            self.assertTrue(t1.determine_result())
        self.assertEqual(t1.last_capture_id, 'share_cap.jpg')
        self.assertIn('[Dig Task] Gift collected successfully', notices1)

        # 2. Stray '分享' WITHOUT general_close_btn -> NOT a false positive
        drv2 = FakeDriver()
        t2 = self._make_dig(driver=drv2, strategy='pre_tap')
        t2.matcher = FakeMatcherByTemplate({})
        t2.ocr_engine = ScriptOCR(['分享'])
        t2._try_rescue_gift = lambda img=None, timeout=1.5: False
        with mock.patch.object(dt_mod, 'save_capture', return_value='fail_cap.jpg'):
            self.assertFalse(t2.determine_result())

        # 3. '已領取，每人只能領取1次獎勵' / '只能領取' toast covering banner -> confirmed collected
        drv3 = FakeDriver()
        t3 = self._make_dig(driver=drv3, strategy='pre_tap')
        t3.matcher = FakeMatcherByTemplate({})
        t3.ocr_engine = ScriptOCR(['莓人只能領取1次獎勵'])
        t3._try_rescue_gift = lambda img=None, timeout=1.5: False
        with mock.patch.object(dt_mod, 'save_capture', return_value='toast_cap.jpg'):
            self.assertTrue(t3.determine_result())
        self.assertEqual(t3.last_capture_id, 'toast_cap.jpg')
        self.assertEqual(drv3.backs, 1)

    def test_determine_result_skips_press_back_when_share_btn_visible_on_world_map(self):
        from unittest import mock

        class ScriptOCR:
            def __init__(self, texts):
                self.texts = texts

            def extract_texts(self, img, scan_area=None):
                return list(self.texts)

        # Bare world map + floating '已領取' toast with share_btn.png visible ->
        # must NOT press_back() (would open Android "Exit game?" modal).
        drv = FakeDriver()
        task = self._make_dig(driver=drv, strategy='pre_tap')
        task.matcher = FakeMatcherByTemplate({'share_btn.png': (450, 740)})
        task.ocr_engine = ScriptOCR(['已領取，每人只能領取1次獎勵'])
        task._try_rescue_gift = lambda img=None, timeout=1.5: False
        with mock.patch.object(dt_mod, 'save_capture', return_value='world_toast_cap.jpg'):
            self.assertTrue(task.determine_result())
        self.assertEqual(task.last_capture_id, 'world_toast_cap.jpg')
        self.assertEqual(drv.backs, 0)

    def test_pre_tap_re_verifies_suspicious_ocr_drop_before_bursting(self):
        from unittest import mock

        now = [1000.0]
        # Simulates 22s -> glitchy '1' -> re-verify returns 18s -> later 5s -> burst
        readings = iter([22, 1, 18, 5])
        taps = []

        class TapDriver(FakeDriver):
            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                taps.append((now[0], x, y))
                now[0] += hold_time
                return True

        task = self._make_dig(driver=TapDriver(), strategy='pre_tap')

        def fake_counter(max_wait=60.0):
            task._last_counter_snap_ts = now[0]
            now[0] += 0.25
            return next(readings)

        def fake_sleep(sec):
            now[0] += sec

        task.get_counter_seconds = fake_counter
        task._sleep = fake_sleep

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            ok = task.wait_and_collect_gift(timeout=60.0, pre_tap_lead=1.5, pre_tap_duration=1.0)

        self.assertTrue(ok)
        # First tap must happen AFTER the 18s wait_step + 5s pre-wait, NOT immediately after the glitchy '1'
        self.assertGreater(len(taps), 0)
        self.assertGreater(taps[0][0], 1008.0)

    def test_pre_tap_polls_gift_available_during_wait_and_taps_immediately_when_accelerated(self):
        from unittest import mock

        now = [1000.0]
        taps = []
        poll_calls = [0]

        class AccelDriver(FakeDriver):
            def screenshot(self):
                now[0] += 0.01
                return np.zeros((1600, 900, 3), dtype=np.uint8)

            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                taps.append((now[0], x, y))
                now[0] += hold_time
                return True

        class EarlyGiftMatcher:
            def find_template(self, img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'gift_available.png':
                    poll_calls[0] += 1
                    # Gift appears early on the 3rd poll (~0.15s into a 3.5s wait)
                    if poll_calls[0] >= 3:
                        return (442, 718)
                if name == 'dig_result_normal.png':
                    # Immediately stop after first tap
                    return (450, 490)
                return None

        task = self._make_dig(driver=AccelDriver(), strategy='pre_tap')
        task.matcher = EarlyGiftMatcher()
        task.get_counter_seconds = lambda max_wait=60.0: 5
        task._sleep = lambda sec: now.__setitem__(0, now[0] + sec)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            ok = task.wait_and_collect_gift(timeout=30.0, pre_tap_lead=1.5, pre_tap_duration=4.0)

        self.assertTrue(ok)
        self.assertEqual(len(taps), 1)
        # Tapped the detected gift position well before the 3.5s pre-wait would have ended
        self.assertEqual((taps[0][1], taps[0][2]), (442, 718))
        self.assertLess(taps[0][0], 1001.0)

    def test_pre_tap_rescues_gift_available_when_get_counter_seconds_returns_minus_one(self):
        driver = FakeDriver()
        task = self._make_dig(driver=driver, strategy='pre_tap')
        task.matcher = FakeMatcherByTemplate({'gift_available.png': (442, 685)})
        task._sleep = lambda _s: None
        task.get_counter_seconds = lambda max_wait=60.0: -1

        ok = task.wait_and_collect_gift(timeout=10.0)

        self.assertTrue(ok)
        self.assertEqual(driver.taps, [(442, 685)])

    def test_pre_tap_get_counter_seconds_checks_gift_before_ocr_and_locks_pos(self):
        from unittest import mock

        now = [4000.0]
        tap_coords = []
        seen_thresholds = []

        class PosDriver(FakeDriver):
            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                tap_coords.append((x, y))
                now[0] += hold_time
                return True

        class GiftFirstMatcher:
            def find_template(self, img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'gift_available.png':
                    seen_thresholds.append(threshold)
                    return (455, 694)
                if name == 'dig_result_normal.png':
                    return (450, 490)
                return None

        class ForbidOCR:
            def extract_texts(self, *a, **kw):
                raise AssertionError('OCR must not run when gift_available.png is already visible')

        task = self._make_dig(driver=PosDriver(), strategy='pre_tap')
        task.matcher = GiftFirstMatcher()
        task.ocr_engine = ForbidOCR()
        task._sleep = lambda sec: now.__setitem__(0, now[0] + sec)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            ok = task.wait_and_collect_gift(timeout=10.0)

        self.assertTrue(ok)
        self.assertEqual(tap_coords, [(455, 694)])
        self.assertIn(dt_mod.DIG_GIFT_MATCH_THRESHOLD, seen_thresholds)
        self.assertIsNone(task._last_gift_pos)

    def test_check_and_tap_fast_poll_steady_tap_and_post_tap_branches(self):
        from unittest import mock

        # Case 1: 45ms subtract-latency poll, threshold=0.78, steady hold 48-58ms,
        #         result already visible at +280ms -> NO backup tap, no _pre_tap_result_img cache
        now1 = [100.0]
        sleeps1 = []
        taps1 = []
        thresholds1 = []
        frame_wait = np.full((1600, 900, 3), 1, dtype=np.uint8)
        frame_gift = np.full((1600, 900, 3), 2, dtype=np.uint8)
        frame_res = np.full((1600, 900, 3), 3, dtype=np.uint8)
        shots1 = [None, frame_wait, frame_gift, frame_res]

        class CheckDriver1(FakeDriver):
            def screenshot(self):
                now1[0] += 0.010
                return shots1.pop(0) if shots1 else frame_res

            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                taps1.append((x, y, jitter, sleep_time, hold_time))
                now1[0] += hold_time
                return True

        class CheckMatcher1:
            def find_template(self, img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                val = int(img[0, 0, 0])
                if name == 'gift_available.png':
                    thresholds1.append(threshold)
                    if val == 2:
                        return (449, 700)
                if name == 'dig_result_normal.png' and val == 3:
                    return (450, 490)
                return None

        t1 = self._make_dig(driver=CheckDriver1(), strategy='check_and_tap')
        t1.matcher = CheckMatcher1()
        t1._sleep = lambda sec: (sleeps1.append(sec), now1.__setitem__(0, now1[0] + sec))

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now1[0]):
            self.assertTrue(t1.wait_and_collect_gift(timeout=10.0))

        self.assertEqual(len(taps1), 1)
        self.assertEqual(taps1[0][:4], (449, 700, dt_mod.DIG_PRE_TAP_JITTER, 0))
        self.assertTrue(dt_mod.DIG_CHECK_HOLD_RANGE[0] <= taps1[0][4] <= dt_mod.DIG_CHECK_HOLD_RANGE[1])
        self.assertTrue(all(th == dt_mod.DIG_GIFT_MATCH_THRESHOLD for th in thresholds1))
        # First None screenshot still slept 45ms (no busy-spin); 2nd frame slept 45-10=35ms
        self.assertAlmostEqual(sleeps1[0], dt_mod.DIG_CHECK_POLL_INTERVAL, places=5)
        self.assertAlmostEqual(sleeps1[1], dt_mod.DIG_CHECK_POLL_INTERVAL - 0.010, places=5)
        self.assertIsNone(t1._pre_tap_result_img)

        # Case 2: gift_available persists at +280ms -> sends exactly 1 backup tap
        now2 = [200.0]
        taps2 = []

        class CheckDriver2(FakeDriver):
            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                taps2.append((x, y, hold_time))
                now2[0] += hold_time
                return True

        t2 = self._make_dig(driver=CheckDriver2(), strategy='check_and_tap')
        t2.matcher = FakeMatcherByTemplate({'gift_available.png': (450, 702)})
        t2._sleep = lambda sec: now2.__setitem__(0, now2[0] + sec)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now2[0]):
            self.assertTrue(t2.wait_and_collect_gift(timeout=10.0))

        self.assertEqual(len(taps2), 2)

        # Case 3: first tap returns False (driver hiccup) -> retries next poll instead of returning True
        now3 = [300.0]
        tap_results3 = [False, True]
        taps3 = []

        class FlakyTapDriver(FakeDriver):
            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                res = tap_results3.pop(0) if tap_results3 else True
                taps3.append(res)
                now3[0] += hold_time
                return res

        t3 = self._make_dig(driver=FlakyTapDriver(), strategy='check_and_tap')
        t3.matcher = FakeMatcherByTemplate({
            'gift_available.png': (449, 701),
            'dig_result_normal.png': (450, 490),
        })
        t3._sleep = lambda sec: now3.__setitem__(0, now3[0] + sec)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now3[0]):
            self.assertTrue(t3.wait_and_collect_gift(timeout=10.0))

        self.assertEqual(taps3, [False, True])

    def test_check_and_tap_split_deadlock_check_share_5s_and_two_frame_yolo_confirm(self):
        from unittest import mock

        # Case 1: single DigType.UN at +5s (crate transition) does NOT abort;
        #         gift_available appears at +5.8s (< 1.5s confirm) -> collects cleanly!
        now1 = [1000.0]
        taps1 = []
        yolo_times1 = []

        class TransitionDetector:
            def detect(self, img):
                yolo_times1.append(now1[0])
                return []  # UN during crate transition

        class TransitionMatcher:
            def find_template(self, img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'gift_available.png' and now1[0] >= 1005.8:
                    return (449, 701)
                if name == 'dig_result_normal.png' and now1[0] >= 1005.8:
                    return (450, 490)
                return None

        class TransitionDriver(FakeDriver):
            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                taps1.append((now1[0], x, y))
                now1[0] += hold_time
                return True

        t1 = self._make_dig(driver=TransitionDriver(), strategy='check_and_tap')
        t1.dig_detector = TransitionDetector()
        t1.matcher = TransitionMatcher()
        t1._sleep = lambda sec: now1.__setitem__(0, now1[0] + sec)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now1[0]):
            self.assertTrue(t1.wait_and_collect_gift(timeout=30.0))

        self.assertEqual(len(yolo_times1), 1)
        self.assertGreaterEqual(yolo_times1[0], 1005.0)
        self.assertEqual(len(taps1), 1)

        # Case 2: two consecutive DigType.UN checks >= 1.5s apart -> aborts cleanly
        now2 = [2000.0]
        yolo_times2 = []
        notices2 = []

        class AlwaysUnDetector:
            def detect(self, img):
                yolo_times2.append(now2[0])
                return []

        t2 = self._make_dig(driver=FakeDriver(), strategy='check_and_tap')
        t2.dig_detector = AlwaysUnDetector()
        t2.matcher = FakeMatcherByTemplate({})
        t2._notifier = notices2.append
        t2._sleep = lambda sec: now2.__setitem__(0, now2[0] + sec)

        with (
            mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now2[0]),
            mock.patch.object(dt_mod, 'save_capture', return_value='cap'),
        ):
            self.assertFalse(t2.wait_and_collect_gift(timeout=30.0))

        self.assertEqual(len(yolo_times2), 2)
        self.assertGreaterEqual(yolo_times2[1] - yolo_times2[0], 1.5)
        self.assertTrue(any('gift collected before able to collect' in n for n in notices2))

        # Case 3: share_btn.png spotted at +5s -> aborts without waiting for 2nd YOLO
        now3 = [3000.0]
        notices3 = []
        t3 = self._make_dig(
            driver=FakeDriver(),
            detections=[{'class_id': 1, 'confidence': 0.9, 'box': [350, 650, 550, 850]}],
            strategy='check_and_tap',
        )
        t3.matcher = FakeMatcherByTemplate({'share_btn.png': (450, 740)})
        t3._notifier = notices3.append
        t3._sleep = lambda sec: now3.__setitem__(0, now3[0] + sec)

        with (
            mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now3[0]),
            mock.patch.object(dt_mod, 'save_capture', return_value='cap'),
        ):
            self.assertFalse(t3.wait_and_collect_gift(timeout=30.0))

        self.assertGreaterEqual(now3[0], 3005.0)
        self.assertLess(now3[0], 3005.5)
        self.assertTrue(any('gift collected before able to collect' in n for n in notices3))

    def test_go_to_dig_in_place_retap_when_dig_btn_swallowed_and_early_exit_on_gift(self):
        from unittest import mock

        # Case 1: first dig_btn tap swallowed -> 1.5s wait fails -> dig_btn still visible ->
        #         re-taps dig_btn once in-place (NO outer YOLO retry!) -> 2nd send_out_btn succeeds
        now1 = [100.0]
        wac_calls1 = []
        detect_calls1 = [0]

        class CountingDetector:
            def detect(self, img):
                detect_calls1[0] += 1
                return [{'class_id': 1, 'confidence': 0.95, 'box': [350, 650, 550, 850]}]

        driver1 = FakeDriver()
        t1 = self._make_dig(driver=driver1)
        t1.dig_detector = CountingDetector()
        t1.matcher = FakeMatcherByTemplate({'dig_btn.png': (450, 950)})
        t1._sleep = lambda sec: now1.__setitem__(0, now1[0] + sec)

        def fake_wac1(path, timeout=7):
            wac_calls1.append((os.path.basename(path), timeout))
            now1[0] += min(timeout, 1.5)
            return len(wac_calls1) >= 2  # 1st fails, 2nd succeeds after in-place retap

        t1.wait_and_click = fake_wac1

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now1[0]):
            ok1 = t1.go_to_dig(max_attempts=3, timeout=45.0)

        self.assertTrue(ok1)
        self.assertEqual(detect_calls1[0], 1)  # never re-entered outer YOLO loop
        self.assertEqual(driver1.taps, [(450, 750), (450, 950), (450, 950)])
        self.assertEqual(len(wac_calls1), 2)
        self.assertAlmostEqual(wac_calls1[0][1], 1.5, places=5)
        self.assertAlmostEqual(wac_calls1[1][1], 5.5, places=5)

        # Case 2: dig finished while tapping dig_btn (gift_available already visible, dig_btn gone) ->
        #         skips the 5.5s second wait and returns False with dig_site_present=True
        now2 = [200.0]
        wac_calls2 = []
        tapped_btn = [False]

        class GiftUpMatcher:
            def find_template(self, img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if not tapped_btn[0] and name == 'dig_btn.png':
                    return (450, 950)
                if tapped_btn[0] and name == 'gift_available.png':
                    return (449, 701)
                return None

        class TrackDriver(FakeDriver):
            def tap(self, x, y, jitter=3, sleep_time=0.5):
                if (x, y) == (450, 950):
                    tapped_btn[0] = True
                return super().tap(x, y, jitter=jitter, sleep_time=sleep_time)

        driver2 = TrackDriver()
        t2 = self._make_dig(
            driver=driver2,
            detections=[{'class_id': 1, 'confidence': 0.95, 'box': [350, 650, 550, 850]}],
        )
        t2.matcher = GiftUpMatcher()
        t2.gather_captures = lambda: None
        t2._sleep = lambda sec: now2.__setitem__(0, now2[0] + sec)

        def fake_wac2(path, timeout=7):
            wac_calls2.append((os.path.basename(path), timeout))
            now2[0] += timeout
            return False

        t2.wait_and_click = fake_wac2

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now2[0]):
            ok2 = t2.go_to_dig(max_attempts=3, timeout=45.0)

        self.assertFalse(ok2)
        self.assertTrue(t2.dig_site_present)
        self.assertEqual(len(wac_calls2), 1)  # skipped 5.5s second wait!
        self.assertEqual(driver2.backs, 0)

    def test_dig_wait_does_not_timeout_while_countdown_readable_up_to_half_hour(self):
        from unittest import mock

        # 1. pre_tap: 20-minute (1200s) countdown exceeds base 300s timeout -> extends by max(5, s+5) and collects gift
        now1 = [1000.0]
        target_end = 2200.0
        notices1 = []
        taps1 = []

        class TapDriver(FakeDriver):
            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                taps1.append((now1[0], x, y))
                now1[0] += hold_time
                return True

        t1 = self._make_dig(driver=TapDriver(), strategy='pre_tap')
        t1._notifier = notices1.append
        t1._sleep = lambda sec: now1.__setitem__(0, now1[0] + sec)
        t1.matcher = FakeMatcherByTemplate({'dig_result_normal.png': (450, 490)})

        def fake_counter_20m(max_wait=60.0):
            self.assertLessEqual(max_wait, 60.0)
            t1._last_counter_snap_ts = now1[0]
            return max(0, int(round(target_end - now1[0])))

        t1.get_counter_seconds = fake_counter_20m
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now1[0]):
            ok1 = t1.wait_and_collect_gift(timeout=300.0)
        self.assertTrue(ok1)
        self.assertGreaterEqual(now1[0], 2195.0)
        self.assertGreaterEqual(len(taps1), 1)
        self.assertFalse(any('Timed out waiting for gift' in n or 'stagnant' in n for n in notices1))

        # 1b. pre_tap: unstarted excavator paused for 5.5m while marching, then ticks down 3m -> NOT falsely aborted
        now1b = [1000.0]
        notices1b = []
        t1b = self._make_dig(driver=FakeDriver(), strategy='pre_tap')
        t1b._notifier = notices1b.append
        t1b._sleep = lambda sec: now1b.__setitem__(0, now1b[0] + sec)
        t1b.matcher = FakeMatcherByTemplate({'dig_result_normal.png': (450, 490)})

        def fake_counter_march_then_dig(max_wait=60.0):
            t1b._last_counter_snap_ts = now1b[0]
            elapsed = now1b[0] - 1000.0
            if elapsed < 330.0:
                return 180  # paused while squad marches 5.5 min
            return max(0, int(round(180.0 - (elapsed - 330.0))))

        t1b.get_counter_seconds = fake_counter_march_then_dig
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now1b[0]):
            ok1b = t1b.wait_and_collect_gift(timeout=300.0)
        self.assertTrue(ok1b)
        self.assertGreaterEqual(now1b[0] - 1000.0, 505.0)
        self.assertFalse(any('stagnant' in n or 'Timed out' in n for n in notices1b))

        # 1c. pre_tap: active ticking countdown freezes (with 1s OCR jitter) -> aborts in 60s, not 30m
        now1c = [1500.0]
        notices1c = []
        jitter_flip = [0]
        t1c = self._make_dig(driver=FakeDriver(), strategy='pre_tap')
        t1c._notifier = notices1c.append
        t1c._sleep = lambda sec: now1c.__setitem__(0, now1c[0] + sec)
        t1c.matcher = FakeMatcherByTemplate({})

        def fake_counter_freeze_after_tick(max_wait=60.0):
            t1c._last_counter_snap_ts = now1c[0]
            elapsed = now1c[0] - 1500.0
            if elapsed < 20.0:
                return int(round(180.0 - elapsed))
            jitter_flip[0] ^= 1
            return 160 if jitter_flip[0] else 159  # 1s OCR jitter around frozen 160s

        t1c.get_counter_seconds = fake_counter_freeze_after_tick
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now1c[0]):
            ok1c = t1c.wait_and_collect_gift(timeout=300.0)
        self.assertFalse(ok1c)
        self.assertLess(now1c[0] - 1500.0, 100.0)
        self.assertTrue(any('Countdown stagnant' in n and '(pre_tap)' in n for n in notices1c))

        # 1d. pre_tap: squad recall causes countdown to jump UP (+150s), then resume ticking -> succeeds
        now1d = [1700.0]
        t1d = self._make_dig(driver=FakeDriver(), strategy='pre_tap')
        t1d._sleep = lambda sec: now1d.__setitem__(0, now1d[0] + sec)
        t1d.matcher = FakeMatcherByTemplate({'dig_result_normal.png': (450, 490)})

        def fake_counter_recall_jump(max_wait=60.0):
            t1d._last_counter_snap_ts = now1d[0]
            elapsed = now1d[0] - 1700.0
            if elapsed < 30.0:
                return int(round(180.0 - elapsed))
            return max(0, int(round(300.0 - (elapsed - 30.0))))

        t1d.get_counter_seconds = fake_counter_recall_jump
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now1d[0]):
            ok1d = t1d.wait_and_collect_gift(timeout=300.0)
        self.assertTrue(ok1d)

        # 2. pre_tap: unstarted/static countdown stays readable past 30 minutes (1800s) -> times out cleanly at 1800s
        now2 = [2000.0]
        notices2 = []
        t2 = self._make_dig(driver=FakeDriver(), strategy='pre_tap')
        t2._notifier = notices2.append
        t2._sleep = lambda sec: now2.__setitem__(0, now2[0] + sec)
        t2.matcher = FakeMatcherByTemplate({})

        def fake_counter_forever(max_wait=60.0):
            t2._last_counter_snap_ts = now2[0]
            return 600

        t2.get_counter_seconds = fake_counter_forever
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now2[0]):
            ok2 = t2.wait_and_collect_gift(timeout=300.0)
        self.assertFalse(ok2)
        self.assertGreaterEqual(now2[0] - 2000.0, 1800.0)
        self.assertLess(now2[0] - 2000.0, 1810.0)
        self.assertTrue(any('Timed out waiting for gift (pre_tap)' in n for n in notices2))

        # 3. pre_tap: countdown readable at first, then lost -> exits immediately on -1 (not waiting 30m)
        now3 = [3000.0]
        calls3 = [0]
        t3 = self._make_dig(driver=FakeDriver(), strategy='pre_tap')
        t3._sleep = lambda sec: now3.__setitem__(0, now3[0] + sec)
        t3.matcher = FakeMatcherByTemplate({})

        def fake_counter_lost(max_wait=60.0):
            calls3[0] += 1
            t3._last_counter_snap_ts = now3[0]
            return 400 if calls3[0] == 1 else -1

        t3.get_counter_seconds = fake_counter_lost
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now3[0]):
            ok3 = t3.wait_and_collect_gift(timeout=300.0)
        self.assertFalse(ok3)
        self.assertLess(now3[0] - 3000.0, 20.0)

        # 4. check_and_tap: 9-minute dig extends directly by max(5, secs+5) (only 1 OCR call at 300s!)
        now4 = [4000.0]
        taps4 = []
        ocr_calls4 = [0]

        class CheckDriver4(FakeDriver):
            def tap(self, x, y, jitter=3, hold_time=0.05, sleep_time=0.5):
                taps4.append((now4[0], x, y))
                now4[0] += hold_time
                return True

        class CheckMatcher4:
            def find_template(self, img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'gift_available.png' and now4[0] >= 4540.0:
                    return (449, 701)
                if name == 'dig_result_normal.png' and now4[0] >= 4540.0:
                    return (450, 490)
                return None

        class CountdownOCR4:
            def extract_texts(self, img, scan_area=None):
                ocr_calls4[0] += 1
                rem = max(0, int(round(4540.0 - now4[0])))
                m, s = divmod(rem, 60)
                return [f'00:{m:02d}:{s:02d}']

        t4 = self._make_dig(
            driver=CheckDriver4(),
            detections=[{'class_id': 1, 'confidence': 0.9, 'box': [350, 650, 550, 850]}],
            strategy='check_and_tap',
        )
        t4.matcher = CheckMatcher4()
        t4.ocr_engine = CountdownOCR4()
        t4._sleep = lambda sec: now4.__setitem__(0, now4[0] + sec)
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now4[0]):
            ok4 = t4.wait_and_collect_gift(timeout=300.0)
        self.assertTrue(ok4)
        self.assertEqual(len(taps4), 1)
        self.assertEqual(ocr_calls4[0], 1)  # extended directly to 4545s in one shot!
        self.assertGreaterEqual(taps4[0][0], 4540.0)

        # 5. check_and_tap: frozen countdown (180s) -> aborts at next extension check (~485s), single notice
        now5 = [6000.0]
        notices5 = []

        class FrozenOCR5:
            def extract_texts(self, img, scan_area=None):
                return ['00:03:00']

        t5 = self._make_dig(
            driver=FakeDriver(),
            detections=[{'class_id': 1, 'confidence': 0.9, 'box': [350, 650, 550, 850]}],
            strategy='check_and_tap',
        )
        t5.matcher = FakeMatcherByTemplate({})
        t5.ocr_engine = FrozenOCR5()
        t5._notifier = notices5.append
        t5._sleep = lambda sec: now5.__setitem__(0, now5[0] + sec)
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now5[0]):
            ok5 = t5.wait_and_collect_gift(timeout=300.0)
        self.assertFalse(ok5)
        self.assertLess(now5[0] - 6000.0, 500.0)
        self.assertTrue(any('Countdown stagnant' in n and '(check_and_tap)' in n for n in notices5))
        self.assertFalse(any('Timed out waiting for gift (check_and_tap)' in n for n in notices5))

        # 5b. check_and_tap: short frozen countdown (10s) -> keeps original window ts and aborts after 60s
        now5b = [7000.0]
        notices5b = []

        class ShortFrozenOCR5b:
            def extract_texts(self, img, scan_area=None):
                return ['00:00:10']

        t5b = self._make_dig(
            driver=FakeDriver(),
            detections=[{'class_id': 1, 'confidence': 0.9, 'box': [350, 650, 550, 850]}],
            strategy='check_and_tap',
        )
        t5b.matcher = FakeMatcherByTemplate({})
        t5b.ocr_engine = ShortFrozenOCR5b()
        t5b._notifier = notices5b.append
        t5b._sleep = lambda sec: now5b.__setitem__(0, now5b[0] + sec)
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now5b[0]):
            ok5b = t5b.wait_and_collect_gift(timeout=300.0)
        self.assertFalse(ok5b)
        self.assertLess(now5b[0] - 7000.0, 380.0)
        self.assertTrue(any('Countdown stagnant' in n and '(check_and_tap)' in n for n in notices5b))

        # 6. check_and_tap: genuinely ticking 35-minute countdown -> hits 30-minute (1800s) hard cap cleanly
        now6 = [9000.0]
        notices6 = []

        class Ticking35mOCR6:
            def extract_texts(self, img, scan_area=None):
                rem = max(0, int(round(2100.0 - (now6[0] - 9000.0))))
                m, s = divmod(rem, 60)
                return [f'00:{m:02d}:{s:02d}']

        t6 = self._make_dig(
            driver=FakeDriver(),
            detections=[{'class_id': 1, 'confidence': 0.9, 'box': [350, 650, 550, 850]}],
            strategy='check_and_tap',
        )
        t6.matcher = FakeMatcherByTemplate({})
        t6.ocr_engine = Ticking35mOCR6()
        t6._notifier = notices6.append
        t6._sleep = lambda sec: now6.__setitem__(0, now6[0] + sec)
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now6[0]):
            ok6 = t6.wait_and_collect_gift(timeout=300.0)
        self.assertFalse(ok6)
        self.assertGreaterEqual(now6[0] - 9000.0, 1800.0)
        self.assertLess(now6[0] - 9000.0, 1805.0)
        self.assertTrue(any('Timed out waiting for gift (check_and_tap)' in n for n in notices6))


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
        from unittest import mock

        with mock.patch('tasks.base_task.time.sleep'):
            driver = FakeDriver()
            # Omit 'whitelist' key (matches config.example.py) and set DE level cap to 20
            prefs = [{'name': 'DE', 'enabled': True, 'level': 20}]
            task = JoinRallyTask(driver, rally_preference=prefs)
            task._sleep = lambda _s: None
            task.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})

            # DE Lv.26 exceeds cap of 20 -> must NOT join, must tap go_back_btn
            task.analyze_rally_info = lambda: [(MonsterType.DE, 26, True, 'LeaderA')]
            self.assertFalse(task.run(trigger_pos=(800, 1000)))
            self.assertIn((60, 1500), driver.taps)

            # DE Lv.18 within cap, but send_out_btn missing -> taps matched join btn then go_back_btn
            driver2 = FakeDriver()
            task2 = JoinRallyTask(driver2, rally_preference=prefs)
            task2._sleep = lambda _s: None
            task2.ocr_engine = FakeOCR()
            task2.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})
            task2._last_join_positions = [(512, 468)]
            task2.analyze_rally_info = lambda: [(MonsterType.DE, 18, True, 'LeaderA')]
            task2._wait_for_send_out_screen = lambda timeout=5.0: None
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

    def test_parse_rally_level_range_all_formats(self):
        parse = dt_mod.parse_rally_level_range
        self.assertEqual(parse({'level': [15, 30]}), (15, 30))
        self.assertEqual(parse({'level': (20, 30)}), (20, 30))
        self.assertEqual(parse({'level': '15,30'}), (15, 30))
        self.assertEqual(parse({'level': '15，30'}), (15, 30))
        self.assertEqual(parse({'min_level': 10, 'max_level': 25}), (10, 25))
        self.assertEqual(parse({'level': 30}), (1, 30))
        self.assertEqual(parse({'level': 0}), (0, 0))
        self.assertEqual(parse({'level': 'bad,val'}), (0, 0))
        self.assertEqual(parse(None), (0, 0))

    def test_de_level_range_filtering_and_available_squads_gating(self):
        from unittest import mock

        with mock.patch('tasks.base_task.time.sleep'):
            self._run_de_level_range_filtering_and_available_squads_gating()

    def _run_de_level_range_filtering_and_available_squads_gating(self):
        prefs = [
            {'name': 'DE', 'enabled': True, 'level': [20, 30], 'whitelist': []},
            {'name': 'DW', 'enabled': True, 'level': 170, 'whitelist': []},
            {'name': 'ZB', 'enabled': True, 'level': 70, 'whitelist': []},
        ]
        # 1. Below min (19) and above max (31) are both rejected
        drv1 = FakeDriver()
        t1 = JoinRallyTask(drv1, rally_preference=prefs)
        t1.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})
        t1._sleep = lambda _s: None
        t1.analyze_rally_info = lambda: [
            (MonsterType.DE, 19, True, 'A'),
            (MonsterType.DE, 31, True, 'B'),
        ]
        self.assertFalse(t1.run(trigger_pos=(800, 1000), available_squads={2, 3}))

        # 2. Both 22 and 28 in [20, 30] -> prefers higher level (28)
        drv2 = FakeDriver()
        t2 = JoinRallyTask(drv2, rally_preference=prefs)
        t2._sleep = lambda _s: None
        t2._wait_for_war_page = lambda timeout=2.0: True
        t2._wait_for_send_out_screen = lambda timeout=5.0: np.zeros((1600, 900, 3), dtype=np.uint8)
        t2.wait_and_click = lambda path, timeout=3, **kw: os.path.basename(path) == 'send_out_btn.png'
        t2.analyze_rally_info = lambda: [
            (MonsterType.DE, 22, True, 'Low'),
            (MonsterType.DE, 28, True, 'High'),
        ]
        t2._last_join_positions = [(460, 460), (460, 870)]

        class Squad2IdleMatcher:
            def find_template(self, scr, path, threshold=0.78, scan_area=None):
                name = os.path.basename(path)
                s2_sx1 = dt_mod.DISPATCH_SQUAD_SLOTS[2][0]
                if name == 'squad_idle_zz.png' and scan_area and scan_area[0] < s2_sx1 < scan_area[2]:
                    return (s2_sx1 + 20, 1410)
                return None

        t2.matcher = Squad2IdleMatcher()
        res = t2.run(trigger_pos=(800, 1000), available_squads={2, 3})
        self.assertEqual(res[0], MonsterType.DE)
        self.assertEqual(res[1], 28)
        self.assertEqual(t2.dispatched_squad, 2)
        self.assertEqual(t2.last_joined_type, MonsterType.DE)

        # 3. available_squads={1} skips DE; available_squads={2,3} skips DW & ZB > 60
        drv3 = FakeDriver()
        t3 = JoinRallyTask(drv3, rally_preference=prefs)
        t3.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})
        t3._sleep = lambda _s: None
        t3.analyze_rally_info = lambda: [(MonsterType.DE, 25, True, 'A')]
        self.assertFalse(t3.run(trigger_pos=(800, 1000), available_squads={1}))

        prefs_zb90 = [
            {'name': 'DW', 'enabled': True, 'level': 170, 'whitelist': []},
            {'name': 'ZB', 'enabled': True, 'level': 90, 'squads': [1], 'whitelist': []},
        ]
        drv4 = FakeDriver()
        t4 = JoinRallyTask(drv4, rally_preference=prefs_zb90)
        t4.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})
        t4._sleep = lambda _s: None
        t4.analyze_rally_info = lambda: [
            (MonsterType.DW, 150, True, 'A'),
            (MonsterType.ZB, 80, True, 'B'),
        ]
        self.assertFalse(t4.run(trigger_pos=(800, 1000), available_squads={2, 3}))

    def test_de_dispatch_selects_squad_3_when_2_busy_and_aborts_when_both_busy(self):
        prefs = [{'name': 'DE', 'enabled': True, 'level': [20, 30], 'whitelist': []}]
        s2_sx1, s2_cx = dt_mod.DISPATCH_SQUAD_SLOTS[2]
        s3_sx1, s3_cx = dt_mod.DISPATCH_SQUAD_SLOTS[3]
        disp_frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        # Case A: Squad 2 busy, Squad 3 idle -> taps Squad 3 card then send_out_btn
        drv_a = FakeDriver()
        task_a = JoinRallyTask(drv_a, rally_preference=prefs)
        task_a._sleep = lambda _s: None
        task_a._wait_for_war_page = lambda timeout=2.0: True
        task_a._wait_for_send_out_screen = lambda timeout=5.0: disp_frame
        task_a.analyze_rally_info = lambda: [(MonsterType.DE, 30, True, 'Lead')]
        task_a._last_join_positions = [(460, 460)]
        wac_calls_a = []
        task_a.wait_and_click = lambda path, timeout=3, **kw: (wac_calls_a.append(os.path.basename(path)) or True)

        class Squad2BusySquad3IdleMatcher:
            def find_template(self, scr, path, threshold=0.78, scan_area=None):
                name = os.path.basename(path)
                if not scan_area:
                    return None
                if scan_area[0] < s2_sx1 < scan_area[2] and name == 'squad_busy_arrow.png':
                    return (s2_sx1 + 20, 1410)
                if scan_area[0] < s3_sx1 < scan_area[2] and name == 'squad_idle_zz.png':
                    return (s3_sx1 + 20, 1410)
                return None

        task_a.matcher = Squad2BusySquad3IdleMatcher()
        res_a = task_a.run(trigger_pos=(800, 1000), available_squads={2, 3})
        self.assertTrue(res_a)
        self.assertEqual(task_a.dispatched_squad, 3)
        self.assertEqual(task_a.last_joined_type, MonsterType.DE)
        self.assertIn((s3_cx, 1445), drv_a.taps)
        self.assertEqual(wac_calls_a, ['send_out_btn.png'])

        # Case B: Both Squad 2 & Squad 3 busy -> NEVER clicks send_out_btn, returns False & unwinds home
        drv_b = FakeDriver()
        task_b = JoinRallyTask(drv_b, rally_preference=prefs)
        task_b._sleep = lambda _s: None
        task_b._wait_for_war_page = lambda timeout=2.0: True
        task_b._wait_for_send_out_screen = lambda timeout=5.0: disp_frame
        task_b.analyze_rally_info = lambda: [(MonsterType.DE, 30, True, 'Lead')]
        task_b._last_join_positions = [(460, 460)]
        wac_calls_b = []
        task_b.wait_and_click = lambda path, timeout=3, **kw: (wac_calls_b.append(os.path.basename(path)) or True)
        home_calls = []
        task_b.return_to_home = lambda: home_calls.append(True) or True

        class BothBusyMatcher:
            def find_template(self, scr, path, threshold=0.78, scan_area=None):
                if os.path.basename(path) == 'squad_busy_arrow.png':
                    return (300, 1410)
                return None

        task_b.matcher = BothBusyMatcher()
        self.assertFalse(task_b.run(trigger_pos=(800, 1000), available_squads={2, 3}))
        self.assertEqual(wac_calls_b, [])
        self.assertIsNone(task_b.dispatched_squad)
        self.assertIsNone(task_b.last_joined_type)
        self.assertEqual(home_calls, [True])

    def test_dw_level_range_filtering_priority_over_de_and_whitelist_override(self):
        prefs = [
            {'name': 'DE', 'enabled': True, 'level': [20, 30], 'whitelist': []},
            {'name': 'DW', 'enabled': True, 'level': [210, 220], 'whitelist': ['VIP']},
        ]

        def _make_dw_task(slots):
            drv = FakeDriver()
            t = JoinRallyTask(drv, rally_preference=prefs)
            t._sleep = lambda _s: None
            t._wait_for_war_page = lambda timeout=2.0: True
            t.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})
            t.wait_and_click = lambda path, timeout=5, **kw: os.path.basename(path) == 'send_out_btn.png'
            t.analyze_rally_info = lambda: list(slots)
            t._last_join_positions = [(460, 460), (460, 870)][:len(slots)]
            return t

        # 1. Rejects below min (200) and above max (230)
        t_out = _make_dw_task([
            (MonsterType.DW, 200, True, 'Low'),
            (MonsterType.DW, 230, True, 'High'),
        ])
        self.assertFalse(t_out.run(trigger_pos=(800, 1000), available_squads={1, 2, 3}))

        # 2. Accepts in-range and prefers higher DW (218 > 212) on Squad 1
        t_hi = _make_dw_task([
            (MonsterType.DW, 212, True, 'A'),
            (MonsterType.DW, 218, True, 'B'),
        ])
        res_hi = t_hi.run(trigger_pos=(800, 1000), available_squads={1, 2, 3})
        self.assertEqual(res_hi[0], MonsterType.DW)
        self.assertEqual(res_hi[1], 218)
        self.assertEqual(t_hi.dispatched_squad, 1)
        self.assertEqual(t_hi.last_joined_type, MonsterType.DW)

        # 3. Keeps DW > DE priority when both are eligible
        t_prio = _make_dw_task([
            (MonsterType.DE, 30, True, 'LeadDE'),
            (MonsterType.DW, 215, True, 'LeadDW'),
        ])
        res_prio = t_prio.run(trigger_pos=(800, 1000), available_squads={1, 2, 3})
        self.assertEqual(res_prio[0], MonsterType.DW)
        self.assertEqual(res_prio[1], 215)
        self.assertEqual(t_prio.dispatched_squad, 1)

        # 4. Whitelist still overrides level range (DW 150 < min 210 still joined)
        t_wl = _make_dw_task([(MonsterType.DW, 150, True, '[ALLY]VIP_Leader')])
        res_wl = t_wl.run(trigger_pos=(800, 1000), available_squads={1})
        self.assertEqual(res_wl[0], MonsterType.DW)
        self.assertEqual(res_wl[1], 150)
        self.assertEqual(t_wl.dispatched_squad, 1)

    def test_parse_rally_squads_and_custom_dw_zb_squads_dispatch(self):
        parse_sq = dt_mod.parse_rally_squads
        self.assertEqual(parse_sq({'name': 'DE', 'squads': [2, 3]}), (2, 3))
        self.assertEqual(parse_sq({'name': 'DW', 'squads': (4, 2, 2)}), (4, 2))
        self.assertEqual(parse_sq({'name': 'ZB', 'squads': '1, 4'}), (1, 4))
        self.assertEqual(parse_sq({'name': 'DW', 'squads': '3，1'}), (3, 1))
        # Invalid / bool / missing fall back to DEFAULT_RALLY_SQUADS
        self.assertEqual(parse_sq({'name': 'DE'}), (2, 3))
        self.assertEqual(parse_sq({'name': 'DW', 'squads': [True, 0, 5]}), (1,))
        self.assertEqual(parse_sq({'name': 'ZB', 'squads': []}), (1,))
        self.assertEqual(parse_sq(None, 'DE'), (2, 3))

        # Custom DW squads=[2, 4]: available_squads={1, 3} skips DW
        prefs = [{'name': 'DW', 'enabled': True, 'level': [210, 220], 'squads': [2, 4], 'whitelist': []}]
        drv_skip = FakeDriver()
        t_skip = JoinRallyTask(drv_skip, rally_preference=prefs)
        t_skip._sleep = lambda _s: None
        t_skip._wait_for_war_page = lambda timeout=2.0: True
        t_skip.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})
        t_skip.analyze_rally_info = lambda: [(MonsterType.DW, 215, True, 'Lead')]
        self.assertFalse(t_skip.run(trigger_pos=(800, 1000), available_squads={1, 3}))

        # Custom DW squads=[2, 4]: Squad 2 busy, Squad 4 idle -> taps Squad 4 card + send_out_btn
        s2_sx1, s2_cx = dt_mod.DISPATCH_SQUAD_SLOTS[2]
        s4_sx1, s4_cx = dt_mod.DISPATCH_SQUAD_SLOTS[4]
        disp_frame = np.zeros((1600, 900, 3), dtype=np.uint8)
        drv_ok = FakeDriver()
        t_ok = JoinRallyTask(drv_ok, rally_preference=prefs)
        t_ok._sleep = lambda _s: None
        t_ok._wait_for_war_page = lambda timeout=2.0: True
        t_ok._wait_for_send_out_screen = lambda timeout=5.0: disp_frame
        t_ok.analyze_rally_info = lambda: [(MonsterType.DW, 215, True, 'Lead')]
        t_ok._last_join_positions = [(460, 460)]
        wac_ok = []
        t_ok.wait_and_click = lambda path, timeout=3, **kw: (wac_ok.append(os.path.basename(path)) or True)

        class S2BusyS4IdleMatcher:
            def find_template(self, scr, path, threshold=0.78, scan_area=None):
                name = os.path.basename(path)
                if not scan_area:
                    return None
                if scan_area[0] < s2_sx1 < scan_area[2] and name == 'squad_busy_arrow.png':
                    return (s2_sx1 + 20, 1410)
                if scan_area[0] < s4_sx1 < scan_area[2] and name == 'squad_idle_zz.png':
                    return (s4_sx1 + 20, 1410)
                return None

        t_ok.matcher = S2BusyS4IdleMatcher()
        res = t_ok.run(trigger_pos=(800, 1000), available_squads={2, 4})
        self.assertTrue(res)
        self.assertEqual(t_ok.dispatched_squad, 4)
        self.assertEqual(t_ok.last_joined_type, MonsterType.DW)
        self.assertIn((s4_cx, 1445), drv_ok.taps)
        self.assertEqual(wac_ok, ['send_out_btn.png'])

        # Custom DW squads=[2, 4]: both busy -> aborts without clicking send_out_btn & returns home
        drv_busy = FakeDriver()
        t_busy = JoinRallyTask(drv_busy, rally_preference=prefs)
        t_busy._sleep = lambda _s: None
        t_busy._wait_for_war_page = lambda timeout=2.0: True
        t_busy._wait_for_send_out_screen = lambda timeout=5.0: disp_frame
        t_busy.analyze_rally_info = lambda: [(MonsterType.DW, 215, True, 'Lead')]
        t_busy._last_join_positions = [(460, 460)]
        wac_busy = []
        t_busy.wait_and_click = lambda path, timeout=3, **kw: (wac_busy.append(os.path.basename(path)) or True)
        home_calls = []
        t_busy.return_to_home = lambda: home_calls.append(True) or True
        t_busy.matcher = FakeMatcherByTemplate({'squad_busy_arrow.png': (300, 1410)})
        self.assertFalse(t_busy.run(trigger_pos=(800, 1000), available_squads={2, 4}))
        self.assertEqual(wac_busy, [])
        self.assertEqual(home_calls, [True])

    def test_zb_any_squad_max_level_60_rule_and_whitelist_dispatch(self):
        get_zb = dt_mod.get_zb_allowed_squads
        self.assertEqual(dt_mod.ZB_ANY_SQUAD_MAX_LEVEL, 60)

        # 1. Helper unit assertions: <= 60 prioritizes configured squads then remaining 1..4; > 60 strictly configured
        self.assertEqual(get_zb({'name': 'ZB', 'squads': [1]}, 60), (1, 2, 3, 4))
        self.assertEqual(get_zb({'name': 'ZB', 'squads': [3]}, 50), (3, 1, 2, 4))
        self.assertEqual(get_zb({'name': 'ZB', 'squads': [1]}, 61), (1,))
        self.assertEqual(get_zb({'name': 'ZB', 'squads': [1]}, 80), (1,))
        self.assertEqual(get_zb({'name': 'ZB', 'squads': [2]}, 80), (2,))

        prefs = [{'name': 'ZB', 'enabled': True, 'level': 80, 'squads': [1], 'whitelist': ['VIP']}]
        disp_frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        def _make_dispatch_matcher(idle_sids):
            class DispatchMatcher:
                def find_template(self, scr, path, threshold=0.78, scan_area=None):
                    name = os.path.basename(path)
                    if not scan_area:
                        return None
                    for sid, (sx1, _) in dt_mod.DISPATCH_SQUAD_SLOTS.items():
                        if scan_area[0] < sx1 < scan_area[2]:
                            if sid in idle_sids and name == 'squad_idle_zz.png':
                                return (sx1 + 20, 1410)
                            if sid not in idle_sids and name == 'squad_busy_arrow.png':
                                return (sx1 + 20, 1410)
                    return None
            return DispatchMatcher()

        def _make_zb_task(slots, idle_sids, custom_prefs=None):
            drv = FakeDriver()
            t = JoinRallyTask(drv, rally_preference=custom_prefs or prefs)
            t._sleep = lambda _s: None
            t._wait_for_war_page = lambda timeout=2.0: True
            scan_calls = []
            t._wait_for_send_out_screen = lambda timeout=5.0: (scan_calls.append(True) or disp_frame)
            wac_calls = []

            def fake_wac(path, timeout=5, **kw):
                wac_calls.append((os.path.basename(path), timeout))
                return os.path.basename(path) == 'send_out_btn.png'

            t.wait_and_click = fake_wac
            t.analyze_rally_info = lambda: list(slots)
            t._last_join_positions = [(460, 460), (460, 870)][:len(slots)]
            t.matcher = _make_dispatch_matcher(idle_sids)
            return t, drv, scan_calls, wac_calls

        # 2. Squad 1 busy + Squad 2 idle -> skips ZB Lv.80, joins ZB Lv.60 directly via send_out_btn (NO squad-card tap!)
        t_s2, drv_s2, scans_s2, wac_s2 = _make_zb_task(
            [(MonsterType.ZB, 80, True, 'A'), (MonsterType.ZB, 60, True, 'B')],
            idle_sids={2},
        )
        res_s2 = t_s2.run(trigger_pos=(800, 1000), available_squads={2})
        self.assertEqual(res_s2[0], MonsterType.ZB)
        self.assertEqual(res_s2[1], 60)
        self.assertEqual(t_s2.dispatched_squad, 2)
        self.assertEqual(t_s2.last_joined_type, MonsterType.ZB)
        self.assertEqual(scans_s2, [])
        self.assertFalse(any(y == 1445 for _, y in drv_s2.taps), drv_s2.taps)
        self.assertEqual(wac_s2, [('send_out_btn.png', 5)])

        # 3. Squad 1 & Squad 2 both idle on ZB Lv.50 -> direct send_out_btn click, dispatched_squad=1, no squad-card tap
        t_s1, drv_s1, scans_s1, wac_s1 = _make_zb_task([(MonsterType.ZB, 50, True, 'A')], idle_sids={1, 2})
        res_s1 = t_s1.run(trigger_pos=(800, 1000), available_squads={1, 2})
        self.assertTrue(res_s1)
        self.assertEqual(t_s1.dispatched_squad, 1)
        self.assertEqual(scans_s1, [])
        self.assertFalse(any(y == 1445 for _, y in drv_s1.taps), drv_s1.taps)
        self.assertEqual(wac_s1, [('send_out_btn.png', 5)])

        # 4. Whitelist ZB Lv.90 (> 60) still requires Squad 1 -> skipped when only Squad 3 is idle
        t_wl_hi, _, _, _ = _make_zb_task([(MonsterType.ZB, 90, True, '[ALLY]VIP')], idle_sids={3})
        self.assertFalse(t_wl_hi.run(trigger_pos=(800, 1000), available_squads={3}))

        # 5. Whitelist ZB Lv.50 (<= 60) allows Squad 3 -> direct send_out_btn click, dispatched_squad=3, no squad-card tap
        t_wl_lo, drv_wl_lo, scans_wl_lo, wac_wl_lo = _make_zb_task([(MonsterType.ZB, 50, True, '[ALLY]VIP')], idle_sids={3})
        res_wl_lo = t_wl_lo.run(trigger_pos=(800, 1000), available_squads={3})
        self.assertTrue(res_wl_lo)
        self.assertEqual(t_wl_lo.dispatched_squad, 3)
        self.assertEqual(scans_wl_lo, [])
        self.assertFalse(any(y == 1445 for _, y in drv_wl_lo.taps), drv_wl_lo.taps)
        self.assertEqual(wac_wl_lo, [('send_out_btn.png', 5)])

        # 6. ZB > 60 with custom squads=[2] still uses Dispatch squad selection and taps Squad 2 card
        prefs_zb_s2 = [{'name': 'ZB', 'enabled': True, 'level': 80, 'squads': [2], 'whitelist': []}]
        t_hi_s2, drv_hi_s2, scans_hi_s2, wac_hi_s2 = _make_zb_task(
            [(MonsterType.ZB, 75, True, 'A')], idle_sids={2}, custom_prefs=prefs_zb_s2,
        )
        res_hi_s2 = t_hi_s2.run(trigger_pos=(800, 1000), available_squads={2})
        self.assertTrue(res_hi_s2)
        self.assertEqual(t_hi_s2.dispatched_squad, 2)
        self.assertEqual(scans_hi_s2, [True])
        self.assertIn((dt_mod.DISPATCH_SQUAD_SLOTS[2][1], 1445), drv_hi_s2.taps)
        self.assertEqual(wac_hi_s2, [('send_out_btn.png', 3)])

    def test_returning_squad_dispatch_for_de_and_zb_low_and_rejection_for_zb_high_and_dw(self):
        disp_frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        def _make_dispatch_matcher(idle_sids):
            class DispatchMatcher:
                def find_template(self, scr, path, threshold=0.78, scan_area=None):
                    name = os.path.basename(path)
                    if not scan_area:
                        return None
                    for sid, (sx1, _) in dt_mod.DISPATCH_SQUAD_SLOTS.items():
                        if scan_area[0] < sx1 < scan_area[2]:
                            if sid in idle_sids and name == 'squad_idle_zz.png':
                                return (sx1 + 20, 1410)
                            if sid not in idle_sids and name == 'squad_busy_arrow.png':
                                return (sx1 + 20, 1410)
                    return None
            return DispatchMatcher()

        def _make_task(prefs, slots, idle_sids_on_screen):
            drv = FakeDriver()
            t = JoinRallyTask(drv, rally_preference=prefs)
            t._sleep = lambda _s: None
            t._wait_for_war_page = lambda timeout=2.0: True
            scan_calls = []
            t._wait_for_send_out_screen = lambda timeout=5.0: (scan_calls.append(True) or disp_frame)
            wac_calls = []

            def fake_wac(path, timeout=5, **kw):
                wac_calls.append((os.path.basename(path), timeout))
                return os.path.basename(path) == 'send_out_btn.png'

            t.wait_and_click = fake_wac
            t.analyze_rally_info = lambda: list(slots)
            t._last_join_positions = [(460, 460), (460, 870)][:len(slots)]
            t.matcher = _make_dispatch_matcher(idle_sids_on_screen)
            return t, drv, scan_calls, wac_calls

        de_prefs = [{'name': 'DE', 'enabled': True, 'level': [15, 30], 'squads': [2, 3], 'whitelist': []}]

        s2_cx = dt_mod.DISPATCH_SQUAD_SLOTS[2][1]
        s3_cx = dt_mod.DISPATCH_SQUAD_SLOTS[3][1]

        # 1. DE prefers IDLE Squad 3 over RETURNING Squad 2
        t_pref, drv_pref, scans_pref, wac_pref = _make_task(
            de_prefs, [(MonsterType.DE, 25, True, 'LeadA')], idle_sids_on_screen={3},
        )
        res_pref = t_pref.run(trigger_pos=(800, 1000), available_squads={3}, returning_squads={2})
        self.assertTrue(res_pref)
        self.assertEqual(t_pref.dispatched_squad, 3)
        self.assertEqual(t_pref.last_joined_type, MonsterType.DE)
        self.assertEqual(scans_pref, [True])
        self.assertIn((s3_cx, 1445), drv_pref.taps)
        self.assertNotIn((s2_cx, 1445), drv_pref.taps)
        self.assertEqual(wac_pref, [('send_out_btn.png', 3)])

        # 2. DE falls back to RETURNING Squad 2 when neither 2 nor 3 is IDLE
        t_fb, drv_fb, scans_fb, wac_fb = _make_task(
            de_prefs, [(MonsterType.DE, 25, True, 'LeadB')], idle_sids_on_screen=set(),
        )
        res_fb = t_fb.run(trigger_pos=(800, 1000), available_squads=set(), returning_squads={2})
        self.assertTrue(res_fb)
        self.assertEqual(t_fb.dispatched_squad, 2)
        self.assertEqual(t_fb.last_joined_type, MonsterType.DE)
        self.assertEqual(scans_fb, [True])
        self.assertIn((s2_cx, 1445), drv_fb.taps)
        self.assertEqual(wac_fb, [('send_out_btn.png', 3)])

        # 3. ZB <= 60 with NO IDLE squad and RETURNING Squad 3 taps Squad 3 card + send_out_btn
        zb_prefs = [{'name': 'ZB', 'enabled': True, 'level': 80, 'squads': [1], 'whitelist': []}]
        t_zb_ret, drv_zb_ret, scans_zb_ret, wac_zb_ret = _make_task(
            zb_prefs, [(MonsterType.ZB, 60, True, 'LeadC')], idle_sids_on_screen=set(),
        )
        res_zb_ret = t_zb_ret.run(trigger_pos=(800, 1000), available_squads=set(), returning_squads={3})
        self.assertTrue(res_zb_ret)
        self.assertEqual(t_zb_ret.dispatched_squad, 3)
        self.assertEqual(t_zb_ret.last_joined_type, MonsterType.ZB)
        self.assertEqual(scans_zb_ret, [True])
        self.assertIn((s3_cx, 1445), drv_zb_ret.taps)
        self.assertEqual(wac_zb_ret, [('send_out_btn.png', 3)])

        # 4. ZB <= 60 with an IDLE squad still uses direct send_out_btn (no squad-card tap)
        t_zb_idle, drv_zb_idle, scans_zb_idle, wac_zb_idle = _make_task(
            zb_prefs, [(MonsterType.ZB, 50, True, 'LeadD')], idle_sids_on_screen={2},
        )
        res_zb_idle = t_zb_idle.run(trigger_pos=(800, 1000), available_squads={2}, returning_squads={1})
        self.assertTrue(res_zb_idle)
        self.assertEqual(t_zb_idle.dispatched_squad, 2)
        self.assertEqual(scans_zb_idle, [])
        self.assertFalse(any(y == 1445 for _, y in drv_zb_idle.taps), drv_zb_idle.taps)
        self.assertEqual(wac_zb_idle, [('send_out_btn.png', 5)])

        # 5. ZB > 60 rejects RETURNING-only squads cleanly (no send_out_btn click)
        t_zb_hi, drv_zb_hi, scans_zb_hi, wac_zb_hi = _make_task(
            zb_prefs, [(MonsterType.ZB, 65, True, 'LeadE')], idle_sids_on_screen=set(),
        )
        self.assertFalse(t_zb_hi.run(trigger_pos=(800, 1000), available_squads=set(), returning_squads={1, 2, 3, 4}))
        self.assertEqual(scans_zb_hi, [])
        self.assertEqual(wac_zb_hi, [])

        # 6. DW rejects RETURNING-only squads cleanly (no send_out_btn click)
        dw_prefs = [{'name': 'DW', 'enabled': True, 'level': [210, 220], 'squads': [1], 'whitelist': []}]
        t_dw_ret, drv_dw_ret, scans_dw_ret, wac_dw_ret = _make_task(
            dw_prefs, [(MonsterType.DW, 215, True, 'LeadF')], idle_sids_on_screen=set(),
        )
        self.assertFalse(t_dw_ret.run(trigger_pos=(800, 1000), available_squads=set(), returning_squads={1, 2, 3, 4}))
        self.assertEqual(scans_dw_ret, [])
        self.assertEqual(wac_dw_ret, [])

    def test_configurable_zb_any_squad_max_level(self):
        parse_any = dt_mod.parse_zb_any_squad_max_level
        get_zb = dt_mod.get_zb_allowed_squads

        # 1. Parser edge cases: default 60, custom ints, 0 disables, negative clamped to 0, bool/invalid fallback
        self.assertEqual(parse_any({}), 60)
        self.assertEqual(parse_any({'any_squad_max_level': None}), 60)
        self.assertEqual(parse_any(None), 60)
        self.assertEqual(parse_any({'any_squad_max_level': 40}), 40)
        self.assertEqual(parse_any({'any_squad_max_level': '75'}), 75)
        self.assertEqual(parse_any({'any_squad_max_level': 0}), 0)
        self.assertEqual(parse_any({'any_squad_max_level': -5}), 0)
        self.assertEqual(parse_any({'any_squad_max_level': True}), 60)
        self.assertEqual(parse_any({'any_squad_max_level': False}), 60)
        self.assertEqual(parse_any({'any_squad_max_level': 'bad'}), 60)

        # 2. get_zb_allowed_squads respects custom any_squad_max_level
        self.assertEqual(get_zb({'name': 'ZB', 'squads': [1], 'any_squad_max_level': 40}, 40), (1, 2, 3, 4))
        self.assertEqual(get_zb({'name': 'ZB', 'squads': [1], 'any_squad_max_level': 40}, 50), (1,))
        self.assertEqual(get_zb({'name': 'ZB', 'squads': [1], 'any_squad_max_level': 0}, 30), (1,))

        disp_frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        def _make_zb_task(any_max, slots):
            drv = FakeDriver()
            prefs = [{'name': 'ZB', 'enabled': True, 'level': 80, 'squads': [1], 'any_squad_max_level': any_max, 'whitelist': []}]
            t = JoinRallyTask(drv, rally_preference=prefs)
            t._sleep = lambda _s: None
            t._wait_for_war_page = lambda timeout=2.0: True
            scan_calls = []
            t._wait_for_send_out_screen = lambda timeout=5.0: (scan_calls.append(True) or disp_frame)
            wac_calls = []

            def fake_wac(path, timeout=5, **kw):
                wac_calls.append((os.path.basename(path), timeout))
                return os.path.basename(path) == 'send_out_btn.png'

            t.wait_and_click = fake_wac
            t.analyze_rally_info = lambda: list(slots)
            t._last_join_positions = [(460, 460)][:len(slots)]
            return t, drv, scan_calls, wac_calls

        # 3. any_squad_max_level=40 rejects ZB Lv.50 when Squad 1 is busy (only Squad 2 IDLE)
        t40, _, scans40, wac40 = _make_zb_task(40, [(MonsterType.ZB, 50, True, 'Lead40')])
        self.assertFalse(t40.run(trigger_pos=(800, 1000), available_squads={2}, returning_squads={3}))
        self.assertEqual(scans40, [])
        self.assertEqual(wac40, [])

        # 4. any_squad_max_level=75 allows ZB Lv.70 with RETURNING Squad 3
        t75, drv75, scans75, wac75 = _make_zb_task(75, [(MonsterType.ZB, 70, True, 'Lead75')])
        res75 = t75.run(trigger_pos=(800, 1000), available_squads=set(), returning_squads={3})
        self.assertTrue(res75)
        self.assertEqual(t75.dispatched_squad, 3)
        self.assertEqual(scans75, [True])
        self.assertIn((dt_mod.DISPATCH_SQUAD_SLOTS[3][1], 1445), drv75.taps)
        self.assertEqual(wac75, [('send_out_btn.png', 3)])

        # 5. any_squad_max_level=0 disables any-squad AND returning dispatch even for ZB Lv.30
        t0_idle2, _, _, wac0_a = _make_zb_task(0, [(MonsterType.ZB, 30, True, 'Lead0A')])
        self.assertFalse(t0_idle2.run(trigger_pos=(800, 1000), available_squads={2}, returning_squads={1}))
        self.assertEqual(wac0_a, [])

        t0_ret1, _, _, wac0_b = _make_zb_task(0, [(MonsterType.ZB, 30, True, 'Lead0B')])
        self.assertFalse(t0_ret1.run(trigger_pos=(800, 1000), available_squads=set(), returning_squads={1}))
        self.assertEqual(wac0_b, [])

    def test_zb_any_squad_lead_levels(self):
        parse_map = dt_mod.parse_zb_any_squad_lead_levels
        get_max = dt_mod.get_zb_any_squad_max_level
        get_zb = dt_mod.get_zb_allowed_squads

        # 1. Parser cleans invalid entries
        self.assertEqual(parse_map({}), {})
        self.assertEqual(parse_map({'any_squad_lead_levels': None}), {})
        self.assertEqual(
            parse_map({
                'any_squad_lead_levels': {
                    ' 随心 ': 85,
                    'inVokeR': '80',
                    'bad_bool': True,
                    'bad_str': 'abc',
                    'neg': -10,
                    '': 90,
                }
            }),
            {'随心': 85, 'inVokeR': 80, 'neg': 0},
        )

        # 2. Effective threshold & allowed squads per lead (with alliance tag & case-insensitive)
        pref = {
            'name': 'ZB',
            'enabled': True,
            'level': 90,
            'squads': [1],
            'any_squad_max_level': 65,
            'any_squad_lead_levels': {
                '随心': 85,
                'inVokeR': 80,
                'Tyreal': 70,
            },
            'whitelist': ['随心'],
        }
        self.assertEqual(get_max(pref, '[DGET]随心'), 85)
        self.assertEqual(get_max(pref, '[ABCD]invoker'), 80)
        self.assertEqual(get_max(pref, '[ABCD]UnknownLead'), 65)
        self.assertEqual(get_zb(pref, 85, '[DGET]随心'), (1, 2, 3, 4))
        self.assertEqual(get_zb(pref, 90, '[DGET]随心'), (1,))
        self.assertEqual(get_zb(pref, 80, '[ABCD]invoker'), (1, 2, 3, 4))
        self.assertEqual(get_zb(pref, 65, '[ABCD]UnknownLead'), (1, 2, 3, 4))
        self.assertEqual(get_zb(pref, 70, '[ABCD]UnknownLead'), (1,))

        disp_frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        def _make_task(slots):
            drv = FakeDriver()
            t = JoinRallyTask(drv, rally_preference=[dict(pref)])
            t._sleep = lambda _s: None
            t._wait_for_war_page = lambda timeout=2.0: True
            t._wait_for_send_out_screen = lambda timeout=5.0: disp_frame
            t.wait_and_click = lambda path, timeout=5, **kw: os.path.basename(path) == 'send_out_btn.png'
            t.analyze_rally_info = lambda: list(slots)
            t._last_join_positions = [(460, 460)][:len(slots)]
            return t

        # 3. Mapped lead <= mapped level allows IDLE Squad 2 & RETURNING Squad 3
        t_lead_idle = _make_task([(MonsterType.ZB, 85, True, '[DGET]随心')])
        self.assertTrue(t_lead_idle.run(trigger_pos=(800, 1000), available_squads={2}, returning_squads=set()))
        self.assertEqual(t_lead_idle.dispatched_squad, 2)

        t_lead_ret = _make_task([(MonsterType.ZB, 80, True, '[DGET]INVOKER')])
        self.assertTrue(t_lead_ret.run(trigger_pos=(800, 1000), available_squads=set(), returning_squads={3}))
        self.assertEqual(t_lead_ret.dispatched_squad, 3)

        # 4. Mapped lead > mapped level rejects when Squad 1 is busy
        t_lead_over = _make_task([(MonsterType.ZB, 75, True, '[DGET]Tyreal')])
        self.assertFalse(t_lead_over.run(trigger_pos=(800, 1000), available_squads={2}, returning_squads={3}))

        # 5. Unknown lead falls back to any_squad_max_level (65)
        t_unk_ok = _make_task([(MonsterType.ZB, 65, True, '[DGET]Other')])
        self.assertTrue(t_unk_ok.run(trigger_pos=(800, 1000), available_squads={2}, returning_squads=set()))
        self.assertEqual(t_unk_ok.dispatched_squad, 2)

        t_unk_over = _make_task([(MonsterType.ZB, 70, True, '[DGET]Other')])
        self.assertFalse(t_unk_over.run(trigger_pos=(800, 1000), available_squads={2}, returning_squads={3}))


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
            flower.wait_and_click = lambda *a, **kw: (_ for _ in ()).throw(TaskKilled('killed'))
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


class TestGatherGoldAndLearnSquads(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def test_extract_hero_leader_template_and_preview_image(self):
        rng = np.random.RandomState(17)
        frame = np.full((1600, 900, 3), 40, dtype=np.uint8)
        frame[718:766, 195:265] = rng.randint(0, 256, (48, 70, 3), dtype=np.uint8)
        tmpl = dt_mod.extract_hero_leader_template(frame)
        self.assertIsNotNone(tmpl)
        self.assertEqual(tmpl.shape, (40, 58, 3))
        self.assertEqual(tmpl.dtype, np.uint8)

        # Flat-gray / empty hero slots must return None (never overwrite valid avatars)
        flat_gray = np.full((1600, 900, 3), 128, dtype=np.uint8)
        self.assertIsNone(dt_mod.extract_hero_leader_template(flat_gray))
        self.assertIsNone(dt_mod.extract_hero_leader_template(None))
        self.assertIsNone(dt_mod.extract_hero_leader_template(np.zeros((100, 100, 3), dtype=np.uint8)))

        # Empty slot 1 (x=195) falls through to occupied slot 2 (x=305)
        frame_slot2 = np.full((1600, 900, 3), 120, dtype=np.uint8)
        frame_slot2[718:766, 305:375] = rng.randint(0, 256, (48, 70, 3), dtype=np.uint8)
        tmpl2 = dt_mod.extract_hero_leader_template(frame_slot2)
        self.assertIsNotNone(tmpl2)
        self.assertEqual(tmpl2.shape, (40, 58, 3))

        # Preview strip defaults to 4 tiles (S1..S4 -> 480x130); custom squad_ids scales width
        from core.engine import TeamState
        preview = dt_mod.build_squad_preview_image(
            {1: tmpl, 2: tmpl},
            {1: TeamState.IDLE, 2: TeamState.MOVING, 3: TeamState.IDLE, 4: TeamState.IDLE},
        )
        self.assertIsNotNone(preview)
        self.assertEqual(preview.shape, (130, 480, 3))
        preview3 = dt_mod.build_squad_preview_image(
            {1: tmpl}, {1: TeamState.IDLE}, squad_ids=(1, 2, 3)
        )
        self.assertEqual(preview3.shape, (130, 360, 3))

        # Both empty -> None
        self.assertIsNone(dt_mod.build_squad_preview_image({}, {}))

    def test_gather_level_fallback_direct_taps_single_ocr_busy_s2_dispatches_s3_never_taps_s1(self):
        class GatherDriver(FakeDriver):
            def __init__(self):
                rng = np.random.RandomState(23)
                frame = np.full((1600, 900, 3), 30, dtype=np.uint8)
                frame[718:766, 195:265] = rng.randint(0, 256, (48, 70, 3), dtype=np.uint8)
                super().__init__(screen=frame)

        driver = GatherDriver()
        learned = []
        notified = []
        task = dt_mod.GatherGoldTask(
            driver,
            gather_squads=[2, 3],
            gather_levels=[10, 9, 8, 7],
            on_avatar_learned=lambda sid, t: learned.append((sid, t)),
        )
        task.set_notifier(notified.append)
        task._sleep = lambda _s: None

        # Track direct-tap search attempts: 1st = Lv.10 (not found), 2nd = Lv.9 (not found), 3rd = Lv.8 (found)
        state = {'search_confirm_taps': 0, 'in_dispatch': False, 'popup_open': False}
        orig_tap = driver.tap

        def tracking_tap(x, y, jitter=0, sleep_time=0):
            orig_tap(x, y, jitter=jitter, sleep_time=sleep_time)
            if (x, y) == dt_mod.SEARCH_CONFIRM_POS:
                state['search_confirm_taps'] += 1
            elif (x, y) == (450, 700):
                state['in_dispatch'] = True
                state['popup_open'] = False
            elif (x, y) == (65, 1245):
                state['popup_open'] = True

        driver.tap = tracking_tap

        class GatherMatcher:
            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                name = os.path.basename(path)
                if name == 'search_btn.png':
                    return (65, 1245)
                if name == 'search_confirm_btn.png':
                    return dt_mod.SEARCH_CONFIRM_POS if state['popup_open'] else None
                if name == 'gather_mine_btn.png':
                    # Lv.10 & Lv.9 -> not found; Lv.8 (3rd confirm tap) -> found
                    return (450, 700) if state['search_confirm_taps'] >= 3 else None
                if name == 'send_out_btn.png':
                    return (450, 1520) if state['in_dispatch'] else None
                if name == 'squad_idle_zz.png' and state['in_dispatch']:
                    # Squad 1 idle, Squad 2 busy, Squad 3 idle (widened badge_roi = (sx1-6, 1388, sx1+56, 1452))
                    if scan_area in ((90, 1388, 152, 1452), (462, 1388, 524, 1452), dt_mod.DISPATCH_BADGES_AREA):
                        return (scan_area[0] + 10, 1410)
                    return None
                if name == 'squad_busy_arrow.png' and state['in_dispatch']:
                    if scan_area == (276, 1388, 338, 1452):
                        return (295, 1410)
                    return None
                return None

        ocr_calls = []
        tab_ocr_calls = []

        class GatherOCR:
            def extract_texts(self, screen, scan_area=None):
                ocr_calls.append(scan_area)
                if scan_area == dt_mod.SEARCH_LEVEL_OCR_AREA:
                    return ['Lv.10']
                return []

            def get_text_position(self, screen, target_text, scan_area=None):
                tab_ocr_calls.append((target_text, scan_area))
                if target_text == '採集' and scan_area == dt_mod.SEARCH_GATHER_TAB_OCR_AREA:
                    return [410, 762, 490, 802]  # center = (450, 782)
                return None

        task.matcher = GatherMatcher()
        task.ocr_engine = GatherOCR()

        # Shorten poll timeout for fast unit test
        orig_poll = task._poll_template

        def fast_poll(template_path, timeout=4.0, threshold=0.80, scan_area=None, interval=0.3):
            return orig_poll(template_path, timeout=0.05, threshold=threshold, scan_area=scan_area, interval=0.01)

        task._poll_template = fast_poll

        self.assertTrue(task.run())
        self.assertEqual(task.dispatched_squad, 3)
        self.assertEqual(task.last_gather_info, 'Squad 3 -> Gold Lv.8')
        # Level OCR runs ONLY ONCE (Lv.10 initial read); Lv.9 & Lv.8 step via direct '-' taps
        self.assertEqual(ocr_calls, [dt_mod.SEARCH_LEVEL_OCR_AREA])
        self.assertIn(('採集', dt_mod.SEARCH_GATHER_TAB_OCR_AREA), tab_ocr_calls)
        self.assertIn((450, 782), driver.taps)
        self.assertIn(dt_mod.SEARCH_GOLD_CARD_POS, driver.taps)
        self.assertEqual(driver.taps.count(dt_mod.SEARCH_MINUS_POS), 2)
        self.assertEqual(driver.taps.count(dt_mod.SEARCH_CONFIRM_POS), 3)
        self.assertEqual(len(learned), 1)
        self.assertEqual(learned[0][0], 3)
        self.assertEqual(learned[0][1].shape, (40, 58, 3))
        # Squad 3 tapped, send_out tapped, Squad 1 & Squad 2 NEVER tapped
        self.assertIn((543, 1445), driver.taps)
        self.assertIn((450, 1520), driver.taps)
        self.assertNotIn((171, 1445), driver.taps)
        self.assertNotIn((357, 1445), driver.taps)
        self.assertTrue(any('Squad 3 sent to Lv.8 Gold Mine' in m for m in notified))

    def test_gather_all_configured_squads_busy_returns_false_and_cleans_up_ui(self):
        driver = FakeDriver(screen=np.full((1600, 900, 3), 50, dtype=np.uint8))
        task = dt_mod.GatherGoldTask(driver, gather_squads=[2, 3], gather_levels=[10])
        task._sleep = lambda _s: None
        cleanup_calls = []
        task._cleanup_gather_ui = lambda: cleanup_calls.append(True)
        task._ensure_world_map = lambda: (65, 1245)
        task._poll_template = lambda *a, **kw: (450, 1270)
        task._select_gather_gold_card = lambda: None
        disp_frame = np.full((1600, 900, 3), 50, dtype=np.uint8)
        task._open_mine_dispatch_for_level = lambda target_lv, skip_occupied=True: disp_frame

        class AllBusyMatcher:
            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                name = os.path.basename(path)
                # Even though Squad 1 is idle, Squads 2 & 3 are both busy
                if name == 'squad_idle_zz.png' and scan_area == (96, 1395, 146, 1445):
                    return (110, 1410)
                if name == 'squad_busy_arrow.png' and scan_area in (
                    (282, 1395, 332, 1445),
                    (468, 1395, 518, 1445),
                ):
                    return (scan_area[0] + 10, 1410)
                if name == 'send_out_btn.png':
                    return (450, 1520)
                return None

        task.matcher = AllBusyMatcher()
        self.assertFalse(task.run())
        self.assertIsNone(task.dispatched_squad)
        self.assertNotIn((171, 1445), driver.taps)  # Squad 1 never touched
        self.assertNotIn((450, 1520), driver.taps)  # send_out never tapped
        self.assertEqual(cleanup_calls, [True])

    def test_learn_squads_captures_1_to_4_never_sends_out_and_always_cleans_up(self):
        # 4 distinct high-contrast hero portraits when each squad card is tapped
        frames = []
        for seed in (101, 202, 303, 404):
            rng = np.random.RandomState(seed)
            f = np.full((1600, 900, 3), 25, dtype=np.uint8)
            f[718:766, 195:265] = rng.randint(0, 256, (48, 70, 3), dtype=np.uint8)
            frames.append(f)

        class SeqDriver(FakeDriver):
            def __init__(self):
                super().__init__(screen=frames[0])
                self._idx = 0

            def tap(self, x, y, jitter=0, sleep_time=0):
                super().tap(x, y, jitter=jitter, sleep_time=sleep_time)
                if (x, y) == (171, 1445):
                    self._idx = 0
                elif (x, y) == (357, 1445):
                    self._idx = 1
                elif (x, y) == (543, 1445):
                    self._idx = 2
                elif (x, y) == (728, 1445):
                    self._idx = 3

            def screenshot(self):
                return frames[self._idx]

        driver = SeqDriver()
        learned_cb = []
        task = dt_mod.LearnSquadsTask(driver, on_avatar_learned=lambda sid, t: learned_cb.append(sid))
        task._sleep = lambda _s: None
        cleanup_calls = []
        task._cleanup_gather_ui = lambda: cleanup_calls.append(True)

        ocr_calls = []
        tab_ocr_calls = []

        class SingleLevelOCR:
            def extract_texts(self, screen, scan_area=None):
                ocr_calls.append(scan_area)
                if scan_area == dt_mod.SEARCH_LEVEL_OCR_AREA:
                    return ['Lv.7']
                raise AssertionError(f'Unexpected OCR area: {scan_area}')

            def get_text_position(self, screen, target_text, scan_area=None):
                tab_ocr_calls.append((target_text, scan_area))
                if target_text == '採集' and scan_area == dt_mod.SEARCH_GATHER_TAB_OCR_AREA:
                    return [410, 762, 490, 802]  # center = (450, 782)
                return None

            def check_text_exists(self, *a, **kw):
                raise AssertionError('Unexpected check_text_exists in LearnSquadsTask')

        state = {'confirm_taps': 0, 'in_dispatch': False}
        orig_tap = driver.tap

        def tracking_tap(x, y, jitter=0, sleep_time=0):
            orig_tap(x, y, jitter=jitter, sleep_time=sleep_time)
            if (x, y) == dt_mod.SEARCH_CONFIRM_POS:
                state['confirm_taps'] += 1
            elif (x, y) == (450, 960):
                state['in_dispatch'] = True

        driver.tap = tracking_tap

        class LearnMatcher:
            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                name = os.path.basename(path)
                if name == 'search_btn.png':
                    return (65, 1245)
                if name == 'search_confirm_btn.png':
                    return dt_mod.SEARCH_CONFIRM_POS
                if name == 'gather_mine_btn.png' and scan_area == dt_mod.GATHER_MINE_BTN_AREA:
                    # 1st confirm finds no farm -> steps down via '-' -> 2nd confirm finds farm
                    return (450, 960) if state['confirm_taps'] >= 2 else None
                if name == 'squad_idle_zz.png' and state['in_dispatch']:
                    return (scan_area[0] + 10, 1410) if scan_area else (100, 1410)
                if name == 'send_out_btn.png' and state['in_dispatch']:
                    return (450, 1520)
                return None

        task.ocr_engine = SingleLevelOCR()
        task.matcher = LearnMatcher()
        orig_poll = task._poll_template

        def fast_poll(template_path, timeout=4.0, threshold=0.80, scan_area=None, interval=0.3):
            return orig_poll(template_path, timeout=0.05, threshold=threshold, scan_area=scan_area, interval=0.01)

        task._poll_template = fast_poll

        res = task.run()
        self.assertEqual(ocr_calls, [dt_mod.SEARCH_LEVEL_OCR_AREA])  # 1-shot level OCR only
        self.assertIn(('採集', dt_mod.SEARCH_GATHER_TAB_OCR_AREA), tab_ocr_calls)
        self.assertEqual(set(res.keys()), {1, 2, 3, 4})
        for sid in (1, 2, 3, 4):
            self.assertEqual(res[sid].shape, (40, 58, 3))
        self.assertEqual(learned_cb, [1, 2, 3, 4])
        self.assertIn((450, 782), driver.taps)  # 採集 tab via OCR
        self.assertIn(dt_mod.SEARCH_FARM_CARD_POS, driver.taps)   # 農田 card
        self.assertEqual(driver.taps.count(dt_mod.SEARCH_PLUS_POS), 3)  # Lv.7 -> Lv.10 (+3)
        self.assertIn(dt_mod.SEARCH_MINUS_POS, driver.taps)       # stepped down 1 level
        self.assertEqual(driver.taps.count(dt_mod.SEARCH_CONFIRM_POS), 2)
        self.assertIn((450, 960), driver.taps)                    # gather_mine_btn.png
        self.assertIn((171, 1445), driver.taps)
        self.assertIn((357, 1445), driver.taps)
        self.assertIn((543, 1445), driver.taps)
        self.assertIn((728, 1445), driver.taps)
        self.assertNotIn((450, 1520), driver.taps)  # NEVER sends out
        self.assertEqual(cleanup_calls, [True])     # ALWAYS cleans up in finally

        # If Dispatch screen disappeared before capture, _is_dispatch_screen guards against bogus captures
        task_dismissed = dt_mod.LearnSquadsTask(driver)
        task_dismissed._sleep = lambda _s: None
        task_dismissed._cleanup_gather_ui = lambda: None
        task_dismissed._ensure_world_map = lambda: (65, 1245)
        task_dismissed._poll_template = lambda *a, **kw: dt_mod.SEARCH_CONFIRM_POS
        task_dismissed._select_gather_farm_card = lambda: None
        task_dismissed._open_farm_dispatch = lambda: frames[0]
        task_dismissed._is_dispatch_screen = lambda _scr: False
        task_dismissed.matcher = LearnMatcher()
        self.assertEqual(task_dismissed.run(), {})

    def test_gather_march_conflict_retries_twice_on_lv10_then_falls_back_to_lv9_and_dispatches_s2(self):
        frame = np.full((1600, 900, 3), 40, dtype=np.uint8)
        frame[718:775, 195:265] = (80, 160, 210)
        driver = FakeDriver(screen=frame)
        notified = []
        task = dt_mod.GatherGoldTask(driver, gather_squads=[2, 3], gather_levels=[10, 9, 8, 7])
        task.set_notifier(notified.append)
        task._sleep = lambda _s: None
        task._ensure_world_map = lambda: (65, 1245)
        task._poll_template = lambda *a, **kw: (449, 1495)
        task._select_gather_gold_card = lambda: None

        searched_levels = []
        task._open_mine_dispatch_for_level = lambda target_lv, skip_occupied=True: (
            searched_levels.append(target_lv) or frame
        )
        close_calls = []
        task._close_dispatch_to_world = lambda: close_calls.append(True)

        send_out_count = {'n': 0}
        orig_tap = driver.tap

        def tracking_tap(x, y, **kwargs):
            orig_tap(x, y, **kwargs)
            if (x, y) == (450, 1520):
                send_out_count['n'] += 1

        driver.tap = tracking_tap

        class ConflictMatcher:
            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                name = os.path.basename(path)
                if name == 'squad_idle_zz.png' and scan_area in ((276, 1388, 338, 1452), dt_mod.DISPATCH_BADGES_AREA):
                    return (295, 1410)  # Squad 2 idle
                if name == 'send_out_btn.png':
                    return (450, 1520)
                if name == 'gather_conflict_cancel_btn.png':
                    # First 2 dispatches (Lv.10 attempts 1 & 2) hit march conflict; 3rd (Lv.9) succeeds
                    if send_out_count['n'] <= 2 and scan_area == dt_mod.GATHER_CONFLICT_CANCEL_AREA:
                        return (296, 1103)
                    return None
                return None

        task.matcher = ConflictMatcher()
        task.ocr_engine = type(
            'ConflictOCR', (),
            {'extract_texts': lambda self, scr, area=None: ['有其他指揮官正在向目標行軍']},
        )()

        self.assertTrue(task.run())
        self.assertEqual(searched_levels, [10, 10, 9])
        self.assertEqual(task.dispatched_squad, 2)
        self.assertEqual(task.last_gather_info, 'Squad 2 -> Gold Lv.9')
        self.assertEqual(driver.taps.count((296, 1103)), 2)  # 取消 tapped twice
        self.assertEqual(len(close_calls), 2)
        self.assertNotIn((171, 1445), driver.taps)           # Squad 1 never touched
        self.assertTrue(any('Squad 2 sent to Lv.9 Gold Mine' in m for m in notified))

    def test_exit_stuck_dismisses_gather_conflict_cancel_btn(self):
        driver = FakeDriver(screen=np.full((1600, 900, 3), 60, dtype=np.uint8))
        task = ExitStuckStateTask(driver)

        class ConflictOnlyMatcher:
            def find_template(self, screen, path, threshold=0.82, scan_area=None):
                if os.path.basename(path) == 'gather_conflict_cancel_btn.png':
                    self.last_area = scan_area
                    return (296, 1103)
                return None

        class ExplodingOCR:
            def get_text_position(self, *a, **kw):
                raise AssertionError('OCR must not run when gather_conflict_cancel_btn matches')

            def check_text_exists(self, *a, **kw):
                raise AssertionError('OCR must not run when gather_conflict_cancel_btn matches')

        matcher = ConflictOnlyMatcher()
        task.matcher = matcher
        task.ocr_engine = ExplodingOCR()

        self.assertTrue(task.run(screen=driver.screen))
        self.assertEqual(driver.taps, [(296, 1103)])
        self.assertEqual(matcher.last_area, dt_mod.GATHER_CONFLICT_CANCEL_AREA)

    def test_gather_modal_black_zone_confirm_and_chained_conflict(self):
        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)

        # 1. Normal dispatch (no modal): zero OCR, zero taps, returns False
        drv1 = FakeDriver(screen=frame)
        t1 = dt_mod.GatherGoldTask(drv1)
        t1._sleep = lambda _s: None
        t1.matcher = type('NoModal', (), {'find_template': lambda self, *a, **kw: None})()
        t1.ocr_engine = type(
            'NoOCR', (),
            {'extract_texts': lambda self, *a, **kw: (_ for _ in ()).throw(AssertionError('No OCR expected'))},
        )()
        self.assertFalse(t1._dismiss_march_conflict())
        self.assertEqual(drv1.taps, [])

        # 2. Black-zone warning alone: taps green 確定 (602, 1103), second check sees no modal -> False
        drv2 = FakeDriver(screen=frame)
        t2 = dt_mod.GatherGoldTask(drv2)
        t2._sleep = lambda _s: None
        checks2 = {'n': 0}

        class BlackZoneMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                checks2['n'] += 1
                return (296, 1103) if checks2['n'] == 1 else None

        ocr_areas2 = []
        t2.matcher = BlackZoneMatcher()
        t2.ocr_engine = type(
            'BZOCR', (),
            {'extract_texts': lambda self, scr, area=None: ocr_areas2.append(area) or ['注意！黑色區域中採集的部隊可能會被其他部隊攻擊，您是否要繼續前往採集？']},
        )()
        self.assertFalse(t2._dismiss_march_conflict())
        self.assertEqual(drv2.taps, [dt_mod.GATHER_CONFLICT_CONFIRM_POS])
        self.assertEqual(ocr_areas2, [dt_mod.GATHER_MODAL_TEXT_AREA])

        # 3. Black-zone warning followed immediately by other-commander conflict -> confirm then cancel -> True
        drv3 = FakeDriver(screen=frame)
        t3 = dt_mod.GatherGoldTask(drv3)
        t3._sleep = lambda _s: None
        t3.matcher = type('AlwaysModal', (), {'find_template': lambda self, *a, **kw: (296, 1103)})()
        ocr_seq = [
            ['注意！黑色區域中採集的部隊可能會被其他部隊攻擊'],
            ['有其他指揮官正在向目標行軍，確定要繼續行軍嗎？'],
        ]
        t3.ocr_engine = type(
            'SeqOCR', (),
            {'extract_texts': lambda self, scr, area=None: ocr_seq.pop(0)},
        )()
        self.assertTrue(t3._dismiss_march_conflict())
        self.assertEqual(drv3.taps, [dt_mod.GATHER_CONFLICT_CONFIRM_POS, (296, 1103)])

    def test_adjust_search_level_ocr_failure_falls_back_to_plus_9_then_minus(self):
        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)
        driver = FakeDriver(screen=frame)
        task = dt_mod.GatherGoldTask(driver)
        task._sleep = lambda _s: None
        task.ocr_engine = type('EmptyOCR', (), {'extract_texts': lambda self, *a, **kw: ['no-digits']})()

        result_lv = task._adjust_search_level(target_lv=8, current_lv=None)
        self.assertEqual(result_lv, 8)
        self.assertEqual(driver.taps.count(dt_mod.SEARCH_PLUS_POS), 9)
        self.assertEqual(driver.taps.count(dt_mod.SEARCH_MINUS_POS), 2)

    def test_gather_level_range_expands_highest_to_lowest_and_steps_above_10(self):
        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)

        # Range [6, 12] and [12, 6] both expand descending 12 -> 6
        drv = FakeDriver(screen=frame)
        task = dt_mod.GatherGoldTask(drv, gather_squads=[2], gather_levels=[6, 12])
        self.assertEqual(task.gather_levels, [12, 11, 10, 9, 8, 7, 6])
        task.gather_levels = [12, 6]
        self.assertEqual(task.gather_levels, [12, 11, 10, 9, 8, 7, 6])
        task.gather_levels = '9-12'
        self.assertEqual(task.gather_levels, [12, 11, 10, 9])

        # Stepping from Lv.1 to Lv.12 requires 11 '+' taps (must not clamp at 10)
        task._sleep = lambda _s: None
        task.ocr_engine = type('Lv1OCR', (), {'extract_texts': lambda self, *a, **kw: ['Lv.1']})()
        res = task._adjust_search_level(target_lv=12, current_lv=None)
        self.assertEqual(res, 12)
        self.assertEqual(drv.taps.count(dt_mod.SEARCH_PLUS_POS), 11)
        self.assertEqual(drv.taps.count(dt_mod.SEARCH_MINUS_POS), 0)

        # OCR failure fallback with max configured Lv.12 taps '+' 11x to reach Lv.12
        drv2 = FakeDriver(screen=frame)
        task2 = dt_mod.GatherGoldTask(drv2, gather_squads=[2], gather_levels=[6, 12])
        task2._sleep = lambda _s: None
        task2.ocr_engine = type('EmptyOCR', (), {'extract_texts': lambda self, *a, **kw: ['no-digits']})()
        res2 = task2._adjust_search_level(target_lv=12, current_lv=None)
        self.assertEqual(res2, 12)
        self.assertEqual(drv2.taps.count(dt_mod.SEARCH_PLUS_POS), 11)
        self.assertEqual(drv2.taps.count(dt_mod.SEARCH_MINUS_POS), 0)

    def test_wait_for_dispatch_screen_handles_pre_dispatch_black_zone_and_conflict(self):
        frame_modal = np.full((1600, 900, 3), 40, dtype=np.uint8)
        frame_disp = np.full((1600, 900, 3), 90, dtype=np.uint8)

        # 1. Pre-Dispatch black-zone warning -> taps (602, 1103) once -> next frame opens Dispatch
        drv_bz = FakeDriver(screen=frame_modal)
        t_bz = dt_mod.GatherGoldTask(drv_bz)
        t_bz._sleep = lambda _s: None
        orig_tap = drv_bz.tap

        def tap_opens_dispatch(x, y, **kwargs):
            orig_tap(x, y, **kwargs)
            if (x, y) == dt_mod.GATHER_CONFLICT_CONFIRM_POS:
                drv_bz.screen = frame_disp

        drv_bz.tap = tap_opens_dispatch

        class PreDispMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                name = os.path.basename(path)
                if scr is frame_disp and name == 'send_out_btn.png':
                    return (450, 1520)
                if scr is frame_modal and name == 'gather_conflict_cancel_btn.png' and scan_area == dt_mod.GATHER_CONFLICT_CANCEL_AREA:
                    return (296, 1103)
                return None

        t_bz.matcher = PreDispMatcher()
        t_bz.ocr_engine = type(
            'BZOCR', (),
            {'extract_texts': lambda self, scr, area=None: ['注意！黑色區域中採集的部隊可能會被其他部隊攻擊，您是否要繼續前往採集？']},
        )()
        res = t_bz._wait_for_dispatch_screen(timeout=1.0)
        self.assertIs(res, frame_disp)
        self.assertEqual(drv_bz.taps, [dt_mod.GATHER_CONFLICT_CONFIRM_POS])

        # 2. Pre-Dispatch other-commander conflict -> taps cancel (296, 1103) and returns None immediately
        drv_cf = FakeDriver(screen=frame_modal)
        t_cf = dt_mod.GatherGoldTask(drv_cf)
        t_cf._sleep = lambda _s: None
        t_cf.matcher = PreDispMatcher()
        t_cf.ocr_engine = type(
            'CFOCR', (),
            {'extract_texts': lambda self, scr, area=None: ['有其他指揮官正在向目標行軍，確定要繼續行軍嗎？']},
        )()
        self.assertIsNone(t_cf._wait_for_dispatch_screen(timeout=4.0))
        self.assertEqual(drv_cf.taps, [(296, 1103)])
        self.assertEqual(drv_cf.screenshots, 1)

        # 3. Normal Dispatch frame -> returns immediately with zero OCR
        drv_ok = FakeDriver(screen=frame_disp)
        t_ok = dt_mod.GatherGoldTask(drv_ok)
        t_ok._sleep = lambda _s: None
        t_ok.matcher = PreDispMatcher()
        t_ok.ocr_engine = type(
            'NoOCR', (),
            {'extract_texts': lambda self, *a, **kw: (_ for _ in ()).throw(AssertionError('Zero OCR expected'))},
        )()
        self.assertIs(t_ok._wait_for_dispatch_screen(timeout=1.0), frame_disp)
        self.assertEqual(drv_ok.taps, [])


class TestMondayGatherTask(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def test_timer_ocr_helpers_parse_hms_dispatch_durations_and_sidebar(self):
        self.assertEqual(dt_mod.parse_hms_seconds('07:47:32'), 7 * 3600 + 47 * 60 + 32)
        self.assertEqual(dt_mod.parse_hms_seconds('00:02:16'), 136)
        self.assertEqual(dt_mod.parse_hms_seconds('0:05:09'), 309)
        self.assertIsNone(dt_mod.parse_hms_seconds('預計於2026-12-19 10:06結束'))
        self.assertIsNone(dt_mod.parse_hms_seconds(''))
        self.assertIsNone(dt_mod.parse_hms_seconds(None))

        # Ignores single-colon YYYY-MM-DD HH:MM game timestamp and parses gather + march
        gather_s, march_s = dt_mod.extract_dispatch_durations([
            '採集時間', '07:47:32', '預計於2026-12-19 10:06結束', '出征', '00:02:16'
        ])
        self.assertEqual((gather_s, march_s), (7 * 3600 + 47 * 60 + 32, 136))
        self.assertEqual(dt_mod.extract_dispatch_durations(['04:00:00']), (14400, 0))
        self.assertEqual(dt_mod.extract_dispatch_durations(['預計於2026-12-19 10:06結束']), (None, 0))
        # Rejects invalid MM/SS and guards against upside-down OCR durations (e.g. 97:00:00)
        self.assertIsNone(dt_mod.parse_hms_seconds('00:65:00'))
        self.assertIsNone(dt_mod.parse_hms_seconds('00:05:75'))
        self.assertEqual(
            dt_mod.extract_dispatch_durations(['採集時間', '00:52:39', '出征', '97:00:00']),
            (3159, 0),
        )
        self.assertEqual(
            dt_mod.extract_dispatch_durations(['採集時間', '07:47:32', '出征', '67:10:00']),
            (7 * 3600 + 47 * 60 + 32, 0),
        )
        self.assertEqual(
            dt_mod.extract_dispatch_durations(['採集時間', '97:00:00', '出征', '00:00:46']),
            (None, 0),
        )

        # Sidebar timer ROI right of avatar center (cx=58, cy=450) -> widened (95, 408, 255, 498)
        screen = np.zeros((1600, 900, 3), dtype=np.uint8)
        seen_rois = []

        class SidebarOCR:
            def extract_texts(self, scr, roi=None):
                seen_rois.append(roi)
                return ['採集中', '03:24:48']

        status_txt, rem_both = dt_mod.read_sidebar_status_and_remaining(screen, (58, 450), SidebarOCR())
        self.assertEqual(status_txt, '採集中 03:24:48')
        self.assertEqual(rem_both, 3 * 3600 + 24 * 60 + 48)
        self.assertEqual(seen_rois, [(95, 408, 255, 498)])

        rem = dt_mod.read_sidebar_remaining_seconds(screen, (58, 450), SidebarOCR())
        self.assertEqual(rem, 3 * 3600 + 24 * 60 + 48)
        self.assertEqual(dt_mod.read_sidebar_status_and_remaining(None, (58, 450), SidebarOCR()), ('', None))
        self.assertIsNone(dt_mod.read_sidebar_remaining_seconds(None, (58, 450), SidebarOCR()))
        self.assertIsNone(dt_mod.read_sidebar_remaining_seconds(screen, None, SidebarOCR()))

    def test_monday_gather_skips_too_early_lv10_and_dispatches_busy_squad3_on_lv9(self):
        from datetime import datetime

        rng = np.random.RandomState(55)
        frame = np.full((1600, 900, 3), 35, dtype=np.uint8)
        frame[718:766, 195:265] = rng.randint(0, 256, (48, 70, 3), dtype=np.uint8)
        driver = FakeDriver(screen=frame)

        now = datetime(2026, 12, 19, 3, 20, 0)
        target_dt = datetime(2026, 12, 19, 11, 0, 0)  # 7h40m ahead in PC local time
        notified = []
        learned = []
        task = dt_mod.MondayGatherTask(
            driver,
            target_squad=3,
            target_dt=target_dt,
            gather_levels=[10, 9, 8, 7],
            on_avatar_learned=lambda sid, t: learned.append((sid, t.shape)),
            now_fn=lambda: now,
        )
        task.set_notifier(notified.append)
        task._sleep = lambda _s: None
        task._ensure_world_map = lambda: (65, 1245)
        task._poll_template = lambda *a, **kw: dt_mod.SEARCH_CONFIRM_POS
        task._select_gather_gold_card = lambda: None
        close_calls = []
        task._close_dispatch_to_world = lambda: close_calls.append(True)

        searched = []
        task._open_mine_dispatch_for_level = lambda lv, current_lv=None: searched.append(lv) or frame

        # Lv.10 finishes at 10:22 (<= 11:00 -> skip!); Lv.9 finishes at 11:35 (> 11:00 -> dispatch!)
        # Even though Lv.9 game text says UTC+8 '10:30', PC local clock 03:20 + 08:15 = 11:35 qualifies!
        ocr_by_level = {
            10: ['採集時間', '07:00:00', '預計於2026-12-19 09:20結束', '出征', '00:02:00'],
            9: ['採集時間', '08:10:00', '預計於2026-12-19 10:30結束', '出征', '00:05:00'],
        }
        task.ocr_engine = type(
            'MondayOCR', (),
            {'extract_texts': lambda self, scr, area=None: ocr_by_level[searched[-1]] if area == dt_mod.DISPATCH_TIME_OCR_AREA else []},
        )()

        class BusySquadMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                name = os.path.basename(path)
                # Squad 3 is BUSY (no squad_idle_zz.png) — MondayGatherTask must still select & send it!
                if name == 'squad_busy_arrow.png':
                    return (480, 1410)
                if name == 'send_out_btn.png':
                    return (450, 1520)
                return None

        task.matcher = BusySquadMatcher()

        self.assertTrue(task.run())
        self.assertEqual(searched, [10, 9])
        self.assertEqual(len(close_calls), 1)  # closed Dispatch after Lv.10 too early
        self.assertEqual(task.dispatched_squad, 3)
        self.assertEqual(task.last_gather_info, 'Monday Squad 3 -> Gold Lv.9 (est 11:35)')
        self.assertEqual(driver.taps.count((543, 1445)), 2)  # Squad 3 tapped on Lv.10 & Lv.9
        self.assertEqual(driver.taps.count((450, 1520)), 1)  # send_out tapped ONLY on Lv.9
        self.assertNotIn((171, 1445), driver.taps)           # Squad 1 never touched
        self.assertEqual(learned[-1], (3, (40, 58, 3)))
        self.assertTrue(any('Monday Gather: Squad 3 -> Lv.9 Gold Mine (est. finish 11:35)' in m for m in notified))

    def test_monday_gather_returns_false_and_cleans_up_when_no_level_reaches_target(self):
        from datetime import datetime

        frame = np.full((1600, 900, 3), 40, dtype=np.uint8)
        driver = FakeDriver(screen=frame)
        now = datetime(2026, 12, 19, 3, 20, 0)
        target_dt = datetime(2026, 12, 19, 11, 0, 0)
        task = dt_mod.MondayGatherTask(
            driver, target_squad=4, target_dt=target_dt, gather_levels=[10, 9], now_fn=lambda: now
        )
        task._sleep = lambda _s: None
        task._ensure_world_map = lambda: (65, 1245)
        task._poll_template = lambda *a, **kw: dt_mod.SEARCH_CONFIRM_POS
        task._select_gather_gold_card = lambda: None
        task._open_mine_dispatch_for_level = lambda lv, current_lv=None: frame
        task._close_dispatch_to_world = lambda: None
        cleanup_calls = []
        task._cleanup_gather_ui = lambda: cleanup_calls.append(True)
        task.ocr_engine = type(
            'ShortOCR', (),
            {'extract_texts': lambda self, scr, area=None: ['採集時間', '05:00:00', '出征', '00:01:00']},
        )()
        task.matcher = type(
            'SendOutMatcher', (),
            {'find_template': lambda self, scr, path, **kw: (450, 1520) if os.path.basename(path) == 'send_out_btn.png' else None},
        )()

        self.assertFalse(task.run())
        self.assertIsNone(task.dispatched_squad)
        self.assertNotIn((450, 1520), driver.taps)
        self.assertEqual(cleanup_calls, [True])

    def test_recall_gathering_squad_task_live_relocate_disappeared_and_fallback(self):
        rng = np.random.RandomState(61)
        avatar_tmpl = rng.randint(0, 256, (40, 58, 3), dtype=np.uint8)

        # 1. Live avatar_template row-shift: stale avatar_pos was y=502, but fresh frame shows squad shifted up to y=403!
        fresh_shifted = np.full((1600, 900, 3), 30, dtype=np.uint8)
        fresh_shifted[383:423, 25:83] = avatar_tmpl  # center = (54, 403) inside (10, 340, 115, 760)
        drv1 = FakeDriver(screen=fresh_shifted)
        notified1 = []
        t1 = dt_mod.RecallGatheringSquadTask(
            drv1, squad_id=3, avatar_pos=(58, 502), avatar_template=avatar_tmpl
        )
        t1.set_notifier(notified1.append)
        t1._sleep = lambda _s: None
        seen_areas = []

        from vision.matcher import TemplateMatcher

        class LiveShiftMatcher:
            def find_template_img(self, scr, tmpl, threshold=0.80, scan_area=None):
                return TemplateMatcher.find_template_img(scr, tmpl, threshold=threshold, scan_area=scan_area)

            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                if os.path.basename(path) == 'squad_recall_btn.png':
                    seen_areas.append(scan_area)
                    return (285, 403)
                return None

        t1.matcher = LiveShiftMatcher()
        t1.ocr_engine = FakeOCR(texts=['採集中 01:23:45'])
        self.assertTrue(t1.run())
        self.assertEqual(drv1.screenshots, 1)  # 1 fresh pre-tap shot, 0 post-tap shots
        self.assertEqual(seen_areas, [(245, 373, 325, 448)])
        self.assertEqual(drv1.taps, [(285, 403)])  # tapped live shifted row, NOT stale y=502
        self.assertEqual(notified1, ['↩️ Recalled gathering Squad 3'])

        # 1b. Live squad matched recall button, but OCR shows non-gathering (e.g. marching/rallying) -> MUST NOT tap!
        drv1b = FakeDriver(screen=fresh_shifted)
        notified1b = []
        t1b = dt_mod.RecallGatheringSquadTask(
            drv1b, squad_id=3, avatar_pos=(58, 502), avatar_template=avatar_tmpl
        )
        t1b.set_notifier(notified1b.append)
        t1b._sleep = lambda _s: None
        t1b.matcher = LiveShiftMatcher()
        t1b.ocr_engine = FakeOCR(texts=['行軍中 00:01:20'])
        self.assertFalse(t1b.run())
        self.assertEqual(drv1b.taps, [])
        self.assertEqual(notified1b, [])

        # 1c. Gathering with remaining time < 10 minutes (00:09:59) -> skip recall without tapping
        drv1c = FakeDriver(screen=fresh_shifted)
        notified1c = []
        t1c = dt_mod.RecallGatheringSquadTask(
            drv1c, squad_id=3, avatar_pos=(58, 502), avatar_template=avatar_tmpl
        )
        t1c.set_notifier(notified1c.append)
        t1c._sleep = lambda _s: None
        t1c.matcher = LiveShiftMatcher()
        t1c.ocr_engine = FakeOCR(texts=['採集中 00:09:59'])
        self.assertFalse(t1c.run())
        self.assertEqual(drv1c.taps, [])
        self.assertEqual(notified1c, [])

        # 1d. Gathering with remaining time == 10 minutes (00:10:00) -> recall proceeds
        drv1d = FakeDriver(screen=fresh_shifted)
        notified1d = []
        t1d = dt_mod.RecallGatheringSquadTask(
            drv1d, squad_id=3, avatar_pos=(58, 502), avatar_template=avatar_tmpl
        )
        t1d.set_notifier(notified1d.append)
        t1d._sleep = lambda _s: None
        t1d.matcher = LiveShiftMatcher()
        t1d.ocr_engine = FakeOCR(texts=['採集中 00:10:00'])
        self.assertTrue(t1d.run())
        self.assertEqual(drv1d.taps, [(285, 403)])
        self.assertEqual(notified1d, ['↩️ Recalled gathering Squad 3'])

        # 1e. Gathering with unreadable timer (None) -> recall still proceeds
        drv1e = FakeDriver(screen=fresh_shifted)
        notified1e = []
        t1e = dt_mod.RecallGatheringSquadTask(
            drv1e, squad_id=3, avatar_pos=(58, 502), avatar_template=avatar_tmpl
        )
        t1e.set_notifier(notified1e.append)
        t1e._sleep = lambda _s: None
        t1e.matcher = LiveShiftMatcher()
        t1e.ocr_engine = FakeOCR(texts=['採集中'])
        self.assertTrue(t1e.run())
        self.assertEqual(drv1e.taps, [(285, 403)])
        self.assertEqual(notified1e, ['↩️ Recalled gathering Squad 3'])

        # 2. Disappeared squad (already returned) -> returns False with 0 taps & 0 notifications
        empty_frame = np.full((1600, 900, 3), 30, dtype=np.uint8)
        drv2 = FakeDriver(screen=empty_frame)
        notified2 = []
        t2 = dt_mod.RecallGatheringSquadTask(
            drv2, squad_id=3, avatar_pos=(58, 502), avatar_template=avatar_tmpl
        )
        t2.set_notifier(notified2.append)
        t2.matcher = LiveShiftMatcher()
        self.assertFalse(t2.run())
        self.assertEqual(drv2.taps, [])
        self.assertEqual(notified2, [])

        # 3. Backward-compat avatar_template=None + fallback (285, cy) verifies sidebar OCR shows gathering + contextual reason
        gathering_ocr = FakeOCR(texts=['採集中 01:00:00'])
        drv3 = FakeDriver(screen=empty_frame)
        notified3 = []
        t3 = dt_mod.RecallGatheringSquadTask(
            drv3, squad_id=2, avatar_pos=(58, 403), screen=empty_frame, reason='  switching to rally  ',
        )
        t3.set_notifier(notified3.append)
        t3.matcher = type('NoMatch', (), {'find_template': lambda self, *a, **kw: None})()
        t3.ocr_engine = gathering_ocr
        self.assertTrue(t3.run())
        self.assertEqual(drv3.screenshots, 0)
        self.assertEqual(drv3.taps, [(285, 403)])
        self.assertEqual(notified3, ['↩️ Recalled gathering Squad 2 (switching to rally)'])

        # 4. Explicit Tue pre-11:00 reason vs whitespace-only reason (omits parentheses)
        notified4 = []
        t4 = dt_mod.RecallGatheringSquadTask(
            FakeDriver(screen=empty_frame), squad_id=4, avatar_pos=(58, 403), screen=empty_frame, reason='Tue pre-11:00',
        )
        t4.set_notifier(notified4.append)
        t4.matcher = t3.matcher
        t4.ocr_engine = gathering_ocr
        self.assertTrue(t4.run())
        self.assertEqual(notified4, ['↩️ Recalled gathering Squad 4 (Tue pre-11:00)'])

        notified5 = []
        t5 = dt_mod.RecallGatheringSquadTask(
            FakeDriver(screen=empty_frame), squad_id=4, avatar_pos=(58, 403), screen=empty_frame, reason='   ',
        )
        t5.set_notifier(notified5.append)
        t5.matcher = t3.matcher
        t5.ocr_engine = gathering_ocr
        self.assertTrue(t5.run())
        self.assertEqual(notified5, ['↩️ Recalled gathering Squad 4'])

    def test_gather_tab_uses_ocr_shifted_pos_simplified_and_aborts_on_miss(self):
        frame = np.full((1600, 900, 3), 40, dtype=np.uint8)

        # 1. Shifted '採集' tab (e.g. extra event tab shifts it left to x=310)
        drv1 = FakeDriver(screen=frame)
        t1 = dt_mod.GatherGoldTask(drv1)
        t1._sleep = lambda _s: None
        t1.ocr_engine = type(
            'ShiftedOCR', (),
            {
                'get_text_position': lambda self, img, kw, scan_area=None: (
                    [270, 760, 350, 804] if kw == '採集' and scan_area == dt_mod.SEARCH_GATHER_TAB_OCR_AREA else None
                ),
            },
        )()
        self.assertTrue(t1._select_gather_gold_card())
        self.assertEqual(drv1.taps, [(310, 782), dt_mod.SEARCH_GOLD_CARD_POS])

        # 2. Simplified Chinese '采集' tab
        drv2 = FakeDriver(screen=frame)
        t2 = dt_mod.LearnSquadsTask(drv2)
        t2._sleep = lambda _s: None
        t2.ocr_engine = type(
            'SimplifiedOCR', (),
            {
                'get_text_position': lambda self, img, kw, scan_area=None: (
                    [510, 764, 590, 800] if kw == '采集' and scan_area == dt_mod.SEARCH_GATHER_TAB_OCR_AREA else None
                ),
            },
        )()
        self.assertTrue(t2._select_gather_farm_card())
        self.assertEqual(drv2.taps, [(550, 782), dt_mod.SEARCH_FARM_CARD_POS])

        # 3. OCR cannot find Gather tab -> returns False, never blind-taps tab or mine card
        drv3 = FakeDriver(screen=frame)
        t3 = dt_mod.GatherGoldTask(drv3)
        t3._sleep = lambda _s: None
        t3.ocr_engine = type('MissOCR', (), {'get_text_position': lambda self, *a, **kw: None})()
        self.assertFalse(t3._select_gather_gold_card())
        self.assertEqual(drv3.taps, [])


class TestGoToChatTask(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def test_already_on_alliance_chat_returns_true_with_zero_taps(self):
        driver = FakeDriver()
        task = dt_mod.GoToChatTask(driver)
        task.matcher = FakeMatcherByTemplate({
            'chat_alliance_selected.png': (337, 163),
            'send_emoji_btn.png': (750, 1500),
        })
        self.assertTrue(task.run())
        self.assertEqual(driver.taps, [])
        self.assertEqual(driver.screenshots, 1)

    def test_world_chat_with_unselected_alliance_tab_switches_and_waits_for_highlighted(self):
        from unittest import mock

        now = [100.0]
        switched_at = [None]
        seen_areas = []

        class SwitchDriver(FakeDriver):
            def tap(self, x, y, jitter=3, sleep_time=0.5):
                self.taps.append((x, y))
                if (x, y) == (337, 163):
                    switched_at[0] = now[0]
                return True

        class SwitchMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name in ('chat_alliance_selected.png', 'chat_alliance_btn.png'):
                    seen_areas.append(scan_area)
                if switched_at[0] is None:
                    # Initial frame: on World/Private chat (send_emoji + unselected alliance btn, NO selected btn)
                    if name == 'send_emoji_btn.png':
                        return (750, 1500)
                    if name == 'chat_alliance_btn.png':
                        return (337, 163)
                    return None
                # After tapping unselected tab, highlighted Alliance tab renders after 1.0s (< switch_timeout 3.0s)
                if now[0] - switched_at[0] >= 1.0:
                    if name == 'chat_alliance_selected.png':
                        return (337, 163)
                    if name == 'send_emoji_btn.png':
                        return (750, 1500)
                return None

        drv = SwitchDriver()
        task = dt_mod.GoToChatTask(drv)
        task.matcher = SwitchMatcher()
        task._sleep = lambda sec: now.__setitem__(0, now[0] + sec)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            ok = task.run(open_timeout=6.0, switch_timeout=3.0)

        self.assertTrue(ok)
        # Tapped unselected Alliance tab directly — did NOT tap (400, 1500)
        self.assertEqual(drv.taps, [(337, 163)])
        self.assertAlmostEqual(now[0], 101.0, places=5)
        self.assertTrue(all(a == dt_mod.CHAT_ALLIANCE_TAB_AREA for a in seen_areas), seen_areas)

    def test_open_from_base_slow_render_returns_immediately_at_2_5s(self):
        from unittest import mock

        now = [200.0]

        class OpenDriver(FakeDriver):
            def tap(self, x, y, jitter=3, sleep_time=0.5):
                self.taps.append((x, y))
                return True

        class SlowRenderMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                # Initial home/world view shows base_btn.png so A6 allows tapping chat bar (400, 1500)
                if now[0] < 202.5 and name == 'base_btn.png':
                    return (800, 1450)
                # Renders at +2.5s (well within 6.0s open_timeout)
                if now[0] >= 202.5:
                    if name == 'chat_alliance_selected.png':
                        return (337, 163)
                    if name == 'send_emoji_btn.png':
                        return (750, 1500)
                return None

        drv = OpenDriver()
        task = dt_mod.GoToChatTask(drv)
        task.matcher = SlowRenderMatcher()
        task._sleep = lambda sec: now.__setitem__(0, now[0] + sec)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            ok = task.run(open_timeout=6.0, switch_timeout=3.0)

        self.assertTrue(ok)
        self.assertEqual(drv.taps, [(400, 1500)])
        # Returned right at 2.5s without waiting full 6.0s
        self.assertAlmostEqual(now[0], 202.5, places=5)

    def test_emoji_only_screen_without_alliance_tab_times_out_and_returns_false(self):
        from unittest import mock

        now = [300.0]
        drv = FakeDriver()
        task = dt_mod.GoToChatTask(drv)
        # Only send_emoji_btn.png matches; neither chat_alliance_selected nor chat_alliance_btn nor home/world appears
        # Per A6: refuses to blind-tap (400, 1500) when neither base_btn nor world_btn is visible
        task.matcher = FakeMatcherByTemplate({'send_emoji_btn.png': (750, 1500)})
        task._sleep = lambda sec: now.__setitem__(0, now[0] + sec)

        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            ok = task.run(open_timeout=6.0, switch_timeout=3.0)

        self.assertFalse(ok)
        self.assertEqual(drv.taps, [])
        self.assertAlmostEqual(now[0], 300.0, places=5)

    def test_a6_go_to_chat_navigates_go_back_to_home_and_refuses_blind_tap(self):
        from unittest import mock

        # 1. Popup with go_back_btn -> taps go_back_btn -> reveals world_btn -> taps (400, 1500) -> opens Alliance chat
        now = [400.0]
        step = [0]

        class NavDriver(FakeDriver):
            def tap(self, x, y, jitter=3, sleep_time=0.5):
                self.taps.append((x, y))
                if (x, y) == (60, 1500):
                    step[0] = 1
                elif (x, y) == (400, 1500):
                    step[0] = 2
                return True

        class NavMatcher:
            def find_template(self, screen, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if step[0] == 0 and name == 'go_back_btn.png':
                    return (60, 1500)
                if step[0] == 1 and name == 'world_btn.png':
                    return (800, 1450)
                if step[0] == 2 and name in ('chat_alliance_selected.png', 'send_emoji_btn.png'):
                    return (337, 163) if 'alliance' in name else (750, 1500)
                return None

        drv = NavDriver()
        t = dt_mod.GoToChatTask(drv)
        t.matcher = NavMatcher()
        t._sleep = lambda sec: now.__setitem__(0, now[0] + sec)
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            self.assertTrue(t.run(open_timeout=6.0, switch_timeout=3.0))
        self.assertEqual(drv.taps, [(60, 1500), (400, 1500)])

        # 2. go_back_btn never reveals home/world -> caps at 2 go_back taps and NEVER blind-taps (400, 1500)
        drv2 = FakeDriver()
        t2 = dt_mod.GoToChatTask(drv2)
        t2.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})
        t2._sleep = lambda _s: None
        self.assertFalse(t2.run(open_timeout=6.0, switch_timeout=3.0))
        self.assertEqual(drv2.taps, [(60, 1500), (60, 1500)])
        self.assertNotIn((400, 1500), drv2.taps)


class TestReviewFixesTasks(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def test_a1_dig_get_counter_seconds_checks_gift_on_ocr_miss_and_1s_retry(self):
        from unittest import mock

        # 1. OCR misses while gift_available.png is visible -> returns 0 immediately with zero retry sleep
        drv1 = FakeDriver()
        t1 = DigTask(drv1, dig_strategy='pre_tap')
        t1.determine_dig_type = lambda _img: dt_mod.DigType.Excavator
        t1.ocr_engine = FakeOCR(texts=[])
        t1.matcher = FakeMatcherByTemplate({'gift_available.png': (445, 720)})
        sleeps1 = []
        t1._sleep = sleeps1.append
        self.assertEqual(t1.get_counter_seconds(max_wait=10.0), 0)
        self.assertEqual(sleeps1, [])

        # 2. OCR misses and gift_available.png absent -> sleeps 1.0s (not 5.0s) between retries
        now = [100.0]
        drv2 = FakeDriver()
        t2 = DigTask(drv2, dig_strategy='pre_tap')
        t2.determine_dig_type = lambda _img: dt_mod.DigType.Excavator
        t2.ocr_engine = FakeOCR(texts=[])
        t2.matcher = FakeMatcherByTemplate({})
        sleeps2 = []

        def fake_sleep(sec):
            sleeps2.append(sec)
            now[0] += sec

        t2._sleep = fake_sleep
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            self.assertEqual(t2.get_counter_seconds(max_wait=2.5), -1)
        self.assertEqual(sleeps2, [1.0, 1.0, 0.5])

    def test_a5_flower_lucky_congrats_unwind_and_lucky_gift_exit_in_stuck_and_home(self):
        from unittest import mock

        # 1. SendChatFlowerTask: go_to_chat_task raising TaskKilled triggers return_to_home(); missing final go_back unwinds and returns True
        orig_chat = dt_mod.GoToChatTask
        try:
            class KillChat:
                def __init__(self, drv):
                    pass

                def set_kill_event(self, ev):
                    pass

                def run(self):
                    raise TaskKilled('killed in chat')

            dt_mod.GoToChatTask = KillChat
            f1 = SendChatFlowerTask(FakeDriver())
            unwinds1 = []
            f1.return_to_home = lambda: unwinds1.append(True) or True
            with self.assertRaises(TaskKilled):
                f1.run()
            self.assertEqual(unwinds1, [True])

            class OkChat:
                def __init__(self, drv):
                    pass

                def set_kill_event(self, ev):
                    pass

                def run(self):
                    return True

            dt_mod.GoToChatTask = OkChat
            f2 = SendChatFlowerTask(FakeDriver())
            f2._sleep = lambda _s: None
            unwinds2 = []
            f2.return_to_home = lambda: unwinds2.append(True) or True
            f2.wait_and_click = lambda path, **kw: os.path.basename(path) != 'go_back_btn.png'
            self.assertTrue(f2.run())
            self.assertEqual(unwinds2, [True])
        finally:
            dt_mod.GoToChatTask = orig_chat

        # 2. LuckyGiftTask: screenshot() returning None guards save_capture, and failed exit click calls return_to_home while returning True
        drv_lg = FakeDriver()
        drv_lg.screenshot = lambda: None
        lg = LuckyGiftTask(drv_lg)
        lg._sleep = lambda _s: None
        lg.wait_and_click = lambda path, **kw: os.path.basename(path) in ('gift_open_btn.png', 'like_btn.png')
        lg_unwinds = []
        lg.return_to_home = lambda: lg_unwinds.append(True) or True
        with mock.patch.object(dt_mod, '_poll_and_click_any', return_value=True):
            self.assertTrue(lg.run(trigger_pos=(650, 1380)))
        self.assertIsNone(lg.last_capture_id)
        self.assertEqual(lg_unwinds, [True])

        # 3. CongratulationsTask: failure after tapping notification unwinds via return_to_home()
        cg = dt_mod.CongratulationsTask(FakeDriver())
        cg._sleep = lambda _s: None
        cg.wait_and_click = lambda *a, **kw: False
        cg_unwinds = []
        cg.return_to_home = lambda: cg_unwinds.append(True) or True
        self.assertFalse(cg.run(trigger_pos=(650, 1380)))
        self.assertEqual(cg_unwinds, [True])

        # 4. ExitStuckStateTask and BaseTask.return_to_home both handle lucky_gift_list_exit.jpg
        drv_es = FakeDriver()
        es = ExitStuckStateTask(drv_es)
        es._sleep = lambda _s: None
        es.matcher = FakeMatcherByTemplate({'lucky_gift_list_exit.jpg': (820, 260)})
        self.assertTrue(es.run())
        self.assertIn((820, 260), drv_es.taps)

        drv_rh = FakeDriver()
        rh = dt_mod.CongratulationsTask(drv_rh)
        frames = [{'lucky_gift_list_exit.jpg': (820, 260)}, {'base_btn.png': (100, 100)}]

        class StepMatcher:
            def __init__(self):
                self.i = 0

            def find_template(self, scr, path, threshold=0.8, scan_area=None):
                cur = frames[min(self.i, len(frames) - 1)]
                return cur.get(os.path.basename(path))

        sm = StepMatcher()
        orig_tap = drv_rh.tap

        def tap_step(x, y, **kw):
            sm.i += 1
            return orig_tap(x, y, **kw)

        drv_rh.tap = tap_step
        rh.matcher = sm
        with mock.patch('tasks.base_task.time.sleep'):
            self.assertTrue(rh.return_to_home())
        self.assertEqual(drv_rh.taps, [(820, 260)])

    def test_a7_recall_fallback_rejects_non_gathering_sidebar_status(self):
        frame = np.full((1600, 900, 3), 30, dtype=np.uint8)
        drv = FakeDriver(screen=frame)
        notified = []
        task = dt_mod.RecallGatheringSquadTask(drv, squad_id=2, avatar_pos=(58, 403), screen=frame, reason='switching to rally')
        task.set_notifier(notified.append)
        task.matcher = FakeMatcherByTemplate({})  # squad_recall_btn.png absent
        task.ocr_engine = FakeOCR(texts=['返回 00:00:20'])
        self.assertFalse(task.run())
        self.assertEqual(drv.taps, [])
        self.assertEqual(notified, [])

    def test_a8_gather_adjust_level_dispatch_cleanup_and_b6_persistent_conflict(self):
        # 1. A8: OCR level outside 1..15 (e.g. '100') uses +9 reset fallback without caching 100
        drv1 = FakeDriver()
        g1 = dt_mod.GatherGoldTask(drv1, gather_squads=[2], gather_levels=[8])
        g1._sleep = lambda _s: None
        g1.ocr_engine = FakeOCR(texts=['100'])
        lv = g1._adjust_search_level(8, current_lv=None)
        self.assertEqual(lv, 8)
        self.assertEqual(drv1.taps.count(dt_mod.SEARCH_PLUS_POS), 9)
        self.assertEqual(drv1.taps.count(dt_mod.SEARCH_MINUS_POS), 2)

        # 2. A8: _adjust_search_level returns None on screenshot() is None -> _open_mine_dispatch_for_level aborts without Search Confirm
        drv2 = FakeDriver()
        drv2.screenshot = lambda: None
        g2 = dt_mod.GatherGoldTask(drv2, gather_squads=[2], gather_levels=[10])
        g2._sleep = lambda _s: None
        g2._open_search_popup = lambda: True
        self.assertIsNone(g2._open_mine_dispatch_for_level(10))
        self.assertNotIn(dt_mod.SEARCH_CONFIRM_POS, drv2.taps)

        # 3. A8: _wait_for_dispatch_screen() returning None calls _close_dispatch_to_world()
        drv3 = FakeDriver()
        g3 = dt_mod.GatherGoldTask(drv3, gather_squads=[2], gather_levels=[10])
        g3._sleep = lambda _s: None
        g3._open_search_popup = lambda: True
        g3._adjust_search_level = lambda target_lv, current_lv=None: target_lv
        g3._poll_template = lambda *a, **kw: (450, 800)
        g3._wait_for_dispatch_screen = lambda timeout=4.0: None
        closed = []
        g3._close_dispatch_to_world = lambda: closed.append(True) or True
        self.assertIsNone(g3._open_mine_dispatch_for_level(10))
        self.assertEqual(closed, [True])

        # 4. B6: _dismiss_march_conflict returns True when screenshot is None OR modal persists after 2nd confirm tap
        drv4 = FakeDriver()
        drv4.screenshot = lambda: None
        g4 = dt_mod.GatherGoldTask(drv4, gather_squads=[2], gather_levels=[10])
        g4._sleep = lambda _s: None
        self.assertTrue(g4._dismiss_march_conflict())

        drv5 = FakeDriver()
        g5 = dt_mod.GatherGoldTask(drv5, gather_squads=[2], gather_levels=[10])
        g5._sleep = lambda _s: None
        g5.matcher = FakeMatcherByTemplate({'gather_conflict_cancel_btn.png': (300, 1100)})
        g5.ocr_engine = FakeOCR(texts=['黑色區域 繼續前往採集'])
        self.assertTrue(g5._dismiss_march_conflict())
        self.assertIn((300, 1100), drv5.taps)

    def test_b5_rally_zb_level_range_and_empty_whitelist_ignored(self):
        from unittest import mock

        with mock.patch('tasks.base_task.time.sleep'):
            # Empty/whitespace whitelist entries must NOT match arbitrary leaders; ZB list/None level must not raise TypeError
            prefs = [
                {'name': 'DE', 'enabled': True, 'level': [10, 15], 'squads': [2, 3], 'whitelist': ['', '   ']},
                {'name': 'DW', 'enabled': True, 'level': [100, 110], 'squads': [1], 'whitelist': ['']},
                {'name': 'ZB', 'enabled': True, 'level': [50, 65], 'squads': [1], 'whitelist': ['  ']},
            ]
            drv = FakeDriver()
            t = JoinRallyTask(drv, rally_preference=prefs)
            t._sleep = lambda _s: None
            t._wait_for_war_page = lambda timeout=2.0: True
            t.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})
            # Levels exceed all caps -> empty whitelist MUST NOT override and join
            t.analyze_rally_info = lambda: [
                (MonsterType.DE, 30, True, 'AnyLead'),
                (MonsterType.ZB, 80, True, 'AnyLead2'),
            ]
            self.assertFalse(t.run(trigger_pos=(800, 1000), available_squads={1, 2, 3}))

            # ZB with level=None doesn't crash with TypeError
            t_none = JoinRallyTask(FakeDriver(), rally_preference=[{'name': 'ZB', 'enabled': True, 'level': None, 'whitelist': ['']}])
            t_none._sleep = lambda _s: None
            t_none._wait_for_war_page = lambda timeout=2.0: True
            t_none.matcher = FakeMatcherByTemplate({'go_back_btn.png': (60, 1500)})
            t_none.analyze_rally_info = lambda: [(MonsterType.ZB, 50, True, 'Lead')]
            self.assertFalse(t_none.run(trigger_pos=(800, 1000), available_squads={1}))

    def test_gather_wait_for_dispatch_screen_waits_for_badge_slide_in_immediate_and_fallback(self):
        from unittest import mock

        f1 = np.full((1600, 900, 3), 10, dtype=np.uint8)
        f2 = np.full((1600, 900, 3), 20, dtype=np.uint8)
        f3 = np.full((1600, 900, 3), 30, dtype=np.uint8)

        # 1. Delayed slide-in: frame 1 has only send_out_btn (no badges), frame 2 has squad_idle_zz -> waits 0.3s and returns post-animation frame 3
        now = [100.0]
        frames = [f1, f2, f3]
        drv1 = FakeDriver()
        drv1.screenshot = lambda: frames.pop(0) if frames else f3
        g1 = dt_mod.GatherGoldTask(drv1, gather_squads=[2], gather_levels=[10])
        sleeps1 = []
        g1._sleep = lambda sec: (sleeps1.append(sec), now.__setitem__(0, now[0] + sec))

        class DelayedBadgeMatcher:
            def find_template(self, scr, path, threshold=0.78, scan_area=None):
                name = os.path.basename(path)
                if name == 'send_out_btn.png':
                    return (450, 1520)
                if name == 'squad_idle_zz.png' and (scr is f2 or scr is f3) and scan_area in (dt_mod.DISPATCH_BADGES_AREA, (276, 1388, 338, 1452)):
                    return (295, 1410)
                return None

        g1.matcher = DelayedBadgeMatcher()
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            got1 = g1._wait_for_dispatch_screen(timeout=4.0, badge_settle_timeout=0.8)
        self.assertIs(got1, f3)
        self.assertEqual(sleeps1, [0.15, 0.3])

        # 2. Immediate badges on frame 1 with badge_settle_timeout=0.8 -> sleeps 0.3s and returns post-animation fresh frame
        frames2 = [f2, f3]
        drv2 = FakeDriver()
        drv2.screenshot = lambda: frames2.pop(0) if frames2 else f3
        g2 = dt_mod.GatherGoldTask(drv2, gather_squads=[2], gather_levels=[10])
        sleeps2 = []
        g2._sleep = sleeps2.append
        g2.matcher = DelayedBadgeMatcher()
        got2 = g2._wait_for_dispatch_screen(timeout=4.0, badge_settle_timeout=0.8)
        self.assertIs(got2, f3)
        self.assertEqual(sleeps2, [0.3])

        # 3. Fallback: badges never appear within badge_settle_timeout -> returns latest non-None frame
        now3 = [200.0]
        seq3 = [f1, f3]
        drv3 = FakeDriver()
        drv3.screenshot = lambda: seq3.pop(0) if seq3 else f3
        g3 = dt_mod.GatherGoldTask(drv3, gather_squads=[2], gather_levels=[10])
        sleeps3 = []
        g3._sleep = lambda sec: (sleeps3.append(sec), now3.__setitem__(0, now3[0] + sec))
        g3.matcher = FakeMatcherByTemplate({'send_out_btn.png': (450, 1520)})
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now3[0]):
            got3 = g3._wait_for_dispatch_screen(timeout=4.0, badge_settle_timeout=0.4)
        self.assertIs(got3, f3)
        self.assertGreaterEqual(len(sleeps3), 2)

    def test_rally_wait_for_send_out_screen_waits_for_badge_slide_in_immediate_and_fallback(self):
        from unittest import mock

        f1 = np.full((1600, 900, 3), 11, dtype=np.uint8)
        f2 = np.full((1600, 900, 3), 22, dtype=np.uint8)
        f3 = np.full((1600, 900, 3), 33, dtype=np.uint8)

        class RallyDelayedMatcher:
            def find_template(self, scr, path, threshold=0.78, scan_area=None):
                name = os.path.basename(path)
                if name == 'send_out_btn.png':
                    return (450, 1520)
                if name == 'squad_idle_zz.png' and scr is f2 and scan_area == dt_mod.DISPATCH_BADGES_AREA:
                    return (295, 1410)
                return None

        # 1. Delayed slide-in on JoinRallyTask._wait_for_send_out_screen -> returns frame 2
        now = [300.0]
        frames = [f1, f2]
        drv1 = FakeDriver()
        drv1.screenshot = lambda: frames.pop(0) if frames else f2
        r1 = JoinRallyTask(drv1, rally_preference=[{'name': 'DE', 'enabled': True, 'level': [15, 30]}])
        sleeps1 = []
        r1._sleep = lambda sec: (sleeps1.append(sec), now.__setitem__(0, now[0] + sec))
        r1.matcher = RallyDelayedMatcher()
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now[0]):
            got1 = r1._wait_for_send_out_screen(timeout=5.0, badge_settle_timeout=0.8)
        self.assertIs(got1, f2)
        self.assertEqual(sleeps1, [0.15])

        # 2. Immediate return -> 0 settle sleeps
        drv2 = FakeDriver()
        drv2.screenshot = lambda: f2
        r2 = JoinRallyTask(drv2, rally_preference=[{'name': 'DE', 'enabled': True, 'level': [15, 30]}])
        sleeps2 = []
        r2._sleep = sleeps2.append
        r2.matcher = RallyDelayedMatcher()
        self.assertIs(r2._wait_for_send_out_screen(timeout=5.0, badge_settle_timeout=0.8), f2)
        self.assertEqual(sleeps2, [])

        # 3. Fallback when badges never appear -> returns latest non-None frame after badge_settle_timeout
        now3 = [400.0]
        seq3 = [f1, f3]
        drv3 = FakeDriver()
        drv3.screenshot = lambda: seq3.pop(0) if seq3 else f3
        r3 = JoinRallyTask(drv3, rally_preference=[{'name': 'DE', 'enabled': True, 'level': [15, 30]}])
        sleeps3 = []
        r3._sleep = lambda sec: (sleeps3.append(sec), now3.__setitem__(0, now3[0] + sec))
        r3.matcher = FakeMatcherByTemplate({'send_out_btn.png': (450, 1520)})
        with mock.patch.object(dt_mod.time, 'monotonic', side_effect=lambda: now3[0]):
            got3 = r3._wait_for_send_out_screen(timeout=5.0, badge_settle_timeout=0.4)
        self.assertIs(got3, f3)
        self.assertGreaterEqual(len(sleeps3), 2)

    def test_gather_gold_search_popup_retry_succeeds_and_double_failure_returns_false(self):
        # (a) Search popup misses on attempt 1 -> dismiss/re-ensure -> succeeds on attempt 2
        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)
        drv_ok = FakeDriver(screen=frame)
        task_ok = dt_mod.GatherGoldTask(drv_ok, gather_squads=[2], gather_levels=[10])
        task_ok._sleep = lambda _s: None

        events = []
        ensure_calls = [(45, 1245), (50, 1250)]
        poll_calls = [0]

        task_ok._ensure_world_map = lambda: (events.append('ensure'), ensure_calls.pop(0))[1]
        task_ok._close_dispatch_to_world = lambda: events.append('close_dispatch')
        task_ok.return_to_home = lambda: (events.append('return_home'), True)[1]
        task_ok._select_gather_gold_card = lambda: events.append('select_gold')
        task_ok._open_mine_dispatch_for_level = lambda lv: (events.append(('open_mine', lv)), None)[1]
        task_ok._cleanup_gather_ui = lambda: events.append('cleanup_ui')

        def poll_retry(path, timeout=4.0, threshold=0.78, scan_area=None, interval=0.3):
            poll_calls[0] += 1
            events.append(('poll', poll_calls[0]))
            return None if poll_calls[0] == 1 else (449, 1495)

        task_ok._poll_template = poll_retry
        res_ok = task_ok.run()
        self.assertFalse(res_ok)  # levels loop returned None in stub, so False after opening popup
        self.assertIn('close_dispatch', events)
        self.assertIn('return_home', events)
        self.assertIn('select_gold', events)
        self.assertEqual(drv_ok.taps[:2], [(45, 1245), (50, 1250)])

        # (b1) Both attempt 1 and attempt 2 miss confirm_path -> returns False
        drv_fail = FakeDriver(screen=frame)
        task_fail = dt_mod.GatherGoldTask(drv_fail, gather_squads=[2], gather_levels=[10])
        task_fail._sleep = lambda _s: None
        task_fail._ensure_world_map = lambda: (45, 1245)
        task_fail._close_dispatch_to_world = lambda: None
        task_fail.return_to_home = lambda: True
        task_fail._cleanup_gather_ui = lambda: None
        task_fail._poll_template = lambda *a, **kw: None
        task_fail._select_gather_gold_card = lambda: (_ for _ in ()).throw(
            AssertionError('Should not select gold card when popup failed twice')
        )
        self.assertFalse(task_fail.run())
        self.assertEqual(drv_fail.taps, [(45, 1245), (45, 1245)])

        # (b2) Re-ensure world map returns None on retry -> returns False without 2nd tap
        drv_none = FakeDriver(screen=frame)
        task_none = dt_mod.GatherGoldTask(drv_none, gather_squads=[2], gather_levels=[10])
        task_none._sleep = lambda _s: None
        seq_ensure = [(45, 1245), None]
        task_none._ensure_world_map = lambda: seq_ensure.pop(0)
        task_none._close_dispatch_to_world = lambda: None
        task_none.return_to_home = lambda: True
        task_none._cleanup_gather_ui = lambda: None
        task_none._poll_template = lambda *a, **kw: None
        self.assertFalse(task_none.run())
        self.assertEqual(drv_none.taps, [(45, 1245)])

    def test_gather_gold_outer_badge_animation_recheck_and_all_busy_no_retry(self):
        frame_mid = np.full((1600, 900, 3), 41, dtype=np.uint8)
        frame_settled = np.full((1600, 900, 3), 42, dtype=np.uint8)
        s1_roi = (90, 1388, 152, 1452)
        s2_roi = (276, 1388, 338, 1452)
        s3_roi = (462, 1388, 524, 1452)
        s4_roi = (647, 1388, 709, 1452)

        # (b) Frame 1 has S1-S3 busy and S4=(False, False) mid-animation -> sleeps 0.4s -> fresh frame has S4 idle -> dispatches S4
        drv = FakeDriver(screen=frame_settled)
        task = dt_mod.GatherGoldTask(drv, gather_squads=[1, 2, 3, 4], gather_levels=[10])
        sleeps = []
        task._sleep = sleeps.append
        task._ensure_world_map = lambda: (65, 1245)
        task._poll_template = lambda *a, **kw: (450, 1270)
        task._select_gather_gold_card = lambda: None
        task._open_mine_dispatch_for_level = lambda lv: frame_mid
        task._dismiss_march_conflict = lambda: False
        task._cleanup_gather_ui = lambda: None
        task.wait_and_click = lambda *a, **kw: (drv.tap(450, 1520), True)[1]

        class OuterAnimMatcher:
            def find_template(self, scr, path, threshold=0.78, scan_area=None):
                name = os.path.basename(path)
                if name == 'squad_busy_arrow.png' and scan_area in (s1_roi, s2_roi, s3_roi):
                    return (scan_area[0] + 10, 1410)
                if scr is frame_settled and name == 'squad_idle_zz.png' and scan_area == s4_roi:
                    return (660, 1410)
                return None

        task.matcher = OuterAnimMatcher()
        self.assertTrue(task.run())
        self.assertEqual(task.dispatched_squad, 4)
        self.assertIn(0.4, sleeps)
        self.assertEqual(drv.screenshots, 2)  # 1 re-check screenshot + 1 avatar screenshot after tap

        # (c) All configured squads already report busy=True -> NO 0.4s re-check sleep or extra screenshot
        drv_busy = FakeDriver(screen=frame_mid)
        task_busy = dt_mod.GatherGoldTask(drv_busy, gather_squads=[1, 2, 3, 4], gather_levels=[10])
        sleeps_busy = []
        task_busy._sleep = sleeps_busy.append
        task_busy._ensure_world_map = lambda: (65, 1245)
        task_busy._poll_template = lambda *a, **kw: (450, 1270)
        task_busy._select_gather_gold_card = lambda: None
        task_busy._open_mine_dispatch_for_level = lambda lv: frame_mid
        task_busy._cleanup_gather_ui = lambda: None

        class AllBusyRoiMatcher:
            def find_template(self, scr, path, threshold=0.78, scan_area=None):
                if os.path.basename(path) == 'squad_busy_arrow.png' and scan_area in (s1_roi, s2_roi, s3_roi, s4_roi):
                    return (scan_area[0] + 10, 1410)
                return None

        task_busy.matcher = AllBusyRoiMatcher()
        self.assertFalse(task_busy.run())
        self.assertIsNone(task_busy.dispatched_squad)
        self.assertEqual(sleeps_busy, [])
        self.assertEqual(drv_busy.screenshots, 0)

    def test_cleanup_gather_ui_presses_back_on_unrecognized_dispatch_overlay(self):
        """When all squads are busy and send_out_btn is not matched on Dispatch screen,
        _cleanup_gather_ui should press_back() until base_btn/world_btn/search_btn appears."""
        f_dispatch = np.full((1600, 900, 3), 30, dtype=np.uint8)
        f_world = np.full((1600, 900, 3), 40, dtype=np.uint8)
        frames = [f_dispatch, f_world]

        class CleanupDriver(FakeDriver):
            def __init__(self):
                super().__init__(screen=f_dispatch)
                self.back_presses = 0

            def screenshot(self):
                self.screenshots += 1
                return frames.pop(0) if frames else f_world

            def press_back(self):
                self.back_presses += 1

        drv = CleanupDriver()
        task = dt_mod.GatherGoldTask(drv, gather_squads=[1, 2, 3, 4], gather_levels=[10])
        return_home_calls = []
        task.return_to_home = lambda: return_home_calls.append(True) or True

        class UnrecognizedOverlayMatcher:
            def find_template(self, scr, path, threshold=0.80, scan_area=None):
                name = os.path.basename(path)
                if scr is f_world and name == 'base_btn.png':
                    return (802, 1530)
                return None

        from unittest.mock import patch
        task.matcher = UnrecognizedOverlayMatcher()
        with patch('tasks.daily_tasks.time.sleep', return_value=None):
            task._cleanup_gather_ui()

        self.assertEqual(drv.back_presses, 1)
        self.assertEqual(return_home_calls, [])

    def test_extract_hero_leader_template_matches_bottom_squad_tab_for_non_slot1_leader(self):
        """When multiple hero slots are occupied and squad_id is given,
        extract_hero_leader_template should pick the hero slot matching that
        squad's bottom tab portrait (even when not in slot 1), and fall back to
        slot 1 when squad_id is None or no match is found."""
        import cv2

        rng = np.random.RandomState(42)
        disp = np.full((1600, 900, 3), 20, dtype=np.uint8)

        # Populate all 5 hero slots with distinct high-contrast patterns
        slot_faces = {}
        for idx, x0 in enumerate(dt_mod.DISPATCH_HERO_SLOT_XS):
            patch = rng.randint(0, 256, (53, 74, 3), dtype=np.uint8)
            disp[715:768, x0:x0 + 74] = patch
            slot_faces[idx] = disp[718:766, x0:x0 + 70].copy()

        # Place Slot 4's inner face (scaled 1.15x) into Squad 3's bottom tab portrait ROI
        x0_slot4 = dt_mod.DISPATCH_HERO_SLOT_XS[3]
        inner_face_slot4 = disp[715:768, x0_slot4 + 18:x0_slot4 + 74]
        scaled = cv2.resize(
            inner_face_slot4,
            (int(inner_face_slot4.shape[1] * 1.15), int(inner_face_slot4.shape[0] * 1.15)),
            interpolation=cv2.INTER_AREA,
        )
        sx1, _ = dt_mod.DISPATCH_SQUAD_SLOTS[3]
        by = dt_mod.DISPATCH_BOTTOM_PORTRAIT_Y1 + 20
        bx = sx1 + 45
        disp[by:by + scaled.shape[0], bx:bx + scaled.shape[1]] = scaled

        expected_slot1 = cv2.resize(slot_faces[0], (58, 40), interpolation=cv2.INTER_AREA)
        expected_slot4 = cv2.resize(slot_faces[3], (58, 40), interpolation=cv2.INTER_AREA)

        # With squad_id=3 -> matches bottom Squad 3 portrait -> picks Slot 4!
        tmpl_s3 = dt_mod.extract_hero_leader_template(disp, squad_id=3)
        self.assertIsNotNone(tmpl_s3)
        self.assertEqual(tmpl_s3.shape, (40, 58, 3))
        self.assertTrue(np.array_equal(tmpl_s3, expected_slot4))

        # Without squad_id -> backward-compatible fallback to Slot 1
        tmpl_default = dt_mod.extract_hero_leader_template(disp)
        self.assertTrue(np.array_equal(tmpl_default, expected_slot1))

        # With squad_id=2 (bottom tab empty/flat) -> falls back to Slot 1
        tmpl_s2 = dt_mod.extract_hero_leader_template(disp, squad_id=2)
        self.assertTrue(np.array_equal(tmpl_s2, expected_slot1))

    def test_rally_ds_ocr_config_name_priority_after_de_and_returning_fallback(self):
        from unittest import mock
        import config as cfg_mod

        frame = np.full((1600, 900, 3), 50, dtype=np.uint8)

        # 1. OCR recognizes default RALLY_DS_NAME ('鐵血戰車') and custom config override
        class SlotOCR:
            def __init__(self, slot_texts):
                self._slot_texts = slot_texts

            def extract_texts(self, _img, scan_area=None):
                return list(self._slot_texts[0 if scan_area[1] < 400 else 1])

            def check_text_exists(self, *_a, **_kw):
                return False

        class JoinBtnMatcher:
            def find_template(self, _img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'join_party_btn.png':
                    return (460, 460) if scan_area[1] < 400 else (460, 870)
                if name == 'go_back_btn.png':
                    return (50, 50)
                if name == 'send_out_btn.png':
                    return (450, 1300)
                if name == 'squad_idle_zz.png':
                    # Only Squad 2 is IDLE when scan_area covers Squad 2 badge (sx1=282)
                    s2_sx1 = dt_mod.DISPATCH_SQUAD_SLOTS[2][0]
                    return (s2_sx1 + 20, 1410) if scan_area and scan_area[0] <= s2_sx1 <= scan_area[2] else None
                return None

        t_ocr = dt_mod.JoinRallyTask(FakeDriver(screen=frame))
        t_ocr._sleep = lambda _s: None
        t_ocr.matcher = JoinBtnMatcher()
        t_ocr.ocr_engine = SlotOCR([
            ['攻擊', '[DGET]LeadA', '集結中...', 'Lv.30', '鐵血戰車'],
            ['攻擊', '[DGET]LeadB', '集結中...', 'Lv.25', '末日精英'],
        ])
        parsed = t_ocr.analyze_rally_info()
        self.assertEqual(len(parsed), 2)
        self.assertIs(parsed[0][0], dt_mod.MonsterType.DS)
        self.assertEqual(parsed[0][1], 30)
        self.assertIs(parsed[1][0], dt_mod.MonsterType.DE)
        self.assertEqual(parsed[1][1], 25)

        # Custom config.RALLY_DS_NAME override is picked up dynamically
        with mock.patch.object(cfg_mod, 'RALLY_DS_NAME', '自訂戰車'):
            t_ocr.ocr_engine = SlotOCR([
                ['攻擊', '[DGET]LeadC', '集結中...', 'Lv.28', '自訂戰車'],
                [],
            ])
            parsed_custom = t_ocr.analyze_rally_info()
            self.assertEqual(len(parsed_custom), 1)
            self.assertIs(parsed_custom[0][0], dt_mod.MonsterType.DS)
            self.assertEqual(parsed_custom[0][1], 28)

        # 2. Priority: DE beats DS regardless of slot order; DW beats DS; higher-level DS beats lower-level DS
        prefs = [
            {'name': 'DE', 'enabled': True, 'level': [1, 30], 'squads': [2, 3], 'whitelist': []},
            {'name': 'DS', 'enabled': True, 'level': [1, 30], 'squads': [2, 3], 'whitelist': []},
            {'name': 'DW', 'enabled': True, 'level': [200, 220], 'squads': [1], 'whitelist': []},
        ]
        for slots, expected_type, expected_lv in (
            (
                [(dt_mod.MonsterType.DS, 30, True, 'Lead1'), (dt_mod.MonsterType.DE, 20, True, 'Lead2')],
                dt_mod.MonsterType.DE, 20,
            ),
            (
                [(dt_mod.MonsterType.DE, 20, True, 'Lead1'), (dt_mod.MonsterType.DS, 30, True, 'Lead2')],
                dt_mod.MonsterType.DE, 20,
            ),
            (
                [(dt_mod.MonsterType.DS, 30, True, 'Lead1'), (dt_mod.MonsterType.DW, 210, True, 'Lead2')],
                dt_mod.MonsterType.DW, 210,
            ),
            (
                [(dt_mod.MonsterType.DS, 20, True, 'Lead1'), (dt_mod.MonsterType.DS, 30, True, 'Lead2')],
                dt_mod.MonsterType.DS, 30,
            ),
        ):
            drv = FakeDriver(screen=frame)
            task = dt_mod.JoinRallyTask(drv, rally_preference=prefs)
            task._sleep = lambda _s: None
            task.matcher = JoinBtnMatcher()
            task.analyze_rally_info = lambda s=slots: s
            task._last_join_positions = [(460, 460), (460, 870)]
            res = task.run(trigger_pos=(800, 1000), available_squads={1, 2, 3})
            self.assertIsNot(res, False)
            self.assertIs(task.last_joined_type, expected_type)
            self.assertEqual(res[1], expected_lv)

        # 3. DS allows RETURNING squad fallback on Dispatch screen (same as DE)
        class AllBusyMatcher(JoinBtnMatcher):
            def find_template(self, _img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'squad_idle_zz.png':
                    return None
                if name == 'squad_busy_arrow.png':
                    return (370, 1410)
                return super().find_template(_img, path, threshold=threshold, scan_area=scan_area)

        drv_ret = FakeDriver(screen=frame)
        task_ret = dt_mod.JoinRallyTask(drv_ret, rally_preference=[
            {'name': 'DS', 'enabled': True, 'level': [20, 30], 'squads': [2, 3], 'whitelist': []},
        ])
        task_ret._sleep = lambda _s: None
        task_ret.matcher = AllBusyMatcher()
        task_ret.analyze_rally_info = lambda: [(dt_mod.MonsterType.DS, 30, True, 'LeadDS')]
        task_ret._last_join_positions = [(460, 460)]
        res_ret = task_ret.run(trigger_pos=(800, 1000), available_squads=set(), returning_squads={3})
        self.assertIsNot(res_ret, False)
        self.assertIs(task_ret.last_joined_type, dt_mod.MonsterType.DS)
        self.assertEqual(task_ret.dispatched_squad, 3)

    def test_gather_gold_task_records_distinct_last_failure_reasons(self):
        frame = np.full((1600, 900, 3), 25, dtype=np.uint8)

        # 1. search_btn_not_found when _ensure_world_map returns None
        t1 = dt_mod.GatherGoldTask(FakeDriver(screen=frame), gather_squads=[2], gather_levels=[10])
        t1._sleep = lambda _s: None
        t1._ensure_world_map = lambda: None
        self.assertFalse(t1.run())
        self.assertEqual(t1.last_failure_reason, 'search_btn_not_found')

        # 2. search_popup_not_opened when confirm button never appears
        t2 = dt_mod.GatherGoldTask(FakeDriver(screen=frame), gather_squads=[2], gather_levels=[10])
        t2._sleep = lambda _s: None
        t2._ensure_world_map = lambda: (50, 1250)
        t2._poll_template = lambda *a, **kw: None
        t2._close_dispatch_to_world = lambda: None
        t2.return_to_home = lambda: True
        t2._cleanup_gather_ui = lambda: None
        self.assertFalse(t2.run())
        self.assertEqual(t2.last_failure_reason, 'search_popup_not_opened')

        # 3. gather_tab_not_found when _select_gather_gold_card returns False
        t3 = dt_mod.GatherGoldTask(FakeDriver(screen=frame), gather_squads=[2], gather_levels=[10])
        t3._sleep = lambda _s: None
        t3._ensure_world_map = lambda: (50, 1250)
        t3._poll_template = lambda *a, **kw: (450, 1495)
        t3._select_gather_gold_card = lambda: False
        t3._cleanup_gather_ui = lambda: None
        self.assertFalse(t3.run())
        self.assertEqual(t3.last_failure_reason, 'gather_tab_not_found')

        # 4. all_busy when dispatch screen opens and all configured squads are busy
        t4 = dt_mod.GatherGoldTask(FakeDriver(screen=frame), gather_squads=[2, 3], gather_levels=[10])
        t4._sleep = lambda _s: None
        t4._ensure_world_map = lambda: (50, 1250)
        t4._poll_template = lambda *a, **kw: (450, 1495)
        t4._select_gather_gold_card = lambda: True
        t4._open_mine_dispatch_for_level = lambda lv: frame
        t4._scan_dispatch_badges = lambda disp, ip, bp: (None, {2: (False, True), 3: (False, True)})
        t4._cleanup_gather_ui = lambda: None
        self.assertFalse(t4.run())
        self.assertEqual(t4.last_failure_reason, 'all_busy')

        # 5. send_out_btn_not_found when idle squad selected but send_out_btn click fails
        t5 = dt_mod.GatherGoldTask(FakeDriver(screen=frame), gather_squads=[2], gather_levels=[10])
        t5._sleep = lambda _s: None
        t5._ensure_world_map = lambda: (50, 1250)
        t5._poll_template = lambda *a, **kw: (450, 1495)
        t5._select_gather_gold_card = lambda: True
        t5._open_mine_dispatch_for_level = lambda lv: frame
        t5._scan_dispatch_badges = lambda disp, ip, bp: ((2, 357), {2: (True, False)})
        t5.wait_and_click = lambda *a, **kw: False
        t5._cleanup_gather_ui = lambda: None
        self.assertFalse(t5.run())
        self.assertEqual(t5.last_failure_reason, 'send_out_btn_not_found')

        # 6. no_mine_found when no level yields a mine dispatch screen
        t6 = dt_mod.GatherGoldTask(FakeDriver(screen=frame), gather_squads=[2], gather_levels=[10, 9])
        t6._sleep = lambda _s: None
        t6._ensure_world_map = lambda: (50, 1250)
        t6._poll_template = lambda *a, **kw: (450, 1495)
        t6._select_gather_gold_card = lambda: True
        t6._open_mine_dispatch_for_level = lambda lv: None
        t6._cleanup_gather_ui = lambda: None
        self.assertFalse(t6.run())
        self.assertEqual(t6.last_failure_reason, 'no_mine_found')

    def test_gather_ensure_world_map_polls_through_transient_missing_world_btn(self):
        f_blank = np.full((1600, 900, 3), 5, dtype=np.uint8)
        f_base = np.full((1600, 900, 3), 20, dtype=np.uint8)
        f_world = np.full((1600, 900, 3), 30, dtype=np.uint8)

        frames = [f_blank, f_base, f_world]
        taps = []

        class SeqDriver:
            def screenshot(self):
                return frames.pop(0) if frames else f_world

            def tap(self, x, y, **kw):
                taps.append((x, y))

        class SeqMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if screen is f_base and name == 'world_btn.png':
                    return (806, 1529)
                if screen is f_world and name == 'search_btn.png':
                    return (65, 1245)
                return None

        task = dt_mod.GatherGoldTask(SeqDriver(), gather_squads=[2], gather_levels=[10])
        task.matcher = SeqMatcher()
        task._sleep = lambda _s: None

        pos = task._ensure_world_map(timeout=2.0, interval=0.1)
        self.assertEqual(pos, (65, 1245))
        self.assertEqual(taps, [(806, 1529)])


class TestAllianceDonateTask(unittest.TestCase):
    def setUp(self):
        kill_event.clear()

    def tearDown(self):
        kill_event.clear()

    def test_parse_alliance_tech_donations(self):
        self.assertEqual(dt_mod.parse_alliance_tech_donations(['捐献次数:14/30']), (14, 30))
        self.assertEqual(dt_mod.parse_alliance_tech_donations(['捐獻次數：0/30']), (0, 30))
        self.assertEqual(dt_mod.parse_alliance_tech_donations(['剩余', '20 / 30']), (20, 30))
        self.assertEqual(dt_mod.parse_alliance_tech_donations(['捐献次数 8']), (8, None))
        self.assertEqual(dt_mod.parse_alliance_tech_donations([]), (None, None))
        self.assertEqual(dt_mod.parse_alliance_tech_donations(['999/1000']), (None, None))

    def test_normal_donate_taps_exact_remaining_never_taps_rmd_and_unwinds_home(self):
        from unittest import mock

        f_home = np.full((1600, 900, 3), 10, dtype=np.uint8)
        f_alliance = np.full((1600, 900, 3), 20, dtype=np.uint8)
        f_tech = np.full((1600, 900, 3), 30, dtype=np.uint8)
        f_detail = np.full((1600, 900, 3), 40, dtype=np.uint8)

        state = {'screen': f_home}
        taps = []

        class FlowDriver:
            def screenshot(self):
                return state['screen']

            def tap(self, x, y, **kw):
                taps.append((x, y))
                if (x, y) == (820, 1510):
                    state['screen'] = f_alliance
                elif (x, y) == (450, 900):
                    state['screen'] = f_tech
                elif (x, y) == (300, 600):
                    state['screen'] = f_detail
                elif (x, y) == (830, 290):
                    state['screen'] = f_tech
                elif (x, y) == (830, 190):
                    state['screen'] = f_alliance
                elif (x, y) == (70, 1500):
                    state['screen'] = f_home

            def press_back(self):
                taps.append(('back',))

        color_calls = []

        class FlowMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if screen is f_home and name == 'alliance_entry.png':
                    return (820, 1510)
                if screen is f_home and name == 'base_btn.png':
                    return (100, 1500)
                if screen is f_tech and name == 'alliance_tech_like_icon.png':
                    return (300, 600)
                if screen is f_detail and name == 'general_close_btn.png' and scan_area == dt_mod.ALLIANCE_TECH_DETAIL_CLOSE_AREA:
                    return (830, 290)
                if screen is f_tech and name == 'general_close_btn.png' and scan_area == dt_mod.ALLIANCE_TECH_PAGE_CLOSE_AREA:
                    return (830, 190)
                if screen is f_alliance and name == 'go_back_btn.png':
                    return (70, 1500)
                return None

            def find_template_color(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                color_calls.append(name)
                if screen is f_detail and name == 'contribute_btn.png':
                    return (635, 1205)
                return None

        class FlowOCR:
            def get_text_position(self, screen, text, scan_area=None):
                if screen is f_alliance and text == '同盟科技':
                    return (400, 880, 500, 920)
                return None

            def extract_texts(self, screen, scan_area=None):
                if screen is f_detail and scan_area == dt_mod.ALLIANCE_TECH_COUNT_OCR_AREA:
                    return ['捐献次数:4/30']
                return []

        msgs = []
        task = dt_mod.AllianceDonateTask(FlowDriver())
        task.matcher = FlowMatcher()
        task.ocr_engine = FlowOCR()
        task.set_notifier(msgs.append)
        task._sleep = lambda _s: None

        with mock.patch('tasks.daily_tasks.time.sleep'):
            ok = task.run()

        self.assertTrue(ok)
        self.assertEqual(task.last_donated_count, 4)
        self.assertEqual(task.last_remaining_before, 4)
        self.assertEqual(task.last_total, 30)
        self.assertEqual(task.last_donate_info, '4/30')
        # Exact 4 taps on contribute_btn.png (normal) and NEVER any rmd lookup
        self.assertEqual(taps.count((635, 1205)), 4)
        self.assertEqual(color_calls, ['contribute_btn.png'])
        # Unwound cleanly back to home
        self.assertIs(state['screen'], f_home)
        self.assertTrue(any('donated 4/30' in m for m in msgs))

    def test_zero_remaining_succeeds_without_tapping_and_unwinds(self):
        from unittest import mock

        f_home = np.full((1600, 900, 3), 10, dtype=np.uint8)
        f_detail = np.full((1600, 900, 3), 40, dtype=np.uint8)
        taps = []

        class ZeroDriver:
            def screenshot(self):
                return f_detail if taps else f_home

            def tap(self, x, y, **kw):
                taps.append((x, y))

        class ZeroMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if name == 'alliance_tech_like_icon.png':
                    return (300, 600)
                if name == 'base_btn.png':
                    return (100, 1500)
                return None

            def find_template_color(self, screen, template_path, threshold=0.8, scan_area=None):
                return None  # green button grayed out / replaced when 0 remaining

        class ZeroOCR:
            def get_text_position(self, screen, text, scan_area=None):
                return (400, 880, 500, 920) if text == '同盟科技' else None

            def extract_texts(self, screen, scan_area=None):
                return ['捐献次数:0/30']

        task = dt_mod.AllianceDonateTask(ZeroDriver())
        task.matcher = ZeroMatcher()
        task.ocr_engine = ZeroOCR()
        task._sleep = lambda _s: None
        # Keep poll fast when contribute_btn is absent
        orig_poll = task._poll_template_with_screen
        task._poll_template_with_screen = lambda path, timeout=3.5, interval=0.4, **kw: orig_poll(
            path, timeout=0.01, interval=0.005, **kw
        )

        with mock.patch('tasks.daily_tasks.time.sleep'):
            ok = task.run(trigger_pos=(820, 1510))

        self.assertTrue(ok)
        self.assertEqual(task.last_donated_count, 0)
        self.assertEqual(task.last_donate_info, '0/30')
        # Only tapped entry, tech, like icon (no contribute taps)
        self.assertEqual(taps, [(820, 1510), (450, 900), (300, 600)])

    def test_kill_event_aborts_cleanly_and_still_runs_cleanup(self):
        import threading
        from unittest import mock

        cleaned = []
        task = dt_mod.AllianceDonateTask(FakeDriver())
        task._cleanup_to_home = lambda d, t, a: cleaned.append((d, t, a)) or True
        ev = threading.Event()
        ev.set()
        task.set_kill_event(ev)

        with mock.patch('tasks.daily_tasks.time.sleep'):
            with self.assertRaises(TaskKilled):
                task.run(trigger_pos=(820, 1510))
        self.assertEqual(cleaned, [])  # raised before opening any menu

    def test_normal_donate_respects_max_count_cap(self):
        from unittest import mock

        f_home = np.full((1600, 900, 3), 10, dtype=np.uint8)
        f_detail = np.full((1600, 900, 3), 40, dtype=np.uint8)
        taps = []

        class CapDriver:
            def screenshot(self):
                return f_detail if taps else f_home

            def tap(self, x, y, **kw):
                taps.append((x, y))

        class CapMatcher:
            def find_template(self, screen, template_path, threshold=0.8, scan_area=None):
                name = os.path.basename(template_path)
                if name == 'alliance_tech_like_icon.png':
                    return (300, 600)
                if name == 'base_btn.png':
                    return (100, 1500)
                return None

            def find_template_color(self, screen, template_path, threshold=0.8, scan_area=None):
                if os.path.basename(template_path) == 'contribute_btn.png':
                    return (635, 1205)
                return None

        class CapOCR:
            def get_text_position(self, screen, text, scan_area=None):
                return (400, 880, 500, 920) if text == '同盟科技' else None

            def extract_texts(self, screen, scan_area=None):
                return ['捐献次数:25/30']

        msgs = []
        task = dt_mod.AllianceDonateTask(CapDriver())
        task.matcher = CapMatcher()
        task.ocr_engine = CapOCR()
        task.set_notifier(msgs.append)
        task._sleep = lambda _s: None

        with mock.patch('tasks.daily_tasks.time.sleep'):
            ok = task.run(trigger_pos=(820, 1510), max_count=10)

        self.assertTrue(ok)
        self.assertEqual(task.last_donated_count, 10)
        self.assertEqual(task.last_remaining_before, 25)
        self.assertEqual(task.last_total, 30)
        self.assertEqual(task.last_donate_info, '10/30')
        self.assertEqual(taps.count((635, 1205)), 10)
        self.assertTrue(any('donated 10/30' in m for m in msgs))

        # When max_count exceeds remaining, caps at remaining (not max_count)
        taps.clear()
        task.ocr_engine.extract_texts = lambda screen, scan_area=None: ['捐献次数:4/30']
        with mock.patch('tasks.daily_tasks.time.sleep'):
            ok2 = task.run(trigger_pos=(820, 1510), max_count=10)
        self.assertTrue(ok2)
        self.assertEqual(task.last_donated_count, 4)
        self.assertEqual(taps.count((635, 1205)), 4)

    def test_return_to_home_checks_home_after_final_max_click(self):
        from unittest import mock

        def _make_step_task(frames):
            driver = FakeDriver()
            task = LuckyGiftTask(driver)

            class FrameSequenceMatcher:
                def __init__(self):
                    self.screen_idx = -1

                def find_template(self, screen, path, threshold=0.82, scan_area=None):
                    cur = frames[min(self.screen_idx, len(frames) - 1)]
                    return cur.get(os.path.basename(path))

            matcher = FrameSequenceMatcher()
            orig_screenshot = driver.screenshot

            def step_screenshot():
                matcher.screen_idx += 1
                return orig_screenshot()

            driver.screenshot = step_screenshot
            task.matcher = matcher
            return task, driver

        with mock.patch('tasks.base_task.time.sleep'):
            # Lands on home right after the 2nd (max_clicks-th) tap -> must return True
            t_ok, drv_ok = _make_step_task([
                {'go_back_btn.png': (50, 1500)},
                {'go_back_btn.png': (50, 1500)},
                {'base_btn.png': (100, 100)},
            ])
            self.assertTrue(t_ok.return_to_home(max_clicks=2))
            self.assertEqual(len(drv_ok.taps), 2)

            # Still showing go_back_btn after max_clicks taps -> must NOT tap again and return False
            t_stuck, drv_stuck = _make_step_task([
                {'go_back_btn.png': (50, 1500)},
                {'go_back_btn.png': (50, 1500)},
                {'go_back_btn.png': (50, 1500), 'base_btn.png': (100, 100)},
            ])
            self.assertFalse(t_stuck.return_to_home(max_clicks=2))
            self.assertEqual(len(drv_stuck.taps), 2)

    def test_monster_type_ds_canonical_value_and_dynamic_display_name(self):
        from unittest import mock
        import config as cfg_mod

        # Canonical enum value is distinct from DE/DW/ZB/UN and never aliases them
        self.assertIsNot(MonsterType.DS, MonsterType.DE)
        self.assertIsNot(MonsterType.DS, MonsterType.DW)
        self.assertIsNot(MonsterType.DS, MonsterType.ZB)
        self.assertEqual(MonsterType.DS.name, 'DS')
        self.assertEqual(dt_mod.get_monster_display_name(MonsterType.DE), 'Doom Elite')
        self.assertEqual(dt_mod.get_monster_display_name(MonsterType.DW), 'Doom Walker')
        self.assertEqual(dt_mod.get_monster_display_name(MonsterType.ZB), 'Zombie')

        # Even if RALLY_DS_NAME matches DE's value, DS remains distinct and display helper is dynamic
        with mock.patch.object(cfg_mod, 'RALLY_DS_NAME', 'Doom Elite'):
            self.assertIsNot(MonsterType.DS, MonsterType.DE)
            self.assertEqual(dt_mod.get_monster_display_name(MonsterType.DS), 'Doom Elite')

        # Dynamic RALLY_DS_NAME update flows into JoinRallyTask notifications and last_join_info
        frame = np.full((1600, 900, 3), 40, dtype=np.uint8)
        s2_sx1 = dt_mod.DISPATCH_SQUAD_SLOTS[2][0]

        class DSMatcher:
            def find_template(self, _img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'go_back_btn.png':
                    return (50, 50)
                if name == 'send_out_btn.png':
                    return (450, 1300)
                if name == 'squad_idle_zz.png' and scan_area and scan_area[0] <= s2_sx1 <= scan_area[2]:
                    return (s2_sx1 + 20, 1410)
                return None

        with mock.patch.object(cfg_mod, 'RALLY_DS_NAME', '自訂BOSS'):
            self.assertEqual(dt_mod.get_monster_display_name(MonsterType.DS), '自訂BOSS')
            notes = []
            task = JoinRallyTask(
                FakeDriver(screen=frame),
                rally_preference=[{'name': 'DS', 'enabled': True, 'level': [1, 30], 'squads': [2], 'whitelist': []}],
            )
            task._sleep = lambda _s: None
            task.matcher = DSMatcher()
            task.set_notifier(notes.append)
            task.analyze_rally_info = lambda: [(MonsterType.DS, 28, True, 'LeadCustom')]
            task._last_join_positions = [(460, 460)]
            res = task.run(trigger_pos=(800, 1000), available_squads={2})
            self.assertIsNot(res, False)
            self.assertIs(task.last_joined_type, MonsterType.DS)
            self.assertEqual(task.last_join_info, '自訂BOSS Lv.28')
            self.assertTrue(any('自訂BOSS' in n for n in notes), notes)

    def test_poll_and_click_any_forwards_threshold_for_single_template(self):
        seen_calls = []

        class RecordingTask:
            def _raise_if_killed(self):
                pass

            def wait_and_click(self, path, timeout=10, interval=0.8, scan_area=None, threshold=0.82):
                seen_calls.append((path, timeout, interval, scan_area, threshold))
                return True

        ok = dt_mod._poll_and_click_any(
            RecordingTask(),
            ['single_tmpl.png'],
            timeout=2.5,
            interval=0.2,
            threshold=0.75,
            scan_area=(10, 20, 30, 40),
        )
        self.assertTrue(ok)
        self.assertEqual(
            seen_calls,
            [('single_tmpl.png', 2.5, 0.2, (10, 20, 30, 40), 0.75)],
        )

        # Default threshold=0.8 must also be passed explicitly (not dropped to 0.82)
        seen_calls.clear()
        dt_mod._poll_and_click_any(RecordingTask(), ['default_thresh.png'])
        self.assertEqual(seen_calls[0][4], 0.8)

        # Legacy stub without threshold/scan_area kwargs still works via TypeError fallback
        legacy_calls = []

        class LegacyTask:
            def _raise_if_killed(self):
                pass

            def wait_and_click(self, path, timeout=10, interval=0.8):
                legacy_calls.append((path, timeout, interval))
                return True

        self.assertTrue(
            dt_mod._poll_and_click_any(LegacyTask(), ['legacy.png'], timeout=1.5, interval=0.3)
        )
        self.assertEqual(legacy_calls, [('legacy.png', 1.5, 0.3)])

    def test_join_rally_dispatch_badge_roi_matches_gather_gold_calibration(self):
        frame = np.full((1600, 900, 3), 30, dtype=np.uint8)
        s2_sx1 = dt_mod.DISPATCH_SQUAD_SLOTS[2][0]
        s3_sx1 = dt_mod.DISPATCH_SQUAD_SLOTS[3][0]
        expected_s2_roi = (s2_sx1 - 6, 1388, s2_sx1 + 56, 1452)
        expected_s3_roi = (s3_sx1 - 6, 1388, s3_sx1 + 56, 1452)
        seen_badge_rois = []

        class RoiRecordingMatcher:
            def find_template(self, _img, path, threshold=0.8, scan_area=None):
                name = os.path.basename(path)
                if name == 'go_back_btn.png':
                    return (50, 50)
                if name == 'send_out_btn.png':
                    return (450, 1300)
                if name in ('squad_idle_zz.png', 'squad_busy_arrow.png'):
                    seen_badge_rois.append((name, scan_area))
                    if scan_area == expected_s2_roi and name == 'squad_busy_arrow.png':
                        return (s2_sx1 + 20, 1410)
                    if scan_area == expected_s3_roi and name == 'squad_idle_zz.png':
                        return (s3_sx1 + 20, 1410)
                return None

        task = JoinRallyTask(
            FakeDriver(screen=frame),
            rally_preference=[{'name': 'DE', 'enabled': True, 'level': [1, 30], 'squads': [2, 3], 'whitelist': []}],
        )
        task._sleep = lambda _s: None
        task._wait_for_send_out_screen = lambda timeout=5.0: frame
        task.matcher = RoiRecordingMatcher()
        task.analyze_rally_info = lambda: [(MonsterType.DE, 25, True, 'LeadROI')]
        task._last_join_positions = [(460, 460)]
        res = task.run(trigger_pos=(800, 1000), available_squads={2, 3})
        self.assertIsNot(res, False)
        self.assertEqual(task.dispatched_squad, 3)
        self.assertEqual(
            seen_badge_rois,
            [
                ('squad_idle_zz.png', expected_s2_roi),
                ('squad_busy_arrow.png', expected_s2_roi),
                ('squad_idle_zz.png', expected_s3_roi),
                ('squad_busy_arrow.png', expected_s3_roi),
            ],
        )

    def test_w4_dig_get_counter_seconds_roi_crop_first_and_small_frame_fallback(self):
        # 1. Full 900x1600 frame: crops ROI (370, 600, 510, 770) BEFORE inRange/bitwise_not and passes scan_area=None
        full_frame = np.zeros((1600, 900, 3), dtype=np.uint8)
        full_frame[620:650, 400:460] = [250, 250, 250]  # white timer pixels inside ROI
        full_frame[10:40, 10:40] = [255, 255, 255]  # white pixels outside ROI
        recorded_full = []

        class RecordingOCR:
            def extract_texts(self, img, scan_area=None):
                recorded_full.append((img.copy(), scan_area))
                return ['00:01:23']

        t1 = DigTask(FakeDriver(screen=full_frame), dig_strategy='pre_tap')
        t1.ocr_engine = RecordingOCR()
        t1.matcher = FakeMatcherByTemplate({})
        t1._sleep = lambda _s: None
        self.assertEqual(t1.get_counter_seconds(max_wait=5.0), 83)
        self.assertEqual(len(recorded_full), 1)
        passed_img, passed_area = recorded_full[0]
        self.assertIsNone(passed_area)
        self.assertEqual(passed_img.shape, (170, 140))
        expected_full_bin = dt_mod.cv2.bitwise_not(
            dt_mod.cv2.inRange(full_frame, np.array([240, 240, 245]), np.array([255, 255, 255]))
        )[600:770, 370:510]
        self.assertTrue(np.array_equal(passed_img, expected_full_bin))

        # 2. Small (90, 160, 3) frame (like FakeDriver._NOISE): no cv2.error, falls back to extract_texts(frame, gift_scan_area)
        small_frame = np.zeros((90, 160, 3), dtype=np.uint8)
        recorded_small = []

        class SmallFrameOCR:
            def extract_texts(self, img, scan_area=None):
                recorded_small.append((img.shape, scan_area))
                return ['00:00:45']

        t2 = DigTask(FakeDriver(screen=small_frame), dig_strategy='pre_tap')
        t2.ocr_engine = SmallFrameOCR()
        t2.matcher = FakeMatcherByTemplate({})
        t2._sleep = lambda _s: None
        self.assertEqual(t2.get_counter_seconds(max_wait=5.0), 45)
        self.assertEqual(recorded_small, [((90, 160, 3), (370, 600, 510, 770))])

    def test_w4_single_pass_find_any_keyword_center_for_dig_gather_and_donate(self):
        frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        # 1. DigTask._handle_target_select_popup: single find_any_keyword_center on crop + adds (x1, y1) once
        dig_calls = []

        class DigFindAnyOCR:
            def find_any_keyword_center(self, img, keywords, scan_area=None, case_sensitive=False):
                dig_calls.append((img.shape, tuple(keywords), scan_area, case_sensitive))
                return (150, 60)

        drv1 = FakeDriver(screen=frame)
        t_dig = DigTask(drv1, dig_strategy='pre_tap')
        t_dig.matcher = FakeMatcherByTemplate({'dig_select_popup_title.png': (440, 718)})
        t_dig.ocr_engine = DigFindAnyOCR()
        self.assertTrue(t_dig._handle_target_select_popup(frame, allow_ocr_fallback=True))
        self.assertEqual(len(dig_calls), 1)
        self.assertEqual(dig_calls[0][0], (360, 560, 3))
        self.assertEqual(dig_calls[0][1], dt_mod.DIG_SELECT_OCR_KEYWORDS)
        self.assertIsNone(dig_calls[0][2])
        self.assertTrue(dig_calls[0][3])
        # x = 170 + 150 = 320, y = (718 + 20) + 60 = 798
        self.assertEqual(drv1.taps, [(320, 798)])

        # 2. GatherGoldTask._tap_gather_tab: single find_any_keyword_center preserving '採集' over '采集'
        gather_calls = []

        class GatherFindAnyOCR:
            def find_any_keyword_center(self, img, keywords, scan_area=None, case_sensitive=False):
                gather_calls.append((tuple(keywords), scan_area, case_sensitive))
                return (310, 782)

        drv2 = FakeDriver(screen=frame)
        t_gather = dt_mod.GatherGoldTask(drv2)
        t_gather._sleep = lambda _s: None
        t_gather.ocr_engine = GatherFindAnyOCR()
        self.assertTrue(t_gather._tap_gather_tab())
        self.assertEqual(
            gather_calls,
            [(dt_mod.SEARCH_GATHER_TAB_KEYWORDS, dt_mod.SEARCH_GATHER_TAB_OCR_AREA, True)],
        )
        self.assertEqual(drv2.taps, [(310, 782)])

        # 3. AllianceDonateTask._find_ocr_center: prefers find_any_keyword_center -> extract_items
        donate_calls = []

        class DonateFindAnyOCR:
            def find_any_keyword_center(self, img, keywords, scan_area=None, case_sensitive=False):
                donate_calls.append((tuple(keywords), scan_area, case_sensitive))
                return (450, 900)

        t_donate = dt_mod.AllianceDonateTask(FakeDriver(screen=frame))
        t_donate.ocr_engine = DonateFindAnyOCR()
        self.assertEqual(t_donate._find_ocr_center(frame, '  同盟科技  ', scan_area=(10, 20, 300, 400)), (450, 900))
        self.assertEqual(donate_calls, [(('同盟科技',), (10, 20, 300, 400), False)])

        class DonateExtractItemsOCR:
            def extract_items(self, img, scan_area=None):
                return [('同盟科技', [400, 880, 500, 920], 0.99)]

        t_donate.ocr_engine = DonateExtractItemsOCR()
        self.assertEqual(t_donate._find_ocr_center(frame, '同盟科技', scan_area=(10, 20, 300, 400)), (450, 900))

    def test_search_btn_template_invariant_to_surrounding_background_and_logs_best_score(self):
        import io
        from contextlib import redirect_stdout
        import cv2
        from vision.matcher import TemplateMatcher

        tpl_path = os.path.join(dt_mod.ASSETS_DIR, 'search_btn.png')
        tpl = cv2.imread(tpl_path, cv2.IMREAD_COLOR)
        self.assertIsNotNone(tpl)
        th, tw = tpl.shape[:2]
        # Cropped strictly inside circular button interior (no corner map background)
        self.assertLessEqual(th, 52)
        self.assertLessEqual(tw, 52)

        # Even on pure white (snow/bright UI) or pure black backgrounds, match stays high
        for bg_val in (0, 255):
            screen = np.full((1600, 900, 3), bg_val, dtype=np.uint8)
            cy, cx = 1246, 60
            y1, x1 = cy - th // 2, cx - tw // 2
            screen[y1:y1 + th, x1:x1 + tw] = tpl
            pos = TemplateMatcher.find_template(
                screen, tpl_path, threshold=0.80, scan_area=dt_mod.SEARCH_BTN_AREA
            )
            self.assertEqual(pos, (cx, cy))

        # On failure, GatherGoldTask logs diagnostic best_score
        noise_frame = np.zeros((1600, 900, 3), dtype=np.uint8)
        noise_frame[1180:1310, 0:130] = np.arange(130, dtype=np.uint8)[None, :, None]
        task = dt_mod.GatherGoldTask(FakeDriver(screen=noise_frame), gather_squads=[2], gather_levels=[10])
        task._sleep = lambda _s: None
        orig_ensure = task._ensure_world_map
        task._ensure_world_map = lambda: orig_ensure(timeout=0.0)
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertFalse(task.run())
        self.assertEqual(task.last_failure_reason, 'search_btn_not_found')
        self.assertIn('best_score=', buf.getvalue())


if __name__ == '__main__':
    unittest.main()
