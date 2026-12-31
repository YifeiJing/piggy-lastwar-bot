# -*- coding: utf-8 -*-
import os
import threading
import time
from typing import Optional, Tuple
from config import ASSETS_DIR
from core.cancel import TaskKilled, kill_event
from core.driver_factory import DriverProtocol
from vision.matcher import TemplateMatcher
from vision.ocr import OCREngine


LOGOUT_OCR_KEYWORDS = (
    '其他裝置', '其他設備', '其他设备', '在其他', '異地', '异地',
    'other device', 'another device', 'logged in elsewhere', 'log in elsewhere',
)


class BaseTask:
    def __init__(self, driver: DriverProtocol, kill_event: Optional[threading.Event] = None):
        self.driver = driver
        self.matcher = TemplateMatcher()
        self.ocr_engine = OCREngine.shared()
        self._notifier = None
        self._photo_notifier = None
        self._image_notifier = None
        self._kill_event = kill_event
        self.logout_detected = False
        self.logout_screen = None

    @staticmethod
    def _is_logout_text(texts) -> bool:
        for raw in (texts or ()):
            low = str(raw).lower()
            for kw in LOGOUT_OCR_KEYWORDS:
                if kw in low:
                    return True
        return False

    def _check_logout_overlay(self, screen, ocr_texts=None) -> bool:
        """Detect logout/other-device login modal by template or already-extracted OCR text."""
        if screen is not None:
            logout_path = os.path.join(ASSETS_DIR, 'logout_notification.png')
            if self.matcher.find_template(screen, logout_path, threshold=0.8) is not None:
                self.logout_detected = True
                self.logout_screen = screen
                return True
        if ocr_texts is not None and self._is_logout_text(ocr_texts):
            self.logout_detected = True
            self.logout_screen = screen
            return True
        return False

    def _notify(self, text: str):
        # print(f"[TG] {text}")
        if self._notifier:
            try:
                self._notifier(text)
            except Exception as e:
                print(f"[-] Notifier error: {e}")

    def _photo_notify(self, text: str, photo):
        if self._photo_notifier:
            try:
                self._photo_notifier(text, photo)
            except Exception as e:
                print(f"[-] Notifier error: {e}")

    def _image_notify(self, text: str, img):
        if self._image_notifier:
            try:
                self._image_notifier(text, img)
            except Exception as e:
                print(f"[-] Notifier error: {e}")
                
    def set_notifier(self, fn):
        """fn(text) is called on engine events (logout, task results...)."""
        self._notifier = fn

    def set_photo_notifier(self, fn):
        self._photo_notifier = fn

    def set_image_notifier(self, fn):
        self._image_notifier = fn

    def set_kill_event(self, event: Optional[threading.Event]):
        """Bind a per-engine cancellation event (None falls back to global kill_event)."""
        self._kill_event = event

    def _get_kill_event(self) -> threading.Event:
        ev = getattr(self, '_kill_event', None)
        return ev if ev is not None else kill_event

    def _raise_if_killed(self):
        if self._get_kill_event().is_set():
            raise TaskKilled('task killed by user')

    def _sleep(self, seconds: float):
        """Interruptible sleep: wakes immediately when kill_event is set."""
        self._raise_if_killed()
        if seconds <= 0:
            return
        if self._get_kill_event().wait(seconds):
            raise TaskKilled('task killed by user')

    def _find_unobstructed_template(
        self,
        screen,
        template_path: str,
        threshold: float = 0.82,
        scan_area=None,
        min_brightness_ratio: float = 0.65,
    ):
        """Find a HUD template while rejecting dimmed buttons behind modal scrims."""
        kwargs = {'threshold': threshold}
        if scan_area is not None:
            kwargs['scan_area'] = scan_area
        if min_brightness_ratio is not None:
            kwargs['min_brightness_ratio'] = min_brightness_ratio
        try:
            return self.matcher.find_template(screen, template_path, **kwargs)
        except TypeError:
            kwargs.pop('min_brightness_ratio', None)
            return self.matcher.find_template(screen, template_path, **kwargs)

    def return_to_home(self, max_clicks: int = 3) -> bool:
        """Best-effort unwind back to base/world for finally: cleanup blocks.

        Never checks kill_event and never raises, so it cannot mask an upstream
        exception or TaskKilled. Aborts immediately without tapping if a logout /
        other-device login modal is detected."""
        if getattr(self, 'logout_detected', False):
            return False
        try:
            base_path = os.path.join(ASSETS_DIR, 'base_btn.png')
            world_path = os.path.join(ASSETS_DIR, 'world_btn.png')
            lucky_exit_path = os.path.join(ASSETS_DIR, 'lucky_gift_list_exit.jpg')
            back_path = os.path.join(ASSETS_DIR, 'go_back_btn.png')
            for _ in range(max_clicks):
                screen = self.driver.screenshot()
                if screen is None:
                    return False
                if self._check_logout_overlay(screen):
                    print('[Task] Logout modal detected during return_to_home — aborting unwind without tapping.')
                    return False
                pos = self.matcher.find_template(
                    screen, lucky_exit_path, threshold=0.8, scan_area=(775, 135, 885, 245)
                )
                if pos is None:
                    pos = self._find_unobstructed_template(screen, back_path, threshold=0.8)
                if pos:
                    self.driver.tap(pos[0], pos[1])
                    time.sleep(0.3)
                    continue
                if (self._find_unobstructed_template(screen, base_path, threshold=0.82) is not None
                        or self._find_unobstructed_template(screen, world_path, threshold=0.82) is not None):
                    return True
                return False
            screen = self.driver.screenshot()
            if screen is not None:
                if self._check_logout_overlay(screen):
                    print('[Task] Logout modal detected during return_to_home — aborting unwind without tapping.')
                    return False
                pos = self.matcher.find_template(
                    screen, lucky_exit_path, threshold=0.8, scan_area=(775, 135, 885, 245)
                )
                if pos is None:
                    pos = self._find_unobstructed_template(screen, back_path, threshold=0.8)
                if pos is None and (
                    self._find_unobstructed_template(screen, base_path, threshold=0.82) is not None
                    or self._find_unobstructed_template(screen, world_path, threshold=0.82) is not None
                ):
                    return True
        except Exception:
            return False
        return False

    def _asset(self, filename: str) -> str:
        """Resolve an asset file path under ASSETS_DIR."""
        return os.path.join(ASSETS_DIR, filename)

    def _make_subtask(self, cls, *args, **kwargs):
        """Instantiate a sub-task and propagate notifiers + kill_event safely."""
        sub = cls(self.driver, *args, **kwargs)
        if self._notifier and hasattr(sub, 'set_notifier'):
            sub.set_notifier(self._notifier)
        if self._photo_notifier and hasattr(sub, 'set_photo_notifier'):
            sub.set_photo_notifier(self._photo_notifier)
        if self._image_notifier and hasattr(sub, 'set_image_notifier'):
            sub.set_image_notifier(self._image_notifier)
        if hasattr(sub, 'set_kill_event'):
            sub.set_kill_event(self._get_kill_event())
        return sub

    def poll_template(
        self,
        template_path: str,
        timeout: float = 10.0,
        interval: float = 0.5,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        threshold: float = 0.82,
        *,
        require_file: bool = False,
        use_color: bool = False,
    ) -> Optional[Tuple[int, int]]:
        """Poll the screen for a template until matched or timeout expires."""
        if require_file and not os.path.exists(template_path):
            return None
        match_fn = (
            self.matcher.find_template_color
            if use_color and hasattr(self.matcher, 'find_template_color')
            else self.matcher.find_template
        )
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            self._raise_if_killed()
            screen = self.driver.screenshot()
            if screen is not None:
                pos = match_fn(
                    screen, template_path, threshold=threshold, scan_area=scan_area
                )
                if pos is not None:
                    return pos
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._sleep(min(interval, remaining))

    def wait_and_click(
        self,
        template_path: str,
        timeout: float = 10,
        interval: float = 0.8,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        threshold: float = 0.82,
    ) -> bool:
        pos = self.poll_template(
            template_path,
            timeout=timeout,
            interval=interval,
            scan_area=scan_area,
            threshold=threshold,
        )
        if pos:
            self.driver.tap(pos[0], pos[1])
            return True
        return False

    def check_exists(self, template_path: str, threshold: float = 0.82, scan_area: Optional[Tuple[int, int, int, int]] = None) -> Optional[Tuple[int, int]]:
        self._raise_if_killed()
        screen = self.driver.screenshot()
        if screen is None:
            return None
        return self.matcher.find_template(screen, template_path, threshold, scan_area=scan_area)

    def check_text_exists(self, target_text: str, scan_area: Optional[Tuple[int, int, int, int]] = None) -> bool:
        self._raise_if_killed()
        screen = self.driver.screenshot()
        if screen is None:
            return False
        return self.ocr_engine.check_text_exists(screen, target_text, scan_area=scan_area)

    def run(self):
        raise NotImplementedError("Subclasses must implement run()")
