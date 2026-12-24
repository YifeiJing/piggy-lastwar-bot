# -*- coding: utf-8 -*-
import os
import threading
import time
from typing import Optional, Tuple
from config import ASSETS_DIR
from core.adb_driver import AdbDriver
from core.cancel import TaskKilled, kill_event
from vision.matcher import TemplateMatcher
from vision.ocr import OCREngine


class BaseTask:
    def __init__(self, driver: AdbDriver, kill_event: Optional[threading.Event] = None):
        self.driver = driver
        self.matcher = TemplateMatcher()
        self.ocr_engine = OCREngine.shared()
        self._notifier = None
        self._photo_notifier = None
        self._image_notifier = None
        self._kill_event = kill_event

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

    def return_to_home(self, max_clicks: int = 3) -> bool:
        """Best-effort unwind back to base/world for finally: cleanup blocks.

        Never checks kill_event and never raises, so it cannot mask an upstream
        exception or TaskKilled."""
        try:
            base_path = os.path.join(ASSETS_DIR, 'base_btn.png')
            world_path = os.path.join(ASSETS_DIR, 'world_btn.png')
            lucky_exit_path = os.path.join(ASSETS_DIR, 'lucky_gift_list_exit.jpg')
            back_path = os.path.join(ASSETS_DIR, 'go_back_btn.png')
            for _ in range(max_clicks):
                screen = self.driver.screenshot()
                if screen is None:
                    return False
                pos = self.matcher.find_template(
                    screen, lucky_exit_path, threshold=0.8, scan_area=(775, 135, 885, 245)
                )
                if pos is None:
                    pos = self.matcher.find_template(screen, back_path, threshold=0.8)
                if pos:
                    self.driver.tap(pos[0], pos[1])
                    time.sleep(0.3)
                    continue
                if (self.matcher.find_template(screen, base_path, threshold=0.82) is not None
                        or self.matcher.find_template(screen, world_path, threshold=0.82) is not None):
                    return True
                return False
            screen = self.driver.screenshot()
            if screen is not None:
                pos = self.matcher.find_template(
                    screen, lucky_exit_path, threshold=0.8, scan_area=(775, 135, 885, 245)
                )
                if pos is None:
                    pos = self.matcher.find_template(screen, back_path, threshold=0.8)
                if pos is None and (
                    self.matcher.find_template(screen, base_path, threshold=0.82) is not None
                    or self.matcher.find_template(screen, world_path, threshold=0.82) is not None
                ):
                    return True
        except Exception:
            return False
        return False

    def wait_and_click(
        self,
        template_path: str,
        timeout: float = 10,
        interval: float = 0.8,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        threshold: float = 0.82,
    ) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            self._raise_if_killed()
            screen = self.driver.screenshot()
            if screen is not None:
                pos = self.matcher.find_template(
                    screen, template_path, threshold=threshold, scan_area=scan_area
                )
                if pos:
                    self.driver.tap(pos[0], pos[1])
                    return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._sleep(min(interval, remaining))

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
