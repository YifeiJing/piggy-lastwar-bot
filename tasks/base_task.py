# -*- coding: utf-8 -*-
import time
from typing import Optional, Tuple
from core.adb_driver import AdbDriver
from core.cancel import TaskKilled, kill_event
from vision.matcher import TemplateMatcher
from vision.ocr import OCREngine


class BaseTask:
    def __init__(self, driver: AdbDriver):
        self.driver = driver
        self.matcher = TemplateMatcher()
        self.ocr_engine = OCREngine.shared()
        self._notifier = None
        self._photo_notifier = None
        self._image_notifier = None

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

    def _raise_if_killed(self):
        if kill_event.is_set():
            raise TaskKilled('task killed by user')

    def _sleep(self, seconds: float):
        """Interruptible sleep: wakes immediately when kill_event is set."""
        self._raise_if_killed()
        if seconds <= 0:
            return
        if kill_event.wait(seconds):
            raise TaskKilled('task killed by user')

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

    def dismiss_popups(self, close_btn_template: str, max_attempts: int = 3):
        for _ in range(max_attempts):
            pos = self.check_exists(close_btn_template, threshold=0.8)
            if pos:
                self.driver.tap(pos[0], pos[1])
                self._sleep(0.6)
            else:
                break

    def run(self):
        raise NotImplementedError("Subclasses must implement run()")
