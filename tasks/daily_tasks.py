# -*- coding: utf-8 -*-
import os
import re
import time

import cv2
import numpy as np
from tasks.base_task import BaseTask
from config import ASSETS_DIR, DUMP_DIR, MODEL_DIR
from core.logger import save_capture
from enum import Enum
from vision.detector import GameObjectDetector

class MonsterType(Enum):
    DE = 'Doom Elite'
    DW = 'Doom Walker'
    ZB = 'Zombie'
    UN = 'UNKNOWN'

class DigType(Enum):
    Excavator = 'Excavator'
    Drone = 'Drone'
    UN = 'UNKNOWN'

class AllianceHelpTask(BaseTask):
    def run(self, trigger_pos=None):
        self._raise_if_killed()
        if trigger_pos is not None:
            self.driver.tap(trigger_pos[0], trigger_pos[1])
            return True
        # print("[*] Starting: Help alliance...")
        btn_help = os.path.join(ASSETS_DIR, 'help_btn.png')
        res = self.wait_and_click(btn_help, 0.1)
        if res:
            # print('Helped alliance')
            return True
        else:
            # print('No help found')
            return False

class GoToChatTask(BaseTask):
    def isChatPage(self):
        return self.check_exists(os.path.join(ASSETS_DIR, 'send_emoji_btn.png'))

    def scrollUp(self):
        self._raise_if_killed()
        if not self.isChatPage():
            return False

        self.driver.swipe(450, 400, 450, 1200, 900)
        return True

    def run(self):
        self._raise_if_killed()
        if self.isChatPage():
            return True
        chat_btn_pos = (400, 1500)
        print("[*] Starting: Go to chat...")

        self.driver.tap(chat_btn_pos[0], chat_btn_pos[1], jitter=3, sleep_time=0.3)
        self._sleep(0.5)
        if not self.isChatPage():
            self.wait_and_click(os.path.join(ASSETS_DIR, 'chat_alliance_btn.png'), timeout=6)
        else:
            self.wait_and_click(os.path.join(ASSETS_DIR, 'chat_alliance_btn.png'), timeout=0.5)
        if self.isChatPage():
            print("[+] Chat page opened.")
            return True
        return False

class SendChatFlowerTask(BaseTask):
    def run(self):
        self._raise_if_killed()
        go_to_chat_task = GoToChatTask(self.driver)
        if hasattr(go_to_chat_task, 'set_kill_event'):
            go_to_chat_task.set_kill_event(getattr(self, '_kill_event', None))
        if not go_to_chat_task.run():
            return False

        navigated = True
        succeeded = False
        try:
            if self.check_exists(os.path.join(ASSETS_DIR, 'chat_alliance_btn.png'), threshold=0.82):
                if not self.wait_and_click(os.path.join(ASSETS_DIR, 'chat_alliance_btn.png'), timeout=1):
                    print("[-] Failed to open alliance chat.")
                    return False
            if self.wait_and_click(os.path.join(ASSETS_DIR, 'send_emoji_btn.png'), timeout=1):
                self._sleep(0.5)
                if self.wait_and_click(os.path.join(ASSETS_DIR, 'send_flower_emoji.png'), timeout=1):
                    self._sleep(0.5)
                    if self.wait_and_click(os.path.join(ASSETS_DIR, 'send_msg_btn.png'), timeout=1):
                        self._sleep(0.5)
                        print("[+] Flower sent successfully.")
                        self.wait_and_click(os.path.join(ASSETS_DIR, 'go_back_btn.png'), timeout=1)
                        succeeded = True
                        return True
            return False
        finally:
            if navigated and not succeeded:
                self.return_to_home()

class ExitStuckStateTask(BaseTask):
    """Exit any stuck screen state.

    Performance note: detection uses a SINGLE screenshot — all templates are
    matched against the same frame and taps happen directly from it. Fresh
    screenshots are only taken when the screen changes (shop exit wait)."""

    def run(self, screen=None):
        self._raise_if_killed()
        if screen is None:
            screen = self.driver.screenshot()
        if screen is None:
            return False

        pos = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'go_back_btn.png'), threshold=0.8)
        if pos:
            print("[*] Starting: Exit stuck state... [chat]")
            self.driver.tap(pos[0], pos[1])
            return True

        # Healthy base view: dismiss the distance HUD if present
        pos_distance = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'base_distance_btn.png'), threshold=0.8)
        if pos_distance:
            self.driver.tap(pos_distance[0], pos_distance[1])
            return True

        pos_dialog_continue = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'dialog_continue_btn.png'), scan_area=(750, 1400, 880, 1580))
        if pos_dialog_continue:
            self.driver.tap(pos_dialog_continue[0], pos_dialog_continue[1])
            return True

        pos = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'gather_location_confirm_frame.png'), threshold=0.8)
        if pos:
            print("[*] Starting: Exit stuck state... [gather]")
            pos_cancel = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'gather_location_cancel_btn.png'), threshold=0.8)
            if pos_cancel:
                self.driver.tap(pos_cancel[0], pos_cancel[1])
                return True
            return False

        # Healthy home/world screen check BEFORE running expensive OCR checks
        if (self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'base_btn.png'), threshold=0.82) is not None
                or self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'world_btn.png'), threshold=0.82) is not None):
            return True

        close_btn_pos = self.matcher.find_template(
            screen, os.path.join(ASSETS_DIR, 'dig_result_page_close_btn.png'),
            threshold=0.8, scan_area=(787, 144, 882, 248)
        )
        if close_btn_pos:
            print("[*] Starting: Exit stuck state... [dig_result]")
            self.driver.tap(close_btn_pos[0], close_btn_pos[1])
            return True

        share_close_pos = self.matcher.find_template(
            screen, os.path.join(ASSETS_DIR, 'share_location_close_btn.png'),
            threshold=0.8, scan_area=(776, 252, 874, 354)
        )
        if share_close_pos:
            print("[*] Starting: Exit stuck state... [share_location]")
            self.driver.tap(share_close_pos[0], share_close_pos[1])
            return True

        pos_skip_button = self.ocr_engine.get_text_position(screen, '跳過')
        if pos_skip_button is not None:
            print("[*] Starting: Exit stuck state... [story]")
            self.driver.tap(
                int((pos_skip_button[0] + pos_skip_button[2]) // 2),
                int((pos_skip_button[1] + pos_skip_button[3]) // 2),
            )
            return True

        if self.ocr_engine.check_text_exists(screen, '任意位置', scan_area=(300, 1400, 500, 1500)):
            print("[*] Starting: Exit stuck state... [teleport]")
            self.driver.tap(810, 1420)
            return True

        print("[*] Starting: Exit stuck state... [base]")
        pos_shop = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'shop_btn.png'))
        if pos_shop:
            self.driver.tap(pos_shop[0], pos_shop[1])
            return self.wait_and_click(os.path.join(ASSETS_DIR, 'shop_exit_btn.png'), 1)
        return False

class GameLaunchTask(BaseTask):
    """Launch the game from the home screen if it isn't running yet."""
    def __init__(self, driver, launch_timeout: float = 90.0, kill_event=None):
        super().__init__(driver, kill_event=kill_event)
        self.just_launched = False
        self.launch_timeout = launch_timeout

    def _is_game_ready(self, img) -> bool:
        if img is None:
            return False
        return (
            self.matcher.find_template(img, os.path.join(ASSETS_DIR, 'world_btn.png')) is not None
            or self.matcher.find_template(img, os.path.join(ASSETS_DIR, 'base_btn.png')) is not None
        )

    def _find_game_icon(self, img):
        if img is None:
            return None
        for game_icon in ['game_app_large.png', 'game_app_small.png']:
            game_icon_path = os.path.join(ASSETS_DIR, game_icon)
            game_icon_pos = self.matcher.find_template(img, game_icon_path)
            if game_icon_pos:
                return game_icon_pos
        return None

    def is_on_launcher(self, img) -> bool:
        return self._find_game_icon(img) is not None

    def run(self, screen=None, allow_launch: bool = True):
        self._raise_if_killed()
        self.just_launched = False
        img = screen if screen is not None else self.driver.screenshot()
        if img is None:
            print('[-] Screenshot failed during game launch check')
            return False

        game_icon_pos = self._find_game_icon(img)
        if game_icon_pos:
            if not allow_launch:
                print('[*] Game launcher detected, but auto-relaunch is disabled.')
                return False
            print('Launching the game')
            self.driver.tap(game_icon_pos[0], game_icon_pos[1])
            deadline = time.monotonic() + self.launch_timeout
            while True:
                self._raise_if_killed()
                frame = self.driver.screenshot()
                if self._is_game_ready(frame):
                    self.just_launched = True
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    print(f'[-] Game launch timed out after {self.launch_timeout}s')
                    return False
                self._sleep(min(5.0, remaining))

        if not self._is_game_ready(img):
            print('[-] Game not running and no icon found')
            return False
        return True

class DigTask(BaseTask):
    """Digging task"""
    def __init__(self, driver, dig_strategy='check_and_tap', kill_event=None):
        super().__init__(driver, kill_event=kill_event)
        self.last_capture_id = None
        self.dig_strategy = dig_strategy
        self.capture_dump_dir = DUMP_DIR
        self.dig_site_present = False
        self.dig_detector = GameObjectDetector(os.path.join(MODEL_DIR, 'dig_model.onnx'))

    def _detect_dig_object(self, img):
        if img is None:
            return DigType.UN, None
        res = self.dig_detector.detect(img)
        if not res:
            return DigType.UN, None
        top = res[0]
        cls_id = top.get('class_id')
        box = top.get('box')
        center = None
        if box and len(box) == 4:
            center = (int((box[0] + box[2]) // 2), int((box[1] + box[3]) // 2))
        if cls_id == 0:
            return DigType.Drone, center
        if cls_id == 1:
            return DigType.Excavator, center
        return DigType.UN, None

    def determine_dig_type(self, img) -> DigType:
        dig_type, _ = self._detect_dig_object(img)
        return dig_type

    def navigate_to_dig_location(self, max_nav_attempts: int = 3, timeout: float = 90.0) -> bool:
        """
        Open the chat and go to the dig location by tapping the shared location frame
        """
        deadline = time.monotonic() + timeout
        open_chat_task = GoToChatTask(self.driver)
        if hasattr(open_chat_task, 'set_kill_event'):
            open_chat_task.set_kill_event(getattr(self, '_kill_event', None))

        for _ in range(max_nav_attempts):
            self._raise_if_killed()
            if time.monotonic() >= deadline:
                break

            chat_opened = False
            for _ in range(4):
                self._raise_if_killed()
                if time.monotonic() >= deadline:
                    break
                if open_chat_task.run():
                    chat_opened = True
                    break
                screen = self.driver.screenshot()
                if screen is not None:
                    pos = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'go_back_btn.png'), threshold=0.8)
                    if pos:
                        self.driver.tap(pos[0], pos[1])
                self._sleep(0.3)

            if not chat_opened:
                self._notify('[Dig Task] Could not open chat page')
                self.gather_captures()
                return False

            # Find the shared location frame in chat history
            for _ in range(20):
                self._raise_if_killed()
                if time.monotonic() >= deadline:
                    break
                pos_shared_click_res = self.wait_and_click(
                    os.path.join(ASSETS_DIR, 'location_share_frame.png'), timeout=1
                )
                if pos_shared_click_res:
                    # Wait briefly for the world map camera to pan and load the dig object
                    load_deadline = min(deadline, time.monotonic() + 3.0)
                    while True:
                        self._sleep(0.5)
                        img = self.driver.screenshot()
                        if img is not None and self.determine_dig_type(img) != DigType.UN:
                            self._notify('[Dig task] Navigated to the dig location')
                            return True
                        if time.monotonic() >= load_deadline:
                            break
                    # Dig object did not appear; retry navigation within max_nav_attempts
                    break
                else:
                    # Dismiss any broadcast banner taking up chat space before scrolling
                    if self.wait_and_click(os.path.join(ASSETS_DIR, 'notification_close_btn.jpg'), timeout=0.5):
                        continue
                    if not open_chat_task.scrollUp():
                        break

        # Clean up chat screen if still open before returning failure
        self.wait_and_click(os.path.join(ASSETS_DIR, 'go_back_btn.png'), timeout=1)
        self._notify('[Dig Task] failed to find location share frame')
        self.gather_captures()
        return False

    def go_to_dig(self, max_attempts: int = 3, timeout: float = 45.0) -> bool:
        """
        This function is expected to call after navigation to the excavator
        """
        self.dig_site_present = False
        deadline = time.monotonic() + timeout

        for attempt in range(max_attempts):
            self._raise_if_killed()
            if time.monotonic() >= deadline:
                break

            img = self.driver.screenshot()
            if img is None:
                self._sleep(0.5)
                continue

            dig_type, center = self._detect_dig_object(img)
            if dig_type == DigType.UN:
                self.dig_site_present = False
                if self.matcher.find_template(img, os.path.join(ASSETS_DIR, 'share_btn.png')) is not None:
                    self._notify('[Dig Task] Already collected for this task')
                    return False
                self._notify('[Dig Task] No dig object found in go_to_dig')
                self._image_notify('Failed screen', img)
                return False

            self.dig_site_present = True
            dig_label = 'Excavator' if dig_type is DigType.Excavator else 'Drone'
            self._notify(f'[Dig Task] Go to {dig_label}')
            tap_x, tap_y = center if center is not None else (450, 740)
            self.driver.tap(tap_x, tap_y, jitter=3, sleep_time=1)

            btn_template = os.path.join(
                ASSETS_DIR,
                'dig_btn.png' if dig_type == DigType.Excavator else 'fix_btn.png',
            )
            dig_btn_pos = None
            for _ in range(15):
                self._raise_if_killed()
                if time.monotonic() >= deadline:
                    break
                img = self.driver.screenshot()
                if img is not None:
                    dig_btn_pos = self.matcher.find_template(
                        img, btn_template, threshold=0.85, scan_area=(200, 800, 700, 1500)
                    )
                    if dig_btn_pos is not None:
                        break
                self._sleep(0.3)

            if dig_btn_pos is None:
                self._notify(f'[Dig Task] Stuck at sending out squad... (attempt {attempt + 1}/{max_attempts})')
                fail_img = self.driver.screenshot()
                if fail_img is not None:
                    self._image_notify('Failed screen', fail_img)
                continue

            self.driver.tap(dig_btn_pos[0], dig_btn_pos[1])

            # Send the squad out; if no squad is available, stay at the dig site to collect treasure
            if not self.wait_and_click(os.path.join(ASSETS_DIR, 'send_out_btn.png'), timeout=7):
                screen = self.driver.screenshot()
                if screen is not None:
                    self._image_notify('Failed screen: ', screen)
                    self.gather_captures()
                    if (self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'dig_btn.png'), threshold=0.85, scan_area=(200, 800, 700, 1500)) is not None
                            or self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'fix_btn.png'), threshold=0.85, scan_area=(200, 800, 700, 1500)) is not None
                            or self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'go_back_btn.png'), threshold=0.8) is not None):
                        self.driver.press_back()
                self._notify('[Dig Task] Could not send squad — staying at dig site to collect treasure')
                return False

            return True

        if self.dig_site_present:
            screen = self.driver.screenshot()
            if screen is not None and (
                self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'dig_btn.png'), threshold=0.85, scan_area=(200, 800, 700, 1500)) is not None
                or self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'fix_btn.png'), threshold=0.85, scan_area=(200, 800, 700, 1500)) is not None
                or self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'go_back_btn.png'), threshold=0.8) is not None
            ):
                self.driver.press_back()
            self._notify('[Dig Task] Could not send squad — staying at dig site to collect treasure')
        return False

    def get_counter_seconds(self, max_wait: float = 60.0) -> int:
        gift_scan_area = (370, 600, 510, 770)
        lower_white = np.array([240, 240, 245])  # BGR order
        upper_white = np.array([255, 255, 255])
        deadline = time.monotonic() + max_wait

        while True:
            self._raise_if_killed()
            current_frame = self.driver.screenshot()
            if current_frame is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return -1
                self._sleep(min(1.0, remaining))
                continue

            # Filter white timer text from overlapping player names
            mask = cv2.inRange(current_frame, lower_white, upper_white)
            binary_img = cv2.bitwise_not(mask)
            txts = self.ocr_engine.extract_texts(binary_img, gift_scan_area)
            seconds = self.extract_digits_from_txts(txts)

            if len(txts) > 0 and seconds != -1:
                return seconds

            if self.determine_dig_type(current_frame) == DigType.UN:
                self._notify('[Dig Task] Cannot find the target')
                self._image_notify('Failed screen', current_frame)
                return -1

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._notify('[Dig Task] Timed out reading dig countdown timer')
                self._image_notify('Failed screen', current_frame)
                return -1

            self._sleep(min(5.0, remaining))

    def wait_and_collect_gift(self, pre_tap_times: int = 15, timeout: float = 300.0) -> bool:
        self._raise_if_killed()
        self._notify("[Dig Task] Waiting for gift to be available")
        gift_scan_area = (370, 600, 510, 770)
        deadline = time.monotonic() + timeout

        if self.dig_strategy == 'pre_tap':
            while True:
                self._raise_if_killed()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._notify('[Dig Task] Timed out waiting for gift (pre_tap)')
                    return False

                seconds = self.get_counter_seconds(max_wait=min(60.0, remaining))
                if seconds == -1:
                    return False

                if seconds <= 5:
                    self._notify(f"[!] Pre-tapping {pre_tap_times} times before the gift is ready.")
                    if seconds > 1:
                        self._sleep(seconds - 1)
                    for _ in range(pre_tap_times):
                        self._raise_if_killed()
                        self.driver.tap(445, 730, jitter=2, sleep_time=0.1)
                    return True

                wait_step = min(4.0, max(0.5, seconds - 5.0), remaining)
                self._sleep(wait_step)
        else:
            cnt = 0
            while True:
                self._raise_if_killed()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._notify('[Dig Task] Timed out waiting for gift (check_and_tap)')
                    return False

                if self.wait_and_click(
                    os.path.join(ASSETS_DIR, 'gift_available.png'),
                    timeout=min(5.0, remaining),
                    interval=0.07,
                    scan_area=gift_scan_area,
                ):
                    self._sleep(0.5)
                    return True

                # Periodically check if others already collected the gift so we don't deadlock
                if cnt % 10 == 0:
                    img = self.driver.screenshot()
                    if img is not None and (
                        self.matcher.find_template(img, os.path.join(ASSETS_DIR, 'share_btn.png'), scan_area=gift_scan_area) is not None
                        or self.determine_dig_type(img) == DigType.UN
                    ):
                        if self.matcher.find_template(img, os.path.join(ASSETS_DIR, 'gift_available.png'), scan_area=gift_scan_area) is not None:
                            cnt += 1
                            continue
                        self._notify('[Dig Task] gift collected before able to collect')
                        save_capture(img, 'dig_capture', self.capture_dump_dir)
                        self._image_notify('current frame', img)
                        return False
                cnt += 1

    def determine_result(self) -> bool:
        self._raise_if_killed()
        self._sleep(0.3)
        img = self.driver.screenshot()
        if img is not None and (
            self.matcher.find_template(img, os.path.join(ASSETS_DIR, 'dig_result_double.png')) is not None
            or self.matcher.find_template(img, os.path.join(ASSETS_DIR, 'dig_result_normal.png')) is not None
        ):
            self._notify('[Dig Task] Gift collected successfully')
            self.last_capture_id = save_capture(img)
            self.driver.press_back()
            self._sleep(0.3)
        else:
            self._notify('[Dig Task] Gift collect failed')
            self.last_capture_id = None

        img = self.driver.screenshot()
        if img is not None:
            close_btn_pos = self.matcher.find_template(
                img, os.path.join(ASSETS_DIR, 'dig_result_page_close_btn.png'),
                threshold=0.8, scan_area=(787, 144, 882, 248)
            )
            if close_btn_pos is not None:
                self.driver.tap(close_btn_pos[0], close_btn_pos[1], jitter=1, sleep_time=0.1)

            share_location_close_btn_pos = self.matcher.find_template(
                img, os.path.join(ASSETS_DIR, 'share_location_close_btn.png'),
                threshold=0.8, scan_area=(776, 252, 874, 354)
            )
            if share_location_close_btn_pos is not None:
                self.driver.tap(share_location_close_btn_pos[0], share_location_close_btn_pos[1], jitter=1, sleep_time=0.1)
        self._sleep(0.3)
        return self.last_capture_id is not None

    def gather_captures(self):
        """Take a screenshot for training identification models."""
        img = self.driver.screenshot()
        if img is not None:
            save_capture(img, 'dig_capture', self.capture_dump_dir)

    def extract_digits_from_txts(self, txts) -> int:
        for txt in txts:
            cleaned = txt.strip()
            m = re.search(r'(\d{1,2})\s*:\s*(\d{2})(?:\s*:\s*(\d{2}))?', cleaned)
            if m:
                if m.group(3) is not None:
                    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                return int(m.group(1)) * 60 + int(m.group(2))

        nums = []
        for txt in txts:
            cleaned = txt.strip()
            if cleaned.isdigit():
                nums.append(int(cleaned))
        if len(nums) == 1:
            return nums[0]
        return -1

    def run_new(self, trigger_pos=None):
        self._raise_if_killed()
        self.dig_site_present = False
        icon_dig = os.path.join(ASSETS_DIR, 'extravacator_notification.png')
        pos = trigger_pos if trigger_pos is not None else self.check_exists(icon_dig, threshold=0.8)
        if pos is None:
            return False

        navigated = False
        succeeded = False
        try:
            self._notify("[*] Starting: Digging Task... - strategy: " + self.dig_strategy)
            self.driver.tap(pos[0], pos[1], jitter=3, sleep_time=0.3)
            navigated = True

            if not self.navigate_to_dig_location():
                return False
            sent = self.go_to_dig()
            if not sent and not getattr(self, 'dig_site_present', False):
                return False
            if not self.wait_and_collect_gift():
                return False
            if not self.determine_result():
                return False
            send_chat_flower_task = SendChatFlowerTask(self.driver)
            if hasattr(send_chat_flower_task, 'set_kill_event'):
                send_chat_flower_task.set_kill_event(getattr(self, '_kill_event', None))
            if getattr(self, '_notifier', None) and hasattr(send_chat_flower_task, 'set_notifier'):
                send_chat_flower_task.set_notifier(self._notifier)
            send_chat_flower_task.run()
            succeeded = True
            return True
        finally:
            if navigated and not succeeded:
                self.return_to_home()

    def run(self, trigger_pos=None):
        return self.run_new(trigger_pos)

class TestTask(BaseTask):
    """Test task for debugging purposes"""
    def run(self):
        print("[*] Starting: Test Task...")
        # Implement test logic here
        self.driver.press_back()
        return True

class LuckyGiftTask(BaseTask):
    def __init__(self, driver, kill_event=None):
        super().__init__(driver, kill_event=kill_event)
        self.last_capture_id = None

    def run(self, trigger_pos=None):
        self._raise_if_killed()
        # print("[*] Starting: Help alliance...")
        if trigger_pos is not None:
            self.driver.tap(trigger_pos[0], trigger_pos[1])
            lucky_gift_notification_res = True
        else:
            lucky_gift_notification_res = self.wait_and_click(os.path.join(ASSETS_DIR, 'lucky_gift_notification.png'), 0.1)
        if not lucky_gift_notification_res:
            return False

        navigated = True
        succeeded = False
        try:
            self._notify('[*] Started collecting Lucky gift')
            shared_click_res = self.wait_and_click(os.path.join(ASSETS_DIR, 'lucky_gift_share_frame.png'), timeout=5)
            if shared_click_res:
                open_click_res = self.wait_and_click(os.path.join(ASSETS_DIR, 'gift_open_btn.png'), timeout=5)
                if open_click_res:
                    # The gift is already opened — like if the button is there,
                    # but capture and record even if it isn't.
                    self.wait_and_click(os.path.join(ASSETS_DIR, 'like_btn.png'), timeout=2)
                    self.last_capture_id = save_capture(self.driver.screenshot(), prefix='lucky_gift')
                    self.wait_and_click(os.path.join(ASSETS_DIR, 'lucky_gift_list_exit.jpg'), timeout=2)
                    self.wait_and_click(os.path.join(ASSETS_DIR, 'go_back_btn.png'), timeout=2)
                    self._notify('[+] Lucky gift collected.')
                    succeeded = True
                    return True
            return False
        finally:
            if navigated and not succeeded:
                self.return_to_home()

class JoinRallyTask(BaseTask):
    def __init__(self, driver, rally_preference=None, kill_event=None):
        super().__init__(driver, kill_event=kill_event)
        self._rally_preference = rally_preference if rally_preference is not None else []
        self.last_join_info = None
        self._last_join_positions = []

    def _has_enabled_preference(self) -> bool:
        return any(pref.get('enabled') for pref in (self._rally_preference or []))

    def analyze_rally_info(self):
        frames = [30, 225, 862, 615, 36, 644, 860, 1025]
        res = []
        self._last_join_positions = []
        for i in range(2):
            tried_count = 0
            monster_type = MonsterType.UN
            monster_level = 0
            team_lead = ''
            scan_area = tuple(frames[4 * i:4 * (i + 1)])
            while tried_count < 3:
                self._raise_if_killed()
                tried_count += 1
                screen = self.driver.screenshot()
                if screen is None:
                    self._sleep(0.3)
                    continue

                # ['攻擊', '[DGET]东方虎3', '集結中...', '00:00:59', 'Lv.26', '末日精英', '單位/上限[1/5]', '距離12公里']
                ocr_res = self.ocr_engine.extract_texts(screen, scan_area)
                if len(ocr_res) == 0:
                    print(f"[Rally] Slot {i}: empty OCR")
                    break
                for txt in ocr_res:
                    if '末日精英' in txt:
                        monster_type = MonsterType.DE
                    elif '末日遊蕩者' in txt:
                        monster_type = MonsterType.DW
                    elif '喪屍首領' in txt:
                        monster_type = MonsterType.ZB

                for txt in ocr_res:
                    m = re.search(r'Lv\.?\s*(\d+)', txt, re.IGNORECASE)
                    if m:
                        monster_level = int(m.group(1))
                        break

                if monster_level != 0 and monster_type != MonsterType.UN:
                    team_lead = ocr_res[1] if len(ocr_res) > 1 else ''
                    match_res = self.matcher.find_template(
                        screen, os.path.join(ASSETS_DIR, 'join_party_btn.png'), scan_area=scan_area
                    )
                    joinable = match_res is not None
                    print(
                        f"[Rally] Slot {i}: raw={ocr_res} -> type={monster_type.name}, "
                        f"lv={monster_level}, joinable={joinable}, lead={team_lead!r}"
                    )
                    res.append((monster_type, monster_level, joinable, team_lead))
                    self._last_join_positions.append(match_res)
                    break
                print(
                    f"[Rally] Slot {i} attempt {tried_count}/3: raw={ocr_res} -> "
                    f"incomplete (type={monster_type.name}, lv={monster_level})"
                )
                self._sleep(0.3)

        return res

    def _wait_for_war_page(self, timeout: float = 2.0) -> bool:
        go_back_path = os.path.join(ASSETS_DIR, 'go_back_btn.png')
        deadline = time.monotonic() + timeout
        while True:
            self._raise_if_killed()
            if self.check_exists(go_back_path, threshold=0.8) is not None:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._sleep(min(0.25, remaining))

    def run(self, trigger_pos=None):
        self._raise_if_killed()
        if not self._has_enabled_preference():
            print("[Rally] Skipping: no rally preference enabled")
            return False

        # Manual /run rally: look for the notification ourselves; the engine's
        # cycle passes the position it already found (same scan area).
        if trigger_pos is None:
            trigger_pos = self.check_exists(
                os.path.join(ASSETS_DIR, 'party_notification_btn.png'),
                threshold=0.8,
                scan_area=(770, 966, 872, 1072),
            )
        if trigger_pos is None:
            return False

        first_rally_pos = (460, 460)
        second_rally_pos = (460, 870)
        rally_join_btns = [first_rally_pos, second_rally_pos]
        navigated = False
        succeeded = False
        try:
            self.driver.tap(trigger_pos[0], trigger_pos[1])
            navigated = True
            self._sleep(0.5)
            if not self._wait_for_war_page(timeout=2.0):
                print(f"[Rally] War page did not open after tapping {trigger_pos}")
                return False
            analyze_rally_res = self.analyze_rally_info()
            prefs = self._rally_preference or []
            current_target = -1
            join_whitelist = False
            for i in range(len(analyze_rally_res)):
                if join_whitelist:
                    break
                m_type, m_level, joinable, m_lead = analyze_rally_res[i]
                if not joinable:
                    continue

                if m_type is MonsterType.DE:
                    for pref in prefs:
                        if pref.get('name') == 'DE' and pref.get('enabled'):
                            for name in (pref.get('whitelist') or []):
                                if name in m_lead:
                                    join_whitelist = True
                                    current_target = i
                                    break
                            if join_whitelist:
                                break
                            max_level = pref.get('level', 0)
                            if current_target != -1:
                                if analyze_rally_res[current_target][0] is MonsterType.DE:
                                    if m_level <= max_level and m_level > analyze_rally_res[current_target][1]:
                                        current_target = i
                            else:
                                if m_level <= max_level:
                                    current_target = i
                elif m_type is MonsterType.DW:
                    for pref in prefs:
                        if pref.get('name') == 'DW' and pref.get('enabled'):
                            for name in (pref.get('whitelist') or []):
                                if name in m_lead:
                                    join_whitelist = True
                                    current_target = i
                                    break
                            if join_whitelist:
                                break
                            max_level = pref.get('level', 0)
                            if current_target != -1:
                                if analyze_rally_res[current_target][0] is MonsterType.DW:
                                    if m_level <= max_level and m_level > analyze_rally_res[current_target][1]:
                                        current_target = i
                                elif analyze_rally_res[current_target][0] is MonsterType.DE:
                                    if m_level <= max_level:
                                        current_target = i
                            else:
                                if m_level <= max_level:
                                    current_target = i
                elif m_type is MonsterType.ZB:
                    for pref in prefs:
                        if pref.get('name') == 'ZB' and pref.get('enabled'):
                            for name in (pref.get('whitelist') or []):
                                if name in m_lead:
                                    join_whitelist = True
                                    current_target = i
                                    break
                            if join_whitelist:
                                break
                            max_level = pref.get('level', 0)
                            if current_target != -1:
                                if analyze_rally_res[current_target][0] is MonsterType.ZB:
                                    if m_level <= max_level and m_level > analyze_rally_res[current_target][1]:
                                        current_target = i
                                else:
                                    if m_level <= max_level:
                                        current_target = i
                            else:
                                if m_level <= max_level:
                                    current_target = i

            if current_target != -1:
                monster = analyze_rally_res[current_target]
                join_pos = (
                    self._last_join_positions[current_target]
                    if current_target < len(self._last_join_positions) and self._last_join_positions[current_target] is not None
                    else rally_join_btns[current_target]
                )
                print(
                    f"[Rally] Tapping join at {join_pos} for {monster[0].value} "
                    f"Lv.{monster[1]} (lead={monster[3]!r})"
                )
                self.driver.tap(join_pos[0], join_pos[1])

                if self.wait_and_click(os.path.join(ASSETS_DIR, 'send_out_btn.png'), timeout=5):
                    self.last_join_info = f'{monster[0].value} Lv.{monster[1]}'
                    print(f"[Rally] Joined rally: {monster[0].value} Lv.{monster[1]}, lead={monster[3]!r}")
                    self._notify(f'Joining rally: {monster[0].value}, Lv.{monster[1]}, lead: {monster[3]}')
                    succeeded = True
                    return monster
                else:
                    print(f"[Rally] Timed out waiting for send_out_btn.png after tapping {join_pos}")
                    screen_tap_join = self.driver.screenshot()
                    if screen_tap_join is not None and self.ocr_engine.check_text_exists(screen_tap_join, '名片', (200, 0, 350, 100)):
                        # Rally filled before joining and tapped through to profile card; dismiss it
                        self.driver.tap(850, 25)
                        self._sleep(0.3)
                        self.driver.tap(50, 1500)
                    return False

            print(f"[Rally] No matching joinable rally found (parsed {len(analyze_rally_res)} slot(s))")
            return False
        finally:
            if navigated and not succeeded:
                self.return_to_home()

class CongratulationsTask(BaseTask):
    """When members' base is upgraded, need to collect the congratulation gift"""
    def run(self, trigger_pos=None):
        self._raise_if_killed()
        if trigger_pos is not None:
            self.driver.tap(trigger_pos[0], trigger_pos[1])
        else:
            congrats_notification_pos = self.check_exists(os.path.join(ASSETS_DIR, 'congrats_notification.png'), threshold=0.8, scan_area=(600,1300,750,1480))
            if congrats_notification_pos:
                self.driver.tap(congrats_notification_pos[0], congrats_notification_pos[1])
            else:
                return False
        
        res = self.wait_and_click(os.path.join(ASSETS_DIR, 'congrats_btn.png'), timeout=5)
        if res:
            # print('Helped alliance')
            self._notify("[+] Congratulations gift collected.")
            return True
        else:
            return False