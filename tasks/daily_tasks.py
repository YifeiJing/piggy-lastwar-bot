# -*- coding: utf-8 -*-
from datetime import datetime, timedelta
import os
import random
import re
import time
from typing import Optional

import cv2
import numpy as np
from tasks.base_task import BaseTask
import config as _config
from config import ASSETS_DIR, DUMP_DIR, MODEL_DIR
from core.gather_levels import (
    DEFAULT_GATHER_LEVELS,
    GATHER_MAX_LEVEL,
    GATHER_MIN_LEVEL,
    expand_gather_levels,
)
from core.logger import save_capture
from enum import Enum
from vision.detector import GameObjectDetector

DEFAULT_RALLY_DS_NAME = '鐵血戰車'


def get_rally_ds_name() -> str:
    """Return the configured OCR/display name for the DS rally monster."""
    raw = getattr(_config, 'RALLY_DS_NAME', DEFAULT_RALLY_DS_NAME)
    text = str(raw).strip() if raw is not None else ''
    return text or DEFAULT_RALLY_DS_NAME


class MonsterType(Enum):
    DE = 'Doom Elite'
    DS = 'DS'
    DW = 'Doom Walker'
    ZB = 'Zombie'
    UN = 'UNKNOWN'


def get_monster_display_name(monster_type, ds_name: Optional[str] = None) -> str:
    """Return the user-facing display name for a MonsterType (dynamic for DS)."""
    if monster_type is MonsterType.DS:
        override = str(ds_name).strip() if ds_name is not None else ''
        return override or get_rally_ds_name()
    if isinstance(monster_type, MonsterType):
        return monster_type.value
    return str(monster_type)

class DigType(Enum):
    Excavator = 'Excavator'
    Drone = 'Drone'
    UN = 'UNKNOWN'

class AllianceHelpTask(BaseTask):
    def run(self, trigger_pos=None):
        self._raise_if_killed()
        self.logout_detected = False
        self.logout_screen = None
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

CHAT_ALLIANCE_TAB_AREA = (200, 90, 480, 230)


class GoToChatTask(BaseTask):
    def isChatPage(self, screen=None):
        if screen is not None:
            return self.matcher.find_template(
                screen, os.path.join(ASSETS_DIR, 'send_emoji_btn.png'), threshold=0.8
            )
        return self.check_exists(os.path.join(ASSETS_DIR, 'send_emoji_btn.png'))

    def _is_alliance_chat_ready(self, screen) -> bool:
        if screen is None:
            return False
        return (
            self.matcher.find_template(
                screen,
                os.path.join(ASSETS_DIR, 'chat_alliance_selected.png'),
                threshold=0.82,
                scan_area=CHAT_ALLIANCE_TAB_AREA,
            ) is not None
            and self.matcher.find_template(
                screen, os.path.join(ASSETS_DIR, 'send_emoji_btn.png'), threshold=0.8
            ) is not None
        )

    def scrollUp(self):
        self._raise_if_killed()
        if not self.isChatPage():
            return False

        self.driver.swipe(450, 400, 450, 1200, 900)
        return True

    def _is_home_or_world(self, screen) -> bool:
        if screen is None:
            return False
        return (
            self.matcher.find_template(
                screen, os.path.join(ASSETS_DIR, 'base_btn.png'), threshold=0.82
            ) is not None
            or self.matcher.find_template(
                screen, os.path.join(ASSETS_DIR, 'world_btn.png'), threshold=0.82
            ) is not None
        )

    def run(self, open_timeout: float = 6.0, switch_timeout: float = 3.0) -> bool:
        self._raise_if_killed()
        unselected_path = os.path.join(ASSETS_DIR, 'chat_alliance_btn.png')
        go_back_path = os.path.join(ASSETS_DIR, 'go_back_btn.png')

        # 1. Check initial screen: already on Alliance chat, or already on another chat tab
        screen = self.driver.screenshot()
        if self._is_alliance_chat_ready(screen):
            return True

        switched_tab = False
        if screen is not None:
            tab_pos = self.matcher.find_template(
                screen, unselected_path, threshold=0.8, scan_area=CHAT_ALLIANCE_TAB_AREA
            )
            if tab_pos is not None:
                print("[*] Starting: Switch to alliance chat...")
                self.driver.tap(tab_pos[0], tab_pos[1])
                switched_tab = True

        # 2. Not in chat yet: verify Base/World before tapping bottom chat bar (never blind-tap)
        if not switched_tab:
            on_home = self._is_home_or_world(screen)
            if not on_home:
                for _ in range(2):
                    self._raise_if_killed()
                    if screen is None:
                        return False
                    back_pos = self.matcher.find_template(screen, go_back_path, threshold=0.8)
                    if back_pos is None:
                        return False
                    self.driver.tap(back_pos[0], back_pos[1])
                    self._sleep(0.3)
                    screen = self.driver.screenshot()
                    if self._is_alliance_chat_ready(screen):
                        return True
                    if screen is not None:
                        tab_pos = self.matcher.find_template(
                            screen, unselected_path, threshold=0.8, scan_area=CHAT_ALLIANCE_TAB_AREA
                        )
                        if tab_pos is not None:
                            print("[*] Starting: Switch to alliance chat...")
                            self.driver.tap(tab_pos[0], tab_pos[1])
                            switched_tab = True
                            break
                    if self._is_home_or_world(screen):
                        on_home = True
                        break
                if not switched_tab and not on_home:
                    return False

        # 3. On Base/World: tap chat bar and poll until Alliance tab ready or unselected tab appears
        if not switched_tab:
            chat_btn_pos = (400, 1500)
            print("[*] Starting: Go to chat...")
            self.driver.tap(chat_btn_pos[0], chat_btn_pos[1], jitter=3, sleep_time=0.3)

            open_deadline = time.monotonic() + max(0.0, float(open_timeout))
            while True:
                self._raise_if_killed()
                img = self.driver.screenshot()
                if self._is_alliance_chat_ready(img):
                    print("[+] Chat page opened.")
                    return True
                if img is not None:
                    tab_pos = self.matcher.find_template(
                        img, unselected_path, threshold=0.8, scan_area=CHAT_ALLIANCE_TAB_AREA
                    )
                    if tab_pos is not None:
                        self.driver.tap(tab_pos[0], tab_pos[1])
                        switched_tab = True
                        break
                remaining = open_deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._sleep(min(0.25, remaining))

        # 4. After tapping unselected Alliance tab, wait for highlighted tab + emoji bar
        switch_deadline = time.monotonic() + max(0.0, float(switch_timeout))
        while True:
            self._raise_if_killed()
            img = self.driver.screenshot()
            if self._is_alliance_chat_ready(img):
                print("[+] Chat page opened.")
                return True
            remaining = switch_deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._sleep(min(0.25, remaining))

class SendChatFlowerTask(BaseTask):
    def run(self):
        self._raise_if_killed()
        self.logout_detected = False
        self.logout_screen = None
        go_to_chat_task = GoToChatTask(self.driver)
        if hasattr(go_to_chat_task, 'set_kill_event'):
            go_to_chat_task.set_kill_event(getattr(self, '_kill_event', None))

        navigated = True
        succeeded = False
        try:
            if not go_to_chat_task.run():
                return False
            if self.wait_and_click(os.path.join(ASSETS_DIR, 'send_emoji_btn.png'), timeout=1):
                self._sleep(0.5)
                if self.wait_and_click(os.path.join(ASSETS_DIR, 'send_flower_emoji.png'), timeout=1):
                    self._sleep(0.5)
                    if self.wait_and_click(os.path.join(ASSETS_DIR, 'send_msg_btn.png'), timeout=1):
                        self._sleep(0.5)
                        print("[+] Flower sent successfully.")
                        if not self.wait_and_click(os.path.join(ASSETS_DIR, 'go_back_btn.png'), timeout=1):
                            self.return_to_home()
                        succeeded = True
                        return True
            return False
        finally:
            if navigated and not succeeded and not self.logout_detected:
                self.return_to_home()

# Minimum patch/template grayscale brightness ratio required to treat a HUD
# anchor button (base_btn/world_btn/shop_btn) as unobstructed. Semi-transparent
# modal scrims preserve TM_CCOEFF_NORMED (>0.98) while dimming HUD buttons to
# ~0.35-0.40 of template brightness.
UNOBSTRUCTED_HUD_MIN_BRIGHTNESS_RATIO = 0.65


def _find_unobstructed_template(
    matcher,
    screen,
    template_path: str,
    threshold: float = 0.82,
    scan_area=None,
):
    """Match a HUD template while rejecting matches dimmed behind modal scrims."""
    kwargs = {
        'threshold': threshold,
        'min_brightness_ratio': UNOBSTRUCTED_HUD_MIN_BRIGHTNESS_RATIO,
    }
    if scan_area is not None:
        kwargs['scan_area'] = scan_area
    try:
        return matcher.find_template(screen, template_path, **kwargs)
    except TypeError:
        if scan_area is not None:
            return matcher.find_template(screen, template_path, threshold=threshold, scan_area=scan_area)
        return matcher.find_template(screen, template_path, threshold=threshold)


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

        pos_conflict_cancel = self.matcher.find_template(
            screen, os.path.join(ASSETS_DIR, 'gather_conflict_cancel_btn.png'),
            threshold=0.80, scan_area=GATHER_CONFLICT_CANCEL_AREA,
        )
        if pos_conflict_cancel:
            print("[*] Starting: Exit stuck state... [gather_conflict]")
            self.driver.tap(pos_conflict_cancel[0], pos_conflict_cancel[1])
            return True

        # Modal close buttons MUST be checked BEFORE base_btn/world_btn because
        # TM_CCOEFF_NORMED still matches dimmed background HUD buttons (>0.90)
        # through semi-transparent modal scrims.
        close_btn_pos = self.matcher.find_template(
            screen, os.path.join(ASSETS_DIR, 'dig_result_page_close_btn.png'),
            threshold=0.8, scan_area=(787, 144, 882, 248)
        )
        if close_btn_pos:
            print("[*] Starting: Exit stuck state... [dig_result]")
            self.driver.tap(close_btn_pos[0], close_btn_pos[1])
            return True

        general_close_pos = self.matcher.find_template(
            screen, os.path.join(ASSETS_DIR, 'general_close_btn.png'),
            threshold=0.8, scan_area=(776, 252, 874, 354)
        )
        if general_close_pos:
            print("[*] Starting: Exit stuck state... [share_location]")
            self.driver.tap(general_close_pos[0], general_close_pos[1])
            return True

        lucky_exit_pos = self.matcher.find_template(
            screen, os.path.join(ASSETS_DIR, 'lucky_gift_list_exit.jpg'),
            threshold=0.8, scan_area=(775, 135, 885, 245),
        )
        if lucky_exit_pos:
            print("[*] Starting: Exit stuck state... [lucky_gift_list]")
            self.driver.tap(lucky_exit_pos[0], lucky_exit_pos[1])
            return True

        # Healthy home/world screen check BEFORE running expensive OCR checks.
        # Reject dimmed matches behind semi-transparent modal scrims so unexpected
        # dialogs (e.g. disconnect/maintenance modals) trigger stuck recovery.
        if (
            _find_unobstructed_template(self.matcher, screen, os.path.join(ASSETS_DIR, 'base_btn.png'), threshold=0.82)
            is not None
            or _find_unobstructed_template(self.matcher, screen, os.path.join(ASSETS_DIR, 'world_btn.png'), threshold=0.82)
            is not None
        ):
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
        pos_shop = _find_unobstructed_template(self.matcher, screen, os.path.join(ASSETS_DIR, 'shop_btn.png'))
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
            _find_unobstructed_template(self.matcher, img, os.path.join(ASSETS_DIR, 'world_btn.png')) is not None
            or _find_unobstructed_template(self.matcher, img, os.path.join(ASSETS_DIR, 'base_btn.png')) is not None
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

DIG_RESULT_SCAN_AREA = (140, 380, 760, 600)
DIG_PRE_TAP_DEFAULT_POS = (449, 701)
DIG_PRE_TAP_JITTER = 4
DIG_PRE_TAP_HOLD_RANGE = (0.035, 0.045)
DIG_PRE_TAP_GAP_RANGE = (0.025, 0.055)
DIG_GIFT_MATCH_THRESHOLD = 0.78
DIG_WAIT_MAX_TIMEOUT = 1800.0  # 30-minute hard cap while countdown remains readable
DIG_COUNTDOWN_STAGNANT_TIMEOUT = 60.0  # abort if an active countdown stops decreasing for 60s
DIG_COUNTDOWN_PROGRESS_MIN_DROP = 5  # net drop (seconds) to confirm progress (filters 1-2s OCR jitter)
DIG_COUNTDOWN_JUMP_UP_THRESHOLD = 15  # upward jump (seconds) treated as squad recall/re-estimation
DIG_COUNTDOWN_MAX_JUMP_RESETS = 5  # cap jump-up resets so oscillating OCR cannot loop forever
DIG_CHECK_POLL_INTERVAL = 0.045
DIG_CHECK_HOLD_RANGE = (0.048, 0.058)
DIG_SHARE_FRAME_TEMPLATES = ('dig_excavator_share_frame.png', 'dig_drone_share_frame.png')
DIG_SELECT_TITLE_SCAN_AREA = (300, 500, 600, 1050)
DIG_SELECT_ICON_SCAN_AREA = (170, 550, 300, 1150)
DIG_SELECT_OCR_KEYWORDS = ('挖掘', '寶藏', '宝藏', '試飛', '试飞', '故障', '無人機', '无人机')
CHAT_SHARE_SCAN_AREA = (120, 210, 880, 1440)


def _poll_and_click_any(
    task,
    template_paths,
    timeout: float = 1.0,
    interval: float = 0.1,
    threshold: float = 0.8,
    scan_area=CHAT_SHARE_SCAN_AREA,
) -> bool:
    """Poll fresh screenshots up to timeout and tap the first matching template."""
    task._raise_if_killed()
    if not template_paths:
        return False
    if len(template_paths) == 1:
        try:
            return task.wait_and_click(
                template_paths[0],
                timeout=timeout,
                interval=interval,
                scan_area=scan_area,
                threshold=threshold,
            )
        except TypeError:
            try:
                return task.wait_and_click(
                    template_paths[0],
                    timeout=timeout,
                    interval=interval,
                    scan_area=scan_area,
                )
            except TypeError:
                return task.wait_and_click(
                    template_paths[0],
                    timeout=timeout,
                    interval=interval,
                )

    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        task._raise_if_killed()
        img = task.driver.screenshot()
        if img is not None:
            for path in template_paths:
                pos = task.matcher.find_template(
                    img, path, threshold=threshold, scan_area=scan_area
                )
                if pos is not None:
                    task.driver.tap(pos[0], pos[1], jitter=3, sleep_time=0.2)
                    return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        task._sleep(min(interval, remaining))


def _open_alliance_chat_with_recovery(task, open_chat_task, deadline) -> bool:
    """Ensure Alliance Chat is open, backing out of blocking screens up to 4 attempts."""
    for _ in range(4):
        task._raise_if_killed()
        if deadline is not None and time.monotonic() >= deadline:
            return False
        if open_chat_task.run():
            return True
        screen = task.driver.screenshot()
        if screen is not None:
            pos = task.matcher.find_template(
                screen, os.path.join(ASSETS_DIR, 'go_back_btn.png'), threshold=0.8
            )
            if pos is not None:
                task.driver.tap(pos[0], pos[1])
        remaining = (deadline - time.monotonic()) if deadline is not None else 0.3
        if remaining <= 0:
            return False
        task._sleep(min(0.3, remaining))
    return False


def _search_chat_for_share_frame(
    task,
    open_chat_task,
    template_paths,
    max_scrolls: int = 20,
    deadline=None,
    scan_area=CHAT_SHARE_SCAN_AREA,
    max_banner_dismisses: int = 10,
) -> bool:
    """Check current chat page and scroll up to max_scrolls times to find and tap a share card."""
    notif_close_path = os.path.join(ASSETS_DIR, 'notification_close_btn.jpg')
    scrolls_done = 0
    banner_dismisses = 0
    while True:
        task._raise_if_killed()
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            poll_timeout = min(1.0, remaining)
        else:
            poll_timeout = 1.0

        if _poll_and_click_any(
            task, template_paths, timeout=poll_timeout, interval=0.1, scan_area=scan_area
        ):
            return True

        if banner_dismisses < max_banner_dismisses:
            if deadline is not None:
                close_timeout = min(0.5, deadline - time.monotonic())
                if close_timeout <= 0:
                    return False
            else:
                close_timeout = 0.5

            if task.wait_and_click(notif_close_path, timeout=close_timeout):
                banner_dismisses += 1
                continue

        if scrolls_done >= max_scrolls:
            return False

        if not open_chat_task.scrollUp():
            return False
        scrolls_done += 1


class DigTask(BaseTask):
    """Digging task"""
    def __init__(self, driver, dig_strategy='check_and_tap', kill_event=None):
        super().__init__(driver, kill_event=kill_event)
        self.last_capture_id = None
        self.dig_strategy = dig_strategy
        self.capture_dump_dir = DUMP_DIR
        self.dig_site_present = False
        self.dispatched_squad = None
        self._pre_tap_result_img = None
        self._last_gift_pos = None
        self._last_counter_snap_ts = None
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

    def navigate_to_dig_location(
        self,
        max_nav_attempts: int = 3,
        timeout: float = 90.0,
        load_timeout: float = 6.0,
    ) -> bool:
        """
        Navigate to the dig location by fast-matching the share card right after
        tapping the notification, falling back to Alliance Chat scroll search.
        """
        self._raise_if_killed()
        deadline = time.monotonic() + timeout
        dig_share_paths = [os.path.join(ASSETS_DIR, f) for f in DIG_SHARE_FRAME_TEMPLATES]

        def _wait_for_dig_object_loaded() -> bool:
            load_deadline = min(deadline, time.monotonic() + load_timeout)
            while True:
                self._raise_if_killed()
                self._sleep(0.5)
                img = self.driver.screenshot()
                if img is not None and self.determine_dig_type(img) != DigType.UN:
                    return True
                if time.monotonic() >= load_deadline:
                    return False

        # Step 1 (Fast 1s match right after tapping notification)
        share_frame_tapped = False
        remaining = deadline - time.monotonic()
        if remaining > 0 and _poll_and_click_any(
            self,
            dig_share_paths,
            timeout=min(1.0, remaining),
            interval=0.1,
            scan_area=CHAT_SHARE_SCAN_AREA,
        ):
            share_frame_tapped = True
            if _wait_for_dig_object_loaded():
                self._notify('[Dig task] Navigated to the dig location')
                return True

        # Step 2 (Fallback: open Alliance Chat and search history)
        open_chat_task = GoToChatTask(self.driver)
        if hasattr(open_chat_task, 'set_kill_event'):
            open_chat_task.set_kill_event(getattr(self, '_kill_event', None))

        for _ in range(max_nav_attempts):
            self._raise_if_killed()
            if time.monotonic() >= deadline:
                break

            if not _open_alliance_chat_with_recovery(self, open_chat_task, deadline):
                if share_frame_tapped:
                    self._notify(
                        '[Dig Task] Navigated via share frame, but no excavator/drone detected '
                        '(already finished/expired?)'
                    )
                else:
                    self._notify('[Dig Task] Could not open chat page')
                self.gather_captures()
                return False

            if _search_chat_for_share_frame(
                self,
                open_chat_task,
                dig_share_paths,
                max_scrolls=20,
                deadline=deadline,
                scan_area=CHAT_SHARE_SCAN_AREA,
            ):
                share_frame_tapped = True
                if _wait_for_dig_object_loaded():
                    self._notify('[Dig task] Navigated to the dig location')
                    return True

        # Clean up chat screen if still open before returning failure
        self.wait_and_click(os.path.join(ASSETS_DIR, 'go_back_btn.png'), timeout=1)
        if share_frame_tapped:
            self._notify(
                '[Dig Task] Navigated via share frame, but no excavator/drone detected '
                '(already finished/expired?)'
            )
        else:
            self._notify('[Dig Task] failed to find location share frame')
        self.gather_captures()
        return False

    def _dispatch_dig_with_preemption(
        self,
        send_out_path: str,
        deadline: float,
        preempt_tiers,
    ) -> bool:
        """Open-Dispatch preemption flow for DigTask when no squad is IDLE.

        Inspects priority-ordered tiers (e.g. [normal_gather_squads, alliance_gather_squads]):
        1. If any squad shows IDLE on Dispatch, dispatch it immediately.
        2. Otherwise, for the first non-empty tier, tap each candidate squad, OCR its
           march time from DISPATCH_TIME_OCR_AREA, and dispatch the one with the
           shortest march time.
        """
        idle_path = os.path.join(ASSETS_DIR, 'squad_idle_zz.png')
        busy_path = os.path.join(ASSETS_DIR, 'squad_busy_arrow.png')

        # Wait briefly for Dispatch screen (send_out_btn or squad badges),
        # allowing a short settle window for idle/busy badges to render after send_out_btn.
        disp = None
        wait_end = min(deadline, time.monotonic() + 4.0)
        badge_settle_end = None
        while True:
            self._raise_if_killed()
            scr = self.driver.screenshot()
            if scr is not None:
                has_badge = (
                    self.matcher.find_template(
                        scr, idle_path, threshold=0.78, scan_area=DISPATCH_BADGES_AREA
                    ) is not None
                    or self.matcher.find_template(
                        scr, busy_path, threshold=0.78, scan_area=DISPATCH_BADGES_AREA
                    ) is not None
                )
                if has_badge:
                    disp = scr
                    break
                if self.matcher.find_template(scr, send_out_path, threshold=0.80) is not None:
                    disp = scr
                    if badge_settle_end is None:
                        badge_settle_end = min(wait_end, time.monotonic() + 0.6)
                    if time.monotonic() >= badge_settle_end:
                        break
            rem = wait_end - time.monotonic()
            if badge_settle_end is not None:
                rem = min(rem, badge_settle_end - time.monotonic())
            if rem <= 0:
                if disp is not None:
                    break
                return False
            self._sleep(min(0.2, rem))

        # 1. Opportunistic check: if any squad just became IDLE, use it immediately
        for sid in (1, 2, 3, 4):
            sx1, sq_cx = DISPATCH_SQUAD_SLOTS[sid]
            badge_roi = (sx1 - 6, 1388, sx1 + 56, 1452)
            is_idle = self.matcher.find_template(disp, idle_path, threshold=0.78, scan_area=badge_roi) is not None
            is_busy = self.matcher.find_template(disp, busy_path, threshold=0.78, scan_area=badge_roi) is not None
            if is_idle and not is_busy:
                self.driver.tap(sq_cx, 1445, jitter=2, sleep_time=0.2)
                self._sleep(0.3)
                if self.wait_and_click(send_out_path, timeout=min(3.0, max(0.5, deadline - time.monotonic()))):
                    self.dispatched_squad = sid
                    print(f"[Dig Task] Dispatched newly-idle Squad {sid}")
                    return True
                break

        # 2. Priority-ordered preemption tiers: normal gather first, then alliance_gather
        for tier_idx, raw_tier in enumerate(preempt_tiers or ()):
            candidates = []
            for sid in (raw_tier or ()):
                if sid in DISPATCH_SQUAD_SLOTS and sid not in candidates:
                    candidates.append(sid)
            if not candidates:
                continue

            march_times = {}
            last_tapped_sid = None
            for sid in candidates:
                self._raise_if_killed()
                if time.monotonic() >= deadline:
                    return False
                _, sq_cx = DISPATCH_SQUAD_SLOTS[sid]
                self.driver.tap(sq_cx, 1445, jitter=2, sleep_time=0.2)
                self._sleep(0.35)
                last_tapped_sid = sid
                after = self.driver.screenshot()
                if after is None:
                    continue
                txts = self.ocr_engine.extract_texts(after, DISPATCH_TIME_OCR_AREA)
                m_sec = extract_dispatch_march_seconds(txts)
                march_times[sid] = m_sec
                print(
                    f"[Dig Task] Inspecting tier-{tier_idx + 1} Squad {sid}: "
                    f"march={m_sec}s (OCR={txts})"
                )

            valid_candidates = [
                (m_sec, idx, sid)
                for idx, sid in enumerate(candidates)
                if (m_sec := march_times.get(sid)) is not None
            ]
            if valid_candidates:
                best_march, _, best_sid = min(valid_candidates)
            else:
                best_march = None
                best_sid = candidates[0]
                print(
                    f"[Dig Task] Warning: could not OCR march time for tier-{tier_idx + 1} "
                    f"squads {candidates} — falling back to Squad {best_sid}"
                )

            if best_sid != last_tapped_sid:
                _, sq_cx = DISPATCH_SQUAD_SLOTS[best_sid]
                self.driver.tap(sq_cx, 1445, jitter=2, sleep_time=0.2)
                self._sleep(0.35)

            if self.wait_and_click(send_out_path, timeout=min(3.0, max(0.5, deadline - time.monotonic()))):
                self.dispatched_squad = best_sid
                march_note = f' (march {best_march}s)' if best_march is not None else ''
                self._notify(f'[Dig Task] Redirected Squad {best_sid} to dig{march_note}')
                return True

        return False

    def go_to_dig(
        self,
        max_attempts: int = 3,
        timeout: float = 45.0,
        detect_timeout: float = 6.0,
        has_idle_squad: bool = True,
        preempt_tiers=None,
    ) -> bool:
        """
        This function is expected to call after navigation to the excavator
        """
        self.dig_site_present = False
        self.dispatched_squad = None
        deadline = time.monotonic() + timeout
        share_btn_path = os.path.join(ASSETS_DIR, 'share_btn.png')

        for attempt in range(max_attempts):
            self._raise_if_killed()
            if time.monotonic() >= deadline:
                break

            detect_deadline = min(deadline, time.monotonic() + max(0.0, float(detect_timeout)))
            dig_type = DigType.UN
            center = None
            last_img = None

            while True:
                self._raise_if_killed()
                img = self.driver.screenshot()
                if img is not None:
                    last_img = img
                    dig_type, center = self._detect_dig_object(img)
                    if dig_type != DigType.UN:
                        break
                    if self.matcher.find_template(img, share_btn_path) is not None:
                        self.dig_site_present = False
                        self._notify('[Dig Task] Already collected for this task')
                        return False

                remaining = detect_deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._sleep(min(0.5, remaining))

            if dig_type == DigType.UN:
                self.dig_site_present = False
                self._notify('[Dig Task] No dig object found in go_to_dig')
                if last_img is not None:
                    self._image_notify('Failed screen', last_img)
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
                    if self._handle_target_select_popup(img, allow_ocr_fallback=True):
                        self._sleep(0.3)
                        continue
                self._sleep(0.3)

            if dig_btn_pos is None:
                self._notify(f'[Dig Task] Stuck at sending out squad... (attempt {attempt + 1}/{max_attempts})')
                fail_img = self.driver.screenshot()
                if fail_img is not None:
                    self._image_notify('Failed screen', fail_img)
                continue

            self.driver.tap(dig_btn_pos[0], dig_btn_pos[1])

            # Send the squad out; if the first dig_btn/fix_btn tap was swallowed
            # (button still visible), re-tap once in-place without re-entering
            # the outer YOLO loop. If no squad is available, stay at the dig site.
            send_out_path = os.path.join(ASSETS_DIR, 'send_out_btn.png')
            use_preempt = (not has_idle_squad) and bool(preempt_tiers)
            if use_preempt:
                sent_out = self._dispatch_dig_with_preemption(send_out_path, deadline, preempt_tiers)
                if not sent_out and time.monotonic() < deadline:
                    retry_screen = self.driver.screenshot()
                    retry_btn_pos = (
                        self.matcher.find_template(
                            retry_screen, btn_template, threshold=0.85, scan_area=(200, 800, 700, 1500)
                        )
                        if retry_screen is not None
                        else None
                    )
                    if retry_btn_pos is not None:
                        print('[Dig Task] dig/fix button still visible after tap — retrying once in-place')
                        self.driver.tap(retry_btn_pos[0], retry_btn_pos[1])
                        sent_out = self._dispatch_dig_with_preemption(send_out_path, deadline, preempt_tiers)
            else:
                first_wait = min(1.5, max(0.0, deadline - time.monotonic()))
                sent_out = self.wait_and_click(send_out_path, timeout=first_wait)
                if not sent_out:
                    rem_after_first = max(0.0, deadline - time.monotonic())
                    if rem_after_first > 0:
                        retry_screen = self.driver.screenshot()
                        retry_btn_pos = (
                            self.matcher.find_template(
                                retry_screen, btn_template, threshold=0.85, scan_area=(200, 800, 700, 1500)
                            )
                            if retry_screen is not None
                            else None
                        )
                        gift_already_up = (
                            retry_btn_pos is None
                            and retry_screen is not None
                            and self.matcher.find_template(
                                retry_screen,
                                os.path.join(ASSETS_DIR, 'gift_available.png'),
                                threshold=DIG_GIFT_MATCH_THRESHOLD,
                                scan_area=(370, 600, 510, 770),
                            ) is not None
                        )
                        if retry_btn_pos is not None:
                            print('[Dig Task] dig/fix button still visible after tap — retrying once in-place')
                            self.driver.tap(retry_btn_pos[0], retry_btn_pos[1])
                        if not gift_already_up:
                            sent_out = self.wait_and_click(
                                send_out_path, timeout=min(5.5, max(0.0, deadline - time.monotonic()))
                            )
            if not sent_out:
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

    def _read_counter_seconds_from_frame(
        self,
        frame,
        gift_scan_area=(370, 600, 510, 770),
    ) -> int:
        if frame is None:
            return -1
        ocr = getattr(self, 'ocr_engine', None)
        extract = getattr(ocr, 'extract_texts', None)
        if not callable(extract):
            return -1
        lower_white = np.array([240, 240, 245])  # BGR order
        upper_white = np.array([255, 255, 255])
        frame_shape = getattr(frame, 'shape', None)
        if frame_shape is not None and len(frame_shape) >= 2:
            h, w = int(frame_shape[0]), int(frame_shape[1])
            x1 = max(0, min(w, gift_scan_area[0]))
            y1 = max(0, min(h, gift_scan_area[1]))
            x2 = max(0, min(w, gift_scan_area[2]))
            y2 = max(0, min(h, gift_scan_area[3]))
        else:
            x1 = y1 = x2 = y2 = 0
        if x2 > x1 and y2 > y1:
            roi = frame[y1:y2, x1:x2]
            mask = cv2.inRange(roi, lower_white, upper_white)
            binary_img = cv2.bitwise_not(mask)
            txts = extract(binary_img, None)
        else:
            txts = extract(frame, gift_scan_area)
        seconds = self.extract_digits_from_txts(txts)
        if len(txts) > 0 and seconds != -1:
            return seconds
        return -1

    def get_counter_seconds(self, max_wait: float = 60.0) -> int:
        gift_scan_area = (370, 600, 510, 770)
        gift_path = os.path.join(ASSETS_DIR, 'gift_available.png')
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
            self._last_counter_snap_ts = time.monotonic()

            # Check gift_available (~0.36ms) BEFORE OCR (~450-700ms) so an already-ready
            # crate skips OCR entirely and preserves the exact target coordinates.
            gift_pos = self.matcher.find_template(
                current_frame,
                gift_path,
                threshold=DIG_GIFT_MATCH_THRESHOLD,
                scan_area=gift_scan_area,
            )
            if gift_pos is not None:
                self._last_gift_pos = gift_pos
                return 0

            # Filter white timer text from overlapping player names (crop ROI first)
            seconds = self._read_counter_seconds_from_frame(current_frame, gift_scan_area)
            if seconds != -1:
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

            self._sleep(min(1.0, remaining))

    def _try_rescue_gift(self, img=None, timeout: float = 1.5) -> bool:
        """Check if gift_available.png is visible and tap it before giving up."""
        gift_scan_area = (370, 600, 510, 770)
        gift_path = os.path.join(ASSETS_DIR, 'gift_available.png')
        if img is not None:
            pos = self.matcher.find_template(
                img, gift_path, threshold=DIG_GIFT_MATCH_THRESHOLD, scan_area=gift_scan_area
            )
            if pos is not None:
                self.driver.tap(pos[0], pos[1], jitter=4, sleep_time=0.2)
                self._sleep(0.5)
                return True
        if timeout > 0 and self.wait_and_click(
            gift_path,
            timeout=timeout,
            interval=0.1,
            scan_area=gift_scan_area,
            threshold=DIG_GIFT_MATCH_THRESHOLD,
        ):
            self._sleep(0.5)
            return True
        return False

    DIG_RESULT_OCR_SCAN_AREA = (140, 250, 760, 580)
    DIG_RESULT_COLLECTED_OCR_KEYWORDS = (
        '已領取', '已领取', '只能領取', '只能领取', '恭喜獲得', '恭喜获得',
    )
    DIG_SHARE_MODAL_KEYWORDS = ('分享', 'share')
    DIG_SHARE_CLOSE_SCAN_AREA = (776, 252, 874, 354)

    def _has_dig_result(self, img, scan_area=None) -> bool:
        if img is None:
            return False
        double_path = os.path.join(ASSETS_DIR, 'dig_result_double.png')
        normal_path = os.path.join(ASSETS_DIR, 'dig_result_normal.png')
        if scan_area is None:
            return (
                self.matcher.find_template(img, double_path) is not None
                or self.matcher.find_template(img, normal_path) is not None
            )
        return (
            self.matcher.find_template(img, double_path, scan_area=scan_area) is not None
            or self.matcher.find_template(img, normal_path, scan_area=scan_area) is not None
        )

    def _has_dig_result_ocr_fallback(self, img) -> bool:
        """Fallback recognition when fast tapping after collecting opens the Share modal
        ('分享') or triggers the '已領取，每人只能領取1次獎勵' toast over '恭喜獲得'."""
        if img is None:
            return False
        ocr = getattr(self, 'ocr_engine', None)
        extract = getattr(ocr, 'extract_texts', None)
        if not callable(extract):
            return False
        try:
            texts = extract(img, scan_area=self.DIG_RESULT_OCR_SCAN_AREA) or []
        except TypeError:
            try:
                texts = extract(img, self.DIG_RESULT_OCR_SCAN_AREA) or []
            except Exception:
                return False
        except Exception:
            return False

        has_share_header = False
        share_text = ''
        for raw_txt in texts:
            txt = str(raw_txt or '').strip()
            if not txt:
                continue
            if any(kw in txt for kw in self.DIG_RESULT_COLLECTED_OCR_KEYWORDS):
                print(f"[Dig Task] Reward confirmed via OCR fallback ({txt!r})")
                return True
            lower = txt.lower()
            if any(kw in lower for kw in self.DIG_SHARE_MODAL_KEYWORDS):
                has_share_header = True
                share_text = txt

        if has_share_header:
            close_path = os.path.join(ASSETS_DIR, 'general_close_btn.png')
            if (
                self.matcher.find_template(
                    img, close_path, threshold=0.78, scan_area=self.DIG_SHARE_CLOSE_SCAN_AREA
                )
                is not None
            ):
                print(f"[Dig Task] Reward confirmed via Share modal OCR ({share_text!r})")
                return True
        return False

    def _handle_target_select_popup(
        self,
        img,
        allow_ocr_fallback: bool = True,
        fast_tap: bool = False,
    ) -> bool:
        """Dismiss the overlapping-target '您想選擇?' menu by tapping the dig option."""
        if img is None:
            return False

        title_path = os.path.join(ASSETS_DIR, 'dig_select_popup_title.png')
        title_pos = self.matcher.find_template(
            img, title_path, threshold=0.78, scan_area=DIG_SELECT_TITLE_SCAN_AREA
        )
        if title_pos is None:
            return False

        def _do_tap(x: int, y: int):
            if fast_tap:
                self._fast_tap(x, y, jitter=4)
            else:
                self.driver.tap(x, y, jitter=4, sleep_time=0.3)

        # Fast path (~1.6ms): opaque treasure map icon on the Excavator option row
        icon_path = os.path.join(ASSETS_DIR, 'dig_select_option_excavator.png')
        icon_pos = self.matcher.find_template(
            img, icon_path, threshold=0.78, scan_area=DIG_SELECT_ICON_SCAN_AREA
        )
        if icon_pos is not None:
            tap_x, tap_y = icon_pos[0] + 120, icon_pos[1]
            print(f"[Dig Task] Target selection popup detected — tapping Excavator option at ({tap_x}, {tap_y})")
            _do_tap(tap_x, tap_y)
            return True

        # OCR fallback (for Drone '試飛故障' or other wording) — disabled inside tight pre_tap loop
        img_shape = getattr(img, 'shape', None)
        img_h = int(img_shape[0]) if img_shape and len(img_shape) >= 2 else 1600
        img_w = int(img_shape[1]) if img_shape and len(img_shape) >= 2 else 900
        if allow_ocr_fallback and getattr(self, 'ocr_engine', None) is not None and img_shape is not None:
            y1 = max(0, min(img_h - 1, int(title_pos[1]) + 20))
            y2 = max(y1 + 1, min(img_h, int(title_pos[1]) + 380))
            x1 = max(0, min(img_w - 1, 170))
            x2 = max(x1 + 1, min(img_w, 730))
            crop = img[y1:y2, x1:x2]
            if getattr(crop, 'size', 0) > 0:
                find_any = getattr(self.ocr_engine, 'find_any_keyword_center', None)
                if callable(find_any):
                    try:
                        center = find_any(crop, DIG_SELECT_OCR_KEYWORDS, case_sensitive=True)
                    except TypeError:
                        center = find_any(crop, DIG_SELECT_OCR_KEYWORDS)
                    if center is not None and len(center) == 2:
                        tap_x = x1 + int(center[0])
                        tap_y = y1 + int(center[1])
                        print(
                            f"[Dig Task] Target selection popup detected — OCR matched "
                            f"at ({tap_x}, {tap_y})"
                        )
                        _do_tap(tap_x, tap_y)
                        return True
                else:
                    for kw in DIG_SELECT_OCR_KEYWORDS:
                        box = self.ocr_engine.get_text_position(crop, kw)
                        if box is not None and len(box) == 4:
                            tap_x = x1 + int((box[0] + box[2]) // 2)
                            tap_y = y1 + int((box[1] + box[3]) // 2)
                            print(
                                f"[Dig Task] Target selection popup detected — OCR matched '{kw}' "
                                f"at ({tap_x}, {tap_y})"
                            )
                            _do_tap(tap_x, tap_y)
                            return True

        # Last-resort fast fallback (e.g. Drone inside 0.3s pre_tap window):
        # save capture for future template tuning and tap Row 1 directly below title.
        try:
            save_capture(img, 'dig_select_unknown', self.capture_dump_dir)
        except Exception:
            pass
        tap_x = int(title_pos[0])
        tap_y = min(img_h - 1, int(title_pos[1]) + 78)
        print(
            f"[Dig Task] Target selection popup detected (unmatched icon) — "
            f"tapping Row 1 at ({tap_x}, {tap_y})"
        )
        _do_tap(tap_x, tap_y)
        return True

    def _fast_tap(self, x: int, y: int, jitter: int = DIG_PRE_TAP_JITTER, hold_range=None):
        rng = hold_range if hold_range is not None else DIG_PRE_TAP_HOLD_RANGE
        try:
            return self.driver.tap(
                x, y, jitter=jitter, sleep_time=0,
                hold_time=random.uniform(*rng),
            )
        except TypeError:
            return self.driver.tap(x, y, jitter=jitter, sleep_time=0)

    def wait_and_collect_gift(
        self,
        timeout: float = 300.0,
        pre_tap_lead: float = 1.5,
        pre_tap_duration: float = 4.0,
        max_countdown_timeout: float = DIG_WAIT_MAX_TIMEOUT,
        stagnant_timeout: float = DIG_COUNTDOWN_STAGNANT_TIMEOUT,
    ) -> bool:
        self._raise_if_killed()
        self._pre_tap_result_img = None
        self._last_gift_pos = None
        self._notify("[Dig Task] Waiting for gift to be available")
        gift_scan_area = (370, 600, 510, 770)
        gift_path = os.path.join(ASSETS_DIR, 'gift_available.png')
        start_ts = time.monotonic()
        deadline = start_ts + timeout
        hard_deadline = start_ts + max(timeout, max_countdown_timeout)

        if self.dig_strategy == 'pre_tap':
            prev_seconds = None
            prev_snap_ts = None
            window_start_ts = None
            window_start_seconds = None
            countdown_started_ticking = False
            jump_resets = 0
            while True:
                self._raise_if_killed()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self._try_rescue_gift(timeout=1.0):
                        return True
                    self._notify('[Dig Task] Timed out waiting for gift (pre_tap)')
                    return False

                self._last_counter_snap_ts = None
                self._last_gift_pos = None
                seconds = self.get_counter_seconds(max_wait=min(60.0, remaining))
                if seconds == -1:
                    if self._try_rescue_gift(timeout=1.0):
                        return True
                    return False

                snap_ts = getattr(self, '_last_counter_snap_ts', None)
                now_read = snap_ts if snap_ts is not None else time.monotonic()

                # Guard against single-frame OCR misreads (e.g. '18' read as '1' after '22')
                if (
                    0 < seconds <= 5
                    and prev_seconds is not None
                    and prev_snap_ts is not None
                ):
                    dt = max(0.0, now_read - prev_snap_ts)
                    if prev_seconds - seconds > max(10.0, dt * 2.5 + 4.0):
                        print(
                            f"[Dig Task] Suspicious OCR countdown drop "
                            f"({prev_seconds}s -> {seconds}s in {dt:.1f}s) — re-verifying"
                        )
                        confirm_remaining = deadline - time.monotonic()
                        if confirm_remaining > 0:
                            self._last_counter_snap_ts = None
                            self._last_gift_pos = None
                            confirm = self.get_counter_seconds(
                                max_wait=min(3.0, confirm_remaining)
                            )
                            if confirm != -1:
                                seconds = confirm
                                snap_ts = getattr(self, '_last_counter_snap_ts', None)
                                now_read = snap_ts if snap_ts is not None else time.monotonic()

                if seconds <= 5:
                    elapsed = max(0.0, time.monotonic() - snap_ts) if snap_ts is not None else 0.0
                    wait_before_tap = max(0.0, (seconds - pre_tap_lead) - elapsed)
                    gift_early_pos = getattr(self, '_last_gift_pos', None) if seconds == 0 else None
                    self._last_gift_pos = None
                    if gift_early_pos is not None:
                        wait_before_tap = 0.0
                    wait_start = time.monotonic()
                    if wait_before_tap > 0:
                        wait_end = wait_start + wait_before_tap
                        while True:
                            self._raise_if_killed()
                            now_wait = time.monotonic()
                            rem_wait = wait_end - now_wait
                            if rem_wait <= 0:
                                break
                            t_poll = now_wait
                            poll_img = self.driver.screenshot()
                            if poll_img is not None:
                                pos = self.matcher.find_template(
                                    poll_img,
                                    gift_path,
                                    threshold=DIG_GIFT_MATCH_THRESHOLD,
                                    scan_area=gift_scan_area,
                                )
                                if pos is not None:
                                    gift_early_pos = pos
                                    print(
                                        f"[Dig Task] gift_available appeared early during pre-tap wait "
                                        f"at {pos} ({rem_wait:.2f}s ahead)"
                                    )
                                    break
                            poll_sleep = min(0.05, rem_wait) - (time.monotonic() - t_poll)
                            if poll_sleep > 0:
                                self._sleep(poll_sleep)
                    actual_waited = max(0.0, time.monotonic() - wait_start)
                    time_to_zero = (
                        0.0
                        if gift_early_pos is not None
                        else max(0.0, seconds - elapsed - actual_waited)
                    )
                    self._notify(
                        f"[!] Pre-tapping for {pre_tap_duration:.1f}s "
                        f"(lead {pre_tap_lead:.1f}s before gift is ready)."
                    )
                    tap_x, tap_y = gift_early_pos if gift_early_pos is not None else DIG_PRE_TAP_DEFAULT_POS
                    tap_start = time.monotonic()
                    tap_end = tap_start + pre_tap_duration
                    check_result_after = tap_start + max(0.0, time_to_zero - 0.5)
                    tap_count = 0
                    check_count = 0
                    early_stop = False
                    while True:
                        self._raise_if_killed()
                        self._fast_tap(tap_x, tap_y, jitter=DIG_PRE_TAP_JITTER)
                        tap_count += 1
                        now_tap = time.monotonic()
                        left = tap_end - now_tap
                        if left <= 0:
                            break
                        gap = min(random.uniform(*DIG_PRE_TAP_GAP_RANGE), left)
                        if now_tap >= check_result_after:
                            t_chk = time.monotonic()
                            chk_img = self.driver.screenshot()
                            check_count += 1
                            if self._has_dig_result(chk_img, scan_area=DIG_RESULT_SCAN_AREA):
                                self._pre_tap_result_img = chk_img
                                early_stop = True
                                print("[Dig Task] Reward popup detected during pre-tap — stopping burst early")
                                break
                            self._handle_target_select_popup(
                                chk_img, allow_ocr_fallback=False, fast_tap=True
                            )
                            gap = max(0.0, gap - (time.monotonic() - t_chk))
                        if gap > 0:
                            self._sleep(gap)
                    print(
                        f"[Dig Task] pre_tap burst finished: taps={tap_count}, "
                        f"checks={check_count}, duration={time.monotonic() - tap_start:.2f}s, "
                        f"early_stop={early_stop}"
                    )
                    return True

                # Countdown is readable — extend deadline by max(5.0, seconds + 5.0)
                # (never shrinking on transient low OCR misreads), capped at 30 minutes.
                now_ext = time.monotonic()
                if now_ext < hard_deadline:
                    extend_by = max(5.0, float(seconds) + 5.0)
                    deadline = max(deadline, min(hard_deadline, now_ext + extend_by))

                # Stagnation guard: only engages after the countdown has actually started
                # ticking down (net drop >= 5s) so marching squads waiting at an unstarted
                # excavator are never falsely aborted.
                if window_start_seconds is None:
                    window_start_seconds = seconds
                    window_start_ts = now_read
                elif seconds <= window_start_seconds - DIG_COUNTDOWN_PROGRESS_MIN_DROP:
                    countdown_started_ticking = True
                    window_start_seconds = seconds
                    window_start_ts = now_read
                elif (
                    seconds >= window_start_seconds + DIG_COUNTDOWN_JUMP_UP_THRESHOLD
                    and jump_resets < DIG_COUNTDOWN_MAX_JUMP_RESETS
                ):
                    jump_resets += 1
                    window_start_seconds = seconds
                    window_start_ts = now_read
                elif (
                    countdown_started_ticking
                    and stagnant_timeout > 0
                    and (now_read - window_start_ts) >= stagnant_timeout
                ):
                    if self._try_rescue_gift(timeout=1.0):
                        return True
                    self._notify(
                        f"[Dig Task] Countdown stagnant at {seconds}s for "
                        f"{int(now_read - window_start_ts)}s (pre_tap)"
                    )
                    return False

                prev_seconds = seconds
                prev_snap_ts = now_read
                elapsed = max(0.0, time.monotonic() - snap_ts) if snap_ts is not None else 0.0
                effective_seconds = max(0.0, seconds - elapsed)
                rem_after = max(0.0, deadline - time.monotonic())
                wait_step = min(4.0, max(0.5, effective_seconds - 5.0), rem_after)
                if wait_step > 0:
                    self._sleep(wait_step)
        else:
            share_btn_path = os.path.join(ASSETS_DIR, 'share_btn.png')
            poll_start = time.monotonic()
            last_share_check_ts = poll_start
            # First YOLO deadlock check at +5s (fast wrong-screen exit), then every 30s.
            next_yolo_check_ts = poll_start + 5.0
            yolo_un_first_ts = None
            last_ext_secs = None
            last_ext_ts = None
            ext_jump_resets = 0
            stagnant_notified = False

            def _maybe_extend_deadline_from_countdown(frame) -> bool:
                nonlocal deadline, last_ext_secs, last_ext_ts, ext_jump_resets, stagnant_notified
                now_ext = time.monotonic()
                if now_ext >= hard_deadline:
                    return False
                if frame is None:
                    frame = self.driver.screenshot()
                if frame is None:
                    return False
                secs = self._read_counter_seconds_from_frame(frame, gift_scan_area)
                if secs < 0:
                    return False

                if last_ext_secs is None:
                    last_ext_secs = secs
                    last_ext_ts = now_ext
                elif secs <= last_ext_secs - DIG_COUNTDOWN_PROGRESS_MIN_DROP:
                    last_ext_secs = secs
                    last_ext_ts = now_ext
                elif (
                    secs >= last_ext_secs + DIG_COUNTDOWN_JUMP_UP_THRESHOLD
                    and ext_jump_resets < DIG_COUNTDOWN_MAX_JUMP_RESETS
                ):
                    ext_jump_resets += 1
                    last_ext_secs = secs
                    last_ext_ts = now_ext
                elif stagnant_timeout > 0 and (now_ext - last_ext_ts) >= stagnant_timeout:
                    stagnant_notified = True
                    self._notify(
                        f"[Dig Task] Countdown stagnant at {secs}s for "
                        f"{int(now_ext - last_ext_ts)}s (check_and_tap)"
                    )
                    return False

                extend_by = max(5.0, float(secs) + 5.0)
                deadline = min(hard_deadline, now_ext + extend_by)
                return deadline > now_ext

            while True:
                self._raise_if_killed()
                now = time.monotonic()
                remaining = deadline - now
                if remaining <= 0:
                    if _maybe_extend_deadline_from_countdown(None):
                        continue
                    if not stagnant_notified:
                        self._notify('[Dig Task] Timed out waiting for gift (check_and_tap)')
                    return False

                t_iter = now
                img = self.driver.screenshot()
                if img is None:
                    rem_after = deadline - time.monotonic()
                    if rem_after <= 0:
                        self._notify('[Dig Task] Timed out waiting for gift (check_and_tap)')
                        return False
                    self._sleep(min(DIG_CHECK_POLL_INTERVAL, rem_after))
                    continue

                pos = self.matcher.find_template(
                    img, gift_path, threshold=DIG_GIFT_MATCH_THRESHOLD, scan_area=gift_scan_area
                )
                if pos is not None:
                    yolo_un_first_ts = None
                    print(
                        f"[Dig Task] check_and_tap spotted gift_available at {pos} "
                        f"(+{max(0.0, time.monotonic() - poll_start):.2f}s)"
                    )
                    tapped = self._fast_tap(
                        pos[0], pos[1], jitter=DIG_PRE_TAP_JITTER, hold_range=DIG_CHECK_HOLD_RANGE
                    )
                    if tapped is False:
                        print("[Dig Task] check_and_tap tap returned False — retrying")
                        rem_after = deadline - time.monotonic()
                        if rem_after > 0:
                            self._sleep(min(DIG_CHECK_POLL_INTERVAL, rem_after))
                        continue

                    self._sleep(0.28)
                    post_img = self.driver.screenshot()
                    if self._handle_target_select_popup(post_img, allow_ocr_fallback=True):
                        self._sleep(0.3)
                        return True
                    if post_img is not None and (
                        self._has_dig_result(post_img, scan_area=DIG_RESULT_SCAN_AREA)
                        or self.matcher.find_template(
                            post_img, share_btn_path, scan_area=gift_scan_area
                        ) is not None
                    ):
                        self._sleep(0.2)
                        return True
                    if post_img is not None:
                        still_pos = self.matcher.find_template(
                            post_img,
                            gift_path,
                            threshold=DIG_GIFT_MATCH_THRESHOLD,
                            scan_area=gift_scan_area,
                        )
                        if still_pos is not None:
                            print(
                                f"[Dig Task] check_and_tap gift_available still visible at {still_pos} "
                                f"— sending backup tap"
                            )
                            self._fast_tap(
                                still_pos[0],
                                still_pos[1],
                                jitter=DIG_PRE_TAP_JITTER,
                                hold_range=DIG_CHECK_HOLD_RANGE,
                            )
                            self._sleep(0.25)
                            return True
                    self._sleep(0.2)
                    return True

                # Split deadlock checks reusing `img` from the same poll iteration:
                # 1) Cheap share_btn.png (~0.36ms) every 5s
                now_chk = time.monotonic()
                if now_chk - last_share_check_ts >= 5.0:
                    last_share_check_ts = now_chk
                    if self.matcher.find_template(img, share_btn_path, scan_area=gift_scan_area) is not None:
                        self._notify('[Dig Task] gift collected before able to collect')
                        save_capture(img, 'dig_capture', self.capture_dump_dir)
                        self._image_notify('current frame', img)
                        return False

                # 2) Heavy YOLO check at +5s then every 30s; require 2 consecutive
                #    DigType.UN detections >= 1.5s apart so a crate transition animation
                #    never falsely aborts an active dig.
                yolo_due = (
                    (yolo_un_first_ts is not None and now_chk - yolo_un_first_ts >= 1.5)
                    or (yolo_un_first_ts is None and now_chk >= next_yolo_check_ts)
                )
                if yolo_due:
                    if self.determine_dig_type(img) == DigType.UN:
                        if yolo_un_first_ts is None:
                            yolo_un_first_ts = now_chk
                        else:
                            self._notify('[Dig Task] gift collected before able to collect')
                            save_capture(img, 'dig_capture', self.capture_dump_dir)
                            self._image_notify('current frame', img)
                            return False
                    else:
                        yolo_un_first_ts = None
                        next_yolo_check_ts = now_chk + 30.0

                iter_elapsed = time.monotonic() - t_iter
                rem_after = deadline - time.monotonic()
                if rem_after <= 0:
                    if _maybe_extend_deadline_from_countdown(img):
                        rem_after = max(0.0, deadline - time.monotonic())
                    else:
                        if not stagnant_notified:
                            self._notify('[Dig Task] Timed out waiting for gift (check_and_tap)')
                        return False
                sleep_dur = min(DIG_CHECK_POLL_INTERVAL, rem_after) - iter_elapsed
                if sleep_dur > 0:
                    self._sleep(sleep_dur)

    def determine_result(self) -> bool:
        self._raise_if_killed()
        cached_img = getattr(self, '_pre_tap_result_img', None)
        self._pre_tap_result_img = None
        if cached_img is not None:
            img = cached_img
            collected = True
        else:
            self._sleep(0.3)
            img = self.driver.screenshot()
            collected = self._has_dig_result(img) or self._has_dig_result_ocr_fallback(img)
        if not collected:
            if self._handle_target_select_popup(img, allow_ocr_fallback=True):
                self._sleep(0.4)
                img = self.driver.screenshot()
                collected = self._has_dig_result(img) or self._has_dig_result_ocr_fallback(img)
        if not collected:
            if self._try_rescue_gift(img=img, timeout=1.5):
                self._notify('[Dig Task] gift_available still present — tapped to collect')
                img = self.driver.screenshot()
                collected = self._has_dig_result(img) or self._has_dig_result_ocr_fallback(img)

        if collected:
            self._notify('[Dig Task] Gift collected successfully')
            self.last_capture_id = save_capture(img)
            if self.last_capture_id is None:
                print("[-] [Dig Task] Gift collected, but failed to save reward screenshot.")
                self._notify('[Dig Task] ⚠️ Gift collected, but failed to save reward screenshot.')
            if (
                img is None
                or self.matcher.find_template(
                    img, os.path.join(ASSETS_DIR, 'share_btn.png'), threshold=0.8
                ) is None
            ):
                self.driver.press_back()
                self._sleep(0.3)
        else:
            self._notify('[Dig Task] Gift collect failed')
            if img is not None:
                save_capture(img, 'dig_fail', self.capture_dump_dir)
                self._image_notify('[Dig Task] Gift collect failed screen', img)
            self.last_capture_id = None

        # Dismiss stacked overlays (e.g. item tooltip + reward popup + Share modal)
        # using a fresh screenshot per tap so we never click stale coords onto the map.
        for _ in range(4):
            self._raise_if_killed()
            img = self.driver.screenshot()
            if img is None:
                break
            close_btn_pos = self.matcher.find_template(
                img, os.path.join(ASSETS_DIR, 'dig_result_page_close_btn.png'),
                threshold=0.8, scan_area=(787, 144, 882, 248)
            )
            if close_btn_pos is not None:
                self.driver.tap(close_btn_pos[0], close_btn_pos[1], jitter=1, sleep_time=0.1)
                self._sleep(0.3)
                continue

            general_close_btn_pos = self.matcher.find_template(
                img, os.path.join(ASSETS_DIR, 'general_close_btn.png'),
                threshold=0.8, scan_area=(776, 252, 874, 354)
            )
            if general_close_btn_pos is not None:
                self.driver.tap(general_close_btn_pos[0], general_close_btn_pos[1], jitter=1, sleep_time=0.1)
                self._sleep(0.3)
                continue
            break
        self._sleep(0.3)
        return collected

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

    def run_new(self, trigger_pos=None, has_idle_squad: bool = True, preempt_tiers=None):
        self._raise_if_killed()
        self.dig_site_present = False
        self.dispatched_squad = None
        self._pre_tap_result_img = None
        self._last_gift_pos = None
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
            try:
                sent = self.go_to_dig(has_idle_squad=has_idle_squad, preempt_tiers=preempt_tiers)
            except TypeError:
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
            self._pre_tap_result_img = None
            self._last_gift_pos = None
            if navigated and not succeeded:
                self.return_to_home()

    def run(self, trigger_pos=None, has_idle_squad: bool = True, preempt_tiers=None):
        self.logout_detected = False
        self.logout_screen = None
        return self.run_new(trigger_pos, has_idle_squad=has_idle_squad, preempt_tiers=preempt_tiers)

class LuckyGiftTask(BaseTask):
    def __init__(self, driver, kill_event=None):
        super().__init__(driver, kill_event=kill_event)
        self.last_capture_id = None

    def run(self, trigger_pos=None, timeout: float = 60.0):
        self._raise_if_killed()
        self.logout_detected = False
        self.logout_screen = None
        self.last_capture_id = None
        if trigger_pos is not None:
            self.driver.tap(trigger_pos[0], trigger_pos[1], jitter=3, sleep_time=0.3)
            lucky_gift_notification_res = True
        else:
            lucky_gift_notification_res = self.wait_and_click(
                os.path.join(ASSETS_DIR, 'lucky_gift_notification.png'), 0.1
            )
        if not lucky_gift_notification_res:
            return False

        navigated = True
        succeeded = False
        deadline = time.monotonic() + max(0.0, float(timeout))
        share_paths = [os.path.join(ASSETS_DIR, 'lucky_gift_share_frame.png')]
        try:
            self._notify('[*] Started collecting Lucky gift')

            # Step 1: Fast 1s match right after tapping notification
            remaining = deadline - time.monotonic()
            shared_click_res = False
            if remaining > 0:
                shared_click_res = _poll_and_click_any(
                    self,
                    share_paths,
                    timeout=min(1.0, remaining),
                    interval=0.1,
                    scan_area=CHAT_SHARE_SCAN_AREA,
                )

            # Step 2: Fallback — open Alliance Chat and scroll up to 20 times
            if not shared_click_res and time.monotonic() < deadline:
                open_chat_task = GoToChatTask(self.driver)
                if hasattr(open_chat_task, 'set_kill_event'):
                    open_chat_task.set_kill_event(getattr(self, '_kill_event', None))
                if _open_alliance_chat_with_recovery(self, open_chat_task, deadline):
                    shared_click_res = _search_chat_for_share_frame(
                        self,
                        open_chat_task,
                        share_paths,
                        max_scrolls=20,
                        deadline=deadline,
                        scan_area=CHAT_SHARE_SCAN_AREA,
                    )

            # Step 3: Open red packet
            if shared_click_res:
                open_click_res = self.wait_and_click(os.path.join(ASSETS_DIR, 'gift_open_btn.png'), timeout=5)
                if open_click_res:
                    # The gift is already opened — like if the button is there,
                    # but capture and record even if it isn't.
                    self.wait_and_click(os.path.join(ASSETS_DIR, 'like_btn.png'), timeout=2)
                    cap_img = self.driver.screenshot()
                    if cap_img is not None:
                        self.last_capture_id = save_capture(cap_img, prefix='lucky_gift')
                    exited_list = self.wait_and_click(os.path.join(ASSETS_DIR, 'lucky_gift_list_exit.jpg'), timeout=2)
                    exited_chat = self.wait_and_click(os.path.join(ASSETS_DIR, 'go_back_btn.png'), timeout=2)
                    if not exited_list or not exited_chat:
                        self.return_to_home()
                    self._notify('[+] Lucky gift collected.')
                    succeeded = True
                    return True
            return False
        finally:
            if navigated and not succeeded and not self.logout_detected:
                self.return_to_home()

DEFAULT_RALLY_SQUADS = {
    'DE': (2, 3),
    'DS': (2, 3),
    'DW': (1,),
    'ZB': (1,),
}
ZB_ANY_SQUAD_MAX_LEVEL = 60
ALL_SQUAD_IDS = (1, 2, 3, 4)


def parse_rally_squads(pref, rally_name=None):
    """Parse configured rally squads into a tuple of unique ints in {1, 2, 3, 4}.

    Accepts list/tuple of ints or comma/'，'-separated string; rejects bools and
    out-of-range values. Falls back to DEFAULT_RALLY_SQUADS[name] (or (1,)) when
    missing, empty, or invalid."""
    name = rally_name
    if name is None and isinstance(pref, dict):
        name = pref.get('name')
    key = str(name).strip().upper() if name is not None else ''
    default = DEFAULT_RALLY_SQUADS.get(key, (1,))

    if not isinstance(pref, dict):
        return default
    raw = pref.get('squads')
    if raw is None:
        return default

    if isinstance(raw, str):
        items = [p.strip() for p in re.split(r'[,，\s]+', raw.strip()) if p.strip()]
    elif isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        return default

    cleaned = []
    for item in items:
        if isinstance(item, bool):
            continue
        try:
            val = int(item)
        except (TypeError, ValueError):
            continue
        if val in (1, 2, 3, 4) and val not in cleaned:
            cleaned.append(val)

    return tuple(cleaned) if cleaned else default


def parse_zb_any_squad_max_level(pref) -> int:
    """Parse ZB any_squad_max_level (default ZB_ANY_SQUAD_MAX_LEVEL=60; 0 disables)."""
    if (
        not isinstance(pref, dict)
        or 'any_squad_max_level' not in pref
        or pref['any_squad_max_level'] is None
    ):
        return ZB_ANY_SQUAD_MAX_LEVEL
    raw = pref['any_squad_max_level']
    if isinstance(raw, bool):
        return ZB_ANY_SQUAD_MAX_LEVEL
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return ZB_ANY_SQUAD_MAX_LEVEL


def parse_zb_any_squad_lead_levels(pref) -> dict:
    """Parse ZB per-lead any-squad max level map ({lead_name: max_level})."""
    if not isinstance(pref, dict):
        return {}
    raw = pref.get('any_squad_lead_levels')
    if not isinstance(raw, dict):
        return {}
    cleaned = {}
    for name, lv_raw in raw.items():
        if not isinstance(name, str) or not name.strip():
            continue
        if isinstance(lv_raw, bool):
            continue
        try:
            lv = max(0, int(lv_raw))
        except (TypeError, ValueError):
            continue
        cleaned[name.strip()] = lv
    return cleaned


def get_zb_any_squad_max_level(pref, team_lead: str = '') -> int:
    """Return the effective any-squad max level for a ZB rally.

    If team_lead matches an entry in pref['any_squad_lead_levels'] (case-insensitive
    substring match, preferring the longest matching name), return that entry's
    configured level; otherwise fall back to parse_zb_any_squad_max_level(pref)."""
    lead_levels = parse_zb_any_squad_lead_levels(pref)
    if lead_levels and isinstance(team_lead, str) and team_lead.strip():
        lead_lower = team_lead.lower()
        best_len = -1
        best_lv = None
        for name, lv in lead_levels.items():
            if name.lower() in lead_lower:
                nlen = len(name)
                if nlen > best_len or (nlen == best_len and (best_lv is None or lv > best_lv)):
                    best_len = nlen
                    best_lv = lv
        if best_lv is not None:
            return best_lv
    return parse_zb_any_squad_max_level(pref)


def get_zb_allowed_squads(pref, monster_level: int, team_lead: str = ''):
    """Return allowed squads for a Zombie Boss rally of monster_level.

    When any_max = get_zb_any_squad_max_level(pref, team_lead) > 0 and 0 < level <= any_max,
    any squad (1..4) may join, prioritizing configured squads first. Otherwise,
    strictly enforce configured ZB squads (default (1,))."""
    base = parse_rally_squads(pref, 'ZB')
    any_max = get_zb_any_squad_max_level(pref, team_lead)
    try:
        lv = int(monster_level)
    except (TypeError, ValueError):
        return base
    if any_max > 0 and 0 < lv <= any_max:
        return tuple(dict.fromkeys(base + ALL_SQUAD_IDS))
    return base


def parse_rally_level_range(pref):
    """Parse rally preference level into (min_level, max_level).

    Supports:
    - {'min_level': a, 'max_level': b}
    - {'level': [a, b]} or {'level': (a, b)}
    - {'level': 'a,b'} or {'level': 'a，b'}
    - {'level': N} -> (1, N) if N > 0 else (0, 0)
    """
    if not isinstance(pref, dict):
        return 0, 0
    if 'min_level' in pref and 'max_level' in pref:
        try:
            return int(pref['min_level']), int(pref['max_level'])
        except (TypeError, ValueError):
            return 0, 0
    raw = pref.get('level', 0)
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            return int(raw[0]), int(raw[1])
        except (TypeError, ValueError):
            return 0, 0
    if isinstance(raw, str) and (',' in raw or '，' in raw):
        parts = re.split(r'[,，]', raw, maxsplit=1)
        if len(parts) == 2:
            try:
                return int(parts[0].strip()), int(parts[1].strip())
            except ValueError:
                return 0, 0
    try:
        val = int(raw or 0)
    except (TypeError, ValueError):
        return 0, 0
    return (1, val) if val > 0 else (0, 0)


class JoinRallyTask(BaseTask):
    def __init__(self, driver, rally_preference=None, kill_event=None, ds_name: Optional[str] = None):
        super().__init__(driver, kill_event=kill_event)
        self._rally_preference = rally_preference if rally_preference is not None else []
        cleaned_ds = str(ds_name).strip() if ds_name is not None else ''
        self._ds_name: Optional[str] = cleaned_ds or None
        self.last_join_info = None
        self.last_joined_type = None
        self.dispatched_squad = None
        self._last_join_positions = []

    def _get_ds_name(self) -> str:
        override = str(self._ds_name).strip() if self._ds_name is not None else ''
        return override or get_rally_ds_name()

    def _has_enabled_preference(self) -> bool:
        return any(pref.get('enabled') for pref in (self._rally_preference or []))

    def _has_dispatch_badges(self, screen) -> bool:
        if screen is None:
            return False
        return (
            self.matcher.find_template(
                screen, os.path.join(ASSETS_DIR, 'squad_idle_zz.png'),
                threshold=0.78, scan_area=DISPATCH_BADGES_AREA,
            ) is not None
            or self.matcher.find_template(
                screen, os.path.join(ASSETS_DIR, 'squad_busy_arrow.png'),
                threshold=0.78, scan_area=DISPATCH_BADGES_AREA,
            ) is not None
        )

    def _wait_for_send_out_screen(self, timeout: float = 5.0, badge_settle_timeout: float = 0.8):
        """Poll until send_out_btn.png appears on the Dispatch screen (without tapping),
        waiting briefly for the bottom squad-badge bar to finish sliding in."""
        send_out_path = os.path.join(ASSETS_DIR, 'send_out_btn.png')
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            self._raise_if_killed()
            screen = self.driver.screenshot()
            if screen is not None:
                if self.matcher.find_template(screen, send_out_path, threshold=0.82) is not None:
                    if self._has_dispatch_badges(screen):
                        return screen
                    settle_deadline = min(deadline, time.monotonic() + max(0.0, float(badge_settle_timeout)))
                    latest = screen
                    while True:
                        self._raise_if_killed()
                        remaining_settle = settle_deadline - time.monotonic()
                        if remaining_settle <= 0:
                            return latest
                        self._sleep(min(0.15, remaining_settle))
                        fresh = self.driver.screenshot()
                        if fresh is not None:
                            latest = fresh
                            if self._has_dispatch_badges(fresh):
                                return fresh
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._sleep(min(0.4, remaining))

    def _dismiss_profile_card_if_present(self):
        screen_tap_join = self.driver.screenshot()
        if screen_tap_join is not None and self.ocr_engine.check_text_exists(screen_tap_join, '名片', (200, 0, 350, 100)):
            # Rally filled before joining and tapped through to profile card; dismiss it
            self.driver.tap(850, 25)
            self._sleep(0.3)
            self.driver.tap(50, 1500)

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
                if self._check_logout_overlay(screen, ocr_texts=ocr_res):
                    print(
                        f"[Rally] Logout / other-device login detected during Slot {i} scan "
                        f"(ocr={ocr_res}) — aborting rally scan!"
                    )
                    return []
                if len(ocr_res) == 0:
                    print(f"[Rally] Slot {i}: empty OCR")
                    break
                ds_name = self._get_ds_name()
                for txt in ocr_res:
                    if '末日精英' in txt:
                        monster_type = MonsterType.DE
                    elif ds_name and ds_name in txt:
                        monster_type = MonsterType.DS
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
            screen = self.driver.screenshot()
            if screen is not None:
                if self._check_logout_overlay(screen):
                    print('[Rally] Logout modal detected while opening war page — aborting!')
                    return False
                if self.matcher.find_template(screen, go_back_path, threshold=0.8) is not None:
                    return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._sleep(min(0.25, remaining))

    def run(self, trigger_pos=None, available_squads=None, returning_squads=None):
        self._raise_if_killed()
        self.logout_detected = False
        self.logout_screen = None
        self.last_joined_type = None
        self.dispatched_squad = None
        ret_squads = set(returning_squads) if returning_squads else set()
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
            if self.logout_detected:
                return False
            prefs = self._rally_preference or []
            current_target = -1
            target_squads = (1,)
            target_zb_any_max = ZB_ANY_SQUAD_MAX_LEVEL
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
                            allowed_squads = parse_rally_squads(pref, 'DE')
                            if available_squads is not None and not any(
                                s in available_squads or s in ret_squads for s in allowed_squads
                            ):
                                continue
                            for name in (pref.get('whitelist') or []):
                                if isinstance(name, str) and name.strip() and name in m_lead:
                                    join_whitelist = True
                                    current_target = i
                                    target_squads = allowed_squads
                                    break
                            if join_whitelist:
                                break
                            min_lv, max_lv = parse_rally_level_range(pref)
                            if min_lv <= m_level <= max_lv:
                                if current_target != -1:
                                    if analyze_rally_res[current_target][0] is MonsterType.DE:
                                        if m_level > analyze_rally_res[current_target][1]:
                                            current_target = i
                                            target_squads = allowed_squads
                                    elif analyze_rally_res[current_target][0] is MonsterType.DS:
                                        current_target = i
                                        target_squads = allowed_squads
                                else:
                                    current_target = i
                                    target_squads = allowed_squads
                elif m_type is MonsterType.DS:
                    for pref in prefs:
                        if pref.get('name') == 'DS' and pref.get('enabled'):
                            allowed_squads = parse_rally_squads(pref, 'DS')
                            if available_squads is not None and not any(
                                s in available_squads or s in ret_squads for s in allowed_squads
                            ):
                                continue
                            for name in (pref.get('whitelist') or []):
                                if isinstance(name, str) and name.strip() and name in m_lead:
                                    join_whitelist = True
                                    current_target = i
                                    target_squads = allowed_squads
                                    break
                            if join_whitelist:
                                break
                            min_lv, max_lv = parse_rally_level_range(pref)
                            if min_lv <= m_level <= max_lv:
                                if current_target != -1:
                                    if analyze_rally_res[current_target][0] is MonsterType.DS:
                                        if m_level > analyze_rally_res[current_target][1]:
                                            current_target = i
                                            target_squads = allowed_squads
                                else:
                                    current_target = i
                                    target_squads = allowed_squads
                elif m_type is MonsterType.DW:
                    for pref in prefs:
                        if pref.get('name') == 'DW' and pref.get('enabled'):
                            allowed_squads = parse_rally_squads(pref, 'DW')
                            if available_squads is not None and not any(s in available_squads for s in allowed_squads):
                                continue
                            for name in (pref.get('whitelist') or []):
                                if isinstance(name, str) and name.strip() and name in m_lead:
                                    join_whitelist = True
                                    current_target = i
                                    target_squads = allowed_squads
                                    break
                            if join_whitelist:
                                break
                            min_lv, max_lv = parse_rally_level_range(pref)
                            if min_lv <= m_level <= max_lv:
                                if current_target != -1:
                                    if analyze_rally_res[current_target][0] is MonsterType.DW:
                                        if m_level > analyze_rally_res[current_target][1]:
                                            current_target = i
                                            target_squads = allowed_squads
                                    elif analyze_rally_res[current_target][0] in (MonsterType.DE, MonsterType.DS):
                                        current_target = i
                                        target_squads = allowed_squads
                                else:
                                    current_target = i
                                    target_squads = allowed_squads
                elif m_type is MonsterType.ZB:
                    for pref in prefs:
                        if pref.get('name') == 'ZB' and pref.get('enabled'):
                            any_max = get_zb_any_squad_max_level(pref, m_lead)
                            allowed_squads = get_zb_allowed_squads(pref, m_level, m_lead)
                            if available_squads is not None:
                                if any_max > 0 and m_level <= any_max:
                                    if not any(
                                        s in available_squads or s in ret_squads for s in allowed_squads
                                    ):
                                        continue
                                else:
                                    if not any(s in available_squads for s in allowed_squads):
                                        continue
                            for name in (pref.get('whitelist') or []):
                                if isinstance(name, str) and name.strip() and name in m_lead:
                                    join_whitelist = True
                                    current_target = i
                                    target_squads = allowed_squads
                                    target_zb_any_max = any_max
                                    break
                            if join_whitelist:
                                break
                            _, max_level = parse_rally_level_range(pref)
                            if current_target != -1:
                                if analyze_rally_res[current_target][0] is MonsterType.ZB:
                                    if m_level <= max_level and m_level > analyze_rally_res[current_target][1]:
                                        current_target = i
                                        target_squads = allowed_squads
                                        target_zb_any_max = any_max
                                else:
                                    if m_level <= max_level:
                                        current_target = i
                                        target_squads = allowed_squads
                                        target_zb_any_max = any_max
                            else:
                                if m_level <= max_level:
                                    current_target = i
                                    target_squads = allowed_squads
                                    target_zb_any_max = any_max

            if current_target != -1:
                monster = analyze_rally_res[current_target]
                join_pos = (
                    self._last_join_positions[current_target]
                    if current_target < len(self._last_join_positions) and self._last_join_positions[current_target] is not None
                    else rally_join_btns[current_target]
                )
                monster_label = get_monster_display_name(monster[0], ds_name=self._ds_name)
                print(
                    f"[Rally] Tapping join at {join_pos} for {monster_label} "
                    f"Lv.{monster[1]} (lead={monster[3]!r})"
                )
                self.driver.tap(join_pos[0], join_pos[1])

                is_zb_low = (
                    monster[0] is MonsterType.ZB
                    and target_zb_any_max > 0
                    and monster[1] <= target_zb_any_max
                )
                direct_send = (
                    (is_zb_low and (available_squads is None or bool(available_squads)))
                    or (
                        not is_zb_low
                        and target_squads == (1,)
                        and (available_squads is None or 1 in available_squads)
                    )
                )
                if not direct_send:
                    disp = self._wait_for_send_out_screen(timeout=5.0)
                    if disp is None:
                        print(f"[Rally] Timed out waiting for send_out_btn.png after tapping {join_pos}")
                        self._dismiss_profile_card_if_present()
                        return False

                    chosen = None
                    if is_zb_low:
                        ret_candidates = [s for s in ALL_SQUAD_IDS if s in ret_squads]
                        if ret_candidates:
                            sid = min(ret_candidates)
                            slot = DISPATCH_SQUAD_SLOTS.get(sid)
                            if slot is not None:
                                chosen = (sid, slot[1])
                    else:
                        idle_path = os.path.join(ASSETS_DIR, 'squad_idle_zz.png')
                        busy_path = os.path.join(ASSETS_DIR, 'squad_busy_arrow.png')
                        # Pass 1 (prefer IDLE)
                        for sid in target_squads:
                            slot = DISPATCH_SQUAD_SLOTS.get(sid)
                            if slot is None:
                                continue
                            sx1, cx = slot
                            badge_area = (sx1 - 6, 1388, sx1 + 56, 1452)
                            is_idle = self.matcher.find_template(
                                disp, idle_path, threshold=0.78, scan_area=badge_area
                            ) is not None
                            is_busy = self.matcher.find_template(
                                disp, busy_path, threshold=0.78, scan_area=badge_area
                            ) is not None
                            if is_idle and not is_busy:
                                chosen = (sid, cx)
                                break

                        # Pass 2 (fallback to RETURNING for DE/DS)
                        if chosen is None and monster[0] in (MonsterType.DE, MonsterType.DS):
                            for sid in target_squads:
                                if sid in ret_squads:
                                    slot = DISPATCH_SQUAD_SLOTS.get(sid)
                                    if slot is not None:
                                        chosen = (sid, slot[1])
                                        break

                    if chosen is None:
                        print(
                            f"[Rally] Skipping {monster[0].name} rally: "
                            f"configured squads {target_squads} are all busy"
                        )
                        return False

                    chosen_sid, cx = chosen
                    self.driver.tap(cx, 1445, jitter=2, sleep_time=0.2)
                    self._sleep(0.3)
                    if self.wait_and_click(os.path.join(ASSETS_DIR, 'send_out_btn.png'), timeout=3):
                        self.dispatched_squad = chosen_sid
                        self.last_joined_type = monster[0]
                        self.last_join_info = f'{monster_label} Lv.{monster[1]}'
                        print(
                            f"[Rally] Joined {monster[0].name} rally with Squad {chosen_sid}: "
                            f"{monster_label} Lv.{monster[1]}, lead={monster[3]!r}"
                        )
                        self._notify(
                            f'Joining rally: {monster_label}, Lv.{monster[1]}, '
                            f'lead: {monster[3]} (Squad {chosen_sid})'
                        )
                        succeeded = True
                        return monster
                    print(
                        f"[Rally] Timed out tapping send_out_btn.png for "
                        f"{monster[0].name} Squad {chosen_sid}"
                    )
                    return False

                if self.wait_and_click(os.path.join(ASSETS_DIR, 'send_out_btn.png'), timeout=5):
                    if is_zb_low:
                        idle_candidates = [s for s in ALL_SQUAD_IDS if available_squads and s in available_squads]
                        self.dispatched_squad = min(idle_candidates) if idle_candidates else 1
                    else:
                        self.dispatched_squad = 1
                    self.last_joined_type = monster[0]
                    self.last_join_info = f'{monster_label} Lv.{monster[1]}'
                    print(f"[Rally] Joined rally: {monster_label} Lv.{monster[1]}, lead={monster[3]!r}")
                    self._notify(f'Joining rally: {monster_label}, Lv.{monster[1]}, lead: {monster[3]}')
                    succeeded = True
                    return monster
                else:
                    print(f"[Rally] Timed out waiting for send_out_btn.png after tapping {join_pos}")
                    self._dismiss_profile_card_if_present()
                    return False

            print(f"[Rally] No matching joinable rally found (parsed {len(analyze_rally_res)} slot(s))")
            return False
        finally:
            if navigated and not succeeded and not self.logout_detected:
                self.return_to_home()

class CongratulationsTask(BaseTask):
    """When members' base is upgraded, need to collect the congratulation gift"""
    def run(self, trigger_pos=None):
        self._raise_if_killed()
        self.logout_detected = False
        self.logout_screen = None
        if trigger_pos is not None:
            self.driver.tap(trigger_pos[0], trigger_pos[1])
        else:
            congrats_notification_pos = self.check_exists(
                os.path.join(ASSETS_DIR, 'congrats_notification.png'),
                threshold=0.8,
                scan_area=(600, 1300, 750, 1480),
            )
            if congrats_notification_pos:
                self.driver.tap(congrats_notification_pos[0], congrats_notification_pos[1])
            else:
                return False

        navigated = True
        succeeded = False
        try:
            res = self.wait_and_click(os.path.join(ASSETS_DIR, 'congrats_btn.png'), timeout=5)
            if res:
                self._notify("[+] Congratulations gift collected.")
                succeeded = True
                return True
            return False
        finally:
            if navigated and not succeeded and not self.logout_detected:
                self.return_to_home()


# ---- Gold Gathering & Squad Avatar Tracking (900x1600 portrait geometry) ----
SEARCH_BTN_AREA = (0, 1180, 130, 1310)
SEARCH_CONFIRM_AREA = (280, 1420, 620, 1580)
SEARCH_CONFIRM_POS = (449, 1495)
SEARCH_GATHER_TAB_OCR_AREA = (0, 720, 900, 860)
SEARCH_GATHER_TAB_KEYWORDS = ('採集', '采集')
SEARCH_FARM_CARD_POS = (450, 985)
SEARCH_GOLD_CARD_POS = (731, 985)
SEARCH_LEVEL_OCR_AREA = (350, 1300, 550, 1350)
SEARCH_MINUS_POS = (180, 1381)
SEARCH_PLUS_POS = (720, 1381)
GATHER_MINE_BTN_AREA = (150, 450, 750, 1300)
ALLIANCE_GATHER_BTN_AREA = (100, 1150, 520, 1360)
ALLIANCE_GATHER_BTN_THRESHOLD = 0.82
DEFAULT_ALLIANCE_GATHER_SQUADS = (2, 3, 4)
GATHER_CONFLICT_CANCEL_AREA = (140, 1030, 460, 1180)
GATHER_CONFLICT_CONFIRM_POS = (602, 1103)
GATHER_MODAL_TEXT_AREA = (60, 560, 840, 860)
GATHER_BLACK_ZONE_KEYWORDS = ('黑色區域', '黑色区域', '繼續前往採集', '继续前往采集')
DISPATCH_BADGES_AREA = (80, 1385, 820, 1455)
DISPATCH_TIME_OCR_AREA = (180, 1040, 760, 1290)
SQUAD_RECALL_X_RANGE = (245, 325)
SQUAD_RECALL_FALLBACK_X = 285
SQUAD_RECALL_AVATAR_AREA = (10, 340, 115, 760)
GATHERING_STATUS_KEYWORDS = ('採集中', '采集中')
RECALL_MIN_REMAINING_SECONDS = 600  # Skip recalling if remaining gather time < 10 minutes
# squad_id -> (badge_x1, card_center_x) on Dispatch bottom bar (y center = 1445)
DISPATCH_SQUAD_SLOTS = {
    1: (96, 171),
    2: (282, 357),
    3: (468, 543),
    4: (653, 728),
}
DISPATCH_HERO_SLOT_XS = (195, 305, 415, 525, 635)


DISPATCH_BOTTOM_PORTRAIT_Y1 = 1355
DISPATCH_BOTTOM_PORTRAIT_Y2 = 1485
DISPATCH_BOTTOM_PORTRAIT_WIDTH = 160
DISPATCH_HERO_FACE_SCALES = (0.85, 1.0, 1.15, 1.3)
DISPATCH_HERO_BOTTOM_MATCH_MIN = 0.45


def extract_hero_leader_template(disp_screen, squad_id=None):
    """Extract the squad's representative hero face from the Dispatch screen
    [718:766, x0:x0+70] and resize to 58x40 (0.84x) for World Map sidebar matching.

    When multiple hero slots are occupied and ``squad_id`` is provided, compares
    each occupied hero's inner face crop against that squad's bottom tab portrait
    (DISPATCH_SQUAD_SLOTS[squad_id]) and picks the best-matching hero — handling
    formations where the displayed leader is not in hero slot 1. Falls back to
    the first occupied hero slot when ``squad_id`` is None, only one slot is
    occupied, or no slot meets DISPATCH_HERO_BOTTOM_MATCH_MIN.
    """
    if disp_screen is None or not hasattr(disp_screen, 'shape') or len(disp_screen.shape) < 2:
        return None
    h, w = disp_screen.shape[:2]
    if h < 766 or w < 265:
        return None

    occupied = []
    for x0 in DISPATCH_HERO_SLOT_XS:
        if x0 + 70 > w:
            continue
        crop = disp_screen[718:766, x0:x0 + 70]
        if crop.size > 0 and float(crop.std()) >= 25.0:
            occupied.append((x0, crop))

    if not occupied:
        return None

    chosen_crop = occupied[0][1]
    if (
        len(occupied) > 1
        and squad_id in DISPATCH_SQUAD_SLOTS
        and h >= DISPATCH_BOTTOM_PORTRAIT_Y2
    ):
        sx1, _ = DISPATCH_SQUAD_SLOTS[squad_id]
        bx1 = max(0, sx1)
        bx2 = min(w, sx1 + DISPATCH_BOTTOM_PORTRAIT_WIDTH)
        bottom_roi = disp_screen[DISPATCH_BOTTOM_PORTRAIT_Y1:DISPATCH_BOTTOM_PORTRAIT_Y2, bx1:bx2]
        if bottom_roi.size > 0 and float(bottom_roi.std()) >= 15.0:
            best_score = -1.0
            best_crop = None
            for x0, crop in occupied:
                fx1 = min(w, x0 + 18)
                fx2 = min(w, x0 + 74)
                if fx2 - fx1 < 16:
                    continue
                face = disp_screen[715:768, fx1:fx2]
                if face.size == 0 or float(face.std()) < 15.0:
                    continue
                slot_best = -1.0
                for scale in DISPATCH_HERO_FACE_SCALES:
                    tw = max(8, int(face.shape[1] * scale))
                    th = max(8, int(face.shape[0] * scale))
                    if tw >= bottom_roi.shape[1] or th >= bottom_roi.shape[0]:
                        continue
                    scaled = cv2.resize(face, (tw, th), interpolation=cv2.INTER_AREA)
                    res = cv2.matchTemplate(bottom_roi, scaled, cv2.TM_CCOEFF_NORMED)
                    _, val, _, _ = cv2.minMaxLoc(res)
                    if np.isfinite(val) and val > slot_best:
                        slot_best = float(val)
                if slot_best > best_score:
                    best_score = slot_best
                    best_crop = crop
            if best_crop is not None and best_score >= DISPATCH_HERO_BOTTOM_MATCH_MIN:
                chosen_crop = best_crop

    return cv2.resize(chosen_crop, (58, 40), interpolation=cv2.INTER_AREA).copy()


def build_squad_preview_image(templates: dict, states: dict, squad_ids=(1, 2, 3, 4)):
    """Build a compact (120 * len(squad_ids))x130 BGR strip showing leader portraits
    and IDLE/BUSY status labels for Telegram visual confirmation."""
    if not squad_ids or (not templates and not states):
        return None

    tile_w, tile_h = 120, 130
    canvas = np.full((tile_h, tile_w * len(squad_ids), 3), (30, 34, 42), dtype=np.uint8)

    for idx, sid in enumerate(squad_ids):
        x0 = idx * tile_w
        raw_state = (states or {}).get(sid)
        state_name = (
            raw_state.name if hasattr(raw_state, 'name')
            else (str(raw_state) if raw_state is not None else 'UNKNOWN')
        ).upper()
        if state_name == 'IDLE':
            status_txt = 'IDLE'
            accent = (80, 200, 90)  # green (BGR)
        elif state_name == 'DEAD':
            status_txt = 'DEAD'
            accent = (70, 70, 235)  # red (BGR)
        elif state_name == 'UNKNOWN':
            status_txt = 'N/A'
            accent = (150, 150, 150)
        else:
            status_txt = 'BUSY'
            accent = (60, 170, 255)  # amber/orange (BGR)

        # Tile frame
        cv2.rectangle(canvas, (x0 + 5, 5), (x0 + tile_w - 6, tile_h - 6), (60, 66, 78), 1)

        # Portrait box (76x76)
        px1, py1, psize = x0 + 22, 14, 76
        tmpl = (templates or {}).get(sid)
        if tmpl is not None and hasattr(tmpl, 'shape') and tmpl.size > 0:
            bgr = cv2.cvtColor(tmpl, cv2.COLOR_GRAY2BGR) if tmpl.ndim == 2 else tmpl
            portrait = cv2.resize(bgr, (psize, psize), interpolation=cv2.INTER_AREA)
            canvas[py1:py1 + psize, px1:px1 + psize] = portrait
            cv2.rectangle(canvas, (px1, py1), (px1 + psize, py1 + psize), accent, 2)
        else:
            cv2.rectangle(canvas, (px1, py1), (px1 + psize, py1 + psize), (45, 50, 60), -1)
            cv2.rectangle(canvas, (px1, py1), (px1 + psize, py1 + psize), accent, 2)
            cv2.putText(
                canvas, '?', (px1 + 27, py1 + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (180, 185, 195), 2, cv2.LINE_AA
            )

        label = f'sq{sid}: {status_txt}'
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        tx = x0 + max(8, (tile_w - tw) // 2)
        cv2.putText(
            canvas, label, (tx, 114),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, accent, 1, cv2.LINE_AA
        )

    return canvas


class GatherGoldTask(BaseTask):
    """Search for Gold Mines (highest configured level -> lowest) on the World Map
    and dispatch an idle configured squad (default Squads 2 & 3, leaving Squad 1 free)."""

    def __init__(
        self,
        driver,
        gather_squads=None,
        gather_levels=None,
        on_avatar_learned=None,
        kill_event=None,
    ):
        super().__init__(driver, kill_event=kill_event)
        self.gather_squads = list(gather_squads) if gather_squads is not None else [2, 3]
        self._gather_levels = []
        self.gather_levels = gather_levels
        self._on_avatar_learned = on_avatar_learned
        self.last_gather_info = None
        self.dispatched_squad = None
        self.last_badge_diag = {}
        self.last_failure_reason = None
        self._current_search_level = None
        self._last_world_map_screen = None

    @property
    def gather_levels(self):
        return self._gather_levels

    @gather_levels.setter
    def gather_levels(self, value):
        if value is None:
            self._gather_levels = list(DEFAULT_GATHER_LEVELS)
        elif isinstance(value, (list, tuple)) and len(value) == 0:
            self._gather_levels = []
        else:
            expanded = expand_gather_levels(value, default=None)
            self._gather_levels = (
                expanded if expanded is not None else list(DEFAULT_GATHER_LEVELS)
            )

    def _cleanup_gather_ui(self):
        """Best-effort close of Conflict/Search/Mine/Dispatch overlays, then unwind home."""
        if getattr(self, 'logout_detected', False):
            return
        try:
            search_btn_path = os.path.join(ASSETS_DIR, 'search_btn.png')
            base_btn_path = os.path.join(ASSETS_DIR, 'base_btn.png')
            world_btn_path = os.path.join(ASSETS_DIR, 'world_btn.png')
            conflict_cancel_path = os.path.join(ASSETS_DIR, 'gather_conflict_cancel_btn.png')
            overlay_checks = (
                (os.path.join(ASSETS_DIR, 'send_out_btn.png'), 0.80, None),
                (os.path.join(ASSETS_DIR, 'gather_mine_btn.png'), 0.78, GATHER_MINE_BTN_AREA),
                (os.path.join(ASSETS_DIR, 'search_confirm_btn.png'), 0.78, SEARCH_CONFIRM_AREA),
            )
            for _ in range(4):
                screen = self.driver.screenshot()
                if screen is None:
                    break
                if self._check_logout_overlay(screen):
                    print('[Gather] Logout modal detected during cleanup — aborting without tapping.')
                    return
                if (
                    self._find_unobstructed_template(
                        screen, search_btn_path, threshold=0.80, scan_area=SEARCH_BTN_AREA
                    ) is not None
                    or self._find_unobstructed_template(screen, base_btn_path, threshold=0.82) is not None
                    or self._find_unobstructed_template(screen, world_btn_path, threshold=0.82) is not None
                ):
                    return
                conflict_pos = self.matcher.find_template(
                    screen, conflict_cancel_path, threshold=0.80, scan_area=GATHER_CONFLICT_CANCEL_AREA
                )
                if conflict_pos is not None:
                    self.driver.tap(conflict_pos[0], conflict_pos[1], jitter=2, sleep_time=0.2)
                    time.sleep(0.3)
                    continue
                closed_any = False
                for tmpl_path, thresh, area in overlay_checks:
                    if self.matcher.find_template(
                        screen, tmpl_path, threshold=thresh, scan_area=area
                    ) is not None:
                        self.driver.press_back()
                        time.sleep(0.3)
                        closed_any = True
                        break
                if closed_any:
                    continue
                if hasattr(self.driver, 'press_back'):
                    # Fallback for unrecognized gather overlays (e.g. Dispatch screen
                    # when all squads are busy and send_out_btn is disabled/dimmed).
                    self.driver.press_back()
                    time.sleep(0.4)
                else:
                    break
        except Exception:
            pass
        self.return_to_home()

    def _poll_template(self, template_path: str, timeout: float, threshold: float = 0.80, scan_area=None, interval: float = 0.3):
        deadline = time.monotonic() + timeout
        while True:
            self._raise_if_killed()
            screen = self.driver.screenshot()
            if screen is not None:
                pos = self.matcher.find_template(
                    screen, template_path, threshold=threshold, scan_area=scan_area
                )
                if pos is not None:
                    return pos
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._sleep(min(interval, remaining))

    def _best_search_btn_score(self, screen):
        """Return best TM_CCOEFF_NORMED score for search_btn.png in SEARCH_BTN_AREA, or None."""
        if screen is None or not hasattr(screen, 'shape') or getattr(screen, 'size', 0) == 0:
            return None
        try:
            tpl_path = os.path.join(ASSETS_DIR, 'search_btn.png')
            loader = getattr(self.matcher, '_load_template', None)
            tpl = loader(tpl_path, grayscale=True) if callable(loader) else None
            if tpl is None or getattr(tpl, 'size', 0) == 0:
                return None
            x1, y1, x2, y2 = SEARCH_BTN_AREA
            h, w = screen.shape[:2]
            x1 = max(0, min(w, int(x1)))
            y1 = max(0, min(h, int(y1)))
            x2 = max(0, min(w, int(x2)))
            y2 = max(0, min(h, int(y2)))
            if x2 <= x1 or y2 <= y1:
                return None
            crop = screen[y1:y2, x1:x2]
            if crop.ndim == 3:
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            elif crop.ndim == 2:
                crop_gray = crop
            else:
                return None
            if crop_gray.shape[0] < tpl.shape[0] or crop_gray.shape[1] < tpl.shape[1]:
                return None
            res = cv2.matchTemplate(crop_gray, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            if np.isfinite(max_val):
                return float(max_val)
        except Exception:
            return None
        return None

    def _ensure_world_map(self, timeout: float = 3.0, interval: float = 0.5):
        """Ensure World Map is open and return search_btn position, else None.

        Polls briefly for search_btn.png or world_btn.png so transient post-launch
        animations or auto-dismissing overlays do not immediately abort gather.
        """
        search_btn_path = os.path.join(ASSETS_DIR, 'search_btn.png')
        world_btn_path = os.path.join(ASSETS_DIR, 'world_btn.png')
        self._last_world_map_screen = None
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            self._raise_if_killed()
            screen = self.driver.screenshot()
            if screen is not None:
                self._last_world_map_screen = screen
                pos = self.matcher.find_template(
                    screen, search_btn_path, threshold=0.80, scan_area=SEARCH_BTN_AREA
                )
                if pos is not None:
                    return pos

                world_pos = self.matcher.find_template(screen, world_btn_path, threshold=0.82)
                if world_pos is not None:
                    self.driver.tap(world_pos[0], world_pos[1])
                    return self._poll_template(
                        search_btn_path,
                        timeout=4.0,
                        threshold=0.80,
                        scan_area=SEARCH_BTN_AREA,
                        interval=0.4,
                    )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._sleep(min(interval, remaining))

    def _tap_gather_tab(self, attempts: int = 2) -> bool:
        """Locate and tap the Gather ('採集'/'采集') tab in the Search popup via OCR."""
        for attempt in range(max(1, int(attempts))):
            self._raise_if_killed()
            screen = self.driver.screenshot()
            if screen is not None:
                find_any = getattr(self.ocr_engine, 'find_any_keyword_center', None)
                if callable(find_any):
                    try:
                        center = find_any(
                            screen,
                            SEARCH_GATHER_TAB_KEYWORDS,
                            scan_area=SEARCH_GATHER_TAB_OCR_AREA,
                            case_sensitive=True,
                        )
                    except TypeError:
                        center = find_any(
                            screen,
                            SEARCH_GATHER_TAB_KEYWORDS,
                            scan_area=SEARCH_GATHER_TAB_OCR_AREA,
                        )
                    if center is not None and len(center) == 2:
                        self.driver.tap(int(center[0]), int(center[1]), jitter=2, sleep_time=0.2)
                        return True
                else:
                    for kw in SEARCH_GATHER_TAB_KEYWORDS:
                        box = self.ocr_engine.get_text_position(
                            screen, kw, scan_area=SEARCH_GATHER_TAB_OCR_AREA
                        )
                        if box is not None and len(box) == 4:
                            cx = int((box[0] + box[2]) // 2)
                            cy = int((box[1] + box[3]) // 2)
                            self.driver.tap(cx, cy, jitter=2, sleep_time=0.2)
                            return True
            if attempt + 1 < attempts:
                self._sleep(0.3)
        print("[-] [Gather] Could not locate Gather tab via OCR — skipping tap")
        return False

    def _select_gather_gold_card(self) -> bool:
        """Locate the Gather tab via OCR, then tap the Gold Mine card inside the Search popup."""
        if not self._tap_gather_tab():
            return False
        self._sleep(0.2)
        self.driver.tap(SEARCH_GOLD_CARD_POS[0], SEARCH_GOLD_CARD_POS[1], jitter=2, sleep_time=0.2)
        self._sleep(0.2)
        return True

    def _open_search_popup(self) -> bool:
        confirm_path = os.path.join(ASSETS_DIR, 'search_confirm_btn.png')
        if self.check_exists(confirm_path, threshold=0.78, scan_area=SEARCH_CONFIRM_AREA) is not None:
            return True
        search_pos = self.check_exists(
            os.path.join(ASSETS_DIR, 'search_btn.png'), threshold=0.80, scan_area=SEARCH_BTN_AREA
        )
        if search_pos is None:
            return False
        self.driver.tap(search_pos[0], search_pos[1])
        if self._poll_template(confirm_path, timeout=4.0, threshold=0.78, scan_area=SEARCH_CONFIRM_AREA) is None:
            return False
        if self._select_gather_gold_card() is False:
            return False
        return True

    def _adjust_search_level(self, target_lv: int, current_lv=None):
        """Adjust search slider to target_lv using direct +/- taps.

        Only runs OCR when current_lv is None (first search); returns target_lv
        so subsequent level steps require zero OCR."""
        if current_lv is None:
            screen = self.driver.screenshot()
            if screen is None:
                return None
            txts = self.ocr_engine.extract_texts(screen, SEARCH_LEVEL_OCR_AREA)
            cur_lv = None
            for txt in txts:
                m = re.search(r'(\d+)', txt)
                if m:
                    parsed = int(m.group(1))
                    if GATHER_MIN_LEVEL <= parsed <= GATHER_MAX_LEVEL:
                        cur_lv = parsed
                        break
            print(f"[Gather] Search level OCR={txts} -> cur={cur_lv}, target={target_lv}")
            if cur_lv is None:
                top_lv = max(10, target_lv, max(self.gather_levels) if self.gather_levels else 10)
                plus_taps = max(9, top_lv - GATHER_MIN_LEVEL)
                print(
                    f"[Gather] Warning: could not parse current search level from OCR={txts} "
                    f"— tapping '+' {plus_taps}x to reach Lv.{top_lv} then stepping to Lv.{target_lv}"
                )
                for _ in range(plus_taps):
                    self._raise_if_killed()
                    self.driver.tap(SEARCH_PLUS_POS[0], SEARCH_PLUS_POS[1], jitter=2, sleep_time=0.08)
                for _ in range(max(0, top_lv - target_lv)):
                    self._raise_if_killed()
                    self.driver.tap(SEARCH_MINUS_POS[0], SEARCH_MINUS_POS[1], jitter=2, sleep_time=0.15)
                return target_lv
        else:
            cur_lv = current_lv

        if cur_lv != target_lv:
            diff = target_lv - cur_lv
            steps = min(abs(diff), GATHER_MAX_LEVEL - GATHER_MIN_LEVEL)
            btn_pos = SEARCH_PLUS_POS if diff > 0 else SEARCH_MINUS_POS
            for _ in range(steps):
                self._raise_if_killed()
                self.driver.tap(btn_pos[0], btn_pos[1], jitter=2, sleep_time=0.15)
        return target_lv

    def _has_dispatch_badges(self, screen) -> bool:
        if screen is None:
            return False
        return (
            self.matcher.find_template(
                screen, os.path.join(ASSETS_DIR, 'squad_idle_zz.png'),
                threshold=0.78, scan_area=DISPATCH_BADGES_AREA,
            ) is not None
            or self.matcher.find_template(
                screen, os.path.join(ASSETS_DIR, 'squad_busy_arrow.png'),
                threshold=0.78, scan_area=DISPATCH_BADGES_AREA,
            ) is not None
        )

    def _is_dispatch_screen(self, screen) -> bool:
        if screen is None:
            return False
        return (
            self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'send_out_btn.png'), threshold=0.80) is not None
            or self._has_dispatch_badges(screen)
        )

    def _wait_for_dispatch_screen(self, timeout: float = 4.0, badge_settle_timeout: float = 0.8):
        cancel_path = os.path.join(ASSETS_DIR, 'gather_conflict_cancel_btn.png')
        confirmed_black_zone = False
        deadline = time.monotonic() + timeout

        def _settle_after_badges(frame):
            if badge_settle_timeout and float(badge_settle_timeout) > 0:
                self._sleep(0.3)
                fresh = self.driver.screenshot()
                if fresh is not None:
                    return fresh
            return frame

        while True:
            self._raise_if_killed()
            disp = self.driver.screenshot()
            if self._is_dispatch_screen(disp):
                if self._has_dispatch_badges(disp):
                    return _settle_after_badges(disp)
                settle_deadline = min(deadline, time.monotonic() + max(0.0, float(badge_settle_timeout)))
                latest = disp
                while True:
                    self._raise_if_killed()
                    remaining_settle = settle_deadline - time.monotonic()
                    if remaining_settle <= 0:
                        return latest
                    self._sleep(min(0.15, remaining_settle))
                    fresh = self.driver.screenshot()
                    if fresh is not None:
                        latest = fresh
                        if self._has_dispatch_badges(fresh):
                            return _settle_after_badges(fresh)
            if disp is not None:
                cancel_pos = self.matcher.find_template(
                    disp, cancel_path, threshold=0.80, scan_area=GATHER_CONFLICT_CANCEL_AREA
                )
                if cancel_pos is not None:
                    texts = self.ocr_engine.extract_texts(disp, GATHER_MODAL_TEXT_AREA)
                    joined = ' '.join(texts)
                    if not confirmed_black_zone and any(kw in joined for kw in GATHER_BLACK_ZONE_KEYWORDS):
                        print("[Gather] Black-zone modal before Dispatch — tapping confirm (602, 1103)")
                        self.driver.tap(
                            GATHER_CONFLICT_CONFIRM_POS[0],
                            GATHER_CONFLICT_CONFIRM_POS[1],
                            jitter=2,
                            sleep_time=0.2,
                        )
                        confirmed_black_zone = True
                        deadline = max(deadline, time.monotonic() + 3.0)
                        self._sleep(0.4)
                        continue
                    print("[Gather] Conflict modal before Dispatch — tapping cancel")
                    self.driver.tap(cancel_pos[0], cancel_pos[1], jitter=2, sleep_time=0.2)
                    self._sleep(0.3)
                    return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._sleep(min(0.3, remaining))

    def _dismiss_march_conflict(self) -> bool:
        """Handle post-send_out_btn confirmation modals (zero OCR on normal dispatches).

        - Black-zone warning: tap green 確定 (602, 1103) and re-check in case an
          other-commander conflict follows or the modal did not dismiss.
        - Other-commander conflict (or persistent/unverifiable modal): tap yellow
          取消 when visible and return True so the caller retries/unwinds."""
        cancel_path = os.path.join(ASSETS_DIR, 'gather_conflict_cancel_btn.png')
        for _ in range(2):
            self._sleep(0.6)
            screen = self.driver.screenshot()
            if screen is None:
                print("[Gather] Screenshot failed while checking march conflict modal")
                return True
            cancel_pos = self.matcher.find_template(
                screen,
                cancel_path,
                threshold=0.80,
                scan_area=GATHER_CONFLICT_CANCEL_AREA,
            )
            if cancel_pos is None:
                return False

            texts = self.ocr_engine.extract_texts(screen, GATHER_MODAL_TEXT_AREA)
            joined = ' '.join(texts)
            if any(kw in joined for kw in GATHER_BLACK_ZONE_KEYWORDS):
                print("[Gather] Black-zone gathering warning detected — tapping confirm (602, 1103)")
                self.driver.tap(
                    GATHER_CONFLICT_CONFIRM_POS[0],
                    GATHER_CONFLICT_CONFIRM_POS[1],
                    jitter=2,
                    sleep_time=0.2,
                )
                continue

            print("[Gather] March conflict modal detected — tapping cancel")
            self.driver.tap(cancel_pos[0], cancel_pos[1], jitter=2, sleep_time=0.2)
            self._sleep(0.4)
            return True

        # Re-check after final confirm tap: if still visible or unverifiable, report blocked
        self._sleep(0.6)
        screen = self.driver.screenshot()
        if screen is None:
            print("[Gather] Screenshot failed re-checking march conflict modal")
            return True
        cancel_pos = self.matcher.find_template(
            screen,
            cancel_path,
            threshold=0.80,
            scan_area=GATHER_CONFLICT_CANCEL_AREA,
        )
        if cancel_pos is not None:
            print("[Gather] Modal persisted after confirm taps — tapping cancel")
            self.driver.tap(cancel_pos[0], cancel_pos[1], jitter=2, sleep_time=0.2)
            self._sleep(0.4)
            return True
        return False

    def _close_dispatch_to_world(self):
        """After cancelling a march conflict, dismiss Dispatch/Mine overlays back to World Map."""
        search_btn_path = os.path.join(ASSETS_DIR, 'search_btn.png')
        send_out_path = os.path.join(ASSETS_DIR, 'send_out_btn.png')
        gather_btn_path = os.path.join(ASSETS_DIR, 'gather_mine_btn.png')
        for _ in range(2):
            self._raise_if_killed()
            screen = self.driver.screenshot()
            if screen is None:
                break
            if self.matcher.find_template(
                screen, search_btn_path, threshold=0.80, scan_area=SEARCH_BTN_AREA
            ) is not None:
                return
            if (self.matcher.find_template(screen, send_out_path, threshold=0.80) is not None
                    or self.matcher.find_template(screen, gather_btn_path, threshold=0.78, scan_area=GATHER_MINE_BTN_AREA) is not None):
                self.driver.press_back()
                self._sleep(0.3)
            else:
                break

    def _open_mine_dispatch_for_level(self, target_lv: int, current_lv=None):
        """Search a single gold mine level and open its Dispatch screen, or return None."""
        gather_btn_path = os.path.join(ASSETS_DIR, 'gather_mine_btn.png')

        self._raise_if_killed()
        if not self._open_search_popup():
            return None

        cur_lv = current_lv if current_lv is not None else self._current_search_level
        adjusted_lv = self._adjust_search_level(target_lv, current_lv=cur_lv)
        if adjusted_lv is None:
            print(f"[Gather] Screenshot failed while adjusting search level to Lv.{target_lv}")
            return None
        self._current_search_level = adjusted_lv
        self.driver.tap(SEARCH_CONFIRM_POS[0], SEARCH_CONFIRM_POS[1], jitter=2, sleep_time=0.3)

        gather_pos = self._poll_template(
            gather_btn_path, timeout=2.5, threshold=0.78, scan_area=GATHER_MINE_BTN_AREA, interval=0.3
        )
        if gather_pos is None:
            print(f"[Gather] Lv.{target_lv} gold mine not found, trying lower level...")
            return None

        self.driver.tap(gather_pos[0], gather_pos[1], jitter=2, sleep_time=0.3)
        disp = self._wait_for_dispatch_screen(timeout=4.0)
        if disp is None:
            print(f"[Gather] Dispatch screen did not open for Lv.{target_lv}, trying lower level...")
            self._close_dispatch_to_world()
            return None
        return disp

    def _notify_avatar_learned(self, squad_id: int, tmpl):
        if tmpl is None or self._on_avatar_learned is None:
            return
        try:
            self._on_avatar_learned(squad_id, tmpl)
        except Exception as e:
            print(f"[-] Avatar learned callback error for Squad {squad_id}: {e}")

    def _scan_dispatch_badges(self, disp, idle_path: str, busy_path: str):
        """Scan configured gather_squads on `disp`; return (selected_squad, badge_diag)."""
        selected_squad = None
        badge_diag = {}
        for squad_id in self.gather_squads:
            self._raise_if_killed()
            slot = DISPATCH_SQUAD_SLOTS.get(squad_id)
            if slot is None:
                continue
            sx1, cx = slot
            badge_roi = (sx1 - 6, 1388, sx1 + 56, 1452)
            is_idle = self.matcher.find_template(disp, idle_path, threshold=0.78, scan_area=badge_roi) is not None
            is_busy = self.matcher.find_template(disp, busy_path, threshold=0.78, scan_area=badge_roi) is not None
            badge_diag[squad_id] = (is_idle, is_busy)
            if is_idle and not is_busy:
                selected_squad = (squad_id, cx)
                break
        return selected_squad, badge_diag

    def run(self, trigger_pos=None, returning_squads=None) -> bool:
        self._raise_if_killed()
        self.logout_detected = False
        self.logout_screen = None
        self.last_gather_info = None
        self.dispatched_squad = None
        self.last_badge_diag = {}
        self.last_failure_reason = None
        self._current_search_level = None
        self._last_world_map_screen = None

        search_pos = self._ensure_world_map()
        if search_pos is None:
            self.last_failure_reason = 'search_btn_not_found'
            best_score = self._best_search_btn_score(self._last_world_map_screen)
            if best_score is not None:
                print(
                    f'[-] [Gather] World map search_btn not found '
                    f'(best_score={best_score:.3f}, threshold=0.80) — aborting gather'
                )
            else:
                print('[-] [Gather] World map search_btn not found — aborting gather')
            return False

        navigated = False
        succeeded = False
        max_conflicts_per_level = 2
        idle_path = os.path.join(ASSETS_DIR, 'squad_idle_zz.png')
        busy_path = os.path.join(ASSETS_DIR, 'squad_busy_arrow.png')
        send_out_path = os.path.join(ASSETS_DIR, 'send_out_btn.png')
        confirm_path = os.path.join(ASSETS_DIR, 'search_confirm_btn.png')

        try:
            self.driver.tap(search_pos[0], search_pos[1])
            navigated = True
            if self._poll_template(confirm_path, timeout=4.0, threshold=0.78, scan_area=SEARCH_CONFIRM_AREA) is None:
                print("[Gather] Search popup did not open on attempt 1 — retrying...")
                self._close_dispatch_to_world()
                self.return_to_home()
                search_pos = self._ensure_world_map()
                if search_pos is None:
                    self.last_failure_reason = 'search_popup_not_opened'
                    print("[Gather] Search popup did not open")
                    return False
                self.driver.tap(search_pos[0], search_pos[1])
                if self._poll_template(confirm_path, timeout=4.0, threshold=0.78, scan_area=SEARCH_CONFIRM_AREA) is None:
                    self.last_failure_reason = 'search_popup_not_opened'
                    print("[Gather] Search popup did not open")
                    return False

            if self._select_gather_gold_card() is False:
                self.last_failure_reason = 'gather_tab_not_found'
                return False

            for target_lv in self.gather_levels:
                for attempt in range(max_conflicts_per_level):
                    self._raise_if_killed()
                    disp = self._open_mine_dispatch_for_level(target_lv)
                    if disp is None:
                        break

                    selected_squad, badge_diag = self._scan_dispatch_badges(disp, idle_path, busy_path)
                    self.last_badge_diag = dict(badge_diag)

                    if selected_squad is None and any(
                        not idle and not busy for idle, busy in badge_diag.values()
                    ):
                        self._sleep(0.4)
                        fresh_disp = self.driver.screenshot()
                        if fresh_disp is not None:
                            selected_squad, badge_diag = self._scan_dispatch_badges(
                                fresh_disp, idle_path, busy_path
                            )
                            self.last_badge_diag = dict(badge_diag)

                    if selected_squad is None and returning_squads:
                        for ret_sid in returning_squads:
                            if ret_sid in self.gather_squads and ret_sid in DISPATCH_SQUAD_SLOTS:
                                selected_squad = (ret_sid, DISPATCH_SQUAD_SLOTS[ret_sid][1])
                                print(f"[Gather] No IDLE squad — redirecting returning Squad {ret_sid}")
                                break

                    if selected_squad is None:
                        self.last_failure_reason = 'all_busy'
                        diag_str = ', '.join(
                            f'sq{sid}:(idle={idle},busy={busy})'
                            for sid, (idle, busy) in badge_diag.items()
                        )
                        print(f"[Gather] Configured squads {self.gather_squads} are all busy [{diag_str}]")
                        return False

                    squad_id, cx = selected_squad
                    self.driver.tap(cx, 1445, jitter=2, sleep_time=0.2)
                    self._sleep(0.4)
                    disp_after = self.driver.screenshot()
                    self._notify_avatar_learned(
                        squad_id, extract_hero_leader_template(disp_after, squad_id=squad_id)
                    )

                    if not self.wait_and_click(send_out_path, timeout=3):
                        self.last_failure_reason = 'send_out_btn_not_found'
                        print(f"[Gather] Failed to tap send_out_btn for Squad {squad_id}")
                        return False

                    if self._dismiss_march_conflict():
                        print(
                            f"[Gather] Conflict on Lv.{target_lv} gold mine "
                            f"(attempt {attempt + 1}/{max_conflicts_per_level}) — re-searching..."
                        )
                        self._close_dispatch_to_world()
                        continue

                    self.dispatched_squad = squad_id
                    self.last_gather_info = f'Squad {squad_id} -> Gold Lv.{target_lv}'
                    print(f"[Gather] Dispatched {self.last_gather_info}")
                    self._notify(f'⛏️ Squad {squad_id} sent to Lv.{target_lv} Gold Mine')
                    succeeded = True
                    return True

            self.last_failure_reason = 'no_mine_found'
            print(f"[Gather] No available gold mine found (levels={self.gather_levels})")
            return False
        finally:
            if navigated and not succeeded:
                self._cleanup_gather_ui()


class LearnSquadsTask(GatherGoldTask):
    """Fast 採集 → 農田 flow (1-shot OCR to reach Lv.10, then direct taps)
    to open Dispatch screen (never dispatching) and capture leader avatars for
    Squads 1, 2, 3, 4."""

    def __init__(
        self,
        driver,
        gather_levels=None,
        on_avatar_learned=None,
        kill_event=None,
        squad_ids=(1, 2, 3, 4),
    ):
        self.squad_ids = tuple(squad_ids)
        super().__init__(
            driver,
            gather_squads=list(self.squad_ids),
            gather_levels=gather_levels,
            on_avatar_learned=on_avatar_learned,
            kill_event=kill_event,
        )

    def _select_gather_farm_card(self) -> bool:
        """Locate the Gather tab via OCR, then tap the Farm (農田) card inside the Search popup."""
        if not self._tap_gather_tab():
            return False
        self._sleep(0.2)
        self.driver.tap(SEARCH_FARM_CARD_POS[0], SEARCH_FARM_CARD_POS[1], jitter=2, sleep_time=0.2)
        self._sleep(0.2)
        return True

    def _open_farm_dispatch(self):
        """OCR current Farm slider level once to set Lv.10 (fallback +9 on OCR miss),
        then search up to 5 levels (10 -> 9 -> 8 -> 7 -> 6) with direct taps, tap
        gather_mine_btn.png, and wait for Dispatch screen."""
        confirm_path = os.path.join(ASSETS_DIR, 'search_confirm_btn.png')
        gather_btn_path = os.path.join(ASSETS_DIR, 'gather_mine_btn.png')

        # OCR current slider level once and adjust directly to Lv.10 (falls back to +9 on OCR miss)
        if self._adjust_search_level(10, current_lv=None) is None:
            print("[LearnSquads] Screenshot failed while adjusting Farm search level")
            return None

        for step in range(5):
            self._raise_if_killed()
            print(f"[LearnSquads] Farm search step {step + 1}/5...")
            if step > 0:
                if self.check_exists(confirm_path, threshold=0.78, scan_area=SEARCH_CONFIRM_AREA) is None:
                    search_pos = self.check_exists(
                        os.path.join(ASSETS_DIR, 'search_btn.png'), threshold=0.80, scan_area=SEARCH_BTN_AREA
                    )
                    if search_pos is None:
                        return None
                    self.driver.tap(search_pos[0], search_pos[1])
                    if self._poll_template(confirm_path, timeout=4.0, threshold=0.78, scan_area=SEARCH_CONFIRM_AREA) is None:
                        return None
                    if self._select_gather_farm_card() is False:
                        return None
                self.driver.tap(SEARCH_MINUS_POS[0], SEARCH_MINUS_POS[1], jitter=2, sleep_time=0.15)

            self.driver.tap(SEARCH_CONFIRM_POS[0], SEARCH_CONFIRM_POS[1], jitter=2, sleep_time=0.3)
            gather_pos = self._poll_template(
                gather_btn_path, timeout=1.5, threshold=0.78, scan_area=GATHER_MINE_BTN_AREA, interval=0.3
            )
            if gather_pos is None:
                if self.check_exists(confirm_path, threshold=0.78, scan_area=SEARCH_CONFIRM_AREA) is not None:
                    print(
                        f"[LearnSquads] Farm search step {step + 1}/5: search popup remained open "
                        "(no farm at this level), stepping down..."
                    )
                else:
                    print(
                        f"[LearnSquads] Farm search step {step + 1}/5: search popup closed without "
                        "gather_mine_btn — tapping center (450, 800)"
                    )
                    self.driver.tap(450, 800, jitter=2, sleep_time=0.3)
                    gather_pos = self._poll_template(
                        gather_btn_path, timeout=1.2, threshold=0.78, scan_area=GATHER_MINE_BTN_AREA, interval=0.3
                    )
            if gather_pos is None:
                continue

            self.driver.tap(gather_pos[0], gather_pos[1], jitter=2, sleep_time=0.3)
            disp = self._wait_for_dispatch_screen(timeout=4.0)
            if disp is not None:
                return disp
            self._close_dispatch_to_world()
        return None

    def run(self, trigger_pos=None):
        self._raise_if_killed()
        self.logout_detected = False
        self.logout_screen = None
        learned = {}

        search_pos = self._ensure_world_map()
        if search_pos is None:
            return learned

        navigated = False
        try:
            self.driver.tap(search_pos[0], search_pos[1])
            navigated = True
            confirm_path = os.path.join(ASSETS_DIR, 'search_confirm_btn.png')
            if self._poll_template(confirm_path, timeout=4.0, threshold=0.78, scan_area=SEARCH_CONFIRM_AREA) is None:
                print("[LearnSquads] Search popup did not open")
                return learned

            if self._select_gather_farm_card() is False:
                return learned
            disp = self._open_farm_dispatch()
            if disp is None:
                print("[LearnSquads] Could not open Dispatch screen")
                return learned

            idle_path = os.path.join(ASSETS_DIR, 'squad_idle_zz.png')
            prev_hero = extract_hero_leader_template(disp)

            for sid in self.squad_ids:
                self._raise_if_killed()
                slot = DISPATCH_SQUAD_SLOTS.get(sid)
                if slot is None:
                    continue
                sx1, cx = slot
                badge_roi = (sx1 - 6, 1388, sx1 + 56, 1452)
                is_idle = self.matcher.find_template(disp, idle_path, threshold=0.78, scan_area=badge_roi) is not None

                self.driver.tap(cx, 1445, jitter=2, sleep_time=0.2)
                self._sleep(0.4)
                after = self.driver.screenshot()
                if not self._is_dispatch_screen(after):
                    continue
                tmpl = extract_hero_leader_template(after, squad_id=sid)
                if tmpl is None:
                    continue

                hero_changed = (
                    prev_hero is None
                    or float(np.mean(np.abs(tmpl.astype(np.int16) - prev_hero.astype(np.int16)))) > 5.0
                )
                if is_idle or hero_changed:
                    learned[sid] = tmpl
                    prev_hero = tmpl
                    self._notify_avatar_learned(sid, tmpl)
                    print(f"[LearnSquads] Captured Squad {sid} leader avatar")

            return learned
        finally:
            if navigated:
                self._cleanup_gather_ui()


MAX_DISPATCH_GATHER_SECONDS = 24 * 3600  # 24h: no gold mine gather lasts > 24h
MAX_DISPATCH_MARCH_SECONDS = 3600        # 1h: gold mine march is seconds to a few minutes


def parse_hms_seconds(text: str):
    """Parse an HH:MM:SS duration string into total seconds, or return None."""
    if not text:
        return None
    m = re.search(r'(\d{1,2})\s*:\s*(\d{2})\s*:\s*(\d{2})', str(text))
    if not m:
        return None
    h, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if mm >= 60 or ss >= 60:
        return None
    return h * 3600 + mm * 60 + ss


def extract_dispatch_durations(txts):
    """Parse (gather_seconds, march_seconds) from Dispatch screen OCR texts.

    Collects valid HH:MM:SS matches in order (ignoring YYYY-MM-DD HH:MM timestamps
    which only contain one colon). Returns (None, 0) if no valid gather duration
    is found or if gather duration exceeds MAX_DISPATCH_GATHER_SECONDS. Anomalous
    march durations (> MAX_DISPATCH_MARCH_SECONDS, e.g. upside-down OCR like
    '97:00:00') are discarded as 0 so they never inflate projected finish time."""
    durations = []
    for txt in (txts or []):
        for m in re.finditer(r'(\d{1,2})\s*:\s*(\d{2})\s*:\s*(\d{2})', str(txt)):
            h, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if mm >= 60 or ss >= 60:
                continue
            durations.append(h * 3600 + mm * 60 + ss)
    if not durations:
        return None, 0
    gather_sec = durations[0]
    if gather_sec > MAX_DISPATCH_GATHER_SECONDS:
        return None, 0
    march_sec = durations[1] if len(durations) >= 2 else 0
    if march_sec > MAX_DISPATCH_MARCH_SECONDS:
        print(
            f"[MondayGather] Warning: ignoring implausible march duration {march_sec}s "
            f"(>{MAX_DISPATCH_MARCH_SECONDS}s) from OCR={txts}"
        )
        march_sec = 0
    return gather_sec, march_sec


def extract_dispatch_march_seconds(txts):
    """Parse march duration (seconds) from Dispatch screen OCR texts, or return None.

    On standard gather Dispatch screens, OCR yields [gather_hms, march_hms] where
    the march timer is the final HH:MM:SS (on the '出征' button). If only a single
    HH:MM:SS is visible and within MAX_DISPATCH_MARCH_SECONDS, return it as fallback."""
    durations = []
    for txt in (txts or []):
        for m in re.finditer(r'(\d{1,2})\s*:\s*(\d{2})\s*:\s*(\d{2})', str(txt)):
            h, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if mm >= 60 or ss >= 60:
                continue
            durations.append(h * 3600 + mm * 60 + ss)
    if not durations:
        return None
    if len(durations) >= 2:
        march_sec = durations[-1]
        if march_sec <= MAX_DISPATCH_MARCH_SECONDS:
            return march_sec
        return None
    if durations[0] <= MAX_DISPATCH_MARCH_SECONDS:
        return durations[0]
    return None


def read_sidebar_status_and_remaining(screen, avatar_pos, ocr_engine):
    """Read both status text (e.g. '採集中') and remaining HH:MM:SS seconds from
    the World Map sidebar right of squad avatar center (cx, cy).

    Uses widened vertical ROI (95, cy-42, 255, cy+48) so both 69x69 and 58x40
    learned avatars capture both status and countdown cleanly."""
    if (screen is None or avatar_pos is None or ocr_engine is None
            or not hasattr(screen, 'shape') or len(screen.shape) < 2):
        return '', None
    h, w = screen.shape[:2]
    _, cy = int(avatar_pos[0]), int(avatar_pos[1])
    x1 = min(95, w)
    x2 = min(255, w)
    y1 = max(0, cy - 42)
    y2 = min(h, cy + 48)
    if x2 <= x1 or y2 <= y1:
        return '', None
    txts = ocr_engine.extract_texts(screen, (x1, y1, x2, y2)) or []
    joined = ' '.join(str(t) for t in txts)
    rem = None
    for txt in txts:
        sec = parse_hms_seconds(txt)
        if sec is not None:
            rem = sec
            break
    return joined, rem


def read_sidebar_remaining_seconds(screen, avatar_pos, ocr_engine):
    """Read remaining HH:MM:SS seconds from the World Map sidebar timer to the
    right of squad avatar center (cx, cy). Returns seconds or None."""
    _, rem = read_sidebar_status_and_remaining(screen, avatar_pos, ocr_engine)
    return rem


class MondayGatherTask(GatherGoldTask):
    """Overnight VS-prep gold gather: redirect target_squad (even if currently
    busy) to a Gold Mine whose gather + march duration finishes after target_dt
    (in PC local time)."""

    def __init__(
        self,
        driver,
        target_squad: int,
        target_dt: datetime,
        gather_levels=None,
        on_avatar_learned=None,
        kill_event=None,
        now_fn=None,
    ):
        self.target_squad = int(target_squad)
        self.target_dt = target_dt
        self._now_fn = now_fn or datetime.now
        super().__init__(
            driver,
            gather_squads=[self.target_squad],
            gather_levels=gather_levels,
            on_avatar_learned=on_avatar_learned,
            kill_event=kill_event,
        )

    def run(self, trigger_pos=None) -> bool:
        self._raise_if_killed()
        self.last_gather_info = None
        self.dispatched_squad = None
        self.last_badge_diag = {}
        self._current_search_level = None

        slot = DISPATCH_SQUAD_SLOTS.get(self.target_squad)
        if slot is None:
            print(f"[MondayGather] Invalid target_squad={self.target_squad}")
            return False
        _, cx = slot

        search_pos = self._ensure_world_map()
        if search_pos is None:
            return False

        navigated = False
        succeeded = False
        max_conflicts_per_level = 2
        send_out_path = os.path.join(ASSETS_DIR, 'send_out_btn.png')
        confirm_path = os.path.join(ASSETS_DIR, 'search_confirm_btn.png')

        try:
            self.driver.tap(search_pos[0], search_pos[1])
            navigated = True
            if self._poll_template(confirm_path, timeout=4.0, threshold=0.78, scan_area=SEARCH_CONFIRM_AREA) is None:
                print("[MondayGather] Search popup did not open")
                return False

            if self._select_gather_gold_card() is False:
                return False

            for target_lv in self.gather_levels:
                for attempt in range(max_conflicts_per_level):
                    self._raise_if_killed()
                    disp = self._open_mine_dispatch_for_level(target_lv)
                    if disp is None:
                        break

                    # Select target squad directly regardless of idle/busy badge
                    self.driver.tap(cx, 1445, jitter=2, sleep_time=0.2)
                    self._sleep(0.4)
                    disp_after = self.driver.screenshot()
                    self._notify_avatar_learned(
                        self.target_squad,
                        extract_hero_leader_template(disp_after, squad_id=self.target_squad),
                    )
                    if disp_after is None:
                        print(f"[MondayGather] Screenshot failed on Dispatch for Squad {self.target_squad}")
                        self._close_dispatch_to_world()
                        break

                    txts = self.ocr_engine.extract_texts(disp_after, DISPATCH_TIME_OCR_AREA)
                    gather_sec, march_sec = extract_dispatch_durations(txts)
                    if gather_sec is None:
                        print(
                            f"[MondayGather] Warning: could not parse duration from OCR={txts} "
                            f"on Lv.{target_lv}"
                        )
                        self._close_dispatch_to_world()
                        break

                    projected_finish = self._now_fn() + timedelta(seconds=gather_sec + march_sec)
                    print(
                        f"[MondayGather] Squad {self.target_squad} on Lv.{target_lv} Gold: "
                        f"gather={gather_sec}s + march={march_sec}s -> est "
                        f"{projected_finish:%Y-%m-%d %H:%M} (target {self.target_dt:%Y-%m-%d %H:%M})"
                    )
                    if projected_finish <= self.target_dt:
                        print(f"[MondayGather] Lv.{target_lv} finishes too early — trying next level...")
                        self._close_dispatch_to_world()
                        break

                    if not self.wait_and_click(send_out_path, timeout=3):
                        print(f"[MondayGather] Failed to tap send_out_btn for Squad {self.target_squad}")
                        return False

                    if self._dismiss_march_conflict():
                        print(
                            f"[MondayGather] Conflict on Lv.{target_lv} gold mine "
                            f"(attempt {attempt + 1}/{max_conflicts_per_level}) — re-searching..."
                        )
                        self._close_dispatch_to_world()
                        continue

                    self.dispatched_squad = self.target_squad
                    self.last_gather_info = (
                        f'Monday Squad {self.target_squad} -> Gold Lv.{target_lv} '
                        f'(est {projected_finish:%H:%M})'
                    )
                    print(f"[MondayGather] Dispatched {self.last_gather_info}")
                    self._notify(
                        f'🌙 Monday Gather: Squad {self.target_squad} -> Lv.{target_lv} '
                        f'Gold Mine (est. finish {projected_finish:%H:%M})'
                    )
                    succeeded = True
                    return True

            print(
                f"[MondayGather] No qualifying gold mine found for Squad {self.target_squad} "
                f"(levels={self.gather_levels})"
            )
            return False
        finally:
            if navigated and not succeeded:
                self._cleanup_gather_ui()


class RecallGatheringSquadTask(BaseTask):
    """Tap a gathering squad's blue recall button on the World Map sidebar."""

    def __init__(
        self,
        driver,
        squad_id: int,
        avatar_pos,
        screen=None,
        avatar_template=None,
        kill_event=None,
        reason: str = '',
        min_remaining_seconds: int = RECALL_MIN_REMAINING_SECONDS,
    ):
        super().__init__(driver, kill_event=kill_event)
        self.squad_id = int(squad_id)
        self.avatar_pos = avatar_pos
        self._initial_screen = screen
        self._avatar_template = avatar_template
        self.reason = (reason or '').strip()
        self.min_remaining_seconds = max(0, int(min_remaining_seconds or 0))

    def run(self, trigger_pos=None) -> bool:
        self._raise_if_killed()
        if self._avatar_template is not None:
            img = self.driver.screenshot()
            if img is None:
                return False
            live_pos = self.matcher.find_template_img(
                img,
                self._avatar_template,
                threshold=0.80,
                scan_area=SQUAD_RECALL_AVATAR_AREA,
            )
            if live_pos is None:
                print(f"[Recall] Squad {self.squad_id} no longer on sidebar (already returned) — skipping tap")
                return False
            avatar_center = (int(live_pos[0]), int(live_pos[1]))
        else:
            img = self._initial_screen if self._initial_screen is not None else self.driver.screenshot()
            if img is None or self.avatar_pos is None:
                return False
            avatar_center = (int(self.avatar_pos[0]), int(self.avatar_pos[1]))

        # Always confirm via OCR that this squad is currently gathering before tapping recall
        status_txt, rem_sec = read_sidebar_status_and_remaining(img, avatar_center, self.ocr_engine)
        if not any(kw in status_txt for kw in GATHERING_STATUS_KEYWORDS):
            print(
                f"[Recall] Squad {self.squad_id} sidebar status={status_txt!r} "
                "is not gathering — skipping recall tap"
            )
            return False
        if (
            self.min_remaining_seconds > 0
            and rem_sec is not None
            and rem_sec < self.min_remaining_seconds
        ):
            print(
                f"[Recall] Squad {self.squad_id} remaining time {rem_sec}s "
                f"(< {self.min_remaining_seconds}s) — skipping recall tap"
            )
            return False

        _, cy = avatar_center
        h = img.shape[0]
        recall_area = (
            SQUAD_RECALL_X_RANGE[0],
            max(0, cy - 30),
            SQUAD_RECALL_X_RANGE[1],
            min(h, cy + 45),
        )
        recall_pos = self.matcher.find_template(
            img,
            os.path.join(ASSETS_DIR, 'squad_recall_btn.png'),
            threshold=0.80,
            scan_area=recall_area,
        )
        tap_pos = recall_pos if recall_pos is not None else (SQUAD_RECALL_FALLBACK_X, cy)
        print(f"[Recall] Tapping recall for Squad {self.squad_id} at {tap_pos} (matched={recall_pos is not None})")
        self.driver.tap(tap_pos[0], tap_pos[1], jitter=2, sleep_time=0.3)
        msg = (
            f"↩️ Recalled gathering Squad {self.squad_id} ({self.reason})"
            if self.reason
            else f"↩️ Recalled gathering Squad {self.squad_id}"
        )
        self._notify(msg)
        return True


ALLIANCE_ENTRY_TEMPLATE = 'alliance_entry.png'
ALLIANCE_TECH_LIKE_ICON_TEMPLATE = 'alliance_tech_like_icon.png'
CONTRIBUTE_BTN_TEMPLATE = 'contribute_btn.png'
GENERAL_CLOSE_BTN_TEMPLATE = 'general_close_btn.png'
ALLIANCE_MENU_BUTTONS_AREA = (40, 700, 860, 1420)
ALLIANCE_TECH_TREE_AREA = (45, 320, 855, 1130)
ALLIANCE_TECH_COUNT_OCR_AREA = (450, 1080, 820, 1160)
ALLIANCE_TECH_CONTRIBUTE_BTN_AREA = (450, 1130, 820, 1280)
ALLIANCE_TECH_DETAIL_CLOSE_AREA = (760, 235, 895, 340)
ALLIANCE_TECH_PAGE_CLOSE_AREA = (760, 140, 895, 240)
ALLIANCE_TECH_MAX_DONATIONS = 50


def parse_alliance_tech_donations(texts):
    """Parse remaining/total normal alliance tech donations (e.g. '捐献次数:14/30').

    Returns (remaining, total) where either may be None if not recognized.
    """
    if not texts:
        return None, None
    candidates = [str(t) for t in texts if t is not None]
    joined = ' '.join(candidates)
    for text in candidates + [joined]:
        m = re.search(r'(\d+)\s*/\s*(\d+)', text)
        if m:
            rem = int(m.group(1))
            tot = int(m.group(2))
            if 0 < tot <= ALLIANCE_TECH_MAX_DONATIONS and 0 <= rem <= tot:
                return rem, tot
    for text in candidates + [joined]:
        m = re.search(r'(?:捐献次数|捐獻次數|次数|次數)\D*(\d+)', text)
        if m:
            rem = int(m.group(1))
            if 0 <= rem <= ALLIANCE_TECH_MAX_DONATIONS:
                return rem, None
    return None, None


class AllianceDonateTask(BaseTask):
    """Open Alliance -> 同盟科技 -> recommended tech -> normal donations only, then return to home/world."""

    def __init__(self, driver, kill_event=None):
        super().__init__(driver, kill_event=kill_event)
        self.last_donated_count = 0
        self.last_remaining_before = None
        self.last_total = None
        self.last_donate_info = None

    def _find_ocr_center(self, screen, target_text: str, scan_area=None):
        if screen is None or not target_text or self.ocr_engine is None:
            return None
        needle = str(target_text).strip().lower()
        if not needle:
            return None
        find_any = getattr(self.ocr_engine, 'find_any_keyword_center', None)
        if callable(find_any):
            try:
                return find_any(
                    screen,
                    (needle,),
                    scan_area=scan_area,
                    case_sensitive=False,
                )
            except TypeError:
                pass
        extract_items = getattr(self.ocr_engine, 'extract_items', None)
        if callable(extract_items):
            try:
                items = extract_items(screen, scan_area=scan_area)
            except TypeError:
                items = None
            if items is not None:
                for text, xyxy, _sc in items:
                    if needle in str(text).lower() and xyxy is not None and len(xyxy) == 4:
                        return ((int(xyxy[0]) + int(xyxy[2])) // 2, (int(xyxy[1]) + int(xyxy[3])) // 2)
                return None
        run_ocr = getattr(self.ocr_engine, '_run_ocr', None)
        if callable(run_ocr):
            from vision.ocr import _box_to_xyxy, _crop_image
            cropped, off_x, off_y = _crop_image(screen, scan_area)
            if cropped is not None:
                try:
                    res = run_ocr(cropped)
                except Exception as exc:
                    print(f"[-] [Donate] OCR failed: {exc}")
                    res = None
                txts = getattr(res, 'txts', None) if res is not None else None
                boxes = getattr(res, 'boxes', None) if res is not None else None
                if txts is not None and boxes is not None:
                    for text, box in zip(txts, boxes):
                        if needle in str(text).lower():
                            xyxy = _box_to_xyxy(box, off_x, off_y)
                            if xyxy is not None:
                                return ((xyxy[0] + xyxy[2]) // 2, (xyxy[1] + xyxy[3]) // 2)
                    return None
        get_pos = getattr(self.ocr_engine, 'get_text_position', None)
        if callable(get_pos):
            xyxy = get_pos(screen, target_text, scan_area=scan_area)
            if xyxy is not None and len(xyxy) == 4:
                return ((int(xyxy[0]) + int(xyxy[2])) // 2, (int(xyxy[1]) + int(xyxy[3])) // 2)
        return None

    def _poll_ocr_any_center(self, target_texts, scan_area=None, timeout: float = 4.0, interval: float = 0.4):
        targets = [str(t) for t in (target_texts or ()) if str(t).strip()]
        if not targets or self.ocr_engine is None:
            return None
        stripped_targets = [t.strip() for t in targets]
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            self._raise_if_killed()
            screen = self.driver.screenshot()
            if screen is not None:
                find_any = getattr(self.ocr_engine, 'find_any_keyword_center', None)
                if callable(find_any):
                    try:
                        pos = find_any(
                            screen,
                            stripped_targets,
                            scan_area=scan_area,
                            case_sensitive=False,
                        )
                    except TypeError:
                        pos = None
                    else:
                        if pos is not None:
                            return pos
                        pos = False
                else:
                    pos = None
                if pos is None:
                    for target in targets:
                        found = self._find_ocr_center(screen, target, scan_area=scan_area)
                        if found is not None:
                            return found
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._sleep(min(interval, remaining))

    def _poll_template_with_screen(
        self,
        template_path: str,
        timeout: float = 3.5,
        threshold: float = 0.82,
        scan_area=None,
        interval: float = 0.4,
        use_color: bool = False,
    ):
        if not template_path or not os.path.isfile(template_path):
            return None, None
        deadline = time.monotonic() + max(0.0, float(timeout))
        last_screen = None
        while True:
            self._raise_if_killed()
            screen = self.driver.screenshot()
            if screen is not None:
                last_screen = screen
                if use_color and hasattr(self.matcher, 'find_template_color'):
                    pos = self.matcher.find_template_color(
                        screen, template_path, threshold=threshold, scan_area=scan_area
                    )
                else:
                    pos = self.matcher.find_template(
                        screen, template_path, threshold=threshold, scan_area=scan_area
                    )
                if pos is not None:
                    return pos, screen
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, last_screen
            self._sleep(min(interval, remaining))

    def _cleanup_to_home(self, opened_detail: bool, opened_tech: bool, opened_alliance: bool) -> bool:
        """Best-effort unwind from Alliance Tech modals/menu back to Base/World.

        Never checks kill_event and never raises so cleanup cannot mask errors or TaskKilled.
        """
        if getattr(self, 'logout_detected', False):
            return False
        if not (opened_detail or opened_tech or opened_alliance):
            return True
        close_path = os.path.join(ASSETS_DIR, GENERAL_CLOSE_BTN_TEMPLATE)
        back_path = os.path.join(ASSETS_DIR, 'go_back_btn.png')
        base_path = os.path.join(ASSETS_DIR, 'base_btn.png')
        world_path = os.path.join(ASSETS_DIR, 'world_btn.png')
        has_close = os.path.isfile(close_path)

        try:
            if opened_detail and has_close:
                screen = self.driver.screenshot()
                if screen is not None:
                    if self._check_logout_overlay(screen):
                        return False
                    pos = self.matcher.find_template(
                        screen, close_path, threshold=0.80, scan_area=ALLIANCE_TECH_DETAIL_CLOSE_AREA
                    )
                    if pos is not None:
                        self.driver.tap(pos[0], pos[1])
                        time.sleep(0.5)

            if opened_tech and has_close:
                screen = self.driver.screenshot()
                if screen is not None:
                    if self._check_logout_overlay(screen):
                        return False
                    pos = self.matcher.find_template(
                        screen, close_path, threshold=0.80, scan_area=ALLIANCE_TECH_PAGE_CLOSE_AREA
                    )
                    if pos is not None:
                        self.driver.tap(pos[0], pos[1])
                        time.sleep(0.6)

            for _ in range(5):
                screen = self.driver.screenshot()
                if screen is None:
                    break
                if self._check_logout_overlay(screen):
                    return False
                if has_close:
                    close_pos = self.matcher.find_template(screen, close_path, threshold=0.80)
                    if close_pos is not None:
                        self.driver.tap(close_pos[0], close_pos[1])
                        time.sleep(0.5)
                        continue
                back_pos = self._find_unobstructed_template(screen, back_path, threshold=0.80)
                if back_pos is not None:
                    self.driver.tap(back_pos[0], back_pos[1])
                    time.sleep(0.5)
                    continue
                if (
                    self._find_unobstructed_template(screen, base_path, threshold=0.82) is not None
                    or self._find_unobstructed_template(screen, world_path, threshold=0.82) is not None
                ):
                    return True
                if hasattr(self.driver, 'press_back'):
                    self.driver.press_back()
                    time.sleep(0.5)
                else:
                    break
        except Exception as exc:
            print(f"[-] [Donate] Cleanup error: {exc}")
            return False
        return False

    def run(self, trigger_pos=None, max_count=None) -> bool:
        self._raise_if_killed()
        self.logout_detected = False
        self.logout_screen = None
        self.last_donated_count = 0
        self.last_remaining_before = None
        self.last_total = None
        self.last_donate_info = None

        entry_path = os.path.join(ASSETS_DIR, ALLIANCE_ENTRY_TEMPLATE)
        if trigger_pos is not None:
            entry_pos = (int(trigger_pos[0]), int(trigger_pos[1]))
        else:
            if not os.path.isfile(entry_path):
                print(f"[-] [Donate] Missing template: {entry_path}")
                return False
            screen = self.driver.screenshot()
            if screen is None:
                return False
            entry_pos = self.matcher.find_template(screen, entry_path, threshold=0.80)
            if entry_pos is None:
                print('[-] [Donate] alliance_entry.png not found on screen.')
                return False

        opened_alliance = False
        opened_tech = False
        opened_detail = False
        try:
            print(f"[*] [Donate] Tapping alliance_entry at {entry_pos}...")
            self.driver.tap(entry_pos[0], entry_pos[1])
            opened_alliance = True
            self._sleep(1.5)

            tech_pos = self._poll_ocr_any_center(
                ('同盟科技',),
                scan_area=ALLIANCE_MENU_BUTTONS_AREA,
                timeout=4.0,
                interval=0.4,
            )
            if tech_pos is None:
                print('[-] [Donate] 同盟科技 not found via OCR.')
                return False

            print(f"[*] [Donate] Tapping 同盟科技 at {tech_pos}...")
            self.driver.tap(tech_pos[0], tech_pos[1])
            opened_tech = True
            self._sleep(1.2)

            like_path = os.path.join(ASSETS_DIR, ALLIANCE_TECH_LIKE_ICON_TEMPLATE)
            like_pos, _ = self._poll_template_with_screen(
                like_path,
                timeout=3.5,
                threshold=0.82,
                scan_area=ALLIANCE_TECH_TREE_AREA,
                interval=0.4,
            )
            if like_pos is None:
                print('[-] [Donate] Recommended tech thumbs-up icon not found.')
                return False

            print(f"[*] [Donate] Tapping recommended tech icon at {like_pos}...")
            self.driver.tap(like_pos[0], like_pos[1])
            opened_detail = True
            self._sleep(1.0)

            contribute_path = os.path.join(ASSETS_DIR, CONTRIBUTE_BTN_TEMPLATE)
            contribute_pos, detail_screen = self._poll_template_with_screen(
                contribute_path,
                timeout=3.0,
                threshold=0.85,
                scan_area=ALLIANCE_TECH_CONTRIBUTE_BTN_AREA,
                interval=0.4,
                use_color=True,
            )
            if detail_screen is None:
                detail_screen = self.driver.screenshot()

            txts = []
            if detail_screen is not None and self.ocr_engine is not None and hasattr(self.ocr_engine, 'extract_texts'):
                try:
                    txts = self.ocr_engine.extract_texts(detail_screen, ALLIANCE_TECH_COUNT_OCR_AREA) or []
                except Exception as exc:
                    print(f"[-] [Donate] Donation count OCR error: {exc}")

            remaining, total = parse_alliance_tech_donations(txts)
            self.last_remaining_before = remaining
            self.last_total = total
            print(
                f"[*] [Donate] Normal donations OCR={txts!r} -> "
                f"{remaining}/{total if total is not None else '?'}"
            )

            if remaining is None:
                print('[-] [Donate] Could not parse remaining normal donation count.')
                return False

            denom = f"/{total}" if total is not None else ''
            if remaining == 0:
                self.last_donated_count = 0
                self.last_donate_info = f"0{denom}"
                self._notify(f"🤝 Alliance Tech normal donate: 0{denom} remaining (already done).")
                return True

            if contribute_pos is None:
                print('[-] [Donate] contribute_btn.png not matched — skipping normal donations.')
                return False

            limit = None
            if isinstance(max_count, int) and not isinstance(max_count, bool) and max_count > 0:
                limit = int(max_count)
            target_taps = min(remaining, limit) if limit is not None else remaining

            print(f"[*] [Donate] Tapping contribute_btn at {contribute_pos} x{target_taps}...")
            for _ in range(target_taps):
                self._raise_if_killed()
                self.driver.tap(contribute_pos[0], contribute_pos[1])
                self.last_donated_count += 1
                self._sleep(0.15)
            self._sleep(0.5)

            self.last_donate_info = f"{self.last_donated_count}{denom}"
            self._notify(f"🤝 Alliance Tech normal donate: donated {self.last_donated_count}{denom}.")
            return True
        finally:
            self._cleanup_to_home(opened_detail, opened_tech, opened_alliance)


class AllianceGatherTask(GatherGoldTask):
    """S2 Alliance resource dig point: tap the bottom-left blue pickaxe shortcut,
    tap the centered resource tile, tap the green gather_mine_btn, and dispatch an
    idle squad from the independently configured alliance_gather_squads list."""

    def __init__(
        self,
        driver,
        alliance_gather_squads=None,
        on_avatar_learned=None,
        kill_event=None,
    ):
        squads = (
            list(alliance_gather_squads)
            if alliance_gather_squads is not None
            else list(DEFAULT_ALLIANCE_GATHER_SQUADS)
        )
        super().__init__(
            driver,
            gather_squads=squads,
            on_avatar_learned=on_avatar_learned,
            kill_event=kill_event,
        )

    @property
    def alliance_gather_squads(self):
        return self.gather_squads

    @alliance_gather_squads.setter
    def alliance_gather_squads(self, value):
        self.gather_squads = list(value) if value is not None else list(DEFAULT_ALLIANCE_GATHER_SQUADS)

    @staticmethod
    def _screen_center(screen=None):
        if screen is not None and hasattr(screen, 'shape') and len(screen.shape) >= 2:
            h, w = int(screen.shape[0]), int(screen.shape[1])
            if w > 0 and h > 0:
                return (w // 2, h // 2)
        w = int(getattr(_config, 'SCREEN_WIDTH', 900) or 900)
        h = int(getattr(_config, 'SCREEN_HEIGHT', 1600) or 1600)
        return (w // 2, h // 2)

    def run(self, trigger_pos=None, gathering_squads=None, preempt_tiers=None) -> bool:
        self._raise_if_killed()
        self.logout_detected = False
        self.logout_screen = None
        self.last_gather_info = None
        self.dispatched_squad = None
        self.last_badge_diag = {}
        self.last_failure_reason = None

        if not self.gather_squads:
            self.last_failure_reason = 'no_squads_configured'
            print('[-] [AllianceGather] No squads configured — aborting')
            return False

        btn_path = os.path.join(ASSETS_DIR, 'alliance_gather_btn.png')
        if trigger_pos is None:
            trigger_pos = self.check_exists(
                btn_path,
                threshold=ALLIANCE_GATHER_BTN_THRESHOLD,
                scan_area=ALLIANCE_GATHER_BTN_AREA,
            )
            if trigger_pos is None:
                self.last_failure_reason = 'icon_not_found'
                print('[-] [AllianceGather] Bottom-left pickaxe shortcut not found')
                return False

        gather_btn_path = os.path.join(ASSETS_DIR, 'gather_mine_btn.png')
        idle_path = os.path.join(ASSETS_DIR, 'squad_idle_zz.png')
        busy_path = os.path.join(ASSETS_DIR, 'squad_busy_arrow.png')
        send_out_path = os.path.join(ASSETS_DIR, 'send_out_btn.png')

        navigated = False
        succeeded = False
        try:
            self.driver.tap(trigger_pos[0], trigger_pos[1], jitter=2, sleep_time=0.5)
            navigated = True
            self._sleep(0.7)

            # Jump camera settles on the alliance resource point at screen center;
            # tap center (up to 2 attempts) until the green pickaxe button appears.
            gather_pos = None
            for attempt in range(2):
                self._raise_if_killed()
                screen = self.driver.screenshot()
                if screen is not None:
                    gather_pos = self.matcher.find_template(
                        screen,
                        gather_btn_path,
                        threshold=0.78,
                        scan_area=GATHER_MINE_BTN_AREA,
                    )
                    if gather_pos is not None:
                        break
                cx, cy = self._screen_center(screen)
                self.driver.tap(cx, cy, jitter=2, sleep_time=0.3)
                gather_pos = self._poll_template(
                    gather_btn_path,
                    timeout=2.0,
                    threshold=0.78,
                    scan_area=GATHER_MINE_BTN_AREA,
                    interval=0.25,
                )
                if gather_pos is not None:
                    break
                if attempt == 0:
                    self._sleep(0.4)

            if gather_pos is None:
                self.last_failure_reason = 'gather_btn_not_found'
                print('[-] [AllianceGather] Green gather button did not appear after tapping center')
                return False

            self.driver.tap(gather_pos[0], gather_pos[1], jitter=2, sleep_time=0.3)
            disp = self._wait_for_dispatch_screen(timeout=4.0)
            if disp is None:
                self.last_failure_reason = 'dispatch_not_opened'
                print('[-] [AllianceGather] Dispatch screen did not open')
                return False

            selected_squad, badge_diag = self._scan_dispatch_badges(disp, idle_path, busy_path)
            self.last_badge_diag = dict(badge_diag)

            if selected_squad is None and any(
                not idle and not busy for idle, busy in badge_diag.values()
            ):
                self._sleep(0.4)
                fresh_disp = self.driver.screenshot()
                if fresh_disp is not None:
                    selected_squad, badge_diag = self._scan_dispatch_badges(
                        fresh_disp, idle_path, busy_path
                    )
                    self.last_badge_diag = dict(badge_diag)

            redirected_from_gather = False
            selected_march_sec = None

            if selected_squad is not None:
                squad_id, sq_cx = selected_squad
                self.driver.tap(sq_cx, 1445, jitter=2, sleep_time=0.2)
                self._sleep(0.4)
                disp_after = self.driver.screenshot()
                self._notify_avatar_learned(
                    squad_id, extract_hero_leader_template(disp_after, squad_id=squad_id)
                )
            else:
                # No IDLE squad: inspect priority-ordered preempt tiers
                # (e.g. [returning_squads, normal_gathering_squads]) and redirect
                # the squad with the shortest march time from the first non-empty tier.
                raw_tiers = (
                    list(preempt_tiers)
                    if preempt_tiers is not None
                    else ([list(gathering_squads)] if gathering_squads else [])
                )
                candidates = []
                for tier in raw_tiers:
                    tier_cands = []
                    for sid in (tier or ()):
                        if sid in self.gather_squads and sid in DISPATCH_SQUAD_SLOTS and sid not in tier_cands:
                            tier_cands.append(sid)
                    if tier_cands:
                        candidates = tier_cands
                        break
                if not candidates:
                    self.last_failure_reason = 'all_busy'
                    diag_str = ', '.join(
                        f'sq{sid}:(idle={idle},busy={busy})'
                        for sid, (idle, busy) in badge_diag.items()
                    )
                    print(
                        f"[AllianceGather] Configured squads {self.gather_squads} are all busy [{diag_str}]"
                    )
                    return False

                march_times = {}
                last_tapped_sid = None
                for sid in candidates:
                    self._raise_if_killed()
                    _, sq_cx = DISPATCH_SQUAD_SLOTS[sid]
                    self.driver.tap(sq_cx, 1445, jitter=2, sleep_time=0.2)
                    self._sleep(0.4)
                    last_tapped_sid = sid
                    disp_after = self.driver.screenshot()
                    self._notify_avatar_learned(
                        sid, extract_hero_leader_template(disp_after, squad_id=sid)
                    )
                    if disp_after is None:
                        continue
                    txts = self.ocr_engine.extract_texts(disp_after, DISPATCH_TIME_OCR_AREA)
                    m_sec = extract_dispatch_march_seconds(txts)
                    march_times[sid] = m_sec
                    print(
                        f"[AllianceGather] Inspecting gathering Squad {sid}: "
                        f"march={m_sec}s (OCR={txts})"
                    )

                valid_candidates = [
                    (m_sec, idx, sid)
                    for idx, sid in enumerate(candidates)
                    if (m_sec := march_times.get(sid)) is not None
                ]
                if valid_candidates:
                    selected_march_sec, _, squad_id = min(valid_candidates)
                else:
                    squad_id = candidates[0]
                    print(
                        f"[AllianceGather] Warning: could not OCR march time for any gathering squad "
                        f"{candidates} — falling back to Squad {squad_id}"
                    )

                if squad_id != last_tapped_sid:
                    _, sq_cx = DISPATCH_SQUAD_SLOTS[squad_id]
                    self.driver.tap(sq_cx, 1445, jitter=2, sleep_time=0.2)
                    self._sleep(0.4)
                redirected_from_gather = True

            if not self.wait_and_click(send_out_path, timeout=3):
                self.last_failure_reason = 'send_out_btn_not_found'
                print(f"[AllianceGather] Failed to tap send_out_btn for Squad {squad_id}")
                return False

            if self._dismiss_march_conflict():
                self.last_failure_reason = 'march_conflict'
                print('[AllianceGather] March conflict modal detected — aborted')
                return False

            self.dispatched_squad = squad_id
            if redirected_from_gather:
                march_note = f', march {selected_march_sec}s' if selected_march_sec is not None else ''
                self.last_gather_info = f'Squad {squad_id} -> Alliance Gather (redirected{march_note})'
                self._notify(
                    f'⛏️ Squad {squad_id} redirected from gather to Alliance Gather point'
                    f'{f" (march {selected_march_sec}s)" if selected_march_sec is not None else ""}'
                )
            else:
                self.last_gather_info = f'Squad {squad_id} -> Alliance Gather'
                self._notify(f'⛏️ Squad {squad_id} sent to Alliance Gather point')
            print(f"[AllianceGather] Dispatched {self.last_gather_info}")
            succeeded = True
            return True
        finally:
            if navigated and not succeeded:
                self._cleanup_gather_ui()
