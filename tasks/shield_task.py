# -*- coding: utf-8 -*-
"""Automated Base Shield activation task and weekly JST schedule helpers for AltBot."""
from datetime import datetime
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.cancel import TaskKilled
from core.shield_schedule import (
    DEFAULT_BASE_HEART_POS,
    DEFAULT_SHIELD_POST_BASE_DELAY,
    DEFAULT_SHIELD_PRE_WAIT_MINUTES,
    DEFAULT_SHIELD_PRIORITY,
    DEFAULT_SHIELD_TIME,
    DEFAULT_SHIELD_VALID_UNTIL,
    DEFAULT_SHIELD_WEEKDAYS,
    JST,
    ShieldStateStore,
    _parse_hhmmss,
    _parse_priority_list,
    build_shield_instances_around,
    compute_next_shield_entries,
    extract_account_shield_config,
    normalize_shield_config,
    resolve_due_shield_slot,
    to_jst,
)
from tasks.base_task import BaseTask
from tasks.daily_tasks import ExitStuckStateTask
from vision.matcher import TemplateMatcher
from vision.ocr import OCREngine, _box_to_xyxy, _crop_image

TEMPLATE_SHIELD_ENTRY = 'shield_entry.png'
TEMPLATE_BASE_BTN = 'base_btn.png'
TEMPLATE_WORLD_BTN = 'world_btn.png'
TEMPLATE_GO_BACK_BTN = 'go_back_btn.png'
TEMPLATE_GENERAL_CLOSE_BTN = 'general_close_btn.png'

# Verified screen regions on 900x1600 Last War portrait layout
SHIELD_PANEL_HEADER_AREA = (40, 220, 880, 440)
SHIELD_PANEL_TAB_AREA = (60, 330, 360, 430)
SHIELD_PANEL_CLOSE_AREA = (750, 220, 895, 355)
SHIELD_LIST_SCAN_AREA = (80, 410, 865, 1340)
SHIELD_CONFIRM_MODAL_AREA = (100, 620, 820, 1280)
SHIELD_DIAMOND_BALANCE_AREA = (745, 45, 900, 112)
SHIELD_CLIPPED_BOTTOM_Y = 1250
SHIELD_PRICE_CLIPPED_BOTTOM_Y = 1100
SHIELD_LIST_SCROLL_SWIPE = (450, 1120, 450, 680, 380)
SHIELD_LIST_SCROLL_UP_SWIPE = (450, 680, 450, 1120, 380)

SHIELD_PANEL_HEADER_KEYWORDS = ('增益效果', '增益', '保护罩', '保護罩')
SHIELD_TAB_KEYWORDS = ('保护罩', '保護罩')
SHIELD_CARD_GENERIC_KEYWORDS = ('防护罩', '防護罩', '保护罩', '保護罩')
SHIELD_USE_KEYWORDS = ('使用',)
SHIELD_BUY_KEYWORDS = ('购买', '購買', '并使用', '並使用')
SHIELD_CONFIRM_BUTTON_KEYWORDS = (
    '确定',
    '確定',
    '确认',
    '確認',
    '继续',
    '繼續',
    '替换',
    '替換',
    '覆盖',
    '覆蓋',
    'confirm',
    'ok',
)
SHIELD_CANCEL_KEYWORDS = ('取消', 'cancel')
SHIELD_OVERWRITE_TEXT_KEYWORDS = (
    '覆盖',
    '覆蓋',
    '替换',
    '替換',
    '已开启',
    '已開啟',
    '正在生效',
    '生效中',
    '生效',
    'active',
    'overwrite',
    'replace',
)
SHIELD_INSUFFICIENT_DIAMOND_KEYWORDS = (
    '钻石不足',
    '鑽石不足',
    '宝石不足',
    '寶石不足',
    '余额不足',
    '餘額不足',
    '前往充值',
    '前往儲值',
    '去充值',
    '去儲值',
    '获取钻石',
    '獲取鑽石',
    '充值',
    '儲值',
    'insufficient diamond',
    'not enough diamond',
    'insufficient gem',
    'not enough gem',
)
SHIELD_WAR_FEVER_KEYWORDS = (
    '战争狂热',
    '戰爭狂熱',
    '狂热状态',
    '狂熱狀態',
    'war fever',
)


class ShieldActivationError(RuntimeError):
    """Raised when automated shield activation fails at a UI step."""


def _extract_ocr_items(
    ocr_engine,
    screen,
    scan_area=None,
    log_prefix: str = '[alt]',
) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    """Return list of `(text, (x1, y1, x2, y2))` in full-screen coordinates."""
    if screen is None or ocr_engine is None:
        return []
    extract_items_fn = getattr(ocr_engine, 'extract_items', None)
    if callable(extract_items_fn):
        try:
            items = extract_items_fn(screen, scan_area=scan_area)
            if items is not None:
                out_items: List[Tuple[str, Tuple[int, int, int, int]]] = []
                for item in items:
                    if len(item) >= 2:
                        out_items.append((str(item[0]), tuple(item[1])))
                return out_items
        except Exception as exc:
            print(f"[-] {log_prefix} Shield OCR failed: {exc}")
            return []
    run_ocr = getattr(ocr_engine, '_run_ocr', None)
    if callable(run_ocr):
        cropped, off_x, off_y = _crop_image(screen, scan_area)
        if cropped is None:
            return []
        try:
            res = run_ocr(cropped)
        except Exception as exc:
            print(f"[-] {log_prefix} Shield OCR failed: {exc}")
            return []
        txts = getattr(res, 'txts', None) if res is not None else None
        boxes = getattr(res, 'boxes', None) if res is not None else None
        if txts is None or boxes is None:
            return []
        out: List[Tuple[str, Tuple[int, int, int, int]]] = []
        for text, box in zip(txts, boxes):
            xyxy = _box_to_xyxy(box, off_x, off_y)
            if xyxy is not None:
                out.append((str(text), xyxy))
        return out
    return []


def _parse_owned_count(text: str) -> Optional[int]:
    """Parse inventory count from strings like '拥有：4', '擁有: 4', or '持有: 4'."""
    if not text:
        return None
    m = re.search(r'(?:拥有|擁有|持有)\s*[:：]?\s*(\d+)', str(text))
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def _parse_diamond_amount(text: str) -> Optional[int]:
    """Parse a diamond count or price token (e.g. '4,627', '20,342', '2500', '1.5K', '2.5万')."""
    if not text:
        return None
    cleaned = str(text).strip().replace(',', '').replace(' ', '')
    m = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)([KkMm万萬])?', cleaned)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    suffix = m.group(2)
    if suffix in ('K', 'k'):
        val *= 1_000
    elif suffix in ('万', '萬'):
        val *= 10_000
    elif suffix in ('M', 'm'):
        val *= 1_000_000
    iv = int(round(val))
    return iv if iv >= 0 else None


def _read_diamond_balance(ocr_engine, screen, log_prefix: str = '[alt]') -> Optional[int]:
    """Read current diamond balance from the top-right HUD ROI, preferring rightmost token."""
    items = _extract_ocr_items(
        ocr_engine, screen, SHIELD_DIAMOND_BALANCE_AREA, log_prefix=log_prefix
    )
    candidates: List[Tuple[int, int]] = []
    for text, xyxy in items:
        parsed = _parse_diamond_amount(text)
        if parsed is not None:
            candidates.append((int(xyxy[2]), parsed))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[-1][1]


def _has_war_fever_prompt(
    items: List[Tuple[str, Tuple[int, int, int, int]]],
) -> bool:
    """Return True if OCR items indicate War Fever blocks shield activation."""
    for text, _ in items:
        low = str(text or '').strip().lower()
        if low and any(kw in low for kw in SHIELD_WAR_FEVER_KEYWORDS):
            return True
    return False


def _is_card_button_complete(info: dict, *, allow_diamond_buy: bool = False) -> bool:
    """Return True if a sighted card has a non-clipped actionable button (and price if near bottom)."""
    use_pos = info.get('use_pos')
    if use_pos is not None:
        return int(use_pos[1]) <= SHIELD_CLIPPED_BOTTOM_Y
    buy_pos = info.get('buy_pos')
    if buy_pos is not None:
        cy = int(buy_pos[1])
        if cy > SHIELD_CLIPPED_BOTTOM_Y:
            return False
        if (
            allow_diamond_buy
            and info.get('buy_price') is None
            and cy >= SHIELD_PRICE_CLIPPED_BOTTOM_Y
        ):
            return False
        return True
    return False


def _has_insufficient_diamond_prompt(
    items: List[Tuple[str, Tuple[int, int, int, int]]],
) -> bool:
    """Return True if OCR items contain an insufficient-diamonds / top-up prompt."""
    for text, _ in items:
        low = str(text or '').strip().lower()
        if not low:
            continue
        if any(kw in low for kw in SHIELD_INSUFFICIENT_DIAMOND_KEYWORDS):
            return True
    return False


def _matches_duration_title(text: str, duration_hours: int) -> bool:
    """True if OCR line matches the target shield card title (e.g. '24小时防护罩' or '3天防護罩')."""
    if not text:
        return False
    cleaned = re.sub(r'\s+', '', str(text))
    hours = int(duration_hours)
    if re.fullmatch(rf'{hours}小?[时時](?:防[护護]罩|保[护護]罩)?', cleaned):
        return True
    if re.search(rf'(?<!\d){hours}小?[时時](?:防[护護]罩|保[护護]罩)', cleaned):
        return True
    if hours >= 48 and hours % 24 == 0:
        days = hours // 24
        if re.fullmatch(rf'{days}天(?:防[护護]罩|保[护護]罩)?', cleaned):
            return True
        if re.search(rf'(?<!\d){days}天(?:防[护護]罩|保[护護]罩)', cleaned):
            return True
    return False


def _find_duration_card_and_button(
    items: List[Tuple[str, Tuple[int, int, int, int]]],
    duration_hours: int,
) -> dict:
    """Locate target duration shield card title, button ('use'/'buy'), and owned count."""
    title_box = None
    # Prefer strict card titles in left/center column (x1 < 500)
    for text, xyxy in items:
        if xyxy[0] < 500 and _matches_duration_title(text, duration_hours):
            if title_box is None or xyxy[1] < title_box[1]:
                title_box = xyxy

    if title_box is None:
        return {'found': False}

    y_top = title_box[1]
    band_top = y_top - 15
    band_bottom = y_top + 215

    owned_count = None
    use_center = None
    buy_center = None
    buy_price = None

    for text, xyxy in items:
        cx = (xyxy[0] + xyxy[2]) // 2
        cy = (xyxy[1] + xyxy[3]) // 2
        if not (band_top <= cy <= band_bottom):
            continue

        if cx < 500 and owned_count is None:
            parsed = _parse_owned_count(text)
            if parsed is not None:
                owned_count = parsed

        if cx >= 580:
            cleaned = re.sub(r'\s+', '', str(text))
            if any(kw in cleaned for kw in SHIELD_BUY_KEYWORDS):
                buy_center = (cx, cy)
            elif cleaned == '使用' or (
                any(kw in cleaned for kw in SHIELD_USE_KEYWORDS)
                and not any(kw in cleaned for kw in SHIELD_BUY_KEYWORDS)
            ):
                use_center = (cx, cy)
            elif buy_price is None:
                parsed_price = _parse_diamond_amount(cleaned)
                if parsed_price is not None and parsed_price >= 100:
                    buy_price = parsed_price

    return {
        'found': True,
        'title_box': title_box,
        'owned_count': owned_count,
        'use_pos': use_center,
        'buy_pos': buy_center,
        'buy_price': buy_price if buy_center is not None else None,
    }


_MODAL_BODY_NOISE_KEYWORDS = (
    '防护罩',
    '防護罩',
    '保护罩',
    '保護罩',
    '当前',
    '當前',
    '是否',
    '将被',
    '將被',
    '已开启',
    '已開啟',
    '状态',
    '狀態',
    '和平',
)


def _is_dialog_button_text(cleaned: str) -> bool:
    if not cleaned or len(cleaned) > 8:
        return False
    if re.search(r'[？?。，,!！:：]', cleaned):
        return False
    if any(noise in cleaned for noise in _MODAL_BODY_NOISE_KEYWORDS):
        return False
    return True


def _find_confirm_dialog_button(
    items: List[Tuple[str, Tuple[int, int, int, int]]],
) -> Optional[Tuple[int, int]]:
    """Find confirmation button center on an overwrite-shield modal, preferring right-side button."""
    candidates: List[Tuple[int, int]] = []
    for text, xyxy in items:
        cleaned = re.sub(r'\s+', '', str(text)).lower()
        if not _is_dialog_button_text(cleaned):
            continue
        if any(kw in cleaned for kw in SHIELD_CANCEL_KEYWORDS):
            continue
        matched = (
            cleaned in SHIELD_CONFIRM_BUTTON_KEYWORDS
            or any(
                ord(kw[0]) > 127 and kw in cleaned
                for kw in SHIELD_CONFIRM_BUTTON_KEYWORDS
            )
        )
        if matched:
            cx = (xyxy[0] + xyxy[2]) // 2
            cy = (xyxy[1] + xyxy[3]) // 2
            candidates.append((cx, cy))

    if not candidates:
        return None
    # Last War dialogs put Cancel on left and Confirm on right (cx >= 450)
    right_side = [pt for pt in candidates if pt[0] >= 450]
    chosen = right_side[0] if right_side else candidates[-1]
    return chosen


def _find_cancel_dialog_button(
    items: List[Tuple[str, Tuple[int, int, int, int]]],
) -> Optional[Tuple[int, int]]:
    """Find cancel button center on an overwrite-shield modal, preferring left-side button."""
    candidates: List[Tuple[int, int]] = []
    for text, xyxy in items:
        cleaned = re.sub(r'\s+', '', str(text)).lower()
        if not _is_dialog_button_text(cleaned):
            continue
        if any(kw == cleaned or (ord(kw[0]) > 127 and kw in cleaned) for kw in SHIELD_CANCEL_KEYWORDS):
            cx = (xyxy[0] + xyxy[2]) // 2
            cy = (xyxy[1] + xyxy[3]) // 2
            candidates.append((cx, cy))

    if not candidates:
        return None
    # Last War dialogs put Cancel on left (cx < 450) and Confirm on right
    left_side = [pt for pt in candidates if pt[0] < 450]
    chosen = left_side[0] if left_side else candidates[0]
    return chosen


class ActivateShieldTask:
    """Enters Base view, taps pink HQ heart, opens shield_entry, and activates configured shield."""

    def __init__(
        self,
        driver,
        shield_cfg: dict,
        assets_dir: str,
        state_path: str,
        matcher: Optional[TemplateMatcher] = None,
        ocr_engine: Optional[OCREngine] = None,
        stop_event: Optional[threading.Event] = None,
        post_base_delay: Optional[float] = None,
        stuck_task_cls=ExitStuckStateTask,
        now_fn: Optional[Callable[[], datetime]] = None,
        log_prefix: str = '[alt]',
    ):
        self.driver = driver
        self.cfg = normalize_shield_config(shield_cfg)
        self.assets_dir = str(assets_dir)
        self.state_store = ShieldStateStore(state_path)
        self.matcher = matcher if matcher is not None else TemplateMatcher()
        self.ocr_engine = ocr_engine if ocr_engine is not None else OCREngine.shared()
        self.stop_event = stop_event
        if post_base_delay is None:
            self.post_base_delay = self.cfg['post_base_delay']
        else:
            self.post_base_delay = max(0.0, float(post_base_delay))
        self.stuck_task_cls = stuck_task_cls
        self._now_fn = now_fn if now_fn is not None else (lambda: datetime.now(JST))
        self._log_prefix = str(log_prefix or '[shield]').strip()

    def set_kill_event(self, kill_event: Optional[threading.Event]) -> None:
        self.stop_event = kill_event

    def _sleep(self, seconds: float) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise TaskKilled(f'{self._log_prefix} shield task stopped')
        if seconds <= 0:
            return
        if self.stop_event is not None:
            if self.stop_event.wait(seconds):
                raise TaskKilled(f'{self._log_prefix} shield task stopped')
        else:
            time.sleep(seconds)

    def _check_killed(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise TaskKilled(f'{self._log_prefix} shield task stopped')

    def _raise_if_killed(self) -> None:
        self._check_killed()

    def _ensure_base_view(self) -> bool:
        """Ensure game is on Base view (world_btn.png visible, modals dismissed)."""
        base_btn_path = os.path.join(self.assets_dir, TEMPLATE_BASE_BTN)
        world_btn_path = os.path.join(self.assets_dir, TEMPLATE_WORLD_BTN)
        close_btn_path = os.path.join(self.assets_dir, TEMPLATE_GENERAL_CLOSE_BTN)
        go_back_path = os.path.join(self.assets_dir, TEMPLATE_GO_BACK_BTN)
        has_close_tpl = os.path.isfile(close_btn_path)

        for _ in range(4):
            self._check_killed()
            screen = self.driver.screenshot()
            if screen is None:
                return False

            if has_close_tpl:
                close_pos = self.matcher.find_template(screen, close_btn_path, threshold=0.80)
                if close_pos is not None:
                    print(f"[*] {self._log_prefix} Shield: dismissing modal via general_close_btn at {close_pos}...")
                    self.driver.tap(close_pos[0], close_pos[1])
                    self._sleep(0.6)
                    continue

            base_pos = self.matcher.find_template(screen, base_btn_path, threshold=0.82)
            world_pos = self.matcher.find_template(screen, world_btn_path, threshold=0.82)

            if base_pos is not None:
                print(f"[*] {self._log_prefix} Shield: switching to Base view via base_btn at {base_pos}...")
                self.driver.tap(base_pos[0], base_pos[1])
                if self.post_base_delay > 0:
                    self._sleep(self.post_base_delay)
                after = self.driver.screenshot()
                if after is not None and self.matcher.find_template(
                    after, world_btn_path, threshold=0.82
                ) is not None:
                    return True
                continue

            if world_pos is not None:
                print(f'[*] {self._log_prefix} Shield: already in Base view (world_btn visible).')
                return True

            back_pos = self.matcher.find_template(screen, go_back_path, threshold=0.80)
            if back_pos is not None:
                self.driver.tap(back_pos[0], back_pos[1])
                self._sleep(0.5)
                continue

            cleared = False
            if self.stuck_task_cls is not None:
                try:
                    stuck = self.stuck_task_cls(self.driver, kill_event=self.stop_event)
                except TypeError:
                    stuck = self.stuck_task_cls(self.driver)
                try:
                    cleared = bool(stuck.run(screen=screen))
                except TaskKilled:
                    raise
                except Exception:
                    cleared = False
            if cleared:
                self._sleep(0.5)
            elif hasattr(self.driver, 'press_back'):
                self.driver.press_back()
                self._sleep(0.5)
            else:
                break

        screen = self.driver.screenshot()
        return (
            screen is not None
            and self.matcher.find_template(screen, world_btn_path, threshold=0.82) is not None
        )

    def _poll_template(
        self,
        template_path: str,
        timeout: float = 4.0,
        threshold: float = 0.80,
        scan_area=None,
        interval: float = 0.4,
    ) -> Optional[Tuple[int, int]]:
        if not template_path:
            return None
        return BaseTask.poll_template(
            self,
            template_path,
            timeout=timeout,
            interval=interval,
            scan_area=scan_area,
            threshold=threshold,
            require_file=True,
        )

    def _open_shield_panel(self) -> Optional[Any]:
        """Tap pink HQ heart -> tap shield_entry.png -> wait for 增益效果 panel."""
        shield_entry_path = os.path.join(self.assets_dir, TEMPLATE_SHIELD_ENTRY)
        if not os.path.isfile(shield_entry_path):
            raise ShieldActivationError(f'Missing template: {shield_entry_path}')

        hx, hy = self.cfg['base_heart_pos']
        entry_pos = None
        for attempt in range(2):
            self._check_killed()
            print(f"[*] {self._log_prefix} Shield: tapping pink base heart at ({hx}, {hy}) (attempt {attempt + 1}/2)...")
            self.driver.tap(hx, hy, jitter=2, sleep_time=0.5)
            entry_pos = self._poll_template(
                shield_entry_path, timeout=3.5, threshold=0.80, interval=0.35
            )
            if entry_pos is not None:
                break

        if entry_pos is None:
            raise ShieldActivationError('shield_entry.png not found after tapping base heart')

        print(f"[*] {self._log_prefix} Shield: tapping shield_entry at {entry_pos}...")
        self.driver.tap(entry_pos[0], entry_pos[1], jitter=2, sleep_time=0.5)

        # Wait for 增益效果 / 保护罩 panel
        deadline = time.monotonic() + 4.5
        while True:
            self._check_killed()
            screen = self.driver.screenshot()
            if screen is not None:
                header_items = _extract_ocr_items(
                    self.ocr_engine, screen, SHIELD_PANEL_HEADER_AREA, log_prefix=self._log_prefix
                )
                if any(
                    any(kw in txt for kw in SHIELD_PANEL_HEADER_KEYWORDS)
                    for txt, _ in header_items
                ):
                    return screen
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._sleep(min(0.4, remaining))

        raise ShieldActivationError('Shield buff panel (增益效果) did not open')

    def _ensure_shield_tab(self, screen):
        """Ensure the 保护罩 tab is selected on the 增益效果 panel."""
        list_items = _extract_ocr_items(
            self.ocr_engine, screen, SHIELD_LIST_SCAN_AREA, log_prefix=self._log_prefix
        )
        if any(any(kw in txt for kw in SHIELD_CARD_GENERIC_KEYWORDS) for txt, _ in list_items):
            return screen

        tab_items = _extract_ocr_items(
            self.ocr_engine, screen, SHIELD_PANEL_TAB_AREA, log_prefix=self._log_prefix
        )
        for txt, xyxy in tab_items:
            if any(kw in txt for kw in SHIELD_TAB_KEYWORDS):
                cx = (xyxy[0] + xyxy[2]) // 2
                cy = (xyxy[1] + xyxy[3]) // 2
                print(f"[*] {self._log_prefix} Shield: switching to 保护罩 tab at ({cx}, {cy})...")
                self.driver.tap(cx, cy, jitter=2, sleep_time=0.5)
                refreshed = self.driver.screenshot()
                return refreshed if refreshed is not None else screen
        return screen

    def _cleanup_panel(self) -> None:
        """Best-effort close 增益效果/modal popups and switch to World Map."""
        if self.stop_event is not None and self.stop_event.is_set():
            return
        close_btn_path = os.path.join(self.assets_dir, TEMPLATE_GENERAL_CLOSE_BTN)
        world_btn_path = os.path.join(self.assets_dir, TEMPLATE_WORLD_BTN)
        base_btn_path = os.path.join(self.assets_dir, TEMPLATE_BASE_BTN)
        try:
            for _ in range(2):
                if self.stop_event is not None and self.stop_event.is_set():
                    return
                screen = self.driver.screenshot()
                if screen is None:
                    return
                if os.path.isfile(close_btn_path):
                    close_pos = self.matcher.find_template(
                        screen,
                        close_btn_path,
                        threshold=0.80,
                        scan_area=SHIELD_PANEL_CLOSE_AREA,
                    )
                    if close_pos is not None:
                        self.driver.tap(close_pos[0], close_pos[1])
                        time.sleep(0.4)
                        continue
                break

            # Return to World Map so subsequent Gather/Crystal Boss starts on World Map
            # and _tap_base_and_gold_mine() re-enters Base view with an un-panned camera.
            for _ in range(2):
                if self.stop_event is not None and self.stop_event.is_set():
                    return
                screen = self.driver.screenshot()
                if screen is None:
                    return
                if os.path.isfile(world_btn_path):
                    world_pos = self.matcher.find_template(screen, world_btn_path, threshold=0.82)
                    if world_pos is not None:
                        self.driver.tap(world_pos[0], world_pos[1])
                        time.sleep(1.0)
                        return
                if os.path.isfile(base_btn_path) and self.matcher.find_template(
                    screen, base_btn_path, threshold=0.82
                ) is not None:
                    return  # Already on World Map
                # Dismiss centered confirmation/top-up modal if blocking Base/World buttons
                dismissed = False
                if os.path.isfile(close_btn_path):
                    modal_close = self.matcher.find_template(screen, close_btn_path, threshold=0.80)
                    if modal_close is not None:
                        self.driver.tap(modal_close[0], modal_close[1])
                        time.sleep(0.4)
                        dismissed = True
                if not dismissed and hasattr(self.driver, 'press_back'):
                    self.driver.press_back()
                    time.sleep(0.4)
                elif not dismissed:
                    break
        except Exception as exc:
            print(f"[-] {self._log_prefix} Shield cleanup warning: {exc}")

    def _mark_active_scheduled_slot_on_forced_success(
        self, now_jst: datetime, status: str, duration_hours: int, result: dict
    ) -> None:
        if not self.cfg.get('enabled'):
            return
        active_slot = resolve_due_shield_slot(
            now_jst,
            self.cfg,
            state_store=self.state_store,
            forced=False,
            allow_pre_wait=True,
        )
        if active_slot and active_slot.get('slot_key'):
            self.state_store.mark_slot_completed(
                active_slot['slot_key'],
                {
                    'completed_at': now_jst.isoformat(),
                    'duration_hours': duration_hours,
                    'active_shield_detected': result['active_shield_detected'],
                    'overwrote_existing': result['overwrote_existing'],
                    'kept_existing': result['kept_existing'],
                    'owned_before': result['owned_before'],
                    'owned_after': result['owned_after'],
                    'status': status,
                    'triggered_by': 'forced',
                },
            )

    def run(self, slot: Optional[dict] = None) -> dict:
        """Execute shield activation and return structured outcome dict."""
        slot_dict = slot if isinstance(slot, dict) else {}
        slot_priority = _parse_priority_list(slot_dict.get('priority'))
        if slot_priority:
            priority_list = slot_priority
        elif (
            isinstance(slot_dict.get('duration_hours'), int)
            and not isinstance(slot_dict.get('duration_hours'), bool)
            and int(slot_dict['duration_hours']) > 0
            and int(slot_dict['duration_hours']) != int(self.cfg['duration_hours'])
        ):
            priority_list = [int(slot_dict['duration_hours'])]
        else:
            priority_list = list(self.cfg['priority'])

        duration_hours = int(priority_list[0])
        slot_key = str(slot_dict.get('slot_key') or '')
        is_forced = bool(slot_dict.get('forced', False))

        result = {
            'status': 'failed',
            'duration_hours': duration_hours,
            'active_shield_detected': False,
            'overwrote_existing': False,
            'kept_existing': False,
            'owned_before': None,
            'owned_after': None,
            'bought_with_diamonds': False,
            'no_usable_shield': False,
            'insufficient_diamonds': False,
            'diamond_balance': None,
            'diamond_cost': None,
            'slot_key': slot_key,
            'forced': is_forced,
            'error_detail': '',
            'error_screenshot': None,
        }

        killed = False
        try:
            if not self._ensure_base_view():
                raise ShieldActivationError('Could not enter Base view before opening shield')

            panel_screen = self._open_shield_panel()
            panel_screen = self._ensure_shield_tab(panel_screen)

            sighted: Dict[int, Tuple[int, dict]] = {}
            current_scroll_idx = 0
            for scroll_idx in range(3):
                self._check_killed()
                if scroll_idx > 0:
                    if not hasattr(self.driver, 'swipe'):
                        break
                    self.driver.swipe(*SHIELD_LIST_SCROLL_SWIPE)
                    self._sleep(0.6)
                    current_scroll_idx += 1
                    panel_screen = self.driver.screenshot()
                    if panel_screen is None:
                        break

                allow_buy = bool(self.cfg.get('allow_diamond_buy', False))
                list_items = _extract_ocr_items(
                    self.ocr_engine, panel_screen, SHIELD_LIST_SCAN_AREA, log_prefix=self._log_prefix
                )
                for dur in priority_list:
                    if (
                        dur in sighted
                        and sighted[dur][1].get('use_pos') is not None
                        and _is_card_button_complete(sighted[dur][1], allow_diamond_buy=allow_buy)
                    ):
                        continue
                    info = _find_duration_card_and_button(list_items, dur)
                    if not info.get('found'):
                        continue
                    if dur not in sighted:
                        sighted[dur] = (current_scroll_idx, info)
                    else:
                        prev_info = sighted[dur][1]
                        prev_complete = _is_card_button_complete(prev_info, allow_diamond_buy=allow_buy)
                        cur_complete = _is_card_button_complete(info, allow_diamond_buy=allow_buy)
                        if info.get('use_pos') is not None and (
                            prev_info.get('use_pos') is None or (not prev_complete and cur_complete)
                        ):
                            sighted[dur] = (current_scroll_idx, info)
                        elif prev_info.get('use_pos') is None and info.get('buy_pos') is not None:
                            if (
                                prev_info.get('buy_pos') is None
                                or (not prev_complete and cur_complete)
                                or (
                                    prev_info.get('buy_price') is None
                                    and info.get('buy_price') is not None
                                    and cur_complete
                                )
                            ):
                                sighted[dur] = (current_scroll_idx, info)

                top_dur = priority_list[0]
                top_has_use = (
                    top_dur in sighted
                    and sighted[top_dur][1].get('use_pos') is not None
                    and _is_card_button_complete(sighted[top_dur][1], allow_diamond_buy=allow_buy)
                )
                all_have_button = all(
                    d in sighted and _is_card_button_complete(sighted[d][1], allow_diamond_buy=allow_buy)
                    for d in priority_list
                )
                if top_has_use or all_have_button:
                    break

            # Pass 1 (Inventory): strictly prefer any configured inventory shield before diamond buy
            selected_candidates: List[Tuple[int, int, dict, bool]] = []
            for dur in priority_list:
                if dur in sighted and sighted[dur][1].get('use_pos') is not None:
                    sc_idx, c_info = sighted[dur]
                    selected_candidates = [(dur, sc_idx, c_info, False)]
                    break

            # Pass 2 (Diamond fallback): only if Pass 1 found no inventory shield
            if not selected_candidates:
                buy_candidates = [
                    dur
                    for dur in priority_list
                    if dur in sighted and sighted[dur][1].get('buy_pos') is not None
                ]

                if not buy_candidates:
                    found_no_btn = next((d for d in priority_list if d in sighted), None)
                    if found_no_btn is not None:
                        raise ShieldActivationError(
                            f'Neither 使用 nor 购买并使用 button found for {found_no_btn}h shield'
                        )
                    checked_label = '/'.join(f'{d}h' for d in priority_list)
                    raise ShieldActivationError(
                        f'{checked_label} shield card not found in shield list'
                    )

                if not self.cfg.get('allow_diamond_buy', False):
                    result['no_usable_shield'] = True
                    if slot_key and not is_forced:
                        self.state_store.mark_slot_suppressed(
                            slot_key, reason='no_usable_shield', now_jst=self._now_fn()
                        )
                    checked_label = '/'.join(f'{d}h' for d in priority_list)
                    raise ShieldActivationError(
                        f'{checked_label} shield out of stock (diamond buy disabled)'
                    )

                # Layer 1 pre-tap diamond balance check (only when at least one candidate has parsed price)
                has_priced_candidate = any(
                    sighted[d][1].get('buy_price') is not None for d in buy_candidates
                )
                diamond_balance = (
                    _read_diamond_balance(
                        self.ocr_engine, panel_screen, log_prefix=self._log_prefix
                    )
                    if has_priced_candidate
                    else None
                )
                result['diamond_balance'] = diamond_balance

                first_unaffordable: Optional[Tuple[int, int]] = None
                for dur in buy_candidates:
                    sc_idx, c_info = sighted[dur]
                    price = c_info.get('buy_price')
                    if diamond_balance is not None and price is not None and diamond_balance < price:
                        if first_unaffordable is None:
                            first_unaffordable = (dur, price)
                        print(
                            f"[*] {self._log_prefix} Shield: skipping {dur}h diamond buy "
                            f"(balance={diamond_balance} < price={price})..."
                        )
                        continue
                    selected_candidates.append((dur, sc_idx, c_info, True))

                if not selected_candidates:
                    unaff_dur, unaff_price = first_unaffordable or (buy_candidates[0], None)
                    result['insufficient_diamonds'] = True
                    result['diamond_cost'] = unaff_price
                    result['duration_hours'] = int(unaff_dur)
                    if slot_key and not is_forced:
                        self.state_store.mark_slot_suppressed(
                            slot_key, reason='insufficient_diamonds', now_jst=self._now_fn()
                        )
                    raise ShieldActivationError(
                        f'Insufficient diamonds to buy {unaff_dur}h shield '
                        f'(balance={diamond_balance}, need={unaff_price})'
                    )

            def _relocate_card(sel_dur: int, tgt_scroll: int, cur_scroll: int, c_info: dict, is_buy: bool):
                needed_key = 'buy_pos' if is_buy else 'use_pos'
                if tgt_scroll == cur_scroll:
                    return cur_scroll, c_info
                swipe_args = SHIELD_LIST_SCROLL_UP_SWIPE if tgt_scroll < cur_scroll else SHIELD_LIST_SCROLL_SWIPE
                step_dir = -1 if tgt_scroll < cur_scroll else 1
                max_swipes = abs(cur_scroll - tgt_scroll) + 1
                for _ in range(max_swipes):
                    self._check_killed()
                    if hasattr(self.driver, 'swipe'):
                        self.driver.swipe(*swipe_args)
                        self._sleep(0.6)
                        cur_scroll += step_dir
                    mv_screen = self.driver.screenshot()
                    if mv_screen is None:
                        continue
                    mv_items = _extract_ocr_items(
                        self.ocr_engine, mv_screen, SHIELD_LIST_SCAN_AREA, log_prefix=self._log_prefix
                    )
                    mv_card = _find_duration_card_and_button(mv_items, sel_dur)
                    if mv_card.get('found') and mv_card.get(needed_key) is not None:
                        return cur_scroll, mv_card
                raise ShieldActivationError(
                    f'{sel_dur}h shield card lost after scrolling back up'
                    if step_dir < 0
                    else f'{sel_dur}h shield card lost after scrolling'
                )

            last_insuff_dur: Optional[int] = None
            after_use = None
            bought_with_diamonds = False

            for cand_idx, (selected_dur, target_scroll_idx, card_info, is_buy) in enumerate(selected_candidates):
                current_scroll_idx, card_info = _relocate_card(
                    selected_dur, target_scroll_idx, current_scroll_idx, card_info, is_buy
                )
                duration_hours = int(selected_dur)
                bought_with_diamonds = bool(is_buy)
                result['duration_hours'] = duration_hours
                result['owned_before'] = card_info.get('owned_count')
                result['diamond_cost'] = card_info.get('buy_price') if bought_with_diamonds else None
                use_pos = card_info.get('use_pos')
                buy_pos = card_info.get('buy_pos')

                if not bought_with_diamonds and use_pos is not None:
                    print(
                        f"[*] {self._log_prefix} Shield: tapping 使用 for {duration_hours}h shield at {use_pos} "
                        f"(owned={result['owned_before']})..."
                    )
                    self.driver.tap(use_pos[0], use_pos[1], jitter=3, sleep_time=0.5)
                elif bought_with_diamonds and buy_pos is not None:
                    print(
                        f"[*] {self._log_prefix} Shield: tapping 购买并使用 for {duration_hours}h shield at {buy_pos}..."
                    )
                    self.driver.tap(buy_pos[0], buy_pos[1], jitter=3, sleep_time=0.5)
                    result['bought_with_diamonds'] = True
                else:
                    raise ShieldActivationError(
                        f'Neither 使用 nor 购买并使用 button found for {duration_hours}h shield'
                    )

                self._sleep(1.0)

                # Handle insufficient-diamond popup (Layer 2), War Fever, purchase confirm,
                # or overwrite confirmation dialog (up to 2 rounds if buy-confirm leads to a 2nd modal).
                insuff_fallback = False
                after_use = self.driver.screenshot()
                for _modal_round in range(2):
                    if after_use is None:
                        break
                    modal_items = _extract_ocr_items(
                        self.ocr_engine, after_use, SHIELD_CONFIRM_MODAL_AREA, log_prefix=self._log_prefix
                    )
                    confirm_pos = _find_confirm_dialog_button(modal_items)
                    cancel_pos = _find_cancel_dialog_button(modal_items)

                    if bought_with_diamonds and _has_insufficient_diamond_prompt(modal_items):
                        print(
                            f"[!] {self._log_prefix} Shield: insufficient diamonds modal detected when buying {duration_hours}h shield."
                        )
                        if cancel_pos is not None:
                            self.driver.tap(cancel_pos[0], cancel_pos[1], jitter=3, sleep_time=0.4)
                        elif hasattr(self.driver, 'press_back'):
                            self.driver.press_back()
                        result['bought_with_diamonds'] = False
                        last_insuff_dur = duration_hours
                        if cand_idx + 1 < len(selected_candidates):
                            self._sleep(0.5)
                            insuff_fallback = True
                            break
                        result['insufficient_diamonds'] = True
                        if slot_key and not is_forced:
                            self.state_store.mark_slot_suppressed(
                                slot_key, reason='insufficient_diamonds', now_jst=self._now_fn()
                            )
                        raise ShieldActivationError(
                            f'Insufficient diamonds to buy {duration_hours}h shield'
                        )

                    if _has_war_fever_prompt(modal_items):
                        if cancel_pos is not None:
                            self.driver.tap(cancel_pos[0], cancel_pos[1], jitter=3, sleep_time=0.4)
                        elif hasattr(self.driver, 'press_back'):
                            self.driver.press_back()
                        result['bought_with_diamonds'] = False
                        raise ShieldActivationError(
                            'Cannot activate shield during War Fever (战争狂热)'
                        )

                    has_overwrite_text = any(
                        any(kw in str(txt).lower() for kw in SHIELD_OVERWRITE_TEXT_KEYWORDS)
                        for txt, _ in modal_items
                    )

                    # Distinguish non-overwrite purchase confirmation modal (confirm without overwrite text)
                    if bought_with_diamonds and confirm_pos is not None and not has_overwrite_text:
                        print(
                            f"[*] {self._log_prefix} Shield: purchase confirmation modal detected — tapping confirm at {confirm_pos}..."
                        )
                        self.driver.tap(confirm_pos[0], confirm_pos[1], jitter=3, sleep_time=0.5)
                        self._sleep(1.0)
                        after_use = self.driver.screenshot()
                        continue

                    overwrite_prompt_detected = has_overwrite_text and (
                        confirm_pos is not None or cancel_pos is not None
                    )

                    if overwrite_prompt_detected:
                        result['active_shield_detected'] = True
                        if self.cfg.get('overwrite_active', True):
                            if confirm_pos is None:
                                raise ShieldActivationError(
                                    'Active shield overwrite modal detected, but confirm button not found'
                                )
                            print(
                                f"[*] {self._log_prefix} Shield: overwrite confirmation detected — tapping confirm at {confirm_pos}..."
                            )
                            self.driver.tap(confirm_pos[0], confirm_pos[1], jitter=3, sleep_time=0.5)
                            result['overwrote_existing'] = True
                            result['kept_existing'] = False
                            self._sleep(1.0)
                            after_use = self.driver.screenshot()
                            break
                        else:
                            print(
                                f"[*] {self._log_prefix} Shield: active shield detected and overwrite_active=False — cancelling without overwriting..."
                            )
                            if cancel_pos is not None:
                                self.driver.tap(cancel_pos[0], cancel_pos[1], jitter=3, sleep_time=0.5)
                            elif hasattr(self.driver, 'press_back'):
                                self.driver.press_back()
                            self._sleep(0.6)
                            result['overwrote_existing'] = False
                            result['kept_existing'] = True
                            result['bought_with_diamonds'] = False
                            result['status'] = 'kept_existing'
                            now_jst = to_jst(self._now_fn())
                            if slot_key and not is_forced:
                                self.state_store.mark_slot_completed(
                                    slot_key,
                                    {
                                        'completed_at': now_jst.isoformat(),
                                        'duration_hours': duration_hours,
                                        'active_shield_detected': True,
                                        'overwrote_existing': False,
                                        'kept_existing': True,
                                        'owned_before': result['owned_before'],
                                        'owned_after': result['owned_after'],
                                        'status': 'kept_existing',
                                    },
                                )
                            elif is_forced:
                                self._mark_active_scheduled_slot_on_forced_success(
                                    now_jst, 'kept_existing', duration_hours, result
                                )
                            return result
                    break

                if insuff_fallback:
                    continue
                break
            else:
                if last_insuff_dur is not None:
                    result['insufficient_diamonds'] = True
                    if slot_key and not is_forced:
                        self.state_store.mark_slot_suppressed(
                            slot_key, reason='insufficient_diamonds', now_jst=self._now_fn()
                        )
                    raise ShieldActivationError(
                        f'Insufficient diamonds to buy {last_insuff_dur}h shield'
                    )

            # Read updated inventory count if shield panel is still open (best-effort)
            if after_use is not None:
                after_items = _extract_ocr_items(
                    self.ocr_engine, after_use, SHIELD_LIST_SCAN_AREA, log_prefix=self._log_prefix
                )
                after_card = _find_duration_card_and_button(after_items, duration_hours)
                if after_card.get('found'):
                    result['owned_after'] = after_card.get('owned_count')

            if (
                not bought_with_diamonds
                and result['owned_before'] is not None
                and result['owned_after'] is not None
                and result['owned_after'] >= result['owned_before']
            ):
                raise ShieldActivationError(
                    f"{duration_hours}h shield inventory did not decrease after tapping 使用 "
                    f"(before={result['owned_before']}, after={result['owned_after']})"
                )

            result['status'] = 'activated'
            now_jst = to_jst(self._now_fn())
            if slot_key and not is_forced:
                self.state_store.mark_slot_completed(
                    slot_key,
                    {
                        'completed_at': now_jst.isoformat(),
                        'duration_hours': duration_hours,
                        'active_shield_detected': result['active_shield_detected'],
                        'overwrote_existing': result['overwrote_existing'],
                        'kept_existing': False,
                        'owned_before': result['owned_before'],
                        'owned_after': result['owned_after'],
                        'status': 'activated',
                    },
                )
            elif is_forced:
                self._mark_active_scheduled_slot_on_forced_success(
                    now_jst, 'activated', duration_hours, result
                )
            print(
                f"[+] {self._log_prefix} Shield activated ({duration_hours}h"
                f"{', overwrote existing' if result['overwrote_existing'] else ''})."
            )
            return result
        except TaskKilled:
            killed = True
            raise
        except Exception as exc:
            result['status'] = 'failed'
            result['error_detail'] = str(exc)
            print(f"[-] {self._log_prefix} Shield activation failed: {exc}")
            try:
                result['error_screenshot'] = self.driver.screenshot()
            except Exception:
                pass
            return result
        finally:
            if not killed:
                self._cleanup_panel()
