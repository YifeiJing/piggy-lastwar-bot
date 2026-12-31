# -*- coding: utf-8 -*-
import copy
import functools
import json
import math
import os
import queue
import re
import threading
import time
import traceback
from datetime import datetime, timedelta
from enum import Enum
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import ASSETS_DIR, ACCOUNTS, LOG_DIR
from core.atomic_io import atomic_write_json
from core.cancel import TaskKilled, create_kill_event
from core.driver_factory import DriverProtocol
from core.gather_levels import (
    DEFAULT_GATHER_LEVELS,
    GATHER_MAX_LEVEL,
    GATHER_MIN_LEVEL,
    expand_gather_levels,
    extract_gather_levels,
    has_gather_level_config,
)
from core.logger import ActivityLogger, cleanup_old_files
from core.shield_schedule import (
    _parse_priority_list,
    format_shield_log_info,
    format_shield_main_notification,
    parse_shield_result,
)
from tasks.daily_tasks import (
    ALLIANCE_GATHER_BTN_AREA,
    ALLIANCE_GATHER_BTN_THRESHOLD,
    AllianceGatherTask,
    AllianceDonateTask,
    AllianceHelpTask,
    DEFAULT_ALLIANCE_GATHER_SQUADS,
    DEFAULT_RALLY_SQUADS,
    DigTask,
    ExitStuckStateTask,
    GameLaunchTask,
    GatherGoldTask,
    GATHERING_STATUS_KEYWORDS,
    LearnSquadsTask,
    LuckyGiftTask,
    MondayGatherTask,
    RECALL_MIN_REMAINING_SECONDS,
    RecallGatheringSquadTask,
    SendChatFlowerTask,
    ZB_ANY_SQUAD_MAX_LEVEL,
    JoinRallyTask,
    CongratulationsTask,
    build_squad_preview_image,
    get_rally_ds_name,
    parse_rally_squads,
    parse_zb_any_squad_lead_levels,
    parse_zb_any_squad_max_level,
    read_sidebar_status_and_remaining,
)
from tasks.dsb_records_task import (
    DSBRecordsStateStore,
    DSBRecordsTask,
    build_forced_dsb_slot,
    extract_account_dsb_config,
    normalize_dsb_config,
    resolve_due_dsb_slot,
)
from tasks.shield_task import (
    ActivateShieldTask,
    JST,
    ShieldStateStore,
    extract_account_shield_config,
    normalize_shield_config,
    resolve_due_shield_slot,
    to_jst,
)
from vision.matcher import TemplateMatcher
from vision.ocr import OCREngine

TASK_MAP = {
    'help': AllianceHelpTask,
    'dig': DigTask,
    'lucky_gift': LuckyGiftTask,
    'launch': GameLaunchTask,
    'flower': SendChatFlowerTask,
    'rally': JoinRallyTask,
    'congratulations': CongratulationsTask,
    'gather': GatherGoldTask,
    'alliance_gather': AllianceGatherTask,
    'learn_squads': LearnSquadsTask,
    'donate': AllianceDonateTask,
    'shield': ActivateShieldTask,
    'dsb_records': DSBRecordsTask,
}

TASK_ALIASES = {
    'alli_gather': 'alliance_gather',
}

# Tasks that participate in the automatic cycle and can be toggled on/off.
# 'launch' and 'learn_squads' are not included — 'launch' runs automatically,
# and 'learn_squads' is manual/on-demand only.
CYCLE_TASKS = frozenset({'help', 'dig', 'lucky_gift', 'rally', 'congratulations', 'gather', 'alliance_gather'})
SIMPLE_CYCLE_TASKS = ('help', 'dig', 'lucky_gift', 'congratulations')
PROTECTED_SUPERVISOR_TASKS = frozenset({'dig', 'learn_squads', 'shield', 'dsb_records'})
RALLY_SUBTASKS = ('de', 'ds', 'dw', 'zb')
_DEFAULT_RALLY_LEVELS = {'DE': [30, 30], 'DS': [30, 30], 'DW': [210, 220], 'ZB': 70}
DEFAULT_DAILY_DE_TARGET = 40
DEFAULT_DAILY_DS_TARGET = 0


def _normalize_rally_tasks_value(raw_rally) -> list:
    """Convert unified tasks['rally'] (dict or list) into canonical rally_preference list."""
    if isinstance(raw_rally, dict):
        force_off = raw_rally.get('enabled') is False
        if force_off:
            print("[!] tasks.rally['enabled']=False disables all rally sub-tasks; prefer per-subtask 'enabled'.")
        prefs = []
        for raw_key, raw_val in raw_rally.items():
            cname = str(raw_key).strip().upper()
            if not cname or cname == 'ENABLED':
                continue
            if isinstance(raw_val, dict):
                entry = {'name': cname}
                entry.update(copy.deepcopy(raw_val))
                entry['name'] = cname
                if force_off:
                    entry['enabled'] = False
                prefs.append(entry)
            elif isinstance(raw_val, bool):
                entry = {'name': cname, 'enabled': False if force_off else raw_val}
                if cname in _DEFAULT_RALLY_LEVELS:
                    entry['level'] = copy.deepcopy(_DEFAULT_RALLY_LEVELS[cname])
                if cname in DEFAULT_RALLY_SQUADS:
                    entry['squads'] = list(DEFAULT_RALLY_SQUADS[cname])
                entry['whitelist'] = []
                prefs.append(entry)
        return prefs
    if isinstance(raw_rally, list):
        prefs = []
        for item in raw_rally:
            if isinstance(item, dict) and item.get('name'):
                entry = copy.deepcopy(item)
                entry['name'] = str(entry['name']).strip().upper()
                prefs.append(entry)
        return prefs
    if raw_rally is False:
        return []
    return []


def normalize_account_tasks_config(acc: Optional[dict]) -> dict:
    """Normalize account task settings from unified ``tasks`` dict or legacy top-level keys.

    Supports both:
      - Unified schema: ``acc['tasks'] = {'help': {'enabled': True}, 'dig': {...}, ...}``
      - Legacy schema: ``enabled_tasks``, ``dig_strategy``, ``gather_preference``,
        ``rally_preference``, ``daily_alliance_donate``, ``daily_alliance_donate_count``,
        and legacy top-level ``gather_*`` / ``daily_*`` keys.

    When both are present, explicit entries inside ``acc['tasks']`` take precedence.
    """
    acc = acc if isinstance(acc, dict) else {}
    tasks_cfg = acc.get('tasks') if isinstance(acc.get('tasks'), dict) else None
    has_tasks_dict = tasks_cfg is not None

    raw_legacy_enabled = acc.get('enabled_tasks')
    legacy_enabled_set = (
        set(raw_legacy_enabled)
        if isinstance(raw_legacy_enabled, (list, tuple, set, frozenset))
        else None
    )

    # ---- Rally sub-task preferences ----
    if has_tasks_dict and 'rally' in tasks_cfg:
        raw_rally = tasks_cfg['rally']
        if isinstance(raw_rally, (dict, list)) or raw_rally is False:
            rally_preference = _normalize_rally_tasks_value(raw_rally)
        else:
            rally_preference = copy.deepcopy(acc.get('rally_preference', [])) if isinstance(acc.get('rally_preference'), list) else []
    else:
        rally_preference = copy.deepcopy(acc.get('rally_preference', [])) if isinstance(acc.get('rally_preference'), list) else []

    # ---- Dig strategy ----
    dig_cfg = tasks_cfg.get('dig') if (has_tasks_dict and isinstance(tasks_cfg.get('dig'), dict)) else {}
    dig_strategy = (
        dig_cfg.get('strategy')
        if dig_cfg.get('strategy') is not None
        else (
            dig_cfg.get('dig_strategy')
            if dig_cfg.get('dig_strategy') is not None
            else acc.get('dig_strategy', 'check_and_tap')
        )
    )

    # ---- Gather sub-settings ----
    tasks_gather = tasks_cfg.get('gather') if (has_tasks_dict and isinstance(tasks_cfg.get('gather'), dict)) else {}
    legacy_gp = acc.get('gather_preference') if isinstance(acc.get('gather_preference'), dict) else {}

    if 'monday_gather' in tasks_gather:
        monday_gather = bool(tasks_gather['monday_gather'])
    elif 'monday_gather' in legacy_gp:
        monday_gather = bool(legacy_gp['monday_gather'])
    elif 'monday_gather' in acc:
        monday_gather = bool(acc['monday_gather'])
    else:
        monday_gather = False

    if 'pause_sat' in tasks_gather:
        pause_gather_sat = bool(tasks_gather['pause_sat'])
    elif 'pause_sat' in legacy_gp:
        pause_gather_sat = bool(legacy_gp['pause_sat'])
    elif 'pause_gather_sat' in acc:
        pause_gather_sat = bool(acc['pause_gather_sat'])
    else:
        pause_gather_sat = True

    if 'daily_recall' in tasks_gather:
        daily_gather_recall = bool(tasks_gather['daily_recall'])
    elif 'daily_recall' in legacy_gp:
        daily_gather_recall = bool(legacy_gp['daily_recall'])
    elif 'daily_gather_recall' in acc:
        daily_gather_recall = bool(acc['daily_gather_recall'])
    else:
        daily_gather_recall = True

    raw_gather_squads = (
        tasks_gather.get('squads')
        if tasks_gather.get('squads') is not None
        else (
            legacy_gp.get('squads')
            if legacy_gp.get('squads') is not None
            else acc.get('gather_squads', [2, 3])
        )
    )
    gather_squads = list(raw_gather_squads) if raw_gather_squads else [2, 3]

    if has_gather_level_config(tasks_gather):
        gather_levels = extract_gather_levels(tasks_gather, default=DEFAULT_GATHER_LEVELS)
    elif has_gather_level_config(legacy_gp):
        gather_levels = extract_gather_levels(legacy_gp, default=DEFAULT_GATHER_LEVELS)
    else:
        raw_top_levels = (
            acc.get('gather_level_range')
            if acc.get('gather_level_range') is not None
            else (
                acc.get('gather_level')
                if acc.get('gather_level') is not None
                else acc.get('gather_levels')
            )
        )
        gather_levels = expand_gather_levels(raw_top_levels, default=DEFAULT_GATHER_LEVELS)

    # ---- Daily DW / DE / DS automation settings ----
    dw_cfg = next(
        (p for p in rally_preference if isinstance(p, dict) and str(p.get('name', '')).strip().upper() == 'DW'),
        None,
    )
    if dw_cfg is not None and 'daily_auto' in dw_cfg:
        daily_dw_enabled = bool(dw_cfg['daily_auto'])
    elif dw_cfg is not None and 'daily_dw' in dw_cfg:
        daily_dw_enabled = bool(dw_cfg['daily_dw'])
    elif 'daily_dw' in acc:
        daily_dw_enabled = bool(acc['daily_dw'])
    else:
        daily_dw_enabled = True

    de_cfg = next(
        (p for p in rally_preference if isinstance(p, dict) and str(p.get('name', '')).strip().upper() == 'DE'),
        None,
    )
    if de_cfg is not None and 'daily_auto' in de_cfg:
        daily_de_enabled = bool(de_cfg['daily_auto'])
    elif de_cfg is not None and 'daily_de' in de_cfg:
        daily_de_enabled = bool(de_cfg['daily_de'])
    elif 'daily_de' in acc:
        daily_de_enabled = bool(acc['daily_de'])
    else:
        daily_de_enabled = True

    raw_de_target = (
        de_cfg.get('daily_target')
        if (de_cfg is not None and de_cfg.get('daily_target') is not None)
        else acc.get('daily_de_target')
    )
    if isinstance(raw_de_target, int) and not isinstance(raw_de_target, bool) and raw_de_target >= 1:
        daily_de_target = int(raw_de_target)
    else:
        daily_de_target = DEFAULT_DAILY_DE_TARGET

    ds_cfg = next(
        (p for p in rally_preference if isinstance(p, dict) and str(p.get('name', '')).strip().upper() == 'DS'),
        None,
    )
    raw_ds_target = (
        ds_cfg.get('daily_target')
        if (ds_cfg is not None and ds_cfg.get('daily_target') is not None)
        else (
            ds_cfg.get('daily_limit')
            if (ds_cfg is not None and ds_cfg.get('daily_limit') is not None)
            else acc.get('daily_ds_target')
        )
    )
    if isinstance(raw_ds_target, int) and not isinstance(raw_ds_target, bool) and raw_ds_target >= 0:
        daily_ds_target = int(raw_ds_target)
    else:
        daily_ds_target = DEFAULT_DAILY_DS_TARGET

    raw_ds_name = None
    if ds_cfg is not None:
        if ds_cfg.get('monster_name') is not None:
            raw_ds_name = ds_cfg.get('monster_name')
        elif ds_cfg.get('ds_name') is not None:
            raw_ds_name = ds_cfg.get('ds_name')
    if raw_ds_name is None and acc.get('rally_ds_name') is not None:
        raw_ds_name = acc.get('rally_ds_name')
    if isinstance(raw_ds_name, str) and raw_ds_name.strip():
        rally_ds_name = raw_ds_name.strip()
    else:
        rally_ds_name = None

    # ---- Daily alliance donate ----
    raw_donate = tasks_cfg.get('donate') if has_tasks_dict else None
    if isinstance(raw_donate, bool):
        daily_alliance_donate = raw_donate
    elif isinstance(raw_donate, dict) and 'enabled' in raw_donate:
        daily_alliance_donate = bool(raw_donate['enabled'])
    elif 'daily_alliance_donate' in acc:
        daily_alliance_donate = bool(acc['daily_alliance_donate'])
    else:
        daily_alliance_donate = True

    raw_donate_count = None
    if isinstance(raw_donate, dict) and raw_donate.get('daily_count') is not None:
        raw_donate_count = raw_donate.get('daily_count')
    elif isinstance(raw_donate, dict) and raw_donate.get('daily_alliance_donate_count') is not None:
        raw_donate_count = raw_donate.get('daily_alliance_donate_count')
    else:
        raw_donate_count = acc.get('daily_alliance_donate_count')
    if isinstance(raw_donate_count, int) and not isinstance(raw_donate_count, bool) and raw_donate_count > 0:
        daily_alliance_donate_count = int(raw_donate_count)
    else:
        daily_alliance_donate_count = None

    # ---- Alliance dig (S2) ----
    raw_adig = tasks_cfg.get('alliance_gather') if has_tasks_dict else None
    raw_adig_squads = (
        raw_adig.get('squads')
        if (isinstance(raw_adig, dict) and raw_adig.get('squads') is not None)
        else acc.get('alliance_gather_squads')
    )
    alliance_gather_squads = []
    if isinstance(raw_adig_squads, (list, tuple)):
        for s in raw_adig_squads:
            if not isinstance(s, bool) and isinstance(s, int) and s in (1, 2, 3, 4) and s not in alliance_gather_squads:
                alliance_gather_squads.append(s)
    if not alliance_gather_squads:
        alliance_gather_squads = list(DEFAULT_ALLIANCE_GATHER_SQUADS)

    # ---- Enabled cycle tasks ----
    def _is_cycle_task_enabled(name: str, default: bool = True) -> bool:
        if has_tasks_dict and name in tasks_cfg:
            val = tasks_cfg[name]
            if isinstance(val, bool):
                return val
            if isinstance(val, dict):
                if 'enabled' in val:
                    return bool(val['enabled'])
                if legacy_enabled_set is not None:
                    return name in legacy_enabled_set
                return True
        if legacy_enabled_set is not None:
            return name in legacy_enabled_set
        return default

    enabled_set = set()
    for tname in SIMPLE_CYCLE_TASKS + ('gather',):
        if _is_cycle_task_enabled(tname, True):
            enabled_set.add(tname)
    if _is_cycle_task_enabled('alliance_gather', False):
        enabled_set.add('alliance_gather')

    if has_tasks_dict:
        if any(isinstance(p, dict) and bool(p.get('enabled', False)) for p in rally_preference):
            enabled_set.add('rally')
    elif legacy_enabled_set is not None:
        if 'rally' in legacy_enabled_set:
            enabled_set.add('rally')
    else:
        enabled_set.add('rally')

    shield_config = extract_account_shield_config(acc)
    dsb_config = extract_account_dsb_config(acc, mode='main')

    return {
        'uses_unified_tasks': has_tasks_dict,
        'enabled_tasks': enabled_set,
        'rally_preference': rally_preference,
        'dig_strategy': dig_strategy,
        'gather_squads': gather_squads,
        'gather_levels': gather_levels,
        'alliance_gather_squads': alliance_gather_squads,
        'monday_gather': monday_gather,
        'pause_gather_sat': pause_gather_sat,
        'daily_gather_recall': daily_gather_recall,
        'daily_dw_enabled': daily_dw_enabled,
        'daily_de_enabled': daily_de_enabled,
        'daily_de_target': daily_de_target,
        'daily_ds_target': daily_ds_target,
        'rally_ds_name': rally_ds_name,
        'daily_alliance_donate': daily_alliance_donate,
        'daily_alliance_donate_count': daily_alliance_donate_count,
        'shield_config': shield_config,
        'dsb_config': dsb_config,
    }

# Priority-ordered trigger detection for the automatic cycle: task name →
# notification template + match threshold (mirrors what each task uses).
# A single screenshot drives the decision; the first matching task acts and
# the cycle ends so the next pass rescans a settled screen.
CYCLE_DETECTORS = (
    ('dig',        'extravacator_notification.png', 0.8, (600,1300,750,1480)),  # scan area for dig notification
    ('lucky_gift', 'lucky_gift_notification.png',   0.82, (600,1300,750,1480)),  # scan area for lucky gift notification
    ('rally',     'party_notification_btn.png',    0.8, (770, 966, 872, 1072)),
    ('congratulations', 'congrats_notification.png', 0.8, (600,1300,750,1480)),
    ('help',       'help_btn.png',                  0.82, (645,1060,960,1190)),  # scan area for help notification
    ('alliance_gather', 'alliance_gather_btn.png',        ALLIANCE_GATHER_BTN_THRESHOLD, ALLIANCE_GATHER_BTN_AREA),
)

def _persist_settings_after(method):
    """Decorator: save the engine's user-tunable settings after a setter runs."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        finally:
            self._save_settings()
    return wrapper


class _CycleFrameCache:
    """Per-_cycle_tasks() frame-local cache. Never stored on BotEngine or keyed by id(screen)."""

    def __init__(self, screen):
        self.screen = screen
        self._gray = None
        self._gray_computed = False
        self._templates = {}
        self.sidebar_ocr = {}

    def reset(self, screen):
        self.screen = screen
        self._gray = None
        self._gray_computed = False
        self._templates.clear()
        self.sidebar_ocr.clear()

    def clear(self):
        self._gray = None
        self._gray_computed = False
        self._templates.clear()
        self.sidebar_ocr.clear()

    def get_gray(self):
        if not self._gray_computed:
            self._gray_computed = True
            scr = self.screen
            if scr is not None and getattr(scr, 'size', 0) > 0:
                if scr.ndim == 2:
                    self._gray = scr
                elif scr.ndim == 3:
                    if scr.shape[2] == 3:
                        self._gray = cv2.cvtColor(scr, cv2.COLOR_BGR2GRAY)
                    elif scr.shape[2] == 4:
                        self._gray = cv2.cvtColor(scr, cv2.COLOR_BGRA2GRAY)
        return self._gray

    def match_image(self, matcher):
        """Return cached grayscale frame for real TemplateMatcher; BGR screen for custom stubs."""
        if (
            type(matcher) is TemplateMatcher
            and 'find_template' not in matcher.__dict__
            and 'find_template_img' not in matcher.__dict__
            and 'find_all_masked' not in matcher.__dict__
        ):
            gray = self.get_gray()
            if gray is not None:
                return gray
        return self.screen

    def find_template(
        self,
        matcher,
        asset_name: str,
        threshold: float = 0.82,
        scan_area=None,
        min_brightness_ratio=None,
    ):
        key = (asset_name, threshold, scan_area, min_brightness_ratio)
        if key in self._templates:
            return self._templates[key]
        img = self.match_image(matcher)
        path = os.path.join(ASSETS_DIR, asset_name)
        kwargs = {'threshold': threshold}
        if scan_area is not None:
            kwargs['scan_area'] = scan_area
        if min_brightness_ratio is not None:
            kwargs['min_brightness_ratio'] = min_brightness_ratio
        try:
            pos = matcher.find_template(img, path, **kwargs)
        except TypeError:
            kwargs.pop('min_brightness_ratio', None)
            pos = matcher.find_template(img, path, **kwargs)
        self._templates[key] = pos
        return pos


class TeamState(Enum):
    UNKNOWN = 0
    DIGGING = 1
    IDLE = 2
    RALLYING = 3
    MOVING = 4
    GATHERING = 5
    BUSY = 6
    RETURNING = 7
    DEAD = 8


class GatherKind(Enum):
    NORMAL = 'normal'
    ALLIANCE_GATHER = 'alliance_gather'
    DIG = 'dig'


class Stats:
    DAILY_RESET_HOUR = 11

    def __init__(self, now_fn=None):
        self._lock = threading.RLock()
        self._now_fn = now_fn or datetime.now
        self.alliance_help_count = 0
        self.dig_count = 0
        self.lucky_gift_count = 0
        self.congratulations_count = 0
        self.gather_count = 0
        self.alliance_gather_count = 0
        self.alliance_donate_count = 0
        self.rally_de_count = 0
        self.rally_ds_count = 0
        self.rally_dw_count = 0
        self.rally_zb_count = 0
        self.today_alliance_help_count = 0
        self.today_dig_count = 0
        self.today_lucky_gift_count = 0
        self.today_congratulations_count = 0
        self.today_gather_count = 0
        self.today_alliance_gather_count = 0
        self.today_alliance_donate_count = 0
        self.today_rally_de_count = 0
        self.today_rally_ds_count = 0
        self.today_rally_dw_count = 0
        self.today_rally_zb_count = 0
        self._day_key = self.game_day_key(self._now_fn())

    def game_day_key(self, now: datetime):
        """Return the game-day date key (11:00 AM -> next day 10:59 AM)."""
        return now.date() if now.hour >= self.DAILY_RESET_HOUR else (now - timedelta(days=1)).date()

    def _reset_today_counters(self):
        self.today_alliance_help_count = 0
        self.today_dig_count = 0
        self.today_lucky_gift_count = 0
        self.today_congratulations_count = 0
        self.today_gather_count = 0
        self.today_alliance_gather_count = 0
        self.today_alliance_donate_count = 0
        self.today_rally_de_count = 0
        self.today_rally_ds_count = 0
        self.today_rally_dw_count = 0
        self.today_rally_zb_count = 0

    def _rollover_if_new_day(self):
        with self._lock:
            cur_key = self.game_day_key(self._now_fn())
            if cur_key != self._day_key:
                self._reset_today_counters()
                self._day_key = cur_key

    def record_help(self):
        with self._lock:
            self._rollover_if_new_day()
            self.alliance_help_count += 1
            self.today_alliance_help_count += 1

    def record_dig(self):
        with self._lock:
            self._rollover_if_new_day()
            self.dig_count += 1
            self.today_dig_count += 1

    def record_lucky_gift(self):
        with self._lock:
            self._rollover_if_new_day()
            self.lucky_gift_count += 1
            self.today_lucky_gift_count += 1

    def record_congratulations(self):
        with self._lock:
            self._rollover_if_new_day()
            self.congratulations_count += 1
            self.today_congratulations_count += 1

    def record_gather(self):
        with self._lock:
            self._rollover_if_new_day()
            self.gather_count += 1
            self.today_gather_count += 1

    def record_alliance_gather(self):
        with self._lock:
            self._rollover_if_new_day()
            self.alliance_gather_count += 1
            self.today_alliance_gather_count += 1

    def record_donate(self, count: int = 1):
        with self._lock:
            self._rollover_if_new_day()
            n = max(0, int(count or 0))
            self.alliance_donate_count += n
            self.today_alliance_donate_count += n

    def record_rally(self, monster_type):
        with self._lock:
            self._rollover_if_new_day()
            if monster_type is None:
                return
            key = (getattr(monster_type, 'name', None) or str(monster_type)).strip().upper()
            if key == 'DE':
                self.rally_de_count += 1
                self.today_rally_de_count += 1
            elif key == 'DS':
                self.rally_ds_count += 1
                self.today_rally_ds_count += 1
            elif key == 'DW':
                self.rally_dw_count += 1
                self.today_rally_dw_count += 1
            elif key == 'ZB':
                self.rally_zb_count += 1
                self.today_rally_zb_count += 1

    def get_today_rally_count(self, monster_type) -> int:
        with self._lock:
            self._rollover_if_new_day()
            if monster_type is None:
                return 0
            key = (getattr(monster_type, 'name', None) or str(monster_type)).strip().upper()
            if key == 'DE':
                return int(self.today_rally_de_count)
            if key == 'DS':
                return int(self.today_rally_ds_count)
            if key == 'DW':
                return int(self.today_rally_dw_count)
            if key == 'ZB':
                return int(self.today_rally_zb_count)
            return 0

    def format_stats(self) -> str:
        with self._lock:
            self._rollover_if_new_day()
            today_rallies = self.today_rally_de_count + self.today_rally_ds_count + self.today_rally_dw_count + self.today_rally_zb_count
            total_rallies = self.rally_de_count + self.rally_ds_count + self.rally_dw_count + self.rally_zb_count
            return (
                "📊 Stats (Today 11:00–10:59 | Total)\n"
                f"Alliance Help Executed: {self.today_alliance_help_count} | Total: {self.alliance_help_count}\n"
                f"Digging Executed: {self.today_dig_count} | Total: {self.dig_count}\n"
                f"Lucky Gift Collected: {self.today_lucky_gift_count} | Total: {self.lucky_gift_count}\n"
                f"Congratulations Gifts Collected: {self.today_congratulations_count} | Total: {self.congratulations_count}\n"
                f"Gold Mines Gathered: {self.today_gather_count} | Total: {self.gather_count}\n"
                f"Alliance Gather Dispatched: {self.today_alliance_gather_count} | Total: {self.alliance_gather_count}\n"
                f"Alliance Tech Donated (Normal): {self.today_alliance_donate_count} | Total: {self.alliance_donate_count}\n"
                f"Rallies Joined (Today): {today_rallies} (DE: {self.today_rally_de_count}, DS: {self.today_rally_ds_count}, DW: {self.today_rally_dw_count}, ZB: {self.today_rally_zb_count})\n"
                f"Rallies Joined (Total): {total_rallies} (DE: {self.rally_de_count}, DS: {self.rally_ds_count}, DW: {self.rally_dw_count}, ZB: {self.rally_zb_count})"
            )

    def print_stats(self):
        print("==========================================")
        print("                Stats Report               ")
        print("==========================================")
        print(self.format_stats())

    def reset(self, today_only: bool = False):
        with self._lock:
            self._reset_today_counters()
            self._day_key = self.game_day_key(self._now_fn())
            if not today_only:
                self.alliance_help_count = 0
                self.dig_count = 0
                self.lucky_gift_count = 0
                self.congratulations_count = 0
                self.gather_count = 0
                self.alliance_gather_count = 0
                self.alliance_donate_count = 0
                self.rally_de_count = 0
                self.rally_ds_count = 0
                self.rally_dw_count = 0
                self.rally_zb_count = 0

class BotEngine:
    """Controllable game loop: pause/stop events + a queue for remotely
    requested tasks. The loop thread never exits; /stop only halts the
    automatic cycle so manual /run commands still work."""

    MAX_CONSECUTIVE_SCREENSHOT_FAILURES = 5
    MAX_CONSECUTIVE_ERRORS = 5
    VALID_RECOVER_MODES = ('off', 'safe', 'full')
    MAX_STUCK_BACK_ATTEMPTS = 3
    MAX_RESTARTS_PER_HOUR = 3
    BLACK_FRAME_MEAN_THRESHOLD = 5.0
    BLACK_FRAME_MAX_THRESHOLD = 15.0
    MAX_CONSECUTIVE_BLACK_FRAMES = 3
    DEFAULT_FROZEN_SCREEN_TIMEOUT = 600.0
    DEFAULT_IDLE_LIVENESS_TIMEOUT = 1200.0
    FROZEN_CHAT_PROBE_POS = (400, 1500)
    FROZEN_CHAT_PROBE_WAIT_SECONDS = 1.2
    MAINTENANCE_RETRY_INTERVAL_SECONDS = 600.0
    MAINTENANCE_CONFIRM_WAIT_SECONDS = 120.0
    MAINTENANCE_OCR_KEYWORDS = (
        '維護', '维护', '更新', 'maintenance',
        '斷開連接', '断开连接', '重新啟動', '重新启动', 'disconnected',
    )
    MAINTENANCE_OCR_SCAN_AREA = (80, 450, 820, 1250)
    MAINTENANCE_CONFIRM_KEYWORDS = ('確定', '确定', '確認', '确认', 'confirm', 'ok')
    MAINTENANCE_CONFIRM_SCAN_AREA = (150, 700, 750, 1250)
    MAINTENANCE_CONFIRM_FALLBACK_POS = (450, 960)
    CAPTURE_CLEANUP_INTERVAL_SECONDS = 86400.0
    GATHER_SUCCESS_COOLDOWN = 15.0
    GATHER_FAIL_COOLDOWN = 600.0
    ALLIANCE_GATHER_SUCCESS_COOLDOWN = 15.0
    ALLIANCE_GATHER_FAIL_COOLDOWN = 60.0
    SAT_GATHER_PAUSE_START_WEEKDAY = 5  # Saturday
    SAT_GATHER_PAUSE_START_HOUR = 11
    SAT_GATHER_PAUSE_END_WEEKDAY = 6    # Sunday
    SAT_GATHER_PAUSE_END_HOUR = 11
    MONDAY_GATHER_SQUADS = (2, 3, 4)
    MONDAY_GATHER_START_WEEKDAY = 6  # Sunday
    MONDAY_GATHER_START_HOUR = 23
    MONDAY_GATHER_END_WEEKDAY = 0    # Monday
    MONDAY_GATHER_END_HOUR = 11
    TUESDAY_RECALL_WEEKDAY = 1       # Tuesday
    TUESDAY_RECALL_HOUR = 10
    TUESDAY_RECALL_START_MINUTE = 55
    TUESDAY_RECALL_END_MINUTE = 59
    MONDAY_GATHER_RETRY_COOLDOWN = 900.0
    MONDAY_GATHER_WAIT_BUSY_COOLDOWN = 30.0
    TUESDAY_RECALL_DONE_COOLDOWN = 60.0
    DAILY_RECALL_START_HOUR = 10
    DAILY_RECALL_START_MINUTE = 55
    DAILY_RECALL_END_HOUR = 11
    DAILY_RECALL_END_MINUTE = 30
    DAILY_RECALL_DONE_COOLDOWN = 60.0
    DAILY_DW_START_HOUR = 11
    DAILY_DW_START_MINUTE = 0
    DAILY_DW_END_HOUR = 11
    DAILY_DW_END_MINUTE = 30
    DAILY_DE_START_HOUR = 11
    DAILY_DE_START_MINUTE = 0
    DAILY_DE_END_HOUR = 12
    DAILY_DE_END_MINUTE = 30
    DAILY_DE_DEFAULT_TARGET = DEFAULT_DAILY_DE_TARGET
    DAILY_DS_DEFAULT_TARGET = DEFAULT_DAILY_DS_TARGET
    SETTINGS_VERSION = 3
    DAILY_DONATE_HOUR = 5
    DAILY_DONATE_MINUTE = 0
    DAILY_DONATE_RETRY_COOLDOWN = 300.0
    DAILY_DONATE_MAX_ATTEMPTS = 3
    SQUAD_IDS = (1, 2, 3, 4)
    SQUAD_SCAN_AREA = (10, 340, 115, 760)
    SQUAD_TEMPLATE_MIN_STD = 25.0
    SQUAD_MOVING_RECHECK_SECONDS = 15.0
    SQUAD_GATHERING_RECHECK_SECONDS = 60.0
    MAX_SQUAD_CONFIRM_BASE_ATTEMPTS = 3
    MAX_WORLD_NAV_ATTEMPTS = 4
    SQUAD_IDLE_MISS_THRESHOLD = 2
    SQUAD_DEAD_SKULL_THRESHOLD = 0.82
    SQUAD_DEAD_PORTRAIT_THRESHOLD = 0.65
    LOGOUT_OCR_KEYWORDS = (
        '其他裝置', '其他設備', '其他设备', '在其他', '異地', '异地',
        '重新登錄', '重新登录', '頂號', '顶号', 'another device', 'logged in',
    )
    LOGOUT_OCR_SCAN_AREA = (80, 450, 820, 1250)

    def __init__(self, driver: DriverProtocol, cycle_interval: float = 3.0,
                 logger: ActivityLogger = None, user_id: str = '',
                 enabled_tasks=None, recover_mode: str = None,
                 game_package: str = None,
                 frozen_screen_timeout: float = DEFAULT_FROZEN_SCREEN_TIMEOUT,
                 idle_liveness_timeout: float = DEFAULT_IDLE_LIVENESS_TIMEOUT,
                 gather_squads=None, gather_levels=None,
                 alliance_gather_squads=None,
                 pause_gather_sat: Optional[bool] = None,
                 daily_gather_recall: Optional[bool] = None,
                 daily_dw_enabled: Optional[bool] = None,
                 daily_de_enabled: Optional[bool] = None,
                 daily_de_target: Optional[int] = None,
                 daily_ds_target: Optional[int] = None,
                 daily_alliance_donate: Optional[bool] = None,
                 daily_alliance_donate_count: Optional[int] = None,
                 settings_path: Optional[str] = None,
                 shield_config: Optional[dict] = None,
                 shield_state_path: Optional[str] = None,
                 dsb_config: Optional[dict] = None,
                 dsb_state_path: Optional[str] = None):
        self.user_id = user_id
        # JSON file where settings changed at runtime (Telegram) are saved so a
        # /reboot or crash restart keeps them. None = no persistence.
        self._settings_path = settings_path
        self._settings_save_lock = threading.Lock()
        self.driver = driver
        self._now_fn = datetime.now
        self.stats = Stats(now_fn=lambda: self._now_fn())
        # Lock order: _squad_scan_lock -> _config_lock -> _squad_lock.
        # Never acquire _config_lock while holding _squad_lock.
        self._squad_scan_lock = threading.Lock()
        self._config_lock = threading.RLock()
        self._squad_lock = threading.RLock()
        self.enabled_tasks: set = set(enabled_tasks) if enabled_tasks is not None else set(CYCLE_TASKS)
        self.cycle_interval = cycle_interval
        self.logger = logger or ActivityLogger(user_id=user_id)
        self.command_queue = queue.Queue()
        self.kill_event = create_kill_event()
        self.stop_event = threading.Event()   # set = auto loop stopped
        self.pause_event = threading.Event()  # set = paused
        self.exit_event = threading.Event()   # set = process shutdown
        self.stop_event.set()                 # start in stopped state; /start to begin
        self.ocr_engine = OCREngine.shared()
        self.matcher = TemplateMatcher()
        self.is_fresh_start = False
        self.current_task = None
        self._notifier = None
        self._photo_notifier = None
        self._image_notifier = None
        self._thread = None
        self.squad_states = {sid: TeamState.IDLE for sid in self.SQUAD_IDS}
        self.squad_gather_kinds = {sid: None for sid in self.SQUAD_IDS}
        self.squad_positions = {sid: None for sid in self.SQUAD_IDS}
        self.squad_status_details = {sid: '' for sid in self.SQUAD_IDS}
        self._squad_ocr_checked_at = {sid: 0.0 for sid in self.SQUAD_IDS}
        self._squad_miss_counts = {sid: 0 for sid in self.SQUAD_IDS}
        self._squad_state_epoch = {sid: 0 for sid in self.SQUAD_IDS}
        self.team_state = self.squad_states[1]
        self._squad_templates = {}
        self._pending_world_nav = False
        self._pending_recall_gathering = False
        self._pending_squad_confirm = False
        self._squad_confirm_base_attempts = 0
        self._gather_cooldown_until = 0.0
        self._alliance_gather_cooldown_until = 0.0
        self._pause_gather_sat = True
        self._sat_pause_notified_key: Optional[str] = None
        self._sat_resume_notified_key: Optional[str] = None
        self._monday_gather_enabled = False
        self._monday_gather_active_week_key: Optional[str] = None
        self._monday_gather_ended_week_key: Optional[str] = None
        self._monday_gather_cooldown_until = 0.0
        self._monday_gather_all_done_notified = False
        self._tuesday_recall_done_date: Optional[str] = None
        self._tuesday_recall_cooldown_until = 0.0
        self._daily_gather_recall = True
        self._daily_recall_cooldown_until = 0.0
        self._daily_recall_done_date: Optional[str] = None
        self._daily_recall_paused_date: Optional[str] = None
        self._daily_recall_resumed_date: Optional[str] = None
        self._daily_recall_auto_resumed_date: Optional[str] = None
        self._daily_dw_enabled = True
        self._daily_dw_triggered_date: Optional[str] = None
        self._daily_dw_active_date: Optional[str] = None
        self._daily_dw_restore_gather = False
        self._alliance_gather_restore_needed = False
        self._alliance_gather_paused_reason: Optional[str] = None
        self._alliance_gather_override_date: Optional[str] = None
        self._daily_de_enabled = True
        self._daily_de_target = self.DAILY_DE_DEFAULT_TARGET
        self._daily_de_triggered_date: Optional[str] = None
        self._daily_de_active_date: Optional[str] = None
        self._daily_de_restore_gather = False
        self._daily_de_joined_count = 0
        self._daily_ds_target = self.DAILY_DS_DEFAULT_TARGET
        self._daily_alliance_donate = True
        self._daily_alliance_donate_count: Optional[int] = None
        self._daily_donate_done_date: Optional[str] = None
        self._daily_donate_attempt_date: Optional[str] = None
        self._daily_donate_attempts = 0
        self._daily_donate_cooldown_until = 0.0
        self._consecutive_screenshot_failures = 0
        self._consecutive_errors = 0
        self._consecutive_stuck = 0
        self._consecutive_black_frames = 0
        self._frozen_screen_timeout = float(frozen_screen_timeout)
        self._idle_liveness_timeout = float(idle_liveness_timeout)
        self._last_frame_thumb = None
        self._last_frame_change_ts = time.monotonic()
        self._last_liveness_ts = time.monotonic()
        self._frozen_recovery_active = False
        self._last_capture_cleanup_ts = time.monotonic()
        self._restart_timestamps = []
        self._logout_locked = False
        self._driver_disconnected_notified = False

        matched_acc = None
        for acc in ACCOUNTS:
            if user_id == acc.get('user_id'):
                matched_acc = acc
                break
        norm_cfg = normalize_account_tasks_config(matched_acc)
        self._uses_unified_tasks_config = norm_cfg['uses_unified_tasks']
        if enabled_tasks is None:
            self.enabled_tasks = set(norm_cfg['enabled_tasks'])
        self._rally_preference = norm_cfg['rally_preference']
        self._dig_strategy = norm_cfg['dig_strategy']
        self._monday_gather_enabled = norm_cfg['monday_gather']

        self._pause_gather_sat = (
            bool(pause_gather_sat) if pause_gather_sat is not None else norm_cfg['pause_gather_sat']
        )
        self._daily_gather_recall = (
            bool(daily_gather_recall) if daily_gather_recall is not None else norm_cfg['daily_gather_recall']
        )
        self._daily_dw_enabled = (
            bool(daily_dw_enabled) if daily_dw_enabled is not None else norm_cfg['daily_dw_enabled']
        )
        self._daily_de_enabled = (
            bool(daily_de_enabled) if daily_de_enabled is not None else norm_cfg['daily_de_enabled']
        )

        if daily_de_target is not None:
            if isinstance(daily_de_target, int) and not isinstance(daily_de_target, bool) and daily_de_target >= 1:
                self._daily_de_target = int(daily_de_target)
            else:
                self._daily_de_target = self.DAILY_DE_DEFAULT_TARGET
        else:
            self._daily_de_target = norm_cfg['daily_de_target']

        if daily_ds_target is not None:
            if isinstance(daily_ds_target, int) and not isinstance(daily_ds_target, bool) and daily_ds_target >= 0:
                self._daily_ds_target = int(daily_ds_target)
            else:
                self._daily_ds_target = self.DAILY_DS_DEFAULT_TARGET
        else:
            self._daily_ds_target = norm_cfg['daily_ds_target']

        self._daily_alliance_donate = (
            bool(daily_alliance_donate) if daily_alliance_donate is not None else norm_cfg['daily_alliance_donate']
        )

        if daily_alliance_donate_count is not None:
            if (
                isinstance(daily_alliance_donate_count, int)
                and not isinstance(daily_alliance_donate_count, bool)
                and daily_alliance_donate_count > 0
            ):
                self._daily_alliance_donate_count = int(daily_alliance_donate_count)
            else:
                self._daily_alliance_donate_count = None
        else:
            self._daily_alliance_donate_count = norm_cfg['daily_alliance_donate_count']

        self._gather_squads = (
            list(gather_squads) if gather_squads else list(norm_cfg['gather_squads'])
        )
        cleaned_adig_squads = self._clean_int_list(list(alliance_gather_squads), (1, 2, 3, 4)) if alliance_gather_squads else []
        self._alliance_gather_squads = (
            cleaned_adig_squads if cleaned_adig_squads else list(norm_cfg['alliance_gather_squads'])
        )
        parsed_init_levels = (
            expand_gather_levels(gather_levels, default=None)
            if gather_levels
            else None
        )
        self._gather_levels = (
            parsed_init_levels if parsed_init_levels else list(norm_cfg['gather_levels'])
        )
        self._shield_cfg = (
            normalize_shield_config(shield_config)
            if shield_config is not None
            else norm_cfg['shield_config']
        )
        if shield_state_path:
            resolved_shield_state_path = str(shield_state_path)
        else:
            uid_slug = (user_id or 'default').replace('/', '_').replace('\\', '_')
            if settings_path:
                state_dir = os.path.dirname(os.path.abspath(settings_path)) or LOG_DIR
            else:
                db_path = getattr(self.logger, 'db_path', None)
                if db_path and str(db_path) != ':memory:':
                    state_dir = os.path.dirname(os.path.abspath(str(db_path))) or LOG_DIR
                else:
                    state_dir = LOG_DIR
            resolved_shield_state_path = os.path.join(state_dir, f'shield_state_{uid_slug}.json')
        self._shield_state_path = resolved_shield_state_path
        self._shield_state_store = ShieldStateStore(self._shield_state_path)
        self._shield_cooldown_until = 0.0
        self._shield_fail_slot_key = ''
        self._shield_fail_attempts = 0

        self._dsb_cfg = (
            normalize_dsb_config(dsb_config, mode='main')
            if dsb_config is not None
            else norm_cfg['dsb_config']
        )
        if dsb_state_path:
            resolved_dsb_state_path = str(dsb_state_path)
        else:
            import config as _cfg
            _base_dir = getattr(_cfg, 'BASE_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            default_alt_log_dir = getattr(_cfg, 'ALT_LOG_DIR', os.path.join(_base_dir, 'logs_alt'))
            resolved_dsb_state_path = getattr(
                _cfg, 'ALT_DSB_STATE_PATH', os.path.join(default_alt_log_dir, 'dsb_records_state.json')
            )
        self._dsb_state_path = resolved_dsb_state_path
        self._dsb_state_store = DSBRecordsStateStore(self._dsb_state_path)
        self._dsb_cooldown_until = 0.0
        self._dsb_fail_slot_key = ''
        self._dsb_fail_attempts = 0

        raw_mode = recover_mode if recover_mode is not None else (
            matched_acc.get('recover', 'safe') if matched_acc else 'safe'
        )
        normalized_mode = str(raw_mode).strip().lower() if raw_mode is not None else 'safe'
        if normalized_mode not in self.VALID_RECOVER_MODES:
            print(f"[!] Invalid recover mode {raw_mode!r}; defaulting to 'safe'.")
            normalized_mode = 'safe'
        self._recover_mode = normalized_mode

        self._game_package = (
            game_package
            if game_package is not None
            else (matched_acc.get('game_package', 'com.fun.lastwar.gp') if matched_acc else 'com.fun.lastwar.gp')
        )
        self._account_ds_name_default: Optional[str] = norm_cfg['rally_ds_name']
        self._rally_ds_name_override: Optional[str] = None

        with self._config_lock:
            self._config_baseline = json.loads(
                json.dumps(self._settings_fields_snapshot_locked(), ensure_ascii=False)
            )

        needs_settings_save = self._load_saved_settings()

        # Reconcile rally/gather mutual exclusion at startup (after persisted
        # settings load so runtime preferences take precedence).
        if 'rally' in self.enabled_tasks and 'gather' in self.enabled_tasks:
            if any(p.get('enabled', False) for p in self._rally_preference):
                self.enabled_tasks.discard('gather')
                print("[*] Startup task reconciliation: rally sub-task enabled — disabled 'gather'.")
            else:
                self.enabled_tasks.discard('rally')
                print("[*] Startup task reconciliation: no rally sub-task enabled — disabled 'rally'.")

        if needs_settings_save:
            self._save_settings()

        self._load_initial_squad_templates()

        # create all task instances here
        self._task_instances = {}
        for name in TASK_MAP:
            if name in ('shield', 'dsb_records'):
                continue
            self._task_instances[name] = self._build_task_instance(name)
        if 'rally' in self._task_instances:
            self._task_instances['rally']._rally_preference = self._rally_preference
            self._task_instances['rally']._ds_name = self._rally_ds_name_override or self._account_ds_name_default
        if 'dig' in self._task_instances:
            self._task_instances['dig'].dig_strategy = self._dig_strategy
        for task in self._task_instances.values():
            self._wire_task_notifiers(task)

    # ---- persisted runtime settings ----

    def _settings_fields_snapshot_locked(self) -> dict:
        return {
            'enabled_tasks': sorted(t for t in self.enabled_tasks if t in CYCLE_TASKS),
            'rally_preference': copy.deepcopy(self._rally_preference),
            'dig_strategy': self._dig_strategy,
            'recover_mode': self._recover_mode,
            'cycle_interval': float(self.cycle_interval),
            'gather_squads': list(self._gather_squads),
            'gather_levels': list(self._gather_levels),
            'alliance_gather_squads': list(self._alliance_gather_squads),
            'monday_gather': bool(self._monday_gather_enabled),
            'pause_gather_sat': bool(self._pause_gather_sat),
            'daily_gather_recall': bool(self._daily_gather_recall),
            'daily_dw_enabled': bool(self._daily_dw_enabled),
            'daily_de_enabled': bool(self._daily_de_enabled),
            'daily_de_target': int(self._daily_de_target),
            'daily_ds_target': int(self._daily_ds_target),
            'rally_ds_name': self._rally_ds_name_override or self._account_ds_name_default or get_rally_ds_name(),
            'daily_alliance_donate': bool(self._daily_alliance_donate),
        }

    def _settings_snapshot(self) -> dict:
        with self._config_lock:
            snap = {'version': self.SETTINGS_VERSION}
            snap.update(self._settings_fields_snapshot_locked())
            snap['config_baseline'] = copy.deepcopy(self._config_baseline)
            dw_active = self._daily_dw_active_date is not None
            de_active = self._daily_de_active_date is not None
            adig_restore = bool(self._alliance_gather_restore_needed)
            if dw_active or de_active or adig_restore:
                snap['transient_auto_overrides'] = {
                    'dw_active': dw_active,
                    'de_active': de_active,
                    'restore_gather': bool(
                        (dw_active and self._daily_dw_restore_gather)
                        or (de_active and self._daily_de_restore_gather)
                    ),
                    'restore_alliance_gather': adig_restore,
                    'alliance_gather_pause_reason': self._alliance_gather_paused_reason if adig_restore else None,
                }
            return snap

    def _save_settings(self):
        """Atomically write user-tunable settings to self._settings_path (if set)."""
        path = self._settings_path
        if not path:
            return
        with self._settings_save_lock:
            data = self._settings_snapshot()
            try:
                atomic_write_json(
                    path,
                    data,
                    indent=2,
                    ensure_ascii=False,
                    prefix='.settings_',
                    suffix='.tmp',
                    retry_permission_error=True,
                )
            except Exception as e:
                print(f"[-] Failed to save settings to {path}: {e}")

    @staticmethod
    def _clean_int_list(values, allowed) -> list:
        if not isinstance(values, list):
            return []
        cleaned = []
        for v in values:
            if isinstance(v, bool) or not isinstance(v, int) or v not in allowed:
                return []
            if v not in cleaned:
                cleaned.append(v)
        return cleaned

    @staticmethod
    def _merge_dict_three_way(current_dict: dict, base_dict: dict, runtime_dict: dict) -> tuple:
        """Three-way merge a dict field (e.g. ZB any_squad_lead_levels).

        Keys unchanged between base_dict and current_dict keep runtime_dict's state
        (including runtime additions, edits, and removals). Keys added, modified, or
        removed in current_dict relative to base_dict take effect from current_dict.
        Returns (merged_dict, changed_by_config).
        """
        merged = copy.deepcopy(runtime_dict)
        changed = False
        all_keys = list(dict.fromkeys(list(base_dict.keys()) + list(current_dict.keys())))
        for k in all_keys:
            in_cfg = k in current_dict
            in_base = k in base_dict
            if in_cfg and in_base:
                if current_dict[k] != base_dict[k]:
                    merged[k] = copy.deepcopy(current_dict[k])
                    changed = True
            elif in_cfg and not in_base:
                merged[k] = copy.deepcopy(current_dict[k])
                changed = True
            elif not in_cfg and in_base:
                merged.pop(k, None)
                changed = True
        return merged, changed

    @classmethod
    def _merge_rally_preference(
        cls,
        current_cfg: list,
        saved_base,
        saved_runtime: list,
    ) -> tuple:
        """Three-way merge persisted rally_preference with config.py by sub-task & field.

        Editing one field in config.py (e.g. adding ZB any_squad_lead_levels) only
        applies that changed field while preserving unrelated runtime overrides (such as
        /enable zb, level, squads, whitelist, or runtime /setzb lead edits).
        Returns (merged_list, overridden_labels).
        """
        def _index_by_name(items):
            out = {}
            for p in items:
                if isinstance(p, dict) and p.get('name'):
                    cname = str(p.get('name', '')).strip().upper()
                    if cname:
                        out[cname] = p
            return out

        cfg_by_name = _index_by_name(current_cfg)
        rt_by_name = _index_by_name(saved_runtime)

        if not (isinstance(saved_base, list) and all(isinstance(p, dict) and p.get('name') for p in saved_base)):
            merged = copy.deepcopy(saved_runtime)
            for p in merged:
                cname = str(p.get('name', '')).strip().upper()
                cfg_p = cfg_by_name.get(cname)
                if (
                    cname == 'ZB'
                    and 'any_squad_lead_levels' not in p
                    and isinstance(cfg_p, dict)
                    and 'any_squad_lead_levels' in cfg_p
                ):
                    p['any_squad_lead_levels'] = copy.deepcopy(cfg_p['any_squad_lead_levels'])
            return merged, []

        base_by_name = _index_by_name(saved_base)
        overridden = []
        merged = []
        ordered_names = list(dict.fromkeys(list(rt_by_name.keys()) + list(cfg_by_name.keys())))

        for cname in ordered_names:
            in_cfg = cname in cfg_by_name
            in_base = cname in base_by_name
            in_rt = cname in rt_by_name

            if in_cfg and not in_base:
                merged.append(copy.deepcopy(cfg_by_name[cname]))
                overridden.append(f'rally_preference.{cname}')
                continue

            if not in_cfg and in_base:
                overridden.append(f'rally_preference.{cname}')
                continue

            if not in_cfg and not in_base and in_rt:
                merged.append(copy.deepcopy(rt_by_name[cname]))
                continue

            cfg_p = cfg_by_name[cname]
            base_p = base_by_name[cname]
            if not in_rt:
                if cfg_p != base_p:
                    merged.append(copy.deepcopy(cfg_p))
                    overridden.append(f'rally_preference.{cname}')
                continue

            entry = copy.deepcopy(rt_by_name[cname])
            all_keys = list(dict.fromkeys(list(base_p.keys()) + list(cfg_p.keys())))
            for k in all_keys:
                if k == 'name':
                    continue
                k_in_cfg = k in cfg_p
                k_in_base = k in base_p
                if k_in_cfg and k_in_base:
                    if cfg_p[k] != base_p[k]:
                        if (
                            isinstance(cfg_p[k], dict)
                            and isinstance(base_p[k], dict)
                            and isinstance(entry.get(k), dict)
                        ):
                            merged_dict, dict_changed = cls._merge_dict_three_way(
                                cfg_p[k], base_p[k], entry[k]
                            )
                            entry[k] = merged_dict
                            if dict_changed:
                                overridden.append(f'rally_preference.{cname}.{k}')
                        else:
                            entry[k] = copy.deepcopy(cfg_p[k])
                            overridden.append(f'rally_preference.{cname}.{k}')
                elif k_in_cfg and not k_in_base:
                    if isinstance(cfg_p[k], dict) and isinstance(entry.get(k), dict):
                        merged_dict, dict_changed = cls._merge_dict_three_way(
                            cfg_p[k], {}, entry[k]
                        )
                        entry[k] = merged_dict
                        if dict_changed:
                            overridden.append(f'rally_preference.{cname}.{k}')
                    else:
                        entry[k] = copy.deepcopy(cfg_p[k])
                        overridden.append(f'rally_preference.{cname}.{k}')
                elif not k_in_cfg and k_in_base:
                    entry.pop(k, None)
                    overridden.append(f'rally_preference.{cname}.{k}')

            merged.append(entry)

        return merged, overridden

    @staticmethod
    def _rally_subtask_enable_transitions(current_cfg: list, saved_base) -> Tuple[bool, bool]:
        """Return (any_enabled_by_config, any_disabled_by_config) relative to saved_base."""
        if not isinstance(saved_base, list):
            return False, False
        base_by_name = {}
        for p in saved_base:
            if isinstance(p, dict) and p.get('name'):
                cname = str(p['name']).strip().upper()
                if cname:
                    base_by_name[cname] = p
        cfg_by_name = {}
        for p in current_cfg:
            if isinstance(p, dict) and p.get('name'):
                cname = str(p['name']).strip().upper()
                if cname:
                    cfg_by_name[cname] = p

        any_enabled = False
        any_disabled = False
        for cname, cfg_p in cfg_by_name.items():
            cfg_on = bool(cfg_p.get('enabled', False))
            base_p = base_by_name.get(cname)
            base_on = bool(base_p.get('enabled', False)) if base_p is not None else False
            if cfg_on and not base_on:
                any_enabled = True
            elif not cfg_on and base_on:
                any_disabled = True
        for cname, base_p in base_by_name.items():
            if cname not in cfg_by_name and bool(base_p.get('enabled', False)):
                any_disabled = True
        return any_enabled, any_disabled

    def _load_saved_settings(self) -> bool:
        """Override config.py defaults with settings saved by a previous run.

        If a field in config.py changed compared to the saved `config_baseline`,
        the new config.py value wins over the cached runtime override and the
        saved baseline is refreshed on disk. Both `enabled_tasks` (per task) and
        `rally_preference` (per sub-task & field, with 3-way dict merge for maps
        like ZB `any_squad_lead_levels`) merge at fine granularity so editing one
        task or sub-field in config.py never resets unrelated runtime overrides.
        Returns True when the settings file should be re-saved (after startup
        reconciliation) to refresh the baseline or migrate v1/v2 -> v3.
        """
        path = self._settings_path
        if not path or not os.path.exists(path):
            return False
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"[-] Ignoring unreadable saved settings {path}: {e}")
            return False
        if not isinstance(data, dict):
            print(f"[-] Ignoring malformed saved settings {path}")
            return False

        saved_baseline = data.get('config_baseline')
        has_baseline = isinstance(saved_baseline, dict)
        version_upgraded = data.get('version') != self.SETTINGS_VERSION

        def _config_changed(field: str) -> bool:
            return (
                has_baseline
                and field in saved_baseline
                and field in self._config_baseline
                and self._config_baseline[field] != saved_baseline[field]
            )

        applied = []
        config_overridden = []
        baseline_changed = False

        saved_rally_base = saved_baseline.get('rally_preference') if has_baseline else None
        rally_subtask_enabled_by_config, rally_subtask_disabled_by_config = (
            self._rally_subtask_enable_transitions(
                self._config_baseline['rally_preference'], saved_rally_base
            )
        )

        rally = data.get('rally_preference')
        if isinstance(rally, list) and all(isinstance(p, dict) and p.get('name') for p in rally):
            merged_rally, rally_overridden = self._merge_rally_preference(
                self._config_baseline['rally_preference'],
                saved_rally_base,
                rally,
            )
            self._rally_preference = merged_rally
            if rally_overridden:
                config_overridden.extend(rally_overridden)
            if _config_changed('rally_preference'):
                baseline_changed = True
            applied.append('rally_preference')
        elif _config_changed('rally_preference'):
            config_overridden.append('rally_preference')

        saved_tasks_raw = data.get('enabled_tasks')
        saved_base_tasks_raw = saved_baseline.get('enabled_tasks') if has_baseline else None
        current_cfg_tasks = set(self._config_baseline['enabled_tasks'])
        if isinstance(saved_tasks_raw, list):
            merged_tasks = {t for t in saved_tasks_raw if isinstance(t, str) and t in CYCLE_TASKS}
            applied.append('enabled_tasks')
            if isinstance(saved_base_tasks_raw, list):
                saved_base_tasks = {
                    t for t in saved_base_tasks_raw if isinstance(t, str) and t in CYCLE_TASKS
                }
                gather_enabled_by_config = False
                for tname in SIMPLE_CYCLE_TASKS + ('gather', 'alliance_gather'):
                    in_cfg = tname in current_cfg_tasks
                    in_base = tname in saved_base_tasks
                    if in_cfg != in_base:
                        config_overridden.append(f'tasks.{tname}.enabled')
                        if in_cfg:
                            merged_tasks.add(tname)
                            if tname == 'gather':
                                gather_enabled_by_config = True
                        else:
                            merged_tasks.discard(tname)

                rally_master_added_by_config = (
                    'rally' in current_cfg_tasks and 'rally' not in saved_base_tasks
                )
                rally_master_disabled_by_config = (
                    not self._uses_unified_tasks_config
                    and 'rally' not in current_cfg_tasks
                    and 'rally' in saved_base_tasks
                )
                if current_cfg_tasks != saved_base_tasks:
                    baseline_changed = True

                any_rally_on = any(bool(p.get('enabled', False)) for p in self._rally_preference)
                rally_activated_by_config = (
                    rally_subtask_enabled_by_config
                    or (rally_master_added_by_config and any_rally_on)
                )

                if rally_activated_by_config and not gather_enabled_by_config:
                    merged_tasks.add('rally')
                    merged_tasks.discard('gather')
                elif gather_enabled_by_config and not rally_activated_by_config:
                    merged_tasks.add('gather')
                    merged_tasks.discard('rally')
                    for p in self._rally_preference:
                        p['enabled'] = False
                elif rally_activated_by_config and gather_enabled_by_config:
                    merged_tasks.add('rally')
                    merged_tasks.discard('gather')
                    print(
                        "[*] Startup task reconciliation: both 'gather' and rally sub-task "
                        "enabled in config — keeping 'rally' and disabling 'gather'."
                    )
                else:
                    if rally_master_disabled_by_config:
                        merged_tasks.discard('rally')
                        for p in self._rally_preference:
                            p['enabled'] = False
                        config_overridden.append('tasks.rally.enabled')
                    elif rally_subtask_disabled_by_config and not any_rally_on:
                        merged_tasks.discard('rally')
            self.enabled_tasks = merged_tasks
            transient = data.get('transient_auto_overrides')
            if isinstance(transient, dict) and transient.get('restore_alliance_gather'):
                adig_disabled_by_config = (
                    isinstance(saved_base_tasks_raw, list)
                    and 'alliance_gather' in saved_base_tasks
                    and 'alliance_gather' not in current_cfg_tasks
                )
                if not adig_disabled_by_config:
                    self.enabled_tasks.add('alliance_gather')
        elif _config_changed('enabled_tasks'):
            config_overridden.append('enabled_tasks')

        if _config_changed('dig_strategy'):
            config_overridden.append('dig_strategy')
        else:
            dig = data.get('dig_strategy')
            if dig in ('check_and_tap', 'pre_tap'):
                self._dig_strategy = dig
                applied.append('dig_strategy')

        if _config_changed('recover_mode'):
            config_overridden.append('recover_mode')
        else:
            mode = data.get('recover_mode')
            if mode in self.VALID_RECOVER_MODES:
                self._recover_mode = mode
                applied.append('recover_mode')

        if _config_changed('cycle_interval'):
            config_overridden.append('cycle_interval')
        else:
            raw_interval = data.get('cycle_interval')
            if (
                isinstance(raw_interval, (int, float))
                and not isinstance(raw_interval, bool)
                and math.isfinite(raw_interval)
                and raw_interval > 0
            ):
                self.cycle_interval = float(raw_interval)
                applied.append('cycle_interval')

        if _config_changed('gather_squads'):
            config_overridden.append('gather_squads')
        else:
            squads = self._clean_int_list(data.get('gather_squads'), (2, 3, 4))
            if squads:
                self._gather_squads = squads
                applied.append('gather_squads')

        if _config_changed('alliance_gather_squads'):
            config_overridden.append('alliance_gather_squads')
        else:
            adig_squads = self._clean_int_list(data.get('alliance_gather_squads'), (1, 2, 3, 4))
            if adig_squads:
                self._alliance_gather_squads = adig_squads
                applied.append('alliance_gather_squads')

        if _config_changed('gather_levels'):
            config_overridden.append('gather_levels')
        else:
            levels = expand_gather_levels(data.get('gather_levels'), default=None)
            if levels:
                self._gather_levels = levels
                applied.append('gather_levels')

        if _config_changed('monday_gather'):
            config_overridden.append('monday_gather')
        elif isinstance(data.get('monday_gather'), bool):
            self._monday_gather_enabled = data['monday_gather']
            applied.append('monday_gather')

        if _config_changed('pause_gather_sat'):
            config_overridden.append('pause_gather_sat')
        elif isinstance(data.get('pause_gather_sat'), bool):
            self._pause_gather_sat = data['pause_gather_sat']
            applied.append('pause_gather_sat')

        if _config_changed('daily_gather_recall'):
            config_overridden.append('daily_gather_recall')
        elif isinstance(data.get('daily_gather_recall'), bool):
            self._daily_gather_recall = data['daily_gather_recall']
            applied.append('daily_gather_recall')

        if _config_changed('daily_dw_enabled'):
            config_overridden.append('daily_dw_enabled')
        elif isinstance(data.get('daily_dw_enabled'), bool):
            self._daily_dw_enabled = data['daily_dw_enabled']
            applied.append('daily_dw_enabled')

        if _config_changed('daily_de_enabled'):
            config_overridden.append('daily_de_enabled')
        elif isinstance(data.get('daily_de_enabled'), bool):
            self._daily_de_enabled = data['daily_de_enabled']
            applied.append('daily_de_enabled')

        if _config_changed('daily_de_target'):
            config_overridden.append('daily_de_target')
        else:
            raw_saved_de_target = data.get('daily_de_target')
            if (
                isinstance(raw_saved_de_target, int)
                and not isinstance(raw_saved_de_target, bool)
                and raw_saved_de_target >= 1
            ):
                self._daily_de_target = raw_saved_de_target
                applied.append('daily_de_target')

        if _config_changed('daily_ds_target'):
            config_overridden.append('daily_ds_target')
        else:
            raw_saved_ds_target = data.get('daily_ds_target')
            if (
                isinstance(raw_saved_ds_target, int)
                and not isinstance(raw_saved_ds_target, bool)
                and raw_saved_ds_target >= 0
            ):
                self._daily_ds_target = raw_saved_ds_target
                applied.append('daily_ds_target')

        if _config_changed('rally_ds_name'):
            config_overridden.append('rally_ds_name')
        else:
            raw_saved_ds_name = data.get('rally_ds_name')
            if isinstance(raw_saved_ds_name, str) and raw_saved_ds_name.strip():
                cleaned_ds_name = raw_saved_ds_name.strip()
                if cleaned_ds_name != self._config_baseline['rally_ds_name']:
                    self._rally_ds_name_override = cleaned_ds_name
                    applied.append('rally_ds_name')

        if _config_changed('daily_alliance_donate'):
            config_overridden.append('daily_alliance_donate')
        elif isinstance(data.get('daily_alliance_donate'), bool):
            self._daily_alliance_donate = data['daily_alliance_donate']
            applied.append('daily_alliance_donate')

        if applied:
            print(f"[*] Loaded saved settings from {path}: {', '.join(applied)}")
        if config_overridden:
            print(
                f"[*] Config changed since last run — using config.py for: "
                f"{', '.join(config_overridden)}"
            )

        baseline_incomplete = (
            not has_baseline
            or any(k not in saved_baseline for k in self._config_baseline)
        )
        return bool(config_overridden or baseline_incomplete or baseline_changed or version_upgraded)

    def _squad_template_path(self, squad_id: int) -> str:
        uid_slug = (self.user_id or 'default').replace('/', '_').replace('\\', '_')
        return os.path.join(LOG_DIR, f'squad_{uid_slug}_{squad_id}.png')

    @classmethod
    def _is_valid_squad_template(cls, img) -> bool:
        """Reject empty or low-contrast/flat-gray crops so corrupted captures never overwrite valid avatars."""
        if img is None or getattr(img, 'size', 0) == 0:
            return False
        return float(img.std()) >= cls.SQUAD_TEMPLATE_MIN_STD

    @staticmethod
    def _read_image_unicode(path: str):
        try:
            raw = np.fromfile(path, dtype=np.uint8)
            if raw.size == 0:
                return None
            return cv2.imdecode(raw, cv2.IMREAD_COLOR)
        except Exception:
            return None

    def _load_initial_squad_templates(self):
        """Load per-account learned squad leader portraits, falling back to assets/."""
        for sid in self.SQUAD_IDS:
            candidates = [
                self._squad_template_path(sid),
                os.path.join(ASSETS_DIR, f'squad_{sid}_leader.png'),
            ]
            if sid == 1:
                candidates.append(os.path.join(ASSETS_DIR, 'quad_leader.png'))
            for path in candidates:
                if os.path.exists(path):
                    img = self._read_image_unicode(path)
                    if self._is_valid_squad_template(img):
                        self._squad_templates[sid] = img
                        break
                    print(f"[!] Ignoring invalid/flat Squad {sid} template: {path}")

    def set_squad_template(self, squad_id: int, template_img):
        """Update and persist a learned leader avatar template for Squads 1..4."""
        if squad_id not in self.SQUAD_IDS:
            return
        if not self._is_valid_squad_template(template_img):
            std = float(template_img.std()) if template_img is not None and getattr(template_img, 'size', 0) > 0 else 0.0
            print(
                f"[!] Rejected invalid/flat Squad {squad_id} avatar template "
                f"(std={std:.1f} < {self.SQUAD_TEMPLATE_MIN_STD:.1f})"
            )
            return
        copied = template_img.copy()
        with self._config_lock:
            self._squad_templates[squad_id] = copied
        try:
            out_path = self._squad_template_path(squad_id)
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            ok, encoded = cv2.imencode('.png', copied)
            if not ok:
                raise RuntimeError('cv2.imencode(.png) failed')
            with open(out_path, 'wb') as f:
                f.write(encoded.tobytes())
        except Exception as e:
            print(f"[-] Failed to persist Squad {squad_id} avatar: {e}")
        print(f"[*] Learned Squad {squad_id} leader avatar")

    def _build_task_instance(self, name: str):
        cls = TASK_MAP[name]
        if name == 'gather':
            try:
                return cls(
                    self.driver,
                    gather_squads=list(self._gather_squads),
                    gather_levels=list(self._gather_levels),
                    on_avatar_learned=self.set_squad_template,
                )
            except TypeError:
                return cls(self.driver)
        if name == 'alliance_gather':
            try:
                return cls(
                    self.driver,
                    alliance_gather_squads=list(self._alliance_gather_squads),
                    on_avatar_learned=self.set_squad_template,
                )
            except TypeError:
                return cls(self.driver)
        if name == 'learn_squads':
            try:
                return cls(
                    self.driver,
                    gather_levels=list(self._gather_levels),
                    on_avatar_learned=self.set_squad_template,
                )
            except TypeError:
                return cls(self.driver)
        if name == 'shield':
            with self._config_lock:
                shield_cfg = dict(self._shield_cfg)
            try:
                return cls(
                    driver=self.driver,
                    shield_cfg=shield_cfg,
                    assets_dir=ASSETS_DIR,
                    state_path=self._shield_state_path,
                    matcher=self.matcher,
                    ocr_engine=self.ocr_engine,
                    stop_event=self.kill_event,
                    post_base_delay=shield_cfg.get('post_base_delay', 7.0),
                    now_fn=self._now_jst,
                    log_prefix=f'[{self.user_id}]',
                )
            except TypeError:
                return cls(self.driver)
        if name == 'dsb_records':
            import config as _cfg
            _base_dir = getattr(_cfg, 'BASE_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            dsb_out_dir = getattr(_cfg, 'ALT_DSB_OUTPUT_DIR', os.path.join(_base_dir, 'dsb_records'))
            with self._config_lock:
                dsb_cfg = dict(self._dsb_cfg)
            try:
                return cls(
                    driver=self.driver,
                    dsb_cfg=dsb_cfg,
                    assets_dir=ASSETS_DIR,
                    dsb_output_dir=dsb_out_dir,
                    state_path=self._dsb_state_path,
                    matcher=self.matcher,
                    ocr_engine=self.ocr_engine,
                    stop_event=self.kill_event,
                    now_fn=self._now_jst,
                    user_id=self.user_id,
                )
            except TypeError:
                return cls(self.driver)
        return cls(self.driver)

    def _wire_task_notifiers(self, task):
        if hasattr(task, 'set_notifier'):
            task.set_notifier(self._notify)
        if hasattr(task, 'set_photo_notifier'):
            task.set_photo_notifier(self._photo_notifier)
        if hasattr(task, 'set_image_notifier'):
            task.set_image_notifier(self._image_notifier)
        if hasattr(task, 'set_kill_event'):
            task.set_kill_event(self.kill_event)

    # ---- remote control API ----

    def set_notifier(self, fn):
        """fn(text) is called on engine events (logout, task results...)."""
        self._notifier = fn

    def set_photo_notifier(self, fn):
        """fn(name, capture_name) is called when a reward capture is saved."""
        self._photo_notifier = fn
        for task in self._task_instances.values():
            if hasattr(task, 'set_photo_notifier'):
                task.set_photo_notifier(fn)

    def set_image_notifier(self, fn):
        """fn(name, img) is called."""
        self._image_notifier = fn
        for task in self._task_instances.values():
            if hasattr(task, 'set_image_notifier'):
                task.set_image_notifier(fn)

    @_persist_settings_after
    def set_cycle_interval(self, v) -> bool:
        if isinstance(v, bool):
            return False
        try:
            val = float(v)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(val) or val <= 0:
            return False
        with self._config_lock:
            self.cycle_interval = val
        return True

    def get_cycle_interval(self):
        with self._config_lock:
            return self.cycle_interval
    
    @property
    def status(self) -> str:
        if self.pause_event.is_set():
            return 'PAUSED'
        if self.stop_event.is_set():
            return 'STOPPED'
        return 'RUNNING'

    def is_in_protected_task(self) -> bool:
        return self.current_task in PROTECTED_SUPERVISOR_TASKS

    def start(self):
        """Spawn the engine loop thread."""
        """Spwan a new thread every time"""
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name='bot-engine', daemon=True)
        self._thread.start()

    def wait(self):
        """Block until the engine thread ends (Ctrl+C to exit)."""
        try:
            while self._thread and self._thread.is_alive():
                self._thread.join(timeout=1)
        except KeyboardInterrupt:
            self.exit_event.set()
            self.kill_event.set()
            if self._thread:
                self._thread.join(timeout=5)

    @_persist_settings_after
    def set_rally_preference(self, preference: list):
        """Set the rally preference for the JoinRallyTask."""
        with self._config_lock:
            self._rally_preference = copy.deepcopy(preference) if preference is not None else []
            if 'rally' in self._task_instances:
                self._task_instances['rally']._rally_preference = self._rally_preference

    @staticmethod
    def _parse_rally_level_arg(level, max_level=None):
        """Parse a positive level or (min, max) range for rally preferences.

        Accepts:
          - (min_lv, max_lv) via level & max_level
          - [min_lv, max_lv] or (min_lv, max_lv)
          - 'min,max' or 'min，max' (full-width Chinese comma)
          - single positive int (legacy)

        Returns (stored_level, lv_desc) where stored_level is [min_lv, max_lv]
        for ranges or int for legacy single level. Raises ValueError on invalid input.
        """
        is_range = False
        try:
            if max_level is not None:
                if isinstance(level, bool) or isinstance(max_level, bool):
                    raise ValueError('bool not allowed')
                min_lv = int(level)
                max_lv = int(max_level)
                is_range = True
            elif isinstance(level, (list, tuple)):
                if len(level) != 2 or any(isinstance(v, bool) for v in level):
                    raise ValueError('range requires 2 ints')
                min_lv, max_lv = int(level[0]), int(level[1])
                is_range = True
            elif isinstance(level, str) and (',' in level or '，' in level):
                parts = [p.strip() for p in level.replace('，', ',').split(',')]
                if len(parts) != 2:
                    raise ValueError('range requires 2 ints')
                min_lv, max_lv = int(parts[0]), int(parts[1])
                is_range = True
            else:
                if isinstance(level, bool):
                    raise ValueError('bool not allowed')
                single_lv = int(level)
                min_lv = max_lv = single_lv
        except (TypeError, ValueError):
            raise ValueError('Expected positive integer or range min,max (e.g. 15,30).')

        if min_lv <= 0 or max_lv <= 0 or min_lv > max_lv:
            raise ValueError(f'Invalid level range {min_lv}-{max_lv}. Must satisfy 1 <= min <= max.')

        stored_level = [min_lv, max_lv] if is_range else min_lv
        lv_desc = f'{min_lv}-{max_lv}' if is_range else str(min_lv)
        return stored_level, lv_desc

    @staticmethod
    def _format_rally_level(pref: dict) -> str:
        lv_val = pref.get('level')
        if isinstance(lv_val, (list, tuple)) and len(lv_val) == 2:
            return f"Lv {lv_val[0]}-{lv_val[1]}"
        if 'min_level' in pref and 'max_level' in pref:
            return f"Lv {pref['min_level']}-{pref['max_level']}"
        if isinstance(lv_val, str) and (',' in lv_val or '，' in lv_val):
            parts = [p.strip() for p in lv_val.replace('，', ',').split(',')]
            if len(parts) == 2:
                return f"Lv {parts[0]}-{parts[1]}"
        return f"Lv {lv_val}"

    def _activate_rally_master(self) -> Tuple[bool, bool]:
        """Enable master 'rally', disable 'gather', and queue recall for gathering squads."""
        with self._config_lock:
            self.enabled_tasks.add('rally')
            gather_was_enabled = 'gather' in self.enabled_tasks
            self.enabled_tasks.discard('gather')
        self.command_queue.put(('recall_gathering', None))
        return gather_was_enabled, True

    def _find_rally_pref_locked(self, name: str):
        """Return the first rally preference dict matching name (case-insensitive), or None.

        Caller must hold self._config_lock.
        """
        target = str(name or '').strip().upper()
        for pref in self._rally_preference:
            if str(pref.get('name', '')).strip().upper() == target:
                return pref
        return None

    def _disable_all_rally_subtasks_locked(self):
        """Discard 'rally' and set all rally sub-tasks to disabled (preserving level & whitelist).

        Caller must hold self._config_lock.
        """
        self.enabled_tasks.discard('rally')
        for pref in self._rally_preference:
            pref['enabled'] = False
        if 'rally' in self._task_instances:
            self._task_instances['rally']._rally_preference = self._rally_preference
            self._task_instances['rally']._ds_name = self._rally_ds_name_override or self._account_ds_name_default

    @_persist_settings_after
    def set_DE_preference(self, enabled: bool, level, max_level=None) -> bool:
        """Set the rally preference for Doom Elite (DE).

        Accepts:
          - (enabled, min_lv, max_lv)
          - (enabled, [min_lv, max_lv]) or (enabled, (min_lv, max_lv))
          - (enabled, '15,30') or (enabled, '15，30')
          - (enabled, 30)  (legacy single int)
        """
        try:
            stored_level, lv_desc = self._parse_rally_level_arg(level, max_level)
        except ValueError as exc:
            self._notify(f'❌ Invalid DE level: {exc}')
            return False

        effective_enabled = bool(enabled)
        limit_blocked = False
        today_de = self._get_today_de_count()
        with self._config_lock:
            de_limit = int(self._daily_de_target)
            if effective_enabled and de_limit > 0 and today_de >= de_limit:
                effective_enabled = False
                limit_blocked = True
            was_rally_active = (
                'rally' in self.enabled_tasks
                and any(p.get('enabled', False) for p in self._rally_preference)
            )
            target_pref = self._find_rally_pref_locked('DE')
            if target_pref is None:
                target_pref = {
                    'name': 'DE',
                    'enabled': effective_enabled,
                    'level': stored_level,
                    'squads': list(DEFAULT_RALLY_SQUADS['DE']),
                    'whitelist': [],
                }
                self._rally_preference.append(target_pref)
            else:
                target_pref['enabled'] = effective_enabled
                target_pref['level'] = stored_level
                target_pref.pop('min_level', None)
                target_pref.pop('max_level', None)
            if not effective_enabled and not any(p.get('enabled', False) for p in self._rally_preference):
                self.enabled_tasks.discard('rally')
            # Explicit /setde takes manual control over any active auto-DE session.
            self._daily_de_active_date = None
            self._daily_de_restore_gather = False
            self._daily_de_joined_count = 0
            if 'rally' in self._task_instances:
                self._task_instances['rally']._rally_preference = self._rally_preference
        if limit_blocked:
            self._notify(
                f"ℹ️ Rally preference updated: DE - Level: {lv_desc}, but today's DE limit "
                f"({today_de}/{de_limit}, 11:00–10:59) is already reached — DE kept disabled."
            )
            return True
        self._notify(f"Rally preference updated: DE - Enabled: {effective_enabled}, Level: {lv_desc}")
        if effective_enabled and not was_rally_active:
            gather_was_on, _ = self._activate_rally_master()
            msg = "✅ Cycle task 'rally' enabled."
            if gather_was_on:
                msg += " Auto-disabled 'gather'."
            msg += ' Queued recall for any gathering squads.'
            self._notify(msg)
        return True

    @_persist_settings_after
    def set_DS_preference(self, enabled: bool, level, max_level=None) -> bool:
        """Set the rally preference for DS (configured via RALLY_DS_NAME).

        Accepts:
          - (enabled, min_lv, max_lv)
          - (enabled, [min_lv, max_lv]) or (enabled, (min_lv, max_lv))
          - (enabled, '15,30') or (enabled, '15，30')
          - (enabled, 30)  (legacy single int)
        """
        try:
            stored_level, lv_desc = self._parse_rally_level_arg(level, max_level)
        except ValueError as exc:
            self._notify(f'❌ Invalid DS level: {exc}')
            return False

        effective_enabled = bool(enabled)
        limit_blocked = False
        today_ds = self._get_today_ds_count()
        with self._config_lock:
            ds_limit = int(self._daily_ds_target)
            if effective_enabled and ds_limit > 0 and today_ds >= ds_limit:
                effective_enabled = False
                limit_blocked = True
            was_rally_active = (
                'rally' in self.enabled_tasks
                and any(p.get('enabled', False) for p in self._rally_preference)
            )
            target_pref = self._find_rally_pref_locked('DS')
            if target_pref is None:
                target_pref = {
                    'name': 'DS',
                    'enabled': effective_enabled,
                    'level': stored_level,
                    'squads': list(DEFAULT_RALLY_SQUADS['DS']),
                    'whitelist': [],
                }
                self._rally_preference.append(target_pref)
            else:
                target_pref['enabled'] = effective_enabled
                target_pref['level'] = stored_level
                target_pref.pop('min_level', None)
                target_pref.pop('max_level', None)
            if not effective_enabled and not any(p.get('enabled', False) for p in self._rally_preference):
                self.enabled_tasks.discard('rally')
            if 'rally' in self._task_instances:
                self._task_instances['rally']._rally_preference = self._rally_preference
        if limit_blocked:
            self._notify(
                f"ℹ️ Rally preference updated: DS - Level: {lv_desc}, but today's DS limit "
                f"({today_ds}/{ds_limit}, 11:00–10:59) is already reached — DS kept disabled."
            )
            return True
        self._notify(f"Rally preference updated: DS - Enabled: {effective_enabled}, Level: {lv_desc}")
        if effective_enabled and not was_rally_active:
            gather_was_on, _ = self._activate_rally_master()
            msg = "✅ Cycle task 'rally' enabled."
            if gather_was_on:
                msg += " Auto-disabled 'gather'."
            msg += ' Queued recall for any gathering squads.'
            self._notify(msg)
        return True

    @_persist_settings_after
    def set_DW_preference(self, enabled: bool, level, max_level=None) -> bool:
        """Set the rally preference for Doom Walker (DW).

        Accepts:
          - (enabled, min_lv, max_lv)
          - (enabled, [min_lv, max_lv]) or (enabled, (min_lv, max_lv))
          - (enabled, '210,220') or (enabled, '210，220')
          - (enabled, 210)  (legacy single int)
        """
        try:
            stored_level, lv_desc = self._parse_rally_level_arg(level, max_level)
        except ValueError as exc:
            self._notify(f'❌ Invalid DW level: {exc}')
            return False

        with self._config_lock:
            was_rally_active = (
                'rally' in self.enabled_tasks
                and any(p.get('enabled', False) for p in self._rally_preference)
            )
            target_pref = self._find_rally_pref_locked('DW')
            if target_pref is None:
                target_pref = {
                    'name': 'DW',
                    'enabled': bool(enabled),
                    'level': stored_level,
                    'squads': list(DEFAULT_RALLY_SQUADS['DW']),
                    'whitelist': [],
                }
                self._rally_preference.append(target_pref)
            else:
                target_pref['enabled'] = bool(enabled)
                target_pref['level'] = stored_level
                target_pref.pop('min_level', None)
                target_pref.pop('max_level', None)
            if not bool(enabled) and not any(p.get('enabled', False) for p in self._rally_preference):
                self.enabled_tasks.discard('rally')
            # Explicit /setdw takes manual control over any active auto-DW session.
            self._daily_dw_active_date = None
            self._daily_dw_restore_gather = False
            restored_adig = self._restore_alliance_gather_if_unpaused_locked()
            if 'rally' in self._task_instances:
                self._task_instances['rally']._rally_preference = self._rally_preference
        dw_msg = f"Rally preference updated: DW - Enabled: {bool(enabled)}, Level: {lv_desc}"
        if restored_adig:
            dw_msg += " (restored alliance_gather)"
        self._notify(dw_msg)
        if bool(enabled) and not was_rally_active:
            gather_was_on, _ = self._activate_rally_master()
            msg = "✅ Cycle task 'rally' enabled."
            if gather_was_on:
                msg += " Auto-disabled 'gather'."
            msg += ' Queued recall for any gathering squads.'
            self._notify(msg)
        return True

    @_persist_settings_after
    def set_ZB_whitelist(self, enabled: bool, name: str):
        """Set the whitelist preference for ZB rally"""
        updated_wl = None
        with self._config_lock:
            pref = self._find_rally_pref_locked('ZB')
            if pref is None:
                pref = {
                    'name': 'ZB',
                    'enabled': False,
                    'level': copy.deepcopy(_DEFAULT_RALLY_LEVELS['ZB']),
                    'squads': list(DEFAULT_RALLY_SQUADS['ZB']),
                    'any_squad_max_level': ZB_ANY_SQUAD_MAX_LEVEL,
                    'whitelist': [],
                }
                self._rally_preference.append(pref)
            whitelist = pref.get('whitelist')
            if whitelist is None:
                whitelist = []
                pref['whitelist'] = whitelist
            if enabled:
                if name not in whitelist:
                    whitelist.append(name)
                    updated_wl = list(whitelist)
            else:
                if name in whitelist:
                    whitelist.remove(name)
                updated_wl = list(whitelist)
            if 'rally' in self._task_instances:
                self._task_instances['rally']._rally_preference = self._rally_preference
        if updated_wl is not None:
            self._notify(f"Rally preference updated: ZB - whitelist: {','.join(updated_wl)}")

    @_persist_settings_after
    def set_ZB_preference(self, enabled: bool, level: int) -> bool:
        """Set the rally preference for Zombie Boss (ZB)."""
        try:
            if isinstance(level, bool):
                raise ValueError('bool not allowed')
            lv = int(level)
            if lv < 1:
                raise ValueError('level must be >= 1')
        except (TypeError, ValueError):
            self._notify('❌ Invalid ZB level. Must be an integer >= 1.')
            return False
        with self._config_lock:
            was_rally_active = (
                'rally' in self.enabled_tasks
                and any(p.get('enabled', False) for p in self._rally_preference)
            )
            target_pref = self._find_rally_pref_locked('ZB')
            if target_pref is None:
                target_pref = {
                    'name': 'ZB',
                    'enabled': bool(enabled),
                    'level': lv,
                    'squads': list(DEFAULT_RALLY_SQUADS['ZB']),
                    'any_squad_max_level': ZB_ANY_SQUAD_MAX_LEVEL,
                    'whitelist': [],
                }
                self._rally_preference.append(target_pref)
            else:
                target_pref['enabled'] = bool(enabled)
                target_pref['level'] = lv
            if not bool(enabled) and not any(p.get('enabled', False) for p in self._rally_preference):
                self.enabled_tasks.discard('rally')
            if 'rally' in self._task_instances:
                self._task_instances['rally']._rally_preference = self._rally_preference
        self._notify(f"Rally preference updated: ZB - Enabled: {bool(enabled)}, Level: {lv}")
        if bool(enabled) and not was_rally_active:
            gather_was_on, _ = self._activate_rally_master()
            msg = "✅ Cycle task 'rally' enabled."
            if gather_was_on:
                msg += " Auto-disabled 'gather'."
            msg += ' Queued recall for any gathering squads.'
            self._notify(msg)
        return True

    @_persist_settings_after
    def set_rally_squads(self, rally_name: str, squads: list) -> bool:
        """Set allowed squads for a rally type ('DE', 'DS', 'DW', or 'ZB')."""
        key = str(rally_name).strip().upper() if rally_name is not None else ''
        if key not in ('DE', 'DS', 'DW', 'ZB'):
            self._notify(f"❌ Invalid rally type '{rally_name}'. Must be DE, DS, DW, or ZB.")
            return False
        cleaned = []
        try:
            if isinstance(squads, (bool, int)):
                raise ValueError('iterable required')
            if isinstance(squads, str):
                items = [p.strip() for p in squads.replace('，', ',').split(',') if p.strip()]
            else:
                items = list(squads) if squads is not None else []
            for s in items:
                if isinstance(s, bool):
                    raise ValueError('bool not allowed')
                val = int(s)
                if val not in self.SQUAD_IDS:
                    raise ValueError(f'invalid squad {val}')
                if val not in cleaned:
                    cleaned.append(val)
        except (TypeError, ValueError):
            cleaned = []
        if not cleaned:
            self._notify(f'❌ Invalid {key} squads. Must be non-empty subset of 1,2,3,4 (e.g. 2,3).')
            return False
        with self._config_lock:
            target_pref = self._find_rally_pref_locked(key)
            if target_pref is None:
                target_pref = {
                    'name': key,
                    'enabled': False,
                    'level': copy.deepcopy(_DEFAULT_RALLY_LEVELS[key]),
                    'squads': list(cleaned),
                    'whitelist': [],
                }
                if key == 'ZB':
                    target_pref['any_squad_max_level'] = ZB_ANY_SQUAD_MAX_LEVEL
                self._rally_preference.append(target_pref)
            else:
                target_pref['squads'] = list(cleaned)
            if 'rally' in self._task_instances:
                self._task_instances['rally']._rally_preference = self._rally_preference
        self._notify(f"✅ Rally {key} squads updated to: {cleaned}")
        return True

    @_persist_settings_after
    def set_ZB_any_squad_level(self, max_level: int) -> bool:
        """Set ZB max level allowing any idle/returning squad (0 disables any-squad ZB)."""
        try:
            if isinstance(max_level, bool):
                raise ValueError('bool not allowed')
            lv = int(max_level)
        except (TypeError, ValueError):
            self._notify('❌ Invalid ZB any-squad level. Expected a non-negative integer (e.g. 60, or 0 to disable).')
            return False
        if lv < 0:
            self._notify('❌ Invalid ZB any-squad level. Must be >= 0 (0 = disabled).')
            return False

        with self._config_lock:
            target_pref = self._find_rally_pref_locked('ZB')
            if target_pref is None:
                target_pref = {
                    'name': 'ZB',
                    'enabled': False,
                    'level': copy.deepcopy(_DEFAULT_RALLY_LEVELS['ZB']),
                    'squads': list(DEFAULT_RALLY_SQUADS['ZB']),
                    'any_squad_max_level': lv,
                    'whitelist': [],
                }
                self._rally_preference.append(target_pref)
            else:
                target_pref['any_squad_max_level'] = lv
            if 'rally' in self._task_instances:
                self._task_instances['rally']._rally_preference = self._rally_preference

        if lv > 0:
            self._notify(f"✅ Rally ZB any-squad threshold updated: <= {lv} allows any idle/returning squad.")
        else:
            self._notify("✅ Rally ZB any-squad threshold disabled (0 = configured squads only).")
        return True

    @_persist_settings_after
    def set_ZB_lead_level(self, name: str, level: int) -> bool:
        """Upsert or remove a per-lead ZB any-squad max level override (level=0 removes)."""
        clean_name = str(name).strip() if name is not None else ''
        if not clean_name:
            self._notify('❌ Invalid ZB lead name. Name must be non-empty.')
            return False
        try:
            if isinstance(level, bool):
                raise ValueError('bool not allowed')
            lv = int(level)
        except (TypeError, ValueError):
            self._notify('❌ Invalid ZB lead level. Expected a non-negative integer (e.g. 85, or 0 to remove).')
            return False
        if lv < 0:
            self._notify('❌ Invalid ZB lead level. Must be >= 0 (0 = remove).')
            return False

        action = None
        display_name = clean_name
        with self._config_lock:
            target_pref = self._find_rally_pref_locked('ZB')
            if target_pref is None:
                if lv == 0:
                    action = 'missing'
                else:
                    target_pref = {
                        'name': 'ZB',
                        'enabled': False,
                        'level': copy.deepcopy(_DEFAULT_RALLY_LEVELS['ZB']),
                        'squads': list(DEFAULT_RALLY_SQUADS['ZB']),
                        'any_squad_max_level': ZB_ANY_SQUAD_MAX_LEVEL,
                        'any_squad_lead_levels': {},
                        'whitelist': [],
                    }
                    self._rally_preference.append(target_pref)
            if action != 'missing':
                raw_map = target_pref.get('any_squad_lead_levels')
                lead_map = dict(raw_map) if isinstance(raw_map, dict) else {}
                lower_target = clean_name.lower()
                existing_key = next(
                    (k for k in lead_map.keys() if str(k).strip().lower() == lower_target),
                    None,
                )
                if lv == 0:
                    if existing_key is not None:
                        display_name = str(existing_key)
                        lead_map.pop(existing_key, None)
                        target_pref['any_squad_lead_levels'] = lead_map
                        action = 'removed'
                    else:
                        action = 'missing'
                else:
                    if existing_key is not None:
                        display_name = str(existing_key)
                        lead_map[existing_key] = lv
                        action = 'updated'
                    else:
                        lead_map[clean_name] = lv
                        action = 'added'
                    target_pref['any_squad_lead_levels'] = lead_map
                if 'rally' in self._task_instances:
                    self._task_instances['rally']._rally_preference = self._rally_preference

        if action == 'missing':
            self._notify(f"ℹ️ ZB lead '{clean_name}' is not in any_squad_lead_levels.")
            return False
        if action == 'removed':
            self._notify(f"✅ Removed ZB lead override for '{display_name}'.")
            return True
        self._notify(f"✅ Rally ZB lead '{display_name}' {action}: <= {lv} allows any idle/returning squad.")
        return True

    def format_zb_lead_levels(self) -> str:
        """Format the current ZB base any-squad threshold and per-lead level map."""
        with self._config_lock:
            pref = self._find_rally_pref_locked('ZB')
            pref_copy = copy.deepcopy(pref) if pref is not None else None
        base_any = parse_zb_any_squad_max_level(pref_copy) if pref_copy is not None else ZB_ANY_SQUAD_MAX_LEVEL
        lead_items = (
            [(n, lv) for n, lv in parse_zb_any_squad_lead_levels(pref_copy).items() if lv > 0]
            if pref_copy is not None
            else []
        )
        base_desc = f'<= {base_any}' if base_any > 0 else 'off (0)'
        lines = [f'ZB any-squad default: {base_desc}']
        if not lead_items:
            lines.append('ZB per-lead overrides: (none)')
        else:
            lines.append(f'ZB per-lead overrides ({len(lead_items)}):')
            for lead, lv in lead_items:
                lines.append(f'• {lead}: <= {lv}')
        return '\n'.join(lines)

    @property
    def recover_mode(self) -> str:
        with self._config_lock:
            return self._recover_mode

    def _recent_restart_count(self) -> int:
        now = time.time()
        with self._config_lock:
            self._restart_timestamps = [ts for ts in self._restart_timestamps if now - ts < 3600.0]
            return len(self._restart_timestamps)

    @_persist_settings_after
    def set_recover_mode(self, mode: str) -> bool:
        """Set recovery mode ('off', 'safe', or 'full')."""
        normalized = str(mode).strip().lower() if mode is not None else ''
        if normalized not in self.VALID_RECOVER_MODES:
            self._notify(
                f"❌ Invalid recover mode: {mode!r}. "
                f"Must be one of: {', '.join(self.VALID_RECOVER_MODES)}."
            )
            return False
        with self._config_lock:
            self._recover_mode = normalized
        self._notify(f"✅ Recover mode updated to: {normalized}")
        return True

    def format_recover_status(self) -> str:
        recent = self._recent_restart_count()
        with self._config_lock:
            mode = self._recover_mode
            pkg = self._game_package
        recover_icon = '✅' if mode != 'off' else '❌'
        return (
            f"{recover_icon} Recover: {mode}\n"
            f"Game package: {pkg}\n"
            f"Restarts (last 1h): {recent}/{self.MAX_RESTARTS_PER_HOUR}"
        )

    @_persist_settings_after
    def set_dig_strategy(self, strategy: str):
        """Set the dig strategy for the DigTask."""
        if strategy not in ['check_and_tap', 'pre_tap']:
            self._notify(f"❌ Invalid dig strategy: {strategy}. Must be 'check_and_tap' or 'pre_tap'.")
            return
        with self._config_lock:
            self._dig_strategy = strategy
            if 'dig' in self._task_instances:
                self._task_instances['dig'].dig_strategy = strategy
        self._notify(f"✅ Dig strategy updated to: {strategy}")

    @_persist_settings_after
    def set_alliance_gather_squads(self, squads) -> bool:
        """Set independent squad IDs (1..4) allowed for S2 alliance_gather."""
        cleaned = self._clean_int_list(list(squads) if squads is not None else [], (1, 2, 3, 4))
        if not cleaned:
            self._notify('❌ Invalid alliance_gather squads. Specify squad numbers in 1..4 (e.g. [2, 3]).')
            return False
        with self._config_lock:
            self._alliance_gather_squads = cleaned
            if 'alliance_gather' in self._task_instances:
                self._task_instances['alliance_gather'].alliance_gather_squads = list(cleaned)
        self._notify(f"✅ Alliance Gather squads updated to: {', '.join(str(s) for s in cleaned)}")
        return True

    def format_alliance_gather_status(self) -> str:
        with self._config_lock:
            enabled = 'alliance_gather' in self.enabled_tasks
            squads = list(self._alliance_gather_squads)
            restore_needed = bool(self._alliance_gather_restore_needed)
            paused_reason = self._alliance_gather_paused_reason
        icon = '✅' if enabled else '❌'
        sq_str = ','.join(str(s) for s in squads)
        if not enabled and restore_needed:
            reason_label = 'daily DW' if paused_reason == 'daily_dw' else 'daily recall'
            state_str = f"OFF (paused: {reason_label})"
        else:
            state_str = 'ON' if enabled else 'OFF'
        return f"{icon} Alliance Gather (alli_gather): {state_str} — Squads {sq_str}"

    def format_squads(self, refresh: bool = False) -> str:
        if refresh:
            try:
                screen = self.driver.screenshot()
                if screen is not None:
                    self._update_squad_state(screen, force_ocr=True)
            except Exception as e:
                print(f"[-] format_squads live refresh error: {e}")
        with self._config_lock:
            enabled_snapshot = set(self.enabled_tasks)
            templates = dict(self._squad_templates)
            gather_squads = list(self._gather_squads)
            gather_levels = list(self._gather_levels)
            alliance_gather_squads = list(self._alliance_gather_squads)
            rally_snapshot = copy.deepcopy(self._rally_preference)
        with self._squad_lock:
            states = dict(self.squad_states)
            details = dict(self.squad_status_details)
            gather_kinds = dict(self.squad_gather_kinds)
        rally_squads_map = {name: tuple(DEFAULT_RALLY_SQUADS[name]) for name in ('DW', 'ZB', 'DE', 'DS')}
        rally_prefs_by_name = {}
        for pref in rally_snapshot:
            pname = str(pref.get('name', '')).strip().upper()
            if pname in rally_squads_map:
                rally_squads_map[pname] = parse_rally_squads(pref, pname)
                rally_prefs_by_name[pname] = pref
        alli_gather_on = 'alliance_gather' in enabled_snapshot and bool(alliance_gather_squads)
        lines = ['Squad status:']
        for sid in self.SQUAD_IDS:
            st = states.get(sid, TeamState.IDLE)
            icon = '🟢' if st is TeamState.IDLE else ('💀' if st is TeamState.DEAD else '🟠')
            roles = [rname for rname in ('DW', 'ZB', 'DE', 'DS') if sid in rally_squads_map[rname]]
            if sid in gather_squads:
                roles.append('Gather')
            if alli_gather_on and sid in alliance_gather_squads:
                roles.append('AlliGather')
            role = '/'.join(roles) if roles else 'Reserve'
            avatar = 'tracked' if sid in templates else 'untracked'
            detail = details.get(sid, '')
            detail_str = f' ({detail})' if (st is not TeamState.IDLE and detail) else ''
            gkind = gather_kinds.get(sid)
            kind_str = ''
            if st in (TeamState.GATHERING, TeamState.MOVING) and gkind is GatherKind.ALLIANCE_GATHER:
                kind_str = ' [alliance_gather]'
            elif st is TeamState.MOVING and gkind is GatherKind.DIG:
                kind_str = ' [dig]'
            lines.append(f'{icon} Squad {sid} ({role}): {st.name}{detail_str} [{avatar}]{kind_str}')
        lines.append('')
        if gather_levels:
            gather_on = 'gather' in enabled_snapshot and bool(gather_squads)
            gather_icon = '✅' if gather_on else '❌'
            lv_str = (
                f"Lv.{gather_levels[0]}→{gather_levels[-1]}"
                if len(gather_levels) > 1
                else f"Lv.{gather_levels[0]}"
            )
            sq_str = ','.join(str(s) for s in gather_squads)
            lines.append(f'Gather config ({gather_icon}): Gold {lv_str}, Squads {sq_str}')
        if alliance_gather_squads:
            alli_icon = '✅' if alli_gather_on else '❌'
            alli_sq_str = ','.join(str(s) for s in alliance_gather_squads)
            lines.append(f'Alliance Gather config ({alli_icon}): Squads {alli_sq_str}')
        rally_master_on = (
            'rally' in enabled_snapshot
            and any(p.get('enabled', False) for p in rally_snapshot)
        )
        lines.append(f"Rally config ({'✅' if rally_master_on else '❌'}):")
        for rname in ('DW', 'ZB', 'DE', 'DS'):
            pref = rally_prefs_by_name.get(rname)
            if pref is None:
                pref = {
                    'name': rname,
                    'enabled': False,
                    'level': _DEFAULT_RALLY_LEVELS[rname],
                    'squads': list(DEFAULT_RALLY_SQUADS[rname]),
                }
            sub_icon = '✅' if pref.get('enabled', False) else '❌'
            lv_str = self._format_rally_level(pref)
            sq_tuple = rally_squads_map[rname]
            sq_str = 'sq' + '/'.join(str(s) for s in sq_tuple)
            if rname == 'ZB' and len(set(sq_tuple)) < len(self.SQUAD_IDS):
                any_max = parse_zb_any_squad_max_level(pref)
                lead_items = [
                    (n, lv) for n, lv in parse_zb_any_squad_lead_levels(pref).items() if lv > 0
                ]
                lead_range = ''
                if lead_items:
                    lvs = [lv for _, lv in lead_items]
                    lo, hi = min(lvs), max(lvs)
                    lead_range = f'≤{lo}' if lo == hi else f'≤{lo}-{hi}'
                if any_max > 0:
                    sq_str += f' / ≤{any_max}:any'
                    if lead_items:
                        sq_str += f' (+{len(lead_items)} leads, {lead_range})'
                elif lead_items:
                    sq_str += f' / {len(lead_items)} leads:any ({lead_range})'
            lines.append(f'• {rname} ({sub_icon}): {lv_str}, {sq_str}')
        return '\n'.join(lines)

    def build_squad_preview(self):
        with self._config_lock:
            templates = dict(self._squad_templates)
        with self._squad_lock:
            states = dict(self.squad_states)
        try:
            return build_squad_preview_image(templates, states, squad_ids=self.SQUAD_IDS)
        except TypeError:
            return build_squad_preview_image(templates, states)

    @_persist_settings_after
    def set_gather_squads(self, squads: list) -> bool:
        """Set gather squads (non-empty unique subset of {2, 3, 4}; Squad 1 is reserved)."""
        cleaned = []
        try:
            for s in squads or ():
                if isinstance(s, bool):
                    raise ValueError('bool not allowed')
                val = int(s)
                if val not in (2, 3, 4):
                    raise ValueError(f'invalid squad {val}')
                if val not in cleaned:
                    cleaned.append(val)
        except (TypeError, ValueError):
            cleaned = []
        if not cleaned:
            self._notify('❌ Invalid gather squads. Must be non-empty subset of 2,3,4 (Squad 1 is reserved).')
            return False
        with self._config_lock:
            self._gather_squads = cleaned
            if 'gather' in self._task_instances:
                self._task_instances['gather'].gather_squads = list(cleaned)
        self._notify(f"✅ Gather squads updated to: {','.join(str(s) for s in cleaned)}")
        return True

    @_persist_settings_after
    def set_gather_levels(self, levels) -> bool:
        """Set gold mine search level range (1..15); always expands highest -> lowest."""
        cleaned = expand_gather_levels(levels, default=None)
        if not cleaned:
            self._notify(
                f'❌ Invalid gather levels. Must be a level range in '
                f'{GATHER_MIN_LEVEL}..{GATHER_MAX_LEVEL} (e.g. 6,12 or 6-12).'
            )
            return False
        with self._config_lock:
            self._gather_levels = cleaned
            if 'gather' in self._task_instances:
                self._task_instances['gather'].gather_levels = list(cleaned)
            if 'learn_squads' in self._task_instances:
                self._task_instances['learn_squads'].gather_levels = list(cleaned)
        self._notify(f"✅ Gather levels updated to: {'→'.join(str(lv) for lv in cleaned)}")
        return True

    def format_gather_status(self) -> str:
        now = self._now_fn()
        with self._config_lock:
            master_on = 'gather' in self.enabled_tasks
            squads = list(self._gather_squads)
            levels = list(self._gather_levels)
            mg_on = self._monday_gather_enabled
            pause_sat = self._pause_gather_sat
            daily_recall = self._daily_gather_recall
            daily_resumed = self._daily_recall_resumed_date
        master_icon = '✅' if master_on else '❌'
        lv_str = '→'.join(str(lv) for lv in levels) if levels else 'none'
        sq_str = ','.join(str(s) for s in squads) if squads else 'none'
        phase, _ = self._get_monday_gather_phase(now)
        mg_str = f"ON ({phase})" if mg_on else 'OFF'
        sat_active = pause_sat and self._is_saturday_gather_pause(now)
        sat_str = 'ON (active now)' if sat_active else ('ON' if pause_sat else 'OFF')
        today_key = now.date().isoformat()
        if not daily_recall:
            dr_str = 'OFF'
        elif mg_on and now.weekday() == 0:
            if self._is_daily_dw_window(now) and daily_resumed != today_key:
                dr_str = 'ON (Mon post-11:00 active now)'
            else:
                dr_str = 'ON (Mon: recall after 11:00)'
        elif self._is_daily_recall_window(now) and daily_resumed != today_key:
            dr_str = 'ON (active now)'
        else:
            dr_str = 'ON'
        return (
            f"{master_icon} gather: {'enabled' if master_on else 'disabled'}\n"
            f"Gold levels: {lv_str} | Squads: {sq_str}\n"
            f"Monday gather: {mg_str} (Sun 23:00–Mon 11:00 prep | Tue 10:55–10:59 recall)\n"
            f"Sat pause (Sat 11:00–Sun 11:00): {sat_str}\n"
            f"Daily 10:55 recall (10:55–11:30): {dr_str}"
        )

    @property
    def daily_gather_recall(self) -> bool:
        with self._config_lock:
            return self._daily_gather_recall

    @_persist_settings_after
    def set_daily_gather_recall(self, enabled: bool) -> bool:
        restored_adig = False
        with self._config_lock:
            self._daily_gather_recall = bool(enabled)
            if not enabled:
                self._daily_recall_cooldown_until = 0.0
                self._daily_recall_done_date = None
                self._daily_recall_paused_date = None
                self._daily_recall_resumed_date = None
                self._daily_recall_auto_resumed_date = None
                restored_adig = self._restore_alliance_gather_if_unpaused_locked()
        if enabled:
            self._notify(
                '↩️ Daily 10:55 gather recall enabled '
                '(recalls all gathering squads at 10:55, resumes at 11:30 or /enable gather; on Mon with monday_gather ON, recalls after 11:00).'
            )
        else:
            msg = '⛏️ Daily 10:55 gather recall disabled.'
            if restored_adig:
                msg += " Restored 'alliance_gather'."
            self._notify(msg)
        return True

    @property
    def daily_dw_enabled(self) -> bool:
        with self._config_lock:
            return self._daily_dw_enabled

    @_persist_settings_after
    def set_daily_dw(self, enabled: bool) -> bool:
        restored_adig = False
        with self._config_lock:
            self._daily_dw_enabled = bool(enabled)
            for pref in self._rally_preference:
                if str(pref.get('name', '')).strip().upper() == 'DW':
                    pref['daily_auto'] = bool(enabled)
                    break
            if not enabled:
                self._daily_dw_active_date = None
                self._daily_dw_restore_gather = False
                restored_adig = self._restore_alliance_gather_if_unpaused_locked()
        if enabled:
            self._notify(
                '🦖 Daily 11:00 auto-DW enabled '
                '(enables DW at 11:00 — on Mon with monday_gather ON, waits for post-11:00 recall & all squads IDLE; ends after 1 DW join or at 11:30).'
            )
        else:
            msg = '⏸️ Daily 11:00 auto-DW disabled.'
            if restored_adig:
                msg += " Restored 'alliance_gather'."
            self._notify(msg)
        return True

    @property
    def daily_de_enabled(self) -> bool:
        with self._config_lock:
            return self._daily_de_enabled

    @property
    def daily_de_target(self) -> int:
        with self._config_lock:
            return self._daily_de_target

    @_persist_settings_after
    def set_daily_de(self, enabled: Optional[bool] = None, target: Optional[int] = None) -> bool:
        if target is not None:
            if isinstance(target, bool) or not isinstance(target, int) or target < 1:
                self._notify('❌ Invalid daily DE target. Must be a positive integer (e.g. 40).')
                return False
        with self._config_lock:
            if enabled is not None:
                self._daily_de_enabled = bool(enabled)
            if target is not None:
                self._daily_de_target = int(target)
            for pref in self._rally_preference:
                if str(pref.get('name', '')).strip().upper() == 'DE':
                    pref['daily_auto'] = bool(self._daily_de_enabled)
                    pref['daily_target'] = int(self._daily_de_target)
                    break
            if enabled is False:
                self._daily_de_active_date = None
                self._daily_de_restore_gather = False
                self._daily_de_joined_count = 0
            cur_on = self._daily_de_enabled
            cur_target = self._daily_de_target
        if cur_on:
            self._notify(
                f'⚔️ Daily auto-DE enabled (target: {cur_target} DE joins, cutoff 12:30; runs after daily DW and resumes gather when done).'
            )
        else:
            self._notify(f'⏸️ Daily auto-DE disabled (saved target: {cur_target}).')
        return True

    def format_dw_status(self) -> str:
        now = self._now_fn()
        with self._config_lock:
            dw_pref = next(
                (p for p in self._rally_preference if str(p.get('name', '')).strip().upper() == 'DW'),
                None,
            )
            daily_dw = self._daily_dw_enabled
            mg_on = self._monday_gather_enabled
            active_date = self._daily_dw_active_date
            rally_on = 'rally' in self.enabled_tasks
        dw_on = bool(rally_on and dw_pref and dw_pref.get('enabled', False))
        icon = '✅' if dw_on else '❌'
        lv_str = self._format_rally_level(dw_pref) if dw_pref else self._format_rally_level({'level': _DEFAULT_RALLY_LEVELS['DW']})
        sq_tuple = parse_rally_squads(dw_pref) if dw_pref else tuple(DEFAULT_RALLY_SQUADS['DW'])
        sq_str = ','.join(str(s) for s in sq_tuple)
        wl = (dw_pref or {}).get('whitelist') or []
        wl_str = ', '.join(wl) if wl else 'none'
        if not daily_dw:
            auto_str = 'OFF'
        elif active_date == now.date().isoformat():
            auto_str = 'ON (active now)'
        elif mg_on and now.weekday() == 0:
            auto_str = 'ON (Mon: after post-11:00 recall & all idle)'
        else:
            auto_str = 'ON'
        return (
            f"{icon} DW (Doom Walker): {'enabled' if dw_on else 'disabled'}\n"
            f"Level: {lv_str} | Squads: {sq_str} | Whitelist: {wl_str}\n"
            f"Daily 11:00 auto-DW (11:00–11:30): {auto_str}"
        )

    def _get_today_de_count(self) -> int:
        """Return today's (11:00–10:59) DE rally join count after checking rollover."""
        return self.stats.get_today_rally_count('DE')

    def format_de_status(self) -> str:
        now = self._now_fn()
        joined = self._get_today_de_count()
        with self._config_lock:
            de_pref = next(
                (p for p in self._rally_preference if str(p.get('name', '')).strip().upper() == 'DE'),
                None,
            )
            daily_de = self._daily_de_enabled
            target = self._daily_de_target
            active_date = self._daily_de_active_date
            rally_on = 'rally' in self.enabled_tasks
        de_on = bool(rally_on and de_pref and de_pref.get('enabled', False))
        icon = '✅' if de_on else '❌'
        lv_str = self._format_rally_level(de_pref) if de_pref else self._format_rally_level({'level': _DEFAULT_RALLY_LEVELS['DE']})
        sq_tuple = parse_rally_squads(de_pref) if de_pref else tuple(DEFAULT_RALLY_SQUADS['DE'])
        sq_str = ','.join(str(s) for s in sq_tuple)
        wl = (de_pref or {}).get('whitelist') or []
        wl_str = ', '.join(wl) if wl else 'none'
        if not daily_de:
            auto_str = f'OFF (daily limit {joined}/{target})'
        elif active_date == now.date().isoformat():
            auto_str = f'ON (active {joined}/{target}, cutoff 12:30)'
        else:
            auto_str = f'ON (today {joined}/{target}, cutoff 12:30)'
        return (
            f"{icon} DE (Doom Elite): {'enabled' if de_on else 'disabled'}\n"
            f"Level: {lv_str} | Squads: {sq_str} | Whitelist: {wl_str}\n"
            f"Daily auto-DE (after DW -> gather): {auto_str}"
        )

    @property
    def daily_ds_target(self) -> int:
        with self._config_lock:
            return self._daily_ds_target

    @_persist_settings_after
    def set_daily_ds(self, target: int) -> bool:
        if isinstance(target, bool) or not isinstance(target, int) or target < 0:
            self._notify('❌ Invalid daily DS limit. Must be a non-negative integer (0 = off, e.g. 20).')
            return False
        today_ds = self._get_today_ds_count()
        with self._config_lock:
            self._daily_ds_target = int(target)
            for pref in self._rally_preference:
                if str(pref.get('name', '')).strip().upper() == 'DS':
                    pref['daily_target'] = int(self._daily_ds_target)
                    break
            cur_target = self._daily_ds_target
        if cur_target > 0:
            self._notify(f'⚔️ Daily DS limit set to {cur_target} joins (11:00–10:59).')
            if today_ds >= cur_target:
                self._disable_ds_for_daily_limit(today_ds, cur_target)
        else:
            self._notify('⏸️ Daily DS limit disabled (unlimited).')
        return True

    @property
    def rally_ds_name(self) -> str:
        with self._config_lock:
            override = self._rally_ds_name_override
            acc_default = self._account_ds_name_default
        return override or acc_default or get_rally_ds_name()

    @_persist_settings_after
    def set_rally_ds_name(self, name: Optional[str]) -> bool:
        """Set or reset (None) the OCR/display monster name for DS rallies (per-account)."""
        if name is None:
            with self._config_lock:
                self._rally_ds_name_override = None
                acc_default = self._account_ds_name_default
                if 'rally' in self._task_instances:
                    self._task_instances['rally']._ds_name = acc_default
            default_name = acc_default or get_rally_ds_name()
            self._notify(f'🏷️ DS monster name reset to config default: {default_name}')
            return True
        if not isinstance(name, str):
            self._notify('❌ Invalid DS monster name.')
            return False
        if '\n' in name or '\r' in name:
            self._notify('❌ DS monster name cannot contain line breaks.')
            return False
        cleaned = name.strip()
        if not cleaned or len(cleaned) > 64:
            self._notify('❌ DS monster name must be 1–64 characters.')
            return False
        with self._config_lock:
            self._rally_ds_name_override = cleaned
            if 'rally' in self._task_instances:
                self._task_instances['rally']._ds_name = cleaned
        self._notify(f'🏷️ DS monster name set to: {cleaned}')
        return True

    def _get_today_ds_count(self) -> int:
        """Return today's (11:00–10:59) DS rally join count after checking rollover."""
        return self.stats.get_today_rally_count('DS')

    def format_ds_status(self) -> str:
        joined = self._get_today_ds_count()
        with self._config_lock:
            ds_pref = next(
                (p for p in self._rally_preference if str(p.get('name', '')).strip().upper() == 'DS'),
                None,
            )
            target = self._daily_ds_target
            rally_on = 'rally' in self.enabled_tasks
            ds_name = self._rally_ds_name_override or self._account_ds_name_default or get_rally_ds_name()
        ds_on = bool(rally_on and ds_pref and ds_pref.get('enabled', False))
        icon = '✅' if ds_on else '❌'
        lv_str = self._format_rally_level(ds_pref) if ds_pref else self._format_rally_level({'level': _DEFAULT_RALLY_LEVELS['DS']})
        sq_tuple = parse_rally_squads(ds_pref) if ds_pref else tuple(DEFAULT_RALLY_SQUADS['DS'])
        sq_str = ','.join(str(s) for s in sq_tuple)
        wl = (ds_pref or {}).get('whitelist') or []
        wl_str = ', '.join(wl) if wl else 'none'
        limit_str = f'{joined}/{target} (11:00–10:59)' if target > 0 else f'OFF (today {joined})'
        return (
            f"{icon} DS ({ds_name}): {'enabled' if ds_on else 'disabled'}\n"
            f"Level: {lv_str} | Squads: {sq_str} | Whitelist: {wl_str}\n"
            f"Daily limit: {limit_str}"
        )

    @property
    def daily_alliance_donate(self) -> bool:
        with self._config_lock:
            return self._daily_alliance_donate

    @property
    def daily_alliance_donate_count(self) -> Optional[int]:
        with self._config_lock:
            return self._daily_alliance_donate_count

    @_persist_settings_after
    def set_daily_alliance_donate(self, enabled: bool) -> bool:
        with self._config_lock:
            self._daily_alliance_donate = bool(enabled)
            if not enabled:
                self._daily_donate_cooldown_until = 0.0
        if enabled:
            self._notify('🤝 Daily 05:00 Alliance Tech normal donate enabled.')
        else:
            self._notify('⏸️ Daily 05:00 Alliance Tech normal donate disabled.')
        return True

    @classmethod
    def _is_daily_donate_window(cls, now: datetime) -> bool:
        return now.hour == cls.DAILY_DONATE_HOUR and now.minute >= cls.DAILY_DONATE_MINUTE

    @classmethod
    def _is_daily_recall_window(cls, now: datetime) -> bool:
        return (
            (now.hour == cls.DAILY_RECALL_START_HOUR and now.minute >= cls.DAILY_RECALL_START_MINUTE)
            or (now.hour == cls.DAILY_RECALL_END_HOUR and now.minute < cls.DAILY_RECALL_END_MINUTE)
        )

    @classmethod
    def _is_daily_dw_window(cls, now: datetime) -> bool:
        return (
            now.hour == cls.DAILY_DW_START_HOUR
            and cls.DAILY_DW_START_MINUTE <= now.minute < cls.DAILY_DW_END_MINUTE
        )

    @classmethod
    def _is_daily_de_window(cls, now: datetime) -> bool:
        return (
            (now.hour == cls.DAILY_DE_START_HOUR and now.minute >= cls.DAILY_DE_START_MINUTE)
            or (now.hour == cls.DAILY_DE_END_HOUR and now.minute < cls.DAILY_DE_END_MINUTE)
        )

    def _all_squads_idle(self) -> bool:
        with self._squad_lock:
            return all(
                self.squad_states.get(sid, TeamState.IDLE) is TeamState.IDLE
                for sid in self.SQUAD_IDS
            )

    @staticmethod
    def _is_dw_monster(monster_type) -> bool:
        if monster_type is None:
            return False
        if hasattr(monster_type, 'name') and str(monster_type.name).upper() == 'DW':
            return True
        return str(monster_type).strip().upper() == 'DW'

    @staticmethod
    def _is_de_monster(monster_type) -> bool:
        if monster_type is None:
            return False
        if hasattr(monster_type, 'name') and str(monster_type.name).upper() == 'DE':
            return True
        return str(monster_type).strip().upper() == 'DE'

    @staticmethod
    def _is_ds_monster(monster_type) -> bool:
        if monster_type is None:
            return False
        if hasattr(monster_type, 'name') and str(monster_type.name).upper() == 'DS':
            return True
        return str(monster_type).strip().upper() == 'DS'

    @property
    def pause_gather_sat(self) -> bool:
        with self._config_lock:
            return self._pause_gather_sat

    @_persist_settings_after
    def set_pause_gather_sat(self, enabled: bool) -> bool:
        with self._config_lock:
            self._pause_gather_sat = bool(enabled)
            if not enabled:
                self._sat_pause_notified_key = None
                self._sat_resume_notified_key = None
        if enabled:
            self._notify('🛡️ Saturday 11:00–Sunday 11:00 auto gather pause enabled.')
        else:
            self._notify('⛏️ Saturday 11:00–Sunday 11:00 auto gather pause disabled.')
        return True

    def _is_saturday_gather_pause(self, now: datetime) -> bool:
        return (
            (now.weekday() == self.SAT_GATHER_PAUSE_START_WEEKDAY and now.hour >= self.SAT_GATHER_PAUSE_START_HOUR)
            or (now.weekday() == self.SAT_GATHER_PAUSE_END_WEEKDAY and now.hour < self.SAT_GATHER_PAUSE_END_HOUR)
        )

    def _sat_pause_week_key(self, now: datetime) -> str:
        if now.weekday() == self.SAT_GATHER_PAUSE_START_WEEKDAY:
            return now.date().isoformat()
        return (now - timedelta(days=1)).date().isoformat()

    @property
    def monday_gather_enabled(self) -> bool:
        with self._config_lock:
            return self._monday_gather_enabled

    def _get_monday_gather_phase(self, now: datetime) -> Tuple[str, Optional[datetime]]:
        """Determine the weekly Monday Gather phase and reference timestamp (PC local time).

        - 'phase1_prep'    (Sun 23:00 -> Mon 11:00): ref_dt = Monday 11:00 target
        - 'tuesday_recall' (Tue 10:55 -> Tue 10:59): ref_dt = Tuesday 11:00 end
        - 'waiting'        (all other times):        ref_dt = next Sunday 23:00
        """
        wd = now.weekday()
        if (
            (wd == self.MONDAY_GATHER_START_WEEKDAY and now.hour >= self.MONDAY_GATHER_START_HOUR)
            or (wd == self.MONDAY_GATHER_END_WEEKDAY and now.hour < self.MONDAY_GATHER_END_HOUR)
        ):
            mon_date = (now + timedelta(days=1)).date() if wd == self.MONDAY_GATHER_START_WEEKDAY else now.date()
            return (
                'phase1_prep',
                datetime(mon_date.year, mon_date.month, mon_date.day, self.MONDAY_GATHER_END_HOUR, 0, 0),
            )
        if (
            wd == self.TUESDAY_RECALL_WEEKDAY
            and now.hour == self.TUESDAY_RECALL_HOUR
            and self.TUESDAY_RECALL_START_MINUTE <= now.minute <= self.TUESDAY_RECALL_END_MINUTE
        ):
            return (
                'tuesday_recall',
                now.replace(hour=self.MONDAY_GATHER_END_HOUR, minute=0, second=0, microsecond=0),
            )
        days_until_sun = (self.MONDAY_GATHER_START_WEEKDAY - wd) % 7
        if days_until_sun == 0 and now.hour >= self.MONDAY_GATHER_START_HOUR:
            days_until_sun = 7
        next_sun = (now + timedelta(days=days_until_sun)).replace(
            hour=self.MONDAY_GATHER_START_HOUR, minute=0, second=0, microsecond=0
        )
        return ('waiting', next_sun)

    @_persist_settings_after
    def set_monday_gather(self, enabled: bool) -> bool:
        """Enable/disable weekly repeating Monday Gather schedule."""
        restored_adig = False
        with self._config_lock:
            self._monday_gather_enabled = bool(enabled)
            self._monday_gather_cooldown_until = 0.0
            self._monday_gather_all_done_notified = False
            self._tuesday_recall_cooldown_until = 0.0
            self._tuesday_recall_done_date = None
            if not enabled:
                self._monday_gather_active_week_key = None
                self._monday_gather_ended_week_key = None
                restored_adig = self._restore_alliance_gather_if_unpaused_locked()
        if enabled:
            phase, ref_dt = self._get_monday_gather_phase(self._now_fn())
            sq_str = ','.join(str(s) for s in self.MONDAY_GATHER_SQUADS)
            self._notify(
                f"🌙 Monday Gather enabled (weekly: Sun 23:00–Mon 11:00 prep | Tue 10:55–10:59 recall; "
                f"Squads {sq_str}; current phase: {phase}, ref: {ref_dt:%Y-%m-%d %H:%M})"
            )
        else:
            msg = '⏹️ Monday Gather disabled.'
            if restored_adig:
                msg += " Restored 'alliance_gather'."
            self._notify(msg)
        return True

    def format_monday_gather_status(self) -> str:
        with self._config_lock:
            enabled = self._monday_gather_enabled
            mg_cd = self._monday_gather_cooldown_until
            tue_cd = self._tuesday_recall_cooldown_until
        icon = '✅' if enabled else '❌'
        sq_str = ','.join(str(s) for s in self.MONDAY_GATHER_SQUADS)
        phase, ref_dt = self._get_monday_gather_phase(self._now_fn())
        schedule = 'Sun 23:00–Mon 11:00 prep | Tue 10:55–10:59 recall'
        if enabled:
            lines = [
                f"{icon} Monday Gather: ON ({phase})",
                f"Schedule: {schedule}",
                f"Squads: {sq_str}",
            ]
            if phase == 'phase1_prep' and ref_dt is not None:
                lines.append(f"Target finish after: {ref_dt:%Y-%m-%d %H:%M}")
                rem = mg_cd - time.monotonic()
                if rem > 1.0:
                    lines.append(f"Next check in: {int(rem)}s")
            elif phase == 'tuesday_recall' and ref_dt is not None:
                lines.append(f"Recall window ends: {ref_dt:%Y-%m-%d %H:%M}")
                rem = tue_cd - time.monotonic()
                if rem > 1.0:
                    lines.append(f"Next check in: {int(rem)}s")
            elif ref_dt is not None:
                lines.append(f"Next Sun prep: {ref_dt:%Y-%m-%d %H:%M}")
            return '\n'.join(lines)
        return f"{icon} Monday Gather: OFF ({schedule}; Squads {sq_str})"

    def format_tasks(self) -> str:
        recent = self._recent_restart_count()
        with self._config_lock:
            enabled_snapshot = set(self.enabled_tasks)
            rally_snapshot = copy.deepcopy(self._rally_preference)
            dig_strategy = getattr(self._task_instances.get('dig'), 'dig_strategy', self._dig_strategy)
            mode = self._recover_mode
            gather_squads = list(self._gather_squads)
            gather_levels = list(self._gather_levels)
            mg_enabled = self._monday_gather_enabled
            pause_sat = self._pause_gather_sat
            daily_recall = self._daily_gather_recall
            daily_resumed = self._daily_recall_resumed_date
            daily_dw = self._daily_dw_enabled
            daily_dw_active = self._daily_dw_active_date
            daily_de = self._daily_de_enabled
            daily_de_target = self._daily_de_target
            daily_de_active = self._daily_de_active_date
            daily_ds_target = self._daily_ds_target
            daily_donate = self._daily_alliance_donate
            daily_donate_count = self._daily_alliance_donate_count
            daily_donate_done = self._daily_donate_done_date
            shield_cfg = dict(self._shield_cfg)
            dsb_cfg = copy.deepcopy(self._dsb_cfg)
        daily_de_joined = self._get_today_de_count()
        daily_ds_joined = self._get_today_ds_count()

        now_fmt = self._now_fn()
        today_fmt = now_fmt.date().isoformat()
        lines = []
        ordered_tasks = [t for t in sorted(CYCLE_TASKS) if t != 'alliance_gather']
        if 'alliance_gather' in CYCLE_TASKS:
            if 'gather' in ordered_tasks:
                ordered_tasks.insert(ordered_tasks.index('gather') + 1, 'alliance_gather')
            else:
                ordered_tasks.append('alliance_gather')
        for name in ordered_tasks:
            icon = '✅' if name in enabled_snapshot else '❌'
            desc = ''
            if name == 'rally':
                any_rally_enabled = any(p.get('enabled', False) for p in rally_snapshot)
                if name in enabled_snapshot and any_rally_enabled:
                    icon = '✅'
                    levels = []
                    for pref in rally_snapshot:
                        if pref.get('enabled', False):
                            pname = str(pref.get('name', '')).strip().upper()
                            lv_str = self._format_rally_level(pref)
                            sq_tuple = parse_rally_squads(pref)
                            sq_str = 'sq' + '/'.join(str(s) for s in sq_tuple)
                            if pname == 'ZB':
                                any_max = parse_zb_any_squad_max_level(pref)
                                active_leads = [
                                    n for n, lv in parse_zb_any_squad_lead_levels(pref).items()
                                    if lv > 0
                                ]
                                if len(set(sq_tuple)) < len(self.SQUAD_IDS):
                                    if any_max > 0:
                                        sq_str += f' / ≤{any_max}:any'
                                        if active_leads:
                                            sq_str += f' (+{len(active_leads)} leads)'
                                    elif active_leads:
                                        sq_str += f' / {len(active_leads)} leads:any'
                            wl = pref.get('whitelist')
                            wl_desc = f"whitelist: {','.join(wl)}" if wl else ''
                            levels.append(f"{pref.get('name')} ({lv_str}, {sq_str}) {wl_desc}".strip())
                    if levels:
                        desc = f" - {', '.join(levels)} enabled"
                    if daily_dw_active == today_fmt:
                        desc += ' [daily 11:00 auto-DW]'
                    elif daily_de_active == today_fmt:
                        desc += f' [daily DE {daily_de_joined}/{daily_de_target}, ≤12:30]'
                    if daily_ds_target > 0 and any(
                        str(p.get('name', '')).strip().upper() == 'DS' and p.get('enabled', False)
                        for p in rally_snapshot
                    ):
                        desc += f' [daily DS {daily_ds_joined}/{daily_ds_target}]'
                else:
                    icon = '❌'
                    if name in enabled_snapshot:
                        desc = ' - disabled (all sub-tasks off)'
                    else:
                        sched = []
                        if daily_dw:
                            sched.append('daily_dw (11:00)')
                        if daily_de:
                            sched.append(f'daily_de ({daily_de_target}, ≤12:30)')
                        if sched:
                            desc = ' - ' + ' → '.join(sched)
            elif name == 'dig':
                # print the dig strategy if enabled
                desc = f" - Strategy: {dig_strategy}"
            elif name == 'alliance_gather':
                with self._config_lock:
                    adig_sq = list(self._alliance_gather_squads)
                    adig_restore = bool(self._alliance_gather_restore_needed)
                    adig_paused_reason = self._alliance_gather_paused_reason
                sq_str = ','.join(str(s) for s in adig_sq)
                desc = f" - Squads {sq_str}"
                if name not in enabled_snapshot and adig_restore:
                    reason_label = 'daily DW' if adig_paused_reason == 'daily_dw' else 'daily recall'
                    desc += f" [paused: {reason_label}]"
            elif name == 'gather':
                any_gather_active = bool(gather_squads and gather_levels) or bool(mg_enabled)
                if name in enabled_snapshot and not any_gather_active:
                    icon = '❌'
                    desc = ' - disabled (all sub-tasks off)'
                else:
                    lv_str = (
                        f"Lv.{gather_levels[0]}→{gather_levels[-1]}"
                        if len(gather_levels) > 1
                        else (f"Lv.{gather_levels[0]}" if gather_levels else '')
                    )
                    sq_str = ','.join(str(s) for s in gather_squads)
                    parts = [f"Gold {lv_str}", f"Squads {sq_str}"]
                    if mg_enabled:
                        phase, _ = self._get_monday_gather_phase(now_fmt)
                        parts.append(f"monday_gather ({phase})")
                    if pause_sat:
                        parts.append('sat_pause')
                    if daily_recall:
                        parts.append('daily_recall')
                    desc = ' - ' + ', '.join(parts)
                    if pause_sat and self._is_saturday_gather_pause(now_fmt):
                        desc += ' [paused Sat 11:00–Sun 11:00]'
                    elif (
                        mg_enabled
                        and now_fmt.weekday() == 0
                        and (daily_recall or daily_dw or daily_de)
                        and self._is_daily_dw_window(now_fmt)
                        and daily_resumed != today_fmt
                    ):
                        desc += ' [Mon post-11:00 recall]'
                    elif (
                        daily_recall
                        and not (mg_enabled and now_fmt.weekday() == 0)
                        and self._is_daily_recall_window(now_fmt)
                        and daily_resumed != today_fmt
                    ):
                        desc += ' [paused 10:55–11:30]'

            lines.append(f'{icon} {name} {desc}')

        donate_icon = '✅' if daily_donate else '❌'
        donate_limit = f", max {daily_donate_count}" if daily_donate_count is not None else ''
        donate_suffix = ' [done today]' if daily_donate_done == today_fmt else ''
        donate_line = f"{donate_icon} daily_donate (05:00{donate_limit}): {'ON' if daily_donate else 'OFF'}{donate_suffix}"
        shield_enabled = bool(shield_cfg.get('enabled', False))
        shield_icon = '✅' if shield_enabled else '❌'
        wd_names = {1: 'Mon', 2: 'Tue', 3: 'Wed', 4: 'Thu', 5: 'Fri', 6: 'Sat', 7: 'Sun'}
        sh_wds = '/'.join(
            wd_names.get(int(w), str(w))
            for w in (shield_cfg.get('weekdays') or [6])
        )
        sh_time = str(shield_cfg.get('time') or '11:04')
        sh_prio = '/'.join(
            f"{int(d)}h"
            for d in (shield_cfg.get('priority') or [int(shield_cfg.get('duration_hours', 24))])
        )
        shield_line = f"{shield_icon} shield ({sh_wds} {sh_time}, {sh_prio}): {'ON' if shield_enabled else 'OFF'}"
        dsb_enabled = bool(dsb_cfg.get('enabled', False))
        dsb_icon = '✅' if dsb_enabled else '❌'
        if dsb_enabled:
            dsb_sched = dsb_cfg.get('schedule') if isinstance(dsb_cfg.get('schedule'), dict) else {}
            dsb_parts = []
            for s_name in ('signup', 'members', 'fri_results', 'sat_results'):
                sc = dsb_sched.get(s_name)
                if not isinstance(sc, dict) or not bool(sc.get('enabled', True)):
                    continue
                s_wds = '/'.join(wd_names.get(int(w), str(w)) for w in (sc.get('weekdays') or []))
                s_time = str(sc.get('time') or '')
                if s_wds and s_time:
                    dsb_parts.append(f"{s_name} {s_wds} {s_time}")
            dsb_detail = f" ({', '.join(dsb_parts)})" if dsb_parts else ''
            dsb_line = f"{dsb_icon} dsb_records{dsb_detail}: ON"
        else:
            dsb_line = f"{dsb_icon} dsb_records: OFF"
        recover_icon = '✅' if mode != 'off' else '❌'
        recover_line = f"{recover_icon} recover: {mode}"
        if recent > 0:
            recover_line += f" ({recent}/{self.MAX_RESTARTS_PER_HOUR} restarts/hr)"
        return (
            'Cycle tasks:\n'
            + '\n'.join(lines)
            + '\n'
            + donate_line
            + '\n'
            + shield_line
            + '\n'
            + dsb_line
            + '\n'
            + recover_line
        )

    def format_settings(self) -> str:
        lines = [
            f"User ID: {self.user_id}",
            f"Driver: {type(self.driver).__name__}",
            f"Cycle Interval: {self.cycle_interval:.1f}s",
            f"Status: {self.status}",
            self.format_tasks(),
        ]
        return '\n'.join(lines)

    def start_loop(self):
        if not self.stop_event.is_set() and not self.pause_event.is_set():
            self._notify('ℹ️ Auto loop is already running.')
            return
        self._consecutive_screenshot_failures = 0
        self._consecutive_errors = 0
        self._consecutive_stuck = 0
        self._consecutive_black_frames = 0
        self._last_frame_thumb = None
        self._last_frame_change_ts = time.monotonic()
        self._last_liveness_ts = time.monotonic()
        self._logout_locked = False
        self._driver_disconnected_notified = False
        self._pending_world_nav = True
        self._pending_squad_confirm = True
        self._squad_confirm_base_attempts = 0
        self._gather_cooldown_until = 0.0
        self._alliance_gather_cooldown_until = 0.0
        self._monday_gather_cooldown_until = 0.0
        self._tuesday_recall_cooldown_until = 0.0
        self._daily_recall_cooldown_until = 0.0
        self._daily_donate_cooldown_until = 0.0
        self._shield_cooldown_until = 0.0
        self._shield_fail_slot_key = ''
        self._shield_fail_attempts = 0
        self._dsb_cooldown_until = 0.0
        self._dsb_fail_slot_key = ''
        self._dsb_fail_attempts = 0
        self.stop_event.clear()
        self.pause_event.clear()
        self.is_fresh_start = True
        self._notify('▶️ Auto loop started.')
        # Show current settings
        self._notify(self.format_settings())

    def stop_loop(self):
        if self.stop_event.is_set():
            self._notify('ℹ️ Auto loop is already stopped.')
            return
        self.stop_event.set()
        self._notify('⏹️ Auto loop stopped. Send /start to resume.')

    def pause(self):
        if self.pause_event.is_set() or self.stop_event.is_set():
            self._notify('ℹ️ Auto loop is not running.')
            return
        self.pause_event.set()
        self._notify('⏸️ Paused. Send /resume to continue.')

    def resume(self):
        if not self.pause_event.is_set():
            self._notify('ℹ️ Auto loop is not paused.')
            return
        self._pending_world_nav = True
        self._reset_frozen_watchdog()
        self.pause_event.clear()
        self._notify('▶️ Resumed.')

    def run_task(self, name: str, **kwargs):
        resolved = TASK_ALIASES.get(str(name).strip().lower(), name)
        if resolved not in TASK_MAP:
            self._notify(f"❓ Unknown task '{name}'. Available: {', '.join(TASK_MAP)}")
            return
        name = resolved
        if kwargs:
            self.command_queue.put(('run', name, dict(kwargs)))
        else:
            self.command_queue.put(('run', name))
        prio = kwargs.get('shield_priority')
        if name == 'shield' and prio:
            prio_s = '→'.join(f'{int(h)}h' for h in prio)
            self._notify(
                f"🕒 Task '{name}' (priority: {prio_s}) queued — it will run when the current task finishes."
            )
        elif name == 'dsb_records':
            slot_s = str(kwargs.get('dsb_slot') or 'auto')
            teams_arg = kwargs.get('dsb_teams')
            teams_s = f" {','.join(teams_arg)}" if isinstance(teams_arg, (list, tuple)) and teams_arg else ''
            test_s = ' [TEST]' if kwargs.get('dsb_test') else ''
            self._notify(
                f"🕒 Task '{name}' ({slot_s}{teams_s}{test_s}) queued — it will run when the current task finishes."
            )
        else:
            self._notify(f"🕒 Task '{name}' queued — it will run when the current task finishes.")

    def queue_task(self, name: str, **kwargs):
        """Alias for run_task()."""
        return self.run_task(name, **kwargs)

    @_persist_settings_after
    def enable_task(self, name: str):
        key = str(name).strip().lower()
        key = TASK_ALIASES.get(key, key)
        if key in ('donate', 'daily_donate'):
            self.set_daily_alliance_donate(True)
            return
        if key == 'rally':
            self._notify(
                "ℹ️ Direct '/enable rally' is disabled. Use '/enable de', '/enable ds', '/enable dw', "
                "or '/enable zb' to enable specific rally types with their saved settings."
            )
            return

        if key in RALLY_SUBTASKS:
            monster = key.upper()
            if monster == 'DE':
                today_de = self._get_today_de_count()
                with self._config_lock:
                    de_limit = int(self._daily_de_target)
                if de_limit > 0 and today_de >= de_limit:
                    self._notify(
                        f"ℹ️ Today's DE limit already reached ({today_de}/{de_limit}, 11:00–10:59) — "
                        "DE not enabled (raise limit via /setde daily <count> or /clearstats today)."
                    )
                    return
            elif monster == 'DS':
                today_ds = self._get_today_ds_count()
                with self._config_lock:
                    ds_limit = int(self._daily_ds_target)
                if ds_limit > 0 and today_ds >= ds_limit:
                    self._notify(
                        f"ℹ️ Today's DS limit already reached ({today_ds}/{ds_limit}, 11:00–10:59) — "
                        "DS not enabled (raise/disable limit via /setds daily <count|off> or /clearstats today)."
                    )
                    return
            with self._config_lock:
                was_rally_active = (
                    'rally' in self.enabled_tasks
                    and any(p.get('enabled', False) for p in self._rally_preference)
                )
                target_pref = self._find_rally_pref_locked(monster)
                if target_pref is None:
                    target_pref = {
                        'name': monster,
                        'enabled': True,
                        'level': copy.deepcopy(_DEFAULT_RALLY_LEVELS[monster]),
                        'squads': list(DEFAULT_RALLY_SQUADS[monster]),
                        'whitelist': [],
                    }
                    if monster == 'ZB':
                        target_pref['any_squad_max_level'] = ZB_ANY_SQUAD_MAX_LEVEL
                    self._rally_preference.append(target_pref)
                else:
                    target_pref['enabled'] = True
                restored_adig = False
                if monster == 'DW':
                    self._daily_dw_active_date = None
                    self._daily_dw_restore_gather = False
                    restored_adig = self._restore_alliance_gather_if_unpaused_locked()
                elif monster == 'DE':
                    self._daily_de_active_date = None
                    self._daily_de_restore_gather = False
                    self._daily_de_joined_count = 0
                if 'rally' in self._task_instances:
                    self._task_instances['rally']._rally_preference = self._rally_preference
                lv_str = self._format_rally_level(target_pref)

            gather_was_on = False
            recall_queued = False
            if not was_rally_active:
                gather_was_on, recall_queued = self._activate_rally_master()

            msg = f"✅ Rally '{monster}' ({lv_str}) enabled."
            if gather_was_on:
                msg += " Auto-disabled 'gather'."
            if recall_queued:
                msg += ' Queued recall for any gathering squads.'
            if restored_adig:
                msg += " Restored 'alliance_gather'."
            self._notify(msg)
            return

        if key not in CYCLE_TASKS:
            enableable = sorted((CYCLE_TASKS - {'rally'}) | set(RALLY_SUBTASKS))
            self._notify(f"❓ '{name}' is not a toggleable task. Toggleable: {', '.join(enableable)}")
            return

        if key == 'gather':
            now_en = self._now_fn()
            today_key = now_en.date().isoformat()
            with self._config_lock:
                rally_was_on = (
                    'rally' in self.enabled_tasks
                    or any(p.get('enabled', False) for p in self._rally_preference)
                )
                self.enabled_tasks.add('gather')
                self._disable_all_rally_subtasks_locked()
                self._daily_recall_resumed_date = today_key
                self._daily_dw_active_date = None
                self._daily_dw_restore_gather = False
                self._daily_de_active_date = None
                self._daily_de_restore_gather = False
                self._daily_de_joined_count = 0
                if self._is_daily_de_window(now_en):
                    self._daily_dw_triggered_date = today_key
                    self._daily_de_triggered_date = today_key
                self._gather_cooldown_until = 0.0
                restored_adig = self._restore_alliance_gather_if_unpaused_locked(now_en)
            self._pending_recall_gathering = False
            msg = "✅ Cycle task 'gather' enabled."
            if rally_was_on:
                msg += " Auto-disabled 'rally' (all DE/DS/DW/ZB sub-tasks off)."
            if restored_adig:
                msg += " Restored 'alliance_gather'."
            self._notify(msg)
            return

        with self._config_lock:
            self.enabled_tasks.add(key)
            if key == 'alliance_gather':
                self._alliance_gather_cooldown_until = 0.0
                now_adig = self._now_fn()
                if (
                    self._alliance_gather_restore_needed
                    or self._alliance_gather_daily_pause_reason_locked(now_adig) is not None
                ):
                    self._alliance_gather_override_date = now_adig.date().isoformat()
                self._alliance_gather_restore_needed = False
                self._alliance_gather_paused_reason = None
        self._notify(f"✅ Cycle task '{key}' enabled.")

    @_persist_settings_after
    def disable_task(self, name: str):
        key = str(name).strip().lower()
        key = TASK_ALIASES.get(key, key)
        if key in ('donate', 'daily_donate'):
            self.set_daily_alliance_donate(False)
            return
        if key == 'rally':
            now_dis = self._now_fn()
            today_dis = now_dis.date().isoformat()
            with self._config_lock:
                self._disable_all_rally_subtasks_locked()
                self._daily_dw_active_date = None
                self._daily_dw_restore_gather = False
                self._daily_de_active_date = None
                self._daily_de_restore_gather = False
                self._daily_de_joined_count = 0
                if self._is_daily_de_window(now_dis):
                    self._daily_dw_triggered_date = today_dis
                    self._daily_de_triggered_date = today_dis
                restored_adig = self._restore_alliance_gather_if_unpaused_locked(now_dis)
            msg = (
                "⏸️ Cycle task 'rally' disabled "
                "(all rally sub-tasks DE/DS/DW/ZB turned off; saved levels & whitelists kept)."
            )
            if restored_adig:
                msg += " Restored 'alliance_gather'."
            self._notify(msg)
            return

        if key in RALLY_SUBTASKS:
            monster = key.upper()
            restored_adig = False
            with self._config_lock:
                for pref in self._rally_preference:
                    if str(pref.get('name', '')).strip().upper() == monster:
                        pref['enabled'] = False
                if monster == 'DW':
                    self._daily_dw_active_date = None
                    self._daily_dw_restore_gather = False
                    restored_adig = self._restore_alliance_gather_if_unpaused_locked()
                elif monster == 'DE':
                    self._daily_de_active_date = None
                    self._daily_de_restore_gather = False
                    self._daily_de_joined_count = 0
                rally_still_active = any(p.get('enabled', False) for p in self._rally_preference)
                if not rally_still_active:
                    self.enabled_tasks.discard('rally')
                if 'rally' in self._task_instances:
                    self._task_instances['rally']._rally_preference = self._rally_preference
            msg = f"⏸️ Rally '{monster}' disabled (saved settings kept)."
            if not rally_still_active:
                msg += " All rally sub-tasks off — 'rally' disabled."
            if restored_adig:
                msg += " Restored 'alliance_gather'."
            self._notify(msg)
            return

        if key not in CYCLE_TASKS:
            disableable = sorted(CYCLE_TASKS | set(RALLY_SUBTASKS))
            self._notify(f"❓ '{name}' is not a cycle task. Toggleable: {', '.join(disableable)}")
            return

        restored_adig = False
        with self._config_lock:
            self.enabled_tasks.discard(key)
            if key == 'alliance_gather':
                self._alliance_gather_restore_needed = False
                self._alliance_gather_paused_reason = None
                self._alliance_gather_override_date = None
            elif key == 'gather':
                restored_adig = self._restore_alliance_gather_if_unpaused_locked()
        msg = f"⏸️ Cycle task '{key}' disabled."
        if restored_adig:
            msg += " Restored 'alliance_gather'."
        self._notify(msg)

    def kill_task(self):
        """Abort the currently running task (dead-loop rescue).

        Sets this engine's kill event; the task raises TaskKilled at its next
        check_exists/wait_and_click/sleep call and the engine keeps running."""
        if self.current_task is None:
            self._notify('ℹ️ No task is currently running.')
            return
        self.kill_event.set()
        self._notify('🗡️ Kill signal sent — the task will abort at its next screen check.')

    def reset_stats(self, today_only: bool = False):
        self.stats.reset(today_only=today_only)
        # self._notify('ℹ️ Stats reset.')
    # ---- internals ----

    def _notify(self, text: str):
        print(f"[TG] {text}")
        if self._notifier:
            try:
                self._notifier(text)
            except Exception as e:
                print(f"[-] Notifier error: {e}")

    def _image_notify(self, name: str, img):
        if img is None or not self._image_notifier:
            return
        try:
            self._image_notifier(name, img)
        except Exception as e:
            print(f"[-] Image notifier error: {e}")

    def _loop(self):
        print("[*] Bot engine loop started.")
        while not self.exit_event.is_set():
            # While stopped or paused, only service queued commands.
            while (self.stop_event.is_set() or self.pause_event.is_set()) and not self.exit_event.is_set():
                self._drain_commands()
                if self.command_queue.empty():
                    self.exit_event.wait(0.2)
            if self.exit_event.is_set():
                break
            self._drain_commands()
            if self.exit_event.is_set() or self.stop_event.is_set() or self.pause_event.is_set():
                continue
            self._game_cycle()
            if (
                self.command_queue.empty()
                and not (self.stop_event.is_set() or self.pause_event.is_set() or self.exit_event.is_set())
            ):
                self._sleep(self.cycle_interval)
        print("[*] Bot engine loop exited.")

    def _sleep(self, seconds: float):
        if seconds <= 0:
            return
        end = time.monotonic() + seconds
        while not self.exit_event.is_set():
            if (
                self.stop_event.is_set()
                or self.pause_event.is_set()
                or self.kill_event.is_set()
                or not self.command_queue.empty()
            ):
                return
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            if self.exit_event.wait(min(0.5, remaining)):
                return

    def _drain_commands(self):
        while not self.exit_event.is_set():
            try:
                item = self.command_queue.get_nowait()
            except queue.Empty:
                return
            action = item[0]
            name = item[1]
            extra_kwargs = item[2] if len(item) > 2 and isinstance(item[2], dict) else {}
            try:
                if action == 'run':
                    if extra_kwargs:
                        self._run_task_once(name, **extra_kwargs)
                    else:
                        self._run_task_once(name)
                elif action == 'recall_gathering':
                    if self.stop_event.is_set() or self.pause_event.is_set():
                        self._pending_recall_gathering = True
                    else:
                        self._pending_recall_gathering = False
                        self._recall_all_gathering_squads()
            except Exception as e:
                print(traceback.format_exc())
                print(f"[-] Queued command ({action!r}, {name!r}) error: {e}")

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

    def _ensure_world_map(self, screen):
        """Navigate to the World Map (up to MAX_WORLD_NAV_ATTEMPTS) after /start or /resume.

        Always clears self._pending_world_nav on exit (success, stop/pause/kill, or give-up)
        and resets the frozen watchdog. Returns the latest screen frame.
        """
        cur = screen
        try:
            for attempt in range(1, self.MAX_WORLD_NAV_ATTEMPTS + 1):
                if self.kill_event.is_set():
                    raise TaskKilled('task killed during world-map navigation')
                if self.exit_event.is_set() or self.stop_event.is_set() or self.pause_event.is_set():
                    return cur
                if cur is None:
                    cur = self.driver.screenshot()
                    if cur is None:
                        break
                if (
                    self._find_unobstructed_template(
                        cur, os.path.join(ASSETS_DIR, 'base_btn.png'), threshold=0.82
                    )
                    is not None
                ):
                    return cur

                world_pos = self._find_unobstructed_template(
                    cur, os.path.join(ASSETS_DIR, 'world_btn.png'), threshold=0.82
                )
                if world_pos is not None:
                    print(
                        f"[Engine] Navigating to World Map: tapping world_btn at {world_pos} "
                        f"(attempt {attempt}/{self.MAX_WORLD_NAV_ATTEMPTS})"
                    )
                    self.driver.tap(world_pos[0], world_pos[1], jitter=3, sleep_time=0)
                    self._sleep(1.5)
                else:
                    back_pos = self._find_unobstructed_template(
                        cur, os.path.join(ASSETS_DIR, 'go_back_btn.png'), threshold=0.8
                    )
                    if back_pos is not None:
                        print(
                            f"[Engine] Navigating to World Map: tapping go_back_btn at {back_pos} "
                            f"(attempt {attempt}/{self.MAX_WORLD_NAV_ATTEMPTS})"
                        )
                        self.driver.tap(back_pos[0], back_pos[1], jitter=3, sleep_time=0)
                    else:
                        print(
                            f"[Engine] Navigating to World Map: press_back() "
                            f"(attempt {attempt}/{self.MAX_WORLD_NAV_ATTEMPTS})"
                        )
                        self.driver.press_back()
                    self._sleep(0.8)

                if self.kill_event.is_set():
                    raise TaskKilled('task killed during world-map navigation')
                if self.exit_event.is_set() or self.stop_event.is_set() or self.pause_event.is_set():
                    return cur

                fresh = self.driver.screenshot()
                if fresh is not None:
                    cur = fresh
                if (
                    cur is not None
                    and self._find_unobstructed_template(
                        cur, os.path.join(ASSETS_DIR, 'base_btn.png'), threshold=0.82
                    )
                    is not None
                ):
                    return cur

            print(
                f"[Engine] _ensure_world_map: could not reach World Map after "
                f"{self.MAX_WORLD_NAV_ATTEMPTS} attempts — continuing anyway."
            )
            return cur
        finally:
            self._pending_world_nav = False
            self._reset_frozen_watchdog()

    def _is_gathering_status(self, sid: int) -> bool:
        with self._squad_lock:
            if self.squad_states.get(sid) is TeamState.GATHERING:
                return True
            detail = (self.squad_status_details.get(sid) or '').lower()
        return any(kw.lower() in detail for kw in GATHERING_STATUS_KEYWORDS)

    def _recall_all_gathering_squads(self):
        """Inspect live World Map sidebar and recall every squad currently gathering."""
        prev_task = self.current_task
        self.kill_event.clear()
        self.current_task = 'recall_gathering'
        recalled = []
        try:
            screen = self.driver.screenshot()
            if screen is None:
                print('[-] _recall_all_gathering_squads: screenshot returned None')
                return []
            self._update_squad_state(screen, force_ocr=True)
            for sid in self.SQUAD_IDS:
                with self._squad_lock:
                    pos = self.squad_positions.get(sid)
                if pos is None or not self._is_gathering_status(sid):
                    continue
                with self._config_lock:
                    avatar_tmpl = self._squad_templates.get(sid)
                try:
                    task = RecallGatheringSquadTask(
                        self.driver, sid, pos, screen=screen, avatar_template=avatar_tmpl,
                        reason='switching to rally',
                    )
                except TypeError:
                    try:
                        task = RecallGatheringSquadTask(
                            self.driver, sid, pos, screen=screen, avatar_template=avatar_tmpl
                        )
                    except TypeError:
                        task = RecallGatheringSquadTask(self.driver, sid, pos, screen=screen)
                self._wire_task_notifiers(task)
                try:
                    ok = task.run()
                except TaskKilled:
                    raise
                except Exception as e:
                    print(f"[-] Recall Squad {sid} error: {e}")
                    ok = False
                if ok:
                    recalled.append(sid)
                    with self._squad_lock:
                        self.squad_states[sid] = TeamState.RETURNING
                        self.squad_status_details[sid] = ''
                        self._squad_ocr_checked_at[sid] = time.monotonic()
                        self._squad_miss_counts[sid] = 0
                        self._squad_state_epoch[sid] = self._squad_state_epoch.get(sid, 0) + 1
                        if sid == 1:
                            self.team_state = TeamState.RETURNING
                    fresh = self.driver.screenshot()
                    if fresh is not None:
                        screen = fresh
                        self._update_squad_state(screen, force_ocr=True)
            if recalled:
                names = ', '.join(f'Squad {s}' for s in recalled)
                self._notify(f"↩️ Recalled gathering squad(s): {names}")
            return recalled
        except TaskKilled:
            self._notify("🗡️ Task 'recall_gathering' killed.")
            return recalled
        except Exception as e:
            print(traceback.format_exc())
            print(f"[-] _recall_all_gathering_squads error: {e}")
            return recalled
        finally:
            self.current_task = prev_task if prev_task == 'auto cycle' else None

    def _get_returning_squads(self) -> set:
        """Return the set of squad IDs currently in TeamState.RETURNING."""
        with self._squad_lock:
            return {
                sid for sid in self.SQUAD_IDS
                if self.squad_states.get(sid) is TeamState.RETURNING
            }

    def _eligible_rally_check(self) -> Tuple[bool, set]:
        """Determine whether any enabled rally type has an eligible squad."""
        with self._config_lock:
            rally_prefs = copy.deepcopy(self._rally_preference)
        with self._squad_lock:
            states = dict(self.squad_states)
            team_st = self.team_state
        idle_squads = {sid for sid in self.SQUAD_IDS if states.get(sid, TeamState.IDLE) is TeamState.IDLE}
        returning_squads = {sid for sid in self.SQUAD_IDS if states.get(sid) is TeamState.RETURNING}
        # Respect direct mutations to self.team_state (e.g. in unit tests)
        if team_st is not TeamState.IDLE:
            idle_squads.discard(1)

        for pref in rally_prefs:
            if not pref.get('enabled', False):
                continue
            pname = str(pref.get('name', '')).strip().upper()
            if pname == 'ZB':
                any_max = parse_zb_any_squad_max_level(pref)
                has_lead_any = any(lv > 0 for lv in parse_zb_any_squad_lead_levels(pref).values())
                if any_max > 0 or has_lead_any:
                    # ZB Lv. <= threshold (default or per-lead) allows any IDLE or RETURNING squad (1-4); lead/level are only known on War page.
                    if idle_squads or returning_squads:
                        return (True, idle_squads)
                else:
                    if any(s in idle_squads for s in parse_rally_squads(pref)):
                        return (True, idle_squads)
                continue
            allowed = parse_rally_squads(pref)
            if pname in ('DE', 'DS'):
                if any(s in idle_squads or s in returning_squads for s in allowed):
                    return (True, idle_squads)
            else:
                if any(s in idle_squads for s in allowed):
                    return (True, idle_squads)
        return (False, idle_squads)

    def _get_preemptable_squad_tiers(
        self,
        target_kind: GatherKind,
        allowed_squads=None,
    ) -> Tuple[list, list]:
        """Return (idle_squads, preempt_tiers) for priority-ordered squad dispatch.

        Priority: dig > alliance_gather > normal gather; RETURNING squads can be
        dispatched to ANY gather/dig task ahead of interrupting gathering squads.
        - target_kind == NORMAL: [returning_squads]
        - target_kind == ALLIANCE_GATHER: [returning_squads, normal_gathering_squads]
        - target_kind == DIG: [returning_squads, normal_and_alliance_gather_squads]
        Never preempts MOVING (marching), RALLYING, DIGGING, DEAD, or BUSY squads.
        """
        sids = list(allowed_squads) if allowed_squads is not None else list(self.SQUAD_IDS)
        idle_squads = []
        returning_squads = []
        normal_squads = []
        adig_squads = []
        with self._squad_lock:
            for sid in sids:
                st = self.squad_states.get(sid, TeamState.IDLE)
                if st is TeamState.IDLE:
                    idle_squads.append(sid)
                elif st is TeamState.RETURNING:
                    returning_squads.append(sid)
                elif st is TeamState.GATHERING:
                    kind = self.squad_gather_kinds.get(sid)
                    eff_kind = (
                        kind
                        if kind in (GatherKind.NORMAL, GatherKind.ALLIANCE_GATHER)
                        else GatherKind.NORMAL
                    )
                    if eff_kind is GatherKind.NORMAL:
                        normal_squads.append(sid)
                    elif eff_kind is GatherKind.ALLIANCE_GATHER:
                        adig_squads.append(sid)

        if target_kind is GatherKind.NORMAL:
            tiers = [returning_squads] if returning_squads else []
        elif target_kind is GatherKind.ALLIANCE_GATHER:
            tiers = [t for t in (returning_squads, normal_squads) if t]
        elif target_kind is GatherKind.DIG:
            gathering_all = [sid for sid in sids if sid in normal_squads or sid in adig_squads]
            tiers = [t for t in (returning_squads, gathering_all) if t]
        else:
            tiers = []
        return idle_squads, tiers

    def _run_task_once(
        self,
        name: str,
        shield_priority=None,
        dsb_slot: str = 'auto',
        dsb_test: bool = False,
        dsb_teams: Optional[List[str]] = None,
    ):
        self.kill_event.clear()
        with self._config_lock:
            rally_pref = copy.deepcopy(self._rally_preference)
            dig_strategy = self._dig_strategy
            ds_name_eff = (
                getattr(self, '_rally_ds_name_override', None)
                or getattr(self, '_account_ds_name_default', None)
            )
        if name == 'rally':
            task = TASK_MAP[name](self.driver, rally_pref)
            if ds_name_eff:
                task._ds_name = ds_name_eff
        elif name in ('gather', 'alliance_gather', 'learn_squads', 'shield', 'dsb_records'):
            task = self._build_task_instance(name)
        else:
            task = TASK_MAP[name](self.driver)
            if name == 'dig':
                task.dig_strategy = dig_strategy
        self._wire_task_notifiers(task)
        self.current_task = name
        self._notify(f"▶️ Starting task: {name}")
        try:
            if name == 'shield':
                with self._config_lock:
                    shield_cfg = dict(self._shield_cfg)
                forced_slot = resolve_due_shield_slot(
                    self._now_jst(),
                    shield_cfg,
                    state_store=self._shield_state_store,
                    forced=True,
                )
                if shield_priority and isinstance(forced_slot, dict):
                    prio_list = _parse_priority_list(shield_priority)
                    if prio_list:
                        forced_slot['priority'] = prio_list
                        forced_slot['duration_hours'] = prio_list[0]
                self._reset_frozen_watchdog()
                try:
                    result = task.run(slot=forced_slot)
                except TypeError:
                    result = task.run()
                self._handle_shield_result(result, scheduled=False)
                return
            if name == 'dsb_records':
                forced_slot = build_forced_dsb_slot(
                    self._now_jst(),
                    getattr(task, 'cfg', normalize_dsb_config({'enabled': True})),
                    forced_slot=str(dsb_slot or 'auto'),
                    is_test=bool(dsb_test),
                    teams_override=dsb_teams,
                )
                if forced_slot is None:
                    self._notify(f"❌ Unknown DSB slot '{dsb_slot}'.")
                    return
                self._reset_frozen_watchdog()
                res = task.run(forced_slot)
                status = str((res or {}).get('status') or 'completed') if isinstance(res, dict) else 'completed'
                if status == 'not_implemented':
                    self._notify(
                        f"⚠️ DSB Records ({forced_slot['slot_name']}): skipped (Thursday templates pending)."
                    )
                else:
                    imgs = int((res or {}).get('images_captured', 0) or 0) if isinstance(res, dict) else 0
                    rows = int((res or {}).get('rows_parsed', 0) or 0) if isinstance(res, dict) else 0
                    test_tag = '[TEST] ' if forced_slot.get('is_test') else ''
                    self._notify(
                        f"✅ {test_tag}DSB Records ({forced_slot['slot_name']}) complete: {rows} rows ({imgs} page(s))."
                    )
                return
            if name == 'rally':
                _, idle_squads = self._eligible_rally_check()
                returning_squads = self._get_returning_squads()
                try:
                    result = task.run(
                        available_squads=idle_squads,
                        returning_squads=returning_squads,
                    )
                except TypeError:
                    try:
                        result = task.run(available_squads=idle_squads)
                    except TypeError:
                        result = task.run()
            elif name == 'gather':
                with self._config_lock:
                    gather_squads = list(self._gather_squads)
                _, gather_tiers = self._get_preemptable_squad_tiers(
                    GatherKind.NORMAL, allowed_squads=gather_squads
                )
                ret_gather = gather_tiers[0] if gather_tiers else []
                try:
                    result = task.run(returning_squads=ret_gather)
                except TypeError:
                    result = task.run()
            elif name == 'alliance_gather':
                with self._config_lock:
                    adig_squads = list(self._alliance_gather_squads)
                _, adig_tiers = self._get_preemptable_squad_tiers(
                    GatherKind.ALLIANCE_GATHER, allowed_squads=adig_squads
                )
                try:
                    result = task.run(preempt_tiers=adig_tiers)
                except TypeError:
                    result = task.run()
            elif name == 'dig':
                idle_dig, dig_tiers = self._get_preemptable_squad_tiers(GatherKind.DIG)
                try:
                    result = task.run(
                        has_idle_squad=bool(idle_dig),
                        preempt_tiers=dig_tiers,
                    )
                except TypeError:
                    result = task.run()
            else:
                result = task.run()
            if getattr(task, 'logout_detected', False):
                logout_scr = getattr(task, 'logout_screen', None)
                task.logout_detected = False
                task.logout_screen = None
                self._handle_logout_detected(logout_scr, force_hard_stop=True)
                return
            if result:
                if name == 'help':
                    self.stats.record_help()
                elif name == 'dig':
                    self.stats.record_dig()
                    dispatched = getattr(task, 'dispatched_squad', None)
                    with self._squad_lock:
                        if dispatched in self.squad_states:
                            self.squad_states[dispatched] = TeamState.DIGGING
                            self.squad_gather_kinds[dispatched] = GatherKind.DIG
                            self.squad_status_details[dispatched] = ''
                            self._squad_ocr_checked_at[dispatched] = time.monotonic()
                            self._squad_miss_counts[dispatched] = 0
                            self._squad_state_epoch[dispatched] = self._squad_state_epoch.get(dispatched, 0) + 1
                        self.team_state = self.squad_states[1]
                elif name == 'lucky_gift':
                    self.stats.record_lucky_gift()
                elif name == 'congratulations':
                    self.stats.record_congratulations()
                elif name == 'donate':
                    self.stats.record_donate(getattr(task, 'last_donated_count', 0))
                elif name == 'gather':
                    self.stats.record_gather()
                    dispatched = getattr(task, 'dispatched_squad', None)
                    with self._squad_lock:
                        if dispatched in self.squad_states:
                            self.squad_states[dispatched] = TeamState.MOVING
                            self.squad_gather_kinds[dispatched] = GatherKind.NORMAL
                            self.squad_status_details[dispatched] = ''
                            self._squad_ocr_checked_at[dispatched] = time.monotonic()
                            self._squad_miss_counts[dispatched] = 0
                            self._squad_state_epoch[dispatched] = self._squad_state_epoch.get(dispatched, 0) + 1
                        self.team_state = self.squad_states[1]
                elif name == 'alliance_gather':
                    self.stats.record_alliance_gather()
                    dispatched = getattr(task, 'dispatched_squad', None)
                    with self._squad_lock:
                        if dispatched in self.squad_states:
                            self.squad_states[dispatched] = TeamState.MOVING
                            self.squad_gather_kinds[dispatched] = GatherKind.ALLIANCE_GATHER
                            self.squad_status_details[dispatched] = ''
                            self._squad_ocr_checked_at[dispatched] = time.monotonic()
                            self._squad_miss_counts[dispatched] = 0
                            self._squad_state_epoch[dispatched] = self._squad_state_epoch.get(dispatched, 0) + 1
                        self.team_state = self.squad_states[1]
                elif name == 'rally':
                    dispatched = getattr(task, 'dispatched_squad', None) or 1
                    with self._squad_lock:
                        if dispatched in self.squad_states:
                            self.squad_states[dispatched] = TeamState.RALLYING
                            self.squad_gather_kinds[dispatched] = None
                            self.squad_status_details[dispatched] = ''
                            self._squad_ocr_checked_at[dispatched] = time.monotonic()
                            self._squad_miss_counts[dispatched] = 0
                            self._squad_state_epoch[dispatched] = self._squad_state_epoch.get(dispatched, 0) + 1
                        self.team_state = self.squad_states[1]
                    joined_type = getattr(task, 'last_joined_type', None)
                    if joined_type is None and isinstance(result, (tuple, list)) and result:
                        joined_type = result[0]
                    self.stats.record_rally(joined_type)
                    self._on_rally_joined_for_daily_dw(joined_type, getattr(task, 'last_join_info', None))
                self._record_task(name, task)
                self._notify_capture(name, task)
                if name == 'learn_squads':
                    self._notify(self.format_squads(refresh=True))
                    preview = self.build_squad_preview()
                    if preview is not None:
                        self._image_notify('squads', preview)
            icon = '✅' if result else '❌'
            self._notify(f"{icon} Task '{name}' {'succeeded.' if result else 'failed.'}")
        except TaskKilled:
            self._notify(f"🗡️ Task '{name}' killed.")
        except Exception as e:
            print(traceback.format_exc())
            self._notify(f"❌ Task '{name}' error: {e}")
        finally:
            self.current_task = None
            if getattr(task, 'logout_detected', False):
                logout_scr = getattr(task, 'logout_screen', None)
                task.logout_detected = False
                task.logout_screen = None
                if not self._logout_locked:
                    self._handle_logout_detected(logout_scr, force_hard_stop=True)
            if name in ('shield', 'dsb_records'):
                self._reset_frozen_watchdog()

    def _record_task(self, name: str, task):
        """Append a completion record to the activity log."""
        if name == 'help':
            self.logger.log_help()
        elif name == 'dig':
            self.logger.log_dig(getattr(task, 'last_capture_id', None))
        elif name == 'lucky_gift':
            self.logger.log_lucky_gift(getattr(task, 'last_capture_id', None))
        elif name == 'rally':
            self.logger.log_rally(getattr(task, 'last_join_info', None))
        elif name == 'congratulations':
            self.logger.log_congratulations(getattr(task, 'last_capture_id', None))
        elif name == 'gather':
            self.logger.log_gather(getattr(task, 'last_gather_info', None))
        elif name == 'alliance_gather':
            self.logger.log_alliance_gather(getattr(task, 'last_gather_info', None))
        elif name == 'donate':
            self.logger.log_donate(getattr(task, 'last_donate_info', None))
        elif name == 'launch':
            # Only record when the game was actually started, not every
            # cycle's "already running" check.
            if getattr(task, 'just_launched', False):
                self.logger.log_launch()

    def _notify_capture(self, name: str, task):
        """Send the task's reward capture to the user (photo notifier)."""
        capture = getattr(task, 'last_capture_id', None)
        if not capture or not self._photo_notifier:
            return
        try:
            self._photo_notifier(name, capture)
        except Exception as e:
            print(f"[-] Photo notifier error: {e}")

    def _game_cycle(self):
        self.kill_event.clear()
        self.current_task = 'auto cycle'
        try:
            self._cycle_tasks()
            self._consecutive_errors = 0
        except TaskKilled:
            self._consecutive_errors = 0
            self._notify('🗡️ Running task killed.')
        except Exception as e:
            print(traceback.format_exc())
            self._consecutive_errors += 1
            self._notify(f'Caught error: {e}')
            if self._consecutive_errors >= self.MAX_CONSECUTIVE_ERRORS:
                self.stop_event.set()
                self._notify(
                    f'⚠️ {self._consecutive_errors} consecutive cycle errors — auto loop stopped. Send /start to resume.'
                )
            else:
                self._sleep(min(2.0 * self._consecutive_errors, 10.0))
        finally:
            self.current_task = None

    def _read_sidebar_cached(self, screen, pos, frame_cache=None):
        """Read sidebar status/remaining, reusing per-frame OCR result when cached."""
        if frame_cache is not None and pos is not None:
            key = (int(pos[0]), int(pos[1]))
            if key in frame_cache.sidebar_ocr:
                return frame_cache.sidebar_ocr[key]
            res = read_sidebar_status_and_remaining(screen, pos, self.ocr_engine)
            frame_cache.sidebar_ocr[key] = res
            return res
        return read_sidebar_status_and_remaining(screen, pos, self.ocr_engine)

    def _classify_sidebar_state(self, screen, sid: int, pos, _frame_cache=None) -> Tuple[TeamState, str]:
        """Classify a busy squad's live sidebar status via OCR, with safe fallback."""
        fallback = TeamState.RALLYING if sid == 1 else TeamState.MOVING
        try:
            status_text, rem_sec = self._read_sidebar_cached(screen, pos, _frame_cache)
        except Exception as e:
            print(f"[-] Squad {sid} sidebar OCR classify error: {e}")
            return fallback, ''

        clean_text = ' '.join(str(status_text or '').split())
        detail = clean_text
        if rem_sec is not None:
            total = max(0, int(rem_sec))
            h, rem = divmod(total, 3600)
            m, s = divmod(rem, 60)
            hms = f'{h:02d}:{m:02d}:{s:02d}'
            if not clean_text:
                detail = hms
            elif not re.search(r'\d{1,2}\s*:\s*\d{2}\s*:\s*\d{2}', clean_text):
                detail = f'{clean_text} {hms}'

        lower = clean_text.lower()
        gather_kws = tuple(GATHERING_STATUS_KEYWORDS) + ('採集', '采集', '采矿', '採礦', 'gather')
        if any(kw.lower() in lower for kw in gather_kws):
            return TeamState.GATHERING, detail
        if any(kw in lower for kw in ('挖掘', '挖寶', '挖宝', 'dig')):
            return TeamState.DIGGING, detail
        if any(kw in lower for kw in ('集結', '集结', '準備', '准备', 'rally')):
            return TeamState.RALLYING, detail
        if any(kw in lower for kw in ('返回', '回城', 'return')):
            return TeamState.RETURNING, detail
        if any(kw in lower for kw in ('行軍', '行军', 'march')):
            return TeamState.MOVING, detail
        if clean_text:
            return TeamState.BUSY, detail
        return fallback, detail

    def _detect_dead_squads(self, screen, unmatched_sids, templates, sidebar_roi) -> dict:
        """Detect dead/skull-overlaid squads on the World Map sidebar and identify
        which unmatched squad each skull belongs to via masked outer-portrait NCC."""
        if not unmatched_sids or screen is None or not hasattr(self.matcher, 'find_all_masked'):
            return {}

        skull_path = os.path.join(ASSETS_DIR, 'squad_dead_skull.png')
        try:
            skull_hits = self.matcher.find_all_masked(
                screen,
                skull_path,
                threshold=self.SQUAD_DEAD_SKULL_THRESHOLD,
                scan_area=sidebar_roi,
            )
        except Exception as e:
            print(f"[-] Dead squad skull detection error: {e}")
            return {}
        if not skull_hits:
            return {}

        loaded = TemplateMatcher._load_masked_template(skull_path)
        if loaded is None:
            return {}
        skull_gray, skull_mask = loaded
        s_h, s_w = skull_gray.shape[:2]
        visible_mask = cv2.erode(
            np.where(skull_mask == 0, np.uint8(255), np.uint8(0)),
            np.ones((3, 3), np.uint8),
            iterations=1,
        )

        # Build candidate templates for unmatched squads
        cand_templates = {}
        for sid in unmatched_sids:
            tmpl = templates.get(sid)
            if tmpl is None and sid == 1:
                tmpl = TemplateMatcher._load_template(
                    os.path.join(ASSETS_DIR, 'quad_leader.png'), grayscale=True
                )
            if tmpl is not None:
                cand_templates[sid] = tmpl

        if not cand_templates:
            return {}

        img_h, img_w = screen.shape[:2]
        scored_pairs = []
        for hit_idx, (cx, cy, lx, ly, _skull_score) in enumerate(skull_hits):
            if ly < 0 or lx < 0 or ly + s_h > img_h or lx + s_w > img_w:
                continue
            portrait = screen[ly:ly + s_h, lx:lx + s_w]
            for sid, tmpl in cand_templates.items():
                score = TemplateMatcher.match_masked_portrait(portrait, tmpl, visible_mask)
                if score >= self.SQUAD_DEAD_PORTRAIT_THRESHOLD:
                    scored_pairs.append((score, sid, hit_idx, (cx, cy)))

        scored_pairs.sort(key=lambda item: item[0], reverse=True)
        assigned: dict = {}
        used_hits = set()
        for _score, sid, hit_idx, pos in scored_pairs:
            if sid in assigned or hit_idx in used_hits:
                continue
            assigned[sid] = pos
            used_hits.add(hit_idx)
        return assigned

    def _update_squad_state(self, screen, force_ocr: bool = False, _frame_cache=None):
        sidebar_roi = self.SQUAD_SCAN_AREA
        match_screen = _frame_cache.match_image(self.matcher) if _frame_cache is not None else screen
        use_cached_classify = (
            _frame_cache is not None
            and getattr(self._classify_sidebar_state, '__func__', None) is BotEngine._classify_sidebar_state
        )
        with self._squad_scan_lock:
            now_mono = time.monotonic()
            with self._config_lock:
                templates = dict(self._squad_templates)
            with self._squad_lock:
                snap_states = dict(self.squad_states)
                snap_details = dict(self.squad_status_details)
                snap_ocr_checked = dict(self._squad_ocr_checked_at)
                snap_miss_counts = dict(self._squad_miss_counts)
                snap_epoch = dict(self._squad_state_epoch)

            alive_hits = {}
            unmatched_sids = []
            for sid in self.SQUAD_IDS:
                tmpl = templates.get(sid)
                if tmpl is not None and hasattr(self.matcher, 'find_template_img'):
                    pos = self.matcher.find_template_img(
                        match_screen, tmpl, threshold=0.80, scan_area=sidebar_roi
                    )
                elif sid == 1:
                    pos = self.matcher.find_template(
                        match_screen, os.path.join(ASSETS_DIR, 'quad_leader.png'), scan_area=sidebar_roi
                    )
                else:
                    pos = None
                alive_hits[sid] = pos
                if pos is None:
                    unmatched_sids.append(sid)

            dead_hits = (
                self._detect_dead_squads(match_screen, unmatched_sids, templates, sidebar_roi)
                if unmatched_sids else {}
            )

            updates = {}
            for sid in self.SQUAD_IDS:
                prev = snap_states.get(sid, TeamState.IDLE)
                detail = snap_details.get(sid, '')
                ocr_checked_at = snap_ocr_checked.get(sid, 0.0)
                miss_count = snap_miss_counts.get(sid, 0)

                if sid in dead_hits:
                    pos = dead_hits[sid]
                    miss_count = 0
                    age = now_mono - ocr_checked_at
                    need_ocr = (
                        force_ocr
                        or prev is not TeamState.DEAD
                        or age >= self.SQUAD_MOVING_RECHECK_SECONDS
                    )
                    if need_ocr:
                        if use_cached_classify:
                            _, detail = self._classify_sidebar_state(
                                screen, sid, pos, _frame_cache=_frame_cache
                            )
                        else:
                            _, detail = self._classify_sidebar_state(screen, sid, pos)
                        ocr_checked_at = now_mono
                    new_state = TeamState.DEAD
                else:
                    pos = alive_hits[sid]
                    if pos is None:
                        if prev is TeamState.IDLE:
                            new_state = TeamState.IDLE
                            miss_count = 0
                            detail = ''
                            ocr_checked_at = 0.0
                        else:
                            misses = miss_count + 1
                            miss_count = misses
                            if misses >= self.SQUAD_IDLE_MISS_THRESHOLD:
                                new_state = TeamState.IDLE
                                miss_count = 0
                                detail = ''
                                ocr_checked_at = 0.0
                            else:
                                new_state = prev
                    else:
                        miss_count = 0
                        age = now_mono - ocr_checked_at
                        need_ocr = (
                            force_ocr
                            or prev in (TeamState.IDLE, TeamState.DEAD)
                            or (
                                prev in (
                                    TeamState.MOVING,
                                    TeamState.RALLYING,
                                    TeamState.DIGGING,
                                    TeamState.BUSY,
                                )
                                and age >= self.SQUAD_MOVING_RECHECK_SECONDS
                            )
                            or (
                                prev is TeamState.GATHERING
                                and age >= self.SQUAD_GATHERING_RECHECK_SECONDS
                            )
                        )
                        if need_ocr:
                            if use_cached_classify:
                                new_state, detail = self._classify_sidebar_state(
                                    screen, sid, pos, _frame_cache=_frame_cache
                                )
                            else:
                                new_state, detail = self._classify_sidebar_state(screen, sid, pos)
                            ocr_checked_at = now_mono
                        else:
                            new_state = prev

                updates[sid] = (prev, new_state, pos, detail, ocr_checked_at, miss_count)

            transitions = []
            with self._squad_lock:
                for sid in self.SQUAD_IDS:
                    if self._squad_state_epoch.get(sid, 0) != snap_epoch.get(sid, 0):
                        continue
                    prev, new_state, pos, detail, ocr_checked_at, miss_count = updates[sid]
                    self.squad_positions[sid] = pos
                    self.squad_states[sid] = new_state
                    if new_state is TeamState.DIGGING:
                        self.squad_gather_kinds[sid] = GatherKind.DIG
                    elif new_state is TeamState.GATHERING:
                        if self.squad_gather_kinds.get(sid) not in (
                            GatherKind.NORMAL, GatherKind.ALLIANCE_GATHER
                        ):
                            self.squad_gather_kinds[sid] = GatherKind.NORMAL
                    elif new_state is not TeamState.MOVING:
                        self.squad_gather_kinds[sid] = None
                    self.squad_status_details[sid] = detail
                    self._squad_ocr_checked_at[sid] = ocr_checked_at
                    self._squad_miss_counts[sid] = miss_count
                    self._squad_state_epoch[sid] = self._squad_state_epoch.get(sid, 0) + 1
                    if new_state is not prev:
                        transitions.append((sid, prev, new_state, detail, pos))
                self.team_state = self.squad_states[1]

            for sid, prev, new_state, detail, pos in transitions:
                detail_str = f" ({detail})" if detail else ''
                print(f"[*] Squad {sid} state: {prev.name} -> {new_state.name}{detail_str} (pos={pos})")

    def _check_logout(self, screen, check_ocr: bool = False) -> bool:
        """Invoke _detect_logout safely, tolerating 1-arg subclass overrides."""
        if not check_ocr:
            return self._detect_logout(screen)
        try:
            return self._detect_logout(screen, check_ocr=True)
        except TypeError:
            return self._detect_logout(screen)

    def _check_logout_and_center_ocr(self, screen):
        """Run logout check (template + center OCR) and return (is_logout, center_texts).

        When BotEngine._detect_logout is not overridden and logout_notification.png
        did not match, the center OCR texts from LOGOUT_OCR_SCAN_AREA are returned
        so an immediate same-frame maintenance check can reuse them without a second
        OCR pass. Never reuse across different frames."""
        if screen is None:
            return False, None
        if (
            type(self)._detect_logout is not BotEngine._detect_logout
            or getattr(self._detect_logout, '__func__', None) is not BotEngine._detect_logout
        ):
            return self._check_logout(screen, check_ocr=True), None
        pos = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'logout_notification.png'))
        if pos:
            print('[Engine] Detected logout state via logout_notification.png')
            return True, None
        try:
            texts = self.ocr_engine.extract_texts(screen, scan_area=self.LOGOUT_OCR_SCAN_AREA)
        except Exception as e:
            print(f"[-] Logout OCR guard error: {e}")
            return False, None
        text_list = list(texts or ())
        for text in text_list:
            lower = str(text).lower()
            for kw in self.LOGOUT_OCR_KEYWORDS:
                if kw.lower() in lower:
                    print(f"[Engine] Detected logout state via OCR keyword {kw!r} in {text!r}")
                    return True, None
        return False, text_list

    def _check_maintenance(self, screen, ocr_texts=None) -> bool:
        """Invoke _detect_maintenance, forwarding same-frame OCR texts when unoverridden."""
        if (
            ocr_texts is not None
            and type(self)._detect_maintenance is BotEngine._detect_maintenance
            and getattr(self._detect_maintenance, '__func__', None) is BotEngine._detect_maintenance
        ):
            return self._detect_maintenance(screen, ocr_texts=ocr_texts)
        return self._detect_maintenance(screen)

    def _handle_logout_detected(self, screen=None, force_hard_stop: bool = False):
        """Hard-stop on steady-state logout (or forced during recovery); never tap/back/restart automatically."""
        self.stats.print_stats()
        if force_hard_stop or not self.is_fresh_start:
            self._logout_locked = True
            self.is_fresh_start = False
            self.stop_event.set()
            self._notify(
                '⚠️ Logout / other-device login detected — auto loop hard-stopped '
                '(recovery disabled). Send /start to resume.'
            )
            self._image_notify('logout', screen)
        else:
            self.driver.tap(450, 900)
            self._notify('⚠️ Logout detected — restarting game.')
            self.is_fresh_start = False

    def _is_on_launcher(self, launch_task, screen) -> bool:
        if hasattr(launch_task, 'is_on_launcher'):
            try:
                return bool(launch_task.is_on_launcher(screen))
            except Exception:
                pass
        for asset in ('game_app_large.png', 'game_app_small.png'):
            if self.matcher.find_template(screen, os.path.join(ASSETS_DIR, asset), threshold=0.8):
                return True
        return False

    def _is_black_frame(self, screen) -> bool:
        """Detect genuinely all-black/blank frames without false-triggering on
        dark gameplay or synthetic canvases containing bright UI icons."""
        if screen is None or getattr(screen, 'size', 0) == 0:
            return False
        return (
            float(screen.mean()) < self.BLACK_FRAME_MEAN_THRESHOLD
            and float(screen.max()) <= self.BLACK_FRAME_MAX_THRESHOLD
        )

    @staticmethod
    def _make_frame_thumb(screen):
        if screen is None or getattr(screen, 'size', 0) == 0:
            return None
        if screen.ndim == 3:
            if screen.shape[2] == 4:
                gray = cv2.cvtColor(screen, cv2.COLOR_BGRA2GRAY)
            elif screen.shape[2] == 3:
                gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
            else:
                gray = screen[:, :, 0]
        else:
            gray = screen
        return cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)

    def _reset_frozen_watchdog(self):
        now = time.monotonic()
        self._last_frame_thumb = None
        self._last_frame_change_ts = now
        self._last_liveness_ts = now
        self._frozen_recovery_active = False

    def _update_frozen_watchdog(self, screen) -> bool:
        thumb = self._make_frame_thumb(screen)
        if thumb is None:
            return False
        now = time.monotonic()
        if self._last_frame_thumb is None or thumb.shape != self._last_frame_thumb.shape:
            self._last_frame_thumb = thumb
            self._last_frame_change_ts = now
            return False
        diff = float(np.mean(np.abs(thumb.astype(np.int16) - self._last_frame_thumb.astype(np.int16))))
        if diff >= 1.0:
            self._last_frame_thumb = thumb
            self._last_frame_change_ts = now
            return False
        return (
            self._frozen_screen_timeout > 0
            and (now - self._last_frame_change_ts) >= self._frozen_screen_timeout
        )

    def _handle_stuck_recovery(self, screen):
        """Escalating stuck recovery with mandatory double-guard logout checks."""
        if self._logout_locked:
            self.stop_event.set()
            return

        mode = self.recover_mode
        if mode == 'off':
            self.stats.print_stats()
            self.stop_event.set()
            self._notify('⚠️ Stuck state detected and recovery failed — auto loop stopped. Send /start to resume.')
            return

        # Step 0 (Mandatory Double-Guard): never recover if logout/other-device dialog is visible.
        if self._check_logout(screen, check_ocr=True):
            self._handle_logout_detected(screen, force_hard_stop=True)
            return

        self.is_fresh_start = False
        self._consecutive_stuck += 1
        attempt = self._consecutive_stuck

        if attempt == 1:
            print('[Engine] Stuck state attempt 1: waiting 3.0s for transient UI/loading...')
            self._sleep(3.0)
            return

        if 2 <= attempt <= 1 + self.MAX_STUCK_BACK_ATTEMPTS:
            fresh = self.driver.screenshot()
            check_frame = fresh if fresh is not None else screen
            is_logout, center_texts = self._check_logout_and_center_ocr(check_frame)
            if is_logout:
                self._handle_logout_detected(check_frame, force_hard_stop=True)
                return
            if self._check_maintenance(check_frame, ocr_texts=center_texts):
                self._handle_maintenance_retry(check_frame)
                return
            if attempt == 2:
                self._notify('⚠️ Stuck state detected — attempting recovery (press_back)...')
                self._image_notify('stuck', check_frame)
            print(f"[Engine] Stuck recovery attempt {attempt}/{1 + self.MAX_STUCK_BACK_ATTEMPTS}: press_back()")
            self.driver.press_back()
            self._sleep(2.0)
            return

        # Back attempts exhausted
        if mode == 'safe':
            self.stats.print_stats()
            self.stop_event.set()
            self._notify(
                "⚠️ Stuck recovery (press_back) exhausted in 'safe' mode — auto loop stopped. "
                "Send /start or /recover full."
            )
            self._image_notify('stuck', screen)
            return

        # mode == 'full': one final logout double-guard before app restart
        fresh = self.driver.screenshot()
        check_frame = fresh if fresh is not None else screen
        is_logout, center_texts = self._check_logout_and_center_ocr(check_frame)
        if is_logout:
            self._handle_logout_detected(check_frame, force_hard_stop=True)
            return

        if self._check_maintenance(check_frame, ocr_texts=center_texts):
            self._handle_maintenance_retry(check_frame)
            return

        now = time.time()
        with self._config_lock:
            self._restart_timestamps = [ts for ts in self._restart_timestamps if now - ts < 3600.0]
            recent_count = len(self._restart_timestamps)
            pkg = self._game_package

        if recent_count >= self.MAX_RESTARTS_PER_HOUR or not pkg or not hasattr(self.driver, 'restart_app'):
            self.stats.print_stats()
            self.stop_event.set()
            self._notify(
                f"⚠️ Restart limit reached ({self.MAX_RESTARTS_PER_HOUR}/hr) or unavailable — "
                "auto loop stopped. Send /start to resume."
            )
            self._image_notify('stuck', check_frame)
            return

        with self._config_lock:
            self._restart_timestamps.append(now)
            recent_count = len(self._restart_timestamps)

        self._notify(
            f"🔄 Recovering: restarting {pkg} ({recent_count}/{self.MAX_RESTARTS_PER_HOUR} this hour)..."
        )
        self._image_notify('stuck_restart', check_frame)
        self.driver.restart_app(pkg)

        launch_task = GameLaunchTask(self.driver)
        if hasattr(launch_task, 'set_kill_event'):
            launch_task.set_kill_event(self.kill_event)
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline and not (
            self.exit_event.is_set() or self.stop_event.is_set() or self.pause_event.is_set()
        ):
            if self.kill_event.is_set():
                raise TaskKilled('task killed during restart wait')
            wait_s = min(5.0, max(0.0, deadline - time.monotonic()))
            if wait_s > 0:
                self._sleep(wait_s)
            if self.exit_event.is_set() or self.stop_event.is_set() or self.pause_event.is_set():
                return
            if self.kill_event.is_set():
                raise TaskKilled('task killed during restart wait')
            frame = self.driver.screenshot()
            if frame is None:
                continue
            if self._check_logout(frame, check_ocr=True):
                self._handle_logout_detected(frame, force_hard_stop=True)
                return
            if hasattr(launch_task, '_is_game_ready') and launch_task._is_game_ready(frame):
                self._consecutive_stuck = 0
                self._consecutive_black_frames = 0
                self._reset_frozen_watchdog()
                self.is_fresh_start = False
                self._notify('✅ Game restarted and recovered — resuming auto loop.')
                return

        self._consecutive_stuck = 0
        self._frozen_recovery_active = False
        print('[Engine] Restart boot wait timed out after 90s; next cycle will re-evaluate.')

    def _run_monday_gather_check(self, screen, _frame_cache=None) -> Tuple[bool, bool]:
        """Weekly repeating Monday Gather scheduler.

        Returns (acted, suppress_normal_gather):
        - 'phase1_prep'    (Sun 23:00 -> Mon 11:00): reassigns Squads 2/3/4 finishing < Mon 11:00;
                           returns (True, True) on dispatch, else (False, False) so normal gather
                           can still dispatch IDLE squads instead of leaving them empty.
        - 'tuesday_recall' (Tue 10:55 -> Tue 10:59): always suppresses normal gather;
                           recalls any Squad 2/3/4 showing '採集中'/'采集中' (deferred to
                           daily_recall when daily_gather_recall is also enabled).
        - 'waiting'        (Mon 11:00 -> Tue 10:55, Tue 11:00 -> Sun 23:00):
                           emits one-time Phase 1 end notice per week and allows normal gather.
        """
        with self._config_lock:
            enabled = self._monday_gather_enabled
            gather_levels = list(self._gather_levels)

        if not enabled:
            return (False, False)

        now = self._now_fn()
        phase, ref_dt = self._get_monday_gather_phase(now)

        if phase == 'phase1_prep':
            target_dt = ref_dt
            week_key = target_dt.date().isoformat()
            if week_key != self._monday_gather_active_week_key:
                self._monday_gather_active_week_key = week_key
                self._monday_gather_all_done_notified = False
                self._monday_gather_cooldown_until = 0.0

            if time.monotonic() < self._monday_gather_cooldown_until:
                return (False, False)

            if _frame_cache is not None:
                on_world_map = (
                    _frame_cache.find_template(
                        self.matcher,
                        'search_btn.png',
                        threshold=0.80,
                        scan_area=(0, 1180, 130, 1310),
                    )
                    is not None
                )
            else:
                on_world_map = (
                    self.matcher.find_template(
                        screen,
                        os.path.join(ASSETS_DIR, 'search_btn.png'),
                        threshold=0.80,
                        scan_area=(0, 1180, 130, 1310),
                    )
                    is not None
                )
            if not on_world_map:
                return (False, False)

            needs_reassign = []
            has_non_gathering_busy = False
            has_unreadable = False
            with self._squad_lock:
                positions_snap = dict(self.squad_positions)
            for sid in self.MONDAY_GATHER_SQUADS:
                pos = positions_snap.get(sid)
                if pos is None:
                    needs_reassign.append(sid)
                    continue
                status_txt, rem_sec = self._read_sidebar_cached(screen, pos, _frame_cache)
                is_gathering = any(kw in status_txt for kw in GATHERING_STATUS_KEYWORDS)
                if not is_gathering:
                    print(
                        f"[MondayGather] Squad {sid} is busy ({status_txt!r}, not gathering) "
                        "— skipping without interrupting"
                    )
                    has_non_gathering_busy = True
                    continue
                if rem_sec is None:
                    print(f"[MondayGather] Could not read remaining time for Squad {sid} — skipping")
                    has_unreadable = True
                    continue
                est_finish = self._now_fn() + timedelta(seconds=rem_sec)
                print(
                    f"[MondayGather] Squad {sid} rem={rem_sec}s -> "
                    f"est {est_finish:%H:%M} vs target {target_dt:%H:%M}"
                )
                if est_finish < target_dt:
                    needs_reassign.append(sid)

            if not needs_reassign:
                if has_non_gathering_busy or has_unreadable:
                    self._monday_gather_cooldown_until = (
                        time.monotonic() + self.MONDAY_GATHER_WAIT_BUSY_COOLDOWN
                    )
                else:
                    self._monday_gather_cooldown_until = (
                        time.monotonic() + self.MONDAY_GATHER_RETRY_COOLDOWN
                    )
                    if not self._monday_gather_all_done_notified:
                        self._monday_gather_all_done_notified = True
                        self._notify(f"✅ Monday Gather: Squads 2/3/4 all finish after {target_dt:%H:%M}!")
                return (False, False)

            target_sid = needs_reassign[0]
            self._monday_gather_all_done_notified = False
            print(f"[Engine] Triggering MondayGatherTask for Squad {target_sid} (target > {target_dt:%Y-%m-%d %H:%M})")
            self._reset_frozen_watchdog()
            task = MondayGatherTask(
                self.driver,
                target_squad=target_sid,
                target_dt=target_dt,
                gather_levels=gather_levels,
                on_avatar_learned=self.set_squad_template,
                now_fn=self._now_fn,
            )
            self._wire_task_notifiers(task)
            if _frame_cache is not None:
                _frame_cache.clear()
            if task.run():
                self._consecutive_stuck = 0
                self.stats.record_gather()
                with self._squad_lock:
                    if target_sid in self.squad_states:
                        self.squad_states[target_sid] = TeamState.MOVING
                        self.squad_gather_kinds[target_sid] = GatherKind.NORMAL
                        self.squad_status_details[target_sid] = ''
                        self._squad_ocr_checked_at[target_sid] = time.monotonic()
                        self._squad_miss_counts[target_sid] = 0
                        self._squad_state_epoch[target_sid] = self._squad_state_epoch.get(target_sid, 0) + 1
                self._record_task('gather', task)
                self._monday_gather_cooldown_until = time.monotonic() + self.GATHER_SUCCESS_COOLDOWN
                self._reset_frozen_watchdog()
                return (True, True)
            self._monday_gather_cooldown_until = time.monotonic() + self.MONDAY_GATHER_RETRY_COOLDOWN
            print(
                f"[MondayGather] No gold mine finishing after {target_dt:%H:%M} "
                f"for Squad {target_sid} — retrying in 15 min"
            )
            self._reset_frozen_watchdog()
            return (False, False)

        if phase == 'tuesday_recall':
            # When daily_gather_recall is also enabled, let daily_recall (10:55–11:29, all squads 1–4)
            # handle Tuesday's recall alone so only one recall flow runs.
            with self._config_lock:
                defer_to_daily_recall = bool(self._daily_gather_recall)
            if defer_to_daily_recall:
                return (False, False)

            if time.monotonic() < self._tuesday_recall_cooldown_until:
                return (False, True)

            if _frame_cache is not None:
                on_world_map = (
                    _frame_cache.find_template(
                        self.matcher,
                        'search_btn.png',
                        threshold=0.80,
                        scan_area=(0, 1180, 130, 1310),
                    )
                    is not None
                )
            else:
                on_world_map = (
                    self.matcher.find_template(
                        screen,
                        os.path.join(ASSETS_DIR, 'search_btn.png'),
                        threshold=0.80,
                        scan_area=(0, 1180, 130, 1310),
                    )
                    is not None
                )
            if not on_world_map:
                return (False, True)

            with self._squad_lock:
                positions_snap = dict(self.squad_positions)
            for sid in self.MONDAY_GATHER_SQUADS:
                pos = positions_snap.get(sid)
                if pos is None:
                    continue
                status_txt, rem_sec = self._read_sidebar_cached(screen, pos, _frame_cache)
                if any(kw in status_txt for kw in GATHERING_STATUS_KEYWORDS):
                    if rem_sec is not None and rem_sec < RECALL_MIN_REMAINING_SECONDS:
                        print(
                            f"[Engine] Tuesday recall: Squad {sid} remaining {rem_sec}s "
                            f"(< {RECALL_MIN_REMAINING_SECONDS}s) — skipping recall"
                        )
                        continue
                    print(f"[Engine] Tuesday recall: recalling gathering Squad {sid} at {pos}")
                    self._reset_frozen_watchdog()
                    with self._config_lock:
                        avatar_tmpl = self._squad_templates.get(sid)
                    try:
                        task = RecallGatheringSquadTask(
                            self.driver, sid, pos, screen=screen, avatar_template=avatar_tmpl,
                            reason='Tue pre-11:00',
                        )
                    except TypeError:
                        try:
                            task = RecallGatheringSquadTask(
                                self.driver, sid, pos, screen=screen, avatar_template=avatar_tmpl
                            )
                        except TypeError:
                            task = RecallGatheringSquadTask(self.driver, sid, pos, screen=screen)
                    self._wire_task_notifiers(task)
                    if _frame_cache is not None:
                        _frame_cache.clear()
                    if task.run():
                        self._consecutive_stuck = 0
                        with self._squad_lock:
                            if sid in self.squad_states:
                                self.squad_states[sid] = TeamState.RETURNING
                                self.squad_status_details[sid] = ''
                                self._squad_ocr_checked_at[sid] = time.monotonic()
                                self._squad_miss_counts[sid] = 0
                                self._squad_state_epoch[sid] = self._squad_state_epoch.get(sid, 0) + 1
                            if sid == 1:
                                self.team_state = TeamState.RETURNING
                    self._reset_frozen_watchdog()
                    return (True, True)

            self._tuesday_recall_cooldown_until = time.monotonic() + self.TUESDAY_RECALL_DONE_COOLDOWN
            today_key = now.date().isoformat()
            if self._tuesday_recall_done_date != today_key:
                self._tuesday_recall_done_date = today_key
                self._notify('✅ Monday Gather (Tue recall): All gathering Squads 2/3/4 recalled before 11:00!')
            return (False, True)

        # phase == 'waiting'
        if (
            self._monday_gather_active_week_key is not None
            and self._monday_gather_ended_week_key != self._monday_gather_active_week_key
        ):
            self._monday_gather_ended_week_key = self._monday_gather_active_week_key
            self._notify('⏰ Monday Gather Phase 1 ended (Mon 11:00) — normal gathering resumed until Tue 10:55 recall.')
        return (False, False)

    def _is_daily_recall_active_locked(self, now: datetime) -> bool:
        """Return True when daily gather recall is actively pausing gathering.
        Caller must hold self._config_lock."""
        if 'gather' not in self.enabled_tasks:
            return False
        today_key = now.date().isoformat()
        if self._daily_recall_resumed_date == today_key:
            return False
        is_mon_mg = bool(self._monday_gather_enabled and now.weekday() == 0)
        if is_mon_mg:
            if not (self._daily_gather_recall or self._daily_dw_enabled or self._daily_de_enabled):
                return False
            return self._is_daily_dw_window(now)
        if not self._daily_gather_recall:
            return False
        return self._is_daily_recall_window(now)

    def _alliance_gather_daily_pause_reason_locked(self, now: datetime) -> Optional[str]:
        """Return pause reason ('daily_dw' or 'daily_recall') if alliance_gather should be
        temporarily disabled right now, or None otherwise. Caller must hold self._config_lock."""
        today_key = now.date().isoformat()
        if self._daily_dw_active_date == today_key and self._is_daily_dw_window(now):
            return 'daily_dw'
        if self._is_daily_recall_active_locked(now):
            return 'daily_recall'
        if (
            'gather' in self.enabled_tasks
            and self._monday_gather_enabled
            and not self._daily_gather_recall
            and self._get_monday_gather_phase(now)[0] == 'tuesday_recall'
        ):
            return 'daily_recall'
        return None

    def _pause_alliance_gather_if_needed_locked(self, reason: str, today_key: str) -> bool:
        """Temporarily disable alliance_gather for daily recall / daily DW.
        Caller must hold self._config_lock. Returns True if newly disabled."""
        if self._alliance_gather_restore_needed:
            self._alliance_gather_paused_reason = reason
            return False
        if (
            'alliance_gather' in self.enabled_tasks
            and self._alliance_gather_override_date != today_key
        ):
            self.enabled_tasks.discard('alliance_gather')
            self._alliance_gather_restore_needed = True
            self._alliance_gather_paused_reason = reason
            return True
        return False

    def _restore_alliance_gather_if_unpaused_locked(self, now: Optional[datetime] = None) -> bool:
        """Restore alliance_gather if it was temporarily disabled for daily recall/DW and
        neither pause condition is active anymore. Caller must hold self._config_lock.
        Returns True if alliance_gather was restored."""
        if not self._alliance_gather_restore_needed:
            return False
        cur = now if now is not None else self._now_fn()
        reason = self._alliance_gather_daily_pause_reason_locked(cur)
        if reason is not None:
            self._alliance_gather_paused_reason = reason
            return False
        self._alliance_gather_restore_needed = False
        self._alliance_gather_paused_reason = None
        self.enabled_tasks.add('alliance_gather')
        self._alliance_gather_cooldown_until = 0.0
        return True

    def _sync_alliance_gather_daily_pause(self) -> None:
        """Temporarily disable alliance_gather during daily recall and daily DW,
        and restore the user's original setting once both have ended."""
        now = self._now_fn()
        today_key = now.date().isoformat()
        action = None
        notify_reason = None
        with self._config_lock:
            reason = self._alliance_gather_daily_pause_reason_locked(now)
            if reason is not None:
                if self._pause_alliance_gather_if_needed_locked(reason, today_key):
                    action = 'paused'
                    notify_reason = reason
            else:
                prev_reason = self._alliance_gather_paused_reason
                if self._restore_alliance_gather_if_unpaused_locked(now):
                    action = 'restored'
                    notify_reason = prev_reason
        if action is not None:
            self._save_settings()
        if action == 'paused':
            label = 'daily 11:00 auto-DW' if notify_reason == 'daily_dw' else 'daily gather recall'
            self._notify(f"⏸️ Temporarily disabled 'alliance_gather' during {label} (will restore when done).")
        elif action == 'restored':
            label = 'daily 11:00 auto-DW' if notify_reason == 'daily_dw' else 'daily gather recall'
            self._notify(f"⛏️ Restored 'alliance_gather' after {label} ended.")

    def _run_daily_recall_check(self, screen, _frame_cache=None) -> Tuple[bool, bool]:
        """Daily gather recall schedule.

        Returns (acted, suppress_gather):
          - Normal days (Tue–Sun, or Mon when monday_gather is OFF): during
            10:55–11:29 (unless resumed early via /enable gather or daily rally
            completion), recalls every gathering squad one per cycle and
            suppresses normal GatherGoldTask; auto-resumes at 11:30.
          - Mondays when monday_gather is ON: skips pre-11:00 recall (10:55–10:59)
            so Sun 23:00–Mon 11:00 gathering squads finish past 11:00; starting at
            Mon 11:00 (11:00–11:29), recalls all gathering squads and suppresses
            normal gather while waiting for all squads to become IDLE before
            opening DW/DE (or until 11:30 / /enable gather).
        """
        with self._config_lock:
            daily_recall_on = self._daily_gather_recall
            daily_dw_on = self._daily_dw_enabled
            daily_de_on = self._daily_de_enabled
            mg_on = self._monday_gather_enabled
            resumed_date = self._daily_recall_resumed_date

        now = self._now_fn()
        today_key = now.date().isoformat()
        is_mon_mg = bool(mg_on and now.weekday() == 0)

        if is_mon_mg:
            if not (daily_recall_on or daily_dw_on or daily_de_on):
                return (False, False)
            in_window = self._is_daily_dw_window(now)
            recall_reason = 'Mon post-11:00 recall'
            done_msg = (
                '↩️ Monday post-11:00 recall: All gathering squads recalled '
                '(waiting for all squads IDLE to start DW/DE).'
                if (daily_dw_on or daily_de_on) else
                '↩️ Monday post-11:00 recall: All gathering squads recalled '
                '(gather paused until 11:30 or /enable gather).'
            )
        else:
            if not daily_recall_on:
                return (False, False)
            in_window = self._is_daily_recall_window(now)
            recall_reason = 'daily 10:55 recall'
            done_msg = (
                '↩️ Daily 10:55 recall: All gathering squads recalled '
                '(gather paused until 11:30 or /enable gather).'
            )

        if in_window:
            if resumed_date == today_key:
                return (False, False)

            adig_paused_here = False
            with self._config_lock:
                adig_paused_here = self._pause_alliance_gather_if_needed_locked('daily_recall', today_key)
            if adig_paused_here:
                self._save_settings()
                self._notify("⏸️ Temporarily disabled 'alliance_gather' during daily gather recall (will restore when done).")

            self._daily_recall_paused_date = today_key
            if time.monotonic() < self._daily_recall_cooldown_until:
                return (False, True)

            if _frame_cache is not None:
                on_world_map = (
                    _frame_cache.find_template(
                        self.matcher,
                        'search_btn.png',
                        threshold=0.80,
                        scan_area=(0, 1180, 130, 1310),
                    )
                    is not None
                )
            else:
                on_world_map = (
                    self.matcher.find_template(
                        screen,
                        os.path.join(ASSETS_DIR, 'search_btn.png'),
                        threshold=0.80,
                        scan_area=(0, 1180, 130, 1310),
                    )
                    is not None
                )
            if not on_world_map:
                return (False, True)

            with self._squad_lock:
                positions_snap = dict(self.squad_positions)
            for sid in self.SQUAD_IDS:
                pos = positions_snap.get(sid)
                if pos is None:
                    continue
                status_txt, rem_sec = self._read_sidebar_cached(screen, pos, _frame_cache)
                if any(kw in status_txt for kw in GATHERING_STATUS_KEYWORDS):
                    if rem_sec is not None and rem_sec < RECALL_MIN_REMAINING_SECONDS:
                        print(
                            f"[Engine] {recall_reason}: Squad {sid} remaining {rem_sec}s "
                            f"(< {RECALL_MIN_REMAINING_SECONDS}s) — skipping recall"
                        )
                        continue
                    print(f"[Engine] {recall_reason}: recalling gathering Squad {sid} at {pos}")
                    self._reset_frozen_watchdog()
                    with self._config_lock:
                        avatar_tmpl = self._squad_templates.get(sid)
                    try:
                        task = RecallGatheringSquadTask(
                            self.driver, sid, pos, screen=screen, avatar_template=avatar_tmpl,
                            reason=recall_reason,
                        )
                    except TypeError:
                        try:
                            task = RecallGatheringSquadTask(
                                self.driver, sid, pos, screen=screen, avatar_template=avatar_tmpl
                            )
                        except TypeError:
                            task = RecallGatheringSquadTask(self.driver, sid, pos, screen=screen)
                    self._wire_task_notifiers(task)
                    if _frame_cache is not None:
                        _frame_cache.clear()
                    if task.run():
                        self._consecutive_stuck = 0
                        with self._squad_lock:
                            if sid in self.squad_states:
                                self.squad_states[sid] = TeamState.RETURNING
                                self.squad_status_details[sid] = ''
                                self._squad_ocr_checked_at[sid] = time.monotonic()
                                self._squad_miss_counts[sid] = 0
                                self._squad_state_epoch[sid] = self._squad_state_epoch.get(sid, 0) + 1
                            if sid == 1:
                                self.team_state = TeamState.RETURNING
                    self._reset_frozen_watchdog()
                    return (True, True)

            self._daily_recall_cooldown_until = time.monotonic() + self.DAILY_RECALL_DONE_COOLDOWN
            if self._daily_recall_done_date != today_key:
                self._daily_recall_done_date = today_key
                self._notify(done_msg)
            return (False, True)

        # Outside recall window: restore alliance_gather if paused by daily recall,
        # and emit one-time auto-resume notice once 11:30 arrives.
        adig_restored_here = False
        with self._config_lock:
            adig_restored_here = self._restore_alliance_gather_if_unpaused_locked(now)
        if adig_restored_here:
            self._save_settings()

        if (
            self._daily_recall_paused_date == today_key
            and self._daily_recall_resumed_date != today_key
            and self._daily_recall_auto_resumed_date != today_key
            and (now.hour > self.DAILY_RECALL_END_HOUR
                 or (now.hour == self.DAILY_RECALL_END_HOUR and now.minute >= self.DAILY_RECALL_END_MINUTE))
        ):
            self._daily_recall_auto_resumed_date = today_key
            msg = '⛏️ 11:30 — daily gather recall window ended, auto gather resumed.'
            if adig_restored_here:
                msg += " Restored 'alliance_gather'."
            self._notify(msg)
        elif adig_restored_here:
            self._notify("⛏️ Restored 'alliance_gather' after daily gather recall ended.")
        return (False, False)

    def _activate_daily_de_locked(self, today_key: str, restore_gather: bool) -> Tuple[str, int]:
        """Enable DE for today's daily auto-DE session. Caller must hold self._config_lock."""
        de_pref = next(
            (p for p in self._rally_preference if str(p.get('name', '')).strip().upper() == 'DE'),
            None,
        )
        if de_pref is None:
            de_pref = {
                'name': 'DE',
                'enabled': True,
                'level': copy.deepcopy(_DEFAULT_RALLY_LEVELS['DE']),
                'squads': list(DEFAULT_RALLY_SQUADS['DE']),
                'daily_auto': bool(self._daily_de_enabled),
                'daily_target': int(self._daily_de_target),
                'whitelist': [],
            }
            self._rally_preference.append(de_pref)
        else:
            de_pref['enabled'] = True
        if 'rally' in self._task_instances:
            self._task_instances['rally']._rally_preference = self._rally_preference
            self._task_instances['rally']._ds_name = self._rally_ds_name_override or self._account_ds_name_default
        self.enabled_tasks.add('rally')
        self.enabled_tasks.discard('gather')
        self._daily_de_triggered_date = today_key
        self._daily_de_active_date = today_key
        self._daily_de_restore_gather = bool(restore_gather)
        self._daily_de_joined_count = 0
        return self._format_rally_level(de_pref), int(self._daily_de_target)

    def _disable_de_for_daily_limit(self, today_de: int, target: int) -> bool:
        """Auto-disable manually enabled DE once today's (11:00–10:59) DE total reaches target,
        and switch to gather if no other rally sub-tasks remain enabled."""
        with self._config_lock:
            de_pref = next(
                (p for p in self._rally_preference if str(p.get('name', '')).strip().upper() == 'DE'),
                None,
            )
            if de_pref is None or not de_pref.get('enabled', False) or 'rally' not in self.enabled_tasks:
                return False
            de_pref['enabled'] = False
            self._daily_de_active_date = None
            self._daily_de_restore_gather = False
            self._daily_de_joined_count = 0
            other_rally_active = any(p.get('enabled', False) for p in self._rally_preference)
            resumed_gather = False
            if not other_rally_active:
                self.enabled_tasks.discard('rally')
                self.enabled_tasks.add('gather')
                self._gather_cooldown_until = 0.0
                self._pending_recall_gathering = False
                resumed_gather = True
            if 'rally' in self._task_instances:
                self._task_instances['rally']._rally_preference = self._rally_preference
        self._save_settings()
        if resumed_gather:
            self._notify(
                f"✅ Today's DE limit reached ({today_de}/{target}, 11:00–10:59) — disabled DE and enabled gather."
            )
        else:
            self._notify(
                f"✅ Today's DE limit reached ({today_de}/{target}, 11:00–10:59) — disabled DE."
            )
        return True

    def _disable_ds_for_daily_limit(self, today_ds: int, target: int) -> bool:
        """Auto-disable DS once today's (11:00–10:59) DS total reaches target,
        and switch to gather if no other rally sub-tasks remain enabled."""
        with self._config_lock:
            ds_pref = next(
                (p for p in self._rally_preference if str(p.get('name', '')).strip().upper() == 'DS'),
                None,
            )
            if ds_pref is None or not ds_pref.get('enabled', False) or 'rally' not in self.enabled_tasks:
                return False
            ds_pref['enabled'] = False
            other_rally_active = any(p.get('enabled', False) for p in self._rally_preference)
            resumed_gather = False
            if not other_rally_active:
                self.enabled_tasks.discard('rally')
                self.enabled_tasks.add('gather')
                self._gather_cooldown_until = 0.0
                self._pending_recall_gathering = False
                resumed_gather = True
            if 'rally' in self._task_instances:
                self._task_instances['rally']._rally_preference = self._rally_preference
        self._save_settings()
        if resumed_gather:
            self._notify(
                f"✅ Today's DS limit reached ({today_ds}/{target}, 11:00–10:59) — disabled DS and enabled gather."
            )
        else:
            self._notify(
                f"✅ Today's DS limit reached ({today_ds}/{target}, 11:00–10:59) — disabled DS."
            )
        return True

    def _finish_daily_de(self, reason: str):
        """End the active daily auto-DE session (target reached or 12:30 cutoff) and restore gather."""
        now = self._now_fn()
        today_key = now.date().isoformat()
        joined = self._get_today_de_count()
        with self._config_lock:
            if self._daily_de_active_date is None:
                return
            restore_gather = bool(self._daily_de_restore_gather)
            target = int(self._daily_de_target)
            self._daily_de_active_date = None
            self._daily_de_restore_gather = False
            self._daily_de_joined_count = 0
            for pref in self._rally_preference:
                if str(pref.get('name', '')).strip().upper() == 'DE':
                    pref['enabled'] = False
            other_rally_active = any(p.get('enabled', False) for p in self._rally_preference)
            resumed_gather = False
            if not other_rally_active:
                self.enabled_tasks.discard('rally')
                if restore_gather:
                    self.enabled_tasks.add('gather')
                    self._gather_cooldown_until = 0.0
                    self._pending_recall_gathering = False
                    if reason == 'completed':
                        self._daily_recall_resumed_date = today_key
                    else:
                        self._daily_recall_auto_resumed_date = today_key
                    resumed_gather = True
            if 'rally' in self._task_instances:
                self._task_instances['rally']._rally_preference = self._rally_preference
        self._save_settings()
        if reason == 'completed':
            if resumed_gather:
                self._notify(f"✅ Daily DE completed ({joined}/{target}) — disabled DE and resumed gather.")
            else:
                self._notify(f"✅ Daily DE completed ({joined}/{target}) — disabled DE.")
        else:
            if resumed_gather:
                self._notify(f"⏰ 12:30 reached (DE {joined}/{target}) — disabled DE and resumed gather.")
            else:
                self._notify(f"⏰ 12:30 reached (DE {joined}/{target}) — disabled DE.")

    def _finish_daily_dw(self, reason: str, joined_info: Optional[str] = None):
        """End the active daily 11:00 auto-DW session, chaining into daily DE if enabled or restoring gather."""
        now = self._now_fn()
        today_key = now.date().isoformat()
        today_de = self._get_today_de_count()
        with self._config_lock:
            if self._daily_dw_active_date is None:
                return
            restore_gather = bool(self._daily_dw_restore_gather)
            self._daily_dw_active_date = None
            self._daily_dw_restore_gather = False
            for pref in self._rally_preference:
                if str(pref.get('name', '')).strip().upper() == 'DW':
                    pref['enabled'] = False
            de_pref = next(
                (p for p in self._rally_preference if str(p.get('name', '')).strip().upper() == 'DE'),
                None,
            )
            de_already_enabled = bool(de_pref is not None and de_pref.get('enabled', False))
            should_chain_de = bool(
                self._daily_de_enabled
                and self._is_daily_de_window(now)
                and self._daily_de_triggered_date != today_key
                and not de_already_enabled
                and today_de < int(self._daily_de_target)
            )
            chained_de = False
            de_lv_str = ''
            de_target = int(self._daily_de_target)
            resumed_gather = False
            if should_chain_de:
                de_lv_str, de_target = self._activate_daily_de_locked(today_key, restore_gather=restore_gather)
                chained_de = True
            else:
                other_rally_active = any(p.get('enabled', False) for p in self._rally_preference)
                if not other_rally_active:
                    self.enabled_tasks.discard('rally')
                    if restore_gather:
                        self.enabled_tasks.add('gather')
                        self._gather_cooldown_until = 0.0
                        self._pending_recall_gathering = False
                        if reason == 'joined':
                            self._daily_recall_resumed_date = today_key
                        else:
                            self._daily_recall_auto_resumed_date = today_key
                        resumed_gather = True
                if 'rally' in self._task_instances:
                    self._task_instances['rally']._rally_preference = self._rally_preference
            restored_adig = self._restore_alliance_gather_if_unpaused_locked(now)
        self._save_settings()
        adig_suffix = " (restored alliance_gather)" if restored_adig else ''
        if reason == 'joined':
            info_str = f" ({joined_info})" if joined_info else ''
            if chained_de:
                self._notify(
                    f"✅ Daily DW joined{info_str} — disabled DW, enabled daily DE ({de_lv_str}, {today_de}/{de_target}, cutoff 12:30).{adig_suffix}"
                )
            elif resumed_gather:
                self._notify(f"✅ Daily DW joined{info_str} — disabled DW and resumed gather.{adig_suffix}")
            else:
                self._notify(f"✅ Daily DW joined{info_str} — disabled DW.{adig_suffix}")
        else:
            if chained_de:
                self._notify(
                    f"⏰ 11:30 reached without joining DW — disabled DW, enabled daily DE ({de_lv_str}, {today_de}/{de_target}, cutoff 12:30).{adig_suffix}"
                )
            elif resumed_gather:
                self._notify(f"⏰ 11:30 reached without joining DW — disabled DW and resumed gather.{adig_suffix}")
            else:
                self._notify(f"⏰ 11:30 reached without joining DW — disabled DW.{adig_suffix}")

    def _on_rally_joined_for_daily_dw(self, joined_type, joined_info: Optional[str] = None):
        """Advance the daily DW -> DE -> gather pipeline and enforce today's DE cap (11:00–10:59)."""
        if self._is_dw_monster(joined_type):
            with self._config_lock:
                active = self._daily_dw_active_date is not None
            if active:
                self._finish_daily_dw(reason='joined', joined_info=joined_info)
            return

        if self._is_de_monster(joined_type):
            today_de = self._get_today_de_count()
            with self._config_lock:
                de_active = self._daily_de_active_date is not None
                target = int(self._daily_de_target)
                if de_active:
                    self._daily_de_joined_count = today_de
            if target > 0 and today_de >= target:
                if de_active:
                    self._finish_daily_de(reason='completed')
                else:
                    self._disable_de_for_daily_limit(today_de, target)
            return

        if self._is_ds_monster(joined_type):
            today_ds = self._get_today_ds_count()
            with self._config_lock:
                target = int(self._daily_ds_target)
            if target > 0 and today_ds >= target:
                self._disable_ds_for_daily_limit(today_ds, target)

    def _run_daily_dw_check(self):
        """Daily 11:00 auto-DW -> auto-DE -> gather lifecycle check and today's DE cap guard.

        Runs before CYCLE_DETECTORS:
        - Enforces today's (11:00–10:59) DE limit on BOTH auto-DE and manually enabled DE.
        - On Mondays when monday_gather is enabled, waits until all squads are IDLE
          (after post-11:00 recall) before activating DW (or DE if daily DW is off).
        - Stage 1 (11:00–11:29): enables DW with saved settings; finishes on 1 DW
          join or at 11:30, chaining into Stage 2 (DE) if daily_de is enabled.
        - Stage 2 (until today's DE total reaches target, default 40, or 12:30 cutoff):
          enables DE with saved settings; closes DE and restores gather when done.
        """
        now = self._now_fn()
        today_key = now.date().isoformat()
        today_de = self._get_today_de_count()
        today_ds = self._get_today_ds_count()
        with self._config_lock:
            daily_dw_on = self._daily_dw_enabled
            daily_de_on = self._daily_de_enabled
            mg_on = self._monday_gather_enabled
            dw_active_date = self._daily_dw_active_date
            dw_triggered_date = self._daily_dw_triggered_date
            de_active_date = self._daily_de_active_date
            de_triggered_date = self._daily_de_triggered_date
            de_target = int(self._daily_de_target)
            ds_target = int(self._daily_ds_target)
            de_pref_now = next(
                (p for p in self._rally_preference if str(p.get('name', '')).strip().upper() == 'DE'),
                None,
            )
            ds_pref_now = next(
                (p for p in self._rally_preference if str(p.get('name', '')).strip().upper() == 'DS'),
                None,
            )
            manual_de_enabled = bool(
                de_active_date is None
                and 'rally' in self.enabled_tasks
                and de_pref_now is not None
                and de_pref_now.get('enabled', False)
            )
            manual_ds_enabled = bool(
                'rally' in self.enabled_tasks
                and ds_pref_now is not None
                and ds_pref_now.get('enabled', False)
            )

        # Manual DS cap guard (applies anytime during the 11:00–10:59 game day).
        if manual_ds_enabled and ds_target > 0 and today_ds >= ds_target:
            self._disable_ds_for_daily_limit(today_ds, ds_target)

        # Stage 2 active: check today's DE total target reached or 12:30 cutoff.
        if de_active_date is not None:
            if de_target > 0 and today_de >= de_target:
                self._finish_daily_de(reason='completed')
            elif de_active_date != today_key or not self._is_daily_de_window(now):
                self._finish_daily_de(reason='timeout')
            return

        # Manual DE cap guard (applies anytime during the 11:00–10:59 game day).
        if manual_de_enabled and de_target > 0 and today_de >= de_target:
            self._disable_de_for_daily_limit(today_de, de_target)
            return

        # Stage 1 active: check 11:30 cutoff (chains to Stage 2 DE if enabled).
        if dw_active_date is not None:
            if dw_active_date != today_key or not self._is_daily_dw_window(now):
                self._finish_daily_dw(reason='timeout')
            return

        is_mon_mg = bool(mg_on and now.weekday() == 0)

        # Start Stage 1 (auto-DW) at 11:00–11:29.
        if daily_dw_on and self._is_daily_dw_window(now) and dw_triggered_date != today_key:
            if is_mon_mg and not self._all_squads_idle():
                return

            with self._config_lock:
                dw_pref = next(
                    (p for p in self._rally_preference if str(p.get('name', '')).strip().upper() == 'DW'),
                    None,
                )
                already_manual_dw = bool(
                    'rally' in self.enabled_tasks and dw_pref is not None and dw_pref.get('enabled', False)
                )
                if already_manual_dw:
                    self._daily_dw_triggered_date = today_key
                    return

                gather_was_on = 'gather' in self.enabled_tasks
                if dw_pref is None:
                    dw_pref = {
                        'name': 'DW',
                        'enabled': True,
                        'level': copy.deepcopy(_DEFAULT_RALLY_LEVELS['DW']),
                        'squads': list(DEFAULT_RALLY_SQUADS['DW']),
                        'whitelist': [],
                        'daily_auto': bool(self._daily_dw_enabled),
                    }
                    self._rally_preference.append(dw_pref)
                else:
                    dw_pref['enabled'] = True
                if 'rally' in self._task_instances:
                    self._task_instances['rally']._rally_preference = self._rally_preference
                self.enabled_tasks.add('rally')
                self.enabled_tasks.discard('gather')
                self._daily_dw_triggered_date = today_key
                self._daily_dw_active_date = today_key
                self._daily_dw_restore_gather = gather_was_on
                paused_adig = self._pause_alliance_gather_if_needed_locked('daily_dw', today_key)
                lv_str = self._format_rally_level(dw_pref)
                chain_de = bool(self._daily_de_enabled and today_de < int(self._daily_de_target))
                target_de = int(self._daily_de_target)

            self._save_settings()
            if gather_was_on and not self._all_squads_idle():
                self.command_queue.put(('recall_gathering', None))
            if chain_de:
                suffix = f'Will switch to daily DE ({today_de}/{target_de}, cutoff 12:30) after 1 DW join or at 11:30.'
            elif gather_was_on:
                suffix = 'Will disable DW and resume gather after 1 DW join or at 11:30.'
            else:
                suffix = 'Will disable DW after 1 DW join or at 11:30.'
            if paused_adig:
                suffix += " Temporarily disabled 'alliance_gather'."
            self._notify(f"🦖 Daily 11:00 auto-DW enabled ({lv_str}). {suffix}")
            return

        # Direct Stage 2 (auto-DE) when daily DW is off (or Mon wait finished after 11:30) during 11:00–12:29.
        if (
            daily_de_on
            and self._is_daily_de_window(now)
            and de_triggered_date != today_key
            and today_de < de_target
            and (not daily_dw_on or not self._is_daily_dw_window(now))
        ):
            if is_mon_mg and not self._all_squads_idle():
                return

            with self._config_lock:
                de_pref = next(
                    (p for p in self._rally_preference if str(p.get('name', '')).strip().upper() == 'DE'),
                    None,
                )
                already_manual_de = bool(
                    'rally' in self.enabled_tasks and de_pref is not None and de_pref.get('enabled', False)
                )
                if already_manual_de:
                    self._daily_de_triggered_date = today_key
                    return

                gather_was_on = 'gather' in self.enabled_tasks
                de_lv_str, target_de = self._activate_daily_de_locked(today_key, restore_gather=gather_was_on)

            self._save_settings()
            if gather_was_on and not self._all_squads_idle():
                self.command_queue.put(('recall_gathering', None))
            suffix = (
                f'Will disable DE and resume gather after {target_de} joins or at 12:30.'
                if gather_was_on else
                f'Will disable DE after {target_de} joins or at 12:30.'
            )
            self._notify(f"⚔️ Daily auto-DE enabled ({de_lv_str}, {today_de}/{target_de}). {suffix}")

    def _run_daily_donate_check(self, screen, _frame_cache=None) -> bool:
        """Daily 05:00 Alliance Tech normal donation check.

        Runs once per calendar day during 05:00-05:59 local time when alliance_entry.png
        is visible on the current screen. Retries up to DAILY_DONATE_MAX_ATTEMPTS on failure
        with DAILY_DONATE_RETRY_COOLDOWN between attempts.
        Returns True if the task was executed this cycle.
        """
        with self._config_lock:
            enabled = self._daily_alliance_donate
            max_count = self._daily_alliance_donate_count
            done_date = self._daily_donate_done_date
        if not enabled:
            return False

        now = self._now_fn()
        if not self._is_daily_donate_window(now):
            return False

        today_key = now.date().isoformat()
        if done_date == today_key:
            return False

        if time.monotonic() < self._daily_donate_cooldown_until:
            return False

        entry_path = os.path.join(ASSETS_DIR, 'alliance_entry.png')
        if not os.path.isfile(entry_path):
            return False
        match_img = _frame_cache.match_image(self.matcher) if _frame_cache is not None else screen
        entry_pos = self.matcher.find_template(match_img, entry_path, threshold=0.80)
        if entry_pos is None:
            return False

        task = self._task_instances.get('donate')
        if task is None:
            return False

        limit_str = f" (max {max_count})" if max_count is not None else ""
        print(f"[Engine] Triggering daily 05:00 Alliance Tech normal donate at {entry_pos}{limit_str}")
        self._reset_frozen_watchdog()
        if _frame_cache is not None:
            _frame_cache.clear()
        if max_count is not None:
            ok = task.run(trigger_pos=entry_pos, max_count=max_count)
        else:
            ok = task.run(trigger_pos=entry_pos)
        if ok:
            self._consecutive_stuck = 0
            with self._config_lock:
                self._daily_donate_done_date = today_key
                self._daily_donate_attempt_date = today_key
                self._daily_donate_attempts = 0
                self._daily_donate_cooldown_until = 0.0
            self.stats.record_donate(getattr(task, 'last_donated_count', 0))
            self._record_task('donate', task)
        else:
            with self._config_lock:
                if self._daily_donate_attempt_date != today_key:
                    self._daily_donate_attempt_date = today_key
                    self._daily_donate_attempts = 0
                self._daily_donate_attempts += 1
                attempts = self._daily_donate_attempts
                if attempts >= self.DAILY_DONATE_MAX_ATTEMPTS:
                    self._daily_donate_done_date = today_key
                    self._daily_donate_cooldown_until = 0.0
                else:
                    self._daily_donate_cooldown_until = time.monotonic() + self.DAILY_DONATE_RETRY_COOLDOWN
            if attempts >= self.DAILY_DONATE_MAX_ATTEMPTS:
                self._notify(
                    f"⚠️ Daily 05:00 Alliance Tech normal donate failed after "
                    f"{self.DAILY_DONATE_MAX_ATTEMPTS} attempts — skipping until tomorrow."
                )
            else:
                print(
                    f"[-] Daily 05:00 Alliance Tech normal donate failed "
                    f"(attempt {attempts}/{self.DAILY_DONATE_MAX_ATTEMPTS}) — retrying in "
                    f"{int(self.DAILY_DONATE_RETRY_COOLDOWN)}s."
                )
        self._reset_frozen_watchdog()
        return True

    def _now_jst(self) -> datetime:
        if self._now_fn is datetime.now:
            return datetime.now(JST)
        return to_jst(self._now_fn())

    def _handle_shield_result(self, res, scheduled: bool = False, slot_key: Optional[str] = None) -> bool:
        with self._config_lock:
            default_dur = int(self._shield_cfg.get('duration_hours', 24))
        parsed = parse_shield_result(res, default_duration=default_dur)
        if not slot_key and parsed.get('slot_key'):
            slot_key = str(parsed['slot_key'])

        if parsed['ok']:
            self._consecutive_stuck = 0
            self._shield_cooldown_until = 0.0
            self._shield_fail_slot_key = ''
            self._shield_fail_attempts = 0
            self.logger.log_shield(format_shield_log_info(parsed, scheduled=scheduled))
            self._notify(format_shield_main_notification(parsed))
            return True

        self._pending_world_nav = True
        paused_note = ''
        if scheduled:
            eff_key = str(slot_key or '').strip()
            if parsed['insufficient_diamonds'] or parsed['no_usable_shield']:
                self._shield_fail_slot_key = ''
                self._shield_fail_attempts = 0
                self._shield_cooldown_until = 0.0
                if eff_key and hasattr(self._shield_state_store, 'mark_slot_suppressed'):
                    try:
                        self._shield_state_store.mark_slot_suppressed(
                            eff_key,
                            reason='insufficient_diamonds' if parsed['insufficient_diamonds'] else 'no_usable_shield',
                            attempts=1,
                            now_jst=self._now_jst(),
                        )
                    except Exception:
                        pass
            else:
                if eff_key != self._shield_fail_slot_key:
                    self._shield_fail_slot_key = eff_key
                    self._shield_fail_attempts = 1
                else:
                    self._shield_fail_attempts += 1
                if self._shield_fail_attempts >= 3:
                    self._shield_cooldown_until = time.monotonic() + 3600.0
                    if eff_key and hasattr(self._shield_state_store, 'mark_slot_suppressed'):
                        try:
                            self._shield_state_store.mark_slot_suppressed(
                                eff_key,
                                reason='max_attempts_exceeded',
                                attempts=self._shield_fail_attempts,
                                now_jst=self._now_jst(),
                            )
                        except Exception:
                            pass
                    paused_note = ' (scheduled retries paused after 3 attempts; use /shield to retry manually)'
                else:
                    backoff_s = (300.0, 900.0, 3600.0)[min(self._shield_fail_attempts - 1, 2)]
                    self._shield_cooldown_until = time.monotonic() + backoff_s
        self._notify(format_shield_main_notification(parsed, paused_note=paused_note))
        if parsed['error_screenshot'] is not None:
            self._image_notify('shield_failed', parsed['error_screenshot'])
        return False

    def _run_scheduled_shield_check(self) -> bool:
        with self._config_lock:
            shield_cfg = dict(self._shield_cfg)
        if not shield_cfg.get('enabled'):
            return False

        due = resolve_due_shield_slot(
            self._now_jst(),
            shield_cfg,
            state_store=self._shield_state_store,
            forced=False,
            allow_pre_wait=False,
        )
        if due is None or float(due.get('wait_seconds', 0.0)) > 0.0:
            return False
        due_key = str(due.get('slot_key') or '').strip()
        if (
            time.monotonic() < self._shield_cooldown_until
            and (not self._shield_fail_slot_key or due_key == self._shield_fail_slot_key)
        ):
            return False

        task = self._build_task_instance('shield')
        self._wire_task_notifiers(task)
        print(f"[Engine] Triggering scheduled shield activation (slot={due.get('slot_key')})")
        self._reset_frozen_watchdog()
        prev_task = self.current_task
        self.current_task = 'shield'
        try:
            try:
                res = task.run(slot=due)
            except TypeError:
                res = task.run()
            self._handle_shield_result(res, scheduled=True, slot_key=due.get('slot_key'))
        except TaskKilled:
            raise
        except Exception as e:
            self._handle_shield_result(
                {
                    'status': 'failed',
                    'duration_hours': shield_cfg.get('duration_hours', 24),
                    'error_detail': str(e),
                },
                scheduled=True,
                slot_key=due.get('slot_key'),
            )
        finally:
            self.current_task = prev_task
            self._reset_frozen_watchdog()
        return True

    def _run_scheduled_dsb_check(self) -> bool:
        with self._config_lock:
            dsb_cfg = dict(self._dsb_cfg)
        if not dsb_cfg.get('enabled'):
            return False

        due = resolve_due_dsb_slot(
            self._now_jst(),
            dsb_cfg,
            state_store=self._dsb_state_store,
        )
        if due is None or float(due.get('wait_seconds', 0.0)) > 0.0:
            return False

        slot_key = str(due.get('slot_key') or '').strip()
        if (
            time.monotonic() < self._dsb_cooldown_until
            and (not self._dsb_fail_slot_key or slot_key == self._dsb_fail_slot_key)
        ):
            return False
        task = self._build_task_instance('dsb_records')
        self._wire_task_notifiers(task)
        print(f"[Engine] Triggering scheduled DSB Records (slot={slot_key})")
        self._reset_frozen_watchdog()
        prev_task = self.current_task
        self.current_task = 'dsb_records'
        try:
            res = task.run(due)
            status = str((res or {}).get('status') or 'completed') if isinstance(res, dict) else 'completed'
            if status == 'not_implemented':
                # Avoid retrying uncalibrated Thursday members slot every cycle
                self._dsb_fail_slot_key = slot_key
                self._dsb_cooldown_until = time.monotonic() + 21600.0
                self._notify(
                    f"⚠️ Scheduled DSB Records ({due['slot_name']}): skipped (Thursday templates pending)."
                )
            else:
                self._dsb_fail_slot_key = ''
                self._dsb_fail_attempts = 0
                self._dsb_cooldown_until = 0.0
                imgs = int((res or {}).get('images_captured', 0) or 0) if isinstance(res, dict) else 0
                rows = int((res or {}).get('rows_parsed', 0) or 0) if isinstance(res, dict) else 0
                self._notify(
                    f"✅ Scheduled DSB Records ({due['slot_name']}) complete: {rows} rows ({imgs} page(s))."
                )
        except TaskKilled:
            raise
        except Exception as e:
            if slot_key == self._dsb_fail_slot_key:
                self._dsb_fail_attempts += 1
            else:
                self._dsb_fail_slot_key = slot_key
                self._dsb_fail_attempts = 1
            if self._dsb_fail_attempts >= 3:
                self._dsb_cooldown_until = time.monotonic() + 21600.0
                note = ' (paused after 3 attempts; use /record_dsb main to retry)'
            else:
                backoff_s = (300.0, 900.0, 3600.0)[min(self._dsb_fail_attempts - 1, 2)]
                self._dsb_cooldown_until = time.monotonic() + backoff_s
                note = ''
            self._notify(f"❌ Scheduled DSB Records ({due['slot_name']}) failed: {e}{note}")
        finally:
            self.current_task = prev_task
            self._reset_frozen_watchdog()
        return True

    def _maybe_cleanup_old_captures(self):
        now_mono = time.monotonic()
        if now_mono - self._last_capture_cleanup_ts < self.CAPTURE_CLEANUP_INTERVAL_SECONDS:
            return
        self._last_capture_cleanup_ts = now_mono
        try:
            cleanup_old_files()
        except Exception as e:
            print(f"[-] Periodic capture/dump cleanup error: {e}")
        try:
            if hasattr(self.logger, 'prune_old_records'):
                self.logger.prune_old_records()
        except Exception as e:
            print(f"[-] Periodic activity.db cleanup error: {e}")
        try:
            if hasattr(self._shield_state_store, 'prune_old_slots'):
                self._shield_state_store.prune_old_slots()
        except Exception as e:
            print(f"[-] Periodic shield_state cleanup error: {e}")

    def _cycle_tasks(self):
        """One detection pass on a SINGLE screenshot (~0.7s each, so screenshots
        dominate idle time). The frame decides logout, game launch, which cycle
        task triggers, and the stuck check. The first matching task acts and the
        cycle ends, so the next pass rescans a settled screen (tasks re-screenshot
        internally while they navigate)."""
        if self._logout_locked:
            self.stop_event.set()
            return
        self._maybe_cleanup_old_captures()
        mode = self.recover_mode
        screen = self.driver.screenshot()
        if screen is None:
            self._consecutive_screenshot_failures += 1
            n = self._consecutive_screenshot_failures
            print(
                f"[-] Screenshot returned None ({n}/"
                f"{self.MAX_CONSECUTIVE_SCREENSHOT_FAILURES}, mode={mode})"
            )
            if mode == 'off':
                if n >= self.MAX_CONSECUTIVE_SCREENSHOT_FAILURES:
                    self.stop_event.set()
                    self._notify(
                        f'⚠️ Screenshot failed {n} times in a row — '
                        'auto loop stopped. Send /start to resume.'
                    )
                else:
                    self._sleep(min(2.0 * n, 10.0))
                return

            # 'safe' / 'full': reconnect with exponential backoff
            if hasattr(self.driver, 'reconnect'):
                try:
                    self.driver.reconnect()
                except Exception as e:
                    print(f"[-] Driver reconnect error: {e}")
            if n == self.MAX_CONSECUTIVE_SCREENSHOT_FAILURES and not self._driver_disconnected_notified:
                self._driver_disconnected_notified = True
                self._notify(
                    f"⚠️ Screenshot failed {n} times in a row — driver disconnected, "
                    f"continuing reconnect in '{mode}' mode."
                )
            delay = min(5.0 * (2 ** min(n - 1, 4)), 60.0)
            self._sleep(delay)
            return

        if self._driver_disconnected_notified:
            self._driver_disconnected_notified = False
            self._notify('✅ Driver reconnected — resuming auto loop.')
        self._consecutive_screenshot_failures = 0

        frame_cache = _CycleFrameCache(screen)

        is_black = self._is_black_frame(screen)
        if not is_black:
            self._consecutive_black_frames = 0

        # Check logout before GameLaunchTask so a logout overlay is never skipped.
        logout_check_frame = (
            frame_cache.match_image(self.matcher)
            if (
                type(self)._detect_logout is BotEngine._detect_logout
                and getattr(self._detect_logout, '__func__', None) is BotEngine._detect_logout
            )
            else screen
        )
        if self._check_logout(logout_check_frame, check_ocr=False):
            self._handle_logout_detected(screen)
            return

        launch_task = GameLaunchTask(self.driver)
        if hasattr(launch_task, 'set_kill_event'):
            launch_task.set_kill_event(self.kill_event)
        allow_launch = bool(self.is_fresh_start or mode == 'full')
        try:
            launch_ok = launch_task.run(screen=screen, allow_launch=allow_launch)
        except TypeError:
            launch_ok = launch_task.run(screen=screen)

        if launch_ok:
            self._consecutive_black_frames = 0
            if getattr(launch_task, 'just_launched', False):
                self._consecutive_stuck = 0
                self._reset_frozen_watchdog()
                self._record_task('launch', launch_task)
                return
            self.is_fresh_start = False
            if self._pending_world_nav:
                screen = self._ensure_world_map(screen)
                frame_cache.reset(screen)
                if (
                    self.exit_event.is_set()
                    or self.stop_event.is_set()
                    or self.pause_event.is_set()
                    or screen is None
                ):
                    return
            if self._pending_recall_gathering:
                self._pending_recall_gathering = False
                self._recall_all_gathering_squads()
                frame_cache.clear()
                if (
                    self.exit_event.is_set()
                    or self.stop_event.is_set()
                    or self.pause_event.is_set()
                    or self.kill_event.is_set()
                ):
                    return
                fresh_after_recall = self.driver.screenshot()
                if fresh_after_recall is not None:
                    screen = fresh_after_recall
                frame_cache.reset(screen)
                self._reset_frozen_watchdog()

            on_home_view = (
                frame_cache.find_template(
                    self.matcher, 'base_btn.png', threshold=0.82, min_brightness_ratio=0.65
                ) is not None
                or frame_cache.find_template(
                    self.matcher, 'world_btn.png', threshold=0.82, min_brightness_ratio=0.65
                ) is not None
            )
            if on_home_view:
                if getattr(self._update_squad_state, '__func__', None) is BotEngine._update_squad_state:
                    self._update_squad_state(screen, _frame_cache=frame_cache)
                else:
                    self._update_squad_state(screen)
            if self._pending_squad_confirm:
                on_world = (
                    frame_cache.find_template(
                        self.matcher, 'base_btn.png', threshold=0.82, min_brightness_ratio=0.65
                    )
                    is not None
                )
                on_base = (
                    not on_world
                    and frame_cache.find_template(
                        self.matcher, 'world_btn.png', threshold=0.82, min_brightness_ratio=0.65
                    )
                    is not None
                )
                if on_world or on_base:
                    if not on_world and on_base:
                        screen = self._ensure_world_map(screen)
                        frame_cache.reset(screen)
                        if (
                            screen is None
                            or self.exit_event.is_set()
                            or self.stop_event.is_set()
                            or self.pause_event.is_set()
                        ):
                            return
                        on_world = (
                            frame_cache.find_template(
                                self.matcher, 'base_btn.png', threshold=0.82, min_brightness_ratio=0.65
                            )
                            is not None
                        )
                    if not on_world:
                        if self._detect_maintenance(screen):
                            self._pending_squad_confirm = True
                            self._squad_confirm_base_attempts = 0
                            self._handle_maintenance_retry(screen)
                            return
                        self._squad_confirm_base_attempts += 1
                        if self._squad_confirm_base_attempts < self.MAX_SQUAD_CONFIRM_BASE_ATTEMPTS:
                            print(
                                '[*] Could not reach World Map before auto-learning squads '
                                f'(attempt {self._squad_confirm_base_attempts}/'
                                f'{self.MAX_SQUAD_CONFIRM_BASE_ATTEMPTS}); will retry next cycle.'
                            )
                            self._pending_squad_confirm = True
                            self._reset_frozen_watchdog()
                            return
                        self._pending_squad_confirm = False
                    else:
                        self._pending_squad_confirm = False
                        has_search_btn = (
                            frame_cache.find_template(
                                self.matcher,
                                'search_btn.png',
                                threshold=0.80,
                                scan_area=(0, 1180, 130, 1310),
                            )
                            is not None
                        )
                        if has_search_btn and 'learn_squads' in self._task_instances:
                            if self.exit_event.is_set():
                                return True
                            self._squad_confirm_base_attempts += 1
                            print(
                                '[*] Auto-learning Squad 1-4 leader avatars on /start '
                                f'(attempt {self._squad_confirm_base_attempts}/'
                                f'{self.MAX_SQUAD_CONFIRM_BASE_ATTEMPTS})...'
                            )
                            self._reset_frozen_watchdog()
                            learned = None
                            prev_task = self.current_task
                            self.current_task = 'learn_squads'
                            try:
                                learned = self._task_instances['learn_squads'].run()
                            except TaskKilled:
                                raise
                            except Exception as e:
                                print(f"[-] Auto-learn squads on /start failed: {e}")
                            finally:
                                self.current_task = prev_task
                                frame_cache.clear()
                            if self.exit_event.is_set():
                                return True
                            if not learned:
                                check_scr = self.driver.screenshot()
                                maint_scr = check_scr if check_scr is not None else screen
                                if self._detect_maintenance(maint_scr):
                                    self._pending_squad_confirm = True
                                    self._squad_confirm_base_attempts = 0
                                    self._handle_maintenance_retry(maint_scr)
                                    return
                            if (
                                not learned
                                and self._squad_confirm_base_attempts < self.MAX_SQUAD_CONFIRM_BASE_ATTEMPTS
                            ):
                                self._pending_squad_confirm = True
                                self._reset_frozen_watchdog()
                                return
                            fresh_screen = self.driver.screenshot()
                            if fresh_screen is not None:
                                screen = fresh_screen
                                frame_cache.reset(screen)
                                if getattr(self._update_squad_state, '__func__', None) is BotEngine._update_squad_state:
                                    self._update_squad_state(screen, force_ocr=True, _frame_cache=frame_cache)
                                else:
                                    self._update_squad_state(screen, force_ocr=True)
                            else:
                                frame_cache.reset(screen)
                            self._reset_frozen_watchdog()
                    self._notify(self.format_squads())
                    preview = self.build_squad_preview()
                    if preview is not None:
                        self._image_notify('squads', preview)
            if self.exit_event.is_set():
                return True
            self._run_daily_dw_check()
            if self.exit_event.is_set():
                return True
            self._sync_alliance_gather_daily_pause()
            if self.exit_event.is_set():
                return True
            if self._run_scheduled_shield_check():
                frame_cache.clear()
                return
            if self._run_scheduled_dsb_check():
                frame_cache.clear()
                return
            with self._config_lock:
                enabled_snapshot = set(self.enabled_tasks)
            detector_img = frame_cache.match_image(self.matcher)
            for name, asset, threshold, scan_area in CYCLE_DETECTORS:
                if self.exit_event.is_set():
                    return True
                if name not in enabled_snapshot:
                    continue
                idle_squads = None
                adig_preempt_tiers = None
                if name == 'rally':
                    can_rally, idle_squads = self._eligible_rally_check()
                    if not can_rally:
                        continue
                elif name == 'alliance_gather':
                    if time.monotonic() < self._alliance_gather_cooldown_until:
                        continue
                    with self._config_lock:
                        adig_squads = list(self._alliance_gather_squads)
                    idle_adig, adig_preempt_tiers = self._get_preemptable_squad_tiers(
                        GatherKind.ALLIANCE_GATHER, allowed_squads=adig_squads
                    )
                    if not idle_adig and not adig_preempt_tiers:
                        continue
                pos = self.matcher.find_template(
                    detector_img, os.path.join(ASSETS_DIR, asset), threshold=threshold, scan_area=scan_area
                )
                if not pos:
                    continue
                if self.exit_event.is_set():
                    return True

                task = self._task_instances[name]
                print(f"[Engine] Trigger matched: {name} at {pos}")
                self._reset_frozen_watchdog()
                prev_task = self.current_task
                self.current_task = name
                try:
                    if name == 'rally':
                        returning_squads = self._get_returning_squads()
                        try:
                            task_result = task.run(
                                trigger_pos=pos,
                                available_squads=idle_squads,
                                returning_squads=returning_squads,
                            )
                        except TypeError:
                            try:
                                task_result = task.run(trigger_pos=pos, available_squads=idle_squads)
                            except TypeError:
                                task_result = task.run(trigger_pos=pos)
                    elif name == 'alliance_gather':
                        try:
                            task_result = task.run(
                                trigger_pos=pos,
                                preempt_tiers=adig_preempt_tiers,
                            )
                        except TypeError:
                            try:
                                first_tier = adig_preempt_tiers[0] if adig_preempt_tiers else []
                                task_result = task.run(
                                    trigger_pos=pos,
                                    gathering_squads=first_tier,
                                )
                            except TypeError:
                                task_result = task.run(trigger_pos=pos)
                    elif name == 'dig':
                        idle_dig, dig_tiers = self._get_preemptable_squad_tiers(GatherKind.DIG)
                        try:
                            task_result = task.run(
                                trigger_pos=pos,
                                has_idle_squad=bool(idle_dig),
                                preempt_tiers=dig_tiers,
                            )
                        except TypeError:
                            task_result = task.run(trigger_pos=pos)
                    else:
                        task_result = task.run(trigger_pos=pos)
                finally:
                    self.current_task = prev_task
                    if getattr(task, 'logout_detected', False):
                        _lo_scr = getattr(task, 'logout_screen', None)
                        task.logout_detected = False
                        task.logout_screen = None
                        if not self._logout_locked:
                            self._handle_logout_detected(_lo_scr, force_hard_stop=True)
                if self._logout_locked:
                    return
                if task_result:
                    self._consecutive_stuck = 0
                    if name == 'help':
                        self.stats.record_help()
                    elif name == 'dig':
                        self.stats.record_dig()
                        dispatched = getattr(task, 'dispatched_squad', None)
                        with self._squad_lock:
                            if dispatched in self.squad_states:
                                self.squad_states[dispatched] = TeamState.DIGGING
                                self.squad_gather_kinds[dispatched] = GatherKind.DIG
                                self.squad_status_details[dispatched] = ''
                                self._squad_ocr_checked_at[dispatched] = time.monotonic()
                                self._squad_miss_counts[dispatched] = 0
                                self._squad_state_epoch[dispatched] = self._squad_state_epoch.get(dispatched, 0) + 1
                            self.team_state = self.squad_states[1]
                    elif name == 'lucky_gift':
                        self.stats.record_lucky_gift()
                    elif name == 'rally':
                        dispatched = getattr(task, 'dispatched_squad', None) or 1
                        with self._squad_lock:
                            prev = self.squad_states.get(dispatched, TeamState.IDLE)
                            if dispatched in self.squad_states:
                                self.squad_states[dispatched] = TeamState.RALLYING
                                self.squad_gather_kinds[dispatched] = None
                                self.squad_status_details[dispatched] = ''
                                self._squad_ocr_checked_at[dispatched] = time.monotonic()
                                self._squad_miss_counts[dispatched] = 0
                                self._squad_state_epoch[dispatched] = self._squad_state_epoch.get(dispatched, 0) + 1
                            self.team_state = self.squad_states[1]
                            new_st = self.squad_states.get(dispatched)
                        if new_st is not prev:
                            print(f"[*] Squad {dispatched} state: {prev.name} -> RALLYING (joined rally)")
                        joined_type = getattr(task, 'last_joined_type', None)
                        if joined_type is None and isinstance(task_result, (tuple, list)) and task_result:
                            joined_type = task_result[0]
                        self.stats.record_rally(joined_type)
                        self._on_rally_joined_for_daily_dw(joined_type, getattr(task, 'last_join_info', None))
                    elif name == 'congratulations':
                        self.stats.record_congratulations()
                    elif name == 'alliance_gather':
                        self.stats.record_alliance_gather()
                        dispatched = getattr(task, 'dispatched_squad', None)
                        with self._squad_lock:
                            if dispatched in self.squad_states:
                                self.squad_states[dispatched] = TeamState.MOVING
                                self.squad_gather_kinds[dispatched] = GatherKind.ALLIANCE_GATHER
                                self.squad_status_details[dispatched] = ''
                                self._squad_ocr_checked_at[dispatched] = time.monotonic()
                                self._squad_miss_counts[dispatched] = 0
                                self._squad_state_epoch[dispatched] = self._squad_state_epoch.get(dispatched, 0) + 1
                            self.team_state = self.squad_states[1]
                        self._alliance_gather_cooldown_until = time.monotonic() + self.ALLIANCE_GATHER_SUCCESS_COOLDOWN
                    self._record_task(name, task)
                    self._notify_capture(name, task)
                elif name == 'alliance_gather':
                    self._alliance_gather_cooldown_until = time.monotonic() + self.ALLIANCE_GATHER_FAIL_COOLDOWN
                self._reset_frozen_watchdog()
                return  # one action per cycle; next cycle rescans

            # Daily 05:00 Alliance Tech normal donation (lower priority than live
            # notification triggers, independent of gather/rally toggles).
            if self.exit_event.is_set():
                return True
            if getattr(self._run_daily_donate_check, '__func__', None) is BotEngine._run_daily_donate_check:
                donate_ran = self._run_daily_donate_check(screen, _frame_cache=frame_cache)
            else:
                donate_ran = self._run_daily_donate_check(screen)
                frame_cache.clear()
            if donate_ran:
                return

            # All automatic gathering (Monday Gather weekly schedule, Saturday pause,
            # and normal idle-squad gathering) is gated by the master 'gather' toggle.
            if 'gather' in enabled_snapshot:
                if self.exit_event.is_set():
                    return True
                # Weekly repeating Monday Gather schedule (still strictly lower priority
                # than all CYCLE_DETECTORS; suppresses normal gather only during active windows).
                if getattr(self._run_monday_gather_check, '__func__', None) is BotEngine._run_monday_gather_check:
                    mg_acted, suppress_gather = self._run_monday_gather_check(screen, _frame_cache=frame_cache)
                else:
                    mg_acted, suppress_gather = self._run_monday_gather_check(screen)
                    frame_cache.clear()
                if mg_acted:
                    return

                # Daily 10:55–11:30 recall all gathering squads (skipped Mon if monday_gather is ON).
                if getattr(self._run_daily_recall_check, '__func__', None) is BotEngine._run_daily_recall_check:
                    dr_acted, dr_suppress = self._run_daily_recall_check(screen, _frame_cache=frame_cache)
                else:
                    dr_acted, dr_suppress = self._run_daily_recall_check(screen)
                    frame_cache.clear()
                if dr_acted:
                    return
                if dr_suppress:
                    suppress_gather = True

                # Kill Event / Enemy Buster protection: pause auto gather Sat 11:00 -> Sun 11:00.
                now_local = self._now_fn()
                if self.pause_gather_sat and self._is_saturday_gather_pause(now_local):
                    wk = self._sat_pause_week_key(now_local)
                    if self._sat_pause_notified_key != wk:
                        self._sat_pause_notified_key = wk
                        self._notify('🛡️ Saturday 11:00–Sunday 11:00 — auto gather paused.')
                    suppress_gather = True
                elif (
                    self._sat_pause_notified_key is not None
                    and self._sat_resume_notified_key != self._sat_pause_notified_key
                ):
                    self._sat_resume_notified_key = self._sat_pause_notified_key
                    self._notify('⛏️ Sunday 11:00 — auto gather resumed.')

                # Lowest-priority cycle task: gather gold mines on World Map when any
                # configured gather squad (default Squads 2 & 3) is IDLE.
                if not suppress_gather and time.monotonic() >= self._gather_cooldown_until:
                    on_world_map = (
                        frame_cache.find_template(
                            self.matcher,
                            'search_btn.png',
                            threshold=0.80,
                            scan_area=(0, 1180, 130, 1310),
                        )
                        is not None
                    )
                    if on_world_map:
                        with self._config_lock:
                            gather_squads = list(self._gather_squads)
                        idle_squads, gather_tiers = self._get_preemptable_squad_tiers(
                            GatherKind.NORMAL, allowed_squads=gather_squads
                        )
                        returning_gather = gather_tiers[0] if gather_tiers else []
                        if idle_squads or returning_gather:
                            if self.exit_event.is_set():
                                return True
                            print(
                                f"[Engine] Triggering gather "
                                f"(idle squads: {idle_squads}, returning: {returning_gather})"
                            )
                            self._reset_frozen_watchdog()
                            task = self._task_instances['gather']
                            try:
                                try:
                                    gather_ok = task.run(returning_squads=returning_gather)
                                except TypeError:
                                    gather_ok = task.run()
                            finally:
                                if getattr(task, 'logout_detected', False):
                                    _lo_scr = getattr(task, 'logout_screen', None)
                                    task.logout_detected = False
                                    task.logout_screen = None
                                    if not self._logout_locked:
                                        self._handle_logout_detected(_lo_scr, force_hard_stop=True)
                            if self._logout_locked:
                                return
                            if gather_ok:
                                self._consecutive_stuck = 0
                                self.stats.record_gather()
                                dispatched = getattr(task, 'dispatched_squad', None)
                                with self._squad_lock:
                                    if dispatched in self.squad_states:
                                        self.squad_states[dispatched] = TeamState.MOVING
                                        self.squad_gather_kinds[dispatched] = GatherKind.NORMAL
                                        self.squad_status_details[dispatched] = ''
                                        self._squad_ocr_checked_at[dispatched] = time.monotonic()
                                        self._squad_miss_counts[dispatched] = 0
                                        self._squad_state_epoch[dispatched] = self._squad_state_epoch.get(dispatched, 0) + 1
                                self._record_task('gather', task)
                                self._gather_cooldown_until = time.monotonic() + self.GATHER_SUCCESS_COOLDOWN
                            else:
                                self._gather_cooldown_until = time.monotonic() + self.GATHER_FAIL_COOLDOWN
                            self._reset_frozen_watchdog()
                            return
        elif mode == 'safe' and not self.is_fresh_start and self._is_on_launcher(launch_task, screen):
            self.stats.print_stats()
            self.stop_event.set()
            self._notify(
                "⚠️ Game is on launcher — relaunch skipped in 'safe' mode. "
                "Send /start or switch to /recover full."
            )
            self._image_notify('launcher', screen)
            return

        # When game is NOT ready (not launch_ok), run Layer-2 OCR logout guard BEFORE
        # black-frame handling and ExitStuckStateTask so a logout modal missed by template
        # matching is never tapped (and 'off' mode still hard-stops cleanly).
        if not launch_ok and self._check_logout(screen, check_ocr=True):
            self._handle_logout_detected(screen)
            return

        if not launch_ok and is_black:
            if mode == 'off':
                self._handle_stuck_recovery(screen)
                return
            self._consecutive_black_frames += 1
            print(
                f"[-] Black frame detected ({self._consecutive_black_frames}/"
                f"{self.MAX_CONSECUTIVE_BLACK_FRAMES}, mode={mode})"
            )
            if self._consecutive_black_frames >= self.MAX_CONSECUTIVE_BLACK_FRAMES:
                self._handle_stuck_recovery(screen)
            return

        # Game not in the foreground and the icon wasn't found (or healthy idle frame):
        # run ExitStuckStateTask, and escalate via _handle_stuck_recovery on failure.
        exit_stuck_task = ExitStuckStateTask(self.driver)
        if hasattr(exit_stuck_task, 'set_kill_event'):
            exit_stuck_task.set_kill_event(self.kill_event)
        if exit_stuck_task.run(screen=screen):
            thumb_frame = frame_cache.get_gray() if frame_cache.screen is screen else None
            is_frozen = launch_ok and self._update_frozen_watchdog(
                thumb_frame if thumb_frame is not None else screen
            )
            is_idle_probe_due = (
                launch_ok
                and not is_frozen
                and mode != 'off'
                and self._idle_liveness_timeout > 0
                and (time.monotonic() - self._last_liveness_ts) >= self._idle_liveness_timeout
            )
            continuing_frozen_recovery = bool(
                launch_ok and mode == 'full' and self._frozen_recovery_active
            )
            if not is_frozen and not is_idle_probe_due and not continuing_frozen_recovery:
                self._consecutive_stuck = 0
                return
            if is_frozen or is_idle_probe_due or continuing_frozen_recovery:
                now = time.monotonic()
                if is_frozen:
                    self._last_frame_change_ts = now
                self._last_liveness_ts = now
                if self._check_logout(screen, check_ocr=True):
                    self._handle_logout_detected(screen, force_hard_stop=True)
                    return
                if mode != 'off' and self._probe_frozen_screen_via_chat(screen):
                    self._consecutive_stuck = 0
                    return
                probe_frame = self.driver.screenshot()
                check_frame = probe_frame if probe_frame is not None else screen
                is_logout, center_texts = self._check_logout_and_center_ocr(check_frame)
                if is_logout:
                    self._handle_logout_detected(check_frame, force_hard_stop=True)
                    return
                if self._check_maintenance(check_frame, ocr_texts=center_texts):
                    self._handle_maintenance_retry(check_frame)
                    return
                if mode == 'full':
                    if not continuing_frozen_recovery:
                        msg = (
                            '⚠️ Frozen screen detected — initiating recovery...'
                            if is_frozen
                            else '⚠️ Unresponsive screen detected (liveness probe failed) — initiating recovery...'
                        )
                        self._notify(msg)
                        self._image_notify('frozen', check_frame)
                    self._frozen_recovery_active = True
                    self._consecutive_stuck = max(self._consecutive_stuck, 1)
                    self._handle_stuck_recovery(check_frame)
                else:
                    msg = (
                        '⚠️ Frozen screen detected (screen unchanged) — please check emulator.'
                        if is_frozen
                        else '⚠️ Unresponsive screen detected (liveness probe failed) — please check emulator.'
                    )
                    self._notify(msg)
                    self._image_notify('frozen', check_frame)
            return
        self._handle_stuck_recovery(screen)

    def _probe_frozen_screen_via_chat(self, screen) -> bool:
        """Tap the bottom chat bar to test whether a seemingly frozen screen is alive.

        If chat opens (go_back_btn.png appears), tap go_back_btn to return to the map,
        reset the frozen watchdog, and return True."""
        print('[Engine] Suspected frozen screen — probing liveness via chat bar...')
        cx, cy = self.FROZEN_CHAT_PROBE_POS
        try:
            self.driver.tap(cx, cy, jitter=3, sleep_time=0.2)
        except TypeError:
            self.driver.tap(cx, cy)
        self._sleep(self.FROZEN_CHAT_PROBE_WAIT_SECONDS)
        if self.kill_event.is_set():
            raise TaskKilled('task killed during frozen chat probe')
        after = self.driver.screenshot()
        if after is None:
            return False
        go_back_pos = self.matcher.find_template(
            after, os.path.join(ASSETS_DIR, 'go_back_btn.png'), threshold=0.8
        )
        if go_back_pos is not None:
            print('[Engine] Frozen screen probe via chat succeeded — game is alive; returning to map.')
            try:
                self.driver.tap(go_back_pos[0], go_back_pos[1], jitter=2, sleep_time=0.2)
            except TypeError:
                self.driver.tap(go_back_pos[0], go_back_pos[1])
            self._sleep(0.5)
            self._reset_frozen_watchdog()
            return True
        print('[Engine] Frozen screen probe via chat failed — chat did not open.')
        return False

    def _detect_maintenance(self, screen, ocr_texts=None) -> bool:
        """Check center-screen OCR for server maintenance/update keywords."""
        if screen is None:
            return False
        if ocr_texts is not None and self.MAINTENANCE_OCR_SCAN_AREA == self.LOGOUT_OCR_SCAN_AREA:
            texts = ocr_texts
        else:
            try:
                texts = self.ocr_engine.extract_texts(screen, scan_area=self.MAINTENANCE_OCR_SCAN_AREA)
            except Exception as e:
                print(f"[-] Maintenance OCR check error: {e}")
                texts = []
        for text in texts or ():
            lower = str(text).lower()
            for kw in self.MAINTENANCE_OCR_KEYWORDS:
                if kw.lower() in lower:
                    print(f"[Engine] Detected server maintenance/update via OCR keyword {kw!r} in {text!r}")
                    return True
        return False

    def _tap_maintenance_confirm(self, screen):
        """Find and tap the Confirm button on a server maintenance/update dialog."""
        confirm_pos = None
        if screen is not None:
            find_any = getattr(self.ocr_engine, 'find_any_keyword_center', None)
            used_single_pass = False
            if callable(find_any):
                try:
                    pos = find_any(
                        screen,
                        self.MAINTENANCE_CONFIRM_KEYWORDS,
                        scan_area=self.MAINTENANCE_CONFIRM_SCAN_AREA,
                        case_sensitive=False,
                    )
                    used_single_pass = True
                    if pos is not None and len(pos) == 2:
                        confirm_pos = (int(pos[0]), int(pos[1]))
                        print(f"[Engine] Maintenance popup: tapping confirm at {confirm_pos}...")
                except TypeError:
                    used_single_pass = False
                except Exception:
                    used_single_pass = True
            if not used_single_pass:
                get_pos = getattr(self.ocr_engine, 'get_text_position', None)
                if callable(get_pos):
                    for kw in self.MAINTENANCE_CONFIRM_KEYWORDS:
                        try:
                            try:
                                xyxy = get_pos(
                                    screen,
                                    kw,
                                    scan_area=self.MAINTENANCE_CONFIRM_SCAN_AREA,
                                    case_sensitive=False,
                                )
                            except TypeError:
                                xyxy = get_pos(screen, kw, scan_area=self.MAINTENANCE_CONFIRM_SCAN_AREA)
                        except Exception:
                            xyxy = None
                        if xyxy is not None and len(xyxy) == 4:
                            confirm_pos = (
                                (int(xyxy[0]) + int(xyxy[2])) // 2,
                                (int(xyxy[1]) + int(xyxy[3])) // 2,
                            )
                            print(f"[Engine] Maintenance popup: tapping '{kw}' at {confirm_pos}...")
                            break
        if confirm_pos is None:
            confirm_pos = self.MAINTENANCE_CONFIRM_FALLBACK_POS
            print(f"[Engine] Maintenance popup: tapping fallback Confirm at {confirm_pos}...")
        try:
            self.driver.tap(confirm_pos[0], confirm_pos[1], jitter=2, sleep_time=0.2)
        except TypeError:
            self.driver.tap(confirm_pos[0], confirm_pos[1])
        return confirm_pos

    def _handle_maintenance_retry(self, screen) -> bool:
        """Tap Confirm on maintenance/update dialog, wait up to 2m for reload, else retry every 10m
        without consuming MAX_RESTARTS_PER_HOUR."""
        mode = self.recover_mode
        interval = max(0.0, float(self.MAINTENANCE_RETRY_INTERVAL_SECONDS))
        confirm_wait = max(0.0, float(self.MAINTENANCE_CONFIRM_WAIT_SECONDS))
        mins = max(1, int(round(interval / 60.0))) if interval >= 60.0 else 0
        interval_label = f"{mins} min" if mins else f"{interval:.0f}s"

        with self._config_lock:
            pkg = self._game_package

        if mode == 'off':
            self._notify(
                "🛠️ Server maintenance/update detected — waiting (recover=off, auto-recovery disabled)."
            )
            self._image_notify('maintenance', screen)
            self._reset_frozen_watchdog()
            return False

        # Step 1: Tap Confirm on the maintenance/update dialog and wait briefly for client reload.
        self._tap_maintenance_confirm(screen)
        self._notify(
            "🛠️ Server maintenance/update detected — tapped Confirm; waiting for reload "
            f"(will retry in {interval_label} if still updating, does not count toward restart limit)."
        )
        self._image_notify('maintenance', screen)

        launch_task = GameLaunchTask(self.driver)
        if hasattr(launch_task, 'set_kill_event'):
            launch_task.set_kill_event(self.kill_event)

        if confirm_wait > 0:
            confirm_deadline = time.monotonic() + confirm_wait
            while time.monotonic() < confirm_deadline and not (
                self.exit_event.is_set() or self.stop_event.is_set() or self.pause_event.is_set()
            ):
                if self.kill_event.is_set():
                    raise TaskKilled('task killed during maintenance confirm wait')
                wait_s = min(5.0, max(0.0, confirm_deadline - time.monotonic()))
                if wait_s > 0:
                    self._sleep(wait_s)
                if self.exit_event.is_set() or self.stop_event.is_set() or self.pause_event.is_set():
                    return False
                if self.kill_event.is_set():
                    raise TaskKilled('task killed during maintenance confirm wait')
                frame = self.driver.screenshot()
                if frame is None:
                    continue
                is_logout, center_texts = self._check_logout_and_center_ocr(frame)
                if is_logout:
                    self._handle_logout_detected(frame, force_hard_stop=True)
                    return False
                if (
                    hasattr(launch_task, '_is_game_ready')
                    and launch_task._is_game_ready(frame)
                    and not self._check_maintenance(frame, ocr_texts=center_texts)
                ):
                    self._consecutive_stuck = 0
                    self._consecutive_black_frames = 0
                    self._reset_frozen_watchdog()
                    self.is_fresh_start = False
                    self._notify('✅ Game recovered after tapping Confirm on maintenance dialog — resuming auto loop.')
                    return True

        if mode != 'full' or not pkg or not hasattr(self.driver, 'restart_app'):
            self._reset_frozen_watchdog()
            return False

        # Step 2: Still updating — wait 10 min and restart app without counting toward MAX_RESTARTS_PER_HOUR.
        wait_deadline = time.monotonic() + interval
        while True:
            if self.exit_event.is_set() or self.stop_event.is_set() or self.pause_event.is_set():
                return False
            if self.kill_event.is_set():
                raise TaskKilled('task killed during maintenance wait')
            remaining = wait_deadline - time.monotonic()
            if remaining <= 0:
                break
            self._sleep(min(5.0, remaining))

        if self.exit_event.is_set() or self.stop_event.is_set() or self.pause_event.is_set():
            return False
        if self.kill_event.is_set():
            raise TaskKilled('task killed during maintenance wait')

        pre_frame = self.driver.screenshot()
        if pre_frame is not None and self._check_logout(pre_frame, check_ocr=True):
            self._handle_logout_detected(pre_frame, force_hard_stop=True)
            return False

        self._notify(f"🔄 Maintenance retry: restarting {pkg}...")
        self.driver.restart_app(pkg)

        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline and not (
            self.exit_event.is_set() or self.stop_event.is_set() or self.pause_event.is_set()
        ):
            if self.kill_event.is_set():
                raise TaskKilled('task killed during maintenance restart wait')
            wait_s = min(5.0, max(0.0, deadline - time.monotonic()))
            if wait_s > 0:
                self._sleep(wait_s)
            if self.exit_event.is_set() or self.stop_event.is_set() or self.pause_event.is_set():
                return False
            if self.kill_event.is_set():
                raise TaskKilled('task killed during maintenance restart wait')
            frame = self.driver.screenshot()
            if frame is None:
                continue
            is_logout, center_texts = self._check_logout_and_center_ocr(frame)
            if is_logout:
                self._handle_logout_detected(frame, force_hard_stop=True)
                return False
            if (
                hasattr(launch_task, '_is_game_ready')
                and launch_task._is_game_ready(frame)
                and not self._check_maintenance(frame, ocr_texts=center_texts)
            ):
                self._consecutive_stuck = 0
                self._consecutive_black_frames = 0
                self._reset_frozen_watchdog()
                self.is_fresh_start = False
                self._notify('✅ Game restarted and recovered after maintenance — resuming auto loop.')
                return True

        # Still under maintenance or not yet ready: reset stuck counter so next cycle retries cleanly
        self._consecutive_stuck = 0
        self._consecutive_black_frames = 0
        self._reset_frozen_watchdog()
        self._notify(
            f"🛠️ Game not ready after maintenance restart — will check again in {interval_label}."
        )
        return False

    def _detect_logout(self, screen, check_ocr: bool = False) -> bool:
        if screen is None:
            return False
        pos = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'logout_notification.png'))
        if pos:
            print('[Engine] Detected logout state via logout_notification.png')
            return True
        if check_ocr:
            try:
                texts = self.ocr_engine.extract_texts(screen, scan_area=self.LOGOUT_OCR_SCAN_AREA)
            except Exception as e:
                print(f"[-] Logout OCR guard error: {e}")
                texts = []
            for text in texts or ():
                lower = str(text).lower()
                for kw in self.LOGOUT_OCR_KEYWORDS:
                    if kw.lower() in lower:
                        print(f"[Engine] Detected logout state via OCR keyword {kw!r} in {text!r}")
                        return True
        return False
