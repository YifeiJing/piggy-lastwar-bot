# -*- coding: utf-8 -*-
"""Automated VS Records capture and in-game group chat upload task."""
from copy import deepcopy
from datetime import date, datetime, time as dt_time, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from difflib import SequenceMatcher
import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.atomic_io import atomic_write_json
from core.cancel import TaskKilled
from vision.matcher import TemplateMatcher
from vision.ocr import OCREngine, _box_to_xyxy, _crop_image


JST = timezone(timedelta(hours=9))

DEFAULT_CHAT_NAME = 'VS Records'
DEFAULT_GALLERY_SUBDIR = 'vs_records'
DEFAULT_ALLIANCE_SCORE_MAX = 7_200_000
DEFAULT_WEEKLY_TOP_RANK = 30
DEFAULT_CONTRIBUTE_TOP_RANK = 30
DEFAULT_CONTRIBUTE_SCORE_MIN = 40_000
DEFAULT_GUARD_MINUTES = 15
DEFAULT_PRE_WAIT_MINUTES = 5

DEFAULT_VS_SCHEDULE = {
    'daily': {
        'weekdays': [2, 3, 4, 5, 6],  # ISO Tue..Sat
        'time': '12:00',
        'target_day': 'previous_day',
        'stages': ['daily'],
        'cutoff': None,
        'valid_until_next_day': '10:50',
    },
    'sat_weekly': {
        'weekdays': [6],  # ISO Sat
        'time': '10:50',
        'stages': ['weekly', 'contribute'],
        'cutoff': '10:59:45',
    },
    'sun_close': {
        'weekdays': [7],  # ISO Sun
        'time': '10:50',
        'target_day': 'current_day',
        'stages': ['daily', 'weekly', 'contribute', 'contribute_unqualified'],
        'cutoff': '10:59:45',
    },
}

MANUAL_ONLY_VS_SLOTS = {
    'contribute': {
        'stages': ['contribute', 'contribute_unqualified'],
    },
    'contribute_unqualified': {
        'stages': ['contribute_unqualified'],
    },
}

# Verified screen regions for 900x1600 Last War portrait layout
VS_TOP_TABS_AREA = (10, 100, 620, 220)
VS_WEEKDAY_TABS_AREA = (20, 215, 880, 290)
VS_MY_ALLIANCE_CHECKBOX_AREA = (760, 1435, 880, 1525)
VS_MY_ALLIANCE_TAP_POS = (826, 1481)

# Excludes header and pinned bottom "My Rank" row
DAILY_LIST_AREA = (0, 355, 900, 1205)
WEEKLY_LIST_AREA = (0, 270, 900, 1215)
CONTRIBUTE_LIST_AREA = (0, 260, 900, 1220)

ALLIANCE_MENU_BUTTONS_AREA = (40, 700, 860, 1420)
CHAT_BAR_POS = (400, 1500)
CHAT_TOP_TAB_AREA = (0, 115, 900, 205)
CHAT_PRIVATE_LIST_AREA = (100, 220, 880, 1450)
CHAT_TITLE_AREA = (100, 90, 800, 210)
CHAT_INPUT_FALLBACK_POS = (280, 1290)
CHAT_SEND_FALLBACK_POS = (815, 1290)

DEFAULT_ALBUM_GRID = {
    'start_x': 110,
    'start_y': 1143,
    'dx': 227,
    'dy': 227,
    'cols': 4,
    'rows_per_page': 2,
}

WEEKDAY_TAB_TEXTS = {
    1: '星期一',
    2: '星期二',
    3: '星期三',
    4: '星期四',
    5: '星期五',
    6: '星期六',
}

WEEKDAY_NAMES_ZH = {
    **WEEKDAY_TAB_TEXTS,
    7: '星期日',
}

WEEKDAY_TAB_OCR_ALIASES = {
    1: ('星期一', '星期-', '星期1'),
    2: ('星期二',),
    3: ('星期三',),
    4: ('星期四',),
    5: ('星期五',),
    6: ('星期六',),
}

DAILY_RANK_TAB_OCR_ALIASES = ('当日排名', '当目排名', '當日排名')
WEEKLY_RANK_TAB_OCR_ALIASES = ('本周排名', '本週排名')
CONTRIBUTE_TAB_OCR_ALIASES = ('捐献', '捐獻')
WEEKLY_PERIOD_OCR_ALIASES = ('每周', '每週')

WEEKDAY_SLUGS = {
    1: 'mon',
    2: 'tue',
    3: 'wed',
    4: 'thu',
    5: 'fri',
    6: 'sat',
    7: 'sun',
}

WEEKDAY_NAMES_EN = {
    1: 'Monday',
    2: 'Tuesday',
    3: 'Wednesday',
    4: 'Thursday',
    5: 'Friday',
    6: 'Saturday',
    7: 'Sunday',
}

WEEKDAY_SHORT_EN = {
    1: 'Mon',
    2: 'Tue',
    3: 'Wed',
    4: 'Thu',
    5: 'Fri',
    6: 'Sat',
    7: 'Sun',
}

STAGE_ORDER = ('daily', 'weekly', 'contribute', 'contribute_unqualified')

STAGE_PROGRESS_LABELS = {
    'daily': 'VS daily',
    'weekly': 'VS weekly',
    'contribute': 'Alliance contribute',
    'contribute_unqualified': 'Alliance contribute unqualified',
}

STAGE_CHAT_LABELS = {
    'daily': ('daily VS records', 'daily screenshots'),
    'weekly': ('weekly VS records', 'weekly screenshots'),
    'contribute': ('alliance contribute records', 'alliance contribute screenshots'),
    'contribute_unqualified': (
        'alliance contribute unqualified records',
        'alliance contribute unqualified screenshots',
    ),
}

TEMPLATE_VS_ENTRY_LEAGUE = 'vs_entry_league.png'
TEMPLATE_VS_ENTRY_NORMAL = 'vs_entry_normal.png'
TEMPLATE_VS_RANK_ENTRY = 'vs_rank_entry.png'
TEMPLATE_VS_MY_ALLIANCE_CHECKED = 'vs_my_alliance_checked.png'
TEMPLATE_VS_MY_ALLIANCE_UNCHECKED = 'vs_my_alliance_unchecked.png'
TEMPLATE_ALLIANCE_ENTRY = 'alliance_entry.png'
TEMPLATE_CHAT_PLUS_BTN = 'chat_plus_btn.png'
TEMPLATE_CHAT_ALBUM_BTN = 'chat_album_btn.png'
TEMPLATE_CHAT_ALBUM_SEND_BTN = 'chat_send_confirm_btn.png'
TEMPLATE_CHAT_INPUT_BOX = 'chat_input_box.png'
TEMPLATE_SEND_MSG_BTN = 'send_msg_btn.png'
TEMPLATE_BASE_RELOCATED_POPUP = 'base_relocated_popup.png'
TEMPLATE_WORLD_BTN = 'world_btn.png'
TEMPLATE_BASE_BTN = 'base_btn.png'
TEMPLATE_GO_BACK_BTN = 'go_back_btn.png'
TEMPLATE_GENERAL_CLOSE_BTN = 'general_close_btn.png'


class VSRecordsError(RuntimeError):
    """Base error raised when VS Records automation encounters a fatal step error."""


class VSBaseRelocatedError(VSRecordsError):
    """Raised immediately if base_relocated_popup is detected mid-VS."""


class VSCutoffReached(Exception):
    """Internal control-flow signal when slot cutoff time (e.g. 10:59:45 JST) arrives."""


def to_jst(dt: Optional[datetime] = None) -> datetime:
    """Return an explicit JST-aware datetime (UTC+9)."""
    if dt is None:
        return datetime.now(JST)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=JST)
    return dt.astimezone(JST)


def _parse_hhmmss(value: str) -> dt_time:
    parts = [int(p) for p in str(value).strip().split(':')]
    if len(parts) == 2:
        return dt_time(parts[0], parts[1], 0)
    if len(parts) == 3:
        return dt_time(parts[0], parts[1], parts[2])
    raise ValueError(f'Invalid time spec: {value!r}')


def normalize_vs_config(raw_cfg: Optional[dict]) -> dict:
    """Merge user account vs_records config with defaults."""
    cfg = deepcopy(raw_cfg) if isinstance(raw_cfg, dict) else {}
    sched_raw = cfg.get('schedule') if isinstance(cfg.get('schedule'), dict) else {}
    schedule = {}
    for name, defaults in DEFAULT_VS_SCHEDULE.items():
        merged_slot = deepcopy(defaults)
        if isinstance(sched_raw.get(name), dict):
            merged_slot.update(deepcopy(sched_raw[name]))
        schedule[name] = merged_slot
    for extra_name, extra_val in sched_raw.items():
        if extra_name not in schedule and isinstance(extra_val, dict):
            schedule[extra_name] = deepcopy(extra_val)

    album_grid = deepcopy(DEFAULT_ALBUM_GRID)
    if isinstance(cfg.get('album_grid'), dict):
        album_grid.update(cfg['album_grid'])

    return {
        'enabled': bool(cfg.get('enabled', False)),
        'chat_name': str(cfg.get('chat_name', DEFAULT_CHAT_NAME) or DEFAULT_CHAT_NAME),
        'alliance_score_max': float(cfg.get('alliance_score_max', DEFAULT_ALLIANCE_SCORE_MAX)),
        'weekly_top_rank': int(cfg.get('weekly_top_rank', DEFAULT_WEEKLY_TOP_RANK)),
        'contribute_top_rank': int(cfg.get('contribute_top_rank', DEFAULT_CONTRIBUTE_TOP_RANK)),
        'contribute_score_min': float(cfg.get('contribute_score_min', DEFAULT_CONTRIBUTE_SCORE_MIN)),
        'guard_minutes': int(cfg.get('guard_minutes', DEFAULT_GUARD_MINUTES)),
        'pre_wait_minutes': int(cfg.get('pre_wait_minutes', DEFAULT_PRE_WAIT_MINUTES)),
        'mumu_shared_dir': cfg.get('mumu_shared_dir'),
        'gallery_subdir': str(cfg.get('gallery_subdir', DEFAULT_GALLERY_SUBDIR) or DEFAULT_GALLERY_SUBDIR),
        'album_grid': album_grid,
        'schedule': schedule,
    }


def get_week_monday_date(dt_jst: datetime) -> date:
    """Return the ISO Monday date for the week containing dt_jst."""
    d = to_jst(dt_jst).date()
    return d - timedelta(days=d.isoweekday() - 1)


def resolve_target_vs_weekday(slot_start_jst: datetime, target_day_mode: str) -> int:
    """Resolve target VS tab weekday (1=Mon..6=Sat) respecting 11:00 JST server reset.

    Game day runs 11:00 JST -> next day 11:00 JST:
    - Tue..Sat 12:00 with 'previous_day' -> Mon..Fri (1..5)
    - Sun 10:50 with 'current_day' -> still Saturday's game day (6 = 星期六)
    """
    jst = to_jst(slot_start_jst)
    game_date = jst.date() if jst.time() >= dt_time(11, 0, 0) else (jst.date() - timedelta(days=1))
    game_wd = game_date.isoweekday()
    if str(target_day_mode) == 'previous_day':
        prev_date = game_date - timedelta(days=1)
        wd = prev_date.isoweekday()
    else:
        wd = game_wd
    if wd == 7:
        wd = 6
    return wd


def resolve_target_vs_date(slot_start_jst: datetime, target_day_mode: str) -> date:
    """Return the calendar date (game day date) corresponding to the target VS tab."""
    jst = to_jst(slot_start_jst)
    game_date = jst.date() if jst.time() >= dt_time(11, 0, 0) else (jst.date() - timedelta(days=1))
    if str(target_day_mode) == 'previous_day':
        return game_date - timedelta(days=1)
    return game_date


def parse_vs_score(text: str) -> Optional[float]:
    """Parse a VS score token (exact integers or compact M/K/万/萬 suffixes)."""
    if not text:
        return None
    cleaned = str(text).strip().replace(',', '').replace(' ', '')
    m = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)\s*([MmKk万萬])?', cleaned)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    suffix = m.group(2)
    if suffix in ('M', 'm'):
        return val * 1_000_000.0
    if suffix in ('K', 'k'):
        return val * 1_000.0
    if suffix in ('万', '萬'):
        return val * 10_000.0
    return val


def parse_rank_number(text: str) -> Optional[int]:
    """Parse an integer rank token from the left rank column."""
    if not text:
        return None
    cleaned = str(text).strip()
    if not re.fullmatch(r'\d{1,4}', cleaned):
        return None
    val = int(cleaned)
    return val if val >= 1 else None


def format_vs_score_millions(score: float, threshold: Optional[float] = None) -> str:
    """Format a numeric VS score in millions (`x.xxM`) with ROUND_HALF_UP.

    When `threshold` is provided and `score < threshold`, increases decimal
    precision (up to 6 digits) until the rounded value stays strictly below
    `threshold` so values like 7,198,500 never display as `7.20M`.
    """
    val_int = int(round(float(score)))
    val_m = Decimal(val_int) / Decimal(1_000_000)
    decimals = 2
    if threshold is not None:
        thresh_int = int(round(float(threshold)))
        if val_int < thresh_int:
            thresh_m = Decimal(thresh_int) / Decimal(1_000_000)
            while decimals < 6:
                q = Decimal(10) ** (-decimals)
                if val_m.quantize(q, rounding=ROUND_HALF_UP) < thresh_m:
                    break
                decimals += 1
    q = Decimal(10) ** (-decimals)
    rounded = val_m.quantize(q, rounding=ROUND_HALF_UP)
    return f'{rounded:.{decimals}f}M'


def _atomic_write_json(path: str, payload: dict) -> None:
    """Write JSON atomically via shared core.atomic_io with fsync and Windows retry."""
    atomic_write_json(
        path,
        payload,
        indent=2,
        ensure_ascii=False,
        prefix='.vs_json_',
        suffix='.tmp',
        fsync=True,
        retry_permission_error=True,
    )


def _load_json_dict(path: str) -> dict:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


class VSRecordsStateStore:
    """Atomic JSON persistence for VS Records capture/upload progress."""

    def __init__(self, state_path: str):
        self.state_path = str(state_path)

    def load(self) -> dict:
        if not os.path.exists(self.state_path):
            return {'version': 1, 'active_slot': None, 'completed_slots': {}}
        try:
            with open(self.state_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError('Invalid state JSON root')
            data.setdefault('version', 1)
            data.setdefault('active_slot', None)
            data.setdefault('completed_slots', {})
            return data
        except Exception:
            return {'version': 1, 'active_slot': None, 'completed_slots': {}}

    def save(self, state: dict) -> None:
        atomic_write_json(
            self.state_path,
            state,
            indent=2,
            ensure_ascii=False,
            prefix='.vs_state_',
            suffix='.tmp',
            fsync=True,
            retry_permission_error=True,
        )

    def is_slot_completed(self, slot_key: str) -> bool:
        data = self.load()
        return str(slot_key) in data.get('completed_slots', {})

    @staticmethod
    def _data_has_pending_uploads(data: dict) -> bool:
        if not isinstance(data, dict):
            return False
        active = data.get('active_slot')
        if not isinstance(active, dict):
            return False
        images = active.get('images') or []
        if any(not img.get('sent', False) for img in images):
            return True
        txt = active.get('text_messages') or {}
        stages = active.get('stages') or {}
        for st_name in STAGE_ORDER:
            if st_name not in stages:
                continue
            st_info = stages.get(st_name) or {}
            if st_name in ('daily', 'contribute_unqualified') and st_info.get('all_reached'):
                if not txt.get(f'{st_name}_all_reached_sent', False):
                    return True
                continue
            if not any(img.get('stage') == st_name for img in images):
                continue
            if not txt.get(f'{st_name}_finish_sent', False):
                return True
            if not txt.get(f'{st_name}_summary_sent', True):
                return True
            if st_name == 'daily' and not txt.get('daily_merged_summary_sent', True):
                return True
        return False

    def has_pending_uploads(self) -> bool:
        return self._data_has_pending_uploads(self.load())

    @staticmethod
    def _parse_slot_dt(slot_key: str, entry: dict) -> Optional[datetime]:
        for field in ('completed_at', 'started_at'):
            raw = entry.get(field) if isinstance(entry, dict) else None
            if raw:
                try:
                    return to_jst(datetime.fromisoformat(str(raw)))
                except Exception:
                    pass
        m = re.search(r'(\d{4}-\d{2}-\d{2})', str(slot_key or ''))
        if m:
            try:
                d = date.fromisoformat(m.group(1))
                return datetime.combine(d, dt_time(23, 59, 59), tzinfo=JST)
            except ValueError:
                pass
        return None

    def prune_old_slots(
        self,
        max_age_days: float = 30,
        now_jst: Optional[datetime] = None,
    ) -> int:
        """Remove completed (and non-pending expired) VS slots older than max_age_days."""
        if not os.path.exists(self.state_path):
            return 0
        ref_jst = to_jst(now_jst)
        cutoff_dt = ref_jst - timedelta(days=float(max_age_days))
        data = self.load()
        pruned = 0

        completed = data.get('completed_slots')
        if isinstance(completed, dict):
            kept_completed = {}
            for key, entry in completed.items():
                slot_dt = self._parse_slot_dt(key, entry)
                if slot_dt is not None and slot_dt < cutoff_dt:
                    pruned += 1
                else:
                    kept_completed[key] = entry
            data['completed_slots'] = kept_completed

        active = data.get('active_slot')
        if isinstance(active, dict) and not self._data_has_pending_uploads(data):
            act_dt = self._parse_slot_dt(active.get('slot_key', ''), active)
            if act_dt is not None and act_dt < cutoff_dt:
                data['active_slot'] = None
                pruned += 1

        if pruned > 0:
            self.save(data)
        return pruned


def cleanup_old_vs_records(
    vs_records_dir: str,
    max_age_days: float = 30,
    now: Optional[float] = None,
) -> int:
    """Delete regular non-hidden files older than max_age_days under vs_records/ and empty week_* dirs."""
    if not vs_records_dir or not os.path.isdir(vs_records_dir):
        return 0
    cutoff = (time.time() if now is None else float(now)) - float(max_age_days) * 86400.0
    removed = 0
    try:
        with os.scandir(vs_records_dir) as top_entries:
            entries_list = list(top_entries)
    except OSError:
        return 0

    for entry in entries_list:
        if entry.name.startswith('.'):
            continue
        try:
            if entry.is_symlink():
                continue
            if entry.is_file(follow_symlinks=False):
                if entry.stat(follow_symlinks=False).st_mtime < cutoff:
                    os.remove(entry.path)
                    removed += 1
            elif entry.is_dir(follow_symlinks=False) and entry.name.startswith('week_'):
                try:
                    with os.scandir(entry.path) as sub_entries:
                        for sub in list(sub_entries):
                            if sub.name.startswith('.'):
                                continue
                            try:
                                if not sub.is_file(follow_symlinks=False):
                                    continue
                                if sub.stat(follow_symlinks=False).st_mtime < cutoff:
                                    os.remove(sub.path)
                                    removed += 1
                            except OSError:
                                continue
                    if not os.listdir(entry.path):
                        os.rmdir(entry.path)
                except OSError:
                    continue
        except OSError:
            continue

    if removed > 0:
        print(
            f"[*] [alt] Cleanup: removed {removed} VS screenshot(s) older than {int(max_age_days)} days."
        )
    return removed


def build_slot_instances_around(now_jst: datetime, vs_cfg: dict) -> List[dict]:
    """Enumerate VS slot instances from 2 days back through 2 days ahead in JST."""
    jst = to_jst(now_jst)
    cfg = normalize_vs_config(vs_cfg)
    if not cfg.get('enabled'):
        return []
    base_date = jst.date()
    instances: List[dict] = []
    pre_wait_delta = timedelta(minutes=max(0, int(cfg.get('pre_wait_minutes', 5))))
    for day_offset in range(-3, 4):
        d = base_date + timedelta(days=day_offset)
        iso_wd = d.isoweekday()
        for slot_name, slot_cfg in cfg['schedule'].items():
            weekdays = [int(w) for w in slot_cfg.get('weekdays', [])]
            if iso_wd not in weekdays:
                continue
            start_t = _parse_hhmmss(slot_cfg.get('time', '12:00'))
            start_dt = datetime.combine(d, start_t, tzinfo=JST)
            cutoff_str = slot_cfg.get('cutoff')
            cutoff_dt = (
                datetime.combine(d, _parse_hhmmss(cutoff_str), tzinfo=JST)
                if cutoff_str else None
            )
            valid_next_str = slot_cfg.get('valid_until_next_day')
            if valid_next_str:
                end_dt = datetime.combine(d + timedelta(days=1), _parse_hhmmss(valid_next_str), tzinfo=JST)
            elif cutoff_dt is not None:
                end_dt = cutoff_dt
            else:
                end_dt = datetime.combine(d + timedelta(days=1), dt_time(10, 50, 0), tzinfo=JST)
            target_mode = str(slot_cfg.get('target_day', 'current_day'))
            stages_list = list(slot_cfg.get('stages', ['daily']))
            uses_vs_tabs = any(st in ('daily', 'weekly') for st in stages_list)
            target_wd = (
                resolve_target_vs_weekday(start_dt, target_mode)
                if uses_vs_tabs
                else d.isoweekday()
            )
            target_d = (
                resolve_target_vs_date(start_dt, target_mode)
                if uses_vs_tabs
                else d
            )
            instances.append({
                'slot_key': f'{slot_name}:{d.isoformat()}',
                'slot_name': slot_name,
                'date': d,
                'start_dt': start_dt,
                'early_dt': start_dt - pre_wait_delta,
                'end_dt': end_dt,
                'cutoff_dt': cutoff_dt,
                'stages': stages_list,
                'target_day_mode': target_mode,
                'target_weekday': target_wd,
                'target_date': target_d,
                'week_monday': get_week_monday_date(start_dt).isoformat(),
            })
    instances.sort(key=lambda item: (item['start_dt'], item['slot_name']))
    return instances


def build_forced_vs_slot(
    now_jst: datetime,
    vs_cfg: dict,
    forced_slot: str = 'auto',
    target_day_override: Optional[str] = None,
    is_test: bool = False,
) -> Optional[dict]:
    """Build a VS slot instance for a manual forced run (ignores completion & cutoff)."""
    jst = to_jst(now_jst)
    cfg = normalize_vs_config(vs_cfg)
    slot_name = str(forced_slot or 'auto').strip()
    if slot_name == 'auto':
        instances = build_slot_instances_around(jst, {**cfg, 'enabled': True})
        chosen = None
        for inst in instances:
            if inst['start_dt'] <= jst < inst['end_dt']:
                chosen = dict(inst)
                break
        if chosen is None:
            for inst in instances:
                if inst['early_dt'] <= jst < inst['start_dt']:
                    chosen = dict(inst)
                    break
        if chosen is not None:
            if target_day_override:
                chosen['target_day_mode'] = str(target_day_override)
                chosen['target_weekday'] = resolve_target_vs_weekday(jst, chosen['target_day_mode'])
                chosen['target_date'] = resolve_target_vs_date(jst, chosen['target_day_mode'])
            if is_test:
                chosen['slot_key'] = f"test:{chosen['slot_name']}:{jst.strftime('%Y-%m-%d_%H%M%S')}"
            chosen['wait_seconds'] = 0.0
            chosen['cutoff_dt'] = None
            chosen['forced'] = True
            chosen['is_test'] = bool(is_test)
            return chosen
        slot_name = 'daily'

    slot_cfg = cfg['schedule'].get(slot_name)
    if not isinstance(slot_cfg, dict):
        slot_cfg = MANUAL_ONLY_VS_SLOTS.get(slot_name)
    if not isinstance(slot_cfg, dict):
        return None

    target_mode = str(target_day_override or slot_cfg.get('target_day', 'current_day'))
    stages_list = list(slot_cfg.get('stages', ['daily']))
    uses_vs_tabs = any(st in ('daily', 'weekly') for st in stages_list)
    d = jst.date()
    slot_key = (
        f"test:{slot_name}:{jst.strftime('%Y-%m-%d_%H%M%S')}"
        if is_test
        else f'{slot_name}:{d.isoformat()}'
    )
    return {
        'slot_key': slot_key,
        'slot_name': slot_name,
        'date': d,
        'start_dt': jst,
        'early_dt': jst,
        'end_dt': jst + timedelta(days=1),
        'cutoff_dt': None,
        'stages': stages_list,
        'target_day_mode': target_mode,
        'target_weekday': resolve_target_vs_weekday(jst, target_mode) if uses_vs_tabs else d.isoweekday(),
        'target_date': resolve_target_vs_date(jst, target_mode) if uses_vs_tabs else d,
        'week_monday': get_week_monday_date(jst).isoformat(),
        'wait_seconds': 0.0,
        'forced': True,
        'is_test': bool(is_test),
    }


def resolve_due_vs_slot(
    now_jst: datetime,
    vs_cfg: dict,
    state_store: Optional[VSRecordsStateStore] = None,
    forced_slot: Optional[str] = None,
    target_day_override: Optional[str] = None,
    is_test: bool = False,
) -> Optional[dict]:
    """Return the currently due/active (or pre-wait) VS slot instance, or None."""
    jst = to_jst(now_jst)
    cfg = normalize_vs_config(vs_cfg)
    if not cfg.get('enabled') and not forced_slot:
        return None
    if forced_slot:
        return build_forced_vs_slot(
            jst,
            cfg,
            forced_slot=forced_slot,
            target_day_override=target_day_override,
            is_test=is_test,
        )

    completed = state_store.load().get('completed_slots', {}) if state_store else {}
    instances = build_slot_instances_around(jst, cfg)

    # Prefer active window [start_dt, end_dt) first, then pre-wait window [early_dt, start_dt)
    for inst in instances:
        if inst['slot_key'] in completed:
            continue
        if inst['start_dt'] <= jst < inst['end_dt']:
            inst['wait_seconds'] = 0.0
            return inst

    for inst in instances:
        if inst['slot_key'] in completed:
            continue
        if inst['early_dt'] <= jst < inst['start_dt']:
            inst['wait_seconds'] = max(0.0, (inst['start_dt'] - jst).total_seconds())
            return inst

    return None


def compute_next_vs_entries(
    now_jst: datetime,
    vs_cfg: dict,
    state_store: Optional[VSRecordsStateStore] = None,
    horizon_hours: float = 28.0,
) -> List[dict]:
    """Compute pinned upcoming VS schedule entries [{'ts', 'reason', 'pin'}]."""
    jst = to_jst(now_jst)
    cfg = normalize_vs_config(vs_cfg)
    if not cfg.get('enabled'):
        return []
    completed = state_store.load().get('completed_slots', {}) if state_store else {}
    horizon_end = jst + timedelta(hours=max(1.0, float(horizon_hours)))
    entries: List[dict] = []
    for inst in build_slot_instances_around(jst, cfg):
        if inst['slot_key'] in completed:
            continue
        # If slot is already active now (not yet run), don't emit future ts in past;
        # emit future slots cleanly within horizon_end.
        if jst < inst['start_dt'] <= horizon_end:
            entries.append({
                'ts': inst['start_dt'].timestamp(),
                'reason': f"VS {inst['slot_name']}",
                'pin': True,
            })
    return entries


def is_in_vs_gather_guard(
    now_jst: datetime,
    vs_cfg: dict,
    state_store: Optional[VSRecordsStateStore] = None,
) -> Optional[dict]:
    """Return the upcoming uncompleted VS slot blocking Gather if within guard_minutes."""
    jst = to_jst(now_jst)
    cfg = normalize_vs_config(vs_cfg)
    if not cfg.get('enabled'):
        return None
    guard_sec = max(0, int(cfg.get('guard_minutes', DEFAULT_GUARD_MINUTES))) * 60.0
    if guard_sec <= 0:
        return None
    completed = state_store.load().get('completed_slots', {}) if state_store else {}
    for inst in build_slot_instances_around(jst, cfg):
        if inst['slot_key'] in completed:
            continue
        delta = (inst['start_dt'] - jst).total_seconds()
        if 0.0 < delta <= guard_sec:
            return inst
    return None


class VSRecordsTask:
    """Executes VS Daily/Weekly/Alliance Contribution captures and chat uploads."""

    def __init__(
        self,
        driver,
        vs_cfg: dict,
        assets_dir: str,
        vs_output_dir: str,
        state_path: str,
        matcher: Optional[TemplateMatcher] = None,
        ocr_engine: Optional[OCREngine] = None,
        stop_event: Optional[threading.Event] = None,
        sleep_fn: Optional[Callable[[float], bool]] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        logger=None,
        user_id: str = 'alt1',
        notify_fn: Optional[Callable[[str], Any]] = None,
        will_retry_on_error: bool = False,
        supervisor_stop_fn: Optional[Callable[[], bool]] = None,
        phase_cb: Optional[Callable[[Optional[str]], None]] = None,
    ):
        self.driver = driver
        self.cfg = normalize_vs_config(vs_cfg)
        self.assets_dir = str(assets_dir)
        self.vs_output_dir = str(vs_output_dir)
        self.state_store = VSRecordsStateStore(state_path)
        self.matcher = matcher if matcher is not None else TemplateMatcher()
        self.ocr_engine = ocr_engine if ocr_engine is not None else OCREngine.shared()
        self.stop_event = stop_event
        self._sleep_fn = sleep_fn
        self._now_fn = now_fn if now_fn is not None else (lambda: datetime.now(JST))
        self.logger = logger
        self.user_id = str(user_id or 'alt1')
        self.notify_fn = notify_fn
        self.will_retry_on_error = bool(will_retry_on_error)
        self.supervisor_stop_fn = supervisor_stop_fn
        self.phase_cb = phase_cb
        self._active_supervisor_stop_fn: Optional[Callable[[], bool]] = supervisor_stop_fn
        self._last_upload_yielded: bool = False
        self._on_weekly_contribute_screen: bool = False
        self._ocr_cache: Dict[
            Tuple[str, Tuple[int, int, int, int], int],
            Tuple[int, int, List[Tuple[List[int], str, float]]],
        ] = {}

    def _should_supervisor_yield(
        self,
        supervisor_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> bool:
        fn = supervisor_stop_fn if supervisor_stop_fn is not None else self._active_supervisor_stop_fn
        if fn is None:
            fn = self.supervisor_stop_fn
        if not callable(fn):
            return False
        try:
            return bool(fn())
        except Exception:
            return False

    def _emit_phase(
        self,
        phase: Optional[str],
        phase_cb: Optional[Callable[[Optional[str]], None]] = None,
    ) -> None:
        cb = phase_cb if phase_cb is not None else self.phase_cb
        if not callable(cb):
            return
        try:
            cb(phase)
        except Exception as exc:
            self._log('warning', f'[VS] Phase callback failed ({phase!r}): {exc}')

    def _notify(self, text: str) -> None:
        print(text)
        self._log('info', text)
        if callable(self.notify_fn):
            try:
                self.notify_fn(text)
            except Exception as exc:
                self._log('warning', f'[VS] Progress notification failed: {exc}')

    def _notify_stage(self, slot_state: dict, body: str) -> None:
        prefix = '[TEST] ' if slot_state.get('is_test') else ''
        self._notify(f"[AltBot: {self.user_id}] {prefix}{body}")

    @staticmethod
    def _stage_weekday_name(slot_state: dict) -> str:
        raw_wd = slot_state.get('target_weekday') or slot_state.get('slot_weekday') or 1
        try:
            wd_num = int(raw_wd)
        except (TypeError, ValueError):
            wd_num = 1
        return WEEKDAY_NAMES_EN.get(wd_num, 'Monday')

    def _stage_progress_label(self, slot_state: dict, stage_name: str) -> str:
        wd = self._stage_weekday_name(slot_state)
        if stage_name == 'daily':
            return f'VS daily ({wd})'
        if stage_name == 'weekly':
            return f"VS weekly Top {int(self.cfg['weekly_top_rank'])} (end of {wd})"
        if stage_name == 'contribute':
            return f"Alliance contribute Top {int(self.cfg['contribute_top_rank'])}"
        if stage_name == 'contribute_unqualified':
            thresh = self._format_threshold_label(float(self.cfg['contribute_score_min']))
            return f'Alliance contribute unqualified (< {thresh})'
        return STAGE_PROGRESS_LABELS.get(stage_name, f'VS {stage_name}')

    def _pre_capture_scope_label(self, slot_state: dict) -> str:
        wd = self._stage_weekday_name(slot_state)
        stages_dict = slot_state.get('stages') or {}
        has_daily = 'daily' in stages_dict
        has_weekly = 'weekly' in stages_dict
        has_contribute = 'contribute' in stages_dict
        has_contrib_unq = 'contribute_unqualified' in stages_dict
        weekly_top = int(self.cfg['weekly_top_rank'])
        contrib_top = int(self.cfg['contribute_top_rank'])
        contrib_thresh = self._format_threshold_label(float(self.cfg['contribute_score_min']))
        if has_daily and has_weekly:
            return f'VS daily ({wd}) + weekly Top {weekly_top} (end of {wd})'
        if has_daily and has_contribute:
            return f'VS daily ({wd}) + alliance contribute Top {contrib_top}'
        if has_daily and has_contrib_unq:
            return f'VS daily ({wd}) + alliance contribute unqualified (< {contrib_thresh})'
        if has_daily:
            return f'VS daily ({wd})'
        if has_weekly:
            return f'VS weekly Top {weekly_top} (end of {wd})'
        if has_contribute and has_contrib_unq:
            return f'Alliance contribute Top {contrib_top} + unqualified (< {contrib_thresh})'
        if has_contribute:
            return f'Alliance contribute Top {contrib_top}'
        if has_contrib_unq:
            return f'Alliance contribute unqualified (< {contrib_thresh})'
        return f'Alliance contribute Top {contrib_top}'

    def _log(self, level: str, msg: str) -> None:
        if self.logger is not None:
            fn = getattr(self.logger, level, None)
            if callable(fn):
                fn(msg)
                return
        if level in ('warning', 'error'):
            print(f'[{level.upper()}] {msg}')

    def _now_jst(self) -> datetime:
        return to_jst(self._now_fn())

    def _sleep(self, seconds: float) -> None:
        sec = max(0.0, float(seconds))
        if sec <= 0.0:
            if self.stop_event and self.stop_event.is_set():
                raise TaskKilled('Stop event set during VS Records')
            return
        if self._sleep_fn is not None:
            interrupted = bool(self._sleep_fn(sec))
            if interrupted or (self.stop_event and self.stop_event.is_set()):
                raise TaskKilled('Interrupted during VS Records')
            return
        end = time.monotonic() + sec
        while True:
            if self.stop_event and self.stop_event.is_set():
                raise TaskKilled('Interrupted during VS Records')
            rem = end - time.monotonic()
            if rem <= 0:
                return
            time.sleep(min(rem, 0.25))

    def _tpl(self, filename: str) -> str:
        return os.path.join(self.assets_dir, filename)

    def _screenshot(self) -> np.ndarray:
        screen = self.driver.screenshot()
        if screen is None:
            raise VSRecordsError('Failed to capture screenshot')
        return screen

    def _check_safety(self, screen: Optional[np.ndarray], cutoff_dt: Optional[datetime], check_cutoff: bool = True) -> np.ndarray:
        if screen is None:
            screen = self._screenshot()
        if self.matcher.find_template(
            screen,
            self._tpl(TEMPLATE_BASE_RELOCATED_POPUP),
            threshold=0.8,
        ):
            raise VSBaseRelocatedError('base_relocated_popup detected during VS Records')
        if check_cutoff and cutoff_dt is not None and self._now_jst() >= cutoff_dt:
            raise VSCutoffReached('Slot cutoff time reached')
        return screen

    @staticmethod
    def _ocr_items_for_engine(
        image: np.ndarray,
        scan_area: Optional[Tuple[int, int, int, int]],
        ocr_engine,
    ) -> List[Tuple[List[int], str, float]]:
        """Run OCR once with `ocr_engine` and return coordinate-sorted [(xyxy_full, text, score), ...]."""
        if image is None or ocr_engine is None:
            return []
        extract_items = getattr(ocr_engine, 'extract_items', None)
        if callable(extract_items):
            raw_items = extract_items(image, scan_area=scan_area)
            items = [
                (list(xyxy), str(txt), float(sc))
                for txt, xyxy, sc in (raw_items or ())
                if xyxy is not None and len(xyxy) == 4
            ]
            items.sort(key=lambda item: (item[0][1], item[0][0]))
            return items
        cropped, offset_x, offset_y = _crop_image(image, scan_area)
        if cropped is None or getattr(cropped, 'size', 0) == 0:
            return []
        result = ocr_engine._run_ocr(cropped)
        if (
            result is None
            or result.boxes is None
            or result.txts is None
            or len(result.boxes) == 0
            or len(result.txts) == 0
        ):
            return []
        items = []
        scores = result.scores if result.scores is not None else [1.0] * len(result.txts)
        for box, txt, sc in zip(result.boxes, result.txts, scores):
            xyxy = _box_to_xyxy(box)
            if xyxy is None:
                continue
            x1, y1, x2, y2 = xyxy
            items.append((
                [x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y],
                str(txt),
                float(sc),
            ))
        items.sort(key=lambda item: (item[0][1], item[0][0]))
        return items

    def _ocr_boxes(self, image: np.ndarray, scan_area: Optional[Tuple[int, int, int, int]] = None) -> List[Tuple[List[int], str, float]]:
        """Run OCR once and return coordinate-sorted [(xyxy_full, text, score), ...]."""
        return self._ocr_items_for_engine(image, scan_area, self.ocr_engine)

    @staticmethod
    def _merge_name_fragments(
        raw_items: List[Tuple[List[int], str]],
        include_x1: bool = False,
    ) -> List[list]:
        """Merge same-line OCR fragments in the commander name column left-to-right."""
        if not raw_items:
            return []
        # Group fragments whose vertical centers are on the same text line (<= 18px apart).
        groups: List[List[Tuple[List[int], str, float]]] = []
        for xyxy, txt in raw_items:
            ym = (xyxy[1] + xyxy[3]) / 2.0
            placed = False
            for grp in groups:
                grp_ym = sum(item[2] for item in grp) / len(grp)
                if abs(ym - grp_ym) <= 18.0:
                    grp.append((xyxy, txt, ym))
                    placed = True
                    break
            if not placed:
                groups.append([(xyxy, txt, ym)])

        merged: List[list] = []
        for grp in groups:
            grp.sort(key=lambda item: (item[0][0], item[0][1]))
            parts: List[str] = []
            prev_x2: Optional[int] = None
            for xyxy, txt, _ym in grp:
                if not parts:
                    parts.append(txt)
                else:
                    prev_txt = parts[-1]
                    gap = xyxy[0] - (prev_x2 if prev_x2 is not None else xyxy[0])
                    both_ascii_alnum = (
                        bool(prev_txt) and bool(txt)
                        and prev_txt[-1].isascii() and prev_txt[-1].isalnum()
                        and txt[0].isascii() and txt[0].isalnum()
                    )
                    sep = ' ' if (both_ascii_alnum or gap > 8) else ''
                    parts.append(sep + txt)
                prev_x2 = xyxy[2]
            y1 = min(item[0][1] for item in grp)
            y2 = max(item[0][3] for item in grp)
            entry = [(y1 + y2) / 2.0, ''.join(parts).strip(), False]
            if include_x1:
                entry.append(min(item[0][0] for item in grp))
            merged.append(entry)
        merged.sort(key=lambda item: item[0])
        return merged

    @classmethod
    def _ocr_single_row_name_korean(
        cls,
        img: Optional[np.ndarray],
        anchor_ym: float,
        list_area: Tuple[int, int, int, int],
        ocr_engine=None,
        *,
        y_pad_up: int = 75,
        y_pad_down: int = 20,
        x_range: Tuple[int, int] = (230, 600),
        header_words: Optional[set] = None,
    ) -> Optional[str]:
        """Fallback OCR for a single VS row's commander name using RapidOCR Korean model.

        Triggered only when a visible score/rank row has no matched name from the primary
        Chinese+English OCR pass (e.g. pure Korean Hangul nicknames like '블랙 커피').
        """
        if not isinstance(img, np.ndarray) or img.ndim < 2:
            return None
        if ocr_engine is not None and not isinstance(ocr_engine, OCREngine):
            return None
        h, w = img.shape[:2]
        lx1, ly1, lx2, ly2 = list_area
        x1 = max(0, max(lx1, int(x_range[0])))
        x2 = min(w, min(lx2, int(x_range[1])))
        y1 = max(0, max(ly1, int(round(anchor_ym - y_pad_up))))
        y2 = min(h, min(ly2, int(round(anchor_ym + y_pad_down))))
        if x2 <= x1 + 20 or y2 <= y1 + 18:
            return None
        try:
            kr_engine = OCREngine.shared_korean()
            raw_items = kr_engine.extract_items(img, scan_area=(x1, y1, x2, y2), min_score=0.5)
        except Exception:
            return None
        if not raw_items:
            return None
        skip_words = header_words or set()
        candidates: List[Tuple[List[int], str]] = []
        for txt, xyxy, _sc in raw_items:
            s = str(txt or '').strip()
            if not s or s in skip_words or s.startswith('[') or s.startswith('【'):
                continue
            candidates.append((list(xyxy), s))
        merged = [
            entry
            for entry in cls._merge_name_fragments(candidates)
            if entry[1] and entry[1] not in skip_words and not entry[1].startswith('[')
        ]
        if not merged:
            return None
        # Pick the topmost valid line (player name sits above any alliance sub-line)
        merged.sort(key=lambda e: e[0])
        return str(merged[0][1]).strip() or None

    @classmethod
    def _ocr_single_row_name(
        cls,
        img: Optional[np.ndarray],
        name_ym: float,
        list_area: Tuple[int, int, int, int],
        ocr_engine,
        x1_start: int = 285,
        x2_end: int = 600,
        y_pad: int = 28,
    ) -> Optional[str]:
        """Re-run OCR on a tight padded name strip to recover dropped leading 1-char prefixes (e.g. 'D pra')."""
        if not isinstance(img, np.ndarray) or img.ndim < 2 or ocr_engine is None:
            return None
        h, w = img.shape[:2]
        if h < 100 or w < x1_start + 40:
            return None
        x1 = max(list_area[0], int(x1_start))
        x2 = min(list_area[2], w, int(x2_end))
        y1 = max(list_area[1], int(round(name_ym - y_pad)))
        y2 = min(list_area[3], h, int(round(name_ym + y_pad)))
        if x2 - x1 < 40 or y2 - y1 < 20:
            return None
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        padded = cv2.copyMakeBorder(crop, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
        center_y = padded.shape[0] / 2.0
        name_items = cls._ocr_items_for_engine(padded, None, ocr_engine)
        raw_parts: List[Tuple[List[int], str]] = []
        for xyxy, txt, _sc in name_items:
            s = txt.strip()
            if not s or s.startswith('['):
                continue
            ym_local = (xyxy[1] + xyxy[3]) / 2.0
            if abs(ym_local - center_y) > 22.0:
                continue
            raw_parts.append((xyxy, s))
        if not raw_parts:
            return None
        merged = cls._merge_name_fragments(raw_parts)
        if not merged:
            return None
        best = min(merged, key=lambda item: abs(item[0] - center_y))
        candidate = str(best[1] or '').strip()
        if not candidate or candidate.startswith('['):
            return None
        return candidate

    @classmethod
    def _ocr_single_row_score(
        cls,
        img: np.ndarray,
        name_ym: float,
        list_area: Tuple[int, int, int, int],
        ocr_engine,
        y_pad_up: int = 20,
        y_pad_down: int = 80,
    ) -> Optional[Tuple[float, str]]:
        """Re-run OCR on a tight right-side score cell crop to catch short scores like single-digit '0'."""
        if not isinstance(img, np.ndarray) or img.ndim < 2 or ocr_engine is None:
            return None
        h, w = img.shape[:2]
        if h < 100 or w < 700:
            return None
        x1 = max(list_area[0], 680)
        x2 = min(list_area[2], w, 860)
        y1 = max(list_area[1], int(round(name_ym - y_pad_up)))
        y2 = min(list_area[3], h, int(round(name_ym + y_pad_down)))
        if x2 - x1 < 40 or y2 - y1 < 30:
            return None
        cell_items = cls._ocr_items_for_engine(img, (x1, y1, x2, y2), ocr_engine)
        for _xyxy, txt, _sc in cell_items:
            s = txt.strip()
            val = parse_vs_score(s)
            if val is not None:
                return float(val), s
        return None

    @staticmethod
    def _normalize_contrib_badge_prefix(name: str) -> str:
        """Ensure consistent single space after an R1-R5 alliance rank prefix (e.g. 'R4ψ魔靈Ψ' -> 'R4 ψ魔靈Ψ')."""
        s = str(name or '').strip()
        m = re.match(r'^(R[1-5])(?:\s+|$|(?=[^0-9A-Za-z]))(.*)$', s, flags=re.IGNORECASE)
        if not m:
            return s
        badge = m.group(1).upper()
        rest = m.group(2).strip()
        return f'{badge} {rest}' if rest else badge

    @staticmethod
    def _strip_contrib_badge_prefix(name: str) -> str:
        """Strip leading R1-R5 alliance rank prefix for core-name comparison."""
        s = str(name or '').strip()
        m = re.match(r'^R[1-5](?:\s+|(?=[^0-9A-Za-z]))(.*)$', s, flags=re.IGNORECASE)
        return m.group(1).strip() if m else s

    @staticmethod
    def _has_contrib_badge_prefix(name: str) -> bool:
        s = str(name or '').strip()
        return bool(re.match(r'^R[1-5](?:\s+|(?=[^0-9A-Za-z]))', s, flags=re.IGNORECASE))

    @classmethod
    def _ocr_single_row_badge(
        cls,
        img: Optional[np.ndarray],
        name_ym: float,
        list_area: Tuple[int, int, int, int],
        ocr_engine,
    ) -> Optional[str]:
        """Re-run OCR on an upscaled tight crop of the R1-R5 badge icon to recover missed rank prefixes."""
        if not isinstance(img, np.ndarray) or img.ndim < 2 or ocr_engine is None:
            return None
        h, w = img.shape[:2]
        if h < 100 or w < 400:
            return None
        x1 = max(list_area[0], 270)
        x2 = min(list_area[2], w, 338)
        y1 = max(list_area[1], int(round(name_ym - 36)))
        y2 = min(list_area[3], h, int(round(name_ym + 36)))
        if x2 - x1 < 30 or y2 - y1 < 24:
            return None
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        upscaled = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(upscaled, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
        badge_items = cls._ocr_items_for_engine(padded, None, ocr_engine)
        for _xyxy, txt, _sc in badge_items:
            token = re.sub(r'\s+', '', str(txt or '')).upper()
            if re.fullmatch(r'R[1-5]', token):
                return token
        return None

    @classmethod
    def _is_duplicate_member_row(
        cls,
        existing_row: dict,
        cand_name: str,
        cand_score: Optional[float],
        cand_rank: Optional[int] = None,
    ) -> bool:
        """Return True if candidate row refers to the same player as `existing_row`.

        Handles overlapping scrolled screenshots where special glyphs or Latin lookalikes
        wobble by 1-2 characters (e.g. 'øつきはなę' vs 'ａつきはなę', 'Imstew2k' vs 'Imctow2k'):
        - Same known rank => duplicate; different known ranks => distinct players.
        - Exact core-name match (ignoring R1-R5 prefix) => duplicate.
        - Exact same score + high core-name similarity => duplicate (strict 1-char same-length
          rule when score == 0 to avoid conflating distinct zero-score accounts like
          'Olivia小明' vs 'Olivia小小明').
        """
        ex_rank = existing_row.get('rank')
        if ex_rank is not None and cand_rank is not None:
            return int(ex_rank) == int(cand_rank)

        ex_name = str(existing_row.get('name') or '').strip()
        c_name = str(cand_name or '').strip()
        if not ex_name or not c_name:
            return False
        if ex_name == c_name:
            return True

        core_a = cls._strip_contrib_badge_prefix(ex_name)
        core_b = cls._strip_contrib_badge_prefix(c_name)
        if core_a and core_a == core_b:
            return True

        ex_score = existing_row.get('score')
        if ex_score is None or cand_score is None:
            return False
        ex_score_int = int(round(float(ex_score)))
        c_score_int = int(round(float(cand_score)))
        if ex_score_int != c_score_int:
            return False

        norm_a = re.sub(r'\s+', '', core_a).lower()
        norm_b = re.sub(r'\s+', '', core_b).lower()
        if min(len(norm_a), len(norm_b)) < 3:
            return False
        if norm_a == norm_b:
            return True
        if ex_score_int == 0:
            if len(norm_a) != len(norm_b):
                return False
            diff_chars = sum(1 for ca, cb in zip(norm_a, norm_b) if ca != cb)
            return diff_chars <= 1
        return SequenceMatcher(None, norm_a, norm_b).ratio() >= 0.72

    @classmethod
    def _find_matching_stage_row(
        cls,
        stage_rows: Sequence[dict],
        cand_name: str,
        cand_score: Optional[float],
        cand_rank: Optional[int] = None,
    ) -> Optional[dict]:
        for row in stage_rows:
            if cls._is_duplicate_member_row(row, cand_name, cand_score, cand_rank):
                return row
        return None

    @classmethod
    def _extract_daily_rows(
        cls,
        img: Optional[np.ndarray],
        ocr_engine,
        precomputed_items: Optional[List[Tuple[List[int], str, float]]] = None,
        img_loader: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ) -> List[Tuple[str, float, str]]:
        """Extract [(name, score_num, raw_score_str), ...] from DAILY_LIST_AREA (excludes alliance sub-lines & My Rank)."""
        header_words = {
            '排名', '指挥官', '指揮官', '积分', '積分', '贡献', '貢獻',
            '未上榜', '我的同盟', '当日排名', '當日排名', '本周排名', '本週排名',
        }
        if precomputed_items is not None:
            items = list(precomputed_items)
        else:
            items = cls._ocr_items_for_engine(img, DAILY_LIST_AREA, ocr_engine)
        scores: List[Tuple[float, float, str]] = []
        raw_name_items: List[Tuple[List[int], str]] = []
        for xyxy, txt, _sc in items:
            s = txt.strip()
            if not s:
                continue
            xc = (xyxy[0] + xyxy[2]) / 2.0
            ym = (xyxy[1] + xyxy[3]) / 2.0
            if xc >= 600:
                val = parse_vs_score(s)
                if val is not None:
                    scores.append((ym, val, s))
            elif 230 <= xc < 600:
                raw_name_items.append((xyxy, s))

        names = [
            entry
            for entry in cls._merge_name_fragments(raw_name_items, include_x1=True)
            if entry[1] and entry[1] not in header_words and not entry[1].startswith('[')
        ]

        rows_with_y: List[Tuple[float, str, float, str, int]] = []
        loaded_img = img
        tried_lazy_load = False
        for sym, sval, sraw in scores:
            best_idx = None
            best_dist = None
            for idx, (nym, _ntxt, used, _nx1) in enumerate(names):
                if used or not (sym - 75 <= nym <= sym + 20):
                    continue
                dist = abs((sym - 25) - nym)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None:
                names[best_idx][2] = True
                rows_with_y.append((names[best_idx][0], names[best_idx][1], float(sval), sraw, names[best_idx][3]))
            elif sym >= DAILY_LIST_AREA[1] + 50:
                if loaded_img is None and img_loader is not None and not tried_lazy_load:
                    tried_lazy_load = True
                    loaded_img = img_loader()
                kr_name = cls._ocr_single_row_name_korean(
                    loaded_img,
                    sym,
                    DAILY_LIST_AREA,
                    ocr_engine,
                    y_pad_up=75,
                    y_pad_down=20,
                    header_words=header_words,
                )
                if kr_name:
                    rows_with_y.append((sym - 25.0, kr_name, float(sval), sraw, 0))

        # Fallback for unmatched player rows whose short score (e.g. single-digit '0') was missed on full-list OCR.
        matched_ys = [r[0] for r in rows_with_y]
        for nym, ntxt, used, nx1 in names:
            if used:
                continue
            # Skip partially clipped top-edge fragments and alliance sub-lines directly below a matched name.
            if nym < DAILY_LIST_AREA[1] + 40:
                continue
            if any(30.0 <= (nym - my) <= 75.0 for my in matched_ys):
                continue
            if loaded_img is None and img_loader is not None and not tried_lazy_load:
                tried_lazy_load = True
                loaded_img = img_loader()
            rescanned = cls._ocr_single_row_score(loaded_img, nym, DAILY_LIST_AREA, ocr_engine)
            if rescanned is not None:
                sval, sraw = rescanned
                rows_with_y.append((nym, ntxt, sval, sraw, nx1))
                matched_ys.append(nym)

        rows_with_y.sort(key=lambda r: r[0])
        results: List[Tuple[str, float, str]] = []
        for nym, name, sval, sraw, nx1 in rows_with_y:
            # Normal VS commander names start at x1 ~ 291..298; a box shifted right (>= 308)
            # indicates full-list detection dropped a leading 1-char prefix (e.g. 'D' in 'D pra').
            if nx1 >= 308:
                if loaded_img is None and img_loader is not None and not tried_lazy_load:
                    tried_lazy_load = True
                    loaded_img = img_loader()
                rescanned_name = cls._ocr_single_row_name(loaded_img, nym, DAILY_LIST_AREA, ocr_engine)
                if rescanned_name and rescanned_name not in header_words and len(rescanned_name) > len(name):
                    name = rescanned_name
            results.append((name, sval, sraw))
        return results

    @classmethod
    def _extract_ranked_rows(
        cls,
        img: Optional[np.ndarray],
        list_area: Tuple[int, int, int, int],
        ocr_engine,
        precomputed_items: Optional[List[Tuple[List[int], str, float]]] = None,
        img_loader: Optional[Callable[[], Optional[np.ndarray]]] = None,
        rescan_contrib_badge: bool = False,
    ) -> List[Tuple[int, str, Optional[float], Optional[str]]]:
        """Extract [(rank, name, score_val, raw_score_str), ...] from WEEKLY/CONTRIBUTE_LIST_AREA."""
        header_words = {
            '排名', '指挥官', '指揮官', '积分', '積分', '贡献', '貢獻',
            '未上榜', '我的同盟', '当日排名', '當日排名', '本周排名', '本週排名',
        }
        if precomputed_items is not None:
            items = list(precomputed_items)
        else:
            items = cls._ocr_items_for_engine(img, list_area, ocr_engine)
        rank_items: List[Tuple[float, int]] = []
        score_items: List[list] = []
        raw_name_items: List[Tuple[List[int], str]] = []
        for xyxy, txt, _sc in items:
            s = txt.strip()
            if not s:
                continue
            xc = (xyxy[0] + xyxy[2]) / 2.0
            ym = (xyxy[1] + xyxy[3]) / 2.0
            if xc < 230:
                r = parse_rank_number(s)
                if r is not None:
                    rank_items.append((ym, int(r)))
            elif xc >= 600:
                val = parse_vs_score(s)
                if val is not None:
                    score_items.append([ym, float(val), s, False])
            else:
                raw_name_items.append((xyxy, s))

        names = [
            entry
            for entry in cls._merge_name_fragments(raw_name_items, include_x1=True)
            if entry[1] and entry[1] not in header_words and not entry[1].startswith('[')
        ]

        paired_ranks = {}
        unmatched_ranks: List[Tuple[float, int]] = []
        for rym, rval in rank_items:
            best_idx = None
            best_dist = None
            for idx, (nym, _ntxt, used, _nx1) in enumerate(names):
                if used or idx in paired_ranks or not (rym - 65 <= nym <= rym + 25):
                    continue
                dist = abs((rym - 25) - nym)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None:
                paired_ranks[best_idx] = rval
                names[best_idx][2] = True
            else:
                unmatched_ranks.append((rym, rval))

        row_records: List[list] = []
        for idx, (nym, ntxt, _used, nx1) in enumerate(names):
            if idx in paired_ranks:
                row_records.append([nym, paired_ranks[idx], ntxt, nx1])
                continue
            has_score = any(nym - 20 <= sc[0] <= nym + 60 for sc in score_items)
            below_claimed = any(
                (names[j][0] < nym) and (30 <= nym - names[j][0] <= 75)
                for j in range(idx)
            )
            if below_claimed:
                continue
            if has_score or not score_items:
                row_records.append([nym, None, ntxt, nx1])

        # Korean OCR fallback for rank rows (or medal score rows) whose name was missed by CJK+EN OCR
        loaded_kr_img = img
        tried_kr_load = False
        for rym, rval in unmatched_ranks:
            if rym < list_area[1] + 40:
                continue
            if loaded_kr_img is None and img_loader is not None and not tried_kr_load:
                tried_kr_load = True
                loaded_kr_img = img_loader()
            kr_name = cls._ocr_single_row_name_korean(
                loaded_kr_img,
                rym,
                list_area,
                ocr_engine,
                y_pad_up=65,
                y_pad_down=25,
                header_words=header_words,
            )
            if kr_name:
                row_records.append([rym - 25.0, rval, kr_name, 0])

        for sc in score_items:
            sym = sc[0]
            if sym < list_area[1] + 40:
                continue
            if any(rec[0] - 20 <= sym <= rec[0] + 65 for rec in row_records):
                continue
            if loaded_kr_img is None and img_loader is not None and not tried_kr_load:
                tried_kr_load = True
                loaded_kr_img = img_loader()
            kr_name = cls._ocr_single_row_name_korean(
                loaded_kr_img,
                sym,
                list_area,
                ocr_engine,
                y_pad_up=65,
                y_pad_down=25,
                header_words=header_words,
            )
            if kr_name:
                row_records.append([sym - 25.0, None, kr_name, 0])

        row_records.sort(key=lambda rec: rec[0])
        if not row_records:
            return []

        first_known = next(((i, rec[1]) for i, rec in enumerate(row_records) if rec[1] is not None), None)
        if first_known is not None:
            fi, fr = first_known
            if 1 <= fr <= 4 and fi > 0:
                for j in range(fi - 1, -1, -1):
                    inferred = fr - (fi - j)
                    if inferred >= 1:
                        row_records[j][1] = inferred
            for i in range(1, len(row_records)):
                if row_records[i][1] is None and row_records[i - 1][1] is not None:
                    if 110 <= (row_records[i][0] - row_records[i - 1][0]) <= 200:
                        row_records[i][1] = row_records[i - 1][1] + 1
        elif 1 <= len(row_records) <= 3 and row_records[0][0] <= list_area[1] + 140:
            for i in range(len(row_records)):
                row_records[i][1] = i + 1

        loaded_img = img
        tried_lazy_load = False
        results: List[Tuple[int, str, Optional[float], Optional[str]]] = []
        for nym, r, n, nx1 in row_records:
            if r is None:
                continue
            if rescan_contrib_badge:
                n = cls._normalize_contrib_badge_prefix(n)
                if not cls._has_contrib_badge_prefix(n):
                    if loaded_img is None and img_loader is not None and not tried_lazy_load:
                        tried_lazy_load = True
                        loaded_img = img_loader()
                    badge = cls._ocr_single_row_badge(loaded_img, nym, list_area, ocr_engine)
                    if badge:
                        n = f'{badge} {n}'
            elif nx1 >= 308:
                if loaded_img is None and img_loader is not None and not tried_lazy_load:
                    tried_lazy_load = True
                    loaded_img = img_loader()
                rescanned_name = cls._ocr_single_row_name(loaded_img, nym, list_area, ocr_engine)
                if rescanned_name and rescanned_name not in header_words and len(rescanned_name) > len(n):
                    n = rescanned_name
            best_sc_idx = None
            best_sc_dist = None
            for sc_idx, (sym, _sval, _sraw, sc_used) in enumerate(score_items):
                if sc_used or not (nym - 20 <= sym <= nym + 60):
                    continue
                dist = abs((sym - 25) - nym)
                if best_sc_dist is None or dist < best_sc_dist:
                    best_sc_dist = dist
                    best_sc_idx = sc_idx
            if best_sc_idx is not None:
                score_items[best_sc_idx][3] = True
                sval = float(score_items[best_sc_idx][1])
                sraw = str(score_items[best_sc_idx][2])
            else:
                sval = None
                sraw = None
            results.append((int(r), n, sval, sraw))
        return results

    @classmethod
    def _extract_contribute_unqualified_rows(
        cls,
        img: Optional[np.ndarray],
        ocr_engine,
        precomputed_items: Optional[List[Tuple[List[int], str, float]]] = None,
        img_loader: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ) -> List[Tuple[Optional[int], str, float, str]]:
        """Extract [(rank_or_none, name, score_val, raw_score_str), ...] from CONTRIBUTE_LIST_AREA."""
        header_words = {
            '排名', '排行', '指挥官', '指揮官', '积分', '積分', '贡献', '貢獻',
            '捐献积分', '捐獻積分', '未上榜', '我的同盟',
            '当日排名', '當日排名', '本周排名', '本週排名', '每日', '每周', '每週',
        }
        if precomputed_items is not None:
            items = list(precomputed_items)
        else:
            items = cls._ocr_items_for_engine(img, CONTRIBUTE_LIST_AREA, ocr_engine)
        rank_items: List[Tuple[float, int]] = []
        scores: List[Tuple[float, float, str]] = []
        raw_name_items: List[Tuple[List[int], str]] = []
        for xyxy, txt, _sc in items:
            s = txt.strip()
            if not s:
                continue
            xc = (xyxy[0] + xyxy[2]) / 2.0
            ym = (xyxy[1] + xyxy[3]) / 2.0
            if xc < 230:
                r = parse_rank_number(s)
                if r is not None:
                    rank_items.append((ym, int(r)))
            elif xc >= 600:
                val = parse_vs_score(s)
                if val is not None:
                    scores.append((ym, float(val), s))
            else:
                raw_name_items.append((xyxy, s))

        names = [
            entry
            for entry in cls._merge_name_fragments(raw_name_items)
            if entry[1] and entry[1] not in header_words and not entry[1].startswith('[')
        ]

        rows_with_y: List[Tuple[float, str, float, str]] = []
        loaded_img = img
        tried_lazy_load = False
        for sym, sval, sraw in scores:
            best_idx = None
            best_dist = None
            for idx, (nym, _ntxt, used) in enumerate(names):
                if used or not (sym - 65 <= nym <= sym + 35):
                    continue
                dist = abs(sym - nym)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None:
                names[best_idx][2] = True
                rows_with_y.append((names[best_idx][0], names[best_idx][1], float(sval), sraw))
            elif sym >= CONTRIBUTE_LIST_AREA[1] + 40:
                if loaded_img is None and img_loader is not None and not tried_lazy_load:
                    tried_lazy_load = True
                    loaded_img = img_loader()
                kr_name = cls._ocr_single_row_name_korean(
                    loaded_img,
                    sym,
                    CONTRIBUTE_LIST_AREA,
                    ocr_engine,
                    y_pad_up=65,
                    y_pad_down=35,
                    header_words=header_words,
                )
                if kr_name:
                    rows_with_y.append((sym, kr_name, float(sval), sraw))

        # Fallback for unmatched rows whose short score (e.g. single-digit '0') was missed on full-list OCR.
        for nym, ntxt, used in names:
            if used:
                continue
            if nym < CONTRIBUTE_LIST_AREA[1] + 40:
                continue
            if loaded_img is None and img_loader is not None and not tried_lazy_load:
                tried_lazy_load = True
                loaded_img = img_loader()
            rescanned = cls._ocr_single_row_score(
                loaded_img,
                nym,
                CONTRIBUTE_LIST_AREA,
                ocr_engine,
                y_pad_up=30,
                y_pad_down=50,
            )
            if rescanned is not None:
                sval, sraw = rescanned
                rows_with_y.append((nym, ntxt, sval, sraw))

        rows_with_y.sort(key=lambda r: r[0])
        used_rank_indices = set()
        results: List[Tuple[Optional[int], str, float, str]] = []
        for nym, name, sval, sraw in rows_with_y:
            name = cls._normalize_contrib_badge_prefix(name)
            if not cls._has_contrib_badge_prefix(name):
                if loaded_img is None and img_loader is not None and not tried_lazy_load:
                    tried_lazy_load = True
                    loaded_img = img_loader()
                badge = cls._ocr_single_row_badge(loaded_img, nym, CONTRIBUTE_LIST_AREA, ocr_engine)
                if badge:
                    name = f'{badge} {name}'
            best_r_idx = None
            best_r_dist = None
            for r_idx, (rym, _rval) in enumerate(rank_items):
                if r_idx in used_rank_indices or abs(rym - nym) > 45.0:
                    continue
                dist = abs(rym - nym)
                if best_r_dist is None or dist < best_r_dist:
                    best_r_dist = dist
                    best_r_idx = r_idx
            rank_val: Optional[int] = None
            if best_r_idx is not None:
                used_rank_indices.add(best_r_idx)
                rank_val = int(rank_items[best_r_idx][1])
            results.append((rank_val, name, sval, sraw))
        return results

    def _ocr_boxes_with_retry(
        self,
        screen: np.ndarray,
        scan_area: Optional[Tuple[int, int, int, int]],
        cutoff_dt: Optional[datetime],
    ) -> Tuple[np.ndarray, List[Tuple[List[int], str, float]]]:
        items = self._ocr_boxes(screen, scan_area)
        if items:
            return screen, items
        self._sleep(0.6)
        fresh = self._check_safety(None, cutoff_dt, check_cutoff=True)
        return fresh, self._ocr_boxes(fresh, scan_area)

    @staticmethod
    def _find_target_in_boxes(
        boxes: Sequence[Tuple[List[int], str, float]],
        target_text,
    ) -> Optional[Tuple[int, int]]:
        targets = (
            tuple(t for t in target_text if t)
            if isinstance(target_text, (tuple, list))
            else (str(target_text),)
        )
        for xyxy, txt, _sc in boxes:
            if any(t in txt for t in targets):
                return ((xyxy[0] + xyxy[2]) // 2, (xyxy[1] + xyxy[3]) // 2)
        return None

    def _find_ocr_center(
        self,
        image: np.ndarray,
        target_text,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[Tuple[int, int]]:
        return self._find_target_in_boxes(self._ocr_boxes(image, scan_area), target_text)

    def _tap_ocr(
        self,
        target_text,
        scan_area: Optional[Tuple[int, int, int, int]],
        cutoff_dt: Optional[datetime],
        settle: float = 0.9,
        retries: int = 3,
        check_cutoff: bool = True,
    ) -> Tuple[int, int]:
        for attempt in range(max(1, retries)):
            screen = self._check_safety(None, cutoff_dt, check_cutoff=check_cutoff)
            pos = self._find_ocr_center(screen, target_text, scan_area)
            if pos is not None:
                self.driver.tap(pos[0], pos[1])
                self._sleep(settle)
                return pos
            if attempt + 1 < retries:
                self._sleep(0.6)
        raise VSRecordsError(f'OCR target not found: {target_text!r}')

    def _tap_template(
        self,
        templates: Sequence[str],
        cutoff_dt: Optional[datetime],
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        threshold: float = 0.8,
        settle: float = 0.9,
        retries: int = 3,
        check_cutoff: bool = True,
    ) -> Tuple[int, int]:
        for attempt in range(max(1, retries)):
            screen = self._check_safety(None, cutoff_dt, check_cutoff=check_cutoff)
            for tpl_name in templates:
                pos = self.matcher.find_template(
                    screen,
                    self._tpl(tpl_name),
                    threshold=threshold,
                    scan_area=scan_area,
                )
                if pos is not None:
                    self.driver.tap(pos[0], pos[1])
                    self._sleep(settle)
                    return pos
            if attempt + 1 < retries:
                self._sleep(0.6)
        raise VSRecordsError(f'Template not found: {list(templates)!r}')

    def _return_to_world_map(self, cutoff_dt: Optional[datetime] = None, check_cutoff: bool = False) -> None:
        self._on_weekly_contribute_screen = False
        for _ in range(10):
            screen = self._check_safety(None, cutoff_dt, check_cutoff=check_cutoff)
            if self.matcher.find_template(screen, self._tpl(TEMPLATE_BASE_BTN), threshold=0.8):
                return
            world_pos = self.matcher.find_template(screen, self._tpl(TEMPLATE_WORLD_BTN), threshold=0.8)
            if world_pos:
                self.driver.tap(world_pos[0], world_pos[1])
                self._sleep(1.2)
                continue
            back_pos = self.matcher.find_template(screen, self._tpl(TEMPLATE_GO_BACK_BTN), threshold=0.8)
            if back_pos:
                self.driver.tap(back_pos[0], back_pos[1])
                self._sleep(0.7)
                continue
            close_pos = self.matcher.find_template(screen, self._tpl(TEMPLATE_GENERAL_CLOSE_BTN), threshold=0.8)
            if close_pos:
                self.driver.tap(close_pos[0], close_pos[1])
                self._sleep(0.7)
                continue
            self.driver.press_back()
            self._sleep(0.7)
        raise VSRecordsError('Unable to return to World Map after VS Records step')

    @staticmethod
    def _frames_similar(
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        area: Tuple[int, int, int, int],
        threshold: float = 2.0,
    ) -> bool:
        crop_a, _, _ = _crop_image(frame_a, area)
        crop_b, _, _ = _crop_image(frame_b, area)
        if crop_a.shape != crop_b.shape:
            return False
        diff = float(np.mean(np.abs(crop_a.astype(np.int16) - crop_b.astype(np.int16))))
        return diff < threshold

    def _ensure_my_alliance_checked(self, cutoff_dt: Optional[datetime]) -> None:
        screen = self._check_safety(None, cutoff_dt, check_cutoff=True)
        if self.matcher.find_template(
            screen,
            self._tpl(TEMPLATE_VS_MY_ALLIANCE_CHECKED),
            threshold=0.8,
            scan_area=VS_MY_ALLIANCE_CHECKBOX_AREA,
        ):
            return
        tap_pos = self.matcher.find_template(
            screen,
            self._tpl(TEMPLATE_VS_MY_ALLIANCE_UNCHECKED),
            threshold=0.75,
            scan_area=VS_MY_ALLIANCE_CHECKBOX_AREA,
        ) or VS_MY_ALLIANCE_TAP_POS
        self.driver.tap(tap_pos[0], tap_pos[1])
        self._sleep(0.9)
        confirm = self._check_safety(None, cutoff_dt, check_cutoff=True)
        if not self.matcher.find_template(
            confirm,
            self._tpl(TEMPLATE_VS_MY_ALLIANCE_CHECKED),
            threshold=0.8,
            scan_area=VS_MY_ALLIANCE_CHECKBOX_AREA,
        ):
            raise VSRecordsError('Failed to check 我的同盟 filter box')

    def _week_dir(self, slot_state: dict) -> str:
        week_suffix = '_test' if slot_state.get('is_test') else ''
        week_str = slot_state.get('week') or get_week_monday_date(self._now_jst()).isoformat()
        return os.path.join(self.vs_output_dir, f'week_{week_str}{week_suffix}')

    def _save_stage_image(
        self,
        slot_state: dict,
        stage: str,
        filename: str,
        image: np.ndarray,
    ) -> str:
        week_dir = self._week_dir(slot_state)
        os.makedirs(week_dir, exist_ok=True)
        out_path = os.path.join(week_dir, filename)
        ok = cv2.imwrite(out_path, image)
        if not ok:
            raise VSRecordsError(f'Failed to write VS screenshot: {out_path}')
        idx = len(slot_state['images']) + 1
        slot_state['images'].append({
            'index': idx,
            'stage': stage,
            'path': out_path,
            'sent': False,
            'sent_at': None,
        })
        slot_state['stages'][stage]['count'] += 1
        return out_path

    def _persist_slot(self, root_state: dict, slot_state: dict) -> None:
        root_state['active_slot'] = slot_state
        self.state_store.save(root_state)

    def _ocr_cache_key(
        self,
        path: str,
        list_area: Tuple[int, int, int, int],
    ) -> Tuple[str, Tuple[int, int, int, int], int]:
        return (os.path.normcase(os.path.abspath(path)), list_area, id(self.ocr_engine))

    def _cache_put_ocr_items(
        self,
        path: str,
        list_area: Tuple[int, int, int, int],
        items: Sequence[Tuple[List[int], str, float]],
    ) -> None:
        if not path or self.ocr_engine is None:
            return
        try:
            st = os.stat(path)
        except OSError:
            return
        self._ocr_cache[self._ocr_cache_key(path, list_area)] = (
            st.st_mtime_ns,
            st.st_size,
            list(items),
        )

    def _cache_pop_ocr_items(
        self,
        path: str,
        list_area: Tuple[int, int, int, int],
    ) -> Optional[List[Tuple[List[int], str, float]]]:
        if not path or self.ocr_engine is None:
            return None
        entry = self._ocr_cache.pop(self._ocr_cache_key(path, list_area), None)
        if entry is None:
            return None
        cached_mtime_ns, cached_size, items = entry
        try:
            st = os.stat(path)
        except OSError:
            return None
        if st.st_mtime_ns != cached_mtime_ns or st.st_size != cached_size:
            return None
        return items

    @staticmethod
    def _scores_from_list_boxes(boxes: Sequence[Tuple[List[int], str, float]]) -> List[float]:
        scores: List[float] = []
        for xyxy, txt, _sc in boxes:
            x_center = (xyxy[0] + xyxy[2]) / 2.0
            if x_center < 600:
                continue
            val = parse_vs_score(txt)
            if val is not None:
                scores.append(val)
        return scores

    @staticmethod
    def _ranks_from_list_boxes(boxes: Sequence[Tuple[List[int], str, float]]) -> List[int]:
        ranks: List[int] = []
        for xyxy, txt, _sc in boxes:
            x_center = (xyxy[0] + xyxy[2]) / 2.0
            if x_center > 230:
                continue
            rank_val = parse_rank_number(txt)
            if rank_val is not None:
                ranks.append(rank_val)
        return ranks

    def _extract_scores_in_list(
        self,
        screen: np.ndarray,
        list_area: Tuple[int, int, int, int],
        cutoff_dt: Optional[datetime],
    ) -> Tuple[np.ndarray, List[float]]:
        fresh, boxes = self._ocr_boxes_with_retry(screen, list_area, cutoff_dt)
        return fresh, self._scores_from_list_boxes(boxes)

    def _extract_ranks_in_list(
        self,
        screen: np.ndarray,
        list_area: Tuple[int, int, int, int],
        cutoff_dt: Optional[datetime],
    ) -> Tuple[np.ndarray, List[int]]:
        fresh, boxes = self._ocr_boxes_with_retry(screen, list_area, cutoff_dt)
        return fresh, self._ranks_from_list_boxes(boxes)

    def _reset_stage_partial_captures(self, slot_state: dict, stage: str) -> None:
        """Drop leftover images/counts (and cached OCR entries) for an incomplete stage before re-capturing it."""
        removed_paths = [
            os.path.normcase(os.path.abspath(img.get('path', '')))
            for img in slot_state.get('images', [])
            if img.get('stage') == stage and img.get('path')
        ]
        slot_state['images'] = [
            img for img in slot_state.get('images', []) if img.get('stage') != stage
        ]
        slot_state['stages'][stage]['count'] = 0
        if self._ocr_cache:
            stage_area = (
                DAILY_LIST_AREA
                if stage == 'daily'
                else (WEEKLY_LIST_AREA if stage == 'weekly' else CONTRIBUTE_LIST_AREA)
            )
            removed_set = set(removed_paths)
            for key in [k for k in self._ocr_cache if k[0] in removed_set or k[1] == stage_area]:
                self._ocr_cache.pop(key, None)

    def _open_vs_ranking(self, cutoff_dt: Optional[datetime]) -> None:
        """Open VS main panel and tap vs_rank_entry, retrying entry once if needed."""
        for entry_attempt in range(2):
            self._tap_template(
                [TEMPLATE_VS_ENTRY_LEAGUE, TEMPLATE_VS_ENTRY_NORMAL],
                cutoff_dt,
                settle=0.9,
            )
            try:
                self._tap_template([TEMPLATE_VS_RANK_ENTRY], cutoff_dt, settle=1.2)
                return
            except VSRecordsError:
                if entry_attempt == 0:
                    self._log(
                        'warning',
                        '[VS] vs_rank_entry not found after tapping vs_entry — retrying...',
                    )
                    continue
                raise

    def _capture_daily_stage(
        self,
        root_state: dict,
        slot_state: dict,
        cutoff_dt: Optional[datetime],
    ) -> None:
        stage = 'daily'
        if slot_state['stages'][stage]['status'] in ('done', 'cutoff_partial'):
            return
        self._reset_stage_partial_captures(slot_state, stage)
        self._log('info', f"[VS] Step 1: Entering Daily VS ranking for weekday {slot_state['target_weekday']}")
        self._open_vs_ranking(cutoff_dt)
        wd = int(slot_state['target_weekday'])
        day_targets = WEEKDAY_TAB_OCR_ALIASES.get(wd, (WEEKDAY_TAB_TEXTS[wd],))
        day_pos = None
        for rank_attempt in range(3):
            screen = self._check_safety(None, cutoff_dt, check_cutoff=True)
            day_pos = self._find_ocr_center(screen, day_targets, VS_WEEKDAY_TABS_AREA)
            if day_pos is not None:
                break
            top_tab_boxes = self._ocr_boxes(screen, VS_TOP_TABS_AREA)
            daily_tab_pos = self._find_target_in_boxes(top_tab_boxes, DAILY_RANK_TAB_OCR_ALIASES)
            if daily_tab_pos is not None:
                self.driver.tap(daily_tab_pos[0], daily_tab_pos[1])
                self._sleep(0.9)
                break
            if rank_attempt < 2 and self._find_target_in_boxes(top_tab_boxes, WEEKLY_RANK_TAB_OCR_ALIASES) is None:
                rank_btn_pos = self.matcher.find_template(
                    screen, self._tpl(TEMPLATE_VS_RANK_ENTRY), threshold=0.8
                )
                if rank_btn_pos is not None:
                    self._log(
                        'warning',
                        f'[VS] Ranking tabs not visible (attempt {rank_attempt + 1}/3); '
                        f'tapping vs_rank_entry at {rank_btn_pos}...',
                    )
                    self.driver.tap(rank_btn_pos[0], rank_btn_pos[1])
                    self._sleep(1.2)
                else:
                    # Already past vs_rank_entry (ranking screen still rendering tabs).
                    self._sleep(1.0)
                continue
            break

        if day_pos is not None:
            self.driver.tap(day_pos[0], day_pos[1])
            self._sleep(0.9)
        else:
            self._tap_ocr(day_targets, VS_WEEKDAY_TABS_AREA, cutoff_dt, settle=0.9)

        slot_state['stages'][stage]['captured_at'] = self._now_jst().isoformat()
        self._persist_slot(root_state, slot_state)

        self._ensure_my_alliance_checked(cutoff_dt)

        # Scroll to bottom (2 consecutive stable frames)
        prev = self._check_safety(None, cutoff_dt, check_cutoff=True)
        stable_count = 0
        for _ in range(20):
            self.driver.swipe(450, 1180, 450, 360, 300)
            self._sleep(0.5)
            cur = self._check_safety(None, cutoff_dt, check_cutoff=True)
            if self._frames_similar(prev, cur, DAILY_LIST_AREA):
                stable_count += 1
                if stable_count >= 2:
                    prev = cur
                    break
            else:
                stable_count = 0
            prev = cur

        day_slug = WEEKDAY_SLUGS[int(slot_state['target_weekday'])]
        score_max = float(self.cfg['alliance_score_max'])
        page_idx = 0
        stable_top_count = 0
        saw_valid_scores = False
        cur_screen = prev

        for _ in range(15):
            cur_screen = self._check_safety(cur_screen, cutoff_dt, check_cutoff=True)
            cur_screen, boxes = self._ocr_boxes_with_retry(cur_screen, DAILY_LIST_AREA, cutoff_dt)
            scores = self._scores_from_list_boxes(boxes)
            if scores:
                saw_valid_scores = True
            should_save = (not scores) or any(s < score_max for s in scores)
            if should_save:
                page_idx += 1
                out_path = self._save_stage_image(
                    slot_state,
                    stage,
                    f'daily_{day_slug}_{page_idx:02d}.png',
                    cur_screen,
                )
                self._cache_put_ocr_items(out_path, DAILY_LIST_AREA, boxes)
                self._persist_slot(root_state, slot_state)

            if scores and scores[0] >= score_max:
                break

            before_swipe = cur_screen
            self.driver.swipe(450, 390, 450, 1170, 500)
            self._sleep(0.5)
            next_screen = self._check_safety(None, cutoff_dt, check_cutoff=True)
            if self._frames_similar(before_swipe, next_screen, DAILY_LIST_AREA):
                stable_top_count += 1
                if stable_top_count >= 2:
                    break
            else:
                stable_top_count = 0
            cur_screen = next_screen

        slot_state['stages'][stage]['all_reached'] = bool(page_idx == 0 and saw_valid_scores)
        slot_state['stages'][stage]['status'] = 'done'
        self._persist_slot(root_state, slot_state)

    def _scroll_top_down_capture(
        self,
        root_state: dict,
        slot_state: dict,
        stage: str,
        filename_prefix: str,
        list_area: Tuple[int, int, int, int],
        target_rank: int,
        cutoff_dt: Optional[datetime],
    ) -> None:
        page_idx = 0
        stable_bottom = 0
        cur_screen: Optional[np.ndarray] = None

        max_pages = max(12, int(target_rank) // 3 + 5)
        for _ in range(max_pages):
            cur_screen = self._check_safety(cur_screen, cutoff_dt, check_cutoff=True)
            cur_screen, boxes = self._ocr_boxes_with_retry(cur_screen, list_area, cutoff_dt)
            ranks = self._ranks_from_list_boxes(boxes)
            page_idx += 1
            out_path = self._save_stage_image(
                slot_state,
                stage,
                f'{filename_prefix}_{page_idx:02d}.png',
                cur_screen,
            )
            self._cache_put_ocr_items(out_path, list_area, boxes)
            self._persist_slot(root_state, slot_state)

            if ranks and max(ranks) >= target_rank:
                break

            before_swipe = cur_screen
            self.driver.swipe(450, 1170, 450, 390, 500)
            self._sleep(0.5)
            next_screen = self._check_safety(None, cutoff_dt, check_cutoff=True)
            if self._frames_similar(before_swipe, next_screen, list_area):
                stable_bottom += 1
                if stable_bottom >= 2:
                    break
            else:
                stable_bottom = 0
            cur_screen = next_screen

        slot_state['stages'][stage]['status'] = 'done'
        self._persist_slot(root_state, slot_state)

    def _capture_weekly_stage(
        self,
        root_state: dict,
        slot_state: dict,
        cutoff_dt: Optional[datetime],
    ) -> None:
        stage = 'weekly'
        if slot_state['stages'][stage]['status'] in ('done', 'cutoff_partial'):
            return
        self._reset_stage_partial_captures(slot_state, stage)
        self._log('info', '[VS] Step 2: Entering Weekly VS ranking')
        screen = self._check_safety(None, cutoff_dt, check_cutoff=True)
        if not self._find_ocr_center(screen, WEEKLY_RANK_TAB_OCR_ALIASES, VS_TOP_TABS_AREA):
            self._open_vs_ranking(cutoff_dt)

        self._tap_ocr(WEEKLY_RANK_TAB_OCR_ALIASES, VS_TOP_TABS_AREA, cutoff_dt, settle=0.9)
        slot_state['stages'][stage]['captured_at'] = self._now_jst().isoformat()
        self._persist_slot(root_state, slot_state)

        self._ensure_my_alliance_checked(cutoff_dt)
        day_slug = WEEKDAY_SLUGS[int(slot_state['slot_weekday'])]
        self._scroll_top_down_capture(
            root_state,
            slot_state,
            stage,
            f'weekly_{day_slug}',
            WEEKLY_LIST_AREA,
            int(self.cfg['weekly_top_rank']),
            cutoff_dt,
        )

    def _tap_alliance_power_rank(self, cutoff_dt: Optional[datetime]) -> Tuple[int, int]:
        """Locate and tap '实力排行' in the Alliance menu, scrolling down if not initially visible."""
        targets = ('实力排行', '實力排行')
        for attempt in range(2):
            screen = self._check_safety(None, cutoff_dt, check_cutoff=True)
            pos = self._find_ocr_center(screen, targets, ALLIANCE_MENU_BUTTONS_AREA)
            if pos is not None:
                self.driver.tap(pos[0], pos[1])
                self._sleep(0.9)
                return pos
            if attempt == 0:
                self._sleep(0.6)

        for scroll_idx in range(1, 4):
            self._log(
                'info',
                f"[VS] '实力排行' not visible in Alliance menu; scrolling down ({scroll_idx}/3)...",
            )
            # Keep swipe strictly inside the scrollable Alliance button grid (y≈725..1205),
            # staying above the pinned bottom event banner (y≥1250, e.g. 同盟之星).
            self.driver.swipe(300, 1120, 300, 760, 400)
            self._sleep(0.7)
            screen = self._check_safety(None, cutoff_dt, check_cutoff=True)
            pos = self._find_ocr_center(screen, targets, ALLIANCE_MENU_BUTTONS_AREA)
            if pos is not None:
                self.driver.tap(pos[0], pos[1])
                self._sleep(0.9)
                return pos

        raise VSRecordsError("OCR target not found: '实力排行'")

    def _open_weekly_contribute_ranking(self, cutoff_dt: Optional[datetime]) -> None:
        """Navigate from World Map to Alliance -> 实力排行 -> 捐献 -> 每周."""
        self._return_to_world_map(cutoff_dt, check_cutoff=True)
        self._tap_template([TEMPLATE_ALLIANCE_ENTRY], cutoff_dt, settle=0.9)
        self._tap_alliance_power_rank(cutoff_dt)
        self._tap_ocr(CONTRIBUTE_TAB_OCR_ALIASES, None, cutoff_dt, settle=0.9)
        self._tap_ocr(WEEKLY_PERIOD_OCR_ALIASES, None, cutoff_dt, settle=0.9)
        self._on_weekly_contribute_screen = True

    def _capture_contribute_stage(
        self,
        root_state: dict,
        slot_state: dict,
        cutoff_dt: Optional[datetime],
    ) -> None:
        stage = 'contribute'
        if slot_state['stages'][stage]['status'] in ('done', 'cutoff_partial'):
            return
        self._reset_stage_partial_captures(slot_state, stage)
        self._log('info', '[VS] Step 4: Capturing Alliance Weekly Contribution ranking')
        self._open_weekly_contribute_ranking(cutoff_dt)

        slot_state['stages'][stage]['captured_at'] = self._now_jst().isoformat()
        self._persist_slot(root_state, slot_state)

        day_slug = WEEKDAY_SLUGS[int(slot_state['slot_weekday'])]
        self._scroll_top_down_capture(
            root_state,
            slot_state,
            stage,
            f'weekly_contribute_{day_slug}',
            CONTRIBUTE_LIST_AREA,
            int(self.cfg['contribute_top_rank']),
            cutoff_dt,
        )

    def _capture_contribute_unqualified_stage(
        self,
        root_state: dict,
        slot_state: dict,
        cutoff_dt: Optional[datetime],
    ) -> None:
        stage = 'contribute_unqualified'
        if slot_state['stages'][stage]['status'] in ('done', 'cutoff_partial'):
            return
        self._reset_stage_partial_captures(slot_state, stage)
        score_min = float(self.cfg['contribute_score_min'])
        self._log(
            'info',
            f'[VS] Capturing Alliance Weekly Contribution unqualified (< {int(round(score_min))})',
        )
        if not self._on_weekly_contribute_screen:
            self._open_weekly_contribute_ranking(cutoff_dt)

        slot_state['stages'][stage]['captured_at'] = self._now_jst().isoformat()
        self._persist_slot(root_state, slot_state)

        # Scroll to bottom (2 consecutive stable frames)
        prev = self._check_safety(None, cutoff_dt, check_cutoff=True)
        stable_count = 0
        for _ in range(30):
            self.driver.swipe(450, 1180, 450, 360, 300)
            self._sleep(0.5)
            cur = self._check_safety(None, cutoff_dt, check_cutoff=True)
            if self._frames_similar(prev, cur, CONTRIBUTE_LIST_AREA):
                stable_count += 1
                if stable_count >= 2:
                    prev = cur
                    break
            else:
                stable_count = 0
            prev = cur

        page_idx = 0
        stable_top_count = 0
        saw_valid_scores = False
        cur_screen = prev

        for _ in range(30):
            cur_screen = self._check_safety(cur_screen, cutoff_dt, check_cutoff=True)
            cur_screen, boxes = self._ocr_boxes_with_retry(cur_screen, CONTRIBUTE_LIST_AREA, cutoff_dt)
            scores = self._scores_from_list_boxes(boxes)
            if scores:
                saw_valid_scores = True
            has_below = any(s < score_min for s in scores)
            if not has_below and page_idx == 0 and scores:
                extracted_bottom = self._extract_contribute_unqualified_rows(
                    cur_screen,
                    self.ocr_engine,
                    precomputed_items=boxes,
                )
                if any(s_val < score_min for _r, _n, s_val, _sr in extracted_bottom):
                    has_below = True
            should_save = (not scores) or has_below
            if should_save:
                page_idx += 1
                out_path = self._save_stage_image(
                    slot_state,
                    stage,
                    f'weekly_contribute_unqualified_{page_idx:02d}.png',
                    cur_screen,
                )
                self._cache_put_ocr_items(out_path, CONTRIBUTE_LIST_AREA, boxes)
                self._persist_slot(root_state, slot_state)

            if scores and scores[0] >= score_min:
                break

            before_swipe = cur_screen
            self.driver.swipe(450, 390, 450, 1170, 500)
            self._sleep(0.5)
            next_screen = self._check_safety(None, cutoff_dt, check_cutoff=True)
            if self._frames_similar(before_swipe, next_screen, CONTRIBUTE_LIST_AREA):
                stable_top_count += 1
                if stable_top_count >= 2:
                    break
            else:
                stable_top_count = 0
            cur_screen = next_screen

        slot_state['stages'][stage]['all_reached'] = bool(page_idx == 0 and saw_valid_scores)
        slot_state['stages'][stage]['status'] = 'done'
        self._persist_slot(root_state, slot_state)

    def _stage_chat_labels(self, slot_state: dict, stage_name: str) -> Tuple[str, str]:
        wd = self._stage_weekday_name(slot_state)
        if stage_name == 'daily':
            return (f'daily ({wd}) VS records', f'daily ({wd}) screenshots')
        if stage_name == 'weekly':
            top_n = int(self.cfg['weekly_top_rank'])
            return (f'weekly Top {top_n} (end of {wd}) VS records', f'weekly Top {top_n} (end of {wd}) screenshots')
        if stage_name == 'contribute':
            top_n = int(self.cfg['contribute_top_rank'])
            return (f'alliance contribute Top {top_n} records', f'alliance contribute Top {top_n} screenshots')
        if stage_name == 'contribute_unqualified':
            thresh = self._format_threshold_label(float(self.cfg['contribute_score_min']))
            return (
                f'alliance contribute unqualified (< {thresh}) records',
                f'alliance contribute unqualified (< {thresh}) screenshots',
            )
        return STAGE_CHAT_LABELS[stage_name]

    def _chat_title_matches(self, screen: np.ndarray, chat_name: str) -> Tuple[bool, List[str]]:
        title_boxes = self._ocr_boxes(screen, CHAT_TITLE_AREA)
        if self._find_target_in_boxes(title_boxes, chat_name) is not None:
            return True, []
        raw_txts = [t for _, t, _ in title_boxes]
        joined_norm = re.sub(r'\s+', ' ', ' '.join(raw_txts)).strip().lower()
        collapsed_norm = re.sub(r'\s+', '', ' '.join(raw_txts)).lower()
        target_norm = re.sub(r'\s+', ' ', str(chat_name)).strip().lower()
        target_collapsed = re.sub(r'\s+', '', str(chat_name)).lower()
        matched = bool(target_norm in joined_norm or target_collapsed in collapsed_norm)
        return matched, raw_txts

    def _find_chat_room_in_list(
        self,
        screen: np.ndarray,
        chat_name: str,
    ) -> Tuple[Optional[Tuple[int, int]], List[str]]:
        """Find `chat_name` inside CHAT_PRIVATE_LIST_AREA, tolerating case and split OCR boxes."""
        boxes = self._ocr_boxes(screen, CHAT_PRIVATE_LIST_AREA)
        raw_txts = [t for _, t, _ in boxes]
        pos = self._find_target_in_boxes(boxes, chat_name)
        if pos is not None:
            return pos, raw_txts

        target_norm = re.sub(r'\s+', ' ', str(chat_name)).strip().lower()
        target_collapsed = re.sub(r'\s+', '', str(chat_name)).lower()
        if not target_collapsed:
            return None, raw_txts

        for xyxy, txt, _sc in boxes:
            txt_norm = re.sub(r'\s+', ' ', str(txt)).strip().lower()
            txt_collapsed = re.sub(r'\s+', '', str(txt)).lower()
            if target_norm in txt_norm or target_collapsed in txt_collapsed:
                return ((xyxy[0] + xyxy[2]) // 2, (xyxy[1] + xyxy[3]) // 2), raw_txts

        groups: List[List[Tuple[List[int], str, float]]] = []
        for xyxy, txt, _sc in boxes:
            s = str(txt).strip()
            if not s:
                continue
            ym = (xyxy[1] + xyxy[3]) / 2.0
            placed = False
            for grp in groups:
                grp_ym = sum(item[2] for item in grp) / len(grp)
                if abs(ym - grp_ym) <= 18.0:
                    grp.append((xyxy, s, ym))
                    placed = True
                    break
            if not placed:
                groups.append([(xyxy, s, ym)])

        for grp in groups:
            grp.sort(key=lambda item: (item[0][0], item[0][1]))
            joined = ' '.join(item[1] for item in grp)
            joined_norm = re.sub(r'\s+', ' ', joined).strip().lower()
            collapsed_norm = re.sub(r'\s+', '', joined).lower()
            if target_norm in joined_norm or target_collapsed in collapsed_norm:
                x1 = min(item[0][0] for item in grp)
                y1 = min(item[0][1] for item in grp)
                x2 = max(item[0][2] for item in grp)
                y2 = max(item[0][3] for item in grp)
                return ((x1 + x2) // 2, (y1 + y2) // 2), raw_txts

        return None, raw_txts

    def _open_vs_chat(self) -> None:
        self._return_to_world_map(cutoff_dt=None, check_cutoff=False)
        chat_name = self.cfg['chat_name']

        tab_pos = None
        for attempt in range(3):
            self.driver.tap(CHAT_BAR_POS[0], CHAT_BAR_POS[1])
            self._sleep(1.2)
            screen = self._check_safety(None, None, check_cutoff=False)
            already_in_room, _ = self._chat_title_matches(screen, chat_name)
            if already_in_room:
                return
            tab_pos = self._find_ocr_center(screen, '私聊', CHAT_TOP_TAB_AREA)
            if tab_pos is not None:
                break
            if attempt < 2:
                self._log(
                    'warning',
                    f"[VS] Chat did not open after tapping CHAT_BAR_POS (attempt {attempt + 1}/3); "
                    "dismissing transient overlay and retrying...",
                )
                close_pos = self.matcher.find_template(
                    screen, self._tpl(TEMPLATE_GENERAL_CLOSE_BTN), threshold=0.8
                )
                if close_pos is not None:
                    self.driver.tap(close_pos[0], close_pos[1])
                    self._sleep(0.5)
                    continue
                if self.matcher.find_template(screen, self._tpl(TEMPLATE_BASE_BTN), threshold=0.8) is None:
                    back_pos = self.matcher.find_template(
                        screen, self._tpl(TEMPLATE_GO_BACK_BTN), threshold=0.8
                    )
                    if back_pos is not None:
                        self.driver.tap(back_pos[0], back_pos[1])
                        self._sleep(0.7)
                        after_back = self._check_safety(None, None, check_cutoff=False)
                        tab_pos = self._find_ocr_center(after_back, '私聊', CHAT_TOP_TAB_AREA)
                        if tab_pos is not None:
                            break
                    self._return_to_world_map(cutoff_dt=None, check_cutoff=False)

        if tab_pos is None:
            raise VSRecordsError("OCR target not found: '私聊'")

        self.driver.tap(tab_pos[0], tab_pos[1])
        self._sleep(1.0)

        # Tapping '私聊' can restore directly into the last-visited private/group chat room
        # instead of showing the private chat list, or on cold launch the tap / list load can lag.
        screen = self._check_safety(None, None, check_cutoff=False)
        already_in_room, title_txts = self._chat_title_matches(screen, chat_name)
        if already_in_room:
            return
        if self._find_ocr_center(screen, '私聊', CHAT_TOP_TAB_AREA) is None:
            back_pos = self.matcher.find_template(
                screen, self._tpl(TEMPLATE_GO_BACK_BTN), threshold=0.8
            )
            if back_pos is not None:
                self.driver.tap(back_pos[0], back_pos[1])
                self._sleep(0.7)
                screen = self._check_safety(None, None, check_cutoff=False)

        found = False
        last_list_txts: List[str] = []
        pos, last_list_txts = self._find_chat_room_in_list(screen, chat_name)
        if pos is None:
            # Retry tapping '私聊' once in case cold-launch tap was swallowed or list was still loading.
            retry_tab = self._find_ocr_center(screen, '私聊', CHAT_TOP_TAB_AREA)
            if retry_tab is not None:
                self.driver.tap(retry_tab[0], retry_tab[1])
                self._sleep(1.2)
                screen = self._check_safety(None, None, check_cutoff=False)
                already_in_room, title_txts = self._chat_title_matches(screen, chat_name)
                if already_in_room:
                    return
                pos, last_list_txts = self._find_chat_room_in_list(screen, chat_name)

        if pos is not None:
            self.driver.tap(pos[0], pos[1])
            self._sleep(0.9)
            found = True
        else:
            for _ in range(3):
                self.driver.swipe(450, 1100, 450, 500, 400)
                self._sleep(0.6)
                screen = self._check_safety(None, None, check_cutoff=False)
                pos, last_list_txts = self._find_chat_room_in_list(screen, chat_name)
                if pos is not None:
                    self.driver.tap(pos[0], pos[1])
                    self._sleep(0.9)
                    found = True
                    break
        if not found:
            self._log(
                'warning',
                f'[VS] Chat room {chat_name!r} not found '
                f'(title_ocr={title_txts!r}, list_ocr={last_list_txts!r})',
            )
            raise VSRecordsError(
                f'Chat room not found: {chat_name!r} '
                f'(title_ocr={title_txts!r}, list_ocr={last_list_txts[:8]!r})'
            )

        title_screen = self._check_safety(None, None, check_cutoff=False)
        matched_title, raw_txts = self._chat_title_matches(title_screen, chat_name)
        if not matched_title:
            self._log('warning', f'[VS] Chat title OCR mismatch for {chat_name!r}: raw={raw_txts!r}')
            raise VSRecordsError(f'Opened chat does not match {chat_name!r} (OCR={raw_txts!r})')

    @staticmethod
    def _format_captured_at_ascii(captured_at_iso: Optional[str]) -> str:
        if not captured_at_iso:
            return 'N/A'
        try:
            return datetime.fromisoformat(str(captured_at_iso)).astimezone(JST).strftime('%Y-%m-%d %H:%M:%S JST')
        except Exception:
            return str(captured_at_iso)

    def _send_chat_text(self, text: str) -> None:
        """Tap input box, type ASCII text via driver, and tap send."""
        screen = self._check_safety(None, None, check_cutoff=False)
        input_pos = self.matcher.find_template(screen, self._tpl(TEMPLATE_CHAT_INPUT_BOX), threshold=0.8)
        tap_x, tap_y = input_pos if input_pos is not None else CHAT_INPUT_FALLBACK_POS
        self.driver.tap(tap_x, tap_y)
        self._sleep(0.5)
        if not self.driver.input_text(text):
            raise VSRecordsError(f'Failed to input VS chat text: {text!r}')
        self._sleep(0.5)
        send_screen = self._check_safety(None, None, check_cutoff=False)
        send_pos = self.matcher.find_template(send_screen, self._tpl(TEMPLATE_SEND_MSG_BTN), threshold=0.8)
        sx, sy = send_pos if send_pos is not None else CHAT_SEND_FALLBACK_POS
        self.driver.tap(sx, sy)
        self._sleep(0.8)

    @staticmethod
    def _format_threshold_label(val: float) -> str:
        if val >= 1_000_000:
            m = val / 1_000_000.0
            return f'{int(m)}M' if m == int(m) else f'{m:g}M'
        if val >= 1_000:
            k = val / 1_000.0
            return f'{int(k)}K' if k == int(k) else f'{k:g}K'
        return str(int(val))

    @staticmethod
    def _read_image_file(path: str) -> Optional[np.ndarray]:
        if not path or not os.path.isfile(path):
            return None
        try:
            data = np.fromfile(path, dtype=np.uint8)
            if data.size == 0:
                return None
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            return None

    def _save_daily_below_threshold_json(
        self,
        slot_state: dict,
        sorted_rows: List[dict],
    ) -> dict:
        """Atomically update week_<YYYY-MM-DD>[_test]/daily_below_threshold.json for this weekday."""
        week_dir = self._week_dir(slot_state)
        path = os.path.join(week_dir, 'daily_below_threshold.json')
        data = _load_json_dict(path)
        score_max = float(self.cfg['alliance_score_max'])
        wd_num = int(slot_state.get('target_weekday') or 1)
        wd_key = str(wd_num)
        days = data.get('days') if isinstance(data.get('days'), dict) else {}
        st_info = (slot_state.get('stages') or {}).get('daily') or {}
        members = [
            {
                'name': str(r['name']),
                'score': int(round(float(r['score']))),
                'score_fmt': format_vs_score_millions(float(r['score']), score_max),
            }
            for r in sorted_rows
        ]
        days[wd_key] = {
            'weekday_en': WEEKDAY_NAMES_EN.get(wd_num, 'Monday'),
            'weekday_zh': WEEKDAY_TAB_TEXTS.get(wd_num, '星期一'),
            'target_date': slot_state.get('target_date'),
            'captured_at': st_info.get('captured_at'),
            'members': members,
        }
        payload = {
            'week': slot_state.get('week') or get_week_monday_date(self._now_jst()).isoformat(),
            'threshold': int(round(score_max)),
            'updated_at': self._now_jst().isoformat(),
            'days': {k: days[k] for k in sorted(days.keys(), key=lambda x: int(x) if str(x).isdigit() else 99)},
        }
        _atomic_write_json(path, payload)
        return payload

    def _save_ranking_snapshot_json(
        self,
        slot_state: dict,
        stage_name: str,
        sorted_rows: List[dict],
    ) -> dict:
        """Atomically update weekly_ranking.json or contribute_ranking.json for this weekday."""
        filename = 'weekly_ranking.json' if stage_name == 'weekly' else 'contribute_ranking.json'
        top_rank = int(
            self.cfg['weekly_top_rank'] if stage_name == 'weekly' else self.cfg['contribute_top_rank']
        )
        week_dir = self._week_dir(slot_state)
        path = os.path.join(week_dir, filename)
        data = _load_json_dict(path)
        wd_num = int(slot_state.get('target_weekday') or 1)
        wd_key = str(wd_num)
        snapshots = data.get('snapshots') if isinstance(data.get('snapshots'), dict) else {}
        st_info = (slot_state.get('stages') or {}).get(stage_name) or {}

        members = []
        for r in sorted_rows:
            sc_val = r.get('score')
            if stage_name == 'weekly':
                members.append({
                    'rank': int(r['rank']),
                    'name': str(r['name']),
                    'score': int(round(float(sc_val))) if sc_val is not None else None,
                    'score_fmt': format_vs_score_millions(float(sc_val)) if sc_val is not None else None,
                })
            else:
                entry = {
                    'rank': int(r['rank']),
                    'name': str(r['name']),
                }
                if sc_val is not None:
                    entry['score'] = int(round(float(sc_val)))
                members.append(entry)

        snapshots[wd_key] = {
            'weekday_en': WEEKDAY_NAMES_EN.get(wd_num, 'Monday'),
            'weekday_zh': WEEKDAY_NAMES_ZH.get(wd_num, '星期一'),
            'target_date': slot_state.get('target_date'),
            'captured_at': st_info.get('captured_at'),
            'top_rank': top_rank,
            'members': members,
        }
        payload = {
            'week': slot_state.get('week') or get_week_monday_date(self._now_jst()).isoformat(),
            'updated_at': self._now_jst().isoformat(),
            'snapshots': {
                k: snapshots[k]
                for k in sorted(snapshots.keys(), key=lambda x: int(x) if str(x).isdigit() else 99)
            },
        }
        _atomic_write_json(path, payload)
        return payload

    def _save_contribute_unqualified_json(
        self,
        slot_state: dict,
        sorted_rows: List[dict],
    ) -> dict:
        """Atomically write week_<YYYY-MM-DD>[_test]/weekly_contribute_unqualified.json."""
        week_dir = self._week_dir(slot_state)
        path = os.path.join(week_dir, 'weekly_contribute_unqualified.json')
        score_min = float(self.cfg['contribute_score_min'])
        st_info = (slot_state.get('stages') or {}).get('contribute_unqualified') or {}
        members = []
        for r in sorted_rows:
            entry: Dict[str, Any] = {}
            if r.get('rank') is not None:
                entry['rank'] = int(r['rank'])
            entry['name'] = str(r['name'])
            entry['score'] = int(round(float(r['score'])))
            members.append(entry)
        payload = {
            'week': slot_state.get('week') or get_week_monday_date(self._now_jst()).isoformat(),
            'threshold': int(round(score_min)),
            'captured_at': st_info.get('captured_at'),
            'updated_at': self._now_jst().isoformat(),
            'count': len(members),
            'members': members,
        }
        _atomic_write_json(path, payload)
        return payload

    @staticmethod
    def _format_merged_day_score(member: dict, threshold: Optional[float] = None) -> Optional[str]:
        """Format a compact per-day score label for weekly merged summary (e.g. '0', '3.6M', '2.13M')."""
        raw_score = member.get('score')
        score_fmt = member.get('score_fmt')
        if raw_score is not None:
            try:
                val = float(raw_score)
                if int(round(val)) == 0:
                    return '0'
                if not score_fmt:
                    score_fmt = format_vs_score_millions(val, threshold)
            except (TypeError, ValueError):
                pass
        if not score_fmt:
            return None
        s = str(score_fmt).strip()
        if s.upper().endswith('M'):
            num = s[:-1]
            if '.' in num:
                num = num.rstrip('0').rstrip('.')
            if num in ('0', ''):
                return '0'
            return f'{num}M'
        return s

    @classmethod
    def _build_merged_daily_summary(
        cls,
        daily_json: dict,
        thresh_label: str,
        test_prefix: str = '',
    ) -> Tuple[Optional[str], List[str], int]:
        """Build (header, lines, unique_count) for week-to-date merged below-threshold members."""
        days = daily_json.get('days') if isinstance(daily_json, dict) else None
        if not isinstance(days, dict):
            return None, [], 0
        raw_thresh = daily_json.get('threshold')
        try:
            threshold = float(raw_thresh) if raw_thresh is not None else None
        except (TypeError, ValueError):
            threshold = None

        member_days: Dict[str, List[Tuple[int, Optional[str]]]] = {}
        recorded_wds: List[int] = []
        for wd_key in sorted(days.keys(), key=lambda x: int(x) if str(x).isdigit() else 99):
            try:
                wd_num = int(wd_key)
            except (TypeError, ValueError):
                continue
            day_entry = days.get(wd_key)
            if not isinstance(day_entry, dict):
                continue
            recorded_wds.append(wd_num)
            for m in day_entry.get('members') or []:
                if not isinstance(m, dict):
                    continue
                name = str(m.get('name') or '').strip()
                if not name:
                    continue
                dlist = member_days.setdefault(name, [])
                if all(w != wd_num for w, _ in dlist):
                    dlist.append((wd_num, cls._format_merged_day_score(m, threshold)))

        if not member_days:
            return None, [], 0

        min_wd, max_wd = min(recorded_wds), max(recorded_wds)
        if min_wd == max_wd:
            range_label = WEEKDAY_SHORT_EN.get(min_wd, f'D{min_wd}')
        else:
            range_label = f"{WEEKDAY_SHORT_EN.get(min_wd, f'D{min_wd}')}-{WEEKDAY_SHORT_EN.get(max_wd, f'D{max_wd}')}"

        sorted_members = sorted(
            member_days.items(),
            key=lambda kv: (-len(kv[1]), kv[1][0][0], kv[0]),
        )
        n_unique = len(sorted_members)
        count_label = '1 member' if n_unique == 1 else f'{n_unique} members'
        header = f'{test_prefix}VS Weekly Merged (< {thresh_label}, {range_label}, {count_label}):'
        lines = [
            f"- {name}: {', '.join(f'{WEEKDAY_SHORT_EN.get(w, str(w))}({sc})' if sc is not None else WEEKDAY_SHORT_EN.get(w, str(w)) for w, sc in day_pairs)}"
            for name, day_pairs in sorted_members
        ]
        return header, lines, n_unique

    def _send_chunked_chat_summary(
        self,
        header: str,
        lines: List[str],
        max_chars: int = 900,
        max_utf8_bytes: Optional[int] = None,
    ) -> bool:
        """Send header + lines to VS Records chat, chunked to <= max_chars and <= max_utf8_bytes (chunk 2+ omit header)."""
        byte_limit = max_chars if max_utf8_bytes is None else max_utf8_bytes
        raw_chunks: List[List[str]] = []
        cur_lines: List[str] = []
        cur_chars = len(header)
        cur_bytes = len(header.encode('utf-8'))
        for line in lines:
            need_nl = bool(cur_lines or not raw_chunks)
            line_chars = len(line)
            line_bytes = len(line.encode('utf-8'))
            add_chars = (1 if need_nl else 0) + line_chars
            add_bytes = (1 if need_nl else 0) + line_bytes
            if cur_lines and (cur_chars + add_chars > max_chars or cur_bytes + add_bytes > byte_limit):
                raw_chunks.append(cur_lines)
                cur_lines = [line]
                cur_chars = line_chars
                cur_bytes = line_bytes
            else:
                cur_lines.append(line)
                cur_chars += add_chars
                cur_bytes += add_bytes
        if cur_lines or not raw_chunks:
            raw_chunks.append(cur_lines)

        for idx, chunk_lines in enumerate(raw_chunks, start=1):
            if self._should_supervisor_yield():
                self._last_upload_yielded = True
                return False
            if idx == 1:
                self._send_chat_text('\n'.join([header] + chunk_lines))
            else:
                self._send_chat_text('\n'.join(chunk_lines))
        return True

    def _filter_and_parse_stage_images(
        self,
        root_state: dict,
        slot_state: dict,
        stage_name: str,
        stage_unsent: List[dict],
    ) -> List[dict]:
        """Parse player rows from saved PNGs and skip duplicate overlap pages before uploading."""
        parsed_rows = slot_state.setdefault('parsed_rows', {})
        stage_rows = parsed_rows.setdefault(stage_name, [])
        seen_names = {str(r.get('name')) for r in stage_rows if r.get('name')}
        seen_ranks = {int(r.get('rank')) for r in stage_rows if r.get('rank') is not None}

        saw_any_daily_ocr_row = False
        saw_any_contrib_unq_ocr_row = False
        to_upload: List[dict] = []
        for img in stage_unsent:
            if img.get('parsed'):
                to_upload.append(img)
                continue
            if self.ocr_engine is None:
                to_upload.append(img)
                continue
            img_path = img.get('path', '')
            area = (
                DAILY_LIST_AREA
                if stage_name == 'daily'
                else (WEEKLY_LIST_AREA if stage_name == 'weekly' else CONTRIBUTE_LIST_AREA)
            )
            cached_items = self._cache_pop_ocr_items(img_path, area)
            shot = None
            if cached_items is None:
                shot = self._read_image_file(img_path)
                if shot is None:
                    to_upload.append(img)
                    continue

            if stage_name == 'daily':
                score_max = float(self.cfg['alliance_score_max'])
                extracted = self._extract_daily_rows(
                    shot,
                    self.ocr_engine,
                    precomputed_items=cached_items,
                    img_loader=(lambda p=img_path: self._read_image_file(p)) if cached_items is not None else None,
                )
                if extracted:
                    saw_any_daily_ocr_row = True
                relevant = [(n, s_val, s_raw) for n, s_val, s_raw in extracted if s_val < score_max]
                all_already_seen = bool(relevant) and all(
                    (n in seen_names)
                    or (self._find_matching_stage_row(stage_rows, n, s_val) is not None)
                    for n, s_val, _s_raw in relevant
                )
            elif stage_name == 'contribute_unqualified':
                score_min = float(self.cfg['contribute_score_min'])
                extracted = self._extract_contribute_unqualified_rows(
                    shot,
                    self.ocr_engine,
                    precomputed_items=cached_items,
                    img_loader=(lambda p=img_path: self._read_image_file(p)) if cached_items is not None else None,
                )
                if extracted:
                    saw_any_contrib_unq_ocr_row = True
                relevant = [
                    (r, n, s_val, s_raw)
                    for r, n, s_val, s_raw in extracted
                    if s_val < score_min
                ]
                all_already_seen = bool(relevant) and all(
                    (n in seen_names)
                    or (r is not None and int(r) in seen_ranks)
                    or (self._find_matching_stage_row(stage_rows, n, s_val, r) is not None)
                    for r, n, s_val, _sr in relevant
                )
            else:
                top_rank = (
                    int(self.cfg['weekly_top_rank'])
                    if stage_name == 'weekly'
                    else int(self.cfg['contribute_top_rank'])
                )
                extracted = self._extract_ranked_rows(
                    shot,
                    area,
                    self.ocr_engine,
                    precomputed_items=cached_items,
                    img_loader=(lambda p=img_path: self._read_image_file(p)) if cached_items is not None else None,
                    rescan_contrib_badge=(stage_name == 'contribute'),
                )
                relevant = [(r, n, s_val, s_raw) for r, n, s_val, s_raw in extracted if 1 <= r <= top_rank]
                all_already_seen = bool(relevant) and all(
                    (n in seen_names)
                    or (int(r) in seen_ranks)
                    or (self._find_matching_stage_row(stage_rows, n, s_val, r) is not None)
                    for r, n, s_val, _sr in relevant
                )

            if all_already_seen:
                img['sent'] = True
                img['skipped_duplicate'] = True
                img['sent_at'] = self._now_jst().isoformat()
                self._persist_slot(root_state, slot_state)
                self._log(
                    'info',
                    f"[VS] Skipping duplicate {stage_name} screenshot "
                    f"{os.path.basename(img.get('path', ''))} "
                    f"(all {len(relevant)} player(s) already recorded)",
                )
                continue

            if stage_name == 'daily':
                for name, s_val, s_raw in relevant:
                    if name in seen_names or self._find_matching_stage_row(stage_rows, name, s_val) is not None:
                        continue
                    stage_rows.append({
                        'name': name,
                        'score': float(s_val),
                        'score_str': s_raw,
                    })
                    seen_names.add(name)
            elif stage_name == 'contribute_unqualified':
                for rank, name, s_val, s_raw in relevant:
                    existing = self._find_matching_stage_row(stage_rows, name, s_val, rank)
                    if existing is not None:
                        if existing.get('rank') is None and rank is not None:
                            existing['rank'] = int(rank)
                            seen_ranks.add(int(rank))
                        if (
                            not self._has_contrib_badge_prefix(existing.get('name', ''))
                            and self._has_contrib_badge_prefix(name)
                        ):
                            existing['name'] = name
                            seen_names.add(name)
                        continue
                    row_entry = {
                        'name': name,
                        'score': float(s_val),
                        'score_str': s_raw,
                    }
                    if rank is not None:
                        row_entry['rank'] = int(rank)
                        seen_ranks.add(int(rank))
                    stage_rows.append(row_entry)
                    seen_names.add(name)
            else:
                for rank, name, s_val, s_raw in relevant:
                    existing = self._find_matching_stage_row(stage_rows, name, s_val, rank)
                    if existing is not None:
                        if (
                            stage_name == 'contribute'
                            and not self._has_contrib_badge_prefix(existing.get('name', ''))
                            and self._has_contrib_badge_prefix(name)
                        ):
                            existing['name'] = name
                            seen_names.add(name)
                        continue
                    row_entry = {'rank': int(rank), 'name': name}
                    if s_val is not None:
                        row_entry['score'] = float(s_val)
                        row_entry['score_str'] = s_raw
                    stage_rows.append(row_entry)
                    seen_names.add(name)
                    seen_ranks.add(int(rank))

            img['parsed'] = True
            self._persist_slot(root_state, slot_state)
            to_upload.append(img)

        # If daily/contribute_unqualified screenshots were captured, OCR extracted >=1 member row, and ZERO members
        # were < threshold (and nothing was uploaded/started yet), treat as all_reached and skip uploading images.
        if (
            (stage_name == 'daily' and saw_any_daily_ocr_row and not stage_rows)
            or (stage_name == 'contribute_unqualified' and saw_any_contrib_unq_ocr_row and not stage_rows)
        ):
            all_stage_imgs = [img for img in slot_state.get('images', []) if img.get('stage') == stage_name]
            txt_flags = slot_state.get('text_messages') or {}
            if (
                not txt_flags.get(f'{stage_name}_finish_sent', False)
                and not any(img.get('sent', False) for img in all_stage_imgs)
            ):
                now_iso = self._now_jst().isoformat()
                for img in to_upload:
                    img['sent'] = True
                    img['skipped_all_reached'] = True
                    img['sent_at'] = now_iso
                slot_state['stages'][stage_name]['all_reached'] = True
                self._persist_slot(root_state, slot_state)
                return []

        return to_upload

    def _send_stage_summary(self, root_state: dict, slot_state: dict, stage_name: str) -> None:
        """Send per-stage CJK-friendly summary to in-game VS Records group chat, chunked to <= 900 chars/UTF-8 bytes."""
        txt_flags = slot_state.setdefault('text_messages', {})
        need_summary = not txt_flags.get(f'{stage_name}_summary_sent', False)
        need_merged = (
            stage_name == 'daily'
            and not txt_flags.get('daily_merged_summary_sent', False)
        )
        if not need_summary and not need_merged:
            return

        test_prefix = '[TEST] ' if slot_state.get('is_test') else ''
        wd = self._stage_weekday_name(slot_state)
        stage_rows = (slot_state.get('parsed_rows') or {}).get(stage_name) or []

        if stage_name == 'daily':
            score_max = float(self.cfg['alliance_score_max'])
            thresh = self._format_threshold_label(score_max)
            sorted_rows = sorted(
                stage_rows,
                key=lambda r: (-float(r.get('score', 0.0)), str(r.get('name') or '')),
            )
            daily_cnt = len(sorted_rows)
            daily_json = None
            if sorted_rows:
                daily_json = self._save_daily_below_threshold_json(slot_state, sorted_rows)

            if need_summary:
                if self._should_supervisor_yield():
                    self._last_upload_yielded = True
                    self._persist_slot(root_state, slot_state)
                    return
                if sorted_rows:
                    count_label = '1 member' if daily_cnt == 1 else f'{daily_cnt} members'
                    header = f'{test_prefix}VS daily ({wd}) Summary (< {thresh}, {count_label}):'
                    lines = [
                        f"- {r['name']}: {format_vs_score_millions(float(r['score']), score_max)}"
                        for r in sorted_rows
                    ]
                else:
                    header = f'{test_prefix}VS daily ({wd}) Summary (< {thresh}):'
                    lines = ['(no rows extracted)']
                if not self._send_chunked_chat_summary(header, lines):
                    self._persist_slot(root_state, slot_state)
                    return
                txt_flags['daily_summary_sent'] = True
                self._persist_slot(root_state, slot_state)

            if need_merged:
                if self._should_supervisor_yield():
                    self._last_upload_yielded = True
                    self._persist_slot(root_state, slot_state)
                    return
                merged_cnt = 0
                if sorted_rows and daily_json is not None:
                    m_header, m_lines, merged_cnt = self._build_merged_daily_summary(
                        daily_json, thresh, test_prefix=test_prefix
                    )
                    if m_header and m_lines:
                        if not self._send_chunked_chat_summary(m_header, m_lines):
                            self._persist_slot(root_state, slot_state)
                            return
                txt_flags['daily_merged_summary_sent'] = True
                self._persist_slot(root_state, slot_state)
                if sorted_rows:
                    stage_label = self._stage_progress_label(slot_state, 'daily')
                    self._notify_stage(
                        slot_state,
                        f'{stage_label} summary sent: {daily_cnt} member(s) < {thresh} '
                        f'(week-to-date: {merged_cnt} unique)',
                    )
            return

        if stage_name == 'contribute_unqualified':
            score_min = float(self.cfg['contribute_score_min'])
            thresh = self._format_threshold_label(score_min)
            sorted_rows = sorted(
                stage_rows,
                key=lambda r: (
                    -float(r.get('score', 0.0)),
                    int(r['rank']) if r.get('rank') is not None else 999999,
                    str(r.get('name') or ''),
                ),
            )
            unq_cnt = len(sorted_rows)
            if sorted_rows:
                self._save_contribute_unqualified_json(slot_state, sorted_rows)
                count_label = '1 member' if unq_cnt == 1 else f'{unq_cnt} members'
                header = f'{test_prefix}Alliance contribute unqualified (< {thresh}, {count_label}) Summary:'
                lines = [
                    f"- {r['name']}: {int(round(float(r['score']))):,}"
                    for r in sorted_rows
                ]
            else:
                header = f'{test_prefix}Alliance contribute unqualified (< {thresh}) Summary:'
                lines = ['(no rows extracted)']
            if self._should_supervisor_yield():
                self._last_upload_yielded = True
                self._persist_slot(root_state, slot_state)
                return
            if not self._send_chunked_chat_summary(header, lines):
                self._persist_slot(root_state, slot_state)
                return
            txt_flags['contribute_unqualified_summary_sent'] = True
            self._persist_slot(root_state, slot_state)
            if sorted_rows:
                stage_label = self._stage_progress_label(slot_state, 'contribute_unqualified')
                self._notify_stage(
                    slot_state,
                    f'{stage_label} summary sent: {unq_cnt} member(s) < {thresh}',
                )
            return

        if stage_name == 'weekly':
            top_n = int(self.cfg['weekly_top_rank'])
            header = f'{test_prefix}VS weekly Top {top_n} (end of {wd}) Summary:'
            sorted_rows = sorted(stage_rows, key=lambda r: int(r.get('rank', 999999)))
            if sorted_rows:
                self._save_ranking_snapshot_json(slot_state, 'weekly', sorted_rows)
                lines = [
                    (
                        f"{int(r['rank'])}: {r['name']} {format_vs_score_millions(float(r['score']))}"
                        if r.get('score') is not None
                        else f"{int(r['rank'])}: {r['name']}"
                    )
                    for r in sorted_rows
                ]
            else:
                lines = ['(no rows extracted)']
        else:
            top_n = int(self.cfg['contribute_top_rank'])
            header = f'{test_prefix}Alliance contribute Top {top_n} Summary:'
            sorted_rows = sorted(stage_rows, key=lambda r: int(r.get('rank', 999999)))
            if sorted_rows:
                self._save_ranking_snapshot_json(slot_state, 'contribute', sorted_rows)
                lines = [f"{int(r['rank'])}: {r['name']}" for r in sorted_rows]
            else:
                lines = ['(no rows extracted)']

        if self._should_supervisor_yield():
            self._last_upload_yielded = True
            self._persist_slot(root_state, slot_state)
            return
        if not self._send_chunked_chat_summary(header, lines):
            self._persist_slot(root_state, slot_state)
            return
        txt_flags[f'{stage_name}_summary_sent'] = True
        self._persist_slot(root_state, slot_state)

    def _send_stage_upload_bundle(
        self,
        root_state: dict,
        slot_state: dict,
        stage_name: str,
        unsent_all: List[dict],
        chat_name: str,
        album_idx_start: int,
    ) -> Tuple[int, int]:
        """Upload one stage ('daily', 'weekly', 'contribute') as unique images -> finish text -> summary."""
        st_info = (slot_state.get('stages') or {}).get(stage_name) or {}
        txt_flags = slot_state.setdefault('text_messages', {})
        all_stage_imgs = [img for img in slot_state.get('images', []) if img.get('stage') == stage_name]
        stage_unsent_raw = [img for img in unsent_all if img.get('stage') == stage_name]

        if stage_name in ('daily', 'contribute_unqualified') and st_info.get('all_reached'):
            if not txt_flags.get(f'{stage_name}_all_reached_sent', False):
                if self._should_supervisor_yield():
                    self._last_upload_yielded = True
                    self._persist_slot(root_state, slot_state)
                    return 0, album_idx_start
                test_prefix = '[TEST] ' if slot_state.get('is_test') else ''
                if stage_name == 'daily':
                    self._save_daily_below_threshold_json(slot_state, [])
                    wd = self._stage_weekday_name(slot_state)
                    thresh = self._format_threshold_label(float(self.cfg['alliance_score_max']))
                    msg = f'VS daily ({wd}): All members reached {thresh}!'
                    txt_flags['daily_merged_summary_sent'] = True
                else:
                    self._save_contribute_unqualified_json(slot_state, [])
                    thresh = self._format_threshold_label(float(self.cfg['contribute_score_min']))
                    msg = f'Alliance contribute weekly: All members reached {thresh}!'
                self._send_chat_text(f'{test_prefix}{msg}')
                self._notify_stage(slot_state, msg)
                txt_flags[f'{stage_name}_all_reached_sent'] = True
                txt_flags[f'{stage_name}_finish_sent'] = True
                txt_flags[f'{stage_name}_summary_sent'] = True
                self._persist_slot(root_state, slot_state)
            return 0, album_idx_start

        if not all_stage_imgs:
            return 0, album_idx_start

        need_finish = not txt_flags.get(f'{stage_name}_finish_sent', False)
        need_summary = not txt_flags.get(f'{stage_name}_summary_sent', False)
        need_merged = (
            stage_name == 'daily'
            and not txt_flags.get('daily_merged_summary_sent', False)
        )
        if not stage_unsent_raw and not need_finish and not need_summary and not need_merged:
            return 0, album_idx_start

        stage_unsent = self._filter_and_parse_stage_images(
            root_state, slot_state, stage_name, stage_unsent_raw
        )

        if stage_name in ('daily', 'contribute_unqualified') and st_info.get('all_reached'):
            if not txt_flags.get(f'{stage_name}_all_reached_sent', False):
                if self._should_supervisor_yield():
                    self._last_upload_yielded = True
                    self._persist_slot(root_state, slot_state)
                    return 0, album_idx_start
                test_prefix = '[TEST] ' if slot_state.get('is_test') else ''
                if stage_name == 'daily':
                    self._save_daily_below_threshold_json(slot_state, [])
                    wd = self._stage_weekday_name(slot_state)
                    thresh = self._format_threshold_label(float(self.cfg['alliance_score_max']))
                    msg = f'VS daily ({wd}): All members reached {thresh}!'
                    txt_flags['daily_merged_summary_sent'] = True
                else:
                    self._save_contribute_unqualified_json(slot_state, [])
                    thresh = self._format_threshold_label(float(self.cfg['contribute_score_min']))
                    msg = f'Alliance contribute weekly: All members reached {thresh}!'
                self._send_chat_text(f'{test_prefix}{msg}')
                self._notify_stage(slot_state, msg)
                txt_flags[f'{stage_name}_all_reached_sent'] = True
                txt_flags[f'{stage_name}_finish_sent'] = True
                txt_flags[f'{stage_name}_summary_sent'] = True
                self._persist_slot(root_state, slot_state)
            return 0, album_idx_start

        stage_label = self._stage_progress_label(slot_state, stage_name)
        _, shot_label = self._stage_chat_labels(slot_state, stage_name)
        test_prefix = '[TEST] ' if slot_state.get('is_test') else ''

        if stage_unsent and self._should_supervisor_yield():
            self._last_upload_yielded = True
            self._persist_slot(root_state, slot_state)
            return 0, album_idx_start

        if stage_unsent or need_finish:
            self._notify_stage(
                slot_state,
                f"Sending {stage_label} screenshots to {chat_name} ({len(stage_unsent)} image(s))...",
            )

        subdir = self.cfg['gallery_subdir']
        shared_dir = self.cfg['mumu_shared_dir']
        resolved_shared = (
            self.driver.resolve_shared_dir(shared_dir)
            if hasattr(self.driver, 'resolve_shared_dir')
            else (shared_dir or 'default')
        )
        grid = self.cfg['album_grid']
        batch_size = max(1, int(grid['cols']))
        start_x, start_y = int(grid['start_x']), int(grid['start_y'])
        dx = int(grid['dx'])

        album_idx = album_idx_start
        sent_now = 0
        total_unsent = len(stage_unsent)
        for batch_start in range(0, total_unsent, batch_size):
            if self._should_supervisor_yield():
                self._last_upload_yielded = True
                self._persist_slot(root_state, slot_state)
                return sent_now, album_idx
            batch = stage_unsent[batch_start:batch_start + batch_size]
            self.driver.clear_gallery_dir(
                gallery_subdir=subdir,
                shared_dir=shared_dir,
                notify_android=True,
            )
            pushed_paths = self.driver.push_images_to_gallery(
                [img['path'] for img in batch],
                gallery_subdir=subdir,
                shared_dir=shared_dir,
            )
            self._log(
                'info',
                f'[VS] Gallery batch push ({stage_name} {batch_start + 1}-{batch_start + len(batch)}/{total_unsent}): '
                f'shared_dir={resolved_shared!r}, subdir={subdir!r}, count={len(pushed_paths)}',
            )
            self._sleep(0.8)

            for slot_idx, img in enumerate(batch):
                if self._should_supervisor_yield():
                    self._last_upload_yielded = True
                    self._persist_slot(root_state, slot_state)
                    return sent_now, album_idx
                screen = self._check_safety(None, None, check_cutoff=False)
                album_pos = self.matcher.find_template(screen, self._tpl(TEMPLATE_CHAT_ALBUM_BTN), threshold=0.8)
                if album_pos is None:
                    self._tap_template([TEMPLATE_CHAT_PLUS_BTN], None, settle=0.8, check_cutoff=False)
                    self._tap_template([TEMPLATE_CHAT_ALBUM_BTN], None, settle=1.3, check_cutoff=False)
                else:
                    self.driver.tap(album_pos[0], album_pos[1])
                    self._sleep(1.3)

                tx = start_x + slot_idx * dx
                ty = start_y
                album_idx += 1
                self._check_safety(None, None, check_cutoff=False)
                self._log(
                    'info',
                    f'[VS] Tapping album Row 0 slot {slot_idx} ({stage_name} {batch_start + slot_idx + 1}/{total_unsent}): '
                    f'pos=({tx}, {ty})',
                )
                self.driver.tap(tx, ty)
                self._sleep(0.8)

                self._tap_template([TEMPLATE_CHAT_ALBUM_SEND_BTN], None, settle=0.9, check_cutoff=False)
                img['sent'] = True
                img['sent_at'] = self._now_jst().isoformat()
                sent_now += 1
                self._persist_slot(root_state, slot_state)

        active_stage_imgs = [
            img for img in all_stage_imgs
            if not img.get('skipped_duplicate') and not img.get('skipped_all_reached')
        ]
        total_sent = sum(1 for img in active_stage_imgs if img.get('sent'))
        stage_total = len(active_stage_imgs)
        if need_finish:
            if self._should_supervisor_yield():
                self._last_upload_yielded = True
                self._persist_slot(root_state, slot_state)
                return sent_now, album_idx
            cap_str = self._format_captured_at_ascii(st_info.get('captured_at'))
            cutoff_suffix = ' (cutoff)' if st_info.get('status') == 'cutoff_partial' else ''
            finish_msg = (
                f"{test_prefix}Finished sending {shot_label} ({total_sent}/{stage_total}), "
                f"captured time {cap_str}{cutoff_suffix}"
            )
            self._send_chat_text(finish_msg)
            txt_flags[f'{stage_name}_finish_sent'] = True
            self._persist_slot(root_state, slot_state)

        if stage_unsent or need_finish:
            self._notify_stage(
                slot_state,
                f"{stage_label} screenshots sent -> {chat_name} ({total_sent}/{stage_total} image(s))",
            )
        self._send_stage_summary(root_state, slot_state, stage_name)
        return sent_now, album_idx

    def _stage_has_pending_upload(self, slot_state: dict, stage_name: str) -> bool:
        st_info = (slot_state.get('stages') or {}).get(stage_name) or {}
        txt = slot_state.get('text_messages') or {}
        if stage_name in ('daily', 'contribute_unqualified') and st_info.get('all_reached'):
            return not txt.get(f'{stage_name}_all_reached_sent', False)
        imgs = [img for img in slot_state.get('images', []) if img.get('stage') == stage_name]
        if not imgs:
            return False
        if any(not img.get('sent', False) for img in imgs):
            return True
        if (
            not txt.get(f'{stage_name}_finish_sent', False)
            or not txt.get(f'{stage_name}_summary_sent', True)
        ):
            return True
        if stage_name == 'daily' and not txt.get('daily_merged_summary_sent', True):
            return True
        return False

    def _upload_pending_to_chat(self, root_state: dict, slot_state: dict) -> int:
        self._last_upload_yielded = False
        stages_dict = slot_state.get('stages') or {}
        pending_stages = [
            st for st in STAGE_ORDER
            if st in stages_dict and self._stage_has_pending_upload(slot_state, st)
        ]
        unsent = [img for img in slot_state.get('images', []) if not img.get('sent', False)]
        if not pending_stages:
            return 0

        if self._should_supervisor_yield():
            self._last_upload_yielded = True
            self._persist_slot(root_state, slot_state)
            return 0

        self._log('info', f'[VS] Step 5: Uploading {len(unsent)} image(s) across {pending_stages}')
        chat_name = self.cfg['chat_name']
        subdir = self.cfg['gallery_subdir']
        shared_dir = self.cfg['mumu_shared_dir']

        self._open_vs_chat()

        sent_total = 0
        album_idx = 0
        for stage_name in pending_stages:
            if self._should_supervisor_yield():
                self._last_upload_yielded = True
                self._persist_slot(root_state, slot_state)
                break
            stage_sent, album_idx = self._send_stage_upload_bundle(
                root_state=root_state,
                slot_state=slot_state,
                stage_name=stage_name,
                unsent_all=unsent,
                chat_name=chat_name,
                album_idx_start=album_idx,
            )
            sent_total += stage_sent
            if self._last_upload_yielded:
                break

        try:
            self.driver.clear_gallery_dir(
                gallery_subdir=subdir,
                shared_dir=shared_dir,
                notify_android=True,
            )
        except Exception:
            pass

        self._return_to_world_map(cutoff_dt=None, check_cutoff=False)
        return sent_total

    @staticmethod
    def _new_slot_state(inst: dict, now_jst: datetime) -> dict:
        stages = {
            st: {'status': 'pending', 'count': 0, 'captured_at': None}
            for st in inst['stages']
        }
        return {
            'slot_key': inst['slot_key'],
            'slot_name': inst['slot_name'],
            'is_test': bool(inst.get('is_test', False)),
            'slot_weekday': int(inst['date'].isoweekday()),
            'week': inst['week_monday'],
            'target_weekday': int(inst['target_weekday']),
            'target_date': inst['target_date'].isoformat(),
            'cutoff_iso': inst['cutoff_dt'].isoformat() if inst.get('cutoff_dt') else None,
            'started_at': now_jst.isoformat(),
            'completed_at': None,
            'incomplete_due_to_cutoff': False,
            'stages': stages,
            'images': [],
            'parsed_rows': {},
            'text_messages': {
                'capture_start_sent': False,
                'daily_finish_sent': False,
                'daily_summary_sent': False,
                'daily_merged_summary_sent': False,
                'daily_all_reached_sent': False,
                'weekly_finish_sent': False,
                'weekly_summary_sent': False,
                'contribute_finish_sent': False,
                'contribute_summary_sent': False,
                'contribute_unqualified_finish_sent': False,
                'contribute_unqualified_summary_sent': False,
                'contribute_unqualified_all_reached_sent': False,
            },
        }

    def _daily_result_fields(self, slot_state: dict) -> dict:
        stages = slot_state.get('stages') or {}
        has_daily = 'daily' in stages
        daily_all_reached = bool(has_daily and (stages['daily'] or {}).get('all_reached') is True)
        if daily_all_reached:
            daily_below_count: Optional[int] = 0
        elif has_daily:
            daily_below_count = len((slot_state.get('parsed_rows') or {}).get('daily') or [])
        else:
            daily_below_count = None
        has_contrib_unq = 'contribute_unqualified' in stages
        contrib_unq_all_reached = bool(
            has_contrib_unq and (stages['contribute_unqualified'] or {}).get('all_reached') is True
        )
        if contrib_unq_all_reached:
            contrib_unq_below_count: Optional[int] = 0
        elif has_contrib_unq:
            contrib_unq_below_count = len(
                (slot_state.get('parsed_rows') or {}).get('contribute_unqualified') or []
            )
        else:
            contrib_unq_below_count = None
        return {
            'daily_all_reached': daily_all_reached,
            'daily_below_count': daily_below_count,
            'threshold_label': self._format_threshold_label(float(self.cfg['alliance_score_max'])),
            'contribute_unqualified_all_reached': contrib_unq_all_reached,
            'contribute_unqualified_below_count': contrib_unq_below_count,
            'contribute_threshold_label': self._format_threshold_label(
                float(self.cfg['contribute_score_min'])
            ),
        }

    def flush_pending_uploads(
        self,
        supervisor_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Optional[dict]:
        """Finish any leftover unsent images/texts from an interrupted earlier slot."""
        prev_stop_fn = self._active_supervisor_stop_fn
        self._active_supervisor_stop_fn = (
            supervisor_stop_fn if supervisor_stop_fn is not None else self.supervisor_stop_fn
        )
        self._last_upload_yielded = False
        try:
            root_state = self.state_store.load()
            active = root_state.get('active_slot')
            if not isinstance(active, dict) or not self.state_store._data_has_pending_uploads(root_state):
                return None
            sent = self._upload_pending_to_chat(root_state, active)
            if self._last_upload_yielded:
                self._persist_slot(root_state, active)
                self._log(
                    'info',
                    f"[VS] Yielded mid-upload for {active.get('slot_key', '')} — "
                    "preserving remaining pending_uploads for next cycle.",
                )
                result = {
                    'slot_name': active.get('slot_name', ''),
                    'slot_key': active.get('slot_key', ''),
                    'is_test': bool(active.get('is_test', False)),
                    'target_weekday': active.get('target_weekday'),
                    'chat_name': self.cfg['chat_name'],
                    'status': 'yielded_during_upload',
                    'yielded': True,
                    'images_captured': sum(
                        1 for img in active.get('images', []) if not img.get('skipped_all_reached')
                    ),
                    'images_sent': sent,
                    'incomplete_due_to_cutoff': bool(active.get('incomplete_due_to_cutoff', False)),
                }
                result.update(self._daily_result_fields(active))
                return result
            active['completed_at'] = self._now_jst().isoformat()
            root_state['completed_slots'][active['slot_key']] = {
                'completed_at': active['completed_at'],
                'incomplete_due_to_cutoff': bool(active.get('incomplete_due_to_cutoff', False)),
                'counts': {k: v.get('count', 0) for k, v in active.get('stages', {}).items()},
            }
            root_state['active_slot'] = None
            self.state_store.save(root_state)
            result = {
                'slot_name': active.get('slot_name', ''),
                'slot_key': active.get('slot_key', ''),
                'is_test': bool(active.get('is_test', False)),
                'target_weekday': active.get('target_weekday'),
                'chat_name': self.cfg['chat_name'],
                'status': 'cutoff_partial' if active.get('incomplete_due_to_cutoff') else 'uploaded_resume',
                'images_captured': sum(
                    1 for img in active.get('images', []) if not img.get('skipped_all_reached')
                ),
                'images_sent': sent,
                'incomplete_due_to_cutoff': bool(active.get('incomplete_due_to_cutoff', False)),
            }
            result.update(self._daily_result_fields(active))
            return result
        finally:
            self._active_supervisor_stop_fn = prev_stop_fn

    def _send_error_notice_to_chat(
        self,
        slot_state: dict,
        cutoff_dt: Optional[datetime],
        zero_captured_on_cutoff: bool = False,
        active_stage: Optional[str] = None,
    ) -> None:
        """Best-effort short ASCII error notice to the in-game VS Records group chat."""
        try:
            now_jst = self._now_jst()
            is_test = bool(slot_state.get('is_test', False))
            test_prefix = '[TEST] ' if is_test else ''
            slot_name = str(slot_state.get('slot_name') or '')
            stages_dict = slot_state.get('stages') or {}
            is_contribute = (
                active_stage in ('contribute', 'contribute_unqualified')
                or slot_name in ('contribute', 'contribute_unqualified')
                or (
                    bool(stages_dict)
                    and all(st in ('contribute', 'contribute_unqualified') for st in stages_dict)
                )
            )
            record_label = 'Contribution records' if is_contribute else 'VS records'
            too_late = (cutoff_dt is not None and now_jst >= cutoff_dt) or (
                not is_test
                and slot_name in ('sat_weekly', 'sun_close')
                and now_jst.isoweekday() in (6, 7)
                and now_jst.hour >= 11
            )
            if zero_captured_on_cutoff:
                msg = f'{test_prefix}{record_label} capture incomplete, too late to retry.'
            elif too_late:
                msg = f'{test_prefix}{record_label} error, too late to retry.'
            elif self.will_retry_on_error:
                msg = f'{test_prefix}{record_label} error, will retry shortly.'
            else:
                msg = f'{test_prefix}{record_label} error.'

            screen = self._check_safety(None, None, check_cutoff=False)
            in_room, _ = self._chat_title_matches(screen, self.cfg['chat_name'])
            if not in_room:
                self._open_vs_chat()
            self._send_chat_text(msg)
        except Exception as exc:
            self._log('warning', f'[VS] Failed to send VS chat error notice: {exc}')

    def run(
        self,
        slot_instance: dict,
        supervisor_stop_fn: Optional[Callable[[], bool]] = None,
        phase_cb: Optional[Callable[[Optional[str]], None]] = None,
    ) -> dict:
        """Execute (or resume) a due VS Records slot through Steps 1-5."""
        self._ocr_cache.clear()
        self._on_weekly_contribute_screen = False
        prev_stop_fn = self._active_supervisor_stop_fn
        eff_stop_fn = supervisor_stop_fn if supervisor_stop_fn is not None else self.supervisor_stop_fn
        self._active_supervisor_stop_fn = eff_stop_fn
        self._last_upload_yielded = False
        try:
            root_state = self.state_store.load()
            active = root_state.get('active_slot')
            slot_key = slot_instance['slot_key']
            if isinstance(active, dict) and active.get('slot_key') == slot_key:
                slot_state = active
            else:
                if isinstance(active, dict) and self.state_store._data_has_pending_uploads(root_state):
                    flush_res = self.flush_pending_uploads(supervisor_stop_fn=eff_stop_fn)
                    if flush_res and flush_res.get('yielded'):
                        return flush_res
                    root_state = self.state_store.load()
                slot_state = self._new_slot_state(slot_instance, self._now_jst())
                self._persist_slot(root_state, slot_state)

            cutoff_dt = slot_instance.get('cutoff_dt')
            if slot_instance.get('forced'):
                cutoff_dt = None

            stages_dict = slot_state['stages']
            capture_plan = [
                ('daily', self._capture_daily_stage),
                ('weekly', self._capture_weekly_stage),
                ('contribute', self._capture_contribute_stage),
                ('contribute_unqualified', self._capture_contribute_unqualified_stage),
            ]

            txt_flags = slot_state.setdefault('text_messages', {})
            has_pending_capture = any(
                st_info.get('status') not in ('done', 'cutoff_partial')
                for st_info in stages_dict.values()
            )
            cutoff_hit = False
            active_stage = None
            captured_any_stage = False
            try:
                if has_pending_capture:
                    self._emit_phase('vs_capture', phase_cb=phase_cb)
                if (
                    has_pending_capture
                    and not txt_flags.get('capture_start_sent', False)
                    and (cutoff_dt is None or self._now_jst() < cutoff_dt)
                ):
                    test_prefix = '[TEST] ' if slot_state.get('is_test') else ''
                    self._open_vs_chat()
                    self._send_chat_text(f"{test_prefix}Starting {self._pre_capture_scope_label(slot_state)} records capture")
                    txt_flags['capture_start_sent'] = True
                    self._persist_slot(root_state, slot_state)
                    self._return_to_world_map(cutoff_dt=None, check_cutoff=False)
                try:
                    try:
                        for st_name, st_fn in capture_plan:
                            if st_name not in stages_dict:
                                continue
                            if stages_dict[st_name].get('status') in ('done', 'cutoff_partial'):
                                continue
                            active_stage = st_name
                            captured_any_stage = True
                            stage_label = self._stage_progress_label(slot_state, st_name)
                            self._notify_stage(slot_state, f"Starting {stage_label} capture...")
                            st_fn(root_state, slot_state, cutoff_dt)
                            n_cnt = int(stages_dict[st_name].get('count', 0))
                            if not (
                                st_name in ('daily', 'contribute_unqualified')
                                and stages_dict[st_name].get('all_reached')
                            ):
                                self._notify_stage(
                                    slot_state,
                                    f"{stage_label} capture complete ({n_cnt} image(s))",
                                )
                        if captured_any_stage and active_stage not in ('contribute', 'contribute_unqualified'):
                            self._return_to_world_map(cutoff_dt=None, check_cutoff=False)
                    except VSCutoffReached:
                        cutoff_hit = True
                        slot_state['incomplete_due_to_cutoff'] = True
                        for st_info in stages_dict.values():
                            if st_info['status'] == 'pending':
                                st_info['status'] = 'cutoff_partial'
                        self._persist_slot(root_state, slot_state)
                        self._log('warning', f'[VS] Cutoff reached for {slot_key}; uploading partial captures')
                        if active_stage is not None:
                            n_cnt = int(stages_dict[active_stage].get('count', 0))
                            stage_label = self._stage_progress_label(slot_state, active_stage)
                            self._notify_stage(
                                slot_state,
                                f"{stage_label} capture complete ({n_cnt} image(s)) (cutoff reached)",
                            )
                        self._return_to_world_map(cutoff_dt=None, check_cutoff=False)
                        if not slot_state.get('images'):
                            self._send_error_notice_to_chat(
                                slot_state,
                                cutoff_dt,
                                zero_captured_on_cutoff=True,
                                active_stage=active_stage,
                            )
                            try:
                                self._return_to_world_map(cutoff_dt=None, check_cutoff=False)
                            except Exception:
                                pass
                finally:
                    if has_pending_capture:
                        self._emit_phase(None, phase_cb=phase_cb)

                # Safe-Yield Gate A: strictly after all screenshots are captured, BEFORE upload.
                if self._should_supervisor_yield(eff_stop_fn):
                    self._persist_slot(root_state, slot_state)
                    self._log(
                        'info',
                        f'[VS] Supervisor stop requested after capture for {slot_key} — '
                        'yielding before upload (pending_uploads preserved).',
                    )
                    counts = {k: int(v.get('count', 0)) for k, v in slot_state.get('stages', {}).items()}
                    result = {
                        'slot_name': slot_instance['slot_name'],
                        'slot_key': slot_key,
                        'is_test': bool(slot_state.get('is_test', False)),
                        'target_weekday': slot_state.get('target_weekday'),
                        'chat_name': self.cfg['chat_name'],
                        'status': 'yielded_before_upload',
                        'yielded': True,
                        'counts': counts,
                        'images_captured': sum(
                            1 for img in slot_state.get('images', []) if not img.get('skipped_all_reached')
                        ),
                        'images_sent': 0,
                        'incomplete_due_to_cutoff': bool(slot_state.get('incomplete_due_to_cutoff', False)),
                    }
                    result.update(self._daily_result_fields(slot_state))
                    return result

                sent_now = self._upload_pending_to_chat(root_state, slot_state)
                if self._last_upload_yielded:
                    self._persist_slot(root_state, slot_state)
                    self._log(
                        'info',
                        f'[VS] Supervisor stop requested mid-upload for {slot_key} — '
                        'yielding cleanly with remaining pending_uploads preserved.',
                    )
                    counts = {k: int(v.get('count', 0)) for k, v in slot_state.get('stages', {}).items()}
                    result = {
                        'slot_name': slot_instance['slot_name'],
                        'slot_key': slot_key,
                        'is_test': bool(slot_state.get('is_test', False)),
                        'target_weekday': slot_state.get('target_weekday'),
                        'chat_name': self.cfg['chat_name'],
                        'status': 'yielded_during_upload',
                        'yielded': True,
                        'counts': counts,
                        'images_captured': sum(
                            1 for img in slot_state.get('images', []) if not img.get('skipped_all_reached')
                        ),
                        'images_sent': sent_now,
                        'incomplete_due_to_cutoff': bool(slot_state.get('incomplete_due_to_cutoff', False)),
                    }
                    result.update(self._daily_result_fields(slot_state))
                    return result
            except TaskKilled:
                raise
            except Exception:
                self._send_error_notice_to_chat(
                    slot_state, cutoff_dt, active_stage=active_stage
                )
                raise
            slot_state['completed_at'] = self._now_jst().isoformat()
            root_state['completed_slots'][slot_key] = {
                'completed_at': slot_state['completed_at'],
                'incomplete_due_to_cutoff': bool(slot_state.get('incomplete_due_to_cutoff', False)),
                'counts': {k: v.get('count', 0) for k, v in slot_state.get('stages', {}).items()},
            }
            root_state['active_slot'] = None
            self.state_store.save(root_state)

            counts = {k: int(v.get('count', 0)) for k, v in slot_state.get('stages', {}).items()}
            result = {
                'slot_name': slot_instance['slot_name'],
                'slot_key': slot_key,
                'is_test': bool(slot_state.get('is_test', False)),
                'target_weekday': slot_state.get('target_weekday'),
                'chat_name': self.cfg['chat_name'],
                'status': 'cutoff_partial' if (cutoff_hit or slot_state.get('incomplete_due_to_cutoff')) else 'completed',
                'counts': counts,
                'images_captured': sum(
                    1 for img in slot_state.get('images', []) if not img.get('skipped_all_reached')
                ),
                'images_sent': sent_now,
                'incomplete_due_to_cutoff': bool(slot_state.get('incomplete_due_to_cutoff', False)),
            }
            result.update(self._daily_result_fields(slot_state))
            return result
        finally:
            self._active_supervisor_stop_fn = prev_stop_fn
            self._ocr_cache.clear()
