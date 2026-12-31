# -*- coding: utf-8 -*-
"""Automated Desert Storm Battlefield (DSB) roster & battle results capture and OCR task."""
from copy import deepcopy
import csv
from datetime import date, datetime, time as dt_time, timedelta
from difflib import SequenceMatcher
import io
import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.atomic_io import atomic_write_bytes, atomic_write_json, remove_file_retry
from core.cancel import TaskKilled
from tasks.vs_records_task import (
    JST,
    TEMPLATE_BASE_BTN,
    TEMPLATE_BASE_RELOCATED_POPUP,
    TEMPLATE_GENERAL_CLOSE_BTN,
    TEMPLATE_GO_BACK_BTN,
    TEMPLATE_WORLD_BTN,
    VSRecordsTask,
    _parse_hhmmss,
    get_week_monday_date,
    to_jst,
)
from vision.matcher import TemplateMatcher
from vision.ocr import OCREngine


DEFAULT_GUARD_MINUTES = 15
DEFAULT_PRE_WAIT_MINUTES = 5
DEFAULT_MAX_AGE_DAYS = 90
DEFAULT_MAIL_LOOKBACK_HOURS = 4.0
DEFAULT_MAIN_MAIL_LOOKBACK_HOURS = 20.0
DEFAULT_MAIL_LOOKAHEAD_HOURS = 24.0
DEFAULT_SIGNUP_TIME_SLOTS = {'A': 1, 'B': 3}
DEFAULT_SIGNUP_TAB_MAX_SWIPES = 4
DEFAULT_RESULTS_MAX_PAGES = 20
DEFAULT_SIGNUP_MAX_PAGES = 35
DEFAULT_SIGNUP_MAX_RANK_EXPANDS = 12
DEFAULT_SIGNUP_SCROLL_SWIPE = (450, 1100, 450, 750, 450)
DEFAULT_MEMBERS_SCROLL_SWIPE = (450, 1280, 450, 660, 450)
DEFAULT_SIGNUP_SETTLE_DELAY = 0.6

VALID_TEAMS = ('A', 'B')
SIGNUP_RANK_ORDER = {'R5': 0, 'R4': 1, 'R3': 2, 'R2': 3, 'R1': 4}

DEFAULT_DSB_SCHEDULE = {
    'signup': {
        'enabled': False,
        'weekdays': [],
        'time': '20:00',
        'kind': 'signup',
        'teams': ['A', 'B'],
        'valid_until': '23:59',
        'once_per': 'week',
    },
    'members': {
        'weekdays': [4],  # ISO Thursday
        'time': '12:00',
        'kind': 'members',
        'teams': ['A', 'B'],
        'valid_until_next_day': '20:20',  # Window: Thu 11:00 ~ Fri 20:20 JST
    },
    'fri_results': {
        'weekdays': [5],  # ISO Friday
        'time': '20:30',
        'kind': 'results',
        'teams': ['A'],
        'valid_until_next_day': '10:20',  # Window: Fri 20:30 ~ Sat 10:20 JST
    },
    'sat_results': {
        'weekdays': [6],  # ISO Saturday
        'time': '10:30',
        'kind': 'results',
        'teams': ['B'],
        'valid_until_next_day': '10:30',
    },
}

DEFAULT_MAIN_DSB_SCHEDULE = {
    'signup': {
        'enabled': False,
        'weekdays': [],
        'time': '20:00',
        'kind': 'signup',
        'teams': ['A', 'B'],
        'valid_until': '23:59',
        'once_per': 'week',
    },
    'members': {
        'weekdays': [5],  # ISO Friday 04:30 JST (inside Thu 11:00 ~ Fri 20:20 window)
        'time': '04:30',
        'kind': 'members',
        'teams': ['A', 'B'],
        'valid_until': '20:20',
        'valid_until_next_day': None,
    },
    'fri_results': {
        'weekdays': [6],  # ISO Saturday 04:30 JST (inside Fri 20:30 ~ Sat 10:20 window)
        'time': '04:30',
        'kind': 'results',
        'teams': ['A'],
        'valid_until': '10:20',
        'valid_until_next_day': None,
    },
    'sat_results': {
        'weekdays': [7],  # ISO Sunday 04:30 JST (after Saturday morning Team B battle)
        'time': '04:30',
        'kind': 'results',
        'teams': ['B'],
        'valid_until': '23:59',
        'valid_until_next_day': None,
    },
}

# Verified screen regions for 900x1600 Last War portrait layout
DSB_EMAIL_CATEGORY_AREA = (160, 120, 500, 1320)
DSB_EMAIL_LIST_AREA = (40, 260, 860, 1440)
DSB_MAIL_TITLE_AREA = (100, 50, 750, 145)
DSB_MAIL_TIMESTAMP_AREA = (220, 1340, 680, 1415)
DSB_RESULTS_HEADER_AREA = (200, 360, 700, 1330)
DSB_RESULTS_LIST_AREA = (40, 375, 860, 1345)

# Verified DSB Special Event & Signup regions (900x1600)
DSB_SPECIAL_EVENT_SCAN_AREA = (650, 150, 900, 1100)
DSB_EVENT_TABS_AREA = (20, 100, 880, 210)
DSB_SPECIAL_EVENT_HEADER_AREA = (0, 0, 300, 90)
DSB_SIGNUP_TITLE_AREA = (15, 210, 420, 305)
DSB_SELECT_MEMBERS_BTN_AREA = (450, 1445, 755, 1575)
DSB_WELCOME_POPUP_AREA = (140, 540, 800, 1160)
DSB_SIGNUP_MODAL_TITLE_AREA = (220, 130, 690, 240)
DSB_SIGNUP_LIST_AREA = (60, 625, 845, 1240)
DSB_SIGNUP_BADGE_COL_AREA = (70, 625, 140, 1240)
DSB_SIGNUP_TRIANGLE_COL_AREA = (770, 625, 840, 1240)
DSB_TIME_DROPDOWN_LIST_AREA = (130, 515, 815, 765)
DSB_TIME_DROPDOWN_HEADER_AREA = (340, 445, 600, 510)
# Verified DSB Registration (人員 / thu_members) regions (900x1600)
DSB_MEMBERS_BTN_AREA = (755, 675, 885, 825)
DSB_TEAM_A_CARD_AREA = (80, 895, 440, 1025)
DSB_TEAM_B_CARD_AREA = (460, 895, 820, 1025)
DSB_MEMBERS_MODAL_TEAM_AREA = (120, 265, 450, 345)
DSB_MEMBERS_LIST_AREA = (60, 520, 845, 1385)
DSB_MEMBERS_BADGE_COL_AREA = (70, 520, 140, 1385)
DSB_MEMBERS_TRIANGLE_COL_AREA = (770, 520, 840, 1385)
DSB_MEMBERS_MAIN_COL_X = (535, 630)
DSB_MEMBERS_SUB_COL_X = (665, 760)

TEMPLATE_EMAIL_ENTRY = 'email_entry.png'
TEMPLATE_SPECIAL_EVENT_ENTRY = 'special_event_entry.png'
TEMPLATE_SPECIAL_EVENT_ENTRIES = ('special_event_entry.png', 'special_event_entry_2.png')
TEMPLATE_DSB_EVENT_TAB = 'dsb_event_tab.png'
TEMPLATE_DSB_SELECT_MEMBERS_BTN = 'dsb_select_members_btn.png'
TEMPLATE_DSB_MEMBERS_BTN = 'dsb_members_btn.png'
TEMPLATE_DSB_BACK_BTN = 'dsb_back_btn.png'
TEMPLATE_DSB_WELCOME_POPUP_STAMP = 'dsb_welcome_popup_stamp.png'
TEMPLATE_DSB_TIME_DROPDOWN_BTN = 'dsb_time_dropdown_btn.png'
TEMPLATE_DSB_GROUP_COLLAPSED_TRI = 'dsb_group_collapsed_tri.png'
TEMPLATE_DSB_GROUP_EXPANDED_TRI = 'dsb_group_expanded_tri.png'

EMAIL_ACTIVITY_KEYWORDS = ('活動', '活动')
DSB_EVENT_KEYWORDS = ('沙漠風暴', '沙漠风暴', '沙漠戰場', '沙漠战场')
DSB_SIGNUP_TITLE_KEYWORDS = ('沙漠風暴戰場', '沙漠风暴战场')
DSB_SIGNUP_MODAL_KEYWORDS = ('選擇參戰人員', '选择参战人员', '選擇成員', '选择成员')
DSB_SELECT_MEMBERS_KEYWORDS = ('選擇成員', '选择成员')
DSB_MEMBERS_BTN_KEYWORDS = ('人員', '人员')
DSB_WELCOME_POPUP_KEYWORDS = ('並肩戰鬥', '并肩战斗', '移入')
DSB_TIME_DROPDOWN_HEADER_KEYWORDS = ('當地時間', '当地时间')
DSB_SIGNUP_IGNORE_WORDS = (
    '作戰指揮', '作战指挥', '參戰人員', '参战人员', '替補', '替补',
    '搜索成員', '搜索成员', '請求出戰', '请求出战', '主力', '後備', '后备',
)
DSB_RESULT_MAIL_EVENT_KEYWORDS = ('沙漠風暴', '沙漠风暴')
DSB_RESULT_MAIL_RESULT_KEYWORDS = ('戰鬥結果', '战斗结果')
DSB_PERSONAL_SCORE_KEYWORDS = ('個人積分', '个人积分')
DSB_RESULTS_HEADER_IGNORE_WORDS = (
    '個人積分',
    '个人积分',
    '戰鬥狀態',
    '战斗状态',
    'MVP',
    'mvp',
    '總分',
    '总分',
)

_ALLIANCE_TAG_RE = re.compile(r'^\s*(?:\[[^\]]{1,12}\]|【[^】]{1,12}】)\s*')
_SCORE_TOKEN_RE = re.compile(r'^\d{1,3}(?:,\d{3})*$|^\d+$')
_TIMESTAMP_RE = re.compile(r'(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})')
_SIGNUP_POWER_RE = re.compile(
    r'(?:英雄)?[總总]?[戰战][鬥斗]力[:：\s]*([0-9]+(?:\.[0-9]+)?\s*[KMBkmb]?)'
)
_SIGNUP_TIME_RANGE_RE = re.compile(r'\d{1,2}:\d{2}\s*[~～\-]\s*\d{1,2}:\d{2}')
_SIGNUP_COUNT_RE = re.compile(r'^\d+\s*/\s*\d+$')


class DSBRecordsError(RuntimeError):
    """Base error raised when DSB Records automation encounters a fatal step error."""


class DSBBaseRelocatedError(DSBRecordsError):
    """Raised immediately if base_relocated_popup is detected mid-DSB."""


def strip_alliance_tag(raw_name: str) -> str:
    """Strip a leading alliance tag prefix like '[DGET]' or '【TEST】' from a player name."""
    original = str(raw_name or '').strip()
    if not original:
        return ''
    stripped = _ALLIANCE_TAG_RE.sub('', original).strip()
    return stripped if stripped else original


def _normalize_teams(slot_cfg: dict, default_teams: Sequence[str] = ('A',)) -> List[str]:
    """Normalize 'teams' or legacy/single 'team' config into deduplicated uppercase ['A'/'B']."""
    raw_teams = slot_cfg.get('teams')
    candidates: List[str] = []
    if isinstance(raw_teams, (list, tuple)):
        candidates = [str(t).strip().upper() for t in raw_teams if str(t).strip()]
    elif isinstance(raw_teams, str) and raw_teams.strip():
        candidates = [raw_teams.strip().upper()]
    else:
        raw_team = slot_cfg.get('team')
        if isinstance(raw_team, str) and raw_team.strip():
            candidates = [raw_team.strip().upper()]

    result: List[str] = []
    for t in candidates:
        if t in VALID_TEAMS and t not in result:
            result.append(t)
    if result:
        return result
    return [t for t in default_teams if t in VALID_TEAMS] or ['A']


def _normalize_weekdays(raw_wds, default_wds: Sequence[int]) -> List[int]:
    if not isinstance(raw_wds, (list, tuple)):
        return list(default_wds)
    out: List[int] = []
    for w in raw_wds:
        if isinstance(w, bool):
            continue
        try:
            iv = int(w)
        except (TypeError, ValueError):
            continue
        if 1 <= iv <= 7 and iv not in out:
            out.append(iv)
    return out if out else list(default_wds)


def _normalize_time_str(raw_val, default_val: Optional[str]) -> Optional[str]:
    if raw_val is None:
        return None
    s = str(raw_val).strip()
    if not s:
        return None
    try:
        _parse_hhmmss(s)
        return s
    except ValueError:
        return default_val


def _normalize_signup_time_slots(raw_slots) -> Dict[str, int]:
    """Normalize 1-based signup time slot indices for teams A/B (defaults A=1, B=3)."""
    out = dict(DEFAULT_SIGNUP_TIME_SLOTS)
    if not isinstance(raw_slots, dict):
        return out
    for team in VALID_TEAMS:
        raw_val = raw_slots.get(team, raw_slots.get(team.lower()))
        if raw_val is None:
            continue
        if isinstance(raw_val, bool):
            print(f"[!] [DSB] Invalid signup_time_slots[{team!r}]={raw_val!r} — using default {out[team]}.")
            continue
        try:
            iv = int(raw_val)
        except (TypeError, ValueError):
            print(f"[!] [DSB] Invalid signup_time_slots[{team!r}]={raw_val!r} — using default {out[team]}.")
            continue
        if iv >= 1:
            out[team] = iv
        else:
            print(f"[!] [DSB] signup_time_slots[{team!r}]={iv} must be >= 1 — using default {out[team]}.")
    return out


def _normalize_scroll_swipe(
    raw_swipe,
    default: Tuple[int, int, int, int, int] = DEFAULT_SIGNUP_SCROLL_SWIPE,
) -> Tuple[int, int, int, int, int]:
    if isinstance(raw_swipe, (list, tuple)) and len(raw_swipe) == 5:
        try:
            vals = tuple(int(v) for v in raw_swipe)
            if vals[4] > 0:
                return vals  # type: ignore[return-value]
        except (TypeError, ValueError):
            pass
    return default


def normalize_dsb_config(raw_cfg: Optional[dict], *, mode: str = 'alt') -> dict:
    """Merge user account dsb_records config with defaults (mode='alt' or 'main')."""
    cfg = deepcopy(raw_cfg) if isinstance(raw_cfg, dict) else {}
    sched_raw = cfg.get('schedule') if isinstance(cfg.get('schedule'), dict) else {}
    is_main = str(mode or 'alt').strip().lower() == 'main'
    base_schedule = DEFAULT_MAIN_DSB_SCHEDULE if is_main else DEFAULT_DSB_SCHEDULE
    default_lookback = DEFAULT_MAIN_MAIL_LOOKBACK_HOURS if is_main else DEFAULT_MAIL_LOOKBACK_HOURS
    schedule: Dict[str, dict] = {}
    # Backward compat: map legacy 'thu_members' key -> 'members'
    norm_sched_raw: Dict[str, dict] = {}
    for k, v in sched_raw.items():
        if isinstance(v, dict):
            canon_k = 'members' if str(k).strip() == 'thu_members' else str(k).strip()
            norm_sched_raw[canon_k] = v

    for name, defaults in base_schedule.items():
        merged = deepcopy(defaults)
        user_slot = norm_sched_raw.get(name)
        if isinstance(user_slot, dict):
            # If user explicitly supplied 'team' without 'teams', clear default 'teams' first
            if 'team' in user_slot and 'teams' not in user_slot:
                merged.pop('teams', None)
            # If user explicitly supplied same-day 'valid_until' without 'valid_until_next_day',
            # clear inherited next-day cutoff (e.g. main-mode config re-normalized under mode='alt').
            if 'valid_until' in user_slot and 'valid_until_next_day' not in user_slot:
                merged['valid_until_next_day'] = None
            merged.update(deepcopy(user_slot))
        default_enabled = bool(defaults.get('enabled', True))
        merged['enabled'] = bool(merged.get('enabled', default_enabled))
        merged['weekdays'] = _normalize_weekdays(merged.get('weekdays'), defaults['weekdays'])
        merged['time'] = _normalize_time_str(merged.get('time'), defaults['time']) or defaults['time']
        kind = str(merged.get('kind', defaults['kind']) or defaults['kind']).strip().lower()
        merged['kind'] = kind if kind in ('members', 'results', 'signup') else defaults['kind']
        merged['teams'] = _normalize_teams(merged, defaults['teams'])
        merged.pop('team', None)
        once_per = str(merged.get('once_per', defaults.get('once_per', 'week')) or 'week').strip().lower()
        merged['once_per'] = once_per if once_per in ('week', 'day') else 'week'
        if 'valid_until' in merged:
            merged['valid_until'] = _normalize_time_str(
                merged.get('valid_until'), defaults.get('valid_until')
            )
        if 'valid_until_next_day' in merged:
            merged['valid_until_next_day'] = _normalize_time_str(
                merged.get('valid_until_next_day'), defaults.get('valid_until_next_day')
            )
        schedule[name] = merged

    for extra_name, extra_val in norm_sched_raw.items():
        if extra_name in schedule or not isinstance(extra_val, dict):
            continue
        merged = deepcopy(extra_val)
        merged['enabled'] = bool(merged.get('enabled', True))
        merged['weekdays'] = _normalize_weekdays(merged.get('weekdays'), [5])
        merged['time'] = _normalize_time_str(merged.get('time'), '20:30') or '20:30'
        kind = str(merged.get('kind', 'results') or 'results').strip().lower()
        merged['kind'] = kind if kind in ('members', 'results', 'signup') else 'results'
        merged['teams'] = _normalize_teams(merged, ['A'])
        merged.pop('team', None)
        once_per = str(merged.get('once_per', 'week') or 'week').strip().lower()
        merged['once_per'] = once_per if once_per in ('week', 'day') else 'week'
        if 'valid_until' in merged:
            merged['valid_until'] = _normalize_time_str(merged.get('valid_until'), None)
        if 'valid_until_next_day' in merged:
            merged['valid_until_next_day'] = _normalize_time_str(
                merged.get('valid_until_next_day'), None
            )
        schedule[extra_name] = merged

    raw_max_age = cfg.get('max_age_days', DEFAULT_MAX_AGE_DAYS)
    if raw_max_age is None:
        max_age_days: Optional[float] = None
    else:
        try:
            parsed_age = float(raw_max_age)
            max_age_days = parsed_age if parsed_age > 0 else None
        except (TypeError, ValueError):
            max_age_days = float(DEFAULT_MAX_AGE_DAYS)

    try:
        lookback_h = max(0.0, float(cfg.get('mail_lookback_hours', default_lookback)))
    except (TypeError, ValueError):
        lookback_h = default_lookback
    try:
        lookahead_h = max(0.0, float(cfg.get('mail_lookahead_hours', DEFAULT_MAIL_LOOKAHEAD_HOURS)))
    except (TypeError, ValueError):
        lookahead_h = DEFAULT_MAIL_LOOKAHEAD_HOURS

    try:
        signup_tab_max_swipes = max(1, int(cfg.get('signup_tab_max_swipes', DEFAULT_SIGNUP_TAB_MAX_SWIPES)))
    except (TypeError, ValueError):
        signup_tab_max_swipes = DEFAULT_SIGNUP_TAB_MAX_SWIPES
    try:
        results_max_pages = max(1, int(cfg.get('results_max_pages', DEFAULT_RESULTS_MAX_PAGES)))
    except (TypeError, ValueError):
        results_max_pages = DEFAULT_RESULTS_MAX_PAGES
    try:
        signup_max_pages = max(1, int(cfg.get('signup_max_pages', DEFAULT_SIGNUP_MAX_PAGES)))
    except (TypeError, ValueError):
        signup_max_pages = DEFAULT_SIGNUP_MAX_PAGES
    try:
        signup_max_rank_expands = max(1, int(cfg.get('signup_max_rank_expands', DEFAULT_SIGNUP_MAX_RANK_EXPANDS)))
    except (TypeError, ValueError):
        signup_max_rank_expands = DEFAULT_SIGNUP_MAX_RANK_EXPANDS
    try:
        signup_settle_delay = max(0.1, float(cfg.get('signup_settle_delay', DEFAULT_SIGNUP_SETTLE_DELAY)))
    except (TypeError, ValueError):
        signup_settle_delay = DEFAULT_SIGNUP_SETTLE_DELAY

    return {
        'enabled': bool(cfg.get('enabled', False)),
        'guard_minutes': max(0, int(cfg.get('guard_minutes', DEFAULT_GUARD_MINUTES))),
        'pre_wait_minutes': max(0, int(cfg.get('pre_wait_minutes', DEFAULT_PRE_WAIT_MINUTES))),
        'max_age_days': max_age_days,
        'mail_lookback_hours': lookback_h,
        'mail_lookahead_hours': lookahead_h,
        'signup_time_slots': _normalize_signup_time_slots(cfg.get('signup_time_slots')),
        'signup_tab_max_swipes': signup_tab_max_swipes,
        'results_max_pages': results_max_pages,
        'signup_max_pages': signup_max_pages,
        'signup_max_rank_expands': signup_max_rank_expands,
        'signup_scroll_swipe': _normalize_scroll_swipe(
            cfg.get('signup_scroll_swipe'), DEFAULT_SIGNUP_SCROLL_SWIPE
        ),
        'members_scroll_swipe': _normalize_scroll_swipe(
            cfg.get('members_scroll_swipe'), DEFAULT_MEMBERS_SCROLL_SWIPE
        ),
        'signup_settle_delay': signup_settle_delay,
        'schedule': schedule,
    }


def extract_account_dsb_config(acc: Optional[dict], *, mode: Optional[str] = None) -> dict:
    """Extract and normalize dsb_records config from account['tasks']['dsb_records'] or account['dsb_records']."""
    if not isinstance(acc, dict):
        return normalize_dsb_config(None, mode=mode or 'main')
    resolved_mode = mode or str(acc.get('mode', 'main')).strip().lower()
    raw: dict = {}
    if isinstance(acc.get('dsb_records'), dict):
        raw = deepcopy(acc['dsb_records'])
    tasks_cfg = acc.get('tasks')
    if isinstance(tasks_cfg, dict) and isinstance(tasks_cfg.get('dsb_records'), dict):
        merged = deepcopy(raw)
        merged.update(deepcopy(tasks_cfg['dsb_records']))
        raw = merged
    return normalize_dsb_config(raw, mode=resolved_mode)


def parse_mail_timestamp(text: str) -> Optional[datetime]:
    """Parse 'YYYY-MM-DD HH:MM:SS' from mail footer into a JST-aware datetime."""
    if not text:
        return None
    m = _TIMESTAMP_RE.search(str(text))
    if not m:
        return None
    try:
        naive = datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S')
        return naive.replace(tzinfo=JST)
    except ValueError:
        return None


def validate_result_mail_timestamp(
    mail_ts_str: Optional[str],
    slot_start_jst: datetime,
    *,
    lookback_hours: float = DEFAULT_MAIL_LOOKBACK_HOURS,
    lookahead_hours: float = DEFAULT_MAIL_LOOKAHEAD_HOURS,
    prev_mail_ts_str: Optional[str] = None,
) -> Tuple[bool, str]:
    """Validate that a DSB battle result mail belongs to the current slot and not an earlier team/week."""
    slot_jst = to_jst(slot_start_jst)
    if not mail_ts_str:
        return False, 'missing_mail_timestamp'
    mail_dt = parse_mail_timestamp(mail_ts_str)
    if mail_dt is None:
        return False, f'invalid_mail_timestamp:{mail_ts_str}'

    week_monday = get_week_monday_date(slot_jst)
    week_start_dt = datetime.combine(week_monday, dt_time(0, 0, 0), tzinfo=JST)
    if mail_dt < week_start_dt:
        return False, f'mail_older_than_week:{mail_ts_str}'

    window_start = slot_jst - timedelta(hours=max(0.0, float(lookback_hours)))
    window_end = slot_jst + timedelta(hours=max(0.0, float(lookahead_hours)))
    if mail_dt < window_start:
        return False, f'mail_before_slot_window:{mail_ts_str}'
    if mail_dt > window_end:
        return False, f'mail_after_slot_window:{mail_ts_str}'

    if prev_mail_ts_str:
        prev_dt = parse_mail_timestamp(prev_mail_ts_str)
        if prev_dt is not None and mail_dt <= prev_dt:
            return False, f'mail_not_newer_than_prev:{mail_ts_str}<={prev_mail_ts_str}'

    return True, 'ok'


def _write_image_unicode(path: str, image: np.ndarray) -> str:
    """Write BGR/BGRA image to a potentially non-ASCII Windows path atomically."""
    abs_path = os.path.abspath(path)
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise DSBRecordsError(f'Failed to encode PNG for {abs_path}')
    return atomic_write_bytes(
        abs_path,
        encoded.tobytes(),
        prefix='.dsb_png_',
        suffix='.tmp',
        fsync=False,
        retry_permission_error=True,
    )


def write_dsb_csv_atomic(
    path: str,
    fieldnames: Sequence[str],
    rows: Sequence[Dict[str, Any]],
) -> str:
    """Atomically write UTF-8-SIG CSV with LF line endings via shared atomic_write_bytes."""
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=list(fieldnames),
        extrasaction='ignore',
        lineterminator='\n',
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    raw_bytes = buf.getvalue().encode('utf-8-sig')
    return atomic_write_bytes(
        path,
        raw_bytes,
        prefix='.dsb_csv_',
        suffix='.tmp',
        fsync=True,
        retry_permission_error=True,
    )


class DSBRecordsStateStore:
    """Atomic JSON persistence for DSB Records capture/parse progress."""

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
            prefix='.dsb_state_',
            suffix='.tmp',
            fsync=True,
            retry_permission_error=True,
        )

    def is_slot_completed(
        self,
        slot_key: str,
        *,
        slot_name: Optional[str] = None,
        week_monday: Optional[str] = None,
    ) -> bool:
        data = self.load()
        completed = data.get('completed_slots', {})
        if str(slot_key) in completed:
            return True
        if slot_name and week_monday:
            return self._has_completed_week_slot(completed, slot_name, week_monday)
        return False

    @staticmethod
    def _has_completed_week_slot(completed: dict, slot_name: str, week_monday: str) -> bool:
        for key, entry in (completed or {}).items():
            if not isinstance(entry, dict):
                continue
            e_name = str(entry.get('slot_name') or str(key).split(':', 1)[0]).strip()
            e_week = str(entry.get('week') or '').strip()
            if e_name == str(slot_name) and e_week == str(week_monday):
                return True
        return False

    def get_latest_week_results_mail_timestamp(
        self,
        week_monday: str,
        *,
        exclude_slot_key: Optional[str] = None,
    ) -> Optional[str]:
        """Return the latest persisted mail_timestamp among completed results slots in the same week."""
        data = self.load()
        completed = data.get('completed_slots') or {}
        best_dt: Optional[datetime] = None
        best_str: Optional[str] = None
        for key, entry in completed.items():
            if exclude_slot_key and str(key) == str(exclude_slot_key):
                continue
            if not isinstance(entry, dict):
                continue
            if str(entry.get('kind') or '') != 'results':
                continue
            if str(entry.get('week') or '') != str(week_monday):
                continue
            raw_ts = str(entry.get('mail_timestamp') or '').strip()
            dt = parse_mail_timestamp(raw_ts)
            if dt is not None and (best_dt is None or dt > best_dt):
                best_dt = dt
                best_str = raw_ts
        return best_str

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
        max_age_days: Optional[float] = DEFAULT_MAX_AGE_DAYS,
        now_jst: Optional[datetime] = None,
    ) -> int:
        """Remove completed/expired DSB slots older than max_age_days (no-op when None)."""
        if max_age_days is None or not os.path.exists(self.state_path):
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
        if isinstance(active, dict):
            act_dt = self._parse_slot_dt(active.get('slot_key', ''), active)
            if act_dt is not None and act_dt < cutoff_dt:
                data['active_slot'] = None
                pruned += 1

        if pruned > 0:
            self.save(data)
        return pruned


def cleanup_old_dsb_records(
    dsb_records_dir: str,
    max_age_days: Optional[float] = DEFAULT_MAX_AGE_DAYS,
    now: Optional[float] = None,
) -> int:
    """Delete files older than max_age_days under dsb_records/ and empty week_* dirs."""
    if max_age_days is None or not dsb_records_dir or not os.path.isdir(dsb_records_dir):
        return 0
    cutoff = (time.time() if now is None else float(now)) - float(max_age_days) * 86400.0
    removed = 0
    try:
        with os.scandir(dsb_records_dir) as top_entries:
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
            f"[*] [alt] Cleanup: removed {removed} DSB file(s) older than {int(max_age_days)} days."
        )
    return removed


def _is_dsb_slot_done(completed: dict, inst: dict) -> bool:
    """Return True if a scheduled DSB slot instance is already completed respecting once_per."""
    if inst['slot_key'] in completed:
        return True
    if str(inst.get('once_per') or 'week').strip().lower() == 'day':
        return False
    return DSBRecordsStateStore._has_completed_week_slot(
        completed, inst['slot_name'], inst['week_monday']
    )


def build_dsb_slot_instances_around(now_jst: datetime, dsb_cfg: dict) -> List[dict]:
    """Enumerate DSB slot instances from 3 days back through 3 days ahead in JST."""
    jst = to_jst(now_jst)
    cfg = normalize_dsb_config(dsb_cfg)
    if not cfg.get('enabled'):
        return []
    base_date = jst.date()
    instances: List[dict] = []
    pre_wait_delta = timedelta(minutes=max(0, int(cfg.get('pre_wait_minutes', DEFAULT_PRE_WAIT_MINUTES))))

    for day_offset in range(-3, 4):
        d = base_date + timedelta(days=day_offset)
        iso_wd = d.isoweekday()
        for slot_name, slot_cfg in cfg['schedule'].items():
            default_enabled = False if slot_name == 'signup' else True
            if not bool(slot_cfg.get('enabled', default_enabled)):
                continue
            weekdays = [int(w) for w in slot_cfg.get('weekdays', [])]
            if not weekdays or iso_wd not in weekdays:
                continue
            start_t = _parse_hhmmss(slot_cfg.get('time', '12:00'))
            start_dt = datetime.combine(d, start_t, tzinfo=JST)
            valid_next_str = slot_cfg.get('valid_until_next_day')
            valid_same_str = slot_cfg.get('valid_until')
            if valid_next_str:
                end_dt = datetime.combine(
                    d + timedelta(days=1), _parse_hhmmss(valid_next_str), tzinfo=JST
                )
            elif valid_same_str:
                end_dt = datetime.combine(d, _parse_hhmmss(valid_same_str), tzinfo=JST)
                if end_dt <= start_dt:
                    end_dt = end_dt + timedelta(days=1)
            else:
                end_dt = start_dt + timedelta(hours=12)

            instances.append({
                'slot_key': f'{slot_name}:{d.isoformat()}',
                'slot_name': slot_name,
                'kind': str(slot_cfg.get('kind', 'results')),
                'teams': list(slot_cfg.get('teams', ['A'])),
                'once_per': str(slot_cfg.get('once_per', 'week') or 'week'),
                'signup_time_slots': dict(cfg.get('signup_time_slots', DEFAULT_SIGNUP_TIME_SLOTS)),
                'date': d,
                'start_dt': start_dt,
                'early_dt': start_dt - pre_wait_delta,
                'end_dt': end_dt,
                'week_monday': get_week_monday_date(start_dt).isoformat(),
            })

    instances.sort(key=lambda item: (item['start_dt'], item['slot_name']))
    return instances


def resolve_results_slot_for_time(now_jst: datetime) -> str:
    """Resolve 'results' task to 'fri_results' (Team A) or 'sat_results' (Team B).

    Friday 20:30 JST to Saturday 10:20 JST -> 'fri_results' (Team A).
    All other times -> 'sat_results' (Team B).
    """
    from core.alt_schedule import resolve_dsb_results_slot_for_time
    slot = resolve_dsb_results_slot_for_time(to_jst(now_jst))
    return slot if slot is not None else 'sat_results'


def build_forced_dsb_slot(
    now_jst: datetime,
    dsb_cfg: dict,
    forced_slot: str = 'auto',
    is_test: bool = False,
    teams_override: Optional[Sequence[str]] = None,
) -> Optional[dict]:
    """Build a DSB slot instance for a manual forced run (ignores completion state)."""
    jst = to_jst(now_jst)
    cfg = normalize_dsb_config(dsb_cfg)
    slot_name = str(forced_slot or 'auto').strip()
    if slot_name == 'thu_members':
        slot_name = 'members'
    if slot_name == 'results':
        slot_name = resolve_results_slot_for_time(jst)

    norm_override: Optional[List[str]] = None
    if teams_override is not None:
        raw_list = [str(t).strip().upper() for t in teams_override if str(t).strip()]
        deduped = []
        for t in raw_list:
            if t in VALID_TEAMS and t not in deduped:
                deduped.append(t)
        if deduped:
            norm_override = deduped

    if slot_name == 'auto':
        instances = build_dsb_slot_instances_around(jst, {**cfg, 'enabled': True})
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
            if norm_override:
                chosen['teams'] = list(norm_override)
            if is_test:
                chosen['slot_key'] = f"test:{chosen['slot_name']}:{jst.strftime('%Y-%m-%d_%H%M%S')}"
            chosen['wait_seconds'] = 0.0
            chosen['forced'] = True
            chosen['is_test'] = bool(is_test)
            return chosen
        slot_name = 'fri_results'

    slot_cfg = cfg['schedule'].get(slot_name)
    if not isinstance(slot_cfg, dict):
        return None
    d = jst.date()
    default_teams = list(slot_cfg.get('teams', ['A']))
    final_teams = list(norm_override) if norm_override else default_teams
    is_partial_manual = (
        not is_test
        and norm_override is not None
        and set(final_teams) != set(default_teams)
    )
    if is_test:
        slot_key = f"test:{slot_name}:{jst.strftime('%Y-%m-%d_%H%M%S')}"
    elif is_partial_manual:
        slot_key = f"manual:{slot_name}:{'_'.join(final_teams)}:{d.isoformat()}"
    else:
        slot_key = f'{slot_name}:{d.isoformat()}'

    # When manually triggering an explicit slot (e.g. /record_dsb fri_results on Sat morning),
    # inherit start_dt from an active/recent scheduled instance so mail_lookback_hours does not
    # reject valid battle mail sent >4h earlier.
    eff_start_dt = jst
    eff_early_dt = jst
    eff_end_dt = jst + timedelta(days=1)
    instances = build_dsb_slot_instances_around(jst, {**cfg, 'enabled': True})
    for inst in instances:
        if inst['slot_name'] == slot_name and inst['early_dt'] <= jst < inst['end_dt']:
            eff_start_dt = inst['start_dt']
            eff_early_dt = inst['early_dt']
            eff_end_dt = inst['end_dt']
            break
    else:
        recent = [
            inst
            for inst in instances
            if inst['slot_name'] == slot_name and inst['start_dt'] <= jst
        ]
        if recent:
            latest_inst = max(recent, key=lambda x: x['start_dt'])
            if (jst - latest_inst['start_dt']) <= timedelta(hours=36):
                eff_start_dt = latest_inst['start_dt']
                eff_early_dt = latest_inst['early_dt']
                eff_end_dt = max(latest_inst['end_dt'], jst + timedelta(hours=1))

    return {
        'slot_key': slot_key,
        'slot_name': slot_name,
        'kind': str(slot_cfg.get('kind', 'results')),
        'teams': final_teams,
        'once_per': str(slot_cfg.get('once_per', 'week') or 'week'),
        'signup_time_slots': dict(cfg.get('signup_time_slots', DEFAULT_SIGNUP_TIME_SLOTS)),
        'date': d,
        'start_dt': eff_start_dt,
        'early_dt': eff_early_dt,
        'end_dt': eff_end_dt,
        'week_monday': get_week_monday_date(jst).isoformat(),
        'wait_seconds': 0.0,
        'forced': True,
        'is_test': bool(is_test),
        'skip_completed_mark': bool(is_partial_manual),
    }


def resolve_due_dsb_slot(
    now_jst: datetime,
    dsb_cfg: dict,
    state_store: Optional[DSBRecordsStateStore] = None,
    forced_slot: Optional[str] = None,
    is_test: bool = False,
    teams_override: Optional[Sequence[str]] = None,
) -> Optional[dict]:
    """Return the currently due/active (or pre-wait) DSB slot instance, or None."""
    jst = to_jst(now_jst)
    cfg = normalize_dsb_config(dsb_cfg)
    if not cfg.get('enabled') and not forced_slot:
        return None
    if forced_slot:
        return build_forced_dsb_slot(
            jst,
            cfg,
            forced_slot=forced_slot,
            is_test=is_test,
            teams_override=teams_override,
        )

    completed = state_store.load().get('completed_slots', {}) if state_store else {}
    instances = build_dsb_slot_instances_around(jst, cfg)

    from core.alt_schedule import is_dsb_datetime_in_window
    for inst in instances:
        if _is_dsb_slot_done(completed, inst):
            continue
        if not is_dsb_datetime_in_window(inst['slot_name'], inst['start_dt']):
            continue
        if inst['start_dt'] <= jst < inst['end_dt']:
            if not is_dsb_datetime_in_window(inst['slot_name'], jst):
                continue
            inst['wait_seconds'] = 0.0
            return inst

    for inst in instances:
        if _is_dsb_slot_done(completed, inst):
            continue
        if inst['early_dt'] <= jst < inst['start_dt']:
            inst['wait_seconds'] = max(0.0, (inst['start_dt'] - jst).total_seconds())
            return inst

    return None


def compute_next_dsb_entries(
    now_jst: datetime,
    dsb_cfg: dict,
    state_store: Optional[DSBRecordsStateStore] = None,
    horizon_hours: float = 28.0,
) -> List[dict]:
    """Compute pinned upcoming DSB schedule entries [{'ts', 'reason', 'pin'}]."""
    jst = to_jst(now_jst)
    cfg = normalize_dsb_config(dsb_cfg)
    if not cfg.get('enabled'):
        return []
    completed = state_store.load().get('completed_slots', {}) if state_store else {}
    horizon_end = jst + timedelta(hours=max(1.0, float(horizon_hours)))
    entries: List[dict] = []
    from core.alt_schedule import is_dsb_datetime_in_window
    for inst in build_dsb_slot_instances_around(jst, cfg):
        if _is_dsb_slot_done(completed, inst):
            continue
        if not is_dsb_datetime_in_window(inst['slot_name'], inst['start_dt']):
            continue
        if jst < inst['start_dt'] <= horizon_end:
            entries.append({
                'ts': inst['start_dt'].timestamp(),
                'reason': f"DSB {inst['slot_name']}",
                'pin': True,
            })
    return entries


def is_in_dsb_gather_guard(
    now_jst: datetime,
    dsb_cfg: dict,
    state_store: Optional[DSBRecordsStateStore] = None,
) -> Optional[dict]:
    """Return the upcoming uncompleted DSB slot blocking Gather if within guard_minutes."""
    jst = to_jst(now_jst)
    cfg = normalize_dsb_config(dsb_cfg)
    if not cfg.get('enabled'):
        return None
    guard_sec = max(0, int(cfg.get('guard_minutes', DEFAULT_GUARD_MINUTES))) * 60.0
    if guard_sec <= 0:
        return None
    completed = state_store.load().get('completed_slots', {}) if state_store else {}
    for inst in build_dsb_slot_instances_around(jst, cfg):
        if _is_dsb_slot_done(completed, inst):
            continue
        delta = (inst['start_dt'] - jst).total_seconds()
        if 0.0 < delta <= guard_sec:
            return inst
    return None


class DSBRecordsTask:
    """Executes DSB battle results (and roster framework) capture, OCR parsing, and CSV export."""

    def __init__(
        self,
        driver,
        dsb_cfg: dict,
        assets_dir: str,
        dsb_output_dir: str,
        state_path: str,
        matcher: Optional[TemplateMatcher] = None,
        ocr_engine: Optional[OCREngine] = None,
        stop_event: Optional[threading.Event] = None,
        sleep_fn: Optional[Callable[[float], bool]] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        logger=None,
        user_id: str = 'alt1',
        notify_fn: Optional[Callable[[str], Any]] = None,
        supervisor_stop_fn: Optional[Callable[[], bool]] = None,
        phase_cb: Optional[Callable[[Optional[str]], None]] = None,
    ):
        self.driver = driver
        self.cfg = normalize_dsb_config(dsb_cfg)
        self.assets_dir = str(assets_dir)
        self.dsb_output_dir = str(dsb_output_dir)
        self.state_store = DSBRecordsStateStore(state_path)
        self.matcher = matcher if matcher is not None else TemplateMatcher()
        self.ocr_engine = ocr_engine if ocr_engine is not None else OCREngine.shared()
        self.stop_event = stop_event
        self._sleep_fn = sleep_fn
        self._now_fn = now_fn
        self.logger = logger
        self.user_id = str(user_id or 'alt1')
        self._notify_fn = notify_fn
        self._supervisor_stop_fn = supervisor_stop_fn
        self._phase_cb = phase_cb

    def _log(self, msg: str) -> None:
        print(f"[*] [DSB] {msg}")
        if self.logger is not None:
            try:
                self.logger.info(f"[DSB] {msg}")
            except Exception:
                pass

    def _now_jst(self) -> datetime:
        if callable(self._now_fn):
            return to_jst(self._now_fn())
        return to_jst(None)

    def _set_phase(self, phase: Optional[str]) -> None:
        if callable(self._phase_cb):
            try:
                self._phase_cb(phase)
            except Exception:
                pass

    def _check_stop(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise TaskKilled('DSB Records stopped by stop_event')

    def _sleep(self, seconds: float) -> None:
        self._check_stop()
        if seconds <= 0:
            return
        if callable(self._sleep_fn):
            if self._sleep_fn(seconds):
                raise TaskKilled('DSB Records stopped during sleep')
            self._check_stop()
            return
        if self.stop_event is not None:
            if self.stop_event.wait(seconds):
                raise TaskKilled('DSB Records stopped during sleep')
            return
        time.sleep(seconds)

    def _tpl(self, name: str) -> str:
        return os.path.join(self.assets_dir, name)

    def _screenshot(self) -> np.ndarray:
        self._check_stop()
        screen = self.driver.screenshot()
        if screen is None:
            raise DSBRecordsError('Failed to capture screenshot')
        return screen

    def _check_safety(self, screen: Optional[np.ndarray] = None) -> np.ndarray:
        if screen is None:
            screen = self._screenshot()
        reloc_tpl = self._tpl(TEMPLATE_BASE_RELOCATED_POPUP)
        if os.path.isfile(reloc_tpl) and self.matcher.find_template(screen, reloc_tpl, threshold=0.8):
            raise DSBBaseRelocatedError('base_relocated_popup detected during DSB Records')
        return screen

    def _ocr_boxes(
        self,
        image: np.ndarray,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[Tuple[List[int], str, float]]:
        return VSRecordsTask._ocr_items_for_engine(image, scan_area, self.ocr_engine)

    @staticmethod
    def _frames_similar(
        img1: Optional[np.ndarray],
        img2: Optional[np.ndarray],
        area: Optional[Tuple[int, int, int, int]] = None,
        threshold: float = 2.0,
    ) -> bool:
        if img1 is None or img2 is None or img1.shape != img2.shape:
            return False
        if area is not None:
            x1, y1, x2, y2 = area
            c1 = img1[y1:y2, x1:x2]
            c2 = img2[y1:y2, x1:x2]
        else:
            c1, c2 = img1, img2
        if c1.size == 0 or c2.size == 0:
            return False
        diff = float(np.mean(np.abs(c1.astype(np.float32) - c2.astype(np.float32))))
        return diff < float(threshold)

    def _is_on_home_or_world(self, screen: np.ndarray) -> bool:
        for tpl_name in (TEMPLATE_BASE_BTN, TEMPLATE_WORLD_BTN):
            tpl_path = self._tpl(tpl_name)
            if os.path.isfile(tpl_path) and self.matcher.find_template(screen, tpl_path, threshold=0.8):
                return True
        return False

    def _return_to_world_map(self, max_steps: int = 10) -> None:
        """Exit nested mail/event overlays until home/world map is visible."""
        for _ in range(max_steps):
            screen = self._check_safety()
            if self._is_on_home_or_world(screen):
                return
            tapped = False
            for tpl_name in (TEMPLATE_GO_BACK_BTN, TEMPLATE_GENERAL_CLOSE_BTN):
                tpl_path = self._tpl(tpl_name)
                if not os.path.isfile(tpl_path):
                    continue
                pt = self.matcher.find_template(screen, tpl_path, threshold=0.8)
                if pt:
                    self.driver.tap(pt[0], pt[1])
                    self._sleep(0.8)
                    tapped = True
                    break
            if not tapped:
                self.driver.press_back()
                self._sleep(0.8)

    def _week_output_dir(self, slot: dict) -> str:
        week_monday = str(slot.get('week_monday') or get_week_monday_date(self._now_jst()).isoformat())
        suffix = '_test' if slot.get('is_test') else ''
        out_dir = os.path.join(self.dsb_output_dir, f'week_{week_monday}{suffix}')
        os.makedirs(out_dir, exist_ok=True)
        return out_dir

    @staticmethod
    def _clean_stale_page_pngs(out_dir: str, prefix: str) -> None:
        """Remove stale paginated PNGs for a team before a fresh capture pass."""
        if not os.path.isdir(out_dir):
            return
        pat = re.compile(rf'^{re.escape(prefix)}_\d{{2,}}\.png$', flags=re.IGNORECASE)
        try:
            for name in os.listdir(out_dir):
                if pat.match(name):
                    remove_file_retry(os.path.join(out_dir, name))
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Results OCR & 3-layer rank recovery (Flow B)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_header_word(text: str) -> bool:
        cleaned = re.sub(r'\s+', '', str(text or ''))
        if not cleaned:
            return True
        for hw in DSB_RESULTS_HEADER_IGNORE_WORDS:
            if cleaned == hw or hw in cleaned and len(cleaned) <= len(hw) + 2:
                return True
        return False

    @staticmethod
    def _parse_int_score(text: str) -> Optional[int]:
        cleaned = str(text or '').strip().replace(' ', '')
        if not cleaned or len(cleaned) > 12:
            return None
        if not _SCORE_TOKEN_RE.fullmatch(cleaned):
            return None
        try:
            return int(cleaned.replace(',', ''))
        except ValueError:
            return None

    @staticmethod
    def _parse_rank_token(text: str) -> Optional[int]:
        cleaned = re.sub(r'\s+', '', str(text or ''))
        if not re.fullmatch(r'\d{1,3}', cleaned):
            return None
        val = int(cleaned)
        return val if 1 <= val <= 200 else None

    @classmethod
    def _ocr_single_row_rank(
        cls,
        img: Optional[np.ndarray],
        name_ym: float,
        ocr_engine,
    ) -> Optional[int]:
        """Layer 1 rank recovery: upscale & contrast-enhance tight crop of the left rank cell."""
        if not isinstance(img, np.ndarray) or img.ndim < 2 or ocr_engine is None:
            return None
        h, w = img.shape[:2]
        if h < 100 or w < 200:
            return None
        x1 = 55
        x2 = min(w, 145)
        y1 = max(0, int(round(name_ym - 15)))
        y2 = min(h, int(round(name_ym + 75)))
        if x2 - x1 < 20 or y2 - y1 < 20:
            return None
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        # Try 2x upscaled RGB first, then contrast-enhanced grayscale.
        upscaled = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(upscaled, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
        for candidate in (padded,):
            items = VSRecordsTask._ocr_items_for_engine(candidate, None, ocr_engine)
            for _xyxy, txt, _sc in items:
                val = cls._parse_rank_token(txt)
                if val is not None:
                    return val

        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY) if upscaled.ndim == 3 else upscaled
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
        clahe_bgr = cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)
        clahe_pad = cv2.copyMakeBorder(clahe_bgr, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
        items = VSRecordsTask._ocr_items_for_engine(clahe_pad, None, ocr_engine)
        for _xyxy, txt, _sc in items:
            val = cls._parse_rank_token(txt)
            if val is not None:
                return val
        return None

    @staticmethod
    def _detect_medal_rank(img: Optional[np.ndarray], name_ym: float) -> Optional[int]:
        """Layer 2 rank recovery: detect Gold (1), Silver+Blue (2), or Bronze+Green (3) medal."""
        if not isinstance(img, np.ndarray) or img.ndim != 3:
            return None
        h, w = img.shape[:2]
        if h < 100 or w < 200:
            return None
        x1 = 65
        x2 = min(w, 135)
        y1 = max(0, int(round(name_ym - 10)))
        y2 = min(h, int(round(name_ym + 65)))
        if x2 - x1 < 25 or y2 - y1 < 25:
            return None
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        total = float(crop.shape[0] * crop.shape[1])
        if total <= 0:
            return None

        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]

        # Ribbon region (top ~35% of medal cell) distinguishes 1 (red), 2 (blue), 3 (green)
        ribbon_h = max(1, int(crop.shape[0] * 0.35))
        rh = h_ch[:ribbon_h, :]
        rs = s_ch[:ribbon_h, :]
        rv = v_ch[:ribbon_h, :]
        rtotal = float(rh.size)

        gold_ratio = float(np.sum((h_ch >= 15) & (h_ch <= 35) & (s_ch >= 80) & (v_ch >= 120))) / total
        red_ribbon = float(np.sum(((rh <= 10) | (rh >= 165)) & (rs >= 80) & (rv >= 80))) / rtotal
        blue_ribbon = float(np.sum((rh >= 95) & (rh <= 130) & (rs >= 80) & (rv >= 80))) / rtotal
        green_ribbon = float(np.sum((rh >= 40) & (rh <= 85) & (rs >= 60) & (rv >= 70))) / rtotal
        bronze_ratio = float(np.sum((h_ch >= 5) & (h_ch <= 18) & (s_ch >= 50) & (v_ch >= 90))) / total

        if gold_ratio >= 0.14 or (gold_ratio >= 0.08 and red_ribbon >= 0.04):
            return 1
        if blue_ribbon >= 0.05 and gold_ratio < 0.08:
            return 2
        if green_ribbon >= 0.04 and bronze_ratio >= 0.08:
            return 3
        return None

    @classmethod
    def parse_results_page(
        cls,
        img: Optional[np.ndarray],
        *,
        ocr_engine=None,
        ocr_items: Optional[List[Tuple[List[int], str, float]]] = None,
        list_area: Tuple[int, int, int, int] = DSB_RESULTS_LIST_AREA,
        is_first_page: bool = False,
        prev_rows: Optional[Sequence[dict]] = None,
    ) -> List[dict]:
        """Parse one personal score leaderboard screenshot into ordered row dicts.

        Returns list of {'rank': int, 'name': str, 'raw_name': str, 'score': int, 'y': float}.
        """
        if ocr_items is None:
            if img is None or ocr_engine is None:
                return []
            ocr_items = VSRecordsTask._ocr_items_for_engine(img, list_area, ocr_engine)

        if not ocr_items:
            return []

        rank_tokens: List[Tuple[float, int]] = []
        right_items: List[Tuple[List[int], str, float]] = []

        for xyxy, txt, sc in ocr_items:
            x1, y1, x2, y2 = xyxy
            xc = (x1 + x2) / 2.0
            ym = (y1 + y2) / 2.0
            s = str(txt or '').strip()
            if not s:
                continue
            if xc < 180.0:
                rv = cls._parse_rank_token(s)
                if rv is not None:
                    rank_tokens.append((ym, rv))
            elif x1 >= 330:
                if cls._is_header_word(s):
                    continue
                right_items.append((xyxy, s, sc))
            # 180 <= xc < 330 is avatar region — ignored intentionally

        # Split right_items into candidate scores and name fragments.
        # Note: a pure numeric player name is handled if two stacked numeric tokens appear in one row.
        score_candidates: List[Tuple[List[int], int, float]] = []
        name_raw: List[Tuple[List[int], str]] = []
        for xyxy, s, _sc in right_items:
            parsed_score = cls._parse_int_score(s)
            if parsed_score is not None:
                score_candidates.append((xyxy, parsed_score, (xyxy[1] + xyxy[3]) / 2.0))
            else:
                name_raw.append((xyxy, s))

        merged_names = VSRecordsTask._merge_name_fragments(name_raw)
        # merged_names entries: [name_ym, text, used_flag]

        # Pair each score with the closest name line 15..65px above it.
        rows: List[dict] = []
        used_score_indices = set()
        for nm in merged_names:
            name_ym, raw_name = float(nm[0]), str(nm[1]).strip()
            if not raw_name:
                continue
            best_idx = None
            best_dy = None
            for idx, (s_xyxy, s_val, s_ym) in enumerate(score_candidates):
                if idx in used_score_indices:
                    continue
                dy = s_ym - name_ym
                if 15.0 <= dy <= 68.0 and s_xyxy[0] <= 480:
                    if best_dy is None or abs(dy - 38.0) < abs(best_dy - 38.0):
                        best_dy = dy
                        best_idx = idx
            if best_idx is None:
                # Truncated partial row at top/bottom edge — skip (covered by overlap page)
                continue
            used_score_indices.add(best_idx)
            s_xyxy, s_val, s_ym = score_candidates[best_idx]
            row_center_y = (name_ym + s_ym) / 2.0
            rows.append({
                'rank': None,
                'raw_name': raw_name,
                'name': strip_alliance_tag(raw_name),
                'score': int(s_val),
                'name_ym': name_ym,
                'y': row_center_y,
            })

        # Fallback for pure-numeric player names: pair leftover stacked numeric items (dy 15..68px)
        leftover_scores = [
            (idx, xyxy, val, ym)
            for idx, (xyxy, val, ym) in enumerate(score_candidates)
            if idx not in used_score_indices
        ]
        leftover_scores.sort(key=lambda item: item[3])
        used_leftover = set()
        for i in range(len(leftover_scores)):
            idx_a, xyxy_a, val_a, ym_a = leftover_scores[i]
            if idx_a in used_leftover:
                continue
            for j in range(i + 1, len(leftover_scores)):
                idx_b, xyxy_b, val_b, ym_b = leftover_scores[j]
                if idx_b in used_leftover:
                    continue
                dy = ym_b - ym_a
                if 15.0 <= dy <= 68.0 and abs(xyxy_a[0] - xyxy_b[0]) <= 60:
                    used_leftover.add(idx_a)
                    used_leftover.add(idx_b)
                    rows.append({
                        'rank': None,
                        'raw_name': str(val_a),
                        'name': str(val_a),
                        'score': int(val_b),
                        'name_ym': ym_a,
                        'y': (ym_a + ym_b) / 2.0,
                    })
                    break

        # Korean OCR fallback for any still-unmatched score row whose name was pure Hangul
        if img is not None and isinstance(ocr_engine, OCREngine):
            for idx_a, xyxy_a, val_a, ym_a in leftover_scores:
                if idx_a in used_leftover:
                    continue
                if xyxy_a[0] > 480:
                    continue
                if (ym_a - 68.0) < float(list_area[1]):
                    continue
                kr_name = cls._ocr_name_band_korean(
                    img,
                    ym_a,
                    x_range=(330, 845),
                    ignore_words=DSB_RESULTS_HEADER_IGNORE_WORDS,
                )
                if kr_name:
                    used_leftover.add(idx_a)
                    rows.append({
                        'rank': None,
                        'raw_name': kr_name,
                        'name': kr_name,
                        'score': int(val_a),
                        'name_ym': ym_a - 30.0,
                        'y': ym_a - 15.0,
                    })

        rows.sort(key=lambda r: r['name_ym'])
        if not rows:
            return []

        # Match direct OCR rank tokens to rows (rank center sits near row_center_y, within +-48px)
        used_rank_indices = set()
        for row in rows:
            best_r_idx = None
            best_dist = None
            for r_idx, (r_ym, r_val) in enumerate(rank_tokens):
                if r_idx in used_rank_indices:
                    continue
                dist = abs(r_ym - row['y'])
                if dist <= 48.0 and (best_dist is None or dist < best_dist):
                    best_dist = dist
                    best_r_idx = r_idx
            if best_r_idx is not None:
                used_rank_indices.add(best_r_idx)
                row['rank'] = rank_tokens[best_r_idx][1]

        # Layer 1 & Layer 2 recovery for rows still missing rank
        for idx, row in enumerate(rows):
            if row['rank'] is not None:
                continue
            if img is not None and ocr_engine is not None:
                recovered = cls._ocr_single_row_rank(img, row['name_ym'], ocr_engine)
                if recovered is not None:
                    row['rank'] = recovered
                    continue
            if img is not None and (is_first_page or idx < 3):
                medal = cls._detect_medal_rank(img, row['name_ym'])
                if medal is not None:
                    row['rank'] = medal

        # Layer 3: monotonic row-spacing interpolation, top backfill, and cross-page anchor
        cls._resolve_missing_ranks_layer3(
            rows,
            is_first_page=is_first_page,
            prev_rows=prev_rows,
        )

        # Clean internal helper keys before returning
        result: List[dict] = []
        for row in rows:
            if row['rank'] is None:
                continue
            result.append({
                'rank': int(row['rank']),
                'name': row['name'],
                'raw_name': row['raw_name'],
                'score': int(row['score']),
                'y': float(row['y']),
            })
        return result

    @staticmethod
    def _resolve_missing_ranks_layer3(
        rows: List[dict],
        *,
        is_first_page: bool = False,
        prev_rows: Optional[Sequence[dict]] = None,
    ) -> None:
        """In-place Layer 3 monotonic rank recovery using spacing, backfill, and cross-page overlap."""
        n = len(rows)
        if n == 0:
            return

        # Sanity check: drop clearly out-of-order outlier OCR rank (e.g. '1' misread in middle of 12..15)
        known_indices = [i for i in range(n) if rows[i]['rank'] is not None]
        if len(known_indices) >= 2:
            outliers_to_clear: List[int] = []
            for idx in known_indices:
                r_cur = rows[idx]['rank']
                if r_cur is None:
                    continue
                consistent = False
                for other_idx in known_indices:
                    if other_idx == idx:
                        continue
                    r_oth = rows[other_idx]['rank']
                    if r_oth is None:
                        continue
                    if (other_idx - idx) == (r_oth - r_cur):
                        consistent = True
                        break
                if not consistent and len(known_indices) >= 3:
                    # Check if removing this single rank makes the rest strictly consistent
                    others = [j for j in known_indices if j != idx and rows[j]['rank'] is not None]
                    if len(others) >= 2 and all(
                        (rows[others[m + 1]]['rank'] - rows[others[m]]['rank'])
                        == (others[m + 1] - others[m])
                        for m in range(len(others) - 1)
                    ):
                        outliers_to_clear.append(idx)
            for idx in outliers_to_clear:
                rows[idx]['rank'] = None

        # Cross-page overlap anchor: match (name, score) with prev_rows to seed known ranks
        if prev_rows:
            prev_by_key = {}
            for pr in prev_rows:
                key = (str(pr.get('name') or '').strip().lower(), int(pr.get('score', -1)))
                if key not in prev_by_key and pr.get('rank') is not None:
                    prev_by_key[key] = int(pr['rank'])
            for row in rows:
                if row['rank'] is None:
                    key = (str(row.get('name') or '').strip().lower(), int(row.get('score', -1)))
                    if key in prev_by_key:
                        row['rank'] = prev_by_key[key]

        # 3a) Interval interpolation between known ranks
        known = [i for i in range(n) if rows[i]['rank'] is not None]
        for a_pos in range(len(known) - 1):
            i = known[a_pos]
            j = known[a_pos + 1]
            r_i = rows[i]['rank']
            r_j = rows[j]['rank']
            if (r_j - r_i) == (j - i):
                for m in range(i + 1, j):
                    rows[m]['rank'] = r_i + (m - i)

        # 3b) Top backfill before first known rank
        known = [i for i in range(n) if rows[i]['rank'] is not None]
        if known:
            first_idx = known[0]
            first_rank = rows[first_idx]['rank']
            if first_idx > 0 and (first_rank - first_idx) >= 1:
                for m in range(first_idx - 1, -1, -1):
                    rows[m]['rank'] = first_rank - (first_idx - m)
            # Bottom forward-fill after last known rank
            last_idx = known[-1]
            last_rank = rows[last_idx]['rank']
            for m in range(last_idx + 1, n):
                rows[m]['rank'] = last_rank + (m - last_idx)
        else:
            # No known rank on entire page
            if is_first_page and rows[0]['name_ym'] < 540.0:
                start_rank = 1
            elif prev_rows:
                start_rank = max(
                    (int(r['rank']) for r in prev_rows if r.get('rank') is not None),
                    default=0,
                ) + 1
            else:
                start_rank = 1
            for m in range(n):
                rows[m]['rank'] = start_rank + m

    @staticmethod
    def merge_results_pages(pages_rows: Sequence[Sequence[dict]]) -> List[dict]:
        """Deduplicate and merge paginated leaderboard rows ordered by rank ascending."""
        merged: List[dict] = []
        by_rank: Dict[int, dict] = {}
        seen_name_score: Dict[Tuple[str, int], dict] = {}

        for page in pages_rows:
            for row in page:
                rank = int(row['rank'])
                name = str(row['name']).strip()
                score = int(row['score'])
                if not name:
                    continue
                norm_name = name.lower()
                ns_key = (norm_name, score)

                if rank in by_rank:
                    # Keep the first occurrence unless the new name is clearly more complete
                    existing = by_rank[rank]
                    if len(name) > len(existing['name']) and existing['score'] == score:
                        existing['name'] = name
                    continue

                if ns_key in seen_name_score:
                    # Same player + exact same score already recorded on an overlap page
                    continue

                # Also check fuzzy 1-char OCR wobble with exact same score
                dup_found = False
                for ex in merged:
                    if ex['score'] != score:
                        continue
                    ex_norm = re.sub(r'\s+', '', ex['name']).lower()
                    cur_norm = re.sub(r'\s+', '', norm_name)
                    if min(len(ex_norm), len(cur_norm)) >= 3 and (
                        ex_norm == cur_norm
                        or SequenceMatcher(None, ex_norm, cur_norm).ratio() >= 0.85
                    ):
                        dup_found = True
                        break
                if dup_found:
                    continue

                entry = {'rank': rank, 'name': name, 'score': score}
                merged.append(entry)
                by_rank[rank] = entry
                seen_name_score[ns_key] = entry

        merged.sort(key=lambda r: r['rank'])
        return merged

    # ------------------------------------------------------------------
    # Mail Navigation Helpers (Flow B)
    # ------------------------------------------------------------------

    @staticmethod
    def _match_activity_category(ocr_items: Sequence[Tuple[List[int], str, float]]) -> Optional[Tuple[int, int]]:
        for xyxy, txt, _sc in ocr_items:
            cleaned = re.sub(r'\s+', '', str(txt or ''))
            if any(kw in cleaned for kw in EMAIL_ACTIVITY_KEYWORDS):
                return (int((xyxy[0] + xyxy[2]) / 2), int((xyxy[1] + xyxy[3]) / 2))
        return None

    @staticmethod
    def _match_result_mail_row(ocr_items: Sequence[Tuple[List[int], str, float]]) -> Optional[Tuple[int, int]]:
        """Find topmost (latest) mail item containing both Desert Storm and Battle Results keywords."""
        # Group fragments on the same line (<= 22px apart) in case title splits across boxes
        lines: List[List[Tuple[List[int], str]]] = []
        for xyxy, txt, _sc in sorted(ocr_items, key=lambda it: (it[0][1], it[0][0])):
            ym = (xyxy[1] + xyxy[3]) / 2.0
            placed = False
            for grp in lines:
                g_ym = sum((item[0][1] + item[0][3]) / 2.0 for item in grp) / len(grp)
                if abs(ym - g_ym) <= 22.0:
                    grp.append((xyxy, str(txt or '')))
                    placed = True
                    break
            if not placed:
                lines.append([(xyxy, str(txt or ''))])

        for grp in lines:
            grp.sort(key=lambda item: item[0][0])
            combined = ''.join(item[1] for item in grp)
            has_event = any(kw in combined for kw in DSB_RESULT_MAIL_EVENT_KEYWORDS)
            has_result = any(kw in combined for kw in DSB_RESULT_MAIL_RESULT_KEYWORDS)
            if has_event and has_result:
                x1 = min(item[0][0] for item in grp)
                y1 = min(item[0][1] for item in grp)
                x2 = max(item[0][2] for item in grp)
                y2 = max(item[0][3] for item in grp)
                return (int((x1 + x2) / 2), int((y1 + y2) / 2))
        return None

    @staticmethod
    def _find_personal_score_header(ocr_items: Sequence[Tuple[List[int], str, float]]) -> Optional[List[int]]:
        for xyxy, txt, _sc in ocr_items:
            cleaned = re.sub(r'\s+', '', str(txt or ''))
            if any(kw in cleaned for kw in DSB_PERSONAL_SCORE_KEYWORDS):
                return list(xyxy)
        return None

    def _open_activity_mail_list(self) -> None:
        self._return_to_world_map()
        email_tpl = self._tpl(TEMPLATE_EMAIL_ENTRY)
        if not os.path.isfile(email_tpl):
            raise DSBRecordsError(f'Missing template: {email_tpl}')

        act_pt = None
        for attempt in range(3):
            screen = self._check_safety()
            pt = self.matcher.find_template(screen, email_tpl, threshold=0.8)
            if pt:
                self.driver.tap(pt[0], pt[1])
                self._sleep(1.2)
            elif attempt == 0:
                raise DSBRecordsError('email_entry.png not found on home/world screen')
            else:
                self._sleep(0.8)

            for _poll in range(3):
                screen = self._check_safety()
                cat_items = self._ocr_boxes(screen, DSB_EMAIL_CATEGORY_AREA)
                act_pt = self._match_activity_category(cat_items)
                if act_pt:
                    break
                self._sleep(0.6)
            if act_pt:
                break

        if not act_pt:
            raise DSBRecordsError('Activity mail category (活動) not found')
        self.driver.tap(act_pt[0], act_pt[1])
        self._sleep(1.0)

    def _find_and_open_latest_result_mail(self, max_swipes: int = 30) -> None:
        prev_screen = None
        same_count = 0
        for swipe_idx in range(max_swipes + 1):
            screen = self._check_safety()
            items = self._ocr_boxes(screen, DSB_EMAIL_LIST_AREA)
            hit = self._match_result_mail_row(items)
            if hit:
                self._log(f'Found DSB battle results mail at {hit} (swipe {swipe_idx})')
                self.driver.tap(hit[0], hit[1])
                self._sleep(1.0)
                return
            if prev_screen is not None and self._frames_similar(prev_screen, screen, DSB_EMAIL_LIST_AREA, threshold=2.0):
                same_count += 1
                if same_count >= 2:
                    self._log(f'Reached bottom of activity mail list after {swipe_idx} swipe(s)')
                    break
            else:
                same_count = 0
            prev_screen = screen
            if swipe_idx < max_swipes:
                if swipe_idx > 0 and swipe_idx % 5 == 0:
                    self._log(f'Scrolling activity mail list... ({swipe_idx}/{max_swipes})')
                self.driver.swipe(450, 1200, 450, 450, 400)
                self._sleep(0.6)
        raise DSBRecordsError('DSB battle results mail not found')

    def _extract_mail_timestamp(self, screen: np.ndarray) -> Optional[str]:
        items = self._ocr_boxes(screen, DSB_MAIL_TIMESTAMP_AREA)
        combined = ' '.join(txt for _xyxy, txt, _sc in items)
        m = _TIMESTAMP_RE.search(combined)
        return m.group(1) if m else None

    def _scroll_to_personal_score_board(self, max_swipes: int = 8) -> np.ndarray:
        for swipe_idx in range(max_swipes + 1):
            screen = self._check_safety()
            items = self._ocr_boxes(screen, DSB_RESULTS_HEADER_AREA)
            header_box = self._find_personal_score_header(items)
            if header_box is not None:
                y1 = header_box[1]
                self._log(f'Found 個人積分 header at y1={y1} (swipe {swipe_idx})')
                if y1 > 460:
                    dy = min(y1 - 400, 750)
                    self.driver.swipe(450, 400 + dy, 450, 400, 350)
                    self._sleep(0.6)
                    screen = self._check_safety()
                return screen
            if swipe_idx < max_swipes:
                self.driver.swipe(450, 1150, 450, 450, 400)
                self._sleep(0.6)
        raise DSBRecordsError('Personal score leaderboard (個人積分) not found in mail')

    def _capture_results_for_team(
        self,
        slot: dict,
        team: str,
        out_dir: str,
        *,
        max_pages: Optional[int] = None,
    ) -> dict:
        if max_pages is None:
            max_pages = int(self.cfg.get('results_max_pages', DEFAULT_RESULTS_MAX_PAGES))
        self._open_activity_mail_list()
        self._find_and_open_latest_result_mail()

        detail_screen = self._check_safety()
        title_items = self._ocr_boxes(detail_screen, DSB_MAIL_TITLE_AREA)
        title_text = ''.join(txt for _xyxy, txt, _sc in title_items)
        if title_text and not (
            any(kw in title_text for kw in DSB_RESULT_MAIL_EVENT_KEYWORDS)
            and any(kw in title_text for kw in DSB_RESULT_MAIL_RESULT_KEYWORDS)
        ):
            self._log(f'Warning: unexpected mail title OCR={title_text!r}')

        mail_ts_str = self._extract_mail_timestamp(detail_screen)
        if not slot.get('is_test', False):
            prev_ts = self.state_store.get_latest_week_results_mail_timestamp(
                slot['week_monday'],
                exclude_slot_key=slot['slot_key'],
            )
            ok, reason = validate_result_mail_timestamp(
                mail_ts_str,
                slot['start_dt'],
                lookback_hours=self.cfg['mail_lookback_hours'],
                lookahead_hours=self.cfg['mail_lookahead_hours'],
                prev_mail_ts_str=prev_ts,
            )
            if not ok:
                raise DSBRecordsError(
                    f'DSB battle results mail failed freshness/team check ({reason}, ts={mail_ts_str!r})'
                )

        screen = self._scroll_to_personal_score_board()

        prefix = f'team{team}_results'
        self._clean_stale_page_pngs(out_dir, prefix)

        saved_images: List[str] = []
        pages_rows: List[List[dict]] = []
        accumulated: List[dict] = []
        prev_screen = None
        same_count = 0

        for page_idx in range(1, max_pages + 1):
            if page_idx > 1:
                self.driver.swipe(450, 1220, 450, 480, 450)
                self._sleep(0.6)
                screen = self._check_safety()

                if prev_screen is not None and self._frames_similar(
                    prev_screen, screen, DSB_RESULTS_LIST_AREA, threshold=2.0
                ):
                    same_count += 1
                    if same_count >= 2:
                        break
                    continue
                else:
                    same_count = 0

            page_rows = self.parse_results_page(
                screen,
                ocr_engine=self.ocr_engine,
                is_first_page=(page_idx == 1),
                prev_rows=accumulated,
            )

            before_count = len(accumulated)
            merged_now = self.merge_results_pages([accumulated, page_rows])
            added_count = len(merged_now) - before_count

            if page_idx > 1 and added_count <= 0:
                break

            saved_idx = len(saved_images) + 1
            img_path = os.path.join(out_dir, f'{prefix}_{saved_idx:02d}.png')
            _write_image_unicode(img_path, screen)
            saved_images.append(img_path)
            pages_rows.append(page_rows)
            accumulated = merged_now
            prev_screen = screen

        final_rows = self.merge_results_pages(pages_rows)
        csv_path = os.path.join(out_dir, f'{prefix}.csv')
        write_dsb_csv_atomic(csv_path, ['rank', 'name', 'score'], final_rows)

        self._return_to_world_map()

        return {
            'team': team,
            'images': saved_images,
            'csv_path': csv_path,
            'row_count': len(final_rows),
            'mail_timestamp': mail_ts_str,
        }

    # ------------------------------------------------------------------
    # Flow C: DSB Signup Roster Capture, Expansion, OCR & Dedup CSV
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_power_to_m(raw_power: str) -> Tuple[str, str]:
        """Normalize power token (e.g. '111.5M', '950K', '1.2B') -> (clean_str, power_m_str)."""
        s = re.sub(r'\s+', '', str(raw_power or '')).upper()
        m = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)([KMB])?', s)
        if not m:
            return s, ''
        val = float(m.group(1))
        unit = m.group(2) or ''
        if unit == 'K':
            val_m = val / 1000.0
        elif unit == 'B':
            val_m = val * 1000.0
        elif unit == 'M':
            val_m = val
        else:
            val_m = val / 1_000_000.0 if val >= 10_000.0 else val
        clean_num = f'{val_m:.3f}'.rstrip('0').rstrip('.')
        return f'{m.group(1)}{unit}', clean_num

    @staticmethod
    def _classify_triangle_bar_y(crop: np.ndarray) -> Optional[str]:
        """Signal B: classify hollow triangle button via dark solid base bar row (up vs down)."""
        if not isinstance(crop, np.ndarray) or crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        h, w = gray.shape[:2]
        if h < 20 or w < 20:
            return None
        x1 = int(round(w * 0.26))
        x2 = int(round(w * 0.74))
        band = gray[:, x1:x2]
        if band.size == 0:
            return None
        row_counts = np.sum(band < 130, axis=1)
        max_cnt = int(np.max(row_counts))
        if max_cnt < max(8, int((x2 - x1) * 0.45)):
            return None
        strong_rows = np.where(row_counts >= max(10, int(max_cnt * 0.85)))[0]
        bar_y = float(np.mean(strong_rows)) if strong_rows.size > 0 else float(np.argmax(row_counts))
        mid = h / 2.0
        if bar_y > mid + 1.0:
            return 'up'
        if bar_y < mid - 1.0:
            return 'down'
        return None

    def _detect_collapsed_triangles(
        self,
        screen: np.ndarray,
        *,
        triangle_col_area: Tuple[int, int, int, int] = DSB_SIGNUP_TRIANGLE_COL_AREA,
        safe_y_range: Tuple[int, int] = (645, 1215),
    ) -> List[Tuple[int, int]]:
        """Dual-signal detector for collapsed (up-pointing ▲) R5..R1 group triangles."""
        if not isinstance(screen, np.ndarray) or screen.ndim < 2:
            return []
        h, w = screen.shape[:2]
        ax1, ay1, ax2, ay2 = triangle_col_area
        ax1, ay1 = max(0, ax1), max(0, ay1)
        ax2, ay2 = min(w, ax2), min(h, ay2)
        roi = screen[ay1:ay2, ax1:ax2]
        if roi.size == 0:
            return []
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi

        up_tpl_path = self._tpl(TEMPLATE_DSB_GROUP_COLLAPSED_TRI)
        down_tpl_path = self._tpl(TEMPLATE_DSB_GROUP_EXPANDED_TRI)
        candidates: List[Tuple[int, int, float]] = []

        if os.path.isfile(up_tpl_path) and os.path.isfile(down_tpl_path):
            up_tpl = cv2.imdecode(np.fromfile(up_tpl_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            down_tpl = cv2.imdecode(np.fromfile(down_tpl_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if (
                up_tpl is not None and down_tpl is not None
                and roi_gray.shape[0] >= up_tpl.shape[0] and roi_gray.shape[1] >= up_tpl.shape[1]
                and roi_gray.shape[0] >= down_tpl.shape[0] and roi_gray.shape[1] >= down_tpl.shape[1]
            ):
                res_up = cv2.matchTemplate(roi_gray, up_tpl, cv2.TM_CCOEFF_NORMED)
                res_down = cv2.matchTemplate(roi_gray, down_tpl, cv2.TM_CCOEFF_NORMED)
                th, tw = up_tpl.shape[:2]
                ys, xs = np.where(res_up >= 0.78)
                pts = sorted(
                    [(float(res_up[y, x]), int(x), int(y)) for y, x in zip(ys, xs)],
                    reverse=True,
                )
                kept: List[Tuple[int, int, float]] = []
                for sc_up, lx, ly in pts:
                    cx = ax1 + lx + tw // 2
                    cy = ay1 + ly + th // 2
                    if any(abs(cy - ky) < 45 for _kx, ky, _ks in kept):
                        continue
                    # Compare against expanded template score in local neighborhood
                    dy1 = max(0, ly - 4)
                    dy2 = min(res_down.shape[0], ly + 5)
                    dx1 = max(0, lx - 4)
                    dx2 = min(res_down.shape[1], lx + 5)
                    sc_down = float(np.max(res_down[dy1:dy2, dx1:dx2])) if dy2 > dy1 and dx2 > dx1 else 0.0
                    if sc_up > sc_down + 0.03:
                        kept.append((cx, cy, sc_up))
                candidates = kept

        # Verify with Signal B (solid base bar geometry) and enforce safe y range
        safe_y1, safe_y2 = safe_y_range
        verified: List[Tuple[int, int]] = []
        for cx, cy, _sc in candidates:
            if not (safe_y1 <= cy <= safe_y2):
                continue
            bx1 = max(0, cx - 25)
            by1 = max(0, cy - 25)
            bx2 = min(w, cx + 25)
            by2 = min(h, cy + 25)
            direction = self._classify_triangle_bar_y(screen[by1:by2, bx1:bx2])
            if direction in ('up', None):
                verified.append((cx, cy))

        verified.sort(key=lambda pt: pt[1])
        return verified

    @classmethod
    def _detect_rank_headers(
        cls,
        img: Optional[np.ndarray],
        ocr_engine,
        *,
        badge_col_area: Tuple[int, int, int, int] = DSB_SIGNUP_BADGE_COL_AREA,
    ) -> List[Tuple[float, str]]:
        """Pass 1: locate orange-yellow R5..R1 rank badges via HSV mask + 2x upscaled OCR."""
        if not isinstance(img, np.ndarray) or img.ndim != 3 or ocr_engine is None:
            return []
        h, w = img.shape[:2]
        ax1, ay1, ax2, ay2 = badge_col_area
        ax1, ay1 = max(0, ax1), max(0, ay1)
        ax2, ay2 = min(w, ax2), min(h, ay2)
        roi = img[ay1:ay2, ax1:ax2]
        if roi.size == 0:
            return []

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = (
            (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 32)
            & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 130)
        ).astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        headers: List[Tuple[float, str]] = []
        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if not (22 <= rw <= 68 and 22 <= rh <= 72):
                continue
            bx1 = max(0, ax1 + rx - 10)
            by1 = max(0, ay1 + ry - 10)
            bx2 = min(w, ax1 + rx + rw + 10)
            by2 = min(h, ay1 + ry + rh + 10)
            crop = img[by1:by2, bx1:bx2]
            if crop.size == 0:
                continue
            upscaled = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(upscaled, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
            items = VSRecordsTask._ocr_items_for_engine(padded, None, ocr_engine)
            matched_rank = None
            for _xyxy, txt, _sc in items:
                m = re.search(r'R\s*([1-5])', str(txt or '').upper())
                if m:
                    matched_rank = f'R{m.group(1)}'
                    break
            if matched_rank:
                header_cy = ay1 + ry + rh / 2.0
                headers.append((header_cy, matched_rank))

        headers.sort(key=lambda item: item[0])
        deduped: List[Tuple[float, str]] = []
        for cy, rk in headers:
            if deduped and abs(cy - deduped[-1][0]) < 30.0:
                continue
            deduped.append((cy, rk))
        return deduped

    @classmethod
    def parse_signup_page(
        cls,
        img: Optional[np.ndarray],
        *,
        ocr_engine=None,
        ocr_items: Optional[List[Tuple[List[int], str, float]]] = None,
        rank_headers: Optional[List[Tuple[float, str]]] = None,
        active_rank: Optional[str] = None,
        list_area: Tuple[int, int, int, int] = DSB_SIGNUP_LIST_AREA,
        badge_col_area: Tuple[int, int, int, int] = DSB_SIGNUP_BADGE_COL_AREA,
    ) -> Tuple[List[dict], Optional[str]]:
        """Parse one signup roster screenshot into (rows, updated_active_rank)."""
        if rank_headers is None:
            rank_headers = (
                cls._detect_rank_headers(img, ocr_engine, badge_col_area=badge_col_area)
                if (img is not None and ocr_engine is not None)
                else []
            )
        else:
            rank_headers = sorted(list(rank_headers), key=lambda x: x[0])

        if ocr_items is None:
            if img is None or ocr_engine is None:
                new_active = rank_headers[-1][1] if rank_headers else active_rank
                return [], new_active
            ocr_items = VSRecordsTask._ocr_items_for_engine(img, list_area, ocr_engine)

        new_active_rank = rank_headers[-1][1] if rank_headers else active_rank
        if not ocr_items:
            return [], new_active_rank

        # Group items on same horizontal line (<= 18px) in member content column x1 >= 180
        # to detect split power strings (e.g. '英雄總戰鬥力:' + '111.5M') cleanly.
        content_items: List[Tuple[List[int], str]] = []
        for xyxy, txt, _sc in ocr_items:
            x1, y1, x2, y2 = xyxy
            ym = (y1 + y2) / 2.0
            s = str(txt or '').strip()
            if not s:
                continue
            # Exclude any text sitting on a rank header row (prevents '1/1', '3/10', '0' pollution)
            if any(abs(ym - h_cy) <= 30.0 for h_cy, _rk in rank_headers):
                continue
            if x1 < 175 or x1 > 600:
                continue
            content_items.append((xyxy, s))

        # Group into horizontal lines
        line_groups: List[List[Tuple[List[int], str, float]]] = []
        for xyxy, s in sorted(content_items, key=lambda it: (it[0][1], it[0][0])):
            ym = (xyxy[1] + xyxy[3]) / 2.0
            placed = False
            for grp in line_groups:
                g_ym = sum(item[2] for item in grp) / len(grp)
                if abs(ym - g_ym) <= 18.0:
                    grp.append((xyxy, s, ym))
                    placed = True
                    break
            if not placed:
                line_groups.append([(xyxy, s, ym)])

        power_lines: List[Tuple[float, str, str]] = []
        name_raw: List[Tuple[List[int], str]] = []
        for grp in line_groups:
            grp.sort(key=lambda item: item[0][0])
            combined = ' '.join(item[1] for item in grp).strip()
            m_pow = _SIGNUP_POWER_RE.search(combined)
            if m_pow:
                p_ym = sum(item[2] for item in grp) / len(grp)
                p_clean, p_m = cls._parse_power_to_m(m_pow.group(1))
                if p_clean:
                    power_lines.append((p_ym, p_clean, p_m))
                continue
            # Otherwise collect valid name fragments
            for xyxy, s, _ym in grp:
                cleaned = re.sub(r'\s+', '', s)
                if not cleaned:
                    continue
                if any(w in cleaned for w in DSB_SIGNUP_IGNORE_WORDS):
                    continue
                if _SIGNUP_COUNT_RE.fullmatch(cleaned):
                    continue
                if re.fullmatch(r'R[1-5]', cleaned.upper()):
                    continue
                if xyxy[0] <= 560:
                    name_raw.append((xyxy, s))

        merged_names = VSRecordsTask._merge_name_fragments(name_raw)
        used_names = set()
        rows: List[dict] = []

        for p_ym, p_clean, p_m in sorted(power_lines, key=lambda x: x[0]):
            best_idx = None
            best_dy = None
            for idx, nm in enumerate(merged_names):
                if idx in used_names:
                    continue
                name_ym = float(nm[0])
                dy = p_ym - name_ym
                if 18.0 <= dy <= 68.0:
                    if best_dy is None or abs(dy - 40.0) < abs(best_dy - 40.0):
                        best_dy = dy
                        best_idx = idx
            if best_idx is not None:
                used_names.add(best_idx)
                name_ym = float(merged_names[best_idx][0])
                raw_name = str(merged_names[best_idx][1]).strip()
                clean_name = strip_alliance_tag(raw_name)
                if not clean_name:
                    continue
                row_y = (name_ym + p_ym) / 2.0
            else:
                # Fallback for non-CJK/Latin scripts (e.g. Korean Hangul names like '블랙 커피')
                # when the full name band above power_y is visible inside the list viewport.
                clean_name = ''
                if img is not None and isinstance(ocr_engine, OCREngine) and (p_ym - 68.0) >= float(list_area[1]):
                    clean_name = cls._ocr_name_band_korean(img, p_ym, rank_headers=rank_headers)
                if not clean_name:
                    continue
                row_y = p_ym - 20.0

            # Pass 3: resolve rank from nearest header_cy <= row_y, else inherit active_rank
            assigned_rank = active_rank or 'R1'
            for h_cy, h_rk in rank_headers:
                if h_cy <= row_y:
                    assigned_rank = h_rk
                else:
                    break

            rows.append({
                'rank': assigned_rank,
                'name': clean_name,
                'power': p_m or p_clean,
                'y': row_y,
            })

        return rows, new_active_rank

    @staticmethod
    def _ocr_name_band_korean(
        img: np.ndarray,
        power_y: float,
        rank_headers: Optional[List[Tuple[float, str]]] = None,
        *,
        x_range: Tuple[int, int] = (185, 555),
        ignore_words: Optional[Sequence[str]] = None,
    ) -> str:
        """Fallback OCR for player name band above power_y using RapidOCR Korean model."""
        if not isinstance(img, np.ndarray) or img.ndim < 2:
            return ''
        h, w = img.shape[:2]
        y1 = max(0, int(round(power_y - 68)))
        y2 = min(h, int(round(power_y - 14)))
        x1 = max(0, int(x_range[0]))
        x2 = min(w, int(x_range[1]))
        if y2 <= y1 + 12 or x2 <= x1 + 20:
            return ''
        # Do not OCR into a rank header bar sitting directly above power_y
        if rank_headers and any(y1 <= h_cy <= y2 for h_cy, _rk in rank_headers):
            return ''
        try:
            kr_engine = OCREngine.shared_korean()
            items = kr_engine.extract_items(img, scan_area=(x1, y1, x2, y2), min_score=0.5)
        except Exception:
            return ''
        if not items:
            return ''
        active_ignore = DSB_SIGNUP_IGNORE_WORDS if ignore_words is None else ignore_words
        parts: List[Tuple[int, str]] = []
        for txt, xyxy, _sc in items:
            s = str(txt or '').strip()
            cleaned = re.sub(r'\s+', '', s)
            if not cleaned:
                continue
            if any(w in cleaned for w in active_ignore):
                continue
            if _SIGNUP_COUNT_RE.fullmatch(cleaned):
                continue
            if re.fullmatch(r'R[1-5]', cleaned.upper()):
                continue
            if _SIGNUP_POWER_RE.search(s):
                continue
            parts.append((int(xyxy[0]), s))
        if not parts:
            return ''
        parts.sort(key=lambda it: it[0])
        joined = ' '.join(p[1] for p in parts).strip()
        return strip_alliance_tag(joined)

    @staticmethod
    def _signup_power_matches(p1: str, p2: str) -> bool:
        if p1 and p1 == p2:
            return True
        try:
            v1 = float(p1)
            v2 = float(p2)
            return abs(v1 - v2) <= 0.05
        except (TypeError, ValueError):
            return False

    @classmethod
    def merge_signup_pages(cls, pages_rows: Sequence[Sequence[dict]]) -> List[dict]:
        """Deduplicate and merge paginated signup rows across overlap pages, sorted R5..R1.

        Deduplicates across ranks as well as within the same rank so sticky rank headers
        (e.g. R5 occluding R4 during scroll) never emit the same player under two ranks;
        when a player is seen under two ranks, the deeper rank (e.g. R4 over sticky R5) wins.
        """
        merged: List[dict] = []
        by_norm: Dict[str, dict] = {}

        for page in pages_rows:
            for row in page:
                rank = str(row.get('rank') or '').strip().upper()
                name = str(row.get('name') or '').strip()
                raw_power = str(row.get('power') or '').strip()
                if raw_power and re.search(r'[KMBkmb]$', raw_power):
                    _, power = cls._parse_power_to_m(raw_power)
                else:
                    power = raw_power
                if not name or rank not in SIGNUP_RANK_ORDER:
                    continue
                norm_name = re.sub(r'\s+', '', name).lower()

                def _merge_into(ex: dict) -> None:
                    if len(name) > len(ex['name']):
                        ex['name'] = name
                    if not ex['power'] and power:
                        ex['power'] = power
                    # Prefer deeper rank when sticky header caused higher-rank bleed
                    if SIGNUP_RANK_ORDER.get(rank, -1) > SIGNUP_RANK_ORDER.get(ex['rank'], -1):
                        ex['rank'] = rank

                if norm_name in by_norm:
                    _merge_into(by_norm[norm_name])
                    continue

                # Fuzzy 1-char OCR wobble / truncated substring dedup when power matches
                dup_target = None
                for ex in merged:
                    if not cls._signup_power_matches(power, ex['power']):
                        continue
                    ex_norm = re.sub(r'\s+', '', ex['name']).lower()
                    min_len = min(len(ex_norm), len(norm_name))
                    if min_len >= 3 and (
                        ex_norm == norm_name
                        or ex_norm in norm_name
                        or norm_name in ex_norm
                        or SequenceMatcher(None, ex_norm, norm_name).ratio() >= 0.80
                    ):
                        dup_target = ex
                        break

                if dup_target is not None:
                    _merge_into(dup_target)
                    continue

                entry = {
                    'rank': rank,
                    'name': name,
                    'power': power,
                }
                merged.append(entry)
                by_norm[norm_name] = entry

        merged.sort(key=lambda r: SIGNUP_RANK_ORDER.get(r['rank'], 99))
        return merged

    @classmethod
    def merge_signup_teams(
        cls,
        team_rows_map: Dict[str, Sequence[dict]],
        existing_csv_path: Optional[str] = None,
    ) -> List[dict]:
        """Combine per-team signup rows into unified rows with 'team' in {'A', 'B', 'A|B'}.

        If existing_csv_path exists and only a subset of teams was freshly captured,
        preserves the other team's memberships from the existing signup.csv.
        """
        updated_teams = {str(t).strip().upper() for t in team_rows_map.keys() if str(t).strip()}
        combined: List[dict] = []

        def _add_member(rank: str, name: str, power: str, team_tag: str) -> None:
            rk = str(rank or '').strip().upper()
            nm = str(name or '').strip()
            pw = str(power or '').strip()
            if pw and re.search(r'[KMBkmb]$', pw):
                _, pw = cls._parse_power_to_m(pw)
            if not nm or rk not in SIGNUP_RANK_ORDER:
                return
            norm_nm = re.sub(r'\s+', '', nm).lower()
            target = None
            for ex in combined:
                ex_norm = re.sub(r'\s+', '', ex['name']).lower()
                if ex_norm == norm_nm:
                    target = ex
                    break
                if cls._signup_power_matches(pw, ex['power']):
                    min_len = min(len(ex_norm), len(norm_nm))
                    if min_len >= 3 and (
                        ex_norm in norm_nm
                        or norm_nm in ex_norm
                        or SequenceMatcher(None, ex_norm, norm_nm).ratio() >= 0.80
                    ):
                        target = ex
                        break
            if target is not None:
                if len(nm) > len(target['name']):
                    target['name'] = nm
                if not target['power'] and pw:
                    target['power'] = pw
                if SIGNUP_RANK_ORDER.get(rk, -1) > SIGNUP_RANK_ORDER.get(target['rank'], -1):
                    target['rank'] = rk
                target['_teams'].add(team_tag)
            else:
                combined.append({
                    'rank': rk,
                    'name': nm,
                    'power': pw,
                    '_teams': {team_tag},
                })

        # Load untouched teams from existing signup.csv (e.g. running A first, then B later)
        if existing_csv_path and os.path.isfile(existing_csv_path):
            try:
                with open(existing_csv_path, 'r', encoding='utf-8-sig', newline='') as f:
                    for row in csv.DictReader(f):
                        raw_t = str(row.get('team') or '')
                        old_teams = [t.strip().upper() for t in re.split(r'[|,]', raw_t) if t.strip()]
                        for ot in old_teams:
                            if ot in VALID_TEAMS and ot not in updated_teams:
                                _add_member(row.get('rank', ''), row.get('name', ''), row.get('power', ''), ot)
            except Exception:
                pass

        for team_key in VALID_TEAMS:
            if team_key not in team_rows_map:
                continue
            for r in team_rows_map[team_key]:
                _add_member(r.get('rank', ''), r.get('name', ''), r.get('power', ''), team_key)

        out: List[dict] = []
        for item in combined:
            ordered_teams = [t for t in VALID_TEAMS if t in item['_teams']]
            if not ordered_teams:
                continue
            out.append({
                'rank': item['rank'],
                'name': item['name'],
                'power': item['power'],
                'team': '|'.join(ordered_teams),
            })

        def _sort_key(r: dict):
            try:
                p_val = -float(r['power'])
            except (TypeError, ValueError):
                p_val = 0.0
            return (SIGNUP_RANK_ORDER.get(r['rank'], 99), p_val, r['name'].lower())

        out.sort(key=_sort_key)
        return out

    def _is_welcome_popup_visible(self, screen: np.ndarray) -> bool:
        stamp_tpl = self._tpl(TEMPLATE_DSB_WELCOME_POPUP_STAMP)
        if os.path.isfile(stamp_tpl) and self.matcher.find_template(
            screen, stamp_tpl, threshold=0.78, scan_area=DSB_WELCOME_POPUP_AREA
        ):
            return True
        items = self._ocr_boxes(screen, DSB_WELCOME_POPUP_AREA)
        combined = ''.join(txt for _xyxy, txt, _sc in items)
        return any(kw in combined for kw in DSB_WELCOME_POPUP_KEYWORDS)

    def _dismiss_welcome_popup(self, max_attempts: int = 2) -> None:
        for _ in range(max_attempts):
            screen = self._check_safety()
            if not self._is_welcome_popup_visible(screen):
                return
            self._log('Detected DSB welcome/transfer popup — tapping (450, 1410) to dismiss')
            self.driver.tap(450, 1410)
            self._sleep(0.6)

    def _is_on_signup_modal(self, screen: np.ndarray) -> bool:
        items = self._ocr_boxes(screen, DSB_SIGNUP_MODAL_TITLE_AREA)
        combined = ''.join(txt for _xyxy, txt, _sc in items)
        return any(kw in combined for kw in ('選擇參戰人員', '选择参战人员'))

    def _is_on_dsb_event_page(self, screen: np.ndarray) -> bool:
        items = self._ocr_boxes(screen, DSB_SIGNUP_TITLE_AREA)
        combined = ''.join(txt for _xyxy, txt, _sc in items)
        return any(kw in combined for kw in DSB_SIGNUP_TITLE_KEYWORDS)

    def _is_on_special_event_page(self, screen: np.ndarray) -> bool:
        items = self._ocr_boxes(screen, DSB_SPECIAL_EVENT_HEADER_AREA)
        combined = ''.join(txt for _xyxy, txt, _sc in items)
        return '特殊事件' in combined

    def _find_dsb_tab_in_special_event(self, screen: np.ndarray) -> Optional[Tuple[int, int]]:
        tab_tpl = self._tpl(TEMPLATE_DSB_EVENT_TAB)
        if os.path.isfile(tab_tpl):
            pt = self.matcher.find_template(screen, tab_tpl, threshold=0.78, scan_area=DSB_EVENT_TABS_AREA)
            if pt:
                return pt
        items = self._ocr_boxes(screen, DSB_EVENT_TABS_AREA)
        for xyxy, txt, _sc in items:
            if any(kw in str(txt or '') for kw in DSB_EVENT_KEYWORDS):
                return (int((xyxy[0] + xyxy[2]) / 2), int((xyxy[1] + xyxy[3]) / 2))
        return None

    def _open_dsb_event_page(self) -> np.ndarray:
        """Navigate to 沙漠風暴戰場 event page from home/world or any intermediate Special Event screen."""
        screen = self._check_safety()
        self._dismiss_welcome_popup()
        screen = self._check_safety()

        if not self._is_on_dsb_event_page(screen):
            if not self._is_on_special_event_page(screen):
                self._return_to_world_map()
                screen = self._check_safety()
                pt = None
                for tpl_name in TEMPLATE_SPECIAL_EVENT_ENTRIES:
                    se_tpl = self._tpl(tpl_name)
                    if not os.path.isfile(se_tpl):
                        continue
                    pt = self.matcher.find_template(
                        screen, se_tpl, threshold=0.80, scan_area=DSB_SPECIAL_EVENT_SCAN_AREA
                    )
                    if not pt:
                        pt = self.matcher.find_template(screen, se_tpl, threshold=0.80)
                    if pt:
                        self._log(f'Matched {tpl_name} at {pt}')
                        break
                if not pt:
                    # Fallback: icon artwork changes per featured event; OCR '特殊事件' label directly
                    se_items = self._ocr_boxes(screen, (650, 90, 900, 1100))
                    for xyxy, txt, _sc in se_items:
                        if '特殊事件' in str(txt or ''):
                            pt = (int((xyxy[0] + xyxy[2]) / 2), max(40, int((xyxy[1] + xyxy[3]) / 2) - 20))
                            self._log(f'Matched 特殊事件 via OCR fallback at {pt}')
                            break
                if not pt:
                    raise DSBRecordsError('special_event_entry not found on home/world screen')
                self.driver.tap(pt[0], pt[1])
                self._sleep(1.0)
                for _ in range(5):
                    screen = self._check_safety()
                    if (
                        self._is_on_dsb_event_page(screen)
                        or self._is_on_special_event_page(screen)
                        or self._is_welcome_popup_visible(screen)
                    ):
                        break
                    self._sleep(0.6)

            self._dismiss_welcome_popup()
            screen = self._check_safety()

            if not self._is_on_dsb_event_page(screen):
                max_swipes = int(self.cfg.get('signup_tab_max_swipes', DEFAULT_SIGNUP_TAB_MAX_SWIPES))
                tab_pt = self._find_dsb_tab_in_special_event(screen)
                if not tab_pt:
                    # Swipe right first to reveal left-side hidden tabs, then left if still not found
                    for direction_label, sx1, sx2 in (('right', 180, 720), ('left', 720, 180)):
                        for swipe_i in range(max_swipes):
                            self._log(f'Swiping 特殊事件 tabs {direction_label} ({swipe_i + 1}/{max_swipes})')
                            self.driver.swipe(sx1, 160, sx2, 160, 350)
                            self._sleep(0.6)
                            screen = self._check_safety()
                            if self._is_on_dsb_event_page(screen):
                                tab_pt = None
                                break
                            tab_pt = self._find_dsb_tab_in_special_event(screen)
                            if tab_pt:
                                break
                        if tab_pt or self._is_on_dsb_event_page(screen):
                            break
                if tab_pt:
                    self._log(f'Found 沙漠戰場 tab at {tab_pt} — tapping')
                    self.driver.tap(tab_pt[0], tab_pt[1])
                    self._sleep(0.8)
                elif not self._is_on_dsb_event_page(screen):
                    raise DSBRecordsError('DSB tab (沙漠戰場) not found under 特殊事件')

        self._dismiss_welcome_popup()
        screen = self._check_safety()
        if not self._is_on_dsb_event_page(screen):
            raise DSBRecordsError('Not on 沙漠風暴戰場 page after Special Event navigation')
        return screen

    def _open_dsb_signup_page(self) -> None:
        """Navigate to 選擇參戰人員 modal from home/world or any intermediate DSB screen."""
        screen = self._check_safety()
        if self._is_on_signup_modal(screen):
            return

        screen = self._open_dsb_event_page()

        # Tap 選擇成員 button
        btn_tpl = self._tpl(TEMPLATE_DSB_SELECT_MEMBERS_BTN)
        btn_pt = None
        if os.path.isfile(btn_tpl):
            btn_pt = self.matcher.find_template(
                screen, btn_tpl, threshold=0.78, scan_area=DSB_SELECT_MEMBERS_BTN_AREA
            )
        if not btn_pt:
            btn_items = self._ocr_boxes(screen, DSB_SELECT_MEMBERS_BTN_AREA)
            for xyxy, txt, _sc in btn_items:
                if any(kw in str(txt or '') for kw in DSB_SELECT_MEMBERS_KEYWORDS):
                    btn_pt = (int((xyxy[0] + xyxy[2]) / 2), int((xyxy[1] + xyxy[3]) / 2))
                    break
        if not btn_pt:
            btn_pt = (600, 1510)
        self._log(f'Tapping 選擇成員 at {btn_pt}')
        self.driver.tap(btn_pt[0], btn_pt[1])
        self._sleep(0.8)

        for _ in range(5):
            screen = self._check_safety()
            if self._is_on_signup_modal(screen):
                return
            self._sleep(0.6)
        raise DSBRecordsError('選擇參戰人員 modal did not open after tapping 選擇成員')

    def _is_time_dropdown_open(self, screen: np.ndarray) -> bool:
        items = self._ocr_boxes(screen, DSB_TIME_DROPDOWN_HEADER_AREA)
        combined = ''.join(txt for _xyxy, txt, _sc in items)
        return any(kw in combined for kw in DSB_TIME_DROPDOWN_HEADER_KEYWORDS)

    def _extract_time_dropdown_options(self, screen: np.ndarray) -> List[Tuple[int, int, str]]:
        """Extract available time slot rows sorted top-to-bottom as [(cx, cy, text), ...]."""
        items = self._ocr_boxes(screen, DSB_TIME_DROPDOWN_LIST_AREA)
        lines: List[List[Tuple[List[int], str, float]]] = []
        for xyxy, txt, _sc in sorted(items, key=lambda it: (it[0][1], it[0][0])):
            ym = (xyxy[1] + xyxy[3]) / 2.0
            placed = False
            for grp in lines:
                g_ym = sum(item[2] for item in grp) / len(grp)
                if abs(ym - g_ym) <= 22.0:
                    grp.append((xyxy, str(txt or ''), ym))
                    placed = True
                    break
            if not placed:
                lines.append([(xyxy, str(txt or ''), ym)])

        options: List[Tuple[int, int, str]] = []
        for grp in lines:
            grp.sort(key=lambda item: item[0][0])
            combined = ' '.join(item[1] for item in grp).strip()
            if not _SIGNUP_TIME_RANGE_RE.search(combined):
                continue
            y1 = min(item[0][1] for item in grp)
            y2 = max(item[0][3] for item in grp)
            options.append((460, int((y1 + y2) / 2), combined))
        options.sort(key=lambda item: item[1])
        return options

    def _select_signup_time_slot(self, team: str, slot_num: int) -> None:
        """Open 選擇時間 dropdown and click the 1-based slot_num option."""
        options: List[Tuple[int, int, str]] = []
        for _attempt in range(2):
            screen = self._check_safety()
            dd_tpl = self._tpl(TEMPLATE_DSB_TIME_DROPDOWN_BTN)
            dd_pt = None
            if os.path.isfile(dd_tpl):
                dd_pt = self.matcher.find_template(screen, dd_tpl, threshold=0.75, scan_area=(740, 370, 860, 470))
            if not dd_pt:
                dd_pt = (800, 421)
            self.driver.tap(dd_pt[0], dd_pt[1])
            self._sleep(0.8)

            screen = self._check_safety()
            options = self._extract_time_dropdown_options(screen)
            if not options:
                self._sleep(0.6)
                screen = self._check_safety()
                options = self._extract_time_dropdown_options(screen)
            if options:
                break
        if not options:
            raise DSBRecordsError('Time dropdown options not detected in 選擇參戰人員')

        idx = int(slot_num) - 1
        if idx < 0 or idx >= len(options):
            raise DSBRecordsError(
                f'Signup time slot index {slot_num} (1-based) out of range for {len(options)} detected option(s)'
            )
        cx, cy, label = options[idx]
        self._log(f'Selecting Team {team} time slot #{slot_num} at ({cx}, {cy}): {label!r}')
        self.driver.tap(cx, cy)
        self._sleep(0.8)

        screen = self._check_safety()
        if self._is_time_dropdown_open(screen):
            self.driver.tap(cx, cy)
            self._sleep(0.6)

    def _reset_signup_list_to_top(self, max_swipes: int = 8) -> None:
        """Scroll signup list back to top when switching from Team A to Team B."""
        prev = None
        same_cnt = 0
        for _ in range(max_swipes):
            screen = self._check_safety()
            headers = self._detect_rank_headers(screen, self.ocr_engine)
            if any(rk == 'R5' for _cy, rk in headers):
                return
            if prev is not None and self._frames_similar(prev, screen, DSB_SIGNUP_LIST_AREA, threshold=2.0):
                same_cnt += 1
                if same_cnt >= 2:
                    return
            else:
                same_cnt = 0
            prev = screen
            self.driver.swipe(450, 720, 450, 1180, 350)
            self._sleep(0.5)

    def _expand_visible_rank_groups(
        self,
        screen: np.ndarray,
        *,
        list_area: Tuple[int, int, int, int] = DSB_SIGNUP_LIST_AREA,
        triangle_col_area: Tuple[int, int, int, int] = DSB_SIGNUP_TRIANGLE_COL_AREA,
        safe_y_range: Tuple[int, int] = (645, 1215),
    ) -> np.ndarray:
        """Expand all visible collapsed (▲) rank groups top-to-bottom on the current viewport."""
        max_expands = int(self.cfg.get('signup_max_rank_expands', DEFAULT_SIGNUP_MAX_RANK_EXPANDS))
        tried_keys = set()
        for _ in range(max_expands):
            collapsed = self._detect_collapsed_triangles(
                screen,
                triangle_col_area=triangle_col_area,
                safe_y_range=safe_y_range,
            )
            if not collapsed:
                break
            tapped_any = False
            for cx, cy in collapsed:
                # Read horizontal count band to skip x/0 empty groups (denominator == 0; NOT 0/1!)
                count_items = self._ocr_boxes(screen, (120, max(0, cy - 30), 250, min(screen.shape[0], cy + 30)))
                count_text = ''.join(txt for _xyxy, txt, _sc in count_items).strip()
                if re.search(r'/\s*0(?:\D|$)', count_text):
                    self._log(f'Skipping empty group at y={cy} ({count_text!r})')
                    continue
                bucket_key = round(cy / 20)
                if bucket_key in tried_keys:
                    continue
                tried_keys.add(bucket_key)
                self._log(f'Expanding collapsed rank group ▲ at ({cx}, {cy})')
                before = screen
                self.driver.tap(cx, cy)
                self._sleep(0.5)
                screen = self._check_safety()
                tapped_any = True
                if self._frames_similar(before, screen, list_area, threshold=1.5):
                    # No visual change — leave in tried_keys so we don't infinite-loop
                    continue
                # Screen shifted after expanding — reset tried_keys for newly shifted rows
                tried_keys.clear()
                break
            if not tapped_any:
                break
        return screen

    def _exit_dsb_signup_page(self) -> None:
        """Close 選擇參戰人員 modal, exit 沙漠風暴戰場 via dsb_back_btn, and return to home/world."""
        screen = self._check_safety()
        close_tpl = self._tpl(TEMPLATE_GENERAL_CLOSE_BTN)
        closed_modal = False
        if os.path.isfile(close_tpl):
            pt = self.matcher.find_template(screen, close_tpl, threshold=0.78)
            if pt:
                self.driver.tap(pt[0], pt[1])
                self._sleep(0.8)
                closed_modal = True
        if not closed_modal and self._is_on_signup_modal(screen):
            self.driver.tap(832, 190)
            self._sleep(0.8)

        screen = self._check_safety()
        if self._is_on_dsb_event_page(screen):
            back_tpl = self._tpl(TEMPLATE_DSB_BACK_BTN)
            b_pt = self.matcher.find_template(screen, back_tpl, threshold=0.78) if os.path.isfile(back_tpl) else None
            if b_pt:
                self.driver.tap(b_pt[0], b_pt[1])
            else:
                self.driver.tap(72, 1490)
            self._sleep(0.8)

        self._return_to_world_map()

    def _capture_signup_for_team(
        self,
        slot: dict,
        team: str,
        out_dir: str,
        *,
        is_first_team: bool = True,
    ) -> dict:
        time_slots = slot.get('signup_time_slots') or self.cfg.get('signup_time_slots') or DEFAULT_SIGNUP_TIME_SLOTS
        slot_num = int(time_slots.get(team, DEFAULT_SIGNUP_TIME_SLOTS.get(team, 1)))
        self._select_signup_time_slot(team, slot_num)
        if not is_first_team:
            self._reset_signup_list_to_top()

        prefix = f'team{team}_signup'
        self._clean_stale_page_pngs(out_dir, prefix)

        max_pages = int(self.cfg.get('signup_max_pages', DEFAULT_SIGNUP_MAX_PAGES))
        scroll_swipe = self.cfg.get('signup_scroll_swipe', DEFAULT_SIGNUP_SCROLL_SWIPE)
        settle_delay = float(self.cfg.get('signup_settle_delay', DEFAULT_SIGNUP_SETTLE_DELAY))

        saved_images: List[str] = []
        pages_rows: List[List[dict]] = []
        active_rank: Optional[str] = None
        prev_screen = None
        same_count = 0

        for page_idx in range(1, max_pages + 1):
            screen = self._check_safety()
            if not self._is_on_signup_modal(screen):
                self._log('選擇參戰人員 modal closed unexpectedly during scroll — stopping current team capture')
                break
            screen = self._expand_visible_rank_groups(screen)

            if page_idx > 1 and prev_screen is not None and self._frames_similar(
                prev_screen, screen, DSB_SIGNUP_LIST_AREA, threshold=2.0
            ):
                same_count += 1
                if same_count >= 3:
                    break
                # Retry scroll with slightly deeper drag in case of transient dropped swipe
                self.driver.swipe(450, 1120, 450, 720, 500)
                self._sleep(settle_delay)
                continue
            else:
                same_count = 0

            saved_idx = len(saved_images) + 1
            img_path = os.path.join(out_dir, f'{prefix}_{saved_idx:02d}.png')
            _write_image_unicode(img_path, screen)
            saved_images.append(img_path)

            page_rows, active_rank = self.parse_signup_page(
                screen,
                ocr_engine=self.ocr_engine,
                active_rank=active_rank,
            )
            pages_rows.append(page_rows)
            prev_screen = screen

            if page_idx < max_pages:
                self.driver.swipe(*scroll_swipe)
                self._sleep(settle_delay)

        final_rows = self.merge_signup_pages(pages_rows)

        return {
            'team': team,
            'images': saved_images,
            'rows': final_rows,
            'row_count': len(final_rows),
        }

    # ------------------------------------------------------------------
    # Flow A: DSB Registration / Confirmed Roster (thu_members, Thu 11:00 ~ Fri 20:00)
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_selected_team_on_event_page(img: Optional[np.ndarray]) -> Optional[str]:
        """Detect whether Team A or Team B card is selected on 沙漠風暴戰場 via mean HSV brightness."""
        if not isinstance(img, np.ndarray) or img.ndim != 3:
            return None
        h, w = img.shape[:2]
        ax1, ay1, ax2, ay2 = DSB_TEAM_A_CARD_AREA
        bx1, by1, bx2, by2 = DSB_TEAM_B_CARD_AREA
        if ay2 > h or by2 > h or ax2 > w or bx2 > w:
            return None
        va = float(cv2.cvtColor(img[ay1:ay2, ax1:ax2], cv2.COLOR_BGR2HSV)[:, :, 2].mean())
        vb = float(cv2.cvtColor(img[by1:by2, bx1:bx2], cv2.COLOR_BGR2HSV)[:, :, 2].mean())
        if va > vb + 15.0:
            return 'A'
        if vb > va + 15.0:
            return 'B'
        return None

    @staticmethod
    def _classify_member_role(
        img: Optional[np.ndarray],
        row_y: float,
        ocr_items: Optional[List[Tuple[List[int], str, float]]] = None,
    ) -> Optional[str]:
        """Classify a player card in 人員 modal as 'main' (left blue badge) or 'sub' (right blue badge)."""
        if isinstance(img, np.ndarray) and img.ndim == 3:
            h, w = img.shape[:2]
            y1 = max(0, int(round(row_y - 25)))
            y2 = min(h, int(round(row_y + 75)))
            if y2 > y1 + 10:
                def _blue_ratio(x_range: Tuple[int, int]) -> float:
                    x1 = max(0, x_range[0])
                    x2 = min(w, x_range[1])
                    if x2 <= x1:
                        return 0.0
                    roi = img[y1:y2, x1:x2]
                    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    mask = (
                        (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 130)
                        & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 100)
                    )
                    return float(mask.mean())

                main_blue = _blue_ratio(DSB_MEMBERS_MAIN_COL_X)
                sub_blue = _blue_ratio(DSB_MEMBERS_SUB_COL_X)
                if main_blue >= 0.08 and main_blue > sub_blue + 0.03:
                    return 'main'
                if sub_blue >= 0.08 and sub_blue > main_blue + 0.03:
                    return 'sub'

        # Fallback: check OCR 'A'/'B' badge text x-coordinate in the card's vertical band
        if ocr_items:
            for xyxy, txt, _sc in ocr_items:
                s = str(txt or '').strip().upper()
                if s not in VALID_TEAMS:
                    continue
                cx = (xyxy[0] + xyxy[2]) / 2.0
                cy = (xyxy[1] + xyxy[3]) / 2.0
                if not (row_y - 35 <= cy <= row_y + 85):
                    continue
                if DSB_MEMBERS_MAIN_COL_X[0] <= cx <= DSB_MEMBERS_MAIN_COL_X[1]:
                    return 'main'
                if DSB_MEMBERS_SUB_COL_X[0] <= cx <= DSB_MEMBERS_SUB_COL_X[1]:
                    return 'sub'
        return None

    @classmethod
    def parse_members_page(
        cls,
        img: Optional[np.ndarray],
        *,
        ocr_engine=None,
        ocr_items: Optional[List[Tuple[List[int], str, float]]] = None,
        rank_headers: Optional[List[Tuple[float, str]]] = None,
        active_rank: Optional[str] = None,
        list_area: Tuple[int, int, int, int] = DSB_MEMBERS_LIST_AREA,
        badge_col_area: Tuple[int, int, int, int] = DSB_MEMBERS_BADGE_COL_AREA,
    ) -> Tuple[List[dict], Optional[str]]:
        """Parse one registration (人員) modal screenshot into (rows, updated_active_rank)."""
        if ocr_items is None and img is not None and ocr_engine is not None:
            ocr_items = VSRecordsTask._ocr_items_for_engine(img, list_area, ocr_engine)

        base_rows, new_active_rank = cls.parse_signup_page(
            img,
            ocr_engine=ocr_engine,
            ocr_items=ocr_items,
            rank_headers=rank_headers,
            active_rank=active_rank,
            list_area=list_area,
            badge_col_area=badge_col_area,
        )
        rows: List[dict] = []
        for r in base_rows:
            role = cls._classify_member_role(img, float(r.get('y', 0.0)), ocr_items=ocr_items)
            if role is None:
                continue
            rows.append({
                'rank': r['rank'],
                'name': r['name'],
                'power': r['power'],
                'role': role,
                'y': r['y'],
            })
        return rows, new_active_rank

    @classmethod
    def merge_members_pages(cls, pages_rows: Sequence[Sequence[dict]]) -> List[dict]:
        """Deduplicate paginated registration rows and sort main first, then sub (R5..R1 within each)."""
        merged: List[dict] = []
        by_norm: Dict[str, dict] = {}

        for page in pages_rows:
            for row in page:
                rank = str(row.get('rank') or 'R1').strip().upper()
                if rank not in SIGNUP_RANK_ORDER:
                    rank = 'R1'
                name = str(row.get('name') or '').strip()
                raw_power = str(row.get('power') or '').strip()
                if raw_power and re.search(r'[KMBkmb]$', raw_power):
                    _, power = cls._parse_power_to_m(raw_power)
                else:
                    power = raw_power
                role = str(row.get('role') or '').strip().lower()
                if not name or role not in ('main', 'sub'):
                    continue
                norm_name = re.sub(r'\s+', '', name).lower()

                def _merge_into(ex: dict) -> None:
                    if len(name) > len(ex['name']):
                        ex['name'] = name
                    if not ex['power'] and power:
                        ex['power'] = power
                    if SIGNUP_RANK_ORDER.get(rank, -1) > SIGNUP_RANK_ORDER.get(ex['rank'], -1):
                        ex['rank'] = rank
                    if not ex.get('role') and role:
                        ex['role'] = role

                if norm_name in by_norm:
                    _merge_into(by_norm[norm_name])
                    continue

                dup_target = None
                for ex in merged:
                    if not cls._signup_power_matches(power, ex['power']):
                        continue
                    ex_norm = re.sub(r'\s+', '', ex['name']).lower()
                    min_len = min(len(ex_norm), len(norm_name))
                    if min_len >= 3 and (
                        ex_norm == norm_name
                        or ex_norm in norm_name
                        or norm_name in ex_norm
                        or SequenceMatcher(None, ex_norm, norm_name).ratio() >= 0.80
                    ):
                        dup_target = ex
                        break

                if dup_target is not None:
                    _merge_into(dup_target)
                    continue

                entry = {
                    'rank': rank,
                    'name': name,
                    'power': power,
                    'role': role,
                }
                merged.append(entry)
                by_norm[norm_name] = entry

        role_order = {'main': 0, 'sub': 1}
        merged.sort(key=lambda r: (role_order.get(r['role'], 9), SIGNUP_RANK_ORDER.get(r['rank'], 99)))
        return [
            {'name': r['name'], 'power': r['power'], 'role': r['role']}
            for r in merged
        ]

    def _close_members_modal(self) -> None:
        """Close 選擇參戰人員 modal and return to 沙漠風暴戰場 event page."""
        screen = self._check_safety()
        if not self._is_on_signup_modal(screen):
            return
        close_tpl = self._tpl(TEMPLATE_GENERAL_CLOSE_BTN)
        pt = self.matcher.find_template(screen, close_tpl, threshold=0.78) if os.path.isfile(close_tpl) else None
        if pt:
            self.driver.tap(pt[0], pt[1])
        else:
            self.driver.tap(832, 186)
        self._sleep(0.8)
        for _ in range(4):
            screen = self._check_safety()
            if not self._is_on_signup_modal(screen):
                return
            self._sleep(0.5)

    def _select_team_and_open_members_modal(self, team: str) -> None:
        """Select 小分隊 A/B on 沙漠風暴戰場 and tap 人員 to open 選擇參戰人員 modal."""
        self._close_members_modal()
        screen = self._check_safety()
        if not self._is_on_dsb_event_page(screen):
            screen = self._open_dsb_event_page()

        target_area = DSB_TEAM_A_CARD_AREA if team == 'A' else DSB_TEAM_B_CARD_AREA
        card_pt = (
            int((target_area[0] + target_area[2]) / 2),
            int((target_area[1] + target_area[3]) / 2),
        )
        for _attempt in range(2):
            selected = self._detect_selected_team_on_event_page(screen)
            if selected == team:
                break
            self._log(f'Selecting 小分隊 {team} card at {card_pt} (currently selected={selected})')
            self.driver.tap(card_pt[0], card_pt[1])
            self._sleep(0.8)
            screen = self._check_safety()

        btn_tpl = self._tpl(TEMPLATE_DSB_MEMBERS_BTN)
        btn_pt = None
        if os.path.isfile(btn_tpl):
            btn_pt = self.matcher.find_template(
                screen, btn_tpl, threshold=0.78, scan_area=DSB_MEMBERS_BTN_AREA
            )
        if not btn_pt:
            btn_items = self._ocr_boxes(screen, DSB_MEMBERS_BTN_AREA)
            for xyxy, txt, _sc in btn_items:
                if any(kw in str(txt or '') for kw in DSB_MEMBERS_BTN_KEYWORDS):
                    btn_pt = (int((xyxy[0] + xyxy[2]) / 2), max(700, int((xyxy[1] + xyxy[3]) / 2) - 20))
                    break
        if not btn_pt:
            btn_pt = (820, 755)

        self._log(f'Tapping 人員 button for Team {team} at {btn_pt}')
        self.driver.tap(btn_pt[0], btn_pt[1])
        self._sleep(0.8)

        for _ in range(5):
            screen = self._check_safety()
            if self._is_on_signup_modal(screen):
                modal_lbl = ''.join(
                    txt for _xyxy, txt, _sc in self._ocr_boxes(screen, DSB_MEMBERS_MODAL_TEAM_AREA)
                ).strip()
                self._log(f'Opened 人員 modal for Team {team} (header={modal_lbl!r})')
                return
            self._sleep(0.6)
        raise DSBRecordsError(f'選擇參戰人員 modal did not open after tapping 人員 for Team {team}')

    def _capture_members_for_team(
        self,
        slot: dict,
        team: str,
        out_dir: str,
    ) -> dict:
        """Capture paginated Team A/B confirmed roster screenshots, OCR, and write team{A|B}_members.csv."""
        self._select_team_and_open_members_modal(team)

        prefix = f'team{team}_members'
        self._clean_stale_page_pngs(out_dir, prefix)

        max_pages = int(self.cfg.get('signup_max_pages', DEFAULT_SIGNUP_MAX_PAGES))
        scroll_swipe = self.cfg.get('members_scroll_swipe', DEFAULT_MEMBERS_SCROLL_SWIPE)
        settle_delay = float(self.cfg.get('signup_settle_delay', DEFAULT_SIGNUP_SETTLE_DELAY))

        saved_images: List[str] = []
        pages_rows: List[List[dict]] = []
        active_rank: Optional[str] = None
        prev_screen = None
        same_count = 0

        for page_idx in range(1, max_pages + 1):
            screen = self._check_safety()
            if not self._is_on_signup_modal(screen):
                self._log('選擇參戰人員 modal closed unexpectedly during members scroll — stopping team capture')
                break
            screen = self._expand_visible_rank_groups(
                screen,
                list_area=DSB_MEMBERS_LIST_AREA,
                triangle_col_area=DSB_MEMBERS_TRIANGLE_COL_AREA,
                safe_y_range=(535, 1365),
            )

            if page_idx > 1 and prev_screen is not None and self._frames_similar(
                prev_screen, screen, DSB_MEMBERS_LIST_AREA, threshold=2.0
            ):
                same_count += 1
                if same_count >= 3:
                    break
                self.driver.swipe(450, 1300, 450, 620, 500)
                self._sleep(settle_delay)
                continue
            else:
                same_count = 0

            saved_idx = len(saved_images) + 1
            img_path = os.path.join(out_dir, f'{prefix}_{saved_idx:02d}.png')
            _write_image_unicode(img_path, screen)
            saved_images.append(img_path)

            page_rows, active_rank = self.parse_members_page(
                screen,
                ocr_engine=self.ocr_engine,
                active_rank=active_rank,
            )
            pages_rows.append(page_rows)
            prev_screen = screen

            if page_idx < max_pages:
                self.driver.swipe(*scroll_swipe)
                self._sleep(settle_delay)

        self._close_members_modal()

        final_rows = self.merge_members_pages(pages_rows)
        csv_path = os.path.join(out_dir, f'team{team}_members.csv')
        write_dsb_csv_atomic(csv_path, ['name', 'power', 'role'], final_rows)

        return {
            'team': team,
            'images': saved_images,
            'csv_path': csv_path,
            'rows': final_rows,
            'row_count': len(final_rows),
        }

    # ------------------------------------------------------------------
    # Main Entrypoint
    # ------------------------------------------------------------------

    def run(self, slot: dict) -> dict:
        """Execute a due or forced DSB slot and persist atomic state."""
        self._check_stop()
        kind = str(slot.get('kind', 'results')).strip().lower()

        self._set_phase('dsb_capture')
        opened_dsb_event = False
        try:
            out_dir = self._week_output_dir(slot)
            state = self.state_store.load()
            active = state.get('active_slot')
            if not isinstance(active, dict) or active.get('slot_key') != slot['slot_key']:
                active = {
                    'slot_key': slot['slot_key'],
                    'slot_name': slot['slot_name'],
                    'kind': kind,
                    'teams': list(slot.get('teams', ['A'])),
                    'week': slot['week_monday'],
                    'is_test': bool(slot.get('is_test', False)),
                    'started_at': self._now_jst().isoformat(),
                    'completed_at': None,
                    'team_states': {
                        t: {'status': 'pending', 'images': [], 'csv_path': None, 'row_count': 0}
                        for t in slot.get('teams', ['A'])
                    },
                }
                state['active_slot'] = active
                self.state_store.save(state)

            team_summaries: Dict[str, dict] = {}
            signup_team_rows: Dict[str, List[dict]] = {}
            total_images = 0
            total_rows = 0
            latest_mail_ts: Optional[str] = None

            if kind == 'signup':
                opened_dsb_event = True
                self._open_dsb_signup_page()
            elif kind == 'members':
                opened_dsb_event = True
                self._open_dsb_event_page()

            unified_csv_path = os.path.join(out_dir, 'signup.csv')
            for team_idx, team in enumerate(slot.get('teams', ['A'])):
                t_state = active['team_states'].get(team) or {}
                if t_state.get('status') == 'done' and not slot.get('forced', False):
                    img_cnt = len(t_state.get('images') or [])
                    row_cnt = int(t_state.get('row_count', 0) or 0)
                    total_images += img_cnt
                    total_rows += row_cnt
                    team_summaries[team] = {
                        'images': img_cnt,
                        'rows': row_cnt,
                        'csv': os.path.basename(str(t_state.get('csv_path') or '')),
                    }
                    continue

                if kind == 'signup':
                    res = self._capture_signup_for_team(
                        slot, team, out_dir, is_first_team=(team_idx == 0)
                    )
                    team_rows = list(res.get('rows') or [])
                    signup_team_rows[team] = team_rows
                    csv_path_for_state = unified_csv_path
                    # Persist unified signup.csv incrementally BEFORE marking this team 'done'
                    # so a crash on a later team never loses this team's rows on resume.
                    unified_rows = self.merge_signup_teams(
                        {team: team_rows},
                        existing_csv_path=unified_csv_path,
                    )
                    write_dsb_csv_atomic(
                        unified_csv_path,
                        ['rank', 'name', 'power', 'team'],
                        unified_rows,
                    )
                    total_rows = len(unified_rows)
                elif kind == 'members':
                    res = self._capture_members_for_team(slot, team, out_dir)
                    csv_path_for_state = res['csv_path']
                else:
                    res = self._capture_results_for_team(slot, team, out_dir)
                    csv_path_for_state = res['csv_path']
                if res.get('mail_timestamp'):
                    latest_mail_ts = res['mail_timestamp']
                active['team_states'][team] = {
                    'status': 'done',
                    'captured_at': self._now_jst().isoformat(),
                    'images': res['images'],
                    'csv_path': csv_path_for_state,
                    'row_count': res['row_count'],
                }
                state['active_slot'] = active
                self.state_store.save(state)

                total_images += len(res['images'])
                if kind != 'signup':
                    total_rows += res['row_count']
                team_summaries[team] = {
                    'images': len(res['images']),
                    'rows': res['row_count'],
                    'csv': os.path.basename(csv_path_for_state),
                }

            if opened_dsb_event:
                self._exit_dsb_signup_page()
                opened_dsb_event = False

            completed_at = self._now_jst().isoformat()
            if not slot.get('is_test', False) and not slot.get('skip_completed_mark', False):
                state.setdefault('completed_slots', {})[slot['slot_key']] = {
                    'slot_name': slot['slot_name'],
                    'completed_at': completed_at,
                    'kind': kind,
                    'week': slot['week_monday'],
                    'mail_timestamp': latest_mail_ts,
                    'teams': team_summaries,
                }
            state['active_slot'] = None
            self.state_store.save(state)

            return {
                'slot_name': slot['slot_name'],
                'slot_key': slot['slot_key'],
                'kind': kind,
                'status': 'completed',
                'is_test': bool(slot.get('is_test', False)),
                'teams': team_summaries,
                'images_captured': total_images,
                'rows_parsed': total_rows,
                'mail_timestamp': latest_mail_ts,
            }
        finally:
            if opened_dsb_event:
                try:
                    self._exit_dsb_signup_page()
                except Exception:
                    pass
            self._set_phase(None)
