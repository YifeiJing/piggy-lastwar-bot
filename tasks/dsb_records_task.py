# -*- coding: utf-8 -*-
"""Automated Desert Storm Battlefield (DSB) roster & battle results capture and OCR task."""
from copy import deepcopy
import csv
from datetime import date, datetime, time as dt_time, timedelta, timezone
from difflib import SequenceMatcher
import io
import json
import os
import re
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.atomic_io import atomic_write_json, atomic_write_text, remove_file_retry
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

VALID_TEAMS = ('A', 'B')

DEFAULT_DSB_SCHEDULE = {
    'thu_members': {
        'weekdays': [4],  # ISO Thursday
        'time': '12:00',
        'kind': 'members',
        'teams': ['A', 'B'],
        'valid_until': '23:59',
    },
    'fri_results': {
        'weekdays': [5],  # ISO Friday
        'time': '20:30',
        'kind': 'results',
        'teams': ['A'],
        'valid_until_next_day': '10:30',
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
    'thu_members': {
        'weekdays': [4],  # ISO Thursday 04:30 JST
        'time': '04:30',
        'kind': 'members',
        'teams': ['A', 'B'],
        'valid_until': '23:59',
    },
    'fri_results': {
        'weekdays': [6],  # ISO Saturday 04:30 JST (after Friday evening Team A battle)
        'time': '04:30',
        'kind': 'results',
        'teams': ['A'],
        'valid_until': '10:30',
    },
    'sat_results': {
        'weekdays': [7],  # ISO Sunday 04:30 JST (after Saturday morning Team B battle)
        'time': '04:30',
        'kind': 'results',
        'teams': ['B'],
        'valid_until': '23:59',
    },
}

# Verified screen regions for 900x1600 Last War portrait layout
DSB_EMAIL_CATEGORY_AREA = (160, 120, 500, 1320)
DSB_EMAIL_LIST_AREA = (40, 260, 860, 1440)
DSB_MAIL_TITLE_AREA = (100, 50, 750, 145)
DSB_MAIL_TIMESTAMP_AREA = (220, 1340, 680, 1415)
DSB_RESULTS_HEADER_AREA = (200, 360, 700, 1330)
DSB_RESULTS_LIST_AREA = (40, 375, 860, 1345)

# Thursday Flow A regions (special_event_entry verified; event tabs & roster ROIs TODO M5)
DSB_SPECIAL_EVENT_SCAN_AREA = (650, 150, 900, 1100)
DSB_EVENT_TABS_AREA = (40, 120, 860, 420)  # TODO(M5): calibrate from Thursday event screenshot
DSB_MEMBERS_LIST_AREA = (40, 300, 860, 1400)  # TODO(M5): calibrate from Thursday roster screenshot

TEMPLATE_EMAIL_ENTRY = 'email_entry.png'
TEMPLATE_SPECIAL_EVENT_ENTRY = 'special_event_entry.png'

EMAIL_ACTIVITY_KEYWORDS = ('活動', '活动')
DSB_EVENT_KEYWORDS = ('沙漠風暴', '沙漠风暴', '沙漠戰場', '沙漠战场')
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


def normalize_dsb_config(raw_cfg: Optional[dict], *, mode: str = 'alt') -> dict:
    """Merge user account dsb_records config with defaults (mode='alt' or 'main')."""
    cfg = deepcopy(raw_cfg) if isinstance(raw_cfg, dict) else {}
    sched_raw = cfg.get('schedule') if isinstance(cfg.get('schedule'), dict) else {}
    is_main = str(mode or 'alt').strip().lower() == 'main'
    base_schedule = DEFAULT_MAIN_DSB_SCHEDULE if is_main else DEFAULT_DSB_SCHEDULE
    default_lookback = DEFAULT_MAIN_MAIL_LOOKBACK_HOURS if is_main else DEFAULT_MAIL_LOOKBACK_HOURS
    schedule: Dict[str, dict] = {}

    for name, defaults in base_schedule.items():
        merged = deepcopy(defaults)
        user_slot = sched_raw.get(name)
        if isinstance(user_slot, dict):
            # If user explicitly supplied 'team' without 'teams', clear default 'teams' first
            if 'team' in user_slot and 'teams' not in user_slot:
                merged.pop('teams', None)
            merged.update(deepcopy(user_slot))
        merged['weekdays'] = _normalize_weekdays(merged.get('weekdays'), defaults['weekdays'])
        merged['time'] = _normalize_time_str(merged.get('time'), defaults['time']) or defaults['time']
        kind = str(merged.get('kind', defaults['kind']) or defaults['kind']).strip().lower()
        merged['kind'] = kind if kind in ('members', 'results') else defaults['kind']
        merged['teams'] = _normalize_teams(merged, defaults['teams'])
        merged.pop('team', None)
        if 'valid_until' in merged:
            merged['valid_until'] = _normalize_time_str(
                merged.get('valid_until'), defaults.get('valid_until')
            )
        if 'valid_until_next_day' in merged:
            merged['valid_until_next_day'] = _normalize_time_str(
                merged.get('valid_until_next_day'), defaults.get('valid_until_next_day')
            )
        schedule[name] = merged

    for extra_name, extra_val in sched_raw.items():
        if extra_name in schedule or not isinstance(extra_val, dict):
            continue
        merged = deepcopy(extra_val)
        merged['weekdays'] = _normalize_weekdays(merged.get('weekdays'), [5])
        merged['time'] = _normalize_time_str(merged.get('time'), '20:30') or '20:30'
        kind = str(merged.get('kind', 'results') or 'results').strip().lower()
        merged['kind'] = kind if kind in ('members', 'results') else 'results'
        merged['teams'] = _normalize_teams(merged, ['A'])
        merged.pop('team', None)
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

    return {
        'enabled': bool(cfg.get('enabled', False)),
        'guard_minutes': max(0, int(cfg.get('guard_minutes', DEFAULT_GUARD_MINUTES))),
        'pre_wait_minutes': max(0, int(cfg.get('pre_wait_minutes', DEFAULT_PRE_WAIT_MINUTES))),
        'max_age_days': max_age_days,
        'mail_lookback_hours': lookback_h,
        'mail_lookahead_hours': lookahead_h,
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
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise DSBRecordsError(f'Failed to encode PNG for {abs_path}')
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix='.dsb_png_', suffix='.tmp', dir=parent or '.')
        with os.fdopen(fd, 'wb') as f:
            f.write(encoded.tobytes())
            f.flush()
        os.replace(tmp_path, abs_path)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            remove_file_retry(tmp_path)
    return abs_path


def write_dsb_csv_atomic(
    path: str,
    fieldnames: Sequence[str],
    rows: Sequence[Dict[str, Any]],
) -> str:
    """Atomically write UTF-8-SIG CSV with LF line endings via temp file + os.replace."""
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
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix='.dsb_csv_', suffix='.tmp', dir=parent or '.')
        with os.fdopen(fd, 'wb') as f:
            f.write(raw_bytes)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, abs_path)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            remove_file_retry(tmp_path)
    return abs_path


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
            weekdays = [int(w) for w in slot_cfg.get('weekdays', [])]
            if iso_wd not in weekdays:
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
                'date': d,
                'start_dt': start_dt,
                'early_dt': start_dt - pre_wait_delta,
                'end_dt': end_dt,
                'week_monday': get_week_monday_date(start_dt).isoformat(),
            })

    instances.sort(key=lambda item: (item['start_dt'], item['slot_name']))
    return instances


def build_forced_dsb_slot(
    now_jst: datetime,
    dsb_cfg: dict,
    forced_slot: str = 'auto',
    is_test: bool = False,
) -> Optional[dict]:
    """Build a DSB slot instance for a manual forced run (ignores completion state)."""
    jst = to_jst(now_jst)
    cfg = normalize_dsb_config(dsb_cfg)
    slot_name = str(forced_slot or 'auto').strip()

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
    slot_key = (
        f"test:{slot_name}:{jst.strftime('%Y-%m-%d_%H%M%S')}"
        if is_test
        else f'{slot_name}:{d.isoformat()}'
    )
    return {
        'slot_key': slot_key,
        'slot_name': slot_name,
        'kind': str(slot_cfg.get('kind', 'results')),
        'teams': list(slot_cfg.get('teams', ['A'])),
        'date': d,
        'start_dt': jst,
        'early_dt': jst,
        'end_dt': jst + timedelta(days=1),
        'week_monday': get_week_monday_date(jst).isoformat(),
        'wait_seconds': 0.0,
        'forced': True,
        'is_test': bool(is_test),
    }


def resolve_due_dsb_slot(
    now_jst: datetime,
    dsb_cfg: dict,
    state_store: Optional[DSBRecordsStateStore] = None,
    forced_slot: Optional[str] = None,
    is_test: bool = False,
) -> Optional[dict]:
    """Return the currently due/active (or pre-wait) DSB slot instance, or None."""
    jst = to_jst(now_jst)
    cfg = normalize_dsb_config(dsb_cfg)
    if not cfg.get('enabled') and not forced_slot:
        return None
    if forced_slot:
        return build_forced_dsb_slot(jst, cfg, forced_slot=forced_slot, is_test=is_test)

    completed = state_store.load().get('completed_slots', {}) if state_store else {}
    instances = build_dsb_slot_instances_around(jst, cfg)

    def _is_done(inst: dict) -> bool:
        if inst['slot_key'] in completed:
            return True
        return DSBRecordsStateStore._has_completed_week_slot(
            completed, inst['slot_name'], inst['week_monday']
        )

    for inst in instances:
        if _is_done(inst):
            continue
        if inst['start_dt'] <= jst < inst['end_dt']:
            inst['wait_seconds'] = 0.0
            return inst

    for inst in instances:
        if _is_done(inst):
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
    for inst in build_dsb_slot_instances_around(jst, cfg):
        if inst['slot_key'] in completed or DSBRecordsStateStore._has_completed_week_slot(
            completed, inst['slot_name'], inst['week_monday']
        ):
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
        if inst['slot_key'] in completed:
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
            for k_pos, idx in enumerate(known_indices):
                r_cur = rows[idx]['rank']
                consistent = False
                for other_idx in known_indices:
                    if other_idx == idx:
                        continue
                    r_oth = rows[other_idx]['rank']
                    if (other_idx - idx) == (r_oth - r_cur):
                        consistent = True
                        break
                if not consistent and len(known_indices) >= 3:
                    # Check if removing this single rank makes the rest strictly consistent
                    others = [j for j in known_indices if j != idx]
                    if all(
                        (rows[others[m + 1]]['rank'] - rows[others[m]]['rank'])
                        == (others[m + 1] - others[m])
                        for m in range(len(others) - 1)
                    ):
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
                start_rank = max(int(r['rank']) for r in prev_rows if r.get('rank') is not None) + 1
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
        max_pages: int = 15,
    ) -> dict:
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

            img_path = os.path.join(out_dir, f'{prefix}_{page_idx:02d}.png')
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
    # Flow A Skeleton (Thursday Roster — pending M5 screenshots)
    # ------------------------------------------------------------------

    def _run_members_slot(self, slot: dict) -> dict:
        """Skeleton for Thursday 12:00 roster capture (pending M5 Thursday screenshots)."""
        self._log(
            f"Slot {slot['slot_name']} (members) skipped: Thursday event/roster templates "
            f"and ROIs are pending M5 calibration."
        )
        return {
            'slot_name': slot['slot_name'],
            'slot_key': slot['slot_key'],
            'kind': 'members',
            'status': 'not_implemented',
            'is_test': bool(slot.get('is_test', False)),
            'teams': {},
            'images_captured': 0,
            'rows_parsed': 0,
        }

    # ------------------------------------------------------------------
    # Main Entrypoint
    # ------------------------------------------------------------------

    def run(self, slot: dict) -> dict:
        """Execute a due or forced DSB slot and persist atomic state."""
        self._check_stop()
        kind = str(slot.get('kind', 'results')).strip().lower()
        if kind == 'members':
            return self._run_members_slot(slot)

        self._set_phase('dsb_capture')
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
            total_images = 0
            total_rows = 0
            latest_mail_ts: Optional[str] = None

            for team in slot.get('teams', ['A']):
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

                res = self._capture_results_for_team(slot, team, out_dir)
                if res.get('mail_timestamp'):
                    latest_mail_ts = res['mail_timestamp']
                active['team_states'][team] = {
                    'status': 'done',
                    'captured_at': self._now_jst().isoformat(),
                    'images': res['images'],
                    'csv_path': res['csv_path'],
                    'row_count': res['row_count'],
                }
                state['active_slot'] = active
                self.state_store.save(state)

                total_images += len(res['images'])
                total_rows += res['row_count']
                team_summaries[team] = {
                    'images': len(res['images']),
                    'rows': res['row_count'],
                    'csv': os.path.basename(res['csv_path']),
                }

            completed_at = self._now_jst().isoformat()
            if not slot.get('is_test', False):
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
            self._set_phase(None)
