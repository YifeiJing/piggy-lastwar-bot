# -*- coding: utf-8 -*-
"""Pure-stdlib AltBot schedule queue, stats formatting, and skip-cycle helpers.

Shared by ``supervisor.py``, ``alt_main.py``, ``telegram_controller.py``, and
future ``tg_gateway.py``. Strictly stdlib + ``core.atomic_io`` +
``core.shield_schedule`` (never imports ``cv2``, ``numpy``, or ``alt_main``).
"""
from datetime import datetime, time as dt_time, timedelta
import json
import os
import time
from typing import Callable, List, Optional, Sequence, Tuple

from core.atomic_io import atomic_write_json, read_busy_phase, remove_file_retry
from core.gather_levels import (
    DEFAULT_GATHER_LEVELS,
    GATHER_LEVEL_CONFIG_KEYS,
    extract_gather_levels,
    format_gather_level_range,
    has_gather_level_config,
)
from core.shield_schedule import (
    JST,
    ShieldStateStore,
    _parse_hhmmss,
    compute_next_shield_entries,
    extract_account_shield_config,
    to_jst,
)

ALT_SCHEDULE_MERGE_GAP_SECONDS = 900.0
DEFAULT_ALT_INTERVAL_HOURS = 5.0
ALT_STATS_DAILY_RESET_HOUR = 11
ALT_NEXT_RUN_FILENAME = '.next_run'
ALT_STATS_FILENAME = 'alt_stats.json'
ALT_SETTINGS_FILENAME = 'alt_settings.json'
ALT_SETTINGS_VERSION = 1
DEFAULT_ALT_DONATE_ENABLED = True
DEFAULT_ALT_DONATE_RMD_COUNT = 20
MAX_ALT_DONATE_RMD_COUNT = 100
DEFAULT_ALT_DONATE_RMD_INTERVAL = 0.8

_ALT_FEATURE_ALIASES = {
    'vs': 'vs',
    'vs_records': 'vs',
    'dsb': 'dsb',
    'dsb_records': 'dsb',
    'donate': 'donate',
    'donation': 'donate',
    'tech': 'donate',
    'alliance_tech': 'donate',
}
_ALT_FEATURE_KEY_MAP = {
    'vs': 'vs_records_enabled',
    'dsb': 'dsb_records_enabled',
    'donate': 'donate_enabled',
}
_ALT_FEATURE_LABELS = {
    'vs': 'VS Records',
    'dsb': 'DSB Records',
    'donate': 'Alliance Tech Donate',
}
_ALT_RMD_SETTING_ALIASES = frozenset({
    'rmd',
    'rdm',
    'rmd_count',
    'rdm_count',
    'donate_rmd',
    'donate_rdm',
})
ALT_DONATE_RMD_SETTING_KEY = 'donate_rmd_count'
_WEEKDAY_SHORT = {
    1: 'Mon',
    2: 'Tue',
    3: 'Wed',
    4: 'Thu',
    5: 'Fri',
    6: 'Sat',
    7: 'Sun',
}

_DEFAULT_VS_SCHEDULE = {
    'daily': {'weekdays': [2, 3, 4, 5, 6], 'time': '12:00'},
    'sat_weekly': {'weekdays': [6], 'time': '10:50'},
    'sun_close': {'weekdays': [7], 'time': '10:50'},
}

_DEFAULT_DSB_SCHEDULE = {
    'signup': {'weekdays': [], 'time': '20:00', 'kind': 'signup', 'teams': ['A', 'B'], 'enabled': False, 'once_per': 'week'},
    'members': {'weekdays': [4], 'time': '12:00', 'kind': 'members', 'teams': ['A', 'B']},
    'fri_results': {'weekdays': [5], 'time': '20:30', 'kind': 'results', 'teams': ['A']},
    'sat_results': {'weekdays': [6], 'time': '10:30', 'kind': 'results', 'teams': ['B']},
}

_DEFAULT_MAIN_DSB_SCHEDULE = {
    'signup': {'weekdays': [], 'time': '20:00', 'kind': 'signup', 'teams': ['A', 'B'], 'enabled': False, 'once_per': 'week'},
    'members': {'weekdays': [5], 'time': '04:30', 'kind': 'members', 'teams': ['A', 'B']},
    'fri_results': {'weekdays': [6], 'time': '04:30', 'kind': 'results', 'teams': ['A']},
    'sat_results': {'weekdays': [7], 'time': '04:30', 'kind': 'results', 'teams': ['B']},
}

# Strict weekly valid windows (JST, inclusive): (start_wd, start_h, start_m, end_wd, end_h, end_m)
# ISO weekday: 1=Mon .. 7=Sun. Windows where start > end wrap across Sunday -> Monday.
DSB_SLOT_VALID_WINDOWS = {
    'signup': (2, 11, 0, 4, 10, 50),        # Tue 11:00 ~ Thu 10:50 JST
    'members': (4, 11, 0, 5, 20, 20),       # Thu 11:00 ~ Fri 20:20 JST
    'fri_results': (5, 20, 30, 6, 10, 20),  # Fri 20:30 ~ Sat 10:20 JST
    'sat_results': (6, 10, 30, 1, 11, 0),   # Sat 10:30 ~ Mon 11:00 JST
}

DSB_SLOT_WINDOW_LABELS = {
    'signup': 'Tue 11:00 ~ Thu 10:50 JST',
    'members': 'Thu 11:00 ~ Fri 20:20 JST',
    'fri_results': 'Fri 20:30 ~ Sat 10:20 JST',
    'sat_results': 'Sat 10:30 ~ Mon 11:00 JST',
}

_DSB_WD_NAMES = {1: 'Mon', 2: 'Tue', 3: 'Wed', 4: 'Thu', 5: 'Fri', 6: 'Sat', 7: 'Sun'}


def canonicalize_dsb_slot_name(slot_name: str) -> str:
    """Map legacy 'thu_members' alias to canonical 'members'."""
    s = str(slot_name or '').strip()
    return 'members' if s == 'thu_members' else s


def is_dsb_weekday_time_in_window(slot_name: str, iso_weekday: int, hour: int, minute: int) -> bool:
    """Return True if (iso_weekday, hour, minute) JST falls within the slot's valid weekly window."""
    canon = canonicalize_dsb_slot_name(slot_name)
    win = DSB_SLOT_VALID_WINDOWS.get(canon)
    if win is None:
        return True
    s_wd, s_h, s_m, e_wd, e_h, e_m = win
    t = (int(iso_weekday) - 1) * 1440 + int(hour) * 60 + int(minute)
    start = (s_wd - 1) * 1440 + s_h * 60 + s_m
    end = (e_wd - 1) * 1440 + e_h * 60 + e_m
    if start <= end:
        return start <= t <= end
    return t >= start or t <= end


def is_dsb_datetime_in_window(slot_name: str, dt_jst: datetime) -> bool:
    """Return True if dt_jst falls within slot_name's valid weekly JST window."""
    jst = dt_jst.astimezone(JST) if dt_jst.tzinfo is not None else dt_jst.replace(tzinfo=JST)
    return is_dsb_weekday_time_in_window(slot_name, jst.isoweekday(), jst.hour, jst.minute)


def resolve_dsb_results_slot_for_time(dt_jst: datetime) -> Optional[str]:
    """Resolve 'results' at dt_jst -> 'fri_results' (Team A), 'sat_results' (Team B), or None if out of window."""
    if is_dsb_datetime_in_window('fri_results', dt_jst):
        return 'fri_results'
    if is_dsb_datetime_in_window('sat_results', dt_jst):
        return 'sat_results'
    return None


def _parse_hhmm_tuple(raw_time: str) -> Optional[Tuple[int, int]]:
    parts = str(raw_time or '').strip().split(':')
    if len(parts) < 2:
        return None
    try:
        h, m = int(parts[0]), int(parts[1])
    except (TypeError, ValueError):
        return None
    if not (0 <= h <= 23 and 0 <= m <= 59):
        return None
    return h, m


def validate_dsb_schedule_windows(dsb_cfg: Optional[dict], *, mode: str = 'alt', account_label: str = '') -> List[str]:
    """Validate enabled DSB schedule slots against their strict weekly JST windows."""
    if not isinstance(dsb_cfg, dict) or not bool(dsb_cfg.get('enabled', False)):
        return []
    defaults = _DEFAULT_MAIN_DSB_SCHEDULE if str(mode or '').lower() == 'main' else _DEFAULT_DSB_SCHEDULE
    raw_sched = dsb_cfg.get('schedule') if isinstance(dsb_cfg.get('schedule'), dict) else {}
    # Normalize legacy 'thu_members' key -> 'members'
    norm_raw: dict = {}
    for k, v in raw_sched.items():
        if isinstance(v, dict):
            norm_raw[canonicalize_dsb_slot_name(k)] = v

    prefix = f'[{account_label}] ' if account_label else ''
    errors: List[str] = []
    for slot_name, base_slot in defaults.items():
        override = norm_raw.get(slot_name) or {}
        eff = dict(base_slot)
        eff.update(override)
        if not bool(eff.get('enabled', True)):
            continue
        wds = eff.get('weekdays') or []
        t_str = str(eff.get('time') or '').strip()
        hm = _parse_hhmm_tuple(t_str)
        if not wds or hm is None:
            continue
        h, m = hm
        for wd in wds:
            try:
                wd_i = int(wd)
            except (TypeError, ValueError):
                continue
            if not (1 <= wd_i <= 7):
                continue
            if not is_dsb_weekday_time_in_window(slot_name, wd_i, h, m):
                wd_lbl = _DSB_WD_NAMES.get(wd_i, str(wd_i))
                win_lbl = DSB_SLOT_WINDOW_LABELS.get(slot_name, '')
                errors.append(
                    f"{prefix}DSB schedule '{slot_name}' ({wd_lbl} {h:02d}:{m:02d} JST) "
                    f"is outside valid window ({win_lbl})."
                )
    return errors


def validate_dsb_accounts_schedules(accounts: Sequence[dict]) -> List[str]:
    """Validate DSB schedule windows across all main and alt accounts in config.ACCOUNTS."""
    errors: List[str] = []
    for acc in (accounts or ()):
        if not isinstance(acc, dict):
            continue
        uid = str(acc.get('user_id') or '').strip() or 'default'
        mode = str(acc.get('mode', 'main') or 'main').strip().lower()
        if mode == 'alt':
            dsb_cfg = acc.get('dsb_records')
        else:
            tasks = acc.get('tasks') if isinstance(acc.get('tasks'), dict) else {}
            dsb_cfg = tasks.get('dsb_records') if isinstance(tasks.get('dsb_records'), dict) else acc.get('dsb_records')
        errors.extend(validate_dsb_schedule_windows(dsb_cfg, mode=mode, account_label=uid))
    return errors


def is_finite_number(val) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return False
    return parsed == parsed and parsed != float('inf') and parsed != float('-inf')


def format_duration_human(seconds: float) -> str:
    """Format seconds as human-readable e.g. '2h 15m', '45m', '30s'."""
    total = int(max(0.0, round(float(seconds))))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f'{hours}h {mins}m' if mins > 0 else f'{hours}h'
    if mins > 0:
        return f'{mins}m {secs}s' if secs > 0 else f'{mins}m'
    return f'{secs}s'


def format_alt_duration(seconds: float) -> str:
    """Format a positive duration cleanly for /stats alt (e.g. '1h 25m', '12m', '< 1m')."""
    secs = max(0.0, float(seconds))
    if secs < 60.0:
        return '< 1m'
    total_mins = int(secs // 60)
    days, rem_mins = divmod(total_mins, 1440)
    hours, mins = divmod(rem_mins, 60)
    if days > 0:
        if mins > 0:
            return f"{days}d {hours}h {mins}m"
        if hours > 0:
            return f"{days}d {hours}h"
        return f"{days}d"
    if hours > 0:
        if mins > 0:
            return f"{hours}h {mins}m"
        return f"{hours}h"
    return f"{mins}m"


def normalize_schedule_entries(entries_or_runs: Sequence) -> List[dict]:
    """Normalize schedule items (entry dicts or float timestamps) into sorted entry dicts."""
    normalized: List[dict] = []
    for item in entries_or_runs or ():
        if isinstance(item, dict):
            raw_ts = item.get('ts')
            if not is_finite_number(raw_ts):
                continue
            reason = item.get('reason', '')
            normalized.append({
                'ts': float(raw_ts),
                'reason': '' if reason is None else str(reason),
                'pin': bool(item.get('pin', False)),
            })
        elif is_finite_number(item):
            normalized.append({
                'ts': float(item),
                'reason': '',
                'pin': False,
            })
    normalized.sort(key=lambda entry: (entry['ts'], 0 if entry['pin'] else 1))
    return normalized


def combine_schedule_reasons(*reasons) -> str:
    """Split reasons on ' + ', deduplicate case-insensitively preserving order, and join with ' + '."""
    parts: List[str] = []
    seen = set()
    for raw in reasons:
        if raw is None:
            continue
        for piece in str(raw).split(' + '):
            cleaned = piece.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                parts.append(cleaned)
    return ' + '.join(parts)


def strip_reason_from_entries(entries: Sequence, target_reason: str) -> List[dict]:
    """Remove pure `target_reason` entries and strip `target_reason` from combined reasons."""
    target_low = str(target_reason or '').strip().lower()
    if not target_low:
        return normalize_schedule_entries(entries)
    cleaned: List[dict] = []
    for entry in normalize_schedule_entries(entries):
        raw_parts = [p.strip() for p in str(entry.get('reason', '')).split(' + ') if p.strip()]
        remaining_parts = [p for p in raw_parts if p.lower() != target_low]
        if raw_parts and not remaining_parts:
            continue
        new_entry = dict(entry)
        if len(remaining_parts) != len(raw_parts):
            new_entry['reason'] = combine_schedule_reasons(*remaining_parts)
        cleaned.append(new_entry)
    return cleaned


def collapse_merged_entries(
    entries_or_runs: Sequence,
    merge_gap_seconds: float = ALT_SCHEDULE_MERGE_GAP_SECONDS,
    *,
    pin_tie_window: float = 1.0,
) -> List[dict]:
    """Collapse sorted schedule entries into anchor-based launch windows honoring pin rules.

    - Anchor at earliest remaining entry ``e0``.
    - If ``e0['pin']`` is True: never merge forward past ``e0['ts']``; combine entries
      whose timestamps are within ``pin_tie_window`` (use ``0.0`` for exact equality).
    - Otherwise scan forward within ``[e0['ts'], e0['ts'] + merge_gap_seconds)``,
      stopping immediately if a pinned entry is reached.
    """
    entries = normalize_schedule_entries(entries_or_runs)
    if not entries:
        return []
    gap = max(0.0, float(merge_gap_seconds))
    tie = max(0.0, float(pin_tie_window))
    collapsed: List[dict] = []
    i = 0
    n = len(entries)
    while i < n:
        anchor = entries[i]
        anchor_ts = anchor['ts']
        group = [anchor]
        j = i + 1
        if not anchor['pin']:
            while j < n and (entries[j]['ts'] - anchor_ts) < gap:
                group.append(entries[j])
                if entries[j]['pin']:
                    j += 1
                    break
                j += 1
        else:
            while j < n and (
                entries[j]['ts'] == anchor_ts
                if tie <= 0.0
                else abs(entries[j]['ts'] - anchor_ts) < tie
            ):
                group.append(entries[j])
                j += 1
        collapsed.append({
            'ts': anchor_ts if anchor['pin'] else group[-1]['ts'],
            'reason': combine_schedule_reasons(*(e['reason'] for e in group)),
            'pin': any(e['pin'] for e in group),
        })
        i = j
    return collapsed


def select_merged_next_run(
    entries_or_runs: Sequence,
    merge_gap_seconds: float = ALT_SCHEDULE_MERGE_GAP_SECONDS,
) -> Tuple[float, int]:
    """Pick the next launch timestamp from sorted entries anchored at the earliest slot."""
    entries = normalize_schedule_entries(entries_or_runs)
    gap = max(0.0, float(merge_gap_seconds))
    anchor_entry = entries[0]
    anchor = anchor_entry['ts']
    if anchor_entry['pin']:
        return anchor, 1

    chosen = anchor
    merged_count = 1
    for entry in entries[1:]:
        ts = entry['ts']
        if (ts - anchor) < gap:
            chosen = ts
            merged_count += 1
            if entry['pin']:
                break
        else:
            break
    return chosen, merged_count


def merge_scheduled_entries(
    existing_entries: Sequence,
    new_entries: Sequence,
    now_epoch: float,
    merge_gap_seconds: float = 1.0,
) -> List[dict]:
    """Combine existing and newly-computed future schedule entries in ascending order."""
    now = float(now_epoch)
    gap = max(0.0, float(merge_gap_seconds))
    candidates: List[dict] = []
    for entry in normalize_schedule_entries(existing_entries):
        if entry['ts'] > now:
            candidates.append(entry)
    for entry in normalize_schedule_entries(new_entries):
        if entry['ts'] >= now:
            candidates.append(entry)

    candidates.sort(key=lambda e: (e['ts'], 0 if e['pin'] else 1))
    merged: List[dict] = []
    for entry in candidates:
        if merged and (entry['ts'] - merged[-1]['ts']) < gap:
            prev = merged[-1]
            keep_pin = bool(prev['pin'] or entry['pin'])
            chosen_reason = combine_schedule_reasons(prev['reason'], entry['reason'])
            if entry['pin'] and not prev['pin']:
                chosen_ts = entry['ts']
            elif prev['pin'] and not entry['pin']:
                chosen_ts = prev['ts']
            else:
                chosen_ts = entry['ts']
            merged[-1] = {'ts': chosen_ts, 'reason': chosen_reason, 'pin': keep_pin}
        else:
            merged.append(dict(entry))
    return merged


def extract_schedule_entries_from_data(
    data,
    *,
    include_run_at_fallback: bool = False,
) -> Optional[List[dict]]:
    """Extract normalized schedule entries from a parsed ``.next_run`` payload."""
    if not isinstance(data, dict):
        return None
    raw_entries = data.get('scheduled_entries')
    if isinstance(raw_entries, list):
        return normalize_schedule_entries(raw_entries)
    raw_runs = data.get('scheduled_runs')
    if isinstance(raw_runs, list):
        return normalize_schedule_entries(raw_runs)
    if include_run_at_fallback:
        run_at = data.get('run_at')
        if is_finite_number(run_at):
            return normalize_schedule_entries([float(run_at)])
    return None


def read_next_run_json_once(next_run_path: Optional[str]) -> Tuple[str, Optional[dict]]:
    """Read ``logs_alt/.next_run`` once; return ``(status, data)`` in ``{'missing', 'corrupt', 'ok'}``."""
    if not next_run_path:
        return 'missing', None
    try:
        if not os.path.isfile(next_run_path):
            return 'missing', None
    except OSError:
        return 'missing', None
    try:
        with open(next_run_path, 'r', encoding='utf-8') as f:
            return 'ok', json.load(f)
    except Exception:
        return 'corrupt', None


def load_scheduled_entries_and_gap(
    path: Optional[str],
    default_gap: float = ALT_SCHEDULE_MERGE_GAP_SECONDS,
    *,
    include_run_at_fallback: bool = True,
) -> Tuple[List[dict], float]:
    """Read ``logs_alt/.next_run`` once and return ``(normalized_entries, merge_gap_seconds)``."""
    gap = max(0.0, float(default_gap))
    status, data = read_next_run_json_once(path)
    if status != 'ok' or not isinstance(data, dict):
        return [], gap
    raw_gap = data.get('merge_gap_seconds')
    if is_finite_number(raw_gap):
        gap = max(0.0, float(raw_gap))
    entries = extract_schedule_entries_from_data(
        data, include_run_at_fallback=include_run_at_fallback
    )
    return (entries if entries is not None else []), gap


def write_schedule_queue(
    next_run_path: str,
    runs: Sequence,
    now_epoch: float,
    merge_gap_seconds: float = ALT_SCHEDULE_MERGE_GAP_SECONDS,
    *,
    remove_if_empty: bool = True,
    on_remove_error: Optional[Callable[[Exception], None]] = None,
) -> None:
    """Atomically write remaining scheduled entries/runs to ``next_run_path``, or remove if empty."""
    abs_path = os.path.abspath(next_run_path)
    entries = normalize_schedule_entries(runs)
    if not entries:
        if remove_if_empty:
            try:
                if os.path.exists(abs_path):
                    os.remove(abs_path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                if on_remove_error is not None:
                    on_remove_error(exc)
        return

    sorted_runs = [entry['ts'] for entry in entries]
    gap = max(0.0, float(merge_gap_seconds))
    next_ts, _ = select_merged_next_run(entries, merge_gap_seconds=gap)
    payload = {
        'delay_seconds': max(0.0, next_ts - float(now_epoch)),
        'run_at': next_ts,
        'merge_gap_seconds': gap,
        'scheduled_runs': sorted_runs,
        'scheduled_entries': entries,
        'scheduled_runs_human': [
            datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')
            for ts in sorted_runs
        ],
    }
    atomic_write_json(
        abs_path,
        payload,
        indent=2,
        ensure_ascii=False,
        prefix='.next_run_',
        suffix='.tmp',
    )


def is_vs_schedule_entry(entry: dict) -> bool:
    """Return True if a schedule entry is pinned or has a VS/DSB reason."""
    if not isinstance(entry, dict):
        return False
    if bool(entry.get('pin', False)):
        return True
    reason = str(entry.get('reason') or '')
    for part in reason.split(' + '):
        low = part.strip().lower()
        if (
            low == 'vs'
            or low.startswith('vs ')
            or low.startswith('vs_')
            or low == 'dsb'
            or low.startswith('dsb ')
            or low.startswith('dsb_')
        ):
            return True
    return False


def resolve_alt_paths_pure(cfg) -> dict:
    """Pure-stdlib alt runtime path resolver matching ``alt_main.resolve_alt_paths``."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_dir = getattr(cfg, 'BASE_DIR', repo_root)
    alt_log_dir = getattr(cfg, 'ALT_LOG_DIR', os.path.join(base_dir, 'logs_alt'))
    return {
        'base_dir': base_dir,
        'log_dir': alt_log_dir,
        'next_run_path': getattr(
            cfg, 'ALT_NEXT_RUN_PATH', os.path.join(alt_log_dir, ALT_NEXT_RUN_FILENAME)
        ),
        'stats_path': getattr(
            cfg, 'ALT_STATS_PATH', os.path.join(alt_log_dir, ALT_STATS_FILENAME)
        ),
        'settings_path': getattr(
            cfg, 'ALT_SETTINGS_PATH', os.path.join(alt_log_dir, ALT_SETTINGS_FILENAME)
        ),
        'vs_state_path': getattr(
            cfg, 'ALT_VS_STATE_PATH', os.path.join(alt_log_dir, 'vs_records_state.json')
        ),
        'dsb_output_dir': getattr(
            cfg, 'ALT_DSB_OUTPUT_DIR', os.path.join(base_dir, 'dsb_records')
        ),
        'dsb_state_path': getattr(
            cfg, 'ALT_DSB_STATE_PATH', os.path.join(alt_log_dir, 'dsb_records_state.json')
        ),
        'shield_state_path': getattr(
            cfg, 'ALT_SHIELD_STATE_PATH', os.path.join(alt_log_dir, 'shield_state.json')
        ),
        'supervisor_busy_path': getattr(
            cfg, 'ALT_SUPERVISOR_BUSY_PATH', os.path.join(alt_log_dir, '.supervisor_busy')
        ),
    }


def normalize_alt_feature_name(raw_feature: str) -> Optional[str]:
    """Normalize an alt toggle feature token ('vs', 'dsb', 'donate' + aliases)."""
    if raw_feature is None:
        return None
    return _ALT_FEATURE_ALIASES.get(str(raw_feature).strip().lower())


def normalize_alt_rmd_setting_name(raw_setting: str) -> Optional[str]:
    """Return 'rmd' if ``raw_setting`` refers to alt RMD donation attempts (accepts 'rdm' typo)."""
    if raw_setting is None:
        return None
    if str(raw_setting).strip().lower() in _ALT_RMD_SETTING_ALIASES:
        return 'rmd'
    return None


def load_alt_settings(settings_path: Optional[str]) -> dict:
    """Load persisted alt runtime settings from ``logs_alt/alt_settings.json``."""
    try:
        if not settings_path or not os.path.isfile(settings_path):
            return {}
        with open(settings_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_alt_settings(settings_path: str, data: dict) -> None:
    """Atomically persist alt runtime settings to ``logs_alt/alt_settings.json``."""
    atomic_write_json(
        os.path.abspath(settings_path),
        dict(data),
        indent=2,
        ensure_ascii=False,
        prefix='.alt_settings_',
        suffix='.tmp',
    )


def _extract_raw_account_vs_dict(acc: Optional[dict]) -> dict:
    if not isinstance(acc, dict):
        return {}
    raw: dict = {}
    if isinstance(acc.get('vs_records'), dict):
        raw.update(acc['vs_records'])
    tasks_cfg = acc.get('tasks')
    if isinstance(tasks_cfg, dict) and isinstance(tasks_cfg.get('vs_records'), dict):
        raw.update(tasks_cfg['vs_records'])
    return raw


def _extract_raw_account_dsb_dict(acc: Optional[dict]) -> dict:
    if not isinstance(acc, dict):
        return {}
    raw: dict = {}
    if isinstance(acc.get('dsb_records'), dict):
        raw.update(acc['dsb_records'])
    tasks_cfg = acc.get('tasks')
    if isinstance(tasks_cfg, dict) and isinstance(tasks_cfg.get('dsb_records'), dict):
        raw.update(tasks_cfg['dsb_records'])
    return raw


def _extract_raw_account_donate_dict(acc: Optional[dict]) -> dict:
    if not isinstance(acc, dict):
        return {}
    raw: dict = {}
    if isinstance(acc.get('donate'), dict):
        raw.update(acc['donate'])
    tasks_cfg = acc.get('tasks')
    if isinstance(tasks_cfg, dict) and isinstance(tasks_cfg.get('donate'), dict):
        raw.update(tasks_cfg['donate'])
    return raw


def normalize_alt_donate_config(raw_donate: Optional[dict]) -> dict:
    """Normalize alt Alliance Tech donation config into ``{'enabled': bool, 'rmd_count': int}``."""
    src = raw_donate if isinstance(raw_donate, dict) else {}
    raw_enabled = src.get('enabled', DEFAULT_ALT_DONATE_ENABLED)
    enabled = DEFAULT_ALT_DONATE_ENABLED if raw_enabled is None else bool(raw_enabled)

    raw_rmd = src.get('rmd_count')
    if raw_rmd is None and 'rdm_count' in src:
        raw_rmd = src.get('rdm_count')
    if raw_rmd is None:
        rmd_count = DEFAULT_ALT_DONATE_RMD_COUNT
    elif isinstance(raw_rmd, bool):
        rmd_count = DEFAULT_ALT_DONATE_RMD_COUNT if raw_rmd else 0
    else:
        try:
            rmd_count = int(raw_rmd)
        except (TypeError, ValueError):
            rmd_count = DEFAULT_ALT_DONATE_RMD_COUNT
    rmd_count = max(0, min(MAX_ALT_DONATE_RMD_COUNT, rmd_count))

    raw_interval = src.get('rmd_interval')
    if raw_interval is None and 'rdm_interval' in src:
        raw_interval = src.get('rdm_interval')
    if raw_interval is None or isinstance(raw_interval, bool):
        rmd_interval = DEFAULT_ALT_DONATE_RMD_INTERVAL
    else:
        try:
            rmd_interval = float(raw_interval)
        except (TypeError, ValueError):
            rmd_interval = DEFAULT_ALT_DONATE_RMD_INTERVAL
        if not is_finite_number(rmd_interval) or rmd_interval < 0.0:
            rmd_interval = DEFAULT_ALT_DONATE_RMD_INTERVAL
    rmd_interval = min(10.0, rmd_interval)
    return {
        'enabled': enabled,
        'rmd_count': rmd_count,
        'rmd_interval': rmd_interval,
    }


def resolve_alt_donate_rmd_count(
    raw_cfg_count: int,
    settings_data: Optional[dict] = None,
) -> Tuple[int, str]:
    """Resolve effective alt RMD donation attempt count (0 = do not donate rmd).

    Returns ``(count, source)`` where ``source`` is ``'telegram'`` when a
    persisted Telegram override is active, or ``'config'`` otherwise.
    """
    cfg_val = max(0, min(MAX_ALT_DONATE_RMD_COUNT, int(raw_cfg_count)))
    if isinstance(settings_data, dict):
        saved_val = settings_data.get(ALT_DONATE_RMD_SETTING_KEY)
        if isinstance(saved_val, int) and not isinstance(saved_val, bool):
            baseline = settings_data.get('config_baseline')
            if isinstance(baseline, dict):
                base_val = baseline.get(ALT_DONATE_RMD_SETTING_KEY)
                if isinstance(base_val, int) and not isinstance(base_val, bool):
                    if cfg_val != base_val:
                        return cfg_val, 'config'
            return max(0, min(MAX_ALT_DONATE_RMD_COUNT, saved_val)), 'telegram'
    return cfg_val, 'config'


def resolve_alt_feature_enabled(
    feature: str,
    raw_cfg_enabled: bool,
    settings_data: Optional[dict] = None,
) -> Tuple[bool, str]:
    """Resolve effective ``enabled`` flag for ``'vs'`` or ``'dsb'``.

    Returns ``(enabled, source)`` where ``source`` is ``'telegram'`` when a
    persisted Telegram setting is active, or ``'config'`` when ``config.py``
    is used (either no saved override or ``config.py`` changed since the last
    saved baseline).
    """
    norm = normalize_alt_feature_name(feature)
    if norm is None:
        raise ValueError(f'Unknown alt feature: {feature!r}')
    key = _ALT_FEATURE_KEY_MAP[norm]
    cfg_val = bool(raw_cfg_enabled)
    if isinstance(settings_data, dict):
        saved_val = settings_data.get(key)
        if isinstance(saved_val, bool):
            baseline = settings_data.get('config_baseline')
            if isinstance(baseline, dict) and isinstance(baseline.get(key), bool):
                if cfg_val != baseline[key]:
                    return cfg_val, 'config'
            return saved_val, 'telegram'
    return cfg_val, 'config'


def apply_alt_settings_to_account(
    acc: Optional[dict],
    settings_path: Optional[str] = None,
    settings_data: Optional[dict] = None,
) -> dict:
    """Return a shallow copy of ``acc`` with persisted VS/DSB/Donate overrides applied."""
    base = dict(acc) if isinstance(acc, dict) else {}
    data = settings_data if isinstance(settings_data, dict) else load_alt_settings(settings_path)

    raw_vs = _extract_raw_account_vs_dict(base)
    vs_enabled, _ = resolve_alt_feature_enabled('vs', bool(raw_vs.get('enabled', False)), data)
    vs_copy = dict(raw_vs)
    vs_copy['enabled'] = vs_enabled
    base['vs_records'] = vs_copy

    raw_dsb = _extract_raw_account_dsb_dict(base)
    dsb_enabled, _ = resolve_alt_feature_enabled('dsb', bool(raw_dsb.get('enabled', False)), data)
    dsb_copy = dict(raw_dsb)
    dsb_copy['enabled'] = dsb_enabled
    base['dsb_records'] = dsb_copy

    raw_donate = normalize_alt_donate_config(_extract_raw_account_donate_dict(base))
    donate_enabled, _ = resolve_alt_feature_enabled('donate', raw_donate['enabled'], data)
    donate_rmd_count, _ = resolve_alt_donate_rmd_count(raw_donate['rmd_count'], data)
    base['donate'] = {
        'enabled': donate_enabled,
        'rmd_count': donate_rmd_count,
        'rmd_interval': raw_donate['rmd_interval'],
    }
    return base


def reconcile_alt_settings_baseline(
    cfg=None,
    settings_path: Optional[str] = None,
) -> dict:
    """Clear stale Telegram overrides in ``alt_settings.json`` when ``config.py`` changed."""
    if cfg is None:
        import config as _cfg
        cfg = _cfg
    paths = resolve_alt_paths_pure(cfg)
    resolved_path = settings_path or paths['settings_path']
    data = load_alt_settings(resolved_path)
    if not data:
        return {}
    baseline = data.get('config_baseline')
    if not isinstance(baseline, dict):
        return data
    alt_accounts = _get_alt_accounts_raw(cfg)
    donate_cfgs = [
        normalize_alt_donate_config(_extract_raw_account_donate_dict(a)) for a in alt_accounts
    ]
    cfg_vals = {
        'vs_records_enabled': any(
            bool(_extract_raw_account_vs_dict(a).get('enabled', False)) for a in alt_accounts
        ),
        'dsb_records_enabled': any(
            bool(_extract_raw_account_dsb_dict(a).get('enabled', False)) for a in alt_accounts
        ),
        'donate_enabled': (
            any(d['enabled'] for d in donate_cfgs) if donate_cfgs else DEFAULT_ALT_DONATE_ENABLED
        ),
        ALT_DONATE_RMD_SETTING_KEY: (
            donate_cfgs[0]['rmd_count'] if donate_cfgs else DEFAULT_ALT_DONATE_RMD_COUNT
        ),
    }
    dirty = False
    new_data = dict(data)
    new_baseline = dict(baseline)
    for key, cfg_val in cfg_vals.items():
        base_val = new_baseline.get(key)
        if isinstance(cfg_val, bool):
            if isinstance(base_val, bool) and cfg_val != base_val:
                new_baseline[key] = cfg_val
                new_data.pop(key, None)
                dirty = True
        elif isinstance(cfg_val, int):
            if isinstance(base_val, int) and not isinstance(base_val, bool) and cfg_val != base_val:
                new_baseline[key] = cfg_val
                new_data.pop(key, None)
                dirty = True
    if dirty:
        new_data['config_baseline'] = new_baseline
        try:
            save_alt_settings(resolved_path, new_data)
        except OSError:
            pass
        return new_data
    return data


def _is_feature_reason_part(part: str, feature: str) -> bool:
    low = str(part or '').strip().lower()
    if feature == 'vs':
        return low == 'vs' or low.startswith('vs ') or low.startswith('vs_')
    if feature == 'dsb':
        return low == 'dsb' or low.startswith('dsb ') or low.startswith('dsb_')
    return False


def _is_pinned_reason_part(part: str) -> bool:
    low = str(part or '').strip().lower()
    return (
        _is_feature_reason_part(low, 'vs')
        or _is_feature_reason_part(low, 'dsb')
        or low == 'shield'
        or low.startswith('shield ')
        or low.startswith('shield_')
    )


def strip_feature_from_entries(entries: Sequence, feature: str) -> List[dict]:
    """Remove VS or DSB entries (or strip their tags from combined entries) cleanly."""
    norm = normalize_alt_feature_name(feature)
    if norm is None:
        return normalize_schedule_entries(entries)
    cleaned: List[dict] = []
    for entry in normalize_schedule_entries(entries):
        raw_parts = [p.strip() for p in str(entry.get('reason', '')).split(' + ') if p.strip()]
        if not any(_is_feature_reason_part(p, norm) for p in raw_parts):
            cleaned.append(dict(entry))
            continue
        remaining_parts = [p for p in raw_parts if not _is_feature_reason_part(p, norm)]
        if not remaining_parts:
            continue
        new_entry = dict(entry)
        new_entry['reason'] = combine_schedule_reasons(*remaining_parts)
        new_entry['pin'] = any(_is_pinned_reason_part(p) for p in remaining_parts)
        cleaned.append(new_entry)
    return cleaned


def _get_alt_accounts_raw(cfg) -> List[dict]:
    accounts = getattr(cfg, 'ACCOUNTS', None) or ()
    return [
        acc
        for acc in accounts
        if isinstance(acc, dict) and str(acc.get('mode', 'main')).strip().lower() == 'alt'
    ]


def alt_game_day_key(ts_epoch: Optional[float] = None) -> str:
    """Return the game-day key (11:00–10:59 JST) matching ``core.engine.Stats``."""
    ep = time.time() if ts_epoch is None else float(ts_epoch)
    dt = datetime.fromtimestamp(ep, tz=JST)
    if dt.hour < ALT_STATS_DAILY_RESET_HOUR:
        return (dt.date() - timedelta(days=1)).isoformat()
    return dt.date().isoformat()


def load_alt_stats_file(stats_path: Optional[str]) -> Optional[dict]:
    try:
        if not stats_path or not os.path.isfile(stats_path):
            return None
        with open(stats_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _safe_nonneg_int(val, default: int = 0) -> int:
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return default


def _safe_opt_int(val) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _format_alt_stats_crystal_boss_line(cb: Optional[dict], current_day_key: str) -> str:
    if not isinstance(cb, dict) or str(cb.get('day_key') or '') != current_day_key:
        return 'Crystal Boss: none'
    used = _safe_opt_int(cb.get('used'))
    total = _safe_opt_int(cb.get('total'))
    remaining = _safe_opt_int(cb.get('remaining'))
    attacks = _safe_nonneg_int(cb.get('attacks', 0))
    chest_tapped = bool(cb.get('chest_tapped', False))
    status = str(cb.get('status') or '').strip()

    extra_parts = []
    if chest_tapped:
        extra_parts.append('chest tapped')
    if status and status not in ('completed', 'no_attacks_left'):
        extra_parts.append(status)
    suffix = f" ({', '.join(extra_parts)})" if extra_parts else ''

    if used is not None and total is not None:
        return f"Crystal Boss: {used}/{total}{suffix}"
    if remaining is not None:
        return f"Crystal Boss: {attacks} attacks, {remaining} remaining{suffix}"
    if status:
        chest_s = ' (chest tapped)' if chest_tapped else ''
        return f"Crystal Boss: {status}{chest_s}"
    return 'Crystal Boss: none'


def _format_alt_stats_last_vs_line(last_vs: Optional[dict]) -> str:
    if not isinstance(last_vs, dict):
        return 'Last VS Record: none'
    at_str = str(last_vs.get('at') or '').strip()
    if not at_str:
        return 'Last VS Record: none'
    status = str(last_vs.get('status') or '').strip()
    slot = str(last_vs.get('slot') or '').strip()
    ok = bool(last_vs.get('ok', False))
    if not ok:
        outcome_s = 'FAILED'
    elif status == 'cutoff_partial':
        outcome_s = 'OK (partial)'
    elif status in ('yielded_before_upload', 'yielded_during_upload'):
        outcome_s = 'OK (yielded)'
    else:
        outcome_s = 'OK'
    detail = f"{outcome_s} — {slot}" if slot else outcome_s
    return f"Last VS Record: {at_str} ({detail})"


def _format_alt_stats_last_dsb_line(last_dsb: Optional[dict]) -> Optional[str]:
    if not isinstance(last_dsb, dict):
        return None
    at_str = str(last_dsb.get('at') or '').strip()
    if not at_str:
        return None
    status = str(last_dsb.get('status') or '').strip()
    slot = str(last_dsb.get('slot') or '').strip()
    ok = bool(last_dsb.get('ok', False))
    if not ok:
        outcome_s = 'FAILED'
    elif status == 'not_implemented':
        outcome_s = 'SKIPPED (pending templates)'
    else:
        outcome_s = 'OK'
    detail = f"{outcome_s} — {slot}" if slot else outcome_s
    return f"Last DSB Record: {at_str} ({detail})"


def format_alt_stats_report_pure(
    cfg=None,
    now_epoch: Optional[float] = None,
    stats_path: Optional[str] = None,
    next_run_path: Optional[str] = None,
    user_id: Optional[str] = None,
) -> str:
    """Pure-stdlib AltBot stats + next schedule formatter for Telegram ``/stats alt``."""
    if cfg is None:
        import config as _cfg
        cfg = _cfg
    paths = resolve_alt_paths_pure(cfg)
    resolved_stats_path = stats_path or paths['stats_path']
    resolved_next_run_path = next_run_path or paths['next_run_path']

    stats_data = load_alt_stats_file(resolved_stats_path)

    resolved_uid = str(user_id or '').strip()
    if not resolved_uid:
        try:
            alt_accounts = _get_alt_accounts_raw(cfg)
            if alt_accounts:
                resolved_uid = str(alt_accounts[0].get('user_id') or '').strip()
        except Exception:
            resolved_uid = ''
    if not resolved_uid and stats_data:
        resolved_uid = str(stats_data.get('user_id') or '').strip()
    if not resolved_uid:
        resolved_uid = 'alt'

    now = time.time() if now_epoch is None else float(now_epoch)
    current_day_key = alt_game_day_key(now)

    if stats_data is not None:
        same_day = str(stats_data.get('today_key') or '') == current_day_key
        total_cycles = _safe_nonneg_int(stats_data.get('total_cycles', 0))
        today_cycles = _safe_nonneg_int(stats_data.get('today_cycles', 0)) if same_day else 0
        total_tech_donated = _safe_nonneg_int(stats_data.get('total_tech_donated', 0))
        today_tech_donated = (
            _safe_nonneg_int(stats_data.get('today_tech_donated', 0)) if same_day else 0
        )
        total_tech_rmd = _safe_nonneg_int(stats_data.get('total_tech_rmd_donated', 0))
        today_tech_rmd = (
            _safe_nonneg_int(stats_data.get('today_tech_rmd_donated', 0)) if same_day else 0
        )
        last_cycle_at = str(stats_data.get('last_cycle_at') or '').strip()
        last_outcome = str(stats_data.get('last_outcome') or '').strip()
        if last_cycle_at:
            last_cycle_line = f"Last Cycle: {last_cycle_at} ({last_outcome or 'OK'})"
        else:
            last_cycle_line = 'Last Cycle: none'
        cb_line = _format_alt_stats_crystal_boss_line(
            stats_data.get('crystal_boss'), current_day_key
        )
        vs_line = _format_alt_stats_last_vs_line(stats_data.get('last_vs'))
        dsb_line = _format_alt_stats_last_dsb_line(stats_data.get('last_dsb'))
        last_shield_data = stats_data.get('last_shield')
        shield_line = None
        if isinstance(last_shield_data, dict) and str(last_shield_data.get('at') or '').strip():
            sh_at = str(last_shield_data.get('at')).strip()
            sh_ok = bool(last_shield_data.get('ok', False))
            sh_status = str(last_shield_data.get('status') or '').strip().lower()
            sh_dur = _safe_opt_int(last_shield_data.get('duration_hours')) or 24
            if not sh_ok:
                sh_out = 'FAILED'
            elif sh_status == 'kept_existing' or last_shield_data.get('kept_existing'):
                sh_out = 'OK (active shield kept)'
            else:
                sh_out = f"OK ({sh_dur}h)"
            shield_line = f"Last Shield: {sh_at} ({sh_out})"
    else:
        today_cycles = 0
        total_cycles = 0
        today_tech_donated = 0
        total_tech_donated = 0
        today_tech_rmd = 0
        total_tech_rmd = 0
        last_cycle_line = 'Last Cycle: none'
        cb_line = 'Crystal Boss: none'
        vs_line = 'Last VS Record: none'
        dsb_line = None
        shield_line = None

    lines = [
        f"📊 Alt Stats ({resolved_uid})",
        f"Cycles (Today, 11:00–10:59): {today_cycles}",
        f"Cycles (Total): {total_cycles}",
        last_cycle_line,
        (
            f"Alliance Tech Donations: normal {today_tech_donated} (total {total_tech_donated})"
            f" | rmd {today_tech_rmd} (total {total_tech_rmd})"
        ),
        cb_line,
        vs_line,
    ]
    if dsb_line:
        lines.append(dsb_line)
    if shield_line:
        lines.append(shield_line)
    lines.extend([
        '',
        '📅 Next Schedule:',
    ])

    raw_entries, merge_gap_s = load_scheduled_entries_and_gap(resolved_next_run_path)
    future_entries = [e for e in raw_entries if float(e['ts']) > now]

    merged_entries = (
        collapse_merged_entries(future_entries, merge_gap_seconds=merge_gap_s, pin_tie_window=0.0)
        if future_entries
        else []
    )

    if not merged_entries:
        lines.append('• Next run: none scheduled')
    else:
        first = merged_entries[0]
        first_dt = datetime.fromtimestamp(float(first['ts']), tz=JST)
        first_dur = format_alt_duration(float(first['ts']) - now)
        first_reason = str(first.get('reason') or '').strip() or 'Scheduled'
        lines.append(
            f"• Next run: {first_dt.strftime('%Y-%m-%d %H:%M:%S')} (in {first_dur}) — {first_reason}"
        )
        remaining = merged_entries[1:]
        if remaining:
            lines.append(f"• Upcoming queue ({len(remaining)}):")
            for idx, entry in enumerate(remaining[:5], start=1):
                entry_dt = datetime.fromtimestamp(float(entry['ts']), tz=JST)
                entry_reason = str(entry.get('reason') or '').strip() or 'Scheduled'
                lines.append(f"  {idx}. {entry_dt.strftime('%m-%d %H:%M:%S')} — {entry_reason}")
            if len(remaining) > 5:
                lines.append(f"  ... and {len(remaining) - 5} more")

    return '\n'.join(lines)


def _safe_int_weekdays(raw) -> List[int]:
    if not isinstance(raw, (list, tuple, set)):
        return []
    out: List[int] = []
    for w in raw:
        if isinstance(w, bool):
            continue
        try:
            iv = int(w)
        except (TypeError, ValueError):
            continue
        if 1 <= iv <= 7 and iv not in out:
            out.append(iv)
    return out


def _compute_next_vs_entries_pure(
    now_jst: datetime,
    raw_vs_cfg: Optional[dict],
    vs_state_path: Optional[str],
    horizon_hours: float = 28.0,
) -> List[dict]:
    """Pure-stdlib VS schedule predictor for ``skip_next_alt_cycle_pure`` fallback."""
    if not isinstance(raw_vs_cfg, dict) or not raw_vs_cfg.get('enabled', False):
        return []
    sched = {}
    for k, v in _DEFAULT_VS_SCHEDULE.items():
        sched[k] = dict(v)
    user_sched = raw_vs_cfg.get('schedule')
    if isinstance(user_sched, dict):
        for k, v in user_sched.items():
            if isinstance(v, dict):
                base = dict(sched.get(k, {}))
                base.update(v)
                sched[k] = base

    completed = {}
    if vs_state_path and os.path.isfile(vs_state_path):
        try:
            with open(vs_state_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get('completed_slots'), dict):
                completed = data['completed_slots']
        except Exception:
            completed = {}

    jst = to_jst(now_jst)
    base_date = jst.date()
    horizon_end = jst + timedelta(hours=max(1.0, float(horizon_hours)))
    entries: List[dict] = []
    for day_offset in range(-1, 4):
        d = base_date + timedelta(days=day_offset)
        iso_wd = d.isoweekday()
        for slot_name, slot_cfg in sched.items():
            wds = _safe_int_weekdays(slot_cfg.get('weekdays', []))
            if iso_wd not in wds:
                continue
            try:
                start_t = _parse_hhmmss(slot_cfg.get('time', '12:00'))
            except ValueError:
                start_t = dt_time(12, 0, 0)
            start_dt = datetime.combine(d, start_t, tzinfo=JST)
            slot_key = f'{slot_name}:{d.isoformat()}'
            if slot_key in completed:
                continue
            if jst < start_dt <= horizon_end:
                entries.append({
                    'ts': start_dt.timestamp(),
                    'reason': f'VS {slot_name}',
                    'pin': True,
                })
    entries.sort(key=lambda e: (e['ts'], e['reason']))
    return entries


def _compute_next_dsb_entries_pure(
    now_jst: datetime,
    raw_dsb_cfg: Optional[dict],
    dsb_state_path: Optional[str],
    horizon_hours: float = 28.0,
) -> List[dict]:
    """Pure-stdlib DSB schedule predictor for ``skip_next_alt_cycle_pure`` fallback."""
    if not isinstance(raw_dsb_cfg, dict) or not raw_dsb_cfg.get('enabled', False):
        return []
    sched = {}
    for k, v in _DEFAULT_DSB_SCHEDULE.items():
        sched[k] = dict(v)
    user_sched = raw_dsb_cfg.get('schedule')
    if isinstance(user_sched, dict):
        for k, v in user_sched.items():
            if isinstance(v, dict):
                base = dict(sched.get(k, {}))
                base.update(v)
                sched[k] = base

    completed = {}
    if dsb_state_path and os.path.isfile(dsb_state_path):
        try:
            with open(dsb_state_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get('completed_slots'), dict):
                completed = data['completed_slots']
        except Exception:
            completed = {}

    jst = to_jst(now_jst)
    base_date = jst.date()
    horizon_end = jst + timedelta(hours=max(1.0, float(horizon_hours)))
    entries: List[dict] = []
    for day_offset in range(-1, 4):
        d = base_date + timedelta(days=day_offset)
        iso_wd = d.isoweekday()
        week_monday = (d - timedelta(days=iso_wd - 1)).isoformat()
        for slot_name, slot_cfg in sched.items():
            default_enabled = False if slot_name == 'signup' else True
            if not bool(slot_cfg.get('enabled', default_enabled)):
                continue
            wds = _safe_int_weekdays(slot_cfg.get('weekdays', []))
            if not wds or iso_wd not in wds:
                continue
            try:
                start_t = _parse_hhmmss(slot_cfg.get('time', '12:00'))
            except ValueError:
                start_t = dt_time(12, 0, 0)
            start_dt = datetime.combine(d, start_t, tzinfo=JST)
            slot_key = f'{slot_name}:{d.isoformat()}'
            if slot_key in completed:
                continue
            once_per = str(slot_cfg.get('once_per', 'week') or 'week').strip().lower()
            if once_per != 'day':
                week_done = False
                for c_key, c_entry in completed.items():
                    if not isinstance(c_entry, dict):
                        continue
                    e_name = str(c_entry.get('slot_name') or str(c_key).split(':', 1)[0]).strip()
                    e_week = str(c_entry.get('week') or '').strip()
                    if e_name == str(slot_name) and e_week == week_monday:
                        week_done = True
                        break
                if week_done:
                    continue
            if jst < start_dt <= horizon_end:
                entries.append({
                    'ts': start_dt.timestamp(),
                    'reason': f'DSB {slot_name}',
                    'pin': True,
                })
    entries.sort(key=lambda e: (e['ts'], e['reason']))
    return entries


def skip_next_alt_cycle_pure(
    cfg=None,
    now_epoch: Optional[float] = None,
    next_run_path: Optional[str] = None,
    *,
    vs_entries_fn=None,
    shield_entries_fn=None,
    dsb_entries_fn=None,
) -> dict:
    """Pure-stdlib implementation of Telegram ``/skip_alt_cycle`` (never imports ``alt_main``)."""
    if cfg is None:
        import config as _cfg
        cfg = _cfg
    paths = resolve_alt_paths_pure(cfg)
    resolved_next_run_path = next_run_path or paths['next_run_path']
    now = time.time() if now_epoch is None else float(now_epoch)

    raw_entries, merge_gap_s = load_scheduled_entries_and_gap(resolved_next_run_path)
    future_entries = [e for e in raw_entries if float(e['ts']) > now]

    merged_entries = (
        collapse_merged_entries(future_entries, merge_gap_seconds=merge_gap_s, pin_tie_window=0.0)
        if future_entries
        else []
    )
    if not merged_entries:
        return {
            'status': 'empty',
            'skipped': None,
            'next_entry': None,
            'remaining_count': 0,
            'message': (
                '⚠️ /skip_alt_cycle ignored — no upcoming scheduled alt cycle found in '
                'logs_alt/.next_run (alt_main.py may be running now or unscheduled).'
            ),
        }

    first = merged_entries[0]
    first_ts = float(first['ts'])
    first_dt = datetime.fromtimestamp(first_ts, tz=JST)
    first_dur = format_duration_human(max(0.0, first_ts - now))
    first_reason = str(first.get('reason') or '').strip() or 'Scheduled'

    if is_vs_schedule_entry(first):
        is_vs_reason = any(
            part.strip().lower() == 'vs'
            or part.strip().lower().startswith('vs ')
            or part.strip().lower().startswith('vs_')
            for part in first_reason.split(' + ')
        )
        is_dsb_reason = any(
            part.strip().lower() == 'dsb'
            or part.strip().lower().startswith('dsb ')
            or part.strip().lower().startswith('dsb_')
            for part in first_reason.split(' + ')
        )
        if is_vs_reason:
            slot_kind_label = 'VS slot'
        elif is_dsb_reason:
            slot_kind_label = 'DSB slot'
        else:
            slot_kind_label = 'pinned slot'
        return {
            'status': 'blocked_vs',
            'skipped': first,
            'next_entry': first,
            'remaining_count': len(merged_entries),
            'message': (
                f"⏭️ /skip_alt_cycle ignored — next slot is a {slot_kind_label} "
                f"({first_dt.strftime('%Y-%m-%d %H:%M:%S')}, in {first_dur} — {first_reason}). "
                f"Schedule unchanged."
            ),
        }

    remaining = list(merged_entries[1:])
    if not remaining:
        alt_accounts = _get_alt_accounts_raw(cfg)
        settings_data = load_alt_settings(paths['settings_path'])
        interval_vals = []
        vs_entries: List[dict] = []
        dsb_entries: List[dict] = []
        shield_entries: List[dict] = []
        shield_state_store = ShieldStateStore(paths['shield_state_path'])
        now_jst = datetime.fromtimestamp(now, tz=JST)
        for raw_acc in alt_accounts:
            acc = apply_alt_settings_to_account(raw_acc, settings_data=settings_data)
            raw_iv = acc.get('interval_hours', DEFAULT_ALT_INTERVAL_HOURS)
            if is_finite_number(raw_iv) and float(raw_iv) > 0:
                interval_vals.append(float(raw_iv) * 3600.0)
            if callable(vs_entries_fn):
                vs_entries.extend(vs_entries_fn(now_jst, acc, paths))
            else:
                vs_entries.extend(
                    _compute_next_vs_entries_pure(
                        now_jst, acc.get('vs_records'), paths['vs_state_path']
                    )
                )
            if callable(dsb_entries_fn):
                dsb_entries.extend(dsb_entries_fn(now_jst, acc, paths))
            else:
                dsb_entries.extend(
                    _compute_next_dsb_entries_pure(
                        now_jst, acc.get('dsb_records'), paths['dsb_state_path']
                    )
                )
            sh_cfg = extract_account_shield_config(acc)
            if callable(shield_entries_fn):
                shield_entries.extend(shield_entries_fn(now_jst, sh_cfg, shield_state_store))
            else:
                shield_entries.extend(
                    compute_next_shield_entries(
                        now_jst, sh_cfg, state_store=shield_state_store
                    )
                )
        interval_s = min(interval_vals) if interval_vals else (DEFAULT_ALT_INTERVAL_HOURS * 3600.0)
        fallback_entry = {
            'ts': first_ts + interval_s,
            'reason': 'Cycle',
            'pin': False,
        }
        synthesized = merge_scheduled_entries(
            [],
            [fallback_entry] + vs_entries + dsb_entries + shield_entries,
            now_epoch=now,
            merge_gap_seconds=1.0,
        )
        remaining = collapse_merged_entries(
            synthesized,
            merge_gap_seconds=merge_gap_s,
            pin_tie_window=0.0,
        )

    remaining_runs = [float(e['ts']) for e in remaining]
    next_entry = remaining[0]
    next_ts = float(next_entry['ts'])
    payload = {
        'delay_seconds': max(0.0, next_ts - now),
        'run_at': next_ts,
        'merge_gap_seconds': merge_gap_s,
        'scheduled_runs': remaining_runs,
        'scheduled_entries': remaining,
        'scheduled_runs_human': [
            datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')
            for ts in remaining_runs
        ],
    }
    atomic_write_json(
        os.path.abspath(resolved_next_run_path),
        payload,
        indent=2,
        ensure_ascii=False,
        prefix='.next_run_',
        suffix='.tmp',
    )

    next_dt = datetime.fromtimestamp(next_ts, tz=JST)
    next_dur = format_duration_human(max(0.0, next_ts - now))
    next_reason = str(next_entry.get('reason') or '').strip() or 'Scheduled'
    return {
        'status': 'skipped',
        'skipped': first,
        'next_entry': next_entry,
        'remaining_count': len(remaining),
        'message': (
            f"⏭️ Skipped next alt cycle: {first_dt.strftime('%Y-%m-%d %H:%M:%S')} ({first_reason})\n"
            f"📅 New next run: {next_dt.strftime('%Y-%m-%d %H:%M:%S')} (in {next_dur}) — {next_reason}"
        ),
    }


def _format_weekdays_short(weekdays) -> str:
    days: List[int] = []
    for raw in weekdays or ():
        if isinstance(raw, bool):
            continue
        try:
            wd = int(raw)
        except (TypeError, ValueError):
            continue
        if 1 <= wd <= 7 and wd not in days:
            days.append(wd)
    days.sort()
    if not days:
        return 'none'
    if len(days) == 7:
        return 'Daily'
    # Collapse contiguous runs of length >= 3 (e.g. [2,3,4,5,6] -> 'Tue-Sat')
    parts: List[str] = []
    i = 0
    while i < len(days):
        j = i
        while j + 1 < len(days) and days[j + 1] == days[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append(f"{_WEEKDAY_SHORT[days[i]]}-{_WEEKDAY_SHORT[days[j]]}")
        else:
            for k in range(i, j + 1):
                parts.append(_WEEKDAY_SHORT[days[k]])
        i = j + 1
    return ','.join(parts)


def _format_compact_number(val: float) -> str:
    num = float(val)
    if num >= 1_000_000:
        scaled = num / 1_000_000.0
        return f"{scaled:.2f}".rstrip('0').rstrip('.') + 'M'
    if num >= 1_000:
        scaled = num / 1_000.0
        return f"{scaled:.2f}".rstrip('0').rstrip('.') + 'K'
    return str(int(round(num)))


def _format_hours_value(hours: float) -> str:
    h = float(hours)
    if abs(h - round(h)) < 1e-6:
        return f"{int(round(h))}h"
    return f"{h:.2f}".rstrip('0').rstrip('.') + 'h'


def _resolve_alt_merge_gap_seconds(alt_accounts: Sequence[dict]) -> float:
    vals = []
    for acc in alt_accounts or ():
        if isinstance(acc, dict):
            raw = acc.get('schedule_merge_minutes')
            if is_finite_number(raw):
                vals.append(max(0.0, float(raw) * 60.0))
    return min(vals) if vals else ALT_SCHEDULE_MERGE_GAP_SECONDS


def _resolve_alt_interval_seconds(alt_accounts: Sequence[dict]) -> float:
    vals = []
    for acc in alt_accounts or ():
        if isinstance(acc, dict):
            raw = acc.get('interval_hours')
            if is_finite_number(raw) and float(raw) > 0:
                vals.append(float(raw) * 3600.0)
    return min(vals) if vals else (DEFAULT_ALT_INTERVAL_HOURS * 3600.0)


def format_alt_status_report_pure(
    cfg=None,
    now_epoch: Optional[float] = None,
    next_run_path: Optional[str] = None,
    settings_path: Optional[str] = None,
) -> str:
    """Pure-stdlib AltBot detailed settings & schedule formatter for Telegram ``/status alt``."""
    if cfg is None:
        import config as _cfg
        cfg = _cfg
    paths = resolve_alt_paths_pure(cfg)
    resolved_next_run_path = next_run_path or paths['next_run_path']
    resolved_settings_path = settings_path or paths['settings_path']

    alt_accounts = _get_alt_accounts_raw(cfg)
    if not alt_accounts:
        return '⚠️ No alt account configured in config.py.'

    settings_data = load_alt_settings(resolved_settings_path)
    now = time.time() if now_epoch is None else float(now_epoch)

    lines: List[str] = []
    for idx, raw_acc in enumerate(alt_accounts):
        if idx > 0:
            lines.append('')
        uid = str(raw_acc.get('user_id') or f'alt{idx + 1}').strip() or f'alt{idx + 1}'
        driver_kind = str(raw_acc.get('driver') or 'mumu').strip().lower()
        if driver_kind == 'mumu':
            sim_idx = raw_acc.get('simulator_index', 2)
            driver_str = f"mumu (#{sim_idx})"
        else:
            dev_id = str(raw_acc.get('device_id') or '').strip() or '?'
            driver_str = f"{driver_kind} ({dev_id})"

        raw_iv = raw_acc.get('interval_hours', DEFAULT_ALT_INTERVAL_HOURS)
        iv_h = float(raw_iv) if is_finite_number(raw_iv) and float(raw_iv) > 0 else DEFAULT_ALT_INTERVAL_HOURS
        raw_merge = raw_acc.get('schedule_merge_minutes', ALT_SCHEDULE_MERGE_GAP_SECONDS / 60.0)
        merge_m = int(round(float(raw_merge))) if is_finite_number(raw_merge) else int(round(ALT_SCHEDULE_MERGE_GAP_SECONDS / 60.0))

        # Gather preference (tasks.gather overrides gather_preference, matching alt_main.resolve_alt_account)
        gp: dict = {}
        if isinstance(raw_acc.get('gather_preference'), dict):
            gp.update(raw_acc['gather_preference'])
        tasks_cfg = raw_acc.get('tasks')
        if isinstance(tasks_cfg, dict) and isinstance(tasks_cfg.get('gather'), dict):
            if has_gather_level_config(tasks_cfg['gather']):
                for _k in GATHER_LEVEL_CONFIG_KEYS:
                    gp.pop(_k, None)
            gp.update(tasks_cfg['gather'])
        squads = gp.get('squads', [2, 3])
        levels = extract_gather_levels(gp, default=DEFAULT_GATHER_LEVELS)
        levels_str = format_gather_level_range(levels) or 'none'
        pause_sat = bool(gp.get('pause_sat', False))
        gold_pos = raw_acc.get('gold_mine_pos')
        if gold_pos is None:
            gold_pos = raw_acc.get('gold_mine_fallback_pos')
        purple_pos = raw_acc.get('purple_mine_pos')
        relocate_target = str(raw_acc.get('relocate_notify_target') or '').strip()

        lines.append(f"⚙️ Alt Settings ({uid})")
        lines.append(f"• Driver: {driver_str} | Interval: {_format_hours_value(iv_h)} | Merge gap: {merge_m}m")
        lines.append(
            f"• Gather: squads {list(squads)} | levels {levels_str} | pause_sat: {'ON' if pause_sat else 'OFF'}"
        )
        mine_parts = []
        if gold_pos is not None:
            mine_parts.append(f"gold {tuple(gold_pos)}")
        if purple_pos is not None:
            mine_parts.append(f"purple {tuple(purple_pos)}")
        if mine_parts:
            lines.append(f"• Mines: {' | '.join(mine_parts)}")
        if relocate_target:
            lines.append(f"• Relocate notify: {relocate_target}")

        # Alliance Tech Donate
        raw_donate = normalize_alt_donate_config(_extract_raw_account_donate_dict(raw_acc))
        donate_cfg_enabled = raw_donate['enabled']
        donate_enabled, donate_src = resolve_alt_feature_enabled(
            'donate', donate_cfg_enabled, settings_data
        )
        donate_src_tag = (
            ' (override)'
            if (donate_src == 'telegram' and donate_enabled != donate_cfg_enabled)
            else ''
        )
        rmd_cfg_count = raw_donate['rmd_count']
        rmd_count, rmd_src = resolve_alt_donate_rmd_count(rmd_cfg_count, settings_data)
        rmd_src_tag = (
            ' (override)'
            if (rmd_src == 'telegram' and rmd_count != rmd_cfg_count)
            else ''
        )
        rmd_label = 'OFF (0)' if rmd_count == 0 else str(rmd_count)
        lines.append(
            f"• Alliance Tech Donate: {'ON' if donate_enabled else 'OFF'}{donate_src_tag} | "
            f"rmd: {rmd_label}{rmd_src_tag}"
        )

        # Auto Shield
        sh_cfg = extract_account_shield_config(raw_acc)
        sh_enabled = bool(sh_cfg.get('enabled', False))
        sh_wds = _format_weekdays_short(sh_cfg.get('weekdays', [6]))
        sh_time = str(sh_cfg.get('time') or '11:04')
        sh_pre = int(sh_cfg.get('pre_wait_minutes', 5))
        sh_prio = '→'.join(f"{int(h)}h" for h in (sh_cfg.get('priority') or [24, 12, 8]))
        sh_diamond = 'ON' if sh_cfg.get('allow_diamond_buy', False) else 'OFF'
        sh_overwrite = 'ON' if sh_cfg.get('overwrite_active', True) else 'OFF'
        lines.append('')
        lines.append(f"🛡️ Auto Shield: {'ON' if sh_enabled else 'OFF'}")
        lines.append(f"• Schedule: {sh_wds} {sh_time} JST (pre-wait {sh_pre}m)")
        lines.append(f"• Priority: {sh_prio} | diamond_buy: {sh_diamond} | overwrite: {sh_overwrite}")

        # VS Records
        raw_vs = _extract_raw_account_vs_dict(raw_acc)
        vs_cfg_enabled = bool(raw_vs.get('enabled', False))
        vs_enabled, vs_source = resolve_alt_feature_enabled('vs', vs_cfg_enabled, settings_data)
        vs_src_tag = ' (override)' if (vs_source == 'telegram' and vs_enabled != vs_cfg_enabled) else ''
        vs_chat = str(raw_vs.get('chat_name') or 'VS Records')
        vs_daily_max = _format_compact_number(raw_vs.get('alliance_score_max', 7_200_000))
        vs_weekly_top = int(raw_vs.get('weekly_top_rank', 30))
        vs_contrib_top = int(raw_vs.get('contribute_top_rank', 30))
        vs_contrib_min = _format_compact_number(raw_vs.get('contribute_score_min', 40_000))
        vs_guard = int(raw_vs.get('guard_minutes', 15))
        vs_pre = int(raw_vs.get('pre_wait_minutes', 5))
        vs_sched = {}
        for k, v in _DEFAULT_VS_SCHEDULE.items():
            vs_sched[k] = dict(v)
        if isinstance(raw_vs.get('schedule'), dict):
            for k, v in raw_vs['schedule'].items():
                if isinstance(v, dict):
                    merged_slot = dict(vs_sched.get(k, {}))
                    merged_slot.update(v)
                    vs_sched[k] = merged_slot
        vs_slot_parts = [
            f"{sname} ({_format_weekdays_short(scfg.get('weekdays'))} {scfg.get('time', '12:00')})"
            for sname, scfg in vs_sched.items()
        ]
        lines.append('')
        lines.append(f"📊 VS Records: {'ON' if vs_enabled else 'OFF'}{vs_src_tag}")
        lines.append(
            f"• Chat: {vs_chat} | daily <= {vs_daily_max} | weekly Top {vs_weekly_top} | "
            f"contrib Top {vs_contrib_top} / <{vs_contrib_min}"
        )
        lines.append(f"• Timing: guard {vs_guard}m | pre-wait {vs_pre}m")
        lines.append(f"• Schedule: {', '.join(vs_slot_parts)}")

        # DSB Records
        raw_dsb = _extract_raw_account_dsb_dict(raw_acc)
        dsb_cfg_enabled = bool(raw_dsb.get('enabled', False))
        dsb_enabled, dsb_source = resolve_alt_feature_enabled('dsb', dsb_cfg_enabled, settings_data)
        dsb_src_tag = ' (override)' if (dsb_source == 'telegram' and dsb_enabled != dsb_cfg_enabled) else ''
        dsb_guard = int(raw_dsb.get('guard_minutes', 15))
        dsb_pre = int(raw_dsb.get('pre_wait_minutes', 5))
        dsb_lb = float(raw_dsb.get('mail_lookback_hours', 4.0))
        dsb_la = float(raw_dsb.get('mail_lookahead_hours', 24.0))
        raw_age = raw_dsb.get('max_age_days', 90)
        try:
            parsed_age = None if raw_age is None else float(raw_age)
        except (TypeError, ValueError):
            parsed_age = 90.0
        retain_str = 'forever' if (parsed_age is None or parsed_age <= 0) else f"{int(round(parsed_age))}d"
        dsb_sched = {}
        for k, v in _DEFAULT_DSB_SCHEDULE.items():
            dsb_sched[k] = dict(v)
        if isinstance(raw_dsb.get('schedule'), dict):
            for k, v in raw_dsb['schedule'].items():
                if isinstance(v, dict):
                    merged_slot = dict(dsb_sched.get(k, {}))
                    if 'team' in v and 'teams' not in v:
                        merged_slot.pop('teams', None)
                    merged_slot.update(v)
                    dsb_sched[k] = merged_slot
        dsb_slot_parts = []
        signup_enabled = False
        for sname, scfg in dsb_sched.items():
            default_enabled = False if sname == 'signup' else True
            if not bool(scfg.get('enabled', default_enabled)):
                continue
            if sname == 'signup':
                signup_enabled = True
            raw_teams = scfg.get('teams')
            if isinstance(raw_teams, (list, tuple)) and raw_teams:
                teams_s = '/'.join(str(t).strip().upper() for t in raw_teams if str(t).strip())
            elif scfg.get('team'):
                teams_s = str(scfg.get('team')).strip().upper()
            else:
                teams_s = ''
            team_tag = f" {teams_s}" if teams_s else ''
            dsb_slot_parts.append(
                f"{sname} ({_format_weekdays_short(scfg.get('weekdays'))} {scfg.get('time', '12:00')}{team_tag})"
            )
        lines.append('')
        lines.append(f"🏜️ DSB Records: {'ON' if dsb_enabled else 'OFF'}{dsb_src_tag}")
        lines.append(
            f"• Timing: guard {dsb_guard}m | pre-wait {dsb_pre}m | "
            f"mail -{_format_hours_value(dsb_lb)}/+{_format_hours_value(dsb_la)} | retain {retain_str}"
        )
        lines.append(f"• Schedule: {', '.join(dsb_slot_parts)}")
        if signup_enabled:
            raw_tslots = raw_dsb.get('signup_time_slots') if isinstance(raw_dsb.get('signup_time_slots'), dict) else {}
            slot_a = int(raw_tslots.get('A', 1) or 1)
            slot_b = int(raw_tslots.get('B', 3) or 3)
            lines.append(f"• Signup slots: A=#{slot_a}, B=#{slot_b}")

    # Runtime & Next Schedule summary
    busy_phase = read_busy_phase(paths.get('supervisor_busy_path', ''))
    lines.append('')
    lines.append('📅 Next Schedule:')
    if busy_phase:
        lines.append(f"• Running now: {busy_phase}")

    raw_entries, merge_gap_s = load_scheduled_entries_and_gap(resolved_next_run_path)
    future_entries = [e for e in raw_entries if float(e['ts']) > now]
    merged_entries = (
        collapse_merged_entries(future_entries, merge_gap_seconds=merge_gap_s, pin_tie_window=0.0)
        if future_entries
        else []
    )
    if not merged_entries:
        lines.append('• Next run: none scheduled')
    else:
        first = merged_entries[0]
        first_dt = datetime.fromtimestamp(float(first['ts']), tz=JST)
        first_dur = format_alt_duration(float(first['ts']) - now)
        first_reason = str(first.get('reason') or '').strip() or 'Scheduled'
        lines.append(
            f"• Next run: {first_dt.strftime('%Y-%m-%d %H:%M:%S')} (in {first_dur}) — {first_reason}"
        )
        remaining = merged_entries[1:]
        if remaining:
            lines.append(f"• Upcoming queue ({len(remaining)}):")
            for q_idx, entry in enumerate(remaining[:5], start=1):
                entry_dt = datetime.fromtimestamp(float(entry['ts']), tz=JST)
                entry_reason = str(entry.get('reason') or '').strip() or 'Scheduled'
                lines.append(f"  {q_idx}. {entry_dt.strftime('%m-%d %H:%M:%S')} — {entry_reason}")
            if len(remaining) > 5:
                lines.append(f"  ... and {len(remaining) - 5} more")

    lines.append('')
    lines.append('💡 Toggle: /set alt <vs|dsb|donate> <on|off> | /set alt rmd <0-100|off>')
    return '\n'.join(lines)


def set_alt_feature_enabled_pure(
    feature: str,
    enabled: bool,
    cfg=None,
    now_epoch: Optional[float] = None,
    next_run_path: Optional[str] = None,
    settings_path: Optional[str] = None,
) -> dict:
    """Persist ``vs`` / ``dsb`` / ``donate`` enabled override in ``logs_alt/alt_settings.json`` and sync ``.next_run``."""
    norm = normalize_alt_feature_name(feature)
    if norm is None:
        raise ValueError(f'Unknown alt feature: {feature!r}')
    if cfg is None:
        import config as _cfg
        cfg = _cfg

    paths = resolve_alt_paths_pure(cfg)
    resolved_settings_path = settings_path or paths['settings_path']
    resolved_next_run_path = next_run_path or paths['next_run_path']
    now = time.time() if now_epoch is None else float(now_epoch)
    now_jst = datetime.fromtimestamp(now, tz=JST)

    alt_accounts = _get_alt_accounts_raw(cfg)
    if not alt_accounts:
        return {
            'status': 'no_alt',
            'feature': norm,
            'label': _ALT_FEATURE_LABELS[norm],
            'enabled': bool(enabled),
            'previous': None,
            'changed': False,
            'schedule_updated': False,
            'next_entry': None,
            'message': '⚠️ No alt account configured in config.py.',
        }

    key = _ALT_FEATURE_KEY_MAP[norm]
    label = _ALT_FEATURE_LABELS[norm]
    target_val = bool(enabled)

    if norm == 'vs':
        raw_cfg_enabled = any(
            bool(_extract_raw_account_vs_dict(a).get('enabled', False)) for a in alt_accounts
        )
    elif norm == 'dsb':
        raw_cfg_enabled = any(
            bool(_extract_raw_account_dsb_dict(a).get('enabled', False)) for a in alt_accounts
        )
    else:
        raw_cfg_enabled = any(
            normalize_alt_donate_config(_extract_raw_account_donate_dict(a))['enabled']
            for a in alt_accounts
        )

    existing_settings = load_alt_settings(resolved_settings_path)
    previous_enabled, _ = resolve_alt_feature_enabled(norm, raw_cfg_enabled, existing_settings)

    updated_settings = dict(existing_settings)
    updated_settings['version'] = ALT_SETTINGS_VERSION
    updated_settings[key] = target_val
    baseline = (
        dict(updated_settings.get('config_baseline'))
        if isinstance(updated_settings.get('config_baseline'), dict)
        else {}
    )
    baseline[key] = raw_cfg_enabled
    updated_settings['config_baseline'] = baseline
    updated_settings['updated_at'] = now_jst.strftime('%Y-%m-%d %H:%M:%S JST')
    save_alt_settings(resolved_settings_path, updated_settings)

    if norm == 'donate':
        state_word = 'ON' if target_val else 'OFF'
        prev_word = 'ON' if previous_enabled else 'OFF'
        if target_val != previous_enabled:
            header = f"✅ Alt {label} set to {state_word} (was {prev_word})."
        else:
            header = f"✅ Alt {label} is already {state_word}."
        cfg_rmd = normalize_alt_donate_config(
            _extract_raw_account_donate_dict(alt_accounts[0])
        )['rmd_count']
        eff_rmd, _ = resolve_alt_donate_rmd_count(cfg_rmd, updated_settings)
        rmd_desc = 'OFF (0)' if eff_rmd == 0 else str(eff_rmd)
        msg_lines = [
            header,
            f"• RMD attempts: {rmd_desc} (change via /set alt rmd <0-{MAX_ALT_DONATE_RMD_COUNT}|off>)",
            'ℹ️ Takes effect on the next alt cycle.',
        ]
        return {
            'status': 'updated',
            'feature': norm,
            'label': label,
            'enabled': target_val,
            'previous': previous_enabled,
            'changed': target_val != previous_enabled,
            'schedule_updated': False,
            'next_entry': None,
            'message': '\n'.join(msg_lines),
        }

    # Sync logs_alt/.next_run so upcoming VS/DSB slots are added or stripped immediately.
    status_next, _ = read_next_run_json_once(resolved_next_run_path)
    default_gap = _resolve_alt_merge_gap_seconds(alt_accounts)
    raw_entries, merge_gap_s = load_scheduled_entries_and_gap(
        resolved_next_run_path, default_gap=default_gap
    )
    future_entries = [e for e in raw_entries if float(e['ts']) > now]
    schedule_updated = False
    final_entries: List[dict] = []

    if not target_val:
        if status_next == 'ok' and future_entries:
            cleaned = strip_feature_from_entries(future_entries, norm)
            if cleaned != future_entries:
                if not cleaned:
                    interval_s = _resolve_alt_interval_seconds(alt_accounts)
                    fallback_entries: List[dict] = [{
                        'ts': now + interval_s,
                        'reason': 'Cycle',
                        'pin': False,
                    }]
                    shield_state_store = ShieldStateStore(paths['shield_state_path'])
                    for raw_acc in alt_accounts:
                        acc_eff = apply_alt_settings_to_account(
                            raw_acc, settings_data=updated_settings
                        )
                        fallback_entries.extend(
                            _compute_next_vs_entries_pure(
                                now_jst, acc_eff.get('vs_records'), paths['vs_state_path']
                            )
                        )
                        fallback_entries.extend(
                            _compute_next_dsb_entries_pure(
                                now_jst, acc_eff.get('dsb_records'), paths['dsb_state_path']
                            )
                        )
                        sh_cfg = extract_account_shield_config(acc_eff)
                        fallback_entries.extend(
                            compute_next_shield_entries(
                                now_jst, sh_cfg, state_store=shield_state_store
                            )
                        )
                    synthesized = merge_scheduled_entries(
                        [], fallback_entries, now_epoch=now, merge_gap_seconds=1.0
                    )
                    final_entries = collapse_merged_entries(
                        synthesized, merge_gap_seconds=merge_gap_s, pin_tie_window=0.0
                    )
                else:
                    final_entries = collapse_merged_entries(
                        cleaned, merge_gap_seconds=merge_gap_s, pin_tie_window=0.0
                    )
                write_schedule_queue(
                    resolved_next_run_path,
                    final_entries,
                    now_epoch=now,
                    merge_gap_seconds=merge_gap_s,
                )
                schedule_updated = True
            else:
                final_entries = collapse_merged_entries(
                    future_entries, merge_gap_seconds=merge_gap_s, pin_tie_window=0.0
                )
    else:
        added_entries: List[dict] = []
        for raw_acc in alt_accounts:
            acc_eff = apply_alt_settings_to_account(raw_acc, settings_data=updated_settings)
            if norm == 'vs':
                added_entries.extend(
                    _compute_next_vs_entries_pure(
                        now_jst, acc_eff.get('vs_records'), paths['vs_state_path']
                    )
                )
            else:
                added_entries.extend(
                    _compute_next_dsb_entries_pure(
                        now_jst, acc_eff.get('dsb_records'), paths['dsb_state_path']
                    )
                )
        if added_entries:
            base_entries = list(future_entries)
            if not base_entries and status_next != 'ok':
                # Preserve normal cycle fallback alongside newly enabled pinned slots
                interval_s = _resolve_alt_interval_seconds(alt_accounts)
                base_entries = [{
                    'ts': now + interval_s,
                    'reason': 'Cycle',
                    'pin': False,
                }]
            merged = merge_scheduled_entries(
                base_entries, added_entries, now_epoch=now, merge_gap_seconds=1.0
            )
            final_entries = collapse_merged_entries(
                merged, merge_gap_seconds=merge_gap_s, pin_tie_window=0.0
            )
            write_schedule_queue(
                resolved_next_run_path,
                final_entries,
                now_epoch=now,
                merge_gap_seconds=merge_gap_s,
            )
            schedule_updated = True
        elif future_entries:
            final_entries = collapse_merged_entries(
                future_entries, merge_gap_seconds=merge_gap_s, pin_tie_window=0.0
            )

    state_word = 'ON' if target_val else 'OFF'
    prev_word = 'ON' if previous_enabled else 'OFF'
    if target_val != previous_enabled:
        header = f"✅ Alt {label} set to {state_word} (was {prev_word})."
    else:
        header = f"✅ Alt {label} is already {state_word}."

    msg_lines = [header]
    next_entry = final_entries[0] if final_entries else None
    if next_entry is not None:
        next_ts = float(next_entry['ts'])
        next_dt = datetime.fromtimestamp(next_ts, tz=JST)
        next_dur = format_alt_duration(max(0.0, next_ts - now))
        next_reason = str(next_entry.get('reason') or '').strip() or 'Scheduled'
        msg_lines.append(
            f"📅 Next run: {next_dt.strftime('%Y-%m-%d %H:%M:%S')} (in {next_dur}) — {next_reason}"
        )
    elif not target_val:
        msg_lines.append("ℹ️ Scheduled slots will be skipped on future cycles.")

    return {
        'status': 'updated',
        'feature': norm,
        'label': label,
        'enabled': target_val,
        'previous': previous_enabled,
        'changed': target_val != previous_enabled,
        'schedule_updated': schedule_updated,
        'next_entry': next_entry,
        'message': '\n'.join(msg_lines),
    }


def set_alt_donate_rmd_count_pure(
    rmd_count: Optional[int],
    cfg=None,
    now_epoch: Optional[float] = None,
    settings_path: Optional[str] = None,
) -> dict:
    """Persist alt RMD donation attempt count (0 = do not donate rmd) in ``logs_alt/alt_settings.json``."""
    if cfg is None:
        import config as _cfg
        cfg = _cfg

    paths = resolve_alt_paths_pure(cfg)
    resolved_settings_path = settings_path or paths['settings_path']
    now = time.time() if now_epoch is None else float(now_epoch)
    now_jst = datetime.fromtimestamp(now, tz=JST)

    alt_accounts = _get_alt_accounts_raw(cfg)
    if not alt_accounts:
        return {
            'status': 'no_alt',
            'feature': 'rmd',
            'label': 'Alliance Tech RMD Donate',
            'rmd_count': 0 if rmd_count is None else max(0, int(rmd_count)),
            'previous': None,
            'changed': False,
            'schedule_updated': False,
            'message': '⚠️ No alt account configured in config.py.',
        }

    raw_donate = normalize_alt_donate_config(_extract_raw_account_donate_dict(alt_accounts[0]))
    raw_cfg_count = raw_donate['rmd_count']
    if rmd_count is None:
        target_val = raw_cfg_count if raw_cfg_count > 0 else DEFAULT_ALT_DONATE_RMD_COUNT
    else:
        if isinstance(rmd_count, bool):
            raise ValueError('rmd_count must be an integer, not bool')
        target_val = int(rmd_count)
        if target_val < 0 or target_val > MAX_ALT_DONATE_RMD_COUNT:
            raise ValueError(
                f'rmd_count must be between 0 and {MAX_ALT_DONATE_RMD_COUNT}'
            )

    existing_settings = load_alt_settings(resolved_settings_path)
    previous_val, _ = resolve_alt_donate_rmd_count(raw_cfg_count, existing_settings)

    updated_settings = dict(existing_settings)
    updated_settings['version'] = ALT_SETTINGS_VERSION
    updated_settings[ALT_DONATE_RMD_SETTING_KEY] = target_val
    baseline = (
        dict(updated_settings.get('config_baseline'))
        if isinstance(updated_settings.get('config_baseline'), dict)
        else {}
    )
    baseline[ALT_DONATE_RMD_SETTING_KEY] = raw_cfg_count
    updated_settings['config_baseline'] = baseline
    updated_settings['updated_at'] = now_jst.strftime('%Y-%m-%d %H:%M:%S JST')
    save_alt_settings(resolved_settings_path, updated_settings)

    def _fmt_rmd(val: int) -> str:
        return '0 (OFF)' if val == 0 else str(val)

    label = 'Alliance Tech RMD Donate'
    if target_val != previous_val:
        header = (
            f"✅ Alt {label} set to {_fmt_rmd(target_val)} "
            f"(was {_fmt_rmd(previous_val)})."
        )
    else:
        header = f"✅ Alt {label} is already {_fmt_rmd(target_val)}."

    msg_lines = [header]
    if target_val == 0:
        msg_lines.append('ℹ️ RMD donations are disabled (normal Alliance Tech donations unchanged).')
    else:
        donate_cfg_enabled = any(
            normalize_alt_donate_config(_extract_raw_account_donate_dict(a))['enabled']
            for a in alt_accounts
        )
        eff_donate_enabled, _ = resolve_alt_feature_enabled(
            'donate', donate_cfg_enabled, updated_settings
        )
        if not eff_donate_enabled:
            msg_lines.append(
                '⚠️ Alt Alliance Tech Donate is currently OFF — run /set alt donate on to enable donations.'
            )
    msg_lines.append('ℹ️ Takes effect on the next alt cycle.')

    return {
        'status': 'updated',
        'feature': 'rmd',
        'label': label,
        'rmd_count': target_val,
        'previous': previous_val,
        'changed': target_val != previous_val,
        'schedule_updated': False,
        'message': '\n'.join(msg_lines),
    }
