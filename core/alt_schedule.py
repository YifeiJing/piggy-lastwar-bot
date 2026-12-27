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

from core.atomic_io import atomic_write_json, remove_file_retry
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

_DEFAULT_VS_SCHEDULE = {
    'daily': {'weekdays': [2, 3, 4, 5, 6], 'time': '12:00'},
    'sat_weekly': {'weekdays': [6], 'time': '10:50'},
    'sun_close': {'weekdays': [7], 'time': '10:50'},
}

_DEFAULT_DSB_SCHEDULE = {
    'thu_members': {'weekdays': [4], 'time': '12:00', 'kind': 'members', 'teams': ['A', 'B']},
    'fri_results': {'weekdays': [5], 'time': '20:30', 'kind': 'results', 'teams': ['A']},
    'sat_results': {'weekdays': [6], 'time': '10:30', 'kind': 'results', 'teams': ['B']},
}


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
    }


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
            wds = [int(w) for w in slot_cfg.get('weekdays', []) if not isinstance(w, bool)]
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
        for slot_name, slot_cfg in sched.items():
            wds = [int(w) for w in slot_cfg.get('weekdays', []) if not isinstance(w, bool)]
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
        interval_vals = []
        vs_entries: List[dict] = []
        dsb_entries: List[dict] = []
        shield_entries: List[dict] = []
        shield_state_store = ShieldStateStore(paths['shield_state_path'])
        now_jst = datetime.fromtimestamp(now, tz=JST)
        for acc in alt_accounts:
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
