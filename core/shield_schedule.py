# -*- coding: utf-8 -*-
"""Pure-stdlib Base Shield configuration, state persistence, JST scheduling & formatting.

Shared by ``supervisor.py``, ``tasks/shield_task.py``, ``core/engine.py``,
``alt_main.py``, and future ``tg_gateway.py``. Zero heavy dependencies.
"""
from copy import deepcopy
from datetime import date, datetime, time as dt_time, timedelta, timezone
import json
import os
import re
import threading
import time
from typing import Dict, List, Optional

from core.atomic_io import atomic_write_json

JST = timezone(timedelta(hours=9))

DEFAULT_SHIELD_WEEKDAYS = [6]  # ISO Saturday
DEFAULT_SHIELD_TIME = '11:04'
DEFAULT_SHIELD_VALID_UNTIL = None
DEFAULT_SHIELD_PRIORITY = (24,)
DEFAULT_BASE_HEART_POS = (704, 550)
DEFAULT_SHIELD_PRE_WAIT_MINUTES = 5
DEFAULT_SHIELD_POST_BASE_DELAY = 7.0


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


def _parse_priority_list(raw_val) -> List[int]:
    """Parse shield duration priority list from list/tuple or delimited string."""
    if isinstance(raw_val, (list, tuple)):
        candidates = list(raw_val)
    elif isinstance(raw_val, str):
        candidates = [p for p in re.split(r'[,\s，、]+', raw_val.strip()) if p]
    else:
        return []

    out: List[int] = []
    for item in candidates:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            val = item
        elif isinstance(item, str):
            s = item.strip()
            if not s or not re.fullmatch(r'[+-]?\d+', s):
                continue
            val = int(s)
        else:
            continue
        if val > 0 and val not in out:
            out.append(val)
    return out


def normalize_shield_config(raw_cfg: Optional[dict]) -> dict:
    """Merge user account auto_shield/shield config with safe defaults."""
    cfg = deepcopy(raw_cfg) if isinstance(raw_cfg, dict) else {}

    raw_weekdays = cfg.get('weekdays', DEFAULT_SHIELD_WEEKDAYS)
    weekdays: List[int] = []
    if isinstance(raw_weekdays, str):
        wd_tokens = [t.strip() for t in raw_weekdays.replace(',', ' ').split() if t.strip()]
    elif isinstance(raw_weekdays, (list, tuple, set)):
        wd_tokens = list(raw_weekdays)
    else:
        wd_tokens = []
    for w in wd_tokens:
        if isinstance(w, bool):
            continue
        try:
            wi = int(w)
            if 1 <= wi <= 7 and wi not in weekdays:
                weekdays.append(wi)
        except (TypeError, ValueError):
            continue
    if not weekdays:
        weekdays = list(DEFAULT_SHIELD_WEEKDAYS)

    raw_pos = cfg.get('base_heart_pos', DEFAULT_BASE_HEART_POS)
    if (
        isinstance(raw_pos, (list, tuple))
        and len(raw_pos) == 2
        and not isinstance(raw_pos[0], bool)
        and not isinstance(raw_pos[1], bool)
    ):
        try:
            heart_pos = (int(raw_pos[0]), int(raw_pos[1]))
        except (TypeError, ValueError):
            heart_pos = DEFAULT_BASE_HEART_POS
    else:
        heart_pos = DEFAULT_BASE_HEART_POS

    priority: List[int] = []
    for key in ('priority', 'duration_priority', 'durations'):
        if cfg.get(key) is not None:
            parsed = _parse_priority_list(cfg.get(key))
            if parsed:
                priority = parsed
                break

    if not priority:
        raw_dh = cfg.get('duration_hours')
        if isinstance(raw_dh, int) and not isinstance(raw_dh, bool) and raw_dh > 0:
            priority = [int(raw_dh)]
        elif isinstance(raw_dh, str) and re.fullmatch(r'\d+', raw_dh.strip()) and int(raw_dh.strip()) > 0:
            priority = [int(raw_dh.strip())]
        else:
            priority = list(DEFAULT_SHIELD_PRIORITY)

    duration_hours = int(priority[0])

    raw_pw = cfg.get('pre_wait_minutes', DEFAULT_SHIELD_PRE_WAIT_MINUTES)
    if isinstance(raw_pw, bool):
        pre_wait_minutes = DEFAULT_SHIELD_PRE_WAIT_MINUTES
    else:
        try:
            pre_wait_minutes = max(0, int(raw_pw))
        except (TypeError, ValueError):
            pre_wait_minutes = DEFAULT_SHIELD_PRE_WAIT_MINUTES

    raw_pbd = cfg.get('post_base_delay', DEFAULT_SHIELD_POST_BASE_DELAY)
    if isinstance(raw_pbd, bool):
        post_base_delay = DEFAULT_SHIELD_POST_BASE_DELAY
    else:
        try:
            parsed_pbd = float(raw_pbd)
            if (
                parsed_pbd != parsed_pbd
                or parsed_pbd == float('inf')
                or parsed_pbd == float('-inf')
            ):  # NaN / Inf guard before max()
                post_base_delay = DEFAULT_SHIELD_POST_BASE_DELAY
            else:
                post_base_delay = max(0.0, parsed_pbd)
        except (TypeError, ValueError):
            post_base_delay = DEFAULT_SHIELD_POST_BASE_DELAY

    time_str = str(cfg.get('time', DEFAULT_SHIELD_TIME) or DEFAULT_SHIELD_TIME).strip()
    try:
        _parse_hhmmss(time_str)
    except ValueError:
        time_str = DEFAULT_SHIELD_TIME
    raw_vu = cfg.get('valid_until', DEFAULT_SHIELD_VALID_UNTIL)
    if raw_vu is None:
        valid_until_str = None
    else:
        vu_cleaned = str(raw_vu).strip()
        if vu_cleaned:
            try:
                _parse_hhmmss(vu_cleaned)
                valid_until_str = vu_cleaned
            except ValueError:
                valid_until_str = None
        else:
            valid_until_str = None

    return {
        'enabled': bool(cfg.get('enabled', False)),
        'weekdays': weekdays,
        'time': time_str,
        'valid_until': valid_until_str,
        'pre_wait_minutes': pre_wait_minutes,
        'priority': priority,
        'duration_hours': duration_hours,
        'base_heart_pos': heart_pos,
        'allow_diamond_buy': bool(cfg.get('allow_diamond_buy', False)),
        'overwrite_active': bool(cfg.get('overwrite_active', True)),
        'post_base_delay': post_base_delay,
    }


def extract_account_shield_config(acc: Optional[dict]) -> dict:
    """Uniformly extract and normalize shield config from either main or alt account dicts."""
    merged: dict = {}
    if not isinstance(acc, dict):
        return normalize_shield_config(merged)

    def _overlay(layer) -> None:
        if isinstance(layer, bool):
            merged['enabled'] = layer
        elif isinstance(layer, dict):
            merged.update(deepcopy(layer))

    _overlay(acc.get('shield'))
    _overlay(acc.get('auto_shield'))
    tasks_cfg = acc.get('tasks')
    if isinstance(tasks_cfg, dict):
        _overlay(tasks_cfg.get('auto_shield'))
        _overlay(tasks_cfg.get('shield'))

    return normalize_shield_config(merged)


_SHIELD_STATE_LOCKS_GUARD = threading.Lock()
_SHIELD_STATE_LOCKS: Dict[str, threading.RLock] = {}
_SHIELD_STATE_CACHE: Dict[str, tuple] = {}


def _state_cache_key(state_path: str) -> str:
    return os.path.normcase(os.path.abspath(str(state_path)))


def _get_state_lock(state_path: str) -> threading.RLock:
    key = _state_cache_key(state_path)
    with _SHIELD_STATE_LOCKS_GUARD:
        lock = _SHIELD_STATE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _SHIELD_STATE_LOCKS[key] = lock
        return lock


class ShieldStateStore:
    """Atomic JSON persistence for weekly shield activation completion & suppression."""

    def __init__(self, state_path: str):
        self.state_path = str(state_path)
        self._lock = _get_state_lock(self.state_path)

    def load(self) -> dict:
        cache_key = _state_cache_key(self.state_path)
        with _get_state_lock(self.state_path):
            try:
                st = os.stat(self.state_path)
            except OSError:
                _SHIELD_STATE_CACHE.pop(cache_key, None)
                return {'version': 1, 'completed_slots': {}, 'suppressed_slots': {}}
            sig = (st.st_mtime_ns, st.st_size, st.st_ino)
            cached = _SHIELD_STATE_CACHE.get(cache_key)
            if cached is not None and cached[0] == sig:
                return deepcopy(cached[1])
            try:
                data = None
                for attempt in range(15):
                    try:
                        with open(self.state_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                        break
                    except PermissionError:
                        if attempt == 14:
                            raise
                        time.sleep(0.02)
                if not isinstance(data, dict):
                    raise ValueError('Invalid shield state JSON root')
                data.setdefault('version', 1)
                if not isinstance(data.get('completed_slots'), dict):
                    data['completed_slots'] = {}
                if not isinstance(data.get('suppressed_slots'), dict):
                    data['suppressed_slots'] = {}
                _SHIELD_STATE_CACHE[cache_key] = (sig, deepcopy(data))
                return data
            except Exception:
                _SHIELD_STATE_CACHE.pop(cache_key, None)
                return {'version': 1, 'completed_slots': {}, 'suppressed_slots': {}}

    def save(self, state: dict) -> None:
        cache_key = _state_cache_key(self.state_path)
        with _get_state_lock(self.state_path):
            atomic_write_json(
                self.state_path,
                state,
                indent=2,
                ensure_ascii=False,
                prefix='.shield_state_',
                suffix='.tmp',
                fsync=True,
                retry_permission_error=True,
                retries=15,
                retry_delay=0.02,
            )
            _SHIELD_STATE_CACHE.pop(cache_key, None)

    def is_slot_completed(self, slot_key: str) -> bool:
        with _get_state_lock(self.state_path):
            data = self.load()
            return str(slot_key) in data.get('completed_slots', {})

    def mark_slot_completed(self, slot_key: str, info: Optional[dict] = None) -> None:
        with _get_state_lock(self.state_path):
            data = self.load()
            completed = data.setdefault('completed_slots', {})
            entry = dict(info) if isinstance(info, dict) else {}
            entry.setdefault('completed_at', datetime.now(JST).isoformat())
            completed[str(slot_key)] = entry
            suppressed = data.get('suppressed_slots')
            if isinstance(suppressed, dict):
                suppressed.pop(str(slot_key), None)
            self.save(data)

    def mark_slot_suppressed(
        self,
        slot_key: str,
        reason: str = '',
        retry_after_seconds: Optional[float] = None,
        attempts: int = 1,
        now_jst: Optional[datetime] = None,
        next_retry_at=None,
    ) -> None:
        """Record a terminal or backed-off failure so scheduled polling won't spam retries."""
        if not slot_key:
            return
        with _get_state_lock(self.state_path):
            data = self.load()
            suppressed = data.setdefault('suppressed_slots', {})
            ref_jst = to_jst(now_jst)
            if next_retry_at is not None:
                if isinstance(next_retry_at, datetime):
                    next_retry_iso = to_jst(next_retry_at).isoformat()
                else:
                    next_retry_iso = str(next_retry_at)
            elif retry_after_seconds is not None:
                next_retry_iso = (
                    ref_jst + timedelta(seconds=max(0.0, float(retry_after_seconds)))
                ).isoformat()
            else:
                next_retry_iso = None
            suppressed[str(slot_key)] = {
                'suppressed_at': ref_jst.isoformat(),
                'reason': str(reason or ''),
                'attempts': int(attempts),
                'next_retry_at': next_retry_iso,
            }
            self.save(data)

    @staticmethod
    def is_slot_suppressed_in_data(
        data: dict, slot_key: str, now_jst: Optional[datetime] = None
    ) -> bool:
        suppressed = data.get('suppressed_slots') if isinstance(data, dict) else None
        if not isinstance(suppressed, dict):
            return False
        entry = suppressed.get(str(slot_key))
        if not isinstance(entry, dict):
            return False
        next_retry_raw = entry.get('next_retry_at')
        if not next_retry_raw:
            return True  # terminal suppression for rest of window
        try:
            retry_dt = to_jst(datetime.fromisoformat(str(next_retry_raw)))
        except Exception:
            return True
        return to_jst(now_jst) < retry_dt

    def is_slot_suppressed(self, slot_key: str, now_jst: Optional[datetime] = None) -> bool:
        with _get_state_lock(self.state_path):
            return self.is_slot_suppressed_in_data(self.load(), slot_key, now_jst=now_jst)

    @staticmethod
    def _parse_slot_dt(slot_key: str, entry: dict) -> Optional[datetime]:
        raw = None
        if isinstance(entry, dict):
            raw = entry.get('completed_at') or entry.get('suppressed_at')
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
        with _get_state_lock(self.state_path):
            if not os.path.exists(self.state_path):
                return 0
            ref_jst = to_jst(now_jst)
            cutoff_dt = ref_jst - timedelta(days=float(max_age_days))
            data = self.load()
            pruned = 0
            for field in ('completed_slots', 'suppressed_slots'):
                bucket = data.get(field)
                if not isinstance(bucket, dict):
                    continue
                kept = {}
                for key, entry in bucket.items():
                    slot_dt = self._parse_slot_dt(key, entry)
                    if slot_dt is not None and slot_dt < cutoff_dt:
                        pruned += 1
                    else:
                        kept[key] = entry
                data[field] = kept
            if pruned > 0:
                self.save(data)
            return pruned


def build_shield_instances_around(now_jst: datetime, shield_cfg: dict) -> List[dict]:
    """Enumerate upcoming/recent shield schedule instances in JST."""
    jst = to_jst(now_jst)
    cfg = normalize_shield_config(shield_cfg)
    if not cfg.get('enabled'):
        return []
    base_date = jst.date()
    start_t = _parse_hhmmss(cfg['time'])
    end_t = _parse_hhmmss(cfg['valid_until']) if cfg.get('valid_until') else None
    pre_wait_delta = timedelta(
        minutes=max(0, int(cfg.get('pre_wait_minutes', DEFAULT_SHIELD_PRE_WAIT_MINUTES)))
    )

    instances: List[dict] = []
    for day_offset in range(-2, 8):
        d = base_date + timedelta(days=day_offset)
        if d.isoweekday() not in cfg['weekdays']:
            continue
        start_dt = datetime.combine(d, start_t, tzinfo=JST)
        if end_t is not None:
            end_dt = datetime.combine(d, end_t, tzinfo=JST)
            if end_dt <= start_dt:
                end_dt = end_dt + timedelta(days=1)
        elif start_t >= dt_time(11, 0):
            end_dt = datetime.combine(d + timedelta(days=1), dt_time(11, 0), tzinfo=JST)
        else:
            end_dt = start_dt + timedelta(hours=24)
        instances.append({
            'slot_key': f'shield:{d.isoformat()}',
            'date': d,
            'start_dt': start_dt,
            'early_dt': start_dt - pre_wait_delta,
            'end_dt': end_dt,
            'priority': list(cfg['priority']),
            'duration_hours': int(cfg['priority'][0]),
            'forced': False,
        })
    instances.sort(key=lambda item: item['start_dt'])
    if end_t is None:
        for idx in range(len(instances) - 1):
            next_start = instances[idx + 1]['start_dt']
            if instances[idx]['end_dt'] > next_start:
                instances[idx]['end_dt'] = next_start
    return instances


def resolve_due_shield_slot(
    now_jst: datetime,
    shield_cfg: dict,
    state_store: Optional[ShieldStateStore] = None,
    forced: bool = False,
    allow_pre_wait: bool = True,
) -> Optional[dict]:
    """Return the currently due shield slot (or forced slot), else None."""
    jst = to_jst(now_jst)
    cfg = normalize_shield_config(shield_cfg)
    if forced:
        return {
            'slot_key': f"forced:{jst.strftime('%Y-%m-%d_%H%M%S')}",
            'date': jst.date(),
            'start_dt': jst,
            'early_dt': jst,
            'end_dt': jst + timedelta(hours=1),
            'priority': list(cfg['priority']),
            'duration_hours': int(cfg['priority'][0]),
            'wait_seconds': 0.0,
            'forced': True,
        }
    if not cfg.get('enabled'):
        return None

    instances = build_shield_instances_around(jst, cfg)
    active_now = [inst for inst in instances if inst['start_dt'] <= jst < inst['end_dt']]
    pre_wait_now = (
        [inst for inst in instances if inst['early_dt'] <= jst < inst['start_dt']]
        if allow_pre_wait
        else []
    )
    if not active_now and not pre_wait_now:
        return None

    state_data = state_store.load() if state_store else {}
    completed = state_data.get('completed_slots', {}) if isinstance(state_data, dict) else {}

    for inst in active_now:
        if inst['slot_key'] in completed:
            continue
        if ShieldStateStore.is_slot_suppressed_in_data(state_data, inst['slot_key'], now_jst=jst):
            continue
        inst['wait_seconds'] = 0.0
        return inst

    for inst in pre_wait_now:
        if inst['slot_key'] in completed:
            continue
        if ShieldStateStore.is_slot_suppressed_in_data(state_data, inst['slot_key'], now_jst=jst):
            continue
        inst['wait_seconds'] = max(0.0, (inst['start_dt'] - jst).total_seconds())
        return inst

    return None


def compute_next_shield_entries(
    now_jst: datetime,
    shield_cfg: dict,
    state_store: Optional[ShieldStateStore] = None,
    horizon_hours: float = 28.0,
) -> List[dict]:
    """Compute pinned upcoming shield schedule entries [{'ts', 'reason', 'pin'}]."""
    jst = to_jst(now_jst)
    cfg = normalize_shield_config(shield_cfg)
    if not cfg.get('enabled'):
        return []
    horizon_end = jst + timedelta(hours=max(1.0, float(horizon_hours)))
    upcoming = [
        inst
        for inst in build_shield_instances_around(jst, cfg)
        if jst < inst['start_dt'] <= horizon_end
    ]
    if not upcoming:
        return []
    state_data = state_store.load() if state_store else {}
    completed = state_data.get('completed_slots', {}) if isinstance(state_data, dict) else {}
    entries: List[dict] = []
    for inst in upcoming:
        if inst['slot_key'] in completed:
            continue
        if ShieldStateStore.is_slot_suppressed_in_data(state_data, inst['slot_key'], now_jst=jst):
            continue
        entries.append({
            'ts': inst['start_dt'].timestamp(),
            'reason': 'Shield',
            'pin': True,
        })
    return entries


def parse_shield_result(res, default_duration: int = 24) -> dict:
    """Normalize a shield activation result (dict or bool) into a uniform schema."""
    if isinstance(res, dict):
        status = str(res.get('status') or 'failed').strip().lower()
        dur = int(res.get('duration_hours') or default_duration)
        overwrote = bool(res.get('overwrote_existing', False))
        kept_existing = bool(res.get('kept_existing', False)) or status == 'kept_existing'
        bought_diamonds = bool(res.get('bought_with_diamonds', False))
        no_usable_shield = bool(res.get('no_usable_shield', False))
        insufficient_diamonds = bool(res.get('insufficient_diamonds', False))
        return {
            'ok': status in ('activated', 'kept_existing'),
            'status': status,
            'duration_hours': dur,
            'overwrote_existing': overwrote,
            'kept_existing': kept_existing,
            'active_shield_detected': bool(
                res.get('active_shield_detected', False) or overwrote or kept_existing
            ),
            'bought_with_diamonds': bought_diamonds,
            'no_usable_shield': no_usable_shield,
            'insufficient_diamonds': insufficient_diamonds,
            'diamond_cost': res.get('diamond_cost'),
            'diamond_balance': res.get('diamond_balance'),
            'owned_before': res.get('owned_before'),
            'owned_after': res.get('owned_after'),
            'error_detail': str(res.get('error_detail') or '').strip(),
            'error_screenshot': res.get('error_screenshot'),
            'slot_key': res.get('slot_key'),
        }
    ok = bool(res)
    return {
        'ok': ok,
        'status': 'activated' if ok else 'failed',
        'duration_hours': int(default_duration),
        'overwrote_existing': False,
        'kept_existing': False,
        'active_shield_detected': False,
        'bought_with_diamonds': False,
        'no_usable_shield': False,
        'insufficient_diamonds': False,
        'diamond_cost': None,
        'diamond_balance': None,
        'owned_before': None,
        'owned_after': None,
        'error_detail': '',
        'error_screenshot': None,
        'slot_key': None,
    }


def format_shield_log_info(parsed: dict, *, scheduled: bool = False) -> str:
    """Format compact activity-log info string for a successful shield result."""
    parts = [f"{parsed['duration_hours']}h", parsed['status']]
    if parsed['overwrote_existing']:
        parts.append('overwrote_existing')
    elif parsed['kept_existing']:
        parts.append('kept_existing')
    if parsed['bought_with_diamonds']:
        parts.append('bought_with_diamonds')
    if parsed['owned_after'] is not None:
        parts.append(f"left={parsed['owned_after']}")
    if scheduled:
        parts.append('scheduled')
    return ', '.join(parts)


def format_shield_main_notification(parsed: dict, *, paused_note: str = '') -> str:
    """Format user-facing Telegram notification for BotEngine (main) shield results."""
    dur = parsed['duration_hours']
    if parsed['ok']:
        extras = []
        if parsed['bought_with_diamonds']:
            if parsed['diamond_cost'] is not None:
                extras.append(f"bought with diamonds: {parsed['diamond_cost']}")
            else:
                extras.append('bought with diamonds')
        if parsed['owned_after'] is not None:
            extras.append(f"left: {parsed['owned_after']}")
        icon = '💎🛡️' if parsed['bought_with_diamonds'] else '🛡️'
        if parsed['overwrote_existing']:
            extra_str = f" ({', '.join(extras)})" if extras else ''
            return (
                f"{icon} Active shield detected — existing shield overwritten "
                f"with {dur}h shield{extra_str}."
            )
        if parsed['kept_existing']:
            return (
                "🛡️ Active shield already present — kept without overwriting "
                "(overwrite_active=False)."
            )
        extra_str = f", {', '.join(extras)}" if extras else ''
        return f"{icon} Base shield activated ({dur}h{extra_str})."

    err_msg = parsed['error_detail'] or 'unknown error'
    if parsed['insufficient_diamonds']:
        return f"🚨 Shield Alert: insufficient diamonds to buy {dur}h shield ({err_msg})"
    if parsed['no_usable_shield']:
        return f"⚠️ Shield Alert: no usable shield available ({err_msg})"
    return f"❌ Base shield activation failed: {err_msg}{paused_note}"
