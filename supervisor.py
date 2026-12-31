# -*- coding: utf-8 -*-
"""Lightweight process supervisor for piggy-lastwar-bot.

Runs main.py (and optionally alt_main.py concurrently) with BOT_SUPERVISED=1:
  main.py:
    - Exit code 42 (EXIT_REBOOT):       relaunch main.py (paused); if alt is
                                        supervised, cleanly stop alt and relaunch
                                        it 600s after main.py starts
    - Exit code 43 (EXIT_REBOOT_START): relaunch main.py -s (auto-start); same
                                        600s linked reboot for alt
    - Exit code 46 (EXIT_REBOOT_MAIN_ONLY):       relaunch main.py (paused) without
                                                  touching alt_main.py or tg_gateway.py
    - Exit code 47 (EXIT_REBOOT_MAIN_ONLY_START): relaunch main.py -s (auto-start)
                                                  without touching alt_main.py or tg_gateway.py
    - Exit code 0:                      clean shutdown (do not restart main.py)
    - Any other non-zero exit code:     crash recovery with exponential backoff
                                        (unless --no-crash-restart is passed)
  alt_main.py (started when alt_main.py exists and config.py has a 'mode': 'alt' account, unless --no-alt):
    - Initial launch alongside main.py (and linked /reboot with main) waits
      ALT_REBOOT_DELAY_SECONDS (600s) after main starts (bypassed by --alt-only
      or logs_alt/.reboot_alt); if logs_alt/.next_run has future slot(s) within
      the merge window after that 600s mark, the launch coalesces forward to the
      latest such slot so alt does not run twice back-to-back
    - Exit code 44 (EXIT_ALT_RESCHEDULE): clean cycle end; reads delay_seconds
      from logs_alt/.next_run and schedules next launch without crash backoff
    - Exit code 45 (EXIT_ALT_ERROR_RETRY): cycle ended with error; retries
      alt_main.py once after ALT_ERROR_RETRY_DELAY_SECONDS, then falls back to
      logs_alt/.next_run schedule if the retry also fails
    - Exit code 0:                      clean shutdown (do not restart alt_main.py)
    - Any other non-zero exit code:     unexpected crash; captures crash screenshot via
                                        alt_main.py --crash-report and retries once after
                                        ALT_ERROR_RETRY_DELAY_SECONDS, then falls back to
                                        logs_alt/.next_run (or configured interval_hours)
                                        if the retry also fails (42/43 are treated as crashes)
    - logs_alt/.reboot_alt trigger:     cleanly stop alt_main.py and relaunch
                                        immediately (--share-location) without touching main.py

The supervisor stays running while either child is still meant to run, and
terminates all running children cleanly on KeyboardInterrupt.
Stdlib-only by design so the supervisor stays tiny and resilient.
"""
import argparse
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback

from core.alt_schedule import (
    collapse_merged_entries as _shared_collapse_merged_entries,
    combine_schedule_reasons as _shared_combine_schedule_reasons,
    extract_schedule_entries_from_data as _shared_extract_schedule_entries_from_data,
    is_finite_number as _shared_is_finite_number,
    normalize_schedule_entries as _shared_normalize_schedule_entries,
    read_next_run_json_once as _shared_read_next_run_json_once,
    select_merged_next_run as _shared_select_merged_next_run,
    strip_reason_from_entries as _shared_strip_reason_from_entries,
    write_schedule_queue as _shared_write_schedule_queue,
)
from core.atomic_io import (
    PROTECTED_BUSY_PHASES as _PROTECTED_BUSY_PHASES,
    read_busy_phase as _shared_read_busy_phase,
    remove_file_retry as _shared_remove_file_retry,
    write_stop_flag as _shared_write_stop_flag,
)
from core.ipc import (
    ENV_IPC_TOKEN as _ENV_IPC_TOKEN,
    ENV_MAIN_IPC_PORT as _ENV_MAIN_IPC_PORT,
    ENV_TG_IPC_PORT as _ENV_TG_IPC_PORT,
    allocate_loopback_port as _allocate_loopback_port,
    generate_ipc_token as _generate_ipc_token,
)
from core.shield_schedule import (
    DEFAULT_SHIELD_PRE_WAIT_MINUTES,
    ShieldStateStore as _ShieldStateStore,
    extract_account_shield_config as _shared_extract_account_shield_config,
    normalize_shield_config as _shared_normalize_shield_config,
    resolve_due_shield_slot as _shared_resolve_due_shield_slot,
)

JST = timezone(timedelta(hours=9))

EXIT_REBOOT = 42
EXIT_REBOOT_START = 43
EXIT_ALT_RESCHEDULE = 44
EXIT_ALT_ERROR_RETRY = 45
EXIT_REBOOT_MAIN_ONLY = 46
EXIT_REBOOT_MAIN_ONLY_START = 47
REBOOT_SETTLE_SECONDS = 1.0
ALT_REBOOT_DELAY_SECONDS = 600.0
ALT_ERROR_RETRY_DELAY_SECONDS = 5.0
ALT_ERROR_MAX_RETRIES = 1
ALT_CRASH_REPORT_TIMEOUT = 30.0
DEFAULT_ALT_FALLBACK_INTERVAL_SECONDS = 5.0 * 3600.0
ALT_SCHEDULE_MERGE_GAP_SECONDS = 900.0
MISSED_PIN_GRACE_SECONDS = 600.0
POLL_INTERVAL_SECONDS = 0.25
CLEAN_EXIT_TIMEOUT = 10.0
TERMINATE_TIMEOUT = 5.0
KILL_TIMEOUT = 2.0
SUPERVISOR_STOP_GRACE_SECONDS = 30.0
SUPERVISOR_PROTECTED_STOP_TIMEOUT = 480.0
SUPERVISOR_LOG_MAX_BYTES = 5 * 1024 * 1024
SUPERVISOR_LOG_BACKUP_COUNT = 5
SUPERVISOR_LOG_RETENTION_DAYS = 30
SUPERVISOR_LOG_CLEANUP_INTERVAL_SECONDS = 86400.0


_LOG_FILE_PATH = None
_LOG_ENSURED_DIRS = set()
_CONFIG_CACHE = {}
_UNSET = object()


def _rotate_supervisor_log_if_needed(
    log_path: str,
    max_bytes: int = SUPERVISOR_LOG_MAX_BYTES,
    backup_count: int = SUPERVISOR_LOG_BACKUP_COUNT,
) -> bool:
    """Rotate `log_path` -> `log_path.1` .. `log_path.<backup_count>` when size >= max_bytes."""
    if not log_path or max_bytes <= 0:
        return False
    try:
        if not os.path.isfile(log_path) or os.path.getsize(log_path) < max_bytes:
            return False
        count = max(0, int(backup_count))
        if count == 0:
            os.remove(log_path)
            return True
        oldest = f"{log_path}.{count}"
        if os.path.exists(oldest):
            os.remove(oldest)
        for idx in range(count - 1, 0, -1):
            src = f"{log_path}.{idx}"
            dst = f"{log_path}.{idx + 1}"
            if os.path.exists(src):
                os.replace(src, dst)
        os.replace(log_path, f"{log_path}.1")
        return True
    except OSError:
        return False


def _cleanup_old_supervisor_logs(
    log_path: str,
    retention_days: float = SUPERVISOR_LOG_RETENTION_DAYS,
    now: float = None,
) -> int:
    """Delete rotated supervisor log backups (`<name>.<N>`) older than `retention_days`."""
    if not log_path or retention_days <= 0:
        return 0
    log_dir = os.path.dirname(log_path) or '.'
    base_name = os.path.basename(log_path)
    prefix = base_name + '.'
    cutoff = (time.time() if now is None else float(now)) - float(retention_days) * 86400.0
    removed = 0
    try:
        if not os.path.isdir(log_dir):
            return 0
        with os.scandir(log_dir) as entries:
            for entry in entries:
                if not entry.name.startswith(prefix):
                    continue
                suffix = entry.name[len(prefix):]
                if not suffix.isdigit():
                    continue
                try:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if entry.stat(follow_symlinks=False).st_mtime < cutoff:
                        os.remove(entry.path)
                        removed += 1
                except OSError:
                    continue
    except OSError:
        return removed
    return removed


def _log(msg: str) -> None:
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] [supervisor] {msg}"
    try:
        print(line, flush=True)
    except OSError:
        pass
    log_path = _LOG_FILE_PATH
    if log_path:
        parent = os.path.dirname(log_path)
        try:
            if parent and parent not in _LOG_ENSURED_DIRS:
                os.makedirs(parent, exist_ok=True)
                _LOG_ENSURED_DIRS.add(parent)
            _rotate_supervisor_log_if_needed(log_path)
            try:
                with open(log_path, 'a', encoding='utf-8') as f:
                    f.write(line + '\n')
            except FileNotFoundError:
                if parent:
                    _LOG_ENSURED_DIRS.discard(parent)
                    os.makedirs(parent, exist_ok=True)
                    _LOG_ENSURED_DIRS.add(parent)
                with open(log_path, 'a', encoding='utf-8') as f:
                    f.write(line + '\n')
        except OSError:
            pass


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Process supervisor for Last War bot (supports Telegram /reboot, alt bot, and crash recovery).'
    )
    parser.add_argument(
        '-s', '--start',
        action='store_true',
        help='Start main.py with -s (auto-start engine loops once Telegram is ready).',
    )
    parser.add_argument(
        '--no-crash-restart',
        action='store_true',
        help='Do not automatically restart on unexpected non-zero exit codes (explicit /reboot 42/43 on main still restarts).',
    )
    parser.add_argument(
        '--min-backoff',
        type=float,
        default=5.0,
        help='Initial crash restart backoff in seconds (default: 5.0).',
    )
    parser.add_argument(
        '--max-backoff',
        type=float,
        default=60.0,
        help='Maximum crash restart backoff in seconds (default: 60.0).',
    )
    parser.add_argument(
        '--stable-seconds',
        type=float,
        default=60.0,
        help='Child uptime in seconds required to reset crash backoff to --min-backoff (default: 60.0).',
    )
    alt_group = parser.add_mutually_exclusive_group()
    alt_group.add_argument(
        '--no-alt',
        action='store_true',
        help="Do not supervise alt_main.py even when alt_main.py and a 'mode': 'alt' account in config.py exist.",
    )
    alt_group.add_argument(
        '--alt-only',
        action='store_true',
        help='Supervise only alt_main.py (do not launch main.py).',
    )
    parser.add_argument(
        '--alt-reboot-delay',
        type=float,
        default=ALT_REBOOT_DELAY_SECONDS,
        help=f'Seconds after main.py /reboot before alt_main.py relaunches (default: {ALT_REBOOT_DELAY_SECONDS:.0f}).',
    )
    parser.add_argument(
        '--no-tg',
        action='store_true',
        help='Do not supervise tg_gateway.py (falls back to in-process Telegram in main.py).',
    )
    return parser.parse_args(argv)


class _RunnerProcess:
    """Adapts a synchronous runner(cmd, cwd, env) -> int to the Popen poll/wait interface."""

    def __init__(self, runner, cmd, cwd, env):
        self._rc = int(runner(cmd, cwd, env))

    def poll(self):
        return self._rc

    def wait(self, timeout=None):
        return self._rc

    def terminate(self):
        pass

    def kill(self):
        pass


class _ChildState:
    """Independent supervision state for a single managed child process."""

    def __init__(
        self,
        name: str,
        script_path: str,
        handles_reboot_codes: bool,
        auto_start: bool,
        backoff: float,
        stop_flag_path: str = '',
        busy_flag_path: str = '',
    ) -> None:
        self.name = name
        self.script_path = script_path
        self.handles_reboot_codes = handles_reboot_codes
        self.auto_start = auto_start
        self.backoff = backoff
        self.stop_flag_path = str(stop_flag_path or '')
        self.busy_flag_path = str(busy_flag_path or '')
        self.active = True
        self.proc = None
        self.started_at = 0.0
        self.wait_remaining = 0.0
        self.scheduled_run_at = None
        self.next_launch_args = []
        self.last_launch_args = []
        self.error_retry_count = 0
        self.stopping_started_at = None
        self.stopping_until = None
        self.pending_restart_args = None
        self.pending_shield_request = False
        self.pending_shield_args = []
        self.shield_retry_not_before = 0.0
        self.shield_backoff_attempts = 0

    def build_cmd(self):
        cmd = [sys.executable, self.script_path]
        if self.handles_reboot_codes and self.auto_start:
            cmd.append('-s')
        if self.next_launch_args:
            cmd.extend(self.next_launch_args)
        return cmd

    def launch_label(self) -> str:
        script_name = os.path.basename(self.script_path)
        if self.handles_reboot_codes:
            mode_label = 'auto-start (-s)' if self.auto_start else 'paused'
            return f"{script_name} ({mode_label})"
        return script_name


def _default_spawn(cmd, cwd, env):
    return subprocess.Popen(cmd, cwd=cwd, env=env)


def _load_config_accounts(config_path: str, log_error: bool = False):
    """Load ACCOUNTS from config.py with (abspath, st_mtime_ns, st_size) caching.

    Never caches parse/load errors or missing files so hot config edits take effect immediately.
    """
    if not config_path:
        return None
    abs_path = os.path.abspath(config_path)
    try:
        st = os.stat(abs_path)
    except OSError as exc:
        _CONFIG_CACHE.pop(abs_path, None)
        if log_error:
            _log(f"[alt] Could not inspect config.py ({exc}) — skipping alt supervision.")
        return None
    if not os.path.isfile(abs_path):
        _CONFIG_CACHE.pop(abs_path, None)
        return None
    sig = (st.st_mtime_ns, st.st_size)
    cached = _CONFIG_CACHE.get(abs_path)
    if cached is not None and cached[0] == sig:
        return cached[1]
    try:
        spec = importlib.util.spec_from_file_location('_supervisor_config', abs_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        accounts = getattr(mod, 'ACCOUNTS', None)
        if not isinstance(accounts, (list, tuple)):
            accounts = None
        _CONFIG_CACHE[abs_path] = (sig, accounts)
        return accounts
    except Exception as exc:
        _CONFIG_CACHE.pop(abs_path, None)
        if log_error:
            _log(f"[alt] Could not inspect config.py ({exc}) — skipping alt supervision.")
        return None


def _has_alt_accounts(config_path: str) -> bool:
    """Safely inspect config.py for any ACCOUNTS entry with mode == 'alt'."""
    accounts = _load_config_accounts(config_path, log_error=True)
    if not accounts:
        return False
    return any(isinstance(acc, dict) and acc.get('mode') == 'alt' for acc in accounts)


def _has_telegram_token(config_path: str) -> bool:
    """Safely inspect config.py for a non-empty TELEGRAM_BOT_TOKEN."""
    if not config_path:
        return False
    abs_path = os.path.abspath(config_path)
    if not os.path.isfile(abs_path):
        return False
    try:
        spec = importlib.util.spec_from_file_location('_supervisor_tg_config', abs_path)
        if spec is None or spec.loader is None:
            return False
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        token = getattr(mod, 'TELEGRAM_BOT_TOKEN', '')
        return bool(str(token or '').strip())
    except Exception:
        return False


def _remove_file_if_exists(path: str) -> None:
    _shared_remove_file_retry(path)


def _clear_child_stop_and_busy_flags(child: _ChildState) -> None:
    _remove_file_if_exists(child.stop_flag_path)
    _remove_file_if_exists(child.busy_flag_path)


def _write_stop_flag(stop_flag_path: str) -> bool:
    return _shared_write_stop_flag(stop_flag_path)


def _read_busy_phase(busy_flag_path: str):
    return _shared_read_busy_phase(busy_flag_path)


def _terminate_and_kill(children, clock_fn=time.monotonic) -> None:
    targets = [c for c in children if c.proc is not None]
    if not targets:
        return

    for child in targets:
        try:
            child.proc.terminate()
        except Exception:
            pass

    term_deadline = clock_fn() + TERMINATE_TIMEOUT
    for child in targets:
        remaining = max(0.0, term_deadline - clock_fn())
        try:
            child.proc.wait(timeout=remaining)
            child.proc = None
        except subprocess.TimeoutExpired:
            _log(f"[{child.name}] Child still running — killing...")
        except KeyboardInterrupt:
            _log(f"[{child.name}] Interrupted during terminate wait — killing...")
        except Exception:
            pass

    for child in targets:
        if child.proc is None:
            continue
        try:
            child.proc.kill()
            child.proc.wait(timeout=KILL_TIMEOUT)
        except Exception:
            pass
        finally:
            child.proc = None


def _terminate_children(children, clock_fn=time.monotonic, sleep_fn=time.sleep) -> None:
    running = [c for c in children if c.proc is not None]
    if not running:
        for c in children:
            _clear_child_stop_and_busy_flags(c)
        return

    _log('KeyboardInterrupt received — waiting for running child processes to exit cleanly...')
    graceful = [c for c in running if c.stop_flag_path]
    legacy = [c for c in running if not c.stop_flag_path]

    for child in graceful:
        _write_stop_flag(child.stop_flag_path)

    if graceful:
        started = clock_fn()
        deadlines = {c: started + SUPERVISOR_STOP_GRACE_SECONDS for c in graceful}
        max_deadline = started + SUPERVISOR_PROTECTED_STOP_TIMEOUT
        while True:
            remaining = []
            for child in graceful:
                if child.proc is None:
                    continue
                if child.proc.poll() is not None:
                    child.proc = None
                    _clear_child_stop_and_busy_flags(child)
                else:
                    remaining.append(child)
            if not remaining:
                break
            now = clock_fn()
            next_deadline = None
            for child in remaining:
                if _read_busy_phase(child.busy_flag_path) in _PROTECTED_BUSY_PHASES:
                    deadlines[child] = max(deadlines[child], min(now + 10.0, max_deadline))
                if now < deadlines[child]:
                    if next_deadline is None or deadlines[child] < next_deadline:
                        next_deadline = deadlines[child]
            if next_deadline is None:
                for child in remaining:
                    _log(f"[{child.name}] Graceful stop timed out — terminating...")
                break
            sleep_fn(min(POLL_INTERVAL_SECONDS, max(0.01, next_deadline - now)))

    if legacy:
        deadline = clock_fn() + CLEAN_EXIT_TIMEOUT
        for child in legacy:
            remaining = max(0.0, deadline - clock_fn())
            try:
                child.proc.wait(timeout=remaining)
                child.proc = None
            except subprocess.TimeoutExpired:
                _log(f"[{child.name}] Child did not exit in {CLEAN_EXIT_TIMEOUT:.0f}s — terminating...")
            except KeyboardInterrupt:
                _log(f"[{child.name}] Interrupted while waiting — terminating...")
            except Exception:
                pass

    _terminate_and_kill(running, clock_fn=clock_fn)
    for child in running:
        _clear_child_stop_and_busy_flags(child)


def _stop_child(child: _ChildState, clock_fn=time.monotonic, sleep_fn=time.sleep) -> None:
    """Cleanly stop a single running child, honoring .supervisor_stop/.supervisor_busy when configured."""
    if child.proc is None:
        _clear_child_stop_and_busy_flags(child)
        return
    _log(f"[{child.name}] Stopping {os.path.basename(child.script_path)}...")
    if child.stop_flag_path:
        _write_stop_flag(child.stop_flag_path)
        started = clock_fn()
        deadline = started + SUPERVISOR_STOP_GRACE_SECONDS
        max_deadline = started + SUPERVISOR_PROTECTED_STOP_TIMEOUT
        while child.proc is not None:
            if child.proc.poll() is not None:
                child.proc = None
                _clear_child_stop_and_busy_flags(child)
                return
            now = clock_fn()
            if _read_busy_phase(child.busy_flag_path) in _PROTECTED_BUSY_PHASES:
                deadline = max(deadline, min(now + 10.0, max_deadline))
            if now >= deadline:
                _log(f"[{child.name}] Graceful stop timed out — terminating...")
                break
            sleep_fn(min(POLL_INTERVAL_SECONDS, max(0.01, deadline - now)))
    _terminate_and_kill([child], clock_fn=clock_fn)
    _clear_child_stop_and_busy_flags(child)


def _begin_graceful_stop(
    child: _ChildState,
    restart_args,
    clock_fn=time.monotonic,
    sleep_fn=time.sleep,
    min_backoff: float = 5.0,
) -> None:
    """Initiate non-blocking graceful stop on a child (or synchronous fallback when no stop flag)."""
    args_copy = list(restart_args or [])
    settle = 0.0 if '--activate-shield' in args_copy else REBOOT_SETTLE_SECONDS
    if child.proc is None:
        child.active = True
        child.backoff = min_backoff
        child.wait_remaining = settle
        child.scheduled_run_at = None
        child.next_launch_args = args_copy
        child.error_retry_count = 0
        return
    if not child.stop_flag_path:
        _stop_child(child, clock_fn=clock_fn, sleep_fn=sleep_fn)
        child.active = True
        child.backoff = min_backoff
        child.wait_remaining = settle
        child.scheduled_run_at = None
        child.next_launch_args = args_copy
        child.error_retry_count = 0
        return
    if child.stopping_until is None:
        _write_stop_flag(child.stop_flag_path)
        started = clock_fn()
        child.stopping_started_at = started
        child.stopping_until = started + SUPERVISOR_STOP_GRACE_SECONDS
        _log(f"[{child.name}] Requested graceful stop (waiting for safe boundary)...")
    child.pending_restart_args = args_copy


def _consume_reboot_flag_payload(flag_path: str):
    """Return trigger file text (stripped) and remove flag_path if it exists, else None."""
    try:
        if not os.path.isfile(flag_path):
            return None
    except OSError:
        return None
    payload = ''
    try:
        with open(flag_path, 'r', encoding='utf-8') as f:
            payload = f.read().strip()
    except OSError:
        payload = ''
    try:
        os.remove(flag_path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        _log(f"[alt] Failed to remove trigger file {flag_path}: {exc}")
        return None
    return payload


def _consume_reboot_flag(flag_path: str) -> bool:
    """Return True and remove flag_path if it exists on disk."""
    return _consume_reboot_flag_payload(flag_path) is not None


def _consume_main_reboot_flag(flag_path: str):
    """Return main reboot mode and remove trigger file if present, else None.

    Returns one of:
      - 'start'       (auto-start -s + linked alt reboot)
      - 'paused'      (paused + linked alt reboot)
      - 'main_start'  (auto-start -s, main only — do NOT touch alt/tg)
      - 'main_paused' (paused, main only — do NOT touch alt/tg)
    """
    payload = _consume_reboot_flag_payload(flag_path)
    if payload is None:
        return None
    low = str(payload or '').strip().lower()
    if low in (
        'main', 'main_only', 'main-only', 'main_start', 'main-start', 'main:start',
        'only', 'only_start', 'only-start', str(EXIT_REBOOT_MAIN_ONLY_START),
    ):
        return 'main_start'
    if low in (
        'main_paused', 'main-paused', 'main:paused', 'main_pause', 'main:pause',
        'only_paused', 'only-paused', str(EXIT_REBOOT_MAIN_ONLY),
    ):
        return 'main_paused'
    if low in ('start', 'auto', '-s', str(EXIT_REBOOT_START)):
        return 'start'
    return 'paused'


def _parse_alt_trigger_args(payload: str) -> list:
    """Translate logs_alt/.reboot_alt payload into alt_main.py CLI launch arguments."""
    raw = str(payload or '').strip()
    low = raw.lower()
    if low == 'join_dget':
        return ['--join-alliance', 'DGET']
    if low.startswith('join_alliance:'):
        target = raw.split(':', 1)[1].strip()
        if target:
            return ['--join-alliance', target]
    if low == 'activate_shield':
        return ['--activate-shield']
    if low.startswith('activate_shield:'):
        prio = raw.split(':', 1)[1].strip()
        if prio:
            return ['--activate-shield', '--shield-priority', prio]
        return ['--activate-shield']
    return ['--share-location']


def _extract_shield_launch_args(launch_args) -> list:
    """Extract ['--activate-shield', ('--shield-priority', ...)] from launch_args if present."""
    if not launch_args:
        return []
    args_list = list(launch_args)
    if '--activate-shield' not in args_list:
        return []
    out = ['--activate-shield']
    for i, arg in enumerate(args_list):
        if arg == '--shield-priority' and i + 1 < len(args_list):
            val = str(args_list[i + 1]).strip()
            if val and not val.startswith('--'):
                out.extend(['--shield-priority', val])
            break
    return out


def _consume_run_vs_flag(flag_path: str):
    """Read and remove logs_alt/.run_vs_records, returning (slot, target_day, is_test) or None.

    Expects JSON ``{"slot": "<daily|sat_weekly|sun_close|contribute>", "target_day": "<optional>", "test": <optional bool>}``.
    Validates that `slot` is a non-empty string and falls back to `'auto'` (with
    `target_day=None`, `is_test=False`) if the file is empty or contains invalid/non-dict JSON.
    """
    payload = _consume_reboot_flag_payload(flag_path)
    if payload is None:
        return None
    if not payload:
        return 'auto', None, False
    try:
        data = json.loads(payload)
    except Exception:
        return 'auto', None, False
    if not isinstance(data, dict):
        return 'auto', None, False
    raw_slot = data.get('slot')
    slot = raw_slot.strip() if isinstance(raw_slot, str) and raw_slot.strip() else 'auto'
    raw_target = data.get('target_day')
    target_day = raw_target.strip() if isinstance(raw_target, str) and raw_target.strip() else None
    is_test = bool(data.get('test', False))
    return slot, target_day, is_test


def _extract_vs_launch_args(launch_args):
    """Extract VS Records CLI args from `launch_args`, returning `(vs_args, slot_name)`."""
    if not launch_args:
        return [], None
    args_list = list(launch_args)
    vs_args = []
    slot_name = None
    i = 0
    while i < len(args_list):
        arg = args_list[i]
        if arg == '--run-vs-records':
            if i + 1 < len(args_list) and not str(args_list[i + 1]).startswith('--'):
                slot_name = str(args_list[i + 1])
                vs_args.extend(['--run-vs-records', slot_name])
                i += 2
            else:
                slot_name = 'auto'
                vs_args.extend(['--run-vs-records', slot_name])
                i += 1
        elif arg == '--vs-target-day':
            if i + 1 < len(args_list) and not str(args_list[i + 1]).startswith('--'):
                vs_args.extend(['--vs-target-day', str(args_list[i + 1])])
                i += 2
            else:
                i += 1
        elif arg == '--vs-test':
            vs_args.append('--vs-test')
            i += 1
        else:
            i += 1
    if slot_name is None:
        return [], None
    return vs_args, slot_name


def _consume_run_dsb_flag(flag_path: str):
    """Read and remove logs_alt/.run_dsb_records, returning (slot, is_test, teams) or None."""
    payload = _consume_reboot_flag_payload(flag_path)
    if payload is None:
        return None
    if not payload:
        return 'auto', False, None
    try:
        data = json.loads(payload)
    except Exception:
        return 'auto', False, None
    if not isinstance(data, dict):
        return 'auto', False, None
    raw_slot = data.get('slot')
    slot = raw_slot.strip() if isinstance(raw_slot, str) and raw_slot.strip() else 'auto'
    is_test = bool(data.get('test', False))
    raw_teams = data.get('teams')
    teams = None
    if isinstance(raw_teams, list):
        cleaned = [str(t).strip().upper() for t in raw_teams if str(t).strip()]
        if cleaned:
            teams = cleaned
    elif isinstance(raw_teams, str) and raw_teams.strip():
        cleaned = [t.strip().upper() for t in raw_teams.split(',') if t.strip()]
        if cleaned:
            teams = cleaned
    return slot, is_test, teams


def _extract_dsb_launch_args(launch_args):
    """Extract DSB Records CLI args from `launch_args`, returning `(dsb_args, slot_name)`."""
    if not launch_args:
        return [], None
    args_list = list(launch_args)
    dsb_args = []
    slot_name = None
    i = 0
    while i < len(args_list):
        arg = args_list[i]
        if arg == '--run-dsb-records':
            if i + 1 < len(args_list) and not str(args_list[i + 1]).startswith('--'):
                slot_name = str(args_list[i + 1])
                dsb_args.extend(['--run-dsb-records', slot_name])
                i += 2
            else:
                slot_name = 'auto'
                dsb_args.extend(['--run-dsb-records', slot_name])
                i += 1
        elif arg == '--dsb-test':
            dsb_args.append('--dsb-test')
            i += 1
        elif arg == '--dsb-teams':
            if i + 1 < len(args_list) and not str(args_list[i + 1]).startswith('--'):
                dsb_args.extend(['--dsb-teams', str(args_list[i + 1])])
                i += 2
            else:
                i += 1
        else:
            i += 1
    if slot_name is None:
        return [], None
    return dsb_args, slot_name


def _prepare_alt_retry_args(child: _ChildState, now_epoch_fn=time.time) -> None:
    """Populate `child.next_launch_args` for an alt retry, respecting Sat/Sun 11:00 JST reset."""
    vs_args, slot_name = _extract_vs_launch_args(child.last_launch_args)
    dsb_args, _dsb_slot = _extract_dsb_launch_args(child.last_launch_args)
    shield_args = _extract_shield_launch_args(child.last_launch_args)
    if not vs_args:
        if dsb_args:
            child.next_launch_args = list(dsb_args) + list(shield_args)
            _log(
                f"[alt] Preserving DSB args ({' '.join(child.next_launch_args)}) "
                f"for retry #{child.error_retry_count}."
            )
            return
        if shield_args:
            child.next_launch_args = list(shield_args)
        else:
            child.next_launch_args = []
        return
    now_jst = datetime.fromtimestamp(float(now_epoch_fn()), JST)
    is_weekend_post_11 = now_jst.isoweekday() in (6, 7) and now_jst.hour >= 11
    is_pre11_slot = (
        slot_name in ('sat_weekly', 'sun_close')
        or (slot_name == 'auto' and now_jst.hour == 11)
    )
    if is_weekend_post_11 and is_pre11_slot:
        child.next_launch_args = list(dsb_args) + list(shield_args)
        _log(
            f"[alt] Dropping VS args ({' '.join(vs_args)}) on retry #{child.error_retry_count} — "
            f"past 11:00 JST reset ({now_jst.strftime('%a %H:%M')} JST); retrying plain alt_main.py."
        )
    else:
        child.next_launch_args = list(vs_args) + list(dsb_args) + list(shield_args)
        _log(f"[alt] Preserving VS args ({' '.join(child.next_launch_args)}) for retry #{child.error_retry_count}.")


def _is_finite_number(val) -> bool:
    return _shared_is_finite_number(val)


def _load_alt_merge_gap_seconds(config_path: str) -> float:
    """Read schedule_merge_minutes from alt account(s) in config.py (default 15m = 900s)."""
    accounts = _load_config_accounts(config_path, log_error=False)
    if not accounts:
        return ALT_SCHEDULE_MERGE_GAP_SECONDS
    vals = []
    for acc in accounts:
        if isinstance(acc, dict) and acc.get('mode') == 'alt':
            raw = acc.get('schedule_merge_minutes')
            if _is_finite_number(raw):
                vals.append(max(0.0, float(raw) * 60.0))
    if vals:
        return min(vals)
    return ALT_SCHEDULE_MERGE_GAP_SECONDS


def _load_alt_interval_seconds(config_path: str) -> float:
    """Read interval_hours from alt account(s) in config.py (default 5h = 18000s)."""
    accounts = _load_config_accounts(config_path, log_error=False)
    if not accounts:
        return DEFAULT_ALT_FALLBACK_INTERVAL_SECONDS
    vals = []
    for acc in accounts:
        if isinstance(acc, dict) and acc.get('mode') == 'alt':
            raw = acc.get('interval_hours')
            if _is_finite_number(raw) and float(raw) > 0:
                vals.append(float(raw) * 3600.0)
    if vals:
        return min(vals)
    return DEFAULT_ALT_FALLBACK_INTERVAL_SECONDS


def _load_alt_shield_config(config_path: str) -> dict:
    """Pure-stdlib normalization of alt account's shield schedule from config.py."""
    if not config_path:
        norm = _shared_normalize_shield_config({})
    else:
        accounts = _load_config_accounts(config_path, log_error=False)
        alt_acc = None
        if accounts:
            for acc in accounts:
                if isinstance(acc, dict) and str(acc.get('mode', '')).strip().lower() == 'alt':
                    alt_acc = acc
                    break
        norm = _shared_extract_account_shield_config(alt_acc)
    return {
        'enabled': bool(norm['enabled']),
        'weekdays': list(norm['weekdays']),
        'time': norm['time'],
        'valid_until': norm['valid_until'],
        'pre_wait_minutes': int(norm['pre_wait_minutes']),
    }


def _load_shield_state(shield_state_path: str) -> dict:
    if not shield_state_path:
        return {'completed_slots': {}, 'suppressed_slots': {}}
    data = _ShieldStateStore(shield_state_path).load()
    return {
        'completed_slots': data.get('completed_slots', {}),
        'suppressed_slots': data.get('suppressed_slots', {}),
    }


def _has_due_alt_shield(
    config_path: str,
    shield_state_path: str,
    now_epoch: float,
    allow_pre_wait: bool = True,
) -> bool:
    """Return True iff alt has an enabled, uncompleted due (or pre-wait) shield window in JST."""
    cfg = _load_alt_shield_config(config_path)
    if not cfg.get('enabled'):
        return False

    class _DelegatedStateStore:
        def load(self):
            return _load_shield_state(shield_state_path)

    jst = datetime.fromtimestamp(float(now_epoch), JST)
    due = _shared_resolve_due_shield_slot(
        jst,
        cfg,
        state_store=_DelegatedStateStore(),
        forced=False,
        allow_pre_wait=allow_pre_wait,
    )
    return due is not None


def _has_blocking_alt_defer(next_run_path: str, now_epoch: float) -> bool:
    """Return True if .next_run holds an active Maintenance/Logout defer entry beyond now_epoch."""
    if not next_run_path:
        return False
    status, data = _read_next_run_json_once(next_run_path)
    if status != 'ok' or not isinstance(data, dict):
        return False
    entries = _extract_schedule_entries_from_data(data)
    if not entries:
        return False
    now_ep = float(now_epoch)
    for entry in entries:
        if float(entry.get('ts', 0.0)) <= now_ep:
            continue
        reason_low = str(entry.get('reason', '')).lower()
        if 'maintenance' in reason_low or 'logout' in reason_low:
            return True
    return False


def _default_alt_crash_report(alt_script: str, rc: int, cwd: str) -> None:
    """Invoke alt_main.py --crash-report to capture screenshot & notify Telegram."""
    cmd = [sys.executable, alt_script, '--crash-report', f'exit code {rc}']
    _log(f"[alt] Capturing crash screenshot & sending report (code={rc})...")
    try:
        subprocess.run(cmd, cwd=cwd, timeout=ALT_CRASH_REPORT_TIMEOUT)
    except Exception as exc:
        _log(f"[alt] Crash report helper failed ({exc}).")


def _normalize_schedule_entries(entries_or_runs):
    """Normalize schedule items (entry dicts or float timestamps) into sorted entry dicts."""
    return _shared_normalize_schedule_entries(entries_or_runs)


def _combine_schedule_reasons(*reasons) -> str:
    """Split reasons on ' + ', deduplicate case-insensitively preserving order, and join with ' + '."""
    return _shared_combine_schedule_reasons(*reasons)


def _strip_reboot_from_entries(entries):
    """Remove pure 'reboot' entries and strip 'reboot' from any combined reason."""
    return _shared_strip_reason_from_entries(entries, 'reboot')


def _collapse_merged_entries(
    entries_or_runs,
    merge_gap_seconds: float = ALT_SCHEDULE_MERGE_GAP_SECONDS,
):
    """Collapse entries within each merge window into a single post-merge entry with combined reasons."""
    return _shared_collapse_merged_entries(
        entries_or_runs, merge_gap_seconds=merge_gap_seconds, pin_tie_window=1.0
    )


def _extract_schedule_entries_from_data(data):
    """Extract normalized schedule entries from a parsed .next_run payload."""
    return _shared_extract_schedule_entries_from_data(data, include_run_at_fallback=False)


def _write_schedule_queue(
    next_run_path: str,
    runs,
    now_epoch: float,
    merge_gap_seconds: float = ALT_SCHEDULE_MERGE_GAP_SECONDS,
) -> None:
    """Atomically write remaining scheduled entries/runs to next_run_path, or remove if empty."""
    abs_path = os.path.abspath(next_run_path)
    _shared_write_schedule_queue(
        abs_path,
        runs,
        now_epoch,
        merge_gap_seconds=merge_gap_seconds,
        remove_if_empty=True,
        on_remove_error=lambda exc: _log(f"[alt] Failed to remove .next_run {abs_path}: {exc}"),
    )


def _select_merged_next_run(entries_or_runs, merge_gap_seconds: float = ALT_SCHEDULE_MERGE_GAP_SECONDS):
    """Pick the next launch timestamp from sorted entries anchored at the earliest slot."""
    return _shared_select_merged_next_run(entries_or_runs, merge_gap_seconds=merge_gap_seconds)


def _peek_next_run_schedule(
    next_run_path: str,
    now_epoch_fn=time.time,
    merge_gap_seconds: float = ALT_SCHEDULE_MERGE_GAP_SECONDS,
):
    """Inspect logs_alt/.next_run and return (delay_seconds, next_run_at, queue_len).

    For queue-format files (`scheduled_entries` / `scheduled_runs`), the file is
    kept on disk with all recorded slots intact; supervisor merges slots within
    `[first, first + merge_gap_seconds)` subject to `pin` rules when selecting
    `next_run_at`, and `_pop_scheduled_run` removes slots up through `next_run_at`
    once that launch fires. Legacy single-shot files (`delay_seconds` only) are
    consumed immediately.
    """
    try:
        if not os.path.isfile(next_run_path):
            return None, None, 0
    except OSError:
        return None, None, 0

    try:
        with open(next_run_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError('expected JSON object')

        entries = _extract_schedule_entries_from_data(data)
        if entries:
            now_ep = float(now_epoch_fn())
            file_gap = data.get('merge_gap_seconds')
            effective_gap = (
                max(0.0, float(file_gap))
                if _is_finite_number(file_gap)
                else max(0.0, float(merge_gap_seconds))
            )
            next_ts, _ = _select_merged_next_run(entries, merge_gap_seconds=effective_gap)
            delay = max(0.0, next_ts - now_ep)
            return delay, next_ts, len(entries)

        val = data.get('delay_seconds')
        if _is_finite_number(val):
            delay = max(0.0, float(val))
            try:
                os.remove(next_run_path)
            except OSError:
                pass
            return delay, None, 1

        raise ValueError('missing scheduled_runs and delay_seconds')
    except Exception as exc:
        _log(f"[alt] Could not parse .next_run ({exc}) — using fallback backoff.")
        try:
            os.remove(next_run_path)
        except OSError:
            pass
        return None, None, 0


def _pop_scheduled_run(next_run_path: str, target_run_at=None, now_epoch_fn=time.time) -> int:
    """Remove the launched timestamp (and any due/past timestamps) from logs_alt/.next_run.

    Preserves `scheduled_entries` metadata (`reason`, `pin`) on remaining entries.
    Returns the number of future timestamps remaining in the file.
    """
    try:
        if not os.path.isfile(next_run_path):
            return 0
        with open(next_run_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        return 0

    entries = _extract_schedule_entries_from_data(data)
    if entries is None:
        return 0

    now_ep = float(now_epoch_fn())
    if not entries:
        _write_schedule_queue(next_run_path, [], now_ep)
        return 0

    cutoff = now_ep
    if target_run_at is not None and _is_finite_number(target_run_at):
        cutoff = max(cutoff, float(target_run_at) + 1.0)

    remaining = [entry for entry in entries if entry['ts'] > cutoff]
    if len(remaining) == len(entries) and target_run_at is not None:
        # Fallback: drop the earliest entry if clock skew left it slightly above cutoff.
        remaining = entries[1:]
    remaining = _strip_reboot_from_entries(remaining)

    file_gap = data.get('merge_gap_seconds')
    eff_gap = (
        max(0.0, float(file_gap))
        if _is_finite_number(file_gap)
        else ALT_SCHEDULE_MERGE_GAP_SECONDS
    )
    _write_schedule_queue(next_run_path, remaining, now_ep, merge_gap_seconds=eff_gap)
    return len(remaining)


def _read_next_run_json_once(next_run_path: str):
    """Read logs_alt/.next_run once and return (status, data) where status in {'missing', 'corrupt', 'ok'}."""
    return _shared_read_next_run_json_once(next_run_path)


def _prune_expired_scheduled_runs(
    next_run_path: str,
    now_epoch_fn=time.time,
    strip_reboot: bool = False,
    _preloaded=_UNSET,
):
    """Inspect logs_alt/.next_run, drop expired timestamps (<= now), and preserve future ones.

    Preserves `scheduled_entries` metadata (`reason`, `pin`) on remaining entries.
    When `strip_reboot=True`, also strips any pending `'reboot'` entry/marker.
    Legacy single-shot files without `scheduled_runs`/`scheduled_entries` (or corrupt files)
    are removed. Returns `(removed_count, remaining_count)`.
    """
    if not next_run_path:
        return 0, 0
    if _preloaded is _UNSET:
        status, data = _read_next_run_json_once(next_run_path)
    else:
        status, data = _preloaded
    if status == 'missing':
        return 0, 0
    if status == 'corrupt':
        _consume_reboot_flag(next_run_path)
        return 1, 0

    entries = _extract_schedule_entries_from_data(data)
    if entries is None:
        _consume_reboot_flag(next_run_path)
        return 1, 0

    now_ep = float(now_epoch_fn())
    remaining = [entry for entry in entries if entry['ts'] > now_ep]
    stripped = False
    if strip_reboot:
        after_strip = _strip_reboot_from_entries(remaining)
        stripped = (after_strip != remaining)
        remaining = after_strip
    removed = len(entries) - len(remaining)
    if removed > 0 or stripped or not remaining:
        file_gap = data.get('merge_gap_seconds')
        eff_gap = (
            max(0.0, float(file_gap))
            if _is_finite_number(file_gap)
            else ALT_SCHEDULE_MERGE_GAP_SECONDS
        )
        _write_schedule_queue(next_run_path, remaining, now_ep, merge_gap_seconds=eff_gap)
    return removed, len(remaining)


def _resolve_alt_reboot_wait(
    base_delay: float,
    next_run_path: str,
    now_epoch_fn=time.time,
    merge_gap_seconds: float = ALT_SCHEDULE_MERGE_GAP_SECONDS,
    _preloaded=_UNSET,
):
    """Return `(effective_delay, merged_run_at)` for a delayed alt launch.

    When `base_delay > 0` and `logs_alt/.next_run` contains:
    - a `pin=True` entry inside `(now, now + base_delay)`, shorten the wait to
      hit the earliest such pinned entry (floored at `REBOOT_SETTLE_SECONDS` so
      `main.py` launches first), or
    - future scheduled slot(s) inside `[now + base_delay, now + base_delay + merge_gap_seconds)`,
      coalesce the launch forward to the latest slot in that window unless a
      `pin=True` entry exists in that window, in which case stop at the earliest
      `pin=True` entry and never skip past it.
    """
    delay = max(0.0, float(base_delay))
    if delay <= 0.0:
        return 0.0, None
    if _preloaded is _UNSET:
        status, data = _read_next_run_json_once(next_run_path)
    else:
        status, data = _preloaded
    if status != 'ok':
        return delay, None

    entries = _extract_schedule_entries_from_data(data)
    if not entries:
        return delay, None
    entries = _strip_reboot_from_entries(entries)
    if not entries:
        return delay, None

    now_ep = float(now_epoch_fn())
    base_ts = now_ep + delay
    for entry in entries:
        ts = entry['ts']
        if entry['pin'] and now_ep < ts < base_ts:
            return max(REBOOT_SETTLE_SECONDS, ts - now_ep), ts

    file_gap = data.get('merge_gap_seconds')
    effective_gap = (
        max(0.0, float(file_gap))
        if _is_finite_number(file_gap)
        else max(0.0, float(merge_gap_seconds))
    )
    if effective_gap <= 0.0:
        return delay, None

    chosen = None
    for entry in entries:
        ts = entry['ts']
        if ts < base_ts:
            continue
        if (ts - base_ts) < effective_gap:
            chosen = ts
            if entry['pin']:
                break
        else:
            break

    if chosen is None:
        return delay, None
    return max(delay, chosen - now_ep), chosen


def _find_recently_missed_pin_entry(
    next_run_path: str,
    now_epoch_fn=time.time,
    grace_seconds: float = MISSED_PIN_GRACE_SECONDS,
    _preloaded=_UNSET,
):
    """Return the earliest pin=True entry missed within [0, grace_seconds] before now, or None."""
    if not next_run_path:
        return None
    if _preloaded is _UNSET:
        status, data = _read_next_run_json_once(next_run_path)
    else:
        status, data = _preloaded
    if status != 'ok':
        return None
    entries = _extract_schedule_entries_from_data(data)
    if not entries:
        return None
    cleaned = _strip_reboot_from_entries(entries)
    now_ep = float(now_epoch_fn())
    grace = max(0.0, float(grace_seconds))
    for entry in cleaned:
        if not entry['pin']:
            continue
        age = now_ep - entry['ts']
        if 0.0 <= age <= grace:
            return entry
    return None


def _record_reboot_schedule_entry(
    next_run_path: str,
    target_ts: float,
    now_epoch: float,
    merge_gap_seconds: float = ALT_SCHEDULE_MERGE_GAP_SECONDS,
    base_delay: float = 0.0,
    missed_pin_reason=None,
    force_pin: bool = False,
    _preloaded=_UNSET,
):
    """Write a single post-merge 'reboot' entry at target_ts into logs_alt/.next_run.

    - Strips any prior 'reboot' marker so there is never more than one 'reboot' entry.
    - Absorbs earlier unpinned slots within `merge_gap_seconds` of `target_ts`,
      same-second slots, and any nearby slots inside the reboot merge window into
      the single target_ts entry with combined reasons (e.g. 'reboot + Gather').
    - Pure `reboot` (and `reboot` absorbing only unpinned slots) has `pin=False`;
      only merging with a `pin=True` slot or `force_pin=True` (recently missed pin)
      sets `pin=True`.
    - Collapses all remaining entries via `_collapse_merged_entries` so `.next_run`
      only stores post-merge timestamps with combined reasons.
    """
    if not next_run_path:
        return []
    now_ep = float(now_epoch)
    target = float(target_ts)
    gap = max(0.0, float(merge_gap_seconds))
    existing_entries = []
    if _preloaded is _UNSET:
        status, data = _read_next_run_json_once(next_run_path)
    else:
        status, data = _preloaded
    if status == 'ok' and isinstance(data, dict):
        file_gap = data.get('merge_gap_seconds')
        if _is_finite_number(file_gap):
            gap = max(0.0, float(file_gap))
        extracted = _extract_schedule_entries_from_data(data)
        if extracted:
            existing_entries = extracted

    future_clean = _strip_reboot_from_entries([e for e in existing_entries if e['ts'] > now_ep])
    before_entries = []
    after_entries = []
    absorbed_reasons = []
    if missed_pin_reason:
        absorbed_reasons.append(missed_pin_reason)
    hit_pin = bool(force_pin)
    base_d = max(0.0, float(base_delay))
    window_end = (now_ep + base_d + gap) if base_d > 0.0 else (target + gap)

    for entry in future_clean:
        ts = entry['ts']
        if entry['pin'] and ts <= target - 1.0:
            before_entries.append(entry)
        elif (not entry['pin']) and ts < target:
            if (target - ts) < gap:
                absorbed_reasons.append(entry['reason'])
            else:
                before_entries.append(entry)
        elif abs(ts - target) < 1.0:
            absorbed_reasons.append(entry['reason'])
            if entry['pin']:
                hit_pin = True
        elif (not hit_pin) and ts < window_end and (ts - target) < gap:
            absorbed_reasons.append(entry['reason'])
            if entry['pin']:
                hit_pin = True
        else:
            after_entries.append(entry)

    reboot_entry = {
        'ts': target,
        'reason': _combine_schedule_reasons('reboot', *absorbed_reasons),
        'pin': bool(hit_pin),
    }
    final_entries = (
        _collapse_merged_entries(before_entries, merge_gap_seconds=gap)
        + [reboot_entry]
        + _collapse_merged_entries(after_entries, merge_gap_seconds=gap)
    )
    _write_schedule_queue(next_run_path, final_entries, now_ep, merge_gap_seconds=gap)
    return final_entries


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {mins}m"
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


class Supervisor:
    """Manages supervised child processes (tg_gateway.py, main.py, alt_main.py)."""

    def __init__(
        self,
        args: argparse.Namespace,
        spawn_child,
        is_mocked_spawn: bool,
        repo_root: str,
        sleep_fn=time.sleep,
        clock_fn=time.monotonic,
        exists_fn=os.path.isfile,
        has_alt_fn=None,
        poll_interval: float = POLL_INTERVAL_SECONDS,
        alt_reboot_delay: float = None,
        alt_reboot_flag_path: str = None,
        alt_next_run_path: str = None,
        alt_error_retry_delay: float = ALT_ERROR_RETRY_DELAY_SECONDS,
        now_epoch_fn=time.time,
        alt_crash_report_fn=None,
        alt_run_vs_flag_path: str = None,
        alt_run_dsb_flag_path: str = None,
        alt_reload_schedule_flag_path: str = None,
        alt_shield_state_path: str = None,
        alt_stop_flag_path: str = None,
        main_stop_flag_path: str = None,
        alt_busy_flag_path: str = None,
        main_busy_flag_path: str = None,
        enable_tg_gateway: bool = None,
        has_tg_fn=None,
        main_reboot_flag_path: str = None,
        tg_stop_flag_path: str = None,
        ipc_env: dict = None,
    ) -> None:
        self.args = args
        self.spawn_child = spawn_child
        self.is_mocked_spawn = bool(is_mocked_spawn)
        self.repo_root = repo_root
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn
        self.exists_fn = exists_fn
        self.has_alt_fn = has_alt_fn
        self.has_tg_fn = has_tg_fn
        self.now_epoch_fn = now_epoch_fn
        self.alt_crash_report_fn = alt_crash_report_fn

        self.main_script = os.path.join(repo_root, 'main.py')
        self.alt_script = os.path.join(repo_root, 'alt_main.py')
        self.tg_script = os.path.join(repo_root, 'tg_gateway.py')
        self.config_path = os.path.join(repo_root, 'config.py')

        default_main_dir = None if is_mocked_spawn else os.path.join(repo_root, 'logs')
        default_alt_dir = None if is_mocked_spawn else os.path.join(repo_root, 'logs_alt')

        self.flag_path = alt_reboot_flag_path or (
            os.path.join(default_alt_dir, '.reboot_alt') if default_alt_dir else ''
        )
        self.run_vs_flag_path = alt_run_vs_flag_path or (
            os.path.join(default_alt_dir, '.run_vs_records') if default_alt_dir else ''
        )
        self.run_dsb_flag_path = alt_run_dsb_flag_path or (
            os.path.join(default_alt_dir, '.run_dsb_records') if default_alt_dir else ''
        )
        self.reload_schedule_flag_path = alt_reload_schedule_flag_path or (
            os.path.join(default_alt_dir, '.reload_alt_schedule') if default_alt_dir else ''
        )
        self.next_run_path = alt_next_run_path or (
            os.path.join(default_alt_dir, '.next_run') if default_alt_dir else ''
        )
        self.shield_state_path = (
            alt_shield_state_path
            if alt_shield_state_path is not None
            else (os.path.join(default_alt_dir, 'shield_state.json') if default_alt_dir else '')
        )
        self.alt_stop_path = (
            alt_stop_flag_path
            if alt_stop_flag_path is not None
            else (os.path.join(default_alt_dir, '.supervisor_stop') if default_alt_dir else '')
        )
        self.alt_busy_path = (
            alt_busy_flag_path
            if alt_busy_flag_path is not None
            else (os.path.join(default_alt_dir, '.supervisor_busy') if default_alt_dir else '')
        )
        self.main_stop_path = (
            main_stop_flag_path
            if main_stop_flag_path is not None
            else (os.path.join(default_main_dir, '.supervisor_stop') if default_main_dir else '')
        )
        self.main_busy_path = (
            main_busy_flag_path
            if main_busy_flag_path is not None
            else (os.path.join(default_main_dir, '.supervisor_busy') if default_main_dir else '')
        )
        self.main_reboot_flag_path = (
            main_reboot_flag_path
            if main_reboot_flag_path is not None
            else (os.path.join(default_main_dir, '.reboot_main') if default_main_dir else '')
        )
        self.tg_stop_path = (
            tg_stop_flag_path
            if tg_stop_flag_path is not None
            else (os.path.join(default_main_dir, '.supervisor_stop_tg') if default_main_dir else '')
        )

        self.min_backoff = max(0.0, float(args.min_backoff))
        self.max_backoff = max(self.min_backoff, float(args.max_backoff))
        self.stable_seconds = max(0.0, float(args.stable_seconds))
        self.poll_step = max(0.01, float(poll_interval))
        self.error_retry_delay = max(0.0, float(alt_error_retry_delay))
        if alt_reboot_delay is None:
            self.alt_delay = max(0.0, float(getattr(args, 'alt_reboot_delay', ALT_REBOOT_DELAY_SECONDS)))
        else:
            self.alt_delay = max(0.0, float(alt_reboot_delay))

        self.no_alt = bool(getattr(args, 'no_alt', False))
        self.alt_only = bool(getattr(args, 'alt_only', False))
        self.no_tg = bool(getattr(args, 'no_tg', False))
        self._enable_tg_override = enable_tg_gateway
        self._explicit_ipc_env = dict(ipc_env) if ipc_env is not None else None
        self.ipc_env = {}

        self.children = []
        self.tg_child = None
        self.main_child = None
        self.alt_child = None
        self.final_rc = 0
        self.prev_after_sleep = None
        self.last_log_cleanup_epoch = 0.0

    def _resolve_tg_enabled(self) -> bool:
        if self._enable_tg_override is not None:
            return bool(self._enable_tg_override)
        if self.no_tg:
            return False
        if self.is_mocked_spawn:
            return False
        tg_script_exists = bool(self.exists_fn(self.tg_script))
        if not tg_script_exists:
            return False
        if self.has_tg_fn is not None:
            return bool(self.has_tg_fn(self.config_path))
        return bool(self.exists_fn(self.config_path)) and _has_telegram_token(self.config_path)

    def _setup_ipc_env(self) -> None:
        if self._explicit_ipc_env is not None:
            self.ipc_env = dict(self._explicit_ipc_env)
            return
        self.ipc_env = {
            _ENV_IPC_TOKEN: _generate_ipc_token(),
            _ENV_MAIN_IPC_PORT: str(_allocate_loopback_port()),
            _ENV_TG_IPC_PORT: str(_allocate_loopback_port()),
        }

    def _run_alt_crash_report(self, script_path: str, rc: int) -> None:
        if self.alt_crash_report_fn is not None:
            try:
                self.alt_crash_report_fn(script_path, rc)
            except Exception as exc:
                _log(f"[alt] Crash report callback failed ({exc}).")
        elif not self.is_mocked_spawn:
            _default_alt_crash_report(script_path, rc, self.repo_root)

    def _build_children(self) -> bool:
        alt_script_exists = bool(self.exists_fn(self.alt_script))
        if self.has_alt_fn is not None:
            alt_configured = bool(self.has_alt_fn(self.config_path))
        else:
            alt_configured = bool(self.exists_fn(self.config_path)) and _has_alt_accounts(self.config_path)
        alt_ready = alt_script_exists and alt_configured

        tg_enabled = self._resolve_tg_enabled()
        if tg_enabled:
            self._setup_ipc_env()
            self.tg_child = _ChildState(
                name='tg',
                script_path=self.tg_script,
                handles_reboot_codes=False,
                auto_start=False,
                backoff=self.min_backoff,
                stop_flag_path=self.tg_stop_path,
                busy_flag_path='',
            )
            self.children.append(self.tg_child)
        elif self.no_tg:
            _log('[tg] tg_gateway supervision disabled (--no-tg).')

        if self.alt_only:
            if not alt_ready:
                _log(
                    "[alt] --alt-only requested, but alt_main.py or a 'mode': 'alt' "
                    "account in config.py was not found — exiting 1."
                )
                return False
            self.alt_child = _ChildState(
                name='alt',
                script_path=self.alt_script,
                handles_reboot_codes=False,
                auto_start=False,
                backoff=self.min_backoff,
                stop_flag_path=self.alt_stop_path,
                busy_flag_path=self.alt_busy_path,
            )
            self.children.append(self.alt_child)
            return True

        self.main_child = _ChildState(
            name='main',
            script_path=self.main_script,
            handles_reboot_codes=True,
            auto_start=bool(self.args.start),
            backoff=self.min_backoff,
            stop_flag_path=self.main_stop_path,
            busy_flag_path=self.main_busy_path,
        )
        self.children.append(self.main_child)

        if self.no_alt:
            _log('[alt] Alt supervision disabled (--no-alt).')
        elif alt_ready:
            self.alt_child = _ChildState(
                name='alt',
                script_path=self.alt_script,
                handles_reboot_codes=False,
                auto_start=False,
                backoff=self.min_backoff,
                stop_flag_path=self.alt_stop_path,
                busy_flag_path=self.alt_busy_path,
            )
            self.children.append(self.alt_child)
        else:
            _log("[alt] Skipping alt supervision (alt_main.py missing or no 'mode': 'alt' account in config.py).")
        return True

    def _startup(self) -> bool:
        if _LOG_FILE_PATH:
            removed_logs = _cleanup_old_supervisor_logs(_LOG_FILE_PATH, now=self.now_epoch_fn())
            if removed_logs > 0:
                _log(
                    f"Cleanup: removed {removed_logs} rotated supervisor log(s) older than "
                    f"{int(SUPERVISOR_LOG_RETENTION_DAYS)} days."
                )
        _log(
            f"Supervisor started (pid={os.getpid()}, start={bool(getattr(self.args, 'start', False))}, "
            f"no_alt={self.no_alt}, alt_only={self.alt_only}, no_tg={self.no_tg})."
        )
        self.last_log_cleanup_epoch = float(self.now_epoch_fn())

        if not self._build_children():
            return False

        for child in self.children:
            _clear_child_stop_and_busy_flags(child)

        if _consume_reboot_flag(self.flag_path):
            _log('[alt] Removed stale .reboot_alt trigger file at startup.')
        if _consume_run_vs_flag(self.run_vs_flag_path) is not None:
            _log('[alt] Removed stale .run_vs_records trigger file at startup.')
        if _consume_run_dsb_flag(self.run_dsb_flag_path) is not None:
            _log('[alt] Removed stale .run_dsb_records trigger file at startup.')
        if _consume_reboot_flag(self.reload_schedule_flag_path):
            _log('[alt] Removed stale .reload_alt_schedule trigger file at startup.')
        if _consume_main_reboot_flag(self.main_reboot_flag_path) is not None:
            _log('[main] Removed stale .reboot_main trigger file at startup.')

        startup_snap = _read_next_run_json_once(self.next_run_path)
        missed_pin_startup = _find_recently_missed_pin_entry(
            self.next_run_path, now_epoch_fn=self.now_epoch_fn, _preloaded=startup_snap
        )
        removed_n, remaining_n = _prune_expired_scheduled_runs(
            self.next_run_path, now_epoch_fn=self.now_epoch_fn, _preloaded=startup_snap
        )
        if removed_n > 0 or remaining_n > 0:
            _log(
                f"[alt] Checked .next_run at startup: removed {removed_n} expired slot(s), "
                f"{remaining_n} future slot(s) kept."
            )
        if (not self.alt_only) and self.alt_child is not None and self.alt_delay > 0.0:
            eff_gap = _load_alt_merge_gap_seconds(self.config_path)
            post_prune_snap = (
                startup_snap
                if (removed_n == 0 and remaining_n > 0)
                else (('missing', None) if remaining_n == 0 else _read_next_run_json_once(self.next_run_path))
            )
            if missed_pin_startup is not None:
                eff_delay = REBOOT_SETTLE_SECONDS
                now_ep = float(self.now_epoch_fn())
                target_ts = now_ep + eff_delay
                _record_reboot_schedule_entry(
                    self.next_run_path,
                    target_ts=target_ts,
                    now_epoch=now_ep,
                    merge_gap_seconds=eff_gap,
                    base_delay=eff_delay,
                    missed_pin_reason=missed_pin_startup['reason'],
                    force_pin=True,
                    _preloaded=post_prune_snap,
                )
                self.alt_child.wait_remaining = eff_delay
                self.alt_child.scheduled_run_at = target_ts
                missed_ts_str = datetime.fromtimestamp(missed_pin_startup['ts']).strftime('%H:%M:%S')
                reason_label = missed_pin_startup['reason'] or 'pinned slot'
                _log(
                    f"[alt] Recently missed pinned slot '{reason_label}' at {missed_ts_str} "
                    f"— shortening alt launch delay to {eff_delay:.0f}s."
                )
            else:
                eff_delay, merged_run_at = _resolve_alt_reboot_wait(
                    self.alt_delay,
                    self.next_run_path,
                    now_epoch_fn=self.now_epoch_fn,
                    merge_gap_seconds=eff_gap,
                    _preloaded=post_prune_snap,
                )
                now_ep = float(self.now_epoch_fn())
                target_ts = merged_run_at if merged_run_at is not None else (now_ep + eff_delay)
                _record_reboot_schedule_entry(
                    self.next_run_path,
                    target_ts=target_ts,
                    now_epoch=now_ep,
                    merge_gap_seconds=eff_gap,
                    base_delay=self.alt_delay,
                    _preloaded=post_prune_snap,
                )
                self.alt_child.wait_remaining = eff_delay
                self.alt_child.scheduled_run_at = target_ts
                if merged_run_at is not None:
                    merged_ts_str = datetime.fromtimestamp(merged_run_at).strftime('%H:%M:%S')
                    _log(
                        f"[alt] Delaying initial alt_main.py launch by {eff_delay:.0f}s "
                        f"({_format_duration(eff_delay)}) — merged with nearby .next_run slot "
                        f"at {merged_ts_str} (base {self.alt_delay:.0f}s)."
                    )
                else:
                    _log(f"[alt] Delaying initial alt_main.py launch by {self.alt_delay:.0f}s after main starts.")
        return True

    def _handle_linked_alt_reboot(self) -> None:
        alt_child = self.alt_child
        if alt_child is None:
            return
        linked_snap = _read_next_run_json_once(self.next_run_path)
        missed_pin_linked = _find_recently_missed_pin_entry(
            self.next_run_path, now_epoch_fn=self.now_epoch_fn, _preloaded=linked_snap
        )
        removed_n, remaining_n = _prune_expired_scheduled_runs(
            self.next_run_path, now_epoch_fn=self.now_epoch_fn, _preloaded=linked_snap
        )
        if removed_n > 0:
            _log(
                f"[alt] Pruned {removed_n} expired slot(s) from .next_run "
                f"({remaining_n} future slot(s) kept)."
            )
        _stop_child(alt_child, clock_fn=self.clock_fn, sleep_fn=self.sleep_fn)
        alt_child.active = True
        alt_child.backoff = self.min_backoff
        alt_child.stopping_started_at = None
        alt_child.stopping_until = None
        alt_child.pending_restart_args = None
        base_wait = REBOOT_SETTLE_SECONDS + self.alt_delay
        if self.alt_delay > 0.0 and missed_pin_linked is not None:
            eff_gap = _load_alt_merge_gap_seconds(self.config_path)
            eff_wait = REBOOT_SETTLE_SECONDS
            now_ep = float(self.now_epoch_fn())
            target_ts = now_ep + eff_wait
            _record_reboot_schedule_entry(
                self.next_run_path,
                target_ts=target_ts,
                now_epoch=now_ep,
                merge_gap_seconds=eff_gap,
                base_delay=eff_wait,
                missed_pin_reason=missed_pin_linked['reason'],
                force_pin=True,
            )
            alt_child.wait_remaining = eff_wait
            alt_child.scheduled_run_at = target_ts
            alt_child.next_launch_args = (
                list(alt_child.pending_shield_args or ['--activate-shield'])
                if alt_child.pending_shield_request
                else []
            )
            alt_child.error_retry_count = 0
            missed_ts_str = datetime.fromtimestamp(missed_pin_linked['ts']).strftime('%H:%M:%S')
            reason_label = missed_pin_linked['reason'] or 'pinned slot'
            _log(
                f"[alt] Recently missed pinned slot '{reason_label}' at {missed_ts_str} "
                f"— shortening linked alt launch delay to {eff_wait:.0f}s."
            )
            return

        if self.alt_delay > 0.0:
            eff_gap = _load_alt_merge_gap_seconds(self.config_path)
            post_stop_snap = _read_next_run_json_once(self.next_run_path)
            eff_wait, merged_run_at = _resolve_alt_reboot_wait(
                base_wait,
                self.next_run_path,
                now_epoch_fn=self.now_epoch_fn,
                merge_gap_seconds=eff_gap,
                _preloaded=post_stop_snap,
            )
            now_ep = float(self.now_epoch_fn())
            target_ts = merged_run_at if merged_run_at is not None else (now_ep + eff_wait)
            _record_reboot_schedule_entry(
                self.next_run_path,
                target_ts=target_ts,
                now_epoch=now_ep,
                merge_gap_seconds=eff_gap,
                base_delay=base_wait,
                _preloaded=post_stop_snap,
            )
        else:
            eff_wait, merged_run_at, target_ts = base_wait, None, None
        alt_child.wait_remaining = eff_wait
        alt_child.scheduled_run_at = target_ts
        alt_child.next_launch_args = (
            list(alt_child.pending_shield_args or ['--activate-shield'])
            if alt_child.pending_shield_request
            else []
        )
        alt_child.error_retry_count = 0
        if merged_run_at is not None:
            merged_ts_str = datetime.fromtimestamp(merged_run_at).strftime('%H:%M:%S')
            _log(
                f"[alt] Linked reboot with main — relaunching in "
                f"{eff_wait:.0f}s ({_format_duration(eff_wait)}), "
                f"merged with nearby .next_run slot at {merged_ts_str} "
                f"(base {self.alt_delay:.0f}s)."
            )
        else:
            _log(
                f"[alt] Linked reboot with main — relaunching in "
                f"{self.alt_delay:.0f}s after main starts."
            )

    def _poll_triggers(self) -> None:
        main_reboot_mode = _consume_main_reboot_flag(self.main_reboot_flag_path)
        if main_reboot_mode is not None:
            if self.main_child is not None:
                is_auto = main_reboot_mode in ('start', 'main_start')
                main_only = main_reboot_mode in ('main_start', 'main_paused')
                target = '-s' if is_auto else 'paused'
                scope = ' without touching alt/tg' if main_only else ''
                _log(
                    f"[main] Reboot trigger detected (.reboot_main={main_reboot_mode}) — "
                    f"relaunching main.py ({target}){scope}."
                )
                self.main_child.auto_start = is_auto
                _begin_graceful_stop(
                    self.main_child,
                    [],
                    clock_fn=self.clock_fn,
                    sleep_fn=self.sleep_fn,
                    min_backoff=self.min_backoff,
                )
                if not main_only:
                    self._handle_linked_alt_reboot()
            else:
                _log('[main] Reboot trigger detected (.reboot_main), but main.py is not supervised — ignoring.')

        trigger_payload = _consume_reboot_flag_payload(self.flag_path)
        vs_trigger = _consume_run_vs_flag(self.run_vs_flag_path)
        dsb_trigger = _consume_run_dsb_flag(self.run_dsb_flag_path)
        reload_schedule_triggered = _consume_reboot_flag(self.reload_schedule_flag_path)
        if trigger_payload is not None or vs_trigger is not None or dsb_trigger is not None:
            launch_args = []
            if trigger_payload is not None:
                launch_args.extend(_parse_alt_trigger_args(trigger_payload))
            if vs_trigger is not None:
                vs_slot, vs_target_day, vs_is_test = vs_trigger
                launch_args.extend(['--run-vs-records', vs_slot])
                if vs_target_day:
                    launch_args.extend(['--vs-target-day', vs_target_day])
                if vs_is_test:
                    launch_args.append('--vs-test')
            if dsb_trigger is not None:
                dsb_slot, dsb_is_test, dsb_teams = dsb_trigger
                launch_args.extend(['--run-dsb-records', dsb_slot])
                if dsb_teams:
                    launch_args.extend(['--dsb-teams', ','.join(dsb_teams)])
                if dsb_is_test:
                    launch_args.append('--dsb-test')

            trigger_names = []
            if trigger_payload is not None:
                trigger_names.append('.reboot_alt')
            if vs_trigger is not None:
                trigger_names.append('.run_vs_records')
            if dsb_trigger is not None:
                trigger_names.append('.run_dsb_records')
            trigger_label = '+'.join(trigger_names)

            if dsb_trigger is not None and vs_trigger is None and trigger_payload is None:
                label = 'DSB Records'
            elif vs_trigger is not None and trigger_payload is None:
                label = 'VS Records'
            else:
                label = 'Reboot'

            if self.alt_child is not None:
                args_str = ' '.join(launch_args)
                _log(
                    f"[alt] {label} trigger detected ({trigger_label}) — restarting "
                    f"alt_main.py {args_str} without touching main."
                )
                removed_n, remaining_n = _prune_expired_scheduled_runs(
                    self.next_run_path, now_epoch_fn=self.now_epoch_fn, strip_reboot=True
                )
                if removed_n > 0:
                    _log(
                        f"[alt] Pruned {removed_n} expired slot(s) from .next_run "
                        f"({remaining_n} future slot(s) kept)."
                    )
                if '--activate-shield' in launch_args:
                    self.alt_child.pending_shield_request = True
                    self.alt_child.pending_shield_args = (
                        _extract_shield_launch_args(launch_args) or ['--activate-shield']
                    )
                    self.alt_child.shield_retry_not_before = 0.0
                    self.alt_child.shield_backoff_attempts = 0
                _begin_graceful_stop(
                    self.alt_child,
                    launch_args,
                    clock_fn=self.clock_fn,
                    sleep_fn=self.sleep_fn,
                    min_backoff=self.min_backoff,
                )
            else:
                _log(f"[alt] {label} trigger detected ({trigger_label}), but alt_main.py is not supervised — ignoring.")
        elif reload_schedule_triggered:
            if self.alt_child is not None:
                if self.alt_child.proc is None and self.alt_child.active:
                    scheduled_delay, next_run_at, queue_len = _peek_next_run_schedule(
                        self.next_run_path,
                        now_epoch_fn=self.now_epoch_fn,
                        merge_gap_seconds=_load_alt_merge_gap_seconds(self.config_path),
                    )
                    if scheduled_delay is None:
                        delay = _load_alt_interval_seconds(self.config_path)
                    else:
                        delay = scheduled_delay
                    self.alt_child.wait_remaining = delay
                    self.alt_child.scheduled_run_at = next_run_at
                    self.alt_child.error_retry_count = 0
                    self.alt_child.next_launch_args = []
                    queue_note = f", {queue_len} queued" if queue_len > 1 else ''
                    _log(
                        f"[alt] Schedule reload trigger detected (.reload_alt_schedule) — "
                        f"next run rescheduled in {delay:.0f}s ({_format_duration(delay)}{queue_note})."
                    )
                else:
                    _log(
                        '[alt] Schedule reload trigger detected (.reload_alt_schedule), '
                        'but alt_main.py is currently running or inactive — ignoring.'
                    )
            else:
                _log(
                    '[alt] Schedule reload trigger detected (.reload_alt_schedule), '
                    'but alt_main.py is not supervised — ignoring.'
                )

    def _poll_graceful_stops(self, now: float) -> None:
        for child in self.children:
            if not (child.active and child.proc is not None and child.stopping_until is not None):
                continue
            rc = child.proc.poll()
            if rc is None:
                phase = _read_busy_phase(child.busy_flag_path)
                if phase in _PROTECTED_BUSY_PHASES:
                    child.stopping_until = max(
                        child.stopping_until,
                        min(now + 10.0, child.stopping_started_at + SUPERVISOR_PROTECTED_STOP_TIMEOUT),
                    )
                if now >= child.stopping_until:
                    _log(f"[{child.name}] Graceful stop timed out — terminating child.")
                    _terminate_and_kill([child], clock_fn=self.clock_fn)
                    rc = -15
            if rc is not None:
                child.proc = None
                _clear_child_stop_and_busy_flags(child)
                if (
                    child.name == 'alt'
                    and int(rc) == EXIT_ALT_RESCHEDULE
                    and '--activate-shield' in (child.last_launch_args or [])
                ):
                    child.pending_shield_request = False
                    child.pending_shield_args = []
                    child.shield_retry_not_before = 0.0
                    child.shield_backoff_attempts = 0
                restart_args = list(child.pending_restart_args or [])
                child.stopping_started_at = None
                child.stopping_until = None
                child.pending_restart_args = None
                child.active = True
                child.backoff = self.min_backoff
                child.error_retry_count = 0
                child.scheduled_run_at = None
                child.next_launch_args = restart_args
                child.wait_remaining = (
                    0.0 if '--activate-shield' in restart_args else REBOOT_SETTLE_SECONDS
                )

    def _promote_due_alt_shield(self, now: float) -> None:
        alt_child = self.alt_child
        if alt_child is None or not alt_child.active:
            return
        due_shield = bool(self.shield_state_path) and _has_due_alt_shield(
            self.config_path, self.shield_state_path, self.now_epoch_fn(), allow_pre_wait=False
        )
        if not (due_shield or alt_child.pending_shield_request):
            return
        skip_shield_promo = (
            alt_child.error_retry_count > 0
            or now < alt_child.shield_retry_not_before
            or _has_blocking_alt_defer(self.next_run_path, self.now_epoch_fn())
        )
        if skip_shield_promo:
            return
        if alt_child.proc is None:
            if alt_child.pending_shield_request:
                desired_shield_args = list(alt_child.pending_shield_args or ['--activate-shield'])
                if '--activate-shield' not in alt_child.next_launch_args:
                    alt_child.next_launch_args = list(alt_child.next_launch_args) + desired_shield_args
                if alt_child.wait_remaining > 0.0 or alt_child.scheduled_run_at is not None:
                    _log(
                        f"[alt] Manual shield requested — "
                        f"launching alt_main.py {' '.join(desired_shield_args)} immediately."
                    )
            else:
                if alt_child.wait_remaining > 0.0 or alt_child.scheduled_run_at is not None:
                    _log(
                        '[alt] Scheduled shield slot due and alt not yet shielded — '
                        'launching alt_main.py immediately.'
                    )
            alt_child.wait_remaining = 0.0
            alt_child.scheduled_run_at = None
        elif (
            '--activate-shield' not in (alt_child.last_launch_args or [])
            and alt_child.stopping_until is None
            and alt_child.pending_shield_request
        ):
            _begin_graceful_stop(
                alt_child,
                list(alt_child.pending_shield_args or ['--activate-shield']),
                clock_fn=self.clock_fn,
                sleep_fn=self.sleep_fn,
                min_backoff=self.min_backoff,
            )

    def _launch_ready_children(self) -> None:
        for child in self.children:
            if not (child.active and child.proc is None and child.wait_remaining <= 0.0):
                continue
            if child.name == 'alt' and child.scheduled_run_at is not None:
                rem_count = _pop_scheduled_run(
                    self.next_run_path,
                    target_run_at=child.scheduled_run_at,
                    now_epoch_fn=self.now_epoch_fn,
                )
                _log(
                    f"[alt] Consumed scheduled launch slot "
                    f"({rem_count} future slot(s) remaining in .next_run)."
                )
                child.scheduled_run_at = None
            _clear_child_stop_and_busy_flags(child)
            cmd = child.build_cmd()
            env = os.environ.copy()
            env['BOT_SUPERVISED'] = '1'
            if child.name == 'alt':
                env['BOT_ALT_RETRY_NUM'] = str(child.error_retry_count)
            if self.ipc_env and child.name in ('tg', 'main'):
                env.update(self.ipc_env)
            _log(f"[{child.name}] Launching {child.launch_label()}: {' '.join(cmd)}")
            child.started_at = self.clock_fn()
            child.proc = self.spawn_child(cmd, self.repo_root, env)
            child.last_launch_args = list(child.next_launch_args)
            child.next_launch_args = []

    def _handle_alt_exit(self, child: _ChildState, rc: int, uptime: float, script_name: str) -> None:
        if rc == EXIT_ALT_RESCHEDULE:
            child.error_retry_count = 0
            child.shield_backoff_attempts = 0
            child.shield_retry_not_before = 0.0
            if '--activate-shield' in (child.last_launch_args or []):
                child.pending_shield_request = False
                child.pending_shield_args = []
            scheduled_delay, next_run_at, queue_len = _peek_next_run_schedule(
                self.next_run_path,
                now_epoch_fn=self.now_epoch_fn,
                merge_gap_seconds=_load_alt_merge_gap_seconds(self.config_path),
            )
            delay = self.min_backoff if scheduled_delay is None else scheduled_delay
            child.active = True
            child.backoff = self.min_backoff
            child.wait_remaining = delay
            child.scheduled_run_at = next_run_at
            queue_note = f", {queue_len} queued" if queue_len > 1 else ''
            _log(
                f"[{child.name}] {script_name} completed cycle (code={rc}, uptime={uptime:.1f}s) — "
                f"next run scheduled in {delay:.0f}s ({_format_duration(delay)}{queue_note})."
            )
            return

        is_error_retry = (rc == EXIT_ALT_ERROR_RETRY)
        if not is_error_retry:
            self._run_alt_crash_report(child.script_path, rc)
            if self.args.no_crash_restart:
                _log(
                    f"[{child.name}] {script_name} crashed (code={rc}, uptime={uptime:.1f}s) — "
                    f"--no-crash-restart set; stopping {child.name}."
                )
                child.active = False
                if self.final_rc == 0:
                    self.final_rc = rc
                return

        verb = 'exited with error' if is_error_retry else 'crashed'
        if child.error_retry_count < ALT_ERROR_MAX_RETRIES:
            child.error_retry_count += 1
            child.active = True
            child.backoff = self.min_backoff
            child.wait_remaining = self.error_retry_delay
            child.scheduled_run_at = None
            _log(
                f"[{child.name}] {script_name} {verb} (code={rc}, uptime={uptime:.1f}s) — "
                f"retrying ({child.error_retry_count}/{ALT_ERROR_MAX_RETRIES}) "
                f"in {self.error_retry_delay:.1f}s."
            )
            _prepare_alt_retry_args(child, now_epoch_fn=self.now_epoch_fn)
            return

        child.error_retry_count = 0
        shield_involved = (
            child.pending_shield_request
            or ('--activate-shield' in (child.last_launch_args or []))
            or (
                bool(self.shield_state_path)
                and _has_due_alt_shield(
                    self.config_path, self.shield_state_path, self.now_epoch_fn(), allow_pre_wait=False
                )
            )
        )
        if shield_involved:
            child.pending_shield_request = False
            child.pending_shield_args = []
            child.shield_backoff_attempts += 1
            backoff_s = (300.0, 900.0, 3600.0)[min(child.shield_backoff_attempts - 1, 2)]
            child.shield_retry_not_before = self.clock_fn() + max(self.error_retry_delay, backoff_s)
        scheduled_delay, next_run_at, queue_len = _peek_next_run_schedule(
            self.next_run_path,
            now_epoch_fn=self.now_epoch_fn,
            merge_gap_seconds=_load_alt_merge_gap_seconds(self.config_path),
        )
        if scheduled_delay is None:
            delay = _load_alt_interval_seconds(self.config_path)
        else:
            delay = scheduled_delay
        child.active = True
        child.backoff = self.min_backoff
        child.wait_remaining = delay
        child.scheduled_run_at = next_run_at
        queue_note = f", {queue_len} queued" if queue_len > 1 else ''
        _log(
            f"[{child.name}] {script_name} {verb} again "
            f"(code={rc}, uptime={uptime:.1f}s; retry "
            f"{ALT_ERROR_MAX_RETRIES}/{ALT_ERROR_MAX_RETRIES} exhausted) — "
            f"next run scheduled in {delay:.0f}s ({_format_duration(delay)}{queue_note})."
        )

    def _poll_child_exits(self) -> None:
        for child in self.children:
            if not (child.active and child.proc is not None):
                continue
            rc = child.proc.poll()
            if rc is None:
                continue

            rc = int(rc)
            child.proc = None
            _clear_child_stop_and_busy_flags(child)
            uptime = max(0.0, self.clock_fn() - child.started_at)
            script_name = os.path.basename(child.script_path)

            if rc == 0:
                if child.name == 'alt' and '--activate-shield' in (child.last_launch_args or []):
                    child.pending_shield_request = False
                    child.pending_shield_args = []
                    child.shield_retry_not_before = 0.0
                _log(
                    f"[{child.name}] {script_name} exited cleanly "
                    f"(code=0, uptime={uptime:.1f}s) — not restarting."
                )
                child.active = False
                continue

            if child.handles_reboot_codes and rc in (
                EXIT_REBOOT,
                EXIT_REBOOT_START,
                EXIT_REBOOT_MAIN_ONLY,
                EXIT_REBOOT_MAIN_ONLY_START,
            ):
                is_auto = rc in (EXIT_REBOOT_START, EXIT_REBOOT_MAIN_ONLY_START)
                main_only = rc in (EXIT_REBOOT_MAIN_ONLY, EXIT_REBOOT_MAIN_ONLY_START)
                label = 'Reboot with auto-start' if is_auto else 'Reboot'
                target = '-s' if is_auto else 'paused'
                scope = ' without touching alt/tg' if main_only else ''
                _log(
                    f"[{child.name}] {label} requested (code={rc}, uptime={uptime:.1f}s) — "
                    f"relaunching {target} in {REBOOT_SETTLE_SECONDS:.1f}s{scope}."
                )
                child.auto_start = is_auto
                child.backoff = self.min_backoff
                child.wait_remaining = REBOOT_SETTLE_SECONDS
                if not main_only:
                    self._handle_linked_alt_reboot()
                continue

            if child.name == 'tg' and rc in (EXIT_REBOOT, EXIT_REBOOT_START):
                _log(
                    f"[{child.name}] Reboot requested (code={rc}, uptime={uptime:.1f}s) — "
                    f"relaunching {script_name} in {REBOOT_SETTLE_SECONDS:.1f}s without touching main/alt."
                )
                child.backoff = self.min_backoff
                child.wait_remaining = REBOOT_SETTLE_SECONDS
                continue

            if child.name == 'alt':
                self._handle_alt_exit(child, rc, uptime, script_name)
                continue

            if self.args.no_crash_restart:
                _log(
                    f"[{child.name}] {script_name} crashed (code={rc}, uptime={uptime:.1f}s) — "
                    f"--no-crash-restart set; stopping {child.name}."
                )
                child.active = False
                if self.final_rc == 0 or child.name == 'main':
                    self.final_rc = rc
                continue

            if uptime >= self.stable_seconds:
                child.backoff = self.min_backoff

            delay = child.backoff
            if child.handles_reboot_codes:
                mode_label = 'auto-start (-s)' if child.auto_start else 'paused'
                _log(
                    f"[{child.name}] {script_name} crashed (code={rc}, uptime={uptime:.1f}s) — "
                    f"restarting ({mode_label}) in {delay:.1f}s."
                )
            else:
                _log(
                    f"[{child.name}] {script_name} crashed (code={rc}, uptime={uptime:.1f}s) — "
                    f"restarting in {delay:.1f}s."
                )
            child.backoff = min(child.backoff * 2.0, self.max_backoff)
            child.wait_remaining = delay

    def run(self) -> int:
        if not self._startup():
            return 1

        try:
            while True:
                now = self.clock_fn()
                if self.prev_after_sleep is not None:
                    work_dt = max(0.0, now - self.prev_after_sleep)
                    for child in self.children:
                        if child.active and child.proc is None and child.wait_remaining > 0.0:
                            child.wait_remaining = max(0.0, child.wait_remaining - work_dt)
                pre_wait = {
                    child: child.wait_remaining
                    for child in self.children
                    if child.active and child.proc is None and child.wait_remaining > 0.0
                }

                if _LOG_FILE_PATH:
                    cur_ep = float(self.now_epoch_fn())
                    if cur_ep - self.last_log_cleanup_epoch >= SUPERVISOR_LOG_CLEANUP_INTERVAL_SECONDS:
                        self.last_log_cleanup_epoch = cur_ep
                        removed_logs = _cleanup_old_supervisor_logs(_LOG_FILE_PATH, now=cur_ep)
                        if removed_logs > 0:
                            _log(
                                f"Cleanup: removed {removed_logs} rotated supervisor log(s) older than "
                                f"{int(SUPERVISOR_LOG_RETENTION_DAYS)} days."
                            )

                # 0. Check trigger files
                self._poll_triggers()

                # 0b. Poll non-blocking graceful stops
                self._poll_graceful_stops(now)

                # 0c. Immediate alt shield promotion
                self._promote_due_alt_shield(now)

                # 1. Launch ready children
                self._launch_ready_children()

                # 2. Poll running children and handle exits
                self._poll_child_exits()

                # 3. Stop supervisor once all worker children are done
                worker_children = [c for c in self.children if c.name != 'tg']
                if worker_children and not any(c.active for c in worker_children):
                    if self.tg_child is not None and self.tg_child.active:
                        _log('[tg] All worker children stopped — stopping tg_gateway.py.')
                        _stop_child(self.tg_child, clock_fn=self.clock_fn, sleep_fn=self.sleep_fn)
                        self.tg_child.active = False
                if not any(c.active for c in self.children):
                    _log(f"All supervised children stopped — supervisor exiting (code={self.final_rc}).")
                    return self.final_rc

                # Deduct in-loop work time from children already waiting and not rescheduled
                before = self.clock_fn()
                in_loop_dt = max(0.0, before - now)
                if in_loop_dt > 0.0:
                    for child, prev_rem in pre_wait.items():
                        if child.active and child.proc is None and child.wait_remaining == prev_rem:
                            child.wait_remaining = max(0.0, child.wait_remaining - in_loop_dt)

                # 4. Skip sleep if any child is ready immediately
                if any(c.active and c.proc is None and c.wait_remaining <= 0.0 for c in self.children):
                    self.prev_after_sleep = before
                    continue

                waiting = [c for c in self.children if c.active and c.proc is None]
                running = [c for c in self.children if c.active and c.proc is not None]
                if running or self.alt_child is not None or bool(self.main_reboot_flag_path):
                    candidates = [self.poll_step] + [c.wait_remaining for c in waiting]
                    wait_sec = min(candidates)
                else:
                    wait_sec = min(c.wait_remaining for c in waiting)

                self.sleep_fn(wait_sec)
                after = self.clock_fn()
                sleep_dt = max(wait_sec, max(0.0, after - before))
                for child in waiting:
                    child.wait_remaining = max(0.0, child.wait_remaining - sleep_dt)
                self.prev_after_sleep = after

        except KeyboardInterrupt:
            _terminate_children(self.children, clock_fn=self.clock_fn, sleep_fn=self.sleep_fn)
            _log('Interrupted — exiting supervisor cleanly.')
            return 0
        except Exception as exc:
            _log(f"Supervisor crashed with unhandled exception: {exc}\n{traceback.format_exc().rstrip()}")
            _terminate_and_kill(self.children, clock_fn=self.clock_fn)
            for child in self.children:
                _clear_child_stop_and_busy_flags(child)
            return 1


def run_supervisor(
    args: argparse.Namespace,
    runner=None,
    sleep_fn=time.sleep,
    clock_fn=time.monotonic,
    spawn_fn=None,
    exists_fn=os.path.isfile,
    has_alt_fn=None,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    alt_reboot_delay: float = None,
    alt_reboot_flag_path: str = None,
    alt_next_run_path: str = None,
    alt_error_retry_delay: float = ALT_ERROR_RETRY_DELAY_SECONDS,
    now_epoch_fn=time.time,
    alt_crash_report_fn=None,
    alt_run_vs_flag_path: str = None,
    alt_run_dsb_flag_path: str = None,
    alt_reload_schedule_flag_path: str = None,
    log_path: str = None,
    alt_shield_state_path: str = None,
    alt_stop_flag_path: str = None,
    main_stop_flag_path: str = None,
    alt_busy_flag_path: str = None,
    main_busy_flag_path: str = None,
    enable_tg_gateway: bool = None,
    has_tg_fn=None,
    main_reboot_flag_path: str = None,
    tg_stop_flag_path: str = None,
    ipc_env: dict = None,
) -> int:
    global _LOG_FILE_PATH
    is_mocked_spawn = (spawn_fn is not None) or (runner is not None)
    if spawn_fn is None:
        if runner is not None:
            def spawn_child(cmd, cwd, env):
                return _RunnerProcess(runner, cmd, cwd, env)
        else:
            spawn_child = _default_spawn
    else:
        spawn_child = spawn_fn

    repo_root = os.path.dirname(os.path.abspath(__file__))
    prev_log_path = _LOG_FILE_PATH
    if log_path is not None:
        _LOG_FILE_PATH = log_path or None
    elif not is_mocked_spawn:
        _LOG_FILE_PATH = os.path.join(repo_root, 'logs', 'supervisor.log')
    else:
        _LOG_FILE_PATH = None

    try:
        return _run_supervisor_inner(
            args=args,
            spawn_child=spawn_child,
            is_mocked_spawn=is_mocked_spawn,
            repo_root=repo_root,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
            exists_fn=exists_fn,
            has_alt_fn=has_alt_fn,
            poll_interval=poll_interval,
            alt_reboot_delay=alt_reboot_delay,
            alt_reboot_flag_path=alt_reboot_flag_path,
            alt_next_run_path=alt_next_run_path,
            alt_error_retry_delay=alt_error_retry_delay,
            now_epoch_fn=now_epoch_fn,
            alt_crash_report_fn=alt_crash_report_fn,
            alt_run_vs_flag_path=alt_run_vs_flag_path,
            alt_run_dsb_flag_path=alt_run_dsb_flag_path,
            alt_reload_schedule_flag_path=alt_reload_schedule_flag_path,
            alt_shield_state_path=alt_shield_state_path,
            alt_stop_flag_path=alt_stop_flag_path,
            main_stop_flag_path=main_stop_flag_path,
            alt_busy_flag_path=alt_busy_flag_path,
            main_busy_flag_path=main_busy_flag_path,
            enable_tg_gateway=enable_tg_gateway,
            has_tg_fn=has_tg_fn,
            main_reboot_flag_path=main_reboot_flag_path,
            tg_stop_flag_path=tg_stop_flag_path,
            ipc_env=ipc_env,
        )
    finally:
        _LOG_FILE_PATH = prev_log_path


def _run_supervisor_inner(
    args: argparse.Namespace,
    spawn_child,
    is_mocked_spawn: bool,
    repo_root: str,
    sleep_fn=time.sleep,
    clock_fn=time.monotonic,
    exists_fn=os.path.isfile,
    has_alt_fn=None,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    alt_reboot_delay: float = None,
    alt_reboot_flag_path: str = None,
    alt_next_run_path: str = None,
    alt_error_retry_delay: float = ALT_ERROR_RETRY_DELAY_SECONDS,
    now_epoch_fn=time.time,
    alt_crash_report_fn=None,
    alt_run_vs_flag_path: str = None,
    alt_run_dsb_flag_path: str = None,
    alt_reload_schedule_flag_path: str = None,
    alt_shield_state_path: str = None,
    alt_stop_flag_path: str = None,
    main_stop_flag_path: str = None,
    alt_busy_flag_path: str = None,
    main_busy_flag_path: str = None,
    enable_tg_gateway: bool = None,
    has_tg_fn=None,
    main_reboot_flag_path: str = None,
    tg_stop_flag_path: str = None,
    ipc_env: dict = None,
) -> int:
    return Supervisor(
        args=args,
        spawn_child=spawn_child,
        is_mocked_spawn=is_mocked_spawn,
        repo_root=repo_root,
        sleep_fn=sleep_fn,
        clock_fn=clock_fn,
        exists_fn=exists_fn,
        has_alt_fn=has_alt_fn,
        poll_interval=poll_interval,
        alt_reboot_delay=alt_reboot_delay,
        alt_reboot_flag_path=alt_reboot_flag_path,
        alt_next_run_path=alt_next_run_path,
        alt_error_retry_delay=alt_error_retry_delay,
        now_epoch_fn=now_epoch_fn,
        alt_crash_report_fn=alt_crash_report_fn,
        alt_run_vs_flag_path=alt_run_vs_flag_path,
        alt_run_dsb_flag_path=alt_run_dsb_flag_path,
        alt_reload_schedule_flag_path=alt_reload_schedule_flag_path,
        alt_shield_state_path=alt_shield_state_path,
        alt_stop_flag_path=alt_stop_flag_path,
        main_stop_flag_path=main_stop_flag_path,
        alt_busy_flag_path=alt_busy_flag_path,
        main_busy_flag_path=main_busy_flag_path,
        enable_tg_gateway=enable_tg_gateway,
        has_tg_fn=has_tg_fn,
        main_reboot_flag_path=main_reboot_flag_path,
        tg_stop_flag_path=tg_stop_flag_path,
        ipc_env=ipc_env,
    ).run()


if __name__ == '__main__':
    sys.exit(run_supervisor(parse_args()))
