# -*- coding: utf-8 -*-
"""Lightweight standalone Telegram gateway process (Wave 6A — Arch 2).

Runs as an independent supervised child alongside ``main.py`` and ``alt_main.py``:
  - STRICT ZERO heavy imports (no cv2, numpy, RapidOCR, alt_main, engine, or drivers).
  - Stays online across ``main.py`` reboots, crashes, and ``--alt-only`` sessions.
  - Declarative ``CommandSpec`` table drives routing, IAM, and Telegram autocomplete menus.
  - Serves local commands (``/help``, ``/users``, ``/setuser``, ``/logs``, ``/history``,
    ``/record``, ``/status alt``, ``/stats alt``, ``/set alt ...``, ``/skip_alt_cycle``,
    ``/join_dget``, ``/record_vs_*``, ``/record_contribute``, ``/shield alt``,
    ``/record_dsb* alt``, ``/reboot [alt|tg]``) without requiring ``main.py``.
  - Proxies engine/driver commands to ``main.py`` via authenticated loopback JSON-RPC
    (``core.ipc``) and returns an immediate friendly status message when ``main.py``
    is restarting or offline.
  - Receives outbound push events (``event.text``, ``event.capture``, ``event.image``)
    from ``main.py`` on ``BOT_TG_IPC_PORT`` and routes them with IAM + ``/setuser``.
"""
import asyncio
import base64
from dataclasses import dataclass
from io import BytesIO
import math
import os
import re
import sys
import threading
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from telegram import BotCommand, BotCommandScopeChat, Update
from telegram.error import NetworkError, TimedOut
from telegram.ext import Application, MessageHandler, filters

from config import TELEGRAM_ALLOWED_CHATS, TELEGRAM_BOT_TOKEN
from core.alt_schedule import (
    MAX_ALT_DONATE_RMD_COUNT,
    _get_alt_accounts_raw,
    format_alt_stats_report_pure,
    format_alt_status_report_pure,
    normalize_alt_feature_name,
    normalize_alt_rmd_setting_name,
    set_alt_donate_rmd_count_pure,
    set_alt_feature_enabled_pure,
    skip_next_alt_cycle_pure,
)
from core.atomic_io import atomic_write_json, atomic_write_text, remove_file_retry
from core.gather_levels import (
    GATHER_MAX_LEVEL,
    GATHER_MIN_LEVEL,
    expand_gather_levels,
)
from core.ipc import (
    IPCError,
    IPCRemoteError,
    IPCTimeoutError,
    IPCUnavailableError,
    LocalIPCClient,
    LocalIPCServer,
    read_ipc_env,
)
from core.logger import (
    CAPTURE_DIR,
    LOG_DIR,
    ActivityLogger,
    read_recent_logs,
    setup_file_logging,
)
from core.telegram_iam import (
    all_authorized_chat_ids as _iam_all_authorized_chat_ids,
    can_access_user as _iam_can_access_user,
    get_accessible_users as _iam_get_accessible_users,
    is_chat_authorized as _iam_is_chat_authorized,
)

try:
    from config import BASE_DIR
except ImportError:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    from config import TELEGRAM_CHAT_ACCESS
except ImportError:
    TELEGRAM_CHAT_ACCESS = {}

EXIT_REBOOT = 42
EXIT_REBOOT_START = 43

MAX_COORD = 4096
MIN_SWIPE_MS = 50
MAX_SWIPE_MS = 10000
MAX_HISTORY_LIMIT = 20
DEFAULT_LOGS_LINES = 30
MAX_LOGS_LINES = 100
TG_SEND_MAX_RETRIES = 3
TG_SEND_RETRY_BASE_DELAY = 1.0

IPC_FAST_TIMEOUT = 5.0
IPC_DEFAULT_TIMEOUT = 15.0
IPC_VISION_TIMEOUT = 35.0
MAIN_OFFLINE_REPLY = '⏳ main.py is currently restarting or offline — try again in a moment.'

DEFAULT_TASK_NAMES = (
    'dig',
    'alliance_gather',
    'lucky_gift',
    'rally',
    'congratulations',
    'help',
    'gather',
    'learn_squads',
    'donate',
    'shield',
    'dsb_records',
)

_TRANSIENT_TG_ERROR_NAMES = frozenset({
    'TimedOut',
    'NetworkError',
    'ConnectError',
    'ConnectTimeout',
    'ReadTimeout',
    'WriteTimeout',
    'PoolTimeout',
    'RemoteProtocolError',
    'ReadError',
    'WriteError',
})

_BOOL_TRUE_TOKENS = frozenset({'1', 'true', 'yes', 'y', 'on', 'enable', 'enabled'})
_BOOL_FALSE_TOKENS = frozenset({'0', 'false', 'no', 'n', 'off', 'disable', 'disabled'})


@dataclass(frozen=True)
class CommandSpec:
    """Declarative metadata for a Telegram slash command."""

    name: str
    description: str
    route: str  # 'local' | 'main_ipc' | 'supervisor_ipc' | 'hybrid'
    admin_only: bool = False
    multi_user_only: bool = False
    requires_supervised: bool = False
    in_menu: bool = True
    aliases: Tuple[str, ...] = ()


COMMAND_SPECS: Tuple[CommandSpec, ...] = (
    # Control
    CommandSpec('start', 'Start or resume the auto loop', 'main_ipc'),
    CommandSpec('stop', 'Stop the auto loop', 'main_ipc'),
    CommandSpec('pause', 'Pause the auto loop', 'main_ipc'),
    CommandSpec('resume', 'Resume the auto loop', 'main_ipc'),
    CommandSpec('kill', 'Abort the running task (dead-loop rescue)', 'main_ipc'),
    CommandSpec('run', 'Run a single task once (/run <task>)', 'main_ipc'),
    CommandSpec('shield', 'Activate Base Shield (/shield main|alt)', 'hybrid'),
    CommandSpec('shield_alt', 'Activate Base Shield on alt bot', 'supervisor_ipc', admin_only=True, requires_supervised=True, in_menu=False),
    CommandSpec('record_dsb', 'Run DSB capture/OCR (/record_dsb main|alt [A|B] [test])', 'hybrid'),
    CommandSpec('record_dsb_signup', 'Run DSB signup capture/OCR (/record_dsb_signup main|alt [A|B|all] [test])', 'hybrid'),
    # Status & Logs
    CommandSpec('status', 'Engine state & screenshot (/status [alt])', 'hybrid'),
    CommandSpec('report', 'Stats and settings (text)', 'main_ipc'),
    CommandSpec('stats', 'Today & total stats (/stats [alt])', 'hybrid'),
    CommandSpec('resetstats', 'Reset stats (/resetstats [today])', 'main_ipc', aliases=('clearstats',)),
    CommandSpec('tasks', 'Show enabled cycle tasks', 'main_ipc'),
    CommandSpec('squads', 'Show Squad 1-4 status and leader avatars', 'main_ipc'),
    CommandSpec('learnsquads', 'Re-capture Squad 1-4 leader avatars', 'main_ipc'),
    CommandSpec('history', 'Last N activity records (/history [n])', 'local'),
    CommandSpec('record', 'Show one record and capture (/record <id>)', 'local'),
    # Tasks, Rally & Gather Config
    CommandSpec('enable', 'Enable a cycle task or rally sub-task', 'main_ipc'),
    CommandSpec('disable', 'Disable a cycle task or rally sub-task', 'main_ipc'),
    CommandSpec('setde', 'Configure Doom Elite rally & daily auto-DE', 'main_ipc'),
    CommandSpec('setds', 'Configure DS rally & daily limit', 'main_ipc'),
    CommandSpec('setdw', 'Configure Doom Walker rally & daily auto-DW', 'main_ipc'),
    CommandSpec('setzb', 'Configure Zombie Boss rally, leads & whitelist', 'main_ipc', aliases=('setzbwhitelist',)),
    CommandSpec('setgather', 'View or configure gold gathering options', 'main_ipc'),
    CommandSpec('setalli_gather', 'View or configure S2 alliance gather squads', 'main_ipc', aliases=('setalligather', 'setalliance_gather')),
    CommandSpec('monday_gather', 'Toggle Monday Gather schedule', 'main_ipc'),
    CommandSpec('setdig', 'Set dig strategy (check_and_tap / pre_tap)', 'main_ipc'),
    CommandSpec('setinterval', 'Set cycle interval in seconds', 'main_ipc'),
    CommandSpec('recover', 'View or set recovery mode (off/safe/full)', 'main_ipc'),
    # Manual & Screen
    CommandSpec('screenshot', 'Current screen with coordinate grid', 'main_ipc'),
    CommandSpec('capture', 'Save current screen to captures/', 'main_ipc'),
    CommandSpec('ocr', 'Recognize or check text on screen', 'main_ipc'),
    CommandSpec('tap', 'Tap screen coordinates (/tap <x> <y>)', 'main_ipc'),
    CommandSpec('swipe', 'Swipe screen (/swipe <x1> <y1> <x2> <y2> [ms])', 'main_ipc'),
    CommandSpec('back', 'Press Android back button', 'main_ipc'),
    # Admin / Supervisor / Alt
    CommandSpec('reboot', 'Restart main, alt, or tg (/reboot [start|alt|tg])', 'hybrid', admin_only=True),
    CommandSpec('logs', 'Last N lines from bot log (/logs [n])', 'local', admin_only=True),
    CommandSpec('set', 'Configure alt settings (/set alt <vs|dsb|donate|rmd> ...)', 'local', admin_only=True),
    CommandSpec('skip_alt_cycle', 'Skip next non-VS alt cycle', 'local', admin_only=True, requires_supervised=True),
    CommandSpec('join_dget', 'Run alt bot to apply to DGET', 'supervisor_ipc', admin_only=True, requires_supervised=True),
    CommandSpec('record_vs_daily', 'Run VS daily capture/upload on alt bot', 'supervisor_ipc', admin_only=True, requires_supervised=True),
    CommandSpec('record_vs_weekly', 'Run VS weekly capture/upload on alt bot', 'supervisor_ipc', admin_only=True, requires_supervised=True),
    CommandSpec('record_contribute', 'Run weekly contribute (Top + <40K) on alt bot', 'supervisor_ipc', admin_only=True, requires_supervised=True),
    # Multi-user
    CommandSpec('users', 'List accounts and active selection', 'local', multi_user_only=True),
    CommandSpec('setuser', 'Switch active account (/setuser <user_id>)', 'local', multi_user_only=True),
    # Help
    CommandSpec('help', 'Show all commands and usage', 'local'),
)


def _build_spec_index() -> Dict[str, CommandSpec]:
    idx: Dict[str, CommandSpec] = {}
    for spec in COMMAND_SPECS:
        idx['/' + spec.name.lower()] = spec
        for alias in spec.aliases:
            idx['/' + alias.lower()] = spec
    return idx


COMMAND_SPEC_BY_CMD: Dict[str, CommandSpec] = _build_spec_index()


def _is_transient_tg_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimedOut, NetworkError, TimeoutError, ConnectionError)):
        return True
    return type(exc).__name__ in _TRANSIENT_TG_ERROR_NAMES


async def _call_tg_with_retry(
    coro_factory,
    *,
    label: str = '',
    max_attempts: int = TG_SEND_MAX_RETRIES,
    base_delay: float = TG_SEND_RETRY_BASE_DELAY,
):
    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            if attempt >= attempts or not _is_transient_tg_error(exc):
                raise
            delay = max(0.0, float(base_delay)) * attempt
            tag = f' ({label})' if label else ''
            print(
                f'[!] Transient Telegram error{tag}: {exc} — '
                f'retrying ({attempt}/{attempts - 1}) in {delay:.1f}s...'
            )
            if delay > 0:
                await asyncio.sleep(delay)


class _RetryingMessageProxy:
    """Wraps a Telegram Message so reply_text automatically retries transient network drops."""

    def __init__(self, msg):
        self._msg = msg

    def __getattr__(self, name):
        return getattr(self._msg, name)

    async def reply_text(self, *args, **kwargs):
        return await _call_tg_with_retry(
            lambda: self._msg.reply_text(*args, **kwargs),
            label='reply_text',
        )


def _log_send_result(future):
    exc = future.exception()
    if exc:
        print(f'[-] Telegram send failed: {exc}')


def _load_capture_jpeg(path: str):
    """Read a capture JPEG directly without OpenCV decode/re-encode overhead."""
    if not os.path.exists(path):
        return 'missing', None
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except OSError:
        return 'unreadable', None
    if len(data) < 4 or not data.startswith(b'\xff\xd8\xff'):
        return 'unreadable', None
    return 'ok', data


def _reboot_alt_trigger_path() -> str:
    return os.path.join(BASE_DIR, 'logs_alt', '.reboot_alt')


def _reboot_main_trigger_path() -> str:
    return os.path.join(LOG_DIR, '.reboot_main')


def _tg_stop_flag_path() -> str:
    return os.path.join(LOG_DIR, '.supervisor_stop_tg')


def _write_trigger_text(path: str, payload: str, prefix: str = '.trigger_') -> None:
    atomic_write_text(path, f'{payload}\n', prefix=prefix, suffix='.tmp')


def _write_reboot_alt_trigger(path: str, payload: str = 'reboot') -> None:
    _write_trigger_text(path, payload, prefix='.reboot_alt_')


def _write_reboot_main_trigger(path: str, mode: str = 'paused') -> None:
    _write_trigger_text(path, mode, prefix='.reboot_main_')


def _run_vs_records_trigger_path() -> str:
    return os.path.join(BASE_DIR, 'logs_alt', '.run_vs_records')


def _run_dsb_records_trigger_path() -> str:
    return os.path.join(BASE_DIR, 'logs_alt', '.run_dsb_records')


def _reload_alt_schedule_trigger_path() -> str:
    return os.path.join(BASE_DIR, 'logs_alt', '.reload_alt_schedule')


def _write_reload_alt_schedule_trigger(path: str, payload: str = 'skip_cycle') -> None:
    _write_reboot_alt_trigger(path, payload=payload)


def _write_run_vs_records_trigger(
    path: str,
    slot: str,
    target_day: Optional[str] = None,
    is_test: bool = False,
) -> None:
    payload: Dict[str, Any] = {'slot': str(slot)}
    if target_day:
        payload['target_day'] = str(target_day)
    if is_test:
        payload['test'] = True
    atomic_write_json(
        path,
        payload,
        indent=None,
        ensure_ascii=False,
        prefix='.run_vs_',
        suffix='.tmp',
    )


def _write_run_dsb_records_trigger(
    path: str,
    slot: str,
    is_test: bool = False,
    teams: Optional[Sequence[str]] = None,
) -> None:
    payload: Dict[str, Any] = {'slot': str(slot)}
    if teams:
        payload['teams'] = [str(t).strip().upper() for t in teams if str(t).strip()]
    if is_test:
        payload['test'] = True
    atomic_write_json(
        path,
        payload,
        indent=None,
        ensure_ascii=False,
        prefix='.run_dsb_',
        suffix='.tmp',
    )


def _parse_bool_arg(token: str, extra_true=(), extra_false=()) -> Optional[bool]:
    if token is None:
        return None
    norm = str(token).strip().lower()
    if norm in _BOOL_TRUE_TOKENS or norm in extra_true:
        return True
    if norm in _BOOL_FALSE_TOKENS or norm in extra_false:
        return False
    return None


def _parse_level_range_args(level_args):
    raw = ' '.join(level_args).replace('，', ',').replace(',', ' ')
    tokens = [t for t in raw.split() if t]
    if len(tokens) not in (1, 2):
        return None, None, ''
    try:
        parsed = [int(t) for t in tokens]
    except ValueError:
        return None, None, ''
    if len(parsed) == 2:
        min_lv, max_lv = parsed
        if min_lv < 1 or max_lv < min_lv:
            return None, None, f'❌ Invalid level range ({min_lv}-{max_lv}). Must satisfy 1 <= min <= max.'
        return min_lv, max_lv, None
    level = parsed[0]
    if level < 1:
        return None, None, '❌ Level must be >= 1.'
    return None, level, None


def _parse_int_list_args(raw_args):
    raw = ' '.join(raw_args).replace('，', ',').replace(',', ' ')
    tokens = [t for t in raw.split() if t]
    if not tokens:
        return None
    values = []
    for tok in tokens:
        try:
            val = int(tok)
        except ValueError:
            return None
        if val not in values:
            values.append(val)
    return values or None


def _parse_gather_levels_args(raw_args):
    raw = ' '.join(raw_args).strip()
    if not raw:
        return None
    expanded = expand_gather_levels(raw, default=None)
    if expanded is not None:
        return expanded
    unbounded = expand_gather_levels(raw, default=None, min_allowed=0, max_allowed=1000)
    if unbounded is not None:
        return [unbounded[0]] if len(unbounded) == 1 else [unbounded[-1], unbounded[0]]
    return None


def _parse_rally_squads_args(squad_args):
    values = _parse_int_list_args(squad_args)
    if not values or any(val not in (1, 2, 3, 4) for val in values):
        return None
    return values


def _parse_shield_priority_arg(raw: str):
    text = str(raw or '').strip()
    if not text:
        return None
    if re.search(r'^[,，、]|[,，、]$|[,，、]\s*[,，、]', text):
        return None
    valid_hours = {8, 12, 24, 72}
    tokens = [t for t in re.split(r'[,\s，、]+', text) if t]
    if not tokens:
        return None
    parsed = []
    for tok in tokens:
        s = tok.strip().lower()
        if not s:
            return None
        if s in ('3d', '3天'):
            val = 72
        else:
            if s.endswith('h'):
                s = s[:-1].strip()
            if not s.isdigit():
                return None
            val = int(s)
        if val not in valid_hours:
            return None
        if val not in parsed:
            parsed.append(val)
    return parsed if parsed else None


def _load_configured_main_uids() -> List[str]:
    try:
        import config as _cfg
        accounts = getattr(_cfg, 'ACCOUNTS', None)
    except Exception:
        accounts = None
    if not isinstance(accounts, (list, tuple)):
        return ['default']
    uids: List[str] = []
    for acc in accounts:
        if not isinstance(acc, dict):
            continue
        if str(acc.get('mode', 'main')).strip().lower() == 'alt':
            continue
        uid = str(acc.get('user_id') or '').strip()
        if uid and uid not in uids:
            uids.append(uid)
    return uids or ['default']


def _load_default_ds_name() -> str:
    try:
        import config as _cfg
        raw = getattr(_cfg, 'RALLY_DS_NAME', None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    except Exception:
        pass
    return '末日領主'


class TelegramGateway:
    """Standalone lightweight Telegram gateway backed by local IPC to main.py."""

    def __init__(
        self,
        *,
        ipc_token: str = '',
        main_port: Optional[int] = None,
        tg_port: Optional[int] = None,
        main_uids: Optional[Sequence[str]] = None,
        token: Optional[str] = None,
        chat_access: Optional[Dict[Any, Any]] = None,
        allowed_chats: Optional[Sequence[Any]] = None,
        capture_dir: str = CAPTURE_DIR,
        db_path: Optional[str] = None,
        build_app: bool = True,
    ) -> None:
        self._bot_token = TELEGRAM_BOT_TOKEN if token is None else token
        self._chat_access = TELEGRAM_CHAT_ACCESS if chat_access is None else chat_access
        self._allowed_chats = TELEGRAM_ALLOWED_CHATS if allowed_chats is None else allowed_chats
        self._capture_dir = capture_dir
        self._db_path = db_path
        self._main_uids: List[str] = (
            list(main_uids) if main_uids is not None else _load_configured_main_uids()
        )
        self._ds_default_name: str = _load_default_ds_name()
        self._task_names: Tuple[str, ...] = DEFAULT_TASK_NAMES
        self._active_user: Dict[int, str] = {}
        self.exit_code: int = 0
        self._stop_event: Optional[asyncio.Event] = None
        self._stop_requested = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_lock = threading.Lock()
        self._activity_loggers: Dict[str, ActivityLogger] = {}
        self._activity_lock = threading.Lock()

        self._ipc_token = str(ipc_token or '').strip()
        self._main_client: Optional[LocalIPCClient] = (
            LocalIPCClient(port=main_port, token=self._ipc_token, default_timeout=IPC_DEFAULT_TIMEOUT)
            if (self._ipc_token and main_port)
            else None
        )
        self._ipc_server: Optional[LocalIPCServer] = (
            LocalIPCServer(
                token=self._ipc_token,
                handlers={
                    'health': self._rpc_health,
                    'event.text': self._rpc_event_text,
                    'event.capture': self._rpc_event_capture,
                    'event.image': self._rpc_event_image,
                },
                port=tg_port,
                socket_timeout=15.0,
            )
            if (self._ipc_token and tg_port is not None)
            else None
        )
        self.application = self._build_application() if build_app else None

    @property
    def ipc_port(self) -> Optional[int]:
        return self._ipc_server.port if self._ipc_server is not None else None

    def _build_application(self) -> Application:
        app = (
            Application.builder()
            .token(self._bot_token)
            .concurrent_updates(True)
            .connect_timeout(15.0)
            .read_timeout(30.0)
            .write_timeout(30.0)
            .pool_timeout(15.0)
            .build()
        )
        app.add_handler(MessageHandler(filters.TEXT, self._on_message))
        app.add_error_handler(self._on_error)
        return app

    async def _on_error(self, update: object, context) -> None:
        err = getattr(context, 'error', None)
        print(f'[-] Telegram gateway handler error: {err}')
        if err is not None:
            traceback.print_exception(type(err), err, err.__traceback__)

    # ---- IAM & user routing ----

    def _is_authorized(self, chat_id: int) -> bool:
        return _iam_is_chat_authorized(chat_id, self._chat_access, self._allowed_chats)

    def _get_accessible_users(self, chat_id: int):
        return _iam_get_accessible_users(chat_id, self._chat_access, self._allowed_chats)

    def _can_access_user(self, chat_id: int, user_id: str) -> bool:
        return _iam_can_access_user(chat_id, user_id, self._chat_access, self._allowed_chats)

    def _all_authorized_chat_ids(self) -> set:
        return _iam_all_authorized_chat_ids(self._chat_access, self._allowed_chats)

    def _accessible_main_uids(self, chat_id: int) -> List[str]:
        accessible = self._get_accessible_users(chat_id)
        if accessible is None:
            return list(self._main_uids)
        return [uid for uid in self._main_uids if uid in accessible]

    def _resolve_uid(self, chat_id: int) -> Optional[str]:
        available = self._accessible_main_uids(chat_id)
        if not available:
            return None
        if len(available) == 1:
            return available[0]
        uid = self._active_user.get(chat_id)
        return uid if uid in available else None

    def _route_to_chats(self, user_id: str) -> List[int]:
        targets = []
        for chat_id in self._all_authorized_chat_ids():
            if user_id:
                if not self._can_access_user(chat_id, user_id):
                    continue
            else:
                accessible = self._get_accessible_users(chat_id)
                if accessible is not None and len(accessible) == 0:
                    continue
            active = self._active_user.get(chat_id)
            if active is not None and user_id and active != user_id:
                continue
            targets.append(chat_id)
        return targets

    def _get_alt_user_ids(self) -> set:
        try:
            import config as _cfg
            accounts = _get_alt_accounts_raw(_cfg)
        except Exception:
            return set()
        uids = set()
        for acc in accounts or ():
            if isinstance(acc, dict):
                uid = str(acc.get('user_id') or '').strip().lower()
                if uid:
                    uids.add(uid)
        return uids

    def _get_activity_logger(self, uid: str) -> ActivityLogger:
        with self._activity_lock:
            logger = self._activity_loggers.get(uid)
            if logger is None:
                kwargs: Dict[str, Any] = {'user_id': uid}
                if self._db_path:
                    kwargs['db_path'] = self._db_path
                logger = ActivityLogger(**kwargs)
                self._activity_loggers[uid] = logger
            return logger

    def _close_activity_loggers(self) -> None:
        with self._activity_lock:
            loggers = list(self._activity_loggers.values())
            self._activity_loggers.clear()
        for lg in loggers:
            try:
                lg.close()
            except Exception:
                pass

    # ---- IPC helpers ----

    def start_ipc_server(self) -> Optional[int]:
        if self._ipc_server is None:
            return None
        return self._ipc_server.start()

    def stop_ipc_server(self) -> None:
        if self._ipc_server is not None:
            self._ipc_server.stop(timeout=2.0)

    async def _call_main(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        timeout: float = IPC_DEFAULT_TIMEOUT,
    ) -> Any:
        if self._main_client is None:
            raise IPCUnavailableError('Main IPC client is not configured')
        return await asyncio.to_thread(self._main_client.call, method, params or {}, timeout=timeout)

    def _submit_coro(self, coro_factory, label: str = '') -> bool:
        with self._loop_lock:
            loop = self._loop
            bot = self.application.bot if self.application is not None else None
            if loop is None or loop.is_closed() or bot is None:
                if not callable(coro_factory) and hasattr(coro_factory, 'close'):
                    coro_factory.close()
                if label:
                    print(f'[TG-GW] (not sent, bot not ready): {label}')
                else:
                    print('[TG-GW] (not sent, bot not ready)')
                return False
            coro = coro_factory(bot) if callable(coro_factory) else coro_factory
            try:
                future = asyncio.run_coroutine_threadsafe(coro, loop)
            except RuntimeError as exc:
                coro.close()
                print(f'[-] Telegram gateway schedule failed: {exc}')
                return False
        future.add_done_callback(_log_send_result)
        return True

    # ---- Outbound event RPC handlers (main.py -> tg_gateway.py) ----

    def _rpc_health(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {'ok': True, 'uids': list(self._main_uids)}

    def _rpc_event_text(self, params: Dict[str, Any]) -> Dict[str, Any]:
        user_id = str(params.get('user_id') or '')
        text = str(params.get('text') or '')
        multi = bool(params.get('multi_engine')) or len(self._main_uids) > 1
        prefix = f'[{user_id}] ' if multi and user_id else ''
        full_text = prefix + text
        targets = self._route_to_chats(user_id)
        delivered = 0
        for chat_id in targets:
            if self._submit_coro(
                lambda bot, cid=chat_id, msg_text=full_text: _call_tg_with_retry(
                    lambda: bot.send_message(chat_id=cid, text=msg_text),
                    label='event.text',
                ),
                label=text,
            ):
                delivered += 1
        return {'ok': True, 'delivered': delivered}

    def _rpc_event_capture(self, params: Dict[str, Any]) -> Dict[str, Any]:
        user_id = str(params.get('user_id') or '')
        capture_name = str(params.get('capture_name') or '')
        name = str(params.get('name') or '')
        multi = bool(params.get('multi_engine')) or len(self._main_uids) > 1
        prefix = f'[{user_id}] ' if multi and user_id else ''
        caption = f'{prefix}📸 {name} reward — {capture_name}' if name else f'{prefix}📸 {capture_name}'
        targets = self._route_to_chats(user_id)
        delivered = 0
        for chat_id in targets:
            if self._submit_coro(
                lambda bot, cid=chat_id, cname=capture_name, cap=caption: self._send_capture_photo(
                    cid, cname, cap, bot=bot
                ),
                label=capture_name,
            ):
                delivered += 1
        return {'ok': True, 'delivered': delivered}

    def _rpc_event_image(self, params: Dict[str, Any]) -> Dict[str, Any]:
        user_id = str(params.get('user_id') or '')
        name = str(params.get('name') or '')
        jpeg_b64 = params.get('jpeg_b64')
        if not jpeg_b64:
            return {'ok': False, 'delivered': 0}
        try:
            img_bytes = base64.b64decode(jpeg_b64)
        except Exception:
            return {'ok': False, 'delivered': 0}
        multi = bool(params.get('multi_engine')) or len(self._main_uids) > 1
        prefix = f'[{user_id}] ' if multi and user_id else ''
        caption = f'{prefix}📸 {name}' if name else f'{prefix}📸'
        targets = self._route_to_chats(user_id)
        delivered = 0
        for chat_id in targets:
            if self._submit_coro(
                lambda bot, cid=chat_id, payload=img_bytes, cap=caption: _call_tg_with_retry(
                    lambda: bot.send_photo(chat_id=cid, photo=BytesIO(payload), caption=cap),
                    label='event.image',
                ),
                label=name or 'image',
            ):
                delivered += 1
        return {'ok': True, 'delivered': delivered}

    async def _send_capture_photo(self, chat_id: int, capture_name: str, caption: str, bot=None):
        bot = bot or (self.application.bot if self.application is not None else None)
        if bot is None:
            return
        path = os.path.join(self._capture_dir, os.path.basename(capture_name))
        status, data = await asyncio.to_thread(_load_capture_jpeg, path)
        if status == 'missing':
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text=f'⚠️ Capture file {capture_name} is missing.'),
                label='send_capture_missing',
            )
            return
        if status == 'unreadable' or data is None:
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text=f'⚠️ Capture {capture_name} is unreadable.'),
                label='send_capture_unreadable',
            )
            return
        try:
            await _call_tg_with_retry(
                lambda: bot.send_photo(chat_id=chat_id, photo=BytesIO(data), caption=caption),
                label='send_capture',
            )
        except Exception as exc:
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text=f"⚠️ Couldn't send capture {capture_name}: {exc}"),
                label='send_capture_error',
            )

    # ---- Command menu & help text (driven by CommandSpec) ----

    def build_bot_commands(self, chat_id: int = 0) -> List[BotCommand]:
        is_admin = (self._get_accessible_users(chat_id) is None) if chat_id else False
        is_multi = (
            len(self._accessible_main_uids(chat_id)) > 1
            if chat_id
            else len(self._main_uids) > 1
        )
        entries: List[BotCommand] = []
        for spec in COMMAND_SPECS:
            if not spec.in_menu:
                continue
            if spec.admin_only and not is_admin:
                continue
            if spec.multi_user_only and not is_multi:
                continue
            entries.append(BotCommand(spec.name, spec.description))
        return entries

    async def _register_bot_commands(self) -> None:
        bot = getattr(self.application, 'bot', None)
        set_my_commands = getattr(bot, 'set_my_commands', None)
        if not callable(set_my_commands):
            return
        try:
            await set_my_commands(self.build_bot_commands(0))
        except Exception as exc:
            print(f'[-] Failed to register default Telegram commands: {exc}')
        for chat_id in sorted(self._all_authorized_chat_ids()):
            try:
                await set_my_commands(
                    self.build_bot_commands(chat_id),
                    scope=BotCommandScopeChat(chat_id=chat_id),
                )
            except Exception as exc:
                print(f'[-] Failed to register Telegram commands for chat {chat_id}: {exc}')

    def help_text(self, chat_id: int = 0) -> str:
        accessible = self._accessible_main_uids(chat_id) if chat_id else self._main_uids
        user_cmds = ''
        if len(accessible) > 1 or (chat_id == 0 and len(self._main_uids) > 1):
            user_cmds = (
                '/users — list accounts and active selection\n'
                '/setuser <user_id> — subscribe this chat to one account\n'
            )
        return (
            '📖 Commands:\n'
            '\n'
            '🎮 Control (Main Bot):\n'
            '/start — start/resume the auto loop\n'
            '/stop — stop the auto loop\n'
            '/pause — pause the auto loop\n'
            '/resume — resume the auto loop\n'
            '/kill — abort the running task (dead-loop rescue)\n'
            f"/run <task> — run once: {', '.join(self._task_names)}\n"
            '/shield <main|alt|user_id> [12,8,24] — activate Base Shield now (optional priority)\n'
            '/record_dsb <main|alt|uid> [A|B] [test] — DSB results\n'
            '/record_dsb_signup <main|alt|uid> [A|B|all] [test] — DSB signup\n'
            '/reboot [start|alt|tg] — restart main, alt, or tg gateway\n'
            '\n'
            '📊 Status & Logs (Main Bot):\n'
            '/status — engine state + screenshot\n'
            '/report — stats + settings (text)\n'
            '/stats [alt] — today (11:00–10:59) & total counters (alt = AltBot cycles & next schedule)\n'
            '/resetstats [today] (or /clearstats) — reset stats counters (all, or today only)\n'
            '/tasks — show enabled cycle tasks (dig, alli_gather, lucky_gift, rally, congratulations, help, gather)\n'
            '/squads — show Squad 1-4 live state + gather/rally squad config + leader avatar preview\n'
            '/learnsquads — re-capture Squad 1-4 leader avatars from Dispatch screen\n'
            '/history [n] — last N records (text only)\n'
            '/record <id> — one record + its capture image\n'
            '/logs [n] — last N lines from bot log (1-100, default 30)\n'
            '\n'
            '⚔️ Tasks, Rally & Gather Config (Main Bot):\n'
            '/enable <task> — enable task (dig, alli_gather, help, lucky_gift, congratulations, gather), daily_donate, or rally (de, ds, dw, zb; direct /enable rally is disabled)\n'
            '/disable <task> — disable a cycle task (rally disables all DE/DS/DW/ZB sub-tasks), daily_donate (donate, 05:00), or rally sub-task (de, ds, dw, zb)\n'
            '/setde <enabled> <min,max> | squads <2,3> | daily <on|off|count> — view or configure Doom Elite preference & daily auto-DE (default Squads 2/3, e.g. /setde yes 15,30, /setde daily 40)\n'
            f'/setds <enabled> <min,max> | squads <2,3> | daily <count|off> | name <text|reset> — DS ({self._ds_default_name}) settings (e.g. /setds yes 15,30, /setds name 鐵血戰車)\n'
            '/setdw <enabled> <min,max> | squads <1> | daily <on|off> — view or configure Doom Walker preference & daily 11:00 auto-DW (e.g. /setdw yes 210,220)\n'
            '/setzb <enabled> <level> | squads <1> | any <60> | lead [<name> <level>] | whitelist <on|off|add|remove> <name> — configure Zombie Boss rally, per-lead any-squad levels & whitelist\n'
            '/setgather [monday|satpause|dailyrecall|squads|levels] ... — gold gather config\n'
            '/setalli_gather [on|off|squads <2,3,4>] — S2 alliance gather config\n'
            '/monday_gather [on|off] — shortcut for /setgather monday (Sun 23:00–Mon 11:00 prep + Tue 10:50–10:59 recall)\n'
            '/setdig <strategy> — set dig strategy (check_and_tap or pre_tap)\n'
            '/setinterval <value> — set the cycle interval seconds\n'
            '/recover [off|safe|full] — recovery (safe = back/reconnect only; full = +app restart <=3/hr; hard-stops on logout)\n'
            '\n'
            '📱 Manual & Screen (Main Bot):\n'
            '/screenshot — current screen + coordinate grid\n'
            '/capture [prefix] — save current screen to captures/\n'
            '/ocr [text] — recognize screen text / check if text is on screen\n'
            '/tap <x> <y> — tap the screen\n'
            '/swipe <x1> <y1> <x2> <y2> [ms] — swipe\n'
            '/back — Android back button\n'
            '\n'
            '🤖 Alt Bot (alt_main.py):\n'
            '/status alt — AltBot settings & switches\n'
            '/stats alt — AltBot cycles & next schedule (no /setuser needed)\n'
            '/set alt <vs|dsb|donate> <on|off> | rmd <0-100|off> — AltBot switches (admin)\n'
            '/reboot alt — restart alt_main.py without stopping main.py (admin, supervised)\n'
            '/skip_alt_cycle — skip next non-VS alt cycle, keeping VS slots (admin, supervised)\n'
            '/join_DGET — run alt_main.py to apply to DGET, then resume cycle (admin, supervised)\n'
            '/shield alt — activate base shield on alt_main.py now (admin, supervised)\n'
            '/record_vs_daily [today] [test] — VS daily on alt (admin, supervised)\n'
            '/record_vs_weekly [test] — VS weekly + contribute on alt (admin, supervised)\n'
            '/record_contribute [test] — weekly contribute on alt (admin, supervised)\n'
            '\n'
            '🔧 Other:\n'
            + user_cmds
            + '/help — this text'
        )

    # ---- Stop & polling lifecycle ----

    def request_stop(self) -> None:
        self._stop_requested = True
        with self._loop_lock:
            loop = self._loop
            ev = self._stop_event
        if ev is not None:
            if loop is not None and not loop.is_closed() and hasattr(loop, 'call_soon_threadsafe'):
                try:
                    loop.call_soon_threadsafe(ev.set)
                    return
                except RuntimeError:
                    pass
            ev.set()

    def run(self) -> int:
        if not self._all_authorized_chat_ids():
            print('[!] No chats configured — send any message to the bot to learn your chat id.')
        bound_port = self.start_ipc_server()
        if bound_port:
            print(f'[*] Telegram gateway IPC listening on 127.0.0.1:{bound_port}.')
        stop_flag = _tg_stop_flag_path()
        watcher_stop = threading.Event()

        def _watch_stop_flag():
            while not watcher_stop.is_set():
                if stop_flag and os.path.isfile(stop_flag):
                    print('[*] Supervisor stop requested for tg_gateway — exiting cleanly.')
                    self.request_stop()
                    return
                watcher_stop.wait(0.25)

        watcher_thread = threading.Thread(target=_watch_stop_flag, name='tg-stop-watcher', daemon=True)
        watcher_thread.start()
        print('[*] Telegram gateway started, polling...')
        try:
            asyncio.run(self._run())
        except KeyboardInterrupt:
            print('[*] Telegram gateway stopped.')
        finally:
            watcher_stop.set()
            watcher_thread.join(timeout=1.0)
            self.stop_ipc_server()
            self._close_activity_loggers()
            if os.path.isfile(stop_flag):
                remove_file_retry(stop_flag)
        return self.exit_code

    async def _run(self):
        backoff = 2.0
        first_attempt = True
        while True:
            if not first_attempt:
                self.application = self._build_application()
            first_attempt = False

            loop = asyncio.get_running_loop()
            stop_event = asyncio.Event()
            initialized = False
            started = False
            polling = False
            try:
                await self.application.initialize()
                initialized = True
                await self.application.start()
                started = True
                await self._register_bot_commands()
                await self.application.updater.start_polling(drop_pending_updates=True)
                polling = True
                with self._loop_lock:
                    self._loop = loop
                    self._stop_event = stop_event
                    if self._stop_requested:
                        stop_event.set()
                backoff = 2.0
                await stop_event.wait()
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f'[-] Telegram gateway polling error: {exc} — retrying in {backoff:.0f}s...')
            finally:
                with self._loop_lock:
                    self._loop = None
                    self._stop_event = None
                if polling:
                    try:
                        await self.application.updater.stop()
                    except Exception as exc:
                        print(f'[-] Error stopping Telegram updater: {exc}')
                if started:
                    try:
                        await self.application.stop()
                    except Exception as exc:
                        print(f'[-] Error stopping Telegram application: {exc}')
                if initialized:
                    try:
                        await self.application.shutdown()
                    except Exception as exc:
                        print(f'[-] Error shutting down Telegram application: {exc}')

            if self._stop_requested:
                return
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, 30.0)

    # ---- Inbound message dispatch ----

    async def _on_message(self, update: Update, context):
        msg = update.effective_message
        if msg is None or msg.text is None:
            return
        chat = update.effective_chat
        if chat is None:
            return
        msg = _RetryingMessageProxy(msg)

        if not self._is_authorized(chat.id):
            await msg.reply_text(
                f'⛔ Unauthorized. Your chat id: {chat.id}\n'
                'Add it to TELEGRAM_CHAT_ACCESS in config.py to gain control.'
            )
            return

        text = msg.text
        if not text.startswith('/'):
            await msg.reply_text(self.help_text(chat.id))
            return

        parts = text.split()
        cmd = parts[0].split('@')[0].lower()
        args = parts[1:]
        await self._dispatch(cmd, args, msg, chat.id)

    async def _require_uid_for_chat(self, msg, chat_id: int) -> Optional[str]:
        uid = self._resolve_uid(chat_id)
        if uid is not None:
            return uid
        accessible = self._accessible_main_uids(chat_id)
        if not accessible:
            await msg.reply_text('⛔ You have no access to any account.')
        else:
            await msg.reply_text(
                f'⚠️ Select an account first.\n'
                f'/setuser <user_id>  available: {", ".join(accessible)}'
            )
        return None

    async def _send_b64_photo(self, chat_id: int, jpeg_b64: Optional[str], caption: Optional[str], label: str) -> bool:
        if not jpeg_b64 or self.application is None:
            return False
        try:
            img_bytes = base64.b64decode(jpeg_b64)
            await _call_tg_with_retry(
                lambda: self.application.bot.send_photo(
                    chat_id=chat_id, photo=BytesIO(img_bytes), caption=caption
                ),
                label=label,
            )
            return True
        except Exception as exc:
            print(f'[-] Telegram photo send failed ({label}): {exc}')
            return False

    async def _dispatch(self, cmd: str, args: list, msg, chat_id: int):
        try:
            await self._dispatch_inner(cmd, args, msg, chat_id)
        except (IPCUnavailableError, IPCTimeoutError):
            await msg.reply_text(MAIN_OFFLINE_REPLY)
        except IPCRemoteError as exc:
            await msg.reply_text(f'❌ Engine error: {exc}')
        except IPCError as exc:
            await msg.reply_text(f'❌ IPC error: {exc}')

    async def _dispatch_inner(self, cmd: str, args: list, msg, chat_id: int):
        # ---- Pure local commands ----
        if cmd == '/help':
            await msg.reply_text(self.help_text(chat_id))
            return

        if cmd == '/users':
            accessible = self._accessible_main_uids(chat_id)
            statuses: Dict[str, str] = {}
            try:
                health = await self._call_main('health', timeout=2.0)
                if isinstance(health, dict) and isinstance(health.get('statuses'), dict):
                    statuses = dict(health['statuses'])
            except IPCError:
                pass
            current = self._active_user.get(chat_id)
            label = current if current else '(all accessible)'
            lines = [f'👥 Accounts (watching: {label}):']
            for uid in accessible:
                marker = ' ◀' if uid == current else ''
                st = statuses.get(uid, 'offline/restarting')
                lines.append(f'  • {uid} — {st}{marker}')
            await msg.reply_text('\n'.join(lines))
            return

        if cmd == '/setuser':
            accessible = self._accessible_main_uids(chat_id)
            if not args:
                await msg.reply_text(f'Usage: /setuser <user_id>\nAvailable: {", ".join(accessible)}')
                return
            uid = args[0]
            if uid not in accessible:
                if uid in self._main_uids:
                    await msg.reply_text(f"⛔ You don't have access to '{uid}'.")
                else:
                    await msg.reply_text(f"❌ Unknown user '{uid}'. Available: {', '.join(accessible)}")
                return
            self._active_user[chat_id] = uid
            await msg.reply_text(f'✅ Now watching: {uid}')
            return

        if cmd == '/logs':
            if self._get_accessible_users(chat_id) is not None:
                await msg.reply_text('⛔ Admin access required for /logs.')
                return
            try:
                n = int(args[0]) if args else DEFAULT_LOGS_LINES
            except ValueError:
                await msg.reply_text(f'Usage: /logs [n] (1-{MAX_LOGS_LINES})')
                return
            n = max(1, min(MAX_LOGS_LINES, n))
            content = await asyncio.to_thread(read_recent_logs, n)
            if not content:
                content = '📋 Log file is empty.'
            elif len(content) > 4096:
                content = '...\n' + content[-4092:]
            await msg.reply_text(content)
            return

        if cmd == '/history':
            uid = await self._require_uid_for_chat(msg, chat_id)
            if uid is None:
                return
            try:
                n = int(args[0]) if args else 10
            except ValueError:
                await msg.reply_text('Usage: /history [n] (1-20)')
                return
            limit = max(1, min(MAX_HISTORY_LIMIT, n))
            logger = self._get_activity_logger(uid)
            records = await asyncio.to_thread(logger.fetch_all, limit)
            if not records:
                await msg.reply_text('📋 No records yet.')
                return
            lines = [f'📋 Last {len(records)} records:']
            for r in records:
                line = f"{r['id']}. [{r['time']}] {r['event']}"
                if r.get('info'):
                    line += f" — {r['info']}"
                if r['capture']:
                    line += f" — {r['capture']}"
                lines.append(line)
            text = '\n'.join(lines)
            if len(text) > 4096:
                text = text[:4093] + '...'
            await msg.reply_text(text)
            return

        if cmd == '/record':
            uid = await self._require_uid_for_chat(msg, chat_id)
            if uid is None:
                return
            try:
                record_id = int(args[0])
            except (ValueError, IndexError):
                await msg.reply_text('Usage: /record <id> — id from /history')
                return
            logger = self._get_activity_logger(uid)
            record = await asyncio.to_thread(logger.fetch_by_id, record_id)
            if record is None:
                await msg.reply_text(f'❌ No record with id {record_id}.')
                return
            line = f"#{record['id']} [{record['time']}] {record['event']}"
            if record.get('info'):
                line += f" — {record['info']}"
            if record['capture']:
                line += f" — {record['capture']}"
            await msg.reply_text(line)
            if record['capture']:
                await self._send_capture_photo(
                    chat_id,
                    record['capture'],
                    f"📸 {record['time']} — {record['capture']}",
                )
            return

        if cmd == '/set':
            await self._handle_set_alt(args, msg, chat_id)
            return

        if cmd == '/skip_alt_cycle':
            await self._handle_skip_alt_cycle(msg, chat_id)
            return

        if cmd == '/join_dget':
            await self._handle_join_dget(msg, chat_id)
            return

        if cmd in ('/record_vs_daily', '/record_vs_weekly', '/record_contribute'):
            await self._handle_record_vs(cmd, args, msg, chat_id)
            return

        if cmd == '/shield':
            await self._handle_shield(args, msg, chat_id)
            return

        if cmd == '/shield_alt':
            await self._handle_shield_alt(args, msg, chat_id)
            return

        if cmd == '/record_dsb':
            await self._handle_record_dsb(args, msg, chat_id)
            return

        if cmd == '/record_dsb_signup':
            await self._handle_record_dsb_signup(args, msg, chat_id)
            return

        if cmd == '/reboot':
            await self._handle_reboot(args, msg, chat_id)
            return

        # ---- Hybrid /status & /stats ----
        if cmd == '/status':
            if args and args[0].strip().lower() == 'alt':
                try:
                    report = await asyncio.to_thread(format_alt_status_report_pure)
                    await msg.reply_text(report)
                except Exception as exc:
                    await msg.reply_text(f'❌ Failed to load alt status: {exc}')
                return
            uid = await self._require_uid_for_chat(msg, chat_id)
            if uid is None:
                return
            res = await self._call_main(
                'engine.status', {'uid': uid, 'include_screenshot': True}, timeout=IPC_VISION_TIMEOUT
            )
            if not res.get('has_driver', True):
                await msg.reply_text('❌ No driver configured for this account.')
                return
            await msg.reply_text(res['text'])
            if not res.get('screenshot_ok') or not await self._send_b64_photo(
                chat_id, res.get('jpeg_b64'), None, 'status_screenshot'
            ):
                await msg.reply_text('❌ Screenshot failed (device not reachable?)')
            return

        if cmd == '/stats':
            if args and args[0].strip().lower() == 'alt':
                try:
                    report = await asyncio.to_thread(format_alt_stats_report_pure)
                    await msg.reply_text(report)
                except Exception as exc:
                    await msg.reply_text(f'❌ Failed to load alt stats: {exc}')
                return
            uid = await self._require_uid_for_chat(msg, chat_id)
            if uid is None:
                return
            res = await self._call_main('engine.stats', {'uid': uid}, timeout=IPC_FAST_TIMEOUT)
            await msg.reply_text(res['text'])
            return

        # ---- Main IPC commands ----
        if cmd not in COMMAND_SPEC_BY_CMD:
            await msg.reply_text(f'❓ Unknown command.\n{self.help_text(chat_id)}')
            return

        uid = await self._require_uid_for_chat(msg, chat_id)
        if uid is None:
            return
        await self._dispatch_main_ipc(cmd, args, msg, chat_id, uid)

    # ---- Alt / hybrid command handlers ----

    async def _handle_set_alt(self, args: list, msg, chat_id: int):
        usage = (
            'Usage:\n'
            '/set alt vs <on|off>\n'
            '/set alt dsb <on|off>\n'
            '/set alt donate <on|off>\n'
            f'/set alt rmd <0-{MAX_ALT_DONATE_RMD_COUNT}|off>'
        )
        if self._get_accessible_users(chat_id) is not None:
            await msg.reply_text('⛔ Admin access required for /set.')
            return
        if not args or args[0].strip().lower() != 'alt':
            await msg.reply_text(usage)
            return
        if len(args) == 1:
            try:
                report = await asyncio.to_thread(format_alt_status_report_pure)
                await msg.reply_text(report)
            except Exception as exc:
                await msg.reply_text(f'❌ Failed to load alt status: {exc}')
            return

        rmd_setting = normalize_alt_rmd_setting_name(args[1])
        rmd_raw_arg = None
        is_rmd_cmd = False
        if rmd_setting is not None:
            is_rmd_cmd = True
            if len(args) == 2:
                await msg.reply_text(f'Usage: /set alt rmd <0-{MAX_ALT_DONATE_RMD_COUNT}|off>')
                return
            if len(args) > 3:
                await msg.reply_text(usage)
                return
            rmd_raw_arg = args[2]
        elif (
            normalize_alt_feature_name(args[1]) == 'donate'
            and len(args) >= 3
            and normalize_alt_rmd_setting_name(args[2]) is not None
        ):
            is_rmd_cmd = True
            if len(args) == 3:
                await msg.reply_text(f'Usage: /set alt donate rmd <0-{MAX_ALT_DONATE_RMD_COUNT}|off>')
                return
            if len(args) > 4:
                await msg.reply_text(usage)
                return
            rmd_raw_arg = args[3]

        if is_rmd_cmd:
            raw_tok = str(rmd_raw_arg).strip()
            parsed_rmd: Optional[int]
            try:
                int_val = int(raw_tok)
            except ValueError:
                bool_val = _parse_bool_arg(raw_tok)
                if bool_val is False:
                    parsed_rmd = 0
                elif bool_val is True:
                    parsed_rmd = None
                else:
                    await msg.reply_text(
                        f"❌ Invalid RMD count '{rmd_raw_arg}'. Use 0-{MAX_ALT_DONATE_RMD_COUNT} or off.\n{usage}"
                    )
                    return
            else:
                if int_val < 0 or int_val > MAX_ALT_DONATE_RMD_COUNT:
                    await msg.reply_text(
                        f"❌ Invalid RMD count '{rmd_raw_arg}'. Use 0-{MAX_ALT_DONATE_RMD_COUNT} (0 = off).\n{usage}"
                    )
                    return
                parsed_rmd = int_val
            try:
                result = await asyncio.to_thread(set_alt_donate_rmd_count_pure, parsed_rmd)
            except Exception as exc:
                await msg.reply_text(f'❌ Failed to update alt rmd setting: {exc}')
                return
            await msg.reply_text(result.get('message') or '✅ Alt RMD setting updated.')
            return

        feature = normalize_alt_feature_name(args[1])
        if feature is None:
            await msg.reply_text(f"❌ Unknown alt setting '{args[1]}'.\n{usage}")
            return
        if len(args) == 2:
            await msg.reply_text(f'Usage: /set alt {feature} <on|off>')
            return
        if len(args) > 3:
            await msg.reply_text(usage)
            return
        val = _parse_bool_arg(args[2])
        if val is None:
            await msg.reply_text(f"❌ Invalid value '{args[2]}'. Use on or off.\n{usage}")
            return
        try:
            result = await asyncio.to_thread(set_alt_feature_enabled_pure, feature, val)
        except Exception as exc:
            await msg.reply_text(f'❌ Failed to update alt {feature} setting: {exc}')
            return
        if result.get('schedule_updated') and os.environ.get('BOT_SUPERVISED') == '1':
            trigger_path = _reload_alt_schedule_trigger_path()
            try:
                await asyncio.to_thread(_write_reload_alt_schedule_trigger, trigger_path, f'set_alt_{feature}')
            except Exception as exc:
                await msg.reply_text(
                    f"{result.get('message', '✅ Alt setting updated.')}\n"
                    f"⚠️ Setting saved, but failed to notify supervisor: {exc}"
                )
                return
        await msg.reply_text(result.get('message') or '✅ Alt setting updated.')

    async def _handle_skip_alt_cycle(self, msg, chat_id: int):
        if self._get_accessible_users(chat_id) is not None:
            await msg.reply_text('⛔ Admin access required for /skip_alt_cycle.')
            return
        if os.environ.get('BOT_SUPERVISED') != '1':
            await msg.reply_text('⚠️ /skip_alt_cycle requires running under supervisor.py (BOT_SUPERVISED=1).')
            return
        try:
            result = await asyncio.to_thread(skip_next_alt_cycle_pure)
        except Exception as exc:
            await msg.reply_text(f'❌ Failed to skip next alt cycle: {exc}')
            return
        if result.get('status') == 'skipped':
            trigger_path = _reload_alt_schedule_trigger_path()
            try:
                await asyncio.to_thread(_write_reload_alt_schedule_trigger, trigger_path)
            except Exception as exc:
                await msg.reply_text(
                    f"{result.get('message', '⏭️ Skipped next alt cycle.')}\n"
                    f"⚠️ Schedule updated, but failed to notify supervisor: {exc}"
                )
                return
        await msg.reply_text(result.get('message') or '⚠️ /skip_alt_cycle did not take effect.')

    async def _handle_join_dget(self, msg, chat_id: int):
        if self._get_accessible_users(chat_id) is not None:
            await msg.reply_text('⛔ Admin access required for /join_DGET.')
            return
        if os.environ.get('BOT_SUPERVISED') != '1':
            await msg.reply_text('⚠️ /join_DGET requires running under supervisor.py (BOT_SUPERVISED=1).')
            return
        try:
            await asyncio.to_thread(_write_reboot_alt_trigger, _reboot_alt_trigger_path(), 'join_dget')
        except Exception as exc:
            await msg.reply_text(f'❌ Failed to request alt_main.py join DGET: {exc}')
            return
        await msg.reply_text('🛡️ Launching alt_main.py to apply to alliance DGET (then continuing normal cycle).')

    async def _trigger_alt_shield(self, msg, chat_id: int, cmd_label: str, reply_text: str, priority=None):
        if self._get_accessible_users(chat_id) is not None:
            await msg.reply_text(f'⛔ Admin access required for {cmd_label}.')
            return
        if os.environ.get('BOT_SUPERVISED') != '1':
            await msg.reply_text(f'⚠️ {cmd_label} requires running under supervisor.py (BOT_SUPERVISED=1).')
            return
        payload = f"activate_shield:{','.join(str(h) for h in priority)}" if priority else 'activate_shield'
        try:
            await asyncio.to_thread(_write_reboot_alt_trigger, _reboot_alt_trigger_path(), payload)
        except Exception as exc:
            await msg.reply_text(f'❌ Failed to request alt_main.py shield activation: {exc}')
            return
        await msg.reply_text(reply_text)

    async def _handle_shield(self, args: list, msg, chat_id: int):
        if not args or not str(args[0]).strip():
            await msg.reply_text('Usage: /shield <main|alt|user_id> [12,8,24]')
            return
        target = str(args[0]).strip()
        target_low = target.lower()
        priority_override = None
        if len(args) >= 2:
            raw_prio = ' '.join(str(a) for a in args[1:]).strip()
            priority_override = _parse_shield_priority_arg(raw_prio)
            if not priority_override:
                await msg.reply_text(
                    f"❌ Invalid shield priority '{raw_prio}'. "
                    'Use comma-separated hours from 8, 12, 24, 72 (e.g. /shield main 12,8,24).'
                )
                return
        prio_suffix = f" (priority: {'→'.join(f'{h}h' for h in priority_override)})" if priority_override else ''

        if target_low == 'alt' or target_low in self._get_alt_user_ids():
            await self._trigger_alt_shield(
                msg,
                chat_id,
                '/shield alt',
                f'🛡️ Launching alt_main.py to activate base shield{prio_suffix} (then continuing normal cycle).',
                priority=priority_override,
            )
            return

        matched_uid = self._match_main_uid(target)
        if matched_uid is not None:
            if not self._can_access_user(chat_id, matched_uid):
                await msg.reply_text(f"⛔ You don't have access to '{matched_uid}'.")
                return
            kwargs = {'shield_priority': priority_override} if priority_override else {}
            res = await self._call_main(
                'engine.run',
                {'uid': matched_uid, 'task': 'shield', 'queue': True, 'kwargs': kwargs},
                timeout=IPC_FAST_TIMEOUT,
            )
            if not res.get('has_notifier'):
                await msg.reply_text(
                    f"🛡️ Queued Base Shield activation for '{matched_uid}'{prio_suffix} (will run after the current task finishes)."
                )
            return

        if target_low == 'main':
            uid = await self._require_uid_for_chat(msg, chat_id)
            if uid is None:
                return
            kwargs = {'shield_priority': priority_override} if priority_override else {}
            res = await self._call_main(
                'engine.run',
                {'uid': uid, 'task': 'shield', 'queue': True, 'kwargs': kwargs},
                timeout=IPC_FAST_TIMEOUT,
            )
            if not res.get('has_notifier'):
                await msg.reply_text(
                    f'🛡️ Queued Base Shield activation for {uid}{prio_suffix} (will run after the current task finishes).'
                )
            return

        await msg.reply_text(f"❌ Unknown shield target '{args[0]}'. Usage: /shield <main|alt|user_id> [12,8,24]")

    async def _handle_shield_alt(self, args: list, msg, chat_id: int):
        priority_override = None
        if args:
            raw_prio = ' '.join(str(a) for a in args).strip()
            priority_override = _parse_shield_priority_arg(raw_prio)
            if not priority_override:
                await msg.reply_text(
                    f"❌ Invalid shield priority '{raw_prio}'. "
                    'Use comma-separated hours from 8, 12, 24, 72 (e.g. /shield_alt 12,8,24).'
                )
                return
        prio_suffix = f" (priority: {'→'.join(f'{h}h' for h in priority_override)})" if priority_override else ''
        await self._trigger_alt_shield(
            msg,
            chat_id,
            '/shield_alt',
            f'🛡️ Launching alt_main.py to activate base shield{prio_suffix} (then continuing normal cycle).',
            priority=priority_override,
        )

    async def _handle_record_vs(self, cmd: str, args: list, msg, chat_id: int):
        if self._get_accessible_users(chat_id) is not None:
            await msg.reply_text(f'⛔ Admin access required for {cmd}.')
            return
        if os.environ.get('BOT_SUPERVISED') != '1':
            await msg.reply_text(f'⚠️ {cmd} requires running under supervisor.py (BOT_SUPERVISED=1).')
            return
        tokens = [str(a).strip().lower() for a in args]
        if cmd == '/record_vs_daily':
            allowed = {'today', 'current', 'test'}
            if (
                len(tokens) != len(set(tokens))
                or any(t not in allowed for t in tokens)
                or ('today' in tokens and 'current' in tokens)
            ):
                await msg.reply_text('Usage: /record_vs_daily [today] [test]')
                return
            slot = 'daily'
            target_day = 'current_day' if ('today' in tokens or 'current' in tokens) else None
            is_test = 'test' in tokens
        elif cmd == '/record_vs_weekly':
            if not tokens:
                is_test = False
            elif tokens == ['test']:
                is_test = True
            else:
                await msg.reply_text('Usage: /record_vs_weekly [test]')
                return
            slot = 'sat_weekly'
            target_day = None
        else:
            if not tokens:
                is_test = False
            elif tokens == ['test']:
                is_test = True
            else:
                await msg.reply_text('Usage: /record_contribute [test]')
                return
            slot = 'contribute'
            target_day = None

        run_kind = 'Contribution Records' if cmd == '/record_contribute' else 'VS Records'
        try:
            await asyncio.to_thread(
                _write_run_vs_records_trigger,
                _run_vs_records_trigger_path(),
                slot,
                target_day,
                is_test,
            )
        except Exception as exc:
            await msg.reply_text(f'❌ Failed to request {run_kind} run ({cmd}): {exc}')
            return
        notes = []
        if target_day == 'current_day':
            notes.append('today / current game day')
        if is_test:
            notes.append('TEST mode')
        detail = f" ({', '.join(notes)})" if notes else ''
        await msg.reply_text(f'📊 Launching alt_main.py for {run_kind} ({slot}{detail}) without stopping main.py.')

    def _match_main_uid(self, target: str) -> Optional[str]:
        if target in self._main_uids:
            return target
        target_low = target.lower()
        for uid in self._main_uids:
            if uid.lower() == target_low:
                return uid
        return None

    async def _handle_record_dsb(self, args: list, msg, chat_id: int):
        usage = 'Usage: /record_dsb <main|alt|user_id> [A|B|members|auto] [test]'
        if not args or not str(args[0]).strip():
            await msg.reply_text(usage)
            return
        target = str(args[0]).strip()
        target_low = target.lower()
        extra_tokens = [str(a).strip().lower() for a in args[1:] if str(a).strip()]
        is_test = False
        slot_token = None
        slot_aliases = {
            'a': 'fri_results',
            'teama': 'fri_results',
            'team_a': 'fri_results',
            'b': 'sat_results',
            'teamb': 'sat_results',
            'team_b': 'sat_results',
            'members': 'thu_members',
            'auto': 'auto',
        }
        for tok in extra_tokens:
            if tok == 'test':
                is_test = True
            elif tok in slot_aliases and slot_token is None:
                slot_token = slot_aliases[tok]
            else:
                await msg.reply_text(f"❌ Invalid argument '{tok}'. {usage}")
                return
        slot = slot_token or 'auto'
        test_suffix = ' (TEST mode)' if is_test else ''

        if target_low == 'alt' or target_low in self._get_alt_user_ids():
            if self._get_accessible_users(chat_id) is not None:
                await msg.reply_text('⛔ Admin access required for /record_dsb alt.')
                return
            if os.environ.get('BOT_SUPERVISED') != '1':
                await msg.reply_text('⚠️ /record_dsb alt requires running under supervisor.py (BOT_SUPERVISED=1).')
                return
            try:
                await asyncio.to_thread(_write_run_dsb_records_trigger, _run_dsb_records_trigger_path(), slot, is_test)
            except Exception as exc:
                await msg.reply_text(f'❌ Failed to request DSB Records run: {exc}')
                return
            await msg.reply_text(
                f'📊 Launching alt_main.py for DSB Records ({slot}{test_suffix}) without stopping main.py.'
            )
            return

        matched_uid = self._match_main_uid(target)
        if matched_uid is not None:
            if not self._can_access_user(chat_id, matched_uid):
                await msg.reply_text(f"⛔ You don't have access to '{matched_uid}'.")
                return
            res = await self._call_main(
                'engine.run',
                {'uid': matched_uid, 'task': 'dsb_records', 'queue': True, 'kwargs': {'dsb_slot': slot, 'dsb_test': is_test}},
                timeout=IPC_FAST_TIMEOUT,
            )
            if not res.get('has_notifier'):
                await msg.reply_text(
                    f"📊 Queued DSB Records ({slot}{test_suffix}) for '{matched_uid}' (will run after the current task finishes)."
                )
            return

        if target_low == 'main':
            uid = await self._require_uid_for_chat(msg, chat_id)
            if uid is None:
                return
            res = await self._call_main(
                'engine.run',
                {'uid': uid, 'task': 'dsb_records', 'queue': True, 'kwargs': {'dsb_slot': slot, 'dsb_test': is_test}},
                timeout=IPC_FAST_TIMEOUT,
            )
            if not res.get('has_notifier'):
                await msg.reply_text(
                    f'📊 Queued DSB Records ({slot}{test_suffix}) for {uid} (will run after the current task finishes).'
                )
            return

        await msg.reply_text(f"❌ Unknown DSB target '{args[0]}'. {usage}")

    async def _handle_record_dsb_signup(self, args: list, msg, chat_id: int):
        usage = 'Usage: /record_dsb_signup <main|alt|user_id> [A|B|all] [test]'
        if not args or not str(args[0]).strip():
            await msg.reply_text(usage)
            return
        target = str(args[0]).strip()
        target_low = target.lower()
        extra_tokens = [str(a).strip().lower() for a in args[1:] if str(a).strip()]
        is_test = False
        teams_choice = None
        team_aliases = {
            'a': ['A'],
            'teama': ['A'],
            'team_a': ['A'],
            'b': ['B'],
            'teamb': ['B'],
            'team_b': ['B'],
            'ab': ['A', 'B'],
            'all': ['A', 'B'],
            'both': ['A', 'B'],
        }
        for tok in extra_tokens:
            if tok == 'test' and not is_test:
                is_test = True
            elif tok in team_aliases and teams_choice is None:
                teams_choice = list(team_aliases[tok])
            else:
                await msg.reply_text(f"❌ Invalid argument '{tok}'. {usage}")
                return
        teams = teams_choice or ['A', 'B']
        teams_label = ','.join(teams)
        test_suffix = ' (TEST mode)' if is_test else ''

        if target_low == 'alt' or target_low in self._get_alt_user_ids():
            if self._get_accessible_users(chat_id) is not None:
                await msg.reply_text('⛔ Admin access required for /record_dsb_signup alt.')
                return
            if os.environ.get('BOT_SUPERVISED') != '1':
                await msg.reply_text('⚠️ /record_dsb_signup alt requires running under supervisor.py (BOT_SUPERVISED=1).')
                return
            try:
                await asyncio.to_thread(
                    _write_run_dsb_records_trigger, _run_dsb_records_trigger_path(), 'signup', is_test, teams
                )
            except Exception as exc:
                await msg.reply_text(f'❌ Failed to request DSB Signup run: {exc}')
                return
            await msg.reply_text(
                f'📊 Launching alt_main.py for DSB Signup ({teams_label}{test_suffix}) without stopping main.py.'
            )
            return

        matched_uid = self._match_main_uid(target)
        if matched_uid is not None:
            if not self._can_access_user(chat_id, matched_uid):
                await msg.reply_text(f"⛔ You don't have access to '{matched_uid}'.")
                return
            res = await self._call_main(
                'engine.run',
                {
                    'uid': matched_uid,
                    'task': 'dsb_records',
                    'queue': True,
                    'kwargs': {'dsb_slot': 'signup', 'dsb_test': is_test, 'dsb_teams': teams},
                },
                timeout=IPC_FAST_TIMEOUT,
            )
            if not res.get('has_notifier'):
                await msg.reply_text(
                    f"📊 Queued DSB Signup ({teams_label}{test_suffix}) for '{matched_uid}' (will run after the current task finishes)."
                )
            return

        if target_low == 'main':
            uid = await self._require_uid_for_chat(msg, chat_id)
            if uid is None:
                return
            res = await self._call_main(
                'engine.run',
                {
                    'uid': uid,
                    'task': 'dsb_records',
                    'queue': True,
                    'kwargs': {'dsb_slot': 'signup', 'dsb_test': is_test, 'dsb_teams': teams},
                },
                timeout=IPC_FAST_TIMEOUT,
            )
            if not res.get('has_notifier'):
                await msg.reply_text(
                    f'📊 Queued DSB Signup ({teams_label}{test_suffix}) for {uid} (will run after the current task finishes).'
                )
            return

        await msg.reply_text(f"❌ Unknown DSB target '{args[0]}'. {usage}")

    async def _handle_reboot(self, args: list, msg, chat_id: int):
        if self._get_accessible_users(chat_id) is not None:
            await msg.reply_text('⛔ Admin access required for /reboot.')
            return
        if len(args) == 1 and args[0].lower() == 'alt':
            if os.environ.get('BOT_SUPERVISED') != '1':
                await msg.reply_text('⚠️ /reboot alt requires running under supervisor.py (BOT_SUPERVISED=1).')
                return
            try:
                await asyncio.to_thread(_write_reboot_alt_trigger, _reboot_alt_trigger_path())
            except Exception as exc:
                await msg.reply_text(f'❌ Failed to request alt_main.py restart: {exc}')
                return
            await msg.reply_text('🔄 Alt bot restart requested (alt_main.py will restart without stopping main.py).')
            return
        if len(args) == 1 and args[0].lower() in ('tg', 'gateway', 'tg_gateway'):
            self.exit_code = EXIT_REBOOT
            await msg.reply_text('🔄 Rebooting tg_gateway.py (main.py and alt_main.py stay running)...')
            self.request_stop()
            return

        if not args:
            auto_start = False
            label = 'paused'
        elif len(args) == 1 and args[0].lower() in ('start', '-s', '--start', 's'):
            auto_start = True
            label = 'auto-start (-s)'
        else:
            await msg.reply_text(
                'Usage: /reboot [start|alt|tg]\n'
                '  /reboot       — restart main.py (paused)\n'
                '  /reboot start — restart main.py -s (auto-start)\n'
                '  /reboot alt   — restart alt_main.py independently (supervised only)\n'
                '  /reboot tg    — restart tg_gateway.py independently'
            )
            return

        extra = (
            ' (tg_gateway stays online; alt_main.py will also restart 10 min after main.py starts.)'
            if os.environ.get('BOT_SUPERVISED') == '1'
            else ' (tg_gateway stays online.)'
        )
        try:
            await self._call_main('main.reboot', {'auto_start': auto_start}, timeout=3.0)
            await msg.reply_text(f'🔄 Rebooting main.py ({label})...{extra}')
            return
        except (IPCUnavailableError, IPCTimeoutError):
            if os.environ.get('BOT_SUPERVISED') == '1':
                mode = 'start' if auto_start else 'paused'
                try:
                    await asyncio.to_thread(_write_reboot_main_trigger, _reboot_main_trigger_path(), mode)
                except Exception as exc:
                    await msg.reply_text(f'❌ Failed to request main.py restart via supervisor: {exc}')
                    return
                await msg.reply_text(
                    f'🔄 main.py was unreachable — requested supervisor restart ({label})...{extra}'
                )
                return
            await msg.reply_text(MAIN_OFFLINE_REPLY)

    # ---- Main IPC command dispatcher ----

    async def _dispatch_main_ipc(self, cmd: str, args: list, msg, chat_id: int, uid: str):
        if cmd in ('/start', '/stop', '/pause', '/resume', '/kill'):
            await self._call_main(
                'engine.control', {'uid': uid, 'action': cmd.lstrip('/')}, timeout=IPC_FAST_TIMEOUT
            )
            return

        if cmd == '/report':
            res = await self._call_main('engine.report', {'uid': uid}, timeout=IPC_FAST_TIMEOUT)
            await msg.reply_text(res['text'])
            return

        if cmd == '/tasks':
            res = await self._call_main('engine.tasks', {'uid': uid}, timeout=IPC_FAST_TIMEOUT)
            await msg.reply_text(res['text'])
            return

        if cmd == '/run':
            if not args:
                await msg.reply_text(f"Usage: /run <task>. Available: {', '.join(self._task_names)}")
                return
            await self._call_main(
                'engine.run', {'uid': uid, 'task': args[0].lower(), 'queue': False}, timeout=IPC_FAST_TIMEOUT
            )
            return

        if cmd == '/enable':
            if not args:
                await msg.reply_text('Usage: /enable <dig|help|lucky_gift|congratulations|gather|alli_gather|de|ds|dw|zb>')
                return
            await self._call_main('engine.enable', {'uid': uid, 'task': args[0].lower()}, timeout=IPC_FAST_TIMEOUT)
            return

        if cmd == '/disable':
            if not args:
                await msg.reply_text('Usage: /disable <dig|help|lucky_gift|congratulations|gather|alli_gather|rally|de|ds|dw|zb>')
                return
            await self._call_main('engine.disable', {'uid': uid, 'task': args[0].lower()}, timeout=IPC_FAST_TIMEOUT)
            return

        if cmd in ('/resetstats', '/clearstats'):
            today_only = bool(args and args[0].lower() == 'today')
            res = await self._call_main(
                'engine.reset_stats', {'uid': uid, 'today_only': today_only}, timeout=IPC_FAST_TIMEOUT
            )
            await msg.reply_text(res['text'])
            return

        if cmd == '/squads':
            res = await self._call_main('engine.squads', {'uid': uid}, timeout=IPC_VISION_TIMEOUT)
            await msg.reply_text(res['text'])
            if res.get('jpeg_b64'):
                ok = await self._send_b64_photo(
                    chat_id, res['jpeg_b64'], '👥 Tracked Squad 1-4 Leader Avatars', 'send_squad_preview'
                )
                if not ok:
                    await msg.reply_text("⚠️ Couldn't send squad preview photo.")
            return

        if cmd == '/learnsquads':
            res = await self._call_main(
                'engine.run', {'uid': uid, 'task': 'learn_squads', 'queue': True}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('has_notifier'):
                await msg.reply_text(
                    '🔍 Queued squad avatar learning (will capture Squad 1-4 portraits from Dispatch screen)...'
                )
            return

        if cmd == '/setdig':
            if not args:
                await msg.reply_text('Usage: /setdig <strategy>')
                return
            await self._call_main('engine.set_dig', {'uid': uid, 'strategy': args[0].lower()}, timeout=IPC_FAST_TIMEOUT)
            return

        if cmd == '/setinterval':
            if len(args) < 1:
                await msg.reply_text('Usage: /setinterval <value>')
                return
            try:
                value = float(args[0])
            except ValueError:
                await msg.reply_text('Value must be a float.')
                return
            if not math.isfinite(value) or value <= 0:
                await msg.reply_text('Value must be a positive number.')
                return
            res = await self._call_main('engine.set_interval', {'uid': uid, 'value': value}, timeout=IPC_FAST_TIMEOUT)
            if not res.get('ok'):
                await msg.reply_text('Value must be a positive number.')
                return
            await msg.reply_text(f'✅ Cycle interval set to {value}s')
            return

        if cmd == '/recover':
            if not args:
                res = await self._call_main('engine.recover', {'uid': uid, 'mode': None}, timeout=IPC_FAST_TIMEOUT)
                await msg.reply_text(f"{res['text']}\nUsage: /recover <off|safe|full>")
                return
            mode = args[0].lower()
            res = await self._call_main('engine.recover', {'uid': uid, 'mode': mode}, timeout=IPC_FAST_TIMEOUT)
            if not res.get('ok'):
                await msg.reply_text(f"❌ Invalid recover mode '{mode}'. Usage: /recover <off|safe|full>")
            elif not res.get('has_notifier'):
                await msg.reply_text(f'✅ Recover mode set to: {mode}')
            return

        if cmd in ('/setde', '/setds', '/setdw', '/setzb', '/setzbwhitelist'):
            await self._handle_rally_config(cmd, args, msg, uid)
            return

        if cmd in ('/setalli_gather', '/setalligather', '/setalliance_gather'):
            await self._handle_set_alliance_gather(args, msg, uid)
            return

        if cmd == '/setgather':
            await self._handle_set_gather(args, msg, uid)
            return

        if cmd == '/monday_gather':
            if not args:
                res = await self._call_main(
                    'engine.set_gather', {'uid': uid, 'sub': 'monday_status'}, timeout=IPC_FAST_TIMEOUT
                )
                await msg.reply_text(f"{res['text']}\nUsage: /monday_gather <on|off>")
                return
            arg0 = args[0].lower()
            if arg0 not in ('on', 'off'):
                await msg.reply_text('Usage: /monday_gather <on|off>')
                return
            val = arg0 == 'on'
            res = await self._call_main(
                'engine.set_gather', {'uid': uid, 'sub': 'monday', 'value': val}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('has_notifier'):
                await msg.reply_text(
                    '🌙 Monday Gather weekly schedule enabled.' if val else '⏹️ Monday Gather disabled.'
                )
            return

        if cmd == '/screenshot':
            res = await self._call_main(
                'driver.screenshot', {'uid': uid, 'annotated': True}, timeout=IPC_VISION_TIMEOUT
            )
            if not res.get('ok') or not await self._send_b64_photo(
                chat_id, res.get('jpeg_b64'), res.get('caption'), 'send_screenshot'
            ):
                await msg.reply_text('❌ Screenshot failed (device not reachable?)')
            return

        if cmd == '/capture':
            prefix = ''.join(c for c in args[0] if c.isalnum() or c == '_') if args else 'manual'
            if not prefix:
                prefix = 'manual'
            res = await self._call_main(
                'driver.capture', {'uid': uid, 'prefix': prefix}, timeout=IPC_VISION_TIMEOUT
            )
            file_name = res.get('file_name')
            if file_name:
                await msg.reply_text(f'💾 Saved {file_name} to captures/.')
            else:
                await msg.reply_text('❌ Screenshot failed (device not reachable?)')
            return

        if cmd == '/ocr':
            target = ' '.join(args) if args else None
            res = await self._call_main(
                'driver.ocr', {'uid': uid, 'target': target}, timeout=IPC_VISION_TIMEOUT
            )
            if not res.get('screenshot_ok'):
                await msg.reply_text('❌ Screenshot failed (device not reachable?)')
                return
            if target:
                if res.get('found'):
                    await msg.reply_text(f"✅ Found '{target}' on screen.")
                else:
                    await msg.reply_text(f"❌ '{target}' not found on screen.")
                return
            texts = res.get('texts') or []
            if not texts:
                await msg.reply_text('🔤 No text recognized.')
                return
            joined = ' | '.join(texts)
            if len(joined) > 3000:
                joined = joined[:3000] + '…'
            await msg.reply_text(f'🔤 Recognized:\n{joined}')
            return

        if cmd == '/tap':
            try:
                x, y = int(args[0]), int(args[1])
            except (ValueError, IndexError):
                await msg.reply_text('Usage: /tap <x> <y>')
                return
            if not (0 <= x <= MAX_COORD and 0 <= y <= MAX_COORD):
                await msg.reply_text(f'Coordinates must be within 0..{MAX_COORD}.')
                return
            await self._call_main('driver.tap', {'uid': uid, 'x': x, 'y': y}, timeout=IPC_DEFAULT_TIMEOUT)
            await msg.reply_text(f'✅ Tapped ({x}, {y})')
            ss = await self._call_main(
                'driver.screenshot', {'uid': uid, 'annotated': True}, timeout=IPC_VISION_TIMEOUT
            )
            if not ss.get('ok') or not await self._send_b64_photo(
                chat_id, ss.get('jpeg_b64'), ss.get('caption'), 'tap_screenshot'
            ):
                await msg.reply_text('❌ Screenshot failed (device not reachable?)')
            return

        if cmd == '/swipe':
            try:
                x1, y1, x2, y2 = (int(a) for a in args[:4])
                duration = int(args[4]) if len(args) > 4 else 350
            except (ValueError, IndexError):
                await msg.reply_text('Usage: /swipe <x1> <y1> <x2> <y2> [duration_ms]')
                return
            if not all(0 <= c <= MAX_COORD for c in (x1, y1, x2, y2)):
                await msg.reply_text(f'Coordinates must be within 0..{MAX_COORD}.')
                return
            if not (MIN_SWIPE_MS <= duration <= MAX_SWIPE_MS):
                await msg.reply_text(f'Duration must be within {MIN_SWIPE_MS}..{MAX_SWIPE_MS} ms.')
                return
            await self._call_main(
                'driver.swipe',
                {'uid': uid, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'duration': duration},
                timeout=IPC_DEFAULT_TIMEOUT,
            )
            await msg.reply_text(f'✅ Swiped ({x1},{y1}) -> ({x2},{y2})')
            return

        if cmd == '/back':
            await self._call_main('driver.back', {'uid': uid}, timeout=IPC_DEFAULT_TIMEOUT)
            await msg.reply_text('✅ Back pressed')
            return

    async def _handle_rally_config(self, cmd: str, args: list, msg, uid: str):
        if cmd in ('/setde', '/setds', '/setdw', '/setzb') and args and args[0].lower() == 'squads':
            rally_meta = {
                '/setde': ('DE', 'Doom Elite', '2,3'),
                '/setds': ('DS', self._ds_default_name, '2,3'),
                '/setdw': ('DW', 'Doom Walker', '1'),
                '/setzb': ('ZB', 'Zombie Boss', '1'),
            }
            code, label, example = rally_meta[cmd]
            squads = _parse_rally_squads_args(args[1:])
            if squads is None:
                await msg.reply_text(f'Usage: {cmd} squads <1..4, e.g. {example}>')
                return
            res = await self._call_main(
                'engine.set_rally_squads',
                {'uid': uid, 'rally_code': code, 'squads': squads},
                timeout=IPC_FAST_TIMEOUT,
            )
            if code == 'DS' and res.get('ds_label'):
                label = res['ds_label']
            if not res.get('ok'):
                if not res.get('has_notifier'):
                    await msg.reply_text(f'❌ Invalid squads. Usage: {cmd} squads <1..4, e.g. {example}>')
            elif not res.get('has_notifier'):
                await msg.reply_text(f'✅ {label} squads set to {squads}')
            return

        if cmd == '/setde' and args and args[0].lower() in ('daily', 'auto'):
            de_daily_usage = 'Usage: /setde daily <on|off|count> (e.g. /setde daily on, /setde daily 40, /setde daily off)'
            if len(args) < 2 or len(args) > 3:
                await msg.reply_text(de_daily_usage)
                return
            arg1_low = args[1].strip().lower()
            target_arg = None
            if arg1_low in ('on', 'yes', 'true', 'off', 'no', 'false'):
                enabled_arg = arg1_low in ('on', 'yes', 'true')
                if len(args) == 3:
                    try:
                        target_arg = int(args[2])
                    except ValueError:
                        await msg.reply_text(de_daily_usage)
                        return
                    if target_arg < 1:
                        await msg.reply_text(de_daily_usage)
                        return
            else:
                if len(args) != 2:
                    await msg.reply_text(de_daily_usage)
                    return
                try:
                    target_arg = int(args[1])
                except ValueError:
                    await msg.reply_text(de_daily_usage)
                    return
                if target_arg < 1:
                    await msg.reply_text(de_daily_usage)
                    return
                enabled_arg = True
            res = await self._call_main(
                'engine.set_daily_de',
                {'uid': uid, 'enabled': enabled_arg, 'target': target_arg},
                timeout=IPC_FAST_TIMEOUT,
            )
            if not res.get('ok'):
                if not res.get('has_notifier'):
                    await msg.reply_text(f'❌ Invalid daily DE setting. {de_daily_usage}')
            elif not res.get('has_notifier'):
                if target_arg is not None:
                    await msg.reply_text(
                        f"✅ Daily auto-DE set to {'on' if enabled_arg else 'off'} (target: {target_arg}, cutoff 12:30)."
                    )
                else:
                    await msg.reply_text(f"✅ Daily auto-DE set to {'on' if enabled_arg else 'off'}.")
            return

        if cmd == '/setds' and args and args[0].lower() == 'name':
            ds_name_usage = 'Usage: /setds name <name|reset> (e.g. /setds name 鐵血戰車)'
            if len(args) == 1:
                res = await self._call_main(
                    'engine.set_rally_ds_name', {'uid': uid, 'query_only': True}, timeout=IPC_FAST_TIMEOUT
                )
                cur_name = res['cur_name']
                default_name = res['default_name']
                suffix = f' (default: {default_name})' if cur_name != default_name else ' (config default)'
                await msg.reply_text(f'🏷️ DS monster name: {cur_name}{suffix}\n{ds_name_usage}')
                return
            raw_new_name = ' '.join(args[1:]).strip()
            if not raw_new_name:
                await msg.reply_text(ds_name_usage)
                return
            is_reset = raw_new_name.lower() in ('reset', 'default')
            res = await self._call_main(
                'engine.set_rally_ds_name',
                {'uid': uid, 'name': None if is_reset else raw_new_name},
                timeout=IPC_FAST_TIMEOUT,
            )
            if not res.get('ok'):
                if not res.get('has_notifier'):
                    await msg.reply_text(f'❌ Invalid DS monster name. {ds_name_usage}')
            elif not res.get('has_notifier'):
                if is_reset:
                    await msg.reply_text(f"✅ DS monster name reset to config default: {res['default_name']}")
                else:
                    await msg.reply_text(f'✅ DS monster name set to: {raw_new_name}')
            return

        if cmd == '/setds' and args and args[0].lower() in ('daily', 'limit'):
            ds_daily_usage = 'Usage: /setds daily <count|off> (0 = off, e.g. /setds daily 20, /setds daily off)'
            if len(args) != 2:
                await msg.reply_text(ds_daily_usage)
                return
            arg1_low = args[1].strip().lower()
            if arg1_low in ('off', 'no', 'false'):
                target_arg = 0
            else:
                try:
                    target_arg = int(args[1])
                except ValueError:
                    await msg.reply_text(ds_daily_usage)
                    return
                if target_arg < 0:
                    await msg.reply_text(ds_daily_usage)
                    return
            res = await self._call_main(
                'engine.set_daily_ds', {'uid': uid, 'target': target_arg}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('ok'):
                if not res.get('has_notifier'):
                    await msg.reply_text(f'❌ Invalid daily DS limit. {ds_daily_usage}')
            elif not res.get('has_notifier'):
                if target_arg > 0:
                    await msg.reply_text(f'✅ Daily DS limit set to {target_arg} joins (11:00–10:59).')
                else:
                    await msg.reply_text('✅ Daily DS limit disabled (unlimited).')
            return

        if cmd == '/setdw' and args and args[0].lower() in ('daily', 'auto'):
            daily_usage = 'Usage: /setdw daily <on|off>'
            if len(args) < 2:
                await msg.reply_text(daily_usage)
                return
            val = _parse_bool_arg(args[1])
            if val is None:
                await msg.reply_text(daily_usage)
                return
            res = await self._call_main(
                'engine.set_daily_dw', {'uid': uid, 'enabled': val}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('has_notifier'):
                await msg.reply_text(f"✅ Daily 11:00 auto-DW set to {'on' if val else 'off'}.")
            return

        if cmd in ('/setde', '/setds', '/setdw'):
            kind = cmd[-2:].upper()
            if kind == 'DE':
                label = 'Doom Elite'
                usage = (
                    'Usage: /setde <enabled> <min,max>\nExample: /setde yes 15,30\n'
                    'Also: /setde squads <2,3> | /setde daily <on|off|40>'
                )
            elif kind == 'DS':
                label = self._ds_default_name
                usage = (
                    'Usage: /setds <enabled> <min,max>\nExample: /setds yes 15,30\n'
                    'Also: /setds squads <2,3> | /setds daily <count|off> | /setds name <text|reset>'
                )
            else:
                label = 'Doom Walker'
                usage = (
                    'Usage: /setdw <enabled> <min,max>\nExample: /setdw yes 210,220\n'
                    'Also: /setdw squads <1> | /setdw daily <on|off>'
                )
            if not args:
                res = await self._call_main(
                    'engine.get_rally_status', {'uid': uid, 'kind': kind}, timeout=IPC_FAST_TIMEOUT
                )
                if res.get('text'):
                    await msg.reply_text(f"{res['text']}\n{usage}")
                else:
                    await msg.reply_text(usage)
                return
            if len(args) < 2:
                await msg.reply_text(usage)
                return
            enabled = _parse_bool_arg(args[0])
            if enabled is None:
                await msg.reply_text(f"❌ Invalid enabled value '{args[0]}'.\n{usage}")
                return
            min_lv, max_lv, err = _parse_level_range_args(args[1:])
            if err is not None:
                await msg.reply_text(f'{err}\n{usage}' if err else usage)
                return
            res = await self._call_main(
                'engine.set_rally_pref',
                {'uid': uid, 'kind': kind, 'enabled': enabled, 'min_lv': min_lv, 'max_lv': max_lv},
                timeout=IPC_FAST_TIMEOUT,
            )
            if kind == 'DS' and res.get('ds_label'):
                label = res['ds_label']
            if res.get('ok') and not res.get('has_notifier'):
                if min_lv is not None:
                    await msg.reply_text(f'✅ {label} set to enabled={enabled}, level={min_lv}-{max_lv}')
                else:
                    await msg.reply_text(f'✅ {label} set to enabled={enabled}, level={max_lv}')
            return

        if cmd == '/setzbwhitelist':
            wl_usage = 'Usage: /setzb whitelist <on|off|add|remove> <name>'
            if len(args) < 2:
                await msg.reply_text(wl_usage)
                return
            enabled = _parse_bool_arg(args[0], extra_true=('add',), extra_false=('remove', 'del'))
            if enabled is None:
                await msg.reply_text(f"❌ Invalid action '{args[0]}'.\n{wl_usage}")
                return
            name = ' '.join(args[1:])
            res = await self._call_main(
                'engine.set_zb_whitelist', {'uid': uid, 'enabled': enabled, 'name': name}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('has_notifier'):
                await msg.reply_text(f"✅ Zombie Boss whitelist {'added' if enabled else 'removed'}: {name}")
            return

        # /setzb
        if args and args[0].lower() == 'any':
            any_usage = 'Usage: /setzb any <level> (0 = off, e.g. /setzb any 60)'
            if len(args) != 2:
                await msg.reply_text(any_usage)
                return
            try:
                lv = int(args[1])
            except ValueError:
                await msg.reply_text(any_usage)
                return
            if lv < 0:
                await msg.reply_text(any_usage)
                return
            res = await self._call_main('engine.set_zb_any', {'uid': uid, 'level': lv}, timeout=IPC_FAST_TIMEOUT)
            if not res.get('ok'):
                if not res.get('has_notifier'):
                    await msg.reply_text(f'❌ Invalid level. {any_usage}')
            elif not res.get('has_notifier'):
                if lv == 0:
                    await msg.reply_text('✅ Zombie Boss any-squad mode disabled.')
                else:
                    await msg.reply_text(f'✅ Zombie Boss <= {lv} set to allow any idle/returning squad.')
            return

        if args and args[0].lower() == 'lead':
            lead_usage = 'Usage: /setzb lead [<name> <level>] (0 = remove, e.g. /setzb lead Mini Hades 85)'
            if len(args) == 1:
                res = await self._call_main('engine.get_zb_leads', {'uid': uid}, timeout=IPC_FAST_TIMEOUT)
                if res.get('text'):
                    await msg.reply_text(f"{res['text']}\n{lead_usage}")
                else:
                    await msg.reply_text(lead_usage)
                return
            if len(args) < 3:
                await msg.reply_text(lead_usage)
                return
            lead_name = ' '.join(args[1:-1]).strip()
            if not lead_name:
                await msg.reply_text(lead_usage)
                return
            try:
                lv = int(args[-1])
            except ValueError:
                await msg.reply_text(lead_usage)
                return
            if lv < 0:
                await msg.reply_text(lead_usage)
                return
            res = await self._call_main(
                'engine.set_zb_lead', {'uid': uid, 'lead_name': lead_name, 'level': lv}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('ok'):
                if not res.get('has_notifier'):
                    await msg.reply_text(f'❌ Could not update ZB lead {lead_name!r}.')
            elif not res.get('has_notifier'):
                if lv == 0:
                    await msg.reply_text(f"✅ Removed ZB lead override for '{lead_name}'.")
                else:
                    await msg.reply_text(f"✅ Zombie Boss lead '{lead_name}' set to <= {lv} any-squad.")
            return

        if args and args[0].lower() in ('whitelist', 'wl'):
            wl_usage = 'Usage: /setzb whitelist <on|off|add|remove> <name>'
            if len(args) < 3:
                await msg.reply_text(wl_usage)
                return
            enabled = _parse_bool_arg(args[1], extra_true=('add',), extra_false=('remove', 'del'))
            if enabled is None:
                await msg.reply_text(f"❌ Invalid action '{args[1]}'.\n{wl_usage}")
                return
            name = ' '.join(args[2:])
            res = await self._call_main(
                'engine.set_zb_whitelist', {'uid': uid, 'enabled': enabled, 'name': name}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('has_notifier'):
                await msg.reply_text(f"✅ Zombie Boss whitelist {'added' if enabled else 'removed'}: {name}")
            return

        zb_usage = (
            'Usage: /setzb <enabled> <level> | squads <1> | any <60> | lead [<name> <level>] | whitelist <on|off|add|remove> <name>\n'
            'Example: /setzb yes 80'
        )
        if len(args) < 2:
            await msg.reply_text(zb_usage)
            return
        enabled = _parse_bool_arg(args[0])
        if enabled is None:
            await msg.reply_text(f"❌ Invalid enabled value '{args[0]}'.\n{zb_usage}")
            return
        try:
            level = int(args[1])
        except ValueError:
            await msg.reply_text('Level must be an integer.')
            return
        if level < 1:
            await msg.reply_text(f'❌ Level must be >= 1.\n{zb_usage}')
            return
        res = await self._call_main(
            'engine.set_rally_pref',
            {'uid': uid, 'kind': 'ZB', 'enabled': enabled, 'min_lv': None, 'max_lv': level},
            timeout=IPC_FAST_TIMEOUT,
        )
        if res.get('ok') and not res.get('has_notifier'):
            await msg.reply_text(f'✅ Zombie Boss set to enabled={enabled}, level={level}')

    async def _handle_set_alliance_gather(self, args: list, msg, uid: str):
        usage = 'Usage:\n/setalli_gather <on|off>\n/setalli_gather squads <2,3,4>'
        if not args:
            res = await self._call_main(
                'engine.set_alliance_gather', {'uid': uid, 'action': 'status'}, timeout=IPC_FAST_TIMEOUT
            )
            status_txt = res.get('text') or ''
            await msg.reply_text(f'{status_txt}\n{usage}'.strip())
            return
        sub = args[0].lower()
        if len(args) == 1 and sub in ('on', 'yes', 'enable', 'true', '1'):
            res = await self._call_main(
                'engine.set_alliance_gather', {'uid': uid, 'action': 'enable'}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('has_notifier'):
                await msg.reply_text('✅ Alliance Gather enabled.')
            return
        if len(args) == 1 and sub in ('off', 'no', 'disable', 'false', '0'):
            res = await self._call_main(
                'engine.set_alliance_gather', {'uid': uid, 'action': 'disable'}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('has_notifier'):
                await msg.reply_text('⏸️ Alliance Gather disabled.')
            return
        if sub == 'squads':
            if len(args) < 2:
                await msg.reply_text('Usage: /setalli_gather squads <2,3,4>')
                return
            squads = _parse_int_list_args(args[1:])
            if squads is None:
                await msg.reply_text('Usage: /setalli_gather squads <2,3,4>')
                return
        else:
            squads = _parse_int_list_args(args)
            if squads is None:
                await msg.reply_text(usage)
                return
        res = await self._call_main(
            'engine.set_alliance_gather', {'uid': uid, 'action': 'squads', 'squads': squads}, timeout=IPC_FAST_TIMEOUT
        )
        if not res.get('ok'):
            if not res.get('has_notifier'):
                await msg.reply_text('❌ Invalid squads. Specify squad IDs in 1..4 (e.g. 2,3,4).')
        elif not res.get('has_notifier'):
            await msg.reply_text(f"✅ Alliance Gather squads set to: {', '.join(str(s) for s in squads)}")

    async def _handle_set_gather(self, args: list, msg, uid: str):
        usage = (
            'Usage:\n'
            '/setgather monday <on|off>\n'
            '/setgather satpause <on|off>\n'
            '/setgather dailyrecall <on|off>\n'
            '/setgather squads <2,3,4>\n'
            '/setgather levels <min,max> (e.g. 6,12 or 6-12)'
        )
        if not args:
            res = await self._call_main(
                'engine.set_gather', {'uid': uid, 'sub': 'status'}, timeout=IPC_FAST_TIMEOUT
            )
            await msg.reply_text(f"{res['text']}\n{usage}")
            return
        sub = args[0].lower()
        if sub in ('monday', 'satpause', 'dailyrecall', 'daily_recall'):
            canonical = 'dailyrecall' if sub in ('dailyrecall', 'daily_recall') else sub
            if len(args) < 2 or args[1].lower() not in ('on', 'off'):
                await msg.reply_text(f'Usage: /setgather {canonical} <on|off>')
                return
            val = args[1].lower() == 'on'
            res = await self._call_main(
                'engine.set_gather', {'uid': uid, 'sub': canonical, 'value': val}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('has_notifier'):
                await msg.reply_text(f"✅ Gather {canonical} set to {'on' if val else 'off'}.")
            return
        if sub == 'squads':
            if len(args) < 2:
                await msg.reply_text('Usage: /setgather squads <2,3,4>')
                return
            squads = _parse_int_list_args(args[1:])
            if squads is None:
                await msg.reply_text('Usage: /setgather squads <2,3,4>')
                return
            res = await self._call_main(
                'engine.set_gather', {'uid': uid, 'sub': 'squads', 'value': squads}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('ok'):
                if not res.get('has_notifier'):
                    await msg.reply_text(
                        '❌ Invalid squads. Must be non-empty squad IDs in 2..4 (Squad 1 is reserved).'
                    )
            elif not res.get('has_notifier'):
                await msg.reply_text(f"✅ Gather squads set to: {','.join(str(s) for s in squads)}")
            return
        if sub == 'levels':
            levels_usage = 'Usage: /setgather levels <min,max> (e.g. 6,12 or 6-12)'
            if len(args) < 2:
                await msg.reply_text(levels_usage)
                return
            levels = _parse_gather_levels_args(args[1:])
            if levels is None:
                await msg.reply_text(levels_usage)
                return
            res = await self._call_main(
                'engine.set_gather', {'uid': uid, 'sub': 'levels', 'value': levels}, timeout=IPC_FAST_TIMEOUT
            )
            if not res.get('ok'):
                if not res.get('has_notifier'):
                    await msg.reply_text(
                        f'❌ Invalid levels. Must be gold mine level range in '
                        f'{GATHER_MIN_LEVEL}..{GATHER_MAX_LEVEL} (e.g. 6,12 or 6-12).'
                    )
            elif not res.get('has_notifier'):
                await msg.reply_text(f"✅ Gather levels set to: {'→'.join(str(lv) for lv in levels)}")
            return
        await msg.reply_text(usage)


def main() -> int:
    setup_file_logging(filename='tg_gateway.log')
    if not TELEGRAM_BOT_TOKEN:
        print('[-] TELEGRAM_BOT_TOKEN not set in config.py — tg_gateway exiting.')
        return 0
    ipc_cfg = read_ipc_env()
    gw = TelegramGateway(
        ipc_token=ipc_cfg['token'],
        main_port=ipc_cfg['main_port'],
        tg_port=ipc_cfg['tg_port'],
    )
    return gw.run() or 0


if __name__ == '__main__':
    sys.exit(main() or 0)
