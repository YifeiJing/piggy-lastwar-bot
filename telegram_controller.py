# -*- coding: utf-8 -*-
import asyncio
from contextlib import contextmanager
import json
import math
import os
import re
import threading
import traceback
from io import BytesIO
from typing import Optional, Sequence

import cv2
import numpy as np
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
from core.atomic_io import atomic_write_json, atomic_write_text
from core.engine import TASK_MAP
from core.gather_levels import (
    GATHER_MAX_LEVEL,
    GATHER_MIN_LEVEL,
    expand_gather_levels,
)
from core.logger import CAPTURE_DIR, read_recent_logs, save_capture
from core.telegram_iam import (
    all_authorized_chat_ids as _iam_all_authorized_chat_ids,
    can_access_user as _iam_can_access_user,
    get_accessible_users as _iam_get_accessible_users,
    is_chat_authorized as _iam_is_chat_authorized,
)
from tasks.daily_tasks import get_rally_ds_name
from vision.annotate import annotate_coordinates

# Backward-compatible module alias for callers predating Wave 5d rename.
DIG_CAPTURE_DIR = CAPTURE_DIR

try:
    from config import BASE_DIR
except ImportError:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    from config import TELEGRAM_CHAT_ACCESS
except ImportError:
    TELEGRAM_CHAT_ACCESS = {}

MAX_COORD = 4096
MIN_SWIPE_MS = 50
MAX_SWIPE_MS = 10000
MAX_HISTORY_LIMIT = 20
DEFAULT_LOGS_LINES = 30
MAX_LOGS_LINES = 100
EXIT_REBOOT = 42
EXIT_REBOOT_START = 43
TG_SEND_MAX_RETRIES = 3
TG_SEND_RETRY_BASE_DELAY = 1.0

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

_BASE_BOT_COMMANDS = (
    # Control
    ('start', 'Start or resume the auto loop'),
    ('stop', 'Stop the auto loop'),
    ('pause', 'Pause the auto loop'),
    ('resume', 'Resume the auto loop'),
    ('kill', 'Abort the running task (dead-loop rescue)'),
    ('run', 'Run a single task once (/run <task>)'),
    ('shield', 'Activate Base Shield (/shield main|alt)'),
    ('record_dsb', 'Run DSB capture/OCR (/record_dsb main|alt [A|B] [test])'),
    ('record_dsb_signup', 'Run DSB signup capture/OCR (/record_dsb_signup main|alt [A|B|all] [test])'),
    # Status & Logs
    ('status', 'Engine state & screenshot (/status [alt])'),
    ('report', 'Stats and settings (text)'),
    ('stats', 'Today & total stats (/stats [alt])'),
    ('resetstats', 'Reset stats (/resetstats [today])'),
    ('tasks', 'Show enabled cycle tasks'),
    ('squads', 'Show Squad 1-4 status and leader avatars'),
    ('learnsquads', 'Re-capture Squad 1-4 leader avatars'),
    ('history', 'Last N activity records (/history [n])'),
    ('record', 'Show one record and capture (/record <id>)'),
    # Tasks, Rally & Gather Config
    ('enable', 'Enable a cycle task or rally sub-task'),
    ('disable', 'Disable a cycle task or rally sub-task'),
    ('setde', 'Configure Doom Elite rally & daily auto-DE'),
    ('setds', 'Configure DS rally & daily limit'),
    ('setdw', 'Configure Doom Walker rally & daily auto-DW'),
    ('setzb', 'Configure Zombie Boss rally, leads & whitelist'),
    ('setgather', 'View or configure gold gathering options'),
    ('setalli_gather', 'View or configure S2 alliance gather squads'),
    ('monday_gather', 'Toggle Monday Gather schedule'),
    ('setdig', 'Set dig strategy (check_and_tap / pre_tap)'),
    ('setinterval', 'Set cycle interval in seconds'),
    ('recover', 'View or set recovery mode (off/safe/full)'),
    # Manual & Screen
    ('screenshot', 'Current screen with coordinate grid'),
    ('capture', 'Save current screen to captures/'),
    ('ocr', 'Recognize or check text on screen'),
    ('tap', 'Tap screen coordinates (/tap <x> <y>)'),
    ('swipe', 'Swipe screen (/swipe <x1> <y1> <x2> <y2> [ms])'),
    ('back', 'Press Android back button'),
)

_ADMIN_BOT_COMMANDS = (
    ('reboot', 'Restart main or alt bot (/reboot [start|alt])'),
    ('logs', 'Last N lines from bot log (/logs [n])'),
    ('set', 'Configure alt settings (/set alt <vs|dsb|donate|rmd> ...)'),
    ('skip_alt_cycle', 'Skip next non-VS alt cycle'),
    ('join_dget', 'Run alt bot to apply to DGET'),
    ('record_vs_daily', 'Run VS daily capture/upload on alt bot'),
    ('record_vs_weekly', 'Run VS weekly capture/upload on alt bot'),
    ('record_contribute', 'Run weekly contribute (Top + <40K) on alt bot'),
)

_MULTI_USER_BOT_COMMANDS = (
    ('users', 'List accounts and active selection'),
    ('setuser', 'Switch active account (/setuser <user_id>)'),
)


def _reboot_alt_trigger_path() -> str:
    return os.path.join(BASE_DIR, 'logs_alt', '.reboot_alt')


def _write_reboot_alt_trigger(path: str, payload: str = 'reboot') -> None:
    atomic_write_text(
        path,
        f'{payload}\n',
        prefix='.reboot_alt_',
        suffix='.tmp',
    )


def _run_vs_records_trigger_path() -> str:
    return os.path.join(BASE_DIR, 'logs_alt', '.run_vs_records')


def _run_dsb_records_trigger_path() -> str:
    return os.path.join(BASE_DIR, 'logs_alt', '.run_dsb_records')


def _write_run_dsb_records_trigger(
    path: str,
    slot: str,
    is_test: bool = False,
    teams: Optional[Sequence[str]] = None,
) -> None:
    payload = {'slot': str(slot)}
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
    payload = {'slot': str(slot)}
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


def _encode_jpeg(img, quality: int = 80):
    if img is None or getattr(img, 'size', 0) == 0:
        return None
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return None
    return buf.tobytes()


def _load_capture_jpeg(path: str, quality: int = 80):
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


_BOOL_TRUE_TOKENS = frozenset({'1', 'true', 'yes', 'y', 'on', 'enable', 'enabled'})
_BOOL_FALSE_TOKENS = frozenset({'0', 'false', 'no', 'n', 'off', 'disable', 'disabled'})


def _parse_bool_arg(token: str, extra_true=(), extra_false=()) -> Optional[bool]:
    """Strictly parse a boolean token, returning None on unknown values."""
    if token is None:
        return None
    norm = str(token).strip().lower()
    if norm in _BOOL_TRUE_TOKENS or norm in extra_true:
        return True
    if norm in _BOOL_FALSE_TOKENS or norm in extra_false:
        return False
    return None


def _parse_level_range_args(level_args):
    """Parse level args like ['210,220'], ['210，220'], ['210', '220'], or ['210'].

    Returns (min_lv, max_lv, err):
      - Single level N: (None, N, None)
      - Range (A, B):   (A, B, None)
      - Invalid input:  (None, None, err_str) where err_str may be '' for generic usage.
    """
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
    """Parse comma (ASCII or full-width `，`) or space-separated ints -> unique ordered list[int], or None."""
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
    """Parse `/setgather levels` args as a range (e.g. `6,12`, `6-12`, `12-6`, `6 12`, `10`)
    or legacy list (`10,9,8,7`), returning descending list[int] or raw out-of-range ints
    for engine validation, or None on syntax error."""
    raw = ' '.join(raw_args).strip()
    if not raw:
        return None
    expanded = expand_gather_levels(raw, default=None)
    if expanded is not None:
        return expanded
    # Allow out-of-range integer inputs (e.g. '99' or '0,10') to reach engine.set_gather_levels()
    # so the engine emits its invalid-range notification rather than generic Usage text.
    unbounded = expand_gather_levels(raw, default=None, min_allowed=0, max_allowed=1000)
    if unbounded is not None:
        return [unbounded[0]] if len(unbounded) == 1 else [unbounded[-1], unbounded[0]]
    return None


def _parse_rally_squads_args(squad_args):
    """Parse rally squad args like ['2,3'], ['2，3'], ['1', '2'] -> unique ints in 1..4, or None."""
    values = _parse_int_list_args(squad_args)
    if not values or any(val not in (1, 2, 3, 4) for val in values):
        return None
    return values


class TelegramController:
    """Telegram remote control: commands either mutate engine state directly
    (instant) or are queued for the engine thread (/run). Manual taps/swipes
    execute directly under the driver lock.

    Supports multiple engines (one per game account). Each Telegram chat can
    use /setuser to subscribe to a specific account's notifications and route
    commands to that account's engine.

    IAM: chats are assigned access via TELEGRAM_CHAT_ACCESS in config.
    Value 'admin' grants full access; a list of user_id strings restricts the
    chat to those accounts only. TELEGRAM_ALLOWED_CHATS entries are treated as
    admins for backward compatibility."""

    def __init__(self, engines, driver_map=None, auto_start: bool = False):
        # Accept legacy single-engine form: TelegramController(engine, driver)
        if not isinstance(engines, dict):
            uid = getattr(engines, 'user_id', None) or 'default'
            self.engines = {uid: engines}
            self.driver_map = {uid: driver_map} if driver_map is not None else {}
        else:
            self.engines = engines
            self.driver_map = driver_map or {}
        self._active_user = {}  # chat_id -> user_id
        self._auto_start = bool(auto_start)
        self._auto_started = False
        self.exit_code: int = 0
        self._stop_event = None
        self._stop_requested = False
        self._loop = None
        self._loop_lock = threading.Lock()
        self._screenshot_lock = threading.Lock()
        self._active_screenshots = 0
        self.application = self._build_application()

    def _build_application(self) -> Application:
        app = (
            Application.builder()
            .token(TELEGRAM_BOT_TOKEN)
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
        print(f'[-] Telegram handler error: {err}')
        if err is not None:
            traceback.print_exception(type(err), err, err.__traceback__)

    # ---- IAM helpers ----

    def _is_authorized(self, chat_id: int) -> bool:
        return _iam_is_chat_authorized(chat_id, TELEGRAM_CHAT_ACCESS, TELEGRAM_ALLOWED_CHATS)

    def _get_accessible_users(self, chat_id: int):
        """Return None (admin — all users) or frozenset of permitted user_ids."""
        return _iam_get_accessible_users(chat_id, TELEGRAM_CHAT_ACCESS, TELEGRAM_ALLOWED_CHATS)

    def _can_access_user(self, chat_id: int, user_id: str) -> bool:
        return _iam_can_access_user(chat_id, user_id, TELEGRAM_CHAT_ACCESS, TELEGRAM_ALLOWED_CHATS)

    def _accessible_engine_uids(self, chat_id: int) -> dict:
        """Return the subset of engines this chat may access: {uid: engine}."""
        accessible = self._get_accessible_users(chat_id)
        if accessible is None:
            return dict(self.engines)
        return {uid: eng for uid, eng in self.engines.items() if uid in accessible}

    def _resolve_uid(self, chat_id: int):
        """Resolve the active user_id for this chat (IAM + /setuser selection)."""
        available = self._accessible_engine_uids(chat_id)
        if not available:
            return None
        if len(available) == 1:
            return next(iter(available))
        uid = self._active_user.get(chat_id)
        return uid if uid in available else None

    # ---- engine / driver routing ----

    def _get_engine(self, chat_id: int):
        uid = self._resolve_uid(chat_id)
        return self.engines.get(uid) if uid else None

    def _get_driver(self, chat_id: int):
        uid = self._resolve_uid(chat_id)
        return self.driver_map.get(uid) if uid else None

    def _all_authorized_chat_ids(self) -> set:
        return _iam_all_authorized_chat_ids(TELEGRAM_CHAT_ACCESS, TELEGRAM_ALLOWED_CHATS)

    def _ensure_screenshot_state(self):
        lock = getattr(self, '_screenshot_lock', None)
        if lock is None:
            lock = self.__dict__.setdefault('_screenshot_lock', threading.Lock())
        if '_active_screenshots' not in self.__dict__ or self._active_screenshots is None:
            self.__dict__.setdefault('_active_screenshots', 0)
            if self._active_screenshots is None:
                self._active_screenshots = 0
        return lock

    @contextmanager
    def _screenshot_guard(self):
        lock = self._ensure_screenshot_state()
        with lock:
            self._active_screenshots += 1
        try:
            yield
        finally:
            with lock:
                self._active_screenshots = max(0, self._active_screenshots - 1)

    def is_capturing_screenshot(self) -> bool:
        lock = self._ensure_screenshot_state()
        with lock:
            return self._active_screenshots > 0

    def request_stop(self) -> None:
        """Thread-safe request to stop the Telegram polling loop cleanly."""
        self._stop_requested = True
        lock = getattr(self, '_loop_lock', None)
        if lock is not None:
            with lock:
                loop = getattr(self, '_loop', None)
                ev = getattr(self, '_stop_event', None)
        else:
            loop = getattr(self, '_loop', None)
            ev = getattr(self, '_stop_event', None)
        if ev is not None:
            if loop is not None and not loop.is_closed() and hasattr(loop, 'call_soon_threadsafe'):
                try:
                    loop.call_soon_threadsafe(ev.set)
                    return
                except RuntimeError:
                    pass
            ev.set()

    # ---- Telegram polling loop ----

    def run(self) -> int:
        if not self._all_authorized_chat_ids():
            print('[!] No chats configured — send any message to the bot to learn your chat id.')
        print('[*] Telegram controller started, polling...')
        try:
            asyncio.run(self._run())
        except KeyboardInterrupt:
            print('[*] Telegram controller stopped.')
        finally:
            for eng in self.engines.values():
                eng.exit_event.set()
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
                    if getattr(self, '_stop_requested', False):
                        stop_event.set()
                if self._auto_start and not self._auto_started and not getattr(self, '_stop_requested', False):
                    self._auto_started = True
                    for uid, eng in self.engines.items():
                        try:
                            eng.start_loop()
                        except Exception as exc:
                            print(f'[-] Auto-start failed for {uid!r}: {exc}')
                backoff = 2.0
                await stop_event.wait()  # poll forever until Ctrl+C or /reboot
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f'[-] Telegram polling error: {exc} — retrying in {backoff:.0f}s...')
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

            if getattr(self, '_stop_requested', False) or (
                self.engines and all(eng.exit_event.is_set() for eng in self.engines.values())
            ):
                return
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, 30.0)

    # ---- outbound notifications ----

    def _get_active_loop(self):
        with self._loop_lock:
            loop = self._loop
        if loop is None or loop.is_closed():
            return None
        return loop

    def _submit_coro(self, coro_factory, label: str = '') -> bool:
        with self._loop_lock:
            loop = self._loop
            bot = self.application.bot if self.application is not None else None
            if loop is None or loop.is_closed() or bot is None:
                if not callable(coro_factory) and hasattr(coro_factory, 'close'):
                    coro_factory.close()
                if label:
                    print(f'[TG] (not sent, bot not ready): {label}')
                else:
                    print('[TG] (not sent, bot not ready)')
                return False
            coro = coro_factory(bot) if callable(coro_factory) else coro_factory
            try:
                future = asyncio.run_coroutine_threadsafe(coro, loop)
            except RuntimeError as exc:
                coro.close()
                print(f'[-] Telegram schedule failed: {exc}')
                return False
        future.add_done_callback(_log_send_result)
        return True

    def send_message(self, text: str, user_id: str = ''):
        """Called from an engine thread to push events to Telegram.

        Messages are prefixed with [user_id] when multiple engines are running.
        Each chat only receives messages for users it has IAM access to and
        has selected (or all its accessible users when no /setuser was run)."""
        if self._get_active_loop() is None:
            print(f'[TG] (not sent, bot not ready): {text}')
            return
        prefix = f'[{user_id}] ' if len(self.engines) > 1 and user_id else ''
        full_text = prefix + text
        for chat_id in self._route_to_chats(user_id):
            self._submit_coro(
                lambda bot, cid=chat_id, msg_text=full_text: _call_tg_with_retry(
                    lambda: bot.send_message(chat_id=cid, text=msg_text),
                    label='send_message',
                ),
                label=text,
            )

    def _route_to_chats(self, user_id: str) -> list:
        """Chat ids that should receive a notification for user_id.

        IAM: chats with no access to the user are skipped. Per-chat /setuser
        selection: chats watching a different user are skipped."""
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

    def send_image(self, user_id: str, img, name):
        if img is None or getattr(img, 'size', 0) == 0:
            return False
        if self._get_active_loop() is None:
            print('[TG] (not sent, bot not ready)')
            return False
        targets = self._route_to_chats(user_id)
        if not targets:
            return False
        prefix = f'[{user_id}] ' if len(self.engines) > 1 and user_id else ''
        if name:
            caption = f'{prefix}📸 {name}'
        else:
            caption = f'{prefix}📸'
        img_bytes = _encode_jpeg(img, quality=80)
        if img_bytes is None:
            return False

        for chat_id in targets:
            self._submit_coro(
                lambda bot, cid=chat_id, payload=img_bytes, cap=caption: _call_tg_with_retry(
                    lambda: bot.send_photo(
                        chat_id=cid, photo=BytesIO(payload), caption=cap
                    ),
                    label='send_photo',
                ),
            )
        return True

    def send_capture(self, user_id: str, capture_name: str, name: str = ''):
        """Called from an engine thread to push a reward capture photo.

        IAM-routed like send_message. The file is re-encoded before sending
        (Telegram rejects JPEGs written by cv2.imwrite)."""
        if self._get_active_loop() is None:
            print(f'[TG] (not sent, bot not ready): {capture_name}')
            return
        prefix = f'[{user_id}] ' if len(self.engines) > 1 and user_id else ''
        if name:
            caption = f'{prefix}📸 {name} reward — {capture_name}'
        else:
            caption = f'{prefix}📸 {capture_name}'
        for chat_id in self._route_to_chats(user_id):
            self._submit_coro(
                lambda bot, cid=chat_id, cname=capture_name, cap=caption: self._send_capture_photo(
                    cid, cname, cap, bot=bot
                ),
                label=capture_name,
            )

    async def _send_capture_photo(self, chat_id: int, capture_name: str, caption: str, bot=None):
        bot = bot or self.application.bot
        path = os.path.join(CAPTURE_DIR, os.path.basename(capture_name))
        status, data = await asyncio.to_thread(_load_capture_jpeg, path, 80)
        if status == 'missing':
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text=f"⚠️ Capture file {capture_name} is missing."),
                label='send_capture_missing',
            )
            return
        if status == 'unreadable':
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text=f"⚠️ Capture {capture_name} is unreadable."),
                label='send_capture_unreadable',
            )
            return
        if status != 'ok' or data is None:
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text=f"⚠️ Capture {capture_name} failed to re-encode."),
                label='send_capture_encode_fail',
            )
            return
        try:
            await _call_tg_with_retry(
                lambda: bot.send_photo(
                    chat_id=chat_id,
                    photo=BytesIO(data),
                    caption=caption,
                ),
                label='send_capture',
            )
        except Exception as e:
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text=f"⚠️ Couldn't send capture {capture_name}: {e}"),
                label='send_capture_error',
            )

    def build_bot_commands(self, chat_id: int = 0) -> list:
        """Build Telegram BotCommand list for autocomplete menu (default or per-chat IAM scope)."""
        entries = list(_BASE_BOT_COMMANDS)
        if chat_id:
            if self._get_accessible_users(chat_id) is None:
                entries.extend(_ADMIN_BOT_COMMANDS)
            if len(self._accessible_engine_uids(chat_id)) > 1:
                entries.extend(_MULTI_USER_BOT_COMMANDS)
        elif len(self.engines) > 1:
            entries.extend(_MULTI_USER_BOT_COMMANDS)
        entries.append(('help', 'Show all commands and usage'))
        return [BotCommand(cmd, desc) for cmd, desc in entries]

    async def _register_bot_commands(self) -> None:
        """Register Telegram slash-command autocomplete menus (default + per-chat IAM scopes)."""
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
        user_cmds = ''
        accessible = self._accessible_engine_uids(chat_id) if chat_id else self.engines
        if len(accessible) > 1 or (chat_id == 0 and len(self.engines) > 1):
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
            f"/run <task> — run once: {', '.join(TASK_MAP)}\n"
            '/shield <main|alt|user_id> [12,8,24] — activate Base Shield now (optional priority)\n'
            '/record_dsb <main|alt|uid> [A|B] [test] — DSB results\n'
            '/record_dsb_signup <main|alt|uid> [A|B|all] [test] — DSB signup\n'
            '/reboot [start|alt] — restart main or alt\n'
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
            f'/setds <enabled> <min,max> | squads <2,3> | daily <count|off> | name <text|reset> — DS ({get_rally_ds_name()}) settings (e.g. /setds yes 15,30, /setds name 鐵血戰車)\n'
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
            + user_cmds +
            '/help — this text'
        )

    def _format_alt_stats(self) -> str:
        return format_alt_stats_report_pure()

    def _format_alt_status(self) -> str:
        return format_alt_status_report_pure()

    def _set_alt_feature(self, feature: str, enabled: bool) -> dict:
        return set_alt_feature_enabled_pure(feature, enabled)

    def _set_alt_rmd_count(self, rmd_count: Optional[int]) -> dict:
        return set_alt_donate_rmd_count_pure(rmd_count)

    def _skip_alt_cycle(self) -> dict:
        return skip_next_alt_cycle_pure()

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

    @staticmethod
    def _parse_shield_priority_arg(raw: str):
        """Parse comma/space/Chinese-comma separated shield durations (8, 12, 24, 72 / 3d)."""
        text = str(raw or '').strip()
        if not text:
            return None
        # Reject leading/trailing/consecutive comma-like delimiters (e.g. '12,,8')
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

    async def _trigger_alt_shield(
        self, msg, chat_id: int, cmd_label: str, reply_text: str, priority=None
    ):
        if self._get_accessible_users(chat_id) is not None:
            await msg.reply_text(f'⛔ Admin access required for {cmd_label}.')
            return
        if os.environ.get('BOT_SUPERVISED') != '1':
            await msg.reply_text(
                f'⚠️ {cmd_label} requires running under supervisor.py (BOT_SUPERVISED=1).'
            )
            return
        trigger_path = _reboot_alt_trigger_path()
        payload = (
            f"activate_shield:{','.join(str(h) for h in priority)}"
            if priority
            else 'activate_shield'
        )
        try:
            await asyncio.to_thread(_write_reboot_alt_trigger, trigger_path, payload)
        except Exception as e:
            await msg.reply_text(f'❌ Failed to request alt_main.py shield activation: {e}')
            return
        await msg.reply_text(reply_text)

    # ---- message handling (async handlers, PTB v21) ----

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
                'Add it to TELEGRAM_CHAT_ACCESS in config.py to gain control.')
            return

        text = msg.text
        if not text.startswith('/'):
            await msg.reply_text(self.help_text(chat.id))
            return

        parts = text.split()
        cmd = parts[0].split('@')[0].lower()
        args = parts[1:]
        await self._dispatch(cmd, args, msg, chat.id)

    async def _dispatch(self, cmd: str, args: list, msg, chat_id: int):
        _engine_cmds = {
            '/start', '/stop', '/pause', '/resume', '/run', '/kill',
            '/status', '/stats', '/report', '/history', '/record',
            '/tasks', '/enable', '/disable', '/ocr',
            '/resetstats', '/clearstats', '/setde', '/setds', '/setdw', '/setzb', '/setzbwhitelist',
            '/setdig', '/setinterval', '/recover', '/squads', '/learnsquads', '/setgather', '/monday_gather',
            '/setalli_gather', '/setalligather', '/setalliance_gather',
        }
        _driver_cmds = {'/status', '/screenshot', '/capture', '/ocr', '/tap', '/swipe', '/back'}

        engine = self._get_engine(chat_id)
        driver = self._get_driver(chat_id)

        is_alt_stats = cmd == '/stats' and bool(args) and args[0].strip().lower() == 'alt'
        is_alt_status = cmd == '/status' and bool(args) and args[0].strip().lower() == 'alt'
        if cmd in _engine_cmds and not is_alt_stats and not is_alt_status and engine is None:
            accessible = self._accessible_engine_uids(chat_id)
            if not accessible:
                await msg.reply_text('⛔ You have no access to any account.')
            else:
                await msg.reply_text(
                    f'⚠️ Select an account first.\n'
                    f'/setuser <user_id>  available: {", ".join(accessible)}'
                )
            return
        if cmd in _driver_cmds and not is_alt_status and driver is None:
            if engine is not None:
                await msg.reply_text('❌ No driver configured for this account.')
            else:
                accessible = self._accessible_engine_uids(chat_id)
                if not accessible:
                    await msg.reply_text('⛔ You have no access to any account.')
                else:
                    await msg.reply_text(
                        f'⚠️ Select an account first.\n'
                        f'/setuser <user_id>  available: {", ".join(accessible)}'
                    )
            return

        if cmd == '/start':
            engine.start_loop()
        elif cmd == '/help':
            await msg.reply_text(self.help_text(chat_id))
        elif cmd == '/users':
            accessible = self._accessible_engine_uids(chat_id)
            current = self._active_user.get(chat_id)
            label = current if current else '(all accessible)'
            lines = [f'👥 Accounts (watching: {label}):']
            for uid, eng in accessible.items():
                marker = ' ◀' if uid == current else ''
                lines.append(f'  • {uid} — {eng.status}{marker}')
            await msg.reply_text('\n'.join(lines))
        elif cmd == '/setuser':
            accessible = self._accessible_engine_uids(chat_id)
            if not args:
                await msg.reply_text(
                    f'Usage: /setuser <user_id>\nAvailable: {", ".join(accessible)}'
                )
                return
            uid = args[0]
            if uid not in accessible:
                if uid in self.engines:
                    await msg.reply_text(f"⛔ You don't have access to '{uid}'.")
                else:
                    await msg.reply_text(
                        f"❌ Unknown user '{uid}'. Available: {', '.join(accessible)}"
                    )
                return
            self._active_user[chat_id] = uid
            await msg.reply_text(f'✅ Now watching: {uid}')
        elif cmd == '/status':
            if args and args[0].strip().lower() == 'alt':
                try:
                    report = await asyncio.to_thread(self._format_alt_status)
                    await msg.reply_text(report)
                except Exception as e:
                    await msg.reply_text(f'❌ Failed to load alt status: {e}')
            else:
                await msg.reply_text(f'📊 Engine: {engine.status}\n{engine.stats.format_stats()}\n{engine.format_settings()}')
                if not await self._send_screenshot(chat_id, driver):
                    await msg.reply_text('❌ Screenshot failed (device not reachable?)')
        elif cmd == '/set':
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
                    report = await asyncio.to_thread(self._format_alt_status)
                    await msg.reply_text(report)
                except Exception as e:
                    await msg.reply_text(f'❌ Failed to load alt status: {e}')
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
                            f"❌ Invalid RMD count '{rmd_raw_arg}'. "
                            f"Use 0-{MAX_ALT_DONATE_RMD_COUNT} or off.\n{usage}"
                        )
                        return
                else:
                    if int_val < 0 or int_val > MAX_ALT_DONATE_RMD_COUNT:
                        await msg.reply_text(
                            f"❌ Invalid RMD count '{rmd_raw_arg}'. "
                            f"Use 0-{MAX_ALT_DONATE_RMD_COUNT} (0 = off).\n{usage}"
                        )
                        return
                    parsed_rmd = int_val
                try:
                    result = await asyncio.to_thread(self._set_alt_rmd_count, parsed_rmd)
                except Exception as e:
                    await msg.reply_text(f'❌ Failed to update alt rmd setting: {e}')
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
                result = await asyncio.to_thread(self._set_alt_feature, feature, val)
            except Exception as e:
                await msg.reply_text(f'❌ Failed to update alt {feature} setting: {e}')
                return
            if result.get('schedule_updated') and os.environ.get('BOT_SUPERVISED') == '1':
                trigger_path = _reload_alt_schedule_trigger_path()
                try:
                    await asyncio.to_thread(
                        _write_reload_alt_schedule_trigger,
                        trigger_path,
                        f'set_alt_{feature}',
                    )
                except Exception as e:
                    await msg.reply_text(
                        f"{result.get('message', '✅ Alt setting updated.')}\n"
                        f"⚠️ Setting saved, but failed to notify supervisor: {e}"
                    )
                    return
            await msg.reply_text(result.get('message') or '✅ Alt setting updated.')
        elif cmd == '/screenshot':
            if not await self._send_screenshot(chat_id, driver, annotated=True):
                await msg.reply_text('❌ Screenshot failed (device not reachable?)')
        elif cmd == '/capture':
            prefix = ''.join(c for c in args[0] if c.isalnum() or c == '_') if args else 'manual'
            if not prefix:
                prefix = 'manual'
            await self._save_capture(chat_id, driver, prefix)
        elif cmd == '/ocr':
            if args:
                await self._check_text(chat_id, engine, driver, ' '.join(args))
            else:
                await self._recognize_text(chat_id, engine, driver)
        elif cmd == '/stats':
            if args and args[0].strip().lower() == 'alt':
                try:
                    report = await asyncio.to_thread(self._format_alt_stats)
                    await msg.reply_text(report)
                except Exception as e:
                    await msg.reply_text(f'❌ Failed to load alt stats: {e}')
            else:
                await msg.reply_text(engine.stats.format_stats())
        elif cmd == '/report':
            await msg.reply_text(f'📊 Engine: {engine.status}\n{engine.stats.format_stats()}\n{engine.format_settings()}')
        elif cmd == '/history':
            try:
                n = int(args[0]) if args else 10
            except ValueError:
                await msg.reply_text('Usage: /history [n] (1-20)')
                return
            await self._send_history(chat_id, engine, max(1, min(MAX_HISTORY_LIMIT, n)))
        elif cmd == '/record':
            try:
                record_id = int(args[0])
            except (ValueError, IndexError):
                await msg.reply_text('Usage: /record <id> — id from /history')
                return
            await self._send_record(chat_id, engine, record_id)
        elif cmd == '/logs':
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
        elif cmd == '/run':
            if not args:
                await msg.reply_text(f"Usage: /run <task>. Available: {', '.join(TASK_MAP)}")
                return
            engine.run_task(args[0].lower())
        elif cmd == '/pause':
            engine.pause()
        elif cmd == '/resume':
            engine.resume()
        elif cmd == '/stop':
            engine.stop_loop()
        elif cmd == '/tasks':
            await msg.reply_text(engine.format_tasks())
        elif cmd == '/enable':
            if not args:
                await msg.reply_text('Usage: /enable <dig|help|lucky_gift|congratulations|gather|alli_gather|de|ds|dw|zb>')
                return
            engine.enable_task(args[0].lower())
        elif cmd == '/disable':
            if not args:
                await msg.reply_text('Usage: /disable <dig|help|lucky_gift|congratulations|gather|alli_gather|rally|de|ds|dw|zb>')
                return
            engine.disable_task(args[0].lower())
        elif cmd == '/kill':
            engine.kill_task()
        elif cmd == '/tap':
            try:
                x, y = int(args[0]), int(args[1])
            except (ValueError, IndexError):
                await msg.reply_text('Usage: /tap <x> <y>')
                return
            if not (0 <= x <= MAX_COORD and 0 <= y <= MAX_COORD):
                await msg.reply_text(f'Coordinates must be within 0..{MAX_COORD}.')
                return
            await asyncio.to_thread(driver.tap, x, y)
            await msg.reply_text(f'✅ Tapped ({x}, {y})')
            if not await self._send_screenshot(chat_id, driver, annotated=True):
                await msg.reply_text('❌ Screenshot failed (device not reachable?)')
        elif cmd == '/swipe':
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
            await asyncio.to_thread(driver.swipe, x1, y1, x2, y2, duration)
            await msg.reply_text(f'✅ Swiped ({x1},{y1}) -> ({x2},{y2})')
        elif cmd == '/back':
            await asyncio.to_thread(driver.press_back)
            await msg.reply_text('✅ Back pressed')
        elif cmd in ('/resetstats', '/clearstats'):
            if args and args[0].lower() == 'today':
                try:
                    engine.reset_stats(today_only=True)
                except TypeError:
                    engine.reset_stats()
                await msg.reply_text('✅ Today stats reset (11:00–10:59).')
            else:
                engine.reset_stats()
                await msg.reply_text('✅ Stats reset (today & total).')
        elif cmd in ('/setde', '/setds', '/setdw', '/setzb') and args and args[0].lower() == 'squads':
            ds_label = getattr(engine, 'rally_ds_name', None) or get_rally_ds_name()
            rally_meta = {
                '/setde': ('DE', 'Doom Elite', '2,3'),
                '/setds': ('DS', ds_label, '2,3'),
                '/setdw': ('DW', 'Doom Walker', '1'),
                '/setzb': ('ZB', 'Zombie Boss', '1'),
            }
            rally_code, label, example = rally_meta[cmd]
            squads = _parse_rally_squads_args(args[1:])
            if squads is None:
                await msg.reply_text(f'Usage: {cmd} squads <1..4, e.g. {example}>')
                return
            ok = engine.set_rally_squads(rally_code, squads)
            if ok is False:
                if not getattr(engine, '_notifier', None):
                    await msg.reply_text(f'❌ Invalid squads. Usage: {cmd} squads <1..4, e.g. {example}>')
            elif not getattr(engine, '_notifier', None):
                await msg.reply_text(f'✅ {label} squads set to {squads}')
        elif cmd == '/setde' and args and args[0].lower() in ('daily', 'auto'):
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
            ok = engine.set_daily_de(enabled=enabled_arg, target=target_arg)
            if ok is False:
                if not getattr(engine, '_notifier', None):
                    await msg.reply_text(f'❌ Invalid daily DE setting. {de_daily_usage}')
            elif not getattr(engine, '_notifier', None):
                if target_arg is not None:
                    await msg.reply_text(
                        f"✅ Daily auto-DE set to {'on' if enabled_arg else 'off'} (target: {target_arg}, cutoff 12:30)."
                    )
                else:
                    await msg.reply_text(f"✅ Daily auto-DE set to {'on' if enabled_arg else 'off'}.")
        elif cmd == '/setds' and args and args[0].lower() == 'name':
            ds_name_usage = 'Usage: /setds name <name|reset> (e.g. /setds name 鐵血戰車)'
            default_name = getattr(engine, '_account_ds_name_default', None) or get_rally_ds_name()
            cur_name = getattr(engine, 'rally_ds_name', None) or default_name
            if len(args) == 1:
                suffix = f' (default: {default_name})' if cur_name != default_name else ' (config default)'
                await msg.reply_text(f'🏷️ DS monster name: {cur_name}{suffix}\n{ds_name_usage}')
                return
            raw_new_name = ' '.join(args[1:]).strip()
            if not raw_new_name:
                await msg.reply_text(ds_name_usage)
                return
            is_reset = raw_new_name.lower() in ('reset', 'default')
            target_name = None if is_reset else raw_new_name
            ok = engine.set_rally_ds_name(target_name)
            if ok is False:
                if not getattr(engine, '_notifier', None):
                    await msg.reply_text(f'❌ Invalid DS monster name. {ds_name_usage}')
            elif not getattr(engine, '_notifier', None):
                if is_reset:
                    await msg.reply_text(f'✅ DS monster name reset to config default: {default_name}')
                else:
                    await msg.reply_text(f'✅ DS monster name set to: {raw_new_name}')
        elif cmd == '/setds' and args and args[0].lower() in ('daily', 'limit'):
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
            ok = engine.set_daily_ds(target_arg)
            if ok is False:
                if not getattr(engine, '_notifier', None):
                    await msg.reply_text(f'❌ Invalid daily DS limit. {ds_daily_usage}')
            elif not getattr(engine, '_notifier', None):
                if target_arg > 0:
                    await msg.reply_text(f'✅ Daily DS limit set to {target_arg} joins (11:00–10:59).')
                else:
                    await msg.reply_text('✅ Daily DS limit disabled (unlimited).')
        elif cmd == '/setdw' and args and args[0].lower() in ('daily', 'auto'):
            daily_usage = 'Usage: /setdw daily <on|off>'
            if len(args) < 2:
                await msg.reply_text(daily_usage)
                return
            val = _parse_bool_arg(args[1])
            if val is None:
                await msg.reply_text(daily_usage)
                return
            engine.set_daily_dw(val)
            if not getattr(engine, '_notifier', None):
                await msg.reply_text(f"✅ Daily 11:00 auto-DW set to {'on' if val else 'off'}.")
        elif cmd in ('/setde', '/setds', '/setdw'):
            is_de = (cmd == '/setde')
            is_ds = (cmd == '/setds')
            if is_de:
                label = 'Doom Elite'
                usage = (
                    'Usage: /setde <enabled> <min,max>\nExample: /setde yes 15,30\n'
                    'Also: /setde squads <2,3> | /setde daily <on|off|40>'
                )
            elif is_ds:
                label = getattr(engine, 'rally_ds_name', None) or get_rally_ds_name()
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
            if is_de and not args and hasattr(engine, 'format_de_status'):
                await msg.reply_text(f'{engine.format_de_status()}\n{usage}')
                return
            if is_ds and not args and hasattr(engine, 'format_ds_status'):
                await msg.reply_text(f'{engine.format_ds_status()}\n{usage}')
                return
            if not is_de and not is_ds and not args and hasattr(engine, 'format_dw_status'):
                await msg.reply_text(f'{engine.format_dw_status()}\n{usage}')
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
            if is_de:
                setter = engine.set_DE_preference
            elif is_ds:
                setter = engine.set_DS_preference
            else:
                setter = engine.set_DW_preference
            if min_lv is not None:
                try:
                    res = setter(enabled, min_lv, max_lv)
                except TypeError:
                    res = setter(enabled, max_lv)
                if res is not False and not getattr(engine, '_notifier', None):
                    await msg.reply_text(f'✅ {label} set to enabled={enabled}, level={min_lv}-{max_lv}')
            else:
                res = setter(enabled, max_lv)
                if res is not False and not getattr(engine, '_notifier', None):
                    await msg.reply_text(f'✅ {label} set to enabled={enabled}, level={max_lv}')
        elif cmd == '/setzb':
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
                ok = engine.set_ZB_any_squad_level(lv)
                if ok is False:
                    if not getattr(engine, '_notifier', None):
                        await msg.reply_text(f'❌ Invalid level. {any_usage}')
                elif not getattr(engine, '_notifier', None):
                    if lv == 0:
                        await msg.reply_text('✅ Zombie Boss any-squad mode disabled.')
                    else:
                        await msg.reply_text(f'✅ Zombie Boss <= {lv} set to allow any idle/returning squad.')
                return
            if args and args[0].lower() == 'lead':
                lead_usage = 'Usage: /setzb lead [<name> <level>] (0 = remove, e.g. /setzb lead Mini Hades 85)'
                if len(args) == 1:
                    if hasattr(engine, 'format_zb_lead_levels'):
                        await msg.reply_text(f'{engine.format_zb_lead_levels()}\n{lead_usage}')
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
                ok = engine.set_ZB_lead_level(lead_name, lv)
                if ok is False:
                    if not getattr(engine, '_notifier', None):
                        await msg.reply_text(f'❌ Could not update ZB lead {lead_name!r}.')
                elif not getattr(engine, '_notifier', None):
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
                engine.set_ZB_whitelist(enabled, name)
                if not getattr(engine, '_notifier', None):
                    action = 'added' if enabled else 'removed'
                    await msg.reply_text(f'✅ Zombie Boss whitelist {action}: {name}')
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
            res = engine.set_ZB_preference(enabled, level)
            if res is not False and not getattr(engine, '_notifier', None):
                await msg.reply_text(f'✅ Zombie Boss set to enabled={enabled}, level={level}')
        elif cmd == '/setzbwhitelist':
            # Backward-compatible hidden alias delegating to `/setzb whitelist`
            wl_usage = 'Usage: /setzb whitelist <on|off|add|remove> <name>'
            if len(args) < 2:
                await msg.reply_text(wl_usage)
                return
            enabled = _parse_bool_arg(args[0], extra_true=('add',), extra_false=('remove', 'del'))
            if enabled is None:
                await msg.reply_text(f"❌ Invalid action '{args[0]}'.\n{wl_usage}")
                return
            name = ' '.join(args[1:])
            engine.set_ZB_whitelist(enabled, name)
            if not getattr(engine, '_notifier', None):
                action = 'added' if enabled else 'removed'
                await msg.reply_text(f'✅ Zombie Boss whitelist {action}: {name}')
        elif cmd == '/setdig':
            if not args:
                await msg.reply_text('Usage: /setdig <strategy>')
                return
            engine.set_dig_strategy(args[0].lower())
        elif cmd == '/setinterval':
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
            if engine.set_cycle_interval(value) is False:
                await msg.reply_text('Value must be a positive number.')
                return
            await msg.reply_text(f'✅ Cycle interval set to {value}s')
        elif cmd == '/recover':
            if not args:
                await msg.reply_text(
                    f'{engine.format_recover_status()}\n'
                    'Usage: /recover <off|safe|full>'
                )
                return
            mode = args[0].lower()
            if not engine.set_recover_mode(mode):
                await msg.reply_text(
                    f"❌ Invalid recover mode '{mode}'. Usage: /recover <off|safe|full>"
                )
            elif not getattr(engine, '_notifier', None):
                await msg.reply_text(f'✅ Recover mode set to: {mode}')
        elif cmd == '/squads':
            with self._screenshot_guard():
                def _format_squads_live():
                    try:
                        return engine.format_squads(refresh=True)
                    except TypeError:
                        return engine.format_squads()

                text_status = await asyncio.to_thread(_format_squads_live)
                await msg.reply_text(text_status)
                preview = await asyncio.to_thread(engine.build_squad_preview)
                if preview is not None:
                    img_bytes = await asyncio.to_thread(_encode_jpeg, preview, 85)
                    if img_bytes is not None:
                        try:
                            await _call_tg_with_retry(
                                lambda: self.application.bot.send_photo(
                                    chat_id=chat_id,
                                    photo=BytesIO(img_bytes),
                                    caption='👥 Tracked Squad 1-4 Leader Avatars',
                                ),
                                label='send_squad_preview',
                            )
                        except Exception as e:
                            await msg.reply_text(f"⚠️ Couldn't send squad preview photo: {e}")
        elif cmd == '/learnsquads':
            if hasattr(engine, 'queue_task'):
                engine.queue_task('learn_squads')
            else:
                engine.run_task('learn_squads')
            if not getattr(engine, '_notifier', None):
                await msg.reply_text(
                    '🔍 Queued squad avatar learning (will capture Squad 1-4 portraits from Dispatch screen)...'
                )
        elif cmd in ('/setalli_gather', '/setalligather', '/setalliance_gather'):
            usage = (
                'Usage:\n'
                '/setalli_gather <on|off>\n'
                '/setalli_gather squads <2,3,4>'
            )
            if not args:
                status_fn = getattr(engine, 'format_alliance_gather_status', None)
                status_txt = status_fn() if callable(status_fn) else ''
                await msg.reply_text(f'{status_txt}\n{usage}'.strip())
                return
            sub = args[0].lower()
            if len(args) == 1 and sub in ('on', 'yes', 'enable', 'true', '1'):
                engine.enable_task('alliance_gather')
                if not getattr(engine, '_notifier', None):
                    await msg.reply_text('✅ Alliance Gather enabled.')
            elif len(args) == 1 and sub in ('off', 'no', 'disable', 'false', '0'):
                engine.disable_task('alliance_gather')
                if not getattr(engine, '_notifier', None):
                    await msg.reply_text('⏸️ Alliance Gather disabled.')
            elif sub == 'squads':
                if len(args) < 2:
                    await msg.reply_text('Usage: /setalli_gather squads <2,3,4>')
                    return
                squads = _parse_int_list_args(args[1:])
                if squads is None:
                    await msg.reply_text('Usage: /setalli_gather squads <2,3,4>')
                    return
                if not engine.set_alliance_gather_squads(squads):
                    if not getattr(engine, '_notifier', None):
                        await msg.reply_text('❌ Invalid squads. Specify squad IDs in 1..4 (e.g. 2,3,4).')
                elif not getattr(engine, '_notifier', None):
                    await msg.reply_text(
                        f"✅ Alliance Gather squads set to: {', '.join(str(s) for s in squads)}"
                    )
            else:
                squads = _parse_int_list_args(args)
                if squads is None:
                    await msg.reply_text(usage)
                    return
                if not engine.set_alliance_gather_squads(squads):
                    if not getattr(engine, '_notifier', None):
                        await msg.reply_text('❌ Invalid squads. Specify squad IDs in 1..4 (e.g. 2,3,4).')
                elif not getattr(engine, '_notifier', None):
                    await msg.reply_text(
                        f"✅ Alliance Gather squads set to: {', '.join(str(s) for s in squads)}"
                    )
        elif cmd == '/setgather':
            usage = (
                'Usage:\n'
                '/setgather monday <on|off>\n'
                '/setgather satpause <on|off>\n'
                '/setgather dailyrecall <on|off>\n'
                '/setgather squads <2,3,4>\n'
                '/setgather levels <min,max> (e.g. 6,12 or 6-12)'
            )
            if not args:
                await msg.reply_text(f'{engine.format_gather_status()}\n{usage}')
                return
            sub = args[0].lower()
            if sub == 'monday':
                if len(args) < 2 or args[1].lower() not in ('on', 'off'):
                    await msg.reply_text('Usage: /setgather monday <on|off>')
                    return
                val = args[1].lower() == 'on'
                engine.set_monday_gather(val)
                if not getattr(engine, '_notifier', None):
                    await msg.reply_text(f"✅ Gather monday set to {'on' if val else 'off'}.")
            elif sub == 'satpause':
                if len(args) < 2 or args[1].lower() not in ('on', 'off'):
                    await msg.reply_text('Usage: /setgather satpause <on|off>')
                    return
                val = args[1].lower() == 'on'
                engine.set_pause_gather_sat(val)
                if not getattr(engine, '_notifier', None):
                    await msg.reply_text(f"✅ Gather satpause set to {'on' if val else 'off'}.")
            elif sub in ('dailyrecall', 'daily_recall'):
                if len(args) < 2 or args[1].lower() not in ('on', 'off'):
                    await msg.reply_text('Usage: /setgather dailyrecall <on|off>')
                    return
                val = args[1].lower() == 'on'
                engine.set_daily_gather_recall(val)
                if not getattr(engine, '_notifier', None):
                    await msg.reply_text(f"✅ Gather dailyrecall set to {'on' if val else 'off'}.")
            elif sub == 'squads':
                if len(args) < 2:
                    await msg.reply_text('Usage: /setgather squads <2,3,4>')
                    return
                squads = _parse_int_list_args(args[1:])
                if squads is None:
                    await msg.reply_text('Usage: /setgather squads <2,3,4>')
                    return
                if not engine.set_gather_squads(squads):
                    if not getattr(engine, '_notifier', None):
                        await msg.reply_text(
                            '❌ Invalid squads. Must be non-empty squad IDs in 2..4 (Squad 1 is reserved).'
                        )
                elif not getattr(engine, '_notifier', None):
                    await msg.reply_text(
                        f"✅ Gather squads set to: {','.join(str(s) for s in squads)}"
                    )
            elif sub == 'levels':
                levels_usage = 'Usage: /setgather levels <min,max> (e.g. 6,12 or 6-12)'
                if len(args) < 2:
                    await msg.reply_text(levels_usage)
                    return
                levels = _parse_gather_levels_args(args[1:])
                if levels is None:
                    await msg.reply_text(levels_usage)
                    return
                if not engine.set_gather_levels(levels):
                    if not getattr(engine, '_notifier', None):
                        await msg.reply_text(
                            f'❌ Invalid levels. Must be gold mine level range in '
                            f'{GATHER_MIN_LEVEL}..{GATHER_MAX_LEVEL} (e.g. 6,12 or 6-12).'
                        )
                elif not getattr(engine, '_notifier', None):
                    await msg.reply_text(
                        f"✅ Gather levels set to: {'→'.join(str(lv) for lv in levels)}"
                    )
            else:
                await msg.reply_text(usage)
        elif cmd == '/monday_gather':
            if not args:
                await msg.reply_text(
                    f'{engine.format_monday_gather_status()}\n'
                    'Usage: /monday_gather <on|off>'
                )
                return
            arg0 = args[0].lower()
            if arg0 == 'on':
                engine.set_monday_gather(True)
                if not getattr(engine, '_notifier', None):
                    await msg.reply_text('🌙 Monday Gather weekly schedule enabled.')
            elif arg0 == 'off':
                engine.set_monday_gather(False)
                if not getattr(engine, '_notifier', None):
                    await msg.reply_text('⏹️ Monday Gather disabled.')
            else:
                await msg.reply_text('Usage: /monday_gather <on|off>')
        elif cmd == '/join_dget':
            if self._get_accessible_users(chat_id) is not None:
                await msg.reply_text('⛔ Admin access required for /join_DGET.')
                return
            if os.environ.get('BOT_SUPERVISED') != '1':
                await msg.reply_text(
                    '⚠️ /join_DGET requires running under supervisor.py (BOT_SUPERVISED=1).'
                )
                return
            trigger_path = _reboot_alt_trigger_path()
            try:
                await asyncio.to_thread(_write_reboot_alt_trigger, trigger_path, 'join_dget')
            except Exception as e:
                await msg.reply_text(f'❌ Failed to request alt_main.py join DGET: {e}')
                return
            await msg.reply_text(
                '🛡️ Launching alt_main.py to apply to alliance DGET (then continuing normal cycle).'
            )
        elif cmd == '/shield':
            if not args or not str(args[0]).strip():
                await msg.reply_text('Usage: /shield <main|alt|user_id> [12,8,24]')
                return
            target = str(args[0]).strip()
            target_low = target.lower()
            priority_override = None
            if len(args) >= 2:
                raw_prio = ' '.join(str(a) for a in args[1:]).strip()
                priority_override = self._parse_shield_priority_arg(raw_prio)
                if not priority_override:
                    await msg.reply_text(
                        f"❌ Invalid shield priority '{raw_prio}'. "
                        "Use comma-separated hours from 8, 12, 24, 72 (e.g. /shield main 12,8,24)."
                    )
                    return

            prio_suffix = (
                f" (priority: {'→'.join(f'{h}h' for h in priority_override)})"
                if priority_override
                else ''
            )

            if target_low == 'alt' or target_low in self._get_alt_user_ids():
                await self._trigger_alt_shield(
                    msg,
                    chat_id,
                    '/shield alt',
                    f'🛡️ Launching alt_main.py to activate base shield{prio_suffix} (then continuing normal cycle).',
                    priority=priority_override,
                )
                return

            matched_uid = None
            if target in self.engines:
                matched_uid = target
            else:
                for uid in self.engines:
                    if str(uid).lower() == target_low:
                        matched_uid = uid
                        break

            def _dispatch_engine_shield(eng):
                if hasattr(eng, 'queue_task'):
                    if priority_override:
                        try:
                            eng.queue_task('shield', shield_priority=priority_override)
                        except TypeError:
                            eng.queue_task('shield')
                    else:
                        eng.queue_task('shield')
                else:
                    if priority_override:
                        try:
                            eng.run_task('shield', shield_priority=priority_override)
                        except TypeError:
                            eng.run_task('shield')
                    else:
                        eng.run_task('shield')

            if matched_uid is not None:
                if not self._can_access_user(chat_id, matched_uid):
                    await msg.reply_text(f"⛔ You don't have access to '{matched_uid}'.")
                    return
                target_engine = self.engines[matched_uid]
                _dispatch_engine_shield(target_engine)
                if not getattr(target_engine, '_notifier', None):
                    await msg.reply_text(
                        f"🛡️ Queued Base Shield activation for '{matched_uid}'{prio_suffix} (will run after the current task finishes)."
                    )
                return

            if target_low == 'main':
                if engine is None:
                    accessible = self._accessible_engine_uids(chat_id)
                    if not accessible:
                        await msg.reply_text('⛔ You have no access to any account.')
                    else:
                        await msg.reply_text(
                            f'⚠️ Select an account first.\n'
                            f'/setuser <user_id>  available: {", ".join(accessible)}'
                        )
                    return
                _dispatch_engine_shield(engine)
                if not getattr(engine, '_notifier', None):
                    uid_label = getattr(engine, 'user_id', '') or 'main'
                    await msg.reply_text(
                        f'🛡️ Queued Base Shield activation for {uid_label}{prio_suffix} (will run after the current task finishes).'
                    )
                return

            await msg.reply_text(f"❌ Unknown shield target '{args[0]}'. Usage: /shield <main|alt|user_id> [12,8,24]")
        elif cmd == '/shield_alt':
            priority_override = None
            if args:
                raw_prio = ' '.join(str(a) for a in args).strip()
                priority_override = self._parse_shield_priority_arg(raw_prio)
                if not priority_override:
                    await msg.reply_text(
                        f"❌ Invalid shield priority '{raw_prio}'. "
                        "Use comma-separated hours from 8, 12, 24, 72 (e.g. /shield_alt 12,8,24)."
                    )
                    return
            prio_suffix = (
                f" (priority: {'→'.join(f'{h}h' for h in priority_override)})"
                if priority_override
                else ''
            )
            await self._trigger_alt_shield(
                msg,
                chat_id,
                '/shield_alt',
                f'🛡️ Launching alt_main.py to activate base shield{prio_suffix} (then continuing normal cycle).',
                priority=priority_override,
            )
        elif cmd == '/skip_alt_cycle':
            if self._get_accessible_users(chat_id) is not None:
                await msg.reply_text('⛔ Admin access required for /skip_alt_cycle.')
                return
            if os.environ.get('BOT_SUPERVISED') != '1':
                await msg.reply_text(
                    '⚠️ /skip_alt_cycle requires running under supervisor.py (BOT_SUPERVISED=1).'
                )
                return
            try:
                result = await asyncio.to_thread(self._skip_alt_cycle)
            except Exception as e:
                await msg.reply_text(f'❌ Failed to skip next alt cycle: {e}')
                return
            if result.get('status') == 'skipped':
                trigger_path = _reload_alt_schedule_trigger_path()
                try:
                    await asyncio.to_thread(_write_reload_alt_schedule_trigger, trigger_path)
                except Exception as e:
                    await msg.reply_text(
                        f"{result.get('message', '⏭️ Skipped next alt cycle.')}\n"
                        f"⚠️ Schedule updated, but failed to notify supervisor: {e}"
                    )
                    return
            await msg.reply_text(result.get('message') or '⚠️ /skip_alt_cycle did not take effect.')
        elif cmd in ('/record_vs_daily', '/record_vs_weekly', '/record_contribute'):
            label = cmd
            if self._get_accessible_users(chat_id) is not None:
                await msg.reply_text(f'⛔ Admin access required for {label}.')
                return
            if os.environ.get('BOT_SUPERVISED') != '1':
                await msg.reply_text(
                    f'⚠️ {label} requires running under supervisor.py (BOT_SUPERVISED=1).'
                )
                return
            if cmd == '/record_vs_daily':
                tokens = [str(a).strip().lower() for a in args]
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
                tokens = [str(a).strip().lower() for a in args]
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
                tokens = [str(a).strip().lower() for a in args]
                if not tokens:
                    is_test = False
                elif tokens == ['test']:
                    is_test = True
                else:
                    await msg.reply_text('Usage: /record_contribute [test]')
                    return
                slot = 'contribute'
                target_day = None

            trigger_path = _run_vs_records_trigger_path()
            run_kind = 'Contribution Records' if cmd == '/record_contribute' else 'VS Records'
            try:
                await asyncio.to_thread(
                    _write_run_vs_records_trigger,
                    trigger_path,
                    slot,
                    target_day,
                    is_test,
                )
            except Exception as e:
                await msg.reply_text(f'❌ Failed to request {run_kind} run ({label}): {e}')
                return
            notes = []
            if target_day == 'current_day':
                notes.append('today / current game day')
            if is_test:
                notes.append('TEST mode')
            detail = f" ({', '.join(notes)})" if notes else ''
            await msg.reply_text(
                f'📊 Launching alt_main.py for {run_kind} ({slot}{detail}) without stopping main.py.'
            )
        elif cmd == '/record_dsb':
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
                    await msg.reply_text(
                        '⚠️ /record_dsb alt requires running under supervisor.py (BOT_SUPERVISED=1).'
                    )
                    return
                trigger_path = _run_dsb_records_trigger_path()
                try:
                    await asyncio.to_thread(
                        _write_run_dsb_records_trigger,
                        trigger_path,
                        slot,
                        is_test,
                    )
                except Exception as e:
                    await msg.reply_text(f'❌ Failed to request DSB Records run: {e}')
                    return
                await msg.reply_text(
                    f'📊 Launching alt_main.py for DSB Records ({slot}{test_suffix}) without stopping main.py.'
                )
                return

            matched_uid = None
            if target in self.engines:
                matched_uid = target
            else:
                for uid in self.engines:
                    if str(uid).lower() == target_low:
                        matched_uid = uid
                        break

            def _dispatch_engine_dsb(eng):
                if hasattr(eng, 'queue_task'):
                    eng.queue_task('dsb_records', dsb_slot=slot, dsb_test=is_test)
                else:
                    eng.run_task('dsb_records', dsb_slot=slot, dsb_test=is_test)

            if matched_uid is not None:
                if not self._can_access_user(chat_id, matched_uid):
                    await msg.reply_text(f"⛔ You don't have access to '{matched_uid}'.")
                    return
                target_engine = self.engines[matched_uid]
                _dispatch_engine_dsb(target_engine)
                if not getattr(target_engine, '_notifier', None):
                    await msg.reply_text(
                        f"📊 Queued DSB Records ({slot}{test_suffix}) for '{matched_uid}' (will run after the current task finishes)."
                    )
                return

            if target_low == 'main':
                if engine is None:
                    accessible = self._accessible_engine_uids(chat_id)
                    if not accessible:
                        await msg.reply_text('⛔ You have no access to any account.')
                    else:
                        await msg.reply_text(
                            f'⚠️ Select an account first.\n'
                            f'/setuser <user_id>  available: {", ".join(accessible)}'
                        )
                    return
                _dispatch_engine_dsb(engine)
                if not getattr(engine, '_notifier', None):
                    uid_label = getattr(engine, 'user_id', '') or 'main'
                    await msg.reply_text(
                        f"📊 Queued DSB Records ({slot}{test_suffix}) for {uid_label} (will run after the current task finishes)."
                    )
                return

            await msg.reply_text(f"❌ Unknown DSB target '{args[0]}'. {usage}")
        elif cmd == '/record_dsb_signup':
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
                    await msg.reply_text(
                        '⚠️ /record_dsb_signup alt requires running under supervisor.py (BOT_SUPERVISED=1).'
                    )
                    return
                trigger_path = _run_dsb_records_trigger_path()
                try:
                    await asyncio.to_thread(
                        _write_run_dsb_records_trigger,
                        trigger_path,
                        'signup',
                        is_test,
                        teams,
                    )
                except Exception as e:
                    await msg.reply_text(f'❌ Failed to request DSB Signup run: {e}')
                    return
                await msg.reply_text(
                    f'📊 Launching alt_main.py for DSB Signup ({teams_label}{test_suffix}) without stopping main.py.'
                )
                return

            matched_uid = None
            if target in self.engines:
                matched_uid = target
            else:
                for uid in self.engines:
                    if str(uid).lower() == target_low:
                        matched_uid = uid
                        break

            def _dispatch_engine_dsb_signup(eng):
                if hasattr(eng, 'queue_task'):
                    eng.queue_task('dsb_records', dsb_slot='signup', dsb_test=is_test, dsb_teams=teams)
                else:
                    eng.run_task('dsb_records', dsb_slot='signup', dsb_test=is_test, dsb_teams=teams)

            if matched_uid is not None:
                if not self._can_access_user(chat_id, matched_uid):
                    await msg.reply_text(f"⛔ You don't have access to '{matched_uid}'.")
                    return
                target_engine = self.engines[matched_uid]
                _dispatch_engine_dsb_signup(target_engine)
                if not getattr(target_engine, '_notifier', None):
                    await msg.reply_text(
                        f"📊 Queued DSB Signup ({teams_label}{test_suffix}) for '{matched_uid}' (will run after the current task finishes)."
                    )
                return

            if target_low == 'main':
                if engine is None:
                    accessible = self._accessible_engine_uids(chat_id)
                    if not accessible:
                        await msg.reply_text('⛔ You have no access to any account.')
                    else:
                        await msg.reply_text(
                            f'⚠️ Select an account first.\n'
                            f'/setuser <user_id>  available: {", ".join(accessible)}'
                        )
                    return
                _dispatch_engine_dsb_signup(engine)
                if not getattr(engine, '_notifier', None):
                    uid_label = getattr(engine, 'user_id', '') or 'main'
                    await msg.reply_text(
                        f"📊 Queued DSB Signup ({teams_label}{test_suffix}) for {uid_label} (will run after the current task finishes)."
                    )
                return

            await msg.reply_text(f"❌ Unknown DSB target '{args[0]}'. {usage}")
        elif cmd == '/reboot':
            if self._get_accessible_users(chat_id) is not None:
                await msg.reply_text('⛔ Admin access required for /reboot.')
                return
            if len(args) == 1 and args[0].lower() == 'alt':
                if os.environ.get('BOT_SUPERVISED') != '1':
                    await msg.reply_text(
                        '⚠️ /reboot alt requires running under supervisor.py (BOT_SUPERVISED=1).'
                    )
                    return
                trigger_path = _reboot_alt_trigger_path()
                try:
                    await asyncio.to_thread(_write_reboot_alt_trigger, trigger_path)
                except Exception as e:
                    await msg.reply_text(f'❌ Failed to request alt_main.py restart: {e}')
                    return
                await msg.reply_text(
                    '🔄 Alt bot restart requested (alt_main.py will restart without stopping main.py).'
                )
                return
            if not args:
                code = EXIT_REBOOT
                label = 'paused'
            elif len(args) == 1 and args[0].lower() in ('start', '-s', '--start', 's'):
                code = EXIT_REBOOT_START
                label = 'auto-start (-s)'
            else:
                await msg.reply_text(
                    'Usage: /reboot [start|alt]\n'
                    '  /reboot       — restart main.py (paused)\n'
                    '  /reboot start — restart main.py -s (auto-start)\n'
                    '  /reboot alt   — restart alt_main.py independently (supervised only)'
                )
                return
            self.exit_code = code
            extra = (
                ' (alt_main.py will also restart 10 min after main.py starts.)'
                if os.environ.get('BOT_SUPERVISED') == '1'
                else ''
            )
            await msg.reply_text(f'🔄 Rebooting main.py ({label})...{extra}')
            with self._loop_lock:
                ev = self._stop_event
            if ev is not None:
                ev.set()
        else:
            await msg.reply_text(f'❓ Unknown command.\n{self.help_text(chat_id)}')

    # ---- helpers ----

    async def _send_screenshot(self, chat_id: int, driver, annotated: bool = False) -> bool:
        with self._screenshot_guard():
            img = await asyncio.to_thread(driver.screenshot)
            if img is None:
                return False
            caption = None
            if annotated:
                img = await asyncio.to_thread(annotate_coordinates, img)
                caption = '🖊️ Grid step = 100 px — x along the top, y along the left.'
            img_bytes = await asyncio.to_thread(_encode_jpeg, img, 80)
            if img_bytes is None:
                return False
            try:
                await _call_tg_with_retry(
                    lambda: self.application.bot.send_photo(
                        chat_id=chat_id, photo=BytesIO(img_bytes), caption=caption
                    ),
                    label='send_screenshot',
                )
            except Exception as exc:
                print(f'[-] Telegram screenshot send failed: {exc}')
                return False
            return True

    async def _save_capture(self, chat_id: int, driver, prefix: str) -> bool:
        """Save the current screen into captures/ without sending it."""
        with self._screenshot_guard():
            img = await asyncio.to_thread(driver.screenshot)
            file_name = await asyncio.to_thread(
                save_capture, img, prefix=prefix, capture_dir=CAPTURE_DIR
            )
            if file_name:
                await _call_tg_with_retry(
                    lambda: self.application.bot.send_message(
                        chat_id=chat_id, text=f'💾 Saved {file_name} to captures/.'
                    ),
                    label='save_capture',
                )
                return True
            await _call_tg_with_retry(
                lambda: self.application.bot.send_message(
                    chat_id=chat_id, text='❌ Screenshot failed (device not reachable?)'
                ),
                label='save_capture_fail',
            )
            return False

    async def _recognize_text(self, chat_id: int, engine, driver):
        """OCR the current screen and send all recognized text fragments."""
        with self._screenshot_guard():
            img = await asyncio.to_thread(driver.screenshot)
            if img is None:
                await _call_tg_with_retry(
                    lambda: self.application.bot.send_message(
                        chat_id=chat_id, text='❌ Screenshot failed (device not reachable?)'
                    ),
                    label='recognize_text_fail',
                )
                return
            texts = await asyncio.to_thread(engine.ocr_engine.extract_texts, img)
            if not texts:
                await _call_tg_with_retry(
                    lambda: self.application.bot.send_message(chat_id=chat_id, text='🔤 No text recognized.'),
                    label='recognize_text_empty',
                )
                return
            joined = ' | '.join(texts)
            if len(joined) > 3000:
                joined = joined[:3000] + '…'
            await _call_tg_with_retry(
                lambda: self.application.bot.send_message(chat_id=chat_id, text=f'🔤 Recognized:\n{joined}'),
                label='recognize_text',
            )

    async def _check_text(self, chat_id: int, engine, driver, target: str):
        """Check whether target text is visible on the current screen."""
        with self._screenshot_guard():
            img = await asyncio.to_thread(driver.screenshot)
            if img is None:
                await _call_tg_with_retry(
                    lambda: self.application.bot.send_message(
                        chat_id=chat_id, text='❌ Screenshot failed (device not reachable?)'
                    ),
                    label='check_text_fail',
                )
                return
            found = await asyncio.to_thread(engine.ocr_engine.check_text_exists, img, target)
            if found:
                await _call_tg_with_retry(
                    lambda: self.application.bot.send_message(
                        chat_id=chat_id, text=f"✅ Found '{target}' on screen."
                    ),
                    label='check_text_found',
                )
            else:
                await _call_tg_with_retry(
                    lambda: self.application.bot.send_message(
                        chat_id=chat_id, text=f"❌ '{target}' not found on screen."
                    ),
                    label='check_text_not_found',
                )

    async def _send_history(self, chat_id: int, engine, limit: int):
        """Send the last N activity records as text (no images)."""
        records = await asyncio.to_thread(engine.logger.fetch_all, limit)
        bot = self.application.bot
        if not records:
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text='📋 No records yet.'),
                label='send_history_empty',
            )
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
        await _call_tg_with_retry(
            lambda: bot.send_message(chat_id=chat_id, text=text),
            label='send_history',
        )

    async def _send_record(self, chat_id: int, engine, record_id: int):
        """Checkout one record; includes its capture image if it has one."""
        bot = self.application.bot
        record = await asyncio.to_thread(engine.logger.fetch_by_id, record_id)
        if record is None:
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text=f'❌ No record with id {record_id}.'),
                label='send_record_missing',
            )
            return

        line = f"#{record['id']} [{record['time']}] {record['event']}"
        if record.get('info'):
            line += f" — {record['info']}"
        if record['capture']:
            line += f" — {record['capture']}"
        await _call_tg_with_retry(
            lambda: bot.send_message(chat_id=chat_id, text=line),
            label='send_record_header',
        )

        if not record['capture']:
            return
        path = os.path.join(CAPTURE_DIR, os.path.basename(record['capture']))
        status, data = await asyncio.to_thread(_load_capture_jpeg, path, 80)
        if status == 'missing':
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text=f"⚠️ Capture file {record['capture']} is missing."),
                label='send_record_file_missing',
            )
            return
        if status == 'unreadable':
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text=f"⚠️ Capture {record['capture']} is unreadable."),
                label='send_record_unreadable',
            )
            return
        if status != 'ok' or data is None:
            await _call_tg_with_retry(
                lambda: bot.send_message(chat_id=chat_id, text=f"⚠️ Capture {record['capture']} failed to re-encode."),
                label='send_record_encode_fail',
            )
            return
        try:
            await _call_tg_with_retry(
                lambda: bot.send_photo(
                    chat_id=chat_id,
                    photo=BytesIO(data),
                    caption=f"📸 {record['time']} — {record['capture']}",
                ),
                label='send_record_photo',
            )
        except Exception as e:
            await _call_tg_with_retry(
                lambda: bot.send_message(
                    chat_id=chat_id, text=f"⚠️ Couldn't send capture {record['capture']}: {e}"
                ),
                label='send_record_photo_error',
            )


def _log_send_result(future):
    if future.cancelled():
        return
    exc = future.exception()
    if exc:
        print(f'[-] Telegram send failed: {exc}')
