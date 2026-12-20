# -*- coding: utf-8 -*-
"""Minimal standalone bot loop for ALT accounts (mode == 'alt' in config.ACCOUNTS).

Every interval_hours (default 5h, first cycle immediately at startup):
  1. Launch Last War and wait until the game home screen is ready.
  2. Run GatherGoldTask using the account's gather_preference.
  3. Tap base_btn.png to enter Base view.
  4. Tap the configured base gold mine coordinate (gold_mine_pos).
  5. Close the Last War app (guaranteed via try/finally).

Configuration lives in config.py (ACCOUNTS entries with 'mode': 'alt'),
while all runtime outputs remain strictly separated from main.py:
  - logs_alt/alt_bot.log
  - logs_alt/activity.db
  - logs_alt/squad_<user_id>_<sid>.png
  - dumps_alt/ & dumps_alt/captures/
"""
from datetime import datetime
import inspect
import os
import signal
import sys
import threading
import time
import traceback
from typing import Callable, List, Optional

import cv2

import config
from core.adb_driver import AdbDriver
from core.cancel import TaskKilled
from core.logger import (
    ActivityLogger,
    cleanup_old_files,
    prune_activity_db,
    setup_file_logging,
)
from tasks.daily_tasks import ExitStuckStateTask, GameLaunchTask, GatherGoldTask
from vision.matcher import TemplateMatcher


DEFAULT_ALT_SIMULATOR_INDEX = 2
DEFAULT_ALT_DRIVER = 'mumu'
DEFAULT_ALT_GAME_PACKAGE = 'com.fun.lastwar.gp'
DEFAULT_ALT_INTERVAL_HOURS = 5.0
DEFAULT_ALT_LAUNCH_TIMEOUT = 90.0
DEFAULT_ALT_POST_LAUNCH_DELAY = 3.0
DEFAULT_ALT_POST_BASE_DELAY = 5.0
DEFAULT_ALT_POST_MINE_DELAY = 3.0
DEFAULT_ALT_DISPATCH_SETTLE_DELAY = 1.0
ALT_LOG_FILENAME = 'alt_bot.log'
SQUAD_TEMPLATE_MIN_STD = 25.0


def resolve_alt_paths(cfg=config) -> dict:
    """Resolve isolated alt runtime directories/files (never main's logs/ or dumps/)."""
    repo_root = os.path.dirname(os.path.abspath(__file__))
    base_dir = getattr(cfg, 'BASE_DIR', repo_root)
    assets_dir = getattr(cfg, 'ASSETS_DIR', os.path.join(base_dir, 'assets'))
    alt_log_dir = getattr(cfg, 'ALT_LOG_DIR', os.path.join(base_dir, 'logs_alt'))
    alt_log_filename = getattr(cfg, 'ALT_LOG_FILENAME', ALT_LOG_FILENAME)
    alt_log_path = getattr(cfg, 'ALT_LOG_PATH', os.path.join(alt_log_dir, alt_log_filename))
    alt_log_db = getattr(cfg, 'ALT_LOG_DB', os.path.join(alt_log_dir, 'activity.db'))
    alt_dump_dir = getattr(cfg, 'ALT_DUMP_DIR', os.path.join(base_dir, 'dumps_alt'))
    alt_capture_dir = getattr(cfg, 'ALT_CAPTURE_DIR', os.path.join(alt_dump_dir, 'captures'))
    return {
        'base_dir': base_dir,
        'assets_dir': assets_dir,
        'log_dir': alt_log_dir,
        'log_filename': alt_log_filename,
        'log_path': alt_log_path,
        'log_db': alt_log_db,
        'dump_dir': alt_dump_dir,
        'capture_dir': alt_capture_dir,
    }


def resolve_alt_account(raw_acc: Optional[dict], cfg=config) -> dict:
    """Normalize a single alt account dict from config.ACCOUNTS with defaults."""
    acc = dict(raw_acc) if isinstance(raw_acc, dict) else {}
    acc.setdefault('user_id', 'alt1')
    acc['mode'] = 'alt'
    acc.setdefault('driver', DEFAULT_ALT_DRIVER)
    acc.setdefault('simulator_index', DEFAULT_ALT_SIMULATOR_INDEX)
    acc.setdefault('device_id', '')
    acc.setdefault('game_package', DEFAULT_ALT_GAME_PACKAGE)
    acc.setdefault('interval_hours', DEFAULT_ALT_INTERVAL_HOURS)
    acc.setdefault('launch_timeout', DEFAULT_ALT_LAUNCH_TIMEOUT)
    acc.setdefault('post_launch_delay', DEFAULT_ALT_POST_LAUNCH_DELAY)
    acc.setdefault('post_base_delay', DEFAULT_ALT_POST_BASE_DELAY)
    acc.setdefault('post_mine_delay', DEFAULT_ALT_POST_MINE_DELAY)
    if acc.get('gold_mine_pos') is None and acc.get('gold_mine_fallback_pos') is not None:
        acc['gold_mine_pos'] = acc['gold_mine_fallback_pos']
    else:
        acc.setdefault('gold_mine_pos', None)
    gp = acc.get('gather_preference')
    if not isinstance(gp, dict):
        acc['gather_preference'] = {
            'squads': [2, 3],
            'levels': [10, 9, 8, 7],
            'pause_sat': False,
        }
    return acc


def get_alt_accounts(cfg=config) -> List[dict]:
    """Return normalized accounts from cfg.ACCOUNTS where mode == 'alt'."""
    accounts = getattr(cfg, 'ACCOUNTS', None) or ()
    return [
        resolve_alt_account(acc, cfg)
        for acc in accounts
        if isinstance(acc, dict) and str(acc.get('mode', 'main')).strip().lower() == 'alt'
    ]


def build_alt_driver(acc: dict, cfg=config):
    """Instantiate the configured driver ('mumu' or 'adb') for an alt account."""
    kind = str(acc.get('driver', DEFAULT_ALT_DRIVER)).strip().lower()
    if kind == 'mumu':
        from core.mumu_driver import MuMu12IPC
        idx = int(acc.get('simulator_index', DEFAULT_ALT_SIMULATOR_INDEX))
        folder = getattr(cfg, 'MUMU_SIMULATOR_FOLDER', None)
        return MuMu12IPC(simulator_index=idx, folder=folder)
    if kind == 'adb':
        device_id = acc.get('device_id', '')
        if not device_id:
            raise ValueError("Alt account 'device_id' is required when driver == 'adb'.")
        return AdbDriver(device_id=device_id)
    raise ValueError(
        f"Unknown driver {kind!r} for alt account {acc.get('user_id')!r} — expected 'adb' or 'mumu'."
    )


def _interruptible_sleep(
    seconds: float,
    stop_event: Optional[threading.Event] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
) -> bool:
    """Sleep up to `seconds`, waking early if stop_event is set. Returns True if stopped."""
    if stop_event is not None and stop_event.is_set():
        return True
    if seconds <= 0:
        return bool(stop_event and stop_event.is_set())
    if sleep_fn is not None:
        sleep_fn(seconds)
        return bool(stop_event and stop_event.is_set())
    if stop_event is not None:
        return bool(stop_event.wait(seconds))
    time.sleep(seconds)
    return False


def _is_saturday_gather_pause(now_dt: Optional[datetime] = None) -> bool:
    """True during Saturday 11:00 -> Sunday 11:00 (PC local time)."""
    now = now_dt or datetime.now()
    return (now.weekday() == 5 and now.hour >= 11) or (now.weekday() == 6 and now.hour < 11)


def _save_alt_squad_template(log_dir: str, user_id: str, squad_id: int, template_img) -> None:
    """Persist a learned squad leader portrait inside logs_alt/ (never logs/)."""
    if template_img is None or getattr(template_img, 'size', 0) == 0:
        return
    if float(template_img.std()) < SQUAD_TEMPLATE_MIN_STD:
        return
    uid_slug = (user_id or 'alt1').replace('/', '_').replace('\\', '_')
    out_path = os.path.join(log_dir, f'squad_{uid_slug}_{squad_id}.png')
    try:
        os.makedirs(log_dir, exist_ok=True)
        cv2.imwrite(out_path, template_img)
    except Exception as e:
        print(f"[-] [alt] Failed to save Squad {squad_id} avatar to {out_path}: {e}")


def _is_logout_screen(matcher: TemplateMatcher, screen, assets_dir: str) -> bool:
    if screen is None:
        return False
    logout_path = os.path.join(assets_dir, 'logout_notification.png')
    if not os.path.isfile(logout_path):
        return False
    return matcher.find_template(screen, logout_path) is not None


def _launch_and_wait_ready(
    driver,
    screen,
    game_package: str,
    launch_timeout: float,
    assets_dir: str,
    matcher: TemplateMatcher,
    stop_event: Optional[threading.Event],
    launch_task_cls=GameLaunchTask,
    activity_logger=None,
) -> bool:
    """Launch Last War (if not already ready) and wait until home/world screen is ready."""
    try:
        launch_task = launch_task_cls(driver, launch_timeout=launch_timeout, kill_event=stop_event)
    except TypeError:
        launch_task = launch_task_cls(driver)
        if hasattr(launch_task, 'set_kill_event'):
            launch_task.set_kill_event(stop_event)

    try:
        launch_ok = bool(launch_task.run(screen=screen, allow_launch=True))
    except TypeError:
        launch_ok = bool(launch_task.run(screen=screen))

    if launch_ok:
        if activity_logger is not None and getattr(launch_task, 'just_launched', False):
            activity_logger.log_launch()
        return True

    on_launcher = hasattr(launch_task, 'is_on_launcher') and launch_task.is_on_launcher(screen)
    if on_launcher or not game_package or not hasattr(driver, 'launch_app'):
        print('[-] [alt] Game failed to reach home screen via launcher.')
        return False

    print(f"[*] [alt] Launcher icon not matched — launching {game_package} directly...")
    if not driver.launch_app(game_package):
        print(f"[-] [alt] driver.launch_app({game_package!r}) failed.")
        return False

    deadline = time.monotonic() + max(0.0, float(launch_timeout))
    while True:
        if stop_event is not None and stop_event.is_set():
            raise TaskKilled('alt cycle stopped during launch wait')
        frame = driver.screenshot()
        if frame is not None:
            if _is_logout_screen(matcher, frame, assets_dir):
                print('[!] [alt] Logout dialog detected during launch — aborting cycle.')
                return False
            if hasattr(launch_task, '_is_game_ready') and launch_task._is_game_ready(frame):
                if activity_logger is not None:
                    activity_logger.log_launch()
                return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(f"[-] [alt] Timed out after {launch_timeout}s waiting for home screen.")
            return False
        if _interruptible_sleep(min(5.0, remaining), stop_event):
            raise TaskKilled('alt cycle stopped during launch wait')


def _tap_base_and_gold_mine(
    driver,
    acc: dict,
    assets_dir: str,
    matcher: TemplateMatcher,
    stop_event: Optional[threading.Event],
    stuck_task_cls=ExitStuckStateTask,
) -> bool:
    """Tap base_btn.png to open Base view, then tap the configured gold_mine_pos."""
    base_btn_path = os.path.join(assets_dir, 'base_btn.png')
    world_btn_path = os.path.join(assets_dir, 'world_btn.png')
    post_base_delay = float(acc.get('post_base_delay', DEFAULT_ALT_POST_BASE_DELAY))
    post_mine_delay = float(acc.get('post_mine_delay', DEFAULT_ALT_POST_MINE_DELAY))

    screen = driver.screenshot()
    if screen is None:
        print('[-] [alt] Screenshot failed before tapping base_btn.')
        return False

    base_pos = matcher.find_template(screen, base_btn_path, threshold=0.82)
    world_pos = matcher.find_template(screen, world_btn_path, threshold=0.82)

    if base_pos is None and world_pos is None:
        try:
            stuck_task = stuck_task_cls(driver, kill_event=stop_event)
        except TypeError:
            stuck_task = stuck_task_cls(driver)
        if stuck_task.run(screen=screen):
            _interruptible_sleep(0.5, stop_event)
            screen = driver.screenshot()
            if screen is not None:
                base_pos = matcher.find_template(screen, base_btn_path, threshold=0.82)
                world_pos = matcher.find_template(screen, world_btn_path, threshold=0.82)

    if base_pos is not None:
        print(f"[*] [alt] Tapping base_btn at {base_pos}...")
        driver.tap(base_pos[0], base_pos[1])
        if post_base_delay > 0:
            if _interruptible_sleep(post_base_delay, stop_event):
                raise TaskKilled('alt cycle stopped after tapping base_btn')
    elif world_pos is not None:
        print('[*] [alt] Already in Base view (world_btn visible).')
    else:
        print('[-] [alt] Neither base_btn nor world_btn found — skipping gold mine tap.')
        return False

    mine_pos = acc.get('gold_mine_pos')
    if mine_pos is None:
        mine_pos = acc.get('gold_mine_fallback_pos')

    if isinstance(mine_pos, (tuple, list)) and len(mine_pos) == 2:
        fx, fy = int(mine_pos[0]), int(mine_pos[1])
        print(f"[*] [alt] Tapping gold mine at ({fx}, {fy})...")
        driver.tap(fx, fy)
        if post_mine_delay > 0:
            if _interruptible_sleep(post_mine_delay, stop_event):
                raise TaskKilled('alt cycle stopped after tapping gold mine')
        return True

    print("[!] [alt] No gold_mine_pos configured — set 'gold_mine_pos': (x, y) in config.py.")
    return False


def run_cycle(
    driver,
    cfg=config,
    account: Optional[dict] = None,
    activity_logger=None,
    stop_event: Optional[threading.Event] = None,
    matcher: Optional[TemplateMatcher] = None,
    launch_task_cls=GameLaunchTask,
    gather_task_cls=GatherGoldTask,
    stuck_task_cls=ExitStuckStateTask,
    now_fn: Optional[Callable[[], datetime]] = None,
) -> bool:
    """Execute one alt-account cycle inside try/finally so the game is always closed."""
    if account is not None:
        acc = resolve_alt_account(account, cfg)
    else:
        alt_accounts = get_alt_accounts(cfg)
        acc = alt_accounts[0] if alt_accounts else resolve_alt_account(None, cfg)

    paths = resolve_alt_paths(cfg)
    uid = acc['user_id']
    game_package = acc.get('game_package', DEFAULT_ALT_GAME_PACKAGE)
    assets_dir = paths['assets_dir']
    alt_log_dir = paths['log_dir']
    launch_timeout = float(acc.get('launch_timeout', DEFAULT_ALT_LAUNCH_TIMEOUT))
    tm = matcher or TemplateMatcher()

    print(f"[*] [alt] Starting cycle for {uid} (pkg={game_package})...")
    try:
        if stop_event is not None and stop_event.is_set():
            return False

        screen = driver.screenshot()
        if screen is None and hasattr(driver, 'reconnect'):
            print('[*] [alt] Screenshot failed — attempting driver.reconnect()...')
            try:
                driver.reconnect()
            except Exception as e:
                print(f"[-] [alt] driver.reconnect() error: {e}")
            screen = driver.screenshot()

        if screen is None:
            print('[-] [alt] Screenshot unavailable — skipping cycle.')
            return False

        if _is_logout_screen(tm, screen, assets_dir):
            print('[!] [alt] Logout notification detected — skipping cycle without tapping.')
            return False

        if not _launch_and_wait_ready(
            driver=driver,
            screen=screen,
            game_package=game_package,
            launch_timeout=launch_timeout,
            assets_dir=assets_dir,
            matcher=tm,
            stop_event=stop_event,
            launch_task_cls=launch_task_cls,
            activity_logger=activity_logger,
        ):
            return False

        post_launch_delay = float(acc.get('post_launch_delay', DEFAULT_ALT_POST_LAUNCH_DELAY))
        if post_launch_delay > 0:
            if _interruptible_sleep(post_launch_delay, stop_event):
                raise TaskKilled('alt cycle stopped during post-launch settle')

        # Step 2: Run existing gather functionality for all idle configured squads.
        gp = acc.get('gather_preference') or {}
        gather_squads = list(gp.get('squads', [2, 3]))
        gather_levels = list(gp.get('levels', [10, 9, 8, 7]))
        if 'pause_sat' in gp:
            pause_sat = bool(gp['pause_sat'])
        elif 'pause_gather_sat' in acc:
            pause_sat = bool(acc['pause_gather_sat'])
        else:
            pause_sat = False
        dispatch_settle_delay = float(
            acc.get('dispatch_settle_delay', DEFAULT_ALT_DISPATCH_SETTLE_DELAY)
        )

        if not gather_squads:
            print('[*] [alt] No gather squads configured — skipping GatherGoldTask.')
        elif pause_sat and _is_saturday_gather_pause(now_fn() if now_fn else None):
            print('[*] [alt] Saturday gather pause active — skipping GatherGoldTask.')
        else:
            def _on_avatar(sid, tmpl):
                _save_alt_squad_template(alt_log_dir, uid, sid, tmpl)

            remaining_squads = list(gather_squads)
            dispatched_squads = []
            try:
                gather_task = gather_task_cls(
                    driver,
                    gather_squads=list(remaining_squads),
                    gather_levels=gather_levels,
                    on_avatar_learned=_on_avatar,
                    kill_event=stop_event,
                )
            except TypeError:
                gather_task = gather_task_cls(
                    driver,
                    gather_squads=list(remaining_squads),
                    gather_levels=gather_levels,
                )

            try:
                sig = inspect.signature(gather_task.run)
                supports_available = (
                    'available_squads' in sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                )
            except (TypeError, ValueError):
                supports_available = False

            for _ in range(len(gather_squads)):
                if not remaining_squads or (stop_event is not None and stop_event.is_set()):
                    break
                if hasattr(gather_task, 'gather_squads'):
                    gather_task.gather_squads = list(remaining_squads)
                if supports_available:
                    gather_ok = bool(gather_task.run(available_squads=list(remaining_squads)))
                else:
                    gather_ok = bool(gather_task.run())
                if not gather_ok:
                    break

                dispatched = getattr(gather_task, 'dispatched_squad', None)
                if dispatched in remaining_squads:
                    remaining_squads.remove(dispatched)
                    dispatched_squads.append(dispatched)
                else:
                    removed = remaining_squads.pop(0)
                    dispatched_squads.append(dispatched if dispatched is not None else removed)

                info = getattr(gather_task, 'last_gather_info', None)
                print(f"[*] [alt] Gather completed: {info or 'dispatched'}")
                if activity_logger is not None:
                    activity_logger.log_gather(info)

                if remaining_squads and dispatch_settle_delay > 0:
                    if _interruptible_sleep(dispatch_settle_delay, stop_event):
                        raise TaskKilled('alt cycle stopped between gather dispatches')

            if dispatched_squads:
                squad_list = ', '.join(f'S{s}' for s in dispatched_squads)
                print(
                    f"[*] [alt] Gather summary: dispatched {len(dispatched_squads)} "
                    f"squad(s) ({squad_list})."
                )
            else:
                print('[*] [alt] Gather did not dispatch a squad (busy or none available).')

        # Steps 3 & 4: Tap base_btn -> tap gold mine icon.
        _tap_base_and_gold_mine(
            driver=driver,
            acc=acc,
            assets_dir=assets_dir,
            matcher=tm,
            stop_event=stop_event,
            stuck_task_cls=stuck_task_cls,
        )
        return True
    except TaskKilled:
        print('[*] [alt] Cycle interrupted by stop signal.')
        return False
    except Exception as e:
        print(f"[-] [alt] Cycle failed with error: {e}")
        print(traceback.format_exc())
        return False
    finally:
        if driver is not None and hasattr(driver, 'close_app') and game_package:
            try:
                closed = driver.close_app(game_package)
                print(f"[*] [alt] Closed {game_package} (ok={closed})")
            except Exception as e:
                print(f"[-] [alt] Failed to close {game_package}: {e}")


def run_loop(
    driver=None,
    cfg=config,
    activity_logger=None,
    stop_event: Optional[threading.Event] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    cycle_fn: Callable = run_cycle,
    max_cycles: Optional[int] = None,
    entries: Optional[List[Tuple[dict, object, object]]] = None,
    clock_fn: Callable[[], float] = time.monotonic,
) -> int:
    """Run cycles forever per account interval_hours; first cycle runs immediately."""
    stop_ev = stop_event or threading.Event()
    if entries is None:
        alt_accounts = get_alt_accounts(cfg)
        acc = alt_accounts[0] if alt_accounts else resolve_alt_account(None, cfg)
        entries = [(acc, driver, activity_logger)]

    if not entries:
        return 0

    next_due = [0.0 for _ in entries]
    cycles = 0
    virtual_elapsed = 0.0

    try:
        while not stop_ev.is_set():
            now = clock_fn() + virtual_elapsed
            ran_any = False
            for idx, (acc, drv, act_log) in enumerate(entries):
                if stop_ev.is_set():
                    break
                if now < next_due[idx] and cycles > 0:
                    continue
                cycles += 1
                ran_any = True
                try:
                    cycle_fn(
                        driver=drv,
                        cfg=cfg,
                        account=acc,
                        activity_logger=act_log,
                        stop_event=stop_ev,
                    )
                except Exception as e:
                    print(f"[-] [alt] Unhandled cycle wrapper error ({acc.get('user_id')}): {e}")
                    print(traceback.format_exc())

                interval_hours = float(acc.get('interval_hours', DEFAULT_ALT_INTERVAL_HOURS))
                next_due[idx] = (clock_fn() + virtual_elapsed) + max(0.0, interval_hours * 3600.0)

                if max_cycles is not None and cycles >= max_cycles:
                    return 0

            if stop_ev.is_set():
                break
            if max_cycles is not None and cycles >= max_cycles:
                break

            now_after = clock_fn() + virtual_elapsed
            wait_seconds = max(0.0, min(next_due) - now_after)
            if ran_any or wait_seconds > 0:
                print(
                    f"[*] [alt] Sleeping {wait_seconds / 3600.0:g}h ({wait_seconds:.0f}s) "
                    'until next cycle...'
                )
            if _interruptible_sleep(wait_seconds, stop_ev, sleep_fn=sleep_fn):
                break
            if sleep_fn is not None and clock_fn is time.monotonic:
                virtual_elapsed += wait_seconds
    except KeyboardInterrupt:
        print('\n[*] [alt] KeyboardInterrupt received — exiting cleanly...')
        stop_ev.set()

    return 0


def _install_signal_handlers(stop_event: threading.Event):
    """Install SIGINT/SIGTERM handlers when running on the main thread."""
    if threading.current_thread() is not threading.main_thread():
        return []
    previous = []

    def _handle_signal(signum, _frame):
        print(f"\n[*] [alt] Signal {signum} received — stopping cleanly...")
        stop_event.set()

    for sig_name in ('SIGINT', 'SIGTERM'):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            old = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
            previous.append((sig, old))
        except Exception:
            pass
    return previous


def _restore_signal_handlers(previous):
    for sig, old in previous:
        try:
            signal.signal(sig, old)
        except Exception:
            pass


def main(
    cfg=config,
    driver_builder=build_alt_driver,
    stop_event: Optional[threading.Event] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    max_cycles: Optional[int] = None,
) -> int:
    """Entry point for alt_main.py. Returns 0 on clean stop (or no alt accounts), 1 on fatal init failure."""
    alt_accounts = get_alt_accounts(cfg)
    if not alt_accounts:
        print("[*] [alt] No accounts with mode='alt' found in config.ACCOUNTS — exiting cleanly.")
        return 0

    paths = resolve_alt_paths(cfg)
    os.makedirs(paths['log_dir'], exist_ok=True)
    os.makedirs(paths['dump_dir'], exist_ok=True)
    os.makedirs(paths['capture_dir'], exist_ok=True)

    setup_file_logging(log_dir=paths['log_dir'], filename=paths['log_filename'])
    try:
        cleanup_old_files(directories=(paths['dump_dir'], paths['capture_dir']))
    except Exception as e:
        print(f"[-] [alt] Capture/dump cleanup error: {e}")
    try:
        prune_activity_db(db_path=paths['log_db'])
    except Exception as e:
        print(f"[-] [alt] Activity DB cleanup error: {e}")

    print('==========================================')
    print('     Last War: Survival Alt Bot Loop      ')
    print('==========================================')

    entries = []
    for acc in alt_accounts:
        uid = acc['user_id']
        drv = None
        act_log = None
        try:
            drv = driver_builder(acc, cfg)
            print(
                f"[*] [alt] {uid}: initialized {type(drv).__name__} "
                f"(index={acc.get('simulator_index')}, device={getattr(drv, 'device_id', '')})"
            )
            act_log = ActivityLogger(db_path=paths['log_db'], user_id=uid)
            entries.append((acc, drv, act_log))
        except Exception as e:
            print(f"[-] [alt] Failed to initialize alt bot ({uid}): {e}")
            print(traceback.format_exc())
            if act_log is not None:
                try:
                    act_log.close()
                except Exception:
                    pass
            if drv is not None and hasattr(drv, 'close'):
                try:
                    drv.close()
                except Exception:
                    pass

    if not entries:
        return 1

    stop_ev = stop_event or threading.Event()
    prev_handlers = _install_signal_handlers(stop_ev)
    try:
        return run_loop(
            cfg=cfg,
            entries=entries,
            stop_event=stop_ev,
            sleep_fn=sleep_fn,
            max_cycles=max_cycles,
        )
    finally:
        _restore_signal_handlers(prev_handlers)
        for _acc, drv, act_log in entries:
            if act_log is not None:
                try:
                    act_log.close()
                except Exception as e:
                    print(f"[-] [alt] Logger close error: {e}")
            if drv is not None and hasattr(drv, 'close'):
                try:
                    drv.close()
                except Exception as e:
                    print(f"[-] [alt] Driver close error: {e}")


if __name__ == '__main__':
    sys.exit(main() or 0)
