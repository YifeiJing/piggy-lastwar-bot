# -*- coding: utf-8 -*-
"""Lightweight process supervisor for piggy-lastwar-bot.

Runs main.py as a child process with BOT_SUPERVISED=1, handling:
  - Exit code 42 (EXIT_REBOOT):       relaunch main.py (paused)
  - Exit code 43 (EXIT_REBOOT_START): relaunch main.py -s (auto-start)
  - Exit code 0:                      clean shutdown (supervisor exits 0)
  - Any other non-zero exit code:     crash recovery with exponential backoff
                                      (unless --no-crash-restart is passed)

Stdlib-only by design so the supervisor stays tiny and resilient.
"""
import argparse
from datetime import datetime
import os
import subprocess
import sys
import time

EXIT_REBOOT = 42
EXIT_REBOOT_START = 43
REBOOT_SETTLE_SECONDS = 1.0


def _log(msg: str) -> None:
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{ts}] [supervisor] {msg}", flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Process supervisor for Last War bot (supports Telegram /reboot and crash recovery).'
    )
    parser.add_argument(
        '-s', '--start',
        action='store_true',
        help='Start main.py with -s (auto-start engine loops once Telegram is ready).',
    )
    parser.add_argument(
        '--no-crash-restart',
        action='store_true',
        help='Do not automatically restart on unexpected non-zero exit codes (explicit /reboot 42/43 still restarts).',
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
    return parser.parse_args(argv)


def _default_runner(cmd, cwd, env) -> int:
    proc = subprocess.Popen(cmd, cwd=cwd, env=env)
    try:
        return int(proc.wait())
    except KeyboardInterrupt:
        _log('KeyboardInterrupt received — waiting for child to exit cleanly...')
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _log('Child did not exit in 10s — terminating...')
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _log('Child still running — killing...')
                proc.kill()
                proc.wait(timeout=2)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                pass
        return 0


def run_supervisor(
    args: argparse.Namespace,
    runner=None,
    sleep_fn=time.sleep,
    clock_fn=time.monotonic,
) -> int:
    run_child = runner or _default_runner
    repo_root = os.path.dirname(os.path.abspath(__file__))
    main_script = os.path.join(repo_root, 'main.py')

    auto_start = bool(args.start)
    min_backoff = max(0.0, float(args.min_backoff))
    max_backoff = max(min_backoff, float(args.max_backoff))
    stable_seconds = max(0.0, float(args.stable_seconds))
    backoff = min_backoff

    while True:
        cmd = [sys.executable, main_script]
        if auto_start:
            cmd.append('-s')
        env = os.environ.copy()
        env['BOT_SUPERVISED'] = '1'

        mode_label = 'auto-start (-s)' if auto_start else 'paused'
        _log(f"Launching main.py ({mode_label}): {' '.join(cmd)}")

        started_at = clock_fn()
        try:
            rc = int(run_child(cmd, repo_root, env))
        except KeyboardInterrupt:
            _log('Interrupted — exiting supervisor cleanly.')
            return 0
        uptime = max(0.0, clock_fn() - started_at)

        if rc == 0:
            _log(f"main.py exited cleanly (code=0, uptime={uptime:.1f}s) — supervisor stopping.")
            return 0

        if rc == EXIT_REBOOT:
            _log(f"Reboot requested (code={rc}, uptime={uptime:.1f}s) — relaunching paused in {REBOOT_SETTLE_SECONDS:.1f}s.")
            auto_start = False
            backoff = min_backoff
            try:
                sleep_fn(REBOOT_SETTLE_SECONDS)
            except KeyboardInterrupt:
                _log('Interrupted during reboot settle — exiting cleanly.')
                return 0
            continue

        if rc == EXIT_REBOOT_START:
            _log(f"Reboot with auto-start requested (code={rc}, uptime={uptime:.1f}s) — relaunching -s in {REBOOT_SETTLE_SECONDS:.1f}s.")
            auto_start = True
            backoff = min_backoff
            try:
                sleep_fn(REBOOT_SETTLE_SECONDS)
            except KeyboardInterrupt:
                _log('Interrupted during reboot settle — exiting cleanly.')
                return 0
            continue

        # Unexpected non-zero exit code
        if args.no_crash_restart:
            _log(f"main.py crashed (code={rc}, uptime={uptime:.1f}s) — --no-crash-restart set; exiting {rc}.")
            return rc

        if uptime >= stable_seconds:
            backoff = min_backoff

        delay = backoff
        _log(
            f"main.py crashed (code={rc}, uptime={uptime:.1f}s) — "
            f"restarting ({mode_label}) in {delay:.1f}s."
        )
        backoff = min(backoff * 2.0, max_backoff)
        try:
            sleep_fn(delay)
        except KeyboardInterrupt:
            _log('Interrupted during crash backoff — exiting cleanly.')
            return 0


if __name__ == '__main__':
    sys.exit(run_supervisor(parse_args()))
