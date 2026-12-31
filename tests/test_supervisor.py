# -*- coding: utf-8 -*-
"""Deterministic unit tests for the stdlib-only dual-child process supervisor."""
import ast
import contextlib
from datetime import datetime, timedelta, timezone
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import supervisor


class _FakeProc:
    """Deterministic Popen stand-in driven by simulated clock and exit schedule."""

    def __init__(self, script_name, finish_at, exit_code, clock_fn,
                 wait_outcomes=None):
        self.script_name = script_name
        self.finish_at = finish_at
        self.exit_code = exit_code
        self.clock_fn = clock_fn
        self.wait_outcomes = list(wait_outcomes or [])
        self.terminated = False
        self.killed = False
        self.wait_calls = []

    def poll(self):
        if self.killed:
            return -9
        if self.terminated:
            return -15
        if self.finish_at is not None and self.clock_fn() >= self.finish_at:
            return self.exit_code
        return None

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        if self.wait_outcomes:
            outcome = self.wait_outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        if self.killed:
            return -9
        if self.terminated:
            return -15
        return 0 if self.exit_code is None else self.exit_code

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


class TestSupervisor(unittest.TestCase):
    def test_stdlib_only_no_heavy_imports(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        allowed_stdlib = {
            'argparse', 'copy', 'datetime', 'hmac', 'importlib', 'json', 'os',
            're', 'secrets', 'socket', 'socketserver', 'struct', 'subprocess',
            'sys', 'tempfile', 'threading', 'time', 'traceback', 'typing',
        }
        allowed_core_submodules = {
            'core.atomic_io',
            'core.alt_schedule',
            'core.gather_levels',
            'core.ipc',
            'core.shield_schedule',
            'core.telegram_iam',
        }
        forbidden_heavy = {
            'cv2', 'numpy', 'rapidocr', 'telegram', 'main', 'alt_main',
            'telegram_controller', 'core.adb_driver', 'core.mumu_driver',
        }

        def _collect_imports(py_path: str):
            with open(py_path, 'r', encoding='utf-8') as f:
                tree = ast.parse(f.read(), filename=py_path)
            mods = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mods.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    # Skip lazy/runtime config fallback inside pure helpers if guarded
                    mods.add(node.module)
            return mods

        checked_files = [os.path.abspath(supervisor.__file__)]
        visited = set()
        while checked_files:
            cur = checked_files.pop()
            if cur in visited:
                continue
            visited.add(cur)
            is_core_sub = os.path.dirname(cur) == os.path.join(repo_root, 'core')
            for mod in _collect_imports(cur):
                top = mod.split('.')[0]
                self.assertNotIn(mod, forbidden_heavy, f'Heavy import {mod!r} in {cur}')
                self.assertNotIn(top, forbidden_heavy, f'Heavy import {top!r} in {cur}')
                if mod in allowed_core_submodules:
                    sub_path = os.path.join(repo_root, *mod.split('.')) + '.py'
                    checked_files.append(sub_path)
                elif is_core_sub and top == 'config':
                    # Pure helpers allow lazy `import config` only when cfg=None
                    continue
                else:
                    self.assertIn(
                        top,
                        allowed_stdlib,
                        f'Unexpected non-stdlib import {mod!r} in {cur}',
                    )

        # Also verify core/__init__.py uses PEP 562 lazy loading (no eager adb/mumu import)
        core_init = os.path.join(repo_root, 'core', '__init__.py')
        with open(core_init, 'r', encoding='utf-8') as f:
            init_tree = ast.parse(f.read(), filename=core_init)
        for node in init_tree.body:
            self.assertNotIsInstance(node, (ast.Import, ast.ImportFrom))

    def test_parse_args_defaults_and_flags(self):
        self.assertEqual(supervisor.ALT_REBOOT_DELAY_SECONDS, 600.0)
        defaults = supervisor.parse_args([])
        self.assertFalse(defaults.start)
        self.assertFalse(defaults.no_crash_restart)
        self.assertFalse(defaults.no_alt)
        self.assertFalse(defaults.alt_only)
        self.assertEqual(defaults.min_backoff, 5.0)
        self.assertEqual(defaults.max_backoff, 60.0)
        self.assertEqual(defaults.stable_seconds, 60.0)
        self.assertEqual(defaults.alt_reboot_delay, 600.0)

        short = supervisor.parse_args(['-s', '--no-alt'])
        self.assertTrue(short.start)
        self.assertTrue(short.no_alt)
        self.assertFalse(short.alt_only)

        custom = supervisor.parse_args([
            '--start',
            '--no-crash-restart',
            '--alt-only',
            '--min-backoff', '2.5',
            '--max-backoff', '30',
            '--stable-seconds', '120',
            '--alt-reboot-delay', '45',
        ])
        self.assertTrue(custom.start)
        self.assertTrue(custom.no_crash_restart)
        self.assertFalse(custom.no_alt)
        self.assertTrue(custom.alt_only)
        self.assertEqual(custom.min_backoff, 2.5)
        self.assertEqual(custom.max_backoff, 30.0)
        self.assertEqual(custom.stable_seconds, 120.0)
        self.assertEqual(custom.alt_reboot_delay, 45.0)

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                supervisor.parse_args(['--no-alt', '--alt-only'])

    def test_exit_zero_stops_cleanly_and_sets_bot_supervised_env(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        expected_main = os.path.join(repo_root, 'main.py')

        for start_flag in (False, True):
            calls = []
            sleeps = []

            def fake_runner(cmd, cwd, env):
                calls.append((list(cmd), cwd, dict(env)))
                return 0

            args = supervisor.parse_args(['-s'] if start_flag else [])
            rc = supervisor.run_supervisor(
                args,
                runner=fake_runner,
                sleep_fn=sleeps.append,
                clock_fn=lambda: 100.0,
                exists_fn=lambda _: False,
            )

            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(sleeps, [])
            cmd, cwd, env = calls[0]
            expected_cmd = [sys.executable, expected_main] + (['-s'] if start_flag else [])
            self.assertEqual(cmd, expected_cmd)
            self.assertEqual(cwd, repo_root)
            self.assertEqual(env.get('BOT_SUPERVISED'), '1')

    def test_reboot_42_and_43_toggle_mode_settle_sleep_and_reset_backoff(self):
        outcomes = [1, supervisor.EXIT_REBOOT_START, supervisor.EXIT_REBOOT, 1, 0]
        cmds = []
        sleeps = []
        now = [0.0]

        def fake_clock():
            return now[0]

        def fake_runner(cmd, cwd, env):
            self.assertEqual(env.get('BOT_SUPERVISED'), '1')
            cmds.append(list(cmd))
            now[0] += 5.0
            return outcomes.pop(0)

        args = supervisor.parse_args(['--min-backoff', '5', '--max-backoff', '60', '--stable-seconds', '60'])
        rc = supervisor.run_supervisor(
            args,
            runner=fake_runner,
            sleep_fn=sleeps.append,
            clock_fn=fake_clock,
            exists_fn=lambda _: False,
        )

        self.assertEqual(rc, 0)
        self.assertEqual(len(cmds), 5)
        self.assertNotIn('-s', cmds[0])
        self.assertNotIn('-s', cmds[1])
        self.assertIn('-s', cmds[2])
        self.assertNotIn('-s', cmds[3])
        self.assertNotIn('-s', cmds[4])
        self.assertEqual(
            sleeps,
            [5.0, supervisor.REBOOT_SETTLE_SECONDS, supervisor.REBOOT_SETTLE_SECONDS, 5.0],
        )

    def test_crash_exponential_backoff_cap_preserves_mode_and_resets_after_stable_run(self):
        runs = [
            (1, 10.0),
            (1, 10.0),
            (1, 10.0),
            (1, 10.0),
            (2, 65.0),
            (0, 10.0),
        ]
        cmds = []
        sleeps = []
        now = [0.0]

        def fake_clock():
            return now[0]

        def fake_runner(cmd, cwd, env):
            cmds.append(list(cmd))
            code, uptime = runs.pop(0)
            now[0] += uptime
            return code

        args = supervisor.parse_args([
            '--start',
            '--min-backoff', '5',
            '--max-backoff', '15',
            '--stable-seconds', '60',
        ])
        rc = supervisor.run_supervisor(
            args,
            runner=fake_runner,
            sleep_fn=sleeps.append,
            clock_fn=fake_clock,
            exists_fn=lambda _: False,
        )

        self.assertEqual(rc, 0)
        self.assertEqual(sleeps, [5.0, 10.0, 15.0, 15.0, 5.0])
        self.assertEqual(len(cmds), 6)
        self.assertTrue(all('-s' in c for c in cmds), cmds)

    def test_no_crash_restart_stops_on_crash_but_restarts_on_42_and_43(self):
        outcomes = [supervisor.EXIT_REBOOT_START, supervisor.EXIT_REBOOT, 7]
        cmds = []
        sleeps = []

        def fake_runner(cmd, cwd, env):
            cmds.append(list(cmd))
            return outcomes.pop(0)

        args = supervisor.parse_args(['--no-crash-restart'])
        rc = supervisor.run_supervisor(
            args,
            runner=fake_runner,
            sleep_fn=sleeps.append,
            clock_fn=lambda: 10.0,
            exists_fn=lambda _: False,
        )

        self.assertEqual(rc, 7)
        self.assertEqual(len(cmds), 3)
        self.assertNotIn('-s', cmds[0])
        self.assertIn('-s', cmds[1])
        self.assertNotIn('-s', cmds[2])
        self.assertEqual(sleeps, [supervisor.REBOOT_SETTLE_SECONDS, supervisor.REBOOT_SETTLE_SECONDS])

    def test_keyboard_interrupt_in_runner_or_sleep_exits_zero(self):
        def interrupting_runner(cmd, cwd, env):
            raise KeyboardInterrupt()

        args = supervisor.parse_args([])
        self.assertEqual(
            supervisor.run_supervisor(
                args,
                runner=interrupting_runner,
                sleep_fn=lambda _: None,
                exists_fn=lambda _: False,
            ),
            0,
        )

        def interrupting_sleep(_delay):
            raise KeyboardInterrupt()

        self.assertEqual(
            supervisor.run_supervisor(
                args,
                runner=lambda cmd, cwd, env: supervisor.EXIT_REBOOT,
                sleep_fn=interrupting_sleep,
                exists_fn=lambda _: False,
            ),
            0,
        )

    def test_has_alt_accounts_inspects_config_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_alt = os.path.join(tmp, 'cfg_alt.py')
            with open(cfg_alt, 'w', encoding='utf-8') as f:
                f.write("ACCOUNTS = [{'user_id': 'p1'}, {'user_id': 'alt1', 'mode': 'alt'}]\n")
            self.assertTrue(supervisor._has_alt_accounts(cfg_alt))

            cfg_main_only = os.path.join(tmp, 'cfg_main.py')
            with open(cfg_main_only, 'w', encoding='utf-8') as f:
                f.write("ACCOUNTS = [{'user_id': 'p1', 'mode': 'main'}, {'user_id': 'p2'}]\n")
            self.assertFalse(supervisor._has_alt_accounts(cfg_main_only))

            cfg_empty = os.path.join(tmp, 'cfg_empty.py')
            with open(cfg_empty, 'w', encoding='utf-8') as f:
                f.write("ACCOUNTS = []\n")
            self.assertFalse(supervisor._has_alt_accounts(cfg_empty))

            cfg_broken = os.path.join(tmp, 'cfg_broken.py')
            with open(cfg_broken, 'w', encoding='utf-8') as f:
                f.write("1 / 0\n")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(supervisor._has_alt_accounts(cfg_broken))

            cfg_syntax = os.path.join(tmp, 'cfg_syntax.py')
            with open(cfg_syntax, 'w', encoding='utf-8') as f:
                f.write("ACCOUNTS = [\n")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(supervisor._has_alt_accounts(cfg_syntax))

            self.assertFalse(supervisor._has_alt_accounts(os.path.join(tmp, 'missing.py')))

    def test_alt_requires_alt_main_and_alt_mode_in_config_and_respects_no_alt(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_main = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        # Missing alt_main.py even if config.py has mode=='alt' -> only main launches
        launched = []
        supervisor.run_supervisor(
            supervisor.parse_args([]),
            runner=lambda cmd, cwd, env: (launched.append(os.path.basename(cmd[1])) or 0),
            sleep_fn=lambda _: None,
            clock_fn=lambda: 0.0,
            exists_fn=lambda p: p == config_path,
            has_alt_fn=lambda _: True,
        )
        self.assertEqual(launched, ['main.py'])

        # alt_main.py exists, but config.py has no mode=='alt' -> only main launches
        launched.clear()
        supervisor.run_supervisor(
            supervisor.parse_args([]),
            runner=lambda cmd, cwd, env: (launched.append(os.path.basename(cmd[1])) or 0),
            sleep_fn=lambda _: None,
            clock_fn=lambda: 0.0,
            exists_fn=lambda p: p in (alt_main, config_path),
            has_alt_fn=lambda _: False,
        )
        self.assertEqual(launched, ['main.py'])

        # alt_main.py exists, but config.py missing -> only main launches
        launched.clear()
        supervisor.run_supervisor(
            supervisor.parse_args([]),
            runner=lambda cmd, cwd, env: (launched.append(os.path.basename(cmd[1])) or 0),
            sleep_fn=lambda _: None,
            clock_fn=lambda: 0.0,
            exists_fn=lambda p: p == alt_main,
        )
        self.assertEqual(launched, ['main.py'])

        # Both exist with mode=='alt', but --no-alt -> only main launches
        launched.clear()
        supervisor.run_supervisor(
            supervisor.parse_args(['--no-alt']),
            runner=lambda cmd, cwd, env: (launched.append(os.path.basename(cmd[1])) or 0),
            sleep_fn=lambda _: None,
            clock_fn=lambda: 0.0,
            exists_fn=lambda p: p in (alt_main, config_path),
            has_alt_fn=lambda _: True,
        )
        self.assertEqual(launched, ['main.py'])

    def test_alt_only_launches_only_alt_or_fails_if_missing(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_main = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        # Missing alt_main or no mode=='alt' -> returns 1 without launching anything
        launched = []
        rc = supervisor.run_supervisor(
            supervisor.parse_args(['--alt-only']),
            runner=lambda cmd, cwd, env: (launched.append(cmd) or 0),
            sleep_fn=lambda _: None,
            clock_fn=lambda: 0.0,
            exists_fn=lambda _: False,
        )
        self.assertEqual(rc, 1)
        self.assertEqual(launched, [])

        rc = supervisor.run_supervisor(
            supervisor.parse_args(['--alt-only']),
            runner=lambda cmd, cwd, env: (launched.append(cmd) or 0),
            sleep_fn=lambda _: None,
            clock_fn=lambda: 0.0,
            exists_fn=lambda p: p in (alt_main, config_path),
            has_alt_fn=lambda _: False,
        )
        self.assertEqual(rc, 1)
        self.assertEqual(launched, [])

        # Both ready -> launches only alt_main.py immediately (no -s even if -s passed, no 600s delay)
        now = [0.0]
        rc = supervisor.run_supervisor(
            supervisor.parse_args(['-s', '--alt-only']),
            spawn_fn=lambda cmd, cwd, env: (
                launched.append((list(cmd), cwd, env.get('BOT_SUPERVISED'), now[0]))
                or _FakeProc('alt_main.py', now[0] + 1.0, 0, lambda: now[0])
            ),
            sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
            clock_fn=lambda: now[0],
            exists_fn=lambda p: p in (alt_main, config_path),
            has_alt_fn=lambda _: True,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(launched), 1)
        cmd, cwd, supervised, started_at = launched[0]
        self.assertEqual(cmd, [sys.executable, alt_main])
        self.assertEqual(cwd, repo_root)
        self.assertEqual(supervised, '1')
        self.assertEqual(started_at, 0.0)

    def test_initial_startup_delays_alt_600s_after_main(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        main_script = os.path.join(repo_root, 'main.py')
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        launches = []

        def fake_spawn(cmd, cwd, env):
            script = os.path.basename(cmd[1])
            launches.append((script, list(cmd), now[0]))
            dur = 700.0 if script == 'main.py' else 10.0
            return _FakeProc(script, now[0] + dur, 0, lambda: now[0])

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stdout(buf):
                rc = supervisor.run_supervisor(
                    supervisor.parse_args(['-s']),
                    spawn_fn=fake_spawn,
                    sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
                    clock_fn=lambda: now[0],
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_flag_path=os.path.join(tmp, '.reboot_alt'),
                    alt_next_run_path=os.path.join(tmp, '.next_run'),
                )

        self.assertEqual(rc, 0)
        self.assertEqual(launches, [
            ('main.py', [sys.executable, main_script, '-s'], 0.0),
            ('alt_main.py', [sys.executable, alt_script], 600.0),
        ])
        self.assertIn('[alt] Delaying initial alt_main.py launch by 600s after main starts.', buf.getvalue())

    def test_dual_child_concurrent_independent_lifecycles_and_logging(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        main_script = os.path.join(repo_root, 'main.py')
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        # main:
        #   run 1: runs 0..30s -> crashes 1 (backoff 5s -> relaunches at 35s with -s preserved)
        #   run 2: runs 35..40s -> exits 0 (stops permanently; alt still running!)
        main_schedule = [(30.0, 1), (5.0, 0)]
        # alt:
        #   run 1: runs 0..5s -> crashes 42 (42 is NOT reboot for alt! retry 1/1 in 5s -> relaunches at 10s)
        #   run 2: runs 10..15s -> crashes 43 (43 is NOT reboot for alt! retry 1/1 exhausted -> falls back to .next_run +10s -> relaunches at 25s)
        #   run 3: runs 25..45s -> exits 0 (stops at t=45s, AFTER main already exited at t=40s)
        alt_schedule = [(5.0, 42), (5.0, 43), (20.0, 0)]

        launches = []
        crash_reports = []

        def fake_clock():
            return now[0]

        def fake_sleep(dt):
            now[0] += dt

        with tempfile.TemporaryDirectory() as tmp:
            next_run_path = os.path.join(tmp, '.next_run')

            def fake_spawn(cmd, cwd, env):
                self.assertEqual(cwd, repo_root)
                self.assertEqual(env.get('BOT_SUPERVISED'), '1')
                script = os.path.basename(cmd[1])
                launches.append((script, list(cmd), now[0]))
                if script == 'main.py':
                    dur, code = main_schedule.pop(0)
                else:
                    dur, code = alt_schedule.pop(0)
                    if code == 43:
                        with open(next_run_path, 'w', encoding='utf-8') as f:
                            json.dump({'delay_seconds': 10.0, 'run_at': 1000.0 + now[0] + dur + 10.0}, f)
                return _FakeProc(script, now[0] + dur, code, fake_clock)

            buf = io.StringIO()
            args = supervisor.parse_args(['-s', '--min-backoff', '5', '--max-backoff', '60', '--stable-seconds', '60'])
            with contextlib.redirect_stdout(buf):
                rc = supervisor.run_supervisor(
                    args,
                    spawn_fn=fake_spawn,
                    sleep_fn=fake_sleep,
                    clock_fn=fake_clock,
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_delay=0.0,
                    alt_reboot_flag_path=os.path.join(tmp, '.reboot_alt'),
                    alt_next_run_path=next_run_path,
                    alt_crash_report_fn=lambda sp, rc_code: crash_reports.append((os.path.basename(sp), rc_code)),
                )

        self.assertEqual(rc, 0)
        self.assertEqual(main_schedule, [])
        self.assertEqual(alt_schedule, [])
        self.assertEqual(crash_reports, [('alt_main.py', 42), ('alt_main.py', 43)])

        main_launches = [(cmd, t) for s, cmd, t in launches if s == 'main.py']
        alt_launches = [(cmd, t) for s, cmd, t in launches if s == 'alt_main.py']

        self.assertEqual(len(main_launches), 2)
        self.assertEqual(main_launches[0], ([sys.executable, main_script, '-s'], 0.0))
        self.assertEqual(main_launches[1], ([sys.executable, main_script, '-s'], 35.0))

        self.assertEqual(len(alt_launches), 3)
        self.assertEqual(alt_launches[0], ([sys.executable, alt_script], 0.0))
        self.assertEqual(alt_launches[1], ([sys.executable, alt_script], 10.0))
        self.assertEqual(alt_launches[2], ([sys.executable, alt_script], 25.0))

        output = buf.getvalue()
        self.assertIn('[main]', output)
        self.assertIn('[alt]', output)
        self.assertNotIn('[alt] Reboot', output)

    def test_linked_reboot_42_and_43_stop_alt_and_relaunch_600s_after_main(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        main_script = os.path.join(repo_root, 'main.py')
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        # main:
        #   run 1: 0..610s -> exits 42 (alt started at 600s, stopped at 610s, scheduled for 1211s)
        #   run 2: 611..620s -> exits 43 (-s relaunch at 621s; alt rescheduled for 621 + 600 = 1221s)
        #   run 3: 621..1300s -> exits 0
        main_schedule = [(610.0, supervisor.EXIT_REBOOT), (9.0, supervisor.EXIT_REBOOT_START), (679.0, 0)]
        # alt:
        #   run 1: starts at t=600s -> terminated cleanly at t=610s by linked reboot 42
        #   run 2: relaunches at t=1221s -> exits 0 at t=1230s
        alt_schedule = [(9999.0, 0), (9.0, 0)]

        launches = []
        alt_procs = []

        def fake_spawn(cmd, cwd, env):
            script = os.path.basename(cmd[1])
            launches.append((script, list(cmd), now[0]))
            dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
            proc = _FakeProc(script, now[0] + dur, code, lambda: now[0])
            if script == 'alt_main.py':
                alt_procs.append(proc)
            return proc

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stdout(buf):
                rc = supervisor.run_supervisor(
                    supervisor.parse_args(['-s']),
                    spawn_fn=fake_spawn,
                    sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
                    clock_fn=lambda: now[0],
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_flag_path=os.path.join(tmp, '.reboot_alt'),
                    alt_next_run_path=os.path.join(tmp, '.next_run'),
                )

        self.assertEqual(rc, 0)
        main_launches = [(cmd, t) for s, cmd, t in launches if s == 'main.py']
        alt_launches = [(cmd, t) for s, cmd, t in launches if s == 'alt_main.py']

        self.assertEqual(main_launches, [
            ([sys.executable, main_script, '-s'], 0.0),
            ([sys.executable, main_script], 611.0),
            ([sys.executable, main_script, '-s'], 621.0),
        ])
        self.assertEqual(alt_launches, [
            ([sys.executable, alt_script], 600.0),
            ([sys.executable, alt_script], 1221.0),
        ])
        self.assertTrue(alt_procs[0].terminated)
        self.assertFalse(alt_procs[0].killed)
        self.assertIn('[alt] Linked reboot with main — relaunching in 600s after main starts.', buf.getvalue())

    def test_reboot_alt_flag_restarts_alt_immediately_and_cancels_600s_timer(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        main_script = os.path.join(repo_root, 'main.py')
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        # main:
        #   run 1: 0..10s -> exits 42 (relaunch at 11s; schedules alt for 611s)
        #   run 2: 11..40s -> exits 0
        main_schedule = [(10.0, supervisor.EXIT_REBOOT), (29.0, 0)]
        # alt:
        #   (initial 600s delay is cancelled at t=5s by .reboot_alt -> launches at t=6s with --share-location)
        #   run 1: 6.. -> terminated at t=10s by linked reboot 42 (scheduled for 611s)
        #   run 2: 21..26s -> launched early at t=21s with --share-location when .reboot_alt cancels linked 600s timer -> crashes 1 at t=26s
        #   run 3: 31..35s -> crash-restarted at t=31s WITHOUT --share-location -> exits 0 at t=35s
        alt_schedule = [(9999.0, 0), (5.0, 1), (4.0, 0)]

        launches = []
        main_procs = []
        alt_procs = []

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            created_at_5 = [False]
            created_at_20 = [False]

            def fake_sleep(dt):
                now[0] += dt
                if now[0] >= 5.0 and not created_at_5[0]:
                    created_at_5[0] = True
                    with open(flag_path, 'w', encoding='utf-8') as f:
                        f.write('1')
                if now[0] >= 20.0 and not created_at_20[0]:
                    created_at_20[0] = True
                    with open(flag_path, 'w', encoding='utf-8') as f:
                        f.write('1')

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, list(cmd), now[0]))
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                proc = _FakeProc(script, now[0] + dur, code, lambda: now[0])
                (main_procs if script == 'main.py' else alt_procs).append(proc)
                return proc

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['-s']),
                spawn_fn=fake_spawn,
                sleep_fn=fake_sleep,
                clock_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_flag_path=flag_path,
            )

            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(flag_path))

        main_launches = [(cmd, t) for s, cmd, t in launches if s == 'main.py']
        alt_launches = [(cmd, t) for s, cmd, t in launches if s == 'alt_main.py']
        self.assertEqual(main_launches, [
            ([sys.executable, main_script, '-s'], 0.0),
            ([sys.executable, main_script], 11.0),
        ])
        self.assertEqual(alt_launches, [
            ([sys.executable, alt_script, '--share-location'], 6.0),
            ([sys.executable, alt_script, '--share-location'], 21.0),
            ([sys.executable, alt_script], 31.0),
        ])
        # main was never terminated by .reboot_alt
        self.assertFalse(main_procs[0].terminated)
        self.assertFalse(main_procs[1].terminated)
        # alt run 1 (launched after .reboot_alt cancelled initial 600s wait) was stopped at t=10s by linked reboot
        self.assertTrue(alt_procs[0].terminated)

    def test_linked_reboot_clears_pending_share_location_flag(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        # main exits 42 on the same poll iteration where .reboot_alt was consumed (superseding settle)
        main_schedule = [(2.0, supervisor.EXIT_REBOOT), (20.0, 0)]
        alt_schedule = [(2.0, 0)]
        launches = []

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            created = [False]

            def fake_sleep(dt):
                now[0] += dt
                # Create .reboot_alt right as main hits t=2.0 (same poll tick: step 0 queues --share-location, step 2 main exits 42)
                if now[0] >= 2.0 and not created[0]:
                    created[0] = True
                    with open(flag_path, 'w', encoding='utf-8') as f:
                        f.write('1')

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, list(cmd), now[0]))
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['-s']),
                spawn_fn=fake_spawn,
                sleep_fn=fake_sleep,
                clock_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_delay=5.0,
                alt_reboot_flag_path=flag_path,
            )

            self.assertEqual(rc, 0)

        alt_launches = [(cmd, t) for s, cmd, t in launches if s == 'alt_main.py']
        self.assertEqual(alt_launches, [
            ([sys.executable, alt_script], 8.0),
        ])

    def test_alt_reschedule_44_uses_next_run_json_even_with_no_crash_restart(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        # alt:
        #   run 1 (0..10s): exits 44 with .next_run delay_seconds=7200 -> relaunches at 7210s
        #   run 2 (7210..7220s): exits 0
        alt_schedule = [(10.0, supervisor.EXIT_ALT_RESCHEDULE), (10.0, 0)]
        main_schedule = [(7230.0, 0)]
        launches = []

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            wrote_next = [False]

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, list(cmd), now[0]))
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            def fake_sleep(dt):
                now[0] += dt
                if now[0] >= 10.0 and not wrote_next[0]:
                    wrote_next[0] = True
                    with open(next_run_path, 'w', encoding='utf-8') as f:
                        json.dump({'delay_seconds': 7200.0, 'run_at': 123456.0}, f)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = supervisor.run_supervisor(
                    supervisor.parse_args(['--no-crash-restart']),
                    spawn_fn=fake_spawn,
                    sleep_fn=fake_sleep,
                    clock_fn=lambda: now[0],
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_delay=0.0,
                    alt_reboot_flag_path=flag_path,
                    alt_next_run_path=next_run_path,
                )

            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(next_run_path))

        alt_launches = [(cmd, t) for s, cmd, t in launches if s == 'alt_main.py']
        self.assertEqual(alt_launches, [
            ([sys.executable, alt_script], 0.0),
            ([sys.executable, alt_script], 7210.0),
        ])
        self.assertIn('completed cycle (code=44', buf.getvalue())
        self.assertIn('7200s (2h 0m)', buf.getvalue())

    def test_reboot_alt_cancels_scheduled_44_wait_and_passes_share_location(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        # alt exits 44 at t=5s with delay_seconds=7200 -> scheduled for t=7205s
        # .reboot_alt arrives at t=20s -> cancels 7200s wait, deletes .next_run if present, launches at t=21s with --share-location
        alt_schedule = [(5.0, supervisor.EXIT_ALT_RESCHEDULE), (5.0, 0)]
        main_schedule = [(30.0, 0)]
        launches = []

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            wrote_next = [False]
            wrote_reboot = [False]

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, list(cmd), now[0]))
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            def fake_sleep(dt):
                now[0] += dt
                if now[0] >= 5.0 and not wrote_next[0]:
                    wrote_next[0] = True
                    with open(next_run_path, 'w', encoding='utf-8') as f:
                        json.dump({'delay_seconds': 7200.0, 'run_at': 123456.0}, f)
                if now[0] >= 20.0 and not wrote_reboot[0]:
                    wrote_reboot[0] = True
                    with open(flag_path, 'w', encoding='utf-8') as f:
                        f.write('1')

            rc = supervisor.run_supervisor(
                supervisor.parse_args([]),
                spawn_fn=fake_spawn,
                sleep_fn=fake_sleep,
                clock_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_delay=0.0,
                alt_reboot_flag_path=flag_path,
                alt_next_run_path=next_run_path,
            )

            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(flag_path))
            self.assertFalse(os.path.exists(next_run_path))

        alt_launches = [(cmd, t) for s, cmd, t in launches if s == 'alt_main.py']
        self.assertEqual(alt_launches, [
            ([sys.executable, alt_script], 0.0),
            ([sys.executable, alt_script, '--share-location'], 21.0),
        ])

    def test_alt_reschedule_44_missing_or_corrupt_next_run_falls_back_to_min_backoff(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        # run 1 (0..5s): exits 44 with MISSING .next_run -> fallback min_backoff=7s -> relaunches at 12s
        # run 2 (12..17s): exits 44 with CORRUPT .next_run -> fallback min_backoff=7s -> relaunches at 24s
        # run 3 (24..28s): exits 0
        alt_schedule = [
            (5.0, supervisor.EXIT_ALT_RESCHEDULE),
            (5.0, supervisor.EXIT_ALT_RESCHEDULE),
            (4.0, 0),
        ]
        main_schedule = [(30.0, 0)]
        launches = []

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            wrote_corrupt = [False]

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, list(cmd), now[0]))
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            def fake_sleep(dt):
                now[0] += dt
                if now[0] >= 17.0 and not wrote_corrupt[0]:
                    wrote_corrupt[0] = True
                    with open(next_run_path, 'w', encoding='utf-8') as f:
                        f.write('{not valid json')

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = supervisor.run_supervisor(
                    supervisor.parse_args(['--min-backoff', '7']),
                    spawn_fn=fake_spawn,
                    sleep_fn=fake_sleep,
                    clock_fn=lambda: now[0],
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_delay=0.0,
                    alt_reboot_flag_path=flag_path,
                    alt_next_run_path=next_run_path,
                )

            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(next_run_path))

        alt_launches = [(cmd, t) for s, cmd, t in launches if s == 'alt_main.py']
        self.assertEqual(alt_launches, [
            ([sys.executable, alt_script], 0.0),
            ([sys.executable, alt_script], 12.0),
            ([sys.executable, alt_script], 24.0),
        ])
        self.assertIn('Could not parse .next_run', buf.getvalue())

    def test_stale_next_run_cleaned_at_startup_and_main_treats_44_as_crash(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            with open(next_run_path, 'w', encoding='utf-8') as f:
                json.dump({'delay_seconds': 9999.0}, f)

            now = [0.0]
            # main exiting 44 is treated as normal crash (not reschedule)
            main_schedule = [(2.0, supervisor.EXIT_ALT_RESCHEDULE), (2.0, 0)]
            alt_schedule = [(10.0, 0)]
            launches = []

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, now[0]))
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['--min-backoff', '5']),
                spawn_fn=fake_spawn,
                sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
                clock_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_delay=0.0,
                alt_reboot_flag_path=flag_path,
                alt_next_run_path=next_run_path,
            )

            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(next_run_path))
            main_launches = [t for s, t in launches if s == 'main.py']
            self.assertEqual(main_launches, [0.0, 7.0])

    def test_stale_reboot_alt_flag_cleaned_at_startup_and_ignored_without_alt(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        # 1. Stale flag present before startup -> removed immediately without restarting alt
        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            with open(flag_path, 'w', encoding='utf-8') as f:
                f.write('stale')

            now = [0.0]
            launches = []

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append(script)
                return _FakeProc(script, now[0] + 2.0, 0, lambda: now[0])

            rc = supervisor.run_supervisor(
                supervisor.parse_args([]),
                spawn_fn=fake_spawn,
                sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
                clock_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_delay=0.0,
                alt_reboot_flag_path=flag_path,
            )

            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(flag_path))
            self.assertEqual(launches.count('main.py'), 1)
            self.assertEqual(launches.count('alt_main.py'), 1)

        # 2. Trigger appears while --no-alt is set -> removed and ignored, main untouched
        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            now = [0.0]
            launches = []
            created = [False]

            def fake_sleep(dt):
                now[0] += dt
                if now[0] >= 1.0 and not created[0]:
                    created[0] = True
                    with open(flag_path, 'w', encoding='utf-8') as f:
                        f.write('1')

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append(script)
                return _FakeProc(script, now[0] + 4.0, 0, lambda: now[0])

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['--no-alt']),
                spawn_fn=fake_spawn,
                sleep_fn=fake_sleep,
                clock_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_flag_path=flag_path,
            )

            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(flag_path))
            self.assertEqual(launches, ['main.py'])

    def test_dual_child_alt_exits_zero_while_main_continues(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        main_schedule = [(10.0, 0)]
        alt_schedule = [(2.0, 0)]
        launches = []

        def fake_spawn(cmd, cwd, env):
            script = os.path.basename(cmd[1])
            launches.append(script)
            dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
            return _FakeProc(script, now[0] + dur, code, lambda: now[0])

        rc = supervisor.run_supervisor(
            supervisor.parse_args([]),
            spawn_fn=fake_spawn,
            sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
            clock_fn=lambda: now[0],
            exists_fn=lambda p: p in (alt_script, config_path),
            has_alt_fn=lambda _: True,
            poll_interval=1.0,
            alt_reboot_delay=0.0,
        )

        self.assertEqual(rc, 0)
        self.assertEqual(launches.count('main.py'), 1)
        self.assertEqual(launches.count('alt_main.py'), 1)
        self.assertGreaterEqual(now[0], 10.0)

    def test_dual_child_no_crash_restart_keeps_other_child_running(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        main_schedule = [(6.0, 0)]
        alt_schedule = [(2.0, 3)]
        launches = []

        def fake_spawn(cmd, cwd, env):
            script = os.path.basename(cmd[1])
            launches.append(script)
            dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
            return _FakeProc(script, now[0] + dur, code, lambda: now[0])

        rc = supervisor.run_supervisor(
            supervisor.parse_args(['--no-crash-restart']),
            spawn_fn=fake_spawn,
            sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
            clock_fn=lambda: now[0],
            exists_fn=lambda p: p in (alt_script, config_path),
            has_alt_fn=lambda _: True,
            poll_interval=1.0,
            alt_reboot_delay=0.0,
        )

        self.assertEqual(rc, 3)
        self.assertEqual(launches.count('main.py'), 1)
        self.assertEqual(launches.count('alt_main.py'), 1)
        self.assertGreaterEqual(now[0], 6.0)

    def test_dual_child_keyboard_interrupt_terminates_both_children(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        procs = {}

        def fake_spawn(cmd, cwd, env):
            script = os.path.basename(cmd[1])
            if script == 'main.py':
                # main exits cleanly on wait
                proc = _FakeProc(script, None, 0, lambda: now[0], wait_outcomes=[0])
            else:
                # alt ignores wait timeout -> terminate() -> still ignores -> kill()
                proc = _FakeProc(
                    script,
                    None,
                    None,
                    lambda: now[0],
                    wait_outcomes=[
                        subprocess.TimeoutExpired('alt_main.py', 10),
                        subprocess.TimeoutExpired('alt_main.py', 5),
                        -9,
                    ],
                )
            procs[script] = proc
            return proc

        def interrupting_sleep(_dt):
            raise KeyboardInterrupt()

        rc = supervisor.run_supervisor(
            supervisor.parse_args([]),
            spawn_fn=fake_spawn,
            sleep_fn=interrupting_sleep,
            clock_fn=lambda: now[0],
            exists_fn=lambda p: p in (alt_script, config_path),
            has_alt_fn=lambda _: True,
            alt_reboot_delay=0.0,
        )

        self.assertEqual(rc, 0)
        self.assertIn('main.py', procs)
        self.assertIn('alt_main.py', procs)
        self.assertFalse(procs['main.py'].terminated)
        self.assertFalse(procs['main.py'].killed)
        self.assertTrue(procs['alt_main.py'].terminated)
        self.assertTrue(procs['alt_main.py'].killed)

    def test_alt_schedule_queue_picks_nearest_and_pops_on_launch(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [1000.0]
        # alt (anchor-based 15m = 900s window, matching 0:01 / 0:13 / 0:26 example):
        #   run 1 (1000..1010): exits 44 writing 3 raw slots [1060, 1780 (+12m), 2560 (+25m)]
        #     - anchor=1060: 1780 - 1060 = 720s < 900s -> merged to 1780.0
        #     - 2560 - 1060 = 1500s >= 900s -> NOT chained, stays for next launch!
        #   run 2 launches at 1780.0 -> supervisor pops [1060, 1780], leaving [2560.0]
        #   run 2 (1780..1790): exits 44 WITHOUT rewriting .next_run -> supervisor schedules 2560.0
        #   run 3 launches at 2560.0 -> supervisor pops 2560.0, removes empty .next_run, exits 0
        alt_schedule = [
            (10.0, supervisor.EXIT_ALT_RESCHEDULE),
            (10.0, supervisor.EXIT_ALT_RESCHEDULE),
            (10.0, 0),
        ]
        main_schedule = [(2650.0, 0)]
        launches = []
        remaining_on_launch = []

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            run_count = [0]

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, now[0]))
                if script == 'alt_main.py':
                    run_count[0] += 1
                    if os.path.isfile(next_run_path):
                        with open(next_run_path, 'r', encoding='utf-8') as f:
                            remaining_on_launch.append(json.load(f).get('scheduled_runs'))
                    else:
                        remaining_on_launch.append(None)
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            def fake_sleep(dt):
                now[0] += dt
                # Simulate alt_main.py writing 3 raw squad timestamps right before run 1 exits
                if run_count[0] == 1 and now[0] >= 1010.0 and not os.path.isfile(next_run_path):
                    with open(next_run_path, 'w', encoding='utf-8') as f:
                        json.dump(
                            {
                                'delay_seconds': 770.0,
                                'run_at': 1780.0,
                                'merge_gap_seconds': 900.0,
                                'scheduled_runs': [1060.0, 1780.0, 2560.0],
                            },
                            f,
                        )

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['--min-backoff', '5']),
                spawn_fn=fake_spawn,
                sleep_fn=fake_sleep,
                clock_fn=lambda: now[0],
                now_epoch_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_delay=0.0,
                alt_reboot_flag_path=flag_path,
                alt_next_run_path=next_run_path,
            )

            self.assertEqual(rc, 0)
            alt_launches = [t for s, t in launches if s == 'alt_main.py']
            self.assertEqual(alt_launches, [1000.0, 1780.0, 2560.0])
            # On launch 1: no file; on launch 2: [1060, 1780] popped leaving [2560]; on launch 3: file removed
            self.assertEqual(remaining_on_launch, [None, [2560.0], None])
            self.assertFalse(os.path.exists(next_run_path))

    def test_supervisor_startup_and_reboot_alt_prune_expired_but_keep_future_slots(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            # Pre-populate .next_run before supervisor startup with 2 expired and 2 future slots
            with open(next_run_path, 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'delay_seconds': 0.0,
                        'run_at': 500.0,
                        'scheduled_runs': [500.0, 900.0, 1500.0, 2500.0],
                    },
                    f,
                )

            now = [1000.0]
            alt_schedule = [(5.0, supervisor.EXIT_ALT_RESCHEDULE), (5.0, 0)]
            main_schedule = [(1600.0, 0)]
            seen_on_launch = []
            wrote_reboot = [False]

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                if script == 'alt_main.py':
                    if os.path.isfile(next_run_path):
                        with open(next_run_path, 'r', encoding='utf-8') as f:
                            seen_on_launch.append(json.load(f).get('scheduled_runs'))
                    else:
                        seen_on_launch.append(None)
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            def fake_sleep(dt):
                now[0] += dt
                # At t=1550 (after 1500 has expired), trigger /reboot alt while waiting
                if not wrote_reboot[0] and now[0] >= 1550.0:
                    wrote_reboot[0] = True
                    # Rewrite with an expired slot (1520) and a future slot (2500)
                    with open(next_run_path, 'w', encoding='utf-8') as f:
                        json.dump(
                            {
                                'delay_seconds': 0.0,
                                'run_at': 1520.0,
                                'scheduled_runs': [1520.0, 2500.0],
                            },
                            f,
                        )
                    with open(flag_path, 'w', encoding='utf-8') as f:
                        f.write('reboot')

            # Use alt_reboot_delay=0 so launch 1 happens right at startup (t=1000);
            # run 1 exits 44 at t=1005 and schedules for 1500 (delay 495);
            # wait until t=1550 won't happen unless slot > 1550, so let's keep slot 1 at 1600
            with open(next_run_path, 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'delay_seconds': 0.0,
                        'run_at': 500.0,
                        'scheduled_runs': [500.0, 900.0, 1600.0, 2500.0],
                    },
                    f,
                )

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['--min-backoff', '5']),
                spawn_fn=fake_spawn,
                sleep_fn=fake_sleep,
                clock_fn=lambda: now[0],
                now_epoch_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_delay=0.0,
                alt_reboot_flag_path=flag_path,
                alt_next_run_path=next_run_path,
            )

            self.assertEqual(rc, 0)
            # Startup pruned [500, 900] -> kept [1600, 2500];
            # /reboot alt at t=1550 pruned [1520] -> kept [2500]
            self.assertEqual(seen_on_launch, [[1600.0, 2500.0], [2500.0]])

    def test_join_dget_trigger_launches_alt_with_join_alliance_arg_once(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        main_script = os.path.join(repo_root, 'main.py')
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        now = [0.0]
        main_schedule = [(30.0, 0)]
        # alt: run 1 launched at t=6s with --join-alliance DGET -> crashes 1 at t=10s;
        #      run 2 crash-restarted at t=15s WITHOUT --join-alliance -> exits 0 at t=20s
        alt_schedule = [(4.0, 1), (5.0, 0)]
        launches = []

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            created = [False]

            def fake_sleep(dt):
                now[0] += dt
                if now[0] >= 5.0 and not created[0]:
                    created[0] = True
                    with open(flag_path, 'w', encoding='utf-8') as f:
                        f.write('join_dget\n')

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, list(cmd), now[0]))
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['-s', '--min-backoff', '5']),
                spawn_fn=fake_spawn,
                sleep_fn=fake_sleep,
                clock_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_flag_path=flag_path,
            )

            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(flag_path))

        alt_launches = [(cmd, t) for s, cmd, t in launches if s == 'alt_main.py']
        self.assertEqual(alt_launches, [
            ([sys.executable, alt_script, '--join-alliance', 'DGET'], 6.0),
            ([sys.executable, alt_script], 15.0),
        ])

    def test_initial_startup_merges_600s_delay_with_nearby_next_run_slots(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            # Startup at t=1000, base alt_delay=600 -> base_ts=1600, merge_gap=900 -> window [1600, 2500).
            # Slots: 1200 (< base_ts), 1720 & 2100 (inside window -> merge to 2100), 5000 (outside window -> keep).
            with open(next_run_path, 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'delay_seconds': 200.0,
                        'run_at': 1200.0,
                        'merge_gap_seconds': 900.0,
                        'scheduled_runs': [1200.0, 1720.0, 2100.0, 5000.0],
                    },
                    f,
                )

            now = [1000.0]
            launches = []
            remaining_on_launch = []

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, now[0]))
                if script == 'alt_main.py':
                    with open(next_run_path, 'r', encoding='utf-8') as f:
                        remaining_on_launch.append(json.load(f).get('scheduled_runs'))
                    return _FakeProc(script, now[0] + 10.0, 0, lambda: now[0])
                return _FakeProc(script, now[0] + 1200.0, 0, lambda: now[0])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = supervisor.run_supervisor(
                    supervisor.parse_args(['-s']),
                    spawn_fn=fake_spawn,
                    sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
                    clock_fn=lambda: now[0],
                    now_epoch_fn=lambda: now[0],
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_delay=600.0,
                    alt_reboot_flag_path=flag_path,
                    alt_next_run_path=next_run_path,
                )

            self.assertEqual(rc, 0)
            alt_launches = [t for s, t in launches if s == 'alt_main.py']
            self.assertEqual(alt_launches, [2100.0])
            # On launch at t=2100, supervisor popped 1200/1720/2100 and left [5000.0] intact.
            self.assertEqual(remaining_on_launch, [[5000.0]])
            self.assertIn('merged with nearby .next_run slot', buf.getvalue())

    def test_initial_startup_keeps_600s_delay_when_next_run_outside_merge_window(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            # Startup at t=1000, base_ts=1600, merge_gap=900 -> boundary 2500.0 is NOT inside [1600, 2500).
            with open(next_run_path, 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'delay_seconds': 1500.0,
                        'run_at': 2500.0,
                        'merge_gap_seconds': 900.0,
                        'scheduled_runs': [2500.0, 6000.0],
                    },
                    f,
                )

            now = [1000.0]
            launches = []
            remaining_on_launch = []

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, now[0]))
                if script == 'alt_main.py':
                    with open(next_run_path, 'r', encoding='utf-8') as f:
                        remaining_on_launch.append(json.load(f).get('scheduled_runs'))
                    return _FakeProc(script, now[0] + 10.0, 0, lambda: now[0])
                return _FakeProc(script, now[0] + 700.0, 0, lambda: now[0])

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['-s']),
                spawn_fn=fake_spawn,
                sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
                clock_fn=lambda: now[0],
                now_epoch_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_delay=600.0,
                alt_reboot_flag_path=flag_path,
                alt_next_run_path=next_run_path,
            )

            self.assertEqual(rc, 0)
            alt_launches = [t for s, t in launches if s == 'alt_main.py']
            self.assertEqual(alt_launches, [1600.0])
            # Far slots were not popped on the unmerged 600s startup launch.
            self.assertEqual(remaining_on_launch, [[2500.0, 6000.0]])

    def test_linked_reboot_merges_600s_delay_with_nearby_next_run_slot(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            now = [1000.0]
            # main runs 1000..1010 -> exits 43 (linked reboot at t=1010: base_wait=601 -> base_ts=1611)
            # At t=1005, .next_run has [1900.0, 5000.0]; 1900 - 1611 = 289 < 900 -> merge to 1900.0!
            main_schedule = [(10.0, supervisor.EXIT_REBOOT_START), (1000.0, 0)]
            alt_schedule = [(10.0, 0)]
            launches = []
            remaining_on_launch = []
            wrote_next_run = [False]

            def fake_sleep(dt):
                now[0] += dt
                if not wrote_next_run[0] and now[0] >= 1005.0:
                    wrote_next_run[0] = True
                    with open(next_run_path, 'w', encoding='utf-8') as f:
                        json.dump(
                            {
                                'delay_seconds': 895.0,
                                'run_at': 1900.0,
                                'merge_gap_seconds': 900.0,
                                'scheduled_runs': [1900.0, 5000.0],
                            },
                            f,
                        )

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, now[0]))
                if script == 'alt_main.py':
                    with open(next_run_path, 'r', encoding='utf-8') as f:
                        remaining_on_launch.append(json.load(f).get('scheduled_runs'))
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = supervisor.run_supervisor(
                    supervisor.parse_args(['-s']),
                    spawn_fn=fake_spawn,
                    sleep_fn=fake_sleep,
                    clock_fn=lambda: now[0],
                    now_epoch_fn=lambda: now[0],
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_delay=600.0,
                    alt_reboot_flag_path=flag_path,
                    alt_next_run_path=next_run_path,
                )

            self.assertEqual(rc, 0)
            alt_launches = [t for s, t in launches if s == 'alt_main.py']
            self.assertEqual(alt_launches, [1900.0])
            self.assertEqual(remaining_on_launch, [[5000.0]])
            self.assertIn('Linked reboot with main — relaunching in 890s', buf.getvalue())
            self.assertIn('merged with nearby .next_run slot', buf.getvalue())

    def test_alt_exit_45_retries_once_then_falls_back_to_next_run_and_resets(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            now = [1000.0]

            # Sequence of alt runs:
            # 1) t=1000..1010 -> exit 45 (error #1) -> retry 1/1 in 5s at t=1015
            # 2) t=1015..1025 -> exit 45 (retry exhausted) -> fallback to .next_run (+300s -> t=1325)
            # 3) t=1325..1335 -> exit 45 (fresh budget!) -> retry 1/1 in 5s at t=1340
            # 4) t=1340..1350 -> exit 44 (success, resets retry budget) -> next_run (+200s -> t=1550)
            # 5) t=1550..1560 -> exit 0 (clean stop)
            alt_schedule = [
                (10.0, supervisor.EXIT_ALT_ERROR_RETRY, 300.0),
                (10.0, supervisor.EXIT_ALT_ERROR_RETRY, 300.0),
                (10.0, supervisor.EXIT_ALT_ERROR_RETRY, 400.0),
                (10.0, supervisor.EXIT_ALT_RESCHEDULE, 200.0),
                (10.0, 0, None),
            ]
            launches = []

            def fake_sleep(dt):
                now[0] += dt

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append(now[0])
                dur, code, next_delay = alt_schedule.pop(0)
                if next_delay is not None:
                    finish_ep = now[0] + dur
                    with open(next_run_path, 'w', encoding='utf-8') as f:
                        json.dump(
                            {
                                'delay_seconds': next_delay,
                                'run_at': finish_ep + next_delay,
                                'scheduled_runs': [finish_ep + next_delay],
                            },
                            f,
                        )
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = supervisor.run_supervisor(
                    supervisor.parse_args(['--alt-only']),
                    spawn_fn=fake_spawn,
                    sleep_fn=fake_sleep,
                    clock_fn=lambda: now[0],
                    now_epoch_fn=lambda: now[0],
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_flag_path=flag_path,
                    alt_next_run_path=next_run_path,
                    alt_error_retry_delay=5.0,
                )

            self.assertEqual(rc, 0)
            self.assertEqual(launches, [1000.0, 1015.0, 1325.0, 1340.0, 1550.0])
            out = buf.getvalue()
            self.assertIn('retrying (1/1) in 5.0s', out)
            self.assertIn('retry 1/1 exhausted', out)

    def test_alt_unexpected_crash_takes_screenshot_retries_once_then_falls_back_to_interval(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            now = [1000.0]

            # Sequence of alt runs (no .next_run written because process crashed hard!):
            # 1) t=1000..1010 -> crash code 139 -> crash report + retry 1/1 in 5s at t=1015
            # 2) t=1015..1025 -> crash code 139 -> crash report + retry 1/1 exhausted ->
            #    fallback to configured interval (NOT 5s min_backoff!)
            # 3) t=1025 + fallback -> clean exit 0
            alt_schedule = [
                (10.0, 139),
                (10.0, 139),
                (10.0, 0),
            ]
            launches = []
            crash_reports = []
            expected_fallback = supervisor._load_alt_interval_seconds(config_path)

            def fake_spawn(cmd, cwd, env):
                launches.append(now[0])
                dur, code = alt_schedule.pop(0)
                return _FakeProc('alt_main.py', now[0] + dur, code, lambda: now[0])

            def fake_sleep(dt):
                now[0] += dt

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = supervisor.run_supervisor(
                    supervisor.parse_args(['--alt-only']),
                    spawn_fn=fake_spawn,
                    sleep_fn=fake_sleep,
                    clock_fn=lambda: now[0],
                    now_epoch_fn=lambda: now[0],
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_flag_path=flag_path,
                    alt_next_run_path=next_run_path,
                    alt_error_retry_delay=5.0,
                    alt_crash_report_fn=lambda sp, c: crash_reports.append((os.path.basename(sp), c)),
                )

            self.assertEqual(rc, 0)
            self.assertEqual(
                launches,
                [1000.0, 1015.0, 1025.0 + expected_fallback],
            )
            self.assertEqual(crash_reports, [('alt_main.py', 139), ('alt_main.py', 139)])
            out = buf.getvalue()
            self.assertIn('crashed (code=139', out)
            self.assertIn('retrying (1/1) in 5.0s', out)
            self.assertIn('crashed again (code=139', out)
            self.assertIn('retry 1/1 exhausted', out)

    def test_pinned_anchor_blocks_forward_merge_and_preserves_later_entry(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        # 10:50 [VS, pin=True] + 10:58 [Gather, pin=False] (8m apart < 15m merge gap)
        t_vs = 1600.0      # e.g. 10:50 (+10m from t=1000)
        t_gather = 2080.0  # e.g. 10:58 (+8m after VS)
        chosen, count = supervisor._select_merged_next_run(
            [
                {'ts': t_vs, 'reason': 'VS sat_weekly', 'pin': True},
                {'ts': t_gather, 'reason': 'Gather', 'pin': False},
            ],
            merge_gap_seconds=900.0,
        )
        self.assertEqual((chosen, count), (t_vs, 1))

        now = [1000.0]
        alt_schedule = [
            (10.0, supervisor.EXIT_ALT_RESCHEDULE),
            (10.0, supervisor.EXIT_ALT_RESCHEDULE),
            (10.0, 0),
        ]
        main_schedule = [(2300.0, 0)]
        launches = []
        seen_entries_on_launch = []

        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            run_count = [0]

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, now[0]))
                if script == 'alt_main.py':
                    run_count[0] += 1
                    if os.path.isfile(next_run_path):
                        with open(next_run_path, 'r', encoding='utf-8') as f:
                            seen_entries_on_launch.append(json.load(f).get('scheduled_entries'))
                    else:
                        seen_entries_on_launch.append(None)
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            def fake_sleep(dt):
                now[0] += dt
                if run_count[0] == 1 and now[0] >= 1010.0 and not os.path.isfile(next_run_path):
                    with open(next_run_path, 'w', encoding='utf-8') as f:
                        json.dump(
                            {
                                'delay_seconds': t_vs - now[0],
                                'run_at': t_vs,
                                'merge_gap_seconds': 900.0,
                                'scheduled_runs': [t_vs, t_gather],
                                'scheduled_entries': [
                                    {'ts': t_vs, 'reason': 'VS sat_weekly', 'pin': True},
                                    {'ts': t_gather, 'reason': 'Gather', 'pin': False},
                                ],
                            },
                            f,
                        )

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['--min-backoff', '5']),
                spawn_fn=fake_spawn,
                sleep_fn=fake_sleep,
                clock_fn=lambda: now[0],
                now_epoch_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_delay=0.0,
                alt_reboot_flag_path=flag_path,
                alt_next_run_path=next_run_path,
            )

            self.assertEqual(rc, 0)
            alt_launches = [t for s, t in launches if s == 'alt_main.py']
            self.assertEqual(alt_launches, [1000.0, t_vs, t_gather])
            self.assertEqual(
                seen_entries_on_launch,
                [
                    None,
                    [{'ts': t_gather, 'reason': 'Gather', 'pin': False}],
                    None,
                ],
            )
            self.assertFalse(os.path.exists(next_run_path))

    def test_unpinned_entry_merges_forward_into_pinned_and_stops_at_pin(self):
        # Case A: 10:42 [Gather, pin=False] + 10:50 [VS, pin=True] -> merges forward to 10:50
        t_42 = 1120.0
        t_50 = 1600.0
        t_54 = 1840.0
        chosen_a, count_a = supervisor._select_merged_next_run(
            [
                {'ts': t_42, 'reason': 'Gather', 'pin': False},
                {'ts': t_50, 'reason': 'VS sat_weekly', 'pin': True},
            ],
            merge_gap_seconds=900.0,
        )
        self.assertEqual((chosen_a, count_a), (t_50, 2))

        # Case B: 10:42 [Gather] + 10:50 [VS, pin=True] + 10:54 [Gather] -> stops at 10:50, keeping 10:54
        chosen_b, count_b = supervisor._select_merged_next_run(
            [
                {'ts': t_42, 'reason': 'Gather', 'pin': False},
                {'ts': t_50, 'reason': 'VS sat_weekly', 'pin': True},
                {'ts': t_54, 'reason': 'Gather', 'pin': False},
            ],
            merge_gap_seconds=900.0,
        )
        self.assertEqual((chosen_b, count_b), (t_50, 2))

        with tempfile.TemporaryDirectory() as tmp:
            next_run_path = os.path.join(tmp, '.next_run')
            supervisor._write_schedule_queue(
                next_run_path,
                [
                    {'ts': t_42, 'reason': 'Gather', 'pin': False},
                    {'ts': t_50, 'reason': 'VS sat_weekly', 'pin': True},
                    {'ts': t_54, 'reason': 'Gather', 'pin': False},
                ],
                now_epoch=1000.0,
                merge_gap_seconds=900.0,
            )
            delay, next_ts, qlen = supervisor._peek_next_run_schedule(
                next_run_path,
                now_epoch_fn=lambda: 1000.0,
            )
            self.assertEqual((delay, next_ts, qlen), (600.0, t_50, 3))

            remaining_count = supervisor._pop_scheduled_run(
                next_run_path,
                target_run_at=next_ts,
                now_epoch_fn=lambda: t_50,
            )
            self.assertEqual(remaining_count, 1)
            with open(next_run_path, 'r', encoding='utf-8') as f:
                saved = json.load(f)
            self.assertEqual(saved['scheduled_runs'], [t_54])
            self.assertEqual(
                saved['scheduled_entries'],
                [{'ts': t_54, 'reason': 'Gather', 'pin': False}],
            )

    def test_resolve_alt_reboot_wait_stops_at_pinned_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            next_run_path = os.path.join(tmp, '.next_run')
            now_ep = 1000.0
            base_delay = 600.0  # base_ts = 1600.0; window [1600.0, 2500.0)
            t_early_gather = 1720.0
            t_pinned_vs = 1900.0
            t_later_gather = 2200.0

            # Unpinned preceding pinned + unpinned after pinned -> stops at earliest pinned (1900.0)
            supervisor._write_schedule_queue(
                next_run_path,
                [
                    {'ts': t_early_gather, 'reason': 'Gather', 'pin': False},
                    {'ts': t_pinned_vs, 'reason': 'VS sun_close', 'pin': True},
                    {'ts': t_later_gather, 'reason': 'Gather', 'pin': False},
                ],
                now_epoch=now_ep,
                merge_gap_seconds=900.0,
            )
            eff_delay, merged_ts = supervisor._resolve_alt_reboot_wait(
                base_delay,
                next_run_path,
                now_epoch_fn=lambda: now_ep,
                merge_gap_seconds=900.0,
            )
            self.assertEqual(merged_ts, t_pinned_vs)
            self.assertEqual(eff_delay, t_pinned_vs - now_ep)

            # Pinned first in window + unpinned later in window -> stops at pinned (1900.0)
            supervisor._write_schedule_queue(
                next_run_path,
                [
                    {'ts': t_pinned_vs, 'reason': 'VS sun_close', 'pin': True},
                    {'ts': t_later_gather, 'reason': 'Gather', 'pin': False},
                ],
                now_epoch=now_ep,
                merge_gap_seconds=900.0,
            )
            eff_delay_2, merged_ts_2 = supervisor._resolve_alt_reboot_wait(
                base_delay,
                next_run_path,
                now_epoch_fn=lambda: now_ep,
                merge_gap_seconds=900.0,
            )
            self.assertEqual(merged_ts_2, t_pinned_vs)
            self.assertEqual(eff_delay_2, t_pinned_vs - now_ep)

    def test_pop_and_prune_preserve_scheduled_entries_and_legacy_runs_still_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            next_run_path = os.path.join(tmp, '.next_run')
            entries = [
                {'ts': 900.0, 'reason': 'Expired Gather', 'pin': False},
                {'ts': 1200.0, 'reason': 'VS daily', 'pin': True},
                {'ts': 1500.0, 'reason': 'Gather', 'pin': False},
            ]
            with open(next_run_path, 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'delay_seconds': 0.0,
                        'run_at': 900.0,
                        'merge_gap_seconds': 900.0,
                        'scheduled_runs': [e['ts'] for e in entries],
                        'scheduled_entries': entries,
                    },
                    f,
                )

            removed, remaining = supervisor._prune_expired_scheduled_runs(
                next_run_path,
                now_epoch_fn=lambda: 1000.0,
            )
            self.assertEqual((removed, remaining), (1, 2))
            with open(next_run_path, 'r', encoding='utf-8') as f:
                after_prune = json.load(f)
            self.assertEqual(after_prune['scheduled_runs'], [1200.0, 1500.0])
            self.assertEqual(after_prune['run_at'], 1200.0)
            self.assertEqual(
                after_prune['scheduled_entries'],
                [
                    {'ts': 1200.0, 'reason': 'VS daily', 'pin': True},
                    {'ts': 1500.0, 'reason': 'Gather', 'pin': False},
                ],
            )

            left = supervisor._pop_scheduled_run(
                next_run_path,
                target_run_at=1200.0,
                now_epoch_fn=lambda: 1200.0,
            )
            self.assertEqual(left, 1)
            with open(next_run_path, 'r', encoding='utf-8') as f:
                after_pop = json.load(f)
            self.assertEqual(after_pop['scheduled_runs'], [1500.0])
            self.assertEqual(
                after_pop['scheduled_entries'],
                [{'ts': 1500.0, 'reason': 'Gather', 'pin': False}],
            )

            # Legacy scheduled_runs-only .next_run without scheduled_entries still works identically
            legacy_path = os.path.join(tmp, '.next_run_legacy')
            with open(legacy_path, 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'delay_seconds': 60.0,
                        'run_at': 1060.0,
                        'merge_gap_seconds': 900.0,
                        'scheduled_runs': [1060.0, 1780.0, 2560.0],
                    },
                    f,
                )
            delay, next_ts, qlen = supervisor._peek_next_run_schedule(
                legacy_path,
                now_epoch_fn=lambda: 1000.0,
            )
            self.assertEqual((delay, next_ts, qlen), (780.0, 1780.0, 3))
            left_legacy = supervisor._pop_scheduled_run(
                legacy_path,
                target_run_at=1780.0,
                now_epoch_fn=lambda: 1780.0,
            )
            self.assertEqual(left_legacy, 1)
            delay2, next_ts2, qlen2 = supervisor._peek_next_run_schedule(
                legacy_path,
                now_epoch_fn=lambda: 1790.0,
            )
            self.assertEqual((delay2, next_ts2, qlen2), (770.0, 2560.0, 1))

    def test_resolve_alt_reboot_wait_shortens_for_early_pin_and_ignores_early_unpinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            next_run_path = os.path.join(tmp, '.next_run')
            now_ep = 1000.0
            base_delay = 600.0  # base_ts = 1600.0

            # Unpinned entry inside (now, now + base_delay) keeps full base_delay
            supervisor._write_schedule_queue(
                next_run_path,
                [
                    {'ts': 1420.0, 'reason': 'Gather', 'pin': False},
                    {'ts': 3000.0, 'reason': 'Gather', 'pin': False},
                ],
                now_epoch=now_ep,
                merge_gap_seconds=900.0,
            )
            eff_delay_unpinned, merged_unpinned = supervisor._resolve_alt_reboot_wait(
                base_delay,
                next_run_path,
                now_epoch_fn=lambda: now_ep,
                merge_gap_seconds=900.0,
            )
            self.assertEqual((eff_delay_unpinned, merged_unpinned), (base_delay, None))

            # Pinned VS entry inside (now, now + base_delay) shortens wait to earliest pin_ts
            t_early_pin = 1420.0  # +420s (< 600s)
            supervisor._write_schedule_queue(
                next_run_path,
                [
                    {'ts': 1200.0, 'reason': 'Gather', 'pin': False},
                    {'ts': t_early_pin, 'reason': 'VS sat_weekly', 'pin': True},
                    {'ts': 1550.0, 'reason': 'VS sun_close', 'pin': True},
                ],
                now_epoch=now_ep,
                merge_gap_seconds=900.0,
            )
            eff_delay_pin, merged_pin = supervisor._resolve_alt_reboot_wait(
                base_delay,
                next_run_path,
                now_epoch_fn=lambda: now_ep,
                merge_gap_seconds=900.0,
            )
            self.assertEqual((eff_delay_pin, merged_pin), (420.0, t_early_pin))

            # Imminent pinned VS entry (< REBOOT_SETTLE_SECONDS) clamps floor at REBOOT_SETTLE_SECONDS
            t_imminent_pin = now_ep + 0.25
            supervisor._write_schedule_queue(
                next_run_path,
                [{'ts': t_imminent_pin, 'reason': 'VS sat_weekly', 'pin': True}],
                now_epoch=now_ep,
                merge_gap_seconds=900.0,
            )
            eff_delay_floor, merged_floor = supervisor._resolve_alt_reboot_wait(
                base_delay,
                next_run_path,
                now_epoch_fn=lambda: now_ep,
                merge_gap_seconds=900.0,
            )
            self.assertEqual(
                (eff_delay_floor, merged_floor),
                (supervisor.REBOOT_SETTLE_SECONDS, t_imminent_pin),
            )

    def test_consume_run_vs_flag_parsing_and_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            flag_path = os.path.join(tmp, '.run_vs_records')
            self.assertIsNone(supervisor._consume_run_vs_flag(flag_path))

            with open(flag_path, 'w', encoding='utf-8') as f:
                json.dump({'slot': 'daily'}, f)
            self.assertEqual(supervisor._consume_run_vs_flag(flag_path), ('daily', None, False))
            self.assertFalse(os.path.exists(flag_path))

            with open(flag_path, 'w', encoding='utf-8') as f:
                json.dump({'slot': 'daily', 'target_day': 'current_day'}, f)
            self.assertEqual(supervisor._consume_run_vs_flag(flag_path), ('daily', 'current_day', False))
            self.assertFalse(os.path.exists(flag_path))

            with open(flag_path, 'w', encoding='utf-8') as f:
                json.dump({'slot': 'daily', 'target_day': 'current_day', 'test': True}, f)
            self.assertEqual(supervisor._consume_run_vs_flag(flag_path), ('daily', 'current_day', True))
            self.assertFalse(os.path.exists(flag_path))

            with open(flag_path, 'w', encoding='utf-8') as f:
                json.dump({'slot': 'sat_weekly', 'target_day': '', 'test': False}, f)
            self.assertEqual(supervisor._consume_run_vs_flag(flag_path), ('sat_weekly', None, False))

            for raw in ('', 'not-json{', '["list"]', '{"slot": ""}'):
                with open(flag_path, 'w', encoding='utf-8') as f:
                    f.write(raw)
                self.assertEqual(supervisor._consume_run_vs_flag(flag_path), ('auto', None, False))
                self.assertFalse(os.path.exists(flag_path))

    def test_run_vs_records_trigger_one_shot_preserves_next_run_and_cleans_stale(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        with tempfile.TemporaryDirectory() as tmp:
            reboot_flag = os.path.join(tmp, '.reboot_alt')
            vs_flag = os.path.join(tmp, '.run_vs_records')
            next_run_path = os.path.join(tmp, '.next_run')

            # Pre-populate a stale .run_vs_records at startup AND a future .next_run slot
            with open(vs_flag, 'w', encoding='utf-8') as f:
                json.dump({'slot': 'sun_close'}, f)
            now = [1000.0]
            future_slot = 2000.0
            supervisor._write_schedule_queue(
                next_run_path,
                [{'ts': future_slot, 'reason': 'Gather', 'pin': False}],
                now_epoch=now[0],
                merge_gap_seconds=900.0,
            )

            # Sequence of alt runs:
            # 1) Triggered at t=1005 -> launches at 1006 with --run-vs-records daily --vs-target-day current_day -> exits 44 (leaves .next_run intact)
            # 2) Normal scheduled launch at t=2000 -> no VS flags -> exits 44
            # 3) Triggered at t=2010 with .run_vs_records sat_weekly + .reboot_alt -> launches at 2011 with --share-location --run-vs-records sat_weekly -> crashes 1 at 2015
            # 4) Crash restart at t=2020 -> clean args (no VS / share-location flags) -> exits 0
            alt_schedule = [
                (2.0, supervisor.EXIT_ALT_RESCHEDULE),
                (20.0, supervisor.EXIT_ALT_RESCHEDULE),
                (4.0, 1),
                (5.0, 0),
            ]
            main_schedule = [(1050.0, 0)]
            launches = []
            triggers = [False, False]

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, list(cmd), now[0]))
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            def fake_sleep(dt):
                now[0] += dt
                if now[0] >= 1005.0 and not triggers[0]:
                    triggers[0] = True
                    with open(vs_flag, 'w', encoding='utf-8') as f:
                        json.dump({'slot': 'daily', 'target_day': 'current_day'}, f)
                if now[0] >= 2010.0 and not triggers[1]:
                    triggers[1] = True
                    with open(vs_flag, 'w', encoding='utf-8') as f:
                        json.dump({'slot': 'sat_weekly'}, f)
                    with open(reboot_flag, 'w', encoding='utf-8') as f:
                        f.write('')

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = supervisor.run_supervisor(
                    supervisor.parse_args(['-s', '--min-backoff', '5', '--alt-reboot-delay', '600']),
                    spawn_fn=fake_spawn,
                    sleep_fn=fake_sleep,
                    clock_fn=lambda: now[0],
                    now_epoch_fn=lambda: now[0],
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_flag_path=reboot_flag,
                    alt_run_vs_flag_path=vs_flag,
                    alt_next_run_path=next_run_path,
                )

            self.assertEqual(rc, 0)
            self.assertIn('Removed stale .run_vs_records trigger file at startup.', buf.getvalue())
            self.assertFalse(os.path.exists(vs_flag))
            self.assertFalse(os.path.exists(reboot_flag))

            alt_launches = [(cmd, t) for s, cmd, t in launches if s == 'alt_main.py']
            self.assertEqual(alt_launches, [
                ([sys.executable, alt_script, '--run-vs-records', 'daily', '--vs-target-day', 'current_day'], 1006.0),
                ([sys.executable, alt_script], future_slot),
                ([sys.executable, alt_script, '--share-location', '--run-vs-records', 'sat_weekly'], 2011.0),
                ([sys.executable, alt_script, '--run-vs-records', 'sat_weekly'], 2020.0),
            ])
            # main.py was only launched once and ran undisturbed
            main_launches = [(cmd, t) for s, cmd, t in launches if s == 'main.py']
            self.assertEqual(main_launches, [([sys.executable, os.path.join(repo_root, 'main.py'), '-s'], 1000.0)])

            # Verify --no-alt ignores .run_vs_records cleanly
            now_no_alt = [0.0]
            no_alt_wrote = [False]
            buf_no_alt = io.StringIO()

            def fake_sleep_no_alt(dt):
                now_no_alt[0] += dt
                if now_no_alt[0] >= 1.0 and not no_alt_wrote[0]:
                    no_alt_wrote[0] = True
                    with open(vs_flag, 'w', encoding='utf-8') as f:
                        json.dump({'slot': 'daily'}, f)

            with contextlib.redirect_stdout(buf_no_alt):
                rc2 = supervisor.run_supervisor(
                    supervisor.parse_args(['-s', '--no-alt']),
                    spawn_fn=lambda cmd, cwd, env: _FakeProc('main.py', now_no_alt[0] + 3.0, 0, lambda: now_no_alt[0]),
                    sleep_fn=fake_sleep_no_alt,
                    clock_fn=lambda: now_no_alt[0],
                    now_epoch_fn=lambda: now_no_alt[0],
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_flag_path=reboot_flag,
                    alt_run_vs_flag_path=vs_flag,
                    alt_next_run_path=next_run_path,
                )
            self.assertEqual(rc2, 0)
            self.assertIn('VS Records trigger detected (.run_vs_records), but alt_main.py is not supervised — ignoring.', buf_no_alt.getvalue())
            self.assertFalse(os.path.exists(vs_flag))

    def test_run_vs_records_test_flag_appends_vs_test_only_when_true(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        with tempfile.TemporaryDirectory() as tmp:
            reboot_flag = os.path.join(tmp, '.reboot_alt')
            vs_flag = os.path.join(tmp, '.run_vs_records')
            next_run_path = os.path.join(tmp, '.next_run')
            now = [1000.0]

            alt_schedule = [
                (3.0, supervisor.EXIT_ALT_RESCHEDULE),
                (3.0, supervisor.EXIT_ALT_RESCHEDULE),
                (3.0, 0),
            ]
            main_schedule = [(35.0, 0)]
            launches = []
            triggers = [False, False, False]

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, list(cmd), now[0]))
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, now[0] + dur, code, lambda: now[0])

            def fake_sleep(dt):
                now[0] += dt
                # 1) test=True -> --run-vs-records daily --vs-target-day current_day --vs-test
                if now[0] >= 1002.0 and not triggers[0]:
                    triggers[0] = True
                    with open(vs_flag, 'w', encoding='utf-8') as f:
                        json.dump({'slot': 'daily', 'target_day': 'current_day', 'test': True}, f)
                # 2) test=False -> --run-vs-records sat_weekly (NO --vs-test)
                if now[0] >= 1015.0 and not triggers[1]:
                    triggers[1] = True
                    with open(vs_flag, 'w', encoding='utf-8') as f:
                        json.dump({'slot': 'sat_weekly', 'test': False}, f)
                # 3) normal .reboot_alt -> --share-location (NO --run-vs-records / --vs-test)
                if now[0] >= 1025.0 and not triggers[2]:
                    triggers[2] = True
                    with open(reboot_flag, 'w', encoding='utf-8') as f:
                        f.write('')

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['-s', '--min-backoff', '20', '--alt-reboot-delay', '600']),
                spawn_fn=fake_spawn,
                sleep_fn=fake_sleep,
                clock_fn=lambda: now[0],
                now_epoch_fn=lambda: now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_flag_path=reboot_flag,
                alt_run_vs_flag_path=vs_flag,
                alt_next_run_path=next_run_path,
            )

            self.assertEqual(rc, 0)
            alt_launches = [(cmd, t) for s, cmd, t in launches if s == 'alt_main.py']
            self.assertEqual(alt_launches, [
                ([sys.executable, alt_script, '--run-vs-records', 'daily', '--vs-target-day', 'current_day', '--vs-test'], 1003.0),
                ([sys.executable, alt_script, '--run-vs-records', 'sat_weekly'], 1016.0),
                ([sys.executable, alt_script, '--share-location'], 1026.0),
            ])

    def test_alt_vs_retry_preserves_args_and_sets_retry_num_env(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')
        jst = timezone(timedelta(hours=9))
        # Tuesday 12:05 JST
        tue_epoch = datetime(2026, 12, 22, 12, 5, 0, tzinfo=jst).timestamp()

        with tempfile.TemporaryDirectory() as tmp:
            reboot_flag = os.path.join(tmp, '.reboot_alt')
            vs_flag = os.path.join(tmp, '.run_vs_records')
            next_run_path = os.path.join(tmp, '.next_run')
            mono = [0.0]

            alt_schedule = [
                (2.0, supervisor.EXIT_ALT_ERROR_RETRY),  # initial VS run fails 45
                (2.0, supervisor.EXIT_ALT_ERROR_RETRY),  # retry #1 also fails 45 -> fallback
                (2.0, 0),                                # fallback clean exit
            ]
            main_schedule = [(100.0, 0)]
            alt_launches = []
            triggered = [False]

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                if script == 'alt_main.py':
                    alt_launches.append((list(cmd), env.get('BOT_ALT_RETRY_NUM'), mono[0]))
                dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                return _FakeProc(script, mono[0] + dur, code, lambda: mono[0])

            def fake_sleep(dt):
                mono[0] += dt
                if mono[0] >= 2.0 and not triggered[0]:
                    triggered[0] = True
                    with open(vs_flag, 'w', encoding='utf-8') as f:
                        json.dump({'slot': 'daily', 'target_day': 'current_day', 'test': True}, f)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = supervisor.run_supervisor(
                    supervisor.parse_args(['-s', '--min-backoff', '5', '--alt-reboot-delay', '600']),
                    spawn_fn=fake_spawn,
                    sleep_fn=fake_sleep,
                    clock_fn=lambda: mono[0],
                    now_epoch_fn=lambda: tue_epoch + mono[0],
                    exists_fn=lambda p: p in (alt_script, config_path),
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_flag_path=reboot_flag,
                    alt_run_vs_flag_path=vs_flag,
                    alt_next_run_path=next_run_path,
                    alt_error_retry_delay=5.0,
                )

            self.assertEqual(rc, 0)
            self.assertEqual(alt_launches, [
                ([sys.executable, alt_script, '--run-vs-records', 'daily', '--vs-target-day', 'current_day', '--vs-test'], '0', 3.0),
                ([sys.executable, alt_script, '--run-vs-records', 'daily', '--vs-target-day', 'current_day', '--vs-test'], '1', 10.0),
                ([sys.executable, alt_script], '0', 12.0 + supervisor._load_alt_interval_seconds(config_path)),
            ])
            self.assertIn('Preserving VS args (--run-vs-records daily --vs-target-day current_day --vs-test) for retry #1.', buf.getvalue())

    def test_alt_vs_retry_drops_pre11_slots_on_weekend_post_11_jst_and_keeps_before_11(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')
        jst = timezone(timedelta(hours=9))

        cases = [
            # (label, start_jst, slot, expect_preserved_on_retry)
            ('sun_post11_sun_close', datetime(2026, 12, 27, 11, 2, 0, tzinfo=jst), 'sun_close', False),
            ('sat_post11_sat_weekly', datetime(2026, 12, 26, 11, 5, 0, tzinfo=jst), 'sat_weekly', False),
            ('sun_11xx_auto', datetime(2026, 12, 27, 11, 5, 0, tzinfo=jst), 'auto', False),
            ('sun_pre11_sun_close', datetime(2026, 12, 27, 10, 53, 0, tzinfo=jst), 'sun_close', True),
        ]

        for label, start_dt, slot_name, expect_preserved in cases:
            with self.subTest(label=label):
                base_epoch = start_dt.timestamp()
                with tempfile.TemporaryDirectory() as tmp:
                    reboot_flag = os.path.join(tmp, '.reboot_alt')
                    vs_flag = os.path.join(tmp, '.run_vs_records')
                    next_run_path = os.path.join(tmp, '.next_run')
                    mono = [0.0]
                    alt_schedule = [
                        (2.0, supervisor.EXIT_ALT_ERROR_RETRY),
                        (2.0, 0),
                    ]
                    main_schedule = [(30.0, 0)]
                    alt_launches = []
                    triggered = [False]

                    def fake_spawn(cmd, cwd, env):
                        script = os.path.basename(cmd[1])
                        if script == 'alt_main.py':
                            alt_launches.append((list(cmd), env.get('BOT_ALT_RETRY_NUM')))
                        dur, code = (main_schedule if script == 'main.py' else alt_schedule).pop(0)
                        return _FakeProc(script, mono[0] + dur, code, lambda: mono[0])

                    def fake_sleep(dt):
                        mono[0] += dt
                        if mono[0] >= 2.0 and not triggered[0]:
                            triggered[0] = True
                            with open(vs_flag, 'w', encoding='utf-8') as f:
                                json.dump({'slot': slot_name}, f)

                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = supervisor.run_supervisor(
                            supervisor.parse_args(['-s', '--min-backoff', '5', '--alt-reboot-delay', '600']),
                            spawn_fn=fake_spawn,
                            sleep_fn=fake_sleep,
                            clock_fn=lambda: mono[0],
                            now_epoch_fn=lambda: base_epoch + mono[0],
                            exists_fn=lambda p: p in (alt_script, config_path),
                            has_alt_fn=lambda _: True,
                            poll_interval=1.0,
                            alt_reboot_flag_path=reboot_flag,
                            alt_run_vs_flag_path=vs_flag,
                            alt_next_run_path=next_run_path,
                            alt_error_retry_delay=5.0,
                        )

                    self.assertEqual(rc, 0)
                    expected_retry_cmd = (
                        [sys.executable, alt_script, '--run-vs-records', slot_name]
                        if expect_preserved
                        else [sys.executable, alt_script]
                    )
                    self.assertEqual(alt_launches, [
                        ([sys.executable, alt_script, '--run-vs-records', slot_name], '0'),
                        (expected_retry_cmd, '1'),
                    ])
                    out = buf.getvalue()
                    if expect_preserved:
                        self.assertIn(f'Preserving VS args (--run-vs-records {slot_name}) for retry #1.', out)
                    else:
                        self.assertIn(f'Dropping VS args (--run-vs-records {slot_name}) on retry #1', out)

    def test_supervisor_writes_lifecycle_and_crash_traceback_to_log_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = os.path.join(tmp, 'supervisor.log')
            now = [0.0]

            rc_ok = supervisor.run_supervisor(
                supervisor.parse_args(['-s', '--no-alt']),
                runner=lambda cmd, cwd, env: 0,
                sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
                clock_fn=lambda: now[0],
                log_path=log_file,
            )
            self.assertEqual(rc_ok, 0)
            with open(log_file, 'r', encoding='utf-8') as f:
                content = f.read()
            self.assertIn('Supervisor started (pid=', content)
            self.assertIn('All supervised children stopped — supervisor exiting (code=0).', content)

            def exploding_spawn(cmd, cwd, env):
                raise RuntimeError('simulated supervisor crash')

            rc_crash = supervisor.run_supervisor(
                supervisor.parse_args(['-s', '--no-alt']),
                spawn_fn=exploding_spawn,
                sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
                clock_fn=lambda: now[0],
                log_path=log_file,
            )
            self.assertEqual(rc_crash, 1)
            with open(log_file, 'r', encoding='utf-8') as f:
                content = f.read()
            self.assertIn('Supervisor crashed with unhandled exception: simulated supervisor crash', content)
            self.assertIn('RuntimeError: simulated supervisor crash', content)

    def test_supervisor_log_rotation_and_periodic_retention_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = os.path.join(tmp, 'supervisor.log')
            with open(log_file, 'w', encoding='utf-8') as f:
                f.write('A' * 128)
            rotated = supervisor._rotate_supervisor_log_if_needed(
                log_file, max_bytes=64, backup_count=2
            )
            self.assertTrue(rotated)
            self.assertFalse(os.path.exists(log_file))
            self.assertTrue(os.path.isfile(log_file + '.1'))

            with open(log_file, 'w', encoding='utf-8') as f:
                f.write('B' * 128)
            self.assertTrue(
                supervisor._rotate_supervisor_log_if_needed(log_file, max_bytes=64, backup_count=2)
            )
            self.assertTrue(os.path.isfile(log_file + '.1'))
            self.assertTrue(os.path.isfile(log_file + '.2'))
            with open(log_file + '.2', 'r', encoding='utf-8') as f:
                self.assertEqual(f.read(), 'A' * 128)

            # Startup + periodic 24h cleanup removes rotated backups older than 30 days
            now_ep = [1_700_000_000.0]
            old_mtime = now_ep[0] - 31 * 86400.0
            fresh_mtime = now_ep[0] - 2 * 86400.0
            os.utime(log_file + '.2', (old_mtime, old_mtime))
            os.utime(log_file + '.1', (fresh_mtime, fresh_mtime))
            # Create a third backup that becomes >30d old after 24h passes
            aging_backup = log_file + '.3'
            with open(aging_backup, 'w', encoding='utf-8') as f:
                f.write('aging')
            almost_old = now_ep[0] - 29.5 * 86400.0
            os.utime(aging_backup, (almost_old, almost_old))

            mono = [0.0]

            def fake_spawn(cmd, cwd, env):
                return _FakeProc('main.py', mono[0] + 90000.0, 0, lambda: mono[0])

            def fake_sleep(dt):
                mono[0] += dt
                now_ep[0] += dt

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['-s', '--no-alt']),
                spawn_fn=fake_spawn,
                sleep_fn=fake_sleep,
                clock_fn=lambda: mono[0],
                now_epoch_fn=lambda: now_ep[0],
                poll_interval=30000.0,
                log_path=log_file,
            )
            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(log_file + '.2'))
            self.assertFalse(os.path.exists(aging_backup))
            self.assertTrue(os.path.isfile(log_file + '.1'))
            self.assertTrue(os.path.isfile(log_file))

    def test_record_reboot_schedule_entry_absorbs_earlier_merges_nearby_and_dedupes_reboot(self):
        with tempfile.TemporaryDirectory() as tmp:
            next_run_path = os.path.join(tmp, '.next_run')
            now_ep = 1_700_000_000.0
            # Seed: earlier unpinned Gather (+200s), two later slots within 15m merge window (+3600s Gather, +4000s VS daily pin)
            supervisor._write_schedule_queue(
                next_run_path,
                [
                    {'ts': now_ep + 200.0, 'reason': 'Gather', 'pin': False},
                    {'ts': now_ep + 3600.0, 'reason': 'Gather', 'pin': False},
                    {'ts': now_ep + 4000.0, 'reason': 'VS daily', 'pin': True},
                ],
                now_ep,
                merge_gap_seconds=900.0,
            )

            # 1. Reboot delay (+600s) absorbs earlier Gather (+200s) into 'reboot + Gather',
            #    and collapses the later two slots (+3600s, +4000s) into one post-merge entry at +4000s!
            target_ts = now_ep + 600.0
            entries = supervisor._record_reboot_schedule_entry(
                next_run_path,
                target_ts=target_ts,
                now_epoch=now_ep,
                merge_gap_seconds=900.0,
                base_delay=600.0,
            )
            self.assertEqual(
                entries,
                [
                    {'ts': target_ts, 'reason': 'reboot + Gather', 'pin': False},
                    {'ts': now_ep + 4000.0, 'reason': 'Gather + VS daily', 'pin': True},
                ],
            )
            with open(next_run_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.assertEqual(data['scheduled_entries'], entries)
            self.assertEqual(data['scheduled_runs'], [target_ts, now_ep + 4000.0])

            # 2. Repeated restart never creates duplicate 'reboot' entries (always at most 1)
            target_ts_2 = now_ep + 700.0
            entries2 = supervisor._record_reboot_schedule_entry(
                next_run_path,
                target_ts=target_ts_2,
                now_epoch=now_ep + 100.0,
                merge_gap_seconds=900.0,
                base_delay=600.0,
            )
            reboot_entries = [e for e in entries2 if 'reboot' in e['reason'].lower()]
            self.assertEqual(len(reboot_entries), 1)
            self.assertEqual(reboot_entries[0]['ts'], target_ts_2)

            # 3. Reboot merging with a nearby future slot writes only the single merged timestamp with combined reasons
            next_run_path2 = os.path.join(tmp, '.next_run_merge')
            supervisor._write_schedule_queue(
                next_run_path2,
                [
                    {'ts': now_ep + 800.0, 'reason': 'Gather', 'pin': False},
                    {'ts': now_ep + 1100.0, 'reason': 'VS daily', 'pin': True},
                    {'ts': now_ep + 5000.0, 'reason': 'Gather', 'pin': False},
                ],
                now_ep,
                merge_gap_seconds=900.0,
            )
            eff_delay, merged_run_at = supervisor._resolve_alt_reboot_wait(
                600.0, next_run_path2, now_epoch_fn=lambda: now_ep, merge_gap_seconds=900.0
            )
            self.assertEqual(merged_run_at, now_ep + 1100.0)
            self.assertEqual(eff_delay, 1100.0)
            merged_entries = supervisor._record_reboot_schedule_entry(
                next_run_path2,
                target_ts=merged_run_at,
                now_epoch=now_ep,
                merge_gap_seconds=900.0,
                base_delay=600.0,
            )
            self.assertEqual(
                merged_entries,
                [
                    {'ts': now_ep + 1100.0, 'reason': 'reboot + Gather + VS daily', 'pin': True},
                    {'ts': now_ep + 5000.0, 'reason': 'Gather', 'pin': False},
                ],
            )

            # 4. _pop_scheduled_run clears the 'reboot' entry cleanly and preserves future entries
            rem = supervisor._pop_scheduled_run(
                next_run_path2,
                target_run_at=merged_run_at,
                now_epoch_fn=lambda: merged_run_at,
            )
            self.assertEqual(rem, 1)
            with open(next_run_path2, 'r', encoding='utf-8') as f:
                after_pop = json.load(f)
            self.assertEqual(
                after_pop['scheduled_entries'],
                [{'ts': now_ep + 5000.0, 'reason': 'Gather', 'pin': False}],
            )

    def test_startup_reboot_delay_writes_reboot_entry_and_pops_on_launch(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        base_ep = 1_700_000_000.0
        now = [0.0]
        seen_before_alt_launch = []
        seen_at_alt_launch = []

        with tempfile.TemporaryDirectory() as tmp:
            next_run_path = os.path.join(tmp, '.next_run')
            # Pre-seed an earlier unpinned Gather slot at +200s that will be absorbed by 600s startup delay
            supervisor._write_schedule_queue(
                next_run_path,
                [{'ts': base_ep + 200.0, 'reason': 'Gather', 'pin': False}],
                base_ep,
                merge_gap_seconds=900.0,
            )

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                if script == 'main.py':
                    # Right after startup, .next_run must contain the single 'reboot + Gather' entry at base_ep + 600
                    with open(next_run_path, 'r', encoding='utf-8') as f:
                        seen_before_alt_launch.append(json.load(f)['scheduled_entries'])
                    return _FakeProc(script, now[0] + 700.0, 0, lambda: now[0])
                # At alt launch (t=600s), _pop_scheduled_run has already popped the 'reboot + Gather' entry
                seen_at_alt_launch.append(os.path.exists(next_run_path))
                return _FakeProc(script, now[0] + 10.0, 0, lambda: now[0])

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['-s']),
                spawn_fn=fake_spawn,
                sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
                clock_fn=lambda: now[0],
                now_epoch_fn=lambda: base_ep + now[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_flag_path=os.path.join(tmp, '.reboot_alt'),
                alt_next_run_path=next_run_path,
            )

        self.assertEqual(rc, 0)
        self.assertEqual(
            seen_before_alt_launch,
            [[{'ts': base_ep + 600.0, 'reason': 'reboot + Gather', 'pin': False}]],
        )
        self.assertEqual(seen_at_alt_launch, [False])

    def test_reboot_pin_false_gap_respect_and_recently_missed_pin_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            now_ep = 1_700_000_000.0

            # 1. Pure reboot has pin=False
            p_pure = os.path.join(tmp, '.next_run_pure')
            pure_entries = supervisor._record_reboot_schedule_entry(
                p_pure, target_ts=now_ep + 600.0, now_epoch=now_ep, merge_gap_seconds=900.0, base_delay=600.0
            )
            self.assertEqual(pure_entries, [{'ts': now_ep + 600.0, 'reason': 'reboot', 'pin': False}])

            # 2. Earlier non-pin slot OUTSIDE merge_gap_seconds (gap=300s, target=+600s, slot=+100s -> diff=500s >= 300s)
            #    must stay in before_entries; one WITHIN gap (+400s -> diff=200s < 300s) is absorbed.
            p_gap = os.path.join(tmp, '.next_run_gap')
            supervisor._write_schedule_queue(
                p_gap,
                [
                    {'ts': now_ep + 100.0, 'reason': 'EarlyGather', 'pin': False},
                    {'ts': now_ep + 400.0, 'reason': 'NearGather', 'pin': False},
                ],
                now_ep,
                merge_gap_seconds=300.0,
            )
            gap_entries = supervisor._record_reboot_schedule_entry(
                p_gap, target_ts=now_ep + 600.0, now_epoch=now_ep, merge_gap_seconds=300.0, base_delay=600.0
            )
            self.assertEqual(
                gap_entries,
                [
                    {'ts': now_ep + 100.0, 'reason': 'EarlyGather', 'pin': False},
                    {'ts': now_ep + 600.0, 'reason': 'reboot + NearGather', 'pin': False},
                ],
            )

            # 3. Recently missed pin=True slot (2 min ago) shortens startup delay to REBOOT_SETTLE_SECONDS
            #    and writes pin=True with 'reboot + VS sun_close'
            repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
            alt_script = os.path.join(repo_root, 'alt_main.py')
            config_path = os.path.join(repo_root, 'config.py')

            p_missed = os.path.join(tmp, '.next_run_missed')
            supervisor._write_schedule_queue(
                p_missed,
                [{'ts': now_ep - 120.0, 'reason': 'VS sun_close', 'pin': True}],
                now_ep - 200.0,
                merge_gap_seconds=900.0,
            )
            mono = [0.0]
            alt_launch_times = []
            seen_missed_entries = []

            def fake_spawn_missed(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                if script == 'main.py':
                    with open(p_missed, 'r', encoding='utf-8') as f:
                        seen_missed_entries.append(json.load(f)['scheduled_entries'])
                    return _FakeProc(script, mono[0] + 50.0, 0, lambda: mono[0])
                alt_launch_times.append(mono[0])
                return _FakeProc(script, mono[0] + 5.0, 0, lambda: mono[0])

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['-s']),
                spawn_fn=fake_spawn_missed,
                sleep_fn=lambda dt: mono.__setitem__(0, mono[0] + dt),
                clock_fn=lambda: mono[0],
                now_epoch_fn=lambda: now_ep + mono[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_flag_path=os.path.join(tmp, '.reboot_alt_m'),
                alt_next_run_path=p_missed,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(alt_launch_times, [supervisor.REBOOT_SETTLE_SECONDS])
            self.assertEqual(
                seen_missed_entries,
                [[{'ts': now_ep + supervisor.REBOOT_SETTLE_SECONDS, 'reason': 'reboot + VS sun_close', 'pin': True}]],
            )

            # 4. pin=True slot missed > 10 min ago (e.g. 650s ago) does NOT shorten the 600s startup delay
            p_old = os.path.join(tmp, '.next_run_old_pin')
            supervisor._write_schedule_queue(
                p_old,
                [{'ts': now_ep - 650.0, 'reason': 'VS sun_close', 'pin': True}],
                now_ep - 700.0,
                merge_gap_seconds=900.0,
            )
            mono2 = [0.0]
            alt_launch_times2 = []

            def fake_spawn_old(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                if script == 'main.py':
                    return _FakeProc(script, mono2[0] + 700.0, 0, lambda: mono2[0])
                alt_launch_times2.append(mono2[0])
                return _FakeProc(script, mono2[0] + 5.0, 0, lambda: mono2[0])

            rc2 = supervisor.run_supervisor(
                supervisor.parse_args(['-s']),
                spawn_fn=fake_spawn_old,
                sleep_fn=lambda dt: mono2.__setitem__(0, mono2[0] + dt),
                clock_fn=lambda: mono2[0],
                now_epoch_fn=lambda: now_ep + mono2[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_flag_path=os.path.join(tmp, '.reboot_alt_o'),
                alt_next_run_path=p_old,
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(alt_launch_times2, [600.0])

    def test_log_ignores_broken_stdout_oserror(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = os.path.join(tmp, 'supervisor.log')
            orig_path = supervisor._LOG_FILE_PATH
            supervisor._LOG_FILE_PATH = log_path
            try:
                with unittest.mock.patch('builtins.print', side_effect=OSError('broken pipe')):
                    supervisor._log('still alive')
                with open(log_path, 'r', encoding='utf-8') as f:
                    self.assertIn('still alive', f.read())
            finally:
                supervisor._LOG_FILE_PATH = orig_path

    def test_in_loop_work_time_deducted_from_waiting_alt_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            alt_script = os.path.join(tmp, 'alt_main.py')
            config_path = os.path.join(tmp, 'config.py')
            mono = [0.0]
            alt_launch_times = []
            main_restarted = [False]

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                if script == 'main.py':
                    if not main_restarted[0]:
                        main_restarted[0] = True
                        # Simulate slow crash/poll work advancing monotonic clock by 12s mid-iteration
                        return _FakeProc(script, mono[0] + 10.0, 1, lambda: mono[0])
                    return _FakeProc(script, mono[0] + 80.0, 0, lambda: mono[0])
                alt_launch_times.append(mono[0])
                return _FakeProc(script, mono[0] + 5.0, 0, lambda: mono[0])

            orig_log = supervisor._log

            def slow_log(msg):
                if 'crashed' in msg:
                    mono[0] += 12.0  # Simulate 12s of in-loop work while alt is already waiting
                orig_log(msg)

            with unittest.mock.patch.object(supervisor, '_log', side_effect=slow_log):
                rc = supervisor.run_supervisor(
                    supervisor.parse_args(['-s', '--alt-reboot-delay', '30']),
                    spawn_fn=fake_spawn,
                    sleep_fn=lambda dt: mono.__setitem__(0, mono[0] + dt),
                    clock_fn=lambda: mono[0],
                    now_epoch_fn=lambda: 1_800_000_000.0 + mono[0],
                    exists_fn=lambda _: True,
                    has_alt_fn=lambda _: True,
                    poll_interval=1.0,
                    alt_reboot_flag_path=os.path.join(tmp, '.reboot_alt_w'),
                    alt_next_run_path=os.path.join(tmp, '.next_run_w'),
                )
            self.assertEqual(rc, 0)
            # Without deducting in-loop work_dt, alt would launch at 42.0s instead of 30.0s
            self.assertEqual(alt_launch_times, [30.0])

    def test_reload_alt_schedule_trigger_reschedules_waiting_alt_without_touching_main(self):
        repo_root = os.path.dirname(os.path.abspath(supervisor.__file__))
        alt_script = os.path.join(repo_root, 'alt_main.py')
        config_path = os.path.join(repo_root, 'config.py')

        base_ep = 1_700_000_000.0
        mono = [0.0]
        alt_launch_times = []
        triggered = [False]

        with tempfile.TemporaryDirectory() as tmp:
            next_run_path = os.path.join(tmp, '.next_run')
            reload_flag = os.path.join(tmp, '.reload_alt_schedule')
            # Stale flag at startup should be removed cleanly
            with open(reload_flag, 'w', encoding='utf-8') as f:
                f.write('stale\n')

            def fake_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                if script == 'main.py':
                    return _FakeProc(script, mono[0] + 400.0, 0, lambda: mono[0])
                alt_launch_times.append(mono[0])
                if len(alt_launch_times) == 1:
                    # First cycle schedules slot1 at +50s and VS slot2 at +200s
                    cur_ep = base_ep + mono[0] + 5.0
                    supervisor._write_schedule_queue(
                        next_run_path,
                        [
                            {'ts': cur_ep + 50.0, 'reason': 'Gather', 'pin': False},
                            {'ts': cur_ep + 200.0, 'reason': 'VS daily', 'pin': True},
                        ],
                        cur_ep,
                        merge_gap_seconds=10.0,
                    )
                    return _FakeProc(script, mono[0] + 5.0, supervisor.EXIT_ALT_RESCHEDULE, lambda: mono[0])
                return _FakeProc(script, mono[0] + 5.0, 0, lambda: mono[0])

            def fake_sleep(dt):
                mono[0] += dt
                # At t=20s (while alt is waiting for t=55s), simulate /skip_alt_cycle updating .next_run to +200s (t=205s)
                if not triggered[0] and mono[0] >= 20.0:
                    triggered[0] = True
                    cur_ep = base_ep + mono[0]
                    supervisor._write_schedule_queue(
                        next_run_path,
                        [{'ts': base_ep + 205.0, 'reason': 'VS daily', 'pin': True}],
                        cur_ep,
                        merge_gap_seconds=10.0,
                    )
                    with open(reload_flag, 'w', encoding='utf-8') as f:
                        f.write('skip_cycle\n')

            rc = supervisor.run_supervisor(
                supervisor.parse_args(['-s', '--alt-reboot-delay', '0']),
                spawn_fn=fake_spawn,
                sleep_fn=fake_sleep,
                clock_fn=lambda: mono[0],
                now_epoch_fn=lambda: base_ep + mono[0],
                exists_fn=lambda p: p in (alt_script, config_path),
                has_alt_fn=lambda _: True,
                poll_interval=1.0,
                alt_reboot_flag_path=os.path.join(tmp, '.reboot_alt'),
                alt_reload_schedule_flag_path=reload_flag,
                alt_next_run_path=next_run_path,
            )

            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(reload_flag))
            # First launch at t=0, skipped t=55s, second launch at t=205s (VS slot)
            self.assertEqual(alt_launch_times, [0.0, 205.0])

    def test_collapse_merged_entries_preserves_pinned_anchor_ts(self):
        # Pinned anchor followed by unpinned entry within < 1.0s must keep anchor_ts
        collapsed = supervisor._collapse_merged_entries(
            [
                {'ts': 1000.0, 'reason': 'VS daily', 'pin': True},
                {'ts': 1000.6, 'reason': 'Gather', 'pin': False},
                {'ts': 1002.0, 'reason': 'Gather', 'pin': False},
            ],
            merge_gap_seconds=900.0,
        )
        self.assertEqual(len(collapsed), 2)
        self.assertEqual(collapsed[0]['ts'], 1000.0)
        self.assertEqual(collapsed[0]['reason'], 'VS daily + Gather')
        self.assertTrue(collapsed[0]['pin'])
        self.assertEqual(collapsed[1]['ts'], 1002.0)
        self.assertFalse(collapsed[1]['pin'])

        # Unpinned anchor still merges forward to the latest entry in window (stopping at pin)
        collapsed_unpinned = supervisor._collapse_merged_entries(
            [
                {'ts': 2000.0, 'reason': 'Gather', 'pin': False},
                {'ts': 2300.0, 'reason': 'VS daily', 'pin': True},
                {'ts': 2400.0, 'reason': 'Gather', 'pin': False},
            ],
            merge_gap_seconds=900.0,
        )
        self.assertEqual(len(collapsed_unpinned), 2)
        self.assertEqual(collapsed_unpinned[0]['ts'], 2300.0)
        self.assertEqual(collapsed_unpinned[0]['reason'], 'Gather + VS daily')
        self.assertTrue(collapsed_unpinned[0]['pin'])
        self.assertEqual(collapsed_unpinned[1]['ts'], 2400.0)

    def test_w4_config_cache_dedupes_exec_invalidates_on_edit_and_never_caches_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, 'config.py')
            with open(cfg_path, 'w', encoding='utf-8') as f:
                f.write("ACCOUNTS = [{'mode': 'alt', 'schedule_merge_minutes': 12, 'interval_hours': 4}]\n")

            supervisor._CONFIG_CACHE.clear()
            exec_calls = [0]
            orig_spec_from_file = supervisor.importlib.util.spec_from_file_location

            def counting_spec(*a, **kw):
                exec_calls[0] += 1
                return orig_spec_from_file(*a, **kw)

            with unittest.mock.patch.object(
                supervisor.importlib.util, 'spec_from_file_location', side_effect=counting_spec
            ):
                self.assertTrue(supervisor._has_alt_accounts(cfg_path))
                self.assertEqual(supervisor._load_alt_merge_gap_seconds(cfg_path), 720.0)
                self.assertEqual(supervisor._load_alt_interval_seconds(cfg_path), 14400.0)
                # All 3 calls hit the cache after 1 single exec_module
                self.assertEqual(exec_calls[0], 1)

                # Hot edit changes content/size -> immediately invalidates cache
                with open(cfg_path, 'w', encoding='utf-8') as f:
                    f.write("ACCOUNTS = [{'mode': 'alt', 'schedule_merge_minutes': 20, 'interval_hours': 6.5}]\n")
                self.assertEqual(supervisor._load_alt_merge_gap_seconds(cfg_path), 1200.0)
                self.assertEqual(supervisor._load_alt_interval_seconds(cfg_path), 23400.0)
                self.assertEqual(exec_calls[0], 2)

                # Syntax error is NEVER cached; fixing config.py works immediately
                with open(cfg_path, 'w', encoding='utf-8') as f:
                    f.write("ACCOUNTS = [\n")
                self.assertFalse(supervisor._has_alt_accounts(cfg_path))
                self.assertEqual(exec_calls[0], 3)
                # Re-reading same broken file still re-attempts (not cached)
                self.assertFalse(supervisor._has_alt_accounts(cfg_path))
                self.assertEqual(exec_calls[0], 4)

                with open(cfg_path, 'w', encoding='utf-8') as f:
                    f.write("ACCOUNTS = [{'mode': 'alt', 'interval_hours': 3}]\n")
                self.assertTrue(supervisor._has_alt_accounts(cfg_path))
                self.assertEqual(supervisor._load_alt_interval_seconds(cfg_path), 10800.0)
                self.assertEqual(exec_calls[0], 5)

    def test_w4_log_makedirs_cached_and_recovers_if_dir_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = os.path.join(tmp, 'sup_logs')
            log_path = os.path.join(log_dir, 'supervisor.log')
            orig_path = supervisor._LOG_FILE_PATH
            supervisor._LOG_FILE_PATH = log_path
            supervisor._LOG_ENSURED_DIRS.discard(log_dir)
            makedirs_calls = [0]
            orig_makedirs = supervisor.os.makedirs

            def spy_makedirs(*a, **kw):
                makedirs_calls[0] += 1
                return orig_makedirs(*a, **kw)

            try:
                with unittest.mock.patch.object(supervisor.os, 'makedirs', side_effect=spy_makedirs):
                    supervisor._log('first line')
                    supervisor._log('second line')
                    self.assertEqual(makedirs_calls[0], 1)

                    # Delete directory externally -> _log must recreate via FileNotFoundError recovery
                    os.remove(log_path)
                    os.rmdir(log_dir)
                    supervisor._log('third line after delete')
                    self.assertEqual(makedirs_calls[0], 2)
                    self.assertTrue(os.path.isfile(log_path))
                    with open(log_path, 'r', encoding='utf-8') as f:
                        self.assertIn('third line after delete', f.read())
            finally:
                supervisor._LOG_FILE_PATH = orig_path
                supervisor._LOG_ENSURED_DIRS.discard(log_dir)


class TestSupervisorShieldAndGracefulStop(unittest.TestCase):
    def _make_isolated_repo(self, tmp: str, shield_cfg_py: str) -> str:
        repo = os.path.join(tmp, 'repo')
        os.makedirs(repo, exist_ok=True)
        for name in ('main.py', 'alt_main.py'):
            with open(os.path.join(repo, name), 'w', encoding='utf-8') as f:
                f.write('# stub\n')
        with open(os.path.join(repo, 'config.py'), 'w', encoding='utf-8') as f:
            f.write(shield_cfg_py)
        return repo

    def test_immediate_shield_launch_on_open_ended_saturday_and_pre_wait_overriding_cooldown(self):
        jst = timezone(timedelta(hours=9))
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._make_isolated_repo(
                tmp,
                "ACCOUNTS = [{'user_id': 'alt1', 'mode': 'alt', 'interval_hours': 2, "
                "'auto_shield': {'enabled': True, 'weekdays': [6], 'time': '11:04', 'pre_wait_minutes': 5}}]\n",
            )
            shield_state_path = os.path.join(tmp, 'shield_state.json')
            next_run_path = os.path.join(tmp, '.next_run')

            # 1. Pure-stdlib _has_due_alt_shield: pre-wait 10:59 JST & open-ended Sat 14:00 JST -> True; Sun 11:00 -> False
            sat_1059 = datetime(2026, 12, 26, 10, 59, 0, tzinfo=jst).timestamp()
            sat_1400 = datetime(2026, 12, 26, 14, 0, 0, tzinfo=jst).timestamp()
            sun_1100 = datetime(2026, 12, 27, 11, 0, 0, tzinfo=jst).timestamp()
            cfg_path = os.path.join(repo, 'config.py')
            self.assertTrue(supervisor._has_due_alt_shield(cfg_path, shield_state_path, sat_1059))
            self.assertFalse(supervisor._has_due_alt_shield(cfg_path, shield_state_path, sat_1059, allow_pre_wait=False))
            self.assertTrue(supervisor._has_due_alt_shield(cfg_path, shield_state_path, sat_1400, allow_pre_wait=False))
            self.assertFalse(supervisor._has_due_alt_shield(cfg_path, shield_state_path, sun_1100, allow_pre_wait=False))

            # 2. At Sat 14:00 JST with 600s alt_reboot_delay & uncompleted shield_state -> launches --activate-shield immediately at t=0!
            mono = [0.0]
            now_ep = [sat_1400]
            spawns = []

            def fake_sleep(dt):
                mono[0] += dt
                now_ep[0] += dt

            def linked_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                args_tail = list(cmd[2:])
                spawns.append((mono[0], script, args_tail))
                if script == 'main.py':
                    return _FakeProc('main.py', mono[0] + 20.0, 0, lambda: mono[0])
                if len([s for s in spawns if s[1] == 'alt_main.py']) == 1:
                    with open(shield_state_path, 'w', encoding='utf-8') as f:
                        json.dump({'version': 1, 'completed_slots': {'shield:2026-12-26': {'status': 'activated'}}}, f)
                    return _FakeProc('alt_main.py', mono[0] + 2.0, 0, lambda: mono[0])
                return _FakeProc('alt_main.py', mono[0] + 1.0, 0, lambda: mono[0])

            rc = supervisor._run_supervisor_inner(
                supervisor.parse_args(['-s']),
                spawn_child=linked_spawn,
                is_mocked_spawn=True,
                repo_root=repo,
                sleep_fn=fake_sleep,
                clock_fn=lambda: mono[0],
                now_epoch_fn=lambda: now_ep[0],
                alt_reboot_delay=600.0,
                alt_next_run_path=next_run_path,
                alt_shield_state_path=shield_state_path,
                poll_interval=1.0,
            )
            self.assertEqual(rc, 0)
            alt_spawns = [s for s in spawns if s[1] == 'alt_main.py']
            self.assertEqual(len(alt_spawns), 1)
            self.assertEqual(alt_spawns[0][0], 0.0)  # Promoted immediately at t=0 over 600s delay!
            self.assertEqual(alt_spawns[0][2], [])  # Scheduled promotion does NOT pass --activate-shield!

            # 3. Blocking Maintenance/Logout defer in .next_run suppresses immediate shield promotion
            with open(shield_state_path, 'w', encoding='utf-8') as f:
                json.dump({'version': 1, 'completed_slots': {}}, f)
            supervisor._write_schedule_queue(
                next_run_path,
                [{'ts': sat_1400 + 1800.0, 'reason': 'Maintenance', 'pin': True}],
                sat_1400,
            )
            self.assertTrue(supervisor._has_blocking_alt_defer(next_run_path, sat_1400))

    def test_sticky_pending_shield_request_across_retry_and_main_reboot_and_exhausted_cooldown(self):
        jst = timezone(timedelta(hours=9))
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._make_isolated_repo(
                tmp,
                "ACCOUNTS = [{'user_id': 'alt1', 'mode': 'alt', 'interval_hours': 2, 'auto_shield': {'enabled': False}}]\n",
            )
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            shield_state_path = os.path.join(tmp, 'shield_state.json')

            # Case A: .reboot_alt ('activate_shield') -> error retry (45) preserves --activate-shield -> clean 44 clears it
            mono = [0.0]
            now_ep = [datetime(2026, 12, 22, 14, 0, 0, tzinfo=jst).timestamp()]
            alt_spawns = []

            def retry_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                args_tail = list(cmd[2:])
                if script == 'alt_main.py':
                    alt_spawns.append((mono[0], args_tail))
                    n = len(alt_spawns)
                    if n == 1:
                        # Write .reboot_alt trigger while alt run 1 finishes with code 44 -> triggers run 2 with --activate-shield
                        with open(flag_path, 'w', encoding='utf-8') as f:
                            f.write('activate_shield\n')
                        return _FakeProc('alt_main.py', mono[0] + 2.0, supervisor.EXIT_ALT_RESCHEDULE, lambda: mono[0])
                    if n == 2:
                        # Run 2 exits with 45 (error retry) -> Run 3 must STILL keep --activate-shield
                        return _FakeProc('alt_main.py', mono[0] + 2.0, supervisor.EXIT_ALT_ERROR_RETRY, lambda: mono[0])
                    if n == 3:
                        # Run 3 exits 44 (success) -> clears pending_shield_request; Run 4 must NOT have --activate-shield
                        supervisor._write_schedule_queue(
                            next_run_path,
                            [{'ts': now_ep[0] + 10.0, 'reason': 'Gather', 'pin': False}],
                            now_ep[0],
                        )
                        return _FakeProc('alt_main.py', mono[0] + 2.0, supervisor.EXIT_ALT_RESCHEDULE, lambda: mono[0])
                    return _FakeProc('alt_main.py', mono[0] + 1.0, 0, lambda: mono[0])
                return _FakeProc('main.py', mono[0] + 1.0, 0, lambda: mono[0])

            def fake_sleep(dt):
                mono[0] += dt
                now_ep[0] += dt

            rc = supervisor._run_supervisor_inner(
                supervisor.parse_args(['--alt-only']),
                spawn_child=retry_spawn,
                is_mocked_spawn=True,
                repo_root=repo,
                sleep_fn=fake_sleep,
                clock_fn=lambda: mono[0],
                now_epoch_fn=lambda: now_ep[0],
                alt_reboot_flag_path=flag_path,
                alt_next_run_path=next_run_path,
                alt_shield_state_path=shield_state_path,
                alt_error_retry_delay=5.0,
                poll_interval=1.0,
            )
            self.assertEqual(rc, 0)
            self.assertEqual([args for _, args in alt_spawns], [[], ['--activate-shield'], ['--activate-shield'], []])

            # Case B: Exhausted retries clear pending_shield_request and apply >= 300s cooldown (shield_retry_not_before)
            mono[0] = 0.0
            now_ep[0] = datetime(2026, 12, 22, 14, 0, 0, tzinfo=jst).timestamp()
            exhaust_spawns = []

            def exhaust_spawn(cmd, cwd, env):
                args_tail = list(cmd[2:])
                exhaust_spawns.append((mono[0], args_tail))
                n = len(exhaust_spawns)
                if n == 1:
                    with open(flag_path, 'w', encoding='utf-8') as f:
                        f.write('activate_shield\n')
                    return _FakeProc('alt_main.py', mono[0] + 2.0, supervisor.EXIT_ALT_RESCHEDULE, lambda: mono[0])
                if n in (2, 3):
                    return _FakeProc('alt_main.py', mono[0] + 2.0, supervisor.EXIT_ALT_ERROR_RETRY, lambda: mono[0])
                return _FakeProc('alt_main.py', mono[0] + 1.0, 0, lambda: mono[0])

            rc_ex = supervisor._run_supervisor_inner(
                supervisor.parse_args(['--alt-only']),
                spawn_child=exhaust_spawn,
                is_mocked_spawn=True,
                repo_root=repo,
                sleep_fn=fake_sleep,
                clock_fn=lambda: mono[0],
                now_epoch_fn=lambda: now_ep[0],
                alt_reboot_flag_path=flag_path,
                alt_next_run_path=next_run_path,
                alt_shield_state_path=shield_state_path,
                alt_error_retry_delay=5.0,
                poll_interval=1.0,
            )
            self.assertEqual(rc_ex, 0)
            self.assertEqual(len(exhaust_spawns), 4)
            self.assertEqual(exhaust_spawns[0][1], [])
            self.assertEqual(exhaust_spawns[1][1], ['--activate-shield'])
            self.assertEqual(exhaust_spawns[2][1], ['--activate-shield'])
            self.assertEqual(exhaust_spawns[3][1], [])  # Cleared after retry exhaustion
            self.assertGreaterEqual(exhaust_spawns[3][0] - exhaust_spawns[2][0], 7200.0)

            # Case C: Linked main EXIT_REBOOT (42) preserves pending_shield_request
            mono[0] = 0.0
            now_ep[0] = datetime(2026, 12, 22, 14, 0, 0, tzinfo=jst).timestamp()
            linked_spawns = []
            main_count = [0]

            def linked_reboot_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                args_tail = list(cmd[2:])
                linked_spawns.append((mono[0], script, args_tail))
                if script == 'main.py':
                    main_count[0] += 1
                    if main_count[0] == 1:
                        with open(flag_path, 'w', encoding='utf-8') as f:
                            f.write('activate_shield\n')
                        return _FakeProc('main.py', mono[0] + 1.0, supervisor.EXIT_REBOOT, lambda: mono[0])
                    return _FakeProc('main.py', mono[0] + 10.0, 0, lambda: mono[0])
                return _FakeProc('alt_main.py', mono[0] + 1.0, 0, lambda: mono[0])

            rc_ln = supervisor._run_supervisor_inner(
                supervisor.parse_args(['-s']),
                spawn_child=linked_reboot_spawn,
                is_mocked_spawn=True,
                repo_root=repo,
                sleep_fn=fake_sleep,
                clock_fn=lambda: mono[0],
                now_epoch_fn=lambda: now_ep[0],
                alt_reboot_delay=600.0,
                alt_reboot_flag_path=flag_path,
                alt_next_run_path=next_run_path,
                alt_shield_state_path=shield_state_path,
                poll_interval=0.5,
            )
            self.assertEqual(rc_ln, 0)
            alt_ln = [s for s in linked_spawns if s[1] == 'alt_main.py']
            self.assertTrue(alt_ln)
            self.assertEqual(alt_ln[-1][2], ['--activate-shield'])

    def test_graceful_supervisor_stop_nonblocking_mid_loop_and_busy_phase_extension(self):
        jst = timezone(timedelta(hours=9))
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._make_isolated_repo(
                tmp,
                "ACCOUNTS = [{'user_id': 'alt1', 'mode': 'alt', 'interval_hours': 2, 'auto_shield': {'enabled': False}}]\n",
            )
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            shield_state_path = os.path.join(tmp, 'shield_state.json')
            alt_stop_path = os.path.join(tmp, 'alt.supervisor_stop')
            alt_busy_path = os.path.join(tmp, 'alt.supervisor_busy')
            main_stop_path = os.path.join(tmp, 'main.supervisor_stop')
            main_busy_path = os.path.join(tmp, 'main.supervisor_busy')

            mono = [0.0]
            now_ep = [datetime(2026, 12, 22, 14, 0, 0, tzinfo=jst).timestamp()]
            procs = []
            spawns = []
            main_ticks_while_alt_stopping = []

            def busy_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                args_tail = list(cmd[2:])
                spawns.append((mono[0], script, args_tail))
                if script == 'main.py':
                    p = _FakeProc('main.py', 90.0, 0, lambda: mono[0])
                    procs.append(p)
                    return p
                if len([s for s in spawns if s[1] == 'alt_main.py']) == 1:
                    with open(alt_busy_path, 'w', encoding='utf-8') as f:
                        json.dump({'phase': 'vs_capture'}, f)
                    p = _FakeProc('alt_main.py', 60.0, supervisor.EXIT_ALT_RESCHEDULE, lambda: mono[0])
                    procs.append(p)
                    return p
                p = _FakeProc('alt_main.py', mono[0] + 2.0, 0, lambda: mono[0])
                procs.append(p)
                return p

            def fake_sleep(dt):
                mono[0] += dt
                now_ep[0] += dt
                if 1.9 <= mono[0] <= 2.1 and len([s for s in spawns if s[1] == 'alt_main.py']) == 1:
                    if not os.path.exists(flag_path):
                        with open(flag_path, 'w', encoding='utf-8') as f:
                            f.write('activate_shield\n')
                if 35.0 <= mono[0] <= 55.0:
                    main_ticks_while_alt_stopping.append(mono[0])
                if mono[0] >= 59.5 and os.path.exists(alt_busy_path):
                    os.remove(alt_busy_path)

            rc = supervisor._run_supervisor_inner(
                supervisor.parse_args(['-s']),
                spawn_child=busy_spawn,
                is_mocked_spawn=True,
                repo_root=repo,
                sleep_fn=fake_sleep,
                clock_fn=lambda: mono[0],
                now_epoch_fn=lambda: now_ep[0],
                alt_reboot_delay=0.0,
                alt_reboot_flag_path=flag_path,
                alt_next_run_path=next_run_path,
                alt_shield_state_path=shield_state_path,
                alt_stop_flag_path=alt_stop_path,
                alt_busy_flag_path=alt_busy_path,
                main_stop_flag_path=main_stop_path,
                main_busy_flag_path=main_busy_path,
                poll_interval=1.0,
            )
            self.assertEqual(rc, 0)
            self.assertTrue(main_ticks_while_alt_stopping)
            self.assertFalse(any(p.terminated or p.killed for p in procs))
            alt_spawns = [s for s in spawns if s[1] == 'alt_main.py']
            self.assertEqual(len(alt_spawns), 2)
            self.assertGreaterEqual(alt_spawns[1][0], 60.0)
            self.assertEqual(alt_spawns[1][2], ['--activate-shield'])
            self.assertFalse(os.path.exists(alt_stop_path))
            self.assertFalse(os.path.exists(alt_busy_path))

            # Synchronous _stop_child extends past 30s for 'dig' and escalates only at 480s timeout
            mono_s = [0.0]
            with open(main_busy_path, 'w', encoding='utf-8') as f:
                json.dump({'phase': 'dig'}, f)
            stuck_proc = _FakeProc('main.py', None, None, lambda: mono_s[0])
            child = supervisor._ChildState(
                'main',
                os.path.join(repo, 'main.py'),
                True,
                True,
                5.0,
                stop_flag_path=main_stop_path,
                busy_flag_path=main_busy_path,
            )
            child.proc = stuck_proc
            supervisor._stop_child(
                child,
                clock_fn=lambda: mono_s[0],
                sleep_fn=lambda dt: mono_s.__setitem__(0, mono_s[0] + dt),
            )
            self.assertGreaterEqual(mono_s[0], supervisor.SUPERVISOR_PROTECTED_STOP_TIMEOUT)
            self.assertTrue(stuck_proc.terminated)

    def test_wave45_shield_config_parity_suppression_and_graceful_stop_rc0(self):
        jst = timezone(timedelta(hours=9))
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Top-level AUTO_SHIELD is ignored; bool shorthand on acc['shield'] works
            repo_bool = self._make_isolated_repo(
                tmp,
                "AUTO_SHIELD = {'enabled': True}\n"
                "ACCOUNTS = [{'user_id': 'alt1', 'mode': 'alt', 'shield': False}]\n",
            )
            cfg_path = os.path.join(repo_bool, 'config.py')
            cfg_res = supervisor._load_alt_shield_config(cfg_path)
            self.assertFalse(cfg_res['enabled'])

            with open(cfg_path, 'w', encoding='utf-8') as f:
                f.write(
                    "ACCOUNTS = [{'user_id': 'alt1', 'mode': 'alt', 'shield': True}]\n"
                )
            supervisor._CONFIG_CACHE.clear()
            cfg_res2 = supervisor._load_alt_shield_config(cfg_path)
            self.assertTrue(cfg_res2['enabled'])

            # 2. Out-of-window Mon-Fri does NOT call _load_shield_state
            shield_state_path = os.path.join(tmp, 'shield_state.json')
            tue_1400 = datetime(2026, 12, 22, 14, 0, 0, tzinfo=jst).timestamp()
            with unittest.mock.patch.object(
                supervisor,
                '_load_shield_state',
                side_effect=AssertionError('must not read shield_state outside window'),
            ):
                self.assertFalse(
                    supervisor._has_due_alt_shield(cfg_path, shield_state_path, tue_1400, allow_pre_wait=False)
                )

            # 3. Suppressed slot in shield_state.json prevents due promotion (permanent & future next_retry_at)
            sat_1400_dt = datetime(2026, 12, 26, 14, 0, 0, tzinfo=jst)
            with open(shield_state_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'version': 1,
                    'completed_slots': {},
                    'suppressed_slots': {
                        'shield:2026-12-26': {'reason': 'no_usable_shield', 'next_retry_at': None},
                    },
                }, f)
            self.assertFalse(
                supervisor._has_due_alt_shield(
                    cfg_path, shield_state_path, sat_1400_dt.timestamp(), allow_pre_wait=False
                )
            )

            with open(shield_state_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'version': 1,
                    'completed_slots': {},
                    'suppressed_slots': {
                        'shield:2026-12-26': {
                            'reason': 'transient_failure',
                            'next_retry_at': (sat_1400_dt + timedelta(minutes=10)).isoformat(),
                        },
                    },
                }, f)
            self.assertFalse(
                supervisor._has_due_alt_shield(
                    cfg_path, shield_state_path, sat_1400_dt.timestamp(), allow_pre_wait=False
                )
            )
            self.assertTrue(
                supervisor._has_due_alt_shield(
                    cfg_path,
                    shield_state_path,
                    (sat_1400_dt + timedelta(minutes=11)).timestamp(),
                    allow_pre_wait=False,
                )
            )

            # 4. Graceful stop rc=0 on running --activate-shield preserves pending_shield_request
            with open(cfg_path, 'w', encoding='utf-8') as f:
                f.write("ACCOUNTS = [{'user_id': 'alt1', 'mode': 'alt', 'auto_shield': {'enabled': False}}]\n")
            supervisor._CONFIG_CACHE.clear()
            flag_path = os.path.join(tmp, '.reboot_alt')
            next_run_path = os.path.join(tmp, '.next_run')
            alt_stop_path = os.path.join(tmp, '.supervisor_stop')
            mono = [0.0]
            now_ep = [tue_1400]
            alt_spawns = []

            def rc0_spawn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                args_tail = list(cmd[2:])
                if script == 'alt_main.py':
                    alt_spawns.append(args_tail)
                    n = len(alt_spawns)
                    if n == 1:
                        # Trigger manual activate_shield while alt #1 is running
                        with open(flag_path, 'w', encoding='utf-8') as f:
                            f.write('activate_shield\n')
                        return _FakeProc('alt_main.py', mono[0] + 2.0, 0, lambda: mono[0])
                    if n == 2:
                        # Alt #2 starts with --activate-shield, then gets graceful-stopped by another reboot trigger
                        # and exits rc=0 (interrupted before completing) -> must STILL preserve pending_shield_request!
                        with open(flag_path, 'w', encoding='utf-8') as f:
                            f.write('reboot\n')
                        return _FakeProc('alt_main.py', mono[0] + 2.0, 0, lambda: mono[0])
                    if n == 3:
                        return _FakeProc('alt_main.py', mono[0] + 1.0, supervisor.EXIT_ALT_RESCHEDULE, lambda: mono[0])
                    return _FakeProc('alt_main.py', mono[0] + 1.0, 0, lambda: mono[0])
                return _FakeProc('main.py', mono[0] + 1.0, 0, lambda: mono[0])

            def fake_sleep(dt):
                mono[0] += dt
                now_ep[0] += dt

            rc = supervisor._run_supervisor_inner(
                supervisor.parse_args(['--alt-only']),
                spawn_child=rc0_spawn,
                is_mocked_spawn=True,
                repo_root=repo_bool,
                sleep_fn=fake_sleep,
                clock_fn=lambda: mono[0],
                now_epoch_fn=lambda: now_ep[0],
                alt_reboot_flag_path=flag_path,
                alt_next_run_path=next_run_path,
                alt_shield_state_path=shield_state_path,
                alt_stop_flag_path=alt_stop_path,
                poll_interval=1.0,
            )
            self.assertEqual(rc, 0)
            # Spawn 2 had --activate-shield, got interrupted with rc=0 by reboot trigger -> Spawn 3 STILL carries --activate-shield!
            self.assertEqual(alt_spawns[:2], [[], ['--activate-shield']])
            self.assertIn('--activate-shield', alt_spawns[2])

    def test_wave55c_prepare_alt_retry_args_preserves_combined_shield_priority(self):
        child = supervisor._ChildState(
            name='alt',
            script_path='alt_main.py',
            handles_reboot_codes=False,
            auto_start=False,
            backoff=5.0,
        )
        child.error_retry_count = 1
        child.last_launch_args = [
            '--run-dsb-records', 'sat_results', '--activate-shield', '--shield-priority', '12,8'
        ]
        supervisor._prepare_alt_retry_args(child)
        self.assertEqual(
            child.next_launch_args,
            ['--run-dsb-records', 'sat_results', '--activate-shield', '--shield-priority', '12,8'],
        )


if __name__ == '__main__':
    unittest.main()
