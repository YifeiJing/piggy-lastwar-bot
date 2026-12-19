# -*- coding: utf-8 -*-
"""Deterministic unit tests for the stdlib-only process supervisor (no subprocesses/sleep)."""
import ast
import os
import sys
import unittest

import supervisor


class TestSupervisor(unittest.TestCase):
    def test_stdlib_only_no_heavy_imports(self):
        src_path = os.path.abspath(supervisor.__file__)
        with open(src_path, 'r', encoding='utf-8') as f:
            tree = ast.parse(f.read(), filename=src_path)

        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split('.')[0])

        allowed_stdlib = {'argparse', 'datetime', 'os', 'subprocess', 'sys', 'time'}
        forbidden_heavy = {'cv2', 'numpy', 'rapidocr', 'telegram', 'main', 'telegram_controller'}
        self.assertTrue(imported.issubset(allowed_stdlib), f'Unexpected imports: {imported - allowed_stdlib}')
        self.assertTrue(imported.isdisjoint(forbidden_heavy), f'Heavy imports found: {imported & forbidden_heavy}')

    def test_parse_args_defaults_and_flags(self):
        defaults = supervisor.parse_args([])
        self.assertFalse(defaults.start)
        self.assertFalse(defaults.no_crash_restart)
        self.assertEqual(defaults.min_backoff, 5.0)
        self.assertEqual(defaults.max_backoff, 60.0)
        self.assertEqual(defaults.stable_seconds, 60.0)

        short = supervisor.parse_args(['-s'])
        self.assertTrue(short.start)

        custom = supervisor.parse_args([
            '--start',
            '--no-crash-restart',
            '--min-backoff', '2.5',
            '--max-backoff', '30',
            '--stable-seconds', '120',
        ])
        self.assertTrue(custom.start)
        self.assertTrue(custom.no_crash_restart)
        self.assertEqual(custom.min_backoff, 2.5)
        self.assertEqual(custom.max_backoff, 30.0)
        self.assertEqual(custom.stable_seconds, 120.0)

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
        # Sequence: crash (backoff 5->10), explicit 43 (-s + reset backoff),
        # explicit 42 (paused + reset backoff), crash (should use min_backoff=5.0 again), exit 0.
        outcomes = [1, supervisor.EXIT_REBOOT_START, supervisor.EXIT_REBOOT, 1, 0]
        cmds = []
        sleeps = []
        now = [0.0]

        def fake_clock():
            return now[0]

        def fake_runner(cmd, cwd, env):
            self.assertEqual(env.get('BOT_SUPERVISED'), '1')
            cmds.append(list(cmd))
            now[0] += 5.0  # short uptime (< stable_seconds)
            return outcomes.pop(0)

        args = supervisor.parse_args(['--min-backoff', '5', '--max-backoff', '60', '--stable-seconds', '60'])
        rc = supervisor.run_supervisor(args, runner=fake_runner, sleep_fn=sleeps.append, clock_fn=fake_clock)

        self.assertEqual(rc, 0)
        self.assertEqual(len(cmds), 5)
        # 1st launch: paused -> crash -> sleeps 5.0
        self.assertNotIn('-s', cmds[0])
        # 2nd launch: still paused -> returns 43 -> sleeps 1.0 (settle) & flips to -s + resets backoff
        self.assertNotIn('-s', cmds[1])
        # 3rd launch: auto-start (-s) -> returns 42 -> sleeps 1.0 (settle) & flips to paused + resets backoff
        self.assertIn('-s', cmds[2])
        # 4th launch: paused -> crash -> sleeps 5.0 (proves backoff was reset)
        self.assertNotIn('-s', cmds[3])
        # 5th launch: paused -> returns 0
        self.assertNotIn('-s', cmds[4])
        self.assertEqual(
            sleeps,
            [5.0, supervisor.REBOOT_SETTLE_SECONDS, supervisor.REBOOT_SETTLE_SECONDS, 5.0],
        )

    def test_crash_exponential_backoff_cap_preserves_mode_and_resets_after_stable_run(self):
        # (exit_code, simulated_uptime_seconds)
        runs = [
            (1, 10.0),   # crash 1 -> delay 5.0, next backoff 10.0
            (1, 10.0),   # crash 2 -> delay 10.0, next backoff 15.0 (capped)
            (1, 10.0),   # crash 3 -> delay 15.0 (capped)
            (1, 10.0),   # crash 4 -> delay 15.0 (stays capped)
            (2, 65.0),   # stable run (>= 60s) then crash -> resets to min_backoff 5.0
            (0, 10.0),   # clean exit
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
        rc = supervisor.run_supervisor(args, runner=fake_runner, sleep_fn=sleeps.append, clock_fn=fake_clock)

        self.assertEqual(rc, 0)
        self.assertEqual(sleeps, [5.0, 10.0, 15.0, 15.0, 5.0])
        # Every single relaunch preserved -s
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
            supervisor.run_supervisor(args, runner=interrupting_runner, sleep_fn=lambda _: None),
            0,
        )

        def interrupting_sleep(_delay):
            raise KeyboardInterrupt()

        self.assertEqual(
            supervisor.run_supervisor(
                args,
                runner=lambda cmd, cwd, env: supervisor.EXIT_REBOOT,
                sleep_fn=interrupting_sleep,
            ),
            0,
        )


if __name__ == '__main__':
    unittest.main()
