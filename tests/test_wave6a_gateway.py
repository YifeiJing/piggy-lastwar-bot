# -*- coding: utf-8 -*-
"""Wave 6A tests: AST zero-heavy-import guard, local IPC, MainIPCBridge, TelegramGateway, and 3-child Supervisor."""
import ast
import asyncio
import base64
import json
import os
import tempfile
import threading
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

import core.ipc as ipc_mod
import core.logger as logger_mod
import main as main_mod
import supervisor
import tg_gateway as gw_mod
from core.main_ipc import MainIPCBridge


class _FakeMsg:
    def __init__(self):
        self.replies = []

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)


class _FakeBot:
    def __init__(self):
        self.messages = []
        self.photos = []

    async def send_message(self, chat_id, text, **kwargs):
        self.messages.append((chat_id, text))

    async def send_photo(self, chat_id, photo, caption=None, **kwargs):
        data = photo.read() if hasattr(photo, 'read') else photo
        self.photos.append((chat_id, data, caption))


class _FakeStats:
    def format_stats(self):
        return 'Stats: digs=3'


class _FakeOCR:
    def extract_texts(self, img):
        return ['Hello', 'World']

    def check_text_exists(self, img, target):
        return target.lower() == 'shield'


class _FakeEngine:
    def __init__(self, uid='acct1'):
        self.user_id = uid
        self.status = 'running'
        self.stats = _FakeStats()
        self.ocr_engine = _FakeOCR()
        self.exit_event = threading.Event()
        self.kill_event = threading.Event()
        self.current_task = None
        self._notifier = None
        self.calls = []
        self.rally_ds_name = '末日領主'
        self._account_ds_name_default = '末日領主'

    def start_loop(self):
        self.calls.append(('start_loop',))

    def stop_loop(self):
        self.calls.append(('stop_loop',))

    def pause(self):
        self.calls.append(('pause',))

    def resume(self):
        self.calls.append(('resume',))

    def kill_task(self):
        self.calls.append(('kill_task',))

    def run_task(self, task, **kwargs):
        self.calls.append(('run_task', task, kwargs))

    def queue_task(self, task, **kwargs):
        self.calls.append(('queue_task', task, kwargs))

    def enable_task(self, task):
        self.calls.append(('enable_task', task))

    def disable_task(self, task):
        self.calls.append(('disable_task', task))

    def reset_stats(self, today_only=False):
        self.calls.append(('reset_stats', today_only))

    def format_settings(self):
        return 'Settings: OK'

    def format_tasks(self):
        return 'Tasks: dig, help'

    def format_squads(self, refresh=False):
        self.calls.append(('format_squads', refresh))
        return 'Squads: 1 idle'

    def build_squad_preview(self):
        return np.zeros((32, 32, 3), dtype=np.uint8)

    def set_rally_squads(self, code, squads):
        self.calls.append(('set_rally_squads', code, squads))
        return True

    def set_daily_de(self, enabled, target=None):
        self.calls.append(('set_daily_de', enabled, target))
        return True

    def set_rally_ds_name(self, name):
        self.calls.append(('set_rally_ds_name', name))
        self.rally_ds_name = name or self._account_ds_name_default
        return True

    def set_daily_ds(self, target):
        self.calls.append(('set_daily_ds', target))
        return True

    def set_daily_dw(self, enabled):
        self.calls.append(('set_daily_dw', enabled))

    def format_de_status(self):
        return 'DE status'

    def format_ds_status(self):
        return 'DS status'

    def format_dw_status(self):
        return 'DW status'

    def set_DE_preference(self, enabled, *levels):
        self.calls.append(('set_DE', enabled, levels))
        return True

    def set_DS_preference(self, enabled, *levels):
        self.calls.append(('set_DS', enabled, levels))
        return True

    def set_DW_preference(self, enabled, *levels):
        self.calls.append(('set_DW', enabled, levels))
        return True

    def set_ZB_preference(self, enabled, level):
        self.calls.append(('set_ZB', enabled, level))
        return True

    def set_ZB_any_squad_level(self, level):
        self.calls.append(('set_ZB_any', level))
        return True

    def format_zb_lead_levels(self):
        return 'ZB leads: none'

    def set_ZB_lead_level(self, lead_name, level):
        self.calls.append(('set_ZB_lead', lead_name, level))
        return True

    def set_ZB_whitelist(self, enabled, name):
        self.calls.append(('set_ZB_whitelist', enabled, name))

    def set_dig_strategy(self, strategy):
        self.calls.append(('set_dig_strategy', strategy))

    def set_cycle_interval(self, val):
        self.calls.append(('set_cycle_interval', val))
        return True

    def format_recover_status(self):
        return 'Recover: safe'

    def set_recover_mode(self, mode):
        self.calls.append(('set_recover_mode', mode))
        return mode in ('off', 'safe', 'full')

    def format_alliance_gather_status(self):
        return 'AlliGather: on'

    def set_alliance_gather_squads(self, squads):
        self.calls.append(('set_alliance_gather_squads', squads))
        return True

    def format_gather_status(self):
        return 'Gather: off'

    def format_monday_gather_status(self):
        return 'Monday gather: on'

    def set_monday_gather(self, val):
        self.calls.append(('set_monday_gather', val))

    def set_pause_gather_sat(self, val):
        self.calls.append(('set_pause_gather_sat', val))

    def set_daily_gather_recall(self, val):
        self.calls.append(('set_daily_gather_recall', val))

    def set_gather_squads(self, squads):
        self.calls.append(('set_gather_squads', squads))
        return True

    def set_gather_levels(self, levels):
        self.calls.append(('set_gather_levels', levels))
        return True


class _FakeDriver:
    def __init__(self):
        self.calls = []
        self.screenshot_hook = None

    def screenshot(self):
        self.calls.append(('screenshot',))
        if self.screenshot_hook is not None:
            self.screenshot_hook()
        return np.full((64, 64, 3), 120, dtype=np.uint8)

    def tap(self, x, y):
        self.calls.append(('tap', x, y))

    def swipe(self, x1, y1, x2, y2, duration):
        self.calls.append(('swipe', x1, y1, x2, y2, duration))

    def press_back(self):
        self.calls.append(('press_back',))


class TestWave6AAstGuards(unittest.TestCase):
    def test_tg_gateway_zero_heavy_imports(self):
        repo_root = os.path.dirname(os.path.abspath(gw_mod.__file__))
        forbidden_heavy = {
            'cv2', 'numpy', 'rapidocr', 'rapidocr_onnxruntime', 'onnxruntime', 'PIL',
            'alt_main', 'main', 'telegram_controller',
            'core.engine', 'core.adb_driver', 'core.mumu_driver', 'core.main_ipc',
            'tasks', 'vision',
        }
        allowed_core_submodules = {
            'core.atomic_io',
            'core.alt_schedule',
            'core.gather_levels',
            'core.ipc',
            'core.logger',
            'core.shield_schedule',
            'core.telegram_iam',
        }

        def _collect_top_and_fn_imports(py_path: str):
            with open(py_path, 'r', encoding='utf-8') as f:
                tree = ast.parse(f.read(), filename=py_path)
            mods = set()
            is_logger = os.path.abspath(py_path) == os.path.abspath(logger_mod.__file__)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and is_logger and node.name == 'save_capture':
                    # Lazy `import cv2` inside save_capture() is permitted; tg_gateway never calls it
                    continue
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mods.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods.add(node.module)
            if is_logger:
                # Explicitly verify top-level of core/logger.py has zero cv2/numpy imports
                top_mods = set()
                for stmt in tree.body:
                    if isinstance(stmt, ast.Import):
                        for alias in stmt.names:
                            top_mods.add(alias.name)
                    elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                        top_mods.add(stmt.module)
                self.assertNotIn('cv2', top_mods)
                self.assertNotIn('numpy', top_mods)
                return top_mods
            return mods

        checked = [os.path.abspath(gw_mod.__file__)]
        visited = set()
        while checked:
            cur = checked.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for mod in _collect_top_and_fn_imports(cur):
                top = mod.split('.')[0]
                self.assertNotIn(mod, forbidden_heavy, f'Forbidden import {mod!r} in {cur}')
                self.assertNotIn(top, forbidden_heavy, f'Forbidden top import {top!r} in {cur}')
                if mod.startswith('core.'):
                    self.assertIn(mod, allowed_core_submodules, f'Non-whitelisted core import {mod!r} in {cur}')
                    checked.append(os.path.join(repo_root, *mod.split('.')) + '.py')

    def test_core_ipc_pure_stdlib(self):
        ipc_path = os.path.abspath(ipc_mod.__file__)
        with open(ipc_path, 'r', encoding='utf-8') as f:
            tree = ast.parse(f.read(), filename=ipc_path)
        allowed = {
            'hmac', 'json', 'os', 'secrets', 'socket', 'socketserver', 'struct', 'threading', 'typing',
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split('.')[0], allowed)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split('.')[0], allowed)


class TestLocalIPCTransport(unittest.TestCase):
    def test_rpc_roundtrip_auth_errors_and_timeout(self):
        token = ipc_mod.generate_ipc_token()
        slow_gate = threading.Event()
        srv = ipc_mod.LocalIPCServer(
            token=token,
            handlers={
                'echo': lambda p: {'got': p.get('msg'), 'blob_len': len(p.get('blob', ''))},
                'boom': lambda p: (_ for _ in ()).throw(RuntimeError('kaboom')),
                'slow': lambda p: (slow_gate.wait(2.0), {'done': True})[1],
            },
            port=0,
        )
        port = srv.start()
        try:
            client = ipc_mod.LocalIPCClient(port=port, token=token, default_timeout=2.0)
            big_blob = base64.b64encode(b'\xff\xd8\xff' + b'x' * 200_000).decode('ascii')
            res = client.call('echo', {'msg': 'hi', 'blob': big_blob})
            self.assertEqual(res['got'], 'hi')
            self.assertEqual(res['blob_len'], len(big_blob))

            bad_client = ipc_mod.LocalIPCClient(port=port, token='wrong-token', default_timeout=2.0)
            with self.assertRaises(ipc_mod.IPCAuthError):
                bad_client.call('echo', {'msg': 'nope'})

            with self.assertRaises(ipc_mod.IPCRemoteError):
                client.call('missing.method')

            with self.assertRaises(ipc_mod.IPCRemoteError):
                client.call('boom')

            with self.assertRaises(ipc_mod.IPCTimeoutError):
                client.call('slow', timeout=0.15)
            slow_gate.set()
        finally:
            srv.stop()

        # After stop, calls raise IPCUnavailableError (Windows loopback takes ~1s for ECONNREFUSED)
        with self.assertRaises(ipc_mod.IPCUnavailableError):
            client.call('echo', timeout=3.0)


class TestGatewayAndBridgeIntegration(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.token = ipc_mod.generate_ipc_token()
        self.eng1 = _FakeEngine('acct1')
        self.eng2 = _FakeEngine('acct2')
        self.drv1 = _FakeDriver()
        self.drv2 = _FakeDriver()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_command_spec_menu_and_hidden_aliases(self):
        gw = gw_mod.TelegramGateway(
            main_uids=['acct1', 'acct2'],
            chat_access={100: 'admin', 200: ['acct1']},
            allowed_chats=[],
            build_app=False,
        )
        default_cmds = {c.command for c in gw.build_bot_commands(0)}
        admin_cmds = {c.command for c in gw.build_bot_commands(100)}
        user_cmds = {c.command for c in gw.build_bot_commands(200)}

        self.assertIn('shield', default_cmds)
        self.assertNotIn('shield_alt', default_cmds)
        self.assertNotIn('shield_alt', admin_cmds)
        self.assertNotIn('setzbwhitelist', admin_cmds)
        self.assertNotIn('clearstats', admin_cmds)
        self.assertIn('reboot', admin_cmds)
        self.assertIn('set', admin_cmds)
        self.assertNotIn('reboot', user_cmds)
        self.assertNotIn('users', user_cmds)
        self.assertIn('users', admin_cmds)
        self.assertIn('/shield_alt', gw_mod.COMMAND_SPEC_BY_CMD)
        self.assertIn('/setzbwhitelist', gw_mod.COMMAND_SPEC_BY_CMD)
        self.assertIn('/clearstats', gw_mod.COMMAND_SPEC_BY_CMD)

    def test_local_commands_and_friendly_offline_reply_when_main_down(self):
        db_path = os.path.join(self.tmpdir.name, 'activity.db')
        cap_dir = os.path.join(self.tmpdir.name, 'captures')
        os.makedirs(cap_dir, exist_ok=True)
        # Seed activity record + valid JPEG header capture
        lg = logger_mod.ActivityLogger(db_path=db_path, user_id='acct1')
        try:
            rec_id = lg.log_dig(capture='dig_test.jpg')
        finally:
            lg.close()
        with open(os.path.join(cap_dir, 'dig_test.jpg'), 'wb') as f:
            f.write(b'\xff\xd8\xff\xe0TESTJPEG')

        unused_port = ipc_mod.allocate_loopback_port()
        gw = gw_mod.TelegramGateway(
            ipc_token=self.token,
            main_port=unused_port,
            tg_port=None,
            main_uids=['acct1'],
            chat_access={100: 'admin'},
            allowed_chats=[],
            capture_dir=cap_dir,
            db_path=db_path,
            build_app=False,
        )
        fake_bot = _FakeBot()
        gw.application = MagicMock(bot=fake_bot)

        async def _run():
            msg = _FakeMsg()
            # Main IPC command returns immediate friendly offline notice
            await gw._dispatch('/start', [], msg, 100)
            self.assertEqual(msg.replies[-1], gw_mod.MAIN_OFFLINE_REPLY)

            # /users still works locally when main is offline
            await gw._dispatch('/users', [], msg, 100)
            self.assertIn('offline/restarting', msg.replies[-1])

            # /history and /record work locally without cv2 or main.py
            await gw._dispatch('/history', ['5'], msg, 100)
            self.assertIn('dig', msg.replies[-1])

            await gw._dispatch('/record', [str(rec_id)], msg, 100)
            self.assertEqual(len(fake_bot.photos), 1)
            self.assertTrue(fake_bot.photos[0][1].startswith(b'\xff\xd8\xff'))

            # /status alt works locally
            with patch.object(gw_mod, 'format_alt_status_report_pure', return_value='ALT_STATUS_OK'):
                await gw._dispatch('/status', ['alt'], msg, 100)
                self.assertEqual(msg.replies[-1], 'ALT_STATUS_OK')

            # /shield alt writes trigger file locally when supervised
            trig = os.path.join(self.tmpdir.name, '.reboot_alt')
            with patch.dict(os.environ, {'BOT_SUPERVISED': '1'}), \
                 patch.object(gw_mod, '_reboot_alt_trigger_path', return_value=trig):
                await gw._dispatch('/shield', ['alt', '12,8'], msg, 100)
            with open(trig, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read().strip(), 'activate_shield:12,8')

            # /reboot falls back to writing logs/.reboot_main when main is offline
            main_trig = os.path.join(self.tmpdir.name, '.reboot_main')
            with patch.dict(os.environ, {'BOT_SUPERVISED': '1'}), \
                 patch.object(gw_mod, '_reboot_main_trigger_path', return_value=main_trig):
                await gw._dispatch('/reboot', ['start'], msg, 100)
            with open(main_trig, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read().strip(), 'start')

            # /reboot main & /reboot main paused fall back to main_start / main_paused
            with patch.dict(os.environ, {'BOT_SUPERVISED': '1'}), \
                 patch.object(gw_mod, '_reboot_main_trigger_path', return_value=main_trig):
                await gw._dispatch('/reboot', ['main'], msg, 100)
            with open(main_trig, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read().strip(), 'main_start')
            self.assertIn('main only', msg.replies[-1])

            with patch.dict(os.environ, {'BOT_SUPERVISED': '1'}), \
                 patch.object(gw_mod, '_reboot_main_trigger_path', return_value=main_trig):
                await gw._dispatch('/reboot', ['main', 'paused'], msg, 100)
            with open(main_trig, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read().strip(), 'main_paused')

            # /reboot tg requests gateway exit 42 without touching main
            await gw._dispatch('/reboot', ['tg'], msg, 100)
            self.assertEqual(gw.exit_code, gw_mod.EXIT_REBOOT)
            self.assertTrue(gw._stop_requested)

        asyncio.run(_run())
        gw._close_activity_loggers()

    def test_live_ipc_commands_nonblocking_kill_and_outbound_iam(self):
        cap_dir = os.path.join(self.tmpdir.name, 'captures')
        os.makedirs(cap_dir, exist_ok=True)
        with open(os.path.join(cap_dir, 'reward.jpg'), 'wb') as f:
            f.write(b'\xff\xd8\xff\xe0REWARD')

        gw = gw_mod.TelegramGateway(
            ipc_token=self.token,
            main_port=None,
            tg_port=0,
            main_uids=['acct1', 'acct2'],
            chat_access={100: 'admin', 200: ['acct1'], 300: ['acct2']},
            allowed_chats=[],
            capture_dir=cap_dir,
            build_app=False,
        )
        tg_port = gw.start_ipc_server()

        bridge = MainIPCBridge(
            {'acct1': self.eng1, 'acct2': self.eng2},
            {'acct1': self.drv1, 'acct2': self.drv2},
            ipc_token=self.token,
            main_port=0,
            tg_port=tg_port,
            capture_dir=cap_dir,
        )
        main_port = bridge.start_background()
        gw._main_client = ipc_mod.LocalIPCClient(port=main_port, token=self.token, default_timeout=10.0)
        fake_bot = _FakeBot()
        gw.application = MagicMock(bot=fake_bot)

        try:
            async def _run():
                loop = asyncio.get_running_loop()
                with gw._loop_lock:
                    gw._loop = loop

                msg = _FakeMsg()
                # Multi-user chat 100 selects acct1
                await gw._dispatch('/setuser', ['acct1'], msg, 100)
                self.assertIn('acct1', msg.replies[-1])

                # Basic control & settings proxy
                await gw._dispatch('/start', [], msg, 100)
                await gw._dispatch('/setalli_gather', ['1', '2'], msg, 100)
                await gw._dispatch('/setgather', ['levels', '6,10'], msg, 100)
                await gw._dispatch('/setds', ['name', '鐵血戰車'], msg, 100)
                await gw._dispatch('/shield', ['main', '12,8'], msg, 100)
                from datetime import datetime, timedelta, timezone
                _jst = timezone(timedelta(hours=9))
                gw._dsb_now_jst = lambda: datetime(2027, 1, 1, 12, 0, tzinfo=_jst)  # Fri 12:00 (members valid)
                await gw._dispatch('/record_dsb', ['acct2', 'members', 'test'], msg, 100)
                gw._dsb_now_jst = lambda: datetime(2026, 12, 30, 20, 0, tzinfo=_jst)  # Wed 20:00 (signup valid)
                await gw._dispatch('/record_dsb', ['acct1', 'signup'], msg, 100)
                await gw._dispatch('/squads', [], msg, 100)

                self.assertIn(('start_loop',), self.eng1.calls)
                self.assertIn(('set_alliance_gather_squads', [1, 2]), self.eng1.calls)
                self.assertIn(('set_gather_levels', [10, 9, 8, 7, 6]), self.eng1.calls)
                self.assertIn(('set_rally_ds_name', '鐵血戰車'), self.eng1.calls)
                self.assertIn(('queue_task', 'shield', {'shield_priority': [12, 8]}), self.eng1.calls)
                self.assertIn(('queue_task', 'dsb_records', {'dsb_slot': 'members', 'dsb_test': True}), self.eng2.calls)
                self.assertIn(('queue_task', 'dsb_records', {'dsb_slot': 'signup', 'dsb_test': False}), self.eng1.calls)

                # Non-blocking /kill while slow screenshot holds _screenshot_guard()
                ss_entered = threading.Event()
                ss_release = threading.Event()

                def _slow_ss():
                    ss_entered.set()
                    ss_release.wait(3.0)

                self.drv1.screenshot_hook = _slow_ss
                ss_task = asyncio.create_task(gw._dispatch('/screenshot', [], msg, 100))
                self.assertTrue(await asyncio.to_thread(ss_entered.wait, 2.0))
                # Verify .supervisor_busy screenshot guard is active on bridge
                self.assertTrue(bridge.is_capturing_screenshot())
                self.assertEqual(main_mod._active_protected_phase({'acct1': self.eng1}, bridge), 'screenshot')

                # Dispatch /kill concurrently — must succeed immediately while screenshot is blocked!
                t0 = time.monotonic()
                await gw._dispatch('/kill', [], msg, 100)
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 1.0)
                self.assertIn(('kill_task',), self.eng1.calls)

                ss_release.set()
                await ss_task
                self.assertFalse(bridge.is_capturing_screenshot())
                self.drv1.screenshot_hook = None

                # Outbound event push + IAM routing:
                # chat 100 watches acct1; chat 200 has ['acct1']; chat 300 has ['acct2'].
                bridge.send_message('hello-acct1', 'acct1')
                bridge.send_capture('acct1', 'reward.jpg', 'Dig')
                bridge.send_image('acct2', np.zeros((16, 16, 3), dtype=np.uint8), 'ShieldFail')

                # Wait briefly for async event worker + loop callbacks
                for _ in range(40):
                    if len(fake_bot.messages) >= 2 and len(fake_bot.photos) >= 4:
                        break
                    await asyncio.sleep(0.05)

                msg_chats = {cid for cid, txt in fake_bot.messages if 'hello-acct1' in txt}
                self.assertEqual(msg_chats, {100, 200})

                reward_chats = {cid for cid, _, cap in fake_bot.photos if cap and 'reward.jpg' in cap}
                self.assertEqual(reward_chats, {100, 200})

                # acct2 image goes ONLY to chat 300 (chat 100 is watching acct1, chat 200 has no access)
                shield_chats = {cid for cid, _, cap in fake_bot.photos if cap and 'ShieldFail' in cap}
                self.assertEqual(shield_chats, {300})

                with gw._loop_lock:
                    gw._loop = None

            asyncio.run(_run())
        finally:
            bridge.stop_background()
            gw.stop_ipc_server()
            gw._close_activity_loggers()


class _FakeClock:
    def __init__(self, start=0.0):
        self.t = float(start)

    def now(self):
        return self.t

    def sleep(self, sec):
        self.t += max(0.0, float(sec))


class _SimProc:
    def __init__(self, name, finish_at, exit_code, clock):
        self.name = name
        self.finish_at = finish_at
        self.exit_code = exit_code
        self.clock = clock
        self.terminated = False
        self.killed = False

    def poll(self):
        if self.killed:
            return -9
        if self.terminated:
            return -15
        if self.finish_at is not None and self.clock.now() >= self.finish_at:
            return self.exit_code
        return None

    def wait(self, timeout=None):
        return 0 if self.exit_code is None else self.exit_code

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


class TestSupervisorThreeSubprocess(unittest.TestCase):
    def test_parse_args_no_tg(self):
        self.assertFalse(supervisor.parse_args([]).no_tg)
        self.assertTrue(supervisor.parse_args(['--no-tg']).no_tg)

    def test_tg_stays_alive_across_main_reboot_and_stops_when_workers_exit(self):
        clock = _FakeClock()
        launches = []
        main_seq = [(5.0, supervisor.EXIT_REBOOT_START), (15.0, 0)]
        tg_procs = []

        def spawn_fn(cmd, cwd, env):
            script = os.path.basename(cmd[1])
            launches.append((script, list(cmd), dict(env), clock.now()))
            if script == 'tg_gateway.py':
                p = _SimProc('tg', None, None, clock)
                tg_procs.append(p)
                return p
            if script == 'main.py':
                dur, rc = main_seq.pop(0)
                return _SimProc('main', clock.now() + dur, rc, clock)
            raise AssertionError(f'Unexpected script: {script}')

        args = supervisor.parse_args(['--no-alt', '--min-backoff', '1'])
        rc = supervisor.run_supervisor(
            args,
            spawn_fn=spawn_fn,
            sleep_fn=clock.sleep,
            clock_fn=clock.now,
            exists_fn=lambda p: True,
            enable_tg_gateway=True,
            ipc_env={
                'BOT_IPC_TOKEN': 'tok123',
                'BOT_MAIN_IPC_PORT': '41001',
                'BOT_TG_IPC_PORT': '41002',
            },
        )
        self.assertEqual(rc, 0)
        tg_launches = [x for x in launches if x[0] == 'tg_gateway.py']
        main_launches = [x for x in launches if x[0] == 'main.py']
        # tg_gateway launched ONCE and stayed alive across main.py reboot!
        self.assertEqual(len(tg_launches), 1)
        self.assertEqual(len(main_launches), 2)
        self.assertIn('-s', main_launches[1][1])
        # Both tg and main got identical IPC credentials
        self.assertEqual(tg_launches[0][2]['BOT_IPC_TOKEN'], 'tok123')
        self.assertEqual(main_launches[0][2]['BOT_IPC_TOKEN'], 'tok123')
        self.assertEqual(main_launches[0][2]['BOT_MAIN_IPC_PORT'], '41001')
        self.assertEqual(tg_launches[0][2]['BOT_TG_IPC_PORT'], '41002')
        # tg_gateway stopped cleanly once main exited 0
        self.assertTrue(tg_procs[0].terminated)

    def test_reboot_tg_restarts_only_tg_without_touching_main(self):
        clock = _FakeClock()
        launches = []
        tg_seq = [(3.0, supervisor.EXIT_REBOOT), (None, None)]
        main_procs = []

        def spawn_fn(cmd, cwd, env):
            script = os.path.basename(cmd[1])
            launches.append((script, list(cmd), clock.now()))
            if script == 'tg_gateway.py':
                dur, rc = tg_seq.pop(0)
                return _SimProc('tg', None if dur is None else clock.now() + dur, rc, clock)
            if script == 'main.py':
                p = _SimProc('main', clock.now() + 10.0, 0, clock)
                main_procs.append(p)
                return p
            raise AssertionError(f'Unexpected script: {script}')

        args = supervisor.parse_args(['--no-alt', '--min-backoff', '1'])
        rc = supervisor.run_supervisor(
            args,
            spawn_fn=spawn_fn,
            sleep_fn=clock.sleep,
            clock_fn=clock.now,
            exists_fn=lambda p: True,
            enable_tg_gateway=True,
            ipc_env={'BOT_IPC_TOKEN': 't', 'BOT_MAIN_IPC_PORT': '41011', 'BOT_TG_IPC_PORT': '41012'},
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len([x for x in launches if x[0] == 'tg_gateway.py']), 2)
        self.assertEqual(len([x for x in launches if x[0] == 'main.py']), 1)
        self.assertFalse(main_procs[0].terminated)

    def test_reboot_main_flag_restarts_main_while_tg_stays_up(self):
        clock = _FakeClock()
        with tempfile.TemporaryDirectory() as tmpdir:
            main_reboot_flag = os.path.join(tmpdir, '.reboot_main')
            launches = []
            main_count = [0]

            def spawn_fn(cmd, cwd, env):
                script = os.path.basename(cmd[1])
                launches.append((script, list(cmd), clock.now()))
                if script == 'tg_gateway.py':
                    return _SimProc('tg', None, None, clock)
                if script == 'main.py':
                    main_count[0] += 1
                    if main_count[0] == 1:
                        # Simulate main crash -> enters long backoff, then .reboot_main arrives
                        return _SimProc('main', clock.now() + 1.0, 1, clock)
                    return _SimProc('main', clock.now() + 2.0, 0, clock)
                raise AssertionError(f'Unexpected script: {script}')

            wrote_flag = [False]
            orig_sleep = clock.sleep

            def _sleep_and_trigger(sec):
                orig_sleep(sec)
                if not wrote_flag[0] and clock.now() >= 2.0:
                    wrote_flag[0] = True
                    with open(main_reboot_flag, 'w', encoding='utf-8') as f:
                        f.write('start\n')

            args = supervisor.parse_args(['--no-alt', '--min-backoff', '60'])
            rc = supervisor.run_supervisor(
                args,
                spawn_fn=spawn_fn,
                sleep_fn=_sleep_and_trigger,
                clock_fn=clock.now,
                exists_fn=lambda p: True,
                enable_tg_gateway=True,
                main_reboot_flag_path=main_reboot_flag,
                ipc_env={'BOT_IPC_TOKEN': 't', 'BOT_MAIN_IPC_PORT': '41021', 'BOT_TG_IPC_PORT': '41022'},
            )
            self.assertEqual(rc, 0)
            main_launches = [x for x in launches if x[0] == 'main.py']
            self.assertEqual(len(main_launches), 2)
            # Relaunched with -s shortly after t=2.0 instead of waiting 60s backoff
            self.assertIn('-s', main_launches[1][1])
            self.assertLess(main_launches[1][2], 10.0)
            self.assertEqual(len([x for x in launches if x[0] == 'tg_gateway.py']), 1)

    def test_reboot_main_only_ipc_and_supervisor_do_not_touch_alt_or_tg(self):
        # 1. Verify live IPC /reboot main and /reboot main paused set exit_code 47 / 46
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        token = 'tok-main-only'
        eng = _FakeEngine('acct1')
        bridge = MainIPCBridge(
            {'acct1': eng}, {'acct1': _FakeDriver()},
            ipc_token=token, main_port=0, tg_port=None,
        )
        main_port = bridge.start_background()
        gw = gw_mod.TelegramGateway(
            ipc_token=token,
            main_port=main_port,
            tg_port=None,
            main_uids=['acct1'],
            chat_access={100: 'admin'},
            allowed_chats=[],
            build_app=False,
        )
        try:
            async def _run_ipc():
                msg = _FakeMsg()
                with patch.dict(os.environ, {'BOT_SUPERVISED': '1'}):
                    await gw._dispatch('/reboot', ['main'], msg, 100)
                self.assertEqual(bridge.exit_code, supervisor.EXIT_REBOOT_MAIN_ONLY_START)
                self.assertIn('main only', msg.replies[-1])

                bridge._stop_event.clear()
                bridge.exit_code = 0
                with patch.dict(os.environ, {'BOT_SUPERVISED': '1'}):
                    await gw._dispatch('/reboot', ['main', 'paused'], msg, 100)
                self.assertEqual(bridge.exit_code, supervisor.EXIT_REBOOT_MAIN_ONLY)

            asyncio.run(_run_ipc())
        finally:
            bridge.stop_background()
            gw._close_activity_loggers()

        # 2. Verify supervisor handles EXIT_REBOOT_MAIN_ONLY_START (47) AND .reboot_main=main_start
        #    by relaunching ONLY main.py -s while leaving a running alt_main.py & tg_gateway.py untouched.
        clock = _FakeClock()
        main_reboot_flag = os.path.join(tmpdir.name, '.reboot_main')
        alt_flag = os.path.join(tmpdir.name, '.reboot_alt')
        launches = []
        alt_procs = []
        main_count = [0]

        def spawn_fn(cmd, cwd, env):
            script = os.path.basename(cmd[1])
            launches.append((script, list(cmd), clock.now()))
            if script == 'tg_gateway.py':
                return _SimProc('tg', None, None, clock)
            if script == 'alt_main.py':
                # Alt runs cleanly for 30s and exits 0 (must NOT be terminated by main-only reboot)
                p = _SimProc('alt', clock.now() + 30.0, 0, clock)
                alt_procs.append(p)
                return p
            if script == 'main.py':
                main_count[0] += 1
                if main_count[0] == 1:
                    # Exits with EXIT_REBOOT_MAIN_ONLY_START (47) while alt is alive
                    return _SimProc('main', clock.now() + 5.0, supervisor.EXIT_REBOOT_MAIN_ONLY_START, clock)
                if main_count[0] == 2:
                    # Stays alive until .reboot_main=main_start gracefully stops it
                    return _SimProc('main', None, None, clock)
                return _SimProc('main', clock.now() + 5.0, 0, clock)
            raise AssertionError(f'Unexpected script: {script}')

        wrote_flag = [False]
        orig_sleep = clock.sleep

        def _sleep_and_trigger(sec):
            orig_sleep(sec)
            if not wrote_flag[0] and main_count[0] == 2 and clock.now() >= 10.0:
                wrote_flag[0] = True
                with open(main_reboot_flag, 'w', encoding='utf-8') as f:
                    f.write('main_start\n')

        args = supervisor.parse_args(['--alt-reboot-delay', '0'])
        rc = supervisor.run_supervisor(
            args,
            spawn_fn=spawn_fn,
            sleep_fn=_sleep_and_trigger,
            clock_fn=clock.now,
            exists_fn=lambda p: True,
            has_alt_fn=lambda _p: True,
            enable_tg_gateway=True,
            alt_reboot_flag_path=alt_flag,
            alt_next_run_path=os.path.join(tmpdir.name, '.next_run'),
            main_reboot_flag_path=main_reboot_flag,
            ipc_env={'BOT_IPC_TOKEN': 't', 'BOT_MAIN_IPC_PORT': '41031', 'BOT_TG_IPC_PORT': '41032'},
        )
        self.assertEqual(rc, 0)
        main_launches = [x for x in launches if x[0] == 'main.py']
        alt_launches = [x for x in launches if x[0] == 'alt_main.py']
        tg_launches = [x for x in launches if x[0] == 'tg_gateway.py']
        self.assertEqual(len(main_launches), 3)
        self.assertIn('-s', main_launches[1][1])
        self.assertIn('-s', main_launches[2][1])
        # Neither alt_main.py nor tg_gateway.py was restarted or terminated!
        self.assertEqual(len(alt_launches), 1)
        self.assertFalse(alt_procs[0].terminated)
        self.assertEqual(len(tg_launches), 1)


if __name__ == '__main__':
    unittest.main()
