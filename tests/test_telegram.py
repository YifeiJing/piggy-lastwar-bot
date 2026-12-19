# -*- coding: utf-8 -*-
"""Tests for the Telegram controller's history/record commands (no network)."""
import asyncio
import os
import tempfile
import unittest

import numpy as np
from telegram.error import BadRequest

import telegram_controller as tg_mod
from core.logger import ActivityLogger, save_capture
from telegram_controller import TelegramController


class FakeBot:
    def __init__(self, photo_error=None):
        self.messages = []
        self.photos = []
        self.photo_error = photo_error

    async def send_message(self, chat_id, text, **kwargs):
        self.messages.append(text)

    async def send_photo(self, chat_id, photo, caption=None, **kwargs):
        if self.photo_error:
            raise self.photo_error
        self.photos.append((photo, caption))


class StubEngine:
    def __init__(self, logger, ocr_engine=None):
        self.logger = logger
        self.ocr_engine = ocr_engine or FakeOCREngine()


class FakeOCREngine:
    def __init__(self):
        self.texts = ['Gift Available', 'Claim']

    def extract_texts(self, image):
        return self.texts

    def check_text_exists(self, image, target_text):
        return any(target_text in text for text in self.texts)


class FakeDriver:
    _NOISE = np.random.RandomState(1).randint(0, 256, (90, 160, 3), dtype=np.uint8)

    def __init__(self, img=_NOISE):
        self.img = img

    def screenshot(self):
        return self.img


class TestHistoryCommands(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logger = ActivityLogger(os.path.join(self._tmp.name, 'activity.db'))
        self.ocr = FakeOCREngine()
        self.engine = StubEngine(self.logger, self.ocr)
        # Legacy single-engine form: controller wraps it in a dict internally.
        self.controller = TelegramController(self.engine, None)
        self.bot = FakeBot()
        # Replace the real bot with the fake — no network calls
        self.controller.application.bot = self.bot
        # Isolate the capture dir so tests never touch the real dig_captures/
        self._orig_capture_dir = tg_mod.DIG_CAPTURE_DIR
        tg_mod.DIG_CAPTURE_DIR = self._tmp.name

    def tearDown(self):
        tg_mod.DIG_CAPTURE_DIR = self._orig_capture_dir
        self.logger.close()
        self._tmp.cleanup()

    def _run(self, coro):
        return asyncio.run(coro)

    # ---- /history ----

    def test_empty_db_reports_no_records(self):
        self._run(self.controller._send_history(123, self.engine, 10))
        self.assertEqual(self.bot.messages, ['📋 No records yet.'])
        self.assertEqual(self.bot.photos, [])

    def test_history_is_text_only_with_record_ids(self):
        img = np.random.RandomState(1).randint(0, 256, (90, 160, 3), dtype=np.uint8)
        file_name = save_capture(img, capture_dir=self._tmp.name)
        self.logger.log_help()
        self.logger.log_dig(file_name)
        ids = [r['id'] for r in self.logger.fetch_all()]

        self._run(self.controller._send_history(123, self.engine, 10))

        self.assertEqual(len(self.bot.messages), 1)
        summary = self.bot.messages[0]
        self.assertIn('Last 2 records', summary)
        self.assertIn('help', summary)
        self.assertIn(file_name, summary)
        for record_id in ids:
            self.assertIn(f'{record_id}. [', summary)
        # No images in /history
        self.assertEqual(self.bot.photos, [])

    # ---- /record ----

    def test_record_with_capture_sends_photo(self):
        img = np.random.RandomState(1).randint(0, 256, (90, 160, 3), dtype=np.uint8)
        file_name = save_capture(img, capture_dir=self._tmp.name)
        self.logger.log_dig(file_name)
        record_id = self.logger.fetch_all()[0]['id']

        self._run(self.controller._send_record(123, self.engine, record_id))

        self.assertEqual(len(self.bot.messages), 1)
        self.assertTrue(self.bot.messages[0].startswith('#'), self.bot.messages[0])
        self.assertIn(file_name, self.bot.messages[0])
        self.assertEqual(len(self.bot.photos), 1)
        self.assertIn(file_name, self.bot.photos[0][1])

    def test_record_without_capture_sends_info_only(self):
        self.logger.log_help()
        record_id = self.logger.fetch_all()[0]['id']

        self._run(self.controller._send_record(123, self.engine, record_id))

        self.assertEqual(len(self.bot.messages), 1)
        self.assertIn('help', self.bot.messages[0])
        self.assertEqual(self.bot.photos, [])

    def test_record_unknown_id(self):
        self._run(self.controller._send_record(123, self.engine, 999))
        self.assertEqual(self.bot.messages, ['❌ No record with id 999.'])
        self.assertEqual(self.bot.photos, [])

    def test_record_missing_capture_file(self):
        self.logger.log_dig('dig_missing.jpg')
        record_id = self.logger.fetch_all()[0]['id']

        self._run(self.controller._send_record(123, self.engine, record_id))

        self.assertEqual(len(self.bot.messages), 2)
        self.assertTrue(any('is missing' in m for m in self.bot.messages), self.bot.messages)
        self.assertEqual(self.bot.photos, [])

    def test_record_photo_send_error(self):
        img = np.random.RandomState(1).randint(0, 256, (90, 160, 3), dtype=np.uint8)
        file_name = save_capture(img, capture_dir=self._tmp.name)
        self.logger.log_dig(file_name)
        record_id = self.logger.fetch_all()[0]['id']

        self.bot = FakeBot(photo_error=BadRequest('Image_process_failed'))
        self.controller.application.bot = self.bot

        self._run(self.controller._send_record(123, self.engine, record_id))

        self.assertEqual(self.bot.photos, [])
        self.assertTrue(any(f"Couldn't send capture {file_name}" in m for m in self.bot.messages), self.bot.messages)

    # ---- /capture ----

    def test_capture_saves_file_and_replies(self):
        result = self._run(self.controller._save_capture(123, FakeDriver(), 'manual'))
        self.assertTrue(result)
        self.assertTrue(any('💾 Saved' in m and 'manual_' in m for m in self.bot.messages), self.bot.messages)
        files = [f for f in os.listdir(self._tmp.name) if f.endswith('.jpg')]
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].startswith('manual_'), files)

    def test_capture_failure_when_screenshot_none(self):
        result = self._run(self.controller._save_capture(123, FakeDriver(img=None), 'manual'))
        self.assertFalse(result)
        self.assertTrue(any('❌ Screenshot failed' in m for m in self.bot.messages))

    # ---- /ocr ----

    def test_ocr_recognizes_screen_text(self):
        self._run(self.controller._recognize_text(123, self.engine, FakeDriver()))
        self.assertTrue(any('Gift Available' in m for m in self.bot.messages), self.bot.messages)

    def test_ocr_no_text_recognized(self):
        self.ocr.texts = []
        self._run(self.controller._recognize_text(123, self.engine, FakeDriver()))
        self.assertTrue(any('No text recognized' in m for m in self.bot.messages))

    def test_ocr_check_text_found(self):
        self._run(self.controller._check_text(123, self.engine, FakeDriver(), 'Gift'))
        self.assertTrue(any("✅ Found 'Gift' on screen." in m for m in self.bot.messages), self.bot.messages)

    def test_ocr_check_text_not_found(self):
        self._run(self.controller._check_text(123, self.engine, FakeDriver(), 'gold'))
        self.assertTrue(any("❌ 'gold' not found on screen." in m for m in self.bot.messages), self.bot.messages)

    # ---- capture photo push (engine -> chat) ----

    def test_send_capture_photo(self):
        img = np.random.RandomState(1).randint(0, 256, (90, 160, 3), dtype=np.uint8)
        file_name = save_capture(img, capture_dir=self._tmp.name)
        caption = f'📸 dig reward — {file_name}'
        self._run(self.controller._send_capture_photo(123, file_name, caption))
        self.assertEqual(len(self.bot.photos), 1)
        self.assertEqual(self.bot.photos[0][1], caption)

    def test_send_capture_photo_missing_file(self):
        self._run(self.controller._send_capture_photo(123, 'dig_missing.jpg', 'cap'))
        self.assertTrue(any('is missing' in m for m in self.bot.messages))
        self.assertEqual(self.bot.photos, [])

    def test_screenshot_annotated_sends_grid_caption(self):
        self._run(self.controller._send_screenshot(123, FakeDriver(), annotated=True))
        self.assertEqual(len(self.bot.photos), 1)
        self.assertIn('Grid step = 100 px', self.bot.photos[0][1])

    def test_screenshot_plain_has_no_caption(self):
        self._run(self.controller._send_screenshot(123, FakeDriver()))
        self.assertEqual(len(self.bot.photos), 1)
        self.assertIsNone(self.bot.photos[0][1])

    def test_route_to_chats_respects_iam_and_setuser(self):
        orig_access = tg_mod.TELEGRAM_CHAT_ACCESS
        orig_allowed = tg_mod.TELEGRAM_ALLOWED_CHATS
        tg_mod.TELEGRAM_ALLOWED_CHATS = []
        tg_mod.TELEGRAM_CHAT_ACCESS = {100: 'admin', 200: ['olivia'], 300: ['bob']}
        try:
            self.assertEqual(set(self.controller._route_to_chats('olivia')), {100, 200})
            self.assertEqual(set(self.controller._route_to_chats('bob')), {100, 300})
            self.assertEqual(set(self.controller._route_to_chats('carol')), {100})
            # A chat watching olivia doesn't get bob's notifications
            self.controller._active_user[100] = 'olivia'
            self.assertEqual(set(self.controller._route_to_chats('bob')), {300})
        finally:
            tg_mod.TELEGRAM_CHAT_ACCESS = orig_access
            tg_mod.TELEGRAM_ALLOWED_CHATS = orig_allowed


class FakeMessage:
    def __init__(self):
        self.replies = []

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)


class RecordingEngine:
    def __init__(self, logger):
        self.logger = logger
        self.status = 'STOPPED'
        self.whitelist_calls = []
        self.reset_calls = 0
        self.recover_mode = 'safe'
        self.recover_calls = []
        self.monday_gather_calls = []
        self.monday_gather_enabled = False
        self.pause_sat_calls = []
        self.gather_squads_calls = []
        self.gather_levels_calls = []
        self.queued_tasks = []
        self.preview_img = np.full((130, 360, 3), 90, dtype=np.uint8)
        self._notifier = None

    def set_ZB_whitelist(self, enabled, name):
        self.whitelist_calls.append((enabled, name))

    def reset_stats(self):
        self.reset_calls += 1

    def set_recover_mode(self, mode):
        self.recover_calls.append(mode)
        if mode in ('off', 'safe', 'full'):
            self.recover_mode = mode
            return True
        return False

    def format_recover_status(self):
        icon = '✅' if self.recover_mode != 'off' else '❌'
        return f'{icon} Recover: {self.recover_mode}\nGame package: com.fun.lastwar.gp\nRestarts (last 1h): 0/3'

    def format_squads(self):
        return 'Squad status:\n🟢 Squad 1 (Rally/Dig): IDLE [tracked]'

    def build_squad_preview(self):
        return self.preview_img

    def queue_task(self, name):
        self.queued_tasks.append(name)

    def run_task(self, name):
        self.queued_tasks.append(name)

    def set_monday_gather(self, enabled):
        self.monday_gather_calls.append(bool(enabled))
        self.monday_gather_enabled = bool(enabled)
        return True

    def format_monday_gather_status(self):
        return (
            '✅ Monday Gather: ON (waiting)'
            if self.monday_gather_enabled
            else '❌ Monday Gather: OFF (Sun 23:00–Mon 11:00 prep | Tue 10:50–10:59 recall; Squads 2,3,4)'
        )

    def set_pause_gather_sat(self, enabled):
        self.pause_sat_calls.append(bool(enabled))
        return True

    def set_gather_squads(self, squads):
        self.gather_squads_calls.append(list(squads))
        return bool(squads) and all(s in (2, 3, 4) for s in squads)

    def set_gather_levels(self, levels):
        self.gather_levels_calls.append(list(levels))
        return bool(levels) and all(1 <= lv <= 10 for lv in levels)

    def format_gather_status(self):
        return (
            '✅ gather: enabled\n'
            'Gold levels: 10→9→8→7 | Squads: 2,3,4\n'
            'Monday gather: OFF (Sun 23:00–Mon 11:00 prep | Tue 10:50–10:59 recall)\n'
            'Sat pause (Sat 11:00–Sun 11:00): ON'
        )


class TestDispatchGuardsAndBounds(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logger = ActivityLogger(os.path.join(self._tmp.name, 'activity.db'))
        self.eng_a = RecordingEngine(self.logger)
        self.eng_b = RecordingEngine(self.logger)
        self.orig_access = tg_mod.TELEGRAM_CHAT_ACCESS
        self.orig_allowed = tg_mod.TELEGRAM_ALLOWED_CHATS
        tg_mod.TELEGRAM_CHAT_ACCESS = {100: 'admin'}
        tg_mod.TELEGRAM_ALLOWED_CHATS = []

    def tearDown(self):
        tg_mod.TELEGRAM_CHAT_ACCESS = self.orig_access
        tg_mod.TELEGRAM_ALLOWED_CHATS = self.orig_allowed
        self.logger.close()
        self._tmp.cleanup()

    def _run(self, coro):
        return asyncio.run(coro)

    def test_missing_engine_guards_on_all_newly_protected_commands(self):
        # Two engines and no /setuser selected -> _get_engine(100) returns None
        ctrl = TelegramController({'a': self.eng_a, 'b': self.eng_b}, {'a': FakeDriver(), 'b': FakeDriver()})
        for cmd, args in [
            ('/resetstats', []),
            ('/setde', ['on', '25']),
            ('/setdw', ['on', '150']),
            ('/setzb', ['on', '60']),
            ('/setzbwhitelist', ['on', 'Alice']),
            ('/setdig', ['pre_tap']),
            ('/recover', ['safe']),
            ('/squads', []),
            ('/learnsquads', []),
            ('/setgather', ['monday', 'on']),
            ('/monday_gather', ['on']),
            ('/ocr', []),
            ('/status', []),
        ]:
            msg = FakeMessage()
            self._run(ctrl._dispatch(cmd, args, msg, 100))
            self.assertTrue(
                any('Select an account first' in r for r in msg.replies),
                f"{cmd} did not guard missing engine: {msg.replies}",
            )

    def test_status_and_ocr_guard_missing_driver(self):
        ctrl = TelegramController({'a': self.eng_a}, {})
        for cmd in ('/status', '/ocr'):
            msg = FakeMessage()
            self._run(ctrl._dispatch(cmd, [], msg, 100))
            self.assertTrue(
                any('No driver configured' in r for r in msg.replies),
                f"{cmd} did not guard missing driver: {msg.replies}",
            )

    def test_send_image_none_returns_false_without_crash(self):
        ctrl = TelegramController({'a': self.eng_a}, {'a': FakeDriver()})
        self.assertFalse(ctrl.send_image('a', None, 'failed'))
        self.assertFalse(ctrl.send_image('a', np.zeros((0, 0, 3), dtype=np.uint8), 'empty'))

    def test_setzbwhitelist_joins_multi_word_names(self):
        ctrl = TelegramController({'a': self.eng_a}, {'a': FakeDriver()})
        msg = FakeMessage()
        self._run(ctrl._dispatch('/setzbwhitelist', ['on', 'Leader', 'Two', 'Words'], msg, 100))
        self.assertEqual(self.eng_a.whitelist_calls, [(True, 'Leader Two Words')])

    def test_history_limit_is_capped_at_20(self):
        ctrl = TelegramController({'a': self.eng_a}, {'a': FakeDriver()})
        ctrl.application.bot = FakeBot()
        seen_limits = []

        async def fake_send_history(chat_id, engine, limit):
            seen_limits.append(limit)

        ctrl._send_history = fake_send_history
        msg = FakeMessage()
        self._run(ctrl._dispatch('/history', ['999'], msg, 100))
        self._run(ctrl._dispatch('/history', ['-5'], msg, 100))
        self.assertEqual(seen_limits, [20, 1])

    def test_recover_status_valid_and_invalid_modes(self):
        ctrl = TelegramController({'a': self.eng_a}, {'a': FakeDriver()})

        # No args -> prints status + usage
        msg = FakeMessage()
        self._run(ctrl._dispatch('/recover', [], msg, 100))
        self.assertTrue(any('✅ Recover: safe' in r and 'Usage: /recover' in r for r in msg.replies))

        # Valid modes (case-insensitive)
        for mode in ('off', 'SAFE', 'full'):
            msg = FakeMessage()
            self._run(ctrl._dispatch('/recover', [mode], msg, 100))
            self.assertEqual(self.eng_a.recover_mode, mode.lower())
            self.assertTrue(any(f'Recover mode set to: {mode.lower()}' in r for r in msg.replies))

        # Verify ❌ icon when mode is off
        self._run(ctrl._dispatch('/recover', ['off'], FakeMessage(), 100))
        msg_off = FakeMessage()
        self._run(ctrl._dispatch('/recover', [], msg_off, 100))
        self.assertTrue(any('❌ Recover: off' in r for r in msg_off.replies))

        # Invalid mode -> usage error, mode unchanged
        msg = FakeMessage()
        self._run(ctrl._dispatch('/recover', ['bogus'], msg, 100))
        self.assertEqual(self.eng_a.recover_mode, 'off')
        self.assertTrue(any("Invalid recover mode 'bogus'" in r for r in msg.replies))
        self.assertIn('/recover', ctrl.help_text())

    def test_logs_command_default_custom_clamp_and_invalid(self):
        # Works even when multiple engines exist and no /setuser is selected
        ctrl = TelegramController({'a': self.eng_a, 'b': self.eng_b}, {'a': FakeDriver(), 'b': FakeDriver()})
        seen_n = []
        orig_read = tg_mod.read_recent_logs
        tg_mod.read_recent_logs = lambda n=30: seen_n.append(n) or f'log-tail-{n}'
        try:
            msg_default = FakeMessage()
            self._run(ctrl._dispatch('/logs', [], msg_default, 100))
            self.assertEqual(msg_default.replies, ['log-tail-30'])

            msg_custom = FakeMessage()
            self._run(ctrl._dispatch('/logs', ['500'], msg_custom, 100))
            self.assertEqual(msg_custom.replies, ['log-tail-100'])

            msg_low = FakeMessage()
            self._run(ctrl._dispatch('/logs', ['-2'], msg_low, 100))
            self.assertEqual(msg_low.replies, ['log-tail-1'])

            msg_bad = FakeMessage()
            self._run(ctrl._dispatch('/logs', ['abc'], msg_bad, 100))
            self.assertTrue(any('Usage: /logs' in r for r in msg_bad.replies))
        finally:
            tg_mod.read_recent_logs = orig_read

        self.assertEqual(seen_n, [30, 100, 1])
        self.assertIn('/logs', ctrl.help_text())

    def test_squads_and_learnsquads_commands_and_help_text(self):
        ctrl = TelegramController({'a': self.eng_a}, {'a': FakeDriver()})
        fake_bot = FakeBot()
        ctrl.application.bot = fake_bot

        # /squads with preview image -> replies status text + sends photo
        msg = FakeMessage()
        self._run(ctrl._dispatch('/squads', [], msg, 100))
        self.assertTrue(any('Squad status:' in r for r in msg.replies))
        self.assertEqual(len(fake_bot.photos), 1)
        photo_io, caption = fake_bot.photos[0]
        self.assertGreater(len(photo_io.getvalue()), 0)
        self.assertIn('Squad', caption)

        # /squads with no preview image -> replies status text only
        self.eng_a.preview_img = None
        msg_no_img = FakeMessage()
        self._run(ctrl._dispatch('/squads', [], msg_no_img, 100))
        self.assertTrue(any('Squad status:' in r for r in msg_no_img.replies))
        self.assertEqual(len(fake_bot.photos), 1)

        # /learnsquads queues learn_squads task
        msg_learn = FakeMessage()
        self._run(ctrl._dispatch('/learnsquads', [], msg_learn, 100))
        self.assertEqual(self.eng_a.queued_tasks, ['learn_squads'])
        self.assertTrue(any('Queued squad avatar learning' in r for r in msg_learn.replies))

        # Help text documents /squads, /learnsquads, and gather
        help_txt = ctrl.help_text()
        self.assertIn('/squads', help_txt)
        self.assertIn('/learnsquads', help_txt)
        self.assertIn('gather', help_txt)

    def test_monday_gather_command_branches_and_help_text(self):
        ctrl = TelegramController({'a': self.eng_a}, {'a': FakeDriver()})

        # No args -> prints status + <on|off> usage
        msg0 = FakeMessage()
        self._run(ctrl._dispatch('/monday_gather', [], msg0, 100))
        self.assertTrue(any('Monday Gather: OFF' in r and 'Usage: /monday_gather <on|off>' in r for r in msg0.replies))

        # on (direct reply when _notifier is None)
        msg_on = FakeMessage()
        self._run(ctrl._dispatch('/monday_gather', ['on'], msg_on, 100))
        self.assertEqual(self.eng_a.monday_gather_calls[-1], True)
        self.assertTrue(any('Monday Gather weekly schedule enabled' in r for r in msg_on.replies))

        # Notifier de-dup: when _notifier is wired, handler does not send duplicate reply
        self.eng_a._notifier = lambda _t: None
        msg_dedup = FakeMessage()
        self._run(ctrl._dispatch('/monday_gather', ['on'], msg_dedup, 100))
        self.assertEqual(msg_dedup.replies, [])
        self.eng_a._notifier = None

        # off
        msg_off = FakeMessage()
        self._run(ctrl._dispatch('/monday_gather', ['off'], msg_off, 100))
        self.assertEqual(self.eng_a.monday_gather_calls[-1], False)
        self.assertTrue(any('Monday Gather disabled' in r for r in msg_off.replies))

        # Invalid arg -> usage error
        msg_bad = FakeMessage()
        self._run(ctrl._dispatch('/monday_gather', ['11:00'], msg_bad, 100))
        self.assertEqual(msg_bad.replies, ['Usage: /monday_gather <on|off>'])

        # Help text documents /monday_gather weekly schedule
        self.assertIn('/monday_gather [on|off]', ctrl.help_text())

    def test_setgather_command_all_subcommands_dedup_and_help_text(self):
        ctrl = TelegramController({'a': self.eng_a}, {'a': FakeDriver()})

        # No args -> status + 4-subcommand usage
        msg0 = FakeMessage()
        self._run(ctrl._dispatch('/setgather', [], msg0, 100))
        self.assertTrue(any('✅ gather: enabled' in r and '/setgather squads' in r for r in msg0.replies))

        # monday on/off
        msg_m = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['monday', 'on'], msg_m, 100))
        self.assertEqual(self.eng_a.monday_gather_calls[-1], True)
        self.assertTrue(any('Gather monday set to on' in r for r in msg_m.replies))
        self._run(ctrl._dispatch('/setgather', ['monday', 'off'], FakeMessage(), 100))
        self.assertEqual(self.eng_a.monday_gather_calls[-1], False)

        # satpause on/off
        msg_s = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['satpause', 'off'], msg_s, 100))
        self.assertEqual(self.eng_a.pause_sat_calls[-1], False)
        self.assertTrue(any('Gather satpause set to off' in r for r in msg_s.replies))
        self._run(ctrl._dispatch('/setgather', ['satpause', 'on'], FakeMessage(), 100))
        self.assertEqual(self.eng_a.pause_sat_calls[-1], True)

        # squads valid & invalid (Squad 1 rejected, non-int rejected)
        msg_sq = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['squads', '2,3,4'], msg_sq, 100))
        self.assertEqual(self.eng_a.gather_squads_calls[-1], [2, 3, 4])
        self.assertTrue(any('Gather squads set to: 2,3,4' in r for r in msg_sq.replies))
        msg_sq_bad1 = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['squads', '1,2'], msg_sq_bad1, 100))
        self.assertTrue(any('Invalid squads' in r for r in msg_sq_bad1.replies))
        msg_sq_bad2 = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['squads', 'abc'], msg_sq_bad2, 100))
        self.assertEqual(msg_sq_bad2.replies, ['Usage: /setgather squads <2,3,4>'])

        # levels valid & invalid
        msg_lv = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['levels', '10,9,8,7'], msg_lv, 100))
        self.assertEqual(self.eng_a.gather_levels_calls[-1], [10, 9, 8, 7])
        self.assertTrue(any('Gather levels set to: 10,9,8,7' in r for r in msg_lv.replies))
        msg_lv_bad1 = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['levels', '99'], msg_lv_bad1, 100))
        self.assertTrue(any('Invalid levels' in r for r in msg_lv_bad1.replies))
        msg_lv_bad2 = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['levels', 'foo'], msg_lv_bad2, 100))
        self.assertEqual(msg_lv_bad2.replies, ['Usage: /setgather levels <10,9,8,7>'])

        # Unknown subcommand -> usage
        msg_unk = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['bogus'], msg_unk, 100))
        self.assertTrue(any('/setgather monday' in r and '/setgather levels' in r for r in msg_unk.replies))

        # Notifier de-dup: wired _notifier suppresses duplicate direct replies on valid mutations
        self.eng_a._notifier = lambda _t: None
        try:
            for args in (['monday', 'on'], ['satpause', 'off'], ['squads', '2,3'], ['levels', '10,9']):
                m = FakeMessage()
                self._run(ctrl._dispatch('/setgather', args, m, 100))
                self.assertEqual(m.replies, [], f'/setgather {args} emitted duplicate reply: {m.replies}')
        finally:
            self.eng_a._notifier = None

        # Help text documents /setgather
        self.assertIn('/setgather', ctrl.help_text())


if __name__ == '__main__':
    unittest.main()
