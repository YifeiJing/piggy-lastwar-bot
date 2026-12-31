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
        # Isolate the capture dir so tests never touch the real captures/
        self._orig_capture_dir = tg_mod.CAPTURE_DIR
        tg_mod.CAPTURE_DIR = self._tmp.name

    def tearDown(self):
        tg_mod.CAPTURE_DIR = self._orig_capture_dir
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
        self.daily_recall_calls = []
        self.daily_dw_calls = []
        self.daily_de_calls = []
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
        return 'Squad status:\n🟢 Squad 1 (DW/ZB): IDLE [tracked]'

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
            else '❌ Monday Gather: OFF (Sun 23:00–Mon 11:00 prep | Tue 10:55–10:59 recall; Squads 2,3,4)'
        )

    def set_pause_gather_sat(self, enabled):
        self.pause_sat_calls.append(bool(enabled))
        return True

    def set_daily_gather_recall(self, enabled):
        self.daily_recall_calls.append(bool(enabled))
        return True

    def set_daily_dw(self, enabled):
        self.daily_dw_calls.append(bool(enabled))
        return True

    def set_daily_de(self, enabled=None, target=None):
        self.daily_de_calls.append((enabled, target))
        if target is not None and (isinstance(target, bool) or not isinstance(target, int) or target < 1):
            return False
        return True

    def format_dw_status(self):
        return (
            '❌ DW (Doom Walker): disabled\n'
            'Level: Lv 210-220 | Squads: 1 | Whitelist: none\n'
            'Daily 11:00 auto-DW (11:00–11:30): ON'
        )

    def format_de_status(self):
        return (
            '❌ DE (Doom Elite): disabled\n'
            'Level: Lv 30-30 | Squads: 2,3 | Whitelist: none\n'
            'Daily auto-DE (after DW -> gather): ON (target 40, cutoff 12:30)'
        )

    def set_gather_squads(self, squads):
        self.gather_squads_calls.append(list(squads))
        return bool(squads) and all(s in (2, 3, 4) for s in squads)

    def set_gather_levels(self, levels):
        self.gather_levels_calls.append(list(levels))
        return bool(levels) and all(1 <= lv <= 15 for lv in levels)

    def format_gather_status(self):
        return (
            '✅ gather: enabled\n'
            'Gold levels: 10→9→8→7 | Squads: 2,3,4\n'
            'Monday gather: OFF (Sun 23:00–Mon 11:00 prep | Tue 10:55–10:59 recall)\n'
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
            ('/clearstats', []),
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

    def test_resetstats_and_clearstats_today_all_fallback_iam_and_help(self):
        # 1. Engine supporting reset_stats(today_only=False)
        class DailyResetEngine(RecordingEngine):
            def __init__(self, logger):
                super().__init__(logger)
                self.reset_today_args = []

            def reset_stats(self, today_only: bool = False):
                self.reset_calls += 1
                self.reset_today_args.append(bool(today_only))

        daily_eng = DailyResetEngine(self.logger)
        ctrl = TelegramController({'a': daily_eng}, {'a': FakeDriver()})

        for cmd in ('/resetstats', '/clearstats'):
            msg = FakeMessage()
            self._run(ctrl._dispatch(cmd, [], msg, 100))
            self.assertTrue(any('Stats reset (today & total)' in r for r in msg.replies), (cmd, msg.replies))

        for cmd, arg in (('/resetstats', 'today'), ('/clearstats', 'TODAY')):
            msg = FakeMessage()
            self._run(ctrl._dispatch(cmd, [arg], msg, 100))
            self.assertTrue(any('Today stats reset (11:00–10:59)' in r for r in msg.replies), (cmd, msg.replies))

        self.assertEqual(daily_eng.reset_today_args, [False, False, True, True])

        # 2. Legacy 0-arg reset_stats() TypeError fallback on `today`
        legacy_ctrl = TelegramController({'a': self.eng_a}, {'a': FakeDriver()})
        for cmd in ('/resetstats', '/clearstats'):
            msg = FakeMessage()
            self._run(legacy_ctrl._dispatch(cmd, ['today'], msg, 100))
            self.assertTrue(any('Today stats reset (11:00–10:59)' in r for r in msg.replies), (cmd, msg.replies))
        self.assertEqual(self.eng_a.reset_calls, 2)

        # 3. IAM guard on /clearstats (chat with no accessible accounts)
        tg_mod.TELEGRAM_CHAT_ACCESS = {100: 'admin', 200: ['other_user']}
        msg_unauth = FakeMessage()
        self._run(ctrl._dispatch('/clearstats', [], msg_unauth, 200))
        self.assertTrue(any('no access to any account' in r for r in msg_unauth.replies), msg_unauth.replies)
        self.assertEqual(len(daily_eng.reset_today_args), 4)

        # 4. Updated help_text() entries
        help_txt = ctrl.help_text(100)
        self.assertIn(
            '/stats [alt] — today (11:00–10:59) & total counters (alt = AltBot cycles & next schedule)',
            help_txt,
        )
        self.assertIn('/resetstats [today] (or /clearstats)', help_txt)

    def test_setzb_any_squad_level_args_dedup_and_help(self):
        class ZBAnyEngine(RecordingEngine):
            def __init__(self, logger):
                super().__init__(logger)
                self.zb_any_calls = []

            def set_ZB_any_squad_level(self, lv):
                self.zb_any_calls.append(lv)
                return True

        eng = ZBAnyEngine(self.logger)
        ctrl = TelegramController({'a': eng}, {'a': FakeDriver()})

        # 1. Valid /setzb any 60 and /setzb any 0 (no notifier -> controller replies)
        msg60 = FakeMessage()
        self._run(ctrl._dispatch('/setzb', ['any', '60'], msg60, 100))
        self.assertTrue(any('<= 60' in r for r in msg60.replies), msg60.replies)

        msg0 = FakeMessage()
        self._run(ctrl._dispatch('/setzb', ['ANY', '0'], msg0, 100))
        self.assertTrue(any('disabled' in r.lower() for r in msg0.replies), msg0.replies)
        self.assertEqual(eng.zb_any_calls, [60, 0])

        # 2. Invalid args -> usage reply, setter NOT called
        for bad_args in (['any'], ['any', '-1'], ['any', 'abc'], ['any', '60', 'extra']):
            msg_bad = FakeMessage()
            self._run(ctrl._dispatch('/setzb', bad_args, msg_bad, 100))
            self.assertTrue(
                any('Usage: /setzb any <level>' in r for r in msg_bad.replies),
                (bad_args, msg_bad.replies),
            )
        self.assertEqual(eng.zb_any_calls, [60, 0])

        # 3. Notifier de-dup: when _notifier is set, controller stays silent
        eng._notifier = lambda _t: None
        msg_dedup = FakeMessage()
        self._run(ctrl._dispatch('/setzb', ['any', '45'], msg_dedup, 100))
        self.assertEqual(eng.zb_any_calls, [60, 0, 45])
        self.assertEqual(msg_dedup.replies, [])

        # 4. Updated help_text() mentions | any <60>
        self.assertIn('| any <60>', ctrl.help_text(100))

    def test_c1_c2_c3_strict_bool_dedup_and_chinese_commas(self):
        class FullRallyGatherEngine(RecordingEngine):
            def __init__(self, logger):
                super().__init__(logger)
                self.de_calls = []
                self.dw_calls = []
                self.zb_calls = []

            def set_DE_preference(self, enabled, min_lv, max_lv=None):
                self.de_calls.append((enabled, min_lv, max_lv))
                return True

            def set_DW_preference(self, enabled, min_lv, max_lv=None):
                self.dw_calls.append((enabled, min_lv, max_lv))
                return True

            def set_ZB_preference(self, enabled, level):
                self.zb_calls.append((enabled, level))
                return True

        eng = FullRallyGatherEngine(self.logger)
        ctrl = TelegramController({'a': eng}, {'a': FakeDriver()})

        # C1: strict bool rejects typos with zero engine calls
        for cmd, bad_args in (
            ('/setde', ['yse', '15,30']),
            ('/setdw', ['enablex', '210,220']),
            ('/setzb', ['nope', '60']),
            ('/setzbwhitelist', ['bad', 'Alice']),
        ):
            msg = FakeMessage()
            self._run(ctrl._dispatch(cmd, bad_args, msg, 100))
            self.assertTrue(any('Usage:' in r for r in msg.replies), (cmd, bad_args, msg.replies))
        self.assertEqual((eng.de_calls, eng.dw_calls, eng.zb_calls, eng.whitelist_calls), ([], [], [], []))

        # C1: valid aliases including enable/disable and whitelist add/remove/del
        for cmd, ok_args in (
            ('/setde', ['enable', '15,30']),
            ('/setdw', ['disable', '210,220']),
            ('/setzb', ['y', '60']),
            ('/setzbwhitelist', ['add', 'Alice']),
            ('/setzbwhitelist', ['remove', 'Alice']),
            ('/setzbwhitelist', ['del', 'Bob']),
        ):
            msg = FakeMessage()
            self._run(ctrl._dispatch(cmd, ok_args, msg, 100))
        self.assertEqual(eng.de_calls, [(True, 15, 30)])
        self.assertEqual(eng.dw_calls, [(False, 210, 220)])
        self.assertEqual(eng.zb_calls, [(True, 60)])
        self.assertEqual(eng.whitelist_calls, [(True, 'Alice'), (False, 'Alice'), (False, 'Bob')])

        # C2: /setzb rejects level <= 0
        for bad_lv in ('0', '-5'):
            msg = FakeMessage()
            self._run(ctrl._dispatch('/setzb', ['on', bad_lv], msg, 100))
            self.assertTrue(any('positive integer' in r.lower() or '>= 1' in r for r in msg.replies), msg.replies)
        self.assertEqual(len(eng.zb_calls), 1)

        # C2: notifier de-dup suppresses controller duplicate replies on success & error
        eng._notifier = lambda _t: None
        for cmd, args in (
            ('/setde', ['on', '20,30']),
            ('/setdw', ['on', '210,220']),
            ('/setzb', ['on', '70']),
            ('/setzbwhitelist', ['on', 'Alice']),
            ('/learnsquads', []),
            ('/setgather', ['squads', '1']),   # invalid (Squad 1 reserved) -> engine notifies
            ('/setgather', ['levels', '99']),  # invalid level -> engine notifies
        ):
            msg = FakeMessage()
            self._run(ctrl._dispatch(cmd, args, msg, 100))
            self.assertEqual(msg.replies, [], (cmd, args, msg.replies))

        # C3: Chinese full-width comma support in /setgather squads and levels
        eng._notifier = None
        msg_sq = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['squads', '2，3，4'], msg_sq, 100))
        self.assertEqual(eng.gather_squads_calls[-1], [2, 3, 4])
        msg_lv = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['levels', '10，9，8'], msg_lv, 100))
        self.assertEqual(eng.gather_levels_calls[-1], [10, 9, 8])

    def test_c4_c5_c6_c7_screenshot_history_submit_iam_and_report_help(self):
        ctrl = TelegramController({'a': self.eng_a}, {'a': FakeDriver()})

        # C4: _send_screenshot catches send_photo errors -> False
        class FailingPhotoBot:
            async def send_photo(self, **kwargs):
                raise RuntimeError('telegram upload timeout')

        ctrl.application = type('FakeApp', (), {'bot': FailingPhotoBot()})()
        self.assertFalse(self._run(ctrl._send_screenshot(100, FakeDriver())))

        # C4: _send_history truncates long output to <= 4096 chars
        for i in range(20):
            self.logger.log_gather(f'Squad 2 -> Gold Lv.10 ' + ('X' * 260) + f' #{i}')
        sent_texts = []

        class CaptureTextBot:
            async def send_message(self, chat_id, text):
                sent_texts.append(text)

        ctrl.application = type('FakeApp', (), {'bot': CaptureTextBot()})()
        self._run(ctrl._send_history(100, self.eng_a, 20))
        self.assertEqual(len(sent_texts), 1)
        self.assertLessEqual(len(sent_texts[0]), 4096)

        # C5: _submit_coro captures (loop, bot) atomically under _loop_lock and passes bot to factory
        from unittest import mock
        sentinel_bot = object()
        seen_bots = []
        ctrl.application = type('FakeApp', (), {'bot': sentinel_bot})()

        class FakeLoop:
            def is_running(self):
                return True

            def is_closed(self):
                return False

        ctrl._loop = FakeLoop()

        def fake_rcts(coro, loop):
            coro.close()
            return type('FakeFuture', (), {'add_done_callback': lambda self, cb: None})()

        async def _factory(bot):
            seen_bots.append(bot)

        with mock.patch.object(tg_mod.asyncio, 'run_coroutine_threadsafe', side_effect=fake_rcts):
            self.assertTrue(ctrl._submit_coro(lambda bot: _factory(bot), label='c5-test'))
        # Close coroutine only executes factory creation; inspect captured bot via synchronous factory wrapper
        seen_sync = []

        def _sync_factory(bot):
            seen_sync.append(bot)
            async def _noop():
                pass
            return _noop()

        with mock.patch.object(tg_mod.asyncio, 'run_coroutine_threadsafe', side_effect=fake_rcts):
            self.assertTrue(ctrl._submit_coro(_sync_factory, label='c5-sync'))
        self.assertEqual(seen_sync, [sentinel_bot])

        # C6: /logs requires admin; _route_to_chats('') skips zero-access chats
        tg_mod.TELEGRAM_CHAT_ACCESS = {100: 'admin', 200: ['a'], 300: []}
        for non_admin in (200, 300):
            msg_logs = FakeMessage()
            self._run(ctrl._dispatch('/logs', [], msg_logs, non_admin))
            self.assertEqual(msg_logs.replies, ['⛔ Admin access required for /logs.'])
        unscoped = set(ctrl._route_to_chats(''))
        self.assertIn(100, unscoped)
        self.assertIn(200, unscoped)
        self.assertNotIn(300, unscoped)

        # C7 & C1 help_text wording (Wave 5b: /setzbwhitelist merged into /setzb whitelist)
        help_txt = ctrl.help_text(100)
        self.assertIn('/report — stats + settings (text)', help_txt)
        self.assertIn('whitelist <on|off|add|remove>', help_txt)
        self.assertNotIn('/setzbwhitelist', help_txt)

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

    def test_squads_calls_format_squads_with_refresh_true_and_handles_zero_arg_fallback(self):
        # 1. Engine supporting refresh=True receives refresh=True
        refresh_args = []

        class LiveSquadsEngine(RecordingEngine):
            def format_squads(self, refresh=False):
                refresh_args.append(refresh)
                return 'Squad status:\n🟠 Squad 1 (DW/ZB): GATHERING (採集中 02:45:10) [tracked]'

        eng_live = LiveSquadsEngine(self.logger)
        eng_live.preview_img = None
        ctrl_live = TelegramController({'live': eng_live}, {'live': FakeDriver()})
        msg_live = FakeMessage()
        self._run(ctrl_live._dispatch('/squads', [], msg_live, 100))
        self.assertEqual(refresh_args, [True])
        self.assertTrue(any('GATHERING (採集中 02:45:10)' in r for r in msg_live.replies), msg_live.replies)

        # 2. Legacy 0-arg format_squads() fake falls back cleanly on TypeError
        zero_arg_calls = []

        class ZeroArgSquadsEngine(RecordingEngine):
            def format_squads(self):
                zero_arg_calls.append(True)
                return 'Squad status:\n🟢 Squad 1 (DW/ZB): IDLE [untracked]'

        eng_legacy = ZeroArgSquadsEngine(self.logger)
        eng_legacy.preview_img = None
        ctrl_legacy = TelegramController({'legacy': eng_legacy}, {'legacy': FakeDriver()})
        msg_legacy = FakeMessage()
        self._run(ctrl_legacy._dispatch('/squads', [], msg_legacy, 100))
        self.assertEqual(zero_arg_calls, [True])
        self.assertTrue(any('Squad 1 (DW/ZB): IDLE' in r for r in msg_legacy.replies), msg_legacy.replies)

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

        # dailyrecall on/off (+ daily_recall alias + invalid)
        msg_dr = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['dailyrecall', 'off'], msg_dr, 100))
        self.assertEqual(self.eng_a.daily_recall_calls[-1], False)
        self.assertTrue(any('Gather dailyrecall set to off' in r for r in msg_dr.replies))
        self._run(ctrl._dispatch('/setgather', ['daily_recall', 'on'], FakeMessage(), 100))
        self.assertEqual(self.eng_a.daily_recall_calls[-1], True)
        msg_dr_bad = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['dailyrecall', 'maybe'], msg_dr_bad, 100))
        self.assertEqual(msg_dr_bad.replies, ['Usage: /setgather dailyrecall <on|off>'])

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

        # levels valid (range & legacy list) & invalid
        msg_lv = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['levels', '10,9,8,7'], msg_lv, 100))
        self.assertEqual(self.eng_a.gather_levels_calls[-1], [10, 9, 8, 7])
        self.assertTrue(any('Gather levels set to: 10→9→8→7' in r for r in msg_lv.replies))
        for raw_lv, expected_lv in (
            (['6,12'], [12, 11, 10, 9, 8, 7, 6]),
            (['12-6'], [12, 11, 10, 9, 8, 7, 6]),
            (['6-12'], [12, 11, 10, 9, 8, 7, 6]),
            (['6，12'], [12, 11, 10, 9, 8, 7, 6]),
            (['6', '12'], [12, 11, 10, 9, 8, 7, 6]),
            (['12'], [12]),
        ):
            m_rng = FakeMessage()
            self._run(ctrl._dispatch('/setgather', ['levels'] + raw_lv, m_rng, 100))
            self.assertEqual(self.eng_a.gather_levels_calls[-1], expected_lv, raw_lv)
        msg_lv_bad1 = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['levels', '99'], msg_lv_bad1, 100))
        self.assertTrue(any('Invalid levels' in r for r in msg_lv_bad1.replies))
        msg_lv_bad2 = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['levels', 'foo'], msg_lv_bad2, 100))
        self.assertEqual(msg_lv_bad2.replies, ['Usage: /setgather levels <min,max> (e.g. 6,12 or 6-12)'])

        # Unknown subcommand -> usage
        msg_unk = FakeMessage()
        self._run(ctrl._dispatch('/setgather', ['bogus'], msg_unk, 100))
        self.assertTrue(any('/setgather monday' in r and '/setgather levels' in r for r in msg_unk.replies))

        # Notifier de-dup: wired _notifier suppresses duplicate direct replies on valid mutations
        self.eng_a._notifier = lambda _t: None
        try:
            for args in (['monday', 'on'], ['satpause', 'off'], ['dailyrecall', 'off'], ['squads', '2,3'], ['levels', '10,9']):
                m = FakeMessage()
                self._run(ctrl._dispatch('/setgather', args, m, 100))
                self.assertEqual(m.replies, [], f'/setgather {args} emitted duplicate reply: {m.replies}')
        finally:
            self.eng_a._notifier = None

        # /setdw status (no args) & /setdw daily|auto on|off (+ dedup)
        msg_dw0 = FakeMessage()
        self._run(ctrl._dispatch('/setdw', [], msg_dw0, 100))
        self.assertTrue(any('Daily 11:00 auto-DW' in r and '/setdw daily <on|off>' in r for r in msg_dw0.replies))
        msg_dw_off = FakeMessage()
        self._run(ctrl._dispatch('/setdw', ['daily', 'off'], msg_dw_off, 100))
        self.assertEqual(self.eng_a.daily_dw_calls[-1], False)
        self.assertTrue(any('Daily 11:00 auto-DW set to off' in r for r in msg_dw_off.replies))
        self._run(ctrl._dispatch('/setdw', ['auto', 'on'], FakeMessage(), 100))
        self.assertEqual(self.eng_a.daily_dw_calls[-1], True)
        msg_dw_bad = FakeMessage()
        self._run(ctrl._dispatch('/setdw', ['daily', 'bogus'], msg_dw_bad, 100))
        self.assertEqual(msg_dw_bad.replies, ['Usage: /setdw daily <on|off>'])
        self.eng_a._notifier = lambda _t: None
        try:
            m_dw_dup = FakeMessage()
            self._run(ctrl._dispatch('/setdw', ['daily', 'on'], m_dw_dup, 100))
            self.assertEqual(m_dw_dup.replies, [])
        finally:
            self.eng_a._notifier = None

        # /setde status (no args) & /setde daily|auto <on|off|count> (+ dedup)
        msg_de0 = FakeMessage()
        self._run(ctrl._dispatch('/setde', [], msg_de0, 100))
        self.assertTrue(any('Daily auto-DE' in r and '/setde daily <on|off|40>' in r for r in msg_de0.replies))
        msg_de_off = FakeMessage()
        self._run(ctrl._dispatch('/setde', ['daily', 'off'], msg_de_off, 100))
        self.assertEqual(self.eng_a.daily_de_calls[-1], (False, None))
        self.assertTrue(any('Daily auto-DE set to off' in r for r in msg_de_off.replies))
        msg_de_num = FakeMessage()
        self._run(ctrl._dispatch('/setde', ['daily', '40'], msg_de_num, 100))
        self.assertEqual(self.eng_a.daily_de_calls[-1], (True, 40))
        self.assertTrue(any('target: 40' in r for r in msg_de_num.replies))
        self._run(ctrl._dispatch('/setde', ['auto', 'on', '25'], FakeMessage(), 100))
        self.assertEqual(self.eng_a.daily_de_calls[-1], (True, 25))
        for bad_de in (['daily'], ['daily', '0'], ['daily', 'bogus'], ['daily', 'on', '0']):
            msg_de_bad = FakeMessage()
            self._run(ctrl._dispatch('/setde', bad_de, msg_de_bad, 100))
            self.assertTrue(any('Usage: /setde daily <on|off|count>' in r for r in msg_de_bad.replies), (bad_de, msg_de_bad.replies))
        self.eng_a._notifier = lambda _t: None
        try:
            m_de_dup = FakeMessage()
            self._run(ctrl._dispatch('/setde', ['daily', '30'], m_de_dup, 100))
            self.assertEqual(m_de_dup.replies, [])
        finally:
            self.eng_a._notifier = None

        # Help text documents /setgather, /setdw daily, and /setde daily
        self.assertIn('/setgather', ctrl.help_text())
        self.assertIn('dailyrecall', ctrl.help_text())
        self.assertIn('daily <on|off>', ctrl.help_text())
        self.assertIn('daily <on|off|count>', ctrl.help_text())

    def test_setde_level_ranges_validation_and_help_text(self):
        de_calls = []

        class DEEngine(RecordingEngine):
            def set_DE_preference(self, enabled, level, max_level=None):
                de_calls.append((enabled, level, max_level))
                return True

        eng = DEEngine(self.logger)
        ctrl = TelegramController({'a': eng}, {'a': FakeDriver()})

        # Valid formats: comma, Chinese comma, space-separated, single int
        for args, expected_call, expected_reply_frag in (
            (['yes', '15,30'], (True, 15, 30), 'level=15-30'),
            (['yes', '15，30'], (True, 15, 30), 'level=15-30'),
            (['yes', '15', '30'], (True, 15, 30), 'level=15-30'),
            (['no', '30'], (False, 30, None), 'level=30'),
        ):
            msg = FakeMessage()
            self._run(ctrl._dispatch('/setde', args, msg, 100))
            self.assertEqual(de_calls[-1], expected_call, args)
            self.assertTrue(any(expected_reply_frag in r for r in msg.replies), msg.replies)

        # Invalid bounds & syntax rejected without calling engine
        calls_before = len(de_calls)
        for bad in (['yes', '30,15'], ['yes', '0,10'], ['yes', 'abc'], ['yes'], ['yes', '1', '2', '3']):
            msg_bad = FakeMessage()
            self._run(ctrl._dispatch('/setde', bad, msg_bad, 100))
            self.assertTrue(any('Usage: /setde <enabled> <min,max>' in r for r in msg_bad.replies), (bad, msg_bad.replies))
        self.assertEqual(len(de_calls), calls_before)

        # Legacy 2-arg fallback on TypeError
        legacy_calls = []

        class LegacyDEEngine(RecordingEngine):
            def set_DE_preference(self, enabled, level):
                legacy_calls.append((enabled, level))
                return True

        ctrl_leg = TelegramController({'a': LegacyDEEngine(self.logger)}, {'a': FakeDriver()})
        msg_leg = FakeMessage()
        self._run(ctrl_leg._dispatch('/setde', ['yes', '15,30'], msg_leg, 100))
        self.assertEqual(legacy_calls, [(True, 30)])

        # help_text documents /setde range & /enable rally sub-task rule
        help_txt = ctrl.help_text()
        self.assertIn('/setde <enabled> <min,max>', help_txt)
        self.assertIn('default Squads 2/3', help_txt)
        self.assertIn('direct /enable rally is disabled', help_txt)

    def test_setdw_level_ranges_validation_and_help_text(self):
        dw_calls = []

        class DWEngine(RecordingEngine):
            def set_DW_preference(self, enabled, level, max_level=None):
                dw_calls.append((enabled, level, max_level))
                return True

        eng = DWEngine(self.logger)
        ctrl = TelegramController({'a': eng}, {'a': FakeDriver()})

        for args, expected_call, expected_reply_frag in (
            (['yes', '210,220'], (True, 210, 220), 'level=210-220'),
            (['yes', '210，220'], (True, 210, 220), 'level=210-220'),
            (['yes', '210', '220'], (True, 210, 220), 'level=210-220'),
            (['no', '210'], (False, 210, None), 'level=210'),
        ):
            msg = FakeMessage()
            self._run(ctrl._dispatch('/setdw', args, msg, 100))
            self.assertEqual(dw_calls[-1], expected_call, args)
            self.assertTrue(any(expected_reply_frag in r for r in msg.replies), msg.replies)

        calls_before = len(dw_calls)
        for bad in (['yes', '220,210'], ['yes', '0,10'], ['yes', 'abc'], ['yes'], ['yes', '1', '2', '3']):
            msg_bad = FakeMessage()
            self._run(ctrl._dispatch('/setdw', bad, msg_bad, 100))
            self.assertTrue(any('Usage: /setdw <enabled> <min,max>' in r for r in msg_bad.replies), (bad, msg_bad.replies))
        self.assertEqual(len(dw_calls), calls_before)

        legacy_calls = []

        class LegacyDWEngine(RecordingEngine):
            def set_DW_preference(self, enabled, level):
                legacy_calls.append((enabled, level))
                return True

        ctrl_leg = TelegramController({'a': LegacyDWEngine(self.logger)}, {'a': FakeDriver()})
        msg_leg = FakeMessage()
        self._run(ctrl_leg._dispatch('/setdw', ['yes', '210,220'], msg_leg, 100))
        self.assertEqual(legacy_calls, [(True, 220)])

        help_txt = ctrl.help_text()
        self.assertIn('/setdw <enabled> <min,max>', help_txt)
        self.assertIn('210,220', help_txt)

    def test_enable_disable_rally_subtask_routing_usage_and_help_text(self):
        enabled_calls = []
        disabled_calls = []

        class ToggleEngine(RecordingEngine):
            def enable_task(self, name):
                enabled_calls.append(name)

            def disable_task(self, name):
                disabled_calls.append(name)

        ctrl = TelegramController({'a': ToggleEngine(self.logger)}, {'a': FakeDriver()})

        # Empty-arg usage hints
        msg_en_usage = FakeMessage()
        self._run(ctrl._dispatch('/enable', [], msg_en_usage, 100))
        self.assertEqual(
            msg_en_usage.replies,
            ['Usage: /enable <dig|help|lucky_gift|congratulations|gather|alli_gather|de|ds|dw|zb>'],
        )

        msg_dis_usage = FakeMessage()
        self._run(ctrl._dispatch('/disable', [], msg_dis_usage, 100))
        self.assertEqual(
            msg_dis_usage.replies,
            ['Usage: /disable <dig|help|lucky_gift|congratulations|gather|alli_gather|rally|de|ds|dw|zb>'],
        )

        # Forwarded lowercase arguments
        for arg in ('DE', 'rally'):
            self._run(ctrl._dispatch('/enable', [arg], FakeMessage(), 100))
        for arg in ('rally', 'DW'):
            self._run(ctrl._dispatch('/disable', [arg], FakeMessage(), 100))
        self.assertEqual(enabled_calls, ['de', 'rally'])
        self.assertEqual(disabled_calls, ['rally', 'dw'])

        # help_text documents /enable de|ds|dw|zb, disabled direct /enable rally, and /disable rally
        help_txt = ctrl.help_text()
        self.assertIn('de, ds, dw, zb', help_txt)
        self.assertIn('direct /enable rally is disabled', help_txt)
        self.assertIn('rally disables all DE/DS/DW/ZB sub-tasks', help_txt)
        self.assertIn('/setds', help_txt)

    def test_setds_command_view_and_update(self):
        ds_calls = []
        ds_daily_calls = []

        class DSEngine(RecordingEngine):
            def format_ds_status(self):
                return (
                    '❌ DS (鐵血戰車): disabled\n'
                    'Level: Lv 30-30 | Squads: 2,3 | Whitelist: none\n'
                    'Daily limit: OFF (today 0)'
                )

            def set_DS_preference(self, enabled, min_lv, max_lv=None):
                ds_calls.append((enabled, min_lv, max_lv))
                return True

            def set_daily_ds(self, target):
                ds_daily_calls.append(target)
                return isinstance(target, int) and not isinstance(target, bool) and target >= 0

        eng = DSEngine(self.logger)
        ctrl = TelegramController({'a': eng}, {'a': FakeDriver()})

        msg_view = FakeMessage()
        self._run(ctrl._dispatch('/setds', [], msg_view, 100))
        self.assertTrue(
            any('DS (鐵血戰車)' in r and 'Usage: /setds' in r and '/setds daily <count|off>' in r for r in msg_view.replies),
            msg_view.replies,
        )

        msg_set = FakeMessage()
        self._run(ctrl._dispatch('/setds', ['yes', '15,30'], msg_set, 100))
        self.assertEqual(ds_calls, [(True, 15, 30)])
        self.assertTrue(any('enabled=True, level=15-30' in r for r in msg_set.replies), msg_set.replies)

        # /setds daily <count|off|0>
        msg_daily_num = FakeMessage()
        self._run(ctrl._dispatch('/setds', ['daily', '20'], msg_daily_num, 100))
        self.assertEqual(ds_daily_calls[-1], 20)
        self.assertTrue(any('Daily DS limit set to 20' in r for r in msg_daily_num.replies), msg_daily_num.replies)

        msg_daily_off = FakeMessage()
        self._run(ctrl._dispatch('/setds', ['daily', 'off'], msg_daily_off, 100))
        self.assertEqual(ds_daily_calls[-1], 0)
        self.assertTrue(any('Daily DS limit disabled' in r for r in msg_daily_off.replies), msg_daily_off.replies)

        msg_daily_zero = FakeMessage()
        self._run(ctrl._dispatch('/setds', ['daily', '0'], msg_daily_zero, 100))
        self.assertEqual(ds_daily_calls[-1], 0)

        before = len(ds_daily_calls)
        for bad in (['daily'], ['daily', '-5'], ['daily', 'abc'], ['daily', '10', '20']):
            msg_bad = FakeMessage()
            self._run(ctrl._dispatch('/setds', bad, msg_bad, 100))
            self.assertTrue(any('Usage: /setds daily' in r for r in msg_bad.replies), (bad, msg_bad.replies))
        self.assertEqual(len(ds_daily_calls), before)

        self.assertIn('/setds <enabled> <min,max> | squads <2,3> | daily <count|off>', ctrl.help_text())
        self.assertIn('| name <text|reset>', ctrl.help_text())

        # /setds name [<name>|reset]
        ds_name_calls = []

        def _fake_set_ds_name(val):
            ds_name_calls.append(val)
            eng.rally_ds_name = val or '鐵血戰車'
            return True

        eng.rally_ds_name = '鐵血戰車'
        eng.set_rally_ds_name = _fake_set_ds_name

        msg_name_view = FakeMessage()
        self._run(ctrl._dispatch('/setds', ['name'], msg_name_view, 100))
        self.assertTrue(any('鐵血戰車' in r and 'Usage: /setds name' in r for r in msg_name_view.replies), msg_name_view.replies)

        msg_name_set = FakeMessage()
        self._run(ctrl._dispatch('/setds', ['name', '暴虐', '戰車'], msg_name_set, 100))
        self.assertEqual(ds_name_calls[-1], '暴虐 戰車')
        self.assertTrue(any('暴虐 戰車' in r for r in msg_name_set.replies), msg_name_set.replies)

        msg_name_view2 = FakeMessage()
        self._run(ctrl._dispatch('/setds', ['name'], msg_name_view2, 100))
        self.assertTrue(any('暴虐 戰車' in r and 'default:' in r for r in msg_name_view2.replies), msg_name_view2.replies)

        msg_name_reset = FakeMessage()
        self._run(ctrl._dispatch('/setds', ['name', 'reset'], msg_name_reset, 100))
        self.assertIsNone(ds_name_calls[-1])
        self.assertTrue(any('reset to config default' in r for r in msg_name_reset.replies), msg_name_reset.replies)

    def test_setde_setdw_setzb_squads_subcommand_dedup_and_help_text(self):
        squad_calls = []

        class RallySquadsEngine(RecordingEngine):
            def set_rally_squads(self, rally_name, squads):
                squad_calls.append((rally_name, list(squads)))
                return True

        eng = RallySquadsEngine(self.logger)
        ctrl = TelegramController({'a': eng}, {'a': FakeDriver()})

        for cmd, args, expected_call, expected_frag in (
            ('/setde', ['squads', '2,3'], ('DE', [2, 3]), 'Doom Elite squads set to [2, 3]'),
            ('/setds', ['squads', '2,4'], ('DS', [2, 4]), 'squads set to [2, 4]'),
            ('/setdw', ['squads', '1，2', '2'], ('DW', [1, 2]), 'Doom Walker squads set to [1, 2]'),
            ('/setzb', ['squads', '1', '4'], ('ZB', [1, 4]), 'Zombie Boss squads set to [1, 4]'),
        ):
            msg = FakeMessage()
            self._run(ctrl._dispatch(cmd, args, msg, 100))
            self.assertEqual(squad_calls[-1], expected_call, (cmd, args))
            self.assertTrue(any(expected_frag in r for r in msg.replies), msg.replies)

        # Invalid squad inputs rejected without calling engine
        before = len(squad_calls)
        for cmd, bad in (
            ('/setde', ['squads']),
            ('/setdw', ['squads', '0']),
            ('/setzb', ['squads', '5']),
            ('/setde', ['squads', 'abc']),
        ):
            msg_bad = FakeMessage()
            self._run(ctrl._dispatch(cmd, bad, msg_bad, 100))
            self.assertTrue(any(f'Usage: {cmd} squads' in r for r in msg_bad.replies), (cmd, bad, msg_bad.replies))
        self.assertEqual(len(squad_calls), before)

        # Notifier de-dup: wired _notifier suppresses duplicate direct reply
        eng._notifier = lambda _t: None
        msg_dedup = FakeMessage()
        self._run(ctrl._dispatch('/setde', ['squads', '2,4'], msg_dedup, 100))
        self.assertEqual(squad_calls[-1], ('DE', [2, 4]))
        self.assertEqual(msg_dedup.replies, [])

        # help_text documents squads subcommand on /setde, /setdw, /setzb
        help_txt = ctrl.help_text()
        self.assertIn('| squads <2,3>', help_txt)
        self.assertIn('/setdw <enabled> <min,max> | squads <1>', help_txt)
        self.assertIn('/setzb <enabled> <level> | squads <1>', help_txt)


class TestAutoStartCLIAndLifecycle(unittest.TestCase):
    def test_main_parse_args_default_and_start_flags(self):
        import main as main_mod

        self.assertFalse(main_mod.parse_args([]).start)
        self.assertTrue(main_mod.parse_args(['--start']).start)
        self.assertTrue(main_mod.parse_args(['-s']).start)

    def _make_fake_app(self, on_polling=None):
        class FakeUpdater:
            async def start_polling(self, drop_pending_updates=True):
                if on_polling:
                    on_polling()

            async def stop(self):
                pass

        class FakeApp:
            def __init__(self):
                self.updater = FakeUpdater()

            async def initialize(self):
                pass

            async def start(self):
                pass

            async def stop(self):
                pass

            async def shutdown(self):
                pass

        return FakeApp()

    def test_auto_start_false_does_not_call_start_loop(self):
        import threading

        class SpyEngine:
            def __init__(self):
                self.exit_event = threading.Event()
                self.start_calls = 0

            def start_loop(self):
                self.start_calls += 1

        eng = SpyEngine()
        ctrl = TelegramController({'a': eng}, {'a': FakeDriver()}, auto_start=False)
        ctrl.application = self._make_fake_app()

        class InstantCancelEvent:
            async def wait(self):
                raise asyncio.CancelledError()

        orig_event = tg_mod.asyncio.Event
        tg_mod.asyncio.Event = InstantCancelEvent
        try:
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(ctrl._run())
        finally:
            tg_mod.asyncio.Event = orig_event

        self.assertEqual(eng.start_calls, 0)
        self.assertFalse(ctrl._auto_started)

    def test_auto_start_true_fires_after_loop_ready_isolates_errors_and_survives_reconnect(self):
        import threading

        class FailingEngine:
            def __init__(self):
                self.exit_event = threading.Event()
                self.start_calls = 0

            def start_loop(self):
                self.start_calls += 1
                raise RuntimeError('simulated engine start_loop error')

        class GoodEngine:
            def __init__(self, controller_ref):
                self.exit_event = threading.Event()
                self.start_calls = 0
                self.loop_active_during_start = []
                self._ctrl_ref = controller_ref

            def start_loop(self):
                self.start_calls += 1
                self.loop_active_during_start.append(self._ctrl_ref[0]._get_active_loop() is not None)

        ctrl_ref = [None]
        eng_bad = FailingEngine()
        eng_ok = GoodEngine(ctrl_ref)
        ctrl = TelegramController({'bad': eng_bad, 'ok': eng_ok}, {'bad': FakeDriver(), 'ok': FakeDriver()}, auto_start=True)
        ctrl_ref[0] = ctrl

        polling_attempts = {'n': 0}
        ctrl.application = self._make_fake_app(on_polling=lambda: polling_attempts.__setitem__('n', polling_attempts['n'] + 1))
        ctrl._build_application = lambda: self._make_fake_app(
            on_polling=lambda: polling_attempts.__setitem__('n', polling_attempts['n'] + 1)
        )

        wait_calls = {'n': 0}

        class ReconnectOnceEvent:
            async def wait(self):
                wait_calls['n'] += 1
                if wait_calls['n'] == 1:
                    raise RuntimeError('simulated transient polling drop')
                raise asyncio.CancelledError()

        async def fast_sleep(_delay):
            return None

        orig_event = tg_mod.asyncio.Event
        orig_sleep = tg_mod.asyncio.sleep
        tg_mod.asyncio.Event = ReconnectOnceEvent
        tg_mod.asyncio.sleep = fast_sleep
        try:
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(ctrl._run())
        finally:
            tg_mod.asyncio.Event = orig_event
            tg_mod.asyncio.sleep = orig_sleep

        # Two polling attempts (initial + reconnect), but start_loop fired ONCE per engine
        self.assertEqual(polling_attempts['n'], 2)
        self.assertEqual(eng_bad.start_calls, 1)
        self.assertEqual(eng_ok.start_calls, 1)
        self.assertEqual(eng_ok.loop_active_during_start, [True])
        self.assertTrue(ctrl._auto_started)


class TestRebootCommandAndMainExit(unittest.TestCase):
    def setUp(self):
        self._orig_access = tg_mod.TELEGRAM_CHAT_ACCESS
        self._orig_allowed = tg_mod.TELEGRAM_ALLOWED_CHATS
        tg_mod.TELEGRAM_CHAT_ACCESS = {
            100: 'admin',
            200: ['acc_a'],
            300: [],
        }
        tg_mod.TELEGRAM_ALLOWED_CHATS = set()

    def tearDown(self):
        tg_mod.TELEGRAM_CHAT_ACCESS = self._orig_access
        tg_mod.TELEGRAM_ALLOWED_CHATS = self._orig_allowed

    def _make_stub_engines(self):
        import threading

        class MinimalEngine:
            def __init__(self, uid):
                self.user_id = uid
                self.exit_event = threading.Event()
                self.status = 'STOPPED'

        return {'acc_a': MinimalEngine('acc_a'), 'acc_b': MinimalEngine('acc_b')}

    def test_reboot_dispatch_args_iam_no_setuser_and_help_text(self):
        engines = self._make_stub_engines()
        ctrl = TelegramController(engines, {'acc_a': FakeDriver(), 'acc_b': FakeDriver()})

        # help_text mentions /reboot [start|main|alt]
        self.assertIn('/reboot [start|main|alt]', ctrl.help_text(100))

        async def _verify():
            # 1. IAM guard (C6): both 0-account chat 300 AND restricted single-account chat 200 are denied (admin-only)
            ev = asyncio.Event()
            ctrl._stop_event = ev
            for non_admin_cid in (300, 200):
                msg_denied = FakeMessage()
                await ctrl._dispatch('/reboot', [], msg_denied, non_admin_cid)
                self.assertEqual(msg_denied.replies, ['⛔ Admin access required for /reboot.'])
                self.assertEqual(ctrl.exit_code, 0)
                self.assertFalse(ev.is_set())

            # 2. Invalid args -> usage reply, no shutdown
            for bad_args in (['foo'], ['start', 'extra'], ['alt', 'extra'], ['main', 'bogus']):
                msg_bad = FakeMessage()
                await ctrl._dispatch('/reboot', bad_args, msg_bad, 100)
                self.assertTrue(any('Usage: /reboot [start|main [start|paused]|alt]' in r for r in msg_bad.replies), msg_bad.replies)
                self.assertEqual(ctrl.exit_code, 0)
                self.assertFalse(ev.is_set())

            # 3. /reboot (no args) works for admin in multi-account mode WITHOUT /setuser -> EXIT_REBOOT (42)
            self.assertNotIn(100, ctrl._active_user)
            msg_paused = FakeMessage()
            await ctrl._dispatch('/reboot', [], msg_paused, 100)
            self.assertEqual(ctrl.exit_code, tg_mod.EXIT_REBOOT)
            self.assertEqual(tg_mod.EXIT_REBOOT, 42)
            self.assertTrue(ev.is_set())
            self.assertTrue(any('paused' in r for r in msg_paused.replies), msg_paused.replies)

            # 4. /reboot start / -s / --start / s / START (admin chat 100) -> EXIT_REBOOT_START (43)
            for arg in ('start', '-s', '--start', 's', 'START'):
                ev2 = asyncio.Event()
                ctrl._stop_event = ev2
                ctrl.exit_code = 0
                msg_start = FakeMessage()
                await ctrl._dispatch('/reboot', [arg], msg_start, 100)
                self.assertEqual(ctrl.exit_code, tg_mod.EXIT_REBOOT_START, f'arg={arg}')
                self.assertEqual(tg_mod.EXIT_REBOOT_START, 43)
                self.assertTrue(ev2.is_set(), f'arg={arg}')
                self.assertTrue(any('auto-start (-s)' in r for r in msg_start.replies), msg_start.replies)

            # 5. /reboot main / /reboot main start -> EXIT_REBOOT_MAIN_ONLY_START (47)
            for main_args in (['main'], ['main', 'start'], ['main', '-s']):
                ev3 = asyncio.Event()
                ctrl._stop_event = ev3
                ctrl.exit_code = 0
                msg_m = FakeMessage()
                await ctrl._dispatch('/reboot', main_args, msg_m, 100)
                self.assertEqual(ctrl.exit_code, tg_mod.EXIT_REBOOT_MAIN_ONLY_START, f'args={main_args}')
                self.assertEqual(tg_mod.EXIT_REBOOT_MAIN_ONLY_START, 47)
                self.assertTrue(ev3.is_set(), f'args={main_args}')

            # 6. /reboot main paused -> EXIT_REBOOT_MAIN_ONLY (46)
            ev4 = asyncio.Event()
            ctrl._stop_event = ev4
            ctrl.exit_code = 0
            msg_mp = FakeMessage()
            await ctrl._dispatch('/reboot', ['main', 'paused'], msg_mp, 100)
            self.assertEqual(ctrl.exit_code, tg_mod.EXIT_REBOOT_MAIN_ONLY)
            self.assertEqual(tg_mod.EXIT_REBOOT_MAIN_ONLY, 46)
            self.assertTrue(ev4.is_set())

        asyncio.run(_verify())

    def test_reboot_alt_supervised_unsupervised_iam_and_main_reboot_notice(self):
        import tempfile
        from unittest import mock

        engines = self._make_stub_engines()
        ctrl = TelegramController(engines, {'acc_a': FakeDriver(), 'acc_b': FakeDriver()})

        async def _verify():
            with tempfile.TemporaryDirectory() as tmp:
                trigger_path = os.path.join(tmp, 'logs_alt', '.reboot_alt')
                with mock.patch.object(tg_mod, 'BASE_DIR', tmp):
                    # 1. Non-admin denied even when supervised
                    with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}, clear=False):
                        for non_admin_cid in (200, 300):
                            ev = asyncio.Event()
                            ctrl._stop_event = ev
                            msg_denied = FakeMessage()
                            await ctrl._dispatch('/reboot', ['alt'], msg_denied, non_admin_cid)
                            self.assertEqual(msg_denied.replies, ['⛔ Admin access required for /reboot.'])
                            self.assertFalse(os.path.exists(trigger_path))
                            self.assertEqual(ctrl.exit_code, 0)
                            self.assertFalse(ev.is_set())

                    # 2. Admin when NOT supervised -> warning, no trigger file, no shutdown
                    with mock.patch.dict(os.environ, {}, clear=False) as env_dict:
                        env_dict.pop('BOT_SUPERVISED', None)
                        ev = asyncio.Event()
                        ctrl._stop_event = ev
                        msg_unsup = FakeMessage()
                        await ctrl._dispatch('/reboot', ['alt'], msg_unsup, 100)
                        self.assertTrue(
                            any('supervisor.py' in r for r in msg_unsup.replies),
                            msg_unsup.replies,
                        )
                        self.assertFalse(os.path.exists(trigger_path))
                        self.assertEqual(ctrl.exit_code, 0)
                        self.assertFalse(ev.is_set())

                    # 3. Admin when supervised -> creates logs_alt/.reboot_alt, does NOT stop main.py
                    with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}, clear=False):
                        for arg in ('alt', 'ALT', 'Alt'):
                            if os.path.exists(trigger_path):
                                os.remove(trigger_path)
                            ev = asyncio.Event()
                            ctrl._stop_event = ev
                            ctrl.exit_code = 0
                            msg_ok = FakeMessage()
                            await ctrl._dispatch('/reboot', [arg], msg_ok, 100)
                            self.assertTrue(os.path.isfile(trigger_path), f'arg={arg}')
                            self.assertEqual(ctrl.exit_code, 0)
                            self.assertFalse(ev.is_set())
                            self.assertTrue(
                                any('alt_main.py' in r for r in msg_ok.replies),
                                msg_ok.replies,
                            )

                        # 4. Supervised /reboot and /reboot start mention 10-minute alt restart
                        ev_m = asyncio.Event()
                        ctrl._stop_event = ev_m
                        msg_main = FakeMessage()
                        await ctrl._dispatch('/reboot', [], msg_main, 100)
                        self.assertEqual(ctrl.exit_code, tg_mod.EXIT_REBOOT)
                        self.assertTrue(ev_m.is_set())
                        self.assertTrue(any('10 min' in r for r in msg_main.replies), msg_main.replies)

        asyncio.run(_verify())

    def test_join_dget_command_supervised_unsupervised_and_iam(self):
        import tempfile
        from unittest import mock

        engines = self._make_stub_engines()
        ctrl = TelegramController(engines, {'acc_a': FakeDriver(), 'acc_b': FakeDriver()})
        self.assertIn('/join_DGET', ctrl.help_text(100))

        async def _verify():
            with tempfile.TemporaryDirectory() as tmp:
                trigger_path = os.path.join(tmp, 'logs_alt', '.reboot_alt')
                with mock.patch.object(tg_mod, 'BASE_DIR', tmp):
                    # 1. Non-admin denied
                    with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}, clear=False):
                        msg_denied = FakeMessage()
                        await ctrl._dispatch('/join_dget', [], msg_denied, 200)
                        self.assertEqual(msg_denied.replies, ['⛔ Admin access required for /join_DGET.'])
                        self.assertFalse(os.path.exists(trigger_path))

                    # 2. Admin when NOT supervised -> warning, no trigger file
                    with mock.patch.dict(os.environ, {}, clear=False) as env_dict:
                        env_dict.pop('BOT_SUPERVISED', None)
                        msg_unsup = FakeMessage()
                        await ctrl._dispatch('/join_dget', [], msg_unsup, 100)
                        self.assertTrue(any('supervisor.py' in r for r in msg_unsup.replies), msg_unsup.replies)
                        self.assertFalse(os.path.exists(trigger_path))

                    # 3. Admin when supervised -> writes 'join_dget' to logs_alt/.reboot_alt without stopping main
                    with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}, clear=False):
                        ev = asyncio.Event()
                        ctrl._stop_event = ev
                        ctrl.exit_code = 0
                        msg_ok = FakeMessage()
                        await ctrl._dispatch('/join_dget', [], msg_ok, 100)
                        self.assertTrue(os.path.isfile(trigger_path))
                        with open(trigger_path, 'r', encoding='utf-8') as f:
                            self.assertEqual(f.read().strip(), 'join_dget')
                        self.assertEqual(ctrl.exit_code, 0)
                        self.assertFalse(ev.is_set())
                        self.assertTrue(any('DGET' in r for r in msg_ok.replies), msg_ok.replies)

        asyncio.run(_verify())

    def test_record_vs_daily_and_weekly_commands_supervised_iam_and_help(self):
        import json
        import tempfile
        from unittest import mock

        engines = self._make_stub_engines()
        ctrl = TelegramController(engines, {'acc_a': FakeDriver(), 'acc_b': FakeDriver()})
        help_txt = ctrl.help_text(100)
        self.assertIn('/record_vs_daily', help_txt)
        self.assertIn('/record_vs_weekly', help_txt)
        self.assertIn('/record_contribute', help_txt)

        async def _verify():
            with tempfile.TemporaryDirectory() as tmp:
                trigger_path = os.path.join(tmp, 'logs_alt', '.run_vs_records')
                with mock.patch.object(tg_mod, 'BASE_DIR', tmp):
                    # 1. Non-admin denied for all VS record commands
                    with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}, clear=False):
                        for cmd in ('/record_vs_daily', '/record_vs_weekly', '/record_contribute'):
                            msg_denied = FakeMessage()
                            await ctrl._dispatch(cmd, [], msg_denied, 200)
                            self.assertTrue(any('Admin access required' in r for r in msg_denied.replies))
                            self.assertFalse(os.path.exists(trigger_path))

                    # 2. Admin when NOT supervised -> warning, no trigger file
                    with mock.patch.dict(os.environ, {}, clear=False) as env_dict:
                        env_dict.pop('BOT_SUPERVISED', None)
                        for cmd in ('/record_vs_daily', '/record_vs_weekly', '/record_contribute'):
                            msg_unsup = FakeMessage()
                            await ctrl._dispatch(cmd, [], msg_unsup, 100)
                            self.assertTrue(any('supervisor.py' in r for r in msg_unsup.replies))
                            self.assertFalse(os.path.exists(trigger_path))

                    # 3. Admin + supervised: invalid args reply Usage, valid commands write JSON without touching main
                    with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}, clear=False):
                        ev = asyncio.Event()
                        ctrl._stop_event = ev
                        ctrl.exit_code = 0

                        msg_bad_d = FakeMessage()
                        await ctrl._dispatch('/record_vs_daily', ['bogus'], msg_bad_d, 100)
                        self.assertEqual(msg_bad_d.replies, ['Usage: /record_vs_daily [today] [test]'])
                        self.assertFalse(os.path.exists(trigger_path))

                        msg_bad_w = FakeMessage()
                        await ctrl._dispatch('/record_vs_weekly', ['extra'], msg_bad_w, 100)
                        self.assertEqual(msg_bad_w.replies, ['Usage: /record_vs_weekly [test]'])
                        self.assertFalse(os.path.exists(trigger_path))

                        msg_bad_c = FakeMessage()
                        await ctrl._dispatch('/record_contribute', ['extra'], msg_bad_c, 100)
                        self.assertEqual(msg_bad_c.replies, ['Usage: /record_contribute [test]'])
                        self.assertFalse(os.path.exists(trigger_path))

                        msg_d = FakeMessage()
                        await ctrl._dispatch('/record_vs_daily', [], msg_d, 100)
                        with open(trigger_path, 'r', encoding='utf-8') as f:
                            self.assertEqual(json.load(f), {'slot': 'daily'})
                        self.assertEqual(ctrl.exit_code, 0)
                        self.assertFalse(ev.is_set())

                        msg_d_test = FakeMessage()
                        await ctrl._dispatch('/record_vs_daily', ['test'], msg_d_test, 100)
                        with open(trigger_path, 'r', encoding='utf-8') as f:
                            self.assertEqual(json.load(f), {'slot': 'daily', 'test': True})

                        msg_dt = FakeMessage()
                        await ctrl._dispatch('/record_vs_daily', ['today'], msg_dt, 100)
                        with open(trigger_path, 'r', encoding='utf-8') as f:
                            self.assertEqual(json.load(f), {'slot': 'daily', 'target_day': 'current_day'})
                        self.assertEqual(ctrl.exit_code, 0)
                        self.assertFalse(ev.is_set())

                        msg_dt_test = FakeMessage()
                        await ctrl._dispatch('/record_vs_daily', ['TEST', 'today'], msg_dt_test, 100)
                        with open(trigger_path, 'r', encoding='utf-8') as f:
                            self.assertEqual(
                                json.load(f),
                                {'slot': 'daily', 'target_day': 'current_day', 'test': True},
                            )

                        msg_w = FakeMessage()
                        await ctrl._dispatch('/record_vs_weekly', [], msg_w, 100)
                        with open(trigger_path, 'r', encoding='utf-8') as f:
                            self.assertEqual(json.load(f), {'slot': 'sat_weekly'})
                        self.assertEqual(ctrl.exit_code, 0)
                        self.assertFalse(ev.is_set())

                        msg_w_test = FakeMessage()
                        await ctrl._dispatch('/record_vs_weekly', ['Test'], msg_w_test, 100)
                        with open(trigger_path, 'r', encoding='utf-8') as f:
                            self.assertEqual(json.load(f), {'slot': 'sat_weekly', 'test': True})

                        msg_c = FakeMessage()
                        await ctrl._dispatch('/record_contribute', [], msg_c, 100)
                        with open(trigger_path, 'r', encoding='utf-8') as f:
                            self.assertEqual(json.load(f), {'slot': 'contribute'})
                        self.assertTrue(any('Contribution Records' in r for r in msg_c.replies))
                        self.assertEqual(ctrl.exit_code, 0)
                        self.assertFalse(ev.is_set())

                        msg_c_test = FakeMessage()
                        await ctrl._dispatch('/record_contribute', ['Test'], msg_c_test, 100)
                        with open(trigger_path, 'r', encoding='utf-8') as f:
                            self.assertEqual(json.load(f), {'slot': 'contribute', 'test': True})
                        self.assertTrue(any('Contribution Records' in r for r in msg_c_test.replies))

        asyncio.run(_verify())

    def test_reboot_wakes_run_cleanly_without_reconnect_and_returns_exit_code(self):
        for args, expected_code in (([], tg_mod.EXIT_REBOOT), (['start'], tg_mod.EXIT_REBOOT_START)):
            engines = self._make_stub_engines()
            ctrl = TelegramController(engines, {'acc_a': FakeDriver(), 'acc_b': FakeDriver()})
            lifecycle = {'polling_starts': 0, 'updater_stops': 0, 'app_stops': 0, 'app_shutdowns': 0}

            class TriggeringUpdater:
                async def start_polling(self, drop_pending_updates=True):
                    lifecycle['polling_starts'] += 1
                    loop = asyncio.get_running_loop()

                    async def _fire_reboot():
                        # Yield until _run() has registered _stop_event and reached stop_event.wait()
                        while ctrl._stop_event is None:
                            await asyncio.sleep(0)
                        msg = FakeMessage()
                        await ctrl._dispatch('/reboot', args, msg, 100)

                    loop.create_task(_fire_reboot())

                async def stop(self):
                    lifecycle['updater_stops'] += 1

            class LifecycleApp:
                def __init__(self):
                    self.updater = TriggeringUpdater()

                async def initialize(self):
                    pass

                async def start(self):
                    pass

                async def stop(self):
                    lifecycle['app_stops'] += 1

                async def shutdown(self):
                    lifecycle['app_shutdowns'] += 1

            ctrl.application = LifecycleApp()
            ctrl._build_application = lambda: (_ for _ in ()).throw(AssertionError('reconnect loop should not run'))

            rc = ctrl.run()
            self.assertEqual(rc, expected_code)
            self.assertEqual(lifecycle['polling_starts'], 1)
            self.assertEqual(lifecycle['updater_stops'], 1)
            self.assertEqual(lifecycle['app_stops'], 1)
            self.assertEqual(lifecycle['app_shutdowns'], 1)
            self.assertIsNone(ctrl._stop_event)
            self.assertIsNone(ctrl._loop)
            self.assertTrue(all(e.exit_event.is_set() for e in engines.values()))

    def test_main_supervised_returns_exit_code_and_unsupervised_spawns_self_after_shutdown(self):
        from unittest import mock
        import main as main_mod

        for supervised, ctrl_rc, expected_rc, expected_spawn in (
            ('1', tg_mod.EXIT_REBOOT, 42, None),
            ('1', tg_mod.EXIT_REBOOT_START, 43, None),
            (None, tg_mod.EXIT_REBOOT, 0, False),
            (None, tg_mod.EXIT_REBOOT_START, 0, True),
            ('1', 0, 0, None),
            (None, 0, 0, None),
        ):
            events = []

            class DummyOCR:
                def _engine(self):
                    return None

            class DummyEngine:
                def __init__(self, drv, cycle_interval=3.0, user_id='', enabled_tasks=None, settings_path=None):
                    self.ocr_engine = DummyOCR()
                    self.user_id = user_id

                def set_notifier(self, fn):
                    pass

                def set_photo_notifier(self, fn):
                    pass

                def set_image_notifier(self, fn):
                    pass

                def start(self):
                    pass

            class DummyController:
                def __init__(self, engines, drivers, auto_start=False):
                    self.auto_start = auto_start

                def run(self):
                    return ctrl_rc

            def fake_shutdown(engines, drivers):
                events.append('shutdown')

            def fake_spawn(auto_start):
                events.append(('spawn', auto_start))

            env_patch = {'BOT_SUPERVISED': supervised} if supervised is not None else {}
            with mock.patch.dict(os.environ, env_patch, clear=False) as env_dict:
                if supervised is None:
                    env_dict.pop('BOT_SUPERVISED', None)
                with (
                    mock.patch.object(main_mod, 'setup_file_logging'),
                    mock.patch.object(main_mod, 'cleanup_old_files', return_value=0),
                    mock.patch.object(main_mod, 'prune_activity_db', return_value=0),
                    mock.patch.object(main_mod, 'ACCOUNTS', [{'user_id': 'acc_a', 'device_id': 'fake'}]),
                    mock.patch.object(main_mod, 'build_driver', return_value=FakeDriver()),
                    mock.patch.object(main_mod, 'BotEngine', DummyEngine),
                    mock.patch.object(main_mod, 'TELEGRAM_BOT_TOKEN', 'dummy-token'),
                    mock.patch.object(main_mod, 'TelegramController', DummyController),
                    mock.patch.object(main_mod, '_shutdown', side_effect=fake_shutdown),
                    mock.patch.object(main_mod, '_spawn_self_reboot', side_effect=fake_spawn),
                ):
                    rc = main_mod.main([])

            self.assertEqual(rc, expected_rc, (supervised, ctrl_rc))
            if expected_spawn is None:
                self.assertEqual(events, ['shutdown'], (supervised, ctrl_rc))
            else:
                self.assertEqual(events, ['shutdown', ('spawn', expected_spawn)], (supervised, ctrl_rc))

    def test_spawn_self_reboot_builds_expected_command(self):
        import sys
        from unittest import mock
        import main as main_mod

        expected_script = os.path.abspath(main_mod.__file__)
        expected_cwd = os.path.dirname(expected_script)

        with mock.patch.object(main_mod.subprocess, 'Popen') as popen_mock:
            main_mod._spawn_self_reboot(auto_start=False)
            args, kwargs = popen_mock.call_args
            self.assertEqual(args[0], [sys.executable, expected_script])
            self.assertEqual(kwargs['cwd'], expected_cwd)
            if os.name == 'nt':
                self.assertIn('creationflags', kwargs)
            else:
                self.assertTrue(kwargs.get('start_new_session'))

        with mock.patch.object(main_mod.subprocess, 'Popen') as popen_mock:
            main_mod._spawn_self_reboot(auto_start=True)
            args, kwargs = popen_mock.call_args
            self.assertEqual(args[0], [sys.executable, expected_script, '-s'])
            self.assertEqual(kwargs['cwd'], expected_cwd)

    def test_main_runs_startup_cleanup_and_survives_cleanup_error(self):
        from unittest import mock
        import main as main_mod

        for fail_files, fail_db in ((False, False), (True, False), (False, True), (True, True)):
            order = []

            def fake_setup():
                order.append('setup_file_logging')

            def fake_cleanup():
                order.append('cleanup_old_files')
                if fail_files:
                    raise RuntimeError('simulated cleanup error')
                return 0

            def fake_prune():
                order.append('prune_activity_db')
                if fail_db:
                    raise RuntimeError('simulated db prune error')
                return 0

            with (
                mock.patch.object(main_mod, 'setup_file_logging', side_effect=fake_setup),
                mock.patch.object(main_mod, 'cleanup_old_files', side_effect=fake_cleanup),
                mock.patch.object(main_mod, 'prune_activity_db', side_effect=fake_prune),
                mock.patch.object(main_mod, 'ACCOUNTS', []),
            ):
                rc = main_mod.main([])

            self.assertEqual(rc, 1, (fail_files, fail_db))
            self.assertEqual(order, ['setup_file_logging', 'cleanup_old_files', 'prune_activity_db'])

    def test_a9_shutdown_sets_kill_event_and_skips_driver_close_for_hung_thread(self):
        import threading
        import main as main_mod

        closed_drivers = []
        closed_loggers = []

        class StubThread:
            def __init__(self, alive_after_join):
                self._alive = alive_after_join
                self.join_calls = []

            def join(self, timeout=None):
                self.join_calls.append(timeout)

            def is_alive(self):
                return self._alive

        class StubLogger:
            def __init__(self, uid):
                self.uid = uid

            def close(self):
                closed_loggers.append(self.uid)

        class StubDriver:
            def __init__(self, uid):
                self.uid = uid

            def close(self):
                closed_drivers.append(self.uid)

        class StubEngine:
            def __init__(self, uid, alive_after_join):
                self.exit_event = threading.Event()
                self.kill_event = threading.Event()
                self._thread = StubThread(alive_after_join)
                self.logger = StubLogger(uid)

        e_ok = StubEngine('ok_acc', alive_after_join=False)
        e_hung = StubEngine('hung_acc', alive_after_join=True)
        main_mod._shutdown(
            {'ok_acc': e_ok, 'hung_acc': e_hung},
            {'ok_acc': StubDriver('ok_acc'), 'hung_acc': StubDriver('hung_acc')},
        )
        # Both exit_event and kill_event set on every engine
        self.assertTrue(e_ok.exit_event.is_set() and e_ok.kill_event.is_set())
        self.assertTrue(e_hung.exit_event.is_set() and e_hung.kill_event.is_set())
        # Driver and SQLite logger closed ONLY for joined thread; hung thread skipped to avoid
        # native DLL crash or closing SQLite mid-write.
        self.assertEqual(closed_drivers, ['ok_acc'])
        self.assertEqual(closed_loggers, ['ok_acc'])
        # Shared monotonic 5s deadline means sequential joins never exceed 5s total
        self.assertLessEqual(e_hung._thread.join_calls[0], 5.0)


class TestStatsAltCommand(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logger = ActivityLogger(os.path.join(self._tmp.name, 'activity.db'))
        self.eng = RecordingEngine(self.logger)
        self.eng.stats = unittest.mock.Mock()
        self.eng.stats.format_stats.return_value = '📊 Main Stats (today=5, total=100)'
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

    def test_stats_alt_dispatches_to_format_alt_stats_and_handles_errors(self):
        # Works even when multiple main engines exist and no /setuser is selected
        eng_b = RecordingEngine(self.logger)
        ctrl = TelegramController({'a': self.eng, 'b': eng_b}, {'a': FakeDriver(), 'b': FakeDriver()})

        expected = '📊 Alt Stats (alt1)\nCycles (Today, 11:00–10:59): 3\nCycles (Total): 42'
        msg = FakeMessage()
        with unittest.mock.patch.object(ctrl, '_format_alt_stats', return_value=expected) as mock_fmt:
            self._run(ctrl._dispatch('/stats', ['alt'], msg, 100))
        mock_fmt.assert_called_once_with()
        self.assertEqual(msg.replies, [expected])

        # Case-insensitive 'ALT' and graceful error handling
        msg_err = FakeMessage()
        with unittest.mock.patch.object(ctrl, '_format_alt_stats', side_effect=RuntimeError('disk error')):
            self._run(ctrl._dispatch('/stats', ['ALT'], msg_err, 100))
        self.assertEqual(msg_err.replies, ['❌ Failed to load alt stats: disk error'])

    def test_stats_no_args_returns_main_engine_stats(self):
        ctrl = TelegramController({'a': self.eng}, {'a': FakeDriver()})
        msg = FakeMessage()
        self._run(ctrl._dispatch('/stats', [], msg, 100))
        self.eng.stats.format_stats.assert_called_once_with()
        self.assertEqual(msg.replies, ['📊 Main Stats (today=5, total=100)'])

    def test_help_documents_stats_alt(self):
        ctrl = TelegramController({'a': self.eng}, {'a': FakeDriver()})
        msg = FakeMessage()
        self._run(ctrl._dispatch('/help', [], msg, 100))
        self.assertEqual(len(msg.replies), 1)
        help_txt = msg.replies[0]
        self.assertIn(
            '/stats [alt] — today (11:00–10:59) & total counters (alt = AltBot cycles & next schedule)',
            help_txt,
        )
        # Grouped sections exist and fit within Telegram's 4096-char message limit
        for section in (
            '🎮 Control (Main Bot):',
            '📊 Status & Logs (Main Bot):',
            '⚔️ Tasks, Rally & Gather Config (Main Bot):',
            '📱 Manual & Screen (Main Bot):',
            '🤖 Alt Bot (alt_main.py):',
            '🔧 Other:',
        ):
            self.assertIn(section, help_txt)
        alt_section = help_txt.split('🤖 Alt Bot (alt_main.py):', 1)[1].split('🔧 Other:', 1)[0]
        for alt_cmd in (
            '/stats alt',
            '/reboot alt',
            '/skip_alt_cycle',
            '/join_DGET',
            '/record_vs_daily',
            '/record_vs_weekly',
            '/record_contribute',
        ):
            self.assertIn(alt_cmd, alt_section)
        self.assertLessEqual(len(help_txt), 4096)

        # Multi-account /help and unknown-command replies must also fit within 4096 chars with >=100 headroom
        eng2 = RecordingEngine(self.logger)
        multi_ctrl = TelegramController({'a': self.eng, 'b': eng2}, {'a': FakeDriver(), 'b': FakeDriver()})
        multi_help = multi_ctrl.help_text(100)
        self.assertIn('/users', multi_help)
        self.assertIn('/setuser', multi_help)
        self.assertLessEqual(len(multi_help), 4096)

        msg_unknown = FakeMessage()
        self._run(multi_ctrl._dispatch('/no_such_command', [], msg_unknown, 100))
        self.assertEqual(len(msg_unknown.replies), 1)
        self.assertTrue(msg_unknown.replies[0].startswith('❓ Unknown command.\n'))
        self.assertLessEqual(len(msg_unknown.replies[0]), 4096 - 100)

    def test_status_alt_dispatches_without_setuser_and_handles_errors(self):
        eng_b = RecordingEngine(self.logger)
        ctrl = TelegramController({'a': self.eng, 'b': eng_b}, {'a': FakeDriver(), 'b': FakeDriver()})

        expected = '⚙️ Alt Settings (alt1)\n📊 VS Records: ON\n🏜️ DSB Records: OFF'
        msg = FakeMessage()
        with unittest.mock.patch.object(ctrl, '_format_alt_status', return_value=expected) as mock_fmt:
            self._run(ctrl._dispatch('/status', ['alt'], msg, 100))
        mock_fmt.assert_called_once_with()
        self.assertEqual(msg.replies, [expected])

        msg_err = FakeMessage()
        with unittest.mock.patch.object(ctrl, '_format_alt_status', side_effect=RuntimeError('boom')):
            self._run(ctrl._dispatch('/status', ['ALT'], msg_err, 100))
        self.assertEqual(msg_err.replies, ['❌ Failed to load alt status: boom'])

        # Plain /status still requires /setuser when multiple engines exist
        msg_plain = FakeMessage()
        self._run(ctrl._dispatch('/status', [], msg_plain, 100))
        self.assertIn('/setuser', msg_plain.replies[0])

    def test_set_alt_vs_and_dsb_iam_validation_and_reload_trigger(self):
        orig_access = tg_mod.TELEGRAM_CHAT_ACCESS
        orig_allowed = tg_mod.TELEGRAM_ALLOWED_CHATS
        tg_mod.TELEGRAM_ALLOWED_CHATS = []
        tg_mod.TELEGRAM_CHAT_ACCESS = {100: 'admin', 200: ['a']}
        try:
            eng_b = RecordingEngine(self.logger)
            ctrl = TelegramController({'a': self.eng, 'b': eng_b}, {'a': FakeDriver(), 'b': FakeDriver()})

            # Non-admin denied
            msg_denied = FakeMessage()
            self._run(ctrl._dispatch('/set', ['alt', 'vs', 'off'], msg_denied, 200))
            self.assertIn('Admin access required', msg_denied.replies[0])

            # Validation errors
            for bad_args in ([], ['main', 'vs', 'on'], ['alt', 'foo', 'on'], ['alt', 'vs'], ['alt', 'vs', 'maybe'], ['alt', 'vs', 'on', 'extra']):
                m = FakeMessage()
                self._run(ctrl._dispatch('/set', bad_args, m, 100))
                self.assertTrue(m.replies)
                self.assertIn('/set alt', m.replies[0])

            # `/set alt` shows status
            msg_view = FakeMessage()
            with unittest.mock.patch.object(ctrl, '_format_alt_status', return_value='ALT STATUS') as mock_st:
                self._run(ctrl._dispatch('/set', ['alt'], msg_view, 100))
            mock_st.assert_called_once_with()
            self.assertEqual(msg_view.replies, ['ALT STATUS'])

            # Supervised `/set alt vs off` persists and writes .reload_alt_schedule
            with tempfile.TemporaryDirectory() as tmp:
                reload_path = os.path.join(tmp, '.reload_alt_schedule')
                msg_vs = FakeMessage()
                with unittest.mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}), \
                     unittest.mock.patch.object(tg_mod, '_reload_alt_schedule_trigger_path', return_value=reload_path), \
                     unittest.mock.patch.object(
                         ctrl,
                         '_set_alt_feature',
                         return_value={
                             'status': 'updated',
                             'feature': 'vs',
                             'enabled': False,
                             'schedule_updated': True,
                             'message': '✅ Alt VS Records set to OFF (was ON).',
                         },
                     ) as mock_set:
                    self._run(ctrl._dispatch('/set', ['alt', 'vs', 'off'], msg_vs, 100))
                mock_set.assert_called_once_with('vs', False)
                self.assertEqual(msg_vs.replies, ['✅ Alt VS Records set to OFF (was ON).'])
                self.assertTrue(os.path.isfile(reload_path))
                with open(reload_path, 'r', encoding='utf-8') as f:
                    self.assertEqual(f.read().strip(), 'set_alt_vs')

            # Unsupervised `/set alt dsb on` still succeeds without touching reload trigger
            msg_dsb = FakeMessage()
            with unittest.mock.patch.dict(os.environ, {'BOT_SUPERVISED': '0'}), \
                 unittest.mock.patch.object(tg_mod, '_write_reload_alt_schedule_trigger') as mock_reload, \
                 unittest.mock.patch.object(
                     ctrl,
                     '_set_alt_feature',
                     return_value={
                         'status': 'updated',
                         'feature': 'dsb',
                         'enabled': True,
                         'schedule_updated': True,
                         'message': '✅ Alt DSB Records set to ON (was OFF).',
                     },
                 ) as mock_set_dsb:
                self._run(ctrl._dispatch('/set', ['alt', 'dsb', 'on'], msg_dsb, 100))
            mock_set_dsb.assert_called_once_with('dsb', True)
            mock_reload.assert_not_called()
            self.assertEqual(msg_dsb.replies, ['✅ Alt DSB Records set to ON (was OFF).'])

            # `/set alt donate off` toggles alt donate without reload trigger
            msg_don = FakeMessage()
            with unittest.mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}), \
                 unittest.mock.patch.object(tg_mod, '_write_reload_alt_schedule_trigger') as mock_reload, \
                 unittest.mock.patch.object(
                     ctrl,
                     '_set_alt_feature',
                     return_value={
                         'status': 'updated',
                         'feature': 'donate',
                         'enabled': False,
                         'schedule_updated': False,
                         'message': '✅ Alt Alliance Tech Donate set to OFF (was ON).',
                     },
                 ) as mock_set_don:
                self._run(ctrl._dispatch('/set', ['alt', 'donate', 'off'], msg_don, 100))
            mock_set_don.assert_called_once_with('donate', False)
            mock_reload.assert_not_called()
            self.assertEqual(msg_don.replies, ['✅ Alt Alliance Tech Donate set to OFF (was ON).'])

            # `/set alt rmd 0`, `/set alt rdm 10`, `/set alt donate rmd off`, `/set alt rmd on`
            for raw_args, expected_val in (
                (['alt', 'rmd', '0'], 0),
                (['alt', 'rdm', '10'], 10),
                (['alt', 'donate', 'rmd', 'off'], 0),
                (['alt', 'rmd', 'on'], None),
            ):
                msg_rmd = FakeMessage()
                with unittest.mock.patch.object(
                    ctrl,
                    '_set_alt_rmd_count',
                    return_value={'status': 'updated', 'message': '✅ RMD updated'},
                ) as mock_set_rmd:
                    self._run(ctrl._dispatch('/set', raw_args, msg_rmd, 100))
                mock_set_rmd.assert_called_once_with(expected_val)
                self.assertEqual(msg_rmd.replies, ['✅ RMD updated'])

            # Invalid rmd args rejected
            for bad_rmd in (
                ['alt', 'rmd'],
                ['alt', 'rmd', '-1'],
                ['alt', 'rmd', '101'],
                ['alt', 'rmd', 'abc'],
                ['alt', 'donate', 'rmd'],
                ['alt', 'donate', 'rmd', '5', 'extra'],
            ):
                m_bad = FakeMessage()
                self._run(ctrl._dispatch('/set', bad_rmd, m_bad, 100))
                self.assertTrue(m_bad.replies)
                self.assertIn('/set alt', m_bad.replies[0])

            # help_text documents alt commands and stays under Telegram's 4096-char limit
            help_txt = ctrl.help_text(100)
            self.assertIn('/status alt', help_txt)
            self.assertIn('/set alt <vs|dsb|donate> <on|off>', help_txt)
            self.assertIn('rmd <0-100|off>', help_txt)
            self.assertLessEqual(len(help_txt), 4096)
        finally:
            tg_mod.TELEGRAM_CHAT_ACCESS = orig_access
            tg_mod.TELEGRAM_ALLOWED_CHATS = orig_allowed

    def test_setinterval_requires_selected_engine_on_multi_account_chat(self):
        eng2 = RecordingEngine(self.logger)
        ctrl = TelegramController({'a': self.eng, 'b': eng2}, {'a': FakeDriver(), 'b': FakeDriver()})
        msg = FakeMessage()
        self._run(ctrl._dispatch('/setinterval', ['5'], msg, 100))
        self.assertEqual(len(msg.replies), 1)
        self.assertIn('Select an account first', msg.replies[0])

    def test_write_reboot_alt_trigger_uses_atomic_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, 'logs_alt', '.reboot_alt')
            with unittest.mock.patch.object(tg_mod.os, 'replace', wraps=os.replace) as mock_replace:
                tg_mod._write_reboot_alt_trigger(target, 'join_dget')
            mock_replace.assert_called_once()
            with open(target, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read(), 'join_dget\n')

    def test_setzb_lead_command_view_upsert_multiword_and_remove(self):
        lead_calls = []
        self.eng.set_ZB_lead_level = lambda name, lv: (lead_calls.append((name, lv)), True)[1]
        self.eng.format_zb_lead_levels = lambda: 'ZB any-squad default: <= 65\nZB per-lead overrides (1):\n• Volare: <= 80'
        ctrl = TelegramController({'a': self.eng}, {'a': FakeDriver()})

        # 1. No args -> show current lead map
        msg_view = FakeMessage()
        self._run(ctrl._dispatch('/setzb', ['lead'], msg_view, 100))
        self.assertEqual(len(msg_view.replies), 1)
        self.assertIn('• Volare: <= 80', msg_view.replies[0])

        # 2. Multi-word lead name upsert
        msg_add = FakeMessage()
        self._run(ctrl._dispatch('/setzb', ['lead', 'Mini', 'Hades', '85'], msg_add, 100))
        self.assertEqual(lead_calls[-1], ('Mini Hades', 85))
        self.assertTrue(any('Mini Hades' in r and '85' in r for r in msg_add.replies), msg_add.replies)

        # 3. Level 0 removes lead override
        msg_rm = FakeMessage()
        self._run(ctrl._dispatch('/setzb', ['lead', 'Mini', 'Hades', '0'], msg_rm, 100))
        self.assertEqual(lead_calls[-1], ('Mini Hades', 0))
        self.assertTrue(any('Removed' in r and 'Mini Hades' in r for r in msg_rm.replies), msg_rm.replies)

        # 4. Invalid args -> usage text, no call
        prev_n = len(lead_calls)
        msg_bad = FakeMessage()
        self._run(ctrl._dispatch('/setzb', ['lead', 'OnlyName'], msg_bad, 100))
        self._run(ctrl._dispatch('/setzb', ['lead', 'Volare', 'notint'], msg_bad, 100))
        self._run(ctrl._dispatch('/setzb', ['lead', 'Volare', '-5'], msg_bad, 100))
        self.assertEqual(len(lead_calls), prev_n)
        self.assertEqual(len(msg_bad.replies), 3)

        # 5. /help documents /setzb lead
        msg_help = FakeMessage()
        self._run(ctrl._dispatch('/help', [], msg_help, 100))
        self.assertIn('lead [<name> <level>]', msg_help.replies[0])

    def test_skip_alt_cycle_command_iam_supervised_skipped_and_blocked_vs(self):
        orig_access = tg_mod.TELEGRAM_CHAT_ACCESS
        tg_mod.TELEGRAM_CHAT_ACCESS = {100: 'admin', 200: ['a']}
        try:
            ctrl = TelegramController({'a': self.eng}, {'a': FakeDriver()})

            async def _verify():
                with tempfile.TemporaryDirectory() as tmp:
                    reload_flag = os.path.join(tmp, 'logs_alt', '.reload_alt_schedule')
                    with unittest.mock.patch.object(tg_mod, 'BASE_DIR', tmp):
                        # 1. Non-admin denied
                        with unittest.mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}, clear=False):
                            msg_denied = FakeMessage()
                            await ctrl._dispatch('/skip_alt_cycle', [], msg_denied, 200)
                            self.assertEqual(
                                msg_denied.replies,
                                ['⛔ Admin access required for /skip_alt_cycle.'],
                            )
                            self.assertFalse(os.path.exists(reload_flag))

                        # 2. Admin when NOT supervised -> warning, no trigger file
                        with unittest.mock.patch.dict(os.environ, {}, clear=False) as env_dict:
                            env_dict.pop('BOT_SUPERVISED', None)
                            msg_unsup = FakeMessage()
                            await ctrl._dispatch('/skip_alt_cycle', [], msg_unsup, 100)
                            self.assertTrue(
                                any('supervisor.py' in r for r in msg_unsup.replies),
                                msg_unsup.replies,
                            )
                            self.assertFalse(os.path.exists(reload_flag))

                        # 3. Admin + supervised + blocked_vs -> replies explanation, does NOT write trigger
                        with unittest.mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}, clear=False):
                            blocked_res = {
                                'status': 'blocked_vs',
                                'message': '⏭️ /skip_alt_cycle ignored — next slot is a VS slot (Gather + VS daily). Schedule unchanged.',
                            }
                            with unittest.mock.patch.object(ctrl, '_skip_alt_cycle', return_value=blocked_res):
                                msg_vs = FakeMessage()
                                await ctrl._dispatch('/skip_alt_cycle', [], msg_vs, 100)
                            self.assertEqual(msg_vs.replies, [blocked_res['message']])
                            self.assertFalse(os.path.exists(reload_flag))

                            # 4. Admin + supervised + skipped -> writes .reload_alt_schedule and replies summary
                            skipped_res = {
                                'status': 'skipped',
                                'message': '⏭️ Skipped next alt cycle: 2026-12-24 22:00:00 (Gather)\n📅 New next run: 2026-12-25 10:55:00 (in 12h 55m) — VS daily',
                            }
                            with unittest.mock.patch.object(ctrl, '_skip_alt_cycle', return_value=skipped_res):
                                msg_ok = FakeMessage()
                                await ctrl._dispatch('/skip_alt_cycle', [], msg_ok, 100)
                            self.assertEqual(msg_ok.replies, [skipped_res['message']])
                            self.assertTrue(os.path.isfile(reload_flag))

            self._run(_verify())
        finally:
            tg_mod.TELEGRAM_CHAT_ACCESS = orig_access

    def test_get_accessible_users_accepts_tuple_list_set_frozenset(self):
        orig_access = tg_mod.TELEGRAM_CHAT_ACCESS
        orig_allowed = tg_mod.TELEGRAM_ALLOWED_CHATS
        tg_mod.TELEGRAM_ALLOWED_CHATS = []
        tg_mod.TELEGRAM_CHAT_ACCESS = {
            100: 'admin',
            201: ['a'],
            202: ('a', 'b'),
            203: {'a'},
            204: frozenset({'b'}),
        }
        try:
            eng_b = RecordingEngine(self.logger)
            ctrl = TelegramController({'a': self.eng, 'b': eng_b}, {'a': FakeDriver(), 'b': FakeDriver()})
            self.assertIsNone(ctrl._get_accessible_users(100))
            self.assertEqual(ctrl._get_accessible_users(201), frozenset({'a'}))
            self.assertEqual(ctrl._get_accessible_users(202), frozenset({'a', 'b'}))
            self.assertEqual(ctrl._get_accessible_users(203), frozenset({'a'}))
            self.assertEqual(ctrl._get_accessible_users(204), frozenset({'b'}))
            self.assertTrue(ctrl._can_access_user(202, 'a'))
            self.assertTrue(ctrl._can_access_user(202, 'b'))
            self.assertFalse(ctrl._can_access_user(202, 'c'))
            self.assertEqual(set(ctrl._accessible_engine_uids(202).keys()), {'a', 'b'})
        finally:
            tg_mod.TELEGRAM_CHAT_ACCESS = orig_access
            tg_mod.TELEGRAM_ALLOWED_CHATS = orig_allowed

    def test_squads_send_photo_error_replies_concise_message(self):
        ctrl = TelegramController({'a': self.eng}, {'a': FakeDriver()})
        ctrl.application.bot = FakeBot(photo_error=RuntimeError('upload timeout'))
        msg = FakeMessage()
        self._run(ctrl._dispatch('/squads', [], msg, 100))
        self.assertTrue(any('Squad status:' in r for r in msg.replies), msg.replies)
        self.assertTrue(
            any("Couldn't send squad preview photo" in r and 'upload timeout' in r for r in msg.replies),
            msg.replies,
        )

    def test_main_skips_duplicate_user_id_without_instantiating_or_overwriting(self):
        import io
        from contextlib import redirect_stdout
        from unittest import mock
        import main as main_mod

        built_drivers = []
        built_engines = []
        captured = {}

        class DummyDriver:
            def __init__(self, device_id):
                self.device_id = device_id
                self.closed = False

            def close(self):
                self.closed = True

        class DummyEngine:
            def __init__(self, drv, cycle_interval=3.0, user_id='', enabled_tasks=None, settings_path=None):
                self.drv = drv
                self.user_id = user_id
                self.ocr_engine = type('OCR', (), {'_engine': lambda self: None})()
                built_engines.append((user_id, drv.device_id))

            def set_notifier(self, fn):
                pass

            def set_photo_notifier(self, fn):
                pass

            def set_image_notifier(self, fn):
                pass

            def start(self):
                pass

        class DummyController:
            def __init__(self, engines, drivers, auto_start=False):
                captured['engines'] = dict(engines)
                captured['drivers'] = dict(drivers)

            def run(self):
                return 0

        def fake_build_driver(acc):
            drv = DummyDriver(acc['device_id'])
            built_drivers.append((acc['user_id'], acc['device_id']))
            return drv

        accounts = [
            {'user_id': 'dup_u', 'device_id': 'dev1'},
            {'user_id': 'dup_u', 'device_id': 'dev2'},
            {'user_id': 'other_u', 'device_id': 'dev3'},
        ]
        buf = io.StringIO()
        with (
            mock.patch.object(main_mod, 'setup_file_logging'),
            mock.patch.object(main_mod, 'cleanup_old_files', return_value=0),
            mock.patch.object(main_mod, 'prune_activity_db', return_value=0),
            mock.patch.object(main_mod, 'ACCOUNTS', accounts),
            mock.patch.object(main_mod, 'build_driver', side_effect=fake_build_driver),
            mock.patch.object(main_mod, 'BotEngine', DummyEngine),
            mock.patch.object(main_mod, 'TELEGRAM_BOT_TOKEN', 'dummy-token'),
            mock.patch.object(main_mod, 'TelegramController', DummyController),
            mock.patch.object(main_mod, '_shutdown'),
            redirect_stdout(buf),
        ):
            rc = main_mod.main([])

        self.assertEqual(rc, 0)
        self.assertEqual(built_drivers, [('dup_u', 'dev1'), ('other_u', 'dev3')])
        self.assertEqual(built_engines, [('dup_u', 'dev1'), ('other_u', 'dev3')])
        self.assertEqual(set(captured['engines'].keys()), {'dup_u', 'other_u'})
        self.assertEqual(captured['drivers']['dup_u'].device_id, 'dev1')
        self.assertIn("Duplicate user_id 'dup_u'", buf.getvalue())

    def test_build_bot_commands_valid_and_iam_scoped(self):
        import re
        from telegram import BotCommand

        orig_access = tg_mod.TELEGRAM_CHAT_ACCESS
        orig_allowed = tg_mod.TELEGRAM_ALLOWED_CHATS
        tg_mod.TELEGRAM_ALLOWED_CHATS = []
        tg_mod.TELEGRAM_CHAT_ACCESS = {
            100: 'admin',
            200: ['a'],
            300: ['a', 'b'],
        }
        try:
            eng_b = RecordingEngine(self.logger)
            ctrl = TelegramController({'a': self.eng, 'b': eng_b}, {'a': FakeDriver(), 'b': FakeDriver()})

            default_cmds = ctrl.build_bot_commands(0)
            admin_cmds = ctrl.build_bot_commands(100)
            single_cmds = ctrl.build_bot_commands(200)
            multi_cmds = ctrl.build_bot_commands(300)

            for cmds in (default_cmds, admin_cmds, single_cmds, multi_cmds):
                self.assertLessEqual(len(cmds), 100)
                names = [c.command for c in cmds]
                self.assertEqual(len(names), len(set(names)), 'Duplicate bot commands')
                for c in cmds:
                    self.assertIsInstance(c, BotCommand)
                    self.assertRegex(c.command, r'^[a-z0-9_]{1,32}$')
                    self.assertGreaterEqual(len(c.description), 3)
                    self.assertLessEqual(len(c.description), 256)

            default_names = {c.command for c in default_cmds}
            admin_names = {c.command for c in admin_cmds}
            single_names = {c.command for c in single_cmds}
            multi_names = {c.command for c in multi_cmds}

            admin_only = {
                'reboot', 'logs', 'set', 'skip_alt_cycle', 'join_dget',
                'record_vs_daily', 'record_vs_weekly', 'record_contribute',
            }
            self.assertTrue(admin_only.issubset(admin_names))
            self.assertTrue(admin_only.isdisjoint(default_names))
            self.assertTrue(admin_only.isdisjoint(single_names))
            self.assertTrue(admin_only.isdisjoint(multi_names))

            self.assertIn('users', admin_names)
            self.assertIn('setuser', admin_names)
            self.assertIn('users', multi_names)
            self.assertIn('setuser', multi_names)
            self.assertNotIn('users', single_names)
            self.assertNotIn('setuser', single_names)
            self.assertIn('help', single_names)
            self.assertIn('start', single_names)
        finally:
            tg_mod.TELEGRAM_CHAT_ACCESS = orig_access
            tg_mod.TELEGRAM_ALLOWED_CHATS = orig_allowed

    def test_register_bot_commands_registers_default_and_scoped_and_survives_errors(self):
        from telegram import BotCommandScopeChat

        orig_access = tg_mod.TELEGRAM_CHAT_ACCESS
        orig_allowed = tg_mod.TELEGRAM_ALLOWED_CHATS
        tg_mod.TELEGRAM_ALLOWED_CHATS = []
        tg_mod.TELEGRAM_CHAT_ACCESS = {100: 'admin', 200: ['a'], 300: ['a']}
        try:
            ctrl = TelegramController({'a': self.eng}, {'a': FakeDriver()})
            calls = []

            class RecordingCmdBot:
                async def set_my_commands(self, commands, scope=None):
                    if isinstance(scope, BotCommandScopeChat) and scope.chat_id == 200:
                        raise BadRequest('Chat not found')
                    calls.append((scope, [c.command for c in commands]))

            ctrl.application.bot = RecordingCmdBot()
            self._run(ctrl._register_bot_commands())

            # Default + chat 100 + chat 300 succeeded even though chat 200 raised BadRequest
            self.assertEqual(len(calls), 3)
            self.assertIsNone(calls[0][0])
            self.assertNotIn('reboot', calls[0][1])

            self.assertEqual(calls[1][0], BotCommandScopeChat(chat_id=100))
            self.assertIn('reboot', calls[1][1])
            self.assertIn('join_dget', calls[1][1])

            self.assertEqual(calls[2][0], BotCommandScopeChat(chat_id=300))
            self.assertNotIn('reboot', calls[2][1])
        finally:
            tg_mod.TELEGRAM_CHAT_ACCESS = orig_access
            tg_mod.TELEGRAM_ALLOWED_CHATS = orig_allowed

    def test_load_capture_jpeg_non_ascii_path_and_record_send_capture(self):
        import cv2

        unicode_dir = os.path.join(self._tmp.name, '截圖_中文目錄')
        os.makedirs(unicode_dir, exist_ok=True)
        img = np.random.RandomState(42).randint(0, 256, (90, 160, 3), dtype=np.uint8)
        file_name = 'dig_中文_test.jpg'
        full_path = os.path.join(unicode_dir, file_name)
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        self.assertTrue(ok)
        buf.tofile(full_path)

        status, data = tg_mod._load_capture_jpeg(full_path, quality=80)
        self.assertEqual(status, 'ok')
        self.assertIsInstance(data, bytes)
        self.assertGreater(len(data), 0)

        # Empty / corrupt file at non-ASCII path -> unreadable
        bad_path = os.path.join(unicode_dir, 'corrupt_中文.jpg')
        with open(bad_path, 'wb') as f:
            f.write(b'not-a-jpeg')
        self.assertEqual(tg_mod._load_capture_jpeg(bad_path), ('unreadable', None))

        # End-to-end /record and _send_capture_photo with non-ASCII CAPTURE_DIR
        orig_dir = tg_mod.CAPTURE_DIR
        tg_mod.CAPTURE_DIR = unicode_dir
        try:
            ctrl = TelegramController({'a': self.eng}, {'a': FakeDriver()})
            fake_bot = FakeBot()
            ctrl.application.bot = fake_bot
            self.logger.log_dig(file_name)
            record_id = self.logger.fetch_all()[-1]['id']

            self._run(ctrl._send_record(100, self.eng, record_id))
            self.assertEqual(len(fake_bot.photos), 1)
            self.assertIn(file_name, fake_bot.photos[0][1])

            self._run(ctrl._send_capture_photo(100, file_name, 'unicode cap'))
            self.assertEqual(len(fake_bot.photos), 2)
            self.assertEqual(fake_bot.photos[1][1], 'unicode cap')
        finally:
            tg_mod.CAPTURE_DIR = orig_dir

    def test_send_image_checks_route_targets_before_jpeg_encoding(self):
        from unittest import mock

        orig_access = tg_mod.TELEGRAM_CHAT_ACCESS
        orig_allowed = tg_mod.TELEGRAM_ALLOWED_CHATS
        tg_mod.TELEGRAM_ALLOWED_CHATS = []
        tg_mod.TELEGRAM_CHAT_ACCESS = {200: ['other_user']}
        try:
            ctrl = TelegramController({'a': self.eng}, {'a': FakeDriver()})

            class FakeLoop:
                def is_closed(self):
                    return False

            ctrl._loop = FakeLoop()
            img = np.random.RandomState(7).randint(0, 256, (60, 80, 3), dtype=np.uint8)

            # No target chats for user 'a' -> returns False WITHOUT encoding JPEG
            with mock.patch.object(tg_mod, '_encode_jpeg', side_effect=AssertionError('should not encode')) as spy_enc:
                self.assertFalse(ctrl.send_image('a', img, 'no_target'))
            spy_enc.assert_not_called()

            # When a target chat matches -> encodes JPEG and submits send_photo
            tg_mod.TELEGRAM_CHAT_ACCESS = {200: ['a']}
            submitted = []
            with (
                mock.patch.object(tg_mod, '_encode_jpeg', wraps=tg_mod._encode_jpeg) as spy_enc2,
                mock.patch.object(ctrl, '_submit_coro', side_effect=lambda fn, **kw: submitted.append(fn) or True),
            ):
                self.assertTrue(ctrl.send_image('a', img, 'has_target'))
            self.assertEqual(spy_enc2.call_count, 1)
            self.assertEqual(len(submitted), 1)
        finally:
            tg_mod.TELEGRAM_CHAT_ACCESS = orig_access
            tg_mod.TELEGRAM_ALLOWED_CHATS = orig_allowed

    def test_stats_alt_offloads_to_worker_thread_and_preserves_errors(self):
        import threading
        from unittest import mock

        ctrl = TelegramController({'a': self.eng}, {'a': FakeDriver()})
        call_threads = []

        async def _run_case():
            loop_tid = threading.get_ident()

            def _fake_alt_stats():
                call_threads.append(threading.get_ident())
                return '🤖 AltBot Stats\nCycles: 3'

            msg_ok = FakeMessage()
            with mock.patch.object(ctrl, '_format_alt_stats', side_effect=_fake_alt_stats):
                await ctrl._dispatch('/stats', ['alt'], msg_ok, 100)
            self.assertEqual(msg_ok.replies, ['🤖 AltBot Stats\nCycles: 3'])
            self.assertEqual(len(call_threads), 1)
            self.assertNotEqual(call_threads[0], loop_tid)

            msg_err = FakeMessage()
            with mock.patch.object(ctrl, '_format_alt_stats', side_effect=RuntimeError('boom')):
                await ctrl._dispatch('/stats', ['alt'], msg_err, 100)
            self.assertEqual(msg_err.replies, ['❌ Failed to load alt stats: boom'])

        self._run(_run_case())


class TestUnifiedShieldCommand(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logger = ActivityLogger(os.path.join(self._tmp.name, 'activity.db'))
        self.eng_a = RecordingEngine(self.logger)
        self.eng_a.user_id = 'player1'
        self.eng_b = RecordingEngine(self.logger)
        self.eng_b.user_id = 'player2'
        self._orig_access = tg_mod.TELEGRAM_CHAT_ACCESS
        self._orig_allowed = tg_mod.TELEGRAM_ALLOWED_CHATS
        tg_mod.TELEGRAM_ALLOWED_CHATS = []
        tg_mod.TELEGRAM_CHAT_ACCESS = {
            100: 'admin',
            200: ['player1'],
            300: ['player1', 'player2'],
            400: ['nonexistent'],
        }

    def tearDown(self):
        tg_mod.TELEGRAM_CHAT_ACCESS = self._orig_access
        tg_mod.TELEGRAM_ALLOWED_CHATS = self._orig_allowed
        self.logger.close()
        self._tmp.cleanup()

    def _run(self, coro):
        return asyncio.run(coro)

    def test_shield_usage_and_unknown_target(self):
        ctrl = TelegramController(
            {'player1': self.eng_a, 'player2': self.eng_b},
            {'player1': FakeDriver(), 'player2': FakeDriver()},
        )
        m_empty = FakeMessage()
        self._run(ctrl._dispatch('/shield', [], m_empty, 100))
        self.assertEqual(m_empty.replies, ['Usage: /shield <main|alt|user_id> [12,8,24]'])

        m_blank = FakeMessage()
        self._run(ctrl._dispatch('/shield', ['   '], m_blank, 100))
        self.assertEqual(m_blank.replies, ['Usage: /shield <main|alt|user_id> [12,8,24]'])

        m_unknown = FakeMessage()
        self._run(ctrl._dispatch('/shield', ['unknown_acc'], m_unknown, 100))
        self.assertIn("Unknown shield target 'unknown_acc'", m_unknown.replies[0])
        self.assertEqual(self.eng_a.queued_tasks, [])
        self.assertEqual(self.eng_b.queued_tasks, [])

    def test_shield_main_and_user_id_routing_iam_and_notifier_dedup(self):
        ctrl = TelegramController(
            {'player1': self.eng_a, 'player2': self.eng_b},
            {'player1': FakeDriver(), 'player2': FakeDriver()},
        )

        # Single-account non-admin chat 200 -> /shield main resolves player1 and replies when _notifier is None
        m_main_200 = FakeMessage()
        self._run(ctrl._dispatch('/shield', ['main'], m_main_200, 200))
        self.assertEqual(self.eng_a.queued_tasks, ['shield'])
        self.assertIn('Queued Base Shield activation for player1', m_main_200.replies[0])

        # Multi-account chat 300 without /setuser -> /shield main prompts /setuser
        m_multi_no_sel = FakeMessage()
        self._run(ctrl._dispatch('/shield', ['main'], m_multi_no_sel, 300))
        self.assertIn('/setuser <user_id>', m_multi_no_sel.replies[0])

        # Chat 400 with no accessible engine -> /shield main denied
        m_no_acc = FakeMessage()
        self._run(ctrl._dispatch('/shield', ['main'], m_no_acc, 400))
        self.assertEqual(m_no_acc.replies, ['⛔ You have no access to any account.'])

        # Direct target user_id (case-insensitive) without /setuser & IAM enforcement
        m_iam_deny = FakeMessage()
        self._run(ctrl._dispatch('/shield', ['player2'], m_iam_deny, 200))
        self.assertEqual(m_iam_deny.replies, ["⛔ You don't have access to 'player2'."])
        self.assertEqual(self.eng_b.queued_tasks, [])

        m_uid_ci = FakeMessage()
        self._run(ctrl._dispatch('/shield', ['PLAYER2'], m_uid_ci, 300))
        self.assertEqual(self.eng_b.queued_tasks, ['shield'])
        self.assertIn("Queued Base Shield activation for 'player2'", m_uid_ci.replies[0])

        # _notifier deduplication: when engine._notifier is set, controller sends no duplicate reply
        self.eng_a._notifier = lambda _t: None
        self.eng_b._notifier = lambda _t: None
        m_dedup_main = FakeMessage()
        self._run(ctrl._dispatch('/shield', ['main'], m_dedup_main, 200))
        self.assertEqual(self.eng_a.queued_tasks, ['shield', 'shield'])
        self.assertEqual(m_dedup_main.replies, [])

        m_dedup_uid = FakeMessage()
        self._run(ctrl._dispatch('/shield', ['player2'], m_dedup_uid, 100))
        self.assertEqual(self.eng_b.queued_tasks, ['shield', 'shield'])
        self.assertEqual(m_dedup_uid.replies, [])

    def test_shield_alt_and_alt_uid_guards_trigger_and_backward_compat(self):
        from unittest import mock
        import alt_main

        ctrl = TelegramController(
            {'player1': self.eng_a},
            {'player1': FakeDriver()},
        )
        trig = os.path.join(self._tmp.name, 'logs_alt', '.reboot_alt')
        fake_alts = [{'user_id': 'alt1', 'mode': 'alt'}]

        with (
            mock.patch.object(tg_mod, '_reboot_alt_trigger_path', return_value=trig),
            mock.patch.object(alt_main, 'get_alt_accounts', return_value=fake_alts),
        ):
            # Non-admin denied for /shield alt and /shield alt1
            for target in ('alt', 'ALT1'):
                m_deny = FakeMessage()
                self._run(ctrl._dispatch('/shield', [target], m_deny, 200))
                self.assertIn('Admin access required', m_deny.replies[0])

            # Unsupervised rejected
            with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '0'}):
                m_unsup = FakeMessage()
                self._run(ctrl._dispatch('/shield', ['alt'], m_unsup, 100))
                self.assertIn('BOT_SUPERVISED=1', m_unsup.replies[0])

            # Admin + supervised writes 'activate_shield' for both /shield alt and /shield alt1
            with mock.patch.dict(os.environ, {'BOT_SUPERVISED': '1'}):
                m_alt = FakeMessage()
                self._run(ctrl._dispatch('/shield', ['alt'], m_alt, 100))
                self.assertIn('activate base shield', m_alt.replies[0])
                with open(trig, 'r', encoding='utf-8') as f:
                    self.assertEqual(f.read().strip(), 'activate_shield')

                os.remove(trig)
                m_alt_uid = FakeMessage()
                self._run(ctrl._dispatch('/shield', ['alt1'], m_alt_uid, 100))
                self.assertIn('activate base shield', m_alt_uid.replies[0])
                with open(trig, 'r', encoding='utf-8') as f:
                    self.assertEqual(f.read().strip(), 'activate_shield')

                # Backward-compatible /shield_alt alias
                os.remove(trig)
                m_compat = FakeMessage()
                self._run(ctrl._dispatch('/shield_alt', [], m_compat, 100))
                self.assertIn('base shield', m_compat.replies[0])
                with open(trig, 'r', encoding='utf-8') as f:
                    self.assertEqual(f.read().strip(), 'activate_shield')

    def test_build_bot_commands_and_help_text_for_unified_shield(self):
        ctrl = TelegramController(
            {'player1': self.eng_a, 'player2': self.eng_b},
            {'player1': FakeDriver(), 'player2': FakeDriver()},
        )
        default_names = {c.command for c in ctrl.build_bot_commands(0)}
        admin_names = {c.command for c in ctrl.build_bot_commands(100)}
        single_names = {c.command for c in ctrl.build_bot_commands(200)}
        multi_names = {c.command for c in ctrl.build_bot_commands(300)}

        for scope_names in (default_names, admin_names, single_names, multi_names):
            self.assertIn('shield', scope_names)
            # Wave 5b: /shield_alt and /setzbwhitelist removed from autocomplete menu
            self.assertNotIn('shield_alt', scope_names)
            self.assertNotIn('setzbwhitelist', scope_names)

        help_txt = ctrl.help_text()
        self.assertIn('/shield <main|alt|user_id>', help_txt)
        self.assertIn('/shield alt', help_txt)
        self.assertNotIn('/shield_alt', help_txt)
        self.assertIn('captures/', help_txt)
        self.assertNotIn('dig_captures/', help_txt)

    def test_wave5_setzb_whitelist_subcommand_and_hidden_alias(self):
        ctrl = TelegramController({'a': self.eng_a}, {'a': FakeDriver()})
        msg = FakeMessage()
        self._run(ctrl._dispatch('/setzb', ['whitelist', 'add', 'Leader', 'One'], msg, 100))
        self.assertEqual(self.eng_a.whitelist_calls[-1], (True, 'Leader One'))

        msg2 = FakeMessage()
        self._run(ctrl._dispatch('/setzb', ['wl', 'remove', 'Leader', 'One'], msg2, 100))
        self.assertEqual(self.eng_a.whitelist_calls[-1], (False, 'Leader One'))

        msg_bad = FakeMessage()
        self._run(ctrl._dispatch('/setzb', ['whitelist', 'invalid', 'Alice'], msg_bad, 100))
        self.assertTrue(any('Invalid action' in r for r in msg_bad.replies))


class TestTelegramScreenshotGuardAndStop(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logger = ActivityLogger(os.path.join(self._tmp.name, 'activity.db'))
        self._orig_capture_dir = tg_mod.CAPTURE_DIR
        tg_mod.CAPTURE_DIR = self._tmp.name
        self._orig_access = tg_mod.TELEGRAM_CHAT_ACCESS
        self._orig_allowed = tg_mod.TELEGRAM_ALLOWED_CHATS
        tg_mod.TELEGRAM_ALLOWED_CHATS = []
        tg_mod.TELEGRAM_CHAT_ACCESS = {100: 'admin'}

    def tearDown(self):
        tg_mod.CAPTURE_DIR = self._orig_capture_dir
        tg_mod.TELEGRAM_CHAT_ACCESS = self._orig_access
        tg_mod.TELEGRAM_ALLOWED_CHATS = self._orig_allowed
        self.logger.close()
        self._tmp.cleanup()

    def test_is_capturing_screenshot_counter_across_commands_lazy_init_and_exception(self):
        # Lazy initialization on object.__new__(TelegramController)
        lazy_ctrl = object.__new__(TelegramController)
        self.assertFalse(lazy_ctrl.is_capturing_screenshot())

        eng = RecordingEngine(self.logger)
        eng.user_id = 'player1'
        eng.ocr_engine = FakeOCREngine()
        observed = []

        class SpyDriver(FakeDriver):
            def screenshot(self):
                observed.append(('screenshot', ctrl.is_capturing_screenshot()))
                return super().screenshot()

        drv = SpyDriver()
        ctrl = TelegramController({'player1': eng}, {'player1': drv})
        ctrl.application.bot = FakeBot()

        def _spy_format_squads(refresh=False):
            observed.append(('squads_format', ctrl.is_capturing_screenshot(), refresh))
            return 'Squad status: OK'

        def _spy_build_preview():
            observed.append(('squads_preview', ctrl.is_capturing_screenshot()))
            return eng.preview_img

        eng.format_squads = _spy_format_squads
        eng.build_squad_preview = _spy_build_preview

        async def _exercise():
            self.assertFalse(ctrl.is_capturing_screenshot())
            await ctrl._dispatch('/screenshot', [], FakeMessage(), 100)
            self.assertFalse(ctrl.is_capturing_screenshot())

            await ctrl._dispatch('/capture', ['testcap'], FakeMessage(), 100)
            self.assertFalse(ctrl.is_capturing_screenshot())

            await ctrl._dispatch('/ocr', [], FakeMessage(), 100)
            self.assertFalse(ctrl.is_capturing_screenshot())

            await ctrl._dispatch('/ocr', ['Gift'], FakeMessage(), 100)
            self.assertFalse(ctrl.is_capturing_screenshot())

            await ctrl._dispatch('/squads', [], FakeMessage(), 100)
            self.assertFalse(ctrl.is_capturing_screenshot())

        asyncio.run(_exercise())

        self.assertEqual(
            observed,
            [
                ('screenshot', True),
                ('screenshot', True),
                ('screenshot', True),
                ('screenshot', True),
                ('squads_format', True, True),
                ('squads_preview', True),
            ],
        )

        # Exception inside _screenshot_guard must still decrement counter to 0
        class BoomDriver:
            def screenshot(self):
                observed.append(('boom', ctrl.is_capturing_screenshot()))
                raise RuntimeError('ipc read error')

        with self.assertRaises(RuntimeError):
            asyncio.run(ctrl._send_screenshot(100, BoomDriver()))
        self.assertEqual(observed[-1], ('boom', True))
        self.assertFalse(ctrl.is_capturing_screenshot())

    def test_request_stop_wakes_run_loop_cleanly(self):
        import threading
        import time
        from unittest import mock

        eng = RecordingEngine(self.logger)
        eng.user_id = 'player1'
        ctrl = TelegramController({'player1': eng}, {'player1': FakeDriver()}, auto_start=False)

        async def _init():
            pass

        async def _start():
            pass

        async def _stop():
            pass

        async def _shutdown():
            pass

        stop_events_seen = []
        trigger_threads = []

        async def _start_polling(**kwargs):
            # Trigger request_stop() from a worker thread once polling has started
            def _trigger():
                deadline = time.monotonic() + 5.0
                ev = None
                while time.monotonic() < deadline:
                    with ctrl._loop_lock:
                        ev = getattr(ctrl, '_stop_event', None)
                    if ev is not None:
                        break
                    time.sleep(0.01)
                if ev is not None:
                    stop_events_seen.append(ev)
                    ctrl.request_stop()

            t = threading.Thread(target=_trigger, daemon=True)
            trigger_threads.append(t)
            t.start()

        async def _stop_polling():
            if stop_events_seen:
                stop_events_seen.append(stop_events_seen[0].is_set())

        ctrl.application = type('FakeApp', (), {
            'bot': FakeBot(),
            'initialize': staticmethod(_init),
            'start': staticmethod(_start),
            'stop': staticmethod(_stop),
            'shutdown': staticmethod(_shutdown),
            'updater': type('FakeUpd', (), {
                'running': True,
                'start_polling': staticmethod(_start_polling),
                'stop': staticmethod(_stop_polling),
            })(),
        })()

        with mock.patch.object(ctrl, '_register_bot_commands', side_effect=_init):
            asyncio.run(ctrl._run())

        for t in trigger_threads:
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())

        self.assertTrue(ctrl._stop_requested)
        self.assertIsNone(ctrl._stop_event)  # cleared on _run() finally cleanup
        self.assertEqual(len(stop_events_seen), 2)
        self.assertTrue(stop_events_seen[0].is_set())
        self.assertTrue(stop_events_seen[1])

    def test_transient_telegram_send_and_reply_retries_and_does_not_retry_permanent(self):
        from telegram.error import TimedOut

        # 1. Transient TimedOut recovers on attempt 3
        calls = []

        async def _flaky():
            calls.append(1)
            if len(calls) < 3:
                raise TimedOut('transient timeout')
            return 'sent_ok'

        res = asyncio.run(tg_mod._call_tg_with_retry(_flaky, label='test', max_attempts=3, base_delay=0.0))
        self.assertEqual(res, 'sent_ok')
        self.assertEqual(len(calls), 3)

        # 2. Permanent ValueError is not retried
        perm_calls = []

        async def _permanent():
            perm_calls.append(1)
            raise ValueError('bad request')

        with self.assertRaises(ValueError):
            asyncio.run(tg_mod._call_tg_with_retry(_permanent, label='perm', max_attempts=3, base_delay=0.0))
        self.assertEqual(len(perm_calls), 1)

        # 3. _RetryingMessageProxy retries reply_text on transient ConnectError
        class ConnectError(Exception):
            pass

        class FlakyMsg:
            def __init__(self):
                self.attempts = 0
                self.replies = []

            async def reply_text(self, text):
                self.attempts += 1
                if self.attempts == 1:
                    raise ConnectError('connection reset')
                self.replies.append(text)
                return 'ok'

        raw_msg = FlakyMsg()
        proxy = tg_mod._RetryingMessageProxy(raw_msg)

        async def _no_sleep(_s):
            return None

        with unittest.mock.patch('telegram_controller.asyncio.sleep', side_effect=_no_sleep):
            asyncio.run(proxy.reply_text('hello'))
        self.assertEqual(raw_msg.attempts, 2)
        self.assertEqual(raw_msg.replies, ['hello'])

    def test_wave55c_sequence_type_hints_shield_delimiters_and_setalli_gather_squads(self):
        import typing
        hints = typing.get_type_hints(tg_mod._write_run_dsb_records_trigger)
        self.assertIn('teams', hints)

        # Space and Chinese-comma delimiters accepted
        self.assertEqual(TelegramController._parse_shield_priority_arg('12 8，24'), [12, 8, 24])
        self.assertEqual(TelegramController._parse_shield_priority_arg('3d、12h'), [72, 12])

        # /setalli_gather 1 2 sets squads [1, 2] instead of enabling
        import types
        eng = RecordingEngine(self.logger)
        eng.set_alliance_gather_squads = unittest.mock.MagicMock(return_value=True)
        eng.enable_task = unittest.mock.MagicMock()
        ctrl = TelegramController({'u1': eng}, {'u1': FakeDriver()}, auto_start=False)
        replies = []

        async def _reply(t):
            replies.append(t)

        fake_msg = types.SimpleNamespace(text='/setalli_gather 1 2', reply_text=_reply)
        upd = types.SimpleNamespace(
            effective_chat=types.SimpleNamespace(id=1),
            effective_message=fake_msg,
            message=fake_msg,
        )
        with unittest.mock.patch.object(ctrl, '_is_authorized', return_value=True), \
             unittest.mock.patch.object(ctrl, '_get_accessible_users', return_value=None):
            asyncio.run(ctrl._on_message(upd, None))
        eng.enable_task.assert_not_called()
        eng.set_alliance_gather_squads.assert_called_once_with([1, 2])


if __name__ == '__main__':
    unittest.main()
