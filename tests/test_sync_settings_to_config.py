# -*- coding: utf-8 -*-
"""Unit tests for tools/sync_settings_to_config.py (3-way AST config sync)."""
import ast
import importlib.util
import json
import os
import tempfile
import unittest

from tools.sync_settings_to_config import sync_settings_to_config


_SAMPLE_CONFIG = """# -*- coding: utf-8 -*-
# Top comment must stay intact
RALLY_DS_NAME = '鐵血戰車'

ACCOUNTS = [
    {
        'user_id': 'acc1',
        'driver': 'mumu',
        'simulator_index': 0,
        'cycle_interval': 3.0,
        'recover': 'safe',  # inline comment preserved
        'tasks': {
            'help': {'enabled': True},
            'dig': {
                'enabled': True,
                'strategy': 'check_and_tap',  # dig comment
            },
            'lucky_gift': {'enabled': True},
            'congratulations': {'enabled': True},
            'donate': {'enabled': True},
            'gather': {
                'enabled': False,
                'squads': [2, 3],
                'levels': [10, 9, 8],
                'monday_gather': False,
                'pause_sat': True,
                'daily_recall': True,
            },
            'alliance_gather': {
                'enabled': True,
                'squads': [2, 3],
            },
            'rally': {
                'DE': {
                    'enabled': False,
                    'level': [1, 18],
                    'squads': [1],
                    'daily_auto': True,
                    'daily_target': 40,
                    'whitelist': [],
                },
                'DS': {
                    'enabled': False,
                    'level': [30, 30],
                    'squads': [2, 3],
                    'daily_target': 0,
                    'whitelist': [],
                },
                'DW': {
                    'enabled': False,
                    'level': [220, 220],
                    'squads': [1],
                    'daily_auto': True,
                    'whitelist': ['随心'],
                },
                'ZB': {
                    'enabled': True,
                    'level': 80,
                    'squads': [1],
                    'any_squad_max_level': 65,
                    'any_squad_lead_levels': {
                        '随心': 85,
                        '魔靈': 90,
                        '老玩家': 70,
                    },
                    'whitelist': ['随心'],
                },
            },
        },
    },
    {
        'user_id': 'acc2',
        'driver': 'mumu',
        'simulator_index': 1,
        'recover': 'safe',
        'tasks': {
            'rally': {
                'DE': {'enabled': False, 'level': [1, 15], 'squads': [2, 3], 'whitelist': []},
                'DS': {'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'daily_target': 0, 'whitelist': []},
            },
        },
    },
    {
        'user_id': 'alt1',
        'mode': 'alt',
        'driver': 'mumu',
        'simulator_index': 2,
        'vs_records': {
            'enabled': True,  # keep comment
            'chat_name': 'VS Records',
        },
    },
]

TELEGRAM_BOT_TOKEN = 'secret-token-must-never-change'
"""


def _load_module_from_path(path: str):
    spec = importlib.util.spec_from_file_location('_test_synced_cfg', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_acc1_settings_base():
    return {
        'enabled_tasks': ['alliance_gather', 'congratulations', 'dig', 'help', 'lucky_gift', 'rally'],
        'rally_preference': [
            {'name': 'DE', 'enabled': False, 'level': [1, 18], 'squads': [1], 'daily_auto': True, 'daily_target': 40, 'whitelist': []},
            {'name': 'DS', 'enabled': False, 'level': [30, 30], 'squads': [2, 3], 'whitelist': []},
            {'name': 'DW', 'enabled': False, 'level': [220, 220], 'squads': [1], 'daily_auto': True, 'whitelist': ['随心']},
            {
                'name': 'ZB',
                'enabled': True,
                'level': 80,
                'squads': [1],
                'any_squad_max_level': 65,
                'any_squad_lead_levels': {'随心': 85, '魔靈': 90, '老玩家': 70},
                'whitelist': ['随心'],
            },
        ],
        'dig_strategy': 'check_and_tap',
        'recover_mode': 'safe',
        'cycle_interval': 3.0,
        'gather_squads': [2, 3],
        'gather_levels': [10, 9, 8],
        'alliance_gather_squads': [2, 3],
        'monday_gather': False,
        'pause_gather_sat': True,
        'daily_gather_recall': True,
        'daily_dw_enabled': True,
        'daily_de_enabled': True,
        'daily_de_target': 40,
        'daily_ds_target': 0,
        'rally_ds_name': '鐵血戰車',
        'daily_alliance_donate': True,
    }


class TestSyncSettingsToConfig(unittest.TestCase):
    def test_three_way_sync_preserves_comments_respects_manual_config_edits_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, 'config.py')
            logs_dir = os.path.join(tmp, 'logs')
            alt_logs_dir = os.path.join(tmp, 'logs_alt')
            os.makedirs(logs_dir)
            os.makedirs(alt_logs_dir)

            # Simulate user manually editing acc1's 'recover' in config.py ('safe' -> 'full')
            # while Telegram also changed 'recover' -> 'off' (config.py manual edit MUST win!)
            cfg_source = _SAMPLE_CONFIG.replace(
                "'recover': 'safe',  # inline comment preserved",
                "'recover': 'full',  # inline comment preserved",
            )
            with open(cfg_path, 'w', encoding='utf-8', newline='') as f:
                f.write(cfg_source.replace('\n', '\r\n'))

            baseline = _make_acc1_settings_base()
            live = json.loads(json.dumps(baseline))
            # Telegram changes on acc1
            live['recover_mode'] = 'off'  # should NOT overwrite manual 'full' in config.py
            live['dig_strategy'] = 'pre_tap'
            live['monday_gather'] = True
            live['daily_de_target'] = 30
            live['daily_ds_target'] = 150
            live['rally_ds_name'] = '暴虐戰車'
            live['rally_preference'][0]['enabled'] = True
            live['rally_preference'][0]['level'] = [18, 22]
            live['rally_preference'][0]['daily_target'] = 30
            live['rally_preference'][3]['enabled'] = False
            live['rally_preference'][3]['any_squad_lead_levels']['凌蓉'] = 80  # insert
            live['rally_preference'][3]['any_squad_lead_levels']['魔靈'] = 95  # update
            del live['rally_preference'][3]['any_squad_lead_levels']['老玩家']  # delete
            live['version'] = 3
            live['config_baseline'] = baseline

            s1_path = os.path.join(logs_dir, 'settings_acc1.json')
            with open(s1_path, 'w', encoding='utf-8') as f:
                json.dump(live, f, indent=2, ensure_ascii=False)

            # Alt settings: vs -> False, dsb -> True (missing section in config.py -> inserted!)
            alt_s_path = os.path.join(alt_logs_dir, 'alt_settings.json')
            with open(alt_s_path, 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'version': 1,
                        'vs_records_enabled': False,
                        'dsb_records_enabled': True,
                        'config_baseline': {
                            'vs_records_enabled': True,
                            'dsb_records_enabled': False,
                        },
                    },
                    f,
                    indent=2,
                )

            # 1. Dry-run must NOT modify config.py
            with open(cfg_path, 'rb') as f:
                before_bytes = f.read()
            dry_res = sync_settings_to_config(cfg_path, logs_dir, alt_logs_dir, dry_run=True)
            self.assertEqual(dry_res['status'], 'synced')
            self.assertTrue(dry_res['changes'])
            with open(cfg_path, 'rb') as f:
                self.assertEqual(f.read(), before_bytes)

            # 2. Real sync
            res = sync_settings_to_config(cfg_path, logs_dir, alt_logs_dir, dry_run=False)
            self.assertEqual(res['status'], 'synced')

            with open(cfg_path, 'r', encoding='utf-8', newline='') as f:
                synced_raw = f.read()
            # Preserves CRLF, comments, and secrets
            self.assertIn('\r\n', synced_raw)
            self.assertIn('# Top comment must stay intact', synced_raw)
            self.assertIn('# inline comment preserved', synced_raw)
            self.assertIn('# dig comment', synced_raw)
            self.assertIn('# keep comment', synced_raw)
            self.assertIn("TELEGRAM_BOT_TOKEN = 'secret-token-must-never-change'", synced_raw)

            # Resulting config.py parses and imports cleanly
            ast.parse(synced_raw)
            mod = _load_module_from_path(cfg_path)
            acc1 = mod.ACCOUNTS[0]
            acc2 = mod.ACCOUNTS[1]
            alt1 = mod.ACCOUNTS[2]

            # Manual config.py edit preserved (NOT overwritten by 'off')
            self.assertEqual(acc1['recover'], 'full')

            # Unchanged-in-config, changed-in-settings fields synced!
            self.assertEqual(acc1['tasks']['dig']['strategy'], 'pre_tap')
            self.assertTrue(acc1['tasks']['gather']['monday_gather'])
            self.assertTrue(acc1['tasks']['rally']['DE']['enabled'])
            self.assertEqual(acc1['tasks']['rally']['DE']['level'], [18, 22])
            self.assertEqual(acc1['tasks']['rally']['DE']['daily_target'], 30)
            self.assertEqual(acc1['tasks']['rally']['DS']['daily_target'], 150)
            self.assertEqual(acc1['tasks']['rally']['DS']['monster_name'], '暴虐戰車')
            self.assertFalse(acc1['tasks']['rally']['ZB']['enabled'])
            self.assertEqual(
                acc1['tasks']['rally']['ZB']['any_squad_lead_levels'],
                {'随心': 85, '魔靈': 95, '凌蓉': 80},
            )

            # acc2 completely untouched
            self.assertFalse(acc2['tasks']['rally']['DE']['enabled'])
            self.assertNotIn('monster_name', acc2['tasks']['rally']['DS'])

            # alt1 synced (existing vs_records updated + missing dsb_records inserted)
            self.assertFalse(alt1['vs_records']['enabled'])
            self.assertEqual(alt1['vs_records']['chat_name'], 'VS Records')
            self.assertTrue(alt1['dsb_records']['enabled'])

            # 3. Second sync run is idempotent (config_baseline refreshed)
            res2 = sync_settings_to_config(cfg_path, logs_dir, alt_logs_dir, dry_run=False)
            self.assertEqual(res2['status'], 'up_to_date')
            self.assertEqual(res2['changes'], [])

    def test_manual_alt_config_edit_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, 'config.py')
            logs_dir = os.path.join(tmp, 'logs')
            alt_logs_dir = os.path.join(tmp, 'logs_alt')
            os.makedirs(logs_dir)
            os.makedirs(alt_logs_dir)

            # User manually flipped vs_records.enabled True -> False in config.py
            cfg_source = _SAMPLE_CONFIG.replace(
                "'enabled': True,  # keep comment",
                "'enabled': False,  # keep comment",
            )
            with open(cfg_path, 'w', encoding='utf-8') as f:
                f.write(cfg_source)

            with open(os.path.join(alt_logs_dir, 'alt_settings.json'), 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'version': 1,
                        'vs_records_enabled': False,
                        'config_baseline': {'vs_records_enabled': True},
                    },
                    f,
                )

            res = sync_settings_to_config(cfg_path, logs_dir, alt_logs_dir)
            self.assertEqual(res['status'], 'up_to_date')
            self.assertEqual(res['changes'], [])

    def test_multiline_dict_closing_brace_on_last_value_line_inserts_inside_child(self):
        cfg_source = """# -*- coding: utf-8 -*-
RALLY_DS_NAME = '鐵血戰車'
ACCOUNTS = [
    {
        'user_id': 'acc1',
        'tasks': {
            'rally': {
                'DS': {'enabled': False,
                       'level': [30, 30]},
            },
        },
    },
]
"""
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, 'config.py')
            logs_dir = os.path.join(tmp, 'logs')
            alt_dir = os.path.join(tmp, 'logs_alt')
            os.makedirs(logs_dir)
            os.makedirs(alt_dir)
            with open(cfg_path, 'w', encoding='utf-8') as f:
                f.write(cfg_source)

            base = _make_acc1_settings_base()
            live = json.loads(json.dumps(base))
            live['rally_ds_name'] = '暴虐戰車'
            live['config_baseline'] = base
            with open(os.path.join(logs_dir, 'settings_acc1.json'), 'w', encoding='utf-8') as f:
                json.dump(live, f, ensure_ascii=False)

            res = sync_settings_to_config(cfg_path, logs_dir, alt_dir)
            self.assertEqual(res['status'], 'synced')
            mod = _load_module_from_path(cfg_path)
            rally = mod.ACCOUNTS[0]['tasks']['rally']
            self.assertNotIn('monster_name', rally)
            self.assertEqual(rally['DS']['monster_name'], '暴虐戰車')

    def test_gather_levels_range_int_str_and_alliance_gather_defaults(self):
        cfg_source = """# -*- coding: utf-8 -*-
import os
RALLY_DS_NAME = '鐵血戰車'
ACCOUNTS = [
    {
        'user_id': 'acc1',
        'mumu_shared_dir': os.path.join('C:/tmp', 'shared'),
        'tasks': {
            'gather': {
                'enabled': True,
                'squads': [2, 3],
                'levels': [7, 10],
            },
        },
    },
    {
        'user_id': 'acc2',
        'tasks': {
            'gather': {
                'enabled': True,
                'levels': 10,
            },
        },
    },
]
"""
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, 'config.py')
            logs_dir = os.path.join(tmp, 'logs')
            alt_dir = os.path.join(tmp, 'logs_alt')
            os.makedirs(logs_dir)
            os.makedirs(alt_dir)
            with open(cfg_path, 'w', encoding='utf-8-sig') as f:
                f.write(cfg_source)

            b1 = _make_acc1_settings_base()
            b1['enabled_tasks'] = ['congratulations', 'dig', 'gather', 'help', 'lucky_gift']
            b1['gather_levels'] = [10, 9, 8, 7]
            b1['alliance_gather_squads'] = [2, 3, 4]
            l1 = json.loads(json.dumps(b1))
            l1['gather_levels'] = [12, 11, 10, 9, 8]
            l1['enabled_tasks'] = ['alliance_gather', 'congratulations', 'dig', 'gather', 'help', 'lucky_gift']
            l1['alliance_gather_squads'] = [3, 4]
            l1['cycle_interval'] = 5.0
            l1['config_baseline'] = b1
            with open(os.path.join(logs_dir, 'settings_acc1.json'), 'w', encoding='utf-8') as f:
                json.dump(l1, f)

            b2 = _make_acc1_settings_base()
            b2['gather_levels'] = [10]
            l2 = json.loads(json.dumps(b2))
            l2['gather_levels'] = [9, 8, 7, 6]
            l2['config_baseline'] = b2
            with open(os.path.join(logs_dir, 'settings_acc2.json'), 'w', encoding='utf-8') as f:
                json.dump(l2, f)

            res = sync_settings_to_config(cfg_path, logs_dir, alt_dir)
            self.assertEqual(res['status'], 'synced')

            with open(cfg_path, 'rb') as f:
                raw_bytes = f.read()
            self.assertTrue(raw_bytes.startswith(b'\xef\xbb\xbf'))

            mod = _load_module_from_path(cfg_path)
            self.assertEqual(mod.ACCOUNTS[0]['tasks']['gather']['levels'], [8, 12])
            self.assertTrue(mod.ACCOUNTS[0]['tasks']['alliance_gather']['enabled'])
            self.assertEqual(mod.ACCOUNTS[0]['tasks']['alliance_gather']['squads'], [3, 4])
            self.assertEqual(mod.ACCOUNTS[0]['cycle_interval'], 5.0)
            self.assertEqual(mod.ACCOUNTS[1]['tasks']['gather']['levels'], [6, 9])

            res2 = sync_settings_to_config(cfg_path, logs_dir, alt_dir)
            self.assertEqual(res2['status'], 'up_to_date')

    def test_transient_daily_auto_dw_de_not_synced_to_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, 'config.py')
            logs_dir = os.path.join(tmp, 'logs')
            alt_dir = os.path.join(tmp, 'logs_alt')
            os.makedirs(logs_dir)
            os.makedirs(alt_dir)
            cfg_source = _SAMPLE_CONFIG.replace(
                "'gather': {\n                'enabled': False,",
                "'gather': {\n                'enabled': True,",
            )
            with open(cfg_path, 'w', encoding='utf-8') as f:
                f.write(cfg_source)

            base = _make_acc1_settings_base()
            base['enabled_tasks'] = ['alliance_gather', 'congratulations', 'dig', 'gather', 'help', 'lucky_gift', 'rally']
            live = json.loads(json.dumps(base))
            live['enabled_tasks'] = ['congratulations', 'dig', 'help', 'lucky_gift', 'rally']
            live['rally_preference'][2]['enabled'] = True
            live['dig_strategy'] = 'pre_tap'
            live['transient_auto_overrides'] = {
                'dw_active': True,
                'de_active': False,
                'restore_gather': True,
                'restore_alliance_gather': True,
            }
            live['config_baseline'] = base
            with open(os.path.join(logs_dir, 'settings_acc1.json'), 'w', encoding='utf-8') as f:
                json.dump(live, f, ensure_ascii=False)

            res = sync_settings_to_config(cfg_path, logs_dir, alt_dir)
            self.assertEqual(res['status'], 'synced')
            mod = _load_module_from_path(cfg_path)
            acc1 = mod.ACCOUNTS[0]
            self.assertTrue(acc1['tasks']['gather']['enabled'])
            self.assertTrue(acc1['tasks']['alliance_gather']['enabled'])
            self.assertFalse(acc1['tasks']['rally']['DW']['enabled'])
            self.assertEqual(acc1['tasks']['dig']['strategy'], 'pre_tap')

    def test_alt_donate_rmd_tasks_nesting_and_multi_unnamed_alts(self):
        cfg_source = """# -*- coding: utf-8 -*-
ACCOUNTS = [
    {
        'mode': 'alt',
        'driver': 'mumu',
        'simulator_index': 2,
        'tasks': {
            'donate': {'enabled': True, 'rmd_count': 20},
        },
    },
    {
        'mode': 'alt',
        'driver': 'mumu',
        'simulator_index': 3,
        'donate': {'enabled': True, 'rmd_count': 20},
    },
]
"""
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, 'config.py')
            logs_dir = os.path.join(tmp, 'logs')
            alt_dir = os.path.join(tmp, 'logs_alt')
            os.makedirs(logs_dir)
            os.makedirs(alt_dir)
            with open(cfg_path, 'w', encoding='utf-8') as f:
                f.write(cfg_source)

            with open(os.path.join(alt_dir, 'alt_settings.json'), 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'version': 1,
                        'donate_enabled': False,
                        'donate_rmd_count': 5,
                        'config_baseline': {
                            'donate_enabled': True,
                            'donate_rmd_count': 20,
                        },
                    },
                    f,
                )

            res = sync_settings_to_config(cfg_path, logs_dir, alt_dir)
            self.assertEqual(res['status'], 'synced')
            mod = _load_module_from_path(cfg_path)
            self.assertNotIn('donate', mod.ACCOUNTS[0])
            self.assertFalse(mod.ACCOUNTS[0]['tasks']['donate']['enabled'])
            self.assertEqual(mod.ACCOUNTS[0]['tasks']['donate']['rmd_count'], 5)
            self.assertFalse(mod.ACCOUNTS[1]['donate']['enabled'])
            self.assertEqual(mod.ACCOUNTS[1]['donate']['rmd_count'], 5)

            res2 = sync_settings_to_config(cfg_path, logs_dir, alt_dir)
            self.assertEqual(res2['status'], 'up_to_date')

    def test_crlf_preserved_without_cr_accumulation_and_heals_corrupted_crlf(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, 'config.py')
            logs_dir = os.path.join(tmp, 'logs')
            alt_dir = os.path.join(tmp, 'logs_alt')
            os.makedirs(logs_dir)
            os.makedirs(alt_dir)

            # Seed with already-corrupted \r\r\r\n line endings
            corrupted = _SAMPLE_CONFIG.replace('\r\n', '\n').replace('\n', '\r\r\r\n')
            with open(cfg_path, 'wb') as f:
                f.write(corrupted.encode('utf-8'))

            base = _make_acc1_settings_base()
            for step_interval in (5.0, 7.0, 9.0):
                live = json.loads(json.dumps(base))
                live['cycle_interval'] = step_interval
                live['config_baseline'] = json.loads(json.dumps(base))
                with open(os.path.join(logs_dir, 'settings_acc1.json'), 'w', encoding='utf-8') as f:
                    json.dump(live, f, ensure_ascii=False)

                res = sync_settings_to_config(cfg_path, logs_dir, alt_dir)
                self.assertEqual(res['status'], 'synced')
                with open(cfg_path, 'rb') as f:
                    raw = f.read()
                self.assertIn(b'\r\n', raw)
                self.assertNotIn(b'\r\r\n', raw)
                self.assertNotIn(b'\r\r', raw)
                base['cycle_interval'] = step_interval


if __name__ == '__main__':
    unittest.main()
