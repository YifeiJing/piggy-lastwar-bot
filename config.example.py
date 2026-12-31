# -*- coding: utf-8 -*-
# Copy this file to config.py and fill in your own values.
# config.py is gitignored — it never gets committed.
import os

# Rally monster name for DS type (Traditional Chinese, used for OCR matching & display).
RALLY_DS_NAME = '鐵血戰車'

# Game accounts — one entry per simulator instance to run in parallel.
ACCOUNTS = [
    {
        'user_id': 'player1',
        'driver': 'mumu',  # 'adb' or 'mumu'
        # 'device_id': '172.29.160.1:5555',
        'simulator_index': 0,  # either use device_id or mumu ipc based simulator_index, not both
        # 'cycle_interval': 3.0,
        # Recovery mode: 'off', 'safe' (press_back/reconnect only), or 'full' (also restarts app)
        'recover': 'safe',
        'game_package': 'com.fun.lastwar.gp',
        # Unified per-task configuration (each task has its own 'enabled' flag).
        # - 'launch' always runs and cannot be disabled.
        # - 'gather' and 'rally' sub-tasks (DE/DS/DW/ZB) are mutually exclusive:
        #   'rally' is automatically derived from whether any sub-task is enabled.
        #   If both are enabled on initial start, 'rally' wins and 'gather' is disabled;
        #   afterwards, whichever side is newly flipped to True in config.py wins.
        # - Legacy top-level keys (enabled_tasks, dig_strategy, gather_preference,
        #   rally_preference, daily_alliance_donate, daily_alliance_donate_count)
        #   remain supported for backward compatibility.
        'tasks': {
            'help': {'enabled': True},
            'dig': {
                'enabled': True,
                'strategy': 'check_and_tap',  # 'check_and_tap' (default) or 'pre_tap'
            },
            'alliance_gather': {
                'enabled': False,             # S2 Alliance resource gather point (bottom-left blue pickaxe)
                'squads': [2, 3, 4],          # Independent squad list (1..4) allowed to gather
            },
            'lucky_gift': {'enabled': True},
            'congratulations': {'enabled': True},
            'donate': {
                'enabled': True,      # Daily 05:00 Alliance Tech normal donation (/enable donate | /disable donate)
                'daily_count': None,  # Optional max normal donations (None or 0 = donate all remaining; manual /run donate unaffected)
            },
            'shield': {
                'enabled': False,             # Automated Saturday 11:04 JST Base Shield activation
                'weekdays': [6],              # ISO Saturday (6)
                'time': '11:04',              # JST trigger time
                'pre_wait_minutes': 5,        # Pre-wait window before trigger time (alt/supervisor)
                'priority': [24, 12, 8],      # Shield duration priority order (hours; e.g. 72 for 3天)
                'allow_diamond_buy': False,   # Set True to allow diamond purchase when inventory is out of stock
                'overwrite_active': True,     # True = overwrite active shield; False = keep existing and notify
                'base_heart_pos': (704, 550), # Base-view HQ tap coordinate before shield_entry.png
            },
            'dsb_records': {
                'enabled': False,             # Automated DSB schedule on main (shares state with alt; enable on only one)
                # Default main schedule (JST): Fri 04:30 (A+B members), Sat 04:30 (Team A results), Sun 04:30 (Team B results)
                # Override 'schedule' or 'mail_lookback_hours' (default 20h for main) if needed.
            },
            'gather': {
                'enabled': True,
                'squads': [2, 3],
                'levels': [7, 10],       # [min_level, max_level] — Gold Mine levels 1..15, searches highest -> lowest (10 -> 7)
                'monday_gather': False,  # Weekly: Sun 23:00-Mon 11:00 prep | Tue 10:55-10:59 recall
                'pause_sat': True,       # Auto-pause gather Sat 11:00 -> Sun 11:00 (Kill Event)
                'daily_recall': True,    # Daily 10:55 recall all gathering squads (resume 11:30 or /enable gather; Mon with monday_gather recalls after 11:00)
            },
            'rally': {
                'DE': {  # Doom Elite
                    'enabled': False,
                    'level': [30, 30],  # [min_level, max_level]
                    'squads': [2, 3],   # Squad IDs (1..4) allowed to join DE rallies
                    'daily_auto': True, # Auto-enable DE after daily DW (or 11:00 if daily DW off) until daily_target joins or 12:30, then resume gather
                    'daily_target': 40, # Target DE joins before closing DE and resuming gather
                    'whitelist': [],
                },
                'DS': {  # 鐵血戰車 (default name via RALLY_DS_NAME; optional per-account 'monster_name')
                    'enabled': False,
                    # 'monster_name': '鐵血戰車',  # Optional per-account override (/setds name <text|reset>)
                    'level': [30, 30],  # [min_level, max_level]
                    'squads': [2, 3],   # Squad IDs (1..4) allowed to join DS rallies (same as DE, lower priority than DE)
                    'daily_target': 0,  # Optional daily DS join limit (0 = unlimited, 11:00-10:59)
                    'whitelist': [],
                },
                'DW': {  # Doom Walker
                    'enabled': False,
                    'level': [210, 220],  # [min_level, max_level]
                    'squads': [1],        # Squad IDs (1..4) allowed to join DW rallies (IDLE only)
                    'daily_auto': True,   # Auto-enable DW at 11:00 (Mon with monday_gather waits for post-11:00 recall & all squads IDLE); ends after 1 DW join or at 11:30
                    'whitelist': [],
                },
                'ZB': {  # Zombie Boss
                    'enabled': False,
                    'level': 70,
                    'squads': [1],               # Configured squads (strictly enforced for ZB > any_squad_max_level)
                    'any_squad_max_level': 65,   # ZB <= this level allows any IDLE/RETURNING squad (0 = off)
                    'any_squad_lead_levels': {}, # Optional {lead_name: max_level} overriding any_squad_max_level per rally lead
                    'whitelist': [],
                },
            },
        },
    },
    # {
    #     'user_id': 'player2',
    #     'driver': 'mumu',
    #     'simulator_index': 1,
    #     'tasks': {
    #         'help': {'enabled': True},
    #         'dig': {'enabled': False},
    #         'lucky_gift': {'enabled': True},
    #         'congratulations': {'enabled': False},
    #         'gather': {'enabled': False},
    #     },
    # },
    # ---- Optional ALT account entry (handled by alt_main.py; ignored by main.py) ----
    # Default 'mode' when omitted is 'main'. Entries with 'mode': 'alt' run as a
    # separate periodic loop via alt_main.py using logs_alt/ and dumps_alt/.
    # {
    #     'user_id': 'alt1',
    #     'mode': 'alt',                     # 'main' (default) or 'alt'
    #     'driver': 'mumu',                  # 'mumu' or 'adb'
    #     # 'device_id': '172.29.160.1:5555',  # Required when driver == 'adb'
    #     'simulator_index': 2,              # MuMu instance index (default 2)
    #     'game_package': 'com.fun.lastwar.gp',
    #     'interval_hours': 5,               # Run one cycle every 5 hours (first cycle immediately)
    #     'gather_preference': {
    #         'squads': [2, 3],              # Squads 2..4 (Squad 1 reserved)
    #         'levels': [7, 10],             # [min_level, max_level] — Gold Mine levels 1..15, searches highest -> lowest
    #         'pause_sat': False,            # Set True to auto-pause gather Sat 11:00 -> Sun 11:00
    #     },
    #     'gold_mine_pos': (115, 456),       # Base-view Gold Mine coordinate (900x1600)
    #     'purple_mine_pos': (227, 326),     # Optional base-view Purple Crystal Mine coordinate (900x1600)
    #     'relocate_notify_target': '',      # Optional private-chat recipient to share new coords if base relocated
    #     'donate': {
    #         'enabled': True,               # Toggle alt Alliance Tech donation (/set alt donate <on|off>); gifts still claimed
    #         'rmd_count': 20,               # Max RMD donate attempts after normal donate (0 = do not donate rmd; /set alt rmd <0-100|off>)
    #         'rmd_interval': 0.8,           # Extra delay (seconds) after each RMD tap (plus ~0.4s tap settle ≈ 1.2s/tap)
    #     },
    #     'auto_shield': {
    #         'enabled': False,              # Automated weekly Base Shield activation (JST)
    #         'weekdays': [6],               # ISO Saturday (6)
    #         'time': '11:04',               # JST trigger time (pinned in logs_alt/.next_run)
    #         'pre_wait_minutes': 5,         # If launched <= 5m before 11:04, wait until trigger time
    #         'priority': [24, 12, 8],       # Shield duration priority order (hours; legacy 'duration_hours' alias also supported)
    #         'base_heart_pos': (704, 550),  # Base-view HQ tap coordinate before shield_entry.png
    #         'allow_diamond_buy': False,    # Set True to allow 购买并使用 when inventory is 0
    #         'overwrite_active': True,      # Confirm overwrite popup if a shield is already active
    #     },
    #     'vs_records': {
    #         'enabled': False,              # Automated VS Records screenshots + group chat upload
    #         'chat_name': 'VS Records',
    #         'alliance_score_max': 7_200_000,
    #         'weekly_top_rank': 30,
    #         'contribute_top_rank': 30,
    #         'contribute_score_min': 40_000,
    #         'guard_minutes': 15,           # Merge normal gather runs falling within 15m before a VS slot into the VS slot
    #         'pre_wait_minutes': 5,         # If launched <= 5m before a VS slot, wait in-game until trigger time to run VS first
    #         'mumu_shared_dir': None,       # Auto-detect MuMu shared folder if None
    #         'gallery_subdir': 'vs_records',
    #         'schedule': {
    #             'daily': {
    #                 'weekdays': [2, 3, 4, 5, 6],  # ISO Tue..Sat
    #                 'time': '12:00',
    #                 'target_day': 'previous_day',
    #                 'stages': ['daily'],
    #                 'cutoff': None,
    #                 'valid_until_next_day': '10:50',
    #             },
    #             'sat_weekly': {
    #                 'weekdays': [6],              # ISO Sat
    #                 'time': '10:50',
    #                 'stages': ['weekly', 'contribute'],
    #                 'cutoff': '10:59:45',
    #             },
    #             'sun_close': {
    #                 'weekdays': [7],              # ISO Sun
    #                 'time': '10:50',
    #                 'target_day': 'current_day',
    #                 'stages': ['daily', 'weekly', 'contribute', 'contribute_unqualified'],
    #                 'cutoff': '10:59:45',
    #             },
    #         },
    #     },
    #     'dsb_records': {
    #         'enabled': False,              # Automated Desert Storm Battlefield (DSB) roster & results OCR
    #         'guard_minutes': 15,           # Merge normal gather runs falling within 15m before a DSB slot into the DSB slot
    #         'pre_wait_minutes': 5,         # If launched <= 5m before a DSB slot, wait in-game until trigger time
    #         'max_age_days': 90,            # Retention days for old week_* folders (None = keep forever)
    #         'mail_lookback_hours': 4,      # Max hours before slot_start allowed for results mail timestamp
    #         'mail_lookahead_hours': 24,    # Max hours after slot_start allowed for results mail timestamp
    #         'signup_time_slots': {         # 1-based dropdown index in 選擇時間 (1st = Team A, 3rd = Team B)
    #             'A': 1,
    #             'B': 3,
    #         },
    #         'schedule': {
    #             'signup': {
    #                 'enabled': False,      # Set True & configure weekdays/time for periodic signup capture on alt
    #                 'weekdays': [3],       # Example: [3] = Wednesday JST (1=Mon .. 7=Sun)
    #                 'time': '20:00',       # JST
    #                 'kind': 'signup',
    #                 'teams': ['A', 'B'],
    #                 'valid_until': '23:59',
    #                 'once_per': 'week',    # 'week' or 'day'
    #             },
    #             'members': {
    #                 'weekdays': [4],       # ISO Thursday
    #                 'time': '12:00',       # JST (merges with VS daily at 12:00; runs right after VS)
    #                 'kind': 'members',
    #                 'teams': ['A', 'B'],
    #                 'valid_until_next_day': '20:20',  # Window: Thu 11:00 ~ Fri 20:20 JST
    #             },
    #             'fri_results': {
    #                 'weekdays': [5],       # ISO Friday
    #                 'time': '20:30',       # JST
    #                 'kind': 'results',
    #                 'teams': ['A'],        # Or 'team': 'A' (configurable)
    #                 'valid_until_next_day': '10:20',  # Window: Fri 20:30 ~ Sat 10:20 JST
    #             },
    #             'sat_results': {
    #                 'weekdays': [6],       # ISO Saturday
    #                 'time': '10:30',       # JST
    #                 'kind': 'results',
    #                 'teams': ['B'],        # Or 'team': 'B' (configurable)
    #                 'valid_until_next_day': '10:30',
    #             },
    #         },
    #     },
    #     # Optional alt timings & overrides:
    #     # 'launch_timeout': 90.0,
    #     # 'post_launch_delay': 3.0,
    #     # 'post_base_delay': 7.0,
    #     # 'post_mine_delay': 3.0,
    #     # 'post_gather_wait': 120.0,     # Seconds to wait after gather before OCR-scanning Xi timers
    #     # 'gather_return_buffer': 120.0, # Buffer added to min(Xi) when scheduling next cycle
    #     # 'min_schedule_delay': 300.0,   # Safety floor (seconds) for dynamic rescheduling
    #     # 'schedule_merge_minutes': 15,  # Merge launches within N minutes of the earliest queued slot
    #     # 'base_relocated_confirm_pos': (449, 888),
    # },
]
MUMU_SIMULATOR_FOLDER = 'E:\\mumu\\MuMuPlayer\\nx_main'
# Legacy alias used by capture_tool.py; derived from the first main account.
# Empty when the first main account drives MuMu over IPC instead of adb.
DEVICE_ID = next(
    (a.get('device_id', '') for a in ACCOUNTS if str(a.get('mode', 'main')).lower() != 'alt'),
    '',
)

SCREEN_WIDTH = 900
SCREEN_HEIGHT = 1600

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, 'assets')
DUMP_DIR = os.path.join(BASE_DIR, 'dumps')
LOG_DIR = os.path.join(BASE_DIR, 'logs')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
CAPTURE_DIR = os.path.join(BASE_DIR, 'captures')

os.makedirs(ASSETS_DIR, exist_ok=True)
os.makedirs(DUMP_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CAPTURE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ---- Telegram remote control ----
# Create a bot with @BotFather and paste the token here.
TELEGRAM_BOT_TOKEN = ''

# IAM: map each chat id to its access level.
#   'admin'        — full access to all game accounts
#   ['user_id', …] — restricted to the listed accounts only
# Leave empty and send any message to the bot to discover your chat id.
TELEGRAM_CHAT_ACCESS = {
    # 123456789: 'admin',
    # 987654321: ['player1'],
}

# Legacy alias — all chat ids listed here are treated as admins.
# Ignored when TELEGRAM_CHAT_ACCESS is non-empty for the same chat id.
TELEGRAM_ALLOWED_CHATS = []
