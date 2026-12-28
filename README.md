# piggy-lastwar-bot — Last War: Survival Automation Bot

Modular, multi-account automation bot for **Last War: Survival** on Windows Android Emulators (900×1600 portrait, Traditional Chinese UI), driven either over **MuMu Player 12 IPC** or **ADB**, with full **Telegram** remote control, per-chat IAM, crash supervision, and automatic recovery.

# Pre-requisites
- [Mumu simulator](https://mumu.163.com): Must be Chinese version. Global version does not support IPC. The game should be in Traditonal Chinese version.
- Windows OS 10/11: better to have standalone graphic cards if you are in a heavily active aliance. My machine with Nvidia 4070ti collects treasures in 0.1 - 0.2s.
- Telegram: It acts as the user interface

## Abilities
- Excavator/Drone digging and treasure collecting
![Excavator digging example](docs/excavator_treasure_capture.PNG)
- Aliance help
![Aliance help stats](docs/stats_capture.PNG)
- Rally participation: DE, DW, ZB
![ZB rally example](docs/rally_zb_capture.PNG)
- Lucky gifts collecting
![Luckg gifts example](docs/luck_gift_capture.PNG)

## Structure
- `main.py`: Multi-account entry point (`--start` / `-s`, startup cleanup, OCR warmup, clean driver/logger shutdown, and `/reboot` exit-code / standalone self-respawn handling).
- `alt_main.py`: Lightweight alt-account scheduled bot (emulator index `2`, 5-hour cycle, no Telegram required).
- `supervisor.py`: Stdlib-only dual-child process supervisor (`BOT_SUPERVISED=1`) managing `main.py` (Telegram `/reboot [start]`) and `alt_main.py` concurrently with independent crash recovery backoffs.
- `reboot_lastwar_bot.ps1`: Windows PowerShell helper to cleanly stop any running `supervisor.py` / `main.py` / `alt_main.py` processes and restart `supervisor.py -s` (foreground, detached `-Background`, `-StopOnly`, or `-NoAutoStart`).
- `telegram_controller.py`: Async PTB v21 Telegram remote controller with per-chat IAM (`TELEGRAM_CHAT_ACCESS`), `/setuser` routing, and non-blocking `asyncio.to_thread` I/O.
- `core/`: Emulator drivers (`mumu_driver.py`, `adb_driver.py`), auto-cycle engine (`engine.py`), per-engine cancellation (`cancel.py`), and rotating file logging + SQLite activity logger + 30-day retention cleanup (`logger.py`).
- `vision/`: Template matching (`matcher.py`), lazy RapidOCR 3.x wrapper (`ocr.py`), ONNX YOLO dig detector (`detector.py`), and coordinate grid overlay (`annotate.py`).
- `tasks/`: `BaseTask` (`base_task.py`), game workflows (`daily_tasks.py`), and alt VS record archival/upload (`vs_records_task.py`).
- `tools/`: Capture, detection, driver, perf, and annotation utilities (`capture_tool.py`, `detect_dig.py`, `driver_test.py`, `perf_test.py`, `photo_annotator.py`).
- `assets/`: Template images for UI detection (900×1600 portrait).
- `tests/`: Fully mocked unit test suite across `tests/` (no emulator or network required).
- `config.example.py` → `config.py`: Local configuration template for both main (`'mode': 'main'`, default) and alt (`'mode': 'alt'`) accounts (`config.py` is gitignored).
- `ARCHITECTURE.md`: Deep-dive technical & contract reference.

## Architecture & Flow Diagrams

### 1. System Overview & Process Supervisor (`supervisor.py`)

```mermaid
flowchart TD
    START(["python supervisor.py [-s] [--no-alt | --alt-only]"]) --> INIT["Startup: rotate/prune logs/supervisor.log (5MBx5, 30d), clear stale .reboot_alt & .run_vs_records, prune expired .next_run"]
    INIT --> ALT_INIT{"alt supervised alongside main?"}
    ALT_INIT -->|"Yes (not --alt-only)"| ALT_DELAY["Initial alt delay: 600s (--alt-reboot-delay), coalesced in 15m merge window or 1s if pinned VS slot missed within 600s"]
    ALT_INIT -->|"No (--alt-only / --no-alt)"| LOOP
    ALT_DELAY --> LOOP["Supervision Poll Loop (0.25s, BOT_SUPERVISED=1)"]

    subgraph IPC ["IPC & Shared Files (logs_alt/)"]
        F_REBOOT[("logs_alt/.reboot_alt")]
        F_VS[("logs_alt/.run_vs_records")]
        F_NEXT[("logs_alt/.next_run (scheduled_entries + pin)")]
    end

    TG_BRIDGE["TelegramController in main.py (/reboot alt, /join_DGET, /record_vs_daily, /record_vs_weekly)"] -.->|"writes trigger"| F_REBOOT
    TG_BRIDGE -.->|"writes JSON trigger"| F_VS

    LOOP --> POLL_IPC{"Trigger file present?"}
    POLL_IPC -->|"Yes (.reboot_alt / .run_vs_records)"| IPC_ACT["Prune expired .next_run, stop alt if running, relaunch alt in 1s with one-shot args (--share-location / --join-alliance / --run-vs-records) without touching main"]
    F_REBOOT -.->|"polled"| POLL_IPC
    F_VS -.->|"polled"| POLL_IPC
    IPC_ACT --> SPAWN

    POLL_IPC -->|"No"| SPAWN["Launch any active child whose wait_remaining <= 0 (alt pops consumed slot from .next_run & sets BOT_ALT_RETRY_NUM)"]

    subgraph MAIN_CHILD ["main.py Child Lifecycle"]
        MAIN_PROC["Run main.py [-s]"]
        MAIN_PROC --> MAIN_EXIT{"main.py exit code?"}
        MAIN_EXIT -->|"0 (clean stop)"| MAIN_STOP["Mark main inactive"]
        MAIN_EXIT -->|"42 (paused) / 43 (-s)"| MAIN_REBOOT["Relaunch main in 1s (if alt supervised: stop alt & 600s delayed relaunch with pin-aware merge / 600s missed-pin grace)"]
        MAIN_EXIT -->|"Other non-zero (crash)"| MAIN_CRASH{"--no-crash-restart?"}
        MAIN_CRASH -->|"Yes"| MAIN_STOP
        MAIN_CRASH -->|"No"| MAIN_BACKOFF["Restart main preserving -s mode with exponential backoff (5s..60s, reset after 60s uptime)"]
    end

    subgraph ALT_CHILD ["alt_main.py Child Lifecycle"]
        ALT_PROC["Run alt_main.py [one-shot args]"]
        ALT_PROC --> ALT_EXIT{"alt_main.py exit code?"}
        ALT_EXIT -->|"0 (clean stop)"| ALT_STOP["Mark alt inactive"]
        ALT_EXIT -->|"44 (EXIT_ALT_RESCHEDULE)"| ALT_RESCHED["Reset retry_count, peek .next_run (15m merge, anti-skip pin=True), schedule next launch"]
        ALT_EXIT -->|"45 (EXIT_ALT_ERROR_RETRY)"| ALT_RETRY{"error_retry_count < 1?"}
        ALT_EXIT -->|"Other non-zero (crash)"| ALT_CRASH["Run alt_main.py --crash-report (30s timeout)"]
        ALT_CRASH --> ALT_NCR{"--no-crash-restart?"}
        ALT_NCR -->|"Yes"| ALT_STOP
        ALT_NCR -->|"No"| ALT_RETRY
        ALT_RETRY -->|"Yes"| ALT_DO_RETRY["Retry in 5s (BOT_ALT_RETRY_NUM=1, keeps VS args unless Sat/Sun >= 11:00 JST for pre-11 slots)"]
        ALT_RETRY -->|"No (retry exhausted)"| ALT_FALLBACK["Reset retry_count, fall back to .next_run or config interval_hours"]
    end

    SPAWN --> MAIN_PROC
    SPAWN --> ALT_PROC

    ALT_RESCHED -.->|"reads"| F_NEXT
    ALT_FALLBACK -.->|"reads"| F_NEXT
    MAIN_REBOOT -.->|"records reboot slot"| F_NEXT

    MAIN_STOP --> CHECK_DONE{"Any active child left?"}
    ALT_STOP --> CHECK_DONE
    MAIN_REBOOT --> LOOP
    MAIN_BACKOFF --> LOOP
    ALT_RESCHED --> LOOP
    ALT_DO_RETRY --> LOOP
    ALT_FALLBACK --> LOOP
    CHECK_DONE -->|"Yes"| LOOP
    CHECK_DONE -->|"No"| SUP_EXIT(["Supervisor exits"])

    SIGINT(["Ctrl+C / KeyboardInterrupt"]) --> TERM["Wait 10s -> terminate() 5s -> kill() 2s on all running children"] --> SUP_EXIT
```

### 2. Main Bot (`main.py` & `core/engine.py`)

```mermaid
flowchart TD
    M_START(["python main.py [-s]"]) --> M_INIT["setup_file_logging (logs/bot.log 5MBx5) + 30d cleanup (dig_captures, dumps, logs/activity.db)"]
    M_INIT --> M_ACCTS["filter_main_accounts (omits mode='alt') -> build_driver (MuMu12IPC / AdbDriver) -> BotEngine init + single OCR warmup"]
    M_ACCTS --> M_CFG["BotEngine._load_saved_settings (logs/settings_uid.json): field-level config_baseline diff, cycle_interval, ZB any_squad_lead_levels backfill"]
    M_CFG --> M_MODE{"TELEGRAM_BOT_TOKEN set?"}
    M_MODE -->|"Yes"| M_TG["Start BotEngine threads (STOPPED) + wire Telegram notifiers -> TelegramController.run() (PTB v21, IAM, /setuser; -s auto-calls start_loop once)"]
    M_MODE -->|"No (headless)"| M_HEAD["Start BotEngine threads + immediate start_loop()"]

    subgraph ENGINE_LOOP ["Per-Account BotEngine._loop() Thread"]
        L_WAIT{"stop_event or pause_event set?"}
        L_WAIT -->|"Yes"| L_IDLE["Drain command_queue (/run, recall_gathering, /learnsquads) + sleep 0.5s"] --> L_WAIT
        L_WAIT -->|"No"| L_DRAIN["Drain command_queue -> _game_cycle() (per-engine kill_event, 5-error circuit breaker)"]
        L_DRAIN --> C_GUARD["Guard: _logout_locked? -> 24h retention cleanup -> driver.screenshot() (None: off stops at 5, safe/full reconnects 5s..60s)"]
        C_GUARD --> C_L1{"Logout Layer 1 (logout_notification.png)?"}
        C_L1 -->|"Yes"| C_LOGOUT["Hard-stop & lock (_logout_locked=True) + Telegram alert/photo (fresh /start taps OK once)"] --> L_WAIT
        C_L1 -->|"No"| C_LAUNCH["GameLaunchTask (allow_launch = is_fresh_start or recover=full)"]
        C_LAUNCH --> C_READY{"Game ready (world_btn / base_btn)?"}

        C_READY -->|"Yes"| C_PREP["World Map nav (/start or /resume), deferred gather recall, _update_squad_state (sq1-sq4 avatars + 2-miss guard + throttled OCR), one-time /start LearnSquadsTask + preview"]
        C_PREP --> C_DAILY_DW["_run_daily_dw_check: enforce DE/DS daily caps; 11:00 auto-DW -> 1 join or 11:30 auto-DE -> target (40) or 12:30 restore gather"]
        C_DAILY_DW --> C_DETECT["Priority CYCLE_DETECTORS (first match wins, 1 action/cycle): 1. dig (YOLO, check_and_tap/pre_tap, squadless camp) -> 2. lucky_gift -> 3. rally (DE/DS idle/ret, DW idle, ZB per-lead/global any-squad) -> 4. congratulations -> 5. help"]
        C_DETECT --> C_HIT{"Detector matched?"}
        C_HIT -->|"Yes"| C_REC["Record Stats (Today 11:00-10:59 + Total), write logs/activity.db, push Telegram capture/notify, reset frozen watchdog"] --> C_SLEEP
        C_HIT -->|"No"| C_DONATE["Daily 05:00 Alliance Tech Donate (_run_daily_donate_check; returns early if acted)"]
        C_DONATE --> C_GATHER["If master 'gather' enabled: monday_gather (Sun 23:00-Mon 11:00 prep / Tue 10:50 recall) -> daily_recall (10:55-11:29; Mon post-11:00 if monday_gather) -> pause_sat (Sat 11:00-Sun 11:00) -> GatherGoldTask"]
        C_GATHER --> C_FROZEN["Idle check: ExitStuckStateTask -> Frozen Watchdog (10m) -> chat-bar liveness probe -> Layer-2 logout -> Maintenance OCR -> _handle_maintenance_retry (Confirm + 2m wait; full retries restart_app every 10m)"]
        C_FROZEN --> C_SLEEP["Interruptible _sleep(cycle_interval)"] --> L_WAIT

        C_READY -->|"No"| C_NOTREADY["safe launcher stop -> Logout Layer 2 OCR -> Black-Frame Watchdog (3 frames) -> ExitStuckStateTask"]
        C_NOTREADY --> C_STUCK["Stuck escalation (_handle_stuck_recovery): off=stop; safe/full: 3s wait -> 3x press_back (with Layer-2 logout); full: maintenance check -> restart_app (max 3/hr) + 90s boot poll"] --> C_SLEEP
    end

    M_TG --> L_WAIT
    M_HEAD --> L_WAIT
    M_TG -->|"Ctrl+C or /reboot [start]"| M_SHUT["_shutdown: set exit_event & kill_event, join threads (5s), close loggers & drivers"]
    M_HEAD -->|"Ctrl+C"| M_SHUT
    M_SHUT --> M_EXIT{"exit_code in (42, 43)?"}
    M_EXIT -->|"Yes & BOT_SUPERVISED=1"| M_RET(["Return 42 / 43 to supervisor.py"])
    M_EXIT -->|"Yes & standalone"| M_SELF["_spawn_self_reboot() -> exit 0"]
    M_EXIT -->|"No"| M_END(["Exit 0 / 1"])
```

### 3. Alt Account Bot (`alt_main.py`)

```mermaid
flowchart TD
    A_START(["python alt_main.py [--share-location] [--join-alliance X] [--run-vs-records slot] [--vs-target-day] [--vs-test] [--crash-report]"]) --> A_ACCTS["get_alt_accounts (mode='alt'; exit 0 if none) -> setup isolated logs_alt/, dumps_alt/, vs_records/ & logs_alt/alt_bot.log"]
    A_ACCTS --> A_CR{"--crash-report?"}
    A_CR -->|"Yes"| A_CR_RUN["Capture screenshot -> close_app -> send Telegram crash text/photo -> exit 0"]
    A_CR -->|"No"| A_INIT["30d _cleanup_alt_storage -> build_alt_driver (MuMu idx 2 / ADB) + ActivityLogger (logs_alt/activity.db) -> install SIGINT/SIGTERM -> run_loop()"]

    subgraph ALT_CYCLE ["Per-Cycle Execution: run_cycle() (wrapped in try / finally)"]
        A_PRE["Pre-launch: resolve_due_vs_slot -> if VS due or pending uploads, driver.clear_gallery_dir()"]
        A_PRE --> A_SCR["driver.screenshot() (1x reconnect fallback) -> Logout check (logout_notification.png)"]
        A_SCR -->|"None / logout (skip)"| A_FIN
        A_SCR -->|"OK"| A_LAUNCH["_launch_and_wait_ready (GameLaunchTask + launch_app fallback; base_relocated_popup counts as ready) + 3s settle"]
        A_LAUNCH -->|"Timeout (error)"| A_FIN
        A_LAUNCH -->|"Ready / Maintenance"| A_MAINT{"Maintenance OCR detected (launch or post-launch)?"}
        A_MAINT -->|"Yes"| A_MREC["_try_recover_from_maintenance: tap Confirm + wait 120s"]
        A_MREC --> A_MOK{"Game ready?"}
        A_MOK -->|"No"| A_MDEF["Mark summary maintenance=True (defer 30m) & break"]
        A_MOK -->|"Yes"| A_RELOC
        A_MAINT -->|"No"| A_RELOC["Base relocated popup -> confirm & share location via private chat (or forced --share-location)"]
        A_RELOC --> A_JOIN["Optional --join-alliance: open Alliance menu, OCR search/scroll & apply"]
        A_JOIN --> A_VS["VS Records (VSRecordsTask): if due (with interruptible pre_wait) or pending uploads -> capture Daily/Weekly/Contribute (10:59:45 JST cutoff) -> push_images_to_gallery -> send to VS Records chat (logs_alt/vs_records_state.json)"]
        A_VS --> A_GCHK{"Gather skipped (no squads / pause_sat / 15m VS guard)?"}
        A_GCHK -->|"Yes"| A_CB_ONLY["If < 4 squads busy: _attack_crystal_boss()"]
        A_GCHK -->|"No"| A_WMAP["Ensure World Map -> pre-scan sidebar Xi timers -> if < 4 squads busy: _attack_crystal_boss()"]
        A_WMAP --> A_GATH["If not all configured squads active: GatherGoldTask loop (all idle squads, saves logs_alt/squad_uid_sid.png) -> post_gather_wait (120s if dispatched) -> OCR sidebar Xi timers"]
        A_CB_ONLY --> A_BASE
        A_GATH --> A_BASE["Base view (base_btn.png + 7s) -> tap gold_mine_pos (+ optional purple_mine_pos)"]
        A_BASE --> A_ALLI["_run_alliance_tech_and_gifts: recommended normal + up to 20x rmd donations, claim normal & advanced gifts"]
        A_ALLI --> A_HELP["Return to Base/World -> _tap_help_btn_if_present()"]
        A_MDEF --> A_FIN
        A_HELP --> A_FIN["finally: capture error screenshot (on error) -> driver.close_app(game_package)"]
    end

    A_INIT --> A_PRE
    A_FIN --> A_POST["Record logs_alt/alt_stats.json (read by /stats alt) -> compute merged schedule (Gather / Cycle / Maintenance + pinned VS slots, 15m window)"]
    A_POST --> A_REP["Outbound Telegram HTTP POST sendMessage (+ sendPhoto on error, zero polling conflict with main.py)"]
    A_REP --> A_SUP{"BOT_SUPERVISED == '1'?"}
    A_SUP -->|"Yes"| A_WR["Update logs_alt/.next_run -> exit 45 (error retry) or exit 44 (reschedule)"]
    A_SUP -->|"No (standalone)"| A_SLP["Interruptible sleep until next cycle (with 24h storage cleanup) -> repeat until SIGINT/SIGTERM (exit 0)"]
    A_SLP --> A_PRE
```

## Drivers & Account Configuration
Copy `config.example.py` to `config.py` and configure one entry per emulator instance in `ACCOUNTS`:

- **`'mumu'`** (recommended) — talks directly to `external_renderer_ipc.dll` + `MuMuManager.exe` (~8 ms/frame vs ~700 ms over ADB). Set `simulator_index` (0-based) and top-level `MUMU_SIMULATOR_FOLDER`. Smoke-test standalone with `python -m core.mumu_driver`.
- **`'adb'`** (default) — connects to `device_id` (e.g. `172.29.160.1:5555`, WSL2-friendly).

```python
ACCOUNTS = [
    {
        'user_id': 'player1',
        'driver': 'mumu',            # 'mumu' or 'adb'
        'simulator_index': 0,        # MuMu index (or 'device_id' for adb)
        # Omit 'enabled_tasks' to enable all cycle tasks:
        # ['dig', 'lucky_gift', 'rally', 'congratulations', 'help', 'gather']
        'dig_strategy': 'check_and_tap',  # 'check_and_tap' or 'pre_tap'
        'recover': 'safe',                # 'off', 'safe', or 'full'
        'game_package': 'com.fun.lastwar.gp',
        'gather_preference': {
            'squads': [2, 3],             # Squads 2..4 (Squad 1 reserved)
            'levels': [7, 10],            # [min_level, max_level] — Gold Mine levels 1..15, searches highest -> lowest
            'monday_gather': False,       # Weekly Sun 23:00–Mon 11:00 prep + Tue 10:50–10:59 recall
            'pause_sat': True,            # Auto-pause gather Sat 11:00–Sun 11:00
            'daily_recall': True,         # Daily 10:55 recall all gathering squads (Mon with monday_gather recalls after 11:00)
        },
        'rally_preference': [
            {'name': 'DE', 'enabled': False, 'level': [30, 30],   'squads': [2, 3], 'daily_auto': True, 'daily_target': 40, 'whitelist': []},  # [min_level, max_level]
            {'name': 'DW', 'enabled': False, 'level': [210, 220], 'squads': [1],    'daily_auto': True, 'whitelist': []},  # [min_level, max_level]
            {'name': 'ZB', 'enabled': True,  'level': 70,         'squads': [1],    'whitelist': []},
        ],
    },
    # {
    #     'user_id': 'alt1',
    #     'mode': 'alt',                 # Handled by alt_main.py (ignored by main.py)
    #     'driver': 'mumu',
    #     'simulator_index': 2,
    #     'game_package': 'com.fun.lastwar.gp',
    #     'interval_hours': 5,
    #     'gather_preference': {'squads': [2, 3], 'levels': [7, 10], 'pause_sat': False},
    #     'gold_mine_pos': (115, 456),   # Direct tap coordinate for Base gold mine
    #     'relocate_notify_target': 'Olivia小明',  # Optional private-chat target for base relocation share
    #     'vs_records': {
    #         'enabled': True, 'chat_name': 'VS Records',
    #         'alliance_score_max': 7_200_000, 'weekly_top_rank': 30, 'contribute_top_rank': 30,
    #         'guard_minutes': 15, 'pre_wait_minutes': 5,
    #         'mumu_shared_dir': None, 'gallery_subdir': 'vs_records',
    #     },
    # },
]

MUMU_SIMULATOR_FOLDER = 'E:\\mumu\\MuMuPlayer\\nx_main'
TELEGRAM_BOT_TOKEN = ''  # From @BotFather; leave empty for headless auto-start
TELEGRAM_CHAT_ACCESS = {
    # 123456789: 'admin',        # full access to all accounts
    # 987654321: ['player1'],    # restricted to specific account(s)
}
```

## Quickstart & Running Modes
1. Copy `config.example.py` to `config.py` and edit your emulator/Telegram settings.
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Launch the bot using the mode that fits your setup:
   - **Paused startup (default)**: waits in `STOPPED` state until `/start` is sent in Telegram.
     ```powershell
     python main.py
     ```
   - **Auto-start (`--start` / `-s`)**: automatically calls `start_loop()` on all initialized accounts once Telegram polling is ready.
     ```powershell
     python main.py -s
     ```
   - **Supervised 24/7 mode (recommended)**: runs `main.py` (and `alt_main.py` concurrently whenever `alt_main.py` exists and `config.py` contains at least one `'mode': 'alt'` entry in `ACCOUNTS`) under `supervisor.py` with `BOT_SUPERVISED=1`. When starting alongside `main.py` (or on `/reboot` / `/reboot start`), `alt_main.py` is delayed `600s` (10 min) after `main.py` starts (configurable via `--alt-reboot-delay`, bypassed by `--alt-only` or `/reboot alt`), while `/reboot alt` restarts `alt_main.py --share-location` immediately via `logs_alt/.reboot_alt` (sharing base coordinates on its first cycle even if the base was not relocated) without touching `main.py`, and both children recover from crashes with independent exponential backoffs (`--min-backoff`, `--max-backoff`, `--stable-seconds`, `--no-crash-restart`, `--no-alt`, `--alt-only`, `--alt-reboot-delay`).
     ```powershell
     python supervisor.py -s
     ```
     Use `--no-alt` to supervise only `main.py`, or `--alt-only` to supervise only `alt_main.py`.
   - **Windows PowerShell one-command restart (`reboot_lastwar_bot.ps1`)**: cleanly stops any existing `supervisor.py` / `main.py` / `alt_main.py` processes across sessions/terminals and restarts `.\venv\Scripts\python.exe supervisor.py -s`:
     ```powershell
     .\reboot_lastwar_bot.ps1              # Stop old processes & run in foreground (Ctrl+C to stop)
     .\reboot_lastwar_bot.ps1 -Background  # Stop old processes & launch in a detached minimized window (alias: -Bg)
     .\reboot_lastwar_bot.ps1 -StopOnly    # Stop all running bot processes without restarting
     .\reboot_lastwar_bot.ps1 -NoAutoStart # Restart supervisor.py without -s (paused startup)
     ```
     In Antigravity, you can also invoke the project slash command `/reboot_lastwar_bot` (defined in `.agents/skills/reboot_lastwar_bot/SKILL.md`).
   - **Headless mode**: if `TELEGRAM_BOT_TOKEN` is empty, `main.py` starts all engines automatically without Telegram.

## Alt Account Bot (`alt_main.py`)
`alt_main.py` runs a minimal scheduled loop for alt accounts configured in `config.py` (`'mode': 'alt'`, ignored by `main.py`), without Telegram polling (outbound cycle reports only) and with runtime storage completely isolated from `main.py`:

1. In `config.py` (copied from `config.example.py`), add an entry in `ACCOUNTS` with `'mode': 'alt'`, `'user_id'`, `'driver'` (`'mumu'` or `'adb'`), `'simulator_index': 2` (or `'device_id'` for ADB), `'game_package': 'com.fun.lastwar.gp'`, `'interval_hours': 5`, `'gather_preference': {'squads': [2, 3], 'levels': [10, 9, 8, 7], 'pause_sat': False}`, `'gold_mine_pos': (115, 456)`, optionally `'relocate_notify_target': 'Olivia小明'`, and optional `'vs_records'` (`enabled`, `chat_name` default `'VS Records'`, `alliance_score_max` `7_200_000`, `weekly_top_rank` `30`, `contribute_top_rank` `30`, `guard_minutes` `15`, `pre_wait_minutes` `5`, `mumu_shared_dir` `None`, `gallery_subdir` `'vs_records'`, and `schedule` for `daily`, `sat_weekly`, and `sun_close`) (plus optional `'launch_timeout'`, `'post_launch_delay'`, `'post_gather_wait'`, `'gather_return_buffer'`, `'min_schedule_delay'`, `'post_base_delay'`, `'post_mine_delay'`, `'base_relocated_confirm_pos'`).
2. Launch standalone with `python alt_main.py` (or `python alt_main.py --run-vs-records [slot_name]` where `slot_name` is `auto`, `daily`, `sat_weekly`, or `sun_close` to run VS Records directly), or automatically alongside `main.py` via `python supervisor.py -s`.

- **Schedule & Lifecycle**: Runs one cycle immediately on startup. After gathering (when not skipped by Saturday pause), waits `post_gather_wait` (`120s`), scans the World Map left squad sidebar via OCR (`OCREngine.shared()`) for active squad remaining times `Xi` (ignoring `< 60s`), and schedules the next cycle in `min(configInterval, max(min_schedule_delay, min(Xi) + gather_return_buffer))` (default `min(interval_hours * 3600, max(300s, min(Xi) + 120s))`, falling back to `interval_hours` when no active timers are found). Under `supervisor.py` (`BOT_SUPERVISED=1`), `alt_main.py` writes `logs_alt/.next_run` (`scheduled_runs` plus optional `scheduled_entries`: `[{"ts": <epoch>, "reason": <str>, "pin": <bool>}]`, `merge_gap_seconds = 900.0`) and exits with `EXIT_ALT_RESCHEDULE = 44` so the supervisor releases the process and relaunches it on schedule (non-crash, honored even with `--no-crash-restart`, cancelled immediately by `/reboot alt`); standalone runs sleep in-process. `supervisor.py` merges unpinned slots within a 15-minute (`900s`) window, but **never merges forward past or skips a `pin: true` entry** (used for fixed VS Records windows: `daily` Tue–Sat `12:00` JST capturing `previous_day` valid until next day `10:50`, `sat_weekly` Sat `10:50` JST capturing `['weekly', 'contribute']` with `10:59:45` cutoff, and `sun_close` Sun `10:50` JST capturing `['daily', 'weekly', 'contribute']` for `current_day` with `10:59:45` cutoff). `Ctrl+C` / `SIGTERM` exits with code `0`; exits `0` immediately if no `'mode': 'alt'` accounts are configured; fatal init errors exit `1`; per-cycle errors are logged without crashing.
- **Per-Cycle Flow & VS Records (`tasks/vs_records_task.py`)** (wrapped in `try/finally` so the game app is always closed):
  pre-launch `MuMu12IPC.clear_gallery_dir()` (when a VS slot is active/within `pre_wait_minutes = 5` or has unsent images) → `launch game` (`GameLaunchTask`, default `launch_timeout = 90.0`; also treats `assets/base_relocated_popup.png` as ready) → settle (`post_launch_delay = 3.0`) → optional **base-relocated handler** (if `assets/base_relocated_popup.png` appears: tap `'base_relocated_confirm_pos'` default `(449, 888)` → dismiss secondary `我知道了` dialog if present → if `'relocate_notify_target'` is set: open chat → OCR `私聊` tab → OCR target name → tap `assets/chat_plus_btn.png` → `assets/chat_share_location_btn.png` → `assets/chat_send_confirm_btn.png` → return to World Map) → optional **VS Records (`VSRecordsTask`)** (runs after `--join-alliance` and before Crystal Boss / `GatherGoldTask`, performing an interruptible `pre_wait_minutes` wait if early: captures Daily VS (`assets/vs_entry_league.png` / fallback `assets/vs_entry_normal.png` → `assets/vs_rank_entry.png`, `assets/vs_my_alliance_checked.png`, alliance scores `< 7,200,000`), Sat/Sun Weekly Ranking (`<= 30`), and Alliance Contribution (`<= 30`) into gitignored `vs_records/week_<monday_date>/`, respecting the `10:59:45` cutoff cleanly without failing, then pushes unsent screenshots to Android Gallery via `MuMu12IPC.push_images_to_gallery()` and sends them single-select + text summary to private chat `chat_name` via `assets/chat_album_btn.png`, `assets/chat_send_confirm_btn.png`, `assets/chat_input_box.png`, `MuMu12IPC.input_text()`, and `assets/send_msg_btn.png`, checkpointed in `logs_alt/vs_records_state.json`) → `gather` (`GatherGoldTask` with `gather_preference`, dispatching all idle configured squads and saving learned leader avatars into `logs_alt/squad_<user_id>_<sid>.png`) → wait `post_gather_wait` (`120s`) & OCR sidebar `Xi` timers → tap `assets/base_btn.png` (`post_base_delay = 5.0`) → directly tap configured `'gold_mine_pos'` coordinate (`post_mine_delay = 3.0`) → `close game` (`driver.close_app()`) → **outbound Telegram cycle report** (`VS Records: ...` line before `Crystal Boss`, `Xi` timers, and `Schedule: ...` without `(JST)` or `Next Run`; stdlib `urllib.request` POST to Bot API `sendMessage` with `TELEGRAM_BOT_TOKEN` — no polling, zero conflict with `main.py`, delivered to `'admin'` and per-account `user_id` chats in `TELEGRAM_CHAT_ACCESS` / `TELEGRAM_ALLOWED_CHATS`, skipped on `TaskKilled`) → exit `44` (`logs_alt/.next_run`) when supervised or sleep in-process.
- **Full Isolation**: Shares only read-only emulator/display globals (`MUMU_SIMULATOR_FOLDER`, `SCREEN_WIDTH`, `SCREEN_HEIGHT`, `ASSETS_DIR`, `BASE_DIR`) from `config.py`, while isolating all runtime files in `logs_alt/` (`alt_bot.log`, `activity.db`, `squad_<user_id>_<sid>.png`, `vs_records_state.json`, `.next_run`, `.reboot_alt`, `.run_vs_records`), `dumps_alt/` (`dumps_alt/captures/`), and `vs_records/` (gitignored).

## Core Features
- **Single-Screenshot Priority Cycle**: Captures one frame per cycle and dispatches the highest-priority match:
  1. **`dig`** (priority #1, no failure cooldown): Fast notification tap (`sleep_time=0.3`) + 1s share-card match (`dig_excavator_share_frame.png` / `dig_drone_share_frame.png`) with Alliance Chat fallback (current page + up to 20 scroll-ups), YOLO Excavator/Drone detection, **squadless camping** (stays to collect treasure even when no squad is free), `check_and_tap` or `pre_tap` (**2.0s OCR-compensated lead + 4.0s fast human-like burst** at ~15 taps/sec — 20–30ms hold, 25–55ms gap, `jitter=8` — with zero-overhead `DIG_RESULT_SCAN_AREA` reward-popup early-stop), plus **`gift_available.png` rescue fallback** before giving up or closing result screens.
  2. **`lucky_gift`** (fast notification tap `sleep_time=0.3` + 1s `lucky_gift_share_frame.png` match with Alliance Chat fallback — current page + up to 20 scroll-ups), 3. **`rally`** (per-type stats breakdown for DE/DW/ZB; configurable per-rally `squads` — defaults `DE: [2, 3]`, `DW: [1]`, `ZB: [1]`, changeable at runtime via `/setde|setdw|setzb squads <...>`, plus **returning-squad (`返回`) dispatch** for **DE** (prefers IDLE, falls back to RETURNING configured squads) and **ZB Lv. ≤ `any_squad_max_level`** (configurable in `config.py` / `/setzb any <level>`, default `60`, `0` disables — allows any IDLE squad 1–4 with fast direct `send_out_btn.png`, or falls back to the lowest RETURNING squad on Dispatch), while strictly requiring IDLE configured squads for **DW** and **ZB > `any_squad_max_level`** — aborting safely if all eligible squads are busy; `[min, max]` level ranges for **DE** and **DW**; `/enable de|dw|zb` — or enabling via `/setde`/`/setdw`/`/setzb` while `rally` is off — enables that sub-task with saved settings, activates `rally`, disables `gather`, and recalls all gathering squads; direct `/enable rally` is disabled; `/disable rally` and `/enable gather` turn off `rally` and all `DE`/`DW`/`ZB` sub-tasks while keeping saved levels & whitelists), 4. **`congratulations`**, 5. **`help`**, 6. **`gather`** (lowest priority).
  - **Squad 1–4 Live Status & Avatar Tracking**: Navigates to World Map automatically on `/start` and `/resume`, automatically learns leader portraits on first `/start` (and on demand via `/learnsquads`), persists runtime settings across restarts (`logs/settings_<user_id>.json`), dynamically computes each squad's role label (`DW`/`ZB`/`DE`/`Gather`/`Reserve`) from configured rally & gather squads, classifies live sidebar states (`GATHERING`/`DIGGING`/`RALLYING`/`RETURNING`/`MOVING`/`BUSY` + remaining timer, with 2-miss anti-flicker guard, 15s re-check on `MOVING`/`RALLYING`/`BUSY`, and 60s re-check on `GATHERING`) via `/squads`, and renders a 4-squad preview strip.
- **Automatic Gold Gathering (`gather_preference`)**:
  - Uses Squads 2–4 (Squad 1 reserved) across configured Gold Mine levels (e.g. `10→9→8→7`) with black-zone confirmation and other-commander march-conflict cancel/retry handling.
  - **Squad 1–4 Avatar Tracking**: Automatically learns leader portraits on first `/start` (and on demand via `/learnsquads`), inspects live sidebar states via `/squads`, and sends a 4-squad preview strip.
  - **Weekly `monday_gather` Schedule**: Automatically prepares Squads 2/3/4 on **Sun 23:00–Mon 11:00** to finish after Mon 11:00 (PC local time, never interrupting non-gathering busy squads), and recalls gathering squads on **Tue 10:50–10:59** with live avatar row-shift re-location.
  - **Daily 10:55 Gather Recall (`daily_recall`)**: Recalls all gathering squads at **10:55** every day and pauses auto-gathering until **11:30** or manual `/enable gather`. When `monday_gather` is enabled, Mondays skip pre-11:00 recall and instead recall all gathering squads **after 11:00** once Monday Gather Phase 1 ends.
  - **Daily 11:00 Auto-DW → Auto-DE Pipeline & Daily DE Limit (`daily_auto` / `daily_target`)**: Automatically enables `DW` with its saved settings at **11:00** (on Mondays with `monday_gather` on, waits until post-11:00 recall finishes and **all squads are IDLE**); after **1 DW join** or at **11:30**, disables `DW` and enables `DE` with its saved settings until today's (11:00–10:59) DE total reaches `daily_target` (default `40`) or **12:30**, then disables `DE` and resumes normal `gather`. The same daily DE cap (`today_rally_de_count >= daily_target`) also applies whenever `DE` is enabled manually at any time of day — automatically closing `DE` and switching to `gather` once the cap is reached.
  - **Saturday Kill Event Pause (`pause_sat`)**: Automatically pauses regular gathering **Sat 11:00–Sun 11:00** (while keeping alerts/other tasks active).
- **Auto-Recovery & Logout Safety (`/recover off|safe|full`)**:
  - **`safe`** (default): `driver.reconnect()` with exponential backoff + escalating `press_back()`, **never** relaunches the app so another logged-in phone is never kicked.
  - **`full`**: Also permits up to 3 app restarts/hour when stuck or frozen.
  - **Black-Frame & Frozen-Screen Watchdog**: Detects black frames (3 consecutive) and frozen screens (20-minute thumbnail diff).
  - **Double-Guard Logout Lock**: Template match + OCR keyword check (`logout_notification.png` + multilingual keywords) before launch, recovery, back-press, and restart — hard-stops the loop until manual `/start`.

## Telegram Remote Control
1. Create a bot with [@BotFather](https://t.me/BotFather) and set `TELEGRAM_BOT_TOKEN` in `config.py`.
2. Start the bot and send any message to learn your chat ID, then add it to `TELEGRAM_CHAT_ACCESS` in `config.py` and restart.

| Category | Commands |
| :--- | :--- |
| **Lifecycle & Reboot** | `/start`, `/stop`, `/pause`, `/resume` (auto-navigates to World Map), `/kill` (abort active task), `/reboot [start\|alt]` (admin-only; restart `main.py` paused/`-s` + schedule `alt_main.py` 10 min later, or `alt` to launch `alt_main.py --share-location` immediately via `logs_alt/.reboot_alt` without touching `main.py`), `/record_vs_daily [today] [test]`, `/record_vs_weekly [test]` (admin-only, requires `supervisor.py`; writes `logs_alt/.run_vs_records` to launch `alt_main.py --run-vs-records <daily\|sat_weekly>` without touching `main.py`, preserving future `.next_run` slots; pass `today` / `current` to capture the current game day, and `test` to pass `--vs-test` so scheduled completion/state are unaffected and reports/logs carry `[TEST]`) |
| **Status, Diagnostics & Logs** | `/status` (state + stats + settings + screenshot), `/report` (stats + settings text), `/stats` (today 11:00–10:59 & total counters, auto-rollover at 11:00 AM), `/resetstats [today]` / `/clearstats [today]` (reset all or today only), `/screenshot` (100px grid), `/capture [prefix]`, `/ocr [text]`, `/history [n]` (1–20), `/record <id>`, `/logs [n]` (admin-only; 1–100, default 30) |
| **Tasks & Preferences** | `/tasks` (sub-task-aware `❌` when all sub-tasks are off), `/enable <dig\|help\|lucky_gift\|congratulations\|gather\|de\|dw\|zb>` (`de`/`dw`/`zb` uses saved settings, disables `gather` & recalls gathering squads; direct `/enable rally` is disabled; enabling `gather` disables `rally` & all sub-tasks), `/disable <task>` (`rally` disables all DE/DW/ZB sub-tasks; `de`/`dw`/`zb` disables individually), `/run <help\|dig\|lucky_gift\|launch\|flower\|rally\|congratulations\|gather\|learn_squads>`, `/setdig <check_and_tap\|pre_tap>`, `/setde [daily <on\|off\|40> \| squads <2,3> \| <enabled> <min,max>]`, `/setdw [daily <on\|off> \| squads <1> \| <enabled> <min,max>]`, `/setzb <enabled> <level> \| squads <1> \| any <60>`, `/setzbwhitelist <on\|off\|add\|remove> <name>`, `/recover [off\|safe\|full]`, `/setgather [monday\|satpause\|dailyrecall\|squads\|levels] ...`, `/monday_gather [on\|off]` |
| **Squad Avatars** | `/squads` (Squad 1–4 live states + avatar strip), `/learnsquads` (re-capture portraits without dispatching) |
| **Raw Device Actions** | `/tap <x> <y>`, `/swipe <x1> <y1> <x2> <y2> [ms]`, `/back` |
| **Multi-Account & Help** | `/users`, `/setuser <user_id>`, `/help` |

## Logging, Storage & Automatic Retention
- **Rotating Bot Logs (`logs/bot.log`, `logs_alt/alt_bot.log`)**: Main bot stdout/stderr and driver logs tee to `logs/bot.log` (`5 MB × 5` backups, ~30 MB cap) and are viewable remotely via `/logs [n]`. The alt bot tees separately to `logs_alt/alt_bot.log`.
- **Activity Databases & Captures**: Main bot tasks are recorded in `logs/activity.db` (SQLite WAL, scoped by `user_id`), with reward screenshots in `dig_captures/` and dumps in `dumps/`. The alt bot uses separate `logs_alt/activity.db`, `logs_alt/squad_<user_id>_<sid>.png`, `logs_alt/vs_records_state.json`, `dumps_alt/` (`dumps_alt/captures/`), and `vs_records/` (gitignored).
- **Automatic 30-Day Retention**: On startup (`main.py`) and every 24 hours (`BotEngine`), old records in `logs/activity.db` and files older than 30 days in `dig_captures/` and `dumps/` are automatically pruned (dotfiles, subdirectories, and symlinks are preserved).

Example SQLite query:
```powershell
sqlite3 logs/activity.db "SELECT * FROM activity ORDER BY id DESC LIMIT 10;"
```

## Tests & Architecture
Run the full unit test suite (fully mocked — no emulator or network required):
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed threading, decision-pipeline, and cross-module contracts.
