# piggy-lastwar-bot — Last War: Survival Automation Bot

Modular, multi-account automation bot for **Last War: Survival** on Windows Android Emulators (900×1600 portrait, Traditional Chinese UI), driven either over **MuMu Player 12 IPC** or **ADB**, with full **Telegram** remote control, per-chat IAM, crash supervision, and automatic recovery.

## Structure
- `main.py`: Multi-account entry point (`--start` / `-s`, startup cleanup, OCR warmup, clean driver/logger shutdown, and `/reboot` exit-code / standalone self-respawn handling).
- `supervisor.py`: Stdlib-only process supervisor (`BOT_SUPERVISED=1`) supporting Telegram `/reboot [start]` and automatic crash recovery with exponential backoff.
- `telegram_controller.py`: Async PTB v21 Telegram remote controller with per-chat IAM (`TELEGRAM_CHAT_ACCESS`), `/setuser` routing, and non-blocking `asyncio.to_thread` I/O.
- `core/`: Emulator drivers (`mumu_driver.py`, `adb_driver.py`), auto-cycle engine (`engine.py`), per-engine cancellation (`cancel.py`), and rotating file logging + SQLite activity logger + 30-day retention cleanup (`logger.py`).
- `vision/`: Template matching (`matcher.py`), lazy RapidOCR 3.x wrapper (`ocr.py`), ONNX YOLO dig detector (`detector.py`), and coordinate grid overlay (`annotate.py`).
- `tasks/`: `BaseTask` (`base_task.py`) and game workflows (`daily_tasks.py`).
- `tools/`: Capture, detection, driver, perf, and annotation utilities (`capture_tool.py`, `detect_dig.py`, `driver_test.py`, `perf_test.py`, `photo_annotator.py`).
- `assets/`: Template images for UI detection (900×1600 portrait).
- `tests/`: 269 fully mocked unit tests across 10 test modules.
- `config.example.py` → `config.py`: Local configuration template (`config.py` is gitignored).
- `ARCHITECTURE.md`: Deep-dive technical & contract reference.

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
            'levels': [10, 9, 8, 7],      # Gold Mine levels 1..10
            'monday_gather': False,       # Weekly Sun 23:00–Mon 11:00 prep + Tue 10:50–10:59 recall
            'pause_sat': True,            # Auto-pause gather Sat 11:00–Sun 11:00
        },
        'rally_preference': [
            {'name': 'DE', 'enabled': False, 'level': [30, 30],   'squads': [2, 3], 'whitelist': []},  # [min_level, max_level]
            {'name': 'DW', 'enabled': False, 'level': [210, 220], 'squads': [1],    'whitelist': []},  # [min_level, max_level]
            {'name': 'ZB', 'enabled': True,  'level': 70,         'squads': [1],    'whitelist': []},
        ],
    },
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
   - **Supervised 24/7 mode (recommended)**: runs `main.py` under `supervisor.py` with `BOT_SUPERVISED=1`, enabling clean Telegram `/reboot` (paused) and `/reboot start` (`-s`) restarts plus crash auto-recovery with exponential backoff (`--min-backoff`, `--max-backoff`, `--stable-seconds`, `--no-crash-restart`).
     ```powershell
     python supervisor.py -s
     ```
   - **Headless mode**: if `TELEGRAM_BOT_TOKEN` is empty, `main.py` starts all engines automatically without Telegram.

## Core Features
- **Single-Screenshot Priority Cycle**: Captures one frame per cycle and dispatches the highest-priority match:
  1. **`dig`** (priority #1, no failure cooldown): Fast notification tap (`sleep_time=0.3`) + 1s share-card match (`dig_excavator_share_frame.png` / `dig_drone_share_frame.png`) with Alliance Chat fallback (current page + up to 20 scroll-ups), YOLO Excavator/Drone detection, **squadless camping** (stays to collect treasure even when no squad is free), `check_and_tap` or `pre_tap` (**2.0s OCR-compensated lead + 4.0s fast human-like burst** at ~15 taps/sec — 20–30ms hold, 25–55ms gap, `jitter=8` — with zero-overhead `DIG_RESULT_SCAN_AREA` reward-popup early-stop), plus **`gift_available.png` rescue fallback** before giving up or closing result screens.
  2. **`lucky_gift`** (fast notification tap `sleep_time=0.3` + 1s `lucky_gift_share_frame.png` match with Alliance Chat fallback — current page + up to 20 scroll-ups), 3. **`rally`** (per-type stats breakdown for DE/DW/ZB; configurable per-rally `squads` — defaults `DE: [2, 3]`, `DW: [1]`, `ZB: [1]`, changeable at runtime via `/setde|setdw|setzb squads <...>`, plus **returning-squad (`返回`) dispatch** for **DE** (prefers IDLE, falls back to RETURNING configured squads) and **ZB Lv. ≤ `any_squad_max_level`** (configurable in `config.py` / `/setzb any <level>`, default `60`, `0` disables — allows any IDLE squad 1–4 with fast direct `send_out_btn.png`, or falls back to the lowest RETURNING squad on Dispatch), while strictly requiring IDLE configured squads for **DW** and **ZB > `any_squad_max_level`** — aborting safely if all eligible squads are busy; `[min, max]` level ranges for **DE** and **DW**; `/enable de|dw|zb` — or enabling via `/setde`/`/setdw`/`/setzb` while `rally` is off — enables that sub-task with saved settings, activates `rally`, disables `gather`, and recalls all gathering squads; direct `/enable rally` is disabled; `/disable rally` and `/enable gather` turn off `rally` and all `DE`/`DW`/`ZB` sub-tasks while keeping saved levels & whitelists), 4. **`congratulations`**, 5. **`help`**, 6. **`gather`** (lowest priority).
  - **Squad 1–4 Live Status & Avatar Tracking**: Navigates to World Map automatically on `/start` and `/resume`, automatically learns leader portraits on first `/start` (and on demand via `/learnsquads`), persists runtime settings across restarts (`logs/settings_<user_id>.json`), dynamically computes each squad's role label (`DW`/`ZB`/`DE`/`Gather`/`Reserve`) from configured rally & gather squads, classifies live sidebar states (`GATHERING`/`DIGGING`/`RALLYING`/`RETURNING`/`MOVING`/`BUSY` + remaining timer, with 2-miss anti-flicker guard, 15s re-check on `MOVING`/`RALLYING`/`BUSY`, and 60s re-check on `GATHERING`) via `/squads`, and renders a 4-squad preview strip.
- **Automatic Gold Gathering (`gather_preference`)**:
  - Uses Squads 2–4 (Squad 1 reserved) across configured Gold Mine levels (e.g. `10→9→8→7`) with black-zone confirmation and other-commander march-conflict cancel/retry handling.
  - **Squad 1–4 Avatar Tracking**: Automatically learns leader portraits on first `/start` (and on demand via `/learnsquads`), inspects live sidebar states via `/squads`, and sends a 4-squad preview strip.
  - **Weekly `monday_gather` Schedule**: Automatically prepares Squads 2/3/4 on **Sun 23:00–Mon 11:00** to finish after Mon 11:00 (PC local time, never interrupting non-gathering busy squads), and recalls gathering squads on **Tue 10:50–10:59** with live avatar row-shift re-location.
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
| **Lifecycle & Reboot** | `/start`, `/stop`, `/pause`, `/resume` (auto-navigates to World Map), `/kill` (abort active task), `/reboot [start]` (admin-only; restart `main.py` paused or with `-s`) |
| **Status, Diagnostics & Logs** | `/status` (state + stats + settings + screenshot), `/report` (stats + settings text), `/stats` (today 11:00–10:59 & total counters, auto-rollover at 11:00 AM), `/resetstats [today]` / `/clearstats [today]` (reset all or today only), `/screenshot` (100px grid), `/capture [prefix]`, `/ocr [text]`, `/history [n]` (1–20), `/record <id>`, `/logs [n]` (admin-only; 1–100, default 30) |
| **Tasks & Preferences** | `/tasks` (sub-task-aware `❌` when all sub-tasks are off), `/enable <dig\|help\|lucky_gift\|congratulations\|gather\|de\|dw\|zb>` (`de`/`dw`/`zb` uses saved settings, disables `gather` & recalls gathering squads; direct `/enable rally` is disabled; enabling `gather` disables `rally` & all sub-tasks), `/disable <task>` (`rally` disables all DE/DW/ZB sub-tasks; `de`/`dw`/`zb` disables individually), `/run <help\|dig\|lucky_gift\|launch\|flower\|rally\|congratulations\|gather\|learn_squads>`, `/setdig <check_and_tap\|pre_tap>`, `/setde <enabled> <min,max> \| squads <2,3>`, `/setdw <enabled> <min,max> \| squads <1>`, `/setzb <enabled> <level> \| squads <1> \| any <60>`, `/setzbwhitelist <on\|off\|add\|remove> <name>`, `/recover [off\|safe\|full]`, `/setgather [monday\|satpause\|squads\|levels] ...`, `/monday_gather [on\|off]` |
| **Squad Avatars** | `/squads` (Squad 1–4 live states + avatar strip), `/learnsquads` (re-capture portraits without dispatching) |
| **Raw Device Actions** | `/tap <x> <y>`, `/swipe <x1> <y1> <x2> <y2> [ms]`, `/back` |
| **Multi-Account & Help** | `/users`, `/setuser <user_id>`, `/help` |

## Logging, Storage & Automatic Retention
- **Rotating Bot Log (`logs/bot.log`)**: All stdout/stderr and driver logs are teed to `logs/bot.log` (`5 MB × 5` backups, ~30 MB cap) and viewable remotely via `/logs [n]`.
- **Activity Database & Captures**: Completed tasks are recorded in `logs/activity.db` (SQLite WAL, scoped by `user_id`), and reward screenshots are stored in `dig_captures/`.
- **Automatic 30-Day Retention**: On startup (`main.py`) and every 24 hours (`BotEngine`), old records in `logs/activity.db` and files older than 30 days in `dig_captures/` and `dumps/` are automatically pruned (dotfiles, subdirectories, and symlinks are preserved).

Example SQLite query:
```powershell
sqlite3 logs/activity.db "SELECT * FROM activity ORDER BY id DESC LIMIT 10;"
```

## Tests & Architecture
Run the full unit test suite (269 mocked tests — no emulator or network required):
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed threading, decision-pipeline, and cross-module contracts.
