# `piggy-lastwar-bot` Architecture Guide

Agent-oriented technical reference for the **Last War: Survival** automation bot (`piggy-lastwar-bot`). Reflects the codebase post-Phase 1 & Phase 2 reliability upgrades (`/recover`, double-guard logout lock, rotating file logs + `/logs`, black/frozen screen watchdog, per-engine `kill_event`, squadless `DigTask` camping, `try/finally` `return_to_home()` unwinding) plus unified `gather_preference` gold gathering (`GatherGoldTask`, `LearnSquadsTask`), weekly repeating VS-prep `monday_gather` (`MondayGatherTask` + `RecallGatheringSquadTask`), Saturday Kill Event pause (`pause_sat`), unified Squad 1–4 avatar tracking with automatic `/start` learning, and Telegram `/squads`, `/learnsquads`, `/setgather`, and `/monday_gather`.

---

## 1. System Overview & Runtime Topology

The bot automates repetitive alliance & world-map actions across one or more Android emulator instances (MuMu Player 12 IPC or ADB), controlled remotely via a single Telegram bot with per-chat IAM.

### Process & Threading Model

```text
main.py (Main Thread — calls setup_file_logging() -> logs/bot.log 5MB×5)
 ├── Per-account BotEngine._loop()  [daemon thread: "bot-engine", one per account]
 │     ├── Per-engine kill_event (create_kill_event()) propagated to all tasks & sub-tasks
 │     ├── Driver (MuMu12IPC or AdbDriver)  [guarded by per-driver threading.RLock]
 │     ├── ActivityLogger (SQLite WAL, timeout=10s, busy_timeout=10000ms) [per-instance RLock]
 │     └── Tasks (BaseTask subclasses) -> TemplateMatcher / OCREngine / GameObjectDetector
 └── TelegramController.run()       [Main thread asyncio event loop via PTB v21]
       ├── concurrent_updates(True), drop_pending_updates=True, backoff reconnect loop
       ├── Blocking driver/SQLite/disk/JPEG/log reads offloaded via asyncio.to_thread()
       └── Outbound notifications from engine threads via asyncio.run_coroutine_threadsafe()

Shared Process-Wide Singletons / Caches:
 ├── vision.ocr.OCREngine.shared()          [lazy RapidOCR 3.x + _load_lock + _infer_lock]
 ├── vision.detector.GameObjectDetector     [_session_cache keyed by abspath(model) + per-session Lock]
 ├── vision.matcher.TemplateMatcher         [_template_cache keyed by (path, grayscale) + mtime + Lock]
 └── core.logger._TeeStream                 [idempotent stdout/stderr -> RotatingFileHandler logs/bot.log]
```

### UI, Coordinate & Locale Assumptions
- **Reference resolution**: **`900 × 1600` portrait** (`SCREEN_WIDTH = 900`, `SCREEN_HEIGHT = 1600`). All `scan_area = (x1, y1, x2, y2)` ROIs and fallback tap coordinates assume `900 × 1600` portrait pixels.
- **Game language**: **Traditional Chinese (繁體中文)** (with Simplified/English fallback keywords in logout & gather-modal OCR). Hardcoded OCR targets include `'跳過'`, `'任意位置'`, `'末日精英'`, `'末日遊蕩者'`, `'喪屍首領'`, `'名片'`, black-zone gather keywords (`'黑色區域'`, `'繼續前往採集'`), and logout keywords (`'其他裝置'`, `'其他設備'`, `'重新登錄'`, `'another device'`, etc.).
- **Headless mode**: When `TELEGRAM_BOT_TOKEN` is empty, `main.py` starts all engine threads AND calls `eng.start_loop()` automatically. When Telegram is configured, engines start in `STOPPED` state until `/start` is sent.

---

## 2. Auto-Cycle Control Flow (`core/engine.py`)

### Lifecycle & Synchronization Signals
- `stop_event` (initially **set**): Halts automatic `_game_cycle()` while keeping the engine thread alive to service queued manual `/run` commands.
- `pause_event`: Temporarily pauses automatic cycles; `/resume` clears it.
- `exit_event`: Process shutdown signal (checked before `_drain_commands()`, before `_game_cycle()`, and inside `_sleep()`).
- `self.kill_event` (`core/cancel.py` via `create_kill_event()`): Per-engine cooperative abort signal set by `/kill` (isolated across multi-account engines; standalone tasks fall back to module-global `core.cancel.kill_event`). Tasks raise `TaskKilled` on `_raise_if_killed()` / `_sleep()` / `check_exists()` / `wait_and_click()` / `check_text_exists()`.
- `command_queue`: Thread-safe `queue.Queue` holding `('run', task_name)` tuples drained in `_loop()` whether the engine is `RUNNING`, `PAUSED`, or `STOPPED`.

### Single-Screenshot Decision Pipeline (`BotEngine._cycle_tasks()`)

Each cycle captures **one** screenshot and uses it across every check until a task fires (tasks capture fresh frames internally only when navigating):

0. **Logout Lock Guard**: If `self._logout_locked` is `True`, sets `stop_event` and returns immediately (only cleared by `/start` → `start_loop()`).
1. **Capture + Disconnect Handling (`screen is None`)**:
   - In `'off'` mode: linear backoff `min(2.0 * n, 10.0)`s; stops and alerts at `MAX_CONSECUTIVE_SCREENSHOT_FAILURES = 5`.
   - In `'safe'` / `'full'` mode: calls `driver.reconnect()` with exponential backoff (`5s .. 60s`), emits one disconnect warning at failure #5 (`_driver_disconnected_notified`), and notifies `"✅ Driver reconnected — resuming auto loop."` once frames return.
2. **Logout Layer 1 (`_detect_logout(screen, check_ocr=False)`)** — runs **before** `GameLaunchTask` with **zero OCR overhead** on healthy cycles:
   - Matches `logout_notification.png`.
   - `_handle_logout_detected(screen, force_hard_stop=False)`:
     - When `force_hard_stop or not self.is_fresh_start`: sets `_logout_locked = True`, clears `is_fresh_start`, sets `stop_event`, alerts Telegram + sends screenshot via `_image_notify`, and **never** taps `(450, 900)`, presses back, or restarts.
     - Only on manual `/start` (`is_fresh_start=True` and `not force_hard_stop`): taps `(450, 900)` and clears `is_fresh_start`.
3. **Game Launch / Foreground Check (`GameLaunchTask.run(screen=screen, allow_launch=...)`)**:
   - `allow_launch = bool(self.is_fresh_start or mode == 'full')`.
   - If `_is_game_ready(screen)` (`world_btn.png` or `base_btn.png` at `0.82`) matches on `screen`, clears `is_fresh_start` and proceeds (0 extra screenshots).
   - If a launcher icon (`game_app_large.png` / `game_app_small.png`) is visible and `allow_launch=False` (`'safe'` steady state): does **not** relaunch (prevents kicking phone login); stops cleanly with screenshot + Telegram notice.
   - If `allow_launch=True` and a launcher icon is tapped, waits up to `launch_timeout=90s` for `world_btn.png` or `base_btn.png`, records `'launch'`, resets `_consecutive_stuck`, and returns.
4. **Unified Squad 1–4 State Update (`_update_squad_state(screen)`) & Automatic `/start` Learning / Confirmation**:
   - Scans the left march sidebar ROI `SQUAD_SCAN_AREA = (10, 340, 115, 760)` for `SQUAD_IDS = (1, 2, 3, 4)` using in-memory `TemplateMatcher.find_template_img(..., threshold=0.80)` against per-account learned leader portraits (`logs/squad_<user_id>_<sid>.png`, falling back to `assets/squad_<sid>_leader.png` and `assets/quad_leader.png` for Squad 1).
   - Updates `self.squad_states[sid]` (`TeamState.RALLYING` for Squad 1, `TeamState.MOVING` for Squads 2–4 when matched, else `TeamState.IDLE`) and `self.squad_positions[sid]` (matched `(cx, cy)` or `None`), logs state transitions, and keeps `self.team_state = self.squad_states[1]`.
   - On the first healthy World Map frame (`base_btn.png` at `0.82`) after `start_loop()` sets `_pending_squad_confirm = True`, clears the flag; if `search_btn.png` is also visible in `(0, 1180, 130, 1310)`, automatically runs `LearnSquadsTask.run()` once to capture Squad 1–4 portraits without dispatching, re-screenshots and refreshes `_update_squad_state(screen)`, then sends `format_squads()` text plus the 4-tile `480×130` `build_squad_preview()` strip via `_image_notify('squads', ...)` once.
5. **Priority-Ordered Trigger Scan (`CYCLE_DETECTORS`) + Lowest-Priority Gold Gathering**:
   - Scans `screen` in fixed priority order (first match wins, **one action per cycle**):
     | Priority | Task | Template | Threshold | `scan_area` `(x1, y1, x2, y2)` |
     | :--- | :--- | :--- | :--- | :--- |
     | 1 | `dig` | `extravacator_notification.png` | `0.80` | `(600, 1300, 750, 1480)` |
     | 2 | `lucky_gift` | `lucky_gift_notification.png` | `0.82` | `(600, 1300, 750, 1480)` |
     | 3 | `rally` | `party_notification_btn.png` | `0.80` | `(770, 966, 872, 1072)` *(gated on `team_state is TeamState.IDLE`)* |
     | 4 | `congratulations` | `congrats_notification.png` | `0.80` | `(600, 1300, 750, 1480)` |
     | 5 | `help` | `help_btn.png` | `0.82` | `(645, 1060, 960, 1190)` |
     | 6 | `gather` *(lowest priority)* | `search_btn.png` | `0.80` | `(0, 1180, 130, 1310)` *(World Map + any configured gather squad `IDLE` + cooldown expired)* |
   - For `CYCLE_DETECTORS`, logs `[Engine] Trigger matched: {name} at {pos}`, runs `self._task_instances[name].run(trigger_pos=pos)`, updates `Stats` / `squad_states[1]` / `team_state`, writes SQLite record, pushes reward photo, and returns.
   - Only if no `CYCLE_DETECTORS` entry fired, and gated by the master **`'gather' in enabled_snapshot`** toggle (`/disable gather` turns off ALL automatic gathering — regular `gather`, `monday_gather`, and Saturday pause notices — while preserving saved `gather_preference` sub-options):
     - **Weekly Repeating Monday Gather mode (`_monday_gather_enabled`)**: `_run_monday_gather_check(screen) -> (acted, suppress_normal_gather)` (runs strictly after `CYCLE_DETECTORS` and stays ON across weeks until disabled without suppressing `ExitStuckStateTask` or frozen-screen checks):
       - **`phase1_prep` (`Sun 23:00 → Mon 11:00`)**: resets per-week state when the Monday date advances and inspects `MONDAY_GATHER_SQUADS = (2, 3, 4)` via `squad_positions` + `read_sidebar_status_and_remaining()`: **never interrupts** busy squads with non-gathering statuses (`'返回'`, `'行軍中'`, `'集結中'`, etc. — sets short `MONDAY_GATHER_WAIT_BUSY_COOLDOWN = 30.0`s re-check without emitting premature all-done notice); dispatches `MondayGatherTask` for the first `IDLE` squad or `'採集中'` squad finishing `< Mon 11:00` (`GATHER_SUCCESS_COOLDOWN = 15.0`s on success returning `(True, True)`; `MONDAY_GATHER_RETRY_COOLDOWN = 900.0`s / 15-min retry on failure). Only emits the one-time all-done notice + `900s` cooldown when all Squads 2/3/4 are confirmed `'採集中'` finishing `>= Mon 11:00`; on cooldown, waiting-busy, all-done, or failure returns `(False, False)` so regular `gather` can still dispatch any **IDLE** squad instead of leaving it empty.
       - **`tuesday_recall` (`Tue 10:50 → Tue 10:59`)**: suppresses regular `gather` until 11:00; inspects Squads `2, 3, 4` via `read_sidebar_status_and_remaining()` and runs `RecallGatheringSquadTask` (`assets/squad_recall_btn.png`) for any squad showing `'採集中'`/`'采集中'`; once none are gathering, notifies once for that Tuesday and sets `TUESDAY_RECALL_DONE_COOLDOWN = 60.0`s.
       - **`waiting` (`Mon 11:00 → Tue 10:50` & `Tue 11:00 → Next Sun 23:00`)**: keeps `monday_gather` ON, emits one-time Phase 1 end notice per week, and returns `(False, False)` so regular `gather` runs freely all week.
     - **Saturday Kill Event / Enemy Buster auto-pause (`pause_gather_sat`, default `True`)**: automatically pauses regular `gather` every **Saturday 11:00 → Sunday 11:00** (PC local time), emitting one pause notice and one resume notice per weekend and appending `[paused Sat 11:00–Sun 11:00]` to the consolidated `gather` line in `format_tasks()` (leaves `CYCLE_DETECTORS`, manual `/run gather`, `ExitStuckStateTask`, and frozen-screen watchdog unaffected).
     - **Regular `'gather'`** (when `not suppress_gather`): runs `GatherGoldTask.run()`; on success increments `stats.gather_count`, marks `squad_states[dispatched_squad] = TeamState.MOVING`, logs `event='gather'` with `last_gather_info`, and sets `GATHER_SUCCESS_COOLDOWN = 15.0`s; on failure sets `GATHER_FAIL_COOLDOWN = 600.0`s (10 min).
6. **Logout Layer 2 Double-Guard & Black-Frame Watchdog (on non-ready frames)**:
   - When `not launch_ok`, runs `_detect_logout(screen, check_ocr=True)` (checks `LOGOUT_OCR_KEYWORDS` in `LOGOUT_OCR_SCAN_AREA = (80, 450, 820, 1250)`) **before** black-frame handling and `ExitStuckStateTask`, preventing any accidental tap on a logout dialog missed by template matching.
   - If `not launch_ok` and `_is_black_frame(screen)` (`mean < 5.0` AND `max <= 15.0` — ignores dark UI with bright icons): in `'off'` mode escalates immediately; in `'safe'`/`'full'` waits for `MAX_CONSECUTIVE_BLACK_FRAMES = 3` before escalating via `_handle_stuck_recovery(screen)` (skipping `ExitStuckStateTask` on transient black transitions).
7. **Stuck-State Fallback, Frozen-Screen Watchdog & Escalating Recovery (`ExitStuckStateTask` → `_handle_stuck_recovery`)**:
   - If `ExitStuckStateTask.run(screen=screen)` returns `True`, resets `_consecutive_stuck = 0`. When `launch_ok` is also `True`, checks `_update_frozen_watchdog(screen)` (32×32 grayscale thumbnail diff `< 1.0` for `DEFAULT_FROZEN_SCREEN_TIMEOUT = 1200s` / 20 min):
     - On frozen detection: runs mandatory Layer-2 OCR logout guard (`force_hard_stop=True`); in `'full'` mode notifies + sends screenshot and escalates `_handle_stuck_recovery(screen)` starting at `press_back` (`_consecutive_stuck = max(..., 1)`); in `'safe'`/`'off'` sends alert + screenshot without stopping or tapping.
   - If `ExitStuckStateTask` returns `False`, `_handle_stuck_recovery(screen)` runs according to `recover_mode` (`'off' | 'safe' | 'full'`, default `'safe'`):
     - **`off`**: immediate stop + notify.
     - **`safe` / `full`**: runs Layer-2 OCR logout check (`force_hard_stop=True`), clears `is_fresh_start`, and escalates across consecutive stuck cycles:
       - Attempt 1: wait `3.0s` (transient loading/animation).
       - Attempts 2–4 (`MAX_STUCK_BACK_ATTEMPTS = 3`): re-capture fresh frame → re-run Layer-2 logout check (`force_hard_stop=True`) → notify + send screenshot on attempt 2 → call `driver.press_back()` → wait `2.0s`.
       - Attempt 5: **`safe`** stops cleanly with screenshot; **`full`** re-captures + re-runs Layer-2 logout check (`force_hard_stop=True`), enforces `MAX_RESTARTS_PER_HOUR = 3`, calls `driver.restart_app(game_package)`, and polls up to `90s` (checking Layer-2 logout with `force_hard_stop=True` on every frame before `_is_game_ready`).
8. **Cycle Exception Circuit Breaker (`_game_cycle()`)**:
   - Logs full `traceback.format_exc()`, increments `_consecutive_errors` with `min(2.0 * n, 10.0)`s backoff; at `MAX_CONSECUTIVE_ERRORS = 5`, sets `stop_event` and alerts Telegram. `start_loop()` resets all failure/stuck counters and clears `_logout_locked`.

---

## 3. Module-by-Module Reference

### `core/`
- **`core/engine.py`**: `BotEngine`, `Stats` (including `gather_count`), `TeamState`, `TASK_MAP` (`help`, `dig`, `lucky_gift`, `launch`, `flower`, `rally`, `congratulations`, `gather`, `learn_squads`), `CYCLE_TASKS` (includes `gather`, excludes `launch` & `learn_squads`), `CYCLE_DETECTORS`. Protects `enabled_tasks`, `_rally_preference` (deep-copied per account from `ACCOUNTS`), `_dig_strategy`, `_gather_squads`, `_gather_levels`, `_pause_gather_sat`, `_squad_templates`, `_monday_gather_*`, `_recover_mode`, and `_restart_timestamps` with `self._config_lock`. Loads unified `gather_preference` (`squads`, `levels`, `monday_gather`, `pause_sat`) with backward-compatible fallback to legacy top-level keys (`gather_squads`, `gather_levels`, `monday_gather`, `pause_gather_sat`). Exposes `recover_mode`, `set_recover_mode(mode) -> bool`, `format_recover_status()`, `set_gather_squads(squads) -> bool`, `set_gather_levels(levels) -> bool`, `format_gather_status()`, `pause_gather_sat`, `set_pause_gather_sat(enabled: bool) -> bool`, `monday_gather_enabled`, `set_monday_gather(enabled: bool) -> bool`, `format_monday_gather_status()`, `_get_monday_gather_phase(now)`, `set_squad_template(sid, tmpl)` (persisting `logs/squad_<user_id>_<sid>.png` with `SQUAD_TEMPLATE_MIN_STD = 25.0` contrast guard `_is_valid_squad_template()` rejecting flat/corrupted crops on both save and load with fallback to `assets/squad_<sid>_leader.png`), `format_squads()`, `build_squad_preview()`, `format_tasks()` (consolidates all gather sub-options inline on the `gather` line), `queue_task()`, double-guard logout (`_detect_logout`, `_handle_logout_detected`), and `_handle_stuck_recovery()`. Propagates `set_photo_notifier`/`set_image_notifier` and `on_avatar_learned=self.set_squad_template` to both pre-instantiated `_task_instances` and ad-hoc `_run_task_once()` tasks.
- **`core/mumu_driver.py`**: `MuMu12IPC` using `external_renderer_ipc.dll` via `ctypes` + `MuMuManager.exe` CLI.
  - Shared `_run_manager(args, label)` runs `MuMuManager.exe` under `self._lock` with `SUBPROCESS_TIMEOUT = 10`s and JSON/non-zero `errcode` checking (powering `_player_shell`, `close_app`, `launch_app`, `restart_app`).
  - `capture_display()` flips bottom-up RGBA → contiguous BGR, validates `w > 0 and h > 0`, and slices `buffer[:w * h * 4]` before `.reshape((h, w, 4))`.
  - Input methods return `bool`: `tap()` clamps jittered coords to `[0, w-1]/[0, h-1]` and skips `touch_up()` if `touch_down()` fails; `_swipe_path()` guards `steps <= 0` and aborts immediately on first step error.
  - `press_back()` routes through `_player_shell("go_back")`. App/connection lifecycle: `close_app(pkg)`, `launch_app(pkg)`, `restart_app(pkg, delay=2.0)`, `reconnect()`, and idempotent `close()`.
- **`core/adb_driver.py`**: `AdbDriver` wrapping `adb connect/shell/exec-out screencap -p`.
  - Enforces `timeout=10.0` on all `subprocess.run()` and `Popen.communicate()` calls; kills and reaps `Popen` on `TimeoutExpired`/error.
  - Auto-reconnects (`_ensure_connection()`) on failures (with one retry in `_run_shell()`).
  - Full parity with `MuMu12IPC`: `swipe(..., duration_ms=350, steps=30)`, clamped `tap()`, `close_app(pkg)` (`am force-stop`), `launch_app(pkg)` (`monkey`), `restart_app(pkg, delay=2.0)`, `reconnect()`, and `close()`.
- **`core/cancel.py`**: Defines `TaskKilled(Exception)`, `create_kill_event() -> threading.Event` for per-engine isolation, and legacy module-global `kill_event`.
- **`core/logger.py`**:
  - Rotating file logging: `BOT_LOG_PATH = logs/bot.log`, idempotent thread-safe `_TeeStream` + `setup_file_logging(log_path, max_bytes=5MB, backup_count=5)` (attaches timestamped `RotatingFileHandler` to `piggy_bot.file` & `mumu_ipc` and tees `sys.stdout`/`sys.stderr`), and `read_recent_logs(lines=30, log_path=BOT_LOG_PATH, max_chars=3800)` (clamped `1..100`, top-trimmed with `'...(truncated)\n'`).
  - `ActivityLogger` (`logs/activity.db` with `PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=10000`, `timeout=10.0`, per-user `user_id` scoping, `log_gather(info) -> int`, idempotent `close()`) and `save_capture()` (encodes JPEG quality 85 via `cv2.imencode` to avoid Telegram `Image_process_failed`, catches encoding/I/O errors and returns `None`).

### `tasks/`
- **`tasks/base_task.py`**: `BaseTask(driver, kill_event=None)` holding `driver`, `TemplateMatcher()`, `OCREngine.shared()`, notifier callbacks, and per-engine `set_kill_event()` / `_get_kill_event()`.
  - `_raise_if_killed()` and interruptible `_sleep(seconds)` (`_get_kill_event().wait(seconds)`).
  - `return_to_home(max_clicks=3) -> bool`: best-effort `finally:` cleanup that checks `base_btn.png`/`world_btn.png` (`0.82`) and taps `go_back_btn.png` (`0.8`), never checks `kill_event` and swallows exceptions so upstream errors/`TaskKilled` are never masked.
  - `wait_and_click(template_path, timeout=10, interval=0.8, scan_area=None, threshold=0.82)` using `time.monotonic()` deadlines and capped sleep steps.
  - `check_exists()`, `check_text_exists()` (both call `_raise_if_killed()`), and `dismiss_popups()`.
- **`tasks/daily_tasks.py`**:
  - **`AllianceHelpTask`**: Taps `trigger_pos` directly or `wait_and_click('help_btn.png', 0.1)`.
  - **`GoToChatTask`**: Checks `send_emoji_btn.png`, taps `(400, 1500)`, opens `chat_alliance_btn.png`; `scrollUp()` calls 5-arg `swipe(450, 400, 450, 1200, 900)`.
  - **`SendChatFlowerTask`**: Opens chat via `GoToChatTask` → optional `chat_alliance_btn.png` (0.82) → `send_emoji_btn.png` → `send_flower_emoji.png` → `send_msg_btn.png` → `go_back_btn.png` (cleans up with `go_back_btn.png` on failure).
  - **`ExitStuckStateTask`**: Single-frame prioritized check: `go_back_btn.png` (0.8) → `base_distance_btn.png` (0.8) → `dialog_continue_btn.png` `(750, 1400, 880, 1580)` → `gather_conflict_cancel_btn.png` (`0.80`, `(140, 1030, 460, 1180)`) → **healthy check** `base_btn.png`/`world_btn.png` (`0.82`, **skips OCR when healthy**) → `dig_result_page_close_btn.png` `(787, 144, 882, 248)` → `share_location_close_btn.png` `(776, 252, 874, 354)` → OCR `'跳過'` via `get_text_position()` → OCR `'任意位置'` `(300, 1400, 500, 1500)` tapping `(810, 1420)` → `shop_btn.png` + `shop_exit_btn.png` (1s).
  - **`GameLaunchTask`**: Resets `just_launched = False`, exposes `is_on_launcher(img)` (`game_app_large.png`/`game_app_small.png`) and `_is_game_ready(img)` (`world_btn.png`/`base_btn.png`, `0.82`). `run(screen=None, allow_launch=True)` skips tapping launcher icons when `allow_launch=False` (used by `'safe'` steady-state mode); otherwise polls `_is_game_ready()` up to `launch_timeout=90s`.
  - **`DigTask`**: Uses `GameObjectDetector(models/dig_model.onnx)` (`0=Drone`, `1=Excavator`); highest priority in `CYCLE_DETECTORS` with **no** failure cooldown.
    1. `run_new()` returns `False` immediately if `trigger_pos` and notification icon are absent; wraps navigated body in `try / finally: if navigated and not succeeded: self.return_to_home()`.
    2. `navigate_to_dig_location(max_nav_attempts=3, timeout=90s)`: opens chat (propagating `_kill_event`), searches `location_share_frame.png` (dismissing `notification_close_btn.jpg`, scrolling up), polls up to 3s for dig object; exits chat with `go_back_btn.png` on failure.
    3. `go_to_dig(max_attempts=3, timeout=45s)`: sets `self.dig_site_present = True` as soon as Excavator/Drone is detected, taps YOLO box center (fallback `(450, 740)`), polls `dig_btn.png`/`fix_btn.png` (`threshold=0.85`, `(200, 800, 700, 1500)`), clicks `send_out_btn.png` (7s). **Squadless camping**: if no squad can be dispatched, dismisses leftover popup (`press_back()`), notifies `staying at dig site to collect treasure`, and returns `False` with `dig_site_present=True` — `run_new()` still proceeds to `wait_and_collect_gift()` and `determine_result()`!
    4. `wait_and_collect_gift(pre_tap_times=15, timeout=300s)`:
       - `pre_tap`: filters white pixels (`[240,240,245]..[255,255,255]`) in `(370, 600, 510, 770)`, OCRs countdown via `get_counter_seconds(max_wait=60s)` + regex `extract_digits_from_txts()` (`HH:MM:SS`, `MM:SS`, plain seconds), sleeps to `<=5s`, pre-taps `(445, 730)` 15×.
       - `check_and_tap`: polls `gift_available.png` (`interval=0.07s`) in `(370, 600, 510, 770)`, checks `share_btn.png`/`DigType.UN` every 10 rounds.
    5. `determine_result()`: checks `dig_result_double.png`/`dig_result_normal.png`, saves capture, closes result/share popups. Only triggers `SendChatFlowerTask` (propagating `_kill_event` & `_notifier`) and returns `True` when `determine_result()` succeeds.
  - **`LuckyGiftTask`**: Notification → `lucky_gift_share_frame.png` (5s) → `gift_open_btn.png` (5s) → optional `like_btn.png` (2s) → `save_capture(..., prefix='lucky_gift')` → `lucky_gift_list_exit.jpg` → `go_back_btn.png`, wrapped in `try / finally: return_to_home()`.
  - **`JoinRallyTask`**: Short-circuits if `_has_enabled_preference()` is `False`. Wrapped in `try / finally: return_to_home()` after tapping `trigger_pos`: `_wait_for_war_page(timeout=2.0)` polling `go_back_btn.png` (0.8; aborts without OCR if War page doesn't open) → `analyze_rally_info()` scans 2 rally cards `(30, 225, 862, 615)` and `(36, 644, 860, 1025)` (max 3 attempts/slot, regex `r'Lv\.?\s*(\d+)'`, checks `join_party_btn.png`). Selection prefers whitelisted leaders, then ZB > DW > DE within configured `level` caps. Taps matched `join_party_btn` coords (fallback `(460, 460)`/`(460, 870)`) → `send_out_btn.png` (5s); on timeout dismisses `'名片'` profile card (`(200, 0, 350, 100)` → tap `(850, 25)` & `(50, 1500)`) and unwinds via `return_to_home()`.
  - **`CongratulationsTask`**: Taps `congrats_notification.png` `(600, 1300, 750, 1480)` → `congrats_btn.png` (5s).
  - **`GatherGoldTask`** (plus helpers `extract_hero_leader_template()` and `build_squad_preview_image()`): Automates Gold Mine gathering using configured squads (default `[2, 3]`, never touching Squad 1 by default) and descending level fallback (`[10, 9, 8, 7]`). Ensures World Map (`search_btn.png` / `world_btn.png`), opens Search, uses fast direct coordinate taps for Gather tab (`SEARCH_GATHER_TAB_POS = (450, 782)`) → Gold Mine card (`SEARCH_GOLD_CARD_POS = (731, 985)`), reads the initial slider level ONCE via OCR (`SEARCH_LEVEL_OCR_AREA`; if OCR fails to parse a digit, taps `SEARCH_PLUS_POS` 9× to guarantee Lv.10 then steps down `max(0, 10 - target_lv)` via `SEARCH_MINUS_POS`) and tracks `_current_search_level` so subsequent levels step with direct `SEARCH_MINUS_POS` `(180, 1381)` / `SEARCH_PLUS_POS` `(720, 1381)` taps and direct `SEARCH_CONFIRM_POS` `(449, 1495)` confirmation with zero extra OCR, opens Dispatch (`gather_mine_btn.png` → `_wait_for_dispatch_screen()`, which also handles **pre-Dispatch** black-zone warnings by confirming `(602, 1103)` once and extending the wait, or immediately cancelling pre-Dispatch march conflicts, with zero OCR when no modal appears), inspects `DISPATCH_SQUAD_SLOTS` badges (`squad_idle_zz.png` and not `squad_busy_arrow.png`), selects the first idle configured squad, auto-learns its `58×40` leader portrait via `extract_hero_leader_template()` (scans `DISPATCH_HERO_SLOT_XS = (195, 305, 415, 525, 635)` at `[718:766, x0:x0+70]` for the first occupied slot with `std >= 25.0`, returning `None` on empty/flat-gray screens) + `on_avatar_learned`, taps `send_out_btn.png`, and checks `_dismiss_march_conflict()` (loops up to 2 checks with **zero OCR on normal dispatches**; when `gather_conflict_cancel_btn.png` matches in `(140, 1030, 460, 1180)`, OCRs `GATHER_MODAL_TEXT_AREA = (60, 560, 840, 860)`: confirms black-zone warnings via `GATHER_CONFLICT_CONFIRM_POS = (602, 1103)` and checks once more for a chained conflict, or cancels other-commander conflicts via `取消` and retries up to **2 conflicts per level** before falling back to the next lower level). Sets `dispatched_squad` & `last_gather_info` only on conflict-free dispatch, and runs `_cleanup_gather_ui()` (including `gather_conflict_cancel_btn.png` dismissal) in `try/finally` on failure/abort.
  - **`LearnSquadsTask(GatherGoldTask)`**: Manual/on-demand (`/learnsquads` or `/run learn_squads`) and automatic `/start` task using a fast `採集 → 農田` direct-tap flow: opens Search → directly taps `SEARCH_GATHER_TAB_POS` `(450, 782)` → `SEARCH_FARM_CARD_POS` `(450, 985)` → runs 1-shot level OCR via `_adjust_search_level(10, current_lv=None)` (taps `SEARCH_PLUS_POS` the exact `10 - cur_lv` times, or `+9` fallback on OCR miss) → searches up to 5 levels (`10 → 9 → 8 → 7 → 6`) via `SEARCH_CONFIRM_POS` `(449, 1495)` with zero additional OCR (if Search closed without showing `gather_mine_btn.png` within `1.5s`, taps center `(450, 800)` once and re-polls `1.2s`; steps down via `SEARCH_MINUS_POS` `(180, 1381)` each step) → `gather_mine_btn.png` (`GATHER_MINE_BTN_AREA = (150, 450, 750, 1300)`) to open Dispatch, taps all 4 Squad cards `squad_ids=(1, 2, 3, 4)` (`DISPATCH_SQUAD_SLOTS`), verifies `_is_dispatch_screen(after)` before calling `extract_hero_leader_template(after)` to save leader portraits via `on_avatar_learned` without **ever** tapping `send_out_btn.png`, and unconditionally runs `_cleanup_gather_ui()` in `finally`. `build_squad_preview_image(templates, states, squad_ids=(1, 2, 3, 4))` renders the `(120 * len(squad_ids))×130` (`480×130` for 4 squads) visual confirmation strip.
  - **`MondayGatherTask(GatherGoldTask)`** (plus sidebar/dispatch timer OCR helpers `parse_hms_seconds()`, `extract_dispatch_durations()`, `read_sidebar_status_and_remaining()` with widened ROI `(95, cy-42, 255, cy+48)`, `read_sidebar_remaining_seconds()`): Weekly Phase 1 (`Sun 23:00–Mon 11:00`) VS-prep gold gathering targeting finish after Monday 11:00 in **PC local time** (`now_fn() + timedelta(seconds=gather_sec + march_sec)` — intentionally ignoring the emulator's UTC+8 `預計於...結束` text!). Searches Gold Mines `10 → 9 → 8 → 7` (up to 2 conflict retries per level), selects `target_squad` directly **regardless of idle/busy badge** so busy squads redirect immediately, OCRs `DISPATCH_TIME_OCR_AREA = (180, 1040, 760, 1290)`, skips levels finishing `<= target_dt`, dispatches the first level finishing `> target_dt` with pre/post-Dispatch black-zone & conflict handling, and unwinds via `_cleanup_gather_ui()` in `try/finally`.
  - **`RecallGatheringSquadTask(BaseTask)`**: Weekly Phase 3 (`Tue 10:50–10:59`) recall task. When `avatar_template` is passed (as wired by `BotEngine`), captures a fresh screenshot right before tapping and re-locates the squad's live row in `SQUAD_RECALL_AVATAR_AREA = (10, 340, 115, 760)` (`0.80`) to eliminate row-shift races (returning `False` with zero taps if the squad already disappeared); matches `assets/squad_recall_btn.png` (`0.80`) in `(245, cy-30, 325, cy+45)` (fallback `(285, cy)`), taps it directly with zero OCR / no confirmation dialog, and notifies Telegram.

### `vision/`
- **`vision/matcher.py`**: `TemplateMatcher` (`find_template`, `find_template_img`, `find_all_templates`) with mtime-validated thread-safe grayscale/BGR cache, in-memory `np.ndarray` template matching (`find_template_img` used for learned squad leader avatars; `find_template` delegates to it), `None`/empty/channel guards before `cv2.cvtColor`, clamped ROIs (`_clamp_roi`), template-size bounds check, and accurate `scale != 1.0` offset math.
- **`vision/ocr.py`**: `OCREngine` lazy singleton wrapping RapidOCR 3.x with `_load_lock` and `_infer_lock`, clamped `_crop_image()`, `_box_to_xyxy()` polygon normalization, and `[OCR] ... area=... (x.xxs) -> [...]` diagnostic logging.
- **`vision/detector.py`**: `GameObjectDetector` with process-wide cached ONNX `InferenceSession` + per-session lock, available-provider filtering (`CUDA -> DML -> CPU`) with guarded `ort.preload_dlls()`, letterbox preprocessing, clamped boxes, `cv2.dnn.NMSBoxes(iou_thres=0.45)`, and descending confidence sort.
- **`vision/annotate.py`**: `annotate_coordinates(img, step=100)` draws a non-mutating 100px green grid overlay for `/screenshot`.

### `telegram_controller.py`, `main.py`, `config.py`, `tools/`, `tests/`
- **`telegram_controller.py`**: PTB v21 async controller with `TELEGRAM_CHAT_ACCESS` IAM (`'admin'` or list of `user_id`s) + legacy `TELEGRAM_ALLOWED_CHATS`, per-chat `/setuser` routing, `_engine_cmds` / `_driver_cmds` guards on all account/driver commands (including `/recover`, `/squads`, `/learnsquads`, `/setgather`, `/monday_gather`, `/resetstats`, `/setde`, `/setdw`, `/setzb`, `/setzbwhitelist`, `/setdig`, `/ocr`, `/status`), `/squads` (replies `format_squads()` + JPEG preview strip via `asyncio.to_thread`), `/learnsquads` (queues `learn_squads`), `/setgather [monday <on|off> | satpause <on|off> | squads <2,3,4> | levels <10,9,8,7>]` (unified runtime gather configuration + status, with `/monday_gather [on|off]` retained as a shortcut), `/recover [off|safe|full]` runtime mode control, `/logs [n]` (`1..100`, default `30`, via `asyncio.to_thread(read_recent_logs, n)` for any authorized chat), input bounds (`/tap`/`/swipe` coords `0..4096`, swipe `50..10000`ms, `/history` `1..20`), `asyncio.to_thread` offloading for all blocking I/O and driver ops, `_on_error` handler, exponential-backoff reconnect in `_run()`, and `_loop_lock`-guarded `send_message`/`send_image`/`send_capture`.
- **`main.py`**: Calls `setup_file_logging()` at startup, per-account `try/except` initialization via `build_driver()`, single OCR warmup, Telegram or headless startup, and `try/finally` `_shutdown()` cleanup (`exit_event`, thread join, `logger.close()`, `driver.close()`).
- **`config.py` / `config.example.py`**: `config.py` is gitignored and holds local emulator paths, account configs (`ACCOUNTS`, `rally_preference`, `dig_strategy`, `recover`, `game_package`, `gather_preference: {'squads', 'levels', 'monday_gather', 'pause_sat'}`), Telegram bot token, and chat IAM. Never commit `config.py` or copy secrets from it.
- **`tools/`**: Hardened standalone capture, detection, perf benchmarking, and annotation utilities (`capture_tool.py`, `detect_dig.py`, `driver_test.py`, `perf_test.py`, `photo_annotator.py`), all with project-root `sys.path` guards, `None` image checks, Python 3.9+ syntax, and `try/finally` driver cleanup.
- **`tests/`**: 180 unit tests across 9 modules (`test_annotate`, `test_cancel`, `test_daily_tasks`, `test_drivers`, `test_engine`, `test_logger`, `test_ocr`, `test_telegram`, `test_vision`) — fully mocked, no emulator or network required. Run with:
  ```powershell
  .\venv\Scripts\python.exe -m unittest discover -s tests -v
  ```

---

## 4. Cross-Module Contracts, Invariants & Gotchas

1. **`OCREngine.get_text_position()` return contract**: Always returns `[min_x, min_y, max_x, max_y]` (4 `int`s in full-image coordinates) or `None`. RapidOCR 3.x returns `result.boxes` as a `(N, 4, 2)` `np.ndarray` — **never** write `result.boxes or []` (raises `ValueError` on NumPy truthiness) or index `box[0]`/`box[2]` as scalars without `_box_to_xyxy()`.
2. **`GameObjectDetector.detect()` contract**: Returns `list[dict]` sorted by **descending `confidence`** after NMS, each `{"class_id": int, "confidence": float, "box": [x1, y1, x2, y2]}`. Class IDs for `dig_model.onnx`: `0 = Drone`, `1 = Excavator`.
3. **Healthy-screen threshold alignment (`0.82`)**: `GameLaunchTask._is_game_ready()` and `ExitStuckStateTask.run()` MUST use the same threshold (`0.82`) for `base_btn.png` / `world_btn.png`. A stricter threshold in `ExitStuckStateTask` causes healthy screens to fall through into full-screen OCR every cycle.
4. **Driver parity (`swipe`, app lifecycle & `close`)**: Both `AdbDriver` and `MuMu12IPC` expose `swipe(x1, y1, x2, y2, duration_ms=..., steps=30)`, `close_app(pkg)`, `launch_app(pkg)`, `restart_app(pkg, delay=2.0)`, `reconnect()`, return `bool` from input methods, and expose idempotent `close()`.
5. **`set_image_notifier` + `send_image(None)` pairing**: `BotEngine` propagates `set_image_notifier` to tasks (`DigTask` may pass a failed `screenshot()`), so `TelegramController.send_image()` MUST retain its `img is None or img.size == 0` guard.
6. **Double-guard logout safety invariant**: Layer 1 (`logout_notification.png`) MUST run before `GameLaunchTask`; Layer 2 (`LOGOUT_OCR_KEYWORDS` in `LOGOUT_OCR_SCAN_AREA`) MUST run before `ExitStuckStateTask` (when `not launch_ok`), before every `press_back()`, before `restart_app()`, and during the 90s boot wait — always passing `force_hard_stop=True` inside recovery so `_logout_locked` prevents kicking a phone session even after `/start` on a stuck screen.
7. **Secrets hygiene**: Keep real tokens, chat IDs, and personal configs strictly inside gitignored `config.py`; keep `config.example.py` schema-aligned (`SCREEN_WIDTH = 900`, `SCREEN_HEIGHT = 1600`, `dig_strategy`, `recover: 'safe'`, `game_package: 'com.fun.lastwar.gp'`, `gather_preference: {'squads': [2, 3], 'levels': [10, 9, 8, 7], 'monday_gather': False, 'pause_sat': True}`, `whitelist: []`).

---

## 5. Remaining Limitations & Future Backlog

- **Intentional no-cooldown `CYCLE_DETECTORS` (`core/engine.py`)**: By user design, `dig` always remains priority #1 with no task failure cooldown; if a notification icon stays matched while failing, `_cycle_tasks()` returns early without running `ExitStuckStateTask`.
- **Native ctypes DLL timeout**: `MuMu12IPC` subprocess calls have 10s timeouts, but synchronous `ctypes` calls into `external_renderer_ipc.dll` have no external watchdog thread/process boundary.
- **No formal `ScreenState` classifier**: Tasks rely on `return_to_home()` (`go_back_btn.png` + `base_btn`/`world_btn`) rather than a full multi-screen classifier enum.
- **`host-setup.ps1`**: Still uses a hardcoded WSL2 IP and broad TCP 5555 firewall rule for optional ADB bridging.
