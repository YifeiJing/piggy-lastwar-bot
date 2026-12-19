# `piggy-lastwar-bot` Architecture Guide

Agent-oriented technical reference for the **Last War: Survival** automation bot (`piggy-lastwar-bot`). Reflects the codebase post-Phase 1 reliability fixes and live rally/OCR diagnostics.

---

## 1. System Overview & Runtime Topology

The bot automates repetitive alliance & world-map actions across one or more Android emulator instances (MuMu Player 12 IPC or ADB), controlled remotely via a single Telegram bot with per-chat IAM.

### Process & Threading Model

```text
main.py (Main Thread)
 ├── Per-account BotEngine._loop()  [daemon thread: "bot-engine", one per account]
 │     ├── Driver (MuMu12IPC or AdbDriver)  [guarded by per-driver threading.RLock]
 │     ├── ActivityLogger (SQLite WAL, timeout=10s, busy_timeout=10000ms) [per-instance RLock]
 │     └── Tasks (BaseTask subclasses) -> TemplateMatcher / OCREngine / GameObjectDetector
 └── TelegramController.run()       [Main thread asyncio event loop via PTB v21]
       ├── concurrent_updates(True), drop_pending_updates=True, backoff reconnect loop
       ├── Blocking driver/SQLite/disk/JPEG work offloaded via asyncio.to_thread()
       └── Outbound notifications from engine threads via asyncio.run_coroutine_threadsafe()

Shared Process-Wide Singletons / Caches:
 ├── vision.ocr.OCREngine.shared()          [lazy RapidOCR 3.x + _load_lock + _infer_lock]
 ├── vision.detector.GameObjectDetector     [_session_cache keyed by abspath(model) + per-session Lock]
 ├── vision.matcher.TemplateMatcher         [_template_cache keyed by (path, grayscale) + mtime + Lock]
 └── core.cancel.kill_event                 [module-global threading.Event — see §5]
```

### UI, Coordinate & Locale Assumptions
- **Reference resolution**: **`900 × 1600` portrait** (`SCREEN_WIDTH = 900`, `SCREEN_HEIGHT = 1600`). All `scan_area = (x1, y1, x2, y2)` ROIs and fallback tap coordinates assume `900 × 1600` portrait pixels.
- **Game language**: **Traditional Chinese (繁體中文)**. Hardcoded OCR targets include `'跳過'`, `'任意位置'`, `'末日精英'`, `'末日遊蕩者'`, `'喪屍首領'`, and `'名片'`.
- **Headless mode**: When `TELEGRAM_BOT_TOKEN` is empty, `main.py` starts all engine threads AND calls `eng.start_loop()` automatically. When Telegram is configured, engines start in `STOPPED` state until `/start` is sent.

---

## 2. Auto-Cycle Control Flow (`core/engine.py`)

### Lifecycle & Synchronization Signals
- `stop_event` (initially **set**): Halts automatic `_game_cycle()` while keeping the engine thread alive to service queued manual `/run` commands.
- `pause_event`: Temporarily pauses automatic cycles; `/resume` clears it.
- `exit_event`: Process shutdown signal (checked before `_drain_commands()`, before `_game_cycle()`, and inside `_sleep()`).
- `kill_event` (`core/cancel.py`): Cooperative abort signal set by `/kill`; tasks raise `TaskKilled` on `_raise_if_killed()` / `_sleep()` / `check_exists()` / `wait_and_click()` / `check_text_exists()`.
- `command_queue`: Thread-safe `queue.Queue` holding `('run', task_name)` tuples drained in `_loop()` whether the engine is `RUNNING`, `PAUSED`, or `STOPPED`.

### Single-Screenshot Decision Pipeline (`BotEngine._cycle_tasks()`)

Each cycle captures **one** screenshot and uses it across every check until a task fires (tasks capture fresh frames internally only when navigating):

1. **Capture + Screenshot Circuit Breaker**: `screen = self.driver.screenshot()`.
   - If `None`: increment `_consecutive_screenshot_failures`; linear backoff `min(2.0 * n, 10.0)`s; at `MAX_CONSECUTIVE_SCREENSHOT_FAILURES = 5`, set `stop_event` and alert Telegram.
2. **Logout Check (`_detect_logout(screen)`)** — runs **before** `GameLaunchTask` so a logout modal hiding `world_btn`/`base_btn` is never skipped:
   - Matches `logout_notification.png`.
   - If `is_fresh_start` is `True`: taps `(450, 900)` to restart and clears `is_fresh_start`.
   - If `is_fresh_start` is `False` (steady state): stops the loop (`stop_event.set()`) **without** tapping `(450, 900)` (avoids kicking a human session).
3. **Game Launch / Foreground Check (`GameLaunchTask.run(screen=screen)`)**:
   - Checks `game_app_large.png` / `game_app_small.png` on `screen`; if found, taps and waits up to `launch_timeout=90s` for `world_btn.png` or `base_btn.png`. If `just_launched`, logs `'launch'` and returns.
   - Otherwise checks `_is_game_ready(screen)` (`world_btn.png` or `base_btn.png` at threshold `0.82`) reusing `screen` (0 extra screenshots). If ready, clears `is_fresh_start`.
4. **Squad State Update (`_update_squad_state(screen)`)**:
   - Searches `quad_leader.png` in `(2, 290, 350, 740)` (default threshold `0.82`). Sets `self.team_state = TeamState.RALLYING` if found else `TeamState.IDLE`, logging state transitions `prev -> curr`.
5. **Priority-Ordered Trigger Scan (`CYCLE_DETECTORS`)**:
   - Scans `screen` in fixed priority order (first match wins, **one action per cycle**):
     | Priority | Task | Template | Threshold | `scan_area` `(x1, y1, x2, y2)` |
     | :--- | :--- | :--- | :--- | :--- |
     | 1 | `dig` | `extravacator_notification.png` | `0.80` | `(600, 1300, 750, 1480)` |
     | 2 | `lucky_gift` | `lucky_gift_notification.png` | `0.82` | `(600, 1300, 750, 1480)` |
     | 3 | `rally` | `party_notification_btn.png` | `0.80` | `(770, 966, 872, 1072)` *(gated on `team_state is TeamState.IDLE`)* |
     | 4 | `congratulations` | `congrats_notification.png` | `0.80` | `(600, 1300, 750, 1480)` |
     | 5 | `help` | `help_btn.png` | `0.82` | `(645, 1060, 960, 1190)` |
   - Logs `[Engine] Trigger matched: {name} at {pos}`, runs `self._task_instances[name].run(trigger_pos=pos)`. On truthy result, increments `Stats` (or sets `team_state = RALLYING` for `rally`), writes SQLite record (`_record_task`), pushes reward photo (`_notify_capture`), and returns.
6. **Stuck-State Fallback (`ExitStuckStateTask.run(screen=screen)`)**:
   - Reached when game isn't ready OR no trigger matched. If recovery returns `False`, sets `stop_event` and notifies Telegram.
7. **Cycle Exception Circuit Breaker (`_game_cycle()`)**:
   - Logs full `traceback.format_exc()`, increments `_consecutive_errors` with `min(2.0 * n, 10.0)`s backoff; at `MAX_CONSECUTIVE_ERRORS = 5`, sets `stop_event` and alerts Telegram. `start_loop()` resets both failure counters.

---

## 3. Module-by-Module Reference

### `core/`
- **`core/engine.py`**: `BotEngine`, `Stats`, `TeamState`, `TASK_MAP` (`help`, `dig`, `lucky_gift`, `launch`, `flower`, `rally`, `congratulations`), `CYCLE_TASKS`, `CYCLE_DETECTORS`. Protects `enabled_tasks`, `_rally_preference` (deep-copied per account from `ACCOUNTS`), and `_dig_strategy` with `self._config_lock`. Propagates `set_photo_notifier`/`set_image_notifier` to all pre-instantiated `_task_instances` and wires them into ad-hoc `_run_task_once()` instances.
- **`core/mumu_driver.py`**: `MuMu12IPC` using `external_renderer_ipc.dll` via `ctypes` + `MuMuManager.exe` CLI.
  - All `subprocess.run()` calls enforce `SUBPROCESS_TIMEOUT = 10`s; `_player_shell()` is guarded by `self._lock` and parses non-zero `errcode` safely.
  - `capture_display()` flips bottom-up RGBA → contiguous BGR, validates `w > 0 and h > 0`, and slices `buffer[:w * h * 4]` before `.reshape((h, w, 4))`.
  - Input methods return `bool`: `tap()` clamps jittered coords to `[0, w-1]/[0, h-1]` and skips `touch_up()` if `touch_down()` fails; `_swipe_path()` guards `steps <= 0` and aborts immediately on first step error.
  - `press_back()` routes through `_player_shell("go_back")` (renderer key events are no-ops on MuMu nx). `close()` is idempotent and calls `nemu_disconnect()`.
- **`core/adb_driver.py`**: `AdbDriver` wrapping `adb connect/shell/exec-out screencap -p`.
  - Enforces `timeout=10.0` on all `subprocess.run()` and `Popen.communicate()` calls; kills and reaps `Popen` on `TimeoutExpired`/error.
  - Auto-reconnects (`_ensure_connection()`) on failures (with one retry in `_run_shell()`).
  - `swipe(..., duration_ms=350, steps=30)` matches `MuMu12IPC.swipe()` signature; `tap()` clamps jittered coords; `close()` is a parity no-op.
- **`core/cancel.py`**: Defines `TaskKilled(Exception)` and module-global `kill_event = threading.Event()`.
- **`core/logger.py`**: `ActivityLogger` (`logs/activity.db` with `PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=10000`, `timeout=10.0`, per-user `user_id` scoping, idempotent `close()`) and `save_capture()` (encodes JPEG quality 85 via `cv2.imencode` to avoid Telegram `Image_process_failed`, catches encoding/I/O errors and returns `None`).

### `tasks/`
- **`tasks/base_task.py`**: `BaseTask` holding `driver`, `TemplateMatcher()`, `OCREngine.shared()`, and notifier callbacks (`_notify`, `_photo_notify`, `_image_notify`).
  - `_raise_if_killed()` and interruptible `_sleep(seconds)` (`kill_event.wait(seconds)`).
  - `wait_and_click(template_path, timeout=10, interval=0.8, scan_area=None, threshold=0.82)` using `time.monotonic()` deadlines and capped sleep steps.
  - `check_exists()`, `check_text_exists()` (both call `_raise_if_killed()`), and `dismiss_popups()`.
- **`tasks/daily_tasks.py`**:
  - **`AllianceHelpTask`**: Taps `trigger_pos` directly or `wait_and_click('help_btn.png', 0.1)`.
  - **`GoToChatTask`**: Checks `send_emoji_btn.png`, taps `(400, 1500)`, opens `chat_alliance_btn.png`; `scrollUp()` calls 5-arg `swipe(450, 400, 450, 1200, 900)`.
  - **`SendChatFlowerTask`**: Opens chat via `GoToChatTask` → optional `chat_alliance_btn.png` (0.82) → `send_emoji_btn.png` → `send_flower_emoji.png` → `send_msg_btn.png` → `go_back_btn.png` (cleans up with `go_back_btn.png` on failure).
  - **`ExitStuckStateTask`**: Single-frame prioritized check: `go_back_btn.png` (0.8) → `base_distance_btn.png` (0.8) → `dialog_continue_btn.png` `(750, 1400, 880, 1580)` → `gather_location_confirm_frame.png` + `gather_location_cancel_btn.png` (0.8; returns `False` if cancel missing) → **healthy check** `base_btn.png`/`world_btn.png` (`0.82`, **skips OCR when healthy**) → `dig_result_page_close_btn.png` `(787, 144, 882, 248)` → `share_location_close_btn.png` `(776, 252, 874, 354)` → OCR `'跳過'` via `get_text_position()` → OCR `'任意位置'` `(300, 1400, 500, 1500)` tapping `(810, 1420)` → `shop_btn.png` + `shop_exit_btn.png` (1s).
  - **`GameLaunchTask`**: Resets `just_launched = False`, checks `game_app_large.png`/`game_app_small.png`, polls `_is_game_ready()` (`world_btn.png` or `base_btn.png`, `0.82`) up to `launch_timeout=90s`.
  - **`DigTask`**: Uses `GameObjectDetector(models/dig_model.onnx)` (`0=Drone`, `1=Excavator`).
    1. `run_new()` returns `False` immediately if `trigger_pos` and notification icon are absent.
    2. `navigate_to_dig_location(max_nav_attempts=3, timeout=90s)`: opens chat, searches `location_share_frame.png` (dismissing `notification_close_btn.jpg`, scrolling up), polls up to 3s for dig object; exits chat with `go_back_btn.png` on failure.
    3. `go_to_dig(max_attempts=3, timeout=45s)`: taps YOLO box center (fallback `(450, 740)`), polls `dig_btn.png`/`fix_btn.png` (`threshold=0.85`, `(200, 800, 700, 1500)`), clicks `send_out_btn.png` (7s).
    4. `wait_and_collect_gift(pre_tap_times=15, timeout=300s)`:
       - `pre_tap`: filters white pixels (`[240,240,245]..[255,255,255]`) in `(370, 600, 510, 770)`, OCRs countdown via `get_counter_seconds(max_wait=60s)` + regex `extract_digits_from_txts()` (`HH:MM:SS`, `MM:SS`, plain seconds), sleeps to `<=5s`, pre-taps `(445, 730)` 15×.
       - `check_and_tap`: polls `gift_available.png` (`interval=0.07s`) in `(370, 600, 510, 770)`, checks `share_btn.png`/`DigType.UN` every 10 rounds.
    5. `determine_result()`: checks `dig_result_double.png`/`dig_result_normal.png`, saves capture, closes result/share popups. Only triggers `SendChatFlowerTask` and returns `True` when `determine_result()` succeeds.
  - **`LuckyGiftTask`**: Notification → `lucky_gift_share_frame.png` (5s) → `gift_open_btn.png` (5s) → optional `like_btn.png` (2s) → `save_capture(..., prefix='lucky_gift')` → `lucky_gift_list_exit.jpg` → `go_back_btn.png` (unwinds with `go_back_btn.png` on failure).
  - **`JoinRallyTask`**: Short-circuits if `_has_enabled_preference()` is `False`. Taps `trigger_pos` → `_wait_for_war_page(timeout=2.0)` polling `go_back_btn.png` (0.8; aborts without OCR if War page doesn't open) → `analyze_rally_info()` scans 2 rally cards `(30, 225, 862, 615)` and `(36, 644, 860, 1025)` (max 3 attempts/slot, regex `r'Lv\.?\s*(\d+)'`, checks `join_party_btn.png`). Selection prefers whitelisted leaders, then ZB > DW > DE within configured `level` caps. Taps matched `join_party_btn` coords (fallback `(460, 460)`/`(460, 870)`) → `send_out_btn.png` (5s); on timeout dismisses `'名片'` profile card (`(200, 0, 350, 100)` → tap `(850, 25)` & `(50, 1500)`) and clicks `go_back_btn.png`.
  - **`CongratulationsTask`**: Taps `congrats_notification.png` `(600, 1300, 750, 1480)` → `congrats_btn.png` (5s).

### `vision/`
- **`vision/matcher.py`**: `TemplateMatcher` (`find_template`, `find_all_templates`) with mtime-validated thread-safe grayscale/BGR cache, `None`/empty/channel guards before `cv2.cvtColor`, clamped ROIs (`_clamp_roi`), template-size bounds check, and accurate `scale != 1.0` offset math.
- **`vision/ocr.py`**: `OCREngine` lazy singleton wrapping RapidOCR 3.x with `_load_lock` and `_infer_lock`, clamped `_crop_image()`, `_box_to_xyxy()` polygon normalization, and `[OCR] ... area=... (x.xxs) -> [...]` diagnostic logging.
- **`vision/detector.py`**: `GameObjectDetector` with process-wide cached ONNX `InferenceSession` + per-session lock, available-provider filtering (`CUDA -> DML -> CPU`) with guarded `ort.preload_dlls()`, letterbox preprocessing, clamped boxes, `cv2.dnn.NMSBoxes(iou_thres=0.45)`, and descending confidence sort.
- **`vision/annotate.py`**: `annotate_coordinates(img, step=100)` draws a non-mutating 100px green grid overlay for `/screenshot`.

### `telegram_controller.py`, `main.py`, `config.py`, `tools/`, `tests/`
- **`telegram_controller.py`**: PTB v21 async controller with `TELEGRAM_CHAT_ACCESS` IAM (`'admin'` or list of `user_id`s) + legacy `TELEGRAM_ALLOWED_CHATS`, per-chat `/setuser` routing, `_engine_cmds` / `_driver_cmds` guards on all commands (including `/resetstats`, `/setde`, `/setdw`, `/setzb`, `/setzbwhitelist`, `/setdig`, `/ocr`, `/status`), input bounds (`/tap`/`/swipe` coords `0..4096`, swipe `50..10000`ms, `/history` `1..20`), `asyncio.to_thread` offloading for all blocking I/O and driver ops, `_on_error` handler, exponential-backoff reconnect in `_run()`, and `_loop_lock`-guarded `send_message`/`send_image`/`send_capture`.
- **`main.py`**: Per-account `try/except` initialization via `build_driver()`, single OCR warmup, Telegram or headless startup, and `try/finally` `_shutdown()` cleanup (`exit_event`, thread join, `logger.close()`, `driver.close()`).
- **`config.py` / `config.example.py`**: `config.py` is gitignored and holds local emulator paths, account configs (`ACCOUNTS`, `rally_preference`, `dig_strategy`), Telegram bot token, and chat IAM. Never commit `config.py` or copy secrets from it.
- **`tools/`**: Standalone capture, perf benchmarking, and annotation utilities (`capture_tool.py`, `detect_dig.py`, `driver_test.py`, `perf_test.py`, `photo_annotator.py`).
- **`tests/`**: 128 unit tests across 9 modules (`test_annotate`, `test_cancel`, `test_daily_tasks`, `test_drivers`, `test_engine`, `test_logger`, `test_ocr`, `test_telegram`, `test_vision`) — fully mocked, no emulator or network required. Run with:
  ```powershell
  .\venv\Scripts\python.exe -m unittest discover -s tests -v
  ```

---

## 4. Cross-Module Contracts, Invariants & Gotchas

1. **`OCREngine.get_text_position()` return contract**: Always returns `[min_x, min_y, max_x, max_y]` (4 `int`s in full-image coordinates) or `None`. RapidOCR 3.x returns `result.boxes` as a `(N, 4, 2)` `np.ndarray` — **never** write `result.boxes or []` (raises `ValueError` on NumPy truthiness) or index `box[0]`/`box[2]` as scalars without `_box_to_xyxy()`.
2. **`GameObjectDetector.detect()` contract**: Returns `list[dict]` sorted by **descending `confidence`** after NMS, each `{"class_id": int, "confidence": float, "box": [x1, y1, x2, y2]}`. Class IDs for `dig_model.onnx`: `0 = Drone`, `1 = Excavator`.
3. **Healthy-screen threshold alignment (`0.82`)**: `GameLaunchTask._is_game_ready()` and `ExitStuckStateTask.run()` MUST use the same threshold (`0.82`) for `base_btn.png` / `world_btn.png`. A stricter threshold in `ExitStuckStateTask` causes healthy screens to fall through into full-screen OCR every cycle.
4. **Driver parity (`swipe` & `close`)**: Both `AdbDriver` and `MuMu12IPC` accept `swipe(x1, y1, x2, y2, duration_ms=..., steps=30)`, return `bool` from input methods, and expose idempotent `close()`.
5. **`set_image_notifier` + `send_image(None)` pairing**: `BotEngine` propagates `set_image_notifier` to tasks (`DigTask` may pass a failed `screenshot()`), so `TelegramController.send_image()` MUST retain its `img is None or img.size == 0` guard.
6. **Logout before launch check**: `_detect_logout(screen)` MUST stay ahead of `GameLaunchTask.run(screen=screen)` in `_cycle_tasks()`, because a logout popup obscures `world_btn.png`/`base_btn.png`.
7. **Secrets hygiene**: Keep real tokens, chat IDs, and personal configs strictly inside gitignored `config.py`; keep `config.example.py` schema-aligned (`SCREEN_WIDTH = 900`, `SCREEN_HEIGHT = 1600`, `dig_strategy`, `whitelist: []`).

---

## 5. Known Limitations & Phase 2 Backlog

- **Global `kill_event` (`core/cancel.py`)**: Still a process-wide singleton. In multi-account setups, `/kill` on Account A affects Account B, and Account B's `_game_cycle()` clears `kill_event`. Planned fix: per-`BotEngine` cancellation tokens passed into tasks.
- **Trigger-match recovery bypass (`core/engine.py:550-577`)**: If a `CYCLE_DETECTORS` template matches persistently while `task.run()` returns `False`, `_cycle_tasks()` returns early without running `ExitStuckStateTask` and can starve lower-priority triggers (`help` is last). Planned fix: per-trigger failure counters + cooldowns and escalating recovery.
- **No frozen/black-frame watchdog or rotating file logs**: Neither driver rejects all-black/frozen frames; ctypes DLL calls have no external watchdog timeout; logs go to stdout only (no rotating log file).
- **No unified `ScreenState` classifier / `try/finally` unwinding**: Multi-step tasks handle cleanup ad hoc via `go_back_btn.png` rather than a shared screen-state machine with guaranteed unwind on failure or cancellation.
- **Standalone tools & `host-setup.ps1`**: Offline scripts in `tools/` (`detect_dig.py`, `capture_tool.py`, `driver_test.py`, `perf_test.py`) and hardcoded WSL IP/firewall rules in `host-setup.ps1` remain uncleaned.
