# Last War: Survival WSL Automation Toolkit

Modular, lightweight automation toolkit tailored for Windows Android Emulators,
driven either over ADB (WSL2-friendly) or directly through MuMu Player's IPC.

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
- `core/`: Low-overhead screencap and human-like input tap/swipe drivers
  (`adb_driver.py`, `mumu_driver.py`).
- `vision/`: Normalized cross-correlation template matching.
- `tasks/`: Composable daily task workflows (Alliance Tech, Resource harvesting).
- `tools/`: Screenshot capture tool for quick asset sampling.
- `assets/`: Sub-images for template matching.
- `config.py`: Host ADB bridge IP and resolution configurations.

## Drivers
Each account picks its driver with the `driver` key in `config.py`:

- `'adb'` (default) — connects to `device_id`, e.g. `172.29.160.1:5555`.
- `'mumu'` — talks to `external_renderer_ipc.dll` directly, so no ADB bridge is
  needed. Give it the emulator's `simulator_index` (0-based, as used by
  `MuMuManager.exe -v <index>`); the emulator folder comes from the top-level
  `MUMU_SIMULATOR_FOLDER`.

```python
ACCOUNTS = [
    {'user_id': 'player1', 'driver': 'mumu', 'simulator_index': 0},
    # {'user_id': 'player2', 'driver': 'adb', 'device_id': '172.29.160.1:5555'},
]
```

MuMu IPC capture is roughly two orders of magnitude faster than `adb exec-out
screencap` (~8 ms vs ~700 ms per frame), which is the main reason to prefer it.
Smoke-test the MuMu path on its own with `python -m core.mumu_driver` — it
connects, grabs one frame and saves it.

## Quickstart
1. `pip install -r requirements.txt`
2. Run `python3 tools/capture_tool.py` to get standard frames and slice buttons into `assets/`.
3. Run `python3 main.py`.

## Telegram Remote Control
1. Create a bot with [@BotFather](https://t.me/BotFather) and copy its token.
2. Set `TELEGRAM_BOT_TOKEN` in `config.py`.
3. Run `python3 main.py` and send any message to your bot — it replies with your chat id.
4. Add that id to `TELEGRAM_ALLOWED_CHATS` in `config.py` and restart.

Commands: `/status`, `/screenshot`, `/capture [prefix]`, `/ocr [text]`,
`/run <help|dig|lucky_gift|launch|flower>`, `/pause`, `/resume`, `/stop`, `/start`,
`/kill`, `/stats`, `/report`, `/history [n]`, `/record <id>`, `/tap <x> <y>`,
`/swipe <x1> <y1> <x2> <y2> [ms]`, `/back`, `/help`.

## Activity Log
Every completed help/dig/lucky-gift task and every actual game launch is stored in
the SQLite database `logs/activity.db` (table `activity`: `id`, `time`, `event`,
`capture`). The reward screen is captured right after the gift is collected and
saved to `dig_captures/` (`dig_*.jpg` / `lucky_gift_*.jpg`); the record references
it by file name.

Example query:
`sqlite3 logs/activity.db "SELECT * FROM activity ORDER BY id DESC LIMIT 10;"`

## Tests
Dry-run tests (fake screen, no device/Telegram): `venv/bin/python -m unittest discover -s tests -v`.
