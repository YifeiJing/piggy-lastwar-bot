# -*- coding: utf-8 -*-
import os
import queue
import threading
import time
from enum import Enum

from config import ASSETS_DIR, ACCOUNTS
from core.adb_driver import AdbDriver
from core.cancel import TaskKilled, kill_event
from core.logger import ActivityLogger
from tasks.daily_tasks import (
    AllianceHelpTask,
    DigTask,
    ExitStuckStateTask,
    GameLaunchTask,
    LuckyGiftTask,
    SendChatFlowerTask,
    JoinRallyTask,
    CongratulationsTask
)
from vision.matcher import TemplateMatcher
from vision.ocr import OCREngine

TASK_MAP = {
    'help': AllianceHelpTask,
    'dig': DigTask,
    'lucky_gift': LuckyGiftTask,
    'launch': GameLaunchTask,
    'flower': SendChatFlowerTask,
    'rally': JoinRallyTask,
    'congratulations': CongratulationsTask
}

# Tasks that participate in the automatic cycle and can be toggled on/off.
# 'launch' is not included — it always runs at the top of every cycle.
CYCLE_TASKS = frozenset({'help', 'dig', 'lucky_gift', 'rally', 'congratulations'})

# Priority-ordered trigger detection for the automatic cycle: task name →
# notification template + match threshold (mirrors what each task uses).
# A single screenshot drives the decision; the first matching task acts and
# the cycle ends so the next pass rescans a settled screen.
CYCLE_DETECTORS = (
    ('dig',        'extravacator_notification.png', 0.8, (600,1300,750,1480)),  # scan area for dig notification
    ('lucky_gift', 'lucky_gift_notification.png',   0.82, (600,1300,750,1480)),  # scan area for lucky gift notification
    ('rally',     'party_notification_btn.png',    0.8, (770, 966, 872, 1072)),
    ('congratulations', 'congrats_notification.png', 0.8, (600,1300,750,1480)),
    ('help',       'help_btn.png',                  0.82, (645,1060,960,1190)),  # scan area for help notification
)

class TeamState(Enum):
    UNKNOWN = 0
    DIGGING = 1
    IDLE = 2
    RALLYING = 3
    MOVING = 4


team_states = [TeamState.UNKNOWN for i in range(4)]

class Stats:
    def __init__(self):
        self.alliance_help_count = 0
        self.dig_count = 0
        self.lucky_gift_count = 0
        self.congratulations_count = 0
    def format_stats(self) -> str:
        return (
            f"Alliance Help Executed: {self.alliance_help_count}\n"
            f"Digging Executed: {self.dig_count}\n"
            f"Lucky Gift Collected: {self.lucky_gift_count}\n"
            f"Congratulations Gifts Collected: {self.congratulations_count}"
        )

    def print_stats(self):
        print("==========================================")
        print("                Stats Report               ")
        print("==========================================")
        print(self.format_stats())
    
    def reset(self):
        self.alliance_help_count = 0
        self.dig_count = 0
        self.lucky_gift_count = 0
        self.congratulations_count = 0

class BotEngine:
    """Controllable game loop: pause/stop events + a queue for remotely
    requested tasks. The loop thread never exits; /stop only halts the
    automatic cycle so manual /run commands still work."""

    def __init__(self, driver: AdbDriver, cycle_interval: float = 3.0,
                 logger: ActivityLogger = None, user_id: str = '',
                 enabled_tasks=None):
        self.user_id = user_id
        self.driver = driver
        self.stats = Stats()
        self.enabled_tasks: set = set(enabled_tasks) if enabled_tasks is not None else set(CYCLE_TASKS)
        self.cycle_interval = cycle_interval
        self.logger = logger or ActivityLogger(user_id=user_id)
        self.command_queue = queue.Queue()
        self.stop_event = threading.Event()   # set = auto loop stopped
        self.pause_event = threading.Event()  # set = paused
        self.exit_event = threading.Event()   # set = process shutdown
        self.stop_event.set()                 # start in stopped state; /start to begin
        self.ocr_engine = OCREngine.shared()
        self.matcher = TemplateMatcher()
        self.is_fresh_start = False
        self.current_task = None
        self._notifier = None
        self._photo_notifier = None
        self._image_notifier = None
        self._thread = None
        self.team_state = TeamState.IDLE
        self._rally_preference = []
        for acc in ACCOUNTS:
            if user_id == acc['user_id']:
                self._rally_preference = acc.get('rally_preference', [])
        # create all task instances here
        self._task_instances = {name: TASK_MAP[name](self.driver) for name in TASK_MAP}
        self._task_instances['rally']._rally_preference = self._rally_preference
        self._task_instances['dig'].dig_strategy = acc.get('dig_strategy', 'check_and_tap')
        for task in self._task_instances.values():
            task.set_notifier(self._notify)
            task.set_photo_notifier(self._photo_notifier)
            task.set_image_notifier(self._image_notifier)

    # ---- remote control API ----

    def set_notifier(self, fn):
        """fn(text) is called on engine events (logout, task results...)."""
        self._notifier = fn

    def set_photo_notifier(self, fn):
        """fn(name, capture_name) is called when a reward capture is saved."""
        self._photo_notifier = fn

    def set_image_notifier(self, fn):
        """fn(name, img) is called."""
        self._image_notifier = fn

    def set_cycle_interval(self, v):
        self.cycle_interval = v

    def get_cycle_interval(self):
        return self.cycle_interval
    
    @property
    def status(self) -> str:
        if self.pause_event.is_set():
            return 'PAUSED'
        if self.stop_event.is_set():
            return 'STOPPED'
        return 'RUNNING'

    def start(self):
        """Spawn the engine loop thread."""
        """Spwan a new thread every time"""
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name='bot-engine', daemon=True)
        self._thread.start()

    def wait(self):
        """Block until the engine thread ends (Ctrl+C to exit)."""
        try:
            while self._thread and self._thread.is_alive():
                self._thread.join(timeout=1)
        except KeyboardInterrupt:
            self.exit_event.set()
            if self._thread:
                self._thread.join(timeout=5)

    def set_rally_preference(self, preference: list):
        """Set the rally preference for the JoinRallyTask."""
        self._rally_preference = preference
        if 'rally' in self._task_instances:
            self._task_instances['rally']._rally_preference = preference

    def set_DE_preference(self, enabled: bool, level: int):
        """Set the rally preference for Doom Elite (DE)."""
        for pref in self._rally_preference:
            if pref['name'] == 'DE':
                pref['enabled'] = enabled
                pref['level'] = level
                self._notify(f"Rally preference updated: DE - Enabled: {enabled}, Level: {level}")
                break

    def set_DW_preference(self, enabled: bool, level: int):
        """Set the rally preference for Doom Walker (DW)."""
        for pref in self._rally_preference:
            if pref['name'] == 'DW':
                pref['enabled'] = enabled
                pref['level'] = level
                self._notify(f"Rally preference updated: DW - Enabled: {enabled}, Level: {level}")
                break

    def set_ZB_whitelist(self, enabled: bool, name: str):
        """Set the whitelist preference for ZB rally"""
        for pref in self._rally_preference:
            if pref['name'] == 'ZB':
                if enabled:
                    found_name = False
                    if name in pref['whitelist']:
                        break
                    pref['whitelist'].append(name)
                else:
                    if name in pref['whitelist']:
                        pref['whitelist'].remove(name)
                self._notify(f"Rally preference updated: ZB - whitelist: {','.join(pref['whitelist'])}")


    def set_ZB_preference(self, enabled: bool, level: int):
        """Set the rally preference for Zombie Boss (ZB)."""
        for pref in self._rally_preference:
            if pref['name'] == 'ZB':
                pref['enabled'] = enabled
                pref['level'] = level
                self._notify(f"Rally preference updated: ZB - Enabled: {enabled}, Level: {level}")
                break
    
    def set_dig_strategy(self, strategy: str):
        """Set the dig strategy for the DigTask."""
        if strategy not in ['check_and_tap', 'pre_tap']:
            self._notify(f"❌ Invalid dig strategy: {strategy}. Must be 'check_and_tap' or 'pre_tap'.")
            return
        self._task_instances['dig'].dig_strategy = strategy
        self._notify(f"✅ Dig strategy updated to: {strategy}")
    
    def format_tasks(self) -> str:
        lines = []
        for name in sorted(CYCLE_TASKS):
            icon = '✅' if name in self.enabled_tasks else '❌'
            desc = ''
            if name == 'rally':
                # print the rally preference level if enabled
                if self._rally_preference:
                    levels = [f"{pref['name']} (Lv {pref['level']}) {('whitelist: '+','.join(pref['whitelist'])) if pref['whitelist'] is not None else ''}" for pref in self._rally_preference if pref.get('enabled', False)]
                    if levels:
                       desc = f" - {', '.join(levels)} enabled"
            elif name == 'dig':
                # print the dig strategy if enabled
                desc = f" - Strategy: {self._task_instances['dig'].dig_strategy}"

            lines.append(f'{icon} {name} {desc}')
            

        return 'Cycle tasks:\n' + '\n'.join(lines)
    
    def format_settings(self) -> str:
        lines = [
            f"User ID: {self.user_id}",
            f"Driver: {type(self.driver).__name__}",
            f"Cycle Interval: {self.cycle_interval:.1f}s",
            f"Status: {self.status}",
            self.format_tasks(),
        ]
        return '\n'.join(lines)
    
    def start_loop(self):
        if not self.stop_event.is_set() and not self.pause_event.is_set():
            self._notify('ℹ️ Auto loop is already running.')
            return
        self.stop_event.clear()
        self.pause_event.clear()
        self.is_fresh_start = True
        self._notify('▶️ Auto loop started.')
        # Show current settings
        self._notify(self.format_settings())

    def stop_loop(self):
        if self.stop_event.is_set():
            self._notify('ℹ️ Auto loop is already stopped.')
            return
        self.stop_event.set()
        self._notify('⏹️ Auto loop stopped. Send /start to resume.')

    def pause(self):
        if self.pause_event.is_set() or self.stop_event.is_set():
            self._notify('ℹ️ Auto loop is not running.')
            return
        self.pause_event.set()
        self._notify('⏸️ Paused. Send /resume to continue.')

    def resume(self):
        if not self.pause_event.is_set():
            self._notify('ℹ️ Auto loop is not paused.')
            return
        self.pause_event.clear()
        self._notify('▶️ Resumed.')

    def run_task(self, name: str):
        if name not in TASK_MAP:
            self._notify(f"❓ Unknown task '{name}'. Available: {', '.join(TASK_MAP)}")
            return
        self.command_queue.put(('run', name))
        self._notify(f"🕒 Task '{name}' queued — it will run when the current task finishes.")

    def enable_task(self, name: str):
        if name not in CYCLE_TASKS:
            self._notify(f"❓ '{name}' is not a cycle task. Toggleable: {', '.join(sorted(CYCLE_TASKS))}")
            return
        self.enabled_tasks.add(name)
        self._notify(f"✅ Cycle task '{name}' enabled.")

    def disable_task(self, name: str):
        if name not in CYCLE_TASKS:
            self._notify(f"❓ '{name}' is not a cycle task. Toggleable: {', '.join(sorted(CYCLE_TASKS))}")
            return
        self.enabled_tasks.discard(name)
        self._notify(f"⏸️ Cycle task '{name}' disabled.")

    def kill_task(self):
        """Abort the currently running task (dead-loop rescue).

        Sets the kill event; the task raises TaskKilled at its next
        check_exists/wait_and_click call and the engine keeps running."""
        if self.current_task is None:
            self._notify('ℹ️ No task is currently running.')
            return
        kill_event.set()
        self._notify('🗡️ Kill signal sent — the task will abort at its next screen check.')

    def reset_stats(self):
        self.stats.reset()
        # self._notify('ℹ️ Stats reset.')
    # ---- internals ----

    def _notify(self, text: str):
        print(f"[TG] {text}")
        if self._notifier:
            try:
                self._notifier(text)
            except Exception as e:
                print(f"[-] Notifier error: {e}")

    def _loop(self):
        print("[*] Bot engine loop started.")
        while not self.exit_event.is_set():
            # While stopped or paused, only service queued commands.
            while (self.stop_event.is_set() or self.pause_event.is_set()) and not self.exit_event.is_set():
                self._drain_commands()
                time.sleep(0.5)
            self._drain_commands()
            self._game_cycle()
            if not (self.stop_event.is_set() or self.pause_event.is_set()):
                self._sleep(self.cycle_interval)
        print("[*] Bot engine loop exited.")

    def _sleep(self, seconds: float):
        end = time.time() + seconds
        while time.time() < end and not self.exit_event.is_set():
            if self.stop_event.is_set() or self.pause_event.is_set():
                return
            time.sleep(min(0.5, end - time.time()))

    def _drain_commands(self):
        while True:
            try:
                action, name = self.command_queue.get_nowait()
            except queue.Empty:
                return
            if action == 'run':
                self._run_task_once(name)

    def _run_task_once(self, name: str):
        kill_event.clear()
        if name == 'rally':
            task = TASK_MAP[name](self.driver, self._rally_preference)
        else:
            task = TASK_MAP[name](self.driver)
        self.current_task = name
        self._notify(f"▶️ Starting task: {name}")
        try:
            result = task.run()
            if result:
                self._record_task(name, task)
                self._notify_capture(name, task)
            self._notify(f"✅ Task '{name}' {'succeeded.' if result else 'failed.'}")
        except TaskKilled:
            self._notify(f"🗡️ Task '{name}' killed.")
        except Exception as e:
            self._notify(f"❌ Task '{name}' error: {e}")
        finally:
            self.current_task = None

    def _record_task(self, name: str, task):
        """Append a completion record to the activity log."""
        if name == 'help':
            self.logger.log_help()
        elif name == 'dig':
            self.logger.log_dig(getattr(task, 'last_capture_id', None))
        elif name == 'lucky_gift':
            self.logger.log_lucky_gift(getattr(task, 'last_capture_id', None))
        elif name == 'rally':
            self.logger.log_rally(getattr(task, 'last_join_info', None))
        elif name == 'congratulations':
            self.logger.log_congratulations(getattr(task, 'last_capture_id', None))
        elif name == 'launch':
            # Only record when the game was actually started, not every
            # cycle's "already running" check.
            if getattr(task, 'just_launched', False):
                self.logger.log_launch()

    def _notify_capture(self, name: str, task):
        """Send the task's reward capture to the user (photo notifier)."""
        capture = getattr(task, 'last_capture_id', None)
        if not capture or not self._photo_notifier:
            return
        try:
            self._photo_notifier(name, capture)
        except Exception as e:
            print(f"[-] Photo notifier error: {e}")

    def _game_cycle(self):
        kill_event.clear()
        self.current_task = 'auto cycle'
        try:
            self._cycle_tasks()
        except TaskKilled:
            self._notify('🗡️ Running task killed.')
        except Exception as e:
            self._notify(f'Caught error: {e}')
        finally:
            self.current_task = None

    def _update_squad_state(self, screen):
        pos = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'quad_leader.png'), scan_area=(2, 290, 350, 740))
        if pos:
            self.team_state = TeamState.RALLYING
        else:
            self.team_state = TeamState.IDLE

    def _cycle_tasks(self):
        """One detection pass on a SINGLE screenshot (~0.7s each, so screenshots
        dominate idle time). The frame decides game launch, logout, which cycle
        task triggers, and the stuck check. The first matching task acts and the
        cycle ends, so the next pass rescans a settled screen (tasks re-screenshot
        internally while they navigate)."""
        kill_event.clear()
        screen = self.driver.screenshot()
        if screen is not None:
            launch_task = GameLaunchTask(self.driver)
            if launch_task.run(screen=screen):
                if launch_task.just_launched:
                    self._record_task('launch', launch_task)
                    # self._sleep(20)
                    return
                # Game is in the foreground — the frame can carry dialogs and
                # task triggers. (Scan areas assume the game screen's
                # resolution, so detection only runs here.)
                if self._detect_logout(screen):
                    self.stats.print_stats()
                    self.driver.tap(450, 900)
                    if not self.is_fresh_start:
                        self.stop_event.set()
                        self._notify('⚠️ Logout detected — auto loop stopped. Send /start to resume.')
                    else:
                        self._notify('⚠️ Logout detected — restarting game.')
                        self.is_fresh_start = False
                    return
                else:
                    self.is_fresh_start = False
                self._update_squad_state(screen)
                for name, asset, threshold, scan_area in CYCLE_DETECTORS:
                    if name not in self.enabled_tasks:
                        continue
                    if name == 'rally' and self.team_state is not TeamState.IDLE:
                        continue
                    pos = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, asset), threshold, scan_area=scan_area)
                    if not pos:
                        continue

                    task = self._task_instances[name]
                    if task.run(trigger_pos=pos):
                        if name == 'help':
                            self.stats.alliance_help_count += 1
                        elif name == 'dig':
                            self.stats.dig_count += 1
                        elif name == 'lucky_gift':
                            self.stats.lucky_gift_count += 1
                        elif name == 'rally':
                            self.team_state = TeamState.RALLYING
                        elif name == 'congratulations':
                            self.stats.congratulations_count += 1
                        self._record_task(name, task)
                        self._notify_capture(name, task)
                    return  # one action per cycle; next cycle rescans
            # Game not in the foreground and the icon wasn't found: fall
            # through — the stuck check on this frame stops the loop, same
            # as before.

            exit_stuck_task = ExitStuckStateTask(self.driver)
            if not exit_stuck_task.run(screen=screen):
                self.stats.print_stats()
                self.stop_event.set()
                self._notify('⚠️ Stuck state detected and recovery failed — auto loop stopped. Send /start to resume.')

    def _detect_logout(self, screen) -> bool:
        if screen is None:
            return False
        pos = self.matcher.find_template(screen, os.path.join(ASSETS_DIR, 'logout_notification.png'))
        if pos:
            print('Detected logout state...')
            return True
        return False

    def _detect_stuck(self) -> bool:
        img = self.driver.screenshot()
        if img is None:
            return False
        matcher = TemplateMatcher()
        pos_base = matcher.find_template(img, os.path.join(ASSETS_DIR, 'base_btn.png'))
        pos_world = matcher.find_template(img, os.path.join(ASSETS_DIR, 'world_btn.png'))
        if not pos_base and not pos_world:
            return True
        return False
