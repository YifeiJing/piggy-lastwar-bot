# -*- coding: utf-8 -*-
"""Minimal standalone bot loop for ALT accounts (mode == 'alt' in config.ACCOUNTS).

Every interval_hours (default 5h, first cycle immediately at startup):
  1. Launch Last War and wait until the game home screen is ready.
  2. Run GatherGoldTask using the account's gather_preference.
  3. Tap base_btn.png to enter Base view.
  4. Tap the configured base gold mine coordinate (gold_mine_pos) and optional purple mine (purple_mine_pos).
  5. Close the Last War app (guaranteed via try/finally).

Configuration lives in config.py (ACCOUNTS entries with 'mode': 'alt'),
while all runtime outputs remain strictly separated from main.py:
  - logs_alt/alt_bot.log
  - logs_alt/activity.db
  - logs_alt/squad_<user_id>_<sid>.png
  - dumps_alt/ & dumps_alt/captures/
"""
import argparse
from datetime import datetime, timedelta
import inspect
import json
import math
import os
import re
import signal
import sys
import threading
import time
import traceback
from typing import Callable, List, Optional, Sequence, Tuple
import urllib.request

import cv2
import numpy as np

import config
from core.adb_driver import AdbDriver
from core.alt_schedule import (
    ALT_SETTINGS_FILENAME,
    DEFAULT_ALT_DONATE_RMD_COUNT,
    DEFAULT_ALT_DONATE_RMD_INTERVAL,
    apply_alt_settings_to_account as _shared_apply_alt_settings_to_account,
    collapse_merged_entries as _shared_collapse_merged_entries,
    combine_schedule_reasons as _shared_combine_schedule_reasons,
    format_alt_stats_report_pure as _shared_format_alt_stats_report,
    is_finite_number as _shared_is_finite_number,
    is_vs_schedule_entry as _shared_is_vs_schedule_entry,
    load_scheduled_entries_and_gap as _shared_load_scheduled_entries_and_gap,
    merge_scheduled_entries as _shared_merge_scheduled_entries,
    normalize_alt_donate_config as _shared_normalize_alt_donate_config,
    normalize_schedule_entries as _shared_normalize_schedule_entries,
    reconcile_alt_settings_baseline as _shared_reconcile_alt_settings_baseline,
    skip_next_alt_cycle_pure as _shared_skip_next_alt_cycle,
    strip_feature_from_entries as _shared_strip_feature_from_entries,
    strip_reason_from_entries as _shared_strip_reason_from_entries,
)
from core.atomic_io import (
    atomic_write_json as _atomic_write_json,
    write_supervisor_busy as _shared_write_supervisor_busy,
)
from core.cancel import TaskKilled
from core.driver_factory import build_driver as _factory_build_driver
from core.gather_levels import (
    DEFAULT_GATHER_LEVEL_RANGE,
    DEFAULT_GATHER_LEVELS,
    GATHER_LEVEL_CONFIG_KEYS,
    extract_gather_levels,
    has_gather_level_config,
)
from core.shield_schedule import (
    format_shield_log_info as _format_shield_log_info,
    parse_shield_result as _parse_shield_result,
)
from core.telegram_iam import recipient_chat_ids_for_user as _shared_recipient_chat_ids
from core.logger import (
    CAPTURE_RETENTION_DAYS,
    ActivityLogger,
    cleanup_old_files,
    prune_activity_db,
    setup_file_logging,
)
from tasks.daily_tasks import (
    DISPATCH_BADGES_AREA,
    DISPATCH_SQUAD_SLOTS,
    ExitStuckStateTask,
    GameLaunchTask,
    GatherGoldTask,
    RecallGatheringSquadTask,
    parse_hms_seconds,
    read_sidebar_status_and_remaining,
)
from tasks.shield_task import (
    ActivateShieldTask,
    ShieldStateStore,
    compute_next_shield_entries,
    extract_account_shield_config,
    normalize_shield_config,
    resolve_due_shield_slot,
)
from tasks.dsb_records_task import (
    DSBBaseRelocatedError,
    DSBRecordsError,
    DSBRecordsStateStore,
    DSBRecordsTask,
    cleanup_old_dsb_records,
    compute_next_dsb_entries,
    is_in_dsb_gather_guard,
    normalize_dsb_config,
    resolve_due_dsb_slot,
)
from tasks.vs_records_task import (
    JST,
    WEEKDAY_NAMES_EN,
    VSBaseRelocatedError,
    VSRecordsError,
    VSRecordsStateStore,
    VSRecordsTask,
    cleanup_old_vs_records,
    compute_next_vs_entries,
    is_in_vs_gather_guard,
    normalize_vs_config,
    resolve_due_vs_slot,
    to_jst,
)
from vision.matcher import TemplateMatcher, _to_gray
from vision.ocr import OCREngine, _box_to_xyxy, _crop_image


EXIT_ALT_RESCHEDULE = 44
EXIT_ALT_ERROR_RETRY = 45
DEFAULT_ALT_SIMULATOR_INDEX = 2
DEFAULT_ALT_DRIVER = 'mumu'
DEFAULT_ALT_GAME_PACKAGE = 'com.fun.lastwar.gp'
DEFAULT_ALT_INTERVAL_HOURS = 5.0
DEFAULT_ALT_LAUNCH_TIMEOUT = 90.0
DEFAULT_ALT_POST_LAUNCH_DELAY = 3.0
ALT_MAINTENANCE_DELAY_SECONDS = 1800.0  # 30 minutes
ALT_MAINTENANCE_CONFIRM_WAIT_SECONDS = 120.0  # 2 minutes
ALT_MAINTENANCE_OCR_KEYWORDS = (
    '維護', '维护', '更新', 'maintenance',
    '斷開連接', '断开连接', '重新啟動', '重新启动', 'disconnected',
)
ALT_MAINTENANCE_OCR_SCAN_AREA = (80, 450, 820, 1250)
ALT_MAINTENANCE_CONFIRM_KEYWORDS = ('確定', '确定', '確認', '确认', 'confirm', 'ok')
ALT_MAINTENANCE_CONFIRM_SCAN_AREA = (150, 700, 750, 1250)
DEFAULT_ALT_MAINTENANCE_CONFIRM_POS = (450, 960)
DEFAULT_ALT_POST_BASE_DELAY = 7.0
DEFAULT_ALT_POST_MINE_DELAY = 3.0
DEFAULT_ALT_DISPATCH_SETTLE_DELAY = 1.0
DEFAULT_ALT_POST_GATHER_WAIT = 120.0
DEFAULT_ALT_MIN_REMAINING_BUFFER = 120.0
DEFAULT_ALT_MIN_SCHEDULE_DELAY = 300.0
MIN_VALID_GATHER_SECONDS = 60.0
SCHEDULE_MERGE_GAP_SECONDS = 900.0
SIDEBAR_SQUAD_SCAN_AREA = (10, 340, 115, 760)
SIDEBAR_TIMER_SCAN_AREA = (90, 300, 270, 820)
DEFAULT_BASE_RELOCATED_CONFIRM_POS = (449, 888)
CHAT_BAR_POS = (400, 1500)
CHAT_TOP_TAB_AREA = (0, 115, 900, 205)
CHAT_PRIVATE_LIST_AREA = (150, 300, 880, 1430)
BASE_RELOCATED_POPUP_TEMPLATE = 'base_relocated_popup.png'
CHAT_PLUS_BTN_TEMPLATE = 'chat_plus_btn.png'
CHAT_SHARE_LOCATION_BTN_TEMPLATE = 'chat_share_location_btn.png'
CHAT_SEND_CONFIRM_BTN_TEMPLATE = 'chat_send_confirm_btn.png'
ALLIANCE_ENTRY_TEMPLATE = 'alliance_entry.png'
ALLIANCE_LIST_AREA = (180, 330, 880, 1420)
ALLIANCE_HEADER_AREA = (0, 0, 900, 340)
ALLIANCE_CARD_ROW_HEIGHT = 210
ALLIANCE_APPLY_MIN_X = 600
ALLIANCE_APPLY_BUTTON_TEXTS = ('申请', '申請', '加入')
ALLIANCE_JOIN_HEADER_KEYWORDS = (
    '加入',
    '搜索',
    '搜尋',
    '创建',
    '創建',
    '同盟列表',
    '聯盟列表',
    '推荐',
    '推薦',
)
ALLIANCE_ALREADY_IN_KEYWORDS = (
    '同盟科技',
    '同盟礼物',
    '同盟禮物',
    '同盟成员',
    '同盟成員',
    '同盟战争',
    '同盟戰爭',
    '联盟科技',
    '聯盟科技',
)
ALLIANCE_SCROLL_SWIPE = (450, 1150, 450, 550, 400)
ALLIANCE_MAX_SCROLLS = 8
CRYSTAL_BOSS_ENTRY_TEMPLATE = 'crystal_boss_entry.png'
CRYSTAL_BOSS_GOTO_TEMPLATE = 'crystal_boss_goto_btn.png'
CRYSTAL_BOSS_ATTACK_TEMPLATE = 'crystal_boss_attack_btn.png'
CRYSTAL_BOSS_CHEST_TEMPLATE = 'crystal_boss_chest_btn.png'
CRYSTAL_BOSS_ACHIEVEMENT_TEMPLATE = 'crystal_boss_achievement_btn.png'
CRYSTAL_BOSS_ACHIEVEMENT_CLAIM_ALL_TEMPLATE = 'crystal_boss_achievement_claim_all_btn.png'
CRYSTAL_BOSS_RECORD_CONFIRM_TEMPLATE = 'crystal_boss_record_confirm_btn.png'
CRYSTAL_BOSS_ENTRY_SCAN_AREA = (50, 1170, 820, 1350)
CRYSTAL_BOSS_GOTO_SCAN_AREA = (250, 1380, 650, 1540)
CRYSTAL_BOSS_CHEST_SCAN_AREA = (720, 560, 900, 740)
CRYSTAL_BOSS_ACHIEVEMENT_SCAN_AREA = (720, 390, 900, 580)
CRYSTAL_BOSS_ACHIEVEMENT_CLAIM_AREA = (250, 1280, 650, 1480)
CRYSTAL_BOSS_ACHIEVEMENT_CLOSE_AREA = (740, 100, 900, 260)
CRYSTAL_BOSS_RECORD_CONFIRM_SCAN_AREA = (240, 1020, 660, 1280)
CRYSTAL_BOSS_RECORD_CONFIRM_OCR_KEYWORDS = ('確定', '确定', '確認', '确认')
CRYSTAL_BOSS_TAB_OCR_AREA = (520, 180, 820, 290)
CRYSTAL_BOSS_ATTEMPTS_OCR_AREA = (180, 1510, 720, 1595)
CRYSTAL_BOSS_TAP_POS = (450, 750)
CRYSTAL_BOSS_ATTACK_SCAN_AREA = (250, 700, 650, 1250)
DEFAULT_CRYSTAL_BOSS_RETURN_WAIT = 30.0
GENERAL_CLOSE_BTN_TEMPLATE = 'general_close_btn.png'
CONTRIBUTE_BTN_TEMPLATE = 'contribute_btn.png'
CONTRIBUTE_BTN_RMD_TEMPLATE = 'contribute_btn_rmd.png'
ALLIANCE_TECH_LIKE_ICON_TEMPLATE = 'alliance_tech_like_icon.png'
ALLIANCE_GIFT_CLAIM_ALL_TEMPLATE = 'alliance_gift_claim_all_btn.png'
ALLIANCE_GIFT_CLAIM_ALL_ADVANCED_TEMPLATE = 'alliance_gift_claim_all_advanced_btn.png'
ALLIANCE_GIFT_ADVANCED_TAB_TEMPLATE = 'alliance_gift_advanced_tab.png'
ALLIANCE_MENU_BUTTONS_AREA = (40, 700, 860, 1420)
ALLIANCE_TECH_TREE_AREA = (45, 320, 855, 1130)
ALLIANCE_TECH_COUNT_OCR_AREA = (450, 1080, 820, 1160)
ALLIANCE_TECH_CONTRIBUTE_BTN_AREA = (450, 1130, 820, 1280)
ALLIANCE_TECH_DETAIL_CLOSE_AREA = (760, 235, 895, 340)
ALLIANCE_TECH_PAGE_CLOSE_AREA = (760, 140, 895, 240)
ALLIANCE_GIFT_CLAIM_AREA = (240, 1400, 660, 1575)
ALLIANCE_GIFT_ADVANCED_CLAIM_AREA = (520, 1400, 900, 1580)
ALLIANCE_GIFT_ADVANCED_TAB_AREA = (450, 330, 880, 445)
ALLIANCE_GIFT_CENTER_TAP_POS = (450, 800)
ALLIANCE_TECH_MAX_DONATIONS = 50
ALLIANCE_TECH_RMD_MATCH_ATTEMPTS = DEFAULT_ALT_DONATE_RMD_COUNT
ALLIANCE_TECH_RMD_TAP_INTERVAL = DEFAULT_ALT_DONATE_RMD_INTERVAL
ALLIANCE_TECH_RMD_IDLE_INTERVAL = 0.35
HELP_BTN_TEMPLATE = 'help_btn.png'
HELP_BTN_SCAN_AREA = (645, 1060, 960, 1190)
ALT_LOG_FILENAME = 'alt_bot.log'
ALT_NEXT_RUN_FILENAME = '.next_run'
ALT_STATS_FILENAME = 'alt_stats.json'
ALT_STATS_DAILY_RESET_HOUR = 11
SQUAD_TEMPLATE_MIN_STD = 25.0
GATHER_ERROR_REASONS = frozenset({
    'search_btn_not_found',
    'search_popup_not_opened',
    'gather_tab_not_found',
    'send_out_btn_not_found',
})
CRYSTAL_BOSS_OK_STATUSES = frozenset({
    '',
    'not_found',
    'completed',
    'no_attacks_left',
    'all_busy',
})


def resolve_alt_paths(cfg=config) -> dict:
    """Resolve isolated alt runtime directories/files (never main's logs/ or dumps/)."""
    repo_root = os.path.dirname(os.path.abspath(__file__))
    base_dir = getattr(cfg, 'BASE_DIR', repo_root)
    assets_dir = getattr(cfg, 'ASSETS_DIR', os.path.join(base_dir, 'assets'))
    alt_log_dir = getattr(cfg, 'ALT_LOG_DIR', os.path.join(base_dir, 'logs_alt'))
    alt_log_filename = getattr(cfg, 'ALT_LOG_FILENAME', ALT_LOG_FILENAME)
    alt_log_path = getattr(cfg, 'ALT_LOG_PATH', os.path.join(alt_log_dir, alt_log_filename))
    alt_log_db = getattr(cfg, 'ALT_LOG_DB', os.path.join(alt_log_dir, 'activity.db'))
    alt_next_run_path = getattr(
        cfg, 'ALT_NEXT_RUN_PATH', os.path.join(alt_log_dir, ALT_NEXT_RUN_FILENAME)
    )
    alt_stats_path = getattr(
        cfg, 'ALT_STATS_PATH', os.path.join(alt_log_dir, ALT_STATS_FILENAME)
    )
    alt_settings_path = getattr(
        cfg, 'ALT_SETTINGS_PATH', os.path.join(alt_log_dir, ALT_SETTINGS_FILENAME)
    )
    alt_dump_dir = getattr(cfg, 'ALT_DUMP_DIR', os.path.join(base_dir, 'dumps_alt'))
    alt_capture_dir = getattr(cfg, 'ALT_CAPTURE_DIR', os.path.join(alt_dump_dir, 'captures'))
    vs_output_dir = getattr(cfg, 'ALT_VS_OUTPUT_DIR', os.path.join(base_dir, 'vs_records'))
    vs_state_path = getattr(
        cfg, 'ALT_VS_STATE_PATH', os.path.join(alt_log_dir, 'vs_records_state.json')
    )
    dsb_output_dir = getattr(cfg, 'ALT_DSB_OUTPUT_DIR', os.path.join(base_dir, 'dsb_records'))
    dsb_state_path = getattr(
        cfg, 'ALT_DSB_STATE_PATH', os.path.join(alt_log_dir, 'dsb_records_state.json')
    )
    shield_state_path = getattr(
        cfg, 'ALT_SHIELD_STATE_PATH', os.path.join(alt_log_dir, 'shield_state.json')
    )
    supervisor_stop_path = getattr(
        cfg, 'ALT_SUPERVISOR_STOP_PATH', os.path.join(alt_log_dir, '.supervisor_stop')
    )
    supervisor_busy_path = getattr(
        cfg, 'ALT_SUPERVISOR_BUSY_PATH', os.path.join(alt_log_dir, '.supervisor_busy')
    )
    return {
        'base_dir': base_dir,
        'assets_dir': assets_dir,
        'log_dir': alt_log_dir,
        'log_filename': alt_log_filename,
        'log_path': alt_log_path,
        'log_db': alt_log_db,
        'next_run_path': alt_next_run_path,
        'stats_path': alt_stats_path,
        'settings_path': alt_settings_path,
        'dump_dir': alt_dump_dir,
        'capture_dir': alt_capture_dir,
        'vs_output_dir': vs_output_dir,
        'vs_state_path': vs_state_path,
        'dsb_output_dir': dsb_output_dir,
        'dsb_state_path': dsb_state_path,
        'shield_state_path': shield_state_path,
        'supervisor_stop_path': supervisor_stop_path,
        'supervisor_busy_path': supervisor_busy_path,
    }


def resolve_alt_account(raw_acc: Optional[dict], cfg=config) -> dict:
    """Normalize a single alt account dict from config.ACCOUNTS with defaults."""
    acc = dict(raw_acc) if isinstance(raw_acc, dict) else {}
    acc.setdefault('user_id', 'alt1')
    acc['mode'] = 'alt'
    acc.setdefault('driver', DEFAULT_ALT_DRIVER)
    acc.setdefault('simulator_index', DEFAULT_ALT_SIMULATOR_INDEX)
    acc.setdefault('device_id', '')
    acc.setdefault('game_package', DEFAULT_ALT_GAME_PACKAGE)
    acc.setdefault('interval_hours', DEFAULT_ALT_INTERVAL_HOURS)
    acc.setdefault('launch_timeout', DEFAULT_ALT_LAUNCH_TIMEOUT)
    acc.setdefault('post_launch_delay', DEFAULT_ALT_POST_LAUNCH_DELAY)
    acc.setdefault('post_base_delay', DEFAULT_ALT_POST_BASE_DELAY)
    acc.setdefault('post_mine_delay', DEFAULT_ALT_POST_MINE_DELAY)
    acc.setdefault('post_gather_wait', DEFAULT_ALT_POST_GATHER_WAIT)
    acc.setdefault('gather_return_buffer', DEFAULT_ALT_MIN_REMAINING_BUFFER)
    acc.setdefault('min_schedule_delay', DEFAULT_ALT_MIN_SCHEDULE_DELAY)
    acc.setdefault('schedule_merge_minutes', SCHEDULE_MERGE_GAP_SECONDS / 60.0)
    acc.setdefault('relocate_notify_target', '')
    acc.setdefault('base_relocated_confirm_pos', DEFAULT_BASE_RELOCATED_CONFIRM_POS)
    acc.setdefault('crystal_boss_return_wait', DEFAULT_CRYSTAL_BOSS_RETURN_WAIT)
    acc.setdefault('crystal_boss_pos', CRYSTAL_BOSS_TAP_POS)
    if acc.get('gold_mine_pos') is None and acc.get('gold_mine_fallback_pos') is not None:
        acc['gold_mine_pos'] = acc['gold_mine_fallback_pos']
    else:
        acc.setdefault('gold_mine_pos', None)
    acc.setdefault('purple_mine_pos', None)
    tasks_cfg = acc.get('tasks')
    tasks_gather = tasks_cfg.get('gather') if (isinstance(tasks_cfg, dict) and isinstance(tasks_cfg.get('gather'), dict)) else None
    gp = acc.get('gather_preference')
    if tasks_gather is not None:
        merged_gp = dict(gp) if isinstance(gp, dict) else {}
        if has_gather_level_config(tasks_gather):
            for _k in GATHER_LEVEL_CONFIG_KEYS:
                merged_gp.pop(_k, None)
        merged_gp.update(tasks_gather)
        acc['gather_preference'] = merged_gp
    elif not isinstance(gp, dict):
        acc['gather_preference'] = {
            'squads': [2, 3],
            'levels': list(DEFAULT_GATHER_LEVEL_RANGE),
            'pause_sat': False,
        }
    acc['vs_records'] = normalize_vs_config(acc.get('vs_records'))
    acc['dsb_records'] = normalize_dsb_config(acc.get('dsb_records'))
    acc['auto_shield'] = extract_account_shield_config(acc)
    raw_donate = dict(acc['donate']) if isinstance(acc.get('donate'), dict) else {}
    if isinstance(tasks_cfg, dict) and isinstance(tasks_cfg.get('donate'), dict):
        raw_donate.update(tasks_cfg['donate'])
    acc['donate'] = _shared_normalize_alt_donate_config(raw_donate)
    return acc


def get_alt_accounts(cfg=config) -> List[dict]:
    """Return normalized accounts from cfg.ACCOUNTS where mode == 'alt' (with runtime overrides)."""
    accounts = getattr(cfg, 'ACCOUNTS', None) or ()
    paths = resolve_alt_paths(cfg)
    settings_data = _shared_reconcile_alt_settings_baseline(
        cfg=cfg, settings_path=paths['settings_path']
    )
    result = []
    for raw_acc in accounts:
        if isinstance(raw_acc, dict) and str(raw_acc.get('mode', 'main')).strip().lower() == 'alt':
            resolved = resolve_alt_account(raw_acc, cfg)
            if settings_data:
                eff = _shared_apply_alt_settings_to_account(resolved, settings_data=settings_data)
                resolved['vs_records'] = normalize_vs_config(eff.get('vs_records'))
                resolved['dsb_records'] = normalize_dsb_config(eff.get('dsb_records'))
                resolved['donate'] = _shared_normalize_alt_donate_config(eff.get('donate'))
            result.append(resolved)
    return result


def build_alt_driver(acc: dict, cfg=config):
    """Instantiate the configured driver ('mumu' or 'adb') for an alt account."""
    return _factory_build_driver(
        acc,
        default_driver=DEFAULT_ALT_DRIVER,
        default_simulator_index=DEFAULT_ALT_SIMULATOR_INDEX,
        cfg=cfg,
        adb_cls=AdbDriver,
        missing_device_id_exc=ValueError,
        account_label='alt account',
    )


def _interruptible_sleep(
    seconds: float,
    stop_event: Optional[threading.Event] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
) -> bool:
    """Sleep up to `seconds`, waking early if stop_event is set. Returns True if stopped."""
    if stop_event is not None and stop_event.is_set():
        return True
    if seconds <= 0:
        return bool(stop_event and stop_event.is_set())
    if sleep_fn is not None:
        sleep_fn(seconds)
        return bool(stop_event and stop_event.is_set())
    if stop_event is not None:
        return bool(stop_event.wait(seconds))
    time.sleep(seconds)
    return False


def _is_saturday_gather_pause(now_dt: Optional[datetime] = None) -> bool:
    """True during Saturday 11:00 -> Sunday 11:00 (JST)."""
    now = to_jst(now_dt)
    return (now.weekday() == 5 and now.hour >= 11) or (now.weekday() == 6 and now.hour < 11)


def _is_saturday_gather_recall_window(now_dt: Optional[datetime] = None) -> bool:
    """True during Saturday 11:04 -> Sunday 11:00 (JST)."""
    now = to_jst(now_dt)
    return (
        (now.weekday() == 5 and (now.hour > 11 or (now.hour == 11 and now.minute >= 4)))
        or (now.weekday() == 6 and now.hour < 11)
    )


def _recall_gathering_squads_on_world_map(
    driver,
    acc: dict,
    assets_dir: str,
    alt_log_dir: str,
    matcher: TemplateMatcher,
    ocr_engine,
    stop_event: Optional[threading.Event],
    stuck_task_cls=ExitStuckStateTask,
    recall_task_cls=RecallGatheringSquadTask,
) -> List[int]:
    """Recall any currently gathering squads (1..4) on World Map sidebar."""
    screen = _ensure_world_map_screen(
        driver=driver,
        assets_dir=assets_dir,
        matcher=matcher,
        stop_event=stop_event,
        stuck_task_cls=stuck_task_cls,
    )
    if screen is None:
        return []
    base_btn_path = os.path.join(assets_dir, 'base_btn.png')
    if matcher.find_template(screen, base_btn_path, threshold=0.82) is None:
        return []

    uid = str(acc.get('user_id') or 'alt1')
    uid_slug = uid.replace('/', '_').replace('\\', '_')
    recalled: List[int] = []

    for sid in (1, 2, 3, 4):
        if stop_event is not None and stop_event.is_set():
            raise TaskKilled('alt cycle stopped during Saturday gather recall')
        tmpl_path = None
        learned_path = os.path.join(alt_log_dir, f'squad_{uid_slug}_{sid}.png')
        if os.path.isfile(learned_path):
            tmpl_path = learned_path
        elif assets_dir:
            for cand in (f'squad_{sid}_leader.png', 'quad_leader.png' if sid == 1 else ''):
                if not cand:
                    continue
                cand_path = os.path.join(assets_dir, cand)
                if os.path.isfile(cand_path):
                    tmpl_path = cand_path
                    break
        if not tmpl_path:
            continue
        tmpl_img = _read_image_unicode(tmpl_path)
        if tmpl_img is None or getattr(tmpl_img, 'size', 0) == 0:
            continue
        try:
            task = recall_task_cls(
                driver,
                squad_id=sid,
                avatar_pos=None,
                avatar_template=tmpl_img,
                kill_event=stop_event,
                reason='Saturday pause',
                min_remaining_seconds=0,
            )
        except TypeError:
            task = recall_task_cls(driver, squad_id=sid, avatar_pos=None)
        if hasattr(task, 'matcher'):
            task.matcher = matcher
        if hasattr(task, 'ocr_engine'):
            task.ocr_engine = ocr_engine
        try:
            if task.run():
                recalled.append(sid)
                print(f"[*] [alt] Recalled gathering Squad {sid} (Saturday pause >= 11:04 JST).")
                if _interruptible_sleep(0.5, stop_event):
                    raise TaskKilled('alt cycle stopped after recalling squad')
        except TaskKilled:
            raise
        except Exception as exc:
            print(f"[-] [alt] Recall Squad {sid} error: {exc}")

    return recalled


def _read_image_unicode(path: str, flags: int = cv2.IMREAD_COLOR):
    """Read an image via np.fromfile + cv2.imdecode so non-ASCII Windows paths work."""
    try:
        raw = np.fromfile(path, dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if raw.size == 0:
        return None
    try:
        return cv2.imdecode(raw, flags)
    except cv2.error:
        return None


def _write_image_unicode(path: str, image) -> bool:
    """Write an image via cv2.imencode + open('wb') so non-ASCII Windows paths work."""
    ext = os.path.splitext(path)[1] or '.png'
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    with open(path, 'wb') as f:
        f.write(buf.tobytes())
    return True


def _save_alt_squad_template(log_dir: str, user_id: str, squad_id: int, template_img) -> None:
    """Persist a learned squad leader portrait inside logs_alt/ (never logs/)."""
    if template_img is None or getattr(template_img, 'size', 0) == 0:
        return
    if float(template_img.std()) < SQUAD_TEMPLATE_MIN_STD:
        return
    uid_slug = (user_id or 'alt1').replace('/', '_').replace('\\', '_')
    out_path = os.path.join(log_dir, f'squad_{uid_slug}_{squad_id}.png')
    try:
        os.makedirs(log_dir, exist_ok=True)
        if not _write_image_unicode(out_path, template_img):
            print(f"[-] [alt] Failed to encode Squad {squad_id} avatar for {out_path}")
    except Exception as e:
        print(f"[-] [alt] Failed to save Squad {squad_id} avatar to {out_path}: {e}")


def _is_logout_screen(matcher: TemplateMatcher, screen, assets_dir: str) -> bool:
    if screen is None:
        return False
    logout_path = os.path.join(assets_dir, 'logout_notification.png')
    if not os.path.isfile(logout_path):
        return False
    return matcher.find_template(screen, logout_path) is not None


def _is_base_relocated_popup(matcher: TemplateMatcher, screen, assets_dir: str) -> bool:
    if screen is None:
        return False
    popup_path = os.path.join(assets_dir, BASE_RELOCATED_POPUP_TEMPLATE)
    if not os.path.isfile(popup_path):
        return False
    return matcher.find_template(screen, popup_path, threshold=0.82) is not None


def _is_maintenance_screen(ocr_engine, screen) -> bool:
    """Return True if center-screen OCR contains server maintenance/update keywords."""
    if ocr_engine is None or screen is None or not hasattr(ocr_engine, 'extract_texts'):
        return False
    try:
        texts = ocr_engine.extract_texts(screen, scan_area=ALT_MAINTENANCE_OCR_SCAN_AREA)
    except Exception as e:
        print(f"[-] [alt] Maintenance OCR check error: {e}")
        return False
    for text in texts or ():
        lower = str(text).lower()
        for kw in ALT_MAINTENANCE_OCR_KEYWORDS:
            if kw.lower() in lower:
                print(f"[!] [alt] Server maintenance/update detected via OCR keyword {kw!r} in {text!r}")
                return True
    return False


def _try_recover_from_maintenance(
    driver,
    screen,
    acc: dict,
    assets_dir: str,
    matcher: TemplateMatcher,
    ocr_engine,
    stop_event: Optional[threading.Event],
    launch_task_cls=GameLaunchTask,
) -> bool:
    """Tap Confirm on a maintenance/update dialog, wait 2 minutes, and check if game is ready.

    Returns True if the game is ready after waiting (cycle should continue), or False if still
    updating/not ready (caller should defer the cycle by 30 minutes)."""
    confirm_pos = _find_any_ocr_target_center(
        ocr_engine,
        screen,
        ALT_MAINTENANCE_CONFIRM_KEYWORDS,
        scan_area=ALT_MAINTENANCE_CONFIRM_SCAN_AREA,
    )
    if confirm_pos is not None:
        print(f"[*] [alt] Maintenance popup: tapping confirm at {confirm_pos}...")
    if confirm_pos is None:
        fallback = acc.get('maintenance_confirm_pos', DEFAULT_ALT_MAINTENANCE_CONFIRM_POS)
        if isinstance(fallback, (list, tuple)) and len(fallback) == 2:
            confirm_pos = (int(fallback[0]), int(fallback[1]))
        else:
            confirm_pos = DEFAULT_ALT_MAINTENANCE_CONFIRM_POS
        print(f"[*] [alt] Maintenance popup: tapping fallback Confirm at {confirm_pos}...")

    driver.tap(confirm_pos[0], confirm_pos[1])

    wait_s = max(
        0.0,
        float(acc.get('maintenance_confirm_wait_seconds', ALT_MAINTENANCE_CONFIRM_WAIT_SECONDS)),
    )
    print(f"[*] [alt] Waiting {wait_s:.0f}s after tapping Confirm to check if game started...")
    if wait_s > 0:
        if _interruptible_sleep(wait_s, stop_event):
            raise TaskKilled('alt cycle stopped during maintenance confirm wait')

    after = driver.screenshot()
    if after is None:
        print('[-] [alt] Screenshot unavailable after 2m maintenance wait.')
        return False
    if _is_logout_screen(matcher, after, assets_dir):
        print('[!] [alt] Logout dialog detected after maintenance wait — aborting.')
        return False
    if _is_maintenance_screen(ocr_engine, after):
        print('[!] [alt] Maintenance/update popup still present after 2m wait — deferring cycle by 30m.')
        return False

    try:
        launch_task = launch_task_cls(driver)
    except TypeError:
        launch_task = None
    if launch_task is not None and hasattr(launch_task, '_is_game_ready'):
        ready = bool(launch_task._is_game_ready(after))
    else:
        ready = (
            matcher.find_template(after, os.path.join(assets_dir, 'base_btn.png'), threshold=0.8) is not None
            or matcher.find_template(after, os.path.join(assets_dir, 'world_btn.png'), threshold=0.8) is not None
        )
    if ready or _is_base_relocated_popup(matcher, after, assets_dir):
        print('[+] [alt] Game is ready after 2m maintenance wait — continuing cycle.')
        return True

    print('[-] [alt] Game not ready after 2m maintenance wait — deferring cycle by 30m.')
    return False


def _launch_and_wait_ready(
    driver,
    screen,
    game_package: str,
    launch_timeout: float,
    assets_dir: str,
    matcher: TemplateMatcher,
    stop_event: Optional[threading.Event],
    launch_task_cls=GameLaunchTask,
    activity_logger=None,
    ocr_engine=None,
    maintenance_out: Optional[dict] = None,
) -> bool:
    """Launch Last War (if not already ready) and wait until home/world screen is ready."""
    if _is_maintenance_screen(ocr_engine, screen):
        if maintenance_out is not None:
            maintenance_out['detected'] = True
            maintenance_out['screen'] = screen
        return False

    if _is_base_relocated_popup(matcher, screen, assets_dir):
        return True

    try:
        launch_task = launch_task_cls(driver, launch_timeout=launch_timeout, kill_event=stop_event)
    except TypeError:
        launch_task = launch_task_cls(driver)
        if hasattr(launch_task, 'set_kill_event'):
            launch_task.set_kill_event(stop_event)

    orig_ready = getattr(launch_task, '_is_game_ready', None)
    if callable(orig_ready):
        def _ready_or_relocated(img):
            if img is not screen and _is_maintenance_screen(ocr_engine, img):
                if maintenance_out is not None:
                    maintenance_out['detected'] = True
                    maintenance_out['screen'] = img
                return True
            return bool(orig_ready(img) or _is_base_relocated_popup(matcher, img, assets_dir))
        launch_task._is_game_ready = _ready_or_relocated

    try:
        launch_ok = bool(launch_task.run(screen=screen, allow_launch=True))
    except TypeError:
        launch_ok = bool(launch_task.run(screen=screen))

    if maintenance_out is not None and maintenance_out.get('detected'):
        return False

    if launch_ok:
        if activity_logger is not None and getattr(launch_task, 'just_launched', False):
            activity_logger.log_launch()
        return True

    on_launcher = hasattr(launch_task, 'is_on_launcher') and launch_task.is_on_launcher(screen)
    if on_launcher or not game_package or not hasattr(driver, 'launch_app'):
        print('[-] [alt] Game failed to reach home screen via launcher.')
        return False

    print(f"[*] [alt] Launcher icon not matched — launching {game_package} directly...")
    if not driver.launch_app(game_package):
        print(f"[-] [alt] driver.launch_app({game_package!r}) failed.")
        return False

    deadline = time.monotonic() + max(0.0, float(launch_timeout))
    while True:
        if stop_event is not None and stop_event.is_set():
            raise TaskKilled('alt cycle stopped during launch wait')
        frame = driver.screenshot()
        if frame is not None:
            if _is_logout_screen(matcher, frame, assets_dir):
                print('[!] [alt] Logout dialog detected during launch — aborting cycle.')
                return False
            if _is_maintenance_screen(ocr_engine, frame):
                if maintenance_out is not None:
                    maintenance_out['detected'] = True
                    maintenance_out['screen'] = frame
                return False
            is_ready = (
                (callable(orig_ready) and bool(orig_ready(frame)))
                or _is_base_relocated_popup(matcher, frame, assets_dir)
            )
            if maintenance_out is not None and maintenance_out.get('detected'):
                return False
            if is_ready:
                if activity_logger is not None:
                    activity_logger.log_launch()
                return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(f"[-] [alt] Timed out after {launch_timeout}s waiting for home screen.")
            return False
        if _interruptible_sleep(min(5.0, remaining), stop_event):
            raise TaskKilled('alt cycle stopped during launch wait')


def _poll_template_pos(
    driver,
    matcher: TemplateMatcher,
    template_path: str,
    timeout: float = 4.0,
    threshold: float = 0.80,
    scan_area=None,
    interval: float = 0.4,
    stop_event: Optional[threading.Event] = None,
) -> Optional[Tuple[int, int]]:
    if not template_path or not os.path.isfile(template_path):
        return None
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        if stop_event is not None and stop_event.is_set():
            raise TaskKilled('alt cycle stopped while polling template')
        screen = driver.screenshot()
        if screen is not None:
            pos = matcher.find_template(
                screen, template_path, threshold=threshold, scan_area=scan_area
            )
            if pos is not None:
                return pos
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        if _interruptible_sleep(min(interval, remaining), stop_event):
            raise TaskKilled('alt cycle stopped while polling template')


def _find_ocr_target_center(
    ocr_engine,
    screen,
    target_text: str,
    scan_area=None,
) -> Optional[Tuple[int, int]]:
    """Case-insensitive substring OCR search returning center (x, y) in full-image coords."""
    if screen is None or not target_text or ocr_engine is None:
        return None
    needle = str(target_text).strip().lower()
    if not needle:
        return None

    run_ocr = getattr(ocr_engine, '_run_ocr', None)
    if callable(run_ocr):
        cropped, off_x, off_y = _crop_image(screen, scan_area)
        if cropped is not None:
            try:
                res = run_ocr(cropped)
            except Exception as exc:
                print(f"[-] [alt] Relocation OCR failed: {exc}")
                res = None
            txts = getattr(res, 'txts', None) if res is not None else None
            boxes = getattr(res, 'boxes', None) if res is not None else None
            if txts is not None and boxes is not None:
                for text, box in zip(txts, boxes):
                    if needle in str(text).lower():
                        xyxy = _box_to_xyxy(box, off_x, off_y)
                        if xyxy is not None:
                            return ((xyxy[0] + xyxy[2]) // 2, (xyxy[1] + xyxy[3]) // 2)
                return None

    get_pos = getattr(ocr_engine, 'get_text_position', None)
    if callable(get_pos):
        xyxy = get_pos(screen, target_text, scan_area=scan_area)
        if xyxy is not None and len(xyxy) == 4:
            return ((int(xyxy[0]) + int(xyxy[2])) // 2, (int(xyxy[1]) + int(xyxy[3])) // 2)
    return None


def _find_any_ocr_target_center(
    ocr_engine,
    screen,
    target_texts: Sequence[str],
    scan_area=None,
) -> Optional[Tuple[int, int]]:
    """Case-insensitive substring OCR search for any keyword in priority order (4-tier fallback)."""
    if screen is None or ocr_engine is None:
        return None
    raw_targets = [str(t) for t in (target_texts or ()) if t is not None and str(t).strip()]
    if not raw_targets:
        return None
    needles = [t.strip().lower() for t in raw_targets]

    # Tier 1: OCREngine.find_any_keyword_center
    find_any = getattr(ocr_engine, 'find_any_keyword_center', None)
    if callable(find_any):
        try:
            return find_any(
                screen,
                needles,
                scan_area=scan_area,
                case_sensitive=False,
            )
        except TypeError:
            pass

    # Tier 2: OCREngine.extract_items
    extract_items = getattr(ocr_engine, 'extract_items', None)
    if callable(extract_items):
        try:
            items = extract_items(screen, scan_area=scan_area)
        except TypeError:
            items = None
        if items is not None:
            lowered = [
                (str(txt).lower(), xyxy)
                for txt, xyxy, _sc in items
                if xyxy is not None and len(xyxy) == 4
            ]
            for needle in needles:
                for haystack, xyxy in lowered:
                    if needle in haystack:
                        return ((int(xyxy[0]) + int(xyxy[2])) // 2, (int(xyxy[1]) + int(xyxy[3])) // 2)
            return None

    # Tier 3: _run_ocr
    run_ocr = getattr(ocr_engine, '_run_ocr', None)
    if callable(run_ocr):
        cropped, off_x, off_y = _crop_image(screen, scan_area)
        if cropped is not None:
            try:
                res = run_ocr(cropped)
            except Exception as exc:
                print(f"[-] [alt] Relocation OCR failed: {exc}")
                res = None
            txts = getattr(res, 'txts', None) if res is not None else None
            boxes = getattr(res, 'boxes', None) if res is not None else None
            if txts is not None and boxes is not None:
                lowered_pairs = [(str(text).lower(), box) for text, box in zip(txts, boxes)]
                for needle in needles:
                    for haystack, box in lowered_pairs:
                        if needle in haystack:
                            xyxy = _box_to_xyxy(box, off_x, off_y)
                            if xyxy is not None:
                                return ((xyxy[0] + xyxy[2]) // 2, (xyxy[1] + xyxy[3]) // 2)
                return None

    # Tier 4: per-target _find_ocr_target_center (preserves FakeOCR / StateOCR get_text_position stubs)
    for target in raw_targets:
        pos = _find_ocr_target_center(ocr_engine, screen, target, scan_area=scan_area)
        if pos is not None:
            return pos
    return None


def _poll_ocr_target_center(
    driver,
    ocr_engine,
    target_text: str,
    scan_area=None,
    timeout: float = 4.0,
    interval: float = 0.4,
    stop_event: Optional[threading.Event] = None,
) -> Optional[Tuple[int, int]]:
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        if stop_event is not None and stop_event.is_set():
            raise TaskKilled('alt cycle stopped during OCR poll')
        screen = driver.screenshot()
        pos = _find_ocr_target_center(ocr_engine, screen, target_text, scan_area=scan_area)
        if pos is not None:
            return pos
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        if _interruptible_sleep(min(interval, remaining), stop_event):
            raise TaskKilled('alt cycle stopped during OCR poll')


def _return_to_world_map(
    driver,
    assets_dir: str,
    matcher: TemplateMatcher,
    stop_event: Optional[threading.Event],
    stuck_task_cls=ExitStuckStateTask,
    max_attempts: int = 4,
) -> bool:
    """Exit chat/popups back to World Map (tapping world_btn.png if on Base view)."""
    base_btn_path = os.path.join(assets_dir, 'base_btn.png')
    world_btn_path = os.path.join(assets_dir, 'world_btn.png')
    go_back_path = os.path.join(assets_dir, 'go_back_btn.png')

    for _ in range(max_attempts):
        if stop_event is not None and stop_event.is_set():
            raise TaskKilled('alt cycle stopped while returning to world map')
        screen = driver.screenshot()
        if screen is None:
            return False
        if matcher.find_template(screen, base_btn_path, threshold=0.82) is not None:
            return True
        world_pos = matcher.find_template(screen, world_btn_path, threshold=0.82)
        if world_pos is not None:
            print(f"[*] [alt] Switching from Base to World Map via world_btn at {world_pos}...")
            driver.tap(world_pos[0], world_pos[1])
            if _interruptible_sleep(1.2, stop_event):
                raise TaskKilled('alt cycle stopped switching to world map')
            return True
        back_pos = matcher.find_template(screen, go_back_path, threshold=0.80)
        if back_pos is not None:
            driver.tap(back_pos[0], back_pos[1])
            if _interruptible_sleep(0.6, stop_event):
                raise TaskKilled('alt cycle stopped backing out to world map')
            continue
        try:
            stuck_task = stuck_task_cls(driver, kill_event=stop_event)
        except TypeError:
            stuck_task = stuck_task_cls(driver)
        if stuck_task.run(screen=screen):
            if _interruptible_sleep(0.5, stop_event):
                raise TaskKilled('alt cycle stopped clearing popup')
        elif hasattr(driver, 'press_back'):
            driver.press_back()
            if _interruptible_sleep(0.5, stop_event):
                raise TaskKilled('alt cycle stopped pressing back')
        else:
            break
    return False


def _ensure_world_map_screen(
    driver,
    assets_dir: str,
    matcher: TemplateMatcher,
    stop_event: Optional[threading.Event],
    max_attempts: int = 4,
    world_switch_timeout: float = 4.0,
    settle_delay: float = 0.5,
    retry_delay: float = 0.8,
    stuck_task_cls=None,
):
    """Ensure World Map is visible before pre-gather/Crystal Boss checks and return a screenshot.

    Last War launches into Base view (world_btn.png visible, base_btn.png absent), possibly with
    a dismissible startup modal or brief post-launch UI transition/toast that transiently hides
    world_btn.png. Polling/retrying across attempts avoids bailing out on a single occluded frame.
    """
    base_btn_path = os.path.join(assets_dir, 'base_btn.png')
    world_btn_path = os.path.join(assets_dir, 'world_btn.png')
    close_btn_path = os.path.join(assets_dir, GENERAL_CLOSE_BTN_TEMPLATE)
    has_close_tpl = os.path.isfile(close_btn_path)

    attempts = max(1, int(max_attempts))
    last_screen = None
    for attempt in range(attempts):
        if stop_event is not None and stop_event.is_set():
            raise TaskKilled('alt cycle stopped while ensuring world map')
        screen = driver.screenshot()
        if screen is None:
            return last_screen
        last_screen = screen

        if has_close_tpl:
            close_pos = matcher.find_template(screen, close_btn_path, threshold=0.80)
            if close_pos is not None:
                print(
                    f"[*] [alt] Dismissing startup modal via {GENERAL_CLOSE_BTN_TEMPLATE} "
                    f"at {close_pos}..."
                )
                driver.tap(close_pos[0], close_pos[1])
                if _interruptible_sleep(0.6, stop_event):
                    raise TaskKilled('alt cycle stopped dismissing startup modal')
                continue

        if matcher.find_template(screen, base_btn_path, threshold=0.82) is not None:
            return screen

        world_pos = matcher.find_template(screen, world_btn_path, threshold=0.82)
        if world_pos is None:
            if attempt + 1 >= attempts:
                return screen
            cleared = False
            if stuck_task_cls is not None and attempt >= 1:
                try:
                    stuck_task = stuck_task_cls(driver, kill_event=stop_event)
                except TypeError:
                    stuck_task = stuck_task_cls(driver)
                try:
                    cleared = bool(stuck_task.run(screen=screen))
                except TaskKilled:
                    raise
                except Exception:
                    cleared = False
            wait_s = 0.5 if cleared else max(0.0, float(retry_delay))
            if wait_s > 0:
                if _interruptible_sleep(wait_s, stop_event):
                    raise TaskKilled('alt cycle stopped waiting for world_btn/base_btn')
            continue

        print(f"[*] [alt] Switching from Base to World Map via world_btn at {world_pos}...")
        driver.tap(world_pos[0], world_pos[1])
        base_pos, switched_screen = _poll_template_with_screen(
            driver=driver,
            matcher=matcher,
            template_path=base_btn_path,
            timeout=world_switch_timeout,
            threshold=0.82,
            interval=0.4,
            stop_event=stop_event,
        )
        if switched_screen is not None:
            last_screen = switched_screen
        if base_pos is not None:
            if settle_delay > 0:
                if _interruptible_sleep(settle_delay, stop_event):
                    raise TaskKilled('alt cycle stopped settling on world map')
                settled = driver.screenshot()
                if settled is not None:
                    return settled
            return last_screen

    return last_screen


def _share_location_via_chat(
    driver,
    acc: dict,
    assets_dir: str,
    matcher: TemplateMatcher,
    ocr_engine,
    stop_event: Optional[threading.Event],
    stuck_task_cls=ExitStuckStateTask,
) -> bool:
    """Open private chat with relocate_notify_target, share location, and return to World Map."""
    target = str(acc.get('relocate_notify_target') or '').strip()
    if not target:
        print('[*] [alt] relocate_notify_target not set — skipping private-chat location share.')
        return False

    try:
        print(f"[*] [alt] Sharing base coordinates with {target!r} via private chat...")
        cur = driver.screenshot()
        tab_pos = _find_ocr_target_center(ocr_engine, cur, '私聊', scan_area=CHAT_TOP_TAB_AREA)
        if tab_pos is None:
            driver.tap(CHAT_BAR_POS[0], CHAT_BAR_POS[1])
            tab_pos = _poll_ocr_target_center(
                driver, ocr_engine, '私聊', scan_area=CHAT_TOP_TAB_AREA,
                timeout=6.0, interval=0.4, stop_event=stop_event,
            )
        if tab_pos is None:
            print('[-] [alt] Failed to open chat / locate 私聊 tab — skipping coordinate share.')
            return False

        driver.tap(tab_pos[0], tab_pos[1])
        if _interruptible_sleep(0.8, stop_event):
            raise TaskKilled('alt cycle stopped switching to 私聊 tab')

        target_pos = _poll_ocr_target_center(
            driver, ocr_engine, target, scan_area=CHAT_PRIVATE_LIST_AREA,
            timeout=4.0, interval=0.4, stop_event=stop_event,
        )
        if target_pos is None:
            print(f"[-] [alt] Private chat target {target!r} not found — skipping coordinate share.")
            return False

        driver.tap(target_pos[0], target_pos[1])
        if _interruptible_sleep(0.8, stop_event):
            raise TaskKilled('alt cycle stopped opening private chat')

        plus_pos = _poll_template_pos(
            driver, matcher, os.path.join(assets_dir, CHAT_PLUS_BTN_TEMPLATE),
            timeout=4.0, threshold=0.80, interval=0.4, stop_event=stop_event,
        )
        if plus_pos is None:
            print('[-] [alt] chat_plus_btn.png not found — skipping coordinate share.')
            return False

        driver.tap(plus_pos[0], plus_pos[1])
        if _interruptible_sleep(0.6, stop_event):
            raise TaskKilled('alt cycle stopped tapping chat_plus_btn')

        share_pos = _poll_template_pos(
            driver, matcher, os.path.join(assets_dir, CHAT_SHARE_LOCATION_BTN_TEMPLATE),
            timeout=4.0, threshold=0.80, interval=0.4, stop_event=stop_event,
        )
        if share_pos is None:
            print('[-] [alt] chat_share_location_btn.png not found — skipping coordinate share.')
            return False

        driver.tap(share_pos[0], share_pos[1])
        if _interruptible_sleep(0.6, stop_event):
            raise TaskKilled('alt cycle stopped tapping chat_share_location_btn')

        send_pos = _poll_template_pos(
            driver, matcher, os.path.join(assets_dir, CHAT_SEND_CONFIRM_BTN_TEMPLATE),
            timeout=4.0, threshold=0.80, interval=0.4, stop_event=stop_event,
        )
        if send_pos is None:
            print('[-] [alt] chat_send_confirm_btn.png not found — skipping coordinate share.')
            return False

        driver.tap(send_pos[0], send_pos[1])
        if _interruptible_sleep(0.8, stop_event):
            raise TaskKilled('alt cycle stopped tapping chat_send_confirm_btn')
        print(f"[*] [alt] Shared base coordinates with {target!r}.")
        return True
    except TaskKilled:
        raise
    except Exception as e:
        print(f"[-] [alt] Private-chat location share error: {e}")
        print(traceback.format_exc())
        return False
    finally:
        try:
            _return_to_world_map(
                driver, assets_dir, matcher, stop_event, stuck_task_cls=stuck_task_cls
            )
        except TaskKilled:
            raise
        except Exception as exc:
            print(f"[-] [alt] Cleanup _return_to_world_map failed after location share: {exc}")


def _handle_base_relocated(
    driver,
    acc: dict,
    assets_dir: str,
    matcher: TemplateMatcher,
    ocr_engine,
    stop_event: Optional[threading.Event],
    stuck_task_cls=ExitStuckStateTask,
    share_outcome: Optional[dict] = None,
) -> bool:
    """Dismiss 'base relocated' popup and optionally share new coords in private chat."""
    print('[!] [alt] Base relocated popup detected — confirming relocation...')
    try:
        confirm_pos = acc.get('base_relocated_confirm_pos', DEFAULT_BASE_RELOCATED_CONFIRM_POS)
        if not isinstance(confirm_pos, (tuple, list)) or len(confirm_pos) != 2:
            confirm_pos = DEFAULT_BASE_RELOCATED_CONFIRM_POS
        driver.tap(int(confirm_pos[0]), int(confirm_pos[1]))
        if _interruptible_sleep(2.0, stop_event):
            raise TaskKilled('alt cycle stopped during base relocation confirm')

        # Dismiss any secondary dialog underneath (e.g. green '我知道了' report).
        after = driver.screenshot()
        if after is not None:
            ack_pos = _find_ocr_target_center(
                ocr_engine, after, '我知道了', scan_area=(250, 950, 650, 1300)
            )
            if ack_pos is not None:
                print(f"[*] [alt] Dismissing secondary popup ('我知道了') at {ack_pos}...")
                driver.tap(ack_pos[0], ack_pos[1])
                if _interruptible_sleep(0.8, stop_event):
                    raise TaskKilled('alt cycle stopped dismissing secondary relocation popup')
                after = driver.screenshot()

        base_btn_path = os.path.join(assets_dir, 'base_btn.png')
        world_btn_path = os.path.join(assets_dir, 'world_btn.png')
        if after is not None and (
            matcher.find_template(after, base_btn_path, threshold=0.82) is None
            and matcher.find_template(after, world_btn_path, threshold=0.82) is None
        ):
            try:
                stuck_task = stuck_task_cls(driver, kill_event=stop_event)
            except TypeError:
                stuck_task = stuck_task_cls(driver)
            if stuck_task.run(screen=after):
                if _interruptible_sleep(0.5, stop_event):
                    raise TaskKilled('alt cycle stopped clearing post-relocation popup')

        if str(acc.get('relocate_notify_target') or '').strip():
            shared = _share_location_via_chat(
                driver=driver,
                acc=acc,
                assets_dir=assets_dir,
                matcher=matcher,
                ocr_engine=ocr_engine,
                stop_event=stop_event,
                stuck_task_cls=stuck_task_cls,
            )
            if share_outcome is not None:
                share_outcome['location_shared'] = bool(shared)
        else:
            _return_to_world_map(
                driver, assets_dir, matcher, stop_event, stuck_task_cls=stuck_task_cls
            )
        return True
    except TaskKilled:
        raise
    except Exception as e:
        print(f"[-] [alt] Base relocation handler error: {e}")
        print(traceback.format_exc())
        return False


def _extract_ocr_entries(
    ocr_engine,
    screen,
    scan_area=None,
) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    """Run OCR once on scan_area and return [(text, xyxy_in_full_screen), ...]."""
    if screen is None or ocr_engine is None:
        return []
    run_ocr = getattr(ocr_engine, '_run_ocr', None)
    if not callable(run_ocr):
        return []
    cropped, off_x, off_y = _crop_image(screen, scan_area)
    if cropped is None:
        return []
    try:
        res = run_ocr(cropped)
    except Exception as exc:
        print(f"[-] [alt] Alliance OCR failed: {exc}")
        return []
    txts = getattr(res, 'txts', None) if res is not None else None
    boxes = getattr(res, 'boxes', None) if res is not None else None
    if txts is None or boxes is None:
        return []
    entries = []
    for text, box in zip(txts, boxes):
        xyxy = _box_to_xyxy(box, off_x, off_y)
        if xyxy is not None:
            entries.append((str(text).strip(), xyxy))
    return entries


def _scan_alliance_list(
    ocr_engine,
    screen,
    target_alliance: str,
    scan_area=ALLIANCE_LIST_AREA,
) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int, int, int]], List[Tuple[str, Tuple[int, int, int, int]]]]:
    """OCR the alliance list once and return (apply_pos, target_box, entries)."""
    if screen is None or not target_alliance or ocr_engine is None:
        return None, None, []
    needle = str(target_alliance).strip().lower()
    if not needle:
        return None, None, []

    entries = _extract_ocr_entries(ocr_engine, screen, scan_area=scan_area)
    if not entries:
        return None, None, []

    target_box = None
    for text, xyxy in entries:
        if needle in text.lower():
            target_box = xyxy
            break

    if target_box is None:
        return None, None, entries

    ty1 = target_box[1]
    best_btn = None
    best_dy = None
    for text, xyxy in entries:
        if not any(btn_kw in text for btn_kw in ALLIANCE_APPLY_BUTTON_TEXTS):
            continue
        cx = (xyxy[0] + xyxy[2]) // 2
        cy = (xyxy[1] + xyxy[3]) // 2
        if cx < ALLIANCE_APPLY_MIN_X:
            continue
        if (ty1 - 10) <= cy <= (ty1 + ALLIANCE_CARD_ROW_HEIGHT):
            dy = abs(cy - (ty1 + 125))
            if best_dy is None or dy < best_dy:
                best_dy = dy
                best_btn = (cx, cy)

    return best_btn, target_box, entries


def _entries_indicate_join_list(entries) -> bool:
    """Return True if OCR entries in the alliance list contain Apply/Join buttons."""
    for text, xyxy in entries or ():
        if not any(btn_kw in text for btn_kw in ALLIANCE_APPLY_BUTTON_TEXTS):
            continue
        cx = (xyxy[0] + xyxy[2]) // 2
        if cx >= ALLIANCE_APPLY_MIN_X:
            return True
    return False


def _entries_indicate_already_in_alliance(entries) -> bool:
    """Return True if OCR entries contain in-alliance menu items (e.g. 同盟科技)."""
    for text, _xyxy in entries or ():
        if any(kw in text for kw in ALLIANCE_ALREADY_IN_KEYWORDS):
            return True
    return False


def _is_join_alliance_screen(ocr_engine, screen, list_entries=None) -> bool:
    """Return True if the Join Alliance header/search UI or list Apply buttons are visible."""
    if _entries_indicate_join_list(list_entries):
        return True
    if screen is None or ocr_engine is None:
        return False
    if callable(getattr(ocr_engine, '_run_ocr', None)):
        header_entries = _extract_ocr_entries(ocr_engine, screen, scan_area=ALLIANCE_HEADER_AREA)
        for text, _xyxy in header_entries:
            if any(kw in text for kw in ALLIANCE_JOIN_HEADER_KEYWORDS):
                return True
        return False
    return _find_any_ocr_target_center(
        ocr_engine, screen, ('加入', '搜索同盟', '搜尋同盟', '搜索', '搜尋'), scan_area=ALLIANCE_HEADER_AREA
    ) is not None


def _join_alliance(
    driver,
    target_alliance: str,
    assets_dir: str,
    matcher: TemplateMatcher,
    ocr_engine,
    stop_event: Optional[threading.Event],
    stuck_task_cls=ExitStuckStateTask,
) -> Tuple[bool, str]:
    """Open alliance menu, find target_alliance, tap Apply, and return to World Map."""
    target = str(target_alliance or '').strip()
    if not target:
        return False, 'No target alliance'

    try:
        print(f"[*] [alt] Opening alliance menu to apply to {target!r}...")
        entry_path = os.path.join(assets_dir, ALLIANCE_ENTRY_TEMPLATE)
        entry_pos = _poll_template_pos(
            driver, matcher, entry_path,
            timeout=4.0, threshold=0.80, interval=0.4, stop_event=stop_event,
        )
        if entry_pos is None:
            print(f"[-] [alt] {ALLIANCE_ENTRY_TEMPLATE} not found — skipping join {target!r}.")
            return False, 'Entry button not found'

        driver.tap(entry_pos[0], entry_pos[1])
        if _interruptible_sleep(1.5, stop_event):
            raise TaskKilled('alt cycle stopped opening alliance menu')

        for scroll_idx in range(ALLIANCE_MAX_SCROLLS + 1):
            if stop_event is not None and stop_event.is_set():
                raise TaskKilled('alt cycle stopped while searching alliance list')
            screen = driver.screenshot()
            if screen is None:
                print('[-] [alt] Screenshot failed inside alliance menu.')
                return False, 'Screenshot failed'

            apply_pos, target_box, list_entries = _scan_alliance_list(ocr_engine, screen, target)
            if apply_pos is not None:
                print(f"[*] [alt] Found {target!r} (box={target_box}) — tapping 申请 at {apply_pos}...")
                driver.tap(apply_pos[0], apply_pos[1])
                if _interruptible_sleep(1.5, stop_event):
                    raise TaskKilled('alt cycle stopped after tapping alliance apply')
                print(f"[*] [alt] Applied to alliance {target!r}.")
                return True, 'Applied'

            if target_box is not None:
                if target_box[1] > 1180 and scroll_idx < ALLIANCE_MAX_SCROLLS and hasattr(driver, 'swipe'):
                    print(f"[*] [alt] Found {target!r} near bottom edge ({target_box}) — scrolling slightly...")
                    driver.swipe(450, 1200, 450, 800, 350)
                    if _interruptible_sleep(1.0, stop_event):
                        raise TaskKilled('alt cycle stopped scrolling alliance card into view')
                    continue
                print(
                    f"[-] [alt] Found {target!r} at {target_box}, but no 申请 button "
                    '(already applied or requirements not met).'
                )
                return False, 'Apply button not found'

            if scroll_idx == 0:
                if _entries_indicate_already_in_alliance(list_entries):
                    print(
                        f"[-] [alt] Already in an alliance (in-alliance menu detected) "
                        f"— skipping join {target!r}."
                    )
                    return False, 'Not on join screen'
                if not _is_join_alliance_screen(ocr_engine, screen, list_entries=list_entries):
                    # Wait briefly once in case the alliance menu was still animating open.
                    if _interruptible_sleep(1.5, stop_event):
                        raise TaskKilled('alt cycle stopped waiting for join alliance screen')
                    retry_screen = driver.screenshot()
                    if retry_screen is not None:
                        apply_pos, target_box, list_entries = _scan_alliance_list(
                            ocr_engine, retry_screen, target
                        )
                        if apply_pos is not None:
                            print(f"[*] [alt] Found {target!r} (box={target_box}) — tapping 申请 at {apply_pos}...")
                            driver.tap(apply_pos[0], apply_pos[1])
                            if _interruptible_sleep(1.5, stop_event):
                                raise TaskKilled('alt cycle stopped after tapping alliance apply')
                            print(f"[*] [alt] Applied to alliance {target!r}.")
                            return True, 'Applied'
                        if target_box is not None:
                            if target_box[1] > 1180 and hasattr(driver, 'swipe'):
                                print(f"[*] [alt] Found {target!r} near bottom edge ({target_box}) — scrolling slightly...")
                                driver.swipe(450, 1200, 450, 800, 350)
                                if _interruptible_sleep(1.0, stop_event):
                                    raise TaskKilled('alt cycle stopped scrolling alliance card into view')
                                continue
                            print(
                                f"[-] [alt] Found {target!r} at {target_box}, but no 申请 button "
                                '(already applied or requirements not met).'
                            )
                            return False, 'Apply button not found'
                        screen = retry_screen
                    if _entries_indicate_already_in_alliance(list_entries) or not _is_join_alliance_screen(
                        ocr_engine, screen, list_entries=list_entries
                    ):
                        sample_txts = [t for t, _ in list_entries[:6]]
                        print(
                            f"[-] [alt] Join Alliance screen not detected (already in an alliance? "
                            f"list_ocr={sample_txts}) — skipping join {target!r}."
                        )
                        return False, 'Not on join screen'

            if scroll_idx < ALLIANCE_MAX_SCROLLS and hasattr(driver, 'swipe'):
                x1, y1, x2, y2, dur = ALLIANCE_SCROLL_SWIPE
                print(f"[*] [alt] {target!r} not visible yet — scrolling alliance list ({scroll_idx + 1}/{ALLIANCE_MAX_SCROLLS})...")
                driver.swipe(x1, y1, x2, y2, dur)
                if _interruptible_sleep(1.0, stop_event):
                    raise TaskKilled('alt cycle stopped scrolling alliance list')

        print(f"[-] [alt] Alliance {target!r} not found after scrolling.")
        return False, 'Alliance not found'
    except TaskKilled:
        raise
    except Exception as e:
        print(f"[-] [alt] Join alliance error ({target!r}): {e}")
        print(traceback.format_exc())
        return False, f'Error: {e}'
    finally:
        try:
            _return_to_world_map(
                driver, assets_dir, matcher, stop_event, stuck_task_cls=stuck_task_cls
            )
        except TaskKilled:
            raise
        except Exception as exc:
            print(f"[-] [alt] Cleanup _return_to_world_map failed after join alliance: {exc}")


def _parse_crystal_boss_remaining_attacks(texts) -> Tuple[Optional[int], Optional[int]]:
    """Parse remaining/total daily attacks (e.g. '今日剩余攻击次数3/3') from OCR texts.

    Returns (remaining, total) where either may be None if not recognized.
    """
    if not texts:
        return None, None
    candidates = [str(t) for t in texts if t is not None]
    joined = ' '.join(candidates)
    for text in candidates + [joined]:
        m = re.search(r'(\d+)\s*/\s*(\d+)', text)
        if m:
            rem = int(m.group(1))
            tot = int(m.group(2))
            if 0 < tot <= 20 and 0 <= rem <= tot:
                return rem, tot
    for text in candidates + [joined]:
        m = re.search(r'(?:剩余攻击次数|剩餘攻擊次數|攻击次数|攻擊次數|次数|次數)\D*(\d+)', text)
        if m:
            rem = int(m.group(1))
            if 0 <= rem <= 20:
                return rem, None
    return None, None


def _poll_template_with_screen(
    driver,
    matcher: TemplateMatcher,
    template_path: str,
    timeout: float = 4.0,
    threshold: float = 0.80,
    scan_area=None,
    interval: float = 0.4,
    stop_event: Optional[threading.Event] = None,
) -> Tuple[Optional[Tuple[int, int]], object]:
    """Poll until template_path matches, returning (pos, screen) or (None, last_screen)."""
    if not template_path or not os.path.isfile(template_path):
        return None, None
    deadline = time.monotonic() + max(0.0, float(timeout))
    last_screen = None
    while True:
        if stop_event is not None and stop_event.is_set():
            raise TaskKilled('alt cycle stopped while polling template')
        screen = driver.screenshot()
        if screen is not None:
            last_screen = screen
            pos = matcher.find_template(
                screen, template_path, threshold=threshold, scan_area=scan_area
            )
            if pos is not None:
                return pos, screen
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, last_screen
        if _interruptible_sleep(min(interval, remaining), stop_event):
            raise TaskKilled('alt cycle stopped while polling template')


def _wait_for_crystal_boss_dispatch_screen(
    driver,
    matcher: TemplateMatcher,
    assets_dir: str,
    stop_event: Optional[threading.Event],
    timeout: float = 4.0,
    badge_settle_timeout: float = 0.8,
):
    """Poll until the Dispatch screen (send_out_btn or squad badges) is visible."""
    send_out_path = os.path.join(assets_dir, 'send_out_btn.png')
    idle_path = os.path.join(assets_dir, 'squad_idle_zz.png')
    busy_path = os.path.join(assets_dir, 'squad_busy_arrow.png')

    def _has_badges(frame) -> bool:
        if frame is None:
            return False
        return (
            matcher.find_template(
                frame, idle_path, threshold=0.78, scan_area=DISPATCH_BADGES_AREA
            )
            is not None
            or matcher.find_template(
                frame, busy_path, threshold=0.78, scan_area=DISPATCH_BADGES_AREA
            )
            is not None
        )

    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        if stop_event is not None and stop_event.is_set():
            raise TaskKilled('alt cycle stopped waiting for crystal boss dispatch screen')
        disp = driver.screenshot()
        if disp is not None:
            has_send = matcher.find_template(disp, send_out_path, threshold=0.80) is not None
            has_badges = _has_badges(disp)
            if has_send or has_badges:
                if has_badges:
                    return disp
                settle_deadline = min(
                    deadline, time.monotonic() + max(0.0, float(badge_settle_timeout))
                )
                latest = disp
                while True:
                    if stop_event is not None and stop_event.is_set():
                        raise TaskKilled('alt cycle stopped settling dispatch badges')
                    rem_settle = settle_deadline - time.monotonic()
                    if rem_settle <= 0:
                        return latest
                    if _interruptible_sleep(min(0.15, rem_settle), stop_event):
                        raise TaskKilled('alt cycle stopped settling dispatch badges')
                    fresh = driver.screenshot()
                    if fresh is not None:
                        latest = fresh
                        if _has_badges(fresh):
                            return fresh
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        if _interruptible_sleep(min(0.3, remaining), stop_event):
            raise TaskKilled('alt cycle stopped waiting for crystal boss dispatch screen')


def _dispatch_idle_squad_to_crystal_boss(
    driver,
    matcher: TemplateMatcher,
    assets_dir: str,
    stop_event: Optional[threading.Event],
) -> str:
    """Select an idle squad on the Dispatch screen and tap send_out_btn.

    Returns one of: 'dispatched', 'all_busy', 'no_dispatch_screen', 'send_failed'.
    """
    disp = _wait_for_crystal_boss_dispatch_screen(
        driver=driver,
        matcher=matcher,
        assets_dir=assets_dir,
        stop_event=stop_event,
        timeout=4.0,
    )
    if disp is None:
        return 'no_dispatch_screen'

    idle_path = os.path.join(assets_dir, 'squad_idle_zz.png')
    busy_path = os.path.join(assets_dir, 'squad_busy_arrow.png')
    send_out_path = os.path.join(assets_dir, 'send_out_btn.png')

    selected_squad = None
    saw_busy = False
    for squad_id in (1, 2, 3, 4):
        slot = DISPATCH_SQUAD_SLOTS.get(squad_id)
        if slot is None:
            continue
        sx1, cx = slot
        badge_roi = (sx1 - 6, 1388, sx1 + 56, 1452)
        is_idle = matcher.find_template(
            disp, idle_path, threshold=0.78, scan_area=badge_roi
        ) is not None
        is_busy = matcher.find_template(
            disp, busy_path, threshold=0.78, scan_area=badge_roi
        ) is not None
        if is_busy:
            saw_busy = True
        if is_idle and not is_busy:
            selected_squad = (squad_id, cx)
            break

    if selected_squad is not None:
        squad_id, cx = selected_squad
        print(f"[*] [alt] Crystal Boss: selecting idle Squad {squad_id} at ({cx}, 1445)...")
        driver.tap(cx, 1445)
        if _interruptible_sleep(0.3, stop_event):
            raise TaskKilled('alt cycle stopped after selecting crystal boss squad')
        send_pos = _poll_template_pos(
            driver, matcher, send_out_path, timeout=3.0, threshold=0.80, interval=0.3,
            stop_event=stop_event,
        )
        if send_pos is None:
            return 'send_failed'
        driver.tap(send_pos[0], send_pos[1])
        if _interruptible_sleep(0.5, stop_event):
            raise TaskKilled('alt cycle stopped after dispatching crystal boss squad')
        return 'dispatched'

    if saw_busy:
        if hasattr(driver, 'press_back'):
            driver.press_back()
            if _interruptible_sleep(0.4, stop_event):
                raise TaskKilled('alt cycle stopped closing busy dispatch screen')
        return 'all_busy'

    send_pos = matcher.find_template(disp, send_out_path, threshold=0.80)
    if send_pos is None:
        send_pos = _poll_template_pos(
            driver, matcher, send_out_path, timeout=2.0, threshold=0.80, interval=0.3,
            stop_event=stop_event,
        )
    if send_pos is None:
        return 'send_failed'
    driver.tap(send_pos[0], send_pos[1])
    if _interruptible_sleep(0.5, stop_event):
        raise TaskKilled('alt cycle stopped after dispatching crystal boss squad')
    return 'dispatched'


def _achievement_icon_has_red_dot(
    screen,
    center_xy: Tuple[int, int],
    min_red_pixels: int = 40,
) -> bool:
    """Return True if the top-right corner of the matched achievement icon has a red dot."""
    if screen is None or not hasattr(screen, 'shape') or len(screen.shape) < 3 or screen.shape[2] < 3:
        return False
    h, w = screen.shape[:2]
    cx, cy = int(center_xy[0]), int(center_xy[1])
    x1 = max(0, min(w, cx + 5))
    x2 = max(0, min(w, cx + 55))
    y1 = max(0, min(h, cy - 52))
    y2 = max(0, min(h, cy - 5))
    if x2 <= x1 or y2 <= y1:
        return False
    roi = screen[y1:y2, x1:x2]
    red_mask = (roi[:, :, 2] > 180) & (roi[:, :, 1] < 65) & (roi[:, :, 0] < 65)
    return int(np.count_nonzero(red_mask)) >= int(min_red_pixels)


def _attack_crystal_boss(
    driver,
    acc: dict,
    assets_dir: str,
    matcher: TemplateMatcher,
    ocr_engine,
    stop_event: Optional[threading.Event],
    stuck_task_cls=ExitStuckStateTask,
    pre_screen=None,
    dump_dir: Optional[str] = None,
) -> dict:
    """Detect Crystal Boss entry icon, check remaining attacks, jump to Boss, and attack.

    Returns a dict: {'detected': bool, 'attacks_dispatched': int,
                     'remaining_before': Optional[int], 'total': Optional[int], 'status': str}.
    """
    result = {
        'detected': False,
        'attacks_dispatched': 0,
        'remaining_before': None,
        'total': None,
        'chest_tapped': False,
        'achievement_claimed': False,
        'status': 'not_found',
        'error_detail': '',
        'error_screenshot': None,
    }

    entry_path = os.path.join(assets_dir, CRYSTAL_BOSS_ENTRY_TEMPLATE)
    if not os.path.isfile(entry_path):
        return result

    screen = pre_screen if pre_screen is not None else driver.screenshot()
    if screen is None:
        return result

    entry_pos = matcher.find_template(
        screen, entry_path, threshold=0.80, scan_area=CRYSTAL_BOSS_ENTRY_SCAN_AREA
    )
    if entry_pos is None:
        return result

    result['detected'] = True
    goto_path = os.path.join(assets_dir, CRYSTAL_BOSS_GOTO_TEMPLATE)
    attack_path = os.path.join(assets_dir, CRYSTAL_BOSS_ATTACK_TEMPLATE)
    boss_pos = acc.get('crystal_boss_pos', CRYSTAL_BOSS_TAP_POS)
    if not isinstance(boss_pos, (tuple, list)) or len(boss_pos) != 2:
        boss_pos = CRYSTAL_BOSS_TAP_POS
    boss_xy = (int(boss_pos[0]), int(boss_pos[1]))
    return_wait = max(
        0.0, float(acc.get('crystal_boss_return_wait', DEFAULT_CRYSTAL_BOSS_RETURN_WAIT))
    )

    def _open_event_and_find_goto():
        if _interruptible_sleep(0.8, stop_event):
            raise TaskKilled('alt cycle stopped opening crystal boss event')
        g_pos, ev_screen = _poll_template_with_screen(
            driver,
            matcher,
            goto_path,
            timeout=2.4,
            threshold=0.80,
            scan_area=CRYSTAL_BOSS_GOTO_SCAN_AREA,
            interval=0.4,
            stop_event=stop_event,
        )
        if g_pos is None and ev_screen is not None:
            boss_tab_pos = _find_any_ocr_target_center(
                ocr_engine, ev_screen, ('首领', '首領'), scan_area=CRYSTAL_BOSS_TAB_OCR_AREA
            )
            if boss_tab_pos is not None:
                print(f"[*] [alt] Crystal Boss: switching to 首领 tab at {boss_tab_pos}...")
                driver.tap(boss_tab_pos[0], boss_tab_pos[1])
                if _interruptible_sleep(0.6, stop_event):
                    raise TaskKilled('alt cycle stopped switching to crystal boss tab')
                g_pos, ev_screen = _poll_template_with_screen(
                    driver,
                    matcher,
                    goto_path,
                    timeout=2.4,
                    threshold=0.80,
                    scan_area=CRYSTAL_BOSS_GOTO_SCAN_AREA,
                    interval=0.4,
                    stop_event=stop_event,
                )
        return g_pos, ev_screen

    def _dismiss_record_popup_if_present() -> bool:
        cur = driver.screenshot()
        if cur is None:
            return False
        confirm_pos = None
        confirm_path = os.path.join(assets_dir, CRYSTAL_BOSS_RECORD_CONFIRM_TEMPLATE)
        if os.path.isfile(confirm_path):
            confirm_pos = matcher.find_template(
                cur,
                confirm_path,
                threshold=0.80,
                scan_area=CRYSTAL_BOSS_RECORD_CONFIRM_SCAN_AREA,
            )
        if confirm_pos is None and ocr_engine is not None:
            confirm_pos = _find_any_ocr_target_center(
                ocr_engine,
                cur,
                CRYSTAL_BOSS_RECORD_CONFIRM_OCR_KEYWORDS,
                scan_area=CRYSTAL_BOSS_RECORD_CONFIRM_SCAN_AREA,
            )
        if confirm_pos is None:
            return False
        # TODO(temp): remove this dump + CRYSTAL_BOSS_RECORD_CONFIRM_OCR_KEYWORDS fallback
        # once Traditional crystal_boss_record_confirm_btn.png is cropped from the saved screenshot.
        try:
            if (
                dump_dir
                and isinstance(cur, np.ndarray)
                and cur.ndim == 3
                and cur.shape[:2] == (1600, 900)
                and float(cur.std()) > 5.0
            ):
                os.makedirs(dump_dir, exist_ok=True)
                snap_path = os.path.join(dump_dir, 'crystal_boss_record_popup.png')
                if _write_image_unicode(snap_path, cur):
                    print(f"[*] [alt] Crystal Boss: saved record popup screenshot to {snap_path}")
        except Exception:
            pass
        print(
            f"[*] [alt] Crystal Boss: new record popup detected — "
            f"tapping 确定 at {confirm_pos}..."
        )
        driver.tap(confirm_pos[0], confirm_pos[1])
        if _interruptible_sleep(0.6, stop_event):
            raise TaskKilled('alt cycle stopped dismissing crystal boss record popup')
        return True

    def _find_attack_btn_on_boss(allow_recenter: bool = False) -> Optional[Tuple[int, int]]:
        cur = driver.screenshot()
        if cur is not None:
            atk = matcher.find_template(
                cur, attack_path, threshold=0.78, scan_area=CRYSTAL_BOSS_ATTACK_SCAN_AREA
            )
            if atk is not None:
                return atk

        for tap_attempt in range(2):
            print(
                f"[*] [alt] Crystal Boss: tapping boss at {boss_xy} "
                f"(attempt {tap_attempt + 1}/2)..."
            )
            driver.tap(boss_xy[0], boss_xy[1])
            atk = _poll_template_pos(
                driver,
                matcher,
                attack_path,
                timeout=3.0 if tap_attempt == 0 else 2.5,
                threshold=0.78,
                scan_area=CRYSTAL_BOSS_ATTACK_SCAN_AREA,
                interval=0.4,
                stop_event=stop_event,
            )
            if atk is not None:
                return atk

        if allow_recenter:
            cur2 = driver.screenshot()
            re_entry = (
                matcher.find_template(
                    cur2, entry_path, threshold=0.80, scan_area=CRYSTAL_BOSS_ENTRY_SCAN_AREA
                )
                if cur2 is not None
                else None
            )
            if re_entry is not None:
                print(f"[*] [alt] Crystal Boss: re-centering on boss via entry at {re_entry}...")
                driver.tap(re_entry[0], re_entry[1])
                re_goto, _ = _open_event_and_find_goto()
                if re_goto is not None:
                    driver.tap(re_goto[0], re_goto[1])
                    if _interruptible_sleep(1.8, stop_event):
                        raise TaskKilled('alt cycle stopped re-centering on crystal boss')
                    driver.tap(boss_xy[0], boss_xy[1])
                    return _poll_template_pos(
                        driver,
                        matcher,
                        attack_path,
                        timeout=3.0,
                        threshold=0.78,
                        scan_area=CRYSTAL_BOSS_ATTACK_SCAN_AREA,
                        interval=0.4,
                        stop_event=stop_event,
                    )
        return None

    def _claim_achievement_rewards_on_event_screen(ev_screen) -> bool:
        if ev_screen is None:
            return False
        ach_path = os.path.join(assets_dir, CRYSTAL_BOSS_ACHIEVEMENT_TEMPLATE)
        if not os.path.isfile(ach_path):
            return False
        if hasattr(matcher, 'find_template_color'):
            ach_pos = matcher.find_template_color(
                ev_screen,
                ach_path,
                threshold=0.80,
                scan_area=CRYSTAL_BOSS_ACHIEVEMENT_SCAN_AREA,
            )
        else:
            ach_pos = matcher.find_template(
                ev_screen,
                ach_path,
                threshold=0.80,
                scan_area=CRYSTAL_BOSS_ACHIEVEMENT_SCAN_AREA,
            )
        if ach_pos is None or not _achievement_icon_has_red_dot(ev_screen, ach_pos):
            return False

        print(f"[*] [alt] Crystal Boss: achievement red dot detected at {ach_pos} — opening...")
        driver.tap(ach_pos[0], ach_pos[1])
        if _interruptible_sleep(0.9, stop_event):
            raise TaskKilled('alt cycle stopped opening crystal boss achievements')

        popup_screen = driver.screenshot()
        claim_pos = None
        claim_path = os.path.join(assets_dir, CRYSTAL_BOSS_ACHIEVEMENT_CLAIM_ALL_TEMPLATE)
        if popup_screen is not None and os.path.isfile(claim_path):
            claim_pos = matcher.find_template(
                popup_screen,
                claim_path,
                threshold=0.80,
                scan_area=CRYSTAL_BOSS_ACHIEVEMENT_CLAIM_AREA,
            )

        close_path = os.path.join(assets_dir, GENERAL_CLOSE_BTN_TEMPLATE)
        if claim_pos is not None:
            print(f"[*] [alt] Crystal Boss: tapping achievement 一鍵領取 at {claim_pos}...")
            driver.tap(claim_pos[0], claim_pos[1])
            result['achievement_claimed'] = True
            if _interruptible_sleep(1.0, stop_event):
                raise TaskKilled('alt cycle stopped claiming crystal boss achievements')
            post_claim = driver.screenshot()
            if post_claim is not None and (
                not os.path.isfile(close_path)
                or matcher.find_template(
                    post_claim,
                    close_path,
                    threshold=0.80,
                    scan_area=CRYSTAL_BOSS_ACHIEVEMENT_CLOSE_AREA,
                )
                is None
            ):
                driver.tap(450, 200)
                if _interruptible_sleep(0.6, stop_event):
                    raise TaskKilled('alt cycle stopped dismissing achievement reward banner')
        else:
            print('[*] [alt] Crystal Boss: achievement 一鍵領取 button not found — closing popup.')

        after_screen = driver.screenshot()
        close_pos = (
            matcher.find_template(
                after_screen,
                close_path,
                threshold=0.80,
                scan_area=CRYSTAL_BOSS_ACHIEVEMENT_CLOSE_AREA,
            )
            if (after_screen is not None and os.path.isfile(close_path))
            else None
        )
        if close_pos is not None:
            print(f"[*] [alt] Crystal Boss: closing achievement popup at {close_pos}...")
            driver.tap(close_pos[0], close_pos[1])
            if _interruptible_sleep(0.6, stop_event):
                raise TaskKilled('alt cycle stopped closing crystal boss achievements')
        else:
            back_path = os.path.join(assets_dir, 'go_back_btn.png')
            back_pos = (
                matcher.find_template(after_screen, back_path, threshold=0.80)
                if (after_screen is not None and os.path.isfile(back_path))
                else None
            )
            if back_pos is not None:
                driver.tap(back_pos[0], back_pos[1])
            elif hasattr(driver, 'press_back'):
                driver.press_back()
            if _interruptible_sleep(0.6, stop_event):
                raise TaskKilled('alt cycle stopped closing crystal boss achievements')
        # Return True whenever the popup was opened so callers always refresh event_screen
        return True

    def _tap_blue_chest_on_event_screen(ev_screen) -> bool:
        if ev_screen is None:
            return False
        chest_path = os.path.join(assets_dir, CRYSTAL_BOSS_CHEST_TEMPLATE)
        chest_pos = (
            matcher.find_template(
                ev_screen,
                chest_path,
                threshold=0.72,
                scan_area=CRYSTAL_BOSS_CHEST_SCAN_AREA,
            )
            if os.path.isfile(chest_path)
            else None
        )
        if chest_pos is None:
            return False
        print(f"[*] [alt] Crystal Boss: tapping blue chest at {chest_pos}...")
        driver.tap(chest_pos[0], chest_pos[1])
        result['chest_tapped'] = True
        if _interruptible_sleep(1.0, stop_event):
            raise TaskKilled('alt cycle stopped after tapping crystal boss chest')
        post_chest = driver.screenshot()
        if post_chest is not None and (
            matcher.find_template(
                post_chest, os.path.join(assets_dir, 'go_back_btn.png'), threshold=0.80
            )
            is None
            and matcher.find_template(
                post_chest, os.path.join(assets_dir, 'base_btn.png'), threshold=0.82
            )
            is None
            and matcher.find_template(
                post_chest, os.path.join(assets_dir, 'world_btn.png'), threshold=0.82
            )
            is None
        ):
            driver.tap(450, 200)
            if _interruptible_sleep(0.6, stop_event):
                raise TaskKilled('alt cycle stopped dismissing crystal boss chest reward')
        return True

    try:
        print(f"[*] [alt] Crystal Boss entry icon detected at {entry_pos} — tapping...")
        driver.tap(entry_pos[0], entry_pos[1])
        goto_pos, event_screen = _open_event_and_find_goto()
        if event_screen is None:
            print('[-] [alt] Crystal Boss event screen unavailable — skipping.')
            result['status'] = 'goto_not_found'
            return result

        txts = []
        if ocr_engine is not None and hasattr(ocr_engine, 'extract_texts'):
            try:
                txts = ocr_engine.extract_texts(event_screen, CRYSTAL_BOSS_ATTEMPTS_OCR_AREA) or []
            except Exception as e:
                print(f"[-] [alt] Crystal Boss remaining attacks OCR error: {e}")
        remaining, total = _parse_crystal_boss_remaining_attacks(txts)
        result['remaining_before'] = remaining
        result['total'] = total
        print(
            f"[*] [alt] Crystal Boss remaining attacks OCR={txts!r} -> "
            f"{remaining}/{total if total is not None else '?'}"
        )

        if remaining is not None and remaining <= 0:
            if _claim_achievement_rewards_on_event_screen(event_screen):
                refreshed = driver.screenshot()
                if refreshed is not None:
                    event_screen = refreshed
            if not _tap_blue_chest_on_event_screen(event_screen):
                print(
                    '[*] [alt] Crystal Boss has 0 attacks remaining today '
                    '(blue chest not matched) — exiting.'
                )
            result['status'] = 'no_attacks_left'
            return result
        if goto_pos is None:
            print('[-] [alt] Crystal Boss 前往 button not found — skipping.')
            result['status'] = 'goto_not_found'
            return result
        if remaining is None:
            print('[-] [alt] Could not parse Crystal Boss remaining attack count — skipping.')
            result['status'] = 'count_unreadable'
            return result

        print(f"[*] [alt] Tapping Crystal Boss 前往 at {goto_pos}...")
        driver.tap(goto_pos[0], goto_pos[1])
        if _interruptible_sleep(1.8, stop_event):
            raise TaskKilled('alt cycle stopped jumping to crystal boss')

        dispatched = 0
        last_stop_reason = ''
        for idx in range(remaining):
            if stop_event is not None and stop_event.is_set():
                raise TaskKilled('alt cycle stopped during crystal boss attack loop')

            attack_done = False
            max_busy_retries = 1 if idx > 0 else 0
            for busy_try in range(max_busy_retries + 1):
                atk_pos = _find_attack_btn_on_boss(allow_recenter=(idx > 0 or busy_try > 0))
                if atk_pos is None:
                    last_stop_reason = 'attack_btn_not_found'
                    print(
                        f"[-] [alt] Crystal Boss attack button not found "
                        f"(attack {idx + 1}/{remaining}) — stopping."
                    )
                    break

                print(f"[*] [alt] Crystal Boss: tapping attack button at {atk_pos}...")
                driver.tap(atk_pos[0], atk_pos[1])
                status = _dispatch_idle_squad_to_crystal_boss(
                    driver=driver,
                    matcher=matcher,
                    assets_dir=assets_dir,
                    stop_event=stop_event,
                )
                if status == 'dispatched':
                    attack_done = True
                    break
                if status == 'all_busy' and busy_try < max_busy_retries:
                    extra_wait = min(15.0, return_wait) if return_wait > 0 else 0.0
                    print(
                        f"[*] [alt] Crystal Boss: squads still busy after return wait — "
                        f"waiting extra {extra_wait:.0f}s before retrying attack {idx + 1}/{remaining}..."
                    )
                    if extra_wait > 0 and _interruptible_sleep(extra_wait, stop_event):
                        raise TaskKilled('alt cycle stopped waiting for returning boss squad')
                    _dismiss_record_popup_if_present()
                    continue
                last_stop_reason = status
                print(
                    f"[-] [alt] Crystal Boss dispatch failed ({status}) "
                    f"on attack {idx + 1}/{remaining} — stopping."
                )
                break

            if not attack_done:
                break

            dispatched += 1
            result['attacks_dispatched'] = dispatched
            print(
                f"[*] [alt] Crystal Boss attack {dispatched}/{remaining} dispatched — "
                f"waiting {return_wait:.0f}s for squad to return..."
            )
            if return_wait > 0:
                if _interruptible_sleep(return_wait, stop_event):
                    raise TaskKilled('alt cycle stopped waiting for crystal boss squad return')
            _dismiss_record_popup_if_present()

        if dispatched >= remaining:
            result['status'] = 'completed'
            # After finishing all attacks, re-open Crystal Boss entry to tap the right-side chest;
            # finally: _return_to_world_map() then returns back to the World Map.
            post_screen = driver.screenshot()
            post_entry_pos = (
                matcher.find_template(
                    post_screen,
                    entry_path,
                    threshold=0.80,
                    scan_area=CRYSTAL_BOSS_ENTRY_SCAN_AREA,
                )
                if post_screen is not None
                else None
            )
            if post_entry_pos is not None:
                print(
                    f"[*] [alt] Crystal Boss: all {remaining} attack(s) finished — "
                    f"re-opening entry at {post_entry_pos} to claim chest..."
                )
                driver.tap(post_entry_pos[0], post_entry_pos[1])
                _, post_event_screen = _open_event_and_find_goto()
                if _claim_achievement_rewards_on_event_screen(post_event_screen):
                    refreshed = driver.screenshot()
                    if refreshed is not None:
                        post_event_screen = refreshed
                if not _tap_blue_chest_on_event_screen(post_event_screen):
                    print('[*] [alt] Crystal Boss: blue chest not matched after attacks.')
            else:
                print(
                    '[*] [alt] Crystal Boss: entry icon not matched after attacks '
                    '— skipping chest claim.'
                )
        elif dispatched == 0 and last_stop_reason == 'all_busy':
            result['status'] = 'all_busy'
        elif dispatched > 0:
            result['status'] = 'partial'
            result['error_detail'] = last_stop_reason
        else:
            result['status'] = 'dispatch_failed'
            result['error_detail'] = last_stop_reason
        return result
    except TaskKilled:
        raise
    except Exception as e:
        print(f"[-] [alt] Crystal Boss error: {e}")
        print(traceback.format_exc())
        result['status'] = f'error: {e}'
        return result
    finally:
        if (
            result.get('detected')
            and result.get('status') not in CRYSTAL_BOSS_OK_STATUSES
            and result.get('error_screenshot') is None
        ):
            try:
                result['error_screenshot'] = driver.screenshot()
            except Exception as e:
                print(f"[-] [alt] Failed to capture Crystal Boss error screenshot: {e}")
        try:
            _return_to_world_map(
                driver, assets_dir, matcher, stop_event, stuck_task_cls=stuck_task_cls
            )
        except TaskKilled:
            raise
        except Exception as exc:
            print(f"[-] [alt] Cleanup _return_to_world_map failed after Crystal Boss: {exc}")


def _tap_base_and_gold_mine(
    driver,
    acc: dict,
    assets_dir: str,
    matcher: TemplateMatcher,
    stop_event: Optional[threading.Event],
    stuck_task_cls=ExitStuckStateTask,
) -> bool:
    """Tap base_btn.png to open Base view, then tap gold_mine_pos and optional purple_mine_pos."""
    base_btn_path = os.path.join(assets_dir, 'base_btn.png')
    world_btn_path = os.path.join(assets_dir, 'world_btn.png')
    post_base_delay = float(acc.get('post_base_delay', DEFAULT_ALT_POST_BASE_DELAY))
    post_mine_delay = float(acc.get('post_mine_delay', DEFAULT_ALT_POST_MINE_DELAY))

    screen = driver.screenshot()
    if screen is None:
        print('[-] [alt] Screenshot failed before tapping base_btn.')
        return False

    base_pos = matcher.find_template(screen, base_btn_path, threshold=0.82)
    world_pos = matcher.find_template(screen, world_btn_path, threshold=0.82)

    for _ in range(3):
        if base_pos is not None or world_pos is not None:
            break
        try:
            stuck_task = stuck_task_cls(driver, kill_event=stop_event)
        except TypeError:
            stuck_task = stuck_task_cls(driver)
        if stuck_task.run(screen=screen):
            if _interruptible_sleep(0.5, stop_event):
                raise TaskKilled('alt cycle stopped clearing popup before base_btn')
        elif hasattr(driver, 'press_back'):
            print('[*] [alt] base_btn/world_btn not visible — pressing back to unwind overlay...')
            driver.press_back()
            if _interruptible_sleep(0.5, stop_event):
                raise TaskKilled('alt cycle stopped pressing back before base_btn')
        else:
            break
        screen = driver.screenshot()
        if screen is None:
            break
        base_pos = matcher.find_template(screen, base_btn_path, threshold=0.82)
        world_pos = matcher.find_template(screen, world_btn_path, threshold=0.82)

    if base_pos is not None:
        print(f"[*] [alt] Tapping base_btn at {base_pos}...")
        driver.tap(base_pos[0], base_pos[1])
        if post_base_delay > 0:
            if _interruptible_sleep(post_base_delay, stop_event):
                raise TaskKilled('alt cycle stopped after tapping base_btn')
    elif world_pos is not None:
        print('[*] [alt] Already in Base view (world_btn visible).')
    else:
        print('[-] [alt] Neither base_btn nor world_btn found — skipping gold mine tap.')
        return False

    mine_pos = acc.get('gold_mine_pos')
    if mine_pos is None:
        mine_pos = acc.get('gold_mine_fallback_pos')

    if isinstance(mine_pos, (tuple, list)) and len(mine_pos) == 2:
        fx, fy = int(mine_pos[0]), int(mine_pos[1])
        print(f"[*] [alt] Tapping gold mine at ({fx}, {fy})...")
        driver.tap(fx, fy)
        if post_mine_delay > 0:
            if _interruptible_sleep(post_mine_delay, stop_event):
                raise TaskKilled('alt cycle stopped after tapping gold mine')
        purple_pos = acc.get('purple_mine_pos')
        if isinstance(purple_pos, (tuple, list)) and len(purple_pos) == 2:
            px, py = int(purple_pos[0]), int(purple_pos[1])
            print(f"[*] [alt] Tapping purple mine at ({px}, {py})...")
            driver.tap(px, py)
            if post_mine_delay > 0:
                if _interruptible_sleep(post_mine_delay, stop_event):
                    raise TaskKilled('alt cycle stopped after tapping purple mine')
        return True

    print("[!] [alt] No gold_mine_pos configured — set 'gold_mine_pos': (x, y) in config.py.")
    return False


def _parse_alliance_tech_donations(texts) -> Tuple[Optional[int], Optional[int]]:
    """Parse remaining/total alliance tech donations (e.g. '捐献次数:14/30') from OCR texts.

    Returns (remaining, total) where either may be None if not recognized.
    """
    if not texts:
        return None, None
    candidates = [str(t) for t in texts if t is not None]
    joined = ' '.join(candidates)
    for text in candidates + [joined]:
        m = re.search(r'(\d+)\s*/\s*(\d+)', text)
        if m:
            rem = int(m.group(1))
            tot = int(m.group(2))
            if 0 < tot <= ALLIANCE_TECH_MAX_DONATIONS and 0 <= rem <= tot:
                return rem, tot
    for text in candidates + [joined]:
        m = re.search(r'(?:捐献次数|捐獻次數|次数|次數)\D*(\d+)', text)
        if m:
            rem = int(m.group(1))
            if 0 <= rem <= ALLIANCE_TECH_MAX_DONATIONS:
                return rem, None
    # When remaining donations == 0, the game replaces '捐獻次數:X/30' with a cooldown timer
    # such as ['00:14:11', '可捐獻'] / ['00:15:54', '可捐献'].
    if ('可捐献' in joined or '可捐獻' in joined) and re.search(r'\d{1,2}:\d{2}:\d{2}', joined):
        return 0, None
    return None, None


def _poll_ocr_any_target_center(
    driver,
    ocr_engine,
    target_texts,
    scan_area=None,
    timeout: float = 4.0,
    interval: float = 0.4,
    stop_event: Optional[threading.Event] = None,
) -> Optional[Tuple[int, int]]:
    """Poll screenshots until any target in `target_texts` matches via OCR."""
    targets = [str(t) for t in (target_texts or ()) if str(t).strip()]
    if not targets or ocr_engine is None:
        return None
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        if stop_event is not None and stop_event.is_set():
            raise TaskKilled('alt cycle stopped during OCR poll')
        screen = driver.screenshot()
        if screen is not None:
            pos = _find_any_ocr_target_center(ocr_engine, screen, targets, scan_area=scan_area)
            if pos is not None:
                return pos
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        if _interruptible_sleep(min(interval, remaining), stop_event):
            raise TaskKilled('alt cycle stopped during OCR poll')


def _run_alliance_tech_and_gifts(
    driver,
    assets_dir: str,
    matcher: TemplateMatcher,
    ocr_engine,
    stop_event: Optional[threading.Event],
    donate_enabled: bool = True,
    rmd_count: int = ALLIANCE_TECH_RMD_MATCH_ATTEMPTS,
    rmd_interval: float = ALLIANCE_TECH_RMD_TAP_INTERVAL,
) -> dict:
    """Open alliance menu before closing game: donate recommended Alliance Tech, then claim Alliance Gifts.

    If ``donate_enabled`` is False, skips Alliance Tech donation and proceeds directly to Alliance Gifts.
    If ``rmd_count <= 0``, skips ``contribute_btn_rmd`` donations completely.
    If '同盟科技' is not found via OCR when donations are enabled (e.g. account is not in an alliance),
    exits immediately.
    """
    result = {
        'entered': False,
        'tech_found': False,
        'tech_disabled': False,
        'tech_donated': 0,
        'tech_rmd_tapped': 0,
        'tech_remaining_before': None,
        'tech_total': None,
        'gifts_opened': False,
        'gifts_normal_claimed': False,
        'gifts_advanced_claimed': False,
    }

    rmd_attempts = (
        ALLIANCE_TECH_RMD_MATCH_ATTEMPTS
        if rmd_count is None
        else max(0, int(rmd_count))
    )
    tap_wait = (
        ALLIANCE_TECH_RMD_TAP_INTERVAL
        if rmd_interval is None
        else max(0.0, float(rmd_interval))
    )
    idle_wait = min(tap_wait, ALLIANCE_TECH_RMD_IDLE_INTERVAL) if tap_wait > 0 else 0.0

    entry_path = os.path.join(assets_dir, ALLIANCE_ENTRY_TEMPLATE)
    if not os.path.isfile(entry_path):
        return result

    screen = driver.screenshot()
    if screen is None:
        return result

    entry_pos = matcher.find_template(screen, entry_path, threshold=0.80)
    if entry_pos is None:
        return result

    try:
        print(f"[*] [alt] Alliance routine: tapping alliance_entry at {entry_pos}...")
        driver.tap(entry_pos[0], entry_pos[1])
        result['entered'] = True
        if _interruptible_sleep(1.5, stop_event):
            raise TaskKilled('alt cycle stopped opening alliance menu')

        if not donate_enabled:
            result['tech_disabled'] = True
            print('[*] [alt] Alliance Tech donate disabled — skipping 同盟科技, checking 同盟礼物...')
        else:
            tech_pos = _poll_ocr_any_target_center(
                driver,
                ocr_engine,
                ('同盟科技',),
                scan_area=ALLIANCE_MENU_BUTTONS_AREA,
                timeout=4.0,
                interval=0.4,
                stop_event=stop_event,
            )
            if tech_pos is None:
                print('[*] [alt] Alliance routine: 同盟科技 not found via OCR — exiting game.')
                return result

            result['tech_found'] = True
            print(f"[*] [alt] Alliance routine: tapping 同盟科技 at {tech_pos}...")
            driver.tap(tech_pos[0], tech_pos[1])
            if _interruptible_sleep(1.2, stop_event):
                raise TaskKilled('alt cycle stopped opening alliance tech')

            like_path = os.path.join(assets_dir, ALLIANCE_TECH_LIKE_ICON_TEMPLATE)
            contribute_path = os.path.join(assets_dir, CONTRIBUTE_BTN_TEMPLATE)
            contribute_rmd_path = os.path.join(assets_dir, CONTRIBUTE_BTN_RMD_TEMPLATE)
            close_path = os.path.join(assets_dir, GENERAL_CLOSE_BTN_TEMPLATE)

            like_pos = _poll_template_pos(
                driver,
                matcher,
                like_path,
                timeout=3.5,
                threshold=0.82,
                scan_area=ALLIANCE_TECH_TREE_AREA,
                interval=0.4,
                stop_event=stop_event,
            )
            if like_pos is not None:
                print(f"[*] [alt] Alliance Tech: tapping recommended thumbs-up icon at {like_pos}...")
                driver.tap(like_pos[0], like_pos[1])
                if _interruptible_sleep(1.0, stop_event):
                    raise TaskKilled('alt cycle stopped opening alliance tech detail')

                contribute_pos, detail_screen = _poll_template_with_screen(
                    driver,
                    matcher,
                    contribute_path,
                    timeout=3.0,
                    threshold=0.85,
                    scan_area=ALLIANCE_TECH_CONTRIBUTE_BTN_AREA,
                    interval=0.4,
                    stop_event=stop_event,
                )
                txts = []
                if detail_screen is not None and ocr_engine is not None and hasattr(ocr_engine, 'extract_texts'):
                    try:
                        txts = ocr_engine.extract_texts(detail_screen, ALLIANCE_TECH_COUNT_OCR_AREA) or []
                    except Exception as e:
                        print(f"[-] [alt] Alliance Tech donation count OCR error: {e}")

                remaining, total = _parse_alliance_tech_donations(txts)
                result['tech_remaining_before'] = remaining
                result['tech_total'] = total
                print(
                    f"[*] [alt] Alliance Tech donations OCR={txts!r} -> "
                    f"{remaining}/{total if total is not None else '?'}"
                )

                if remaining is not None and remaining > 0 and contribute_pos is not None:
                    print(
                        f"[*] [alt] Alliance Tech: tapping contribute_btn at {contribute_pos} "
                        f"x{remaining}..."
                    )
                    for _ in range(remaining):
                        if stop_event is not None and stop_event.is_set():
                            raise TaskKilled('alt cycle stopped during alliance tech donations')
                        driver.tap(contribute_pos[0], contribute_pos[1])
                        result['tech_donated'] += 1
                        if _interruptible_sleep(0.15, stop_event):
                            raise TaskKilled('alt cycle stopped during alliance tech donations')
                    if _interruptible_sleep(0.5, stop_event):
                        raise TaskKilled('alt cycle stopped after alliance tech donations')

                    if rmd_attempts <= 0:
                        print('[*] [alt] Alliance Tech: rmd_count=0 — skipping rmd donations.')
                    elif os.path.isfile(contribute_rmd_path):
                        rmd_taps = 0
                        for _ in range(rmd_attempts):
                            if stop_event is not None and stop_event.is_set():
                                raise TaskKilled('alt cycle stopped during alliance tech rmd donations')
                            rmd_screen = driver.screenshot()
                            tapped_this_round = False
                            if rmd_screen is not None:
                                if hasattr(matcher, 'find_template_color'):
                                    rmd_pos = matcher.find_template_color(
                                        rmd_screen,
                                        contribute_rmd_path,
                                        threshold=0.85,
                                    )
                                else:
                                    rmd_pos = matcher.find_template(
                                        rmd_screen,
                                        contribute_rmd_path,
                                        threshold=0.85,
                                    )
                                if rmd_pos is not None:
                                    driver.tap(rmd_pos[0], rmd_pos[1])
                                    rmd_taps += 1
                                    tapped_this_round = True
                            sleep_s = tap_wait if tapped_this_round else idle_wait
                            if _interruptible_sleep(sleep_s, stop_event):
                                raise TaskKilled('alt cycle stopped during alliance tech rmd donations')
                        result['tech_rmd_tapped'] = rmd_taps
                        if rmd_taps > 0:
                            print(
                                f"[*] [alt] Alliance Tech: matched & tapped contribute_btn_rmd "
                                f"x{rmd_taps}/{rmd_attempts}."
                            )
                            if _interruptible_sleep(0.5, stop_event):
                                raise TaskKilled('alt cycle stopped after alliance tech rmd donations')
                elif remaining is not None and remaining > 0 and contribute_pos is None:
                    print('[-] [alt] Alliance Tech: contribute_btn.png not matched — skipping donations.')

                # Close #1: exit donation detail modal
                detail_close_pos = _poll_template_pos(
                    driver,
                    matcher,
                    close_path,
                    timeout=3.0,
                    threshold=0.80,
                    scan_area=ALLIANCE_TECH_DETAIL_CLOSE_AREA,
                    interval=0.4,
                    stop_event=stop_event,
                )
                if detail_close_pos is not None:
                    print(f"[*] [alt] Alliance Tech: closing donation modal at {detail_close_pos}...")
                    driver.tap(detail_close_pos[0], detail_close_pos[1])
                    if _interruptible_sleep(0.8, stop_event):
                        raise TaskKilled('alt cycle stopped closing alliance tech detail')
                else:
                    print('[-] [alt] Alliance Tech: donation modal general_close_btn not found.')
            else:
                print('[*] [alt] Alliance Tech: thumbs-up icon not found — skipping donations.')

            # Close #2: exit alliance tech page back to alliance menu
            page_close_pos = _poll_template_pos(
                driver,
                matcher,
                close_path,
                timeout=3.0,
                threshold=0.80,
                scan_area=ALLIANCE_TECH_PAGE_CLOSE_AREA,
                interval=0.4,
                stop_event=stop_event,
            )
            if page_close_pos is None:
                print('[-] [alt] Alliance Tech: page general_close_btn not found — skipping gifts.')
                return result

            print(f"[*] [alt] Alliance Tech: closing tech page at {page_close_pos}...")
            driver.tap(page_close_pos[0], page_close_pos[1])
            if _interruptible_sleep(1.0, stop_event):
                raise TaskKilled('alt cycle stopped closing alliance tech page')

        # Search and open 同盟礼物 via OCR
        gift_pos = _poll_ocr_any_target_center(
            driver,
            ocr_engine,
            ('同盟礼物', '同盟禮物'),
            scan_area=ALLIANCE_MENU_BUTTONS_AREA,
            timeout=4.0,
            interval=0.4,
            stop_event=stop_event,
        )
        if gift_pos is None:
            print('[-] [alt] Alliance routine: 同盟礼物 not found via OCR — skipping gifts.')
            return result

        result['gifts_opened'] = True
        print(f"[*] [alt] Alliance Gifts: tapping 同盟礼物 at {gift_pos}...")
        driver.tap(gift_pos[0], gift_pos[1])
        if _interruptible_sleep(1.2, stop_event):
            raise TaskKilled('alt cycle stopped opening alliance gifts')

        claim_all_path = os.path.join(assets_dir, ALLIANCE_GIFT_CLAIM_ALL_TEMPLATE)
        claim_all_adv_path = os.path.join(assets_dir, ALLIANCE_GIFT_CLAIM_ALL_ADVANCED_TEMPLATE)
        advanced_tab_path = os.path.join(assets_dir, ALLIANCE_GIFT_ADVANCED_TAB_TEMPLATE)

        # Normal tab: tap 一键领取 (template match), then tap screen center once
        normal_claim_pos = _poll_template_pos(
            driver,
            matcher,
            claim_all_path,
            timeout=3.0,
            threshold=0.80,
            scan_area=ALLIANCE_GIFT_CLAIM_AREA,
            interval=0.4,
            stop_event=stop_event,
        )
        if normal_claim_pos is not None:
            print(f"[*] [alt] Alliance Gifts: tapping 一键领取 (normal) at {normal_claim_pos}...")
            driver.tap(normal_claim_pos[0], normal_claim_pos[1])
            result['gifts_normal_claimed'] = True
            if _interruptible_sleep(1.5, stop_event):
                raise TaskKilled('alt cycle stopped after claiming normal alliance gifts')
            print(f"[*] [alt] Alliance Gifts: tapping center at {ALLIANCE_GIFT_CENTER_TAP_POS}...")
            driver.tap(ALLIANCE_GIFT_CENTER_TAP_POS[0], ALLIANCE_GIFT_CENTER_TAP_POS[1])
            if _interruptible_sleep(0.8, stop_event):
                raise TaskKilled('alt cycle stopped after center tap (normal gifts)')
        else:
            print('[*] [alt] Alliance Gifts: 一键领取 (normal) not matched — continuing to 高级.')

        # Switch to 高级 tab (template match)
        adv_tab_pos = _poll_template_pos(
            driver,
            matcher,
            advanced_tab_path,
            timeout=3.0,
            threshold=0.80,
            scan_area=ALLIANCE_GIFT_ADVANCED_TAB_AREA,
            interval=0.4,
            stop_event=stop_event,
        )
        if adv_tab_pos is None:
            print('[-] [alt] Alliance Gifts: 高级 tab not matched — skipping advanced gifts.')
            return result

        print(f"[*] [alt] Alliance Gifts: tapping 高级 tab at {adv_tab_pos}...")
        driver.tap(adv_tab_pos[0], adv_tab_pos[1])
        if _interruptible_sleep(1.2, stop_event):
            raise TaskKilled('alt cycle stopped switching to 高级 gifts tab')

        # Advanced tab: tap 全部领取 (template match), then tap screen center once
        adv_claim_pos = _poll_template_pos(
            driver,
            matcher,
            claim_all_adv_path,
            timeout=3.0,
            threshold=0.80,
            scan_area=ALLIANCE_GIFT_ADVANCED_CLAIM_AREA,
            interval=0.4,
            stop_event=stop_event,
        )
        if adv_claim_pos is not None:
            print(f"[*] [alt] Alliance Gifts: tapping 全部领取 (advanced) at {adv_claim_pos}...")
            driver.tap(adv_claim_pos[0], adv_claim_pos[1])
            result['gifts_advanced_claimed'] = True
            if _interruptible_sleep(1.5, stop_event):
                raise TaskKilled('alt cycle stopped after claiming advanced alliance gifts')
            print(f"[*] [alt] Alliance Gifts: tapping center at {ALLIANCE_GIFT_CENTER_TAP_POS}...")
            driver.tap(ALLIANCE_GIFT_CENTER_TAP_POS[0], ALLIANCE_GIFT_CENTER_TAP_POS[1])
            if _interruptible_sleep(0.8, stop_event):
                raise TaskKilled('alt cycle stopped after center tap (advanced gifts)')
        else:
            print('[*] [alt] Alliance Gifts: 全部领取 (advanced) not matched — done.')

        return result
    except TaskKilled:
        raise
    except Exception as e:
        print(f"[-] [alt] Alliance tech/gifts routine error: {e}")
        print(traceback.format_exc())
        return result


def _return_to_home_or_world(
    driver,
    assets_dir: str,
    matcher: TemplateMatcher,
    stop_event: Optional[threading.Event],
    max_attempts: int = 4,
) -> bool:
    """Exit alliance sub-pages back to Base or World Map without switching views."""
    base_btn_path = os.path.join(assets_dir, 'base_btn.png')
    world_btn_path = os.path.join(assets_dir, 'world_btn.png')
    go_back_path = os.path.join(assets_dir, 'go_back_btn.png')
    close_path = os.path.join(assets_dir, GENERAL_CLOSE_BTN_TEMPLATE)

    for _ in range(max_attempts):
        if stop_event is not None and stop_event.is_set():
            raise TaskKilled('alt cycle stopped while returning to home/world')
        screen = driver.screenshot()
        if screen is None:
            return False
        if (
            matcher.find_template(screen, world_btn_path, threshold=0.82) is not None
            or matcher.find_template(screen, base_btn_path, threshold=0.82) is not None
        ):
            return True
        back_pos = matcher.find_template(screen, go_back_path, threshold=0.80)
        if back_pos is not None:
            print(f"[*] [alt] Returning to home/world: tapping go_back_btn at {back_pos}...")
            driver.tap(back_pos[0], back_pos[1])
            if _interruptible_sleep(0.8, stop_event):
                raise TaskKilled('alt cycle stopped backing out to home/world')
            continue
        close_pos = matcher.find_template(screen, close_path, threshold=0.80)
        if close_pos is not None:
            print(f"[*] [alt] Returning to home/world: tapping general_close_btn at {close_pos}...")
            driver.tap(close_pos[0], close_pos[1])
            if _interruptible_sleep(0.6, stop_event):
                raise TaskKilled('alt cycle stopped closing modal before help check')
            continue
        break
    return False


def _tap_help_btn_if_present(
    driver,
    assets_dir: str,
    matcher: TemplateMatcher,
    stop_event: Optional[threading.Event],
) -> bool:
    """Tap help_btn.png once if visible on Base/World screen before closing game."""
    help_path = os.path.join(assets_dir, HELP_BTN_TEMPLATE)
    if not os.path.isfile(help_path):
        return False
    screen = driver.screenshot()
    if screen is None:
        return False
    help_pos = matcher.find_template(
        screen, help_path, threshold=0.82, scan_area=HELP_BTN_SCAN_AREA
    )
    if help_pos is None:
        return False
    print(f"[*] [alt] Help button detected at {help_pos} — tapping before exit...")
    driver.tap(help_pos[0], help_pos[1])
    if _interruptible_sleep(0.8, stop_event):
        raise TaskKilled('alt cycle stopped after tapping help button')
    return True


def _resolve_telegram_report_chats(cfg, user_id: str) -> List[int]:
    """Return deduplicated Telegram chat IDs permitted to receive reports for user_id."""
    chat_access = getattr(cfg, 'TELEGRAM_CHAT_ACCESS', None) or {}
    allowed_chats = getattr(cfg, 'TELEGRAM_ALLOWED_CHATS', None) or []
    return _shared_recipient_chat_ids(user_id, chat_access, allowed_chats)


def send_telegram_report(
    text: str,
    cfg=config,
    user_id: str = 'alt1',
    urlopen_fn: Optional[Callable] = None,
) -> int:
    """Send an outbound-only Telegram Bot API message without polling.

    Returns the number of chats successfully notified. Errors are logged and
    never propagated so the alt loop cannot crash.
    """
    token = str(getattr(cfg, 'TELEGRAM_BOT_TOKEN', '') or '').strip()
    if not token:
        return 0

    chats = _resolve_telegram_report_chats(cfg, user_id)
    if not chats:
        return 0

    opener = urlopen_fn or urllib.request.urlopen
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    sent = 0
    for cid in chats:
        payload = json.dumps({'chat_id': cid, 'text': text}).encode('utf-8')
        req = urllib.request.Request(
            url,
            data=payload,
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            resp = opener(req, timeout=10)
            if hasattr(resp, '__enter__') and hasattr(resp, '__exit__'):
                with resp:
                    pass
            sent += 1
        except Exception as e:
            print(f"[-] [alt] Failed to send Telegram report to chat {cid}: {e}")
    return sent


def _build_multipart_photo_body(
    chat_id: int,
    jpeg_bytes: bytes,
    caption: str = '',
    filename: str = 'alt_error.jpg',
) -> Tuple[bytes, str]:
    """Encode a Telegram sendPhoto multipart/form-data request body and boundary."""
    boundary = f"----AltBotBoundary{os.urandom(12).hex()}"
    parts: List[bytes] = []
    b_bound = boundary.encode('ascii')

    parts.append(
        b'--' + b_bound + b'\r\n'
        b'Content-Disposition: form-data; name="chat_id"\r\n\r\n'
        + str(chat_id).encode('utf-8')
        + b'\r\n'
    )
    cap = str(caption or '').strip()
    if cap:
        if len(cap) > 1024:
            cap = cap[:1021] + '...'
        parts.append(
            b'--' + b_bound + b'\r\n'
            b'Content-Disposition: form-data; name="caption"\r\n\r\n'
            + cap.encode('utf-8')
            + b'\r\n'
        )
    parts.append(
        b'--' + b_bound + b'\r\n'
        + f'Content-Disposition: form-data; name="photo"; filename="{filename}"\r\n'.encode('utf-8')
        + b'Content-Type: image/jpeg\r\n\r\n'
        + bytes(jpeg_bytes)
        + b'\r\n'
    )
    parts.append(b'--' + b_bound + b'--\r\n')
    return b''.join(parts), boundary


def send_telegram_photo(
    image,
    caption: str = '',
    cfg=config,
    user_id: str = 'alt1',
    urlopen_fn: Optional[Callable] = None,
    quality: int = 80,
) -> int:
    """Send an outbound-only Telegram Bot API photo (OpenCV BGR image) without polling.

    Returns the number of chats successfully notified. Errors are logged and
    never propagated so the alt loop cannot crash.
    """
    if image is None or getattr(image, 'size', 0) == 0:
        return 0

    token = str(getattr(cfg, 'TELEGRAM_BOT_TOKEN', '') or '').strip()
    if not token:
        return 0

    chats = _resolve_telegram_report_chats(cfg, user_id)
    if not chats:
        return 0

    try:
        ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    except Exception as e:
        print(f"[-] [alt] Failed to encode Telegram error screenshot: {e}")
        return 0
    if not ok or buf is None:
        print('[-] [alt] Failed to encode Telegram error screenshot (imencode returned False).')
        return 0
    jpeg_bytes = buf.tobytes()

    opener = urlopen_fn or urllib.request.urlopen
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    sent = 0
    for cid in chats:
        body, boundary = _build_multipart_photo_body(cid, jpeg_bytes, caption=caption)
        req = urllib.request.Request(
            url,
            data=body,
            headers={'Content-Type': f'multipart/form-data; boundary={boundary}'},
            method='POST',
        )
        try:
            resp = opener(req, timeout=15)
            if hasattr(resp, '__enter__') and hasattr(resp, '__exit__'):
                with resp:
                    pass
            sent += 1
        except Exception as e:
            print(f"[-] [alt] Failed to send Telegram error screenshot to chat {cid}: {e}")
    return sent


def _write_supervisor_busy(busy_path: Optional[str], phase: Optional[str]) -> None:
    """Atomically write or clear logs_alt/.supervisor_busy with {'phase': phase, 'ts': ...}."""
    try:
        _shared_write_supervisor_busy(busy_path, phase)
    except Exception:
        pass


def report_crash_screenshot(
    cfg=config,
    reason: str = '',
    exit_code: Optional[int] = None,
    driver=None,
    account: Optional[dict] = None,
    driver_builder=build_alt_driver,
    report_fn: Optional[Callable[[str], object]] = None,
    photo_report_fn: Optional[Callable[[object, str], object]] = None,
    supervisor_busy_path: Optional[str] = None,
) -> int:
    """Best-effort capture screenshot, close game app, and send Telegram crash report + photo.

    Returns the number of accounts notified. Errors are swallowed and logged.
    """
    if account is not None:
        targets = [resolve_alt_account(account, cfg)]
    else:
        targets = get_alt_accounts(cfg)
    if not targets:
        return 0

    resolved_busy_path = supervisor_busy_path or resolve_alt_paths(cfg).get('supervisor_busy_path')

    detail = str(reason or '').strip()
    if not detail and exit_code is not None:
        detail = f"exit code {exit_code}"
    if not detail:
        detail = 'Unexpected crash'

    notified = 0
    for acc in targets:
        uid = acc['user_id']
        game_package = acc.get('game_package', DEFAULT_ALT_GAME_PACKAGE)
        drv = driver
        owns_driver = drv is None
        img = None
        app_closed = False
        try:
            if drv is None:
                drv = driver_builder(acc, cfg)
            if drv is not None and hasattr(drv, 'screenshot'):
                _write_supervisor_busy(resolved_busy_path, 'screenshot')
                try:
                    img = drv.screenshot()
                    if img is None and hasattr(drv, 'reconnect'):
                        drv.reconnect()
                        img = drv.screenshot()
                except Exception as e:
                    print(f"[-] [alt] Crash screenshot capture failed ({uid}): {e}")
                finally:
                    _write_supervisor_busy(resolved_busy_path, None)
            if drv is not None and hasattr(drv, 'close_app') and game_package:
                try:
                    app_closed = bool(drv.close_app(game_package))
                    print(f"[*] [alt] Closed {game_package} after crash (ok={app_closed})")
                except Exception as e:
                    print(f"[-] [alt] Failed to close {game_package} after crash: {e}")
        except Exception as e:
            print(f"[-] [alt] Crash screenshot driver setup failed ({uid}): {e}")
        finally:
            if owns_driver and drv is not None and hasattr(drv, 'close'):
                try:
                    drv.close()
                except Exception:
                    pass

        report_text = (
            f"[AltBot: {uid}] Process Crashed\n"
            f"Error: {detail}\n"
            f"App Closed: {'Yes' if app_closed else 'No'}"
        )
        try:
            if report_fn is not None:
                report_fn(report_text)
            else:
                send_telegram_report(report_text, cfg=cfg, user_id=uid)
            notified += 1
        except Exception as e:
            print(f"[-] [alt] Crash report delivery failed ({uid}): {e}")

        if img is not None:
            photo_caption = f"[AltBot: {uid}] Crash screenshot: {detail}"
            try:
                if photo_report_fn is not None:
                    photo_report_fn(img, photo_caption)
                else:
                    send_telegram_photo(img, caption=photo_caption, cfg=cfg, user_id=uid)
            except Exception as e:
                print(f"[-] [alt] Crash screenshot delivery failed ({uid}): {e}")

    return notified


def format_duration_human(seconds: float) -> str:
    """Format a duration in seconds into a concise human string like '2h 14m'."""
    total = max(0, int(round(float(seconds))))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0 and m > 0:
        return f"{h}h {m}m"
    if h > 0:
        return f"{h}h"
    if m > 0:
        return f"{m}m"
    return f"{s}s"


def format_duration_hm(seconds: float) -> str:
    """Format a duration in seconds with minute precision as 'Xh Ym'."""
    total_min = max(0, int(round(float(seconds) / 60.0)))
    h = total_min // 60
    m = total_min % 60
    return f"{h}h {m}m"


def extract_durations_seconds(
    texts,
    min_seconds: float = MIN_VALID_GATHER_SECONDS,
) -> List[float]:
    """Extract duration values in seconds from OCR texts (HH:MM:SS, XhYm, MM:SS).

    Positive durations below `min_seconds` (e.g. < 60s) are clamped up to
    `min_seconds` (1 minute) so nearly-finished squads are still scheduled.
    Zero durations (00:00:00) are ignored.
    """
    durations: List[float] = []
    hms_re = re.compile(r'(\d{1,2})\s*:\s*(\d{2})\s*:\s*(\d{2})')
    hm_re = re.compile(
        r'(\d+)\s*[hH]\s*(?:(\d+)\s*[mM])?(?:\s*(\d+)\s*[sS])?|(\d+)\s*[mM](?:\s*(\d+)\s*[sS])?'
    )
    ms_re = re.compile(r'(\d{1,2})\s*:\s*(\d{2})')

    def _overlaps(span: Tuple[int, int], occupied: List[Tuple[int, int]]) -> bool:
        return any(not (span[1] <= a or span[0] >= b) for a, b in occupied)

    for raw in texts or []:
        s = str(raw)
        used: List[Tuple[int, int]] = []
        found: List[Tuple[int, float]] = []

        for m in hms_re.finditer(s):
            used.append(m.span())
            val = float(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)))
            found.append((m.start(), val))

        for m in hm_re.finditer(s):
            if _overlaps(m.span(), used):
                continue
            used.append(m.span())
            if m.group(1) is not None:
                val = float(
                    int(m.group(1)) * 3600
                    + int(m.group(2) or 0) * 60
                    + int(m.group(3) or 0)
                )
            else:
                val = float(int(m.group(4)) * 60 + int(m.group(5) or 0))
            found.append((m.start(), val))

        for m in ms_re.finditer(s):
            if _overlaps(m.span(), used):
                continue
            mm = int(m.group(1))
            ss = int(m.group(2))
            if ss >= 60:
                continue
            used.append(m.span())
            found.append((m.start(), float(mm * 60 + ss)))

        found.sort(key=lambda item: item[0])
        for _, val in found:
            if val > 0:
                clamped = max(float(min_seconds), val) if float(min_seconds) > 0 else val
                durations.append(clamped)

    return durations


def parse_duration_seconds(text: str) -> Optional[float]:
    """Parse the first duration (HH:MM:SS, XhYm, or MM:SS) from text into seconds."""
    if not text:
        return None
    hms = parse_hms_seconds(text)
    if hms is not None:
        return float(hms)
    vals = extract_durations_seconds([text], min_seconds=0.0)
    return vals[0] if vals else None


def _compute_template_score(
    screen,
    tmpl_img,
    scan_area: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[float]:
    """Return best normalized cross-correlation score of tmpl_img in scan_area, or None."""
    if screen is None or getattr(screen, 'size', 0) == 0:
        return None
    if tmpl_img is None or getattr(tmpl_img, 'size', 0) == 0:
        return None

    screen_crop = screen
    if scan_area is not None:
        h, w = screen.shape[:2]
        x1 = max(0, min(w, int(scan_area[0])))
        y1 = max(0, min(h, int(scan_area[1])))
        x2 = max(0, min(w, int(scan_area[2])))
        y2 = max(0, min(h, int(scan_area[3])))
        if x2 <= x1 or y2 <= y1:
            return None
        screen_crop = screen[y1:y2, x1:x2]

    s_gray = _to_gray(screen_crop)
    t_gray = _to_gray(tmpl_img)
    if s_gray is None or t_gray is None:
        return None
    if s_gray.shape[0] < t_gray.shape[0] or s_gray.shape[1] < t_gray.shape[1]:
        return None

    res = cv2.matchTemplate(s_gray, t_gray, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    val = float(max_val)
    return val if math.isfinite(val) else None


def _scan_sidebar_gather_remaining(
    screen,
    ocr_engine,
    alt_log_dir: str,
    user_id: str,
    matcher=None,
    assets_dir: str = '',
    min_seconds: float = MIN_VALID_GATHER_SECONDS,
    expected_count: int = 4,
    dedup_tolerance_s: float = 90.0,
    return_matched_sids: bool = False,
):
    """Scan World Map left squad sidebar via OCR and return active gather Xi durations (seconds)."""
    if screen is None or ocr_engine is None or not hasattr(ocr_engine, 'extract_texts'):
        return ([], set()) if return_matched_sids else []

    avatar_durations: List[float] = []
    matched_sids = set()
    uid_slug = (user_id or 'alt1').replace('/', '_').replace('\\', '_')
    expected = max(0, int(expected_count))

    if matcher is not None:
        use_fast_matcher = (type(matcher) is TemplateMatcher)
        sidebar_gray = None
        sidebar_off_x = 0
        sidebar_off_y = 0
        if use_fast_matcher and getattr(screen, 'size', 0) > 0:
            sh, sw = screen.shape[:2]
            sx1 = max(0, min(sw, int(SIDEBAR_SQUAD_SCAN_AREA[0])))
            sy1 = max(0, min(sh, int(SIDEBAR_SQUAD_SCAN_AREA[1])))
            sx2 = max(0, min(sw, int(SIDEBAR_SQUAD_SCAN_AREA[2])))
            sy2 = max(0, min(sh, int(SIDEBAR_SQUAD_SCAN_AREA[3])))
            if sx2 > sx1 and sy2 > sy1:
                sidebar_gray = _to_gray(screen[sy1:sy2, sx1:sx2])
                sidebar_off_x, sidebar_off_y = sx1, sy1

        for sid in (1, 2, 3, 4):
            tmpl_path = None
            learned_path = os.path.join(alt_log_dir, f'squad_{uid_slug}_{sid}.png')
            if os.path.isfile(learned_path):
                tmpl_path = learned_path
            elif sid == 1 and assets_dir:
                leader_path = os.path.join(assets_dir, 'quad_leader.png')
                if os.path.isfile(leader_path):
                    tmpl_path = leader_path

            if not tmpl_path:
                print(f"[*] [alt] Xi scan sq{sid}: template=no -> skipped")
                continue

            tmpl_img = _read_image_unicode(tmpl_path)
            if tmpl_img is None or getattr(tmpl_img, 'size', 0) == 0:
                print(f"[*] [alt] Xi scan sq{sid}: template=no (unreadable) -> skipped")
                continue

            if use_fast_matcher:
                t_gray = _to_gray(tmpl_img)
                threshold = 0.80 if tmpl_path == learned_path else 0.82
                score = None
                pos = None
                if (
                    sidebar_gray is not None
                    and t_gray is not None
                    and t_gray.size > 0
                    and sidebar_gray.shape[0] >= t_gray.shape[0]
                    and sidebar_gray.shape[1] >= t_gray.shape[1]
                ):
                    res = cv2.matchTemplate(sidebar_gray, t_gray, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    val = float(max_val)
                    if math.isfinite(val):
                        score = val
                        if val >= threshold:
                            t_h, t_w = t_gray.shape[:2]
                            pos = (
                                int(max_loc[0] + t_w // 2 + sidebar_off_x),
                                int(max_loc[1] + t_h // 2 + sidebar_off_y),
                            )
                score_str = f"{score:.2f}" if score is not None else 'n/a'
            else:
                score = _compute_template_score(screen, tmpl_img, SIDEBAR_SQUAD_SCAN_AREA)
                score_str = f"{score:.2f}" if score is not None else 'n/a'

                if tmpl_path == learned_path and hasattr(matcher, 'find_template_img'):
                    pos = matcher.find_template_img(
                        screen, tmpl_img, threshold=0.80, scan_area=SIDEBAR_SQUAD_SCAN_AREA
                    )
                elif tmpl_path == learned_path:
                    pos = matcher.find_template(
                        screen, tmpl_path, threshold=0.80, scan_area=SIDEBAR_SQUAD_SCAN_AREA
                    )
                else:
                    pos = matcher.find_template(
                        screen, tmpl_path, scan_area=SIDEBAR_SQUAD_SCAN_AREA
                    )

            if pos is None:
                print(
                    f"[*] [alt] Xi scan sq{sid}: template=yes score={score_str} "
                    'pos=None -> skipped'
                )
                continue

            try:
                status_txt, rem = read_sidebar_status_and_remaining(screen, pos, ocr_engine)
            except Exception as e:
                print(
                    f"[-] [alt] Xi scan sq{sid}: template=yes score={score_str} "
                    f"pos={pos} ocr_error={e}"
                )
                continue

            parsed_sec: Optional[float] = None
            if rem is not None and float(rem) > 0:
                parsed_sec = (
                    max(float(min_seconds), float(rem))
                    if float(min_seconds) > 0
                    else float(rem)
                )
            elif status_txt:
                extra = extract_durations_seconds([status_txt], min_seconds=min_seconds)
                if extra:
                    parsed_sec = float(extra[0])

            if parsed_sec is not None:
                avatar_durations.append(parsed_sec)
                matched_sids.add(sid)
                parsed_label = format_duration_human(parsed_sec)
            else:
                parsed_label = 'none'
            print(
                f"[*] [alt] Xi scan sq{sid}: template=yes score={score_str} "
                f"pos={pos} ocr={status_txt!r} -> {parsed_label}"
            )

    roi_added: List[float] = []
    if not avatar_durations or (expected > 0 and len(avatar_durations) < expected):
        try:
            txts = ocr_engine.extract_texts(screen, SIDEBAR_TIMER_SCAN_AREA) or []
            print(f"[*] [alt] Xi ROI {SIDEBAR_TIMER_SCAN_AREA} raw OCR={txts!r}")
            roi_parsed = extract_durations_seconds(txts, min_seconds=min_seconds)
            unmatched_avatars = list(avatar_durations)
            for val in roi_parsed:
                if expected > 0 and len(avatar_durations) + len(roi_added) >= expected:
                    break
                matched_idx = None
                for idx, av in enumerate(unmatched_avatars):
                    if abs(av - float(val)) <= float(dedup_tolerance_s):
                        matched_idx = idx
                        break
                if matched_idx is not None:
                    unmatched_avatars.pop(matched_idx)
                    continue
                roi_added.append(float(val))
        except Exception as e:
            print(f"[-] [alt] Sidebar timer ROI OCR error: {e}")

    durations = avatar_durations + roi_added
    if expected > 0 and len(avatar_durations) < expected:
        durations = durations[:expected]

    print(
        f"[*] [alt] Xi from avatars={len(avatar_durations)}, "
        f"from ROI={len(roi_added)}, expected={expected}"
    )
    if return_matched_sids:
        return durations, matched_sids
    return durations


def compute_squad_schedule_delays(
    remaining_durations: List[float],
    interval_hours: float,
    gather_return_buffer: float = DEFAULT_ALT_MIN_REMAINING_BUFFER,
    min_schedule_delay: float = DEFAULT_ALT_MIN_SCHEDULE_DELAY,
    min_gather_seconds: float = MIN_VALID_GATHER_SECONDS,
) -> List[float]:
    """Compute per-squad next-run delays (seconds), falling back to config interval.

    Each positive remaining duration below `min_gather_seconds` is treated as
    `min_gather_seconds` (60s = 1m), then buffered by `gather_return_buffer`
    (for squad return travel) and bounded by `[min_schedule_delay, config_interval]`.
    """
    config_interval_s = max(0.0, float(interval_hours) * 3600.0)
    valid = [float(x) for x in (remaining_durations or []) if x is not None and float(x) > 0]
    if not valid:
        return [config_interval_s]

    buf = max(0.0, float(gather_return_buffer))
    floor = max(0.0, float(min_schedule_delay))
    min_xi_floor = max(0.0, float(min_gather_seconds))
    delays: List[float] = []
    for raw_xi in valid:
        xi = max(min_xi_floor, raw_xi) if min_xi_floor > 0 else raw_xi
        candidate = xi + buf
        if config_interval_s >= floor:
            delay = min(config_interval_s, max(floor, candidate))
        else:
            delay = min(config_interval_s, candidate)
        delays.append(float(delay))
    delays.sort()
    return delays


def compute_next_schedule_delay(
    remaining_durations: List[float],
    interval_hours: float,
    gather_return_buffer: float = DEFAULT_ALT_MIN_REMAINING_BUFFER,
    min_schedule_delay: float = DEFAULT_ALT_MIN_SCHEDULE_DELAY,
) -> Tuple[float, Optional[float]]:
    """Compute (next_delay_seconds, min_xi_seconds_or_None)."""
    config_interval_s = max(0.0, float(interval_hours) * 3600.0)
    valid = [
        max(MIN_VALID_GATHER_SECONDS, float(x))
        for x in (remaining_durations or [])
        if x is not None and float(x) > 0
    ]
    if not valid:
        return config_interval_s, None

    delays = compute_squad_schedule_delays(
        valid,
        interval_hours=interval_hours,
        gather_return_buffer=gather_return_buffer,
        min_schedule_delay=min_schedule_delay,
    )
    return float(delays[0]), float(min(valid))


def _is_finite_number(val) -> bool:
    return _shared_is_finite_number(val)


def _normalize_schedule_entries(items) -> List[dict]:
    """Normalize floats or entry dicts into sorted [{'ts', 'reason', 'pin'}, ...]."""
    return _shared_normalize_schedule_entries(items)


def _combine_schedule_reasons(*reasons) -> str:
    """Combine schedule reasons with ' + ', deduplicating case-insensitively in order."""
    return _shared_combine_schedule_reasons(*reasons)


def _has_reboot_reason(reason: str) -> bool:
    return any(
        tok.strip().lower() == 'reboot'
        for tok in str(reason or '').split(' + ')
        if tok.strip()
    )


def _strip_reboot_entries(entries: Sequence) -> List[dict]:
    """Drop pure 'reboot' entries and strip 'reboot' from combined reasons."""
    return _shared_strip_reason_from_entries(entries, 'reboot')


def _has_cycle_reason(reason: str) -> bool:
    return any(
        tok.strip().lower() == 'cycle'
        for tok in str(reason or '').split(' + ')
        if tok.strip()
    )


def _strip_cycle_entries(entries: Sequence) -> List[dict]:
    """Drop pure 'Cycle' entries and strip 'Cycle' from combined reasons."""
    return _shared_strip_reason_from_entries(entries, 'cycle')


def compute_merged_schedule_entries(
    runs_or_entries: Sequence,
    merge_gap_seconds: float = SCHEDULE_MERGE_GAP_SECONDS,
) -> List[dict]:
    """Group sorted schedule entries honoring pin / anti-skip / anti-forward-merge rules."""
    return _shared_collapse_merged_entries(
        runs_or_entries, merge_gap_seconds=merge_gap_seconds, pin_tie_window=0.0
    )


def select_next_run_timestamp(
    runs: Sequence,
    merge_gap_seconds: float = SCHEDULE_MERGE_GAP_SECONDS,
) -> Optional[float]:
    """Select the next launch timestamp from sorted runs/entries respecting pin rules."""
    merged = compute_merged_schedule_entries(runs, merge_gap_seconds=merge_gap_seconds)
    return float(merged[0]['ts']) if merged else None


def merge_scheduled_entries(
    existing_entries: Sequence,
    new_entries: Sequence,
    now_epoch: float,
    merge_gap_seconds: float = 1.0,
) -> List[dict]:
    """Combine existing and newly-computed future schedule entries in ascending order."""
    return _shared_merge_scheduled_entries(
        existing_entries, new_entries, now_epoch=now_epoch, merge_gap_seconds=merge_gap_seconds
    )


def merge_scheduled_runs(
    existing_runs: List[float],
    new_runs: List[float],
    now_epoch: float,
    merge_gap_seconds: float = 1.0,
) -> List[float]:
    """Combine existing and newly-computed future run timestamps in ascending order."""
    return [
        float(e['ts'])
        for e in merge_scheduled_entries(
            existing_runs,
            new_runs,
            now_epoch=now_epoch,
            merge_gap_seconds=merge_gap_seconds,
        )
    ]


def _load_scheduled_entries_and_gap(
    path: str,
    default_gap: float = SCHEDULE_MERGE_GAP_SECONDS,
) -> Tuple[List[dict], float]:
    """Read logs_alt/.next_run once and return (normalized_entries, merge_gap_seconds)."""
    return _shared_load_scheduled_entries_and_gap(
        path, default_gap=default_gap, include_run_at_fallback=True
    )


def load_scheduled_entries(path: str) -> List[dict]:
    """Read persisted schedule entries from logs_alt/.next_run (synthesizing from runs if absent)."""
    return _load_scheduled_entries_and_gap(path)[0]


def _write_next_run_payload(abs_path: str, payload: dict) -> None:
    _atomic_write_json(
        abs_path,
        payload,
        indent=2,
        ensure_ascii=False,
        prefix='.next_run_',
        suffix='.tmp',
    )


def prune_expired_schedule_file(
    path: str,
    now_epoch_fn: Callable[[], float] = time.time,
) -> Tuple[int, List[float]]:
    """Drop expired timestamps (<= now) from logs_alt/.next_run on alt startup/restart.

    Preserves future entries and timestamps in ascending order; removes file if none remain.
    Returns `(removed_count, remaining_timestamps)`.
    """
    abs_path = os.path.abspath(path)
    try:
        if not os.path.isfile(abs_path):
            return 0, []
    except OSError:
        return 0, []

    now = float(now_epoch_fn())
    existing_entries, merge_gap_s = _load_scheduled_entries_and_gap(abs_path)
    if not existing_entries:
        try:
            os.remove(abs_path)
        except OSError:
            pass
        return 1, []

    sorted_entries = sorted(existing_entries, key=lambda e: e['ts'])
    kept_entries = [e for e in sorted_entries if e['ts'] > now]
    remaining = [float(e['ts']) for e in kept_entries]
    removed = len(sorted_entries) - len(kept_entries)
    if not kept_entries:
        try:
            os.remove(abs_path)
        except OSError:
            pass
        return max(1, removed), []

    if removed > 0:
        next_run_at = select_next_run_timestamp(kept_entries, merge_gap_seconds=merge_gap_s)
        if next_run_at is None:
            next_run_at = float(remaining[0])
        payload = {
            'delay_seconds': max(0.0, next_run_at - now),
            'run_at': next_run_at,
            'merge_gap_seconds': merge_gap_s,
            'scheduled_runs': remaining,
            'scheduled_entries': kept_entries,
            'scheduled_runs_human': [
                datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')
                for ts in remaining
            ],
        }
        _write_next_run_payload(abs_path, payload)
    return removed, remaining


def _update_schedule_file_with_entries(
    path: str,
    new_run_timestamps: Sequence,
    now_epoch_fn: Callable[[], float] = time.time,
    merge_gap_seconds: float = SCHEDULE_MERGE_GAP_SECONDS,
    replace_existing: bool = False,
    new_entries: Optional[Sequence] = None,
) -> Tuple[List[float], List[dict]]:
    """Record all future squad/VS run entries into logs_alt/.next_run atomically, returning (runs, entries)."""
    now = float(now_epoch_fn())
    abs_path = os.path.abspath(path)
    existing = (
        []
        if replace_existing
        else _strip_cycle_entries(_strip_reboot_entries(load_scheduled_entries(abs_path)))
    )
    incoming = _normalize_schedule_entries(new_run_timestamps)
    if new_entries:
        incoming.extend(_normalize_schedule_entries(new_entries))
    reboot_indices = [i for i, e in enumerate(incoming) if _has_reboot_reason(e.get('reason', ''))]
    if len(reboot_indices) > 1:
        newest_idx = max(reboot_indices, key=lambda i: incoming[i]['ts'])
        deduped_incoming: List[dict] = []
        for i, e in enumerate(incoming):
            if i in reboot_indices and i != newest_idx:
                deduped_incoming.extend(_strip_reboot_entries([e]))
            else:
                deduped_incoming.append(e)
        incoming = deduped_incoming
    cycle_indices = [i for i, e in enumerate(incoming) if _has_cycle_reason(e.get('reason', ''))]
    if cycle_indices:
        newest_cycle_idx = max(cycle_indices, key=lambda i: incoming[i]['ts'])
        newest_cycle_ts = float(incoming[newest_cycle_idx]['ts'])
        non_cycle_entries = [
            e for e in existing if not _has_cycle_reason(e.get('reason', '')) and not _has_reboot_reason(e.get('reason', ''))
        ] + [
            e for i, e in enumerate(incoming)
            if i not in cycle_indices and not _has_reboot_reason(e.get('reason', ''))
        ]
        has_earlier_non_cycle = any(
            float(e['ts']) > now
            and (
                float(e['ts']) < newest_cycle_ts - 1e-6
                or (float(e['ts']) <= newest_cycle_ts + 1e-6 and bool(str(e.get('reason') or '').strip()))
            )
            for e in non_cycle_entries
        )
        deduped_cycle_incoming: List[dict] = []
        for i, e in enumerate(incoming):
            if i in cycle_indices and (has_earlier_non_cycle or i != newest_cycle_idx):
                deduped_cycle_incoming.extend(_strip_cycle_entries([e]))
            else:
                deduped_cycle_incoming.append(e)
        incoming = deduped_cycle_incoming
    merged_entries = merge_scheduled_entries(
        existing,
        incoming,
        now_epoch=now,
        merge_gap_seconds=1.0,
    )
    gap = max(0.0, float(merge_gap_seconds))
    if merged_entries:
        merged_entries = compute_merged_schedule_entries(
            merged_entries,
            merge_gap_seconds=gap,
        )
    if not merged_entries:
        merged_entries = [{'ts': now, 'reason': '', 'pin': False}]

    merged_runs = [float(e['ts']) for e in merged_entries]
    next_run_at = float(merged_runs[0])
    delay = max(0.0, next_run_at - now)
    payload = {
        'delay_seconds': delay,
        'run_at': next_run_at,
        'merge_gap_seconds': gap,
        'scheduled_runs': merged_runs,
        'scheduled_entries': merged_entries,
        'scheduled_runs_human': [
            datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')
            for ts in merged_runs
        ],
    }
    _write_next_run_payload(abs_path, payload)
    return merged_runs, merged_entries


def update_schedule_file(
    path: str,
    new_run_timestamps: Sequence,
    now_epoch_fn: Callable[[], float] = time.time,
    merge_gap_seconds: float = SCHEDULE_MERGE_GAP_SECONDS,
    replace_existing: bool = False,
    new_entries: Optional[Sequence] = None,
) -> List[float]:
    """Record all future squad/VS run entries into logs_alt/.next_run atomically."""
    merged_runs, _ = _update_schedule_file_with_entries(
        path,
        new_run_timestamps,
        now_epoch_fn=now_epoch_fn,
        merge_gap_seconds=merge_gap_seconds,
        replace_existing=replace_existing,
        new_entries=new_entries,
    )
    return merged_runs


def _is_vs_schedule_entry(entry: dict) -> bool:
    """Return True if a schedule entry is a VS slot or merged with a VS slot."""
    return _shared_is_vs_schedule_entry(entry)


def skip_next_alt_cycle(
    cfg=None,
    now_epoch: Optional[float] = None,
    next_run_path: Optional[str] = None,
) -> dict:
    """Skip the next non-VS cycle in logs_alt/.next_run without skipping VS slots."""
    effective_cfg = config if cfg is None else cfg
    paths = resolve_alt_paths(effective_cfg)
    resolved_next_run_path = next_run_path or paths['next_run_path']
    return _shared_skip_next_alt_cycle(
        cfg=effective_cfg,
        now_epoch=now_epoch,
        next_run_path=resolved_next_run_path,
        vs_entries_fn=lambda now_jst, acc, p: compute_next_vs_entries(
            now_jst, acc.get('vs_records'), state_store=VSRecordsStateStore(p['vs_state_path'])
        ),
        shield_entries_fn=lambda now_jst, sh_cfg, store: compute_next_shield_entries(
            now_jst, sh_cfg, state_store=store
        ),
        dsb_entries_fn=lambda now_jst, acc, p: compute_next_dsb_entries(
            now_jst, acc.get('dsb_records'), state_store=DSBRecordsStateStore(p['dsb_state_path'])
        ),
    )


def format_cycle_report(summary: dict) -> str:
    """Format a concise multi-line Telegram cycle report from structured summary data."""
    uid = summary.get('user_id') or 'alt'
    outcome = summary.get('outcome', 'unknown')
    status_map = {
        'success': 'Completed',
        'skipped': 'Skipped',
        'error': 'Failed',
    }
    status_label = status_map.get(outcome, str(outcome))

    lines = [
        f"[AltBot: {uid}] Cycle {status_label}",
        f"Launch / Home: {'OK' if summary.get('launch_ok') else 'Failed / Skipped'}",
    ]
    if summary.get('maintenance'):
        lines.append('Maintenance: Server update detected — deferred 30m')

    target = str(summary.get('relocate_target') or '').strip()
    if summary.get('relocated'):
        if summary.get('location_shared'):
            detail = f"shared -> {target}" if target else 'shared'
        else:
            detail = 'returned to map'
        lines.append(f"Relocation: Detected ({detail})")
    elif summary.get('forced_share'):
        if summary.get('location_shared'):
            detail = f"Sent -> {target}" if target else 'Sent'
        else:
            detail = 'Failed'
        lines.append(f"Location Share: {detail}")

    join_target = str(summary.get('join_alliance_target') or '').strip()
    if join_target:
        join_status = summary.get('join_alliance_status') or (
            'Applied' if summary.get('join_alliance_ok') else 'Failed'
        )
        lines.append(f"Join Alliance ({join_target}): {join_status}")

    if summary.get('shield_ran'):
        sh_status = str(summary.get('shield_status') or '').strip().lower()
        sh_dur = summary.get('shield_duration_hours') or 24
        if sh_status == 'activated':
            parts = [f"{sh_dur}h"]
            if summary.get('shield_overwrote'):
                parts.append('overwrote existing')
            if summary.get('shield_bought_with_diamonds'):
                d_cost = summary.get('shield_diamond_cost')
                if d_cost is not None:
                    parts.append(f"bought with diamonds: {d_cost}")
                else:
                    parts.append('bought with diamonds')
            rem_stock = summary.get('shield_owned_after')
            if rem_stock is not None:
                parts.append(f"left: {rem_stock}")
            lines.append(f"Shield: Activated ({', '.join(parts)})")
            if summary.get('shield_overwrote') or summary.get('shield_active_detected'):
                lines.append('Active Shield: Detected — existing shield was overwritten')
        elif sh_status == 'kept_existing':
            lines.append('Shield: Active shield already present — kept without overwriting')
        else:
            sh_err = str(summary.get('shield_error_detail') or '').strip()
            detail = f" ({sh_err})" if sh_err else ''
            lines.append(f"Shield: Failed{detail}")

    if summary.get('vs_records_ran') or summary.get('vs_records_status'):
        vs_slot = str(summary.get('vs_records_slot') or 'auto')
        vs_status = str(summary.get('vs_records_status') or '')
        vs_counts = summary.get('vs_records_counts') or {}
        vs_sent = int(summary.get('vs_records_images_sent', 0) or 0)
        vs_total = summary.get('vs_records_images_total')
        if vs_total is None:
            vs_total = sum(int(v or 0) for v in vs_counts.values())
        else:
            vs_total = int(vs_total or 0)
        chat_name = str(summary.get('vs_records_chat_name') or 'VS Records')
        test_prefix = '[TEST] ' if summary.get('vs_records_is_test') else ''
        daily_all_reached = bool(summary.get('vs_records_daily_all_reached'))
        raw_below = summary.get('vs_records_daily_below_count')
        daily_below_count = None
        if raw_below is not None:
            try:
                daily_below_count = int(raw_below)
            except (TypeError, ValueError):
                daily_below_count = None
        threshold_label = str(summary.get('vs_records_threshold_label') or '7.2M')
        contrib_unq_all_reached = bool(summary.get('vs_records_contribute_unqualified_all_reached'))
        raw_contrib_below = summary.get('vs_records_contribute_unqualified_below_count')
        contrib_below_count = None
        if raw_contrib_below is not None:
            try:
                contrib_below_count = int(raw_contrib_below)
            except (TypeError, ValueError):
                contrib_below_count = None
        contrib_threshold_label = str(summary.get('vs_records_contribute_threshold_label') or '40K')

        raw_wd = summary.get('vs_records_target_weekday')
        wd_name = None
        if raw_wd is not None:
            try:
                wd_name = WEEKDAY_NAMES_EN.get(int(raw_wd))
            except (TypeError, ValueError):
                wd_name = None

        is_contrib_slot = vs_slot in ('contribute', 'contribute_unqualified')
        report_label = 'Contribution Records' if is_contrib_slot else 'VS Records'
        if wd_name:
            prefix = f"{test_prefix}{report_label} ({wd_name})"
        else:
            prefix = f"{test_prefix}{report_label}: {vs_slot}"

        count_labels = {
            'daily': 'Daily',
            'weekly': 'Weekly',
            'contribute': 'Contribute',
            'contribute_unqualified': f'Contribute (< {contrib_threshold_label})',
        }
        count_parts = []
        daily_rendered = False
        contrib_unq_rendered = False
        for k, v in vs_counts.items():
            if k == 'daily' and daily_all_reached:
                count_parts.append(f"Daily: all >= {threshold_label}")
                daily_rendered = True
            elif k == 'contribute_unqualified' and contrib_unq_all_reached:
                count_parts.append(f"Contribute: all >= {contrib_threshold_label}")
                contrib_unq_rendered = True
            else:
                count_parts.append(f"{count_labels.get(k, k)} {int(v or 0)}")
        if daily_all_reached and not daily_rendered:
            count_parts.insert(0, f"Daily: all >= {threshold_label}")
        if contrib_unq_all_reached and not contrib_unq_rendered:
            count_parts.append(f"Contribute: all >= {contrib_threshold_label}")
        counts_s = ', '.join(count_parts)
        sent_part = f"{vs_sent}/{vs_total} sent to {chat_name}"

        detail_parts = []
        if not daily_all_reached and daily_below_count is not None and daily_below_count > 0:
            detail_parts.append(f"{daily_below_count} < {threshold_label}")
        if not contrib_unq_all_reached and contrib_below_count is not None and contrib_below_count > 0:
            detail_parts.append(f"{contrib_below_count} < {contrib_threshold_label}")
        all_reached_zero_imgs = (
            (daily_all_reached or contrib_unq_all_reached)
            and vs_total == 0
            and vs_sent == 0
        )
        if not all_reached_zero_imgs:
            detail_parts.append(sent_part)

        if vs_status == 'failed':
            lines.append(f"{prefix} (failed)")
        elif vs_status == 'uploaded_resume':
            lines.append(f"{prefix} — resumed ({sent_part})")
        elif vs_status == 'cutoff_partial':
            partial_details = list(detail_parts) + ['partial - cutoff']
            if counts_s:
                lines.append(f"{prefix} — {counts_s} ({', '.join(partial_details)})")
            else:
                lines.append(f"{prefix} ({', '.join(partial_details)})")
        elif vs_status in ('yielded_before_upload', 'yielded_during_upload') or summary.get('vs_records_yielded'):
            yield_details = list(detail_parts) + ['yielded - resume next cycle']
            if counts_s:
                lines.append(f"{prefix} — {counts_s} ({', '.join(yield_details)})")
            else:
                lines.append(f"{prefix} ({', '.join(yield_details)})")
        elif counts_s and detail_parts:
            lines.append(f"{prefix} — {counts_s} ({', '.join(detail_parts)})")
        elif counts_s:
            lines.append(f"{prefix} — {counts_s}")
        elif detail_parts:
            lines.append(f"{prefix} ({', '.join(detail_parts)})")
        else:
            lines.append(prefix)

    if summary.get('dsb_records_ran') or summary.get('dsb_records_status'):
        dsb_slot = str(summary.get('dsb_records_slot') or 'auto')
        dsb_status = str(summary.get('dsb_records_status') or '')
        dsb_test_prefix = '[TEST] ' if summary.get('dsb_records_is_test') else ''
        dsb_prefix = f"{dsb_test_prefix}DSB Records ({dsb_slot})"
        if dsb_status == 'failed':
            lines.append(f"{dsb_prefix}: Failed")
        elif dsb_status == 'not_implemented':
            lines.append(f"{dsb_prefix}: Skipped (pending templates)")
        else:
            dsb_imgs = int(summary.get('dsb_records_images_captured', 0) or 0)
            dsb_rows = int(summary.get('dsb_records_rows_parsed', 0) or 0)
            lines.append(f"{dsb_prefix}: {dsb_rows} rows ({dsb_imgs} page(s))")

    if summary.get('crystal_boss_detected'):
        cb_done = int(summary.get('crystal_boss_attacks', 0) or 0)
        cb_rem = summary.get('crystal_boss_remaining_before')
        cb_tot = summary.get('crystal_boss_total')
        if cb_done > 0:
            denom = cb_rem if cb_rem is not None else cb_done
            suffix = ' (chest tapped)' if summary.get('crystal_boss_chest_tapped') else ''
            lines.append(f"Crystal Boss: {cb_done}/{denom} attacks{suffix}")
        elif cb_rem == 0:
            tot_s = f"/{cb_tot}" if cb_tot is not None else ''
            suffix = 'chest tapped' if summary.get('crystal_boss_chest_tapped') else 'done'
            lines.append(f"Crystal Boss: 0{tot_s} remaining ({suffix})")
        else:
            lines.append(f"Crystal Boss: {summary.get('crystal_boss_status') or 'skipped'}")

    dispatched = summary.get('gather_dispatched') or []
    if dispatched:
        lines.append(f"Gather ({len(dispatched)}): {'; '.join(str(x) for x in dispatched)}")
    else:
        gather_status = summary.get('gather_status') or 'none'
        lines.append(f"Gather: {gather_status}")

    gather_remaining = summary.get('gather_remaining_seconds') or []
    if gather_remaining:
        timers_str = ', '.join(format_duration_hm(x) for x in gather_remaining)
        min_val = summary.get('min_remaining_seconds')
        if min_val is None:
            min_val = min(float(x) for x in gather_remaining)
        lines.append(f"Gather Timers: {timers_str} (min={format_duration_hm(min_val)})")
    else:
        lines.append('Gather Timers: none')

    if summary.get('base_gold_mine_tapped'):
        pos = summary.get('gold_mine_pos')
        if isinstance(pos, (tuple, list)) and len(pos) == 2:
            lines.append(f"Base Gold Mine: Tapped ({int(pos[0])}, {int(pos[1])})")
        else:
            lines.append('Base Gold Mine: Tapped')
        ppos = summary.get('purple_mine_pos')
        if isinstance(ppos, (tuple, list)) and len(ppos) == 2:
            lines.append(f"Base Purple Mine: Tapped ({int(ppos[0])}, {int(ppos[1])})")
    else:
        lines.append('Base Gold Mine: Skipped')

    if summary.get('alliance_tech_disabled'):
        lines.append('Alliance Tech: disabled')
    elif summary.get('alliance_tech_found'):
        donated = int(summary.get('alliance_tech_donated', 0) or 0)
        rmd_tapped = int(summary.get('alliance_tech_rmd_tapped', 0) or 0)
        rem_before = summary.get('alliance_tech_remaining_before')
        tot = summary.get('alliance_tech_total')
        rmd_suffix = f" (+{rmd_tapped} rmd)" if rmd_tapped > 0 else ''
        if donated > 0:
            denom = f"/{tot}" if tot is not None else ''
            lines.append(f"Alliance Tech: donated {donated}{denom}{rmd_suffix}")
        elif rmd_tapped > 0:
            lines.append(f"Alliance Tech: donated 0 (+{rmd_tapped} rmd)")
        elif rem_before == 0:
            denom = f"/{tot}" if tot is not None else ''
            lines.append(f"Alliance Tech: 0{denom} remaining")
        else:
            lines.append('Alliance Tech: skipped')

    if summary.get('alliance_tech_found') or summary.get('alliance_gifts_opened'):
        gift_parts = []
        if summary.get('alliance_gifts_normal_claimed'):
            gift_parts.append('normal')
        if summary.get('alliance_gifts_advanced_claimed'):
            gift_parts.append('advanced')
        if gift_parts:
            lines.append(f"Alliance Gifts: {'+'.join(gift_parts)}")
        elif summary.get('alliance_gifts_opened'):
            lines.append('Alliance Gifts: none')

    if summary.get('help_btn_tapped'):
        lines.append('Alliance Help: Tapped')

    lines.append(f"App Closed: {'Yes' if summary.get('app_closed') else 'No'}")

    err = str(summary.get('error_msg') or '').strip()
    if err:
        lines.append(f"Error: {err}")

    dur = summary.get('duration_s')
    interval_h = summary.get('interval_hours')
    dur_str = f"{float(dur):.1f}s" if dur is not None else '?'
    lines.append(f"Duration: {dur_str}")

    end_epoch = summary.get('ended_at_epoch')
    if end_epoch is None:
        end_epoch = time.time()
    end_jst = datetime.fromtimestamp(float(end_epoch), tz=JST)

    def _fmt_jst_ts(ts: float) -> str:
        dt = datetime.fromtimestamp(float(ts), tz=JST)
        if dt.date() != end_jst.date():
            return dt.strftime('%m-%d %H:%M')
        return dt.strftime('%H:%M')

    raw_entries = summary.get('scheduled_entries')
    raw_scheduled = summary.get('scheduled_runs') or []
    merged_entries: List[dict] = []
    if raw_entries or raw_scheduled:
        merge_gap_s = summary.get('schedule_merge_gap_seconds', SCHEDULE_MERGE_GAP_SECONDS)
        if not _is_finite_number(merge_gap_s):
            merge_gap_s = SCHEDULE_MERGE_GAP_SECONDS
        merged_entries = compute_merged_schedule_entries(
            raw_entries if raw_entries else raw_scheduled,
            merge_gap_seconds=float(merge_gap_s),
        )
    else:
        next_delay = summary.get('next_delay_seconds')
        if next_delay is None and interval_h is not None:
            next_delay = max(0.0, float(interval_h) * 3600.0)
        if next_delay is not None:
            merged_entries = [{
                'ts': float(end_epoch) + max(0.0, float(next_delay)),
                'reason': '',
                'pin': False,
            }]

    if merged_entries:
        def _fmt_entry(e: dict) -> str:
            t_str = _fmt_jst_ts(e['ts'])
            reason = str(e.get('reason') or '').strip()
            return f"{t_str} [{reason}]" if reason else t_str

        sched_str = ', '.join(_fmt_entry(e) for e in merged_entries)
        lines.append(f"Schedule: {sched_str}")
    else:
        lines.append('Schedule: ?')
    return '\n'.join(lines)


def _alt_game_day_key(ts_epoch: Optional[float] = None) -> str:
    """Return the game-day key (11:00–10:59 JST) matching core.engine.Stats."""
    ep = time.time() if ts_epoch is None else float(ts_epoch)
    dt = datetime.fromtimestamp(ep, tz=JST)
    if dt.hour < ALT_STATS_DAILY_RESET_HOUR:
        return (dt.date() - timedelta(days=1)).isoformat()
    return dt.date().isoformat()


def _load_alt_stats_file(stats_path: str) -> Optional[dict]:
    try:
        if not stats_path or not os.path.isfile(stats_path):
            return None
        with open(stats_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _safe_nonneg_int(val, default: int = 0) -> int:
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return default


def _safe_opt_int(val) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def record_alt_cycle_stats(
    stats_path: str,
    user_id: str = '',
    outcome: str = 'success',
    ended_at_epoch: Optional[float] = None,
    summary: Optional[dict] = None,
) -> dict:
    """Persist AltBot cycle counters atomically to logs_alt/alt_stats.json."""
    abs_path = os.path.abspath(stats_path)
    end_ep = time.time() if ended_at_epoch is None else float(ended_at_epoch)
    day_key = _alt_game_day_key(end_ep)
    existing = _load_alt_stats_file(abs_path) or {}

    prev_today = _safe_nonneg_int(existing.get('today_cycles', 0))
    prev_total = _safe_nonneg_int(existing.get('total_cycles', 0))
    prev_key = str(existing.get('today_key') or '')
    same_day = prev_key == day_key

    today_cycles = (prev_today if same_day else 0) + 1
    total_cycles = prev_total + 1

    s = summary if isinstance(summary, dict) else {}
    cycle_donated = _safe_nonneg_int(s.get('alliance_tech_donated', 0))
    cycle_rmd = _safe_nonneg_int(s.get('alliance_tech_rmd_tapped', 0))

    prev_today_donated = _safe_nonneg_int(existing.get('today_tech_donated', 0))
    prev_total_donated = _safe_nonneg_int(existing.get('total_tech_donated', 0))
    prev_today_rmd = _safe_nonneg_int(existing.get('today_tech_rmd_donated', 0))
    prev_total_rmd = _safe_nonneg_int(existing.get('total_tech_rmd_donated', 0))

    today_tech_donated = (prev_today_donated if same_day else 0) + cycle_donated
    total_tech_donated = prev_total_donated + cycle_donated
    today_tech_rmd_donated = (prev_today_rmd if same_day else 0) + cycle_rmd
    total_tech_rmd_donated = prev_total_rmd + cycle_rmd

    dt_jst = datetime.fromtimestamp(end_ep, tz=JST)
    ts_str = dt_jst.strftime('%Y-%m-%d %H:%M:%S')
    resolved_uid = str(user_id or existing.get('user_id') or '').strip()
    outcome_label = 'OK' if str(outcome or '').strip().lower() == 'success' else 'ERROR'

    prev_cb = existing.get('crystal_boss') if isinstance(existing.get('crystal_boss'), dict) else None
    prev_cb_same_day = prev_cb if (prev_cb and str(prev_cb.get('day_key') or '') == day_key) else None
    if s.get('crystal_boss_detected'):
        cb_done = _safe_nonneg_int(s.get('crystal_boss_attacks', 0))
        cb_rem_before = _safe_opt_int(s.get('crystal_boss_remaining_before'))
        cb_total = _safe_opt_int(s.get('crystal_boss_total'))
        cb_status = str(s.get('crystal_boss_status') or '').strip()
        cb_chest = bool(s.get('crystal_boss_chest_tapped', False)) or bool(
            prev_cb_same_day and prev_cb_same_day.get('chest_tapped')
        )
        cb_rem_after = max(0, cb_rem_before - cb_done) if cb_rem_before is not None else None
        cb_used = (
            max(0, cb_total - cb_rem_after)
            if (cb_total is not None and cb_rem_after is not None)
            else None
        )
        crystal_boss_state = {
            'day_key': day_key,
            'used': cb_used,
            'total': cb_total,
            'remaining': cb_rem_after,
            'attacks': cb_done,
            'chest_tapped': cb_chest,
            'status': cb_status,
            'updated_at': ts_str,
        }
    else:
        crystal_boss_state = prev_cb_same_day

    prev_vs = existing.get('last_vs') if isinstance(existing.get('last_vs'), dict) else None
    if s.get('vs_records_ran'):
        vs_status = str(s.get('vs_records_status') or '').strip()
        vs_slot = str(s.get('vs_records_slot') or '').strip()
        vs_ok = vs_status.lower() not in ('failed', 'error', '')
        last_vs_state = {
            'at': ts_str,
            'epoch': end_ep,
            'slot': vs_slot,
            'status': vs_status or ('completed' if vs_ok else 'failed'),
            'ok': vs_ok,
        }
    else:
        last_vs_state = prev_vs

    prev_dsb = existing.get('last_dsb') if isinstance(existing.get('last_dsb'), dict) else None
    if s.get('dsb_records_ran'):
        dsb_status = str(s.get('dsb_records_status') or '').strip()
        dsb_slot = str(s.get('dsb_records_slot') or '').strip()
        dsb_ok = dsb_status.lower() not in ('failed', 'error', '')
        last_dsb_state = {
            'at': ts_str,
            'epoch': end_ep,
            'slot': dsb_slot,
            'status': dsb_status or ('completed' if dsb_ok else 'failed'),
            'ok': dsb_ok,
        }
    else:
        last_dsb_state = prev_dsb

    prev_shield = existing.get('last_shield') if isinstance(existing.get('last_shield'), dict) else None
    if s.get('shield_ran'):
        sh_status = str(s.get('shield_status') or '').strip().lower()
        sh_ok = sh_status in ('activated', 'kept_existing')
        last_shield_state = {
            'at': ts_str,
            'epoch': end_ep,
            'duration_hours': _safe_opt_int(s.get('shield_duration_hours')) or 24,
            'overwrote': bool(s.get('shield_overwrote', False)),
            'kept_existing': bool(s.get('shield_kept_existing', False)) or sh_status == 'kept_existing',
            'bought_with_diamonds': bool(s.get('shield_bought_with_diamonds', False)),
            'status': sh_status or ('activated' if sh_ok else 'failed'),
            'ok': sh_ok,
        }
    else:
        last_shield_state = prev_shield

    payload = {
        'user_id': resolved_uid,
        'today_key': day_key,
        'today_cycles': today_cycles,
        'total_cycles': total_cycles,
        'last_cycle_epoch': end_ep,
        'last_cycle_at': ts_str,
        'last_outcome': outcome_label,
        'today_tech_donated': today_tech_donated,
        'total_tech_donated': total_tech_donated,
        'today_tech_rmd_donated': today_tech_rmd_donated,
        'total_tech_rmd_donated': total_tech_rmd_donated,
        'crystal_boss': crystal_boss_state,
        'last_vs': last_vs_state,
        'last_dsb': last_dsb_state,
        'last_shield': last_shield_state,
    }

    _atomic_write_json(
        abs_path,
        payload,
        indent=2,
        ensure_ascii=False,
        prefix='alt_stats_',
        suffix='.tmp',
    )
    return payload


def format_alt_stats_report(
    cfg=None,
    now_epoch: Optional[float] = None,
    stats_path: Optional[str] = None,
    next_run_path: Optional[str] = None,
    user_id: Optional[str] = None,
) -> str:
    """Format AltBot cycle stats and upcoming schedule for Telegram `/stats alt`."""
    effective_cfg = config if cfg is None else cfg
    paths = resolve_alt_paths(effective_cfg)
    return _shared_format_alt_stats_report(
        cfg=effective_cfg,
        now_epoch=now_epoch,
        stats_path=stats_path or paths['stats_path'],
        next_run_path=next_run_path or paths['next_run_path'],
        user_id=user_id,
    )


def run_cycle(
    driver,
    cfg=config,
    account: Optional[dict] = None,
    activity_logger=None,
    stop_event: Optional[threading.Event] = None,
    matcher: Optional[TemplateMatcher] = None,
    ocr_engine=None,
    launch_task_cls=GameLaunchTask,
    gather_task_cls=GatherGoldTask,
    stuck_task_cls=ExitStuckStateTask,
    now_fn: Optional[Callable[[], datetime]] = None,
    force_share_location: bool = False,
    join_alliance: str = '',
    force_activate_shield: bool = False,
    shield_priority=None,
    shield_task_cls=ActivateShieldTask,
    run_vs_records_slot: str = '',
    vs_target_day: Optional[str] = None,
    vs_test: bool = False,
    vs_task_cls=VSRecordsTask,
    run_dsb_records_slot: str = '',
    dsb_test: bool = False,
    run_dsb_teams: Optional[Sequence[str]] = None,
    dsb_task_cls=DSBRecordsTask,
    report_fn: Optional[Callable[[str], object]] = None,
    photo_report_fn: Optional[Callable[[object, str], object]] = None,
    schedule_out: Optional[dict] = None,
    supervisor_stop_event: Optional[threading.Event] = None,
    supervisor_stop_path: Optional[str] = None,
    supervisor_busy_path: Optional[str] = None,
) -> bool:
    """Execute one alt-account cycle inside try/finally so the game is always closed."""
    if account is not None:
        acc = resolve_alt_account(account, cfg)
    else:
        alt_accounts = get_alt_accounts(cfg)
        acc = alt_accounts[0] if alt_accounts else resolve_alt_account(None, cfg)

    paths = resolve_alt_paths(cfg)
    uid = acc['user_id']
    game_package = acc.get('game_package', DEFAULT_ALT_GAME_PACKAGE)
    assets_dir = paths['assets_dir']
    alt_log_dir = paths['log_dir']
    launch_timeout = float(acc.get('launch_timeout', DEFAULT_ALT_LAUNCH_TIMEOUT))
    tm = matcher or TemplateMatcher()
    ocr = ocr_engine or OCREngine.shared()
    interval_hours = float(acc.get('interval_hours', DEFAULT_ALT_INTERVAL_HOURS))
    post_gather_wait = float(acc.get('post_gather_wait', DEFAULT_ALT_POST_GATHER_WAIT))
    gather_return_buffer = float(acc.get('gather_return_buffer', DEFAULT_ALT_MIN_REMAINING_BUFFER))
    min_schedule_delay = float(acc.get('min_schedule_delay', DEFAULT_ALT_MIN_SCHEDULE_DELAY))
    default_delay_s = max(0.0, interval_hours * 3600.0)

    t0 = time.monotonic()
    summary = {
        'user_id': uid,
        'simulator_index': acc.get('simulator_index', DEFAULT_ALT_SIMULATOR_INDEX),
        'outcome': 'skipped',
        'launch_ok': False,
        'relocated': False,
        'forced_share': False,
        'location_shared': False,
        'relocate_target': str(acc.get('relocate_notify_target') or '').strip(),
        'join_alliance_target': str(join_alliance or '').strip(),
        'join_alliance_ok': False,
        'join_alliance_status': '',
        'shield_ran': False,
        'shield_status': '',
        'shield_duration_hours': None,
        'shield_priority': [],
        'shield_active_detected': False,
        'shield_overwrote': False,
        'shield_kept_existing': False,
        'shield_bought_with_diamonds': False,
        'shield_no_usable': False,
        'shield_insufficient_diamonds': False,
        'shield_diamond_cost': None,
        'shield_diamond_balance': None,
        'shield_owned_before': None,
        'shield_owned_after': None,
        'shield_error_detail': '',
        'vs_records_ran': False,
        'vs_records_slot': '',
        'vs_records_status': '',
        'vs_records_counts': {},
        'vs_records_images_sent': 0,
        'vs_records_images_total': None,
        'vs_records_target_weekday': None,
        'vs_records_chat_name': '',
        'vs_records_is_test': bool(vs_test),
        'vs_records_daily_all_reached': False,
        'vs_records_daily_below_count': None,
        'vs_records_threshold_label': '7.2M',
        'vs_records_contribute_unqualified_all_reached': False,
        'vs_records_contribute_unqualified_below_count': None,
        'vs_records_contribute_threshold_label': '40K',
        'crystal_boss_detected': False,
        'crystal_boss_attacks': 0,
        'crystal_boss_remaining_before': None,
        'crystal_boss_total': None,
        'crystal_boss_chest_tapped': False,
        'crystal_boss_status': '',
        'gather_dispatched': [],
        'gather_status': '',
        'gather_remaining_seconds': [],
        'min_remaining_seconds': None,
        'gather_return_buffer': gather_return_buffer,
        'next_delay_seconds': default_delay_s,
        'base_gold_mine_tapped': False,
        'gold_mine_pos': acc.get('gold_mine_pos'),
        'purple_mine_pos': acc.get('purple_mine_pos'),
        'alliance_tech_found': False,
        'alliance_tech_disabled': False,
        'alliance_tech_donated': 0,
        'alliance_tech_rmd_tapped': 0,
        'alliance_tech_remaining_before': None,
        'alliance_tech_total': None,
        'alliance_gifts_opened': False,
        'alliance_gifts_normal_claimed': False,
        'alliance_gifts_advanced_claimed': False,
        'help_btn_tapped': False,
        'app_closed': False,
        'error_msg': '',
        'interval_hours': interval_hours,
        'duration_s': 0.0,
        'dsb_records_ran': False,
        'dsb_records_slot': '',
        'dsb_records_status': '',
        'dsb_records_is_test': bool(dsb_test),
        'dsb_records_images_captured': 0,
        'dsb_records_rows_parsed': 0,
        'dsb_records_teams': {},
    }
    was_killed = False
    cycle_ok = False
    error_screenshot = None
    cycle_errors: List[str] = []

    stop_ev = stop_event if stop_event is not None else threading.Event()
    supervisor_stop_ev = (
        supervisor_stop_event if supervisor_stop_event is not None else threading.Event()
    )
    resolved_stop_path = (
        supervisor_stop_path
        if supervisor_stop_path is not None
        else paths.get('supervisor_stop_path')
    )
    resolved_busy_path = (
        supervisor_busy_path
        if supervisor_busy_path is not None
        else paths.get('supervisor_busy_path')
    )
    phase_lock = threading.Lock()
    phase_state = {
        'vs_active': False,
        'dsb_active': False,
        'shield_active': False,
        'screenshot_active': False,
        'busy_phase': None,
    }

    def _sync_busy_and_stop_locked() -> None:
        if phase_state['screenshot_active']:
            desired_phase = 'screenshot'
        elif phase_state['shield_active']:
            desired_phase = 'shield'
        elif phase_state['vs_active'] or phase_state['dsb_active']:
            desired_phase = phase_state['busy_phase']
        else:
            desired_phase = None
        _write_supervisor_busy(resolved_busy_path, desired_phase)
        if (
            not phase_state['vs_active']
            and not phase_state['dsb_active']
            and not phase_state['shield_active']
            and not phase_state['screenshot_active']
            and supervisor_stop_ev.is_set()
        ):
            stop_ev.set()

    def _vs_phase_cb(phase_name: Optional[str]) -> None:
        with phase_lock:
            phase_state['busy_phase'] = str(phase_name) if phase_name else None
            _sync_busy_and_stop_locked()

    def _capture_error_screenshot_protected() -> None:
        nonlocal error_screenshot
        if error_screenshot is not None or driver is None:
            return
        with phase_lock:
            phase_state['screenshot_active'] = True
            _sync_busy_and_stop_locked()
        try:
            error_screenshot = driver.screenshot()
        except Exception as exc:
            print(f"[-] [alt] Failed to capture error screenshot: {exc}")
        finally:
            with phase_lock:
                phase_state['screenshot_active'] = False
                _sync_busy_and_stop_locked()

    def _poll_supervisor_stop() -> None:
        if supervisor_stop_ev.is_set():
            with phase_lock:
                _sync_busy_and_stop_locked()
            return
        if resolved_stop_path and os.path.exists(resolved_stop_path):
            supervisor_stop_ev.set()
            with phase_lock:
                _sync_busy_and_stop_locked()

    cycle_done_ev = threading.Event()
    stop_watcher_thread: Optional[threading.Thread] = None
    if resolved_stop_path:
        _poll_supervisor_stop()

        def _watch_supervisor_stop() -> None:
            while not cycle_done_ev.is_set():
                _poll_supervisor_stop()
                if supervisor_stop_ev.is_set():
                    return
                cycle_done_ev.wait(0.15)

        stop_watcher_thread = threading.Thread(
            target=_watch_supervisor_stop,
            name='alt-supervisor-stop-watch',
            daemon=True,
        )
        stop_watcher_thread.start()

    acc_with_settings = _shared_apply_alt_settings_to_account(
        acc, settings_path=paths['settings_path']
    )
    vs_cfg = normalize_vs_config(acc_with_settings.get('vs_records'))
    vs_state_store = VSRecordsStateStore(paths['vs_state_path'])
    dsb_cfg = normalize_dsb_config(acc_with_settings.get('dsb_records'))
    dsb_state_store = DSBRecordsStateStore(paths['dsb_state_path'])
    shield_cfg = normalize_shield_config(acc.get('auto_shield'))
    shield_state_store = ShieldStateStore(paths['shield_state_path'])
    forced_vs_slot = str(run_vs_records_slot or '').strip() or None
    forced_vs_target_day = str(vs_target_day or '').strip() or None
    forced_dsb_slot = str(run_dsb_records_slot or '').strip() or None
    if isinstance(run_dsb_teams, str):
        forced_dsb_teams = [t.strip().upper() for t in run_dsb_teams.split(',') if t.strip()] or None
    elif isinstance(run_dsb_teams, (list, tuple)):
        forced_dsb_teams = [str(t).strip().upper() for t in run_dsb_teams if str(t).strip()] or None
    else:
        forced_dsb_teams = None
    pre_due_vs = resolve_due_vs_slot(
        to_jst(now_fn() if now_fn else None),
        vs_cfg,
        state_store=vs_state_store,
        forced_slot=forced_vs_slot,
        target_day_override=forced_vs_target_day,
        is_test=bool(vs_test),
    )
    if (
        (pre_due_vs is not None or vs_state_store.has_pending_uploads())
        and hasattr(driver, 'clear_gallery_dir')
    ):
        try:
            driver.clear_gallery_dir(
                gallery_subdir=vs_cfg['gallery_subdir'],
                shared_dir=vs_cfg['mumu_shared_dir'],
                notify_android=True,
            )
        except TypeError:
            driver.clear_gallery_dir(
                gallery_subdir=vs_cfg['gallery_subdir'],
                shared_dir=vs_cfg['mumu_shared_dir'],
            )
        except Exception as e:
            print(f"[-] [alt] Pre-launch gallery clear warning: {e}")

    print(f"[*] [alt] Starting cycle for {uid} (pkg={game_package})...")
    try:
        while True:
            if stop_ev.is_set():
                was_killed = True
                break

            screen = driver.screenshot()
            if screen is None and hasattr(driver, 'reconnect'):
                print('[*] [alt] Screenshot failed — attempting driver.reconnect()...')
                try:
                    driver.reconnect()
                except Exception as e:
                    print(f"[-] [alt] driver.reconnect() error: {e}")
                screen = driver.screenshot()

            if screen is None:
                print('[-] [alt] Screenshot unavailable — skipping cycle.')
                summary['outcome'] = 'skipped'
                summary['error_msg'] = 'Screenshot unavailable'
                break

            if _is_logout_screen(tm, screen, assets_dir):
                print('[!] [alt] Logout notification detected — skipping cycle without tapping.')
                summary['outcome'] = 'skipped'
                summary['error_msg'] = 'Logout notification detected'
                break

            maint_flag: dict = {}
            if not _launch_and_wait_ready(
                driver=driver,
                screen=screen,
                game_package=game_package,
                launch_timeout=launch_timeout,
                assets_dir=assets_dir,
                matcher=tm,
                stop_event=stop_ev,
                launch_task_cls=launch_task_cls,
                activity_logger=activity_logger,
                ocr_engine=ocr,
                maintenance_out=maint_flag,
            ):
                if maint_flag.get('detected'):
                    maint_scr = maint_flag.get('screen')
                    if maint_scr is None:
                        maint_scr = driver.screenshot()
                    if not _try_recover_from_maintenance(
                        driver=driver,
                        screen=maint_scr,
                        acc=acc,
                        assets_dir=assets_dir,
                        matcher=tm,
                        ocr_engine=ocr,
                        stop_event=stop_ev,
                        launch_task_cls=launch_task_cls,
                    ):
                        summary['maintenance'] = True
                        summary['outcome'] = 'skipped'
                        summary['error_msg'] = 'Server maintenance/update detected'
                        break
                else:
                    summary['outcome'] = 'error'
                    summary['error_msg'] = 'Game launch or home screen timeout'
                    break

            summary['launch_ok'] = True

            post_launch_delay = float(acc.get('post_launch_delay', DEFAULT_ALT_POST_LAUNCH_DELAY))
            if post_launch_delay > 0:
                if _interruptible_sleep(post_launch_delay, stop_ev):
                    raise TaskKilled('alt cycle stopped during post-launch settle')

            # Check server maintenance/update FIRST (before base relocated popup and cycle tasks).
            reloc_screen = driver.screenshot()
            if _is_maintenance_screen(ocr, reloc_screen):
                if _try_recover_from_maintenance(
                    driver=driver,
                    screen=reloc_screen,
                    acc=acc,
                    assets_dir=assets_dir,
                    matcher=tm,
                    ocr_engine=ocr,
                    stop_event=stop_ev,
                    launch_task_cls=launch_task_cls,
                ):
                    reloc_screen = driver.screenshot()
                else:
                    summary['maintenance'] = True
                    summary['outcome'] = 'skipped'
                    summary['error_msg'] = 'Server maintenance/update detected'
                    break

            # Handle "base relocated" popup on startup if present (zero OCR overhead otherwise).
            if _is_base_relocated_popup(tm, reloc_screen, assets_dir):
                summary['relocated'] = True
                share_outcome = {}
                _handle_base_relocated(
                    driver=driver,
                    acc=acc,
                    assets_dir=assets_dir,
                    matcher=tm,
                    ocr_engine=ocr,
                    stop_event=stop_ev,
                    stuck_task_cls=stuck_task_cls,
                    share_outcome=share_outcome,
                )
                summary['location_shared'] = bool(share_outcome.get('location_shared', False))
            elif force_share_location:
                summary['forced_share'] = True
                print('[*] [alt] Forced location share (--share-location) — sharing base coordinates...')
                summary['location_shared'] = bool(
                    _share_location_via_chat(
                        driver=driver,
                        acc=acc,
                        assets_dir=assets_dir,
                        matcher=tm,
                        ocr_engine=ocr,
                        stop_event=stop_ev,
                        stuck_task_cls=stuck_task_cls,
                    )
                )

            join_target = str(join_alliance or '').strip()
            if join_target:
                join_ok, join_status = _join_alliance(
                    driver=driver,
                    target_alliance=join_target,
                    assets_dir=assets_dir,
                    matcher=tm,
                    ocr_engine=ocr,
                    stop_event=stop_ev,
                    stuck_task_cls=stuck_task_cls,
                )
                summary['join_alliance_ok'] = bool(join_ok)
                summary['join_alliance_status'] = join_status

            def _run_shield_step(shield_slot: dict) -> None:
                nonlocal error_screenshot
                summary['shield_ran'] = True
                summary['shield_priority'] = list(
                    shield_slot.get('priority')
                    or shield_cfg.get('priority')
                    or [shield_cfg['duration_hours']]
                )
                summary['shield_duration_hours'] = int(
                    shield_slot.get('duration_hours') or shield_cfg['duration_hours']
                )
                try:
                    post_base_delay = float(
                        acc.get(
                            'post_base_delay',
                            shield_cfg.get('post_base_delay', DEFAULT_ALT_POST_BASE_DELAY),
                        )
                    )
                    shield_kwargs = dict(
                        driver=driver,
                        shield_cfg=shield_cfg,
                        assets_dir=assets_dir,
                        state_path=paths['shield_state_path'],
                        matcher=tm,
                        ocr_engine=ocr,
                        stop_event=stop_ev,
                        post_base_delay=post_base_delay,
                        stuck_task_cls=stuck_task_cls,
                    )
                    try:
                        shield_task = shield_task_cls(now_fn=now_fn, **shield_kwargs)
                    except TypeError:
                        shield_task = shield_task_cls(**shield_kwargs)
                    with phase_lock:
                        phase_state['shield_active'] = True
                        _sync_busy_and_stop_locked()
                    try:
                        sh_res = shield_task.run(shield_slot)
                    finally:
                        with phase_lock:
                            phase_state['shield_active'] = False
                            _sync_busy_and_stop_locked()
                    is_scheduled_slot = bool(
                        not shield_slot.get('forced', False)
                        and shield_slot.get('slot_key')
                    )

                    def _record_scheduled_shield_failure(terminal_reason: Optional[str] = None) -> None:
                        if not is_scheduled_slot:
                            return
                        s_key = str(shield_slot.get('slot_key') or '').strip()
                        if not s_key or not hasattr(shield_state_store, 'mark_slot_suppressed'):
                            return
                        now_sh = to_jst(now_fn() if now_fn else None)
                        if terminal_reason:
                            try:
                                shield_state_store.mark_slot_suppressed(
                                    s_key,
                                    reason=terminal_reason,
                                    attempts=1,
                                    now_jst=now_sh,
                                )
                            except Exception:
                                pass
                            return
                        try:
                            retry_num = int(os.environ.get('BOT_ALT_RETRY_NUM', '0') or 0)
                        except (TypeError, ValueError):
                            retry_num = 0
                        will_retry = (
                            os.environ.get('BOT_SUPERVISED') == '1'
                            and retry_num < 1
                        )
                        if will_retry:
                            return
                        prev_attempts = 0
                        try:
                            st_data = shield_state_store.load()
                            prev_entry = (st_data.get('suppressed_slots') or {}).get(s_key)
                            if isinstance(prev_entry, dict):
                                prev_attempts = int(prev_entry.get('attempts', 0) or 0)
                        except Exception:
                            prev_attempts = 0
                        attempts = prev_attempts + 1
                        if attempts >= 3:
                            next_retry_at = None
                            reason = 'max_attempts_exceeded'
                            pause_note = ' (scheduled retries paused after 3 attempts; use /shield alt to retry manually)'
                            if pause_note not in summary['shield_error_detail']:
                                summary['shield_error_detail'] = (
                                    f"{summary['shield_error_detail']}{pause_note}"
                                    if summary['shield_error_detail']
                                    else pause_note.strip()
                                )
                        else:
                            backoff_s = (300, 900, 3600)[min(attempts - 1, 2)]
                            next_retry_at = now_sh + timedelta(seconds=backoff_s)
                            reason = 'transient_failure'
                        try:
                            shield_state_store.mark_slot_suppressed(
                                s_key,
                                reason=reason,
                                attempts=attempts,
                                now_jst=now_sh,
                                next_retry_at=next_retry_at,
                            )
                        except Exception:
                            pass

                    parsed_sh = _parse_shield_result(
                        sh_res, default_duration=summary['shield_duration_hours']
                    )
                    summary['shield_status'] = parsed_sh['status']
                    summary['shield_duration_hours'] = parsed_sh['duration_hours']
                    summary['shield_active_detected'] = parsed_sh['active_shield_detected']
                    summary['shield_overwrote'] = parsed_sh['overwrote_existing']
                    summary['shield_kept_existing'] = parsed_sh['kept_existing']
                    summary['shield_bought_with_diamonds'] = parsed_sh['bought_with_diamonds']
                    summary['shield_no_usable'] = parsed_sh['no_usable_shield']
                    summary['shield_insufficient_diamonds'] = parsed_sh['insufficient_diamonds']
                    summary['shield_diamond_cost'] = parsed_sh['diamond_cost']
                    summary['shield_diamond_balance'] = parsed_sh['diamond_balance']
                    summary['shield_owned_before'] = parsed_sh['owned_before']
                    summary['shield_owned_after'] = parsed_sh['owned_after']
                    summary['shield_error_detail'] = parsed_sh['error_detail']
                    if parsed_sh['ok']:
                        if activity_logger is not None and hasattr(activity_logger, 'log_shield'):
                            activity_logger.log_shield(_format_shield_log_info(parsed_sh))
                    else:
                        if summary['shield_insufficient_diamonds']:
                            _record_scheduled_shield_failure('insufficient_diamonds')
                        elif summary['shield_no_usable']:
                            _record_scheduled_shield_failure('no_usable_shield')
                        else:
                            _record_scheduled_shield_failure(None)
                        detail = summary['shield_error_detail']
                        cycle_errors.append(
                            f"Shield failed ({detail})" if detail else 'Shield failed'
                        )
                        if error_screenshot is None:
                            sh_img = parsed_sh['error_screenshot']
                            if sh_img is not None:
                                error_screenshot = sh_img
                            else:
                                _capture_error_screenshot_protected()
                except TaskKilled:
                    raise
                except Exception as sh_exc:
                    summary['shield_status'] = 'failed'
                    summary['shield_error_detail'] = str(sh_exc)
                    if not shield_slot.get('forced', False) and shield_slot.get('slot_key'):
                        try:
                            s_key = str(shield_slot.get('slot_key') or '').strip()
                            now_sh = to_jst(now_fn() if now_fn else None)
                            try:
                                retry_num = int(os.environ.get('BOT_ALT_RETRY_NUM', '0') or 0)
                            except (TypeError, ValueError):
                                retry_num = 0
                            if not (os.environ.get('BOT_SUPERVISED') == '1' and retry_num < 1):
                                st_data = shield_state_store.load()
                                prev_entry = (st_data.get('suppressed_slots') or {}).get(s_key)
                                prev_attempts = (
                                    int(prev_entry.get('attempts', 0) or 0)
                                    if isinstance(prev_entry, dict)
                                    else 0
                                )
                                attempts = prev_attempts + 1
                                next_retry_at = (
                                    None
                                    if attempts >= 3
                                    else (now_sh + timedelta(seconds=(300, 900, 3600)[min(attempts - 1, 2)]))
                                )
                                shield_state_store.mark_slot_suppressed(
                                    s_key,
                                    reason='max_attempts_exceeded' if attempts >= 3 else 'transient_failure',
                                    attempts=attempts,
                                    now_jst=now_sh,
                                    next_retry_at=next_retry_at,
                                )
                        except Exception:
                            pass
                    cycle_errors.append(f'Shield failed: {sh_exc}')
                    print(f"[-] [alt] Shield activation error: {sh_exc}")
                    _capture_error_screenshot_protected()

            def _run_vs_step(vs_slot: Optional[dict]) -> bool:
                """Run VSRecordsTask (or flush pending uploads). Return True if yielded / stopping."""
                summary['vs_records_ran'] = True
                summary['vs_records_slot'] = vs_slot['slot_name'] if vs_slot is not None else 'resume'
                summary['vs_records_chat_name'] = vs_cfg['chat_name']
                if vs_slot is not None:
                    summary['vs_records_target_weekday'] = vs_slot.get('target_weekday')
                try:
                    vs_notify = (
                        (lambda msg: report_fn(msg))
                        if report_fn is not None
                        else (lambda msg: send_telegram_report(msg, cfg=cfg, user_id=uid))
                    )
                    vs_kwargs = dict(
                        driver=driver,
                        vs_cfg=vs_cfg,
                        assets_dir=assets_dir,
                        vs_output_dir=paths['vs_output_dir'],
                        state_path=paths['vs_state_path'],
                        matcher=tm,
                        ocr_engine=ocr,
                        stop_event=stop_ev,
                    )
                    try:
                        retry_num = int(os.environ.get('BOT_ALT_RETRY_NUM', '0') or 0)
                    except (TypeError, ValueError):
                        retry_num = 0
                    will_retry = (
                        os.environ.get('BOT_SUPERVISED') == '1'
                        and retry_num < 1
                    )
                    try:
                        vs_task = vs_task_cls(
                            now_fn=now_fn,
                            user_id=uid,
                            notify_fn=vs_notify,
                            will_retry_on_error=will_retry,
                            supervisor_stop_fn=supervisor_stop_ev.is_set,
                            phase_cb=_vs_phase_cb,
                            **vs_kwargs,
                        )
                    except TypeError:
                        try:
                            vs_task = vs_task_cls(
                                now_fn=now_fn,
                                user_id=uid,
                                notify_fn=vs_notify,
                                will_retry_on_error=will_retry,
                                **vs_kwargs,
                            )
                        except TypeError:
                            try:
                                vs_task = vs_task_cls(
                                    supervisor_stop_fn=supervisor_stop_ev.is_set,
                                    phase_cb=_vs_phase_cb,
                                    **vs_kwargs,
                                )
                            except TypeError:
                                vs_task = vs_task_cls(**vs_kwargs)

                    with phase_lock:
                        phase_state['vs_active'] = True
                        phase_state['busy_phase'] = None
                        _sync_busy_and_stop_locked()
                    try:
                        vs_res = (
                            vs_task.run(vs_slot)
                            if vs_slot is not None
                            else vs_task.flush_pending_uploads()
                        )
                    finally:
                        with phase_lock:
                            phase_state['vs_active'] = False
                            phase_state['busy_phase'] = None
                            _sync_busy_and_stop_locked()

                    if isinstance(vs_res, dict):
                        summary['vs_records_slot'] = vs_res.get('slot_name') or summary['vs_records_slot']
                        summary['vs_records_status'] = str(vs_res.get('status') or 'completed')
                        summary['vs_records_counts'] = dict(vs_res.get('counts') or {})
                        summary['vs_records_images_sent'] = int(vs_res.get('images_sent', 0) or 0)
                        if 'images_captured' in vs_res:
                            summary['vs_records_images_total'] = int(vs_res.get('images_captured') or 0)
                        if vs_res.get('target_weekday') is not None:
                            summary['vs_records_target_weekday'] = vs_res.get('target_weekday')
                        if vs_res.get('chat_name'):
                            summary['vs_records_chat_name'] = str(vs_res.get('chat_name'))
                        summary['vs_records_is_test'] = bool(vs_res.get('is_test', vs_test))
                        if 'daily_all_reached' in vs_res:
                            summary['vs_records_daily_all_reached'] = bool(vs_res.get('daily_all_reached'))
                        if 'daily_below_count' in vs_res:
                            raw_below = vs_res.get('daily_below_count')
                            summary['vs_records_daily_below_count'] = (
                                int(raw_below) if raw_below is not None else None
                            )
                        if vs_res.get('threshold_label'):
                            summary['vs_records_threshold_label'] = str(vs_res.get('threshold_label'))
                        if 'contribute_unqualified_all_reached' in vs_res:
                            summary['vs_records_contribute_unqualified_all_reached'] = bool(
                                vs_res.get('contribute_unqualified_all_reached')
                            )
                        if 'contribute_unqualified_below_count' in vs_res:
                            raw_cb = vs_res.get('contribute_unqualified_below_count')
                            summary['vs_records_contribute_unqualified_below_count'] = (
                                int(raw_cb) if raw_cb is not None else None
                            )
                        if vs_res.get('contribute_threshold_label'):
                            summary['vs_records_contribute_threshold_label'] = str(
                                vs_res.get('contribute_threshold_label')
                            )
                        if vs_res.get('yielded'):
                            summary['vs_records_yielded'] = True
                            stop_ev.set()
                            return True
                    if supervisor_stop_ev.is_set() or stop_ev.is_set():
                        stop_ev.set()
                        return True
                except TaskKilled:
                    raise
                except (VSBaseRelocatedError, VSRecordsError, Exception) as vs_exc:
                    summary['vs_records_status'] = 'failed'
                    is_contrib_slot = str(summary.get('vs_records_slot') or '') in (
                        'contribute',
                        'contribute_unqualified',
                    )
                    err_label = 'Contribution Records' if is_contrib_slot else 'VS Records'
                    cycle_errors.append(f'{err_label} failed: {vs_exc}')
                    print(f"[-] [alt] {err_label} error: {vs_exc}")
                    _capture_error_screenshot_protected()
                    if driver is not None:
                        try:
                            _return_to_world_map(
                                driver=driver,
                                assets_dir=assets_dir,
                                matcher=tm,
                                stop_event=stop_ev,
                                stuck_task_cls=stuck_task_cls,
                            )
                        except TaskKilled:
                            raise
                        except Exception:
                            pass
                return False

            # Step 1.2 & 1.5: Base Shield & VS Records (with pre-wait vs sat_weekly VS coordination).
            shield_now_jst = to_jst(now_fn() if now_fn else None)
            if force_activate_shield:
                due_shield = resolve_due_shield_slot(
                    shield_now_jst,
                    shield_cfg,
                    state_store=shield_state_store,
                    forced=False,
                    allow_pre_wait=False,
                )
                if due_shield is None:
                    due_shield = resolve_due_shield_slot(
                        shield_now_jst,
                        shield_cfg,
                        state_store=shield_state_store,
                        forced=True,
                        allow_pre_wait=False,
                    )
            else:
                due_shield = resolve_due_shield_slot(
                    shield_now_jst,
                    shield_cfg,
                    state_store=shield_state_store,
                    forced=False,
                    allow_pre_wait=True,
                )

            if due_shield is not None and shield_priority:
                parsed_prio: List[int] = []
                raw_prio = (
                    shield_priority.split(',')
                    if isinstance(shield_priority, str)
                    else list(shield_priority)
                )
                for tok in raw_prio:
                    s = str(tok).strip().lower().rstrip('h')
                    if s in ('3d', '3天'):
                        val = 72
                    else:
                        try:
                            val = int(s)
                        except (TypeError, ValueError):
                            continue
                    if val > 0 and val not in parsed_prio:
                        parsed_prio.append(val)
                if parsed_prio:
                    due_shield['priority'] = parsed_prio
                    due_shield['duration_hours'] = parsed_prio[0]

            vs_now_jst = to_jst(now_fn() if now_fn else None)
            due_vs = resolve_due_vs_slot(
                vs_now_jst,
                vs_cfg,
                state_store=vs_state_store,
                forced_slot=forced_vs_slot,
                target_day_override=forced_vs_target_day,
                is_test=bool(vs_test),
            )
            has_pending_vs = vs_state_store.has_pending_uploads()
            shield_in_pre_wait = (
                due_shield is not None
                and float(due_shield.get('wait_seconds', 0.0) or 0.0) > 0.0
            )
            vs_due_now = (
                (due_vs is not None and float(due_vs.get('wait_seconds', 0.0) or 0.0) <= 0.0)
                or has_pending_vs
            )
            run_vs_before_shield = shield_in_pre_wait and vs_due_now

            if run_vs_before_shield:
                if _run_vs_step(due_vs if due_vs is not None else None):
                    if cycle_errors:
                        summary['outcome'] = 'error'
                        summary['error_msg'] = '; '.join(cycle_errors)
                        cycle_ok = False
                    else:
                        summary['outcome'] = 'success'
                        cycle_ok = True
                    break
                now_after_vs = to_jst(now_fn() if now_fn else None)
                if due_shield.get('start_dt') is not None:
                    rem_sh_wait = max(0.0, (due_shield['start_dt'] - now_after_vs).total_seconds())
                else:
                    rem_sh_wait = max(0.0, float(due_shield.get('wait_seconds', 0.0) or 0.0))
                if rem_sh_wait > 0.0:
                    print(f"[*] [alt] Pre-wait {rem_sh_wait:.1f}s remaining before Shield slot...")
                    if _interruptible_sleep(rem_sh_wait, stop_ev):
                        raise TaskKilled('alt cycle stopped during Shield pre-wait')
                _run_shield_step(due_shield)
            else:
                if due_shield is not None:
                    sh_wait_s = float(due_shield.get('wait_seconds', 0.0) or 0.0)
                    if sh_wait_s > 0.0:
                        print(f"[*] [alt] Pre-wait {sh_wait_s:.1f}s before Shield slot...")
                        if _interruptible_sleep(sh_wait_s, stop_ev):
                            raise TaskKilled('alt cycle stopped during Shield pre-wait')
                    _run_shield_step(due_shield)

                if stop_ev.is_set() or supervisor_stop_ev.is_set():
                    stop_ev.set()
                    if cycle_errors:
                        summary['outcome'] = 'error'
                        summary['error_msg'] = '; '.join(cycle_errors)
                        cycle_ok = False
                    else:
                        summary['outcome'] = 'success'
                        cycle_ok = True
                    break

                vs_now_jst = to_jst(now_fn() if now_fn else None)
                due_vs = resolve_due_vs_slot(
                    vs_now_jst,
                    vs_cfg,
                    state_store=vs_state_store,
                    forced_slot=forced_vs_slot,
                    target_day_override=forced_vs_target_day,
                    is_test=bool(vs_test),
                )
                if due_vs is not None and due_vs.get('wait_seconds', 0.0) > 0:
                    wait_s = float(due_vs['wait_seconds'])
                    print(
                        f"[*] [alt] Pre-wait {wait_s:.1f}s before VS slot {due_vs['slot_name']}..."
                    )
                    if _interruptible_sleep(wait_s, stop_ev):
                        raise TaskKilled('alt cycle stopped during VS pre-wait')
                if due_vs is not None or vs_state_store.has_pending_uploads():
                    if _run_vs_step(due_vs):
                        if cycle_errors:
                            summary['outcome'] = 'error'
                            summary['error_msg'] = '; '.join(cycle_errors)
                            cycle_ok = False
                        else:
                            summary['outcome'] = 'success'
                            cycle_ok = True
                        break

            if stop_ev.is_set() or supervisor_stop_ev.is_set():
                stop_ev.set()
                if cycle_errors:
                    summary['outcome'] = 'error'
                    summary['error_msg'] = '; '.join(cycle_errors)
                    cycle_ok = False
                else:
                    summary['outcome'] = 'success'
                    cycle_ok = True
                break

            # Step 1.6: DSB Records — always runs right after VS Records (isolated from VS errors).
            def _run_dsb_step(dsb_slot: dict) -> bool:
                summary['dsb_records_ran'] = True
                summary['dsb_records_slot'] = dsb_slot['slot_name']
                summary['dsb_records_is_test'] = bool(dsb_slot.get('is_test', dsb_test))
                try:
                    dsb_notify = (
                        (lambda msg: report_fn(msg))
                        if report_fn is not None
                        else (lambda msg: send_telegram_report(msg, cfg=cfg, user_id=uid))
                    )
                    dsb_kwargs = dict(
                        driver=driver,
                        dsb_cfg=dsb_cfg,
                        assets_dir=assets_dir,
                        dsb_output_dir=paths['dsb_output_dir'],
                        state_path=paths['dsb_state_path'],
                        matcher=tm,
                        ocr_engine=ocr,
                        stop_event=stop_ev,
                    )
                    try:
                        dsb_task = dsb_task_cls(
                            now_fn=now_fn,
                            user_id=uid,
                            notify_fn=dsb_notify,
                            supervisor_stop_fn=supervisor_stop_ev.is_set,
                            phase_cb=_vs_phase_cb,
                            **dsb_kwargs,
                        )
                    except TypeError:
                        dsb_task = dsb_task_cls(**dsb_kwargs)

                    with phase_lock:
                        phase_state['dsb_active'] = True
                        phase_state['busy_phase'] = 'dsb_capture'
                        _sync_busy_and_stop_locked()
                    try:
                        dsb_res = dsb_task.run(dsb_slot)
                    finally:
                        with phase_lock:
                            phase_state['dsb_active'] = False
                            phase_state['busy_phase'] = None
                            _sync_busy_and_stop_locked()

                    if isinstance(dsb_res, dict):
                        summary['dsb_records_slot'] = dsb_res.get('slot_name') or summary['dsb_records_slot']
                        summary['dsb_records_status'] = str(dsb_res.get('status') or 'completed')
                        summary['dsb_records_is_test'] = bool(dsb_res.get('is_test', dsb_test))
                        summary['dsb_records_images_captured'] = int(dsb_res.get('images_captured', 0) or 0)
                        summary['dsb_records_rows_parsed'] = int(dsb_res.get('rows_parsed', 0) or 0)
                        summary['dsb_records_teams'] = dict(dsb_res.get('teams') or {})
                    if supervisor_stop_ev.is_set() or stop_ev.is_set():
                        stop_ev.set()
                        return True
                except TaskKilled:
                    raise
                except (DSBBaseRelocatedError, DSBRecordsError, Exception) as dsb_exc:
                    summary['dsb_records_status'] = 'failed'
                    cycle_errors.append(f'DSB Records failed: {dsb_exc}')
                    print(f"[-] [alt] DSB Records error: {dsb_exc}")
                    _capture_error_screenshot_protected()
                    if driver is not None:
                        try:
                            _return_to_world_map(
                                driver=driver,
                                assets_dir=assets_dir,
                                matcher=tm,
                                stop_event=stop_ev,
                                stuck_task_cls=stuck_task_cls,
                            )
                        except TaskKilled:
                            raise
                        except Exception:
                            pass
                return False

            dsb_now_jst = to_jst(now_fn() if now_fn else None)
            due_dsb = resolve_due_dsb_slot(
                dsb_now_jst,
                dsb_cfg,
                state_store=dsb_state_store,
                forced_slot=forced_dsb_slot,
                is_test=bool(dsb_test),
                teams_override=forced_dsb_teams,
            )
            if due_dsb is not None and float(due_dsb.get('wait_seconds', 0.0) or 0.0) > 0:
                dsb_wait_s = float(due_dsb['wait_seconds'])
                print(
                    f"[*] [alt] Pre-wait {dsb_wait_s:.1f}s before DSB slot {due_dsb['slot_name']}..."
                )
                if _interruptible_sleep(dsb_wait_s, stop_ev):
                    raise TaskKilled('alt cycle stopped during DSB pre-wait')
            if due_dsb is not None:
                if _run_dsb_step(due_dsb):
                    if cycle_errors:
                        summary['outcome'] = 'error'
                        summary['error_msg'] = '; '.join(cycle_errors)
                        cycle_ok = False
                    else:
                        summary['outcome'] = 'success'
                        cycle_ok = True
                    break

            if stop_ev.is_set() or supervisor_stop_ev.is_set():
                stop_ev.set()
                if cycle_errors:
                    summary['outcome'] = 'error'
                    summary['error_msg'] = '; '.join(cycle_errors)
                    cycle_ok = False
                else:
                    summary['outcome'] = 'success'
                    cycle_ok = True
                break

            # Step 2: Run existing gather functionality for all idle configured squads.
            gp = acc.get('gather_preference') or {}
            gather_squads = list(gp.get('squads', [2, 3]))
            gather_levels = extract_gather_levels(gp, default=DEFAULT_GATHER_LEVELS)
            if 'pause_sat' in gp:
                pause_sat = bool(gp['pause_sat'])
            elif 'pause_gather_sat' in acc:
                pause_sat = bool(acc['pause_gather_sat'])
            else:
                pause_sat = False
            dispatch_settle_delay = float(
                acc.get('dispatch_settle_delay', DEFAULT_ALT_DISPATCH_SETTLE_DELAY)
            )

            def _record_crystal_boss(cb_res: dict) -> None:
                nonlocal error_screenshot
                if not isinstance(cb_res, dict) or not cb_res.get('detected'):
                    return
                cb_done = int(cb_res.get('attacks_dispatched', 0) or 0)
                cb_rem = cb_res.get('remaining_before')
                cb_status = str(cb_res.get('status') or '')
                summary['crystal_boss_detected'] = True
                summary['crystal_boss_attacks'] = cb_done
                summary['crystal_boss_remaining_before'] = cb_rem
                summary['crystal_boss_total'] = cb_res.get('total')
                summary['crystal_boss_chest_tapped'] = bool(cb_res.get('chest_tapped', False))
                summary['crystal_boss_status'] = cb_status
                if cb_status not in CRYSTAL_BOSS_OK_STATUSES:
                    cb_detail = str(cb_res.get('error_detail') or '').strip()
                    detail_suffix = f": {cb_detail}" if cb_detail else ''
                    if cb_status == 'partial':
                        denom = cb_rem if cb_rem is not None else cb_done
                        cycle_errors.append(
                            f"Crystal Boss incomplete ({cb_done}/{denom} attacks{detail_suffix})"
                        )
                    else:
                        cycle_errors.append(f"Crystal Boss failed ({cb_status}{detail_suffix})")
                    if error_screenshot is None:
                        cb_img = cb_res.get('error_screenshot')
                        if cb_img is not None:
                            error_screenshot = cb_img
                        else:
                            _capture_error_screenshot_protected()

            def _maybe_run_crystal_boss_when_gather_skipped(cb_screen=None) -> None:
                entry_path = os.path.join(assets_dir, CRYSTAL_BOSS_ENTRY_TEMPLATE)
                if not os.path.isfile(entry_path):
                    return
                if cb_screen is None:
                    cb_screen = _ensure_world_map_screen(
                        driver=driver,
                        assets_dir=assets_dir,
                        matcher=tm,
                        stop_event=stop_ev,
                        stuck_task_cls=stuck_task_cls,
                    )
                if cb_screen is None:
                    return
                if (
                    tm.find_template(
                        cb_screen,
                        entry_path,
                        threshold=0.80,
                        scan_area=CRYSTAL_BOSS_ENTRY_SCAN_AREA,
                    )
                    is None
                ):
                    return
                base_btn_p = os.path.join(assets_dir, 'base_btn.png')
                if tm.find_template(cb_screen, base_btn_p, threshold=0.82) is not None:
                    cb_durations, _ = _scan_sidebar_gather_remaining(
                        screen=cb_screen,
                        ocr_engine=ocr,
                        alt_log_dir=alt_log_dir,
                        user_id=uid,
                        matcher=tm,
                        assets_dir=assets_dir,
                        expected_count=4,
                        return_matched_sids=True,
                    )
                    if len(cb_durations) >= 4:
                        print(
                            '[*] [alt] All 4 squads busy on sidebar — skipping Crystal Boss.'
                        )
                        return
                _record_crystal_boss(
                    _attack_crystal_boss(
                        driver=driver,
                        acc=acc,
                        assets_dir=assets_dir,
                        matcher=tm,
                        ocr_engine=ocr,
                        stop_event=stop_ev,
                        stuck_task_cls=stuck_task_cls,
                        pre_screen=cb_screen,
                    )
                )

            if not gather_squads:
                _maybe_run_crystal_boss_when_gather_skipped()
                print('[*] [alt] No gather squads configured — skipping GatherGoldTask.')
                summary['gather_status'] = 'no squads configured'
            elif pause_sat and _is_saturday_gather_pause(now_fn() if now_fn else None):
                sat_now_dt = now_fn() if now_fn else None
                recalled_squads: List[int] = []
                if _is_saturday_gather_recall_window(sat_now_dt):
                    recalled_squads = _recall_gathering_squads_on_world_map(
                        driver=driver,
                        acc=acc,
                        assets_dir=assets_dir,
                        alt_log_dir=alt_log_dir,
                        matcher=tm,
                        ocr_engine=ocr,
                        stop_event=stop_ev,
                        stuck_task_cls=stuck_task_cls,
                    )
                    if recalled_squads:
                        summary['gather_recalled'] = recalled_squads
                _maybe_run_crystal_boss_when_gather_skipped()
                print('[*] [alt] Saturday gather pause active — skipping GatherGoldTask.')
                if recalled_squads:
                    recalled_s = ', '.join(f'sq{s}' for s in recalled_squads)
                    summary['gather_status'] = f'Saturday pause (recalled {recalled_s})'
                else:
                    summary['gather_status'] = 'Saturday pause'
            elif (
                guard_vs := is_in_vs_gather_guard(
                    to_jst(now_fn() if now_fn else None),
                    vs_cfg,
                    state_store=vs_state_store,
                )
            ) is not None:
                _maybe_run_crystal_boss_when_gather_skipped()
                print(
                    f"[*] [alt] VS guard active ({guard_vs['slot_name']} starting within "
                    f"{vs_cfg['guard_minutes']}m) — skipping GatherGoldTask."
                )
                summary['gather_status'] = f"VS guard ({guard_vs['slot_name']})"
            elif (
                guard_dsb := is_in_dsb_gather_guard(
                    to_jst(now_fn() if now_fn else None),
                    dsb_cfg,
                    state_store=dsb_state_store,
                )
            ) is not None:
                _maybe_run_crystal_boss_when_gather_skipped()
                print(
                    f"[*] [alt] DSB guard active ({guard_dsb['slot_name']} starting within "
                    f"{dsb_cfg['guard_minutes']}m) — skipping GatherGoldTask."
                )
                summary['gather_status'] = f"DSB guard ({guard_dsb['slot_name']})"
            else:
                skip_gather = False
                all_squads_busy = False
                xi_list: List[float] = []
                base_btn_path = os.path.join(assets_dir, 'base_btn.png')
                pre_screen = _ensure_world_map_screen(
                    driver=driver,
                    assets_dir=assets_dir,
                    matcher=tm,
                    stop_event=stop_ev,
                    stuck_task_cls=stuck_task_cls,
                )
                if (
                    pre_screen is not None
                    and tm.find_template(pre_screen, base_btn_path, threshold=0.82) is not None
                ):
                    pre_durations, matched_sids = _scan_sidebar_gather_remaining(
                        screen=pre_screen,
                        ocr_engine=ocr,
                        alt_log_dir=alt_log_dir,
                        user_id=uid,
                        matcher=tm,
                        assets_dir=assets_dir,
                        expected_count=4,
                        return_matched_sids=True,
                    )
                    all_squads_busy = len(pre_durations) >= 4
                    if all_squads_busy or set(gather_squads).issubset(matched_sids):
                        skip_gather = True
                        xi_list = list(pre_durations)
                        summary['gather_status'] = 'all busy / skipped gather'
                        print(
                            '[*] [alt] All configured squads already active on sidebar '
                            '— skipping GatherGoldTask and 120s wait.'
                        )

                if not all_squads_busy:
                    _record_crystal_boss(
                        _attack_crystal_boss(
                            driver=driver,
                            acc=acc,
                            assets_dir=assets_dir,
                            matcher=tm,
                            ocr_engine=ocr,
                            stop_event=stop_ev,
                            stuck_task_cls=stuck_task_cls,
                            pre_screen=pre_screen,
                        )
                    )

                if not skip_gather:
                    def _on_avatar(sid, tmpl):
                        _save_alt_squad_template(alt_log_dir, uid, sid, tmpl)

                    remaining_squads = list(gather_squads)
                    dispatched_squads = []
                    busy_squads = set()
                    gather_items = []
                    gather_failure_reason = None
                    try:
                        gather_task = gather_task_cls(
                            driver,
                            gather_squads=list(remaining_squads),
                            gather_levels=gather_levels,
                            on_avatar_learned=_on_avatar,
                            kill_event=stop_ev,
                        )
                    except TypeError:
                        gather_task = gather_task_cls(
                            driver,
                            gather_squads=list(remaining_squads),
                            gather_levels=gather_levels,
                        )

                    try:
                        sig = inspect.signature(gather_task.run)
                        supports_available = (
                            'available_squads' in sig.parameters
                            or any(
                                p.kind == inspect.Parameter.VAR_KEYWORD
                                for p in sig.parameters.values()
                            )
                        )
                    except (TypeError, ValueError):
                        supports_available = False

                    for _ in range(len(gather_squads)):
                        if not remaining_squads or stop_ev.is_set():
                            break
                        if hasattr(gather_task, 'gather_squads'):
                            gather_task.gather_squads = list(remaining_squads)
                        if supports_available:
                            gather_ok = bool(gather_task.run(available_squads=list(remaining_squads)))
                        else:
                            gather_ok = bool(gather_task.run())

                        for sid, (is_idle, is_busy) in (
                            getattr(gather_task, 'last_badge_diag', None) or {}
                        ).items():
                            # Include returning/marching squads whose Dispatch badge is neither
                            # idle (zz) nor gathering-arrow (busy=True).
                            if is_busy or not is_idle:
                                busy_squads.add(int(sid))

                        if not gather_ok:
                            gather_failure_reason = getattr(
                                gather_task, 'last_failure_reason', None
                            )
                            if gather_failure_reason in GATHER_ERROR_REASONS:
                                cycle_errors.append(f"Gather failed ({gather_failure_reason})")
                                _capture_error_screenshot_protected()
                            break

                        dispatched = getattr(gather_task, 'dispatched_squad', None)
                        if dispatched in remaining_squads:
                            remaining_squads.remove(dispatched)
                            dispatched_squads.append(dispatched)
                            squad_id = dispatched
                        else:
                            removed = remaining_squads.pop(0)
                            squad_id = dispatched if dispatched is not None else removed
                            dispatched_squads.append(squad_id)

                        info = getattr(gather_task, 'last_gather_info', None)
                        print(f"[*] [alt] Gather completed: {info or 'dispatched'}")
                        gather_items.append(str(info) if info else f"sq{squad_id} dispatched")
                        if activity_logger is not None:
                            activity_logger.log_gather(info)

                        if remaining_squads and dispatch_settle_delay > 0:
                            if _interruptible_sleep(dispatch_settle_delay, stop_ev):
                                raise TaskKilled('alt cycle stopped between gather dispatches')

                    if dispatched_squads:
                        summary['gather_dispatched'] = gather_items
                        squad_list = ', '.join(f'sq{s}' for s in dispatched_squads)
                        print(
                            f"[*] [alt] Gather summary: dispatched {len(dispatched_squads)} "
                            f"squad(s) ({squad_list})."
                        )
                        # Wait for newly dispatched squads to reach mines before reading sidebar timers.
                        if post_gather_wait > 0:
                            print(
                                f"[*] [alt] Waiting {post_gather_wait:.0f}s before scanning "
                                'World Map squad gather timers...'
                            )
                            if _interruptible_sleep(post_gather_wait, stop_ev):
                                raise TaskKilled('alt cycle stopped during post-gather wait')
                    else:
                        if gather_failure_reason in GATHER_ERROR_REASONS:
                            summary['gather_status'] = f"failed ({gather_failure_reason})"
                            print(
                                f"[-] [alt] Gather failed due to UI error ({gather_failure_reason})."
                            )
                        elif gather_failure_reason == 'no_mine_found':
                            summary['gather_status'] = 'no gold mine found'
                            print('[*] [alt] Gather found no available gold mine.')
                        else:
                            summary['gather_status'] = 'all busy / none dispatched'
                            print('[*] [alt] Gather did not dispatch a squad (busy or none available).')
                        if post_gather_wait > 0:
                            print(
                                f"[*] [alt] No squads dispatched — skipping {post_gather_wait:.0f}s wait."
                            )

                    timer_screen = driver.screenshot()
                    known_out = set(dispatched_squads) | busy_squads
                    if known_out:
                        expected_xi = min(4, len(known_out))
                        print(
                            f"[*] [alt] Xi expected={expected_xi} "
                            f"(dispatched={sorted(set(dispatched_squads))}, busy={sorted(busy_squads)})"
                        )
                    else:
                        expected_xi = min(4, len(gather_squads))
                        print(
                            f"[*] [alt] Xi expected={expected_xi} "
                            f"(fallback=configured squads {gather_squads})"
                        )
                    xi_list = _scan_sidebar_gather_remaining(
                        screen=timer_screen,
                        ocr_engine=ocr,
                        alt_log_dir=alt_log_dir,
                        user_id=uid,
                        matcher=tm,
                        assets_dir=assets_dir,
                        expected_count=expected_xi,
                    )
                squad_delays = compute_squad_schedule_delays(
                    xi_list,
                    interval_hours=interval_hours,
                    gather_return_buffer=gather_return_buffer,
                    min_schedule_delay=min_schedule_delay,
                )
                next_delay_s, min_xi = compute_next_schedule_delay(
                    xi_list,
                    interval_hours=interval_hours,
                    gather_return_buffer=gather_return_buffer,
                    min_schedule_delay=min_schedule_delay,
                )
                summary['gather_remaining_seconds'] = xi_list
                summary['min_remaining_seconds'] = min_xi
                summary['next_delay_seconds'] = next_delay_s
                summary['scheduled_delays'] = squad_delays
                summary['timers_scanned'] = bool(xi_list) or not cycle_errors
                if xi_list and min_xi is not None:
                    timers_fmt = ', '.join(format_duration_human(x) for x in xi_list)
                    print(
                        f"[*] [alt] Sidebar gather timers Xi=[{timers_fmt}] "
                        f"-> next cycle in {format_duration_human(next_delay_s)} "
                        f"(min Xi={format_duration_human(min_xi)} + "
                        f"{format_duration_human(gather_return_buffer)} buffer)."
                    )
                else:
                    print(
                        f"[*] [alt] No active sidebar gather timers detected — "
                        f"using configured {interval_hours:g}h interval ({next_delay_s:.0f}s)."
                    )

            # Steps 3 & 4: Tap base_btn -> tap gold mine icon.
            summary['base_gold_mine_tapped'] = bool(
                _tap_base_and_gold_mine(
                    driver=driver,
                    acc=acc,
                    assets_dir=assets_dir,
                    matcher=tm,
                    stop_event=stop_ev,
                    stuck_task_cls=stuck_task_cls,
                )
            )

            # Step 5: Alliance Tech donate & Alliance Gifts claim before exiting game.
            donate_cfg = _shared_normalize_alt_donate_config(acc_with_settings.get('donate'))
            alliance_res = _run_alliance_tech_and_gifts(
                driver=driver,
                assets_dir=assets_dir,
                matcher=tm,
                ocr_engine=ocr,
                stop_event=stop_ev,
                donate_enabled=donate_cfg['enabled'],
                rmd_count=donate_cfg['rmd_count'],
                rmd_interval=donate_cfg['rmd_interval'],
            )
            summary['alliance_tech_found'] = bool(alliance_res.get('tech_found', False))
            summary['alliance_tech_disabled'] = bool(alliance_res.get('tech_disabled', False))
            summary['alliance_tech_donated'] = int(alliance_res.get('tech_donated', 0) or 0)
            summary['alliance_tech_rmd_tapped'] = int(alliance_res.get('tech_rmd_tapped', 0) or 0)
            summary['alliance_tech_remaining_before'] = alliance_res.get('tech_remaining_before')
            summary['alliance_tech_total'] = alliance_res.get('tech_total')
            summary['alliance_gifts_opened'] = bool(alliance_res.get('gifts_opened', False))
            summary['alliance_gifts_normal_claimed'] = bool(
                alliance_res.get('gifts_normal_claimed', False)
            )
            summary['alliance_gifts_advanced_claimed'] = bool(
                alliance_res.get('gifts_advanced_claimed', False)
            )

            # Step 6: Return to Base/World (if inside alliance menu) and tap help_btn if present.
            if alliance_res.get('tech_found') or alliance_res.get('gifts_opened'):
                _return_to_home_or_world(
                    driver=driver,
                    assets_dir=assets_dir,
                    matcher=tm,
                    stop_event=stop_ev,
                )
            if (
                not alliance_res.get('entered')
                or alliance_res.get('tech_found')
                or alliance_res.get('gifts_opened')
            ):
                summary['help_btn_tapped'] = bool(
                    _tap_help_btn_if_present(
                        driver=driver,
                        assets_dir=assets_dir,
                        matcher=tm,
                        stop_event=stop_ev,
                    )
                )

            if cycle_errors:
                summary['outcome'] = 'error'
                summary['error_msg'] = '; '.join(cycle_errors)
                print(f"[-] [alt] Cycle finished with incomplete/failed step(s): {summary['error_msg']}")
                cycle_ok = False
            else:
                summary['outcome'] = 'success'
                cycle_ok = True
            break
    except TaskKilled:
        was_killed = True
        print('[*] [alt] Cycle interrupted by stop signal.')
        cycle_ok = False
    except Exception as e:
        summary['outcome'] = 'error'
        summary['error_msg'] = str(e)
        print(f"[-] [alt] Cycle failed with error: {e}")
        print(traceback.format_exc())
        cycle_ok = False
    finally:
        cycle_done_ev.set()
        if stop_watcher_thread is not None:
            try:
                stop_watcher_thread.join(timeout=1.0)
            except Exception:
                pass
        if summary.get('outcome') == 'error' and error_screenshot is None and driver is not None:
            _capture_error_screenshot_protected()
        _write_supervisor_busy(resolved_busy_path, None)
        if driver is not None and hasattr(driver, 'close_app') and game_package:
            try:
                closed = driver.close_app(game_package)
                summary['app_closed'] = bool(closed)
                print(f"[*] [alt] Closed {game_package} (ok={closed})")
            except Exception as e:
                print(f"[-] [alt] Failed to close {game_package}: {e}")

    summary['duration_s'] = max(0.0, time.monotonic() - t0)
    end_ep = time.time()
    summary['ended_at_epoch'] = end_ep
    if not was_killed:
        try:
            record_alt_cycle_stats(
                paths['stats_path'],
                user_id=uid,
                outcome=summary.get('outcome', 'error'),
                ended_at_epoch=end_ep,
                summary=summary,
            )
        except Exception as e:
            print(f"[-] [alt] Failed to record alt stats: {e}")

    raw_merge_min = acc.get('schedule_merge_minutes', SCHEDULE_MERGE_GAP_SECONDS / 60.0)
    merge_gap_s = (
        max(0.0, float(raw_merge_min) * 60.0)
        if _is_finite_number(raw_merge_min)
        else SCHEDULE_MERGE_GAP_SECONDS
    )
    cycle_delays = list(summary.get('scheduled_delays') or [summary['next_delay_seconds']])
    end_acc_settings = _shared_apply_alt_settings_to_account(
        acc, settings_path=paths['settings_path']
    )
    end_vs_cfg = normalize_vs_config(end_acc_settings.get('vs_records'))
    end_dsb_cfg = normalize_dsb_config(end_acc_settings.get('dsb_records'))
    existing_entries = (
        []
        if summary.get('timers_scanned', False)
        else _strip_cycle_entries(_strip_reboot_entries(load_scheduled_entries(paths['next_run_path'])))
    )
    if existing_entries and not end_vs_cfg.get('enabled'):
        existing_entries = _shared_strip_feature_from_entries(existing_entries, 'vs')
    if existing_entries and not end_dsb_cfg.get('enabled'):
        existing_entries = _shared_strip_feature_from_entries(existing_entries, 'dsb')
    vs_entries = compute_next_vs_entries(
        datetime.fromtimestamp(end_ep, tz=JST),
        end_vs_cfg,
        state_store=vs_state_store,
    )
    dsb_entries = compute_next_dsb_entries(
        datetime.fromtimestamp(end_ep, tz=JST),
        end_dsb_cfg,
        state_store=dsb_state_store,
    )
    shield_entries = compute_next_shield_entries(
        datetime.fromtimestamp(end_ep, tz=JST),
        shield_cfg,
        state_store=shield_state_store,
    )
    if summary.get('maintenance'):
        maint_delay = max(
            0.0,
            float(acc.get('maintenance_delay_seconds', ALT_MAINTENANCE_DELAY_SECONDS)),
        )
        maint_ts = end_ep + maint_delay
        existing_entries = [e for e in existing_entries if float(e['ts']) >= maint_ts]
        vs_entries = [e for e in vs_entries if float(e['ts']) >= maint_ts]
        dsb_entries = [e for e in dsb_entries if float(e['ts']) >= maint_ts]
        shield_entries = [e for e in shield_entries if float(e['ts']) >= maint_ts]
        new_gather_entries = [{
            'ts': maint_ts,
            'reason': 'Maintenance',
            'pin': False,
        }]
        cycle_delays = [maint_delay]
    else:
        has_gather_timers = bool(summary.get('gather_remaining_seconds'))
        config_interval_s = default_delay_s
        genuine_gather_entries: List[dict] = []
        for d in cycle_delays:
            if not _is_finite_number(d):
                continue
            delay_s = max(0.0, float(d))
            if has_gather_timers and (
                config_interval_s <= 0.0 or delay_s < config_interval_s - 1e-6
            ):
                genuine_gather_entries.append({
                    'ts': end_ep + delay_s,
                    'reason': 'Gather',
                    'pin': False,
                })

        has_slot_within_interval = bool(genuine_gather_entries)
        if not has_slot_within_interval and config_interval_s > 0.0:
            interval_cutoff = end_ep + config_interval_s + 1e-6
            for entry in list(vs_entries) + list(dsb_entries) + list(shield_entries) + list(existing_entries):
                if end_ep < float(entry['ts']) <= interval_cutoff:
                    has_slot_within_interval = True
                    break

        new_gather_entries = list(genuine_gather_entries)
        if not has_slot_within_interval:
            new_gather_entries.append({
                'ts': end_ep + config_interval_s,
                'reason': 'Cycle',
                'pin': False,
            })
    upcoming_entries = merge_scheduled_entries(
        existing_entries,
        new_gather_entries + vs_entries + dsb_entries + shield_entries,
        now_epoch=end_ep,
        merge_gap_seconds=1.0,
    )
    upcoming_entries = compute_merged_schedule_entries(
        upcoming_entries,
        merge_gap_seconds=merge_gap_s,
    )
    upcoming_runs = [float(e['ts']) for e in upcoming_entries]
    summary['scheduled_entries'] = upcoming_entries
    summary['scheduled_runs'] = upcoming_runs
    summary['schedule_merge_gap_seconds'] = merge_gap_s
    merged_first = select_next_run_timestamp(upcoming_entries, merge_gap_seconds=merge_gap_s)
    if merged_first is not None:
        summary['next_delay_seconds'] = max(0.0, merged_first - end_ep)

    if schedule_out is not None:
        schedule_out['next_delay'] = summary['next_delay_seconds']
        schedule_out['scheduled_delays'] = cycle_delays
        schedule_out['scheduled_runs'] = list(upcoming_runs)
        schedule_out['scheduled_entries'] = list(upcoming_entries)
        schedule_out['timers_scanned'] = bool(summary.get('timers_scanned', False))
        schedule_out['replace_schedule'] = bool(summary.get('timers_scanned', False) or summary.get('maintenance', False))
        schedule_out['gather_remaining_seconds'] = list(summary['gather_remaining_seconds'])
        schedule_out['min_remaining_seconds'] = summary['min_remaining_seconds']
        schedule_out['outcome'] = summary['outcome']
        schedule_out['error_msg'] = summary['error_msg']
    if not was_killed:
        try:
            report_text = format_cycle_report(summary)
            if report_fn is not None:
                report_fn(report_text)
            else:
                send_telegram_report(report_text, cfg=cfg, user_id=uid)
        except Exception as e:
            print(f"[-] [alt] Cycle report delivery failed: {e}")

        # Dedicated Telegram alert/notice for shield diamond purchase, insufficient diamonds, or no usable shield
        shield_alert_msg = None
        if summary.get('shield_ran'):
            sh_dur = summary.get('shield_duration_hours') or 24
            sh_err = str(summary.get('shield_error_detail') or '').strip()
            if summary.get('shield_insufficient_diamonds'):
                shield_alert_msg = (
                    f"🚨 [AltBot: {uid}] Shield Alert: insufficient diamonds to buy {sh_dur}h shield"
                    f"{f' ({sh_err})' if sh_err else ''}"
                )
            elif summary.get('shield_no_usable'):
                shield_alert_msg = (
                    f"⚠️ [AltBot: {uid}] Shield Alert: no usable shield available"
                    f"{f' ({sh_err})' if sh_err else ''}"
                )
            elif (
                summary.get('shield_status') == 'activated'
                and summary.get('shield_bought_with_diamonds')
            ):
                cost = summary.get('shield_diamond_cost')
                cost_str = f", cost: {cost}" if cost is not None else ''
                ow_str = ', overwrote existing' if summary.get('shield_overwrote') else ''
                shield_alert_msg = (
                    f"💎🛡️ [AltBot: {uid}] Shield purchased with diamonds and activated "
                    f"({sh_dur}h{cost_str}{ow_str})."
                )
        if shield_alert_msg:
            try:
                if report_fn is not None:
                    report_fn(shield_alert_msg)
                else:
                    send_telegram_report(shield_alert_msg, cfg=cfg, user_id=uid)
            except Exception as e:
                print(f"[-] [alt] Shield alert delivery failed: {e}")
        if summary.get('outcome') == 'error' and error_screenshot is not None:
            err_detail = str(summary.get('error_msg') or 'Unknown error').strip()
            photo_caption = f"[AltBot: {uid}] Error screenshot: {err_detail}"
            try:
                if photo_report_fn is not None:
                    photo_report_fn(error_screenshot, photo_caption)
                else:
                    send_telegram_photo(
                        error_screenshot,
                        caption=photo_caption,
                        cfg=cfg,
                        user_id=uid,
                    )
            except Exception as e:
                print(f"[-] [alt] Error screenshot delivery failed: {e}")

    return cycle_ok


def run_loop(
    driver=None,
    cfg=config,
    activity_logger=None,
    stop_event: Optional[threading.Event] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    cycle_fn: Callable = run_cycle,
    max_cycles: Optional[int] = None,
    entries: Optional[List[Tuple[dict, object, object]]] = None,
    clock_fn: Callable[[], float] = time.monotonic,
    force_share_first_cycle: bool = False,
    join_alliance_first_cycle: str = '',
    force_activate_shield_first_cycle: bool = False,
    shield_priority_first_cycle=None,
    run_vs_records_first_cycle: str = '',
    vs_target_day_first_cycle: Optional[str] = None,
    vs_test_first_cycle: bool = False,
    run_dsb_records_first_cycle: str = '',
    dsb_test_first_cycle: bool = False,
    dsb_teams_first_cycle: Optional[str] = None,
    supervised: Optional[bool] = None,
    now_epoch_fn: Callable[[], float] = time.time,
) -> int:
    """Run cycles forever per dynamic/interval delay; exits 44 with .next_run when supervised."""
    stop_ev = stop_event or threading.Event()
    if entries is None:
        alt_accounts = get_alt_accounts(cfg)
        acc = alt_accounts[0] if alt_accounts else resolve_alt_account(None, cfg)
        entries = [(acc, driver, activity_logger)]

    if not entries:
        return 0

    is_supervised = (
        bool(supervised)
        if supervised is not None
        else (os.environ.get('BOT_SUPERVISED') == '1')
    )
    paths = resolve_alt_paths(cfg)
    pruned_n, kept_runs = prune_expired_schedule_file(
        paths['next_run_path'],
        now_epoch_fn=now_epoch_fn,
    )
    if pruned_n > 0:
        print(
            f"[*] [alt] Pruned {pruned_n} expired schedule slot(s) from .next_run on startup "
            f"({len(kept_runs)} future slot(s) kept)."
        )

    try:
        csig = inspect.signature(cycle_fn)
        accepts_force_share = (
            'force_share_location' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_join_alliance = (
            'join_alliance' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_force_shield = (
            'force_activate_shield' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_shield_priority = (
            'shield_priority' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_schedule_out = (
            'schedule_out' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_vs_slot = (
            'run_vs_records_slot' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_vs_target_day = (
            'vs_target_day' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_vs_test = (
            'vs_test' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_dsb_slot = (
            'run_dsb_records_slot' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_dsb_test = (
            'dsb_test' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_dsb_teams = (
            'run_dsb_teams' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_supervisor_stop_path = (
            'supervisor_stop_path' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
        accepts_supervisor_busy_path = (
            'supervisor_busy_path' in csig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in csig.parameters.values())
        )
    except (TypeError, ValueError):
        accepts_force_share = False
        accepts_join_alliance = False
        accepts_force_shield = False
        accepts_shield_priority = False
        accepts_schedule_out = False
        accepts_vs_slot = False
        accepts_vs_target_day = False
        accepts_vs_test = False
        accepts_dsb_slot = False
        accepts_dsb_test = False
        accepts_dsb_teams = False
        accepts_supervisor_stop_path = False
        accepts_supervisor_busy_path = False

    next_due = [0.0 for _ in entries]
    shared_once = [False for _ in entries]
    joined_once = [False for _ in entries]
    shield_once = [False for _ in entries]
    vs_slot_once = [False for _ in entries]
    dsb_slot_once = [False for _ in entries]
    cycles = 0
    virtual_elapsed = 0.0
    last_cleanup_epoch = float(now_epoch_fn())

    try:
        sup_stop_path = paths.get('supervisor_stop_path')
        while not stop_ev.is_set():
            if sleep_fn is None and sup_stop_path and os.path.isfile(sup_stop_path):
                stop_ev.set()
                break
            if not is_supervised:
                cur_ep = float(now_epoch_fn())
                if cur_ep - last_cleanup_epoch >= 86400.0:
                    _cleanup_alt_storage(paths, now=cur_ep)
                    last_cleanup_epoch = cur_ep
            now = clock_fn() + virtual_elapsed
            ran_any = False
            cycle_new_run_timestamps: List[float] = []
            cycle_new_entries: List[dict] = []
            cycle_scanned_flags: List[bool] = []
            cycle_had_error = False
            cycle_error_msgs: List[str] = []
            for idx, (acc, drv, act_log) in enumerate(entries):
                if stop_ev.is_set():
                    break
                if now < next_due[idx] and cycles > 0:
                    continue
                cycles += 1
                ran_any = True
                should_force_share = bool(force_share_first_cycle and not shared_once[idx])
                shared_once[idx] = True
                target_alliance = (
                    str(join_alliance_first_cycle or '').strip()
                    if not joined_once[idx]
                    else ''
                )
                joined_once[idx] = True
                should_force_shield = bool(
                    force_activate_shield_first_cycle and not shield_once[idx]
                )
                shield_once[idx] = True
                target_vs_slot = (
                    str(run_vs_records_first_cycle or '').strip()
                    if not vs_slot_once[idx]
                    else ''
                )
                target_vs_day = (
                    str(vs_target_day_first_cycle or '').strip() or None
                    if not vs_slot_once[idx]
                    else None
                )
                target_vs_test = bool(vs_test_first_cycle and not vs_slot_once[idx])
                vs_slot_once[idx] = True
                target_dsb_slot = (
                    str(run_dsb_records_first_cycle or '').strip()
                    if not dsb_slot_once[idx]
                    else ''
                )
                target_dsb_test = bool(dsb_test_first_cycle and not dsb_slot_once[idx])
                target_dsb_teams = (
                    str(dsb_teams_first_cycle or '').strip() or None
                    if not dsb_slot_once[idx]
                    else None
                )
                dsb_slot_once[idx] = True
                extra_kwargs = {}
                if accepts_force_share:
                    extra_kwargs['force_share_location'] = should_force_share
                if accepts_join_alliance and target_alliance:
                    extra_kwargs['join_alliance'] = target_alliance
                if accepts_force_shield and should_force_shield:
                    extra_kwargs['force_activate_shield'] = True
                    if accepts_shield_priority and shield_priority_first_cycle:
                        extra_kwargs['shield_priority'] = shield_priority_first_cycle
                if accepts_vs_slot and target_vs_slot:
                    extra_kwargs['run_vs_records_slot'] = target_vs_slot
                if accepts_vs_target_day and target_vs_day:
                    extra_kwargs['vs_target_day'] = target_vs_day
                if accepts_vs_test and target_vs_test:
                    extra_kwargs['vs_test'] = True
                if accepts_dsb_slot and target_dsb_slot:
                    extra_kwargs['run_dsb_records_slot'] = target_dsb_slot
                if accepts_dsb_test and target_dsb_test:
                    extra_kwargs['dsb_test'] = True
                if accepts_dsb_teams and target_dsb_teams:
                    extra_kwargs['run_dsb_teams'] = target_dsb_teams
                if accepts_supervisor_stop_path and paths.get('supervisor_stop_path'):
                    extra_kwargs['supervisor_stop_path'] = paths['supervisor_stop_path']
                if accepts_supervisor_busy_path and paths.get('supervisor_busy_path'):
                    extra_kwargs['supervisor_busy_path'] = paths['supervisor_busy_path']
                cycle_schedule = {}
                if accepts_schedule_out:
                    extra_kwargs['schedule_out'] = cycle_schedule
                try:
                    cycle_fn(
                        driver=drv,
                        cfg=cfg,
                        account=acc,
                        activity_logger=act_log,
                        stop_event=stop_ev,
                        **extra_kwargs,
                    )
                except Exception as e:
                    cycle_had_error = True
                    cycle_error_msgs.append(str(e))
                    print(f"[-] [alt] Unhandled cycle wrapper error ({acc.get('user_id')}): {e}")
                    print(traceback.format_exc())
                    report_crash_screenshot(
                        cfg=cfg,
                        reason=f"Unhandled exception: {e}",
                        driver=drv,
                        account=acc,
                    )

                if cycle_schedule.get('outcome') == 'error':
                    cycle_had_error = True
                    err_m = str(cycle_schedule.get('error_msg') or '').strip()
                    if err_m:
                        cycle_error_msgs.append(err_m)

                interval_hours = float(acc.get('interval_hours', DEFAULT_ALT_INTERVAL_HOURS))
                raw_delays = cycle_schedule.get('scheduled_delays')
                if isinstance(raw_delays, list) and raw_delays:
                    per_squad_delays = [max(0.0, float(d)) for d in raw_delays if _is_finite_number(d)]
                else:
                    per_squad_delays = []
                if 'next_delay' in cycle_schedule and cycle_schedule['next_delay'] is not None:
                    cycle_delay = max(0.0, float(cycle_schedule['next_delay']))
                elif per_squad_delays:
                    cycle_delay = min(per_squad_delays)
                else:
                    cycle_delay = max(0.0, interval_hours * 3600.0)
                if not per_squad_delays:
                    per_squad_delays = [cycle_delay]
                now_ep = float(now_epoch_fn())
                sched_entries = cycle_schedule.get('scheduled_entries')
                if isinstance(sched_entries, list) and sched_entries:
                    cycle_new_entries.extend(sched_entries)
                else:
                    cycle_new_run_timestamps.extend(now_ep + d for d in per_squad_delays)
                    cycle_new_entries.extend(
                        {'ts': now_ep + d, 'reason': 'Gather', 'pin': False}
                        for d in per_squad_delays
                    )
                    loop_acc_eff = _shared_apply_alt_settings_to_account(
                        acc, settings_path=paths['settings_path']
                    )
                    vs_state_st = VSRecordsStateStore(paths['vs_state_path'])
                    cycle_new_entries.extend(
                        compute_next_vs_entries(
                            datetime.fromtimestamp(now_ep, tz=JST),
                            loop_acc_eff.get('vs_records'),
                            state_store=vs_state_st,
                        )
                    )
                    dsb_state_st = DSBRecordsStateStore(paths['dsb_state_path'])
                    cycle_new_entries.extend(
                        compute_next_dsb_entries(
                            datetime.fromtimestamp(now_ep, tz=JST),
                            loop_acc_eff.get('dsb_records'),
                            state_store=dsb_state_st,
                        )
                    )
                    shield_state_st = ShieldStateStore(paths['shield_state_path'])
                    cycle_new_entries.extend(
                        compute_next_shield_entries(
                            datetime.fromtimestamp(now_ep, tz=JST),
                            acc.get('auto_shield'),
                            state_store=shield_state_st,
                        )
                    )
                cycle_scanned_flags.append(
                    bool(cycle_schedule.get('replace_schedule', cycle_schedule.get('timers_scanned', False)))
                )
                next_due[idx] = (clock_fn() + virtual_elapsed) + cycle_delay

                if not is_supervised and max_cycles is not None and cycles >= max_cycles:
                    return 0

            if stop_ev.is_set():
                break

            now_after = clock_fn() + virtual_elapsed
            wait_seconds = max(0.0, min(next_due) - now_after)

            if is_supervised:
                now_ep = float(now_epoch_fn())
                if not cycle_new_run_timestamps and not cycle_new_entries:
                    cycle_new_run_timestamps = [now_ep + wait_seconds]
                merge_minutes_vals = [
                    float(acc.get('schedule_merge_minutes', SCHEDULE_MERGE_GAP_SECONDS / 60.0))
                    for acc, _, _ in entries
                    if _is_finite_number(acc.get('schedule_merge_minutes', SCHEDULE_MERGE_GAP_SECONDS / 60.0))
                ]
                merge_gap_s = (
                    max(0.0, min(merge_minutes_vals) * 60.0)
                    if merge_minutes_vals
                    else SCHEDULE_MERGE_GAP_SECONDS
                )
                replace_stale = bool(cycle_scanned_flags) and all(cycle_scanned_flags)
                merged_runs, persisted_entries = _update_schedule_file_with_entries(
                    paths['next_run_path'],
                    cycle_new_run_timestamps,
                    now_epoch_fn=lambda: now_ep,
                    merge_gap_seconds=merge_gap_s,
                    replace_existing=replace_stale,
                    new_entries=cycle_new_entries,
                )
                chosen_run_at = (
                    select_next_run_timestamp(
                        persisted_entries if persisted_entries else merged_runs,
                        merge_gap_seconds=merge_gap_s,
                    )
                    or merged_runs[0]
                )
                effective_wait = max(0.0, chosen_run_at - now_ep)
                queue_fmt = ', '.join(
                    datetime.fromtimestamp(ts).strftime('%H:%M:%S')
                    for ts in merged_runs
                )
                if cycle_had_error:
                    err_summary = '; '.join(cycle_error_msgs) if cycle_error_msgs else 'cycle error'
                    print(
                        f"[*] [alt] Supervised error exit ({err_summary}): signaling supervisor "
                        f"for one-time retry via exit {EXIT_ALT_ERROR_RETRY} "
                        f"(fallback next run in {format_duration_human(effective_wait)}, "
                        f"queue ({len(merged_runs)}): [{queue_fmt}])."
                    )
                    return EXIT_ALT_ERROR_RETRY
                print(
                    f"[*] [alt] Supervised reschedule: next run in "
                    f"{format_duration_human(effective_wait)} ({effective_wait:.0f}s) "
                    f"via exit {EXIT_ALT_RESCHEDULE} | queue ({len(merged_runs)}): [{queue_fmt}]."
                )
                return EXIT_ALT_RESCHEDULE

            if max_cycles is not None and cycles >= max_cycles:
                break

            if ran_any or wait_seconds > 0:
                print(
                    f"[*] [alt] Sleeping {wait_seconds / 3600.0:g}h ({wait_seconds:.0f}s) "
                    'until next cycle...'
                )
            sleep_done_ev = threading.Event()
            sleep_watch_thread = None
            if sleep_fn is None and sup_stop_path and wait_seconds > 0:
                def _watch_sleep_sup_stop():
                    while not sleep_done_ev.is_set() and not stop_ev.is_set():
                        try:
                            if os.path.isfile(sup_stop_path):
                                stop_ev.set()
                                break
                        except Exception:
                            pass
                        sleep_done_ev.wait(0.2)
                sleep_watch_thread = threading.Thread(
                    target=_watch_sleep_sup_stop,
                    name='alt_sleep_sup_stop',
                    daemon=True,
                )
                sleep_watch_thread.start()
            try:
                interrupted = _interruptible_sleep(wait_seconds, stop_ev, sleep_fn=sleep_fn)
            finally:
                sleep_done_ev.set()
                if sleep_watch_thread is not None:
                    try:
                        sleep_watch_thread.join(timeout=1.0)
                    except Exception:
                        pass
            if interrupted:
                break
            if sleep_fn is not None and clock_fn is time.monotonic:
                virtual_elapsed += wait_seconds
    except KeyboardInterrupt:
        print('\n[*] [alt] KeyboardInterrupt received — exiting cleanly...')
        stop_ev.set()

    return 0


def _install_signal_handlers(stop_event: threading.Event):
    """Install SIGINT/SIGTERM handlers when running on the main thread."""
    if threading.current_thread() is not threading.main_thread():
        return []
    previous = []

    def _handle_signal(signum, _frame):
        print(f"\n[*] [alt] Signal {signum} received — stopping cleanly...")
        stop_event.set()

    for sig_name in ('SIGINT', 'SIGTERM'):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            old = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
            previous.append((sig, old))
        except Exception:
            pass
    return previous


def _restore_signal_handlers(previous):
    for sig, old in previous:
        try:
            signal.signal(sig, old)
        except Exception:
            pass


def _cleanup_alt_storage(
    paths: dict,
    max_age_days: float = CAPTURE_RETENTION_DAYS,
    now: Optional[float] = None,
) -> None:
    """Prune alt-only captures, dumps, activity.db rows, VS screenshots, and VS state."""
    dump_dir = paths.get('dump_dir') or paths.get('alt_dump_dir')
    capture_dir = paths.get('capture_dir') or paths.get('alt_capture_dir')
    log_db = paths.get('log_db') or paths.get('alt_log_db')
    vs_dir = paths.get('vs_output_dir') or (
        os.path.join(paths['base_dir'], 'vs_records') if paths.get('base_dir') else ''
    )
    vs_state_path = paths.get('vs_state_path') or paths.get('vs_records_state_path')

    try:
        cleanup_old_files(
            directories=tuple(d for d in (dump_dir, capture_dir) if d),
            max_age_days=max_age_days,
            now=now,
        )
    except Exception as e:
        print(f"[-] [alt] Capture/dump cleanup error: {e}")

    try:
        if log_db:
            prune_activity_db(db_path=log_db, max_age_days=max_age_days, now=now)
    except Exception as e:
        print(f"[-] [alt] Activity DB cleanup error: {e}")

    try:
        if vs_dir:
            cleanup_old_vs_records(vs_records_dir=vs_dir, max_age_days=max_age_days, now=now)
    except Exception as e:
        print(f"[-] [alt] VS Records cleanup error: {e}")

    try:
        if vs_state_path:
            now_jst = datetime.fromtimestamp(float(now), tz=JST) if now is not None else None
            VSRecordsStateStore(vs_state_path).prune_old_slots(
                max_age_days=max_age_days,
                now_jst=now_jst,
            )
    except Exception as e:
        print(f"[-] [alt] VS state prune error: {e}")

    shield_state_path = paths.get('shield_state_path')
    try:
        if shield_state_path:
            now_jst = datetime.fromtimestamp(float(now), tz=JST) if now is not None else None
            ShieldStateStore(shield_state_path).prune_old_slots(
                max_age_days=max_age_days,
                now_jst=now_jst,
            )
    except Exception as e:
        print(f"[-] [alt] Shield state prune error: {e}")

    dsb_dir = paths.get('dsb_output_dir') or (
        os.path.join(paths['base_dir'], 'dsb_records') if paths.get('base_dir') else ''
    )
    dsb_state_path = paths.get('dsb_state_path')
    try:
        if dsb_dir:
            cleanup_old_dsb_records(dsb_records_dir=dsb_dir, max_age_days=max_age_days, now=now)
    except Exception as e:
        print(f"[-] [alt] DSB Records cleanup error: {e}")

    try:
        if dsb_state_path:
            now_jst = datetime.fromtimestamp(float(now), tz=JST) if now is not None else None
            DSBRecordsStateStore(dsb_state_path).prune_old_slots(
                max_age_days=max_age_days,
                now_jst=now_jst,
            )
    except Exception as e:
        print(f"[-] [alt] DSB state prune error: {e}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Last War: Survival Alt Bot Loop')
    parser.add_argument(
        '--share-location',
        action='store_true',
        help='Force sharing base location in private chat on the first cycle.',
    )
    parser.add_argument(
        '--join-alliance',
        default='',
        help='Open alliance menu and apply to the specified alliance (e.g. DGET) on the first cycle.',
    )
    parser.add_argument(
        '--activate-shield',
        action='store_true',
        default=False,
        help='Force activating the configured base shield on the first cycle.',
    )
    parser.add_argument(
        '--shield-priority',
        default='',
        help='Optional comma-separated shield duration priority in hours for the first cycle (e.g. 12,8,24).',
    )
    parser.add_argument(
        '--run-vs-records',
        nargs='?',
        const='auto',
        default='',
        help='Run VS Records capture & chat upload on the first cycle (optional slot: auto, daily, sat_weekly, sun_close, contribute).',
    )
    parser.add_argument(
        '--vs-target-day',
        choices=['current_day', 'previous_day'],
        default=None,
        help='Override target day mode for forced VS Records run (current_day or previous_day).',
    )
    parser.add_argument(
        '--vs-test',
        action='store_true',
        default=False,
        help='Mark forced VS Records run as a test (isolated test: slot key and [TEST] logs).',
    )
    parser.add_argument(
        '--run-dsb-records',
        nargs='?',
        const='auto',
        default='',
        help='Run DSB Records capture & OCR on the first cycle (optional slot: auto, signup, members, fri_results, sat_results).',
    )
    parser.add_argument(
        '--dsb-test',
        action='store_true',
        default=False,
        help='Mark forced DSB Records run as a test (week_*_test dir and isolated test: slot key).',
    )
    parser.add_argument(
        '--dsb-teams',
        default='',
        help='Optional comma-separated DSB teams override (e.g. A, B, or A,B).',
    )
    parser.add_argument(
        '--crash-report',
        default='',
        help='Capture crash screenshot, close game app, send Telegram crash alert, and exit 0.',
    )
    return parser.parse_args(argv)


def main(
    argv=None,
    cfg=config,
    driver_builder=build_alt_driver,
    stop_event: Optional[threading.Event] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    max_cycles: Optional[int] = None,
) -> int:
    """Entry point for alt_main.py. Returns 0 on clean stop (or no alt accounts), 1 on fatal init failure."""
    args = parse_args([] if argv is None else argv)
    alt_accounts = get_alt_accounts(cfg)
    if not alt_accounts:
        print("[*] [alt] No accounts with mode='alt' found in config.ACCOUNTS — exiting cleanly.")
        return 0

    paths = resolve_alt_paths(cfg)
    os.makedirs(paths['log_dir'], exist_ok=True)
    os.makedirs(paths['dump_dir'], exist_ok=True)
    os.makedirs(paths['capture_dir'], exist_ok=True)

    setup_file_logging(log_dir=paths['log_dir'], filename=paths['log_filename'])
    if str(getattr(args, 'crash_report', '') or '').strip():
        reason = str(args.crash_report).strip()
        print(f"[!] [alt] Crash report mode triggered ({reason}) — capturing screenshot & notifying...")
        report_crash_screenshot(
            cfg=cfg,
            reason=reason,
            driver_builder=driver_builder,
        )
        return 0
    _cleanup_alt_storage(paths)

    print('==========================================')
    print('     Last War: Survival Alt Bot Loop      ')
    print('==========================================')

    entries = []
    for acc in alt_accounts:
        uid = acc['user_id']
        drv = None
        act_log = None
        try:
            drv = driver_builder(acc, cfg)
            print(
                f"[*] [alt] {uid}: initialized {type(drv).__name__} "
                f"(index={acc.get('simulator_index')}, device={getattr(drv, 'device_id', '')})"
            )
            act_log = ActivityLogger(db_path=paths['log_db'], user_id=uid)
            entries.append((acc, drv, act_log))
        except Exception as e:
            print(f"[-] [alt] Failed to initialize alt bot ({uid}): {e}")
            print(traceback.format_exc())
            if act_log is not None:
                try:
                    act_log.close()
                except Exception:
                    pass
            if drv is not None and hasattr(drv, 'close'):
                try:
                    drv.close()
                except Exception:
                    pass

    if not entries:
        return 1

    stop_ev = stop_event or threading.Event()
    prev_handlers = _install_signal_handlers(stop_ev)
    try:
        return run_loop(
            cfg=cfg,
            entries=entries,
            stop_event=stop_ev,
            sleep_fn=sleep_fn,
            max_cycles=max_cycles,
            force_share_first_cycle=bool(args.share_location),
            join_alliance_first_cycle=str(args.join_alliance or '').strip(),
            force_activate_shield_first_cycle=bool(getattr(args, 'activate_shield', False)),
            shield_priority_first_cycle=str(getattr(args, 'shield_priority', '') or '').strip() or None,
            run_vs_records_first_cycle=str(getattr(args, 'run_vs_records', '') or '').strip(),
            vs_target_day_first_cycle=getattr(args, 'vs_target_day', None),
            vs_test_first_cycle=bool(getattr(args, 'vs_test', False)),
            run_dsb_records_first_cycle=str(getattr(args, 'run_dsb_records', '') or '').strip(),
            dsb_test_first_cycle=bool(getattr(args, 'dsb_test', False)),
            dsb_teams_first_cycle=str(getattr(args, 'dsb_teams', '') or '').strip() or None,
        )
    finally:
        _restore_signal_handlers(prev_handlers)
        for _acc, drv, act_log in entries:
            if act_log is not None:
                try:
                    act_log.close()
                except Exception as e:
                    print(f"[-] [alt] Logger close error: {e}")
            if drv is not None and hasattr(drv, 'close'):
                try:
                    drv.close()
                except Exception as e:
                    print(f"[-] [alt] Driver close error: {e}")


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]) or 0)
