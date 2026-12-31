# -*- coding: utf-8 -*-
"""Headless local IPC bridge for main.py (Wave 6A).

Runs inside ``main.py`` when supervised alongside ``tg_gateway.py``:
  - Hosts a multi-threaded authenticated ``LocalIPCServer`` on ``BOT_MAIN_IPC_PORT``
    so fast control commands (``/kill``, ``/pause``, ``/stop``) execute immediately
    even while slow driver/OCR RPCs are in flight.
  - Preserves ``_screenshot_guard()`` / ``is_capturing_screenshot()`` so ``main.py``'s
    supervisor-watcher keeps writing ``logs/.supervisor_busy = {"phase": "screenshot"}``.
  - Encodes all OpenCV images to JPEG bytes locally inside ``main.py`` before sending
    over loopback IPC so ``tg_gateway.py`` remains 100% free of ``cv2``/``numpy``.
  - Pushes outbound engine notifications (``event.text``, ``event.capture``,
    ``event.image``) asynchronously via a bounded daemon worker queue to
    ``tg_gateway.py``'s ``BOT_TG_IPC_PORT``.
"""
import base64
from contextlib import contextmanager
import queue
import threading
from typing import Any, Dict, Optional

import cv2

from core.engine import TASK_MAP
from core.ipc import LocalIPCClient, LocalIPCServer
from core.logger import CAPTURE_DIR, save_capture
from tasks.daily_tasks import get_rally_ds_name
from vision.annotate import annotate_coordinates

EXIT_REBOOT = 42
EXIT_REBOOT_START = 43
EXIT_REBOOT_MAIN_ONLY = 46
EXIT_REBOOT_MAIN_ONLY_START = 47


def _encode_jpeg(img, quality: int = 80) -> Optional[bytes]:
    if img is None or getattr(img, 'size', 0) == 0:
        return None
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return None
    return buf.tobytes()


class MainIPCBridge:
    """Headless IPC server + outbound event pusher for ``main.py``."""

    def __init__(
        self,
        engines: Dict[str, Any],
        driver_map: Optional[Dict[str, Any]] = None,
        *,
        ipc_token: str,
        main_port: int,
        tg_port: Optional[int] = None,
        auto_start: bool = False,
        capture_dir: str = CAPTURE_DIR,
    ) -> None:
        if not isinstance(engines, dict):
            uid = getattr(engines, 'user_id', None) or 'default'
            self.engines = {uid: engines}
            self.driver_map = {uid: driver_map} if driver_map is not None else {}
        else:
            self.engines = engines
            self.driver_map = driver_map or {}
        self._auto_start = bool(auto_start)
        self._capture_dir = capture_dir
        self.exit_code: int = 0
        self._stop_event = threading.Event()
        self._screenshot_lock = threading.Lock()
        self._active_screenshots = 0

        self._tg_client: Optional[LocalIPCClient] = (
            LocalIPCClient(port=tg_port, token=ipc_token, default_timeout=10.0)
            if tg_port
            else None
        )
        self._event_queue: 'queue.Queue[Optional[tuple]]' = queue.Queue(maxsize=512)
        self._event_thread: Optional[threading.Thread] = None

        self._server = LocalIPCServer(
            token=ipc_token,
            handlers=self._build_handlers(),
            port=main_port,
            socket_timeout=60.0,
        )

    @property
    def port(self) -> int:
        return self._server.port

    # ---- screenshot busy guard (mirrors TelegramController contract) ----

    @contextmanager
    def _screenshot_guard(self):
        with self._screenshot_lock:
            self._active_screenshots += 1
        try:
            yield
        finally:
            with self._screenshot_lock:
                self._active_screenshots = max(0, self._active_screenshots - 1)

    def is_capturing_screenshot(self) -> bool:
        with self._screenshot_lock:
            return self._active_screenshots > 0

    def request_stop(self) -> None:
        """Thread-safe stop request (called by supervisor-watcher on .supervisor_stop)."""
        self._stop_event.set()

    def request_reboot(self, auto_start: bool = False, main_only: bool = False) -> None:
        if main_only:
            self.exit_code = EXIT_REBOOT_MAIN_ONLY_START if auto_start else EXIT_REBOOT_MAIN_ONLY
        else:
            self.exit_code = EXIT_REBOOT_START if auto_start else EXIT_REBOOT
        self._stop_event.set()

    # ---- lifecycle ----

    def start_background(self) -> int:
        """Start IPC server and outbound event worker without blocking."""
        bound_port = self._server.start()
        if self._tg_client is not None and self._event_thread is None:
            t = threading.Thread(
                target=self._event_worker,
                name='main-ipc-events',
                daemon=True,
            )
            t.start()
            self._event_thread = t
        return bound_port

    def stop_background(self) -> None:
        self._stop_event.set()
        self._server.stop(timeout=2.0)
        if self._event_thread is not None:
            try:
                self._event_queue.put_nowait(None)
            except queue.Full:
                pass
            self._event_thread.join(timeout=1.5)
            self._event_thread = None

    def run(self) -> int:
        """Start IPC server, auto-start engines if requested, and wait until stop/reboot."""
        bound_port = self.start_background()
        print(f'[*] Main IPC bridge listening on 127.0.0.1:{bound_port} (headless gateway mode).')
        try:
            if self._auto_start:
                for uid, eng in self.engines.items():
                    try:
                        eng.start_loop()
                    except Exception as exc:
                        print(f'[-] Auto-start failed for {uid!r}: {exc}')
            while not self._stop_event.is_set():
                self._stop_event.wait(0.25)
        except KeyboardInterrupt:
            print('\n[*] KeyboardInterrupt received — stopping Main IPC bridge...')
        finally:
            self.stop_background()
            for eng in self.engines.values():
                eng.exit_event.set()
        return self.exit_code

    # ---- outbound event pushing (engine thread -> tg_gateway) ----

    def _enqueue_event(self, method: str, payload: Dict[str, Any]) -> bool:
        if self._tg_client is None:
            return False
        try:
            self._event_queue.put_nowait((method, payload))
            return True
        except queue.Full:
            print(f'[!] Main IPC event queue full — dropping {method}')
            return False

    def _event_worker(self) -> None:
        client = self._tg_client
        if client is None:
            return
        while True:
            item = self._event_queue.get()
            if item is None:
                return
            method, payload = item
            try:
                ok = client.notify(method, payload, timeout=8.0)
                if not ok:
                    print(f'[TG-IPC] Gateway unreachable for {method} (user={payload.get("user_id", "")})')
            except Exception as exc:
                print(f'[-] Main IPC event push error ({method}): {exc}')

    def send_message(self, text: str, user_id: str = '') -> bool:
        return self._enqueue_event(
            'event.text',
            {
                'user_id': str(user_id or ''),
                'text': str(text),
                'multi_engine': len(self.engines) > 1,
            },
        )

    def send_capture(self, user_id: str, capture_name: str, name: str = '') -> bool:
        return self._enqueue_event(
            'event.capture',
            {
                'user_id': str(user_id or ''),
                'capture_name': str(capture_name or ''),
                'name': str(name or ''),
                'multi_engine': len(self.engines) > 1,
            },
        )

    def send_image(self, user_id: str, img, name: str = '') -> bool:
        if img is None or getattr(img, 'size', 0) == 0:
            return False
        img_bytes = _encode_jpeg(img, quality=80)
        if img_bytes is None:
            return False
        return self._enqueue_event(
            'event.image',
            {
                'user_id': str(user_id or ''),
                'name': str(name or ''),
                'jpeg_b64': base64.b64encode(img_bytes).decode('ascii'),
                'multi_engine': len(self.engines) > 1,
            },
        )

    # ---- RPC helper lookups ----

    def _require_engine(self, params: Dict[str, Any]):
        uid = params.get('uid')
        if not uid or uid not in self.engines:
            raise KeyError(f'Unknown engine uid: {uid!r}')
        return uid, self.engines[uid]

    def _require_driver(self, params: Dict[str, Any]):
        uid = params.get('uid')
        drv = self.driver_map.get(uid) if uid else None
        if drv is None:
            raise KeyError(f'No driver configured for uid: {uid!r}')
        return uid, drv

    # ---- RPC handlers ----

    def _build_handlers(self) -> Dict[str, Any]:
        return {
            'health': self._rpc_health,
            'engine.control': self._rpc_engine_control,
            'engine.run': self._rpc_engine_run,
            'engine.status': self._rpc_engine_status,
            'engine.report': self._rpc_engine_report,
            'engine.stats': self._rpc_engine_stats,
            'engine.reset_stats': self._rpc_engine_reset_stats,
            'engine.tasks': self._rpc_engine_tasks,
            'engine.enable': self._rpc_engine_enable,
            'engine.disable': self._rpc_engine_disable,
            'engine.squads': self._rpc_engine_squads,
            'engine.set_rally_squads': self._rpc_set_rally_squads,
            'engine.set_daily_de': self._rpc_set_daily_de,
            'engine.set_rally_ds_name': self._rpc_set_rally_ds_name,
            'engine.set_daily_ds': self._rpc_set_daily_ds,
            'engine.set_daily_dw': self._rpc_set_daily_dw,
            'engine.get_rally_status': self._rpc_get_rally_status,
            'engine.set_rally_pref': self._rpc_set_rally_pref,
            'engine.set_zb_any': self._rpc_set_zb_any,
            'engine.get_zb_leads': self._rpc_get_zb_leads,
            'engine.set_zb_lead': self._rpc_set_zb_lead,
            'engine.set_zb_whitelist': self._rpc_set_zb_whitelist,
            'engine.set_dig': self._rpc_set_dig,
            'engine.set_interval': self._rpc_set_interval,
            'engine.recover': self._rpc_recover,
            'engine.set_alliance_gather': self._rpc_set_alliance_gather,
            'engine.set_gather': self._rpc_set_gather,
            'driver.screenshot': self._rpc_driver_screenshot,
            'driver.capture': self._rpc_driver_capture,
            'driver.ocr': self._rpc_driver_ocr,
            'driver.tap': self._rpc_driver_tap,
            'driver.swipe': self._rpc_driver_swipe,
            'driver.back': self._rpc_driver_back,
            'main.reboot': self._rpc_main_reboot,
        }

    def _rpc_health(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'ok': True,
            'uids': list(self.engines.keys()),
            'statuses': {uid: eng.status for uid, eng in self.engines.items()},
            'drivers': [uid for uid, drv in self.driver_map.items() if drv is not None],
            'task_names': list(TASK_MAP.keys()),
            'ds_default_name': get_rally_ds_name(),
        }

    def _rpc_engine_control(self, params: Dict[str, Any]) -> Dict[str, Any]:
        uid, eng = self._require_engine(params)
        action = str(params.get('action') or '').strip().lower()
        if action == 'start':
            eng.start_loop()
        elif action == 'stop':
            eng.stop_loop()
        elif action == 'pause':
            eng.pause()
        elif action == 'resume':
            eng.resume()
        elif action == 'kill':
            eng.kill_task()
        else:
            raise ValueError(f'Unknown control action: {action!r}')
        return {'ok': True, 'uid': uid, 'status': eng.status}

    def _rpc_engine_run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        uid, eng = self._require_engine(params)
        task = str(params.get('task') or '').strip().lower()
        use_queue = bool(params.get('queue', False))
        kwargs = dict(params.get('kwargs') or {})
        fn = eng.queue_task if (use_queue and hasattr(eng, 'queue_task')) else eng.run_task
        if kwargs:
            try:
                fn(task, **kwargs)
            except TypeError:
                fn(task)
        else:
            fn(task)
        return {
            'ok': True,
            'uid': uid,
            'has_notifier': bool(getattr(eng, '_notifier', None)),
        }

    def _rpc_engine_status(self, params: Dict[str, Any]) -> Dict[str, Any]:
        uid, eng = self._require_engine(params)
        text = f'📊 Engine: {eng.status}\n{eng.stats.format_stats()}\n{eng.format_settings()}'
        include_ss = bool(params.get('include_screenshot', True))
        drv = self.driver_map.get(uid)
        if not include_ss or drv is None:
            return {'text': text, 'has_driver': drv is not None, 'screenshot_ok': False, 'jpeg_b64': None}
        with self._screenshot_guard():
            img = drv.screenshot()
            img_bytes = _encode_jpeg(img, quality=80) if img is not None else None
        return {
            'text': text,
            'has_driver': True,
            'screenshot_ok': img_bytes is not None,
            'jpeg_b64': base64.b64encode(img_bytes).decode('ascii') if img_bytes is not None else None,
        }

    def _rpc_engine_report(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        return {'text': f'📊 Engine: {eng.status}\n{eng.stats.format_stats()}\n{eng.format_settings()}'}

    def _rpc_engine_stats(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        return {'text': eng.stats.format_stats()}

    def _rpc_engine_reset_stats(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        today_only = bool(params.get('today_only', False))
        if today_only:
            try:
                eng.reset_stats(today_only=True)
            except TypeError:
                eng.reset_stats()
            return {'text': '✅ Today stats reset (11:00–10:59).'}
        eng.reset_stats()
        return {'text': '✅ Stats reset (today & total).'}

    def _rpc_engine_tasks(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        return {'text': eng.format_tasks()}

    def _rpc_engine_enable(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        eng.enable_task(str(params.get('task') or '').strip().lower())
        return {'ok': True, 'has_notifier': bool(getattr(eng, '_notifier', None))}

    def _rpc_engine_disable(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        eng.disable_task(str(params.get('task') or '').strip().lower())
        return {'ok': True, 'has_notifier': bool(getattr(eng, '_notifier', None))}

    def _rpc_engine_squads(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        with self._screenshot_guard():
            try:
                text = eng.format_squads(refresh=True)
            except TypeError:
                text = eng.format_squads()
            preview = eng.build_squad_preview()
            img_bytes = _encode_jpeg(preview, quality=85) if preview is not None else None
        return {
            'text': text,
            'jpeg_b64': base64.b64encode(img_bytes).decode('ascii') if img_bytes is not None else None,
        }

    def _rpc_set_rally_squads(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        code = str(params['rally_code'])
        squads = list(params['squads'])
        ok = eng.set_rally_squads(code, squads)
        ds_label = getattr(eng, 'rally_ds_name', None) or get_rally_ds_name()
        return {
            'ok': ok is not False,
            'has_notifier': bool(getattr(eng, '_notifier', None)),
            'ds_label': ds_label,
        }

    def _rpc_set_daily_de(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        ok = eng.set_daily_de(enabled=bool(params['enabled']), target=params.get('target'))
        return {'ok': ok is not False, 'has_notifier': bool(getattr(eng, '_notifier', None))}

    def _rpc_set_rally_ds_name(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        default_name = getattr(eng, '_account_ds_name_default', None) or get_rally_ds_name()
        cur_name = getattr(eng, 'rally_ds_name', None) or default_name
        if params.get('query_only'):
            return {'cur_name': cur_name, 'default_name': default_name}
        target_name = params.get('name')
        ok = eng.set_rally_ds_name(target_name)
        return {
            'ok': ok is not False,
            'has_notifier': bool(getattr(eng, '_notifier', None)),
            'cur_name': getattr(eng, 'rally_ds_name', None) or default_name,
            'default_name': default_name,
        }

    def _rpc_set_daily_ds(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        ok = eng.set_daily_ds(int(params['target']))
        return {'ok': ok is not False, 'has_notifier': bool(getattr(eng, '_notifier', None))}

    def _rpc_set_daily_dw(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        eng.set_daily_dw(bool(params['enabled']))
        return {'ok': True, 'has_notifier': bool(getattr(eng, '_notifier', None))}

    def _rpc_get_rally_status(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        kind = str(params.get('kind') or '').upper()
        ds_label = getattr(eng, 'rally_ds_name', None) or get_rally_ds_name()
        text = None
        if kind == 'DE' and hasattr(eng, 'format_de_status'):
            text = eng.format_de_status()
        elif kind == 'DS' and hasattr(eng, 'format_ds_status'):
            text = eng.format_ds_status()
        elif kind == 'DW' and hasattr(eng, 'format_dw_status'):
            text = eng.format_dw_status()
        return {'text': text, 'ds_label': ds_label}

    def _rpc_set_rally_pref(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        kind = str(params['kind']).upper()
        enabled = bool(params['enabled'])
        min_lv = params.get('min_lv')
        max_lv = int(params['max_lv'])
        if kind == 'DE':
            setter = eng.set_DE_preference
        elif kind == 'DS':
            setter = eng.set_DS_preference
        elif kind == 'DW':
            setter = eng.set_DW_preference
        elif kind == 'ZB':
            setter = eng.set_ZB_preference
        else:
            raise ValueError(f'Unknown rally kind: {kind!r}')
        if min_lv is not None and kind != 'ZB':
            try:
                res = setter(enabled, int(min_lv), max_lv)
            except TypeError:
                res = setter(enabled, max_lv)
        else:
            res = setter(enabled, max_lv)
        ds_label = getattr(eng, 'rally_ds_name', None) or get_rally_ds_name()
        return {
            'ok': res is not False,
            'has_notifier': bool(getattr(eng, '_notifier', None)),
            'ds_label': ds_label,
        }

    def _rpc_set_zb_any(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        ok = eng.set_ZB_any_squad_level(int(params['level']))
        return {'ok': ok is not False, 'has_notifier': bool(getattr(eng, '_notifier', None))}

    def _rpc_get_zb_leads(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        text = eng.format_zb_lead_levels() if hasattr(eng, 'format_zb_lead_levels') else None
        return {'text': text}

    def _rpc_set_zb_lead(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        ok = eng.set_ZB_lead_level(str(params['lead_name']), int(params['level']))
        return {'ok': ok is not False, 'has_notifier': bool(getattr(eng, '_notifier', None))}

    def _rpc_set_zb_whitelist(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        eng.set_ZB_whitelist(bool(params['enabled']), str(params['name']))
        return {'ok': True, 'has_notifier': bool(getattr(eng, '_notifier', None))}

    def _rpc_set_dig(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        eng.set_dig_strategy(str(params['strategy']).lower())
        return {'ok': True}

    def _rpc_set_interval(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        res = eng.set_cycle_interval(float(params['value']))
        return {'ok': res is not False}

    def _rpc_recover(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        mode = params.get('mode')
        if mode is None:
            return {'text': eng.format_recover_status()}
        ok = bool(eng.set_recover_mode(str(mode).lower()))
        return {'ok': ok, 'has_notifier': bool(getattr(eng, '_notifier', None))}

    def _rpc_set_alliance_gather(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        action = str(params['action']).lower()
        has_notifier = bool(getattr(eng, '_notifier', None))
        if action == 'status':
            fn = getattr(eng, 'format_alliance_gather_status', None)
            return {'text': fn() if callable(fn) else ''}
        if action == 'enable':
            eng.enable_task('alliance_gather')
            return {'ok': True, 'has_notifier': has_notifier}
        if action == 'disable':
            eng.disable_task('alliance_gather')
            return {'ok': True, 'has_notifier': has_notifier}
        if action == 'squads':
            ok = bool(eng.set_alliance_gather_squads(list(params['squads'])))
            return {'ok': ok, 'has_notifier': has_notifier}
        raise ValueError(f'Unknown alliance_gather action: {action!r}')

    def _rpc_set_gather(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        sub = str(params['sub']).lower()
        has_notifier = bool(getattr(eng, '_notifier', None))
        if sub == 'status':
            return {'text': eng.format_gather_status()}
        if sub == 'monday_status':
            return {'text': eng.format_monday_gather_status()}
        if sub == 'monday':
            eng.set_monday_gather(bool(params['value']))
            return {'ok': True, 'has_notifier': has_notifier}
        if sub == 'satpause':
            eng.set_pause_gather_sat(bool(params['value']))
            return {'ok': True, 'has_notifier': has_notifier}
        if sub == 'dailyrecall':
            eng.set_daily_gather_recall(bool(params['value']))
            return {'ok': True, 'has_notifier': has_notifier}
        if sub == 'squads':
            ok = bool(eng.set_gather_squads(list(params['value'])))
            return {'ok': ok, 'has_notifier': has_notifier}
        if sub == 'levels':
            ok = bool(eng.set_gather_levels(list(params['value'])))
            return {'ok': ok, 'has_notifier': has_notifier}
        raise ValueError(f'Unknown gather sub-command: {sub!r}')

    def _rpc_driver_screenshot(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, drv = self._require_driver(params)
        annotated = bool(params.get('annotated', False))
        with self._screenshot_guard():
            img = drv.screenshot()
            if img is None:
                return {'ok': False, 'jpeg_b64': None, 'caption': None}
            caption = None
            if annotated:
                img = annotate_coordinates(img)
                caption = '🖊️ Grid step = 100 px — x along the top, y along the left.'
            img_bytes = _encode_jpeg(img, quality=80)
        if img_bytes is None:
            return {'ok': False, 'jpeg_b64': None, 'caption': None}
        return {
            'ok': True,
            'jpeg_b64': base64.b64encode(img_bytes).decode('ascii'),
            'caption': caption,
        }

    def _rpc_driver_capture(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, drv = self._require_driver(params)
        prefix = str(params.get('prefix') or 'manual')
        with self._screenshot_guard():
            img = drv.screenshot()
            file_name = save_capture(img, prefix=prefix, capture_dir=self._capture_dir)
        return {'file_name': file_name}

    def _rpc_driver_ocr(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, eng = self._require_engine(params)
        _, drv = self._require_driver(params)
        target = params.get('target')
        with self._screenshot_guard():
            img = drv.screenshot()
            if img is None:
                return {'screenshot_ok': False}
            if target:
                found = bool(eng.ocr_engine.check_text_exists(img, str(target)))
                return {'screenshot_ok': True, 'found': found}
            texts = list(eng.ocr_engine.extract_texts(img) or [])
            return {'screenshot_ok': True, 'texts': texts}

    def _rpc_driver_tap(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, drv = self._require_driver(params)
        drv.tap(int(params['x']), int(params['y']))
        return {'ok': True}

    def _rpc_driver_swipe(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, drv = self._require_driver(params)
        drv.swipe(
            int(params['x1']),
            int(params['y1']),
            int(params['x2']),
            int(params['y2']),
            int(params.get('duration', 350)),
        )
        return {'ok': True}

    def _rpc_driver_back(self, params: Dict[str, Any]) -> Dict[str, Any]:
        _, drv = self._require_driver(params)
        drv.press_back()
        return {'ok': True}

    def _rpc_main_reboot(self, params: Dict[str, Any]) -> Dict[str, Any]:
        auto_start = bool(params.get('auto_start', False))
        main_only = bool(params.get('main_only', False))
        if main_only:
            self.exit_code = EXIT_REBOOT_MAIN_ONLY_START if auto_start else EXIT_REBOOT_MAIN_ONLY
        else:
            self.exit_code = EXIT_REBOOT_START if auto_start else EXIT_REBOOT
        # Trigger stop shortly after response frame flushes to tg_gateway.
        t = threading.Timer(0.05, self._stop_event.set)
        t.daemon = True
        t.start()
        return {'ok': True, 'exit_code': self.exit_code, 'main_only': main_only}
