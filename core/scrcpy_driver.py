# -*- coding: utf-8 -*-
"""Scrcpy protocol driver for network-accessible Android devices / Redroid containers.

Exposes the same driver surface as AdbDriver and MuMu12IPC:
  - screenshot(), tap(), swipe(), press_back()
  - touch_down(), touch_move(), touch_up(), send_keyevent(), input_text()
  - close_app(), launch_app(), restart_app(), reconnect(), close()
  - clear_gallery_dir(), push_images_to_gallery()  (for alt_main.py over ADB/TCP)

How it works:
  1. Connects to the target Android / Redroid endpoint over ADB/TCP (`device_id`,
     e.g. `10.0.0.11:5555` or `127.0.0.1:5555`).
  2. Pushes `scrcpy-server` (v2.x / v3.x) once to `/data/local/tmp/scrcpy-server.jar`
     and starts `com.genymobile.scrcpy.Server` in forward-tunnel mode with a
     unique `scid` and dynamically allocated localhost port.
  3. Opens two persistent TCP sockets through `adb forward`:
       - Video socket: reads framed H.264/H.265/AV1 packets on a background
         daemon thread and decodes them to BGR numpy arrays via PyAV (`av`).
       - Control socket: sends compact binary scrcpy v2/v3 control packets
         (`INJECT_TOUCH_EVENT`, `INJECT_KEYCODE`, `INJECT_TEXT`, `SET_CLIPBOARD`)
         for ~10-25ms touch/swipe/key injection without per-tap JVM startup.
  4. `screenshot()` returns a copy of the latest decoded BGR frame immediately
     (or waits briefly for the first frame after connect).

Dependencies:
  - `adb` CLI on PATH (or passed via `adb_path`)
  - `av` (PyAV) for video decoding (`pip install av`)
  - `scrcpy-server` binary (auto-discovered from `server_jar`, `SCRCPY_SERVER_PATH`
    env var, system scrcpy install, or `config.SCRCPY_SERVER_PATH`)
"""
import logging
import os
import random
import re
import shlex
import shutil
import socket
import struct
import subprocess
import threading
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger('scrcpy_driver')

DEFAULT_TIMEOUT = 10.0
DEFAULT_SERVER_VERSION = '2.7'
DEFAULT_MAX_FPS = 30
DEFAULT_BIT_RATE = 8_000_000
DEFAULT_CODEC = 'h264'
DEFAULT_FIRST_FRAME_TIMEOUT = 5.0
REMOTE_SERVER_PATH = '/data/local/tmp/scrcpy-server.jar'

# Scrcpy v2/v3 control message types
TYPE_INJECT_KEYCODE = 0
TYPE_INJECT_TEXT = 1
TYPE_INJECT_TOUCH_EVENT = 2
TYPE_SET_CLIPBOARD = 9

# Android MotionEvent actions
ACTION_DOWN = 0
ACTION_UP = 1
ACTION_MOVE = 2

# Android KeyEvent actions & keycodes
KEY_ACTION_DOWN = 0
KEY_ACTION_UP = 1
KEYCODE_BACK = 4

# Pointer ID for generic touchscreen finger (-2 in scrcpy v2/v3)
POINTER_ID_GENERIC_FINGER = -2

# Packet header flags (scrcpy send_frame_meta=true)
PACKET_FLAG_CONFIG = 1 << 63
PACKET_FLAG_KEY_FRAME = 1 << 62

# Codec ID 4-byte ASCII tags sent by scrcpy-server (send_codec_meta=true)
CODEC_ID_MAP = {
    b'h264': 'h264',
    b'h265': 'hevc',
    b'av1\x00': 'av1',
}


def _config_get(key: str, default=None):
    try:
        import config
    except ImportError:
        return default
    return getattr(config, key, default)


def _find_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    """Read exactly n bytes from a TCP socket, returning None on EOF/error."""
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except OSError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def resolve_scrcpy_server_path(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locate the scrcpy-server binary on the host machine."""
    candidates = []
    if explicit_path:
        candidates.append(os.path.expanduser(str(explicit_path)))
    env_path = os.environ.get('SCRCPY_SERVER_PATH')
    if env_path:
        candidates.append(os.path.expanduser(env_path))
    cfg_path = _config_get('SCRCPY_SERVER_PATH')
    if cfg_path:
        candidates.append(os.path.expanduser(str(cfg_path)))

    scrcpy_exe = shutil.which('scrcpy')
    if scrcpy_exe:
        exe_dir = os.path.dirname(os.path.realpath(scrcpy_exe))
        candidates.extend([
            os.path.join(exe_dir, 'scrcpy-server'),
            os.path.join(exe_dir, 'scrcpy-server.jar'),
            os.path.join(os.path.dirname(exe_dir), 'share', 'scrcpy', 'scrcpy-server'),
        ])

    candidates.extend([
        '/usr/local/share/scrcpy/scrcpy-server',
        '/usr/share/scrcpy/scrcpy-server',
        '/opt/homebrew/share/scrcpy/scrcpy-server',
    ])

    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def detect_scrcpy_version(scrcpy_bin: Optional[str] = None) -> Optional[str]:
    """Query `scrcpy --version` to match the installed scrcpy-server version."""
    exe = scrcpy_bin or shutil.which('scrcpy')
    if not exe:
        return None
    try:
        res = subprocess.run([exe, '--version'], capture_output=True, text=True, timeout=5.0)
        text = f'{res.stdout or ""} {res.stderr or ""}'
        m = re.search(r'scrcpy\s+(\d+\.\d+(?:\.\d+)?)', text)
        if m:
            return m.group(1)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Scrcpy v2/v3 Binary Control Packet Builders (Big-Endian)
# ---------------------------------------------------------------------------

def pack_touch_event(
    action: int,
    x: int,
    y: int,
    screen_w: int,
    screen_h: int,
    pointer_id: int = POINTER_ID_GENERIC_FINGER,
    pressure: Optional[int] = None,
    action_button: int = 0,
    buttons: int = 0,
) -> bytes:
    """Serialize scrcpy v2/v3 TYPE_INJECT_TOUCH_EVENT (32 bytes, big-endian)."""
    if pressure is None:
        pressure = 0 if action == ACTION_UP else 0xFFFF
    return struct.pack(
        '>BBqiiHHHII',
        TYPE_INJECT_TOUCH_EVENT,
        int(action) & 0xFF,
        int(pointer_id),
        int(x),
        int(y),
        int(screen_w) & 0xFFFF,
        int(screen_h) & 0xFFFF,
        int(pressure) & 0xFFFF,
        int(action_button) & 0xFFFFFFFF,
        int(buttons) & 0xFFFFFFFF,
    )


def pack_keycode_event(
    action: int,
    keycode: int,
    repeat: int = 0,
    metastate: int = 0,
) -> bytes:
    """Serialize scrcpy v2/v3 TYPE_INJECT_KEYCODE (14 bytes, big-endian)."""
    return struct.pack(
        '>BBiii',
        TYPE_INJECT_KEYCODE,
        int(action) & 0xFF,
        int(keycode),
        int(repeat),
        int(metastate),
    )


def pack_inject_text(text: str) -> bytes:
    """Serialize scrcpy v2/v3 TYPE_INJECT_TEXT."""
    raw = str(text).encode('utf-8')
    return struct.pack('>BI', TYPE_INJECT_TEXT, len(raw)) + raw


def pack_set_clipboard(text: str, paste: bool = True, sequence: int = 0) -> bytes:
    """Serialize scrcpy v2.1+/v3 TYPE_SET_CLIPBOARD (supports Unicode & multiline)."""
    raw = str(text).encode('utf-8')
    return struct.pack('>Bq?I', TYPE_SET_CLIPBOARD, int(sequence), bool(paste), len(raw)) + raw


class ScrcpyDriver:
    """High-speed, network-capable Android driver powered by scrcpy-server."""

    def __init__(
        self,
        device_id: str,
        timeout: float = DEFAULT_TIMEOUT,
        server_jar: Optional[str] = None,
        server_version: Optional[str] = None,
        max_size: int = 0,
        max_fps: int = DEFAULT_MAX_FPS,
        bit_rate: int = DEFAULT_BIT_RATE,
        video_codec: str = DEFAULT_CODEC,
        video_encoder: Optional[str] = None,
        adb_path: str = 'adb',
        auto_connect: bool = True,
    ):
        self.device_id = str(device_id).strip()
        self.timeout = float(timeout)
        self.adb_path = adb_path or 'adb'
        self.server_jar = server_jar
        self.server_version = (
            server_version
            or _config_get('SCRCPY_SERVER_VERSION')
            or detect_scrcpy_version()
            or DEFAULT_SERVER_VERSION
        )
        self.max_size = int(max_size)
        self.max_fps = int(max_fps)
        self.bit_rate = int(bit_rate)
        self.video_codec = str(video_codec or DEFAULT_CODEC).lower()
        self.video_encoder = video_encoder

        self._lock = threading.RLock()
        self._frame_lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._stop_event = threading.Event()

        self._screen_w: int = int(_config_get('SCREEN_WIDTH', 900))
        self._screen_h: int = int(_config_get('SCREEN_HEIGHT', 1600))
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_ts: float = 0.0
        self._stream_alive: bool = False

        self._scid: Optional[str] = None
        self._local_port: Optional[int] = None
        self._server_proc: Optional[subprocess.Popen] = None
        self._video_sock: Optional[socket.socket] = None
        self._control_sock: Optional[socket.socket] = None
        self._video_thread: Optional[threading.Thread] = None
        self._clipboard_seq: int = 0

        if auto_connect:
            self.connect()

    # ------------------------------------------------------------------
    # ADB Helpers (lifecycle, port forwarding, remote gallery push)
    # ------------------------------------------------------------------

    def _run_adb(
        self,
        args: Sequence[str],
        timeout: Optional[float] = None,
        with_serial: bool = True,
    ) -> Tuple[bool, str, str]:
        t = self.timeout if timeout is None else timeout
        cmd = [self.adb_path]
        if with_serial:
            cmd.extend(['-s', self.device_id])
        cmd.extend(args)
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=t,
            )
        except subprocess.TimeoutExpired:
            print(f'[-] ADB command timed out after {t}s ({self.device_id}): {" ".join(args)}')
            return False, '', 'timeout'
        except Exception as e:
            print(f'[-] ADB command error ({self.device_id}): {" ".join(args)} -> {e}')
            return False, '', str(e)
        return res.returncode == 0, res.stdout or '', res.stderr or ''

    def _ensure_adb_connection(self) -> bool:
        if ':' not in self.device_id:
            return True
        ok, out, err = self._run_adb(['connect', self.device_id], with_serial=False)
        msg = (out or err).strip()
        print(f'[*] Scrcpy ADB connect ({self.device_id}): {msg}')
        lower = f'{out} {err}'.lower()
        if not ok or 'unable to connect' in lower or 'cannot connect' in lower:
            return False
        return True

    def _run_shell(self, cmd: str, timeout: Optional[float] = None, _retry: bool = True) -> Tuple[bool, str]:
        with self._lock:
            ok, out, err = self._run_adb(['shell'] + shlex.split(cmd), timeout=timeout)
            if not ok:
                if _retry and self._ensure_adb_connection():
                    return self._run_shell(cmd, timeout=timeout, _retry=False)
                print(f'[-] Scrcpy ADB shell failed ({self.device_id}): {cmd} -> {(err or out).strip()}')
                return False, out
            return True, out

    def shell(self, cmd: str) -> str:
        _, out = self._run_shell(cmd)
        return out

    # ------------------------------------------------------------------
    # Connection & Stream Lifecycle
    # ------------------------------------------------------------------

    def _build_server_cmd(self, scid: str) -> List[str]:
        args = [
            f'CLASSPATH={REMOTE_SERVER_PATH}',
            'app_process',
            '/',
            'com.genymobile.scrcpy.Server',
            str(self.server_version),
            f'scid={scid}',
            'log_level=info',
            'video=true',
            'audio=false',
            'control=true',
            'tunnel_forward=true',
            'send_dummy_byte=true',
            'send_device_meta=false',
            'send_codec_meta=true',
            'send_frame_meta=true',
            'raw_stream=false',
            f'video_codec={self.video_codec}',
            f'video_bit_rate={self.bit_rate}',
            f'max_fps={self.max_fps}',
        ]
        if self.max_size > 0:
            args.append(f'max_size={self.max_size}')
        if self.video_encoder:
            args.append(f'video_encoder={self.video_encoder}')
        return [self.adb_path, '-s', self.device_id, 'shell'] + args

    def _connect_socket_with_retry(
        self,
        port: int,
        expect_dummy_byte: bool = False,
        deadline: Optional[float] = None,
    ) -> socket.socket:
        end = deadline if deadline is not None else (time.monotonic() + self.timeout)
        last_err: Optional[Exception] = None
        while time.monotonic() < end:
            if self._server_proc is not None and self._server_proc.poll() is not None:
                stderr_out = ''
                try:
                    _, err_bytes = self._server_proc.communicate(timeout=1.0)
                    stderr_out = (err_bytes or b'').decode('utf-8', errors='replace').strip()
                except Exception:
                    pass
                raise RuntimeError(
                    f'scrcpy-server exited prematurely (rc={self._server_proc.returncode}): {stderr_out}'
                )
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(max(0.5, min(2.0, end - time.monotonic())))
            try:
                sock.connect(('127.0.0.1', port))
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                if expect_dummy_byte:
                    dummy = _recv_exact(sock, 1)
                    if dummy is None:
                        sock.close()
                        time.sleep(0.05)
                        continue
                return sock
            except OSError as e:
                last_err = e
                sock.close()
                time.sleep(0.05)
        raise TimeoutError(f'Timed out connecting to scrcpy-server on 127.0.0.1:{port}: {last_err}')

    def _parse_codec_header(self, sock: socket.socket) -> Tuple[str, int, int]:
        header = _recv_exact(sock, 12)
        if header is None:
            raise ConnectionError('Failed to read 12-byte scrcpy codec metadata header')
        codec_raw = header[:4]
        width, height = struct.unpack('>II', header[4:12])
        codec_name = CODEC_ID_MAP.get(codec_raw)
        if codec_name is None:
            codec_name = 'hevc' if self.video_codec in ('h265', 'hevc') else self.video_codec
        return codec_name, int(width), int(height)

    def connect(self) -> bool:
        """Push scrcpy-server, start it on the device, and open video + control sockets."""
        with self._lock:
            self._teardown_locked()
            self._stop_event.clear()
            self._frame_ready.clear()

            if not self._ensure_adb_connection():
                return False

            server_path = resolve_scrcpy_server_path(self.server_jar)
            if not server_path:
                print(
                    '[-] scrcpy-server binary not found. Install scrcpy or set '
                    'SCRCPY_SERVER_PATH / account "server_jar".'
                )
                return False

            ok, out, err = self._run_adb(['push', server_path, REMOTE_SERVER_PATH])
            if not ok:
                print(f'[-] Failed to push scrcpy-server ({self.device_id}): {(err or out).strip()}')
                return False

            scid = f'{random.randint(1, 0x7FFFFFFF):08x}'
            local_port = _find_free_local_port()
            ok, out, err = self._run_adb([
                'forward',
                f'tcp:{local_port}',
                f'localabstract:scrcpy_{scid}',
            ])
            if not ok:
                print(f'[-] ADB forward failed ({self.device_id}): {(err or out).strip()}')
                return False

            self._scid = scid
            self._local_port = local_port

            try:
                cmd = self._build_server_cmd(scid)
                self._server_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    stdin=subprocess.DEVNULL,
                )
                deadline = time.monotonic() + self.timeout
                video_sock = self._connect_socket_with_retry(
                    local_port, expect_dummy_byte=True, deadline=deadline
                )
                control_sock = self._connect_socket_with_retry(
                    local_port, expect_dummy_byte=False, deadline=deadline
                )
                video_sock.settimeout(self.timeout)
                control_sock.settimeout(self.timeout)

                codec_name, width, height = self._parse_codec_header(video_sock)
                if width > 0 and height > 0:
                    self._screen_w = width
                    self._screen_h = height

                self._video_sock = video_sock
                self._control_sock = control_sock
                self._stream_alive = True

                self._video_thread = threading.Thread(
                    target=self._video_loop,
                    args=(video_sock, codec_name),
                    name=f'scrcpy-video-{self.device_id}',
                    daemon=True,
                )
                self._video_thread.start()
                print(
                    f'[*] Scrcpy connected ({self.device_id}): '
                    f'{self._screen_w}x{self._screen_h} codec={codec_name} port={local_port}'
                )
                return True
            except Exception as e:
                print(f'[-] Scrcpy connect failed ({self.device_id}): {e}')
                self._teardown_locked()
                return False

    def _video_loop(self, sock: socket.socket, codec_name: str):
        """Background thread: reads framed scrcpy video packets and decodes to BGR frames."""
        try:
            import av
            codec = av.CodecContext.create(codec_name, 'r')
        except Exception as e:
            print(f'[-] PyAV codec init failed ({codec_name}): {e}')
            self._stream_alive = False
            return

        config_data = b''
        try:
            while not self._stop_event.is_set():
                meta = _recv_exact(sock, 12)
                if meta is None:
                    break
                pts_and_flags, pkt_size = struct.unpack('>QI', meta)
                if pkt_size <= 0 or pkt_size > 64 * 1024 * 1024:
                    break
                payload = _recv_exact(sock, pkt_size)
                if payload is None:
                    break

                is_config = bool(pts_and_flags & PACKET_FLAG_CONFIG)
                if is_config:
                    config_data = payload
                    continue

                raw_packet = (config_data + payload) if config_data else payload
                config_data = b''

                try:
                    packets = codec.parse(raw_packet)
                    if not packets:
                        packets = [av.Packet(raw_packet)]
                    for pkt in packets:
                        for frame in codec.decode(pkt):
                            bgr = frame.to_ndarray(format='bgr24')
                            if bgr is not None and bgr.size > 0:
                                h, w = bgr.shape[:2]
                                with self._frame_lock:
                                    self._latest_frame = bgr
                                    self._latest_frame_ts = time.monotonic()
                                    self._screen_w = w
                                    self._screen_h = h
                                self._frame_ready.set()
                except Exception as dec_err:
                    logger.debug(f'Video packet decode error ({self.device_id}): {dec_err}')
        finally:
            self._stream_alive = False
            self._frame_ready.set()

    def _teardown_locked(self):
        """Close sockets, stop video thread, kill scrcpy-server, remove adb forward."""
        self._stop_event.set()
        self._stream_alive = False

        for sock_attr in ('_video_sock', '_control_sock'):
            sock = getattr(self, sock_attr, None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                try:
                    sock.close()
                except Exception:
                    pass
                setattr(self, sock_attr, None)

        vt = self._video_thread
        if vt is not None and vt.is_alive() and vt is not threading.current_thread():
            vt.join(timeout=2.0)
        self._video_thread = None

        proc = self._server_proc
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            self._server_proc = None

        if self._local_port is not None:
            self._run_adb(['forward', '--remove', f'tcp:{self._local_port}'], timeout=3.0)
            self._local_port = None
        self._scid = None

        with self._frame_lock:
            self._latest_frame = None
            self._latest_frame_ts = 0.0
        self._frame_ready.clear()

    def close(self):
        """Release all sockets, threads, and adb forward mappings (idempotent)."""
        with self._lock:
            self._teardown_locked()

    def reconnect(self) -> bool:
        """Tear down and re-establish the scrcpy session."""
        with self._lock:
            return self.connect()

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    def screenshot(self, wait_timeout: float = DEFAULT_FIRST_FRAME_TIMEOUT) -> Optional[np.ndarray]:
        """Return the latest decoded BGR frame (copy), or None if stream is disconnected."""
        if not self._stream_alive and self._latest_frame is None:
            return None
        if self._latest_frame is None and wait_timeout > 0:
            self._frame_ready.wait(timeout=wait_timeout)
        with self._frame_lock:
            if self._latest_frame is None or not self._stream_alive:
                return None
            return self._latest_frame.copy()

    # ------------------------------------------------------------------
    # Control Socket Input Primitives
    # ------------------------------------------------------------------

    def _send_control(self, payload: bytes) -> bool:
        with self._lock:
            sock = self._control_sock
            if sock is None:
                return False
            try:
                sock.sendall(payload)
                return True
            except OSError as e:
                print(f'[-] Scrcpy control send failed ({self.device_id}): {e}')
                self._stream_alive = False
                return False

    def _clamp_xy(self, x: int, y: int) -> Tuple[int, int]:
        w = max(1, self._screen_w)
        h = max(1, self._screen_h)
        cx = max(0, min(w - 1, int(x)))
        cy = max(0, min(h - 1, int(y)))
        return cx, cy

    def touch_down(self, x: int, y: int, pointer_id: int = POINTER_ID_GENERIC_FINGER) -> bool:
        cx, cy = self._clamp_xy(x, y)
        pkt = pack_touch_event(ACTION_DOWN, cx, cy, self._screen_w, self._screen_h, pointer_id=pointer_id)
        return self._send_control(pkt)

    def touch_move(self, x: int, y: int, pointer_id: int = POINTER_ID_GENERIC_FINGER) -> bool:
        cx, cy = self._clamp_xy(x, y)
        pkt = pack_touch_event(ACTION_MOVE, cx, cy, self._screen_w, self._screen_h, pointer_id=pointer_id)
        return self._send_control(pkt)

    def touch_up(self, x: int, y: int, pointer_id: int = POINTER_ID_GENERIC_FINGER) -> bool:
        cx, cy = self._clamp_xy(x, y)
        pkt = pack_touch_event(ACTION_UP, cx, cy, self._screen_w, self._screen_h, pointer_id=pointer_id)
        return self._send_control(pkt)

    def tap(
        self,
        x: int,
        y: int,
        jitter: int = 4,
        sleep_time: float = 0.4,
        hold_time: Optional[float] = 0.05,
    ) -> bool:
        j = max(0, int(jitter))
        actual_x, actual_y = self._clamp_xy(
            int(x + random.randint(-j, j)),
            int(y + random.randint(-j, j)),
        )
        hold = 0.05 if hold_time is None else max(0.0, float(hold_time))
        with self._lock:
            if not self.touch_down(actual_x, actual_y):
                return False
            if hold > 0:
                time.sleep(hold)
            ok = self.touch_up(actual_x, actual_y)
        if ok and sleep_time:
            time.sleep(sleep_time + random.uniform(0.05, 0.15))
        return ok

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 350,
        steps: int = 30,
    ) -> bool:
        n_steps = max(1, int(steps))
        duration = max(0.01, float(duration_ms) / 1000.0)
        dt = duration / n_steps
        sx, sy = self._clamp_xy(x1, y1)
        ex, ey = self._clamp_xy(x2, y2)

        with self._lock:
            if not self.touch_down(sx, sy):
                return False
            last_x, last_y = sx, sy
            ok = True
            try:
                for i in range(1, n_steps + 1):
                    tx = int(sx + (ex - sx) * (i / n_steps))
                    ty = int(sy + (ey - sy) * (i / n_steps))
                    if not self.touch_move(tx, ty):
                        ok = False
                        break
                    last_x, last_y = tx, ty
                    time.sleep(dt)
            finally:
                up_ok = self.touch_up(last_x, last_y)
                ok = ok and up_ok

        if ok:
            time.sleep(random.uniform(0.4, 0.6))
        return ok

    def send_keyevent(self, key_code: int, hold_time: float = 0.05) -> bool:
        with self._lock:
            if not self._send_control(pack_keycode_event(KEY_ACTION_DOWN, key_code)):
                return False
            if hold_time and hold_time > 0:
                time.sleep(hold_time)
            return self._send_control(pack_keycode_event(KEY_ACTION_UP, key_code))

    def press_back(self) -> bool:
        ok = self.send_keyevent(KEYCODE_BACK)
        if ok:
            time.sleep(0.5)
        return ok

    def input_text(self, text: str) -> bool:
        """Type ASCII or UTF-8/multiline text via scrcpy INJECT_TEXT / SET_CLIPBOARD+paste."""
        if text is None:
            return False
        s = str(text)
        if not s:
            return True
        if s.isascii() and '\n' not in s:
            ok = self._send_control(pack_inject_text(s))
        else:
            with self._lock:
                self._clipboard_seq += 1
                seq = self._clipboard_seq
            ok = self._send_control(pack_set_clipboard(s, paste=True, sequence=seq))
        if ok:
            time.sleep(0.4)
        return ok

    # ------------------------------------------------------------------
    # App Lifecycle (ADB shell)
    # ------------------------------------------------------------------

    def close_app(self, package: str) -> bool:
        if not package:
            return False
        ok, _ = self._run_shell(f'am force-stop {package}')
        return ok

    def launch_app(self, package: str) -> bool:
        if not package:
            return False
        ok, _ = self._run_shell(f'monkey -p {package} -c android.intent.category.LAUNCHER 1')
        return ok

    def restart_app(self, package: str, delay: float = 2.0) -> bool:
        if not package:
            return False
        self.close_app(package)
        if delay and delay > 0:
            time.sleep(delay)
        return self.launch_app(package)

    # ------------------------------------------------------------------
    # Remote Gallery Push Helpers (alt_main.py parity over ADB/TCP)
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_gallery_subdir(gallery_subdir: str) -> str:
        subdir = str(gallery_subdir or '').strip()
        if not subdir or not re.fullmatch(r'[A-Za-z0-9_-]+', subdir):
            raise ValueError(f'Invalid gallery_subdir: {gallery_subdir!r}')
        return subdir

    def clear_gallery_dir(
        self,
        gallery_subdir: str = 'vs_records',
        shared_dir: Optional[str] = None,
        notify_android: bool = True,
    ) -> bool:
        """Clear remote /sdcard/Pictures/<subdir> and purge MediaStore entries over ADB."""
        subdir = self._validate_gallery_subdir(gallery_subdir)
        android_dir = f'/sdcard/Pictures/{subdir}'
        ok, _ = self._run_shell(f'rm -rf {android_dir}/*')
        if notify_android:
            self._run_shell(
                'content delete --uri content://media/external/images/media '
                f'--where "_data LIKE \'/storage/emulated/0/Pictures/{subdir}/%\'"'
            )
            self._run_shell(
                'content call --uri content://media --method scan_volume --arg external_primary'
            )
            self._run_shell(
                'am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE '
                f'-d file://{android_dir}'
            )
        return ok

    def push_images_to_gallery(
        self,
        local_paths: Sequence[str],
        gallery_subdir: str = 'vs_records',
        shared_dir: Optional[str] = None,
    ) -> List[str]:
        """Push local images to remote /sdcard/Pictures/<subdir> via ADB and trigger media scan."""
        subdir = self._validate_gallery_subdir(gallery_subdir)
        android_dir = f'/sdcard/Pictures/{subdir}'
        self._run_shell(f'mkdir -p {android_dir}')

        android_paths: List[str] = []
        base_mtime = time.time()
        for idx, src in enumerate(local_paths):
            if not os.path.isfile(src):
                raise FileNotFoundError(f'Image to push does not exist: {src}')
            fname = os.path.basename(src)
            android_path = f'{android_dir}/{fname}'
            ok, out, err = self._run_adb(['push', src, android_path])
            if not ok:
                raise RuntimeError(
                    f'adb push failed ({src} -> {android_path}): {(err or out).strip()}'
                )
            # Assign strictly descending mtime (2s steps) so newest-first PhotoPicker orders batch[0..3] left-to-right.
            ts = int(base_mtime - idx * 2.0)
            self._run_shell(f'touch -d @{ts} {android_path}')
            self._run_shell(
                'am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE '
                f'-d file://{android_path}'
            )
            android_paths.append(android_path)
        return android_paths
