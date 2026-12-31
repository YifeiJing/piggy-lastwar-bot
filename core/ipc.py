# -*- coding: utf-8 -*-
"""Pure-stdlib authenticated loopback TCP JSON-RPC transport for Wave 6A IPC.

Zero third-party or heavy imports so ``supervisor.py``, ``tg_gateway.py``,
and ``main.py`` can share this module without pulling in OpenCV/NumPy/OCR.

Wire framing:
  4-byte big-endian unsigned length prefix + UTF-8 JSON object.
  Request:  {"token": "<hex>", "method": "<name>", "params": {...}}
  Response: {"ok": true, "result": ...}
         or {"ok": false, "error_type": "auth|not_found|remote|bad_request", "error": "..."}
"""
import hmac
import json
import os
import secrets
import socket
import socketserver
import struct
import threading
from typing import Any, Callable, Dict, Mapping, Optional

IPC_HOST = '127.0.0.1'
MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB (accommodates pre-encoded JPEG frames)

ENV_IPC_TOKEN = 'BOT_IPC_TOKEN'
ENV_MAIN_IPC_PORT = 'BOT_MAIN_IPC_PORT'
ENV_TG_IPC_PORT = 'BOT_TG_IPC_PORT'


class IPCError(Exception):
    """Base exception for local IPC failures."""


class IPCUnavailableError(IPCError):
    """Target process IPC server is offline, restarting, or refused connection."""


class IPCTimeoutError(IPCError):
    """RPC call did not complete within the requested timeout."""


class IPCAuthError(IPCError):
    """RPC request failed ephemeral token verification."""


class IPCRemoteError(IPCError):
    """Remote handler raised an error or method was not found."""


def generate_ipc_token() -> str:
    """Generate a cryptographically random 256-bit hex auth token."""
    return secrets.token_hex(32)


def allocate_loopback_port(host: str = IPC_HOST) -> int:
    """Ask the OS for a currently free ephemeral loopback TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _parse_port(raw: Optional[str]) -> Optional[int]:
    if not raw:
        return None
    try:
        port = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return port if 1 <= port <= 65535 else None


def read_ipc_env(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Read Wave 6A IPC env vars into a normalized dict."""
    src = os.environ if env is None else env
    return {
        'token': str(src.get(ENV_IPC_TOKEN) or '').strip(),
        'main_port': _parse_port(src.get(ENV_MAIN_IPC_PORT)),
        'tg_port': _parse_port(src.get(ENV_TG_IPC_PORT)),
    }


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionResetError('IPC peer closed connection mid-frame')
        chunks.append(chunk)
        remaining -= len(chunk)
    return b''.join(chunks)


def _send_frame(sock: socket.socket, payload: Mapping[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if len(raw) > MAX_FRAME_BYTES:
        raise IPCError(f'IPC payload too large ({len(raw)} bytes > {MAX_FRAME_BYTES})')
    header = struct.pack('>I', len(raw))
    sock.sendall(header + raw)


def _recv_frame(sock: socket.socket) -> Dict[str, Any]:
    header = _recv_exact(sock, 4)
    (length,) = struct.unpack('>I', header)
    if length == 0 or length > MAX_FRAME_BYTES:
        raise IPCError(f'Invalid IPC frame length: {length}')
    raw = _recv_exact(sock, length)
    obj = json.loads(raw.decode('utf-8'))
    if not isinstance(obj, dict):
        raise IPCError('IPC frame root must be a JSON object')
    return obj


class _ThreadingIPCServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class LocalIPCServer:
    """Multi-threaded authenticated loopback JSON-RPC server."""

    def __init__(
        self,
        token: str,
        handlers: Optional[Dict[str, Callable[[Dict[str, Any]], Any]]] = None,
        *,
        host: str = IPC_HOST,
        port: int = 0,
        socket_timeout: float = 30.0,
    ) -> None:
        if not token or not isinstance(token, str):
            raise ValueError('IPC server requires a non-empty auth token')
        self._token = token
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = dict(handlers or {})
        self._host = host
        self._socket_timeout = float(socket_timeout)
        self._server: Optional[_ThreadingIPCServer] = None
        self._thread: Optional[threading.Thread] = None
        self._port: int = int(port)

    @property
    def port(self) -> int:
        return self._port

    def register(self, method: str, handler: Callable[[Dict[str, Any]], Any]) -> None:
        self._handlers[str(method)] = handler

    def _make_handler_cls(self):
        outer = self

        class _RequestHandler(socketserver.BaseRequestHandler):
            def handle(self):
                self.request.settimeout(outer._socket_timeout)
                try:
                    req = _recv_frame(self.request)
                except Exception as exc:
                    try:
                        _send_frame(
                            self.request,
                            {'ok': False, 'error_type': 'bad_request', 'error': str(exc)},
                        )
                    except Exception:
                        pass
                    return

                req_token = req.get('token')
                if not isinstance(req_token, str) or not hmac.compare_digest(req_token, outer._token):
                    try:
                        _send_frame(
                            self.request,
                            {'ok': False, 'error_type': 'auth', 'error': 'unauthorized'},
                        )
                    except Exception:
                        pass
                    return

                method = req.get('method')
                params = req.get('params')
                if not isinstance(method, str) or not method:
                    _send_frame(
                        self.request,
                        {'ok': False, 'error_type': 'bad_request', 'error': 'missing method'},
                    )
                    return
                if params is None:
                    params = {}
                elif not isinstance(params, dict):
                    _send_frame(
                        self.request,
                        {'ok': False, 'error_type': 'bad_request', 'error': 'params must be a dict'},
                    )
                    return

                fn = outer._handlers.get(method)
                if fn is None:
                    _send_frame(
                        self.request,
                        {'ok': False, 'error_type': 'not_found', 'error': f'unknown method: {method}'},
                    )
                    return

                try:
                    result = fn(params)
                    _send_frame(self.request, {'ok': True, 'result': result})
                except Exception as exc:
                    try:
                        _send_frame(
                            self.request,
                            {'ok': False, 'error_type': 'remote', 'error': str(exc)},
                        )
                    except Exception:
                        pass

        return _RequestHandler

    def start(self) -> int:
        if self._server is not None:
            return self._port
        srv = _ThreadingIPCServer((self._host, self._port), self._make_handler_cls())
        self._server = srv
        self._port = int(srv.server_address[1])
        t = threading.Thread(
            target=srv.serve_forever,
            kwargs={'poll_interval': 0.2},
            name=f'ipc-server-{self._port}',
            daemon=True,
        )
        t.start()
        self._thread = t
        return self._port

    def stop(self, timeout: float = 2.0) -> None:
        srv = self._server
        t = self._thread
        self._server = None
        self._thread = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        if t is not None and t.is_alive():
            t.join(timeout=timeout)


class LocalIPCClient:
    """Short-lived authenticated loopback JSON-RPC client."""

    def __init__(
        self,
        port: int,
        token: str,
        *,
        host: str = IPC_HOST,
        default_timeout: float = 15.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.token = str(token)
        self.default_timeout = float(default_timeout)

    def call(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> Any:
        eff_timeout = self.default_timeout if timeout is None else float(timeout)
        try:
            sock = socket.create_connection((self.host, self.port), timeout=eff_timeout)
        except socket.timeout as exc:
            raise IPCTimeoutError(f'IPC connect timed out ({method})') from exc
        except OSError as exc:
            raise IPCUnavailableError(f'IPC server unavailable on {self.host}:{self.port}: {exc}') from exc

        try:
            sock.settimeout(eff_timeout)
            _send_frame(
                sock,
                {
                    'token': self.token,
                    'method': str(method),
                    'params': dict(params) if params is not None else {},
                },
            )
            resp = _recv_frame(sock)
        except socket.timeout as exc:
            raise IPCTimeoutError(f'IPC call timed out ({method})') from exc
        except OSError as exc:
            raise IPCUnavailableError(f'IPC connection failed ({method}): {exc}') from exc
        finally:
            try:
                sock.close()
            except OSError:
                pass

        if resp.get('ok'):
            return resp.get('result')
        err_type = resp.get('error_type')
        err_msg = str(resp.get('error') or 'unknown IPC error')
        if err_type == 'auth':
            raise IPCAuthError(err_msg)
        raise IPCRemoteError(err_msg)

    def notify(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        timeout: float = 5.0,
    ) -> bool:
        try:
            self.call(method, params=params, timeout=timeout)
            return True
        except IPCError:
            return False
