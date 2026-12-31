# -*- coding: utf-8 -*-
"""Pure-stdlib atomic file I/O and supervisor stop/busy flag helpers.

Zero third-party or heavy imports so ``supervisor.py`` and ``tg_gateway.py``
can import this module safely.
"""
import json
import os
import tempfile
import time
from typing import Optional

PROTECTED_BUSY_PHASES = frozenset({'dig', 'screenshot', 'vs_capture', 'dsb_capture', 'shield'})


def remove_file_retry(
    path: Optional[str],
    *,
    retries: int = 8,
    retry_delay: float = 0.02,
) -> bool:
    """Remove a file if it exists, retrying briefly on Windows PermissionError."""
    if not path:
        return False
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            if os.path.exists(path):
                os.remove(path)
                return True
            return False
        except FileNotFoundError:
            return False
        except PermissionError:
            if attempt == attempts - 1:
                return False
            time.sleep(retry_delay)
        except OSError:
            return False
    return False


def atomic_write_bytes(
    path: str,
    data: bytes,
    *,
    prefix: str = '.tmp_',
    suffix: str = '.tmp',
    fsync: bool = False,
    retry_permission_error: bool = True,
    retries: int = 8,
    retry_delay: float = 0.02,
) -> str:
    """Atomically write raw bytes via tempfile.mkstemp + single os.replace()."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=parent or '.')
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            if fsync:
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
        attempts = max(1, int(retries)) if retry_permission_error else 1
        for attempt in range(attempts):
            try:
                os.replace(tmp_path, abs_path)
                tmp_path = None
                break
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                time.sleep(retry_delay)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return abs_path


def atomic_write_text(
    path: str,
    text: str,
    *,
    prefix: str = '.tmp_',
    suffix: str = '.tmp',
    fsync: bool = False,
    retry_permission_error: bool = True,
    retries: int = 8,
    retry_delay: float = 0.02,
    newline: Optional[str] = '',
) -> str:
    """Atomically write UTF-8 text via tempfile.mkstemp + single os.replace()."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=parent or '.')
        with os.fdopen(fd, 'w', encoding='utf-8', newline=newline) as f:
            f.write(text)
            f.flush()
            if fsync:
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
        attempts = max(1, int(retries)) if retry_permission_error else 1
        for attempt in range(attempts):
            try:
                os.replace(tmp_path, abs_path)
                tmp_path = None
                break
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                time.sleep(retry_delay)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return abs_path


def atomic_write_json(
    path: str,
    data,
    *,
    indent: Optional[int] = 2,
    ensure_ascii: bool = False,
    prefix: str = '.tmp_',
    suffix: str = '.tmp',
    fsync: bool = False,
    retry_permission_error: bool = True,
    retries: int = 8,
    retry_delay: float = 0.02,
) -> str:
    """Atomically serialize JSON to disk via tempfile.mkstemp + os.replace()."""
    text = json.dumps(data, indent=indent, ensure_ascii=ensure_ascii)
    return atomic_write_text(
        path,
        text,
        prefix=prefix,
        suffix=suffix,
        fsync=fsync,
        retry_permission_error=retry_permission_error,
        retries=retries,
        retry_delay=retry_delay,
    )


def write_supervisor_busy(busy_path: Optional[str], phase: Optional[str]) -> None:
    """Atomically write ``{'phase': phase, 'ts': ...}`` or clear busy_path when phase is falsy."""
    if not busy_path:
        return
    if not phase:
        remove_file_retry(busy_path)
        return
    atomic_write_json(
        busy_path,
        {'phase': str(phase), 'ts': time.time()},
        indent=None,
        prefix='.sup_busy_',
        suffix='.tmp',
    )


def read_busy_phase(busy_flag_path: Optional[str]) -> Optional[str]:
    """Read the active protected phase string from a ``.supervisor_busy`` file, or None."""
    if not busy_flag_path:
        return None
    try:
        if not os.path.isfile(busy_flag_path):
            return None
        with open(busy_flag_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, dict):
            phase = data.get('phase')
            if isinstance(phase, str) and phase.strip():
                return phase.strip()
    except Exception:
        return None
    return None


def write_stop_flag(stop_flag_path: Optional[str]) -> bool:
    """Atomically write ``stop\\n`` to a ``.supervisor_stop`` file."""
    if not stop_flag_path:
        return False
    try:
        atomic_write_text(
            stop_flag_path,
            'stop\n',
            prefix='.sup_stop_',
            suffix='.tmp',
        )
        return True
    except OSError:
        return False
