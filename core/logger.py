# -*- coding: utf-8 -*-
"""Activity storage: SQLite records of help/dig completions plus reward/manual
screen captures. Records live in logs/activity.db; captures are JPEGs in
captures/ referenced by file name from the activity record."""
import logging
import logging.handlers
import os
import sqlite3
import sys
import threading
import time
from datetime import datetime
from typing import Optional

try:
    import config as _config_mod
    LOG_DIR = getattr(
        _config_mod,
        'LOG_DIR',
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs'),
    )
    CAPTURE_DIR = getattr(
        _config_mod,
        'CAPTURE_DIR',
        getattr(
            _config_mod,
            'DIG_CAPTURE_DIR',
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'captures'),
        ),
    )
    DUMP_DIR = getattr(
        _config_mod,
        'DUMP_DIR',
        os.path.join(os.path.dirname(CAPTURE_DIR), 'dumps'),
    )
except ImportError:
    _BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    LOG_DIR = os.path.join(_BASE_DIR, 'logs')
    CAPTURE_DIR = os.path.join(_BASE_DIR, 'captures')
    DUMP_DIR = os.path.join(_BASE_DIR, 'dumps')

# Backward-compatible module alias for callers predating Wave 5d rename.
DIG_CAPTURE_DIR = CAPTURE_DIR

LOG_DB = os.path.join(LOG_DIR, 'activity.db')
BOT_LOG_PATH = os.path.join(LOG_DIR, 'bot.log')
CAPTURE_RETENTION_DAYS = 30

_FILE_LOGGER_NAME = 'piggy_bot.file'
_LOGGING_SETUP_LOCK = threading.Lock()


class _TeeStream:
    """Thread-safe stdout/stderr tee that preserves console output and appends
    timestamped complete lines to the rotating file logger."""

    _is_bot_tee = True

    def __init__(self, orig_stream, file_logger: logging.Logger, level: int = logging.INFO):
        self._orig = orig_stream
        self._logger = file_logger
        self._level = level
        self._local = threading.local()

    def write(self, data: str) -> int:
        if not data:
            return 0
        text = str(data)
        if self._orig is not None:
            try:
                self._orig.write(text)
            except Exception:
                pass
        buf = getattr(self._local, 'buf', '') + text
        lines_to_log = []
        while '\n' in buf:
            line, buf = buf.split('\n', 1)
            line = line.rstrip('\r')
            if line:
                lines_to_log.append(line)
        self._local.buf = buf
        for line in lines_to_log:
            try:
                self._logger.log(self._level, line)
            except Exception:
                pass
        return len(text)

    def flush(self):
        if self._orig is not None:
            try:
                self._orig.flush()
            except Exception:
                pass
        for handler in list(self._logger.handlers):
            try:
                handler.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        return bool(self._orig and hasattr(self._orig, 'isatty') and self._orig.isatty())

    def fileno(self) -> int:
        if self._orig is not None and hasattr(self._orig, 'fileno'):
            return self._orig.fileno()
        raise OSError('Underlying stream has no fileno')

    @property
    def encoding(self):
        return getattr(self._orig, 'encoding', 'utf-8')

    def __getattr__(self, name):
        return getattr(self._orig, name)


def setup_file_logging(
    log_path: Optional[str] = None,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 5,
    log_dir: Optional[str] = None,
    filename: Optional[str] = None,
) -> str:
    """Configure rotating file logging and idempotently tee stdout/stderr to it."""
    if log_path is None:
        resolved_dir = log_dir if log_dir is not None else os.path.dirname(BOT_LOG_PATH)
        resolved_name = filename if filename is not None else os.path.basename(BOT_LOG_PATH)
        log_path = os.path.join(resolved_dir, resolved_name) if resolved_dir else resolved_name
    target_dir = os.path.dirname(log_path)
    if target_dir:
        os.makedirs(target_dir, exist_ok=True)

    with _LOGGING_SETUP_LOCK:
        handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding='utf-8',
        )
        handler.setFormatter(
            logging.Formatter('%(asctime)s %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        )

        file_logger = logging.getLogger(_FILE_LOGGER_NAME)
        file_logger.setLevel(logging.DEBUG)
        file_logger.propagate = False
        for old in list(file_logger.handlers):
            file_logger.removeHandler(old)
            try:
                old.close()
            except Exception:
                pass
        file_logger.addHandler(handler)

        mumu_logger = logging.getLogger('mumu_ipc')
        mumu_logger.setLevel(logging.DEBUG)
        mumu_logger.propagate = False
        for old in list(mumu_logger.handlers):
            if isinstance(old, logging.handlers.RotatingFileHandler):
                mumu_logger.removeHandler(old)
        mumu_logger.addHandler(handler)

        if not getattr(sys.stdout, '_is_bot_tee', False):
            sys.stdout = _TeeStream(sys.stdout, file_logger, logging.INFO)
        else:
            sys.stdout._logger = file_logger

        if not getattr(sys.stderr, '_is_bot_tee', False):
            sys.stderr = _TeeStream(sys.stderr, file_logger, logging.ERROR)
        else:
            sys.stderr._logger = file_logger

    return log_path


def read_recent_logs(
    lines: int = 30,
    log_path: str = BOT_LOG_PATH,
    max_chars: int = 3800,
) -> str:
    """Return the last N lines from the bot log file, safely bounded for Telegram."""
    try:
        n = max(1, min(100, int(lines)))
    except (TypeError, ValueError):
        n = 30

    if not log_path or not os.path.exists(log_path):
        return 'No logs recorded yet.'

    try:
        with open(log_path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
            if pos <= 0:
                return 'No logs recorded yet.'
            chunks = []
            nl_count = 0
            chunk_size = 8192
            while pos > 0 and nl_count <= n:
                read_size = min(chunk_size, pos)
                pos -= read_size
                f.seek(pos)
                chunk = f.read(read_size)
                chunks.append(chunk)
                nl_count += chunk.count(b'\n')
    except Exception as e:
        return f'Failed to read logs: {e}'

    raw = b''.join(reversed(chunks))
    text = raw.decode('utf-8', errors='replace').replace('\r\n', '\n').replace('\r', '\n')
    if not text:
        return 'No logs recorded yet.'
    parts = text.split('\n')
    if text.endswith('\n'):
        all_lines = [p + '\n' for p in parts[:-1]]
    else:
        all_lines = [p + '\n' for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
    if pos > 0 and all_lines:
        all_lines = all_lines[1:]
    recent = all_lines[-n:]

    content = ''.join(recent).strip()
    if not content:
        return 'No logs recorded yet.'

    if max_chars and len(content) > max_chars:
        prefix = '...(truncated)\n'
        budget = max(0, max_chars - len(prefix))
        trimmed_lines = content.splitlines()
        while len(trimmed_lines) > 1 and len('\n'.join(trimmed_lines)) > budget:
            trimmed_lines.pop(0)
        tail = '\n'.join(trimmed_lines)
        if len(tail) > budget:
            tail = tail[-budget:] if budget > 0 else ''
        content = prefix + tail

    return content

_SCHEMA = """
CREATE TABLE IF NOT EXISTS activity (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT '',
    event TEXT NOT NULL,
    capture TEXT,
    info TEXT
)
"""


class ActivityLogger:
    """SQLite-backed activity log: one row per completed help/dig task.

    Thread-safe: writes are guarded by a lock and the connection allows
    cross-thread use (auto cycle and manual /run both record).

    When user_id is set, fetches are scoped to that user only."""

    def __init__(self, db_path: str = LOG_DB, user_id: str = ''):
        self.db_path = db_path
        self.user_id = user_id
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(db_path, timeout=10.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute('PRAGMA journal_mode=WAL;')
            self._conn.execute('PRAGMA busy_timeout=10000;')
            self._conn.execute(_SCHEMA)
            self._conn.commit()
            # Add user_id column to databases that predate this field.
            try:
                self._conn.execute(
                    "ALTER TABLE activity ADD COLUMN user_id TEXT NOT NULL DEFAULT ''"
                )
                self._conn.commit()
            except sqlite3.OperationalError:
                pass  # column already exists
            # Add info column (free-text task detail, e.g. joined rally).
            try:
                self._conn.execute("ALTER TABLE activity ADD COLUMN info TEXT")
                self._conn.commit()
            except sqlite3.OperationalError:
                pass  # column already exists
            self._conn.execute(
                'CREATE INDEX IF NOT EXISTS idx_activity_user_id_id ON activity(user_id, id)'
            )
            self._conn.execute(
                'CREATE INDEX IF NOT EXISTS idx_activity_time ON activity(time)'
            )
            self._conn.commit()

    def log_help(self) -> int:
        return self._insert('help', None)

    def log_congratulations(self, capture: Optional[str] = None) -> int:
        return self._insert('congratulations', capture)

    def log_dig(self, capture: Optional[str] = None) -> int:
        return self._insert('dig', capture)

    def log_lucky_gift(self, capture: Optional[str] = None) -> int:
        return self._insert('lucky_gift', capture)

    def log_launch(self) -> int:
        return self._insert('launch', None)

    def log_rally(self, info: Optional[str] = None) -> int:
        return self._insert('rally', None, info)

    def log_gather(self, info: Optional[str] = None) -> int:
        return self._insert('gather', None, info)

    def log_alliance_gather(self, info: Optional[str] = None) -> int:
        return self._insert('alliance_gather', None, info)

    def log_donate(self, info: Optional[str] = None) -> int:
        return self._insert('donate', None, info)

    def log_shield(self, info: Optional[str] = None) -> int:
        return self._insert('shield', None, info)

    def _insert(self, event: str, capture: Optional[str], info: Optional[str] = None) -> int:
        with self._lock:
            if self._closed:
                return 0
            cur = self._conn.execute(
                'INSERT INTO activity (time, user_id, event, capture, info) VALUES (?, ?, ?, ?, ?)',
                (time.strftime('%Y-%m-%d %H:%M:%S'), self.user_id, event, capture, info),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def fetch_all(self, limit: Optional[int] = None):
        """Records scoped to this logger's user_id, oldest first.
        Pass limit for the most recent N. Empty user_id returns all records."""
        params = []
        where = ''
        if self.user_id:
            where = 'WHERE user_id = ? '
            params.append(self.user_id)
        query = f'SELECT * FROM activity {where}ORDER BY id DESC'
        if limit:
            query += ' LIMIT ?'
            params.append(int(limit))
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute(query, params).fetchall()
        return [dict(r) for r in reversed(rows)]

    def fetch_by_id(self, record_id: int):
        """One record by id (scoped to this logger's user_id), or None."""
        where = 'id = ?'
        params = [int(record_id)]
        if self.user_id:
            where += ' AND user_id = ?'
            params.append(self.user_id)
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute(
                f'SELECT * FROM activity WHERE {where}', params
            ).fetchone()
        return dict(row) if row else None

    def prune_old_records(
        self,
        max_age_days: float = CAPTURE_RETENTION_DAYS,
        now: Optional[float] = None,
    ) -> int:
        """Delete activity rows older than max_age_days (based on local YYYY-MM-DD HH:MM:SS time)."""
        cutoff_ts = (time.time() if now is None else float(now)) - float(max_age_days) * 86400.0
        cutoff_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(cutoff_ts))
        with self._lock:
            if self._closed:
                return 0
            cur = self._conn.execute('DELETE FROM activity WHERE time < ?', (cutoff_str,))
            self._conn.commit()
            deleted = max(0, cur.rowcount or 0)
        if deleted > 0:
            print(
                f"[*] Cleanup: pruned {deleted} activity.db record(s) older than {int(max_age_days)} days."
            )
        return deleted

    def close(self):
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True


def save_capture(img, prefix: str = 'dig', capture_dir: Optional[str] = None) -> Optional[str]:
    """Save a reward/manual screenshot into the capture dir.

    Returns the file name on success (used as the capture id in records),
    or None if the image is invalid or saving failed."""
    if img is None:
        return None
    target_dir = CAPTURE_DIR if capture_dir is None else capture_dir
    try:
        import cv2
        # Re-encode through imencode: JPEGs written by cv2.imwrite are rejected
        # by Telegram's image processor when sent later via /history.
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            print(f"[-] Failed to save capture (prefix={prefix!r}): cv2.imencode('.jpg') returned False")
            return None
        # datetime.strftime supports %f on every platform; time.strftime does not
        # (glibc leaves it literal, producing names like dig_..._%f.jpg).
        file_name = datetime.now().strftime(f'{prefix}_%Y%m%d_%H%M%S_%f.jpg')
        os.makedirs(target_dir, exist_ok=True)
        with open(os.path.join(target_dir, file_name), 'wb') as f:
            f.write(buf.tobytes())
        return file_name
    except Exception as e:
        print(f"[-] Failed to save capture: {e}")
        return None


def cleanup_old_files(
    directories=None,
    max_age_days: float = CAPTURE_RETENTION_DAYS,
    now: Optional[float] = None,
) -> int:
    """Delete regular non-hidden files older than max_age_days from the given directories.

    Subdirectories, dotfiles (e.g. .gitkeep), symlinks, and missing directories are skipped.
    Returns the total number of files deleted.
    """
    if directories is None:
        directories = (CAPTURE_DIR, DUMP_DIR)
    cutoff = (time.time() if now is None else float(now)) - float(max_age_days) * 86400.0
    removed = 0
    for directory in directories or ():
        if not directory or not os.path.isdir(directory):
            continue
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.name.startswith('.'):
                        continue
                    try:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        if entry.stat(follow_symlinks=False).st_mtime < cutoff:
                            os.remove(entry.path)
                            removed += 1
                    except OSError:
                        continue
        except OSError:
            continue
    if removed > 0:
        print(
            f"[*] Cleanup: removed {removed} file(s) older than {int(max_age_days)} days from captures/dumps."
        )
    return removed


def prune_activity_db(
    db_path: str = LOG_DB,
    max_age_days: float = CAPTURE_RETENTION_DAYS,
    now: Optional[float] = None,
) -> int:
    """Standalone helper to prune old rows from activity.db without creating an ActivityLogger."""
    if not db_path or not os.path.isfile(db_path):
        return 0
    cutoff_ts = (time.time() if now is None else float(now)) - float(max_age_days) * 86400.0
    cutoff_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(cutoff_ts))
    conn = sqlite3.connect(db_path, timeout=10.0)
    try:
        conn.execute('PRAGMA busy_timeout=10000;')
        try:
            cur = conn.execute('DELETE FROM activity WHERE time < ?', (cutoff_str,))
            conn.commit()
            deleted = max(0, cur.rowcount or 0)
        except sqlite3.OperationalError:
            return 0
    finally:
        conn.close()
    if deleted > 0:
        print(
            f"[*] Cleanup: pruned {deleted} activity.db record(s) older than {int(max_age_days)} days."
        )
    return deleted
