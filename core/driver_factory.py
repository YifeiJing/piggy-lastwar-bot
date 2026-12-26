# -*- coding: utf-8 -*-
"""Unified driver factory and structural DriverProtocol.

Lazily imports ``MuMu12IPC`` (avoiding native DLL load and ``python -m
core.mumu_driver`` double-import) and ``AdbDriver`` (unless explicitly passed
by callers/tests via ``adb_cls`` / ``mumu_cls``).
"""
from typing import Any, Optional, Protocol, runtime_checkable


@runtime_checkable
class DriverProtocol(Protocol):
    def screenshot(self) -> Any: ...
    def tap(self, x: int, y: int, *args: Any, **kwargs: Any) -> Any: ...
    def swipe(
        self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300
    ) -> Any: ...
    def press_back(self) -> Any: ...
    def is_app_running(self, package: str) -> bool: ...
    def start_app(self, package: str) -> Any: ...
    def close_app(self, package: str) -> Any: ...
    def restart_app(self, package: str) -> Any: ...


def build_driver(
    acc: dict,
    *,
    default_driver: str = 'adb',
    default_simulator_index: int = 0,
    cfg: Any = None,
    adb_cls: Any = None,
    mumu_cls: Any = None,
    missing_device_id_exc: type = KeyError,
    account_label: str = 'account',
):
    """Instantiate the configured driver ('adb' or 'mumu') for an account."""
    kind = str(acc.get('driver', default_driver)).strip().lower()
    if kind == 'mumu':
        if mumu_cls is None:
            from core.mumu_driver import MuMu12IPC  # lazy: loads renderer DLL
            mumu_cls = MuMu12IPC
        idx = int(acc.get('simulator_index', default_simulator_index))
        if cfg is not None:
            folder = getattr(cfg, 'MUMU_SIMULATOR_FOLDER', None)
            return mumu_cls(simulator_index=idx, folder=folder)
        return mumu_cls(simulator_index=idx)
    if kind == 'adb':
        if adb_cls is None:
            from core.adb_driver import AdbDriver
            adb_cls = AdbDriver
        if missing_device_id_exc is KeyError:
            device_id = acc['device_id']
        else:
            device_id = acc.get('device_id', '')
            if not device_id:
                raise missing_device_id_exc(
                    f"{account_label.capitalize()} 'device_id' is required when driver == 'adb'."
                )
        return adb_cls(device_id=device_id)
    raise ValueError(
        f"Unknown driver {kind!r} for {account_label} {acc.get('user_id')!r} "
        f"— expected 'adb' or 'mumu'."
    )
