# -*- coding: utf-8 -*-
"""Core package with PEP 562 lazy loading.

Importing pure-stdlib submodules (e.g. ``core.atomic_io``, ``core.alt_schedule``,
``core.shield_schedule``, ``core.telegram_iam``) never triggers importing
``cv2`` / ``numpy`` via ``core.adb_driver``.

MuMu12IPC deliberately lives outside this package's namespace: importing it
here would make ``python -m core.mumu_driver`` load the module twice.
Import it as ``from core.mumu_driver import MuMu12IPC``.
"""

__all__ = ['AdbDriver']


def __getattr__(name: str):
    if name == 'AdbDriver':
        from .adb_driver import AdbDriver
        globals()['AdbDriver'] = AdbDriver
        return AdbDriver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
