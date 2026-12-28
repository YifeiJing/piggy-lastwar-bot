# -*- coding: utf-8 -*-
"""Pure-stdlib Gold Mine gather level-range parsing and expansion helpers.

Supports configuring Gold Mine levels as a ``[min_level, max_level]`` range
(or ``[max_level, min_level]``, ``'min-max'``, ``'min,max'``, single ``int``,
``{'min_level': a, 'max_level': b}``, or legacy explicit lists like
``[12, 11, 10, 9, 8, 7, 6]``), always expanding into a descending search list
from highest level down to lowest level.
"""
import re
from typing import List, Optional, Tuple

GATHER_MIN_LEVEL = 1
GATHER_MAX_LEVEL = 15
DEFAULT_GATHER_LEVEL_RANGE: Tuple[int, int] = (7, 10)
DEFAULT_GATHER_LEVELS: List[int] = [10, 9, 8, 7]

GATHER_LEVEL_CONFIG_KEYS = ('level_range', 'level', 'levels', 'min_level', 'max_level')

_SINGLE_INT_RE = re.compile(r'^\s*(\d+)\s*$')
_RANGE_STR_RE = re.compile(r'^\s*(\d+)\s*(?:[,，\-~～→]|\.\.|\s+)\s*(\d+)\s*$')
_LIST_STR_RE = re.compile(r'^\s*\d+(?:\s*[,，\s]\s*\d+)+\s*$')


def _parse_valid_level(value, min_allowed: int, max_allowed: int) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if min_allowed <= value <= max_allowed:
        return value
    return None


def parse_gather_level_range(
    raw,
    min_allowed: int = GATHER_MIN_LEVEL,
    max_allowed: int = GATHER_MAX_LEVEL,
) -> Optional[Tuple[int, int]]:
    """Parse a gather level config into an inclusive ``(min_level, max_level)`` tuple.

    Accepts:
    - ``[min_lv, max_lv]`` or ``[max_lv, min_lv]`` (list or tuple of 2 ints)
    - Single int ``N`` or 1-element list ``[N]`` -> ``(N, N)``
    - String range ``'6-12'``, ``'12-6'``, ``'6,12'``, ``'6，12'``, ``'6 12'``, ``'6~12'``
    - Dict ``{'min_level': a, 'max_level': b}`` or ``{'min': a, 'max': b}``
    - Legacy explicit list/string of ints like ``[12, 11, 10, 9, 8, 7, 6]`` -> ``(6, 12)``

    Returns ``None`` if the input is empty, malformed, contains booleans/non-ints,
    or has any level outside ``[min_allowed, max_allowed]``.
    """
    if raw is None or isinstance(raw, bool):
        return None

    if isinstance(raw, int):
        val = _parse_valid_level(raw, min_allowed, max_allowed)
        return (val, val) if val is not None else None

    if isinstance(raw, str):
        m_single = _SINGLE_INT_RE.match(raw)
        if m_single:
            val = _parse_valid_level(int(m_single.group(1)), min_allowed, max_allowed)
            return (val, val) if val is not None else None
        m_range = _RANGE_STR_RE.match(raw)
        if m_range:
            a = _parse_valid_level(int(m_range.group(1)), min_allowed, max_allowed)
            b = _parse_valid_level(int(m_range.group(2)), min_allowed, max_allowed)
            if a is None or b is None:
                return None
            return (min(a, b), max(a, b))
        if _LIST_STR_RE.match(raw):
            vals = []
            for tok in re.findall(r'\d+', raw):
                v = _parse_valid_level(int(tok), min_allowed, max_allowed)
                if v is None:
                    return None
                vals.append(v)
            return (min(vals), max(vals)) if vals else None
        return None

    if isinstance(raw, dict):
        if 'min_level' in raw and 'max_level' in raw:
            a = _parse_valid_level(raw.get('min_level'), min_allowed, max_allowed)
            b = _parse_valid_level(raw.get('max_level'), min_allowed, max_allowed)
            if a is None or b is None:
                return None
            return (min(a, b), max(a, b))
        if 'min' in raw and 'max' in raw:
            a = _parse_valid_level(raw.get('min'), min_allowed, max_allowed)
            b = _parse_valid_level(raw.get('max'), min_allowed, max_allowed)
            if a is None or b is None:
                return None
            return (min(a, b), max(a, b))
        return None

    if isinstance(raw, (list, tuple)):
        if not raw:
            return None
        vals = []
        for item in raw:
            v = _parse_valid_level(item, min_allowed, max_allowed)
            if v is None:
                return None
            vals.append(v)
        return (min(vals), max(vals))

    return None


def expand_gather_levels(
    raw,
    default: Optional[List[int]] = DEFAULT_GATHER_LEVELS,
    min_allowed: int = GATHER_MIN_LEVEL,
    max_allowed: int = GATHER_MAX_LEVEL,
) -> Optional[List[int]]:
    """Expand a gather level range/spec into a descending list ``[max_lv, ..., min_lv]``."""
    rng = parse_gather_level_range(raw, min_allowed=min_allowed, max_allowed=max_allowed)
    if rng is None:
        return list(default) if default is not None else None
    lo, hi = rng
    return list(range(hi, lo - 1, -1))


def has_gather_level_config(cfg_dict) -> bool:
    """Return True if *cfg_dict* explicitly declares any gather level/range key."""
    if not isinstance(cfg_dict, dict):
        return False
    if cfg_dict.get('min_level') is not None and cfg_dict.get('max_level') is not None:
        return True
    for key in ('level_range', 'level', 'levels'):
        if cfg_dict.get(key) is not None:
            return True
    return False


def extract_gather_levels(
    cfg_dict,
    default: Optional[List[int]] = DEFAULT_GATHER_LEVELS,
    min_allowed: int = GATHER_MIN_LEVEL,
    max_allowed: int = GATHER_MAX_LEVEL,
) -> Optional[List[int]]:
    """Extract and expand gather levels (highest -> lowest) from a gather config dict."""
    if isinstance(cfg_dict, dict):
        if cfg_dict.get('min_level') is not None and cfg_dict.get('max_level') is not None:
            return expand_gather_levels(
                {'min_level': cfg_dict['min_level'], 'max_level': cfg_dict['max_level']},
                default=default,
                min_allowed=min_allowed,
                max_allowed=max_allowed,
            )
        for key in ('level_range', 'level', 'levels'):
            if cfg_dict.get(key) is not None:
                return expand_gather_levels(
                    cfg_dict[key],
                    default=default,
                    min_allowed=min_allowed,
                    max_allowed=max_allowed,
                )
    return list(default) if default is not None else None


def format_gather_level_range(levels) -> str:
    """Format an expanded descending level list as ``Lv.12→6`` (or ``Lv.10``)."""
    if not levels:
        return ''
    if len(levels) == 1:
        return f'Lv.{levels[0]}'
    return f'Lv.{levels[0]}→{levels[-1]}'
