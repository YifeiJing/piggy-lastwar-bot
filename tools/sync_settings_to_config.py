# -*- coding: utf-8 -*-
"""3-way sync runtime settings JSON changes back into config.py before restart.

For each tracked field:
  - Let B = value in settings JSON's ``config_baseline``
  - Let C = current value in ``config.py``
  - Let S = current runtime value in settings JSON (e.g. changed via Telegram)

Rule:
  - If ``C == B`` (config.py field was NOT manually edited) AND ``S != B``
    (settings JSON changed via Telegram), surgically update that field in
    ``config.py`` (preserving all comments, formatting, and untouched sections)
    and refresh ``config_baseline`` in the settings JSON.
  - If ``C != B`` (config.py was manually edited), leave ``config.py`` untouched
    so the manual edit takes precedence on the next startup.
"""
import argparse
import ast
import copy
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from core.alt_schedule import (
    ALT_DONATE_RMD_SETTING_KEY,
    DEFAULT_ALT_DONATE_ENABLED,
    DEFAULT_ALT_DONATE_RMD_COUNT,
    _extract_raw_account_donate_dict,
    _extract_raw_account_dsb_dict,
    _extract_raw_account_vs_dict,
    normalize_alt_donate_config,
)
from core.atomic_io import atomic_write_json, atomic_write_text
from core.gather_levels import (
    DEFAULT_GATHER_LEVELS,
    extract_gather_levels,
    has_gather_level_config,
    parse_gather_level_range,
)

SIMPLE_AND_GATHER_TASKS = (
    'help',
    'dig',
    'lucky_gift',
    'congratulations',
    'gather',
    'alliance_gather',
)
DEFAULT_RALLY_DS_NAME = '鐵血戰車'
DEFAULT_ALLIANCE_GATHER_SQUADS = [2, 3, 4]
DEFAULT_ZB_ANY_SQUAD_MAX_LEVEL = 60
_DEFAULT_RALLY_LEVELS = {
    'DE': [1, 18],
    'DS': [30, 30],
    'DW': [220, 220],
    'ZB': 80,
}
_DEFAULT_RALLY_SQUADS = {
    'DE': [2, 3],
    'DS': [2, 3],
    'DW': [1],
    'ZB': [1],
}


def _values_equal(a: Any, b: Any) -> bool:
    """Canonical equality tolerant of int/float (e.g. 3 == 3.0) and list/tuple."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-9
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_values_equal(a[k], b[k]) for k in a)
    return a == b


def _normalize_level_value(val: Any) -> Any:
    """Normalize rally level to match BotEngine representation ([min, max] or int)."""
    if isinstance(val, (list, tuple)) and len(val) == 2:
        try:
            return [int(val[0]), int(val[1])]
        except (TypeError, ValueError):
            return val
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    return val


def _format_python_literal(val: Any, indent_str: str = '') -> str:
    """Format a Python config value cleanly with single quotes for strings."""
    if isinstance(val, bool):
        return 'True' if val else 'False'
    if val is None:
        return 'None'
    if isinstance(val, int):
        return repr(val)
    if isinstance(val, float):
        return repr(val)
    if isinstance(val, str):
        return repr(val)
    if isinstance(val, list):
        inner = ', '.join(_format_python_literal(item) for item in val)
        return f'[{inner}]'
    if isinstance(val, tuple):
        if len(val) == 1:
            return f'({_format_python_literal(val[0])},)'
        inner = ', '.join(_format_python_literal(item) for item in val)
        return f'({inner})'
    if isinstance(val, dict):
        if not val:
            return '{}'
        if len(val) <= 2 and all(not isinstance(v, (dict, list)) for v in val.values()):
            inner = ', '.join(
                f'{repr(k)}: {_format_python_literal(v)}' for k, v in val.items()
            )
            return '{' + inner + '}'
        child_indent = indent_str + '    '
        body = '\n'.join(
            f'{child_indent}{repr(k)}: {_format_python_literal(v, child_indent)},'
            for k, v in val.items()
        )
        return '{\n' + body + '\n' + indent_str + '}'
    return repr(val)


class _SourceSpanIndex:
    """Maps AST (lineno, utf8_byte_col) positions to exact Python string char offsets."""

    def __init__(self, source: str):
        self.source = source
        self.lines = source.splitlines(keepends=True)
        self.line_starts: List[int] = []
        pos = 0
        for line in self.lines:
            self.line_starts.append(pos)
            pos += len(line)
        self.line_starts.append(pos)

    def offset(self, lineno: int, byte_col: int) -> int:
        line_idx = lineno - 1
        line_str = self.lines[line_idx]
        line_bytes = line_str.encode('utf-8')
        char_col = len(line_bytes[:byte_col].decode('utf-8'))
        return self.line_starts[line_idx] + char_col

    def node_span(self, node: ast.AST) -> Tuple[int, int]:
        return (
            self.offset(node.lineno, node.col_offset),
            self.offset(node.end_lineno, node.end_col_offset),
        )

    def line_indent(self, lineno: int) -> str:
        line_str = self.lines[lineno - 1]
        return line_str[: len(line_str) - len(line_str.lstrip(' \t'))]


def _literal_eval_safe(node: Optional[ast.AST]) -> Tuple[bool, Any]:
    if node is None:
        return False, None
    try:
        return True, ast.literal_eval(node)
    except Exception:
        return False, None


def _partial_literal_eval(node: Optional[ast.AST]) -> Tuple[bool, Any]:
    """Evaluate AST literals; for dicts, keep literal entries even if sibling values are non-literal."""
    ok, val = _literal_eval_safe(node)
    if ok:
        return True, val
    if isinstance(node, ast.Dict):
        out: Dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                continue
            k_ok, k_val = _literal_eval_safe(k_node)
            if not k_ok:
                continue
            v_ok, v_val = _partial_literal_eval(v_node)
            if v_ok:
                out[k_val] = v_val
        return True, out
    if isinstance(node, (ast.List, ast.Tuple)):
        items = []
        for elt in node.elts:
            e_ok, e_val = _partial_literal_eval(elt)
            if not e_ok:
                return False, None
            items.append(e_val)
        return True, (tuple(items) if isinstance(node, ast.Tuple) else items)
    return False, None


def _find_top_level_assign(tree: ast.Module, name: str) -> Optional[ast.AST]:
    for stmt in reversed(tree.body):
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == name
            and stmt.value is not None
        ):
            return stmt.value
    return None


def _find_dict_entry(
    dict_node: ast.Dict,
    key: str,
    *,
    case_insensitive: bool = False,
) -> Optional[Tuple[int, ast.AST, ast.AST]]:
    target = key.strip().lower() if case_insensitive else key
    for idx, (k_node, v_node) in enumerate(zip(dict_node.keys, dict_node.values)):
        if k_node is None:
            continue
        ok, k_val = _literal_eval_safe(k_node)
        if not ok or not isinstance(k_val, str):
            continue
        cand = k_val.strip().lower() if case_insensitive else k_val
        if cand == target:
            return idx, k_node, v_node
    return None


def _find_account_dict_node(
    tree: ast.Module,
    *,
    user_id: Optional[str] = None,
    mode: Optional[str] = None,
    account_index: Optional[int] = None,
) -> Optional[ast.Dict]:
    accounts_node = _find_top_level_assign(tree, 'ACCOUNTS')
    if not isinstance(accounts_node, (ast.List, ast.Tuple)):
        return None
    if account_index is not None:
        if 0 <= account_index < len(accounts_node.elts):
            elt = accounts_node.elts[account_index]
            if isinstance(elt, ast.Dict):
                return elt
        return None
    norm_uid = str(user_id).strip() if user_id is not None else None
    for elt in accounts_node.elts:
        if not isinstance(elt, ast.Dict):
            continue
        ok_uid, acc_uid = _literal_eval_safe(
            (_find_dict_entry(elt, 'user_id') or (None, None, None))[2]
        )
        ok_mode, acc_mode = _literal_eval_safe(
            (_find_dict_entry(elt, 'mode') or (None, None, None))[2]
        )
        eff_mode = str(acc_mode or 'main').strip().lower() if ok_mode else 'main'
        if mode is not None and eff_mode != mode.lower():
            continue
        if norm_uid is not None:
            if not ok_uid or str(acc_uid).strip() != norm_uid:
                continue
        return elt
    return None


def _resolve_nested_dict_node(
    root: ast.Dict,
    path: Sequence[str],
    *,
    case_insensitive_keys: Sequence[bool] = (),
) -> Optional[ast.Dict]:
    cur: ast.AST = root
    for i, key in enumerate(path):
        if not isinstance(cur, ast.Dict):
            return None
        ci = bool(case_insensitive_keys[i]) if i < len(case_insensitive_keys) else False
        found = _find_dict_entry(cur, key, case_insensitive=ci)
        if found is None:
            return None
        cur = found[2]
    return cur if isinstance(cur, ast.Dict) else None


def _replace_dict_value_in_source(
    source: str,
    dict_node: ast.Dict,
    key: str,
    new_value: Any,
    *,
    case_insensitive: bool = False,
) -> str:
    """Replace an existing key's value or cleanly insert a new key into ``dict_node``."""
    span_idx = _SourceSpanIndex(source)
    found = _find_dict_entry(dict_node, key, case_insensitive=case_insensitive)
    if found is not None:
        _, k_node, v_node = found
        val_start, val_end = span_idx.node_span(v_node)
        key_indent = span_idx.line_indent(k_node.lineno)
        formatted = _format_python_literal(new_value, key_indent)
        return source[:val_start] + formatted + source[val_end:]

    # Key does not exist yet: insert cleanly before the closing '}' of dict_node.
    dict_start, dict_end = span_idx.node_span(dict_node)
    dict_text = source[dict_start:dict_end]
    multiline = '\n' in dict_text
    if not multiline:
        inner = dict_text[1:-1].strip()
        formatted = _format_python_literal(new_value)
        if not inner:
            replacement = '{' + f'{repr(key)}: {formatted}' + '}'
        else:
            sep = '' if inner.endswith(',') else ','
            replacement = '{' + f'{inner}{sep} {repr(key)}: {formatted}' + '}'
        return source[:dict_start] + replacement + source[dict_end:]

    # Multi-line dict: determine indentation from existing keys or parent indent + 4 spaces.
    if dict_node.keys and dict_node.keys[-1] is not None:
        entry_indent = span_idx.line_indent(dict_node.keys[-1].lineno)
    else:
        entry_indent = span_idx.line_indent(dict_node.lineno) + '    '

    formatted = _format_python_literal(new_value, entry_indent)
    new_line = f'{entry_indent}{repr(key)}: {formatted},\n'

    # Insert cleanly before the closing '}' of dict_node (never outside it).
    close_brace_pos = dict_end - 1
    if dict_node.values:
        last_val = dict_node.values[-1]
        _, last_val_end = span_idx.node_span(last_val)
        if last_val.end_lineno == dict_node.end_lineno:
            # Closing '}' shares the same line as the last value: break before '}'
            # so the new key stays inside dict_node rather than leaking to parent.
            between = source[last_val_end:close_brace_pos]
            brace_indent = span_idx.line_indent(dict_node.lineno)
            if ',' not in between:
                prefix = source[:last_val_end] + ','
            else:
                prefix = source[:last_val_end]
            tail_between = between.rstrip(' \t')
            return prefix + tail_between + '\n' + new_line + brace_indent + source[close_brace_pos:]

        last_line_end = span_idx.line_starts[last_val.end_lineno]
        # Check whether there is a comma between last_val_end and any comment / end of line
        tail_on_line = source[last_val_end:last_line_end]
        code_part = tail_on_line.split('#', 1)[0]
        if ',' not in code_part:
            # Insert a comma right after last_val_end before adding the new entry on next line
            source = source[:last_val_end] + ',' + source[last_val_end:]
            last_line_end += 1
        return source[:last_line_end] + new_line + source[last_line_end:]

    # Empty multi-line dict: insert right before the closing brace
    close_line_start = span_idx.line_starts[dict_node.end_lineno - 1]
    if source[close_line_start:close_brace_pos].strip() == '':
        return source[:close_line_start] + new_line + source[close_line_start:]
    brace_indent = span_idx.line_indent(dict_node.lineno)
    return source[:close_brace_pos] + '\n' + new_line + brace_indent + source[close_brace_pos:]


def _delete_dict_key_in_source(
    source: str,
    dict_node: ast.Dict,
    key: str,
    *,
    case_insensitive: bool = False,
) -> str:
    """Remove an existing key-value entry from ``dict_node`` cleanly."""
    span_idx = _SourceSpanIndex(source)
    found = _find_dict_entry(dict_node, key, case_insensitive=case_insensitive)
    if found is None:
        return source
    _, k_node, v_node = found
    k_start, _ = span_idx.node_span(k_node)
    _, v_end = span_idx.node_span(v_node)

    # If the entry occupies full line(s) by itself, delete those line(s) cleanly.
    start_line_pos = span_idx.line_starts[k_node.lineno - 1]
    end_line_pos = span_idx.line_starts[v_node.end_lineno]
    before_key = source[start_line_pos:k_start]
    after_val = source[v_end:end_line_pos]
    after_code = after_val.split('#', 1)[0].strip()
    if before_key.strip() == '' and after_code in ('', ','):
        return source[:start_line_pos] + source[end_line_pos:]

    # Single-line dict entry: remove key: val and adjacent comma/space.
    del_start = k_start
    del_end = v_end
    while del_end < len(source) and source[del_end] in ' \t':
        del_end += 1
    if del_end < len(source) and source[del_end] == ',':
        del_end += 1
        while del_end < len(source) and source[del_end] in ' \t':
            del_end += 1
    else:
        # Possibly trailing entry without comma: strip preceding comma if any
        scan = del_start - 1
        while scan >= 0 and source[scan] in ' \t':
            scan -= 1
        if scan >= 0 and source[scan] == ',':
            del_start = scan
    return source[:del_start] + source[del_end:]


def _apply_path_update(
    source: str,
    *,
    user_id: Optional[str] = None,
    mode: Optional[str] = None,
    account_index: Optional[int] = None,
    dict_path: Sequence[str],
    key: str,
    new_value: Any,
    case_insensitive_path: Sequence[bool] = (),
    case_insensitive_key: bool = False,
    ensure_parent_dicts: bool = False,
) -> Tuple[str, bool]:
    """Re-parse ``source``, locate target dict under ACCOUNTS entry, and update ``key``."""
    tree = ast.parse(source)
    acc_node = _find_account_dict_node(
        tree, user_id=user_id, mode=mode, account_index=account_index
    )
    if acc_node is None:
        return source, False

    if ensure_parent_dicts and dict_path:
        for depth in range(len(dict_path)):
            prefix = dict_path[:depth]
            parent_key = dict_path[depth]
            ci_prefix = case_insensitive_path[:depth]
            ci_cur = bool(case_insensitive_path[depth]) if depth < len(case_insensitive_path) else False
            parent_dict = _resolve_nested_dict_node(
                acc_node, prefix, case_insensitive_keys=ci_prefix
            )
            if parent_dict is None:
                return source, False
            if _find_dict_entry(parent_dict, parent_key, case_insensitive=ci_cur) is None:
                # Build nested dict directly at the missing level
                nested: Any = {key: new_value}
                for rem_k in reversed(dict_path[depth + 1 :]):
                    nested = {rem_k: nested}
                new_source = _replace_dict_value_in_source(
                    source, parent_dict, parent_key, nested, case_insensitive=ci_cur
                )
                return new_source, True

    target_dict = _resolve_nested_dict_node(
        acc_node, dict_path, case_insensitive_keys=case_insensitive_path
    )
    if target_dict is None:
        return source, False
    new_source = _replace_dict_value_in_source(
        source, target_dict, key, new_value, case_insensitive=case_insensitive_key
    )
    return new_source, True


def _apply_path_delete(
    source: str,
    *,
    user_id: Optional[str] = None,
    mode: Optional[str] = None,
    account_index: Optional[int] = None,
    dict_path: Sequence[str],
    key: str,
    case_insensitive_path: Sequence[bool] = (),
    case_insensitive_key: bool = False,
) -> Tuple[str, bool]:
    tree = ast.parse(source)
    acc_node = _find_account_dict_node(
        tree, user_id=user_id, mode=mode, account_index=account_index
    )
    if acc_node is None:
        return source, False
    target_dict = _resolve_nested_dict_node(
        acc_node, dict_path, case_insensitive_keys=case_insensitive_path
    )
    if target_dict is None:
        return source, False
    if _find_dict_entry(target_dict, key, case_insensitive=case_insensitive_key) is None:
        return source, False
    new_source = _delete_dict_key_in_source(
        source, target_dict, key, case_insensitive=case_insensitive_key
    )
    return new_source, True


def _eval_config_snapshot(source: str) -> Tuple[str, List[Tuple[int, dict]]]:
    """Safely extract literal RALLY_DS_NAME and (index, account_dict) entries from config.py AST."""
    tree = ast.parse(source)
    ok_ds, raw_ds = _literal_eval_safe(_find_top_level_assign(tree, 'RALLY_DS_NAME'))
    global_ds_name = (
        str(raw_ds).strip() if (ok_ds and isinstance(raw_ds, str) and raw_ds.strip()) else DEFAULT_RALLY_DS_NAME
    )
    accounts_node = _find_top_level_assign(tree, 'ACCOUNTS')
    accounts: List[Tuple[int, dict]] = []
    if isinstance(accounts_node, (ast.List, ast.Tuple)):
        for idx, elt in enumerate(accounts_node.elts):
            if not isinstance(elt, ast.Dict):
                continue
            ok, val = _partial_literal_eval(elt)
            if ok and isinstance(val, dict):
                accounts.append((idx, val))
    return global_ds_name, accounts


def _get_rally_subdict(acc: dict, monster: str) -> Optional[Tuple[str, dict]]:
    tasks = acc.get('tasks')
    if not isinstance(tasks, dict):
        return None
    rally = tasks.get('rally')
    if not isinstance(rally, dict):
        return None
    for k, v in rally.items():
        if str(k).strip().upper() == monster.upper() and isinstance(v, dict):
            return k, v
    return None


def _find_pref_in_list(prefs: Any, monster: str) -> Optional[dict]:
    if not isinstance(prefs, list):
        return None
    for p in prefs:
        if isinstance(p, dict) and str(p.get('name', '')).strip().upper() == monster.upper():
            return p
    return None


def _extract_main_account_field_from_config(
    acc: dict,
    global_ds_name: str,
) -> dict:
    """Compute canonical field values matching BotEngine._settings_fields_snapshot_locked()."""
    tasks = acc.get('tasks') if isinstance(acc.get('tasks'), dict) else {}
    has_tasks = isinstance(acc.get('tasks'), dict)

    # Task enabled flags
    task_enabled: Dict[str, bool] = {}
    legacy_enabled = acc.get('enabled_tasks')
    legacy_set = set(legacy_enabled) if isinstance(legacy_enabled, (list, tuple, set)) else None
    for tname in SIMPLE_AND_GATHER_TASKS:
        if has_tasks and tname in tasks:
            raw_t = tasks[tname]
            if isinstance(raw_t, bool):
                task_enabled[tname] = raw_t
            elif isinstance(raw_t, dict) and 'enabled' in raw_t:
                task_enabled[tname] = bool(raw_t['enabled'])
            elif isinstance(raw_t, dict):
                task_enabled[tname] = (tname in legacy_set) if legacy_set is not None else True
            else:
                task_enabled[tname] = (tname != 'alliance_gather')
        elif legacy_set is not None:
            task_enabled[tname] = tname in legacy_set
        else:
            task_enabled[tname] = (tname != 'alliance_gather')

    # Dig strategy
    dig_cfg = tasks.get('dig') if isinstance(tasks.get('dig'), dict) else {}
    dig_strategy = (
        dig_cfg.get('strategy')
        if dig_cfg.get('strategy') is not None
        else (
            dig_cfg.get('dig_strategy')
            if dig_cfg.get('dig_strategy') is not None
            else acc.get('dig_strategy', 'check_and_tap')
        )
    )

    # Gather
    t_gather = tasks.get('gather') if isinstance(tasks.get('gather'), dict) else {}
    l_gp = acc.get('gather_preference') if isinstance(acc.get('gather_preference'), dict) else {}
    gather_squads = list(
        t_gather.get('squads')
        if t_gather.get('squads') is not None
        else (l_gp.get('squads') if l_gp.get('squads') is not None else acc.get('gather_squads', [2, 3]))
    )
    if has_gather_level_config(t_gather):
        gather_levels = extract_gather_levels(t_gather, default=DEFAULT_GATHER_LEVELS) or list(DEFAULT_GATHER_LEVELS)
    elif has_gather_level_config(l_gp):
        gather_levels = extract_gather_levels(l_gp, default=DEFAULT_GATHER_LEVELS) or list(DEFAULT_GATHER_LEVELS)
    elif acc.get('gather_levels') is not None:
        gather_levels = (
            extract_gather_levels({'levels': acc['gather_levels']}, default=DEFAULT_GATHER_LEVELS)
            or list(DEFAULT_GATHER_LEVELS)
        )
    else:
        gather_levels = list(DEFAULT_GATHER_LEVELS)
    monday_gather = bool(
        t_gather['monday_gather'] if 'monday_gather' in t_gather
        else (l_gp['monday_gather'] if 'monday_gather' in l_gp else acc.get('monday_gather', False))
    )
    pause_gather_sat = bool(
        t_gather['pause_sat'] if 'pause_sat' in t_gather
        else (l_gp['pause_sat'] if 'pause_sat' in l_gp else acc.get('pause_gather_sat', True))
    )
    daily_gather_recall = bool(
        t_gather['daily_recall'] if 'daily_recall' in t_gather
        else (l_gp['daily_recall'] if 'daily_recall' in l_gp else acc.get('daily_gather_recall', True))
    )

    # Alliance gather (matches BotEngine DEFAULT_ALLIANCE_GATHER_SQUADS = [2, 3, 4])
    t_ag = tasks.get('alliance_gather') if isinstance(tasks.get('alliance_gather'), dict) else {}
    raw_ag_sq = t_ag.get('squads') if t_ag.get('squads') is not None else acc.get('alliance_gather_squads')
    ag_squads = []
    if isinstance(raw_ag_sq, (list, tuple)):
        for s in raw_ag_sq:
            if not isinstance(s, bool) and isinstance(s, int) and s in (1, 2, 3, 4) and s not in ag_squads:
                ag_squads.append(s)
    if not ag_squads:
        ag_squads = list(DEFAULT_ALLIANCE_GATHER_SQUADS)

    # Donate
    raw_donate = tasks.get('donate') if has_tasks else None
    if isinstance(raw_donate, bool):
        daily_donate = raw_donate
    elif isinstance(raw_donate, dict) and 'enabled' in raw_donate:
        daily_donate = bool(raw_donate['enabled'])
    else:
        daily_donate = bool(acc.get('daily_alliance_donate', True))

    # Rally sub-tasks
    rally_sub: Dict[str, dict] = {}
    for m in ('DE', 'DS', 'DW', 'ZB'):
        found = _get_rally_subdict(acc, m)
        if found is not None:
            rally_sub[m] = dict(found[1])

    de_sub = rally_sub.get('DE', {})
    ds_sub = rally_sub.get('DS', {})
    dw_sub = rally_sub.get('DW', {})
    daily_dw_enabled = bool(dw_sub['daily_auto']) if 'daily_auto' in dw_sub else bool(acc.get('daily_dw', True))
    daily_de_enabled = bool(de_sub['daily_auto']) if 'daily_auto' in de_sub else bool(acc.get('daily_de', True))
    daily_de_target = int(de_sub.get('daily_target', acc.get('daily_de_target', 40)))
    daily_ds_target = int(ds_sub.get('daily_target', acc.get('daily_ds_target', 0)))
    raw_ds_name = ds_sub.get('monster_name') or ds_sub.get('ds_name') or acc.get('rally_ds_name')
    rally_ds_name = str(raw_ds_name).strip() if isinstance(raw_ds_name, str) and raw_ds_name.strip() else global_ds_name

    return {
        'has_tasks': has_tasks,
        'task_enabled': task_enabled,
        'dig_strategy': dig_strategy,
        'recover_mode': str(acc.get('recover', 'safe')).strip().lower(),
        'cycle_interval': float(acc.get('cycle_interval', 3.0)),
        'gather_squads': gather_squads,
        'gather_levels': gather_levels,
        'alliance_gather_squads': ag_squads,
        'monday_gather': monday_gather,
        'pause_gather_sat': pause_gather_sat,
        'daily_gather_recall': daily_gather_recall,
        'daily_dw_enabled': daily_dw_enabled,
        'daily_de_enabled': daily_de_enabled,
        'daily_de_target': daily_de_target,
        'daily_ds_target': daily_ds_target,
        'rally_ds_name': rally_ds_name,
        'daily_alliance_donate': daily_donate,
        'rally_sub': rally_sub,
    }


def _sync_main_account_settings(
    source: str,
    acc: dict,
    global_ds_name: str,
    settings_data: dict,
    *,
    account_index: Optional[int] = None,
) -> Tuple[str, dict, List[str]]:
    """Apply 3-way sync from one main account's settings JSON into config.py source."""
    baseline = settings_data.get('config_baseline')
    if not isinstance(baseline, dict):
        return source, settings_data, []

    uid = str(acc.get('user_id') or '').strip()
    cfg_view = _extract_main_account_field_from_config(acc, global_ds_name)
    if not cfg_view['has_tasks']:
        # Only unified tasks schema accounts are surgically synced for nested tasks.*
        return source, settings_data, []

    transient = settings_data.get('transient_auto_overrides')
    if not isinstance(transient, dict):
        transient = {}
    skip_dw_enabled = bool(transient.get('dw_active'))
    skip_de_enabled = bool(transient.get('de_active'))
    skip_gather_enabled = bool((skip_dw_enabled or skip_de_enabled) and transient.get('restore_gather'))
    skip_alliance_gather_enabled = bool(transient.get('restore_alliance_gather'))

    new_settings = copy.deepcopy(settings_data)
    new_baseline = new_settings['config_baseline']
    changes: List[str] = []

    def _try_sync_field(
        label: str,
        b_val: Any,
        c_val: Any,
        s_val: Any,
        *,
        dict_path: Sequence[str],
        key: str,
        write_value: Any = None,
        case_insensitive_path: Sequence[bool] = (),
        case_insensitive_key: bool = False,
        ensure_parent_dicts: bool = False,
        on_synced=None,
    ) -> None:
        nonlocal source
        if not _values_equal(c_val, b_val):
            return
        if _values_equal(s_val, b_val):
            return
        val_to_write = s_val if write_value is None else write_value
        updated_src, applied = _apply_path_update(
            source,
            user_id=uid,
            mode='main',
            account_index=account_index,
            dict_path=dict_path,
            key=key,
            new_value=val_to_write,
            case_insensitive_path=case_insensitive_path,
            case_insensitive_key=case_insensitive_key,
            ensure_parent_dicts=ensure_parent_dicts,
        )
        if applied:
            source = updated_src
            changes.append(f'{uid}.{label}: {b_val!r} -> {val_to_write!r}')
            if callable(on_synced):
                on_synced(s_val)

    # 1. Simple & gather task enabled flags
    b_tasks = baseline.get('enabled_tasks')
    s_tasks = settings_data.get('enabled_tasks')
    if isinstance(b_tasks, list) and isinstance(s_tasks, list):
        b_set = set(b_tasks)
        s_set = set(s_tasks)
        nb_set = set(new_baseline.get('enabled_tasks', []))
        for tname in SIMPLE_AND_GATHER_TASKS:
            if tname == 'gather' and skip_gather_enabled:
                continue
            if tname == 'alliance_gather' and skip_alliance_gather_enabled:
                continue
            t_raw = acc['tasks'].get(tname)
            b_on = tname in b_set
            c_on = cfg_view['task_enabled'][tname]
            s_on = tname in s_set
            if not _values_equal(c_on, b_on) or _values_equal(s_on, b_on):
                continue
            if isinstance(t_raw, bool):
                updated_src, applied = _apply_path_update(
                    source,
                    user_id=uid,
                    mode='main',
                    account_index=account_index,
                    dict_path=('tasks',),
                    key=tname,
                    new_value=s_on,
                )
            else:
                updated_src, applied = _apply_path_update(
                    source,
                    user_id=uid,
                    mode='main',
                    account_index=account_index,
                    dict_path=('tasks', tname),
                    key='enabled',
                    new_value=s_on,
                    ensure_parent_dicts=True,
                )
            if applied:
                source = updated_src
                changes.append(f'{uid}.tasks.{tname}.enabled: {b_on!r} -> {s_on!r}')
                if s_on:
                    nb_set.add(tname)
                else:
                    nb_set.discard(tname)
        new_baseline['enabled_tasks'] = sorted(nb_set)

    # 2. Top-level & gather & donate scalar/list fields
    if 'dig_strategy' in baseline and 'dig_strategy' in settings_data:
        raw_dig = acc['tasks'].get('dig')
        if raw_dig is None or isinstance(raw_dig, dict):
            _try_sync_field(
                'tasks.dig.strategy',
                baseline['dig_strategy'],
                cfg_view['dig_strategy'],
                settings_data['dig_strategy'],
                dict_path=('tasks', 'dig'),
                key='strategy',
                ensure_parent_dicts=True,
                on_synced=lambda v: new_baseline.__setitem__('dig_strategy', v),
            )

    if 'recover_mode' in baseline and 'recover_mode' in settings_data:
        _try_sync_field(
            'recover',
            baseline['recover_mode'],
            cfg_view['recover_mode'],
            settings_data['recover_mode'],
            dict_path=(),
            key='recover',
            on_synced=lambda v: new_baseline.__setitem__('recover_mode', v),
        )

    if 'cycle_interval' in baseline and 'cycle_interval' in settings_data:
        _try_sync_field(
            'cycle_interval',
            baseline['cycle_interval'],
            cfg_view['cycle_interval'],
            settings_data['cycle_interval'],
            dict_path=(),
            key='cycle_interval',
            on_synced=lambda v: new_baseline.__setitem__('cycle_interval', v),
        )

    raw_gather = acc['tasks'].get('gather')
    if raw_gather is None or isinstance(raw_gather, dict):
        t_gather = raw_gather if isinstance(raw_gather, dict) else {}
        gather_map = (
            ('gather_squads', 'squads'),
            ('monday_gather', 'monday_gather'),
            ('pause_gather_sat', 'pause_sat'),
            ('daily_gather_recall', 'daily_recall'),
        )
        for s_key, c_key in gather_map:
            if s_key in baseline and s_key in settings_data:
                _try_sync_field(
                    f'tasks.gather.{c_key}',
                    baseline[s_key],
                    cfg_view[s_key],
                    settings_data[s_key],
                    dict_path=('tasks', 'gather'),
                    key=c_key,
                    ensure_parent_dicts=True,
                    on_synced=lambda v, sk=s_key: new_baseline.__setitem__(sk, copy.deepcopy(v)),
                )

        if 'gather_levels' in baseline and 'gather_levels' in settings_data:
            b_lv = extract_gather_levels({'levels': baseline['gather_levels']}, default=None)
            s_lv = extract_gather_levels({'levels': settings_data['gather_levels']}, default=None)
            c_lv = cfg_view['gather_levels']
            if (
                b_lv is not None
                and s_lv is not None
                and _values_equal(c_lv, b_lv)
                and not _values_equal(s_lv, b_lv)
            ):
                rng = parse_gather_level_range(s_lv)
                if rng is not None:
                    lo, hi = rng
                    compact_lv = [lo, hi] if lo < hi else [lo]
                    uses_minmax = (
                        t_gather.get('min_level') is not None
                        and t_gather.get('max_level') is not None
                        and t_gather.get('levels') is None
                        and t_gather.get('level_range') is None
                        and t_gather.get('level') is None
                    )
                    if uses_minmax:
                        src1, app1 = _apply_path_update(
                            source,
                            user_id=uid,
                            mode='main',
                            account_index=account_index,
                            dict_path=('tasks', 'gather'),
                            key='min_level',
                            new_value=lo,
                            ensure_parent_dicts=True,
                        )
                        src2, app2 = _apply_path_update(
                            src1,
                            user_id=uid,
                            mode='main',
                            account_index=account_index,
                            dict_path=('tasks', 'gather'),
                            key='max_level',
                            new_value=hi,
                            ensure_parent_dicts=True,
                        )
                        if app1 and app2:
                            source = src2
                            changes.append(f'{uid}.tasks.gather.min/max_level: {b_lv!r} -> [{lo}, {hi}]')
                            new_baseline['gather_levels'] = list(s_lv)
                    else:
                        if t_gather.get('level_range') is not None and t_gather.get('levels') is None:
                            target_lv_key = 'level_range'
                        elif t_gather.get('level') is not None and t_gather.get('levels') is None:
                            target_lv_key = 'level'
                        else:
                            target_lv_key = 'levels'
                        _try_sync_field(
                            f'tasks.gather.{target_lv_key}',
                            b_lv,
                            c_lv,
                            s_lv,
                            dict_path=('tasks', 'gather'),
                            key=target_lv_key,
                            write_value=compact_lv,
                            ensure_parent_dicts=True,
                            on_synced=lambda v: new_baseline.__setitem__('gather_levels', copy.deepcopy(v)),
                        )

    if 'alliance_gather_squads' in baseline and 'alliance_gather_squads' in settings_data:
        raw_ag = acc['tasks'].get('alliance_gather')
        if raw_ag is None or isinstance(raw_ag, dict):
            _try_sync_field(
                'tasks.alliance_gather.squads',
                baseline['alliance_gather_squads'],
                cfg_view['alliance_gather_squads'],
                settings_data['alliance_gather_squads'],
                dict_path=('tasks', 'alliance_gather'),
                key='squads',
                ensure_parent_dicts=True,
                on_synced=lambda v: new_baseline.__setitem__('alliance_gather_squads', copy.deepcopy(v)),
            )

    if 'daily_alliance_donate' in baseline and 'daily_alliance_donate' in settings_data:
        raw_donate = acc['tasks'].get('donate')
        if raw_donate is None or isinstance(raw_donate, dict):
            _try_sync_field(
                'tasks.donate.enabled',
                baseline['daily_alliance_donate'],
                cfg_view['daily_alliance_donate'],
                settings_data['daily_alliance_donate'],
                dict_path=('tasks', 'donate'),
                key='enabled',
                ensure_parent_dicts=True,
                on_synced=lambda v: new_baseline.__setitem__('daily_alliance_donate', v),
            )
        elif isinstance(raw_donate, bool):
            _try_sync_field(
                'tasks.donate',
                baseline['daily_alliance_donate'],
                cfg_view['daily_alliance_donate'],
                settings_data['daily_alliance_donate'],
                dict_path=('tasks',),
                key='donate',
                on_synced=lambda v: new_baseline.__setitem__('daily_alliance_donate', v),
            )

    # 3. Rally sub-tasks (DE, DS, DW, ZB)
    b_rally = baseline.get('rally_preference')
    s_rally = settings_data.get('rally_preference')
    nb_rally = new_baseline.get('rally_preference')
    if isinstance(b_rally, list) and isinstance(s_rally, list) and isinstance(acc['tasks'].get('rally'), dict):
        for monster in ('DE', 'DS', 'DW', 'ZB'):
            found_sub = _get_rally_subdict(acc, monster)
            if found_sub is None:
                continue
            actual_mkey, c_sub = found_sub
            b_pref = _find_pref_in_list(b_rally, monster)
            s_pref = _find_pref_in_list(s_rally, monster)
            nb_pref = _find_pref_in_list(nb_rally, monster)
            if b_pref is None or s_pref is None:
                continue

            sub_path = ('tasks', 'rally', actual_mkey)
            ci_path = (False, False, True)

            # enabled (skip transient 11:00-12:30 auto-DW/DE overrides)
            if not (monster == 'DW' and skip_dw_enabled) and not (monster == 'DE' and skip_de_enabled):
                b_en = bool(b_pref.get('enabled', False))
                c_en = bool(c_sub.get('enabled', False))
                s_en = bool(s_pref.get('enabled', False))
                _try_sync_field(
                    f'tasks.rally.{monster}.enabled',
                    b_en,
                    c_en,
                    s_en,
                    dict_path=sub_path,
                    key='enabled',
                    case_insensitive_path=ci_path,
                    on_synced=lambda v, p=nb_pref: p.__setitem__('enabled', v) if p is not None else None,
                )

            # level
            if 'level' in b_pref and 'level' in s_pref:
                b_lv = _normalize_level_value(b_pref['level'])
                c_lv = _normalize_level_value(c_sub.get('level', _DEFAULT_RALLY_LEVELS[monster]))
                s_lv = _normalize_level_value(s_pref['level'])
                _try_sync_field(
                    f'tasks.rally.{monster}.level',
                    b_lv,
                    c_lv,
                    s_lv,
                    dict_path=sub_path,
                    key='level',
                    case_insensitive_path=ci_path,
                    on_synced=lambda v, p=nb_pref: p.__setitem__('level', copy.deepcopy(v)) if p is not None else None,
                )

            # squads
            if 'squads' in b_pref and 'squads' in s_pref:
                raw_c_sq = c_sub.get('squads', _DEFAULT_RALLY_SQUADS[monster])
                c_sq = list(raw_c_sq) if isinstance(raw_c_sq, (list, tuple)) else list(_DEFAULT_RALLY_SQUADS[monster])
                _try_sync_field(
                    f'tasks.rally.{monster}.squads',
                    list(b_pref['squads']),
                    c_sq,
                    list(s_pref['squads']),
                    dict_path=sub_path,
                    key='squads',
                    case_insensitive_path=ci_path,
                    on_synced=lambda v, p=nb_pref: p.__setitem__('squads', copy.deepcopy(v)) if p is not None else None,
                )

            # whitelist
            if 'whitelist' in b_pref and 'whitelist' in s_pref:
                raw_c_wl = c_sub.get('whitelist', [])
                c_wl = list(raw_c_wl) if isinstance(raw_c_wl, (list, tuple)) else []
                _try_sync_field(
                    f'tasks.rally.{monster}.whitelist',
                    list(b_pref['whitelist']),
                    c_wl,
                    list(s_pref['whitelist']),
                    dict_path=sub_path,
                    key='whitelist',
                    case_insensitive_path=ci_path,
                    on_synced=lambda v, p=nb_pref: p.__setitem__('whitelist', copy.deepcopy(v)) if p is not None else None,
                )

            # Monster-specific fields
            if monster == 'DE':
                if 'daily_de_enabled' in baseline and 'daily_de_enabled' in settings_data:
                    def _sync_de_auto(v, p=nb_pref):
                        new_baseline['daily_de_enabled'] = v
                        if p is not None and 'daily_auto' in p:
                            p['daily_auto'] = v
                    _try_sync_field(
                        'tasks.rally.DE.daily_auto',
                        bool(baseline['daily_de_enabled']),
                        cfg_view['daily_de_enabled'],
                        bool(settings_data['daily_de_enabled']),
                        dict_path=sub_path,
                        key='daily_auto',
                        case_insensitive_path=ci_path,
                        on_synced=_sync_de_auto,
                    )
                if 'daily_de_target' in baseline and 'daily_de_target' in settings_data:
                    def _sync_de_target(v, p=nb_pref):
                        new_baseline['daily_de_target'] = v
                        if p is not None and 'daily_target' in p:
                            p['daily_target'] = v
                    _try_sync_field(
                        'tasks.rally.DE.daily_target',
                        int(baseline['daily_de_target']),
                        cfg_view['daily_de_target'],
                        int(settings_data['daily_de_target']),
                        dict_path=sub_path,
                        key='daily_target',
                        case_insensitive_path=ci_path,
                        on_synced=_sync_de_target,
                    )
            elif monster == 'DS':
                if 'daily_ds_target' in baseline and 'daily_ds_target' in settings_data:
                    def _sync_ds_target(v, p=nb_pref):
                        new_baseline['daily_ds_target'] = v
                        if p is not None and 'daily_target' in p:
                            p['daily_target'] = v
                    _try_sync_field(
                        'tasks.rally.DS.daily_target',
                        int(baseline['daily_ds_target']),
                        cfg_view['daily_ds_target'],
                        int(settings_data['daily_ds_target']),
                        dict_path=sub_path,
                        key='daily_target',
                        case_insensitive_path=ci_path,
                        on_synced=_sync_ds_target,
                    )
                if 'rally_ds_name' in baseline and 'rally_ds_name' in settings_data:
                    ds_name_key = (
                        'ds_name'
                        if ('ds_name' in c_sub and 'monster_name' not in c_sub)
                        else 'monster_name'
                    )
                    _try_sync_field(
                        f'tasks.rally.DS.{ds_name_key}',
                        str(baseline['rally_ds_name']),
                        cfg_view['rally_ds_name'],
                        str(settings_data['rally_ds_name']),
                        dict_path=sub_path,
                        key=ds_name_key,
                        case_insensitive_path=ci_path,
                        on_synced=lambda v: new_baseline.__setitem__('rally_ds_name', v),
                    )
            elif monster == 'DW':
                if 'daily_dw_enabled' in baseline and 'daily_dw_enabled' in settings_data:
                    def _sync_dw_auto(v, p=nb_pref):
                        new_baseline['daily_dw_enabled'] = v
                        if p is not None and 'daily_auto' in p:
                            p['daily_auto'] = v
                    _try_sync_field(
                        'tasks.rally.DW.daily_auto',
                        bool(baseline['daily_dw_enabled']),
                        cfg_view['daily_dw_enabled'],
                        bool(settings_data['daily_dw_enabled']),
                        dict_path=sub_path,
                        key='daily_auto',
                        case_insensitive_path=ci_path,
                        on_synced=_sync_dw_auto,
                    )
            elif monster == 'ZB':
                if 'any_squad_max_level' in b_pref and 'any_squad_max_level' in s_pref:
                    raw_c_any = c_sub.get('any_squad_max_level', DEFAULT_ZB_ANY_SQUAD_MAX_LEVEL)
                    _try_sync_field(
                        'tasks.rally.ZB.any_squad_max_level',
                        int(b_pref['any_squad_max_level']),
                        int(raw_c_any),
                        int(s_pref['any_squad_max_level']),
                        dict_path=sub_path,
                        key='any_squad_max_level',
                        case_insensitive_path=ci_path,
                        on_synced=lambda v, p=nb_pref: p.__setitem__('any_squad_max_level', v) if p is not None else None,
                    )
                b_leads = b_pref.get('any_squad_lead_levels')
                s_leads = s_pref.get('any_squad_lead_levels')
                c_leads = c_sub.get('any_squad_lead_levels')
                if isinstance(b_leads, dict) and isinstance(s_leads, dict):
                    c_leads_eff = c_leads if isinstance(c_leads, dict) else {}
                    nb_leads = nb_pref.get('any_squad_lead_levels') if isinstance(nb_pref, dict) else None
                    lead_path = sub_path + ('any_squad_lead_levels',)
                    lead_ci = ci_path + (False,)

                    def _norm_lead_map(d: dict) -> Dict[str, Tuple[str, Any]]:
                        out: Dict[str, Tuple[str, Any]] = {}
                        for k, v in d.items():
                            nk = str(k).strip().lower()
                            if nk:
                                out[nk] = (str(k).strip(), v)
                        return out

                    b_map = _norm_lead_map(b_leads)
                    c_map = _norm_lead_map(c_leads_eff)
                    s_map = _norm_lead_map(s_leads)
                    all_norm_keys = list(dict.fromkeys(list(b_map) + list(c_map) + list(s_map)))
                    for norm_k in all_norm_keys:
                        in_b = norm_k in b_map
                        in_c = norm_k in c_map
                        in_s = norm_k in s_map
                        vb = b_map[norm_k][1] if in_b else None
                        vc = c_map[norm_k][1] if in_c else None
                        vs = s_map[norm_k][1] if in_s else None
                        if (in_c, vc) != (in_b, vb):
                            continue
                        if (in_s, vs) == (in_b, vb):
                            continue
                        display_name = (
                            s_map[norm_k][0]
                            if in_s
                            else (c_map[norm_k][0] if in_c else b_map[norm_k][0])
                        )
                        if in_s:
                            updated_src, applied = _apply_path_update(
                                source,
                                user_id=uid,
                                mode='main',
                                account_index=account_index,
                                dict_path=lead_path,
                                key=display_name,
                                new_value=vs,
                                case_insensitive_path=lead_ci,
                                case_insensitive_key=True,
                                ensure_parent_dicts=True,
                            )
                            if applied:
                                source = updated_src
                                old_desc = repr(vb) if in_b else '<absent>'
                                changes.append(
                                    f'{uid}.tasks.rally.ZB.any_squad_lead_levels[{display_name!r}]: {old_desc} -> {vs!r}'
                                )
                                if isinstance(nb_leads, dict):
                                    # Remove any differently-cased duplicate key first
                                    for old_k in [k for k in list(nb_leads) if str(k).strip().lower() == norm_k]:
                                        nb_leads.pop(old_k, None)
                                    nb_leads[display_name] = vs
                        else:
                            updated_src, applied = _apply_path_delete(
                                source,
                                user_id=uid,
                                mode='main',
                                account_index=account_index,
                                dict_path=lead_path,
                                key=display_name,
                                case_insensitive_path=lead_ci,
                                case_insensitive_key=True,
                            )
                            if applied:
                                source = updated_src
                                changes.append(
                                    f'{uid}.tasks.rally.ZB.any_squad_lead_levels[{display_name!r}]: {vb!r} -> <deleted>'
                                )
                                if isinstance(nb_leads, dict):
                                    for old_k in [k for k in list(nb_leads) if str(k).strip().lower() == norm_k]:
                                        nb_leads.pop(old_k, None)

        # Keep rally presence in enabled_tasks baseline consistent if any sub-task synced
        if isinstance(nb_rally, list) and isinstance(new_baseline.get('enabled_tasks'), list):
            any_nb_rally = any(bool(p.get('enabled', False)) for p in nb_rally if isinstance(p, dict))
            nb_tasks_set = set(new_baseline['enabled_tasks'])
            if any_nb_rally:
                nb_tasks_set.add('rally')
            else:
                nb_tasks_set.discard('rally')
            new_baseline['enabled_tasks'] = sorted(nb_tasks_set)

    return source, new_settings, changes


def _alt_section_dict_path(acc: dict, cfg_section: str) -> Tuple[str, ...]:
    """Return ('tasks', cfg_section) if already defined under acc['tasks'], else (cfg_section,)."""
    tasks = acc.get('tasks')
    if isinstance(tasks, dict) and isinstance(tasks.get(cfg_section), dict):
        return ('tasks', cfg_section)
    return (cfg_section,)


def _sync_alt_settings(
    source: str,
    alt_entries: Sequence[Tuple[int, dict]],
    alt_settings_data: dict,
) -> Tuple[str, dict, List[str]]:
    """Apply 3-way sync from logs_alt/alt_settings.json into alt ACCOUNTS entries in config.py."""
    baseline = alt_settings_data.get('config_baseline')
    if not isinstance(baseline, dict) or not alt_entries:
        return source, alt_settings_data, []

    alt_accounts = [acc for _, acc in alt_entries]
    donate_cfgs = [
        normalize_alt_donate_config(_extract_raw_account_donate_dict(a)) for a in alt_accounts
    ]

    new_settings = copy.deepcopy(alt_settings_data)
    new_baseline = new_settings['config_baseline']
    changes: List[str] = []

    bool_feature_map = (
        (
            'vs_records_enabled',
            'vs_records',
            any(bool(_extract_raw_account_vs_dict(a).get('enabled', False)) for a in alt_accounts),
        ),
        (
            'dsb_records_enabled',
            'dsb_records',
            any(bool(_extract_raw_account_dsb_dict(a).get('enabled', False)) for a in alt_accounts),
        ),
        (
            'donate_enabled',
            'donate',
            any(d['enabled'] for d in donate_cfgs) if donate_cfgs else DEFAULT_ALT_DONATE_ENABLED,
        ),
    )
    for s_key, cfg_section, c_val in bool_feature_map:
        b_val = baseline.get(s_key)
        s_val = alt_settings_data.get(s_key)
        if not isinstance(b_val, bool) or not isinstance(s_val, bool):
            continue
        if s_val == b_val or c_val != b_val:
            continue
        any_applied = False
        for acc_idx, acc in alt_entries:
            uid = str(acc.get('user_id') or '').strip()
            target_path = _alt_section_dict_path(acc, cfg_section)
            updated_src, applied = _apply_path_update(
                source,
                account_index=acc_idx,
                dict_path=target_path,
                key='enabled',
                new_value=s_val,
                ensure_parent_dicts=True,
            )
            if applied:
                source = updated_src
                any_applied = True
                label_path = '.'.join(target_path)
                changes.append(f'{uid or f"alt[{acc_idx}]"}.{label_path}.enabled: {b_val!r} -> {s_val!r}')
        if any_applied:
            new_baseline[s_key] = s_val

    # Integer alt donate rmd_count (/set alt rmd <N>)
    b_rmd = baseline.get(ALT_DONATE_RMD_SETTING_KEY)
    s_rmd = alt_settings_data.get(ALT_DONATE_RMD_SETTING_KEY)
    if (
        isinstance(b_rmd, int)
        and not isinstance(b_rmd, bool)
        and isinstance(s_rmd, int)
        and not isinstance(s_rmd, bool)
        and s_rmd != b_rmd
    ):
        c_rmd = donate_cfgs[0]['rmd_count'] if donate_cfgs else DEFAULT_ALT_DONATE_RMD_COUNT
        if c_rmd == b_rmd:
            any_applied = False
            for acc_idx, acc in alt_entries:
                uid = str(acc.get('user_id') or '').strip()
                target_path = _alt_section_dict_path(acc, 'donate')
                updated_src, applied = _apply_path_update(
                    source,
                    account_index=acc_idx,
                    dict_path=target_path,
                    key='rmd_count',
                    new_value=s_rmd,
                    ensure_parent_dicts=True,
                )
                if applied:
                    source = updated_src
                    any_applied = True
                    label_path = '.'.join(target_path)
                    changes.append(
                        f'{uid or f"alt[{acc_idx}]"}.{label_path}.rmd_count: {b_rmd!r} -> {s_rmd!r}'
                    )
            if any_applied:
                new_baseline[ALT_DONATE_RMD_SETTING_KEY] = s_rmd

    return source, new_settings, changes


def sync_settings_to_config(
    config_path: str,
    logs_dir: str,
    alt_logs_dir: str,
    *,
    dry_run: bool = False,
) -> dict:
    """Sync unchanged-in-config, changed-in-settings fields back into ``config_path``."""
    if not os.path.isfile(config_path):
        return {'status': 'missing_config', 'changes': [], 'dry_run': dry_run}

    with open(config_path, 'r', encoding='utf-8', newline='') as f:
        orig_source = f.read()

    has_bom = orig_source.startswith('\ufeff')
    if has_bom:
        orig_source = orig_source[1:]

    # Normalize internal newlines to \n during AST editing (also healing any
    # pre-existing \r\r\n corruption), and restore original newline style on write.
    has_crlf = '\r\n' in orig_source
    source = re.sub(r'\r+\n', '\n', orig_source).replace('\r', '\n')

    global_ds_name, indexed_accounts = _eval_config_snapshot(source)
    all_changes: List[str] = []
    settings_writes: List[Tuple[str, dict]] = []

    main_entries = [
        (idx, a) for idx, a in indexed_accounts if str(a.get('mode', 'main')).strip().lower() != 'alt'
    ]
    alt_entries = [
        (idx, a) for idx, a in indexed_accounts if str(a.get('mode', 'main')).strip().lower() == 'alt'
    ]

    for acc_idx, acc in main_entries:
        uid = str(acc.get('user_id') or '').strip()
        if not uid:
            continue
        uid_slug = uid.replace('/', '_').replace('\\', '_')
        settings_path = os.path.join(logs_dir, f'settings_{uid_slug}.json')
        if not os.path.isfile(settings_path):
            continue
        try:
            with open(settings_path, 'r', encoding='utf-8') as f:
                s_data = json.load(f)
        except Exception:
            continue
        if not isinstance(s_data, dict):
            continue
        source, updated_s_data, acc_changes = _sync_main_account_settings(
            source, acc, global_ds_name, s_data, account_index=acc_idx
        )
        if acc_changes:
            all_changes.extend(acc_changes)
            settings_writes.append((settings_path, updated_s_data))

    alt_settings_path = os.path.join(alt_logs_dir, 'alt_settings.json')
    if alt_entries and os.path.isfile(alt_settings_path):
        try:
            with open(alt_settings_path, 'r', encoding='utf-8') as f:
                alt_s_data = json.load(f)
        except Exception:
            alt_s_data = None
        if isinstance(alt_s_data, dict):
            source, updated_alt_data, alt_changes = _sync_alt_settings(
                source, alt_entries, alt_s_data
            )
            if alt_changes:
                all_changes.extend(alt_changes)
                settings_writes.append((alt_settings_path, updated_alt_data))

    if not all_changes:
        return {'status': 'up_to_date', 'changes': [], 'dry_run': dry_run}

    # Validate resulting Python syntax before writing anything!
    ast.parse(source)

    if not dry_run:
        out_text = source.replace('\n', '\r\n') if has_crlf else source
        if has_bom:
            out_text = '\ufeff' + out_text
        atomic_write_text(
            os.path.abspath(config_path),
            out_text,
            prefix='.config_sync_',
            suffix='.tmp',
            newline='',
        )
        for spath, sdata in settings_writes:
            atomic_write_json(
                os.path.abspath(spath),
                sdata,
                indent=2,
                ensure_ascii=False,
                prefix='.settings_sync_',
                suffix='.tmp',
            )

    return {'status': 'synced', 'changes': all_changes, 'dry_run': dry_run}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='3-way sync runtime settings JSON changes back into config.py.'
    )
    parser.add_argument(
        '--config',
        default=os.path.join(_REPO_ROOT, 'config.py'),
        help='Path to config.py (default: repo root config.py).',
    )
    parser.add_argument(
        '--logs-dir',
        default=os.path.join(_REPO_ROOT, 'logs'),
        help='Directory containing settings_<user_id>.json (default: logs/).',
    )
    parser.add_argument(
        '--alt-logs-dir',
        default=os.path.join(_REPO_ROOT, 'logs_alt'),
        help='Directory containing alt_settings.json (default: logs_alt/).',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Preview fields that would be synced without modifying files.',
    )
    args = parser.parse_args(argv)

    result = sync_settings_to_config(
        config_path=args.config,
        logs_dir=args.logs_dir,
        alt_logs_dir=args.alt_logs_dir,
        dry_run=args.dry_run,
    )
    changes = result.get('changes') or []
    prefix = '[sync-config][dry-run]' if args.dry_run else '[sync-config]'
    if not changes:
        print(f'{prefix} No settings changes to sync into config.py.')
        return 0
    print(f'{prefix} Synced {len(changes)} field(s) from settings JSON into config.py:')
    for item in changes:
        print(f'  - {item}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
