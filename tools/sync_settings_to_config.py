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
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from core.atomic_io import atomic_write_json, atomic_write_text

SIMPLE_AND_GATHER_TASKS = (
    'help',
    'dig',
    'lucky_gift',
    'congratulations',
    'gather',
    'alliance_gather',
)
DEFAULT_RALLY_DS_NAME = '鐵血戰車'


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


def _find_top_level_assign(tree: ast.Module, name: str) -> Optional[ast.AST]:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return stmt.value
    return None


def _find_dict_entry(
    dict_node: ast.Dict,
    key: str,
    *,
    case_insensitive: bool = False,
) -> Optional[Tuple[int, ast.AST, ast.AST]]:
    target = key.lower() if case_insensitive else key
    for idx, (k_node, v_node) in enumerate(zip(dict_node.keys, dict_node.values)):
        if k_node is None:
            continue
        ok, k_val = _literal_eval_safe(k_node)
        if not ok or not isinstance(k_val, str):
            continue
        cand = k_val.lower() if case_insensitive else k_val
        if cand == target:
            return idx, k_node, v_node
    return None


def _find_account_dict_node(
    tree: ast.Module,
    *,
    user_id: Optional[str] = None,
    mode: Optional[str] = None,
) -> Optional[ast.Dict]:
    accounts_node = _find_top_level_assign(tree, 'ACCOUNTS')
    if not isinstance(accounts_node, (ast.List, ast.Tuple)):
        return None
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
        if user_id is not None:
            if not ok_uid or str(acc_uid) != str(user_id):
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

    # Insert right after the last entry's line (or before the closing '}' line).
    if dict_node.values:
        last_val = dict_node.values[-1]
        _, last_val_end = span_idx.node_span(last_val)
        last_line_end = span_idx.line_starts[last_val.end_lineno]
        # Check whether there is a comma between last_val_end and any comment / end of line
        tail_on_line = source[last_val_end:last_line_end]
        code_part = tail_on_line.split('#', 1)[0]
        if ',' not in code_part:
            # Insert a comma right after last_val_end before adding the new entry on next line
            source = source[:last_val_end] + ',' + source[last_val_end:]
            last_line_end += 1
        return source[:last_line_end] + new_line + source[last_line_end:]

    # Empty multi-line dict: insert right before the closing brace line
    close_line_start = span_idx.line_starts[dict_node.end_lineno - 1]
    return source[:close_line_start] + new_line + source[close_line_start:]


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
    dict_path: Sequence[str],
    key: str,
    new_value: Any,
    case_insensitive_path: Sequence[bool] = (),
    case_insensitive_key: bool = False,
    ensure_parent_dicts: bool = False,
) -> Tuple[str, bool]:
    """Re-parse ``source``, locate target dict under ACCOUNTS entry, and update ``key``."""
    tree = ast.parse(source)
    acc_node = _find_account_dict_node(tree, user_id=user_id, mode=mode)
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
    dict_path: Sequence[str],
    key: str,
    case_insensitive_path: Sequence[bool] = (),
    case_insensitive_key: bool = False,
) -> Tuple[str, bool]:
    tree = ast.parse(source)
    acc_node = _find_account_dict_node(tree, user_id=user_id, mode=mode)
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


def _eval_config_snapshot(source: str) -> Tuple[str, List[dict]]:
    """Safely extract literal RALLY_DS_NAME and ACCOUNTS from config.py AST."""
    tree = ast.parse(source)
    ok_ds, raw_ds = _literal_eval_safe(_find_top_level_assign(tree, 'RALLY_DS_NAME'))
    global_ds_name = (
        str(raw_ds).strip() if (ok_ds and isinstance(raw_ds, str) and raw_ds.strip()) else DEFAULT_RALLY_DS_NAME
    )
    accounts_node = _find_top_level_assign(tree, 'ACCOUNTS')
    accounts: List[dict] = []
    if isinstance(accounts_node, (ast.List, ast.Tuple)):
        for elt in accounts_node.elts:
            ok, val = _literal_eval_safe(elt)
            if ok and isinstance(val, dict):
                accounts.append(val)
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
    gather_levels = list(
        t_gather.get('levels')
        if t_gather.get('levels') is not None
        else (l_gp.get('levels') if l_gp.get('levels') is not None else acc.get('gather_levels', [10, 9, 8, 7]))
    )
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

    # Alliance gather
    t_ag = tasks.get('alliance_gather') if isinstance(tasks.get('alliance_gather'), dict) else {}
    ag_squads = list(t_ag.get('squads')) if t_ag.get('squads') else list(gather_squads)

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
) -> Tuple[str, dict, List[str]]:
    """Apply 3-way sync from one main account's settings JSON into config.py source."""
    baseline = settings_data.get('config_baseline')
    if not isinstance(baseline, dict):
        return source, settings_data, []

    uid = str(acc.get('user_id') or '')
    cfg_view = _extract_main_account_field_from_config(acc, global_ds_name)
    if not cfg_view['has_tasks']:
        # Only unified tasks schema accounts are surgically synced for nested tasks.*
        return source, settings_data, []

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
        case_insensitive_path: Sequence[bool] = (),
        ensure_parent_dicts: bool = False,
        on_synced=None,
    ) -> None:
        nonlocal source
        if not _values_equal(c_val, b_val):
            return
        if _values_equal(s_val, b_val):
            return
        updated_src, applied = _apply_path_update(
            source,
            user_id=uid,
            mode='main',
            dict_path=dict_path,
            key=key,
            new_value=s_val,
            case_insensitive_path=case_insensitive_path,
            ensure_parent_dicts=ensure_parent_dicts,
        )
        if applied:
            source = updated_src
            changes.append(f'{uid}.{label}: {b_val!r} -> {s_val!r}')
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
            t_raw = acc['tasks'].get(tname)
            if not isinstance(t_raw, dict) and not isinstance(t_raw, bool):
                continue
            b_on = tname in b_set
            c_on = cfg_view['task_enabled'][tname]
            s_on = tname in s_set
            if not _values_equal(c_on, b_on) or _values_equal(s_on, b_on):
                continue
            if isinstance(t_raw, bool):
                updated_src, applied = _apply_path_update(
                    source, user_id=uid, mode='main', dict_path=('tasks',), key=tname, new_value=s_on
                )
            else:
                updated_src, applied = _apply_path_update(
                    source, user_id=uid, mode='main', dict_path=('tasks', tname), key='enabled', new_value=s_on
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
    if 'dig_strategy' in baseline and 'dig_strategy' in settings_data and isinstance(acc['tasks'].get('dig'), dict):
        _try_sync_field(
            'tasks.dig.strategy',
            baseline['dig_strategy'],
            cfg_view['dig_strategy'],
            settings_data['dig_strategy'],
            dict_path=('tasks', 'dig'),
            key='strategy',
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

    if 'cycle_interval' in baseline and 'cycle_interval' in settings_data and 'cycle_interval' in acc:
        _try_sync_field(
            'cycle_interval',
            baseline['cycle_interval'],
            cfg_view['cycle_interval'],
            settings_data['cycle_interval'],
            dict_path=(),
            key='cycle_interval',
            on_synced=lambda v: new_baseline.__setitem__('cycle_interval', v),
        )

    if isinstance(acc['tasks'].get('gather'), dict):
        gather_map = (
            ('gather_squads', 'squads'),
            ('gather_levels', 'levels'),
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
                    on_synced=lambda v, sk=s_key: new_baseline.__setitem__(sk, copy.deepcopy(v)),
                )

    if (
        'alliance_gather_squads' in baseline
        and 'alliance_gather_squads' in settings_data
        and isinstance(acc['tasks'].get('alliance_gather'), dict)
    ):
        _try_sync_field(
            'tasks.alliance_gather.squads',
            baseline['alliance_gather_squads'],
            cfg_view['alliance_gather_squads'],
            settings_data['alliance_gather_squads'],
            dict_path=('tasks', 'alliance_gather'),
            key='squads',
            on_synced=lambda v: new_baseline.__setitem__('alliance_gather_squads', copy.deepcopy(v)),
        )

    if 'daily_alliance_donate' in baseline and 'daily_alliance_donate' in settings_data:
        raw_donate = acc['tasks'].get('donate')
        if isinstance(raw_donate, dict):
            _try_sync_field(
                'tasks.donate.enabled',
                baseline['daily_alliance_donate'],
                cfg_view['daily_alliance_donate'],
                settings_data['daily_alliance_donate'],
                dict_path=('tasks', 'donate'),
                key='enabled',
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

            # enabled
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
            if 'level' in b_pref and 'level' in s_pref and 'level' in c_sub:
                b_lv = _normalize_level_value(b_pref['level'])
                c_lv = _normalize_level_value(c_sub['level'])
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
            if 'squads' in b_pref and 'squads' in s_pref and 'squads' in c_sub:
                _try_sync_field(
                    f'tasks.rally.{monster}.squads',
                    list(b_pref['squads']),
                    list(c_sub['squads']),
                    list(s_pref['squads']),
                    dict_path=sub_path,
                    key='squads',
                    case_insensitive_path=ci_path,
                    on_synced=lambda v, p=nb_pref: p.__setitem__('squads', copy.deepcopy(v)) if p is not None else None,
                )

            # whitelist
            if 'whitelist' in b_pref and 'whitelist' in s_pref and 'whitelist' in c_sub:
                _try_sync_field(
                    f'tasks.rally.{monster}.whitelist',
                    list(b_pref['whitelist']),
                    list(c_sub['whitelist']),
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
                    _try_sync_field(
                        'tasks.rally.DS.monster_name',
                        str(baseline['rally_ds_name']),
                        cfg_view['rally_ds_name'],
                        str(settings_data['rally_ds_name']),
                        dict_path=sub_path,
                        key='monster_name',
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
                if 'any_squad_max_level' in b_pref and 'any_squad_max_level' in s_pref and 'any_squad_max_level' in c_sub:
                    _try_sync_field(
                        'tasks.rally.ZB.any_squad_max_level',
                        int(b_pref['any_squad_max_level']),
                        int(c_sub['any_squad_max_level']),
                        int(s_pref['any_squad_max_level']),
                        dict_path=sub_path,
                        key='any_squad_max_level',
                        case_insensitive_path=ci_path,
                        on_synced=lambda v, p=nb_pref: p.__setitem__('any_squad_max_level', v) if p is not None else None,
                    )
                b_leads = b_pref.get('any_squad_lead_levels')
                s_leads = s_pref.get('any_squad_lead_levels')
                c_leads = c_sub.get('any_squad_lead_levels')
                if isinstance(b_leads, dict) and isinstance(s_leads, dict) and isinstance(c_leads, dict):
                    nb_leads = nb_pref.get('any_squad_lead_levels') if isinstance(nb_pref, dict) else None
                    lead_path = sub_path + ('any_squad_lead_levels',)
                    lead_ci = ci_path + (False,)
                    all_lead_keys = list(dict.fromkeys(list(b_leads) + list(c_leads) + list(s_leads)))
                    for lead_name in all_lead_keys:
                        in_b, vb = lead_name in b_leads, b_leads.get(lead_name)
                        in_c, vc = lead_name in c_leads, c_leads.get(lead_name)
                        in_s, vs = lead_name in s_leads, s_leads.get(lead_name)
                        if (in_c, vc) != (in_b, vb):
                            continue
                        if (in_s, vs) == (in_b, vb):
                            continue
                        if in_s:
                            updated_src, applied = _apply_path_update(
                                source,
                                user_id=uid,
                                mode='main',
                                dict_path=lead_path,
                                key=lead_name,
                                new_value=vs,
                                case_insensitive_path=lead_ci,
                            )
                            if applied:
                                source = updated_src
                                old_desc = repr(vb) if in_b else '<absent>'
                                changes.append(f'{uid}.tasks.rally.ZB.any_squad_lead_levels[{lead_name!r}]: {old_desc} -> {vs!r}')
                                if isinstance(nb_leads, dict):
                                    nb_leads[lead_name] = vs
                        else:
                            updated_src, applied = _apply_path_delete(
                                source,
                                user_id=uid,
                                mode='main',
                                dict_path=lead_path,
                                key=lead_name,
                                case_insensitive_path=lead_ci,
                            )
                            if applied:
                                source = updated_src
                                changes.append(f'{uid}.tasks.rally.ZB.any_squad_lead_levels[{lead_name!r}]: {vb!r} -> <deleted>')
                                if isinstance(nb_leads, dict):
                                    nb_leads.pop(lead_name, None)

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


def _sync_alt_settings(
    source: str,
    alt_accounts: Sequence[dict],
    alt_settings_data: dict,
) -> Tuple[str, dict, List[str]]:
    """Apply 3-way sync from logs_alt/alt_settings.json into alt ACCOUNTS entries in config.py."""
    baseline = alt_settings_data.get('config_baseline')
    if not isinstance(baseline, dict) or not alt_accounts:
        return source, alt_settings_data, []

    new_settings = copy.deepcopy(alt_settings_data)
    new_baseline = new_settings['config_baseline']
    changes: List[str] = []

    feature_map = (
        ('vs_records_enabled', 'vs_records'),
        ('dsb_records_enabled', 'dsb_records'),
    )
    for s_key, cfg_section in feature_map:
        b_val = baseline.get(s_key)
        s_val = alt_settings_data.get(s_key)
        if not isinstance(b_val, bool) or not isinstance(s_val, bool):
            continue
        if s_val == b_val:
            continue
        # Check across alt accounts whether config.py changed from baseline
        c_any = any(
            bool((a.get(cfg_section) or {}).get('enabled', False))
            if isinstance(a.get(cfg_section), dict)
            else False
            for a in alt_accounts
        )
        if c_any != b_val:
            continue
        any_applied = False
        for acc in alt_accounts:
            uid = str(acc.get('user_id') or '')
            updated_src, applied = _apply_path_update(
                source,
                user_id=uid if uid else None,
                mode='alt',
                dict_path=(cfg_section,),
                key='enabled',
                new_value=s_val,
                ensure_parent_dicts=True,
            )
            if applied:
                source = updated_src
                any_applied = True
                changes.append(f'{uid or "alt"}.{cfg_section}.enabled: {b_val!r} -> {s_val!r}')
        if any_applied:
            new_baseline[s_key] = s_val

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

    # Normalize internal newlines to \n during AST editing, restore original newline style on write
    has_crlf = '\r\n' in orig_source
    source = orig_source.replace('\r\n', '\n')

    global_ds_name, accounts = _eval_config_snapshot(source)
    all_changes: List[str] = []
    settings_writes: List[Tuple[str, dict]] = []

    main_accounts = [
        a for a in accounts if str(a.get('mode', 'main')).strip().lower() != 'alt'
    ]
    alt_accounts = [
        a for a in accounts if str(a.get('mode', 'main')).strip().lower() == 'alt'
    ]

    for acc in main_accounts:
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
            source, acc, global_ds_name, s_data
        )
        if acc_changes:
            all_changes.extend(acc_changes)
            settings_writes.append((settings_path, updated_s_data))

    alt_settings_path = os.path.join(alt_logs_dir, 'alt_settings.json')
    if alt_accounts and os.path.isfile(alt_settings_path):
        try:
            with open(alt_settings_path, 'r', encoding='utf-8') as f:
                alt_s_data = json.load(f)
        except Exception:
            alt_s_data = None
        if isinstance(alt_s_data, dict):
            source, updated_alt_data, alt_changes = _sync_alt_settings(
                source, alt_accounts, alt_s_data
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
        atomic_write_text(
            os.path.abspath(config_path),
            out_text,
            prefix='.config_sync_',
            suffix='.tmp',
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
