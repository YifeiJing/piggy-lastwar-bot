# -*- coding: utf-8 -*-
"""Pure-stdlib Telegram chat IAM helpers.

Explicitly takes ``chat_access`` and ``allowed_chats`` on every call so tests
and future ``tg_gateway.py`` can pass runtime or patched tables without hidden
global state. Preserves empty-list precedence (``chat_access[cid] = []`` denies
all accounts even if ``cid`` is listed in ``allowed_chats``).
"""
from typing import Iterable, List, Mapping, Optional, Set


def is_chat_authorized(
    chat_id: int,
    chat_access: Optional[Mapping],
    allowed_chats: Optional[Iterable] = (),
) -> bool:
    access_map = chat_access if isinstance(chat_access, Mapping) else {}
    allowed = allowed_chats or ()
    return chat_id in access_map or chat_id in allowed


def get_accessible_users(
    chat_id: int,
    chat_access: Optional[Mapping],
    allowed_chats: Optional[Iterable] = (),
):
    """Return ``None`` (admin — all users) or a ``frozenset`` of permitted user_ids."""
    access_map = chat_access if isinstance(chat_access, Mapping) else {}
    access = access_map.get(chat_id)
    if access == 'admin':
        return None
    if isinstance(access, (list, tuple, set, frozenset)):
        return frozenset(access)
    if chat_id in (allowed_chats or ()):
        return None
    return frozenset()


def can_access_user(
    chat_id: int,
    user_id: str,
    chat_access: Optional[Mapping],
    allowed_chats: Optional[Iterable] = (),
) -> bool:
    accessible = get_accessible_users(chat_id, chat_access, allowed_chats)
    return accessible is None or user_id in accessible


def all_authorized_chat_ids(
    chat_access: Optional[Mapping],
    allowed_chats: Optional[Iterable] = (),
) -> Set[int]:
    access_map = chat_access if isinstance(chat_access, Mapping) else {}
    return set(access_map.keys()) | set(allowed_chats or ())


def recipient_chat_ids_for_user(
    user_id: Optional[str],
    chat_access: Optional[Mapping],
    allowed_chats: Optional[Iterable] = (),
) -> List[int]:
    """Return deduplicated int chat IDs permitted to receive notifications for ``user_id``."""
    access_map = chat_access if isinstance(chat_access, Mapping) else {}
    recipients: List[int] = []
    seen = set()

    def _add(raw_cid) -> None:
        try:
            cid = int(raw_cid)
        except (TypeError, ValueError):
            return
        if cid not in seen:
            seen.add(cid)
            recipients.append(cid)

    normalized_access_keys = set()
    for raw_cid, role in access_map.items():
        try:
            normalized_access_keys.add(int(raw_cid))
        except (TypeError, ValueError):
            normalized_access_keys.add(raw_cid)
        allowed = (role == 'admin') or (
            isinstance(role, (list, tuple, set, frozenset))
            and user_id is not None
            and user_id in role
        )
        if allowed:
            _add(raw_cid)

    for raw_cid in (allowed_chats or ()):
        try:
            cid_key = int(raw_cid)
        except (TypeError, ValueError):
            cid_key = raw_cid
        if raw_cid in access_map or cid_key in normalized_access_keys:
            continue
        _add(raw_cid)
    return recipients
