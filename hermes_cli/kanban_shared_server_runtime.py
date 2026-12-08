"""The runtime bound a card needs when its worker shares a LOCAL inference server.

A card whose worker runs against a LOCAL model server (a llama-server on
loopback) sits on a finite, SHARED resource: the server's KV cache. One long
session can hold most of the cache and starve every other client -- including
an unattended cron lane on the same server -- which then fails with a
server-side "context size exceeded" that looks like the caller's own
conversation was too big.

That is exactly what happened on 2026-12-06: the ``aisuite-pr-triage`` cron lane
on ``:8888`` was refused mid-flight while an unrelated 5h50m card worker held
a 233,878-token slot on the same llama-server.

So a card dispatched against such a profile must carry a runtime cap even when
the operator did not set one: an unbounded worker may hold the shared KV slot
indefinitely. This module resolves that cap.

The cap applies to the WORKER, so it bounds the harm; it does not make the
shared server safe. The lane itself was moved off the local server (a
non-shared provider is the real fix for unattended work) -- see the
``aisuite-pr-triage`` cron job's ``model``/``provider`` pins.

Two rules decide whether a profile is "shared local":

* the provider's ``base_url`` is a loopback address -- the model is served by
  a process on THIS host, so its KV cache is shared with everything else on
  that host; and
* the resolved model is NOT a cloud model (``name:cloud``) -- a cloud model
  reached through a local proxy holds no local KV cache, so it is not exposed.

A card's own ``--max-runtime`` always wins over this default; the default
only fills in the silent-forever case.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Optional

from hermes_cli.inference_server import (
    is_cloud_model as _is_cloud_model,
    is_loopback_base_url as _is_loopback,
    resolved_model as _resolved_model,
    shared_local_provider as _shared_local_provider,
)

#: The shipped cap for a card on a shared local inference server: 45 minutes.
#: Long enough for ordinary card work, short enough that one card cannot sit
#: on a shared KV slot for hours. An operator can override it per card with
#: ``--max-runtime``; this default only applies when nothing else was set.
DEFAULT_SHARED_SERVER_MAX_RUNTIME_SECONDS = 2700


def shared_server_provider(config: dict) -> Optional[str]:
    """The provider id serving a SHARED LOCAL model, else None.

    Pure: takes a parsed profile config so the rule is testable without a
    filesystem.
    """
    return _shared_local_provider(config)


def profile_uses_shared_local_server(profile: str) -> bool:
    """True when ``profile``'s default model is served by a shared local server."""
    if not profile:
        return False
    import hermes_yaml as yaml

    from hermes_cli.profiles import get_profile_dir

    try:
        config_path = get_profile_dir(profile) / "config.yaml"
        if not config_path.exists():
            return False
        parsed = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        # An unreadable or malformed profile config must not crash the dispatch
        # tick: the worst case is that the card runs unbounded, which is the
        # pre-fix behaviour, not a new failure.
        return False
    return shared_server_provider(parsed if isinstance(parsed, dict) else {}) is not None


def shared_server_max_runtime_seconds(profile: str) -> Optional[int]:
    """The cap to apply to a card on ``profile``, or None when it does not apply."""
    if not profile_uses_shared_local_server(profile):
        return None
    return DEFAULT_SHARED_SERVER_MAX_RUNTIME_SECONDS


def apply_shared_server_runtime_default(
    conn: sqlite3.Connection,
    task_id: str,
    assignee: Optional[str],
    *,
    cap_seconds: Optional[int] = None,
) -> Optional[int]:
    """Fill in a missing ``max_runtime_seconds`` for a card on a shared local server.

    Returns the cap that was applied, or None when nothing was applied (the
    card already carried its own cap, had no assignee, or the assignee's
    provider is not a shared local server).

    The card's own cap always wins: the UPDATE is conditional on the column
    still being NULL, so a card that declared ``--max-runtime`` -- including
    a deliberate zero -- is never overwritten.
    """
    if not assignee:
        return None
    cap = cap_seconds if cap_seconds is not None else shared_server_max_runtime_seconds(assignee)
    if cap is None:
        return None
    cur = conn.execute(
        "UPDATE tasks SET max_runtime_seconds = ? "
        "WHERE id = ? AND max_runtime_seconds IS NULL",
        (int(cap), task_id),
    )
    return int(cap) if cur.rowcount == 1 else None


def task_runtime_seconds(row: Any) -> Optional[int]:
    """The effective cap recorded on a task row, if any."""
    if row is None:
        return None
    try:
        return row["max_runtime_seconds"]
    except (TypeError, KeyError, IndexError):
        return None
