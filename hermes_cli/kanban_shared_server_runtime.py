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

#: Loopback hosts that can front a locally-served model.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]", "0.0.0.0"})

#: The shipped cap for a card on a shared local inference server: 45 minutes.
#: Long enough for ordinary card work, short enough that one card cannot sit
#: on a shared KV slot for hours. An operator can override it per card with
#: ``--max-runtime``; this default only applies when nothing else was set.
DEFAULT_SHARED_SERVER_MAX_RUNTIME_SECONDS = 2700

#: A model served by a local proxy but backed by the provider's cloud.
_CLOUD_MODEL_SUFFIX = ":cloud"


def _is_loopback(base_url: str) -> bool:
    """True when ``base_url`` points at this host."""
    if not base_url:
        return False
    text = base_url.strip().lower()
    if text.startswith("http://"):
        text = text[len("http://"):]
    elif text.startswith("https://"):
        text = text[len("https://"):]
    host = text.split("/", 1)[0]
    if host.startswith("["):
        host = host.split("]", 1)[0] + "]"
    else:
        host = host.split(":", 1)[0]
    return host in _LOOPBACK_HOSTS


def _is_cloud_model(model: str) -> bool:
    """True when the model is a cloud model proxied through a local endpoint."""
    return bool(model) and model.strip().lower().endswith(_CLOUD_MODEL_SUFFIX)


def _resolved_model(cfg: dict) -> tuple[Optional[str], Optional[str]]:
    """The (provider id, model) a profile actually uses.

    ``model.default`` is the profile's chosen model; ``model.provider`` says
    which provider entry serves it. When the profile names no default model,
    the provider entry's own ``default_model`` is used.
    """
    model_cfg = cfg.get("model") or {}
    providers = cfg.get("providers") or {}
    provider_id = model_cfg.get("provider")
    entry = providers.get(provider_id) or {} if isinstance(providers, dict) else {}
    model = model_cfg.get("default") or entry.get("default_model") or entry.get("model")
    return provider_id, model if isinstance(model, str) else None


def shared_server_provider(config: dict) -> Optional[str]:
    """The provider id serving a SHARED LOCAL model, else None.

    Pure: takes a parsed profile config so the rule is testable without a
    filesystem.
    """
    if not isinstance(config, dict):
        return None
    provider_id, model = _resolved_model(config)
    providers = config.get("providers") or {}
    entry = providers.get(provider_id) or {} if isinstance(providers, dict) else {}
    base_url = entry.get("base_url") or (config.get("model") or {}).get("base_url")
    if not isinstance(base_url, str) or not _is_loopback(base_url):
        return None
    if _is_cloud_model(model or ""):
        return None
    return provider_id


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
