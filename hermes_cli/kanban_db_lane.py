"""Which profiles this host can spawn — the Kanban assignee-lane verdict.

A card assigned to a name that is not a profile on this host can never be
dispatched, and until this module existed nothing said so. Measured 2026-11-28:
a card sat ``ready`` for 23 hours on ``assignee=era`` (an identity, not a lane)
while its detail view showed ``403 profile_scope_mismatch`` and the panel
guessed "misspelled / deleted / pool down".

Lives in a sibling of ``kanban_db`` rather than inside it for the same reason
``profile_labels`` sits outside ``profiles.py``: that module is over its
FILE_LINES cap, and the ratchet allows it only to shrink. ``kanban_db``
re-exports these names, so every existing caller keeps its import.

Three states, because the answer is host-scoped and may be unavailable:
``live``, definitively ``unknown``, or ``unverified``. A caller that REFUSES a
write acts only on a definite ``unknown`` — a shared board
(``kanban.dispatch_profiles``) carries cards for profiles that run on another
host, and an unreadable profiles root must not condemn every card. A caller
that only writes an event or labels a panel can treat ``unverified``
conservatively.
"""

from __future__ import annotations

import sqlite3
from typing import Literal, Optional

LANE_LIVE = "live"
LANE_UNKNOWN = "unknown"
LANE_UNVERIFIED = "unverified"


def list_profiles_on_disk() -> list[str]:
    """Profiles with a ``config.yaml`` plus the implicit ``default``; reads paths
    directly to avoid importing ``hermes_cli.profiles`` at startup."""
    try:
        from hermes_constants import get_default_hermes_root
        default_root = get_default_hermes_root()
        profiles_dir = default_root / "profiles"
    except Exception:
        return []

    names: set[str] = set()
    if default_root.exists():
        names.add("default")
    if profiles_dir.is_dir():
        try:
            names.update(e.name for e in profiles_dir.iterdir() if e.is_dir() and (e / "config.yaml").is_file())  # config-reader: ok — profile directory discovery marker
        except OSError:
            pass
    return sorted(names)


def _profile_runs_here(name: str) -> bool:
    """Can this host spawn *name*? Raises when the profiles root cannot be read.

    ``profiles_run_elsewhere.profile_exists_here`` is preferred where it exists: it
    folds in the "a plugin runs this profile on another host" markers, so a lane
    that MOVED to another host reads as not-here rather than live. On a tree
    without that module the marker concept does not exist either, and the
    dispatcher's own spawnability predicate (``profiles.profile_exists``, the same
    one ``kanban_db_dispatch._profile_exists_fn`` gates spawning on) is the
    authority -- so the two can never disagree about who is spawnable.
    """
    try:
        from hermes_cli.profiles_run_elsewhere import profile_exists_here
    except ImportError:
        from hermes_cli.profiles import profile_exists as profile_exists_here
    return bool(profile_exists_here(name))


def assignee_lane_state(assignee: Optional[str]) -> Literal["live", "unknown", "unverified"]:
    """Can this host spawn *assignee*: ``live``, definitively ``unknown``, or ``unverified``.

    Three states, because the answer is host-scoped and may be unavailable: a
    caller that REFUSES something (create, reassign) acts only on a definite
    ``unknown``, while one that only writes an event or labels a panel can treat
    ``unverified`` conservatively. See :func:`_profile_runs_here` for the
    predicate (``profile_exists_here`` where the run-elsewhere markers exist,
    else the dispatcher's ``profile_exists``).
    """
    if not assignee:
        return LANE_UNVERIFIED
    try:
        return LANE_LIVE if _profile_runs_here(assignee) else LANE_UNKNOWN
    except Exception:  # health: allow BLE001 -- host introspection must never break a dispatch tick; an unreadable profiles root degrades to "unverified", which refuses nothing
        return LANE_UNVERIFIED


def unknown_assignee(assignee: Optional[str]) -> Optional[str]:
    """Return *assignee* when this host has no spawnable profile by that name.

    ``None`` means "no opinion" (:func:`assignee_lane_state` is not
    ``unknown``), which is what a refusal must act on: a shared board carries
    cards for profiles that run on other hosts, and an unreadable profiles root
    must not condemn them.
    """
    return assignee if assignee and assignee_lane_state(assignee) == LANE_UNKNOWN else None


def live_profile_names() -> list[str]:
    """The profiles this host can actually spawn, for an error message.

    Filtered through the same predicate that refuses an assignee, so the list
    can never name a lane the operator would then be refused for choosing.
    """
    names = list_profiles_on_disk()
    try:
        return [n for n in names if _profile_runs_here(n)]
    except Exception:  # health: allow BLE001 -- a diagnostic list must not fail a dispatch tick; the unfiltered names are the pre-existing behaviour
        return names


def record_nonspawnable_skip(conn: sqlite3.Connection, task_id: str, assignee: str) -> bool:
    """Write ONE ``skipped_nonspawnable`` event for *assignee*; True when written.

    The reason a ready card is invisible to this host never expires on its own,
    so the event is written once per (card, assignee): repeat only when
    something else happened on the card since (a reassign, a comment), never
    once per tick forever -- and never once per foreign home per tick on a
    shared board. Two writers reach this (the lane loop and the pre-budget
    sweep), so the rule lives here instead of being re-derived by each.
    """
    from hermes_cli.kanban_db import _append_event, _json_or  # late: kanban_db imports this module at top level

    last = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? "
        "ORDER BY created_at DESC, id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    if last is not None and last["kind"] == "skipped_nonspawnable":
        data = _json_or(last["payload"], {})
        if isinstance(data, dict) and data.get("assignee") == assignee:
            return False
    _append_event(
        conn,
        task_id,
        "skipped_nonspawnable",
        {
            "assignee": assignee,
            "reason": "no profile by this name exists on this host",
            "live_profiles": live_profile_names(),
        },
    )
    return True
