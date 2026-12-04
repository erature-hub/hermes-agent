"""Rescue a ready card whose assignee no profile on this host answers to.

A card whose ``assignee`` names something this host has no profile for can never
be dispatched: the lane guard buckets it into ``skipped_nonspawnable`` and the
card then sits in ``ready`` forever with no owner to wait for. Measured
2026-12-03: seven such cards (one of them p0) had been parked since filing while
the fleet showed zero running, and the recurring name was ``era`` -- the
*presentation label* of this host's ``default`` profile, not a profile id, picked
up by worker fan-out from the card view.

Parking is right for a name that resolves SOMEWHERE. A control-plane lane pulls
its own cards via ``claim_task``; a profile a plugin runs on another host must
not be stolen; a board shared across homes (``kanban.dispatch_profiles``) claims
nothing it is not listed for. Parking is wrong only for a name that resolves
nowhere, because there is no owner to wait for. Those are reattached once, with
an ``assigned`` event naming the previous value, so the rewrite is auditable on
the card itself and never silent.

The reattachment target, in order:

* the profile this name presents as (``era`` -> ``default``) -- the caller's
  intent is unambiguous, so it outranks the configured default;
* ``kanban.default_assignee``, the dispatcher's documented fallback.

``dead_letter`` is deliberately narrower than :func:`kanban_db.unknown_assignee`,
which folds in "exists but runs elsewhere" and the claim allowlist. A caller that
REASSIGNS acts only when the name exists nowhere: rewriting a live-but-foreign
lane is theft, not repair. Any resolution failure answers "not a dead letter" --
no opinion, never a rewrite.

Origin-resident names are reached late-bound via ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import logging
import sqlite3
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_db_dispatch import DispatchResult

# The origin module's logger, so existing kanban log filters keep matching.
_log = logging.getLogger("hermes_cli.kanban_db")

# Event source stamped on the rewrite, so a card's history distinguishes the
# dispatcher's rescue from an operator's reassign.
SOURCE_DEFAULT = "kanban.default_assignee.dead_letter"
SOURCE_LABEL = "kanban.display_name"


def dead_letter(assignee: Optional[str]) -> bool:
    """True when *assignee* names no profile and no external lane owner here.

    Three ways a name can still resolve, all of which keep their card parked:
    a live profile on this host (``profile_exists``), a plugin marker that runs
    it elsewhere, and a profile-id shape that could be created later. Only a
    name that is provably nobody's -- no home, no marker -- is a dead letter.
    """
    if not assignee:
        return False
    try:
        from hermes_cli.profiles import normalize_profile_name, profile_exists
    except Exception:
        return False
    try:
        normalize_profile_name(assignee)
    except ValueError:
        # Not even a profile id: nothing can ever be created under this name.
        return True
    except Exception:
        return False
    try:
        if profile_exists(assignee):
            return False
    except Exception:
        return False
    # A marker whose home was deleted still names an owner on another host.
    try:
        from hermes_cli.profiles_run_elsewhere import run_elsewhere

        if run_elsewhere(assignee) is not None:
            return False
    except Exception:
        return False
    return True


def _rescue_target(assignee: str, default_assignee: Optional[str]) -> Optional[str]:
    """Profile the card should run as, or ``None`` when nothing usable is known.

    A presentation label beats ``kanban.default_assignee``: ``era`` means this
    host's ``default`` profile exactly, so rewriting it to a configured
    ``cypher`` would be a second, silent misroute.
    """
    try:
        from hermes_cli.kanban_assignee_guard import display_name_profile

        canonical = display_name_profile(assignee)
    except Exception:  # health: allow BLE001 -- labels are advisory; failure = no opinion
        canonical = None
    if canonical and canonical != assignee and not dead_letter(canonical):
        return canonical
    return (default_assignee or "").strip() or None


def _record(result: DispatchResult, task_id: str, assignee: str, target: Optional[str]) -> None:
    """Book one card on the tick result, once.

    Two writers reach this (the pre-budget sweep and the lane loop), and both see
    the same card -- the sweep because it must run with no spawn budget at all,
    the lane loop because the bucket it feeds is a lane-loop artifact. The alarm
    line must name each card once.
    """
    entry = (task_id, assignee, target)
    if entry not in result.dead_letter:
        result.dead_letter.append(entry)


def reattach_dead_letter(
    conn: sqlite3.Connection,
    task_id: str,
    assignee: str,
    default_assignee: Optional[str],
    result: DispatchResult,
    *,
    dry_run: bool,
    shared_board: bool = False,
) -> Optional[str]:
    """Dispatch a dead-letter card as its real owner; return the new profile name.

    ``None`` means "leave it parked", which is also where a card that is not a
    dead letter lands -- the caller then keeps the existing
    ``skipped_nonspawnable`` bookkeeping. A card left parked is still recorded on
    ``result.dead_letter`` with no target, so the dispatcher's health line can
    name it instead of losing it in a bucket of ids.

    ``shared_board`` is the documented ``kanban.dispatch_profiles`` contract: on
    a board mounted across several homes an unresolvable name may belong to
    ANOTHER home, so this home claims nothing and rewrites nothing (#110995).
    """
    if not dead_letter(assignee):
        return None
    target = None if shared_board else _rescue_target(assignee, default_assignee)
    if not target or target == assignee:
        # No owner known, or a default that names the dead letter itself (a loop).
        _record(result, task_id, assignee, None)
        return None
    source = SOURCE_DEFAULT if target == (default_assignee or "").strip() else SOURCE_LABEL
    if dry_run:
        _record(result, task_id, assignee, target)
        return target
    try:
        with _kb.write_txn(conn):
            updated = conn.execute(
                "UPDATE tasks SET assignee = ? WHERE id = ? AND assignee = ?",
                (target, task_id, assignee),
            )
            if updated.rowcount != 1:
                # Reassigned between this tick's read and the write: let the next
                # tick gate the card against its real owner, as the default fill does.
                return None
            _kb._append_event(
                conn, task_id, "assigned",
                {"assignee": target, "previous": assignee, "source": source},
            )
    except Exception:  # health: allow BLE001 -- per-card tick boundary, logged with exc_info
        _log.debug(
            "kanban dispatch: failed to reattach dead-letter assignee=%r on task %s",
            assignee, task_id, exc_info=True,
        )
        return None
    _record(result, task_id, assignee, target)
    return target


# Late-bound origin namespace (see module docstring).
from hermes_cli import kanban_db as _kb
