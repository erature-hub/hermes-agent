"""Wave-safe unblock helpers and structural ``[GATE]``/``[LOCK]`` guards.

Split out of ``hermes_cli.kanban_db`` to keep that module under its size cap;
origin-resident helpers are reached late-bound via ``_kb`` (matching
``kanban_db_respawn_guard.py``) so monkeypatching ``kanban_db.<name>`` keeps
working. ``kanban_db`` re-exports all public names here.
"""

from __future__ import annotations

import re
import sqlite3
import time
from typing import Iterable, Optional

_GATE_TITLE_RE = re.compile(r"^\s*\[(?:gate|lock)\b", re.IGNORECASE)


def is_gate_card_title(title: Optional[str]) -> bool:
    """True for a structural ``[GATE]``/``[LOCK]`` card.

    Gate cards are locks, not work: they hold an epic open and must never be
    dispatched. The prefix is deliberately title-based rather than
    ``block_kind``-based — the gate that motivated this guard was created
    ``blocked`` with ``block_kind IS NULL``, so a column filter could not see it.
    """
    return bool(title and _GATE_TITLE_RE.match(title))


def unblock_refusal_reason(
    conn: sqlite3.Connection, task_id: str,
) -> Optional[str]:
    """Why an automated/wave unblock must skip this card, or ``None``.

    ``gate`` is the structural lock title; ``human_park`` is the EVENT-LOG park
    from :func:`hermes_cli.kanban_db._park_intent` (the ``block_kind`` column
    alone is not enough: ``unblock_task`` deliberately preserves it after
    release, and a gate can be created ``blocked`` with no ``block_kind`` at
    all). ``not_found`` is returned for an unknown id; any other card may be
    unblocked by a wave.
    """
    from hermes_cli import kanban_db as _kb

    row = conn.execute(
        "SELECT title, block_kind FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    if row is None:
        return "not_found"
    if is_gate_card_title(_kb._row_get(row, "title")):
        return "gate"
    if _kb._park_intent(conn, task_id, _kb._row_get(row, "block_kind")):
        return "human_park"
    return None


def unblock_task(
    conn: sqlite3.Connection, task_id: str, *, force: bool = False,
) -> bool:
    """``blocked``/``scheduled`` -> its resumable phase (parent re-gated;
    ``review`` when that is where it left off), closing any leaked run first.

    A normal unblock is WAVE-SAFE: it refuses a human-parked card (the
    event-log park from :func:`hermes_cli.kanban_db._park_intent`) and a
    structural ``[GATE]``/``[LOCK]`` card, so an automated release cannot turn
    a lock or a pending human decision into claimable work. ``force=True`` is
    the explicit operator override for a deliberate release (e.g. gate
    close-out with the owner's approval); ordinary callers must not set it.
    """
    from hermes_cli import kanban_db as _kb

    if not force:
        reason = _kb.unblock_refusal_reason(conn, task_id)
        if reason in ("gate", "human_park"):
            return False
    now = int(time.time())
    with _kb.write_txn(conn):
        resume_status = (
            _kb._resume_status_from_events(conn, task_id)
            if _kb._task_status(conn, task_id) == "blocked"
            else "ready"
        )
        _kb._reclaim_dangling_run(
            conn, task_id, statuses=("blocked", "scheduled"), now=now,
            note="invariant recovery on unblock",
        )
        # Re-gate on parent completion before restoring the source phase.
        landing_status = _kb._landing_status_after_parents(conn, task_id)
        new_status = (
            "review"
            if landing_status == "ready" and resume_status == "review"
            else landing_status
        )
        # ``block_kind``/``block_recurrences`` deliberately survive the unblock:
        # resetting them is the amnesia that let cron-unblock <-> re-block loop
        # unbounded; only complete_task clears them. ``consecutive_failures``
        # (the dispatcher's spawn/crash counter) IS reset — a deliberate unblock
        # is a fresh start for the retry budget.
        cur = conn.execute(
            "UPDATE tasks SET status = ?, current_run_id = NULL, "
            "consecutive_failures = 0, last_failure_error = NULL "
            "WHERE id = ? AND status IN ('blocked', 'scheduled')", (new_status, task_id),
        )
        if cur.rowcount != 1:
            return False
        _kb._append_event(
            conn, task_id, "unblocked",
            (
                {"status": new_status, "resume_status": resume_status}
                if new_status != "ready" or resume_status != "ready"
                else None
            ),
        )
        return True


def unblock_wave(
    conn: sqlite3.Connection, task_ids: Iterable[str],
) -> dict[str, list[dict[str, str]] | list[str]]:
    """Release a wave of ordinary blocked work, skipping locks and human parks.

    A wave is an automated/bulk action, so it must never release a card a
    person is holding or a structural gate. The skip is decided by
    :func:`unblock_refusal_reason` — the EVENT LOG via ``_park_intent`` plus
    the ``[GATE]``/``[LOCK]`` title prefix — not by ``block_kind`` alone.

    Returns ``{"released": [ids], "skipped": [{"id", "reason"}]}``. The
    reason is ``gate``, ``human_park``, ``not_found`` or ``not_blocked``.
    """
    from hermes_cli import kanban_db as _kb

    released: list[str] = []
    skipped: list[dict[str, str]] = []
    for task_id in task_ids:
        reason = _kb.unblock_refusal_reason(conn, task_id)
        if reason in ("gate", "human_park"):
            skipped.append({"id": task_id, "reason": reason})
            continue
        if _kb.unblock_task(conn, task_id):
            released.append(task_id)
        else:
            skipped.append({"id": task_id, "reason": reason or "not_blocked"})
    return {"released": released, "skipped": skipped}
