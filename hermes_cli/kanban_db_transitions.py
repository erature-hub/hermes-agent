"""Manual promotion, unblock, and review-reopen transitions for the Kanban DB.

Split out of ``hermes_cli.kanban_db`` to keep that module under its
``FILE_LINES`` cap; origin-resident helpers are reached late-bound via ``_kb``
(import-cycle breaking) so monkeypatching ``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any, Optional

from hermes_cli.kanban_card_contract import evaluate_card


def promote_task(
    conn: sqlite3.Connection, task_id: str, *, actor: str, reason: Optional[str] = None,
    dry_run: bool = False, refusal_out: Optional[dict[str, Any]] = None,
) -> tuple[bool, Optional[str]]:
    """Operator promotion ``todo``/``blocked`` -> ``ready`` with an audit event.
    Refused while a parent is unfinished or the board's card contract rejects the
    body; ``dry_run`` only validates. Returns ``(ok, reason)``."""
    cur_row = conn.execute(
        "SELECT status, title, body FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    if cur_row is None:
        return False, f"task {task_id} not found"
    cur_status = cur_row["status"]

    if cur_status not in ("todo", "blocked"):
        return False, (
            f"task {task_id} is {cur_status!r}; promote only applies to "
            f"'todo' or 'blocked'"
        )

    # No override: claim_task demotes ready -> todo on an undone parent whichever
    # writer set 'ready', so a forced promotion would only report a success the
    # first claim silently reverts (#106195). The dependency itself is the knob.
    parents = conn.execute(
        "SELECT t.id, t.status FROM tasks t "
        "JOIN task_links l ON l.parent_id = t.id "
        "WHERE l.child_id = ?", (task_id,),
    ).fetchall()
    unsatisfied = [p["id"] for p in parents if p["status"] not in ("done", "archived")]
    if unsatisfied:
        return False, (
            f"unsatisfied parent dependencies: {', '.join(unsatisfied)} "
            f"(the ready -> running claim re-checks parents, so promotion cannot "
            f"bypass them; complete the parents or drop the link with "
            f"`hermes kanban unlink <parent_id> {task_id}`)"
        )

    contract_spec = _kb._board_contract_spec(conn)
    contract_verdict = (
        evaluate_card(cur_row["title"], cur_row["body"], contract_spec)
        if contract_spec is not None
        else None
    )
    if contract_verdict is not None and not contract_verdict.passed:
        if refusal_out is not None:
            refusal_out.update(contract_verdict.to_refusal_dict(writer="promote_task", task_id=task_id))
        return False, contract_verdict.format_refusal(writer="promote_task")

    if dry_run:
        return True, None

    with _kb.write_txn(conn):
        if contract_spec is not None:
            fresh = conn.execute("SELECT title, body FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if fresh is None:
                return False, f"task {task_id} not found"
            contract_verdict = evaluate_card(fresh["title"], fresh["body"], contract_spec)
            if not contract_verdict.passed:
                if refusal_out is not None:
                    refusal_out.update(contract_verdict.to_refusal_dict(writer="promote_task", task_id=task_id))
                return False, contract_verdict.format_refusal(writer="promote_task")
        upd = conn.execute(
            "UPDATE tasks SET status = 'ready' "
            "WHERE id = ? AND status IN ('todo', 'blocked')", (task_id,),
        )
        if upd.rowcount != 1:
            return False, f"task {task_id} status changed during promotion"
        event_payload: dict[str, Any] = {"actor": actor, "reason": reason}
        if contract_verdict is not None:
            event_payload["contract"] = contract_verdict.event_payload()
        _kb._append_event(conn, task_id, "promoted_manual", event_payload)

    return True, None


def _reclaim_dangling_run(
    conn: sqlite3.Connection, task_id: str, *, statuses, now: int, note: str,
) -> None:
    """Close a leaked open run before a status flip so the invariant
    ``current_run_id IS NULL <=> run row terminal`` holds; no-op normally."""
    placeholders = ", ".join("?" for _ in statuses)
    stale = conn.execute(
        f"SELECT current_run_id FROM tasks WHERE id = ? AND status IN ({placeholders})",
        (task_id, *statuses),
    ).fetchone()
    if stale and stale["current_run_id"]:
        conn.execute(
            """
            UPDATE task_runs
               SET status = 'reclaimed', outcome = 'reclaimed',
                   summary = COALESCE(summary, ?),
                   ended_at = ?,
                   claim_lock = NULL, claim_expires = NULL, worker_pid = NULL
             WHERE id = ? AND ended_at IS NULL
            """,
            (note, now, int(stale["current_run_id"])),
        )


def _landing_status_after_parents(conn: sqlite3.Connection, task_id: str) -> str:
    """``ready`` if every parent is terminal else ``todo`` — the re-gate shared by
    unblock/reopen so neither can spawn a child whose upstream is unfinished."""
    return "ready" if _kb._parents_satisfied(conn, task_id) else "todo"


def unblock_task(conn: sqlite3.Connection, task_id: str) -> bool:
    """``blocked``/``scheduled`` -> its resumable phase (parent re-gated; ``review``
    when that is where it left off), closing any leaked run first."""
    now = int(time.time())
    contract_spec = _kb._board_contract_spec(conn)
    with _kb.write_txn(conn):
        resume_status = (
            _kb._resume_status_from_events(conn, task_id)
            if _kb._task_status(conn, task_id) == "blocked"
            else "ready"
        )
        # Re-gate on parent completion before restoring the source phase.
        landing_status = _landing_status_after_parents(conn, task_id)
        new_status = (
            "review"
            if landing_status == "ready" and resume_status == "review"
            else landing_status
        )
        contract_verdict = None
        if new_status == "ready" and contract_spec is not None:
            row = conn.execute(
                "SELECT title, body FROM tasks WHERE id = ? AND status IN ('blocked', 'scheduled')",
                (task_id,),
            ).fetchone()
            if row is not None:
                contract_verdict = _kb._enforce_card_contract(
                    conn, row["title"], row["body"],
                    writer="unblock_task", task_id=task_id, spec=contract_spec,
                )
        _reclaim_dangling_run(
            conn, task_id, statuses=("blocked", "scheduled"), now=now,
            note="invariant recovery on unblock",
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
        if contract_verdict is not None:
            event_payload: Optional[dict[str, Any]] = {
                "status": new_status,
                "resume_status": resume_status,
                "contract": contract_verdict.event_payload(),
            }
        elif new_status != "ready" or resume_status != "ready":
            event_payload = {"status": new_status, "resume_status": resume_status}
        else:
            event_payload = None
        _kb._append_event(conn, task_id, "unblocked", event_payload)
        return True


def reopen_review_task(conn: sqlite3.Connection, task_id: str) -> bool:
    """``review`` -> ``ready``/``todo`` so the implementer re-runs on the new
    comments; restores the implementer from the ``review_requested`` event.
    Preserves ``consecutive_failures`` and the block loop counter (review is
    not a block; only :func:`complete_task` clears them)."""
    now = int(time.time())
    contract_spec = _kb._board_contract_spec(conn)
    with _kb.write_txn(conn):
        new_status = _landing_status_after_parents(conn, task_id)
        contract_verdict = None
        if new_status == "ready" and contract_spec is not None:
            row = conn.execute(
                "SELECT title, body FROM tasks WHERE id = ? AND status = 'review'",
                (task_id,),
            ).fetchone()
            if row is not None:
                contract_verdict = _kb._enforce_card_contract(
                    conn, row["title"], row["body"],
                    writer="reopen_review_task", task_id=task_id, spec=contract_spec,
                )
        _reclaim_dangling_run(
            conn, task_id, statuses=("review",), now=now,
            note="invariant recovery on review reopen",
        )
        review_event = _kb._latest_event(conn, task_id, "review_requested")
        handoff = _kb._json_dict(_kb._row_get(review_event, "payload"))
        implementer = _kb._nonblank_str(handoff.get("implementer"))
        params: tuple[Any, ...] = (new_status, *((implementer,) if implementer else ()), task_id)
        cur = conn.execute(
            # consecutive_failures deliberately PRESERVED: review reopen is not
            # a success signal; only complete_task resets the breaker (#35072).
            "UPDATE tasks SET status = ?, current_run_id = NULL, "
            "claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL "
            + (", assignee = ?" if implementer else "")
            + " WHERE id = ? AND status = 'review'",
            params,
        )
        if cur.rowcount != 1:
            return False
        payload: dict[str, Any] = {"status": new_status}
        if implementer:
            payload["implementer"] = implementer
        if contract_verdict is not None:
            payload["contract"] = contract_verdict.event_payload()
        _kb._append_event(
            conn, task_id, "review_reopened", payload if payload != {"status": "ready"} else None,
        )
        return True


# Late-bound origin namespace (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` imports from it.
from hermes_cli import kanban_db as _kb
