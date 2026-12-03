"""Respawn-guard strike accounting: one event per hold, a typed block at the cap.

``kanban_db_dispatch.check_respawn_guard`` answers "may this card be spawned this
tick?"; this module owns what happens when the answer is "no" for a long time.
The dispatcher used to append one ``respawn_guarded`` event per tick and return, so
a card held by a STRUCTURAL guard — an open PR nobody was handed the card for, a
revoked credential — sat in ``ready`` forever: measured on the live board
(2026-12-03) one card wrote 1,068 ``respawn_guarded`` rows in 24 h and held a
worker slot for 131 h, and the operator had to read that log to learn why. Neither
dispatch timer catches it: ``kanban.max_runtime_seconds`` and
``dispatch_stale_timeout_seconds`` both bound a single RUN, and a guarded card
never runs.

What this module enforces:

* **One row per (card, reason) until the card changes.** A repeat is written
  only when something else happened on the card since the last guarded tick (a
  claim, a comment, a reassign, a block) or the hold itself changed — the rule
  ``skipped_nonspawnable`` already follows, so 1,068 rows become 1. Aging out is
  NOT a change: a review-lane hold can never be parked, so keying the row on a
  streak restart would re-arm it every window for as long as nobody touches the
  card (measured: 92 rows in 24 h at the shipped cadence).
* **A SPACING reason is never escalated.** ``infrastructure_cooldown``,
  ``rate_limit_cooldown`` and ``recent_success`` all release on their own timer, so
  a card waiting one out must not need a human before it may run again.
* **A STRUCTURAL reason blocks the card after ``GUARD_STRIKE_CAP`` guarded ticks**
  with ``block_kind='respawn_guard_exhausted'`` and a reason naming the underlying
  failure, which is the state ``hermes kanban diagnostics`` reports as actionable.

State lives in its own table rather than a ``tasks`` column: ``CREATE TABLE IF NOT
EXISTS`` ships it to every existing board with no table rebuild, and the strike
counter is dispatcher bookkeeping, not task data. The strike table is created
lazily on the first guarded tick of a board that predates it.
"""

from __future__ import annotations

from dataclasses import dataclass
import sqlite3
import time
from typing import Optional

from hermes_cli import kanban_db as _kb

# Consecutive guarded ticks before a STRUCTURAL hold is escalated to a typed block.
# Three ticks is ~2 minutes at the default 45 s tick: long enough that one
# transient tick cannot park a card, short enough that a loop cannot fill the
# event log before it is caught.
GUARD_STRIKE_CAP = 3

# A streak older than this starts over even when nothing else touched the card: a
# dispatcher that was stopped for an hour was not "guarding" anything.
GUARD_STRIKE_WINDOW_SECONDS = 900

# Holds the guard releases on its own timer. Escalating one of these would turn a
# bounded deferral into a permanent park that needs a human to undo.
SPACING_REASONS = frozenset({"infrastructure_cooldown", "rate_limit_cooldown", "recent_success"})

# Events that mean the card actually MOVED, so the streak in flight is over.
# Deliberately an allow-list: ``heartbeat``/``owner_admitted`` keep arriving while
# the card's dispatchability has not changed, so they must not reset the streak.
_STREAK_BREAKING_KINDS = (
    "archived", "assigned", "blocked", "changes_requested", "claimed", "commented",
    "completed", "crashed", "dependency_wait", "edited", "gave_up", "promoted",
    "promoted_manual", "reclaimed", "reconciled", "reprioritized", "review_reopened",
    "review_requested", "spawn_failed", "spawned", "stale", "status", "timed_out",
    "unblocked", "worker_bound", "worker_result",
)
_STREAK_BREAKING_SQL = ", ".join(f"'{kind}'" for kind in _STREAK_BREAKING_KINDS)

# The block kind a parked card carries into ``hermes kanban diagnostics``.
BLOCK_KIND = "respawn_guard_exhausted"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS kanban_respawn_guard (
    task_id       TEXT PRIMARY KEY,
    reason        TEXT    NOT NULL,
    strikes       INTEGER NOT NULL DEFAULT 0,
    window_start  INTEGER NOT NULL,
    last_guard_at INTEGER NOT NULL,
    watermark     INTEGER NOT NULL DEFAULT 0,
    escalated_at  INTEGER
)
"""

# Enough of the underlying failure to make the block reason readable on the card;
# the full text stays in ``tasks.last_failure_error``.
_FAILURE_EXCERPT_CHARS = 400


@dataclass(frozen=True)
class GuardedTick:
    """What one guarded tick did to the card."""

    reason: str
    strikes: int
    cap: int
    event_written: bool
    escalated: bool


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the strike table on a board that predates it.

    ``IF NOT EXISTS`` costs one parsed statement per guarded tick (guard ticks are
    minutes apart, not hot-path), and keeping it here rather than in
    ``init_db``'s additive-column pass means no other module owns this table.
    """
    conn.execute(_SCHEMA_SQL)


def read_guard_state(conn: sqlite3.Connection, task_id: str) -> Optional[sqlite3.Row]:
    """The card's current strike row, or None when it has never been guarded."""
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'kanban_respawn_guard'"
    ).fetchone():
        return None
    return conn.execute(
        "SELECT task_id, reason, strikes, window_start, last_guard_at, watermark, escalated_at "
        "FROM kanban_respawn_guard WHERE task_id = ?",
        (task_id,),
    ).fetchone()


def note_guarded_tick(
    conn: sqlite3.Connection,
    task_id: str,
    reason: str,
    *,
    now: Optional[int] = None,
    cap: int = GUARD_STRIKE_CAP,
) -> GuardedTick:
    """Count one guarded tick for ``task_id``; block the card at the cap.

    Writes the ``respawn_guarded`` event only when the hold is new to the card or
    the card moved since the last guarded tick. After ``cap`` consecutive ticks on
    a STRUCTURAL reason it transitions the card to ``blocked``
    (``block_kind='respawn_guard_exhausted'``) with the underlying
    ``last_failure_error`` named in the block reason. ``escalated`` is True only
    when that transition actually happened — a card ``block_task`` cannot park
    (a ``review`` card, or one another tick claimed first) reports False and keeps
    its streak, so the next tick retries.
    """
    now_ts = int(now if now is not None else time.time())
    with _kb.write_txn(conn):
        ensure_schema(conn)
        streak = _advance_streak(conn, task_id, reason, now_ts)
        if streak.event_due:
            _kb._append_event(
                conn, task_id, "respawn_guarded",
                {"reason": reason, "strikes": streak.strikes, "cap": cap,
                 "window_start": streak.window_start},
            )
        pending = _pending_escalation(conn, task_id, reason, streak.strikes, cap)
        _write_state(conn, task_id, reason, streak.strikes, streak.window_start, now_ts)
    if pending and _escalate(conn, task_id, reason, streak.strikes, cap):
        _mark_escalated(conn, task_id, now_ts)
        return GuardedTick(reason, streak.strikes, cap, streak.event_due, True)
    return GuardedTick(reason, streak.strikes, cap, streak.event_due, False)


@dataclass(frozen=True)
class _Streak:
    """Where one guarded tick sits in the card's hold."""

    window_start: int
    strikes: int
    #: True when this tick owes the operator a row: a first hold, a changed reason,
    #: or a card that moved since the last guarded tick. Deliberately NOT
    #: ``strikes == 1`` — see ``_advance_streak``.
    event_due: bool


def _advance_streak(
    conn: sqlite3.Connection, task_id: str, reason: str, now_ts: int,
) -> _Streak:
    """This tick's place in the streak, and whether it owes the operator a row.

    The row is keyed on ``(reason, watermark)``: something must have CHANGED for a
    repeat. ``GUARD_STRIKE_WINDOW_SECONDS`` still bounds the strike COUNT (a
    dispatcher that was stopped for a while was not guarding anything), but an
    aged-out streak on an unchanged card writes nothing — the time bound restarts
    the park attempt alone, because parking is the only thing a stale streak
    affects.
    """
    row = read_guard_state(conn, task_id)
    if row is None:
        return _Streak(now_ts, 1, True)
    if row["reason"] != reason or _moved_since(conn, task_id, int(row["watermark"])):
        return _Streak(now_ts, 1, True)
    if (now_ts - int(row["window_start"])) <= GUARD_STRIKE_WINDOW_SECONDS:
        return _Streak(int(row["window_start"]), int(row["strikes"]) + 1, False)
    return _Streak(now_ts, 1, False)


def _moved_since(conn: sqlite3.Connection, task_id: str, watermark: int) -> bool:
    """True when anything but a guarded tick happened on the card since ``watermark``.

    The watermark is ``MAX(task_events.id)`` as of the last guarded tick, which is
    why it beats a timestamp: events written inside the same second as the guard
    tick are still counted, and the guard's own event is already behind it.
    """
    return conn.execute(
        f"SELECT 1 FROM task_events WHERE task_id = ? AND id > ? "
        f"AND kind IN ({_STREAK_BREAKING_SQL}) LIMIT 1",
        (task_id, int(watermark)),
    ).fetchone() is not None


def _pending_escalation(
    conn: sqlite3.Connection, task_id: str, reason: str, strikes: int, cap: int,
) -> bool:
    """True when this tick should try to park the card (once per streak, at the cap)."""
    if reason in SPACING_REASONS or strikes < cap:
        return False
    row = read_guard_state(conn, task_id)
    return row is None or row["escalated_at"] is None


def _write_state(
    conn: sqlite3.Connection, task_id: str, reason: str, strikes: int,
    window_start: int, now_ts: int,
) -> None:
    """Upsert the strike row; ``watermark`` is the newest event id on the card.

    ``escalated_at`` survives only while the streak it belongs to does — a restart
    (``strikes == 1``) clears it, so a new streak may park the card again. Keyed on
    the counter rather than ``window_start``: two streaks can begin in the same
    second, and a timestamp comparison then silently skips the second park.
    """
    watermark = conn.execute(
        "SELECT COALESCE(MAX(id), 0) FROM task_events WHERE task_id = ?", (task_id,)
    ).fetchone()[0]
    prior = conn.execute(
        "SELECT escalated_at FROM kanban_respawn_guard WHERE task_id = ?", (task_id,),
    ).fetchone()
    escalated_at = prior["escalated_at"] if (prior is not None and strikes > 1) else None
    conn.execute(
        "INSERT INTO kanban_respawn_guard "
        "(task_id, reason, strikes, window_start, last_guard_at, watermark, escalated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(task_id) DO UPDATE SET reason = excluded.reason, strikes = excluded.strikes, "
        "window_start = excluded.window_start, last_guard_at = excluded.last_guard_at, "
        "watermark = excluded.watermark, escalated_at = excluded.escalated_at",
        (task_id, reason, strikes, window_start, now_ts, int(watermark), escalated_at),
    )


def _mark_escalated(conn: sqlite3.Connection, task_id: str, now_ts: int) -> None:
    """Record that this streak has parked the card, so it is not attempted again."""
    with _kb.write_txn(conn):
        conn.execute(
            "UPDATE kanban_respawn_guard SET escalated_at = ? WHERE task_id = ?",
            (now_ts, task_id),
        )


def _escalate(
    conn: sqlite3.Connection, task_id: str, reason: str, strikes: int, cap: int,
) -> bool:
    """Park the card; False when the board refused the transition (already moved).

    Only a ``ready``/``running`` card can be parked — ``block_task``'s own transition
    guard. A ``review``-lane hold therefore reports False and keeps its streak: its
    only possible reasons are a cooldown or ``blocker_auth``, and a doomed block
    attempt every tick would buy nothing the de-duplicated event does not already
    say.
    """
    row = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None or row["status"] not in ("ready", "running"):
        return False
    detail = _underlying_failure(conn, task_id)
    note = (
        f"respawn guard exhausted: {reason} held this card for {strikes} consecutive dispatch "
        f"ticks (cap {cap}) with no run and no state change. Nothing on the board releases a "
        f"hold like this on its own, so it is parked here instead of being re-checked every tick."
    )
    if detail:
        note += f" Underlying failure: {detail}"
    return _kb.block_task(conn, task_id, kind=BLOCK_KIND, reason=note)


def _underlying_failure(conn: sqlite3.Connection, task_id: str) -> str:
    """One-line excerpt of ``tasks.last_failure_error`` (the cause nobody could see)."""
    row = conn.execute(
        "SELECT last_failure_error FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    raw = _kb._lossy_text(row["last_failure_error"]) if row is not None else ""
    text = " ".join((raw or "").split())
    if len(text) <= _FAILURE_EXCERPT_CHARS:
        return text
    return text[:_FAILURE_EXCERPT_CHARS] + "…"
