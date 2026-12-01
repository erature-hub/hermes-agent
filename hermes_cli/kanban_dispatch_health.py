"""Capacity accounting and health verdicts for the kanban dispatcher.

A dispatcher tick that spawns nobody has two very different causes, and an
operator has to be able to tell them apart:

* **capacity exhaustion** — a concurrency budget was spent, so the tick
  declined to spawn on purpose. The fleet (or one profile) is at its ceiling
  and queued work waits for a running worker to finish. That is backpressure,
  not a fault: it is reported once per saturation episode, naming the ceiling.
* **a real fault** — the budget was available and the tick still spawned
  nobody, so a profile, venv or credential is broken. That keeps the loud
  ``dispatcher stuck`` wording.

Three budgets can hold a tick, and each is named on its own line so an
operator never has to guess which one bound: the host-wide
``max_in_progress``, one board's ``max_spawn``, and a single assignee's
``max_in_progress_per_profile``. The last one is invisible to the host
budget — a per-profile ceiling with host slots idle used to read as a spawn
fault and logged ``dispatcher stuck`` for 269 consecutive ticks on a healthy
fleet.

Both dispatcher surfaces — the embedded gateway dispatcher and the standalone
``hermes kanban daemon`` — read the same :class:`DispatcherHealthMonitor`, so
the two cannot drift apart and label one as the other again.

This module is a leaf: it imports nothing from the dispatcher at runtime. The
dispatch core records the hold on its own result and the health surfaces read
that result back, so nothing here has to know how a tick is run.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_db_dispatch import DispatchResult

# Consecutive zero-spawn ticks before the "stuck" line fires, and the floor
# between repeats of either line.
HEALTH_WINDOW = 6
HEALTH_RATE_LIMIT_SECONDS = 300

# The cap that was exhausted: the host-wide budget, one board's own, or a
# single assignee's fan-out ceiling.
SCOPE_HOST = "max_in_progress"
SCOPE_BOARD = "max_spawn"
SCOPE_PROFILE = "max_in_progress_per_profile"


@dataclass(frozen=True)
class CapacityHold:
    """The concurrency budget that stopped a tick from spawning.

    ``running``/``limit`` are the counts the exhausted budget compared and
    ``ready`` the backlog queued behind it — counted in the scope of that
    budget, so a host-wide hold reports the whole host, a board's hold its own
    board, and a per-profile hold that assignee's queued cards. ``scope`` names
    which cap bound: ``max_in_progress`` is the host-wide cap, ``max_spawn``
    one board's, ``max_in_progress_per_profile`` one assignee's.

    ``profile`` is the capped assignee for a per-profile hold (``None``
    otherwise). ``host_running``/``host_limit`` carry the host budget the
    per-profile hold sat under, so the line can prove the fleet had headroom
    instead of leaving the operator to check ``max_in_progress`` by hand.
    """

    running: int
    limit: int
    ready: int
    scope: str
    profile: Optional[str] = None
    host_running: Optional[int] = None
    host_limit: Optional[int] = None


@dataclass(frozen=True)
class HealthNotice:
    """One line of dispatcher telemetry: what to say, and how loudly."""

    level: int
    message: str


def level_word(level: int) -> str:
    """The short severity word a CLI surface prints next to a notice."""
    return "WARN" if level >= logging.WARNING else "INFO"


def describe_suppression(results: Iterable[Optional[DispatchResult]]) -> str:
    """One line naming why the tick(s) held ready work back, or ``""``.

    ``active_pr=1, recent_success=2, rate_limited=1, skipped_locked=1,
    memory_pressure=critical`` — the respawn-guard reasons counted per task
    plus the tick-level holds. Feeds the "dispatcher stuck" warnings of the
    CLI daemon and the embedded gateway dispatcher, which otherwise report a
    bare zero-spawn count while ``hermes kanban tail`` is the only place the
    guard reason is written (#111910).
    """
    counts: dict[str, int] = {}
    pressure: Optional[str] = None
    for res in results:
        if res is None:
            continue
        for _task_id, reason in res.respawn_guarded:
            counts[reason] = counts.get(reason, 0) + 1
        if res.rate_limited:
            counts["rate_limited"] = counts.get("rate_limited", 0) + len(res.rate_limited)
        if res.skipped_locked:
            counts["skipped_locked"] = counts.get("skipped_locked", 0) + 1
        if res.memory_pressure:
            pressure = res.memory_pressure
    parts = [f"{k}={v}" for k, v in sorted(counts.items())]
    if pressure:
        parts.append(f"memory_pressure={pressure}")
    return ", ".join(parts)


def queued_ready_count(conn: sqlite3.Connection) -> int:
    """Ready cards queued behind whatever budget is about to refuse this tick.

    Read only when a budget actually holds a tick (hold lines are rare, so this
    COUNT never sits in the hot path). A board's tick counts its own DB, which
    is exactly the backlog that board's hold explains.
    """
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM tasks WHERE status = 'ready'"
        ).fetchone()
        return int(row[0]) if row is not None else 0
    except sqlite3.Error:
        return 0


def record_capacity_hold(
    result: DispatchResult,
    conn: sqlite3.Connection,
    running: int,
    limit: int,
    scope: str,
) -> None:
    """Stamp a host/board saturation hold, but only when work is queued.

    A full fleet with an empty ready queue is idle, not at capacity: recording
    a hold there would claim cards are waiting when none are, and it would end
    a live episode's suppression early.
    """
    ready = queued_ready_count(conn)
    if ready <= 0:
        return
    result.capacity_hold = CapacityHold(
        running=running, limit=limit, ready=ready, scope=scope,
    )


def record_profile_capacity_hold(
    result: DispatchResult,
    queued_rows: Iterable,
    *,
    spawned: int,
    per_profile_cap: Optional[int],
    per_profile_running: dict,
    host_running: Optional[int] = None,
    host_limit: Optional[int] = None,
) -> None:
    """Stamp a per-profile hold when host headroom existed but a profile's cap didn't.

    Host and board caps are checked before any lane runs, so reaching here with
    zero spawns means the fleet had budget available. If the queued rows the
    loop refused were all deferred by ``max_in_progress_per_profile`` — and none
    by the respawn guard, which is a different, already-reported reason — the
    tick is at that assignee's ceiling, not broken. Without this stamp the
    per-profile cap read as "dispatcher stuck": measured 2026-11-25, host 4/6
    with two profiles at 2/2 logged 269 consecutive stuck ticks on a healthy
    fleet.
    """
    if spawned or per_profile_cap is None or result.capacity_hold is not None:
        return
    queued_ids = {row["id"] for row in queued_rows}
    capped = [
        (task_id, assignee)
        for task_id, assignee, _current in result.skipped_per_profile_capped
        if task_id in queued_ids
    ]
    if not capped:
        return
    if any(task_id in queued_ids for task_id, _reason in result.respawn_guarded):
        return
    counts: dict[str, int] = {}
    for _task_id, assignee in capped:
        counts[assignee] = counts.get(assignee, 0) + 1
    assignee = max(counts, key=counts.get)
    result.capacity_hold = CapacityHold(
        running=per_profile_running.get(assignee, 0),
        limit=per_profile_cap,
        ready=counts[assignee],
        scope=SCOPE_PROFILE,
        profile=assignee,
        host_running=host_running,
        host_limit=host_limit,
    )


def select_capacity_hold(
    results: Iterable[Optional[DispatchResult]],
) -> Optional[CapacityHold]:
    """The capacity hold that explains this tick, if a budget was spent.

    A host-wide hold (``max_in_progress``) explains every board at once, so it
    wins; then a board's own cap; otherwise the per-profile hold with the
    largest backlog is the one an operator needs to hear about.
    """
    holds = [
        hold
        for hold in (getattr(res, "capacity_hold", None) for res in results)
        if hold is not None
    ]
    if not holds:
        return None
    for scope in (SCOPE_HOST, SCOPE_BOARD):
        for hold in holds:
            if hold.scope == scope:
                return hold
    return max(holds, key=lambda hold: hold.ready)


def at_capacity_message(hold: CapacityHold) -> str:
    """The saturation line — a budget is spent, so nothing spawned.

    Never shares wording with :func:`stuck_message`: one line means "the fleet
    is full, this is working as designed", the other means "something is
    broken". A per-profile hold names the assignee and the host headroom it sat
    under, because that is precisely the case the old line mislabelled.
    """
    if hold.scope == SCOPE_PROFILE:
        host = ""
        if hold.host_running is not None and hold.host_limit is not None:
            host = f" (host {hold.host_running}/{hold.host_limit})"
        name = hold.profile or "an assignee"
        return (
            f"kanban dispatcher at capacity: {name} {hold.running}/{hold.limit} running"
            f" at the {hold.scope} cap{host}, {hold.ready} ready held for it; that"
            f" per-profile budget is exhausted, so this tick declined to spawn and"
            f" queued work waits for one of {name}'s workers to finish."
        )
    return (
        f"kanban dispatcher at capacity: {hold.running}/{hold.limit} running, "
        f"{hold.ready} ready; the {hold.scope} budget is exhausted, so this tick "
        f"declined to spawn and queued work waits for a running worker to finish."
    )


def stuck_message(bad_ticks: int, held: str = "") -> str:
    """The fault line — the budget was available and nothing spawned anyway."""
    detail = f" Last tick held back: {held}." if held else ""
    return (
        f"kanban dispatcher stuck: ready queue non-empty for {bad_ticks} consecutive ticks"
        f" but 0 workers spawned even though the spawn budget was available.{detail}"
        f" Check profile health (venv, PATH, credentials) and `hermes kanban list --status"
        f" ready` / `hermes kanban list --status blocked` for recent spawn_failed tasks."
    )


class DispatcherHealthMonitor:
    """Decides what the dispatcher says about its own health.

    The verdict is fleet-wide: one tick either produced workers or it did
    not, and the reason is read from the tick results themselves. A tick whose
    budget was exhausted is saturation — reported once per episode and never
    as a fault. A tick that had budget available and still spawned nobody is a
    fault, and keeps the loud ``dispatcher stuck`` wording.

    The monitor holds the counters, so one instance per dispatcher surface
    keeps the streak across ticks.
    """

    def __init__(
        self,
        *,
        window: int = HEALTH_WINDOW,
        rate_limit: int = HEALTH_RATE_LIMIT_SECONDS,
    ) -> None:
        self._window = window
        self._rate_limit = rate_limit
        self._fault_ticks = 0
        self._last_fault_at = 0.0
        self._capacity_reported = False
        self._last_capacity_at = 0.0

    def reset(self) -> None:
        """Forget the current streak and episode (the dispatcher was paused)."""
        self._fault_ticks = 0
        self._capacity_reported = False

    def observe(
        self,
        *,
        results: Iterable[Optional[DispatchResult]],
        ready_pending: bool,
        any_spawned: bool,
        now: Optional[float] = None,
    ) -> Optional[HealthNotice]:
        """The line to log for this tick, or ``None`` when there is nothing to say.

        ``results`` are the tick's dispatch results (one per board),
        ``ready_pending`` says whether work is waiting that the dispatcher
        would spawn for, and ``any_spawned`` whether this tick started any
        worker.
        """
        now = time.time() if now is None else now
        results = list(results)
        hold = select_capacity_hold(results)
        if hold is not None and not any_spawned:
            # A budget refused the tick: backpressure, not a fault. It must
            # never reach the "stuck" line, and it is said once per episode.
            self._fault_ticks = 0
            if self._capacity_reported:
                return None
            self._capacity_reported = True
            if now - self._last_capacity_at < self._rate_limit:
                return None
            self._last_capacity_at = now
            return HealthNotice(logging.INFO, at_capacity_message(hold))
        # No hold: the budget was available, so any saturation episode is over
        # and the next one may be reported again.
        self._capacity_reported = False
        if not (ready_pending and not any_spawned):
            # The fleet is working, or there is nothing to work on: no verdict.
            self._fault_ticks = 0
            return None
        self._fault_ticks += 1
        if self._fault_ticks < self._window:
            return None
        if now - self._last_fault_at < self._rate_limit:
            return None
        self._last_fault_at = now
        return HealthNotice(
            logging.WARNING,
            stuck_message(self._fault_ticks, describe_suppression(results)),
        )
