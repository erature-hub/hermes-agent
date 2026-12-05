"""Dispatcher health: saturation is reported as backpressure, faults as faults.

Regression for the 2026-11-25 fleet where ``gateway.run`` logged "kanban
dispatcher stuck: ready queue non-empty for N consecutive ticks but 0 workers
spawned" 396 times while nothing was wrong: six workers were alive at the
configured ``max_in_progress=6`` and ten cards were simply queued. The same
line was also the only signal for a REAL fault, so neither reading was
actionable.

Two contracts are pinned here:

* a tick held by a concurrency budget records a :class:`CapacityHold` naming
  that budget (host, board, or one assignee's per-profile cap), and the health
  monitor reports it once per episode at INFO with saturation wording;
* a tick with budget available that still spawns nobody records no hold and
  keeps the loud ``dispatcher stuck`` WARNING — a different message that never
  shares wording with the capacity line.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban_dispatch_health import (
    HEALTH_WINDOW,
    SCOPE_BOARD,
    SCOPE_HOST,
    SCOPE_PROFILE,
    CapacityHold,
    DispatcherHealthMonitor,
    at_capacity_message,
    select_capacity_hold,
    stuck_message,
)


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_spawn(task, workspace, board=None):
    return 42


def _claim(conn: sqlite3.Connection, title: str, assignee: str) -> str:
    tid = kb.create_task(conn, title=title, assignee=assignee)
    assert kb.claim_task(conn, tid) is not None
    return tid


def _guard_with_rate_limit(conn: sqlite3.Connection, task_id: str) -> None:
    """Latest run ``rate_limited`` → ``check_respawn_guard`` holds the card."""
    now = int(time.time())
    with kb.write_txn(conn):
        conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, outcome, "
            "started_at, ended_at) VALUES (?, 'alice', 'rate_limited', "
            "'rate_limited', ?, ?)",
            (task_id, now, now),
        )


def _result(hold=None, guarded=()):
    return kbd.DispatchResult(capacity_hold=hold, respawn_guarded=list(guarded))


# ---------------------------------------------------------------------------
# Dispatch: the hold is actually recorded (the field existed but was never set)
# ---------------------------------------------------------------------------


def test_full_host_budget_records_a_host_hold(kanban_home, all_assignees_spawnable):
    """6/6 running with 10 ready used to look exactly like a broken dispatcher."""
    with kbc.connect() as conn:
        for i in range(2):
            _claim(conn, f"busy-{i}", "alice")
        for i in range(3):
            kb.create_task(conn, title=f"queued-{i}", assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, max_in_progress=2)

    assert not res.spawned
    hold = res.capacity_hold
    assert hold is not None
    assert (hold.scope, hold.running, hold.limit, hold.ready) == (SCOPE_HOST, 2, 2, 3)


def test_board_cap_records_a_board_hold(kanban_home, all_assignees_spawnable):
    with kbc.connect() as conn:
        _claim(conn, "busy", "alice")
        for i in range(2):
            kb.create_task(conn, title=f"queued-{i}", assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, max_spawn=1)

    assert not res.spawned
    hold = res.capacity_hold
    assert hold is not None
    assert (hold.scope, hold.running, hold.limit, hold.ready) == (SCOPE_BOARD, 1, 1, 2)


def test_per_profile_hold_when_the_host_has_headroom(
    kanban_home, all_assignees_spawnable,
):
    """Host 4/6 with two profiles at 2/2: a per-profile ceiling, not a fault.

    This is the exact shape Rayze measured on 2026-11-25 (host slots idle, all
    ready cards on capped assignees) that logged 269 consecutive stuck ticks.
    """
    with kbc.connect() as conn:
        _claim(conn, "busy", "cypher")
        for i in range(3):
            kb.create_task(conn, title=f"queued-{i}", assignee="cypher")
        res = kbd.dispatch_once(
            conn,
            spawn_fn=_fake_spawn,
            max_in_progress=6,
            max_in_progress_per_profile=1,
        )

    assert not res.spawned
    hold = res.capacity_hold
    assert hold is not None
    assert hold.scope == SCOPE_PROFILE
    assert hold.profile == "cypher"
    assert (hold.running, hold.limit, hold.ready) == (1, 1, 3)
    assert (hold.host_running, hold.host_limit) == (1, 6)


def test_no_hold_when_the_tick_spawned_someone(kanban_home, all_assignees_spawnable):
    """One capped profile next to a free one is not fleet saturation."""
    with kbc.connect() as conn:
        _claim(conn, "busy", "cypher")
        kb.create_task(conn, title="cypher-queued", assignee="cypher")
        kb.create_task(conn, title="bob-ready", assignee="bob")
        res = kbd.dispatch_once(
            conn,
            spawn_fn=_fake_spawn,
            max_in_progress=6,
            max_in_progress_per_profile=1,
        )

    assert len(res.spawned) == 1
    assert res.skipped_per_profile_capped  # the cypher card still shows as "busy"
    assert res.capacity_hold is None


def test_available_budget_with_zero_spawns_records_no_hold(
    kanban_home, all_assignees_spawnable,
):
    """The fault branch's input: budget free, nothing spawned, no capacity hold."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="guarded", assignee="alice")
        _guard_with_rate_limit(conn, tid)
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, max_in_progress=6)

    assert not res.spawned
    assert res.respawn_guarded
    assert res.capacity_hold is None


# ---------------------------------------------------------------------------
# Monitor: one line per episode, and the two lines never share wording
# ---------------------------------------------------------------------------


def test_capacity_is_reported_once_per_episode():
    monitor = DispatcherHealthMonitor()
    held = [_result(CapacityHold(6, 6, 10, SCOPE_HOST))]

    first = monitor.observe(
        results=held, ready_pending=True, any_spawned=False, now=1000.0,
    )
    assert first is not None
    assert first.level == logging.INFO
    assert "at capacity" in first.message
    assert "6/6 running" in first.message
    assert "10 ready" in first.message

    # Not one line per tick, and not once a minute either: silence for the
    # rest of the episode.
    for tick in range(1001, 1100):
        assert monitor.observe(
            results=held, ready_pending=True, any_spawned=False, now=float(tick),
        ) is None


def test_a_new_episode_after_recovery_is_reported_again():
    monitor = DispatcherHealthMonitor()
    held = [_result(CapacityHold(6, 6, 10, SCOPE_HOST))]
    assert monitor.observe(
        results=held, ready_pending=True, any_spawned=False, now=1000.0,
    ) is not None
    # Capacity clears (a worker finished): the episode is over.
    assert monitor.observe(
        results=[_result()], ready_pending=True, any_spawned=True, now=1100.0,
    ) is None
    again = monitor.observe(
        results=held, ready_pending=True, any_spawned=False, now=2000.0,
    )
    assert again is not None
    assert "at capacity" in again.message


def test_available_budget_zero_spawns_is_the_stuck_fault():
    monitor = DispatcherHealthMonitor()
    notice = None
    for tick in range(HEALTH_WINDOW):
        notice = monitor.observe(
            results=[_result(guarded=[("t_1", "active_pr")])],
            ready_pending=True,
            any_spawned=False,
            now=1000.0 + tick,
        )
    assert notice is not None
    assert notice.level == logging.WARNING
    assert "dispatcher stuck" in notice.message
    assert "at capacity" not in notice.message
    assert "Last tick held back: active_pr=1." in notice.message


def test_capacity_and_fault_lines_share_no_wording():
    capacity = at_capacity_message(CapacityHold(6, 6, 10, SCOPE_HOST))
    fault = stuck_message(HEALTH_WINDOW, "active_pr=1")
    assert "stuck" not in capacity
    assert "at capacity" not in fault


def test_per_profile_line_names_the_assignee_and_the_host_headroom():
    message = at_capacity_message(
        CapacityHold(
            2, 2, 5, SCOPE_PROFILE,
            profile="cypher", host_running=4, host_limit=6,
        )
    )
    assert "cypher 2/2" in message
    assert "max_in_progress_per_profile" in message
    assert "host 4/6" in message
    assert "5 ready held" in message
    assert "stuck" not in message


def test_host_hold_wins_over_a_per_profile_hold():
    host = CapacityHold(6, 6, 10, SCOPE_HOST)
    profile = CapacityHold(2, 2, 5, SCOPE_PROFILE, profile="cypher")
    assert select_capacity_hold([_result(profile), _result(host)]) is host


def test_capacity_with_a_spawn_is_not_a_saturation_episode():
    """Another board spawned, so the fleet is working: no capacity line."""
    monitor = DispatcherHealthMonitor()
    notice = monitor.observe(
        results=[_result(CapacityHold(6, 6, 10, SCOPE_HOST))],
        ready_pending=True,
        any_spawned=True,
        now=1000.0,
    )
    assert notice is None


def test_pause_resets_the_episode():
    monitor = DispatcherHealthMonitor()
    held = [_result(CapacityHold(6, 6, 10, SCOPE_HOST))]
    assert monitor.observe(
        results=held, ready_pending=True, any_spawned=False, now=1000.0,
    ) is not None
    monitor.reset()
    assert monitor.observe(
        results=held, ready_pending=True, any_spawned=False, now=2000.0,
    ) is not None
