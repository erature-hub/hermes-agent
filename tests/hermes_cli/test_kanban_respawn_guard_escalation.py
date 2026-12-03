"""The respawn guard writes ONE event per hold and parks a card it cannot release.

Regression for a live-board measurement (2026-12-03): a card held by the
``active_pr`` guard wrote 1,068 ``respawn_guarded`` rows in 24 h, held a worker
slot for 131 h, and never transitioned — ``check_respawn_guard`` returned a
reason, ``_dispatch_lane_task`` appended a row and returned False, on every tick,
forever. Neither dispatch timer bounds it: ``max_runtime_seconds`` and
``dispatch_stale_timeout`` both bound a single RUN, and a guarded card never runs.

These tests drive the real dispatcher (``kanban_db_dispatch.dispatch_once``)
against a temp board, so the guard, the strike table, the block transition and the
diagnostics rule are all exercised as shipped.
"""

from __future__ import annotations

from pathlib import Path
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_diagnostics as kd
from hermes_cli import kanban_respawn_guard as krg

PR_COMMENT = "Opened https://github.com/erature-hub/hermes-agent/pull/1234 for this."
# Deliberately does NOT match ``_RESPAWN_BLOCKER_RE``: the guard reason under test
# is ``active_pr``, and a quota/auth-looking error would take priority over it.
NEUTRAL_FAILURE = "worker exited 1: the scratch dir vanished mid-run"


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    kb.init_db()
    with kbc.connect() as conn:
        yield conn


def _card(conn, *, pr: bool = True, failure: str | None = NEUTRAL_FAILURE) -> str:
    tid = kb.create_task(conn, title="card", assignee="worker")
    if pr:
        kb.add_comment(conn, tid, author="worker", body=PR_COMMENT)
    if failure is not None:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET last_failure_error = ? WHERE id = ?", (failure, tid))
    return tid


def _tick(conn, spawn_fn=None):
    return kbd.dispatch_once(conn, dry_run=False, spawn_fn=spawn_fn)


def _kinds(conn, tid) -> list[str]:
    return [e.kind for e in kb.list_events(conn, tid)]


def _block_payload(conn, tid) -> dict:
    payloads = [e.payload for e in kb.list_events(conn, tid) if e.kind == "blocked"]
    assert payloads, f"no blocked event, kinds={_kinds(conn, tid)}"
    return payloads[-1]


def test_guard_writes_one_event_and_parks_the_card_at_the_cap(board):
    """The whole defect: a per-tick row, a card stuck ready forever, no cause named."""
    tid = _card(board)
    ticks = [_tick(board) for _ in range(krg.GUARD_STRIKE_CAP)]

    kinds = _kinds(board, tid)
    task = kb.get_task(board, tid)

    assert kinds.count("respawn_guarded") == 1, kinds
    assert task.status == "blocked"
    assert task.block_kind == krg.BLOCK_KIND
    assert [t for t, _ in ticks[-1].respawn_guard_exhausted] == [tid]
    # The park names the cause, so nobody has to read the guard log to find it.
    assert "active_pr" in _block_payload(board, tid)["reason"]
    assert NEUTRAL_FAILURE in _block_payload(board, tid)["reason"]


def test_guard_keeps_ticking_but_writes_nothing_after_the_first_row(board):
    """Below the cap the card is still guarded — and the log stays at one row."""
    tid = _card(board)
    _tick(board)
    for _ in range(krg.GUARD_STRIKE_CAP - 1):
        _tick(board)
    assert _kinds(board, tid).count("respawn_guarded") == 1


def _review_card(conn) -> str:
    """A card in the review lane — a status ``block_task`` never parks."""
    tid = kb.create_task(conn, title="review card", assignee="worker")
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (tid,))
    return tid


def test_a_day_of_ticks_on_a_never_parked_hold_writes_one_row(board):
    """The review lane is where an aged-out streak used to re-arm the row forever.

    ``review_dispatch`` defaults on, a review-lane hold is ``blocker_auth``, and
    ``_escalate`` only parks ``ready``/``running`` — so the streak can never end by
    parking. Keying the row on the first tick of a streak re-armed it every
    ``GUARD_STRIKE_WINDOW_SECONDS``: 92 rows over 24 h at the shipped 45 s cadence.
    """
    tid = _review_card(board)
    start = 1_700_000_000
    for tick in range(24 * 60 * 60 // 45):  # 24 h at the shipped cadence
        krg.note_guarded_tick(board, tid, "blocker_auth", now=start + tick * 45)

    task = kb.get_task(board, tid)
    assert _kinds(board, tid).count("respawn_guarded") == 1
    assert task.status == "review"
    assert task.block_kind is None


def test_a_streak_that_only_aged_out_writes_no_second_row(board):
    """Crossing the strike window with NOTHING moving on the card is not news.

    The window may still restart the strike COUNT (the park attempt is the only
    thing it affects), but the event write is keyed on ``(reason, watermark)``.
    """
    tid = _review_card(board)
    start = 1_700_000_000
    window = krg.GUARD_STRIKE_WINDOW_SECONDS
    for offset in (0, 45, window + 60, window * 2 + 120):
        krg.note_guarded_tick(board, tid, "blocker_auth", now=start + offset)
        assert _kinds(board, tid).count("respawn_guarded") == 1, offset

    task = kb.get_task(board, tid)
    assert task.status == "review"


def test_a_changed_reason_still_re_arms_the_row(board):
    """The dedupe is per (card, reason): a different hold is different information."""
    tid = _review_card(board)
    start = 1_700_000_000
    krg.note_guarded_tick(board, tid, "blocker_auth", now=start)
    krg.note_guarded_tick(board, tid, "blocker_auth", now=start + 45)
    krg.note_guarded_tick(board, tid, "active_pr", now=start + 90)

    assert _kinds(board, tid).count("respawn_guarded") == 2


def test_a_card_that_recovers_before_the_cap_is_untouched(board):
    """Two guarded ticks then the hold lifts: it must spawn, not be parked."""
    tid = _card(board)
    _tick(board)
    _tick(board)
    # The duplicate-work risk is gone (the PR comment is what held it).
    with kb.write_txn(board):
        board.execute("DELETE FROM task_comments WHERE task_id = ?", (tid,))

    _tick(board, spawn_fn=lambda *a, **k: 4242)

    task = kb.get_task(board, tid)
    assert task.status == "running"
    assert task.block_kind is None
    assert "blocked" not in _kinds(board, tid)


def test_something_else_changing_on_the_card_starts_a_new_streak(board):
    """The dedupe is per STREAK, not per card: a comment re-arms the row."""
    tid = _card(board)
    _tick(board)
    _tick(board)
    kb.add_comment(board, tid, author="operator", body="still working this one")

    _tick(board)
    _tick(board)

    task = kb.get_task(board, tid)
    assert task.status == "ready"
    assert _kinds(board, tid).count("respawn_guarded") == 2


def test_a_spacing_reason_is_never_escalated(board):
    """``recent_success`` releases on its own clock; parking it would need a human."""
    tid = _card(board, pr=False)
    now = int(time.time())
    with kb.write_txn(board):
        board.execute(
            "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at) "
            "VALUES (?, 'worker', 'completed', 'completed', ?, ?)", (tid, now, now),
        )
    assert kbd.check_respawn_guard(board, tid) == "recent_success"

    for _ in range(krg.GUARD_STRIKE_CAP + 1):
        res = _tick(board)

    task = kb.get_task(board, tid)
    assert task.status == "ready"
    assert task.block_kind is None
    assert _kinds(board, tid).count("respawn_guarded") == 1
    assert res.respawn_guard_exhausted == []


def test_a_dry_run_tick_writes_nothing(board):
    tid = _card(board)
    for _ in range(krg.GUARD_STRIKE_CAP):
        kbd.dispatch_once(board, dry_run=True)

    assert _kinds(board, tid).count("respawn_guarded") == 0
    assert kb.get_task(board, tid).status == "ready"
    assert krg.read_guard_state(board, tid) is None


def test_diagnostics_reports_the_parked_card_as_actionable(board):
    """AC3: not merely "stuck" — the hold, the cause, and a way out."""
    tid = _card(board)
    for _ in range(krg.GUARD_STRIKE_CAP):
        _tick(board)

    task = kb.get_task(board, tid)
    diags = kd.compute_task_diagnostics(task, kb.list_events(board, tid), kb.list_runs(board, tid))
    hits = [d for d in diags if d.kind == "respawn_guard_exhausted"]

    assert len(hits) == 1, [d.kind for d in diags]
    diag = hits[0]
    assert diag.severity == "error"
    assert "active_pr" in diag.title
    assert NEUTRAL_FAILURE in diag.detail
    commands = [a.payload.get("command", "") for a in diag.actions if a.kind == "cli_hint"]
    assert any(f"hermes kanban unblock {tid}" in cmd for cmd in commands), diag.actions
    assert any(a.kind == "reassign" for a in diag.actions)


def test_diagnostics_stands_down_once_a_human_comments(board):
    tid = _card(board)
    for _ in range(krg.GUARD_STRIKE_CAP):
        _tick(board)
    kb.add_comment(board, tid, author="operator", body="looking at this")

    task = kb.get_task(board, tid)
    diags = kd.compute_task_diagnostics(task, kb.list_events(board, tid), kb.list_runs(board, tid))
    assert [d for d in diags if d.kind == "respawn_guard_exhausted"] == []


def test_the_diagnostics_command_prints_the_park_with_a_way_out(board, capsys):
    """AC3 at the surface the operator actually runs: `hermes kanban diagnostics`."""
    import argparse

    from hermes_cli import kanban as kanban_cli

    tid = _card(board)
    for _ in range(krg.GUARD_STRIKE_CAP):
        _tick(board)

    rc = kanban_cli._cmd_diagnostics(argparse.Namespace(task=tid, severity=None, json=False))
    out = capsys.readouterr().out

    assert rc == 0
    assert "respawn_guard_exhausted" in out
    assert "active_pr" in out
    assert "Reassign" in out


def test_an_unblocked_card_can_be_guarded_again_and_is_parked_again(board):
    """The park is a human gate, not a lock: unblock re-arms the guard.

    The second park rides the board's existing same-kind recurrence ladder, so it
    may land in ``triage`` instead of ``blocked`` — the invariant is the typed
    block plus a second (not third) event row, not one particular status.
    """
    tid = _card(board)
    for _ in range(krg.GUARD_STRIKE_CAP):
        _tick(board)
    assert kb.get_task(board, tid).status == "blocked"

    kb.unblock_task(board, tid)
    assert kb.get_task(board, tid).status == "ready"
    for _ in range(krg.GUARD_STRIKE_CAP):
        _tick(board)

    task = kb.get_task(board, tid)
    assert task.status in {"blocked", "triage"}
    assert task.block_kind == krg.BLOCK_KIND
    assert _kinds(board, tid).count("respawn_guarded") == 2
