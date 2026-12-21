"""Regression tests for the ``schedule`` -> ``unblock`` park bypass.

THE DEFECT
==========
``schedule_task`` is the TIME lane: it parks a card in ``scheduled`` until its
window opens, and its docstring says so — *"waiting on time, not a human"*.
Nothing stopped it from taking a card that was HELD FOR A HUMAN
(``block_task(kind="needs_input" | "capability")``) and rewriting the one
column that records the gate::

    schedule_task -> status='scheduled'    # the park is laundered into a deferral
    unblock_task  -> status='ready'        # the paired resume releases the card

``block_kind`` survives both writes, but the resume path
(``_resume_status_from_events``) resolves a parentless card to ``ready`` and
never consults ``_park_intent`` — so the gate in the column is never read and
the card respawns with none of the human input it was waiting for.

Measured 2026-11-30 on the deployed runtime (``a39b00bf378``), on
``origin/main`` plus #19, and on ``fork/main`` (which carries #19's
``_park_intent``): all three landed ``ready``. #19 fixed the *promotion* lane
(a park whose status column drifted to ``todo``); it does not cover the
*schedule/resume* lane, because there ``block_kind`` still names the gate and
only the status is rewritten.

WHAT THESE TESTS PIN
====================
* The time lane REFUSES a card held for a human, and writes nothing — no
  status, no ``scheduled`` event (AC1).
* An explicit operator ``unblock`` still releases the park, and the released
  card is a plain card again: it can be scheduled afterwards. The guard must
  not turn a park into a permanent one (AC2).
* ``dependency`` is not a park: a dependency wait can be deferred by the time
  lane, and it still promotes the moment its parent lands — a blanket
  "``block_kind IS NOT NULL`` -> refuse" rule would strand every dependency
  lane (AC3).
* A park is identified by the EVENT LOG, so it holds whatever the status
  column drifted to (the root-side twin of #19).
* The ordinary card is untouched: ready -> scheduled -> ready.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _park(conn, task_id: str, kind: str = "needs_input"):
    """Claim then block ``task_id`` for a human; returns the parked row."""
    kb.claim_task(conn, task_id)
    assert kb.block_task(
        conn, task_id, kind=kind, reason="awaiting a human decision",
        expected_run_id=kb.get_task(conn, task_id).current_run_id,
    )
    parked = kb.get_task(conn, task_id)
    assert parked.block_kind == kind
    return parked


# ---------------------------------------------------------------------------
# AC1: schedule -> auto-resume must not release a human park
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["needs_input", "capability"])
def test_schedule_then_auto_resume_does_not_release_a_human_park(
    kanban_home: Path, kind: str,
) -> None:
    """The measured sequence, driven the way automation drives it.

    A parentless root is parked for a human, the time lane is asked to hold it
    until a window opens, and the paired resume fires — as it only ever can —
    for a card that actually entered ``scheduled``. The card must still be
    waiting on its human afterwards.

    Before the fix: ``schedule_task`` returned True, the resume ran, and the
    card landed ``ready`` — a respawn with none of the input it was waiting for.
    """
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="parentless root", assignee="cypher")
        _park(conn, task_id, kind)
        assert kb.get_task(conn, task_id).status == "blocked"

        scheduled = kb.schedule_task(conn, task_id, reason="hold until the window opens")
        if scheduled:
            # The resume is paired to the deferral the automation issued; with
            # no deferral there is nothing to resume.
            kb.unblock_task(conn, task_id)

        task = kb.get_task(conn, task_id)
        assert task.status != "ready", (
            "a card parked for a human must not come back dispatchable just "
            "because the time lane touched it"
        )
        assert task.block_kind == kind, "the gate must still be named on the card"


def test_schedule_refuses_a_parked_card_and_writes_nothing(kanban_home: Path) -> None:
    """The refusal is a no-op, not a silent status write.

    ``scheduled`` means "waiting on time". A refusal that still moved the card
    (or booked a run) would leave the board lying about why the card is parked.
    """
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="held card", assignee="cypher")
        _park(conn, task_id)
        before = kb.get_task(conn, task_id)

        assert kb.schedule_task(conn, task_id, reason="defer to tomorrow") is False

        after = kb.get_task(conn, task_id)
        assert (after.status, after.block_kind) == (before.status, before.block_kind)
        assert after.current_run_id == before.current_run_id
        assert kb.human_park_kind(conn, task_id) == "needs_input"
        assert conn.execute(
            "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'scheduled'",
            (task_id,),
        ).fetchone()[0] == 0


def test_schedule_refuses_a_park_whose_status_column_drifted(kanban_home: Path) -> None:
    """The park lives in the event log, so a drifted column cannot launder it.

    This is the root-side twin of #19: several writers rewrite the status
    column without recording a release, so the guard must read the decision,
    not the column.
    """
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="drifted park", assignee="cypher")
        _park(conn, task_id)
        conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (task_id,))
        conn.commit()
        assert kb.get_task(conn, task_id).status == "todo"

        assert kb.schedule_task(conn, task_id, reason="defer to tomorrow") is False
        assert kb.get_task(conn, task_id).status == "todo"


# ---------------------------------------------------------------------------
# AC2: the guard must not turn a park into a permanent one
# ---------------------------------------------------------------------------


def test_explicit_unblock_still_releases_the_park(kanban_home: Path) -> None:
    """An operator ``unblock`` releases the gate — and the card is free again."""
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="held card", assignee="cypher")
        _park(conn, task_id)
        assert kb.schedule_task(conn, task_id, reason="defer to tomorrow") is False

        assert kb.unblock_task(conn, task_id, force=True) is True
        released = kb.get_task(conn, task_id)
        assert released.status == "ready", "the operator's release is not a park"
        assert kb.human_park_kind(conn, task_id) is None

        # A released card is an ordinary card: the time lane accepts it again.
        assert kb.schedule_task(conn, task_id, reason="defer to tomorrow") is True
        assert kb.get_task(conn, task_id).status == "scheduled"


# ---------------------------------------------------------------------------
# AC3: the dependency lane is not a human gate
# ---------------------------------------------------------------------------


def test_dependency_wait_can_be_deferred_and_still_promotes(kanban_home: Path) -> None:
    """``dependency`` waits on parents, not on people: never refuse it.

    A blanket "``block_kind IS NOT NULL`` -> refuse" rule would strand every
    dependency-wait card on the board, and a refuse-everything guard would
    break the deferral of a card that only waits on upstream work.
    """
    with kbc.connect() as conn:
        parent_id = kb.create_task(conn, title="epic root")
        child_id = kb.create_task(conn, title="dependency waiter")

        claimed = kb.claim_task(conn, child_id)
        kb.link_tasks(
            conn, parent_id, child_id, expected_child_run_id=claimed.current_run_id,
        )
        assert kb.block_task(
            conn, child_id, kind="dependency", reason="waiting on the epic",
            expected_run_id=claimed.current_run_id,
        )
        waiter = kb.get_task(conn, child_id)
        assert (waiter.status, waiter.block_kind) == ("todo", "dependency")
        assert kb.human_park_kind(conn, child_id) is None

        # The time lane may defer it...
        assert kb.schedule_task(conn, child_id, reason="park until the window") is True
        assert kb.get_task(conn, child_id).status == "scheduled"

        # ...and the resume still re-gates on the open parent.
        assert kb.unblock_task(conn, child_id) is True
        assert kb.get_task(conn, child_id).status == "todo"

        # The parent lands: the dependency lane promotes. No strand.
        kb.claim_task(conn, parent_id)
        kb.complete_task(conn, parent_id, result="done")
        kb.recompute_ready(conn)
        assert kb.get_task(conn, child_id).status == "ready"


# ---------------------------------------------------------------------------
# The ordinary card: both lanes still work
# ---------------------------------------------------------------------------


def test_plain_card_still_schedules_and_resumes(kanban_home: Path) -> None:
    """No park, no guard: ready -> scheduled -> ready."""
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="ordinary card", assignee="cypher")
        assert kb.get_task(conn, task_id).status == "ready"
        assert kb.human_park_kind(conn, task_id) is None

        assert kb.schedule_task(conn, task_id, reason="defer to tomorrow") is True
        assert kb.get_task(conn, task_id).status == "scheduled"

        assert kb.unblock_task(conn, task_id) is True
        assert kb.get_task(conn, task_id).status == "ready"
