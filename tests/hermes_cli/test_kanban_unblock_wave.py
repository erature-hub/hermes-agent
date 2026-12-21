"""Containment regression: a bulk unblock wave must not release human parks
or structural gate cards.

The live breach this pins (2026-12-20): a wave selected five ``blocked``
cards, unblocked them through ``unblock_task`` and the dispatcher claimed the
``[GATE]`` card four seconds later. The gate had NO parents, so the landing
status was ``ready``; its ``block_kind`` was NULL, so a column-only filter
could not see the park. The only durable signal was the ``blocked`` event in
the event log (``_park_intent``).

The fixture below is a board snapshot with the three shapes a wave meets:

* ordinary breaker-parked work (status ``blocked``, no ``blocked`` event),
* a human-parked work card (``block_task(kind="needs_input")``),
* a ``t_7e1ec51f``-shaped parentless ``[GATE]`` created ``blocked``.

Only the first may be released, and the gate must stay unclaimable across
``recompute_ready`` and a dispatcher tick.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB (the board snapshot)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _breaker_parked_work(conn, title: str, assignee: str) -> str:
    """A crash/breaker-parked card: ``blocked`` with NO ``blocked`` event.

    This is the shape the dispatcher's failure path leaves: an untyped
    blocked row with a ``gave_up`` event. ``_park_intent`` is False, so a
    wave may release it. Mirrors the four ordinary work cards in the breach.
    """
    tid = kb.create_task(conn, title=title, assignee=assignee)
    conn.execute(
        "UPDATE tasks SET status = 'blocked', block_kind = NULL, "
        "current_run_id = NULL WHERE id = ?",
        (tid,),
    )
    conn.execute(
        "INSERT INTO task_events (task_id, kind, payload, created_at) "
        "VALUES (?, 'gave_up', ?, ?)",
        (tid, '{"failures": 1, "retry_status": "ready"}', int(time.time())),
    )
    conn.commit()
    return tid


def _human_parked_work(conn, title: str, assignee: str) -> str:
    tid = kb.create_task(conn, title=title, assignee=assignee)
    assert kb.block_task(conn, tid, reason="needs a decision", kind="needs_input")
    return tid


def _parentless_gate(conn, title: str, assignee: str = "sentinel") -> str:
    """The live gate's exact shape: parentless, created ``blocked``.

    ``create_task(initial_status="blocked")`` appends the ``blocked`` event
    and leaves ``block_kind`` NULL, which is why a block_kind-only wave
    filter would have selected it.
    """
    return kb.create_task(conn, title=title, assignee=assignee, initial_status="blocked")


def test_mixed_wave_releases_only_ordinary_work(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        work = _breaker_parked_work(conn, "[WORK] crash recovery", "cypher")
        parked = _human_parked_work(conn, "[WORK] waiting on a decision", "cypher")
        gate = _parentless_gate(
            conn,
            "[GATE] Erature Desktop release gate — holds the epic root until close-out",
        )

        result = kb.unblock_wave(conn, [work, parked, gate])

        assert result["released"] == [work]
        assert {s["id"]: s["reason"] for s in result["skipped"]} == {
            parked: "human_park",
            gate: "gate",
        }

        assert kb.get_task(conn, work).status == "ready"
        assert kb.get_task(conn, parked).status == "blocked"
        assert kb.get_task(conn, gate).status == "blocked"

        # The park is in the EVENT LOG, and the gate's block_kind is NULL:
        # a block_kind-only filter would have missed both.
        assert kb.get_task(conn, gate).block_kind is None
        assert kb._park_intent(conn, parked, "needs_input") is True
        assert kb._park_intent(conn, gate, None) is True

        # The same refusal holds even if a runner calls the single-card path
        # directly instead of the wave helper.
        assert kb.unblock_task(conn, parked) is False
        assert kb.unblock_task(conn, gate) is False
        assert kb.get_task(conn, gate).status == "blocked"

        # Promotion + a real dispatcher tick must not make the gate claimable.
        assert kb.recompute_ready(conn) == 0
        spawned: list[str] = []

        def _spawn(task, workspace):
            spawned.append(task.id)
            return None

        kbd.dispatch_once(conn, spawn_fn=_spawn, max_in_progress=10)

        assert gate not in spawned
        assert parked not in spawned
        gate_after = kb.get_task(conn, gate)
        parked_after = kb.get_task(conn, parked)
        assert gate_after.status == "blocked"
        assert gate_after.current_run_id is None
        assert parked_after.status == "blocked"
        assert parked_after.current_run_id is None
        assert kb.claim_task(conn, gate) is None
        assert kb.claim_task(conn, parked) is None


def test_lock_title_is_refused_even_without_a_park_event(kanban_home: Path) -> None:
    """A ``[LOCK]`` title is structural even if its event log was lost."""
    with kbc.connect() as conn:
        lock = kb.create_task(conn, title="[LOCK] release lane", assignee="sentinel")
        conn.execute(
            "UPDATE tasks SET status = 'blocked', block_kind = NULL WHERE id = ?",
            (lock,),
        )
        conn.commit()

        assert kb.unblock_refusal_reason(conn, lock) == "gate"
        assert kb.unblock_task(conn, lock) is False
        assert kb.get_task(conn, lock).status == "blocked"
        assert kb.unblock_wave(conn, [lock])["released"] == []
        assert kb.recompute_ready(conn) == 0
        assert kb.claim_task(conn, lock) is None


def test_gate_stays_unclaimable_even_if_a_writer_forces_it_ready(
    kanban_home: Path,
) -> None:
    """Structural defense in depth: the claim path refuses a gate title.

    A wave is not the only way a gate could become ready — a raw write, a
    restored snapshot or an explicit force could. The dispatcher must still
    never claim a structural lock.
    """
    with kbc.connect() as conn:
        gate = _parentless_gate(
            conn,
            "[GATE] Erature Desktop release gate — holds the epic root until close-out",
        )

        assert kb.unblock_task(conn, gate, force=True) is True
        assert kb.get_task(conn, gate).status == "ready"

        assert kb.recompute_ready(conn) == 0
        spawned: list[str] = []

        def _spawn(task, workspace):
            spawned.append(task.id)
            return None

        kbd.dispatch_once(conn, spawn_fn=_spawn, max_in_progress=10)

        assert gate not in spawned
        assert kb.claim_task(conn, gate) is None
        assert kb.claim_review_task(conn, gate) is None
        assert kb.get_task(conn, gate).current_run_id is None


def test_explicit_operator_force_still_releases_a_park(kanban_home: Path) -> None:
    """The safe default must not turn a human park into a permanent one."""
    with kbc.connect() as conn:
        parked = _human_parked_work(conn, "[WORK] approved by operator", "cypher")

        assert kb.unblock_task(conn, parked) is False
        assert kb.get_task(conn, parked).status == "blocked"

        assert kb.unblock_task(conn, parked, force=True) is True
        assert kb.get_task(conn, parked).status == "ready"
        # The release is in the event log, so a later wave sees no park.
        assert kb.unblock_refusal_reason(conn, parked) is None