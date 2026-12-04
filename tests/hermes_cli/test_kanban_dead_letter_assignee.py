"""A card assigned to a profile that exists nowhere is rescued, not parked.

Regression for the 2026-12-03 dead-letter queue: seven cards (one p0) had been
sitting in ``ready`` since filing, because their assignee named no profile on
this host and the dispatcher's only response was one ``skipped_nonspawnable``
event per card. ``era`` -- the presentation label of this host's ``default``
profile -- was the recurring name, so the fleet showed zero running while its
queue was unreachable.

Three contracts are pinned here:

* a card whose assignee exists NOWHERE is reattached and dispatched under the
  owner the name means (its display-name profile) or else
  ``kanban.default_assignee``, with an ``assigned`` event naming the old value;
* a name that resolves somewhere -- a live profile that a plugin runs on another
  host, or any name on a board shared across homes (``kanban.dispatch_profiles``)
  -- is still parked: rewriting it would be theft, not repair;
* the dispatcher's health line names the dead-letter cards, so the next one is
  alarmed rather than discovered by hand.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dead_letter as kbdl
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def lanes(monkeypatch):
    """Profile resolution: ``cypher``/``default``/``sentinel``/``far-away`` are
    live profiles on this host; ``era`` is nobody's.

    ``far-away`` stands for a profile this dispatcher still must never rewrite
    (it exists, so the resolver has a real answer); the base gate is
    ``profiles.profile_exists``, so only a name with no home at all is dead.
    """
    from hermes_cli import profiles

    live_here = {"cypher", "default", "sentinel", "far-away"}

    monkeypatch.setattr(profiles, "profile_exists", lambda name: name in live_here)
    return live_here


def _spawn(seen: list[str]):
    def spawn(task, _workspace, board=None):
        seen.append(task.assignee)
        return 4242

    return spawn


def _events(conn, task_id):
    return [(e.kind, e.payload) for e in kb.list_events(conn, task_id)]


def test_era_card_is_dispatched_as_default_assignee(kanban_home, lanes):
    """RED: a card on the label of the default profile runs instead of parking."""
    seen: list[str] = []
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="era")
        res = kbd.dispatch_once(conn, spawn_fn=_spawn(seen), default_assignee="cypher")
        task = kb.get_task(conn, tid)
        events = _events(conn, tid)

    assert seen == ["cypher"], "the dead-letter card must be spawned this tick"
    assert task is not None and task.assignee == "cypher"
    assert res.spawned and res.spawned[0][1] == "cypher"
    assert res.dead_letter == [(tid, "era", "cypher")]
    assigned = [payload for kind, payload in events if kind == "assigned"]
    assert assigned == [{
        "assignee": "cypher",
        "previous": "era",
        "source": kbdl.SOURCE_DEFAULT,
    }], events
    # The rescue replaces the skip evidence: one owner exists now, so the card is
    # not also branded as unspawnable.
    assert "skipped_nonspawnable" not in [kind for kind, _ in events]


def test_display_label_targets_the_profile_it_names(kanban_home, lanes, monkeypatch):
    """``era`` means ``default`` exactly: the label outranks the configured default."""
    from hermes_cli import kanban_assignee_guard

    monkeypatch.setattr(
        kanban_assignee_guard, "display_name_profile",
        lambda name: "default" if name == "era" else None,
    )
    seen: list[str] = []
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="era")
        res = kbd.dispatch_once(conn, spawn_fn=_spawn(seen), default_assignee="cypher")
        events = _events(conn, tid)

    assert seen == ["default"]
    assert res.dead_letter == [(tid, "era", "default")]
    assert [payload for kind, payload in events if kind == "assigned"] == [{
        "assignee": "default",
        "previous": "era",
        "source": kbdl.SOURCE_LABEL,
    }]


def test_no_usable_default_keeps_the_card_parked_and_visible(kanban_home, lanes):
    """Without an owner to reattach to, the card keeps its skip evidence."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="era")
        res = kbd.dispatch_once(conn, spawn_fn=_spawn([]), default_assignee=None)
        task = kb.get_task(conn, tid)
        kinds = [kind for kind, _ in _events(conn, tid)]

    assert task is not None and task.assignee == "era"
    assert res.spawned == []
    assert res.skipped_nonspawnable == [tid]
    assert res.dead_letter == [(tid, "era", None)]
    assert kinds.count("skipped_nonspawnable") == 1


def test_live_profile_is_never_rewritten(kanban_home, lanes):
    """A name that resolves here is its own card's owner: no rewrite, no rescue."""
    seen: list[str] = []
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="far-away")
        res = kbd.dispatch_once(conn, spawn_fn=_spawn(seen), default_assignee="cypher")
        task = kb.get_task(conn, tid)

    assert seen == ["far-away"], "a live profile's card runs for that profile"
    assert task is not None and task.assignee == "far-away"
    assert res.dead_letter == []


def test_shared_board_claims_nothing_it_is_not_listed_for(kanban_home, lanes, monkeypatch):
    """``kanban.dispatch_profiles`` present: no rewrite, fail closed (#110995)."""
    monkeypatch.setattr(kbd, "_claims_shared_board", lambda: True)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="era")
        res = kbd.dispatch_once(conn, spawn_fn=_spawn([]), default_assignee="cypher")
        task = kb.get_task(conn, tid)

    assert task is not None and task.assignee == "era"
    assert res.skipped_nonspawnable == [tid]
    assert res.dead_letter == [(tid, "era", None)]


def test_dry_run_reports_the_rescue_without_writing(kanban_home, lanes):
    """``--dry-run`` must name the cards and change nothing."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="era")
        res = kbd.dispatch_once(conn, dry_run=True, default_assignee="cypher")
        task = kb.get_task(conn, tid)
        kinds = [kind for kind, _ in _events(conn, tid)]

    assert task is not None and task.assignee == "era"
    assert res.dead_letter == [(tid, "era", "cypher")]
    assert "assigned" not in kinds
    assert "skipped_nonspawnable" not in kinds


def test_parked_card_is_booked_once_across_ticks(kanban_home, lanes):
    """The skip evidence stays write-once; the alarm entry is once per tick."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="era")
        first = kbd.dispatch_once(conn, spawn_fn=_spawn([]), default_assignee=None)
        for _ in range(2):
            kbd.dispatch_once(conn, spawn_fn=_spawn([]), default_assignee=None)
        kinds = [kind for kind, _ in _events(conn, tid)]

    assert kinds.count("skipped_nonspawnable") == 1
    assert first.dead_letter == [(tid, "era", None)]


def test_rescue_happens_even_when_the_fleet_is_saturated(kanban_home, lanes):
    """The pre-budget sweep routes a dead-letter card, so a full fleet still
    explains (and repairs) the card instead of hiding it until capacity frees."""
    seen: list[str] = []
    with kbc.connect() as conn:
        blocker = kb.create_task(conn, title="blocker", assignee="cypher")
        assert kb.claim_task(conn, blocker) is not None
        tid = kb.create_task(conn, title="card", assignee="era")
        res = kbd.dispatch_once(
            conn, spawn_fn=_spawn(seen), default_assignee="cypher", max_spawn=0,
        )
        task = kb.get_task(conn, tid)

    assert seen == [], "max_spawn=0: the lane loop never runs"
    assert task is not None and task.assignee == "cypher", "the rewrite is not a spawn"
    assert res.dead_letter == [(tid, "era", "cypher")]


def test_health_line_names_the_dead_letter_cards():
    """One readable WARNING instead of a bucket of task ids nobody reads."""
    line = kbd.describe_dead_letters([
        kbd.DispatchResult(dead_letter=[("t_aaa", "era", "default"), ("t_bbb", "era", None)]),
    ])
    assert "dead-letter" in line
    assert "era" in line
    assert "t_aaa" in line
    assert "1 reattached to default" in line
    assert "1 stayed in ready" in line
    assert kbd.describe_dead_letters([kbd.DispatchResult()]) == ""


def test_dead_letter_predicate_is_narrow(lanes):
    """Only a name that resolves nowhere at all is a dead letter."""
    assert kbdl.dead_letter("era") is True
    assert kbdl.dead_letter("cypher") is False
    assert kbdl.dead_letter("far-away") is False, "a live-but-foreign profile is not dead"
    assert kbdl.dead_letter("") is False
