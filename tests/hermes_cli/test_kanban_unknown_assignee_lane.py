"""A card assigned to a name this host has no profile for.

Measured 2026-11-28: a card sat ``ready`` for 23 hours on ``assignee=era`` (the
Prime Agent's identity, not a worker lane) while its detail view showed
``403 profile_scope_mismatch`` and the panel guessed "misspelled / deleted /
pool down". The lane could never exist, so no tick could claim it — and the
dispatcher's ``skipped_nonspawnable`` guard never ran because it sits *behind*
the spawn-budget gate.

These tests pin the three places that let that happen: the CLI accepting the
assignee at all, the dispatcher evaluating it only when it had budget, and the
diagnostic blaming anything but the lane itself.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

ROOT = Path(__file__).parents[2]


@pytest.fixture
def lane_home(tmp_path, monkeypatch):
    """A home with ONE live lane (``cypher``) and no ``era``."""
    home = tmp_path / ".hermes"
    profile = home / "profiles" / "cypher"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _assignee_of(task_id: str) -> str | None:
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, task_id)
    assert task is not None
    return task.assignee


# ---------------------------------------------------------------------------
# AC1 — a dead card must not be creatable / assignable from the CLI
# ---------------------------------------------------------------------------


def test_create_refuses_an_assignee_with_no_profile(lane_home):
    out = kc.run_slash("create 'dead lane card' --assignee era")
    assert "no profile named 'era'" in out
    assert "cypher" in out, "the refusal must name the live profiles"
    assert "could never be dispatched" in out
    with kbc.connect_closing() as conn:
        assert kb.list_tasks(conn) == [], "a refused create must write no card"


def test_create_cli_exits_nonzero_on_a_dead_assignee(lane_home):
    """The refusal has to reach the shell: a silent success is how a dead card
    gets born in a script."""
    env = os.environ.copy()
    env["HERMES_HOME"] = str(lane_home)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "kanban", "create", "dead", "--assignee", "era"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False, timeout=120,
    )
    assert proc.returncode == 2, (proc.returncode, proc.stdout, proc.stderr)
    assert "era" in (proc.stdout + proc.stderr)


def test_create_allows_a_foreign_lane_only_with_the_flag(lane_home):
    """A card bound for a profile that runs on another host is legitimate —
    but it has to be asked for."""
    out = kc.run_slash("create 'foreign card' --assignee era --allow-unknown-assignee")
    match = re.search(r"(t_[a-f0-9]+)", out)
    assert match, out
    assert _assignee_of(match.group(1)) == "era"


def test_reassign_refuses_a_dead_target_and_still_moves_off_one(lane_home):
    """Refusing must not trap the card: the dead lane is exactly what an
    operator needs to reassign AWAY from."""
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="stranded", assignee="era")

    out = kc.run_slash(f"reassign {tid} era2")
    assert "no profile named 'era2'" in out
    assert _assignee_of(tid) == "era", "a refused reassign must not touch the card"

    out = kc.run_slash(f"reassign {tid} cypher")
    assert "cypher" in out
    assert _assignee_of(tid) == "cypher"


def test_reassign_to_none_still_unassigns(lane_home):
    """`none` is the operator's way to park a card, not a profile name."""
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="park me", assignee="era")
    kc.run_slash(f"reassign {tid} none")
    assert _assignee_of(tid) is None


def test_assign_refuses_a_dead_target_too(lane_home):
    """`assign` is the single-card spelling of `reassign`: same refusal."""
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="live card", assignee="cypher")
    out = kc.run_slash(f"assign {tid} era")
    assert "no profile named 'era'" in out
    assert _assignee_of(tid) == "cypher"


# ---------------------------------------------------------------------------
# AC2 — the resolver answers, and the guard runs without spawn budget
# ---------------------------------------------------------------------------


def test_profile_resolver_answers_false_for_an_unknown_profile(lane_home):
    """``None`` (fail open) is the inert guard: it must answer False."""
    resolver = kbd._profile_exists_fn()
    assert resolver is not None
    assert resolver("cypher") is True
    assert resolver("era") is False
    assert kb.assignee_lane_state("era") == kb.LANE_UNKNOWN
    assert kb.unknown_assignee("era") == "era"


def test_unresolvable_profiles_are_not_an_accusation(monkeypatch):
    """A host that cannot read its profiles root must not condemn every card
    (shared boards carry cards for lanes that live on other hosts)."""
    from hermes_cli import kanban_db_lane

    def _boom(_name):
        raise OSError("profiles root unreadable")

    monkeypatch.setattr(kanban_db_lane, "_profile_runs_here", _boom)
    assert kb.assignee_lane_state("era") == kb.LANE_UNVERIFIED
    assert kb.unknown_assignee("era") is None
    assert kc._refuse_unknown_assignee("era", type("A", (), {"allow_unknown_assignee": False})()) is None


def test_a_display_name_is_refused_even_with_the_escape_hatch(lane_home, monkeypatch):
    """The two guards compose, and the display-name one is not bypassable.

    A presentation label (``era`` for ``default``) is a config error about a
    profile that is RIGHT HERE — the canonical id is what every host resolves, so
    the label is wrong on any host. ``--allow-unknown-assignee`` exists for a
    card bound for another home's lane, so it must not re-open the display-name
    hole the way it would if it were honoured first.
    """
    from hermes_cli import kanban_assignee_guard as guard

    (lane_home / "profiles" / "cypher" / "profile.yaml").write_text(
        "display_name: era\n", encoding="utf-8")
    assert guard.assignee_refusal("era"), "precondition: the label resolves to a profile"

    out = kc.run_slash("create 'dead lane card' --assignee era --allow-unknown-assignee")
    assert "display name" in out, out
    assert "could never be dispatched" in out
    with kbc.connect_closing() as conn:
        assert kb.list_tasks(conn) == [], "the escape hatch must not bypass the label refusal"


def test_stranded_card_is_named_even_with_no_spawn_budget(lane_home):
    """The 23-hour shape: at capacity the tick returned before the lane loop,
    so the card's only evidence was the generic stranded diagnostic. The sweep
    runs BEFORE the budget gate, so the reason lands on the card anyway."""
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="dead lane", assignee="era")
        # max_in_progress=0 is a saturated fleet: nothing may spawn this tick.
        result = kbd.dispatch_once(conn, max_in_progress=0)
        events = [e for e in kb.list_events(conn, tid) if e.kind == "skipped_nonspawnable"]
        kinds = [e.kind for e in kb.list_events(conn, tid)]
        task = kb.get_task(conn, tid)

    assert result.skipped_nonspawnable == [], "no budget means the lane loop never ran"
    assert task is not None and task.status == "ready"
    assert len(events) == 1, kinds
    payload = events[0].payload or {}
    assert payload.get("assignee") == "era"
    assert "cypher" in (payload.get("live_profiles") or [])


def test_the_skip_event_is_written_once_per_assignee(lane_home):
    """Two writers reach the event (the sweep and the lane loop); a repeat is
    only owed after something else happened on the card."""
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="dead lane", assignee="era")
        for _ in range(3):
            kbd.dispatch_once(conn)
        assert len([e for e in kb.list_events(conn, tid)
                    if e.kind == "skipped_nonspawnable"]) == 1
        # A reassign to another dead lane is a NEW fact: record it.
        kb.reassign_task(conn, tid, "era2")
        kbd.dispatch_once(conn)
        payloads = [e.payload for e in kb.list_events(conn, tid)
                    if e.kind == "skipped_nonspawnable"]
    assert [p.get("assignee") for p in payloads] == ["era", "era2"]
