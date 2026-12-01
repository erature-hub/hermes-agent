"""The native Kanban write path keeps ``tasks.priority`` an INTEGER.

``tasks.priority`` is declared ``INTEGER DEFAULT 0``, and every reader above
this layer assumes that: the dispatch lane is ``ORDER BY priority DESC,
created_at ASC`` and SQLite orders by **storage class before value**
(``NULL < INTEGER/REAL < TEXT < BLOB``).  A TEXT priority therefore sorts
above *every* integer priority — one card labelled ``low`` takes the head of
the lane, ahead of a card at ``2147483647``, and ``low`` even outranks
``critical`` because the names compare as text.

``create_task`` and ``edit_task`` used to bind the caller's argument verbatim,
so the invariant was a convention rather than a fact: a tier NAME landed as
TEXT and a fractional float landed as REAL.  These tests pin the invariant at
the layer that owns the column:

* every value the two write paths accept is stored with
  ``typeof(priority) = 'integer'``;
* a tier name resolves through the SAME ladder the AISuite surface renders —
  ``backend/app/kanban_priority.py::PRIORITY_TIERS`` in the aisuite repo
  (critical=20, high=10, medium=5, low=1) — so a native card crosses the sync
  hop without being demoted;
* integers stay verbatim (a clamp would move cards on the dispatch ladder);
* the dispatch lane no longer promotes a named priority.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure the worktree (not the stale global clone) is first on sys.path.
_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_priority as kbp


@pytest.fixture
def board(tmp_path, monkeypatch):
    """Point kanban at an empty home and hand back an open connection."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD",
                "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_ATTACHMENTS_ROOT"):
        monkeypatch.delenv(var, raising=False)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    with kbc.connect() as conn:
        yield conn


def _stored(conn, task_id: str):
    """(value, typeof) straight out of the column — never via a reader."""
    row = conn.execute(
        "SELECT priority, typeof(priority) AS kind FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    assert row is not None, f"no such task: {task_id}"
    return row["priority"], row["kind"]


# ---------------------------------------------------------------------------
# create_task
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "written, stored",
    [
        ("critical", 20),
        ("high", 10),
        ("medium", 5),
        ("low", 1),
        ("CRITICAL", 20),
        ("Low", 1),
        ("  high  ", 10),
    ],
)
def test_create_task_maps_a_tier_name_onto_the_aisuite_ladder(board, written, stored):
    tid = kb.create_task(board, title="tier", assignee="a", priority=written)
    assert _stored(board, tid) == (stored, "integer")


@pytest.mark.parametrize("written", ["urgent", "", "   ", "critical!"])
def test_create_task_falls_back_to_the_native_default_for_an_unmapped_name(board, written):
    """An unknown name is still an INTEGER — it must never reach the column."""
    tid = kb.create_task(board, title="unmapped", assignee="a", priority=written)
    assert _stored(board, tid) == (0, "integer")


@pytest.mark.parametrize(
    "written, stored",
    [
        (7.9, 7),
        (-0.5, 0),
        (0.0, 0),
        ("7", 7),
        ("-3", -3),
        (True, 1),
        (False, 0),
    ],
)
def test_create_task_coerces_floats_and_numeric_strings_the_same_way_the_bridge_does(
    board, written, stored
):
    tid = kb.create_task(board, title="numeric", assignee="a", priority=written)
    assert _stored(board, tid) == (stored, "integer")


@pytest.mark.parametrize("written", [0, 1, 5, 10, 42, -3, 2147483647, 2**63 - 1])
def test_create_task_stores_an_integer_verbatim(board, written):
    """No clamp and no ceiling — an int priority means exactly what it says."""
    tid = kb.create_task(board, title="verbatim", assignee="a", priority=written)
    assert _stored(board, tid) == (written, "integer")


def test_create_task_default_rung_is_unchanged(board):
    """The native default stays 0 (the bridge's 5 is a separate decision)."""
    tid = kb.create_task(board, title="default", assignee="a")
    assert _stored(board, tid) == (0, "integer")


# ---------------------------------------------------------------------------
# edit_task
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "written, stored",
    [
        ("critical", 20),
        ("  Medium ", 5),
        ("low", 1),
        ("urgent", 0),
        ("", 0),
        (7.9, 7),
        (-0.5, 0),
        (0, 0),
        (42, 42),
        (-3, -3),
    ],
)
def test_edit_task_stores_an_integer_too(board, written, stored):
    tid = kb.create_task(board, title="edit me", assignee="a", priority=5)
    assert kb.edit_task(board, tid, priority=written) is True
    assert _stored(board, tid) == (stored, "integer")


def test_edit_task_reprioritized_event_carries_the_stored_value(board):
    """The audit trail must not report a rung the column does not hold."""
    tid = kb.create_task(board, title="event", assignee="a", priority=5)
    kb.edit_task(board, tid, priority="critical")
    row = board.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'reprioritized' "
        "ORDER BY id DESC LIMIT 1",
        (tid,),
    ).fetchone()
    assert row is not None
    assert '"priority": 20' in row["payload"].replace("'", '"')


def test_edit_task_leaves_priority_alone_when_it_is_omitted(board):
    tid = kb.create_task(board, title="untouched", assignee="a", priority=42)
    assert kb.edit_task(board, tid, title="renamed") is True
    assert _stored(board, tid) == (42, "integer")


# ---------------------------------------------------------------------------
# the consequence: the dispatch lane
# ---------------------------------------------------------------------------

def test_a_named_priority_no_longer_takes_the_head_of_the_ready_lane(board):
    """The defect this file exists for.

    Pre-fix the two named cards were TEXT, so SQLite sorted them above every
    integer (and ``low`` above ``critical``); post-fix the lane is ordered by
    the numbers the names resolved to.
    """
    named_low = kb.create_task(board, title="named low", assignee="a", priority="low")
    named_critical = kb.create_task(board, title="named critical", assignee="a",
                                    priority="critical")
    top_int = kb.create_task(board, title="int max", assignee="a", priority=2147483647)

    lane = [row["id"] for row in kbd._lane_rows(board, "ready")]
    positions = {tid: lane.index(tid) for tid in (named_low, named_critical, top_int)}
    assert positions[top_int] < positions[named_critical] < positions[named_low]


def test_every_ready_card_in_the_lane_is_integer_typed(board):
    """Whole-lane assertion: the column's type is invariant, not per-writer."""
    for _ in range(4):
        kb.create_task(board, title="mixed", assignee="a", priority="high")
        kb.create_task(board, title="mixed", assignee="a", priority=7.9)
        kb.create_task(board, title="mixed", assignee="a", priority=3)
    kinds = {
        row["kind"]
        for row in board.execute("SELECT DISTINCT typeof(priority) AS kind FROM tasks")
    }
    assert kinds == {"integer"}


# ---------------------------------------------------------------------------
# the ladder is the AISuite ladder — pinned, not remembered
# ---------------------------------------------------------------------------

#: The four rungs this module MUST speak, transcribed from the contract it
#: mirrors: aisuite ``backend/app/kanban_priority.py::PRIORITY_TIERS`` (kanban
#: card ``t_3b1a9073`` / PR #1031). That module lives in a DIFFERENT repository
#: and checkout, so the pin is a literal on purpose — a drift has to fail here,
#: not silently skip because the sibling tree is absent.
_AISUITE_PRIORITY_TIERS = {"critical": 20, "high": 10, "medium": 5, "low": 1}


def _aisuite_prio_name(rung: int) -> str:
    """The aisuite reader's boundaries, verbatim.

    ``aisuite/backend/app/api/operations/kanban.py::_prio_name`` delegates to
    ``app.kanban_priority.tier_name``: ``>= 20`` critical, ``>= 10`` high,
    ``>= 5`` medium, else low. Reproduced rather than imported for the same
    reason as the table above.
    """
    if rung >= _AISUITE_PRIORITY_TIERS["critical"]:
        return "critical"
    if rung >= _AISUITE_PRIORITY_TIERS["high"]:
        return "high"
    if rung >= _AISUITE_PRIORITY_TIERS["medium"]:
        return "medium"
    return "low"


def test_the_ladder_is_the_aisuite_ladder():
    """One interchange table or two demotions — this is the parity pin."""
    assert kbp.PRIORITY_TIERS == _AISUITE_PRIORITY_TIERS


@pytest.mark.parametrize("name", sorted(_AISUITE_PRIORITY_TIERS))
def test_every_rung_round_trips_through_the_aisuite_reader(name):
    """Name -> rung -> name: a native card is not demoted on the sync hop."""
    rung = kbp.priority_int(name)
    assert rung == _AISUITE_PRIORITY_TIERS[name]
    assert _aisuite_prio_name(rung) == name


def test_critical_is_not_folded_onto_high():
    """``critical`` keeps its own rung; a fold makes the top tier unreachable."""
    critical = kbp.priority_int("critical")
    assert critical == 20
    assert critical > kbp.priority_int("high")
    assert _aisuite_prio_name(critical) == "critical"


def test_a_native_critical_create_reaches_the_aisuite_reader_as_critical(board):
    """The acceptance case, end to end through the column and back."""
    tid = kb.create_task(board, title="deck card", assignee="a", priority="critical")
    stored, kind = _stored(board, tid)
    assert (stored, kind) == (20, "integer")
    assert _aisuite_prio_name(stored) == "critical"
