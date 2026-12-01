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
* a tier name resolves through the SAME ladder the host bridge uses, so the
  two writers agree on the meaning of a name;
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
        ("critical", 10),
        ("high", 10),
        ("medium", 5),
        ("low", 1),
        ("CRITICAL", 10),
        ("Low", 1),
        ("  high  ", 10),
    ],
)
def test_create_task_maps_a_tier_name_onto_the_bridge_ladder(board, written, stored):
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
        ("critical", 10),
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
    assert '"priority": 10' in row["payload"].replace("'", '"')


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
