"""The priority band: ``tasks.priority`` is a 0..=10 dispatcher tiebreaker.

The card that retired the 30-value column measured 417 cards in the top band
and 416 of them blocking nothing: the column had 20 values above its own
maximum that nobody could define. These tests pin the two properties that keep
it honest from here on:

* a NEW write can never land outside ``PRIORITY_MIN..=PRIORITY_MAX`` — the
  request is clamped and the requested number is kept on the event stream;
* a LEGACY row outside the band still reads and renders untouched — no
  migration rewrites the only record of what anyone meant.
"""

from __future__ import annotations

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    kb.init_db()
    return home


def _events(conn, task_id):
    return {event.kind: event for event in kb.list_events(conn, task_id)}


# ---------------------------------------------------------------------------
# create_task
# ---------------------------------------------------------------------------


def test_create_above_band_is_clamped_and_the_request_is_recorded(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="legacy automation", priority=95)
        task = kb.get_task(conn, task_id)
        events = _events(conn, task_id)

    assert task.priority == kb.PRIORITY_MAX == 10
    normalised = events["priority_normalized"]
    assert normalised.payload["requested"] == 95
    assert normalised.payload["applied"] == 10
    assert normalised.payload["band"] == [0, 10]


def test_create_below_band_is_clamped(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="nonsense", priority=-7)
        task = kb.get_task(conn, task_id)
        events = _events(conn, task_id)

    assert task.priority == kb.PRIORITY_MIN == 0
    assert events["priority_normalized"].payload["requested"] == -7


def test_create_in_band_is_untouched_and_records_no_normalisation(kanban_home):
    for value in (0, 2, 3, 6, 7, 9, 10):
        with kbc.connect_closing() as conn:
            task_id = kb.create_task(conn, title=f"band {value}", priority=value)
            task = kb.get_task(conn, task_id)
            events = _events(conn, task_id)
        assert task.priority == value
        assert "priority_normalized" not in events


def test_create_without_priority_defaults_to_zero(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="default")
        assert kb.get_task(conn, task_id).priority == 0


# ---------------------------------------------------------------------------
# edit_task
# ---------------------------------------------------------------------------


def test_edit_above_band_is_clamped_and_the_request_is_recorded(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="card")
        assert kb.edit_task(conn, task_id, priority=40) is True
        task = kb.get_task(conn, task_id)
        events = _events(conn, task_id)

    assert task.priority == 10
    assert events["reprioritized"].payload["priority"] == 10
    assert events["reprioritized"].payload["requested"] == 40


def test_edit_in_band_records_no_requested_key(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="card")
        assert kb.edit_task(conn, task_id, priority=9) is True
        task = kb.get_task(conn, task_id)
        events = _events(conn, task_id)

    assert task.priority == 9
    assert "requested" not in events["reprioritized"].payload


def test_clamp_priority_rejects_a_non_integer(kanban_home):
    with pytest.raises(ValueError):
        kb.clamp_priority("urgent-ish")
    assert kb.clamp_priority(None) == (0, None)
    assert kb.clamp_priority(40) == (10, 40)


# ---------------------------------------------------------------------------
# Legacy rows: readable, renderable, never rewritten
# ---------------------------------------------------------------------------


def _insert_legacy_card(conn, task_id: str, priority: int) -> None:
    """A row exactly as a pre-band writer left it (bypasses create_task)."""
    conn.execute(
        "INSERT INTO tasks (id, title, status, priority, created_at) "
        "VALUES (?, ?, 'ready', ?, 1)",
        (task_id, "legacy card", priority),
    )
    conn.commit()


def test_legacy_out_of_band_row_still_reads_and_renders(kanban_home):
    with kbc.connect_closing() as conn:
        _insert_legacy_card(conn, "t_legacy95", 95)
        task = kb.get_task(conn, "t_legacy95")
        listed = {t.id: t for t in kb.list_tasks(conn)}

    assert task.priority == 95  # the legacy value is preserved verbatim
    assert listed["t_legacy95"].priority == 95


def test_editing_another_field_does_not_rewrite_a_legacy_priority(kanban_home):
    with kbc.connect_closing() as conn:
        _insert_legacy_card(conn, "t_legacy40", 40)
        assert kb.edit_task(conn, "t_legacy40", title="renamed") is True
        task = kb.get_task(conn, "t_legacy40")
        events = _events(conn, "t_legacy40")

    assert (task.title, task.priority) == ("renamed", 40)
    assert "reprioritized" not in events


def test_a_legacy_row_is_clamped_only_when_it_is_explicitly_reprioritised(kanban_home):
    with kbc.connect_closing() as conn:
        _insert_legacy_card(conn, "t_legacy13", 13)
        assert kb.edit_task(conn, "t_legacy13", priority=13) is True
        task = kb.get_task(conn, "t_legacy13")
        events = _events(conn, "t_legacy13")

    assert task.priority == 10
    assert events["reprioritized"].payload["requested"] == 13


# ---------------------------------------------------------------------------
# The CLI surface says what happened instead of hiding the clamp
# ---------------------------------------------------------------------------


def test_cli_create_warns_and_stores_the_clamped_value(kanban_home):
    output = kc.run_slash("create 'out of band' --priority 57")

    assert "outside the documented band" in output
    with kbc.connect_closing() as conn:
        task = kb.list_tasks(conn)[0]
        events = _events(conn, task.id)

    assert task.priority == 10
    assert events["priority_normalized"].payload["requested"] == 57


def test_cli_edit_warns_and_stores_the_clamped_value(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="in band", priority=2)

    output = kc.run_slash(f"edit {task_id} --priority 70")

    assert "outside the documented band" in output
    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, task_id).priority == 10


def test_cli_help_documents_the_band():
    help_text = kc.run_slash("create --help")
    assert "0..=10" in help_text
