"""A Kanban assignee that is a profile's **display name** is a dead card.

``era`` is the ``display_name`` of profile ``default`` (``profile.yaml``), not a profile:
every dispatcher's ``profile_exists`` check fails, so the card only ever collects
``skipped_nonspawnable`` events and waits forever. Measured 2026-12-01: nine open cards
on ``assignee=era``, the oldest 20 h old, on an otherwise healthy provider lane.

These tests pin the creation surfaces that accepted the label silently — CLI create,
CLI reassign, the agent's ``kanban_create`` tool, and the dashboard's POST /tasks —
against the read-back that proves no dead card was written, plus the resolution the
refusal message is built from (``era`` -> ``default``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_assignee_guard as guard
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.profile_labels import profile_for_display_name


@pytest.fixture
def lanes_home(tmp_path, monkeypatch):
    """A host whose ``default`` profile presents as ``era``, plus one lane ``cypher``."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "profile.yaml").write_text(
        "display_name: era\ndescription: Prime agent\n", encoding="utf-8")
    lane = home / "profiles" / "cypher"
    lane.mkdir(parents=True)
    (lane / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    (lane / "profile.yaml").write_text("display_name: Cypher\n", encoding="utf-8")
    other = home / "profiles" / "novella"
    other.mkdir(parents=True)
    (other / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    (other / "profile.yaml").write_text("display_name: Novella Prime\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _tasks():
    with kbc.connect_closing() as conn:
        return kb.list_tasks(conn)


def _create(argv):
    """Drive the real ``hermes kanban create`` parser into ``_cmd_create``; returns its rc."""
    root = argparse.ArgumentParser(prog="hermes")
    kc.build_parser(root.add_subparsers())
    return kc._cmd_create(root.parse_args(["kanban", "create", *argv]))


# ---------------------------------------------------------------------------
# Resolution: a label maps back to the canonical id, an id never maps away
# ---------------------------------------------------------------------------


def test_display_name_resolves_to_the_canonical_profile(lanes_home):
    assert profile_for_display_name("era") == "default"
    assert profile_for_display_name("  Era ") == "default", "labels are case/space-insensitive"
    assert profile_for_display_name("Novella Prime") == "novella"
    assert profile_for_display_name("novella prime") == "novella"


def test_a_canonical_id_is_never_treated_as_an_alias(lanes_home):
    """``cypher`` is a profile whose label differs only in case, and the id wins.

    ``normalize_profile_name`` already makes ``Cypher`` resolve to ``cypher``, so it must
    never read as an alias — otherwise the guard would refuse a perfectly good assignee.
    """
    assert profile_for_display_name("cypher") is None
    assert profile_for_display_name("Cypher") is None
    assert profile_for_display_name("default") is None
    assert profile_for_display_name("nobody-at-all") is None
    assert profile_for_display_name("") is None


def test_the_guard_refuses_the_label_and_allows_the_id(lanes_home):
    refusal = guard.assignee_refusal("era")
    assert refusal and "'default'" in refusal
    assert guard.assignee_refusal("default") is None
    assert guard.assignee_refusal("cypher") is None
    assert guard.assignee_refusal(None) is None
    # An unresolvable name is an advisory, never the label refusal.
    assert guard.assignee_refusal("alice") is None
    assert "alice" in (guard.assignee_advisory("alice") or "")
    assert guard.assignee_advisory("era") is None


# ---------------------------------------------------------------------------
# CLI create — refused loudly, writes nothing
# ---------------------------------------------------------------------------


def test_cli_create_refuses_a_display_name(lanes_home):
    out = kc.run_slash("create 'dead lane card' --assignee era")
    assert "display name of profile 'default'" in out
    assert "could never be dispatched" in out
    assert _tasks() == [], "a refused create must write no card"


def test_cli_create_exit_code_is_2_for_a_display_name(lanes_home, capsys):
    rc = _create(["dead lane card", "--assignee", "era"])
    err = capsys.readouterr().err
    assert rc == 2, "a refused create must fail the shell, not just print"
    assert "display name of profile 'default'" in err
    assert _tasks() == []


def test_cli_create_accepts_the_canonical_profile(lanes_home):
    rc = _create(["probe", "--assignee", "default"])
    assert rc == 0
    tasks = _tasks()
    assert [t.assignee for t in tasks] == ["default"]


def test_cli_create_never_silently_writes_an_unresolvable_assignee(lanes_home, capsys):
    """Cross-host cards must stay possible, but the write can never be silent.

    Invariant, not policy: either the create is refused (and nothing is written) or it
    lands with an advisory naming the live profiles.
    """
    rc = _create(["foreign lane", "--assignee", "alice"])
    captured = capsys.readouterr()
    if rc == 0:
        assert "alice" in captured.err and "Live profiles" in captured.err
        assert [t.assignee for t in _tasks()] == ["alice"]
    else:
        assert rc == 2 and "alice" in captured.err
        assert _tasks() == []


# ---------------------------------------------------------------------------
# CLI reassign — the same label must not be reachable by repair
# ---------------------------------------------------------------------------


def test_cli_reassign_refuses_a_display_name(lanes_home):
    rc = _create(["probe", "--assignee", "default"])
    assert rc == 0
    tid = _tasks()[0].id
    out = kc.run_slash(f"reassign {tid} era")
    assert "display name of profile 'default'" in out
    assert [t.assignee for t in _tasks()] == ["default"], "the card must keep its lane"


# ---------------------------------------------------------------------------
# Agent tool: kanban_create
# ---------------------------------------------------------------------------


@pytest.fixture
def create_tool(monkeypatch):
    from tools import kanban_tools

    # The handler validates argument names against the live tool schema; a full
    # registry bootstrap is not what this test is about.
    monkeypatch.setattr(
        kanban_tools.registry, "get_schema",
        lambda name: {"parameters": {"properties": {
            "title": {}, "assignee": {}, "body": {}, "parents": {}, "priority": {}}}},
    )
    return kanban_tools._handle_create


def test_tool_create_refuses_a_display_name(lanes_home, create_tool):
    payload = json.loads(create_tool({"title": "dead lane card", "assignee": "era"}))
    assert "error" in payload
    assert "display name of profile 'default'" in payload["error"]
    assert _tasks() == [], "the tool must refuse before any card is written"


def test_tool_create_still_creates_the_canonical_profile(lanes_home, create_tool):
    payload = json.loads(create_tool({"title": "live lane card", "assignee": "default"}))
    assert payload.get("ok") is True, payload
    assert "assignee_warning" not in payload
    assert [t.assignee for t in _tasks()] == ["default"]


def test_tool_create_warns_but_creates_an_unresolvable_assignee(lanes_home, create_tool):
    payload = json.loads(create_tool({"title": "foreign lane card", "assignee": "alice"}))
    assert payload.get("ok") is True, payload
    assert "alice" in (payload.get("assignee_warning") or "")
    assert [t.assignee for t in _tasks()] == ["alice"]


# ---------------------------------------------------------------------------
# Dashboard POST /tasks — 400, not a silent orphan
# ---------------------------------------------------------------------------


def test_dashboard_create_rejects_a_display_name(lanes_home):
    from fastapi import HTTPException

    from plugins.kanban.dashboard import plugin_api

    with pytest.raises(HTTPException) as excinfo:
        plugin_api.create_task(plugin_api.CreateTaskBody(title="dead lane", assignee="era"), board=None)
    assert excinfo.value.status_code == 400
    assert "display name of profile 'default'" in str(excinfo.value.detail)
    assert _tasks() == []
