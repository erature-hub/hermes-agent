"""Regression tests for kernel-side per-board card-contract validation and kanban_edit."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sqlite3
import sys
import tarfile
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban as kb_cli
from hermes_cli import kanban_boards as kb_boards
from hermes_cli import kanban_card_contract as kcc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_transfer as kt_transfer

GOOD_BODY = """\
## Origin
Live probe 2026-12-27 on `hermes_cli/kanban_db.py:3549`: promote never checks the body.

## TASK
Enforce per-board card contracts at every writer that moves a card into ready.

## Acceptance
1. `pytest -q tests/hermes_cli/test_kanban_card_contract.py` exits 0 with all checks green.
2. Promoting a prose-only card fails with a non-zero exit code and leaves status unchanged.

## Verify
```
pytest -q tests/hermes_cli/test_kanban_card_contract.py
```
Read back the card status (unchanged on refusal) and the event payload on success.

## Blast radius
Touches `hermes_cli/kanban_db.py`, `hermes_cli/kanban_card_contract.py`, and
`plugins/kanban/dashboard/plugin_api.py`. Additive and opt-in: no migration, no host restart.

Paul retains merge authority; the worker opens a PR and does not merge.
"""

BAD_BODY = "Please make this better someday."


def _drop_section(body: str, heading: str) -> str:
    out: list[str] = []
    skipping = False
    for line in body.splitlines():
        if line.startswith("## "):
            skipping = line[3:].strip().lower() == heading.lower()
        if not skipping:
            out.append(line)
    return "\n".join(out)


def _load_plugin_router():
    plugin_file = Path(__file__).resolve().parents[2] / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("hermes_dashboard_plugin_card_contract_test", plugin_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.router


@pytest.fixture
def board_env(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    kb.create_board("contracted")
    kb.write_board_metadata("contracted", card_contract="typed-card/v1")
    app = FastAPI()
    app.include_router(_load_plugin_router(), prefix="/k")
    return home, TestClient(app)


def _events(conn, task_id: str, kind: str | None = None):
    evs = kb.list_events(conn, task_id)
    return [e for e in evs if kind is None or e.kind == kind]


def _make_task_in_status(conn, *, title="card", body=BAD_BODY, status="todo", assignee="cypher") -> str:
    """Create via triage (allowed on contracted boards) then move directly into *status* for setup."""
    tid = kb.create_task(conn, title=title, body=body, assignee=assignee, triage=True)
    if status != "triage":
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, tid))
    return tid


# ---------------------------------------------------------------------------
# Pure contract rules
# ---------------------------------------------------------------------------


def test_typed_card_v1_valid_and_digest_matches_crlf():
    spec = kcc.parse_contract_spec("typed-card/v1")
    assert spec is not None
    v_lf = kcc.evaluate_card("fixture", GOOD_BODY, spec)
    v_crlf = kcc.evaluate_card("fixture", GOOD_BODY.replace("\n", "\r\n"), spec)
    assert v_lf.passed
    assert v_lf.digest == v_crlf.digest
    assert v_lf.body_sha256 == v_crlf.body_sha256
    assert v_lf.event_payload() == {
        "version": "typed-card/v1",
        "verdict": "PASS",
        "digest": f"sha256:{v_lf.digest}",
        "body_digest": v_lf.body_sha256,
    }


@pytest.mark.parametrize("heading,rule", [("Acceptance", "R1"), ("Verify", "R2"), ("Blast radius", "R3")])
def test_each_missing_blocking_section_fails_its_rule(heading, rule):
    spec = kcc.parse_contract_spec("typed-card/v1")
    verdict = kcc.evaluate_card("fixture", _drop_section(GOOD_BODY, heading), spec)
    assert not verdict.passed
    assert [f.rule for f in verdict.blocking_failures] == [rule]


def test_strict_and_rule_subset_and_custom_sections():
    no_origin = _drop_section(GOOD_BODY, "Origin")
    assert kcc.evaluate_card("t", no_origin, kcc.parse_contract_spec("typed-card/v1")).passed
    strict_v = kcc.evaluate_card("t", no_origin, kcc.parse_contract_spec({"version": "typed-card/v1", "strict": True}))
    assert not strict_v.passed
    assert "A1" in [f.rule for f in strict_v.blocking_failures]

    subset_v = kcc.evaluate_card(
        "t", _drop_section(GOOD_BODY, "Blast radius"),
        kcc.parse_contract_spec({"version": "typed-card/v1", "required": ["R1", "R2"]}),
    )
    assert subset_v.passed

    custom = kcc.parse_contract_spec({"version": "ops/v1", "required_sections": ["Summary", "Rollback"]})
    assert not kcc.evaluate_card("t", "## Summary\nok\n", custom).passed
    assert kcc.evaluate_card("t", "## Summary\nok\n## Rollback\nrevert commit\n", custom).passed


def test_invalid_contract_spec_and_fenced_template_fail_closed():
    bad_spec = kcc.parse_contract_spec("typed-card/v999")
    bad_v = kcc.evaluate_card("t", GOOD_BODY, bad_spec)
    assert not bad_v.passed
    assert bad_v.to_refusal_dict()["error"] == "contract_invalid"

    fenced = (
        "## Origin\n2026-12-27\n```markdown\n## Acceptance\n1. exit 0\n2. ok\n"
        "## Verify\n`pytest`\n## Blast radius\n`a/b.py`\n```\n"
    )
    fv = kcc.evaluate_card("t", fenced, kcc.parse_contract_spec("typed-card/v1"))
    assert [f.rule for f in fv.blocking_failures] == ["R1", "R2", "R3"]


def test_verify_accepts_command_only_fence_and_rejects_non_command_fence():
    spec = kcc.parse_contract_spec("typed-card/v1")
    cmd_only = _drop_section(GOOD_BODY, "Verify") + "\n## Verify\n```bash\npytest -q tests/\n```\n"
    assert kcc.evaluate_card("t", cmd_only, spec).passed

    prose_fence = _drop_section(GOOD_BODY, "Verify") + "\n## Verify\n```\nnot a command\n```\n"
    verdict = kcc.evaluate_card("t", prose_fence, spec)
    assert [f.rule for f in verdict.blocking_failures] == ["R2"]


def test_malformed_board_json_fails_closed(tmp_path):
    db_path = tmp_path / "kanban.db"
    sqlite3.connect(db_path).close()
    (tmp_path / "board.json").write_text("{not json", encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        spec = kcc.resolve_board_contract(conn)
    assert spec is not None and spec.invalid_reason
    verdict = kcc.evaluate_card("t", GOOD_BODY, spec)
    assert not verdict.passed
    assert verdict.error_code == "contract_invalid"


# ---------------------------------------------------------------------------
# All intake-exit writers on a contracted board
# ---------------------------------------------------------------------------


def test_promote_refuses_bad_card_and_records_verdict_on_good_card(board_env, capsys):
    with kbc.connect_closing(board="contracted") as conn:
        bad = _make_task_in_status(conn, title="bad", body=BAD_BODY, status="todo")
        good = _make_task_in_status(conn, title="good", body=GOOD_BODY, status="todo")

    # CLI promote on bad card (and --dry-run) exits 1, names R1/R2/R3, leaves status 'todo'.
    with kb.scoped_current_board("contracted"):
        rc_dry = kb_cli._cmd_promote(argparse.Namespace(
            task_id=bad, reason=["test"], ids=None, dry_run=True, json=False,
        ))
        err_dry = capsys.readouterr().err
        rc_json = kb_cli._cmd_promote(argparse.Namespace(
            task_id=bad, reason=["test"], ids=None, dry_run=False, json=True,
        ))
        out_json = json.loads(capsys.readouterr().out)
        rc_good = kb_cli._cmd_promote(argparse.Namespace(
            task_id=good, reason=["contract ok"], ids=None, dry_run=False, json=True,
        ))
        out_good = json.loads(capsys.readouterr().out)

    assert rc_dry == 1 and "R1" in err_dry and "R2" in err_dry and "R3" in err_dry
    assert rc_json == 1 and out_json["promoted"] is False
    assert out_json["refusal"]["error"] == "card_contract_violation"
    assert out_json["refusal"]["contract"] == "typed-card/v1"
    assert out_json["refusal"]["failing_rules"] == ["R1", "R2", "R3"]
    assert rc_good == 0 and out_good["promoted"] is True

    with kbc.connect_closing(board="contracted") as conn:
        assert kb.get_task(conn, bad).status == "todo"
        assert _events(conn, bad, "promoted_manual") == []
        assert kb.get_task(conn, good).status == "ready"
        ev = _events(conn, good, "promoted_manual")[-1]
        assert ev.payload["contract"]["version"] == "typed-card/v1"
        assert ev.payload["contract"]["verdict"] == "PASS"
        assert ev.payload["contract"]["digest"].startswith("sha256:")
        assert ev.payload["contract"]["body_digest"] == kcc.body_digest(GOOD_BODY)


def test_patch_drag_and_bulk_enforce_contract_with_structured_409(board_env):
    _, client = board_env
    with kbc.connect_closing(board="contracted") as conn:
        bad_triage = _make_task_in_status(conn, title="bad-triage", body=_drop_section(GOOD_BODY, "Verify"), status="triage")
        bad_blocked = _make_task_in_status(conn, title="bad-blocked", body=BAD_BODY, status="blocked")
        bad_review = _make_task_in_status(conn, title="bad-review", body=BAD_BODY, status="review")
        good_triage = _make_task_in_status(conn, title="good-triage", body=GOOD_BODY, status="triage")

    r_drag = client.patch(f"/k/tasks/{bad_triage}?board=contracted", json={"status": "ready"})
    assert r_drag.status_code == 409
    detail = r_drag.json()["detail"]
    assert detail["error"] == "card_contract_violation"
    assert detail["contract"] == "typed-card/v1"
    assert detail["failing_rules"] == ["R2"]
    assert detail["writer"] == "status_direct"

    r_blocked = client.patch(f"/k/tasks/{bad_blocked}?board=contracted", json={"status": "ready"})
    assert r_blocked.status_code == 409
    assert r_blocked.json()["detail"]["writer"] == "unblock_task"

    r_review = client.patch(f"/k/tasks/{bad_review}?board=contracted", json={"status": "ready"})
    assert r_review.status_code == 409
    assert r_review.json()["detail"]["writer"] == "reopen_review_task"

    r_bulk = client.post("/k/tasks/bulk?board=contracted", json={"ids": [bad_triage], "status": "ready"})
    assert r_bulk.status_code == 200
    assert r_bulk.json()["results"][0]["ok"] is False
    assert r_bulk.json()["results"][0]["refusal"]["failing_rules"] == ["R2"]

    r_good = client.patch(f"/k/tasks/{good_triage}?board=contracted", json={"status": "ready"})
    assert r_good.status_code == 200, r_good.text

    with kbc.connect_closing(board="contracted") as conn:
        assert kb.get_task(conn, bad_triage).status == "triage"
        assert kb.get_task(conn, bad_blocked).status == "blocked"
        assert kb.get_task(conn, bad_review).status == "review"
        assert _events(conn, bad_triage, "status") == []
        assert kb.get_task(conn, good_triage).status == "ready"
        ev = _events(conn, good_triage, "status")[-1]
        assert ev.payload["contract"]["version"] == "typed-card/v1"
        assert ev.payload["contract"]["body_digest"] == kcc.body_digest(GOOD_BODY)


def test_recompute_ready_refuses_bad_child_dedups_event_and_promotes_good_child(board_env):
    with kbc.connect_closing(board="contracted") as conn:
        parent = kb.create_task(conn, title="parent", body=GOOD_BODY, assignee="cypher")
        bad_child = kb.create_task(conn, title="bad-child", body=BAD_BODY, parents=[parent], assignee="cypher")
        good_child = kb.create_task(conn, title="good-child", body=GOOD_BODY, parents=[parent], assignee="cypher")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (parent,))

        refusals_1: list[dict] = []
        promoted_1 = kb.recompute_ready(conn, refusals=refusals_1)
        refusals_2: list[dict] = []
        promoted_2 = kb.recompute_ready(conn, refusals=refusals_2)

        assert promoted_1 == 1
        assert promoted_2 == 0
        assert len(refusals_1) == 1
        assert refusals_1[0]["error"] == "card_contract_violation"
        assert refusals_1[0]["contract"] == "typed-card/v1"
        assert refusals_1[0]["failing_rules"] == ["R1", "R2", "R3"]
        assert refusals_1[0]["writer"] == "recompute_ready"
        assert refusals_1[0]["task_id"] == bad_child
        assert len(refusals_2) == 1

        assert kb.get_task(conn, bad_child).status == "todo"
        assert len(_events(conn, bad_child, "contract_refused")) == 1
        assert kb.get_task(conn, good_child).status == "ready"
        ev = _events(conn, good_child, "promoted")[-1]
        assert ev.payload["status"] == "ready"
        assert ev.payload["contract"]["version"] == "typed-card/v1"
        assert ev.payload["contract"]["body_digest"] == kcc.body_digest(GOOD_BODY)


def test_create_task_and_dashboard_post_enforce_contract_only_for_ready(board_env):
    _, client = board_env
    r_bad = client.post("/k/tasks?board=contracted", json={"title": "wish", "body": BAD_BODY, "assignee": "cypher"})
    assert r_bad.status_code == 409
    assert r_bad.json()["detail"]["error"] == "card_contract_violation"
    assert r_bad.json()["detail"]["writer"] == "create_task"

    r_triage = client.post(
        "/k/tasks?board=contracted",
        json={"title": "draft", "body": BAD_BODY, "assignee": "cypher", "triage": True},
    )
    assert r_triage.status_code == 200
    assert r_triage.json()["task"]["status"] == "triage"

    r_good = client.post(
        "/k/tasks?board=contracted",
        json={"title": "ready-good", "body": GOOD_BODY, "assignee": "cypher"},
    )
    assert r_good.status_code == 200
    good_id = r_good.json()["task"]["id"]
    with kbc.connect_closing(board="contracted") as conn:
        created_ev = _events(conn, good_id, "created")[-1]
        assert created_ev.payload["contract"]["version"] == "typed-card/v1"
        assert created_ev.payload["contract"]["body_digest"] == kcc.body_digest(GOOD_BODY)


def test_import_board_preserves_contract_and_parks_non_conforming_ready_cards(board_env, tmp_path):
    with kbc.connect_closing(board="contracted") as conn:
        bad = _make_task_in_status(conn, title="bad-import", body=BAD_BODY, status="ready")
        good = _make_task_in_status(conn, title="good-import", body=GOOD_BODY, status="ready")

    archive = tmp_path / "contracted.tar.gz"
    kt_transfer.export_board("contracted", str(archive))
    res = kt_transfer.import_board(str(archive), "contracted-copy")

    assert kb.read_board_metadata("contracted-copy")["card_contract"] == {"version": "typed-card/v1"}
    assert res["contract_parked"] == 1
    assert res["contract_refusals"][0]["error"] == "card_contract_violation"
    assert res["contract_refusals"][0]["writer"] == "import_board"
    assert res["contract_refusals"][0]["task_id"] == bad

    with kbc.connect_closing(board="contracted-copy") as conn:
        assert kb.get_task(conn, bad).status == "triage"
        assert kb.get_task(conn, good).status == "ready"
        assert len(_events(conn, bad, "contract_refused")) == 1


def _repack_board_archive(src_archive: Path, tmp_path: Path, name: str, board_json: bytes | None) -> Path:
    from hermes_cli.archive_safe import safe_extract_targz

    stage = tmp_path / f"stage-{name}"
    safe_extract_targz(src_archive, stage)
    board_root = stage / "contracted"
    meta_path = board_root / "board.json"
    if board_json is None:
        meta_path.unlink(missing_ok=True)
    else:
        meta_path.write_bytes(board_json)
    out = tmp_path / f"{name}.tar.gz"
    with tarfile.open(out, "w:gz") as tf:
        tf.add(board_root, arcname="contracted")
    return out


@pytest.mark.parametrize(
    "case,payload,match",
    [
        ("corrupt-json", b"{not json", "invalid or unreadable"),
        ("invalid-utf8", b"\xff\xfe", "invalid or unreadable"),
        ("array-json", b"[]", "JSON object"),
        ("string-json", b'"typed-card/v1"', "JSON object"),
        ("null-json", b"null", "JSON object"),
    ],
)
def test_import_board_fails_closed_on_corrupt_or_non_dict_board_json(board_env, tmp_path, case, payload, match):
    with kbc.connect_closing(board="contracted") as conn:
        _make_task_in_status(conn, title="bad-import", body=BAD_BODY, status="ready")

    src = tmp_path / "contracted.tar.gz"
    kt_transfer.export_board("contracted", str(src))
    bad_archive = _repack_board_archive(src, tmp_path, case, payload)
    target = f"bad-{case}"

    with pytest.raises(ValueError, match=match):
        kt_transfer.import_board(str(bad_archive), target)

    assert not kb.board_dir(target).exists()
    assert not kb.kanban_db_path(target).exists()


def test_import_board_rejects_unreadable_and_non_file_board_json(board_env, tmp_path, monkeypatch):
    with kbc.connect_closing(board="contracted") as conn:
        _make_task_in_status(conn, title="bad-import", body=BAD_BODY, status="ready")

    src = tmp_path / "contracted.tar.gz"
    kt_transfer.export_board("contracted", str(src))
    orig_read_text = Path.read_text

    def _deny_board_json(self, *args, **kwargs):
        if self.name == "board.json":
            raise PermissionError("permission denied")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _deny_board_json)
    with pytest.raises(ValueError, match="invalid or unreadable"):
        kt_transfer.import_board(str(src), "unreadable-copy")

    assert not kb.board_dir("unreadable-copy").exists()
    monkeypatch.undo()

    not_a_file = tmp_path / "board.json"
    not_a_file.mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        kt_transfer._read_board_metadata(not_a_file)


def test_import_board_tolerates_missing_board_json(board_env, tmp_path):
    with kbc.connect_closing(board="contracted") as conn:
        tid = _make_task_in_status(conn, title="no-meta", body=BAD_BODY, status="ready")

    src = tmp_path / "contracted.tar.gz"
    kt_transfer.export_board("contracted", str(src))
    no_meta_archive = _repack_board_archive(src, tmp_path, "missing-board-json", None)

    res = kt_transfer.import_board(str(no_meta_archive), "missing-meta-copy")
    assert res["board"] == "missing-meta-copy"
    assert res["contract_parked"] == 0
    assert kb.read_board_metadata("missing-meta-copy")["card_contract"] is None
    with kbc.connect_closing(board="missing-meta-copy") as conn:
        assert kb.get_task(conn, tid).status == "ready"


@pytest.mark.parametrize(
    "case,bad_contract,match",
    [
        ("unknown-str", "bogus/v99", "bogus/v99"),
        ("unknown-obj", {"version": "bogus/v99"}, "bogus/v99"),
        ("bad-strict", {"version": "typed-card/v1", "strict": "yes"}, "strict"),
        ("bad-type", 123, "got int"),
    ],
)
def test_import_board_validates_contract_before_creating_board_dir(board_env, tmp_path, case, bad_contract, match):
    with kbc.connect_closing(board="contracted") as conn:
        tid = _make_task_in_status(conn, title="has-att", body=BAD_BODY, status="ready")
        kb.store_attachment_bytes(conn, tid, "notes.txt", b"hello", board="contracted")

    src = tmp_path / "contracted.tar.gz"
    kt_transfer.export_board("contracted", str(src))
    payload = json.dumps({"slug": "contracted", "name": "Contracted", "card_contract": bad_contract}).encode("utf-8")
    bad_archive = _repack_board_archive(src, tmp_path, f"invalid-{case}", payload)
    target = f"orphan-{case}"

    with pytest.raises(ValueError, match=match):
        kt_transfer.import_board(str(bad_archive), target)

    board_root = kb.board_dir(target)
    assert not board_root.exists()
    assert not kb.kanban_db_path(target).exists()
    assert not (board_root / "board.json").exists()
    assert not (board_root / "attachments").exists()


def test_no_contract_board_keeps_existing_behaviour_and_event_shapes(board_env):
    _, client = board_env
    with kbc.connect_closing(board="default") as conn:
        parent = kb.create_task(conn, title="p", body="prose")
        child = kb.create_task(conn, title="c", body="prose", parents=[parent])
        manual = kb.create_task(conn, title="m", body="prose", triage=True)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (parent,))
        assert kb.recompute_ready(conn) == 1
        assert kb.get_task(conn, child).status == "ready"
        assert _events(conn, child, "promoted")[-1].payload is None

        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (child,))
        ok, err = kb.promote_task(conn, child, actor="tester", reason="freeform")
        assert ok and err is None
        assert _events(conn, child, "promoted_manual")[-1].payload == {"actor": "tester", "reason": "freeform"}

    r = client.patch(f"/k/tasks/{manual}?board=default", json={"status": "ready"})
    assert r.status_code == 200
    with kbc.connect_closing(board="default") as conn:
        assert _events(conn, manual, "status")[-1].payload == {"status": "ready", "requested_status": "ready"}


# ---------------------------------------------------------------------------
# Audited body-edit verb: CLI, agent tool (worker + delegate isolation), dashboard
# ---------------------------------------------------------------------------


def test_cli_edit_and_boards_set_contract(board_env, capsys):
    kb.create_board("toggle")
    assert kb_boards._cmd_boards_set_contract(argparse.Namespace(slug="toggle", contract="typed-card/v1")) == 0
    assert kb.read_board_metadata("toggle")["card_contract"] == {"version": "typed-card/v1"}
    assert kb_boards._cmd_boards_set_contract(argparse.Namespace(slug="toggle", contract="bogus/v1")) == 2
    assert kb_boards._cmd_boards_set_contract(argparse.Namespace(slug="toggle", contract=None)) == 0
    assert kb.read_board_metadata("toggle")["card_contract"] is None

    with kbc.connect_closing(board="contracted") as conn:
        tid = _make_task_in_status(conn, title="fixme", body=BAD_BODY, status="triage")
    with kb.scoped_current_board("contracted"):
        rc = kb_cli._cmd_edit(argparse.Namespace(
            task_id=tid, title=None, body=GOOD_BODY, priority=None,
            result=None, summary=None, metadata=None,
        ))
    assert rc == 0
    with kbc.connect_closing(board="contracted") as conn:
        assert kb.get_task(conn, tid).body == GOOD_BODY
        upd = _events(conn, tid, "task_updated")
        assert len(upd) == 1
        assert upd[0].payload["fields"] == ["body"]
        assert upd[0].payload["body_digest"] == kcc.body_digest(GOOD_BODY)


def test_kanban_edit_tool_worker_ownership_delegate_guard_and_promote_flow(board_env, monkeypatch):
    _, client = board_env
    from agent.delegation_context import delegated_child_context
    from tools import kanban_tools as kt

    with kbc.connect_closing(board="contracted") as conn:
        own_tid = _make_task_in_status(conn, title="own", body=BAD_BODY, status="triage", assignee="cypher")
        other_tid = _make_task_in_status(conn, title="other", body=BAD_BODY, status="triage", assignee="cypher")

    # Worker pinned to own_tid can edit its own body (even before contract passes),
    # cannot edit a foreign card, and a delegate_task child is refused.
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "contracted")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_db_path("contracted")))
    monkeypatch.setenv("HERMES_KANBAN_TASK", own_tid)

    assert json.loads(kt._handle_edit({"task_id": other_tid, "body": GOOD_BODY})).get("error")
    with delegated_child_context():
        delegated_out = json.loads(kt._handle_edit({"body": GOOD_BODY}))
        assert "delegate_task child" in delegated_out["error"]

    res = json.loads(kt._handle_edit({"body": GOOD_BODY}))
    assert res["ok"] is True
    assert res["task_id"] == own_tid
    assert res["body_digest"] == kcc.body_digest(GOOD_BODY)

    with kbc.connect_closing(board="contracted") as conn:
        ev = _events(conn, own_tid, "task_updated")[-1]
        assert ev.payload["body_digest"] == kcc.body_digest(GOOD_BODY)
        assert ev.payload["fields"] == ["body"]

    # After conforming via kanban_edit, dashboard drag triage -> ready succeeds.
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    r_ok = client.patch(f"/k/tasks/{own_tid}?board=contracted", json={"status": "ready"})
    assert r_ok.status_code == 200, r_ok.text


def test_dashboard_body_patch_appends_task_updated_with_digest(board_env):
    _, client = board_env
    with kbc.connect_closing(board="contracted") as conn:
        tid = _make_task_in_status(conn, title="dash", body=BAD_BODY, status="triage")
    r = client.patch(f"/k/tasks/{tid}?board=contracted", json={"body": GOOD_BODY})
    assert r.status_code == 200
    with kbc.connect_closing(board="contracted") as conn:
        ev = _events(conn, tid, "task_updated")[-1]
        assert ev.payload["fields"] == ["body"]
        assert ev.payload["actor"] == "dashboard"
        assert ev.payload["body_digest"] == kcc.body_digest(GOOD_BODY)


def test_scratch_copy_resolves_sibling_board_json_independently_of_hermes_home(tmp_path):
    scratch = tmp_path / "scratch-board"
    scratch.mkdir()
    (scratch / "board.json").write_text(json.dumps({"slug": "copy", "card_contract": "typed-card/v1"}), encoding="utf-8")
    conn = kbc.connect(db_path=scratch / "kanban.db")
    try:
        tid = kb.create_task(conn, title="draft", body=BAD_BODY, triage=True)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (tid,))
        refusal: dict = {}
        ok, err = kb.promote_task(conn, tid, actor="op", reason="try", refusal_out=refusal)
        assert not ok
        assert err and "R1" in err and "R2" in err and "R3" in err
        assert refusal["contract"] == "typed-card/v1"
        assert kb.get_task(conn, tid).status == "todo"
    finally:
        conn.close()
