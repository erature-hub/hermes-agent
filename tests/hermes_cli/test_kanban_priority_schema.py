"""The SCHEMA keeps ``tasks.priority`` an INTEGER, not just the writers.

``hermes_cli.kanban_db_priority`` coerces every priority the two native write
paths accept, but a convention at one layer is not an invariant: the column
stayed ``priority INTEGER DEFAULT 0`` (INTEGER is an *affinity*, not a type
constraint), so a raw ``INSERT``/``UPDATE`` — a script, a foreign board, an
older Hermes — could still land TEXT and take the head of the dispatch lane,
because ``ORDER BY priority DESC`` sorts by storage class before value.

These tests pin the second half of the defence:

* a board that already carries TEXT/REAL/NULL priorities migrates to
  all-INTEGER, through the one ladder, with a per-row report of what changed;
* a raw ``INSERT``/``UPDATE`` of a non-integer priority raises
  ``IntegrityError`` — that refusal IS the fix;
* the migration is idempotent, and a board that was already clean keeps its
  exact rows (the board of record must not move);
* the rebuild keeps every index, including one this module has never heard of;
* an imported board archive cannot reintroduce the type.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import sys
import tarfile
from pathlib import Path

import pytest

# Ensure the worktree (not the stale global clone) is first on sys.path.
_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_priority as kbp
from hermes_cli import kanban_db_priority_schema as kbps
from hermes_cli import kanban_transfer as kt

KANBAN_LOGGER = "hermes_cli.kanban_db"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Point kanban at an empty home; the returned path is its root."""
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD",
                "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_ATTACHMENTS_ROOT"):
        monkeypatch.delenv(var, raising=False)
    kb._INITIALIZED_PATHS.clear()
    return root


def _db_path() -> Path:
    path = kb.kanban_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _pre_check_schema() -> str:
    """``SCHEMA_SQL`` as a board created before the CHECK was declared."""
    permissive = kb.SCHEMA_SQL.replace(f" CHECK ({kbps.PRIORITY_CHECK})", "")
    assert permissive != kb.SCHEMA_SQL
    return permissive


def _seed_legacy_board(rows) -> Path:
    """A pre-CHECK board carrying ``(task_id, stored priority)`` pairs."""
    path = _db_path()
    conn = sqlite3.connect(str(path))
    conn.executescript(_pre_check_schema())
    for task_id, priority in rows:
        conn.execute(
            "INSERT INTO tasks (id, title, status, priority, created_at) "
            "VALUES (?, ?, 'ready', ?, 1000)",
            (task_id, f"task {task_id}", priority),
        )
    conn.commit()
    conn.close()
    return path


def _stored_priorities(conn) -> dict[str, tuple]:
    return {
        row["id"]: (row["priority"], row["kind"])
        for row in conn.execute(
            "SELECT id, priority, typeof(priority) AS kind FROM tasks ORDER BY id"
        )
    }


def _table_struct(conn, table: str = "tasks"):
    columns = [
        (row["name"], (row["type"] or "").upper(), row["notnull"], row["pk"], row["dflt_value"])
        for row in conn.execute(f"PRAGMA table_info({table})")
    ]
    indexes = sorted(
        row["name"] for row in conn.execute(f"PRAGMA index_list({table})")
        if not row["name"].startswith("sqlite_")
    )
    return columns, indexes


# ---------------------------------------------------------------------------
# The acceptance case: a dirty board becomes all-INTEGER
# ---------------------------------------------------------------------------

#: (task_id, stored value, expected rung, expected `how`, expected `typeof` before)
_DIRTY_ROWS = [
    ("tier-low", "low", 1, kbps.FROM_TIER_NAME, "text"),
    ("tier-critical", "  Critical ", 20, kbps.FROM_TIER_NAME, "text"),
    ("tier-high", "high", 10, kbps.FROM_TIER_NAME, "text"),
    ("real", 7.9, 7, kbps.FROM_REAL, "real"),
    ("real-negative", -3.5, -3, kbps.FROM_REAL, "real"),
    # INTEGER affinity converts a numeric-looking string on the way in, so
    # this one is already an integer and is NOT reported as a change.
    ("numeric-text", "7", 7, None, "integer"),
    ("unknown-name", "urgent", 0, kbps.FALLBACK_UNKNOWN_NAME, "text"),
    ("null", None, 0, kbps.FALLBACK_NULL, "null"),
    ("already-int", 12, 12, None, "integer"),
]


def test_a_board_carrying_text_and_real_priorities_migrates_to_all_integer(home):
    db_path = _seed_legacy_board([(row[0], row[1]) for row in _DIRTY_ROWS])
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    before = kbps.typeof_histogram(conn)
    assert before == {"integer": 2, "null": 1, "real": 2, "text": 4}
    conn.close()

    kb.init_db()

    with kbc.connect_closing() as conn:
        stored = _stored_priorities(conn)
        assert {kind for _value, kind in stored.values()} == {"integer"}
        for task_id, _written, rung, _how, _kind in _DIRTY_ROWS:
            assert stored[task_id][0] == rung, task_id
        assert kbps.has_priority_check(conn) is True
        assert kbps.typeof_histogram(conn) == {"integer": len(_DIRTY_ROWS)}
        # The column still refuses the values it just normalised.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE tasks SET priority = 'low' WHERE id = 'unknown-name'")
        marker = kbps.migration_records(conn)

    assert [int(record["version"]) for record in marker] == [kbps.MIGRATION_VERSION]
    detail = json.loads(marker[0]["detail"])
    assert detail["applied"] is True
    assert detail["scanned"] == len(_DIRTY_ROWS)
    assert detail["changed"] == len(_DIRTY_ROWS) - 2  # the two integers never changed
    assert detail["fallbacks"] == 2
    assert detail["histogram_before"] == before
    assert detail["histogram_after"] == {"integer": len(_DIRTY_ROWS)}
    by_id = {entry["task_id"]: entry for entry in detail["changes"]}
    for task_id, written, rung, how, kind in _DIRTY_ROWS:
        if how is None:
            assert task_id not in by_id
            continue
        assert by_id[task_id] == {
            "task_id": task_id,
            "stored": "None" if written is None else str(written),
            "stored_type": kind,
            "rung": rung,
            "how": how,
        }


def test_an_unmapped_name_falls_back_to_the_native_default_and_is_logged(home, caplog):
    _seed_legacy_board([("named", "urgent")])

    with caplog.at_level(logging.INFO, logger=KANBAN_LOGGER):
        kb.init_db()

    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert [record.levelno for record in caplog.records if record.levelno == logging.WARNING]
    message = " ".join(record.getMessage() for record in warnings)
    assert "named" in message and "urgent" in message and "native default" in message

    with kbc.connect_closing() as conn:
        # The fallback is the board's own default rung, not a guessed tier.
        assert _stored_priorities(conn)["named"] == (kbp.priority_int(None), "integer")


# ---------------------------------------------------------------------------
# The refusal — this is the point of the schema change
# ---------------------------------------------------------------------------

def test_a_raw_insert_of_a_text_priority_raises_integrity_error(home):
    kb.init_db()
    with kbc.connect_closing() as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO tasks (id, title, status, priority, created_at) "
                "VALUES ('raw', 'raw', 'ready', 'low', 1000)"
            )
        assert conn.execute("SELECT COUNT(*) FROM tasks WHERE id = 'raw'").fetchone()[0] == 0


def test_a_raw_update_to_a_text_priority_raises_integrity_error(home):
    _seed_legacy_board([("clean", 5)])
    kb.init_db()
    with kbc.connect_closing() as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE tasks SET priority = 'critical' WHERE id = 'clean'")
        assert _stored_priorities(conn)["clean"] == (5, "integer")


def test_a_fresh_board_is_born_with_the_check(home):
    """New boards are not left permissive — that would be the two-contract bug."""
    kb.init_db()
    with kbc.connect_closing() as conn:
        assert kbps.has_priority_check(conn) is True
        assert [int(r["version"]) for r in kbps.migration_records(conn)] == [kbps.MIGRATION_VERSION]


# ---------------------------------------------------------------------------
# Idempotency and the untouched-clean-board guarantee
# ---------------------------------------------------------------------------

def test_the_migration_is_idempotent(home):
    _seed_legacy_board([("a", "low"), ("b", 7.9)])
    kb.init_db()
    with kbc.connect_closing() as conn:
        first_marker = kbps.migration_records(conn)
        first_rows = _stored_priorities(conn)

    # A second full init pass must not write: no rebuild, no marker rewrite.
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    with kbc.connect_closing() as conn:
        assert _stored_priorities(conn) == first_rows
        assert kbps.migration_records(conn) == first_marker

        report = kbps.migrate_priority_column(conn, schema_sql=kb.SCHEMA_SQL, log=kb._log)
        assert report.applied is False
        assert report.skipped_reason == "already-enforced"
        assert report.changes == []
        assert _stored_priorities(conn) == first_rows


def test_a_clean_integer_board_keeps_every_row_across_the_migration(home):
    """The board-of-record guarantee: an all-INTEGER board does not move."""
    rows = [(f"card-{n:03d}", n % 21) for n in range(250)]
    db_path = _seed_legacy_board(rows)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    before_histogram = kbps.typeof_histogram(conn)
    before_rows = _stored_priorities(conn)
    conn.close()
    assert before_histogram == {"integer": len(rows)}

    kb.init_db()

    with kbc.connect_closing() as conn:
        report = kbps.migrate_priority_column(conn, schema_sql=kb.SCHEMA_SQL, log=kb._log)
        assert report.applied is False  # already migrated by init_db
        marker = kbps.migration_records(conn)[0]
        detail = json.loads(marker["detail"])
        assert detail["changed"] == 0
        assert detail["histogram_before"] == detail["histogram_after"] == before_histogram
        assert _stored_priorities(conn) == before_rows
        assert kbps.has_priority_check(conn) is True


# ---------------------------------------------------------------------------
# The rebuild's blast radius: schema shape and every dependent object
# ---------------------------------------------------------------------------

def test_every_index_survives_the_rebuild_including_a_foreign_one(home):
    db_path = _seed_legacy_board([("a", "low")])
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    # A board-specific index this module has never heard of: capturing the
    # live objects (rather than replaying a hardcoded list) is what keeps it.
    conn.execute("CREATE INDEX board_local_priority ON tasks(priority, created_at)")
    conn.commit()
    _columns, before_indexes = _table_struct(conn)
    conn.close()

    kb.init_db()

    with kbc.connect_closing() as conn:
        _after_columns, after_indexes = _table_struct(conn)
        # Nothing the board already had is lost (the additive column pass
        # legitimately ADDS its own four indexes before the rebuild).
        assert set(before_indexes) <= set(after_indexes)
        for name in ("idx_tasks_status", "idx_tasks_assignee_status", "idx_tasks_tenant",
                     "idx_tasks_idempotency", "idx_tasks_session_id", "board_local_priority"):
            assert name in after_indexes

        # The rebuilt table is the same contract a freshly initialized board
        # has — the additive column pass included, so a column the canonical
        # DDL does not declare (``completion_contract``) is compared too.
        fresh = sqlite3.connect(":memory:", isolation_level=None)  # mirrors _sqlite_connect
        fresh.row_factory = sqlite3.Row
        fresh.executescript(kb.SCHEMA_SQL)
        kbc._migrate_add_optional_columns(fresh)
        assert _table_struct(conn)[0] == _table_struct(fresh)[0]
        assert kbps.has_priority_check(fresh) is True
        fresh.close()


def test_a_view_and_a_cross_table_trigger_survive_the_rebuild(home):
    """Schema objects that name ``tasks`` but live outside it must not brick it.

    ``ALTER TABLE tasks_new RENAME TO tasks`` with ``legacy_alter_table=OFF``
    reparses every schema object; a VIEW or a trigger on another table that
    reads ``tasks`` cannot resolve it in the instant between ``DROP TABLE`` and
    the rename, so the rebuild raises — and because the exception leaves the
    init pass, EVERY later ``connect()`` re-raises and the board is unopenable.
    """
    db_path = _seed_legacy_board([("a", "low"), ("b", 10)])
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        "CREATE VIEW board_priorities AS SELECT id, priority FROM tasks;\n"
        "CREATE TABLE audit (id INTEGER PRIMARY KEY);\n"
        "CREATE TRIGGER audit_touch AFTER INSERT ON audit BEGIN SELECT COUNT(*) FROM tasks; END;"
    )
    conn.commit()
    conn.close()

    kb.init_db()

    with kbc.connect_closing() as conn:
        assert kbps.has_priority_check(conn) is True
        assert [tuple(row) for row in conn.execute(
            "SELECT id, priority FROM board_priorities ORDER BY id"
        )] == [("a", 1), ("b", 10)]
        assert [row["name"] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND name='audit_touch'"
        )] == ["audit_touch"]
        # The trigger still RESOLVES `tasks`, not merely exists in sqlite_master.
        conn.execute("INSERT INTO audit (id) VALUES (1)")
        assert conn.execute("SELECT COUNT(*) FROM audit").fetchone()[0] == 1

    # The regression's real bite: the next open of the same board must not raise.
    with kbc.connect_closing() as conn:
        assert kbps.has_priority_check(conn) is True
        assert conn.execute("SELECT COUNT(*) FROM board_priorities").fetchone()[0] == 2


def test_a_cascade_child_table_keeps_its_rows_across_the_rebuild(home):
    """``DROP TABLE tasks`` with FK enforcement ON fires the child's ON DELETE.

    ``connect()`` turns ``PRAGMA foreign_keys`` ON for every kanban connection,
    so a foreign board declaring ``REFERENCES tasks(id) ON DELETE CASCADE``
    loses every child row to the rebuild while the migration cheerfully reports
    ``applied=True`` — the exact invisible-contract class this module exists to
    kill. The rebuild must run with enforcement off, then prove no NEW
    violation was introduced.
    """
    db_path = _seed_legacy_board([("a", "low"), ("b", 10)])
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(
        "CREATE TABLE task_notes ("
        " id INTEGER PRIMARY KEY,"
        " task_id TEXT REFERENCES tasks(id) ON DELETE CASCADE,"
        " note TEXT);"
    )
    conn.execute("INSERT INTO task_notes (task_id, note) VALUES ('a', 'keep'), ('b', 'keep too')")
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM task_notes").fetchone()[0] == 2
    conn.close()

    kb.init_db()

    with kbc.connect_closing() as conn:
        assert kbps.has_priority_check(conn) is True
        # The pragma is restored for the rest of the session's work.
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM task_notes").fetchone()[0] == 2
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert [row["table"] for row in conn.execute(
            "PRAGMA foreign_key_list(task_notes)"
        )] == ["tasks"]
        assert {row[0] for row in conn.execute("SELECT typeof(priority) FROM tasks")} == {
            "integer"
        }


def test_a_pre_existing_foreign_key_violation_does_not_brick_the_rebuild(home):
    """A board already carrying FK debt still migrates; the debt is preserved.

    ``foreign_key_check`` after the rebuild rejects only violations the rebuild
    INTRODUCED. Aborting on a pre-existing one would raise out of the init pass
    and make the board unopenable — the same regression class, one layer in.
    """
    db_path = _seed_legacy_board([("a", "low"), ("b", 10)])
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        "CREATE TABLE task_notes ("
        " id INTEGER PRIMARY KEY,"
        " task_id TEXT REFERENCES tasks(id) ON DELETE CASCADE,"
        " note TEXT);"
    )
    # foreign_keys is OFF on this bare connection, so the dangling row lands.
    conn.execute("INSERT INTO task_notes (task_id, note) VALUES ('a', 'ok'), ('ghost', 'dangling')")
    conn.commit()
    conn.close()

    kb.init_db()

    with kbc.connect_closing() as conn:
        assert kbps.has_priority_check(conn) is True
        assert conn.execute("SELECT COUNT(*) FROM task_notes").fetchone()[0] == 2
        assert [tuple(row)[:3] for row in conn.execute(
            "PRAGMA foreign_key_check"
        )] == [("task_notes", 2, "tasks")]
        detail = json.loads(kbps.migration_records(conn)[0]["detail"])
        assert detail["applied"] is True
        assert detail["changed"] == 1


# ---------------------------------------------------------------------------
# Import: an archive must not reintroduce the type
# ---------------------------------------------------------------------------

def _foreign_archive(tmp_path: Path) -> Path:
    """A board export from a machine that still wrote TEXT priorities."""
    staged = tmp_path / "foreign" / "foreign"
    staged.mkdir(parents=True)
    conn = sqlite3.connect(str(staged / "kanban.db"))
    conn.executescript(_pre_check_schema())
    conn.execute(
        "INSERT INTO tasks (id, title, status, priority, created_at, workspace_kind) "
        "VALUES ('f-1', 'imported', 'ready', 'low', 1000, 'scratch')"
    )
    conn.commit()
    conn.close()
    (staged / "board.json").write_text(json.dumps({"name": "Foreign"}), encoding="utf-8")
    (staged / "manifest.json").write_text(
        json.dumps({"format": kt.ARCHIVE_FORMAT, "format_version": kt.ARCHIVE_FORMAT_VERSION,
                    "board": "foreign"}),
        encoding="utf-8",
    )
    archive = tmp_path / "foreign.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(staged, arcname="foreign")
    return archive


def test_an_imported_archive_cannot_reintroduce_a_text_priority(home, tmp_path):
    summary = kt.import_board(str(_foreign_archive(tmp_path)))

    with kbc.connect_closing(board=summary["board"]) as conn:
        assert kbps.has_priority_check(conn) is True
        assert kbps.typeof_histogram(conn) == {"integer": 1}
        assert _stored_priorities(conn)["f-1"] == (kbp.priority_int("low"), "integer")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE tasks SET priority = 'high' WHERE id = 'f-1'")
