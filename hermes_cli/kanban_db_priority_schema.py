"""Schema-level enforcement of ``typeof(tasks.priority) = 'integer'``.

``tasks.priority`` is declared ``INTEGER DEFAULT 0`` and the dispatch lane is
``ORDER BY priority DESC, created_at ASC``. SQLite orders by **storage class
before value** (``NULL < INTEGER/REAL < TEXT < BLOB``), so a single TEXT
priority sorts above every integer one and takes the head of the lane.
``hermes_cli.kanban_db_priority`` closes that hole at the two Python write
paths; this module closes it at the SCHEMA, so no future writer can reopen it.

Two halves, both required — either alone is a defect:

1. **New boards** get ``CHECK (typeof(priority) = 'integer')`` from
   ``kanban_db.SCHEMA_SQL``.
2. **Existing boards** are REBUILT onto that same table definition by
   :func:`migrate_priority_column`, run from ``kanban_db_connect``'s init pass.
   ``CREATE TABLE IF NOT EXISTS`` cannot add a constraint to a table that
   already exists, so without this half a board keeps the permissive contract
   forever and the install holds two schemas with no way for a reader to tell
   which one it is on. After the migration every board carries the CHECK and
   a row in :data:`MIGRATIONS_TABLE`.

The migration is a one-shot table rebuild (SQLite has no ``ALTER TABLE ADD
CONSTRAINT``), following sqlite.org's documented procedure in the same
create/copy/drop/rename shape as ``kanban_db_connect._rebuild_drifted_tables``:

* every index and trigger on ``tasks`` is captured first and recreated
  verbatim afterwards — ``DROP TABLE`` takes them down, and a rebuild that
  silently drops one is a performance regression nobody notices;
* rows are copied column-by-column (the intersection of old and new, plus any
  column only this board carries, so a foreign board loses nothing);
* each non-INTEGER priority is normalised through
  :func:`hermes_cli.kanban_db_priority.priority_int` — the ONE ladder
  (``critical=20, high=10, medium=5, low=1``) — and every row that changed is
  reported, with anything that fell back to the native default of ``0``
  logged at WARNING instead of being applied silently;
* the whole rebuild is one ``SAVEPOINT`` (its own transaction in the init
  pass, and composable when a caller already holds one), so an interruption
  cannot leave ``tasks`` half-renamed;
* foreign key enforcement is switched OFF for the duration (``DROP TABLE``
  would otherwise fire a child table's ``ON DELETE`` actions — CASCADE empties
  it, RESTRICT aborts) and back ON afterwards, with
  ``PRAGMA foreign_key_check`` rejecting only violations the rebuild
  INTRODUCED;
* the rename runs under ``legacy_alter_table=ON`` so a VIEW or a trigger on
  another table that names ``tasks`` cannot fail the reparse in the instant
  between the drop and the rename;
* re-running it is a no-op: the CHECK already in the live DDL short-circuits
  before any table write happens (a board born with the CHECK just gets its
  :data:`MIGRATIONS_TABLE` row, once).

The board of record must be unaffected by this module. An all-INTEGER board is
still rebuilt once (that is how it gains the CHECK), but ``changed`` is empty
and the ``typeof`` histogram is identical before and after — which is exactly
what the migration report records, so the claim is checkable rather than
asserted.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from hermes_cli.kanban_db_priority import PRIORITY_TIERS, priority_int

#: Bumped only when the migration's EFFECT changes; the marker is per-version.
MIGRATION_VERSION = 1
MIGRATION_NAME = "tasks.priority holds an INTEGER"

#: One row per applied migration. Deliberately its own small table rather than
#: ``PRAGMA user_version`` (a single integer shared with every other user of
#: the file) so a reader can see WHICH contract a board is on and when it moved.
MIGRATIONS_TABLE = "kanban_schema_migrations"
_MIGRATIONS_TABLE_SQL = (
    f"CREATE TABLE IF NOT EXISTS {MIGRATIONS_TABLE} ("
    " version    INTEGER PRIMARY KEY,"
    " name       TEXT NOT NULL,"
    " applied_at INTEGER NOT NULL,"
    " detail     TEXT)"
)

#: The clause both halves guarantee. Matching is whitespace/case insensitive so
#: a reformatted DDL still reads as enforced.
PRIORITY_CHECK = "typeof(priority) = 'integer'"

_TASKS_PREFIX = "CREATE TABLE IF NOT EXISTS tasks ("
_TASKS_NEW_PREFIX = "CREATE TABLE tasks_new ("
_TASKS_NEW = "tasks_new"
_REBUILD_REQUIRED_COLUMNS = ("id", "title", "status", "created_at")

# Why a stored value became the rung it did. The ``fallback-`` prefix marks the
# cases that LOSE the writer's intent and therefore must be logged, not applied
# quietly.
FROM_TIER_NAME = "tier-name"
FROM_NUMERIC_TEXT = "numeric-text"
FROM_REAL = "truncated-real"
FALLBACK_UNKNOWN_NAME = "fallback-unknown-name"
FALLBACK_NULL = "fallback-null"
FALLBACK_OPAQUE = "fallback-opaque"
FALLBACK_UNREPRESENTABLE = "fallback-unrepresentable"

#: The native column default (``priority INTEGER DEFAULT 0``) is the only value
#: an unrecognised input may become: an unranked card is "never ranked", not
#: "medium". Reconciling it with the bridge's 5 is a separate decision.
NATIVE_DEFAULT_RUNG = 0

_SQLITE_INT_MIN = -(2**63)
_SQLITE_INT_MAX = 2**63 - 1

#: How many normalised rows the migration LOGS individually. The complete
#: per-row list always lands in the report and in the marker's ``detail``.
LOG_SAMPLE = 50


@dataclass(frozen=True)
class PriorityChange:
    """One card whose stored priority was not already an INTEGER."""

    task_id: str
    stored: str
    stored_type: str
    rung: int
    how: str

    @property
    def is_fallback(self) -> bool:
        return self.how.startswith("fallback-")

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "stored": self.stored,
            "stored_type": self.stored_type,
            "rung": self.rung,
            "how": self.how,
        }


@dataclass
class PriorityMigrationReport:
    """What the migration did to THIS board on THIS call."""

    applied: bool = False
    skipped_reason: Optional[str] = None
    scanned: int = 0
    changes: list[PriorityChange] = field(default_factory=list)
    histogram_before: dict[str, int] = field(default_factory=dict)
    histogram_after: dict[str, int] = field(default_factory=dict)
    carried_columns: list[str] = field(default_factory=list)
    restored_objects: list[str] = field(default_factory=list)

    @property
    def fallbacks(self) -> list[PriorityChange]:
        """Rows whose stored value was not on the ladder (logged, not silent)."""
        return [change for change in self.changes if change.is_fallback]

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": MIGRATION_VERSION,
            "name": MIGRATION_NAME,
            "applied": self.applied,
            "skipped_reason": self.skipped_reason,
            "scanned": self.scanned,
            "changed": len(self.changes),
            "fallbacks": len(self.fallbacks),
            "changes": [change.as_dict() for change in self.changes],
            "histogram_before": dict(self.histogram_before),
            "histogram_after": dict(self.histogram_after),
            "carried_columns": list(self.carried_columns),
            "restored_objects": list(self.restored_objects),
        }


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------

def _rows_as_dicts(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    """``sql`` rows as plain dicts, whatever the connection's row_factory is."""
    cursor = conn.execute(sql, params)
    names = [column[0] for column in cursor.description or ()]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _normalise_sql(sql: Optional[str]) -> str:
    return " ".join((sql or "").split()).lower()


def tasks_table_sql(conn: sqlite3.Connection) -> Optional[str]:
    """The live ``CREATE TABLE tasks`` text, or ``None`` when the table is absent."""
    rows = _rows_as_dicts(
        conn, "SELECT sql FROM sqlite_master WHERE type='table' AND name='tasks'"
    )
    return rows[0]["sql"] if rows else None


def has_priority_check(conn: sqlite3.Connection) -> bool:
    """Whether the live ``tasks`` table already enforces the INTEGER contract."""
    return PRIORITY_CHECK in _normalise_sql(tasks_table_sql(conn))


def typeof_histogram(conn: sqlite3.Connection) -> dict[str, int]:
    """``{typeof(priority): count}`` for the whole board.

    This is the before/after receipt: an already-clean board must show the same
    histogram either side of the migration.
    """
    rows = _rows_as_dicts(
        conn,
        "SELECT typeof(priority) AS kind, COUNT(*) AS n FROM tasks GROUP BY 1 ORDER BY 1",
    )
    return {row["kind"]: int(row["n"]) for row in rows}


def migration_records(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Applied migration markers on this board (empty when never migrated)."""
    if not _rows_as_dicts(
        conn, "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (MIGRATIONS_TABLE,)
    ):
        return []
    return _rows_as_dicts(
        conn, f"SELECT version, name, applied_at, detail FROM {MIGRATIONS_TABLE} ORDER BY version"
    )


# ---------------------------------------------------------------------------
# The canonical table definition the rebuild installs
# ---------------------------------------------------------------------------

def tasks_ddl_from_schema(schema_sql: str) -> str:
    """Extract the canonical ``tasks`` CREATE TABLE from ``SCHEMA_SQL``.

    Reading it out of the schema (rather than keeping a second copy here) is
    what makes "a rebuilt board is byte-identical to a fresh one" structural:
    there is one definition, so the two contracts cannot drift apart.
    """
    start = schema_sql.find(_TASKS_PREFIX)
    if start < 0:
        raise ValueError("SCHEMA_SQL has no `CREATE TABLE IF NOT EXISTS tasks (` statement")
    end = schema_sql.find("\n);", start)
    if end < 0:
        raise ValueError("SCHEMA_SQL's tasks statement is not terminated by `\\n);`")
    return schema_sql[start:end + len("\n);")]


def _new_table_ddl(schema_sql: str) -> str:
    ddl = tasks_ddl_from_schema(schema_sql)
    if _TASKS_PREFIX not in ddl:
        raise ValueError("extracted tasks DDL does not start with the expected CREATE TABLE")
    return ddl.replace(_TASKS_PREFIX, _TASKS_NEW_PREFIX, 1)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def _render_stored(value: Any) -> str:
    if isinstance(value, bytes):
        return value.hex()
    return str(value)


def _coerce(stored: Any, stored_type: str) -> Optional[tuple[int, str]]:
    """``(rung, how)`` for a non-INTEGER stored value; ``None`` when unchanged.

    Every rung comes out of :func:`priority_int`, so the migration and the
    write paths cannot disagree about what ``"critical"`` or ``7.9`` means.
    ``how`` only describes which branch of that one ladder was taken.
    """
    if stored_type == "integer":
        return None
    if stored_type == "text":
        key = str(stored).strip().lower()
        if key in PRIORITY_TIERS:
            how = FROM_TIER_NAME
        else:
            try:
                int(key)
            except ValueError:
                how = FALLBACK_UNKNOWN_NAME
            else:
                how = FROM_NUMERIC_TEXT
    elif stored_type == "real":
        how = FROM_REAL
    elif stored_type == "null":
        how = FALLBACK_NULL
    else:  # blob, or anything SQLite does not name
        how = FALLBACK_OPAQUE

    rung = priority_int(stored, NATIVE_DEFAULT_RUNG)
    if not _SQLITE_INT_MIN <= rung <= _SQLITE_INT_MAX:
        # A numeric string can name a rung wider than the column can hold.
        return NATIVE_DEFAULT_RUNG, FALLBACK_UNREPRESENTABLE
    return rung, how


# ---------------------------------------------------------------------------
# The migration
# ---------------------------------------------------------------------------

def _quoted(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _column_ddl(column: dict[str, Any]) -> str:
    """A column definition rebuilt from ``PRAGMA table_info``."""
    ddl = _quoted(column["name"])
    if column["type"]:
        ddl += f" {column['type']}"
    if column["notnull"]:
        ddl += " NOT NULL"
    if column["dflt_value"] is not None:
        ddl += f" DEFAULT {column['dflt_value']}"
    return ddl


def _dependent_objects(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    """``(type, name, sql)`` for every index/trigger DROP TABLE would take down.

    Captured BEFORE the rename so the SQL still names ``tasks`` and can be
    replayed verbatim afterwards. Auto-indexes (``sqlite_autoindex_*``) carry no
    SQL and come back with the table's own constraints.
    """
    rows = _rows_as_dicts(
        conn,
        "SELECT type, name, sql FROM sqlite_master "
        "WHERE tbl_name='tasks' AND type IN ('index','trigger') AND sql IS NOT NULL ORDER BY type, name",
    )
    return [(row["type"], row["name"], row["sql"]) for row in rows]


def _foreign_key_violations(conn: sqlite3.Connection) -> list[tuple]:
    """``PRAGMA foreign_key_check`` rows, as plain tuples.

    Read before AND after the rebuild: a board that already carried a
    violation must not be bricked by a migration that merely preserved it, so
    only violations the rebuild INTRODUCED are fatal.
    """
    return [tuple(row) for row in conn.execute("PRAGMA foreign_key_check").fetchall()]


def _disable_foreign_keys(conn: sqlite3.Connection) -> bool:
    """Turn FK enforcement off for the rebuild; ``True`` when it was on.

    ``DROP TABLE tasks`` with enforcement on performs an implicit
    ``DELETE FROM tasks``, firing every ON DELETE action a foreign board
    declared against it: CASCADE silently empties the child table, RESTRICT
    aborts the rebuild. ``PRAGMA foreign_keys`` is a no-op INSIDE a
    transaction, so this runs before the SAVEPOINT and raises rather than let
    the DROP cascade through a caller's open transaction.
    """
    was_on = bool(conn.execute("PRAGMA foreign_keys").fetchone()[0])
    if not was_on:
        return False
    conn.execute("PRAGMA foreign_keys=OFF")
    if conn.execute("PRAGMA foreign_keys").fetchone()[0]:
        raise sqlite3.IntegrityError(
            "cannot rebuild tasks: foreign key enforcement is ON and cannot be "
            "disabled from inside an open transaction; commit or roll back first"
        )
    return True


def _rename_new_table_to_tasks(conn: sqlite3.Connection) -> None:
    """``tasks_new`` -> ``tasks`` without reparsing the rest of the schema.

    ``ALTER TABLE ... RENAME`` with ``legacy_alter_table=OFF`` reparses every
    schema object, and a VIEW — or a trigger on another table — that names
    ``tasks`` cannot resolve it in the instant between ``DROP TABLE tasks`` and
    this rename (``OperationalError: no such table: main.tasks``). That error
    escapes the init pass, so every later ``connect()`` re-raises and the board
    becomes unopenable. The legacy behaviour skips the reparse; those objects
    already name ``tasks``, which exists again once the rename lands.
    """
    legacy_alter = bool(conn.execute("PRAGMA legacy_alter_table").fetchone()[0])
    conn.execute("PRAGMA legacy_alter_table=ON")
    try:
        conn.execute(f"ALTER TABLE {_TASKS_NEW} RENAME TO tasks")
    finally:
        conn.execute(f"PRAGMA legacy_alter_table={1 if legacy_alter else 0}")


def _introduced_foreign_key_violations(
    conn: sqlite3.Connection, before: list[tuple]
) -> list[tuple]:
    """Violations present now that were not present before the rebuild."""
    return [
        violation
        for violation in _foreign_key_violations(conn)
        if violation not in before
    ]


def _record_marker(conn: sqlite3.Connection, report: PriorityMigrationReport) -> None:
    conn.execute(_MIGRATIONS_TABLE_SQL)
    conn.execute(
        f"INSERT OR REPLACE INTO {MIGRATIONS_TABLE} (version, name, applied_at, detail) "
        "VALUES (?, ?, ?, ?)",
        (
            MIGRATION_VERSION,
            MIGRATION_NAME,
            int(time.time()),
            json.dumps(report.as_dict(), ensure_ascii=False),
        ),
    )


def _mark_already_enforced(conn: sqlite3.Connection, report: PriorityMigrationReport) -> None:
    """Write the marker once, on a board whose live DDL already carries the CHECK."""
    if not any(
        int(record["version"]) == MIGRATION_VERSION for record in migration_records(conn)
    ):
        conn.execute(_MIGRATIONS_TABLE_SQL)
        conn.execute(
            f"INSERT OR REPLACE INTO {MIGRATIONS_TABLE} (version, name, applied_at, detail) "
            "VALUES (?, ?, ?, ?)",
            (MIGRATION_VERSION, MIGRATION_NAME, int(time.time()),
             json.dumps({**report.as_dict(), "note": "board already carries the CHECK"})),
        )
    report.skipped_reason = "already-enforced"


def _value_for_new_row(
    row: dict[str, Any], name: str, report: PriorityMigrationReport
) -> Any:
    """One column's value for the rebuilt table, normalising ``priority``."""
    value = row.get(name)
    if name != "priority":
        return value
    stored_type = _sqlite_typeof(value)
    coerced = _coerce(value, stored_type)
    if coerced is None:
        return value
    rung, how = coerced
    report.changes.append(
        PriorityChange(
            task_id=str(row.get("id")),
            stored=_render_stored(value),
            stored_type=stored_type,
            rung=rung,
            how=how,
        )
    )
    return rung


def _copy_rows_into_new_table(
    conn: sqlite3.Connection,
    *,
    old_columns: list[dict[str, Any]],
    new_names: list[str],
    report: PriorityMigrationReport,
) -> None:
    """Carry every column the old board had, normalising ``priority`` on the way."""
    old_names = [column["name"] for column in old_columns]
    # Columns only this board carries (a foreign/imported schema) are kept
    # rather than dropped by the rebuild.
    for column in old_columns:
        if column["name"] in new_names:
            continue
        conn.execute(f"ALTER TABLE {_TASKS_NEW} ADD COLUMN {_column_ddl(column)}")
        report.carried_columns.append(column["name"])
    target_names = [
        name for name in old_names
        if name in new_names or name in report.carried_columns
    ]

    rows = conn.execute("SELECT * FROM tasks")
    source_names = [column[0] for column in rows.description or ()]
    columns_csv = ", ".join(_quoted(name) for name in target_names)
    placeholders = ", ".join("?" * len(target_names))
    while True:
        batch = rows.fetchmany(500)
        if not batch:
            break
        for raw in batch:
            row = dict(zip(source_names, raw))
            values = [_value_for_new_row(row, name, report) for name in target_names]
            conn.execute(
                f"INSERT INTO {_TASKS_NEW} ({columns_csv}) VALUES ({placeholders})", values
            )


def _log_report(log: Any, report: PriorityMigrationReport) -> None:
    """Per-row detail is durable (the report and the marker's JSON); log a sample.

    The log gets the first rows of each class so one pathological board cannot
    emit a line per card into the gateway log.
    """
    for change in report.fallbacks[:LOG_SAMPLE]:
        log.warning(
            "kanban priority migration: card %s carried %s %r, which is not on the "
            "ladder; stored %d (the native default)",
            change.task_id, change.stored_type, change.stored, change.rung,
        )
    if len(report.fallbacks) > LOG_SAMPLE:
        log.warning(
            "kanban priority migration: ...and %d more fallback row(s); the full list is "
            "in %s v%d's detail column",
            len(report.fallbacks) - LOG_SAMPLE, MIGRATIONS_TABLE, MIGRATION_VERSION,
        )
    for change in [c for c in report.changes if not c.is_fallback][:LOG_SAMPLE]:
        log.info(
            "kanban priority migration: card %s %s %r -> %d (%s)",
            change.task_id, change.stored_type, change.stored, change.rung, change.how,
        )
    log.info(
        "kanban priority migration: rebuilt tasks with CHECK (%s); %d/%d row(s) "
        "normalised, %d fallback(s), indexes/triggers restored: %s",
        PRIORITY_CHECK, len(report.changes), report.scanned,
        len(report.fallbacks), ", ".join(report.restored_objects) or "none",
    )


def migrate_priority_column(
    conn: sqlite3.Connection,
    *,
    schema_sql: str,
    log: Any = None,
) -> PriorityMigrationReport:
    """Rebuild ``tasks`` onto the INTEGER priority contract, once per board.

    ``schema_sql`` is ``kanban_db.SCHEMA_SQL`` (passed in rather than imported:
    ``kanban_db`` imports the connect layer, and this module must stay a leaf).
    ``log`` is a ``logging.Logger``-shaped object; the caller passes the kanban
    logger so the report lands where the rest of the migration log lives.

    Returns the report of what happened on THIS call — a no-op on a board that
    already carries the CHECK.
    """
    report = PriorityMigrationReport()
    live_sql = tasks_table_sql(conn)
    if live_sql is None:
        report.skipped_reason = "tasks-table-absent"
        return report
    if has_priority_check(conn):
        # The live DDL is the authority, not the marker: a board born with the
        # CHECK (or already migrated) needs no rebuild. The marker is written
        # once so a reader can see which contract this board is on and when it
        # arrived there.
        _mark_already_enforced(conn, report)
        return report

    if any(int(record["version"]) == MIGRATION_VERSION for record in migration_records(conn)):
        if log is not None:
            log.warning(
                "kanban priority migration: board claims schema migration v%d was applied "
                "but its tasks table has no CHECK (%s) — the DDL was replaced (restored or "
                "imported database); rebuilding again",
                MIGRATION_VERSION, PRIORITY_CHECK,
            )

    old_columns = _rows_as_dicts(conn, "PRAGMA table_info(tasks)")
    old_names = [column["name"] for column in old_columns]
    report.histogram_before = typeof_histogram(conn)
    report.scanned = int(
        _rows_as_dicts(conn, "SELECT COUNT(*) AS n FROM tasks")[0]["n"] or 0
    )

    new_ddl = _new_table_ddl(schema_sql)
    dependents = _dependent_objects(conn)

    # Both pragmas the documented rebuild recipe needs run here, before the
    # SAVEPOINT: see the two helpers for why each is load-bearing.
    fk_was_on = _disable_foreign_keys(conn)
    violations_before = _foreign_key_violations(conn)

    # A SAVEPOINT, not BEGIN IMMEDIATE: the init pass runs in autocommit mode
    # (where SAVEPOINT/RELEASE is a transaction) but this is also callable from
    # a caller that already holds one (where the rebuild must join it rather
    # than raise "cannot start a transaction within a transaction").
    savepoint = "kanban_priority_migration"
    conn.execute(f"SAVEPOINT {savepoint}")
    try:
        conn.execute(f"DROP TABLE IF EXISTS {_TASKS_NEW}")
        conn.execute(new_ddl)
        new_names = [
            column["name"]
            for column in _rows_as_dicts(conn, f"PRAGMA table_info({_TASKS_NEW})")
        ]

        missing = [name for name in _REBUILD_REQUIRED_COLUMNS if name not in old_names]
        if missing:
            # Refuse rather than invent a NOT NULL value for a card: a board
            # this far from the canonical shape needs a human, not a guess.
            raise sqlite3.IntegrityError(
                f"cannot rebuild tasks: source table lacks required column(s) {missing}"
            )

        # Columns only this board carries (a foreign/imported schema) are kept
        # rather than dropped by the rebuild, and every row is normalised.
        _copy_rows_into_new_table(
            conn, old_columns=old_columns, new_names=new_names, report=report
        )

        conn.execute("DROP TABLE tasks")
        _rename_new_table_to_tasks(conn)
        for _kind, name, sql in dependents:
            conn.execute(sql)
            report.restored_objects.append(name)

        # Only violations this rebuild INTRODUCED are fatal: a board that
        # already carried one must not be bricked by a migration that merely
        # preserved it.
        introduced = _introduced_foreign_key_violations(conn, violations_before)
        if introduced:
            raise sqlite3.IntegrityError(
                f"priority rebuild left foreign key violation(s): {introduced[:5]}"
            )

        report.histogram_after = typeof_histogram(conn)
        report.applied = True
        _record_marker(conn, report)
        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
    except Exception:
        try:
            conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
            conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        except sqlite3.Error:
            pass
        raise
    finally:
        if fk_was_on:
            conn.execute("PRAGMA foreign_keys=ON")

    if log is not None:
        _log_report(log, report)
    return report


def _sqlite_typeof(value: Any) -> str:
    """Python-side mirror of ``typeof()`` for a value read out of SQLite."""
    if value is None:
        return "null"
    if isinstance(value, bool):  # bool is an int subclass; SQLite stores 0/1
        return "integer"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "real"
    if isinstance(value, bytes):
        return "blob"
    return "text"
