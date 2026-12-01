"""Regression for #t_25b6f181 — the compaction carry must not strip a row's display kind.

``archive_and_compact`` re-inserts the compressor's carried messages as fresh live rows. A carried
machinery turn (``display_kind="internal_notification"``: a delivered kanban wake, a background-process
or async-delegation notice) must keep that kind. Re-inserted without it the row is a plain user message,
and the next turn reads a stale notice in the position of an instruction.

Real SQLite store, real ``archive_and_compact``.
"""

from __future__ import annotations

import sqlite3

from persistence.sqlite.conversation._store.messages import (
    append_messages_batch, archive_and_compact, get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session

NOTICE = "[kanban] Task t_6e5efeb1 crashed (worker exited); dispatcher will retry."


def _active_kinds(db_path: str, session_id: str) -> list[tuple[str, str]]:
    conn = sqlite3.connect(db_path)
    try:
        return [
            (row[0], row[1])
            for row in conn.execute(
                "SELECT substr(content, 1, 8), display_kind FROM messages "
                "WHERE session_id = ? AND active = 1 ORDER BY id",
                (session_id,),
            ).fetchall()
        ]
    finally:
        conn.close()


def test_a_carried_machinery_row_keeps_its_display_kind(backend, scope_a) -> None:
    holder = backend.open(scope_a).holder()
    create_session(holder, "s", source="test")
    append_messages_batch(holder, "s", [
        {"role": "user", "content": "fix the carry path", "timestamp": 1.0},
        {"role": "assistant", "content": "on it", "timestamp": 2.0},
        {"role": "user", "content": NOTICE, "display_kind": "internal_notification", "timestamp": 3.0},
        {"role": "assistant", "content": "noted", "timestamp": 4.0},
    ])

    # The compressor carries the newest rows verbatim as the dicts the live transcript holds.
    carried = get_messages_as_conversation(holder, "s", include_row_ids=True)
    assert any(m.get("display_kind") == "internal_notification" for m in carried)
    summary = {"role": "assistant", "content": "SUMMARY of earlier turns", "_compressed_summary": True}
    archive_and_compact(holder, "s", [summary, *carried], tail_count=2)

    active = _active_kinds(holder.db_path, "s")
    machinery = [kind for head, kind in active if head.startswith("[kanban]")]
    assert machinery, f"the carried notification is missing from the live rows: {active}"
    assert machinery == ["internal_notification"], (
        "the carry dropped the row's display kind, so the notification is now a plain user message: "
        f"{active}"
    )


def test_a_machinery_row_that_is_not_carried_stays_archived(backend, scope_a) -> None:
    """Control: summarized away, the notice leaves the live set entirely — never a live plain row."""
    holder = backend.open(scope_a).holder()
    create_session(holder, "s", source="test")
    append_messages_batch(holder, "s", [
        {"role": "user", "content": NOTICE, "display_kind": "internal_notification", "timestamp": 1.0},
        {"role": "assistant", "content": "noted", "timestamp": 2.0},
    ])
    archive_and_compact(holder, "s", [{"role": "assistant", "content": "SUMMARY", "_compressed_summary": True}])

    active = _active_kinds(holder.db_path, "s")
    assert not [row for row in active if row[0].startswith("[kanban]")], active
