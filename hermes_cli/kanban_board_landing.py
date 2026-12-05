"""Report WHICH board a kanban write landed on — the read-back receipt.

A write's response is a claim; the board is the fact. ``_handle_create`` used
to accept an explicit ``board=`` and report an unqualified success even when
the dispatcher's board pin (``HERMES_KANBAN_DB``) sent the card somewhere else:
a dispatched or delegated worker is PINNED (see
:func:`hermes_cli.kanban_db._explicit_board_intent_pinned`), so its ``board=``
is ignored by design. The isolation is the feature — the missing piece was that
the caller was never told, and a follow-up card filed "on the board of record"
landed on a scratch board where no worker would ever see it.

This module answers three questions for one create, without touching the
resolver:

* which DB file the write actually used (:func:`landed_db_path`);
* whether an explicit ``board=`` was overridden on the way (:func:`describe_landing`
  sets ``board_override`` only on a real mismatch, so an honest caller is never
  warned about a landing it asked for);
* whether the row is really there, read back through a SECOND, independent
  SQLite handle (:func:`verify_task_in_db`).

Nothing here relaxes the fence. ``board=`` still loses to the pin inside a
worker; only the reporting changes.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any, Optional

#: Why a create can land somewhere other than the requested board. Deliberately
#: explains the fence and names the sanctioned cross-board writer.
OVERRIDE_REASON = (
    "board= was ignored: a dispatched worker or delegated child is pinned to the "
    "board it was dispatched on, so the dispatcher's board pin (HERMES_KANBAN_DB) "
    "wins over an explicit board= (board-isolation fence, by design). To write "
    "another board, use the Kanban Bridge: its op_create runs outside the fence. "
    "The card was created; it is on the board reported here, not on the one requested."
)


def _abs(path: Any) -> str:
    """Comparison key for a path: absolute, expanded, case-folded on Windows."""
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(path))))


def landed_db_path(board: Optional[str] = None) -> Path:
    """The ``kanban.db`` file a write with this ``board=`` argument really uses.

    Delegates to the live resolver, so the answer is the same one
    ``kanban_db_connect.connect(board=...)`` takes — pin, fence and all.
    """
    from hermes_cli import kanban_db as kb

    return kb.kanban_db_path(board=board)


def requested_db_path(board: Optional[str] = None) -> Optional[Path]:
    """Where an explicit ``board=`` would land if nothing pinned the resolver.

    Mirrors :func:`hermes_cli.kanban_db._board_path`'s un-pinned branch: the
    ``default`` board keeps the legacy ``<root>/kanban.db``, every other slug
    lives in its own ``boards/<slug>/`` directory. ``None`` when the caller
    expressed no board intent at all.
    """
    from hermes_cli import kanban_db as kb

    slug = kb._explicit_board_slug(board)  # the resolver's own reader of caller intent
    if slug is None:
        return None
    if slug == kb.DEFAULT_BOARD:
        return kb.kanban_home() / "kanban.db"
    return kb.board_dir(slug) / "kanban.db"


def board_slug_for(path: Any) -> Optional[str]:
    """The board slug whose ``kanban.db`` is *path*, else ``None``.

    ``None`` is the honest answer for a pin outside the board tree (a scratch
    file, a mirror, a test fixture): the path is still reported by the caller.
    """
    from hermes_cli import kanban_db as kb

    target = _abs(path)
    if target == _abs(kb.kanban_home() / "kanban.db"):
        return kb.DEFAULT_BOARD
    root = _abs(kb.boards_root()) + os.sep
    leaf = os.sep + "kanban.db"
    if target.startswith(root) and target.endswith(leaf):
        slug = target[len(root):-len(leaf)]
        if slug and os.sep not in slug:
            return slug
    return None


def verify_task_in_db(db_path: Any, task_id: str) -> Optional[bool]:
    """Re-open *db_path* independently and confirm *task_id* has a row.

    ``True``/``False`` is the observation; ``None`` means the probe itself could
    not run (locked, unreadable, no such file). Never raises: a receipt must not
    fail the write it is describing.
    """
    try:
        uri = Path(db_path).expanduser().absolute().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5)
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE id = ?", (task_id,)).fetchone()
        finally:
            conn.close()
    except (sqlite3.Error, OSError, ValueError):
        return None
    return bool(row and row[0])


def describe_landing(
    board: Optional[str] = None, task_id: Optional[str] = None,
) -> dict[str, Any]:
    """Fields a create response adds so the caller can verify the landing.

    ``board`` — slug the card landed on, or ``None`` when the pin names a file
    outside the board tree; ``db_path`` — the absolute file that answered;
    ``landed_verified`` — the second-handle read-back when *task_id* is given;
    ``board_override`` — present ONLY when an explicit ``board=`` lost to the
    pin, naming both boards, so a mismatch can never read as plain success.
    """
    landed = landed_db_path(board)
    payload: dict[str, Any] = {
        "board": board_slug_for(landed),
        "db_path": str(Path(landed).expanduser().absolute()),
    }
    if task_id is not None:
        payload["landed_verified"] = verify_task_in_db(landed, task_id)
    requested = requested_db_path(board)
    if requested is not None and _abs(requested) != _abs(landed):
        payload["board_override"] = {
            "requested": board_slug_for(requested) or str(requested.parent.name),
            "landed": payload["board"] or payload["db_path"],
            "reason": OVERRIDE_REASON,
        }
    return payload
