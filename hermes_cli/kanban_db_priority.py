"""Priority rungs — the one place a caller's ``priority`` becomes the INTEGER column.

``tasks.priority`` is ``priority INTEGER DEFAULT 0`` and the dispatch lane is
``ORDER BY priority DESC, created_at ASC``. SQLite orders by **storage class
before value** (``NULL < INTEGER/REAL < TEXT < BLOB``), so a value bound as TEXT
sorts above *every* integer priority: one card labelled ``low`` takes the head of
the lane, ahead of a card at ``2147483647`` — and ``low`` outranks ``critical``,
because the names compare as text. A REAL value compares numerically, so it does
not reorder the lane, but it still makes the column's type a function of which
writer ran.

So the layer that owns the column coerces, in both write paths
(``kanban_db.create_task`` and ``kanban_db.edit_task``). Callers may hand over a
tier name, a float, a numeric string or an int; the column only ever holds an
INTEGER.

The ladder is the host bridge's (``host_bridge/kanban_bridge.py::_PRIORITY_MAP``
in the aisuite repo): the bridge and this module must agree on what a name means,
or the same request lands on two different rungs. ``critical`` and ``high`` fold
onto the same rung — a separately tracked defect; do not silently "fix" it here.
"""

from __future__ import annotations

from typing import Any

#: Tier NAME -> rung. Keep identical to the host bridge's ``_PRIORITY_MAP``.
PRIORITY_TIERS: dict[str, int] = {"critical": 10, "high": 10, "medium": 5, "low": 1}


def priority_int(value: Any, default: int = 0) -> int:
    """Coerce a priority argument to the INTEGER ``tasks.priority`` declares.

    * an INTEGER passes through verbatim — no clamp, no ceiling: a rung means
      exactly what it says, and clamping would move cards on the ladder;
    * a tier NAME resolves through :data:`PRIORITY_TIERS` (case-folded and
      stripped, so ``"  HIGH "`` is a name and not a typo);
    * a float truncates and a numeric string parses, exactly as the bridge and
      the Hermes MCP tool already do — one request, one rung, every writer;
    * ``None`` and anything unparseable fall back to ``default`` (the caller's
      own rung), never to a string.
    """
    if value is None:
        return int(default)
    if isinstance(value, str):
        name = value.strip().lower()
        tier = PRIORITY_TIERS.get(name)
        if tier is not None:
            return tier
        try:
            return int(name)
        except ValueError:
            return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)
