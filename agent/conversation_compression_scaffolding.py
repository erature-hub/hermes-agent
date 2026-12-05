"""Which user-role rows are runtime scaffolding rather than something the person typed."""

from __future__ import annotations

from typing import Any

from agent.prompt_builder import STEER_DISPLAY_KIND

_SYNTHETIC_USER_PREFIXES = (
    "[System: Your previous response was truncated", "[System: The previous response was cut off",
    "[System: Your previous tool call", "[Your active task list was preserved across context compression]",
    "[IMPORTANT: Background process ",
    # A kanban wake (``gateway.kanban.wake.message``) is machinery traffic, but a row written before the
    # display kind survived a compaction carries no kind at all. The shape is then the only signal left.
    "[kanban] Task ",
)

def _message_text(message: Any) -> str:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or part.get("content") or "") for part in content if isinstance(part, dict)
        )
    return ""


_SYNTHETIC_USER_FLAGS = (
    "_todo_snapshot_synthetic", "_empty_recovery_synthetic", "_verification_stop_synthetic", "_pre_verify_synthetic",
    "_dropped_toolcall_nudge",
)


def has_scaffolding_flag(message: dict) -> bool:
    """A runtime user-role row stamped by its producer (nudges, task-list snapshots)."""
    return any(message.get(f) for f in _SYNTHETIC_USER_FLAGS)


def is_machinery_user_row(message: Any) -> bool:
    """True for a user-role row the runtime wrote on its own behalf, decided by its stamped kind.

    Identity first, never content: ``display_kind`` is what the delivery path recorded about WHERE the
    row came from, so a delivered notification whose body reads like an instruction cannot pass as a
    human turn. A user-row ``display_kind`` is typed for a reason (see ``session_rules.turns.
    _is_actionable_user_turn``, the same rule), and ``/steer`` is the one kind that is still typed prose.
    """
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    display_kind = message.get("display_kind")
    return bool(display_kind) and display_kind != STEER_DISPLAY_KIND


def is_user_role_scaffolding(message: dict) -> bool:
    """A runtime row in the user role, by stamped kind or flag or opening text (nudges, task-list
    snapshots, delivered machinery turns, single background-process completion and watch-match notices)."""
    return (is_machinery_user_row(message) or has_scaffolding_flag(message)
            or _message_text(message).strip().startswith(_SYNTHETIC_USER_PREFIXES))
