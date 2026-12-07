"""Partial-state report for a cron fire that was orphaned before it finished.

A fire that dies mid-run (its gateway is killed, its owner is replaced) leaves its session
behind: the transcript keeps the user row, every tool call it made, and the assistant rows
around them. That IS the partial state -- "which PRs were already reviewed, which was in
flight" -- and it survives the kill. But the run DOCUMENT the operator is pointed at was
written from an empty response, so the fire reported nothing at all: a 0-byte output file
and a bare "interrupted" notice.

This module turns the surviving transcript into that report. It reads only what the
session store already holds, so it works after the owner that ran the fire is gone.

Two rules it keeps:

* **Never claim more than the transcript proves.** The report says what was DONE (a tool
  call that returned) and what was IN FLIGHT (a tool call whose result never landed), never
  that a review was posted unless the transcript shows the post.
* **Never echo raw tool output.** A tool result can hold a PR diff, a CI log, or a secret.
  The report names the TOOL and the first line of its ARGUMENTS (a command, a PR number), so
  the operator can find the work, and never the payload.

The report is a document, not a delivery: it is written into the job's output directory and
named by the failure notice, so an operator who reads the notice can read the state.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional

from cron.scheduler_failure_copy import cron_output_dir_display

# Tool-call argument text is a COMMAND, a PR number, a path. Keep enough to identify the
# work; drop the rest so a diff or a token cannot ride along.
_ARG_TEXT_LIMIT = 160
# How many tool calls the report names. A fire that ran 200 calls does not need all 200
# named; the operator needs the count and the tail.
_MAX_NAMED_CALLS = 12
# How much of a tool result's first line to keep (a status line, a PR title).
_RESULT_LINE_LIMIT = 200

# A tool call with this result is a call that was made and came back.
_TOOL_RESULT_ROLE = "tool"
# The assistant row that carries the call's arguments.
_TOOL_CALL_FINISH_REASON = "tool_calls"


def _text_of(value: Any) -> str:
    """A row's content as plain text, whatever shape it was stored in."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("text", "output", "content"):
            inner = value.get(key)
            if isinstance(inner, str):
                return inner
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(_text_of(item) for item in value)
    return str(value)


def _first_line(text: str, limit: int = _RESULT_LINE_LIMIT) -> str:
    """The first non-empty line of *text*, capped. A tool result's headline."""
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:limit]
    return ""



def _argument_text(arguments: Any) -> str:
    """The readable part of a tool call's arguments: the command, not the JSON envelope.

    A tool call's arguments are stored as a JSON STRING. Its raw text is an envelope
    (``{"command": "...", "timeout": 300}``) whose escaping makes the useful part hard to
    read. Parse it and take the string values that identify the work -- the command, the
    path, the PR number -- joined readably; an unparseable blob is used as-is, capped.
    """
    if isinstance(arguments, dict):
        payload: Any = arguments
    elif isinstance(arguments, str):
        try:
            payload = json.loads(arguments)
        except (TypeError, ValueError):
            return arguments
    else:
        return ""
    if not isinstance(payload, dict):
        return ""
    parts: list[str] = []
    for key, value in payload.items():
        if isinstance(value, str) and value.strip():
            parts.append(f"{key}={value.strip()}")
        elif isinstance(value, (int, float, bool)):
            parts.append(f"{key}={value}")
    return " ".join(parts)

def _call_arguments(tool_calls: Any) -> list[tuple[str, str]]:
    """``(tool_name, argument_text)`` per call in an assistant row's ``tool_calls`` payload.

    The stored shape is OpenAI-shaped: a list of ``{"function": {"name", "arguments"}}`` where
    ``arguments`` is a JSON STRING. A malformed row must not lose the call's name, so each
    entry is read defensively and a row that yields nothing is skipped.
    """
    calls: list[tuple[str, str]] = []
    if not isinstance(tool_calls, (list, tuple)):
        return calls
    for entry in tool_calls:
        if not isinstance(entry, dict):
            continue
        function = entry.get("function")
        if not isinstance(function, dict):
            continue
        name = str(function.get("name") or "").strip()
        if not name:
            continue
        arguments = function.get("arguments")
        text = _argument_text(arguments)
        calls.append((name, _first_line(text, _ARG_TEXT_LIMIT)))
    return calls


def _call_ids(row: Any) -> list[str]:
    """The ids of an assistant row's tool calls, in the same order as :func:`_call_arguments`."""
    ids: list[str] = []
    tool_calls = getattr(row, "tool_calls", None)
    if not isinstance(tool_calls, (list, tuple)):
        return ids
    for entry in tool_calls:
        if not isinstance(entry, dict):
            continue
        call_id = entry.get("call_id") or entry.get("id")
        ids.append(str(call_id) if call_id else "")
    return ids


def _is_boundary_row(row: Any) -> bool:
    """True for the Hermes-authored boundary row that closes an interrupted turn.

    Its text ("An automated delivery was interrupted...") is a NOTICE ABOUT the interruption,
    not the agent's own running commentary, so it must not be reported as "what the agent
    last said".
    """
    display_kind = getattr(row, "display_kind", None)
    if display_kind == "failed_turn":
        return True
    content = _text_of(getattr(row, "content", None)).strip()
    return content.startswith("An automated delivery was interrupted")


def _is_assistant_call_row(row: Any) -> bool:
    """True for an assistant row that issued tool calls."""
    if getattr(row, "role", None) != "assistant":
        return False
    if getattr(row, "finish_reason", None) == _TOOL_CALL_FINISH_REASON:
        return True
    return bool(getattr(row, "tool_calls", None))


def summarize_transcript(rows: Iterable[Any]) -> dict:
    """The partial state of an interrupted fire, read off its surviving transcript.

    Returns ``{"tool_calls": n, "done": [...], "in_flight": [...], "last_activity": str}``:
    the calls that came back, the calls that never did, and the last thing the agent said.
    ``done``/``in_flight`` are ``(tool_name, argument_text)`` pairs, oldest first.
    """
    rows = list(rows or ())
    # The call each tool RESULT answers: a result carries the id of the call it belongs to.
    answered: set[str] = set()
    for row in rows:
        if getattr(row, "role", None) != _TOOL_RESULT_ROLE:
            continue
        call_id = getattr(row, "tool_call_id", None)
        if call_id:
            answered.add(str(call_id))

    done: list[tuple[str, str]] = []
    in_flight: list[tuple[str, str]] = []
    last_activity = ""
    for row in rows:
        # An assistant row's TEXT is the agent's own running commentary: the best single line
        # of "what it had got to". A row can carry that text AND its tool calls, so this is
        # read before the tool-call branch, not instead of it.
        if getattr(row, "role", None) == "assistant" and not _is_boundary_row(row):
            said = _first_line(_text_of(getattr(row, "content", None)), _ARG_TEXT_LIMIT * 3)
            if said:
                last_activity = said
        if not _is_assistant_call_row(row):
            continue
        calls = _call_arguments(getattr(row, "tool_calls", None))
        call_ids = _call_ids(row)
        for index, (name, arguments) in enumerate(calls):
            call_id = call_ids[index] if index < len(call_ids) else ""
            if call_id and call_id in answered:
                done.append((name, arguments))
            else:
                in_flight.append((name, arguments))
    return {
        "tool_calls": len(done) + len(in_flight),
        "done": done,
        "in_flight": in_flight,
        "last_activity": last_activity,
    }


def _render_calls(label: str, calls: list[tuple[str, str]]) -> list[str]:
    """One bullet per named call, oldest first, capped at :data:`_MAX_NAMED_CALLS`."""
    if not calls:
        return []
    named = calls[-_MAX_NAMED_CALLS:]
    skipped = len(calls) - len(named)
    bullets = [f"- {label}: `{name}` {arguments}".rstrip() for name, arguments in named]
    if skipped > 0:
        bullets.insert(0, f"- ({skipped} earlier {label.lower()} not named)")
    return bullets


def partial_state_report(
    *,
    job_name: str,
    job_id: str,
    summary: dict,
    session_id: Optional[str] = None,
) -> str:
    """The run document for an interrupted fire: what it did, what it was doing, what to do.

    Never empty. A fire that was killed has still DONE something, and the operator's first
    question is "did it already post that review?" -- so the answer leads.
    """
    done = list(summary.get("done") or ())
    in_flight = list(summary.get("in_flight") or ())
    total = int(summary.get("tool_calls") or 0)
    lines = [
        f"# Cron Job: {job_name} (INTERRUPTED)",
        "",
        f"**Job ID:** {job_id}",
    ]
    if session_id:
        lines.append(f"**Session:** {session_id}")
    lines += [
        "",
        "## Partial state",
        "",
        "This run was interrupted before it finished. Some of its work had already run.",
        "",
    ]
    if total == 0:
        lines.append(
            "- No tool call had completed when the run was interrupted -- it died before it "
            "acted. Verify nothing was changed before re-running."
        )
    else:
        lines.append(f"- Tool calls completed: {len(done)} of {total}.")
        lines += _render_calls("completed", done)
    if in_flight:
        lines.append(
            f"- Tool calls IN FLIGHT when it was interrupted ({len(in_flight)}): the last one "
            "may or may not have taken effect."
        )
        lines += _render_calls("in flight", in_flight)
    last_activity = str(summary.get("last_activity") or "").strip()
    if last_activity:
        lines += [
            "",
            "## Where it had got to",
            "",
            last_activity,
        ]
    lines += [
        "",
        "## What to do",
        "",
    ]
    if session_id:
        lines.append(f"- Read the full transcript with `hermes sessions show {session_id}`")
    else:
        lines.append(f"- Read the job's recent runs with `hermes cron runs {job_id}`")
    lines += [
        f"- Re-run it with `hermes cron run {job_id}`.",
        "- Before re-running, VERIFY the effects of the calls above: a completed call may "
        "already have posted a review or changed the board.",
    ]
    return "\n".join(lines) + "\n"


# The error prefix an orphaned fire books (gateway/session_cron.py::_ORPHANED_ERROR_PREFIX).
# The failure-notice composer keys on it BEFORE the provider classifier, so an orphan is never
# re-diagnosed as a model-service fault.
ORPHANED_ERROR_PREFIX = "CronOrphanedFire: "


def orphaned_fire_notice(job_name: str, job_id: str, error_text: str) -> Optional[str]:
    """Delivery copy for a fire orphaned by a gateway restart, or ``None`` for any other error.

    The notice carries the PARTIAL STATE the fire's surviving transcript proved: what it had
    already done and what was still in flight. An operator reading this knows whether a review
    was already posted -- the question an orphan otherwise leaves unanswered.
    """
    text = (error_text or "").strip()
    if not text.startswith(ORPHANED_ERROR_PREFIX):
        return None
    detail = text[len(ORPHANED_ERROR_PREFIX):].strip() or "the run was interrupted"
    output_dir = cron_output_dir_display(job_id)
    return (
        f"⚠️ Cron '{job_name}' was interrupted before it finished: {detail}. "
        f"Some of its work had already run -- VERIFY those effects before re-running it "
        f"(a completed review may already be posted). The partial state is saved under "
        f"{output_dir} (`hermes cron runs {job_id}`); re-run it with `hermes cron run {job_id}`."
    )
