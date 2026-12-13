"""Private run-document diagnostics, kept separate from delivery summaries."""

from pathlib import Path
from traceback import format_exception

from agent.redact import redact_sensitive_text

# Enough for a Python traceback's last frames plus the exception line.
_WORKER_STDERR_TAIL_CHARS = 1500


def format_run_error(exc: BaseException, recovery: dict | None = None) -> str:
    """Retain chained causes without capturing locals or exposing URL credentials.

    ``recovery`` is the scheduler's decision about this failure (see
    ``cron.unreachable_retry.stream_cut_recovery_state``): the run document reports what
    the scheduler actually did, so it cannot promise a recovery that was refused.
    """
    traceback_text = redact_sensitive_text(
        "".join(format_exception(exc)), force=True, redact_url_credentials=True,
    )
    return f"## Error\n\n```\n{traceback_text}\n```\n" + _recovery_note(exc, recovery)


def _recovery_note(exc: BaseException, recovery: dict | None = None) -> str:
    """Name a mid-stream cut and the recovery the scheduler actually chose.

    The bare ``RuntimeError`` a cut produces says nothing about what happened or what the
    scheduler did about it, so the next occurrence costs a log dive. Name the shape (the
    stream died mid-flight) and the recovery that followed — which depends on the decision
    the scheduler made, not on the error text alone:

    * a cut before any assistant turn (no model call completed, no tool dispatched) is
      side-effect free, so the bounded 5/15/30-minute ladder re-fires the lane;
    * a cut later in a long turn is not side-effect free, so the lane waits for its next
      scheduled occurrence and the document says exactly that;
    * a cut that was side-effect free but still not re-fired (the ladder was exhausted,
      the fire was a manual run-now, the repeat budget was spent) names THAT reason —
      never a phantom "a repeat could double a tool's side effect" on a run that ran
      no tool.

    A document that claims a re-run the scheduler refused tells the operator a recovery is
    coming when none is; a document that names the wrong reason sends the operator after a
    side effect that never happened.
    """
    try:
        from cron.scheduler_preflight import is_transient_stream_cut_error
    except Exception:  # health: allow BLE001 -- a diagnostic must never mask the failure it describes
        return ""
    if not is_transient_stream_cut_error(exc):
        return ""
    if not recovery:
        # No decision was handed in (an older caller, or the scheduler could not classify
        # the failure): report the shape and nothing more.
        return (
            "\n## Recovery\n\n"
            "The provider stream was cut mid-flight. This is a transport fault, not a model\n"
            "refusal.\n"
        )
    model_calls = int(recovery.get("model_calls") or 0)
    tool_calls = int(recovery.get("tool_calls") or 0)
    lines = ["\n## Recovery\n\n", "The provider stream was cut mid-flight."]
    # Whether the run was side-effect free is a FACT of the run (model calls and
    # tool calls), not a property of the decision. Trust the recorded flag when
    # present, else derive it from the counts — an older caller that hands in no
    # flag must not be told a tool ran when none did.
    flagged = recovery.get("side_effect_free")
    side_effect_free = (
        bool(flagged) if flagged is not None else (model_calls == 0 and tool_calls == 0)
    )
    if recovery.get("retry_scheduled"):
        facts = []
        if model_calls == 0:
            facts.append("no model call completed")
        if tool_calls == 0:
            facts.append("no tool ran")
        detail = f" ({', '.join(facts)})" if facts else ""
        # A retry is only ever scheduled for a side-effect-free run, so "before the
        # turn produced any assistant output" is the shape. If the record contradicts
        # that, do not assert it — say only what is scheduled.
        if side_effect_free:
            lines.append(
                f" The cut happened before the turn produced any assistant output{detail}, so the run"
                " is scheduled to re-fire on a bounded 5/15/30-minute ladder instead of waiting for"
                " its next scheduled period."
            )
        else:
            lines.append(
                " The run is scheduled to re-fire on a bounded 5/15/30-minute ladder"
                " instead of waiting for its next scheduled period."
            )
    else:
        progressed = []
        if model_calls:
            progressed.append(f"{model_calls} model call(s) had already completed")
        if tool_calls:
            progressed.append(f"{tool_calls} tool call(s) had already run")
        detail = " and ".join(progressed)
        # The decline reason is the scheduler's own, not a guess: the run document must
        # name WHY no re-run was parked. Claiming a side effect that never happened
        # ("a repeat could double a tool's side effect" on a run that ran no tool)
        # sends the operator after a phantom.
        from cron.unreachable_retry import DECLINE_REASONS

        reason = recovery.get("decline_reason")
        reason_text = DECLINE_REASONS.get(str(reason or ""), DECLINE_REASONS["unknown"])
        if not side_effect_free:
            headline = (
                " The cut happened mid-turn"
                + (f", after {detail}" if detail else "")
                + ", so the run is not provably side-effect free and is NOT re-fired:"
                f" {reason_text}."
            )
        else:
            # Side-effect free (or the decline has nothing to do with side effects):
            # do NOT call it a mid-turn cut and do NOT imply a tool ran.
            facts = []
            if model_calls == 0:
                facts.append("no model call completed")
            if tool_calls == 0:
                facts.append("no tool ran")
            detail = f" ({', '.join(facts)})" if facts else ""
            headline = (
                " The cut happened before the turn produced any assistant output" + detail
                + ", so the run is provably side-effect free, but it is NOT re-fired:"
                f" {reason_text}."
            )
        lines.append(headline)
    route = recovery.get("fallback_route")
    if route and (route.get("provider") or route.get("model")):
        lines.append(
            f"\nThe run had already switched to the fallback provider "
            f"`{route.get('model') or '?'}` via `{route.get('provider') or '?'}`; that route's\n"
            "stream is the one that was cut."
        )
    return "".join(lines) + "\n"


def external_worker_stderr_tail(path: Path) -> str:
    """Redacted tail of a restart-safe cron worker's captured stderr, as a message suffix.

    The gateway used to spawn the worker with ``stderr=DEVNULL``, so a worker that died before
    publishing its acknowledgement (an import error, a missing module in the interpreter it was
    handed) only ever reported ``exit 1`` and the reporter had to guess the cause (#112729).
    Returns an empty string when nothing was captured.
    """
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    except OSError:
        return ""
    if not text:
        return ""
    tail = text[-_WORKER_STDERR_TAIL_CHARS:]
    if len(text) > _WORKER_STDERR_TAIL_CHARS:
        tail = "…" + tail
    tail = redact_sensitive_text(tail, force=True, redact_url_credentials=True)
    return f"; worker stderr: {tail}"
