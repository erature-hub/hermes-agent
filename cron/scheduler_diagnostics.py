"""Private run-document diagnostics, kept separate from delivery summaries."""

from pathlib import Path
from traceback import format_exception

from agent.redact import redact_sensitive_text

# Enough for a Python traceback's last frames plus the exception line.
_WORKER_STDERR_TAIL_CHARS = 1500


def format_run_error(exc: BaseException) -> str:
    """Retain chained causes without capturing locals or exposing URL credentials."""
    traceback_text = redact_sensitive_text(
        "".join(format_exception(exc)), force=True, redact_url_credentials=True,
    )
    return f"## Error\n\n```\n{traceback_text}\n```\n" + _recovery_note(exc)


def _recovery_note(exc: BaseException) -> str:
    """Name a mid-stream cut and the recovery it triggers, in the run's own document.

    The bare ``RuntimeError`` a cut produces says nothing about what happened or what the
    scheduler did about it, so the next occurrence costs a log dive. Name the shape (the
    stream died mid-flight, before any assistant turn) and the bounded re-run that follows,
    so the document reads as a diagnosis.
    """
    try:
        from cron.scheduler_preflight import is_transient_stream_cut_error
    except Exception:  # health: allow BLE001 -- a diagnostic must never mask the failure it describes
        return ""
    if not is_transient_stream_cut_error(exc):
        return ""
    return (
        "\n## Recovery\n\n"
        "The provider stream was cut mid-flight, before the turn produced any assistant\n"
        "output (no model call completed, no tool ran). This is a transport fault, not a\n"
        "model refusal: the run is scheduled to re-fire on a bounded 5/15/30-minute ladder\n"
        "instead of waiting for its next scheduled period.\n"
    )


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
