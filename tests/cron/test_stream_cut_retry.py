"""A mid-stream transport cut is a transient failure, not a terminal lane failure.

Contract (cron/unreachable_retry.py + cron/scheduler_preflight.py): a run whose provider
stream died before any assistant turn completed -- the upstream accepted the request and
closed the connection before the body finished -- consumed nothing and executed nothing,
so the bounded automatic re-run ladder (5/15/30 min) may repeat it. Without this, one
truncated response body costs the lane its whole schedule period: the four sage crons each
sat at a 3-to-9-deep failure_streak for days while the only record was a bare RuntimeError.
"""

from datetime import datetime, timedelta, timezone, UTC

import pytest

from cron import unreachable_retry as ur
from cron.scheduler_preflight import is_transient_stream_cut_error
from cron.jobs import create_job, get_job, mark_job_run


@pytest.fixture
def tmp_cron_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


# The two error shapes the four sage lanes actually recorded, verbatim.
_CUT_ERRORS = (
    "[WinError 109] The pipe has been ended",
    "peer closed connection without sending complete message body (incomplete chunked read)",
)


@pytest.mark.parametrize("message", _CUT_ERRORS)
def test_midstream_cut_is_classified_transient(message):
    """Both recorded shapes classify as a transport cut."""
    assert is_transient_stream_cut_error(RuntimeError(message))


def test_a_genuine_model_failure_is_not_a_cut():
    """A model refusal is not a transport fault: it must not park a re-run ladder."""
    for message in (
        "HTTP 404: Unknown model 'antigravity/gemini-4-neon-xhigh'",
        "RuntimeError: model reported failure",
        "HTTP 401: invalid api key",
    ):
        assert not is_transient_stream_cut_error(RuntimeError(message))


def test_cut_is_found_through_the_cause_chain():
    """The scheduler wraps raw transport errors, so the cut hides one link down."""
    root = RuntimeError("provider call failed")
    root.__cause__ = RuntimeError("peer closed connection without sending complete message body")
    assert is_transient_stream_cut_error(root)


def test_a_cut_earns_the_bounded_rerun_ladder(tmp_cron_home):
    """A cut pulls next_run_at earlier and spends one ladder rung, like a DNS blip."""
    job = create_job("nightly report", "every 24h")
    job_id = job["id"]

    now = datetime.now(UTC)
    assert mark_job_run(job_id, False, "[WinError 109] The pipe has been ended", model_unreachable=True)
    j = get_job(job_id)
    nxt = datetime.fromisoformat(j["next_run_at"])
    assert timedelta(0) < nxt - now <= timedelta(seconds=ur.RETRY_DELAYS_SECONDS[0] + 120)
    assert j[ur.STATE_KEY]["attempt"] == 1


def test_a_cut_is_flagged_as_model_unreachable_by_the_scheduler(tmp_cron_home):
    """The scheduler's own failure path flags a cut, so the ladder actually engages."""
    job = create_job("nightly report", "every 24h")
    # The scheduler calls flag_transient_retry_failure(job, exc, agent, result); the agent made
    # no completed API call, which is what the flag's zero-API-call guard requires.
    agent = type("A", (), {"session_api_calls": 0})()
    cause = ur.flag_transient_retry_failure(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, None)
    assert cause == ur.MODEL_UNREACHABLE_CAUSE
    assert job["_model_unreachable"] is True


def test_a_run_that_reached_the_model_still_does_not_rerun(tmp_cron_home):
    """A turn that completed an API call is not safe to repeat, cut or not."""
    agent = type("A", (), {"session_api_calls": 1})()
    assert not ur.is_midstream_cut_failure(
        RuntimeError("[WinError 109] The pipe has been ended"), agent, None)


def test_a_cut_after_a_tool_ran_is_not_rerun(tmp_cron_home):
    """A tool that already ran is a side effect; the ladder must not repeat the fire."""
    job = create_job("nightly report", "every 24h")
    agent = type("A", (), {"session_api_calls": 0})()
    result = {"failed": True, "tool_calls_attempted": 1}
    # A cut is transient, but the run is not side-effect free, so the scheduler does not flag it.
    assert is_transient_stream_cut_error(
        RuntimeError("[WinError 109] The pipe has been ended"))
    cause = ur.flag_transient_retry_failure(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, result)
    assert cause is None
    assert not job.get("_model_unreachable")


def test_a_cut_run_document_names_the_shape_and_the_recovery(tmp_cron_home):
    """The run document must read as a diagnosis, not a bare RuntimeError."""
    from cron.scheduler_diagnostics import format_run_error

    doc = format_run_error(RuntimeError("[WinError 109] The pipe has been ended"))
    assert "## Error" in doc
    assert "## Recovery" in doc
    assert "cut mid-flight" in doc
    assert "5/15/30-minute ladder" in doc


def test_a_model_failure_document_keeps_no_recovery_claim(tmp_cron_home):
    """A model refusal is not a cut: the document must not promise a re-run."""
    from cron.scheduler_diagnostics import format_run_error

    doc = format_run_error(RuntimeError("HTTP 404: Unknown model 'antigravity/gemini-4-neon-xhigh'"))
    assert "## Error" in doc
    assert "## Recovery" not in doc
