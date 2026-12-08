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

    doc = format_run_error(
        RuntimeError("[WinError 109] The pipe has been ended"),
        {"model_calls": 0, "tool_calls": 0, "side_effect_free": True,
         "retry_scheduled": True, "fallback_route": None},
    )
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


# ── the document must report the decision, not the error text ──────────────
# These four sage lanes run 200-380 messages over 100-200 tool calls, so a cut
# lands LATE in the turn. There the run is not side-effect free, the ladder
# declines to repeat it, and a document that still promises "no model call
# completed, no tool ran" and "scheduled to re-fire" is a lie the operator reads
# as "a recovery is coming".

def test_a_late_cut_document_does_not_promise_a_refire(tmp_cron_home):
    """A cut after the turn reached the model: no re-fire is promised."""
    from cron.scheduler_diagnostics import format_run_error

    doc = format_run_error(
        RuntimeError("[WinError 109] The pipe has been ended"),
        {"model_calls": 3, "tool_calls": 2, "side_effect_free": False,
         "retry_scheduled": False, "fallback_route": None},
    )
    assert "## Recovery" in doc
    assert "NOT re-fired" in doc
    assert "5/15/30-minute ladder" not in doc
    assert "no model call completed" not in doc
    assert "no tool ran" not in doc
    # The document says what actually happened, so the operator can see why.
    assert "3 model call(s)" in doc
    assert "2 tool call(s)" in doc


def test_a_late_cut_document_names_the_fallback_route(tmp_cron_home):
    """The route that was cut is named: the fallback was tried and it failed too."""
    from cron.scheduler_diagnostics import format_run_error

    doc = format_run_error(
        RuntimeError("peer closed connection without sending complete message body"),
        {"model_calls": 12, "tool_calls": 5, "side_effect_free": False,
         "retry_scheduled": False,
         "fallback_route": {"provider": "antigravity", "model": "antigravity/gemini-4-neon-medium"}},
    )
    assert "antigravity/gemini-4-neon-medium" in doc
    assert "antigravity" in doc


def test_a_cut_without_a_decision_names_only_the_shape(tmp_cron_home):
    """No decision handed in (an older caller): name the shape, promise nothing."""
    from cron.scheduler_diagnostics import format_run_error

    doc = format_run_error(RuntimeError("[WinError 109] The pipe has been ended"))
    assert "## Recovery" in doc
    assert "cut mid-flight" in doc
    assert "5/15/30-minute ladder" not in doc
    assert "no model call completed" not in doc


def test_the_recovery_state_reflects_the_ladder_decision(tmp_cron_home):
    """``stream_cut_recovery_state`` reports the decision the scheduler made."""
    from cron import unreachable_retry as ur

    job = create_job("nightly report", "every 24h")
    agent = type("A", (), {"session_api_calls": 0})()
    cause = ur.flag_transient_retry_failure(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, None)
    assert cause == ur.MODEL_UNREACHABLE_CAUSE
    state = ur.stream_cut_recovery_state(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, None, cause)
    assert state is not None
    assert state["side_effect_free"] is True
    assert state["retry_scheduled"] is True
    assert state["model_calls"] == 0
    assert state["tool_calls"] == 0


def test_the_recovery_state_reflects_a_refused_ladder(tmp_cron_home):
    """A cut after a tool ran: the state says the ladder declined."""
    from cron import unreachable_retry as ur

    job = create_job("nightly report", "every 24h")
    agent = type("A", (), {"session_api_calls": 3})()
    result = {"failed": True, "tool_calls_attempted": 2}
    cause = ur.flag_transient_retry_failure(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, result)
    assert cause is None
    state = ur.stream_cut_recovery_state(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, result, cause)
    assert state is not None
    assert state["side_effect_free"] is False
    assert state["retry_scheduled"] is False
    assert state["model_calls"] == 3
    assert state["tool_calls"] == 2


# ── the decline reason must be the REAL one ───────────────────────────────
# "Not re-fired" is a status; the operator needs the WHY. The old document always
# said "a repeat could double a tool's side effect" — which is false on at least
# three of the four decline causes (ladder exhausted, manual fire, repeat budget
# spent), and those three are runs that executed NO tool at all.


def test_the_decline_reason_is_side_effects_when_a_tool_ran(tmp_cron_home):
    """A cut after a tool ran: the reason is the side effect, and it is named."""
    from cron import unreachable_retry as ur

    job = create_job("nightly report", "every 24h")
    agent = type("A", (), {"session_api_calls": 3})()
    result = {"failed": True, "tool_calls_attempted": 2}
    cause = ur.flag_transient_retry_failure(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, result)
    assert cause is None
    state = ur.stream_cut_recovery_state(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, result, cause)
    assert state is not None
    assert state["decline_reason"] == ur.DECLINE_SIDE_EFFECTS


def test_the_decline_reason_is_the_ladder_exhausted(tmp_cron_home):
    """A pristine cut whose ladder is spent: NOT a side-effect story."""
    from cron import unreachable_retry as ur

    job = create_job("nightly report", "every 24h")
    # Burn all three rungs, as a provider that keeps cutting does.
    job[ur.STATE_KEY] = {"attempt": len(ur.RETRY_DELAYS_SECONDS), "at": None,
                         "expr": None, "cause": ur.MODEL_UNREACHABLE_CAUSE}
    agent = type("A", (), {"session_api_calls": 0})()
    cause = ur.flag_transient_retry_failure(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, None)
    assert cause == ur.MODEL_UNREACHABLE_CAUSE
    state = ur.stream_cut_recovery_state(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, None, cause)
    assert state is not None
    assert state["side_effect_free"] is True
    assert state["retry_scheduled"] is False
    assert state["decline_reason"] == ur.DECLINE_LADDER_EXHAUSTED


def test_the_decline_reason_is_a_manual_fire(tmp_cron_home):
    """A run-now is not repeated by the ladder: say so."""
    from cron import unreachable_retry as ur

    job = create_job("nightly report", "every 24h")
    job["fire_claim"] = {"extra_slot": "2026-12-08T00:00:00+00:00"}
    agent = type("A", (), {"session_api_calls": 0})()
    cause = ur.flag_transient_retry_failure(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, None)
    assert cause is None
    state = ur.stream_cut_recovery_state(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, None, cause)
    assert state is not None
    assert state["side_effect_free"] is True
    assert state["decline_reason"] == ur.DECLINE_MANUAL_FIRE


def test_the_decline_reason_is_the_repeat_budget(tmp_cron_home):
    """A job that has run its last allowed time is not re-fired."""
    from cron import unreachable_retry as ur

    job = create_job("nightly report", "every 24h", repeat=1)
    job["repeat"] = {"times": 1, "completed": 1}
    agent = type("A", (), {"session_api_calls": 0})()
    cause = ur.flag_transient_retry_failure(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, None)
    assert cause == ur.MODEL_UNREACHABLE_CAUSE
    state = ur.stream_cut_recovery_state(
        job, RuntimeError("[WinError 109] The pipe has been ended"), agent, None, cause)
    assert state is not None
    assert state["retry_scheduled"] is False
    assert state["decline_reason"] == ur.DECLINE_REPEAT_BUDGET


def test_a_pristine_declined_cut_never_claims_a_side_effect(tmp_cron_home):
    """The regression this card exists for: no tool ran, so no side effect story."""
    from cron.scheduler_diagnostics import format_run_error

    doc = format_run_error(
        RuntimeError("[WinError 109] The pipe has been ended"),
        {"model_calls": 0, "tool_calls": 0, "side_effect_free": True,
         "retry_scheduled": False, "decline_reason": "ladder_exhausted",
         "fallback_route": None},
    )
    assert "NOT re-fired" in doc
    assert "ladder was already exhausted" in doc
    assert "side effect" not in doc
    assert "double" not in doc
    # And it must not claim a mid-turn cut: nothing ran mid-turn.
    assert "mid-turn" not in doc


def test_a_manual_fire_decline_says_manual(tmp_cron_home):
    """The operator is told the run was a run-now, not that a tool might repeat."""
    from cron.scheduler_diagnostics import format_run_error

    doc = format_run_error(
        RuntimeError("[WinError 109] The pipe has been ended"),
        {"model_calls": 0, "tool_calls": 0, "side_effect_free": True,
         "retry_scheduled": False, "decline_reason": "manual_fire",
         "fallback_route": None},
    )
    assert "manual run-now" in doc
    assert "side effect" not in doc


def test_a_repeat_budget_decline_says_repeat_budget(tmp_cron_home):
    """The third distinct decline reason gets its own sentence."""
    from cron.scheduler_diagnostics import format_run_error

    doc = format_run_error(
        RuntimeError("[WinError 109] The pipe has been ended"),
        {"model_calls": 0, "tool_calls": 0, "side_effect_free": True,
         "retry_scheduled": False, "decline_reason": "repeat_budget",
         "fallback_route": None},
    )
    assert "repeat budget" in doc
    assert "side effect" not in doc


def test_a_side_effect_decline_still_names_the_side_effect(tmp_cron_home):
    """The one decline where a side effect IS real still says so."""
    from cron.scheduler_diagnostics import format_run_error

    doc = format_run_error(
        RuntimeError("[WinError 109] The pipe has been ended"),
        {"model_calls": 3, "tool_calls": 2, "side_effect_free": False,
         "retry_scheduled": False, "decline_reason": "side_effects",
         "fallback_route": None},
    )
    assert "mid-turn" in doc
    assert "3 model call(s)" in doc
    assert "2 tool call(s)" in doc
    assert "NOT re-fired" in doc


def test_an_unknown_decline_reason_still_names_no_re_fire(tmp_cron_home):
    """An unrecognised reason degrades to "the scheduler declined it"."""
    from cron.scheduler_diagnostics import format_run_error

    doc = format_run_error(
        RuntimeError("[WinError 109] The pipe has been ended"),
        {"model_calls": 0, "tool_calls": 0, "side_effect_free": True,
         "retry_scheduled": False, "decline_reason": "something-new",
         "fallback_route": None},
    )
    assert "NOT re-fired" in doc
    assert "the scheduler declined it" in doc
    assert "side effect" not in doc


def test_a_retry_that_claims_a_side_effect_free_run_is_not_told_otherwise(tmp_cron_home):
    """A recovery dict that contradicts itself must not produce a false claim."""
    from cron.scheduler_diagnostics import format_run_error

    # retry_scheduled=True but the run made progress: the document must not claim
    # "no model call completed, no tool ran".
    doc = format_run_error(
        RuntimeError("[WinError 109] The pipe has been ended"),
        {"model_calls": 3, "tool_calls": 1, "side_effect_free": False,
         "retry_scheduled": True, "decline_reason": None, "fallback_route": None},
    )
    assert "no model call completed" not in doc
    assert "no tool ran" not in doc


def test_an_old_caller_without_the_flag_still_gets_a_truthful_note(tmp_cron_home):
    """No side_effect_free key: the counts decide, so no phantom tool is claimed."""
    from cron.scheduler_diagnostics import format_run_error

    doc = format_run_error(
        RuntimeError("[WinError 109] The pipe has been ended"),
        {"model_calls": 0, "tool_calls": 0, "retry_scheduled": False,
         "decline_reason": "ladder_exhausted", "fallback_route": None},
    )
    assert "NOT re-fired" in doc
    assert "side effect" not in doc
    assert "mid-turn" not in doc


def test_the_recovery_state_is_none_for_a_non_cut(tmp_cron_home):
    """A model refusal is not a cut: no recovery state at all."""
    from cron import unreachable_retry as ur

    job = create_job("nightly report", "every 24h")
    agent = type("A", (), {"session_api_calls": 0})()
    state = ur.stream_cut_recovery_state(
        job, RuntimeError("HTTP 401: invalid api key"), agent, None, None)
    assert state is None
