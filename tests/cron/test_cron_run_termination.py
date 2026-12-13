"""Terminal cron conditions must never book a green run.

Two measured defects on the vox ``aisuite-pr-triage`` fire of 2026-12-03 03:48:16 -> 04:20:42 CST:

* a tool-guardrail halt (``identical_cycle_halt``, 5 ``terminal`` calls) ended the turn with the
  interactive stall prompt ("…or send ``continue`` and I'll try a different approach"). That prompt
  is an ordinary assistant row, so the session classifier called the run complete: the fire booked
  ``end_reason="cron_complete"``, ``last_status="ok"``, ``failure_streak=0`` and delivered a
  conversational prompt to ``bot-chat:sage`` as a healthy report.
* the same job declares ``max_runtime_seconds: 900`` and ran 32m26s (2.16x it) — nothing under
  ``cron/`` ever read that field.

These tests pin the detection, the bounded stop, the failure booking and the delivery copy.
"""

import asyncio
import contextlib
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cron import run_termination as rt
from cron.jobs import create_job, get_job, mark_job_run
from cron.scheduler import _run_agent_with_watchdog, _summarize_cron_failure_for_delivery

_HALT_MESSAGE = (
    "I stopped retrying because I kept running terminal 5 times without making progress. The last "
    "result above shows what blocked it. Tell me how you'd like to proceed, or send `continue` and "
    "I'll try a different approach."
)
_HALT_DECISION = {
    "action": "halt",
    "code": "identical_cycle_halt",
    "tool_name": "terminal",
    "count": 5,
    "message": "identical terminal calls are not making progress",
}


def _halt_result() -> dict:
    """The ``run_conversation`` result shape ``turn_finalizer`` builds for a guardrail halt."""
    return {"final_response": _HALT_MESSAGE, "guardrail": dict(_HALT_DECISION)}


def _run_owned_job(job, tmp_path, db=None):
    """Run ``run_job`` through the production owner bridge (gateway.session_cron.execute).

    Mirrors ``tests/cron/test_scheduler.py``'s own harness: the authority carries a
    ``persistence`` handle (the store the cron run opens), and the fake store is the
    ``open_persistence`` seam cron's session-db acquisition goes through.
    """
    from gateway.session_contract import SessionRef
    from gateway.session_cron import current_execution, execute
    from persistence_assembly import profile_scope

    ref = SessionRef("test-profile", "canonical-cron-session")
    admission_id = "cron-owner-admission"
    request_id = "cron-owner-request"
    persistence = SimpleNamespace(
        scope=profile_scope(home=tmp_path),
        serves_same_store=lambda _store: True,
        sessions=getattr(db, "sessions", None),
    )
    authority = SimpleNamespace(
        persistence=persistence,
        sessions={ref.session_id: SimpleNamespace(source=SimpleNamespace(user_id="cron-owner"))},
        pending_results={},
    )
    row = {
        "admission_id": admission_id, "request_id": request_id,
        "principal_id": "cron-owner", "owner_epoch": 1, "generation": 1,
        "payload": {"text": ""},
    }
    policy = SimpleNamespace(request_json=json.dumps({
        "cron_job": job, "extra_prompt": None, "request_id": request_id,
    }))

    async def run():
        previous = current_execution()
        try:
            await execute(authority, ref, row, policy)
        except RuntimeError as exc:
            saved = authority.pending_results.get(admission_id)
            if saved is None:
                raise
            assert str(exc) == saved["result"]["cron_result"][3]
        assert current_execution() is previous
        return tuple(authority.pending_results[admission_id]["result"]["cron_result"])

    return asyncio.run(run())


@contextlib.contextmanager
def _job_patches(tmp_path, run_conversation):
    """The seams ``run_job`` needs: config, provider, session store and the agent class."""
    fake_db = MagicMock()
    fake_db.handle.lineage.tip.side_effect = lambda session_id: session_id
    mock_agent = MagicMock()
    mock_agent.run_conversation.side_effect = run_conversation
    base = [
        patch("cron.scheduler._hermes_home", tmp_path),
        patch("cron.scheduler_delivery._resolve_origin", return_value=None),
        patch("hermes_cli.env_loader.load_hermes_dotenv"),
        patch("hermes_cli.env_loader.reset_secret_source_cache"),
        patch("persistence_assembly.open_persistence", return_value=fake_db.handle),
        patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            return_value={
                "api_key": "test-key",
                "base_url": "https://example.invalid/v1",
                "provider": "openrouter",
                "api_mode": "chat_completions",
            },
        ),
        patch("run_agent.AIAgent", return_value=mock_agent),
    ]
    with contextlib.ExitStack() as stack:
        for cm in base:
            stack.enter_context(cm)
        yield fake_db, mock_agent


def _wait_for(predicate, timeout=5.0):
    """Poll a deferred (worker-thread) finalize; returns whether it happened."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


class TestGuardrailHaltDetection:
    def test_halt_decision_names_the_code_and_the_tool(self):
        error = rt.guardrail_halt_error(_halt_result())

        assert error is not None
        assert error.startswith(rt.GUARDRAIL_HALT_PREFIX)
        assert "identical_cycle_halt" in error
        assert "terminal" in error
        assert "5 calls" in error
        # The interactive prompt itself is never part of the failure evidence.
        assert "send `continue`" not in error

    @pytest.mark.parametrize(
        "result",
        [
            {},
            {"final_response": "all good"},
            {"guardrail": None},
            {"guardrail": "identical_cycle_halt"},
            {"guardrail": {"action": "allow", "code": "allow"}},
            {"guardrail": {"action": "warn", "code": "repeated_call"}},
        ],
    )
    def test_only_a_halting_decision_fails_the_run(self, result):
        assert rt.guardrail_halt_error(result) is None

    def test_raising_stamps_the_session_end_reason_for_the_finalizer(self):
        agent = SimpleNamespace()

        with pytest.raises(rt.CronGuardrailHalt) as excinfo:
            rt.raise_on_guardrail_halt(_halt_result(), agent)

        assert "identical_cycle_halt" in str(excinfo.value)
        assert agent._cron_termination_reason == rt.GUARDRAIL_HALT_END_REASON

    def test_a_healthy_result_raises_nothing(self):
        agent = SimpleNamespace()

        rt.raise_on_guardrail_halt({"final_response": "PR #892 is green"}, agent)

        assert not hasattr(agent, "_cron_termination_reason")


class TestGuardrailHaltBooking:
    def test_run_job_books_the_halt_as_a_failure(self, tmp_path):
        """The card's defect: a halting fire ended as ``cron_complete``/``ok`` with a green delivery."""
        job = {"id": "pr-triage", "name": "aisuite-pr-triage", "prompt": "triage the PRs"}

        with _job_patches(tmp_path, lambda *a, **k: _halt_result()) as (fake_db, _agent):
            success, output, final_response, error = _run_owned_job(job, tmp_path, fake_db)

        assert success is False
        # Nothing from the stall prompt is offered as the run's answer.
        assert final_response == ""
        assert "identical_cycle_halt" in error
        assert "terminal" in error
        assert "Tell me how you'd like to proceed" not in output
        # The session is closed with the halt as its reason, not "cron_complete".
        assert fake_db.handle.sessions.end.call_args[0][1] == rt.GUARDRAIL_HALT_END_REASON

    def test_the_operator_alert_is_a_failure_notice(self, tmp_path):
        job = {"id": "575caf8a2f75", "name": "aisuite-pr-triage", "prompt": "triage"}

        with _job_patches(tmp_path, lambda *a, **k: _halt_result()) as (fake_db, _agent):
            _success, _output, _final, error = _run_owned_job(job, tmp_path, fake_db)

        notice = _summarize_cron_failure_for_delivery(job, error)

        assert "identical_cycle_halt" in notice
        assert "terminal" in notice
        assert "Tell me how you'd like to proceed" not in notice
        # A job-local stall is never re-diagnosed as a provider problem.
        assert "model service" not in notice
        assert "hermes cron run 575caf8a2f75" in notice

    def test_a_healthy_run_still_books_cron_complete(self, tmp_path):
        job = {"id": "healthy", "name": "healthy job", "prompt": "do the thing"}

        with _job_patches(tmp_path, lambda *a, **k: {"final_response": "done"}) as (fake_db, _agent):
            success, _output, final_response, error = _run_owned_job(job, tmp_path, fake_db)

        assert (success, final_response, error) == (True, "done", None)
        assert fake_db.handle.sessions.end.call_args[0][1] == "cron_complete"


class TestRuntimeCapParsing:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [(900, 900.0), (900.5, 900.5), ("120", 120.0)],
    )
    def test_a_positive_budget_is_read(self, raw, expected):
        assert rt.runtime_cap_seconds({"max_runtime_seconds": raw}) == expected

    @pytest.mark.parametrize(
        "job",
        [
            {},
            {"max_runtime_seconds": None},
            {"max_runtime_seconds": 0},
            {"max_runtime_seconds": -5},
            {"max_runtime_seconds": True},
            {"max_runtime_seconds": "not-a-number"},
            {"max_runtime_seconds": float("inf")},
            {"max_runtime_seconds": float("nan")},
        ],
    )
    def test_absent_or_absurd_budgets_are_not_a_cap(self, job):
        assert rt.runtime_cap_seconds(job) is None
        assert rt.runtime_cap(job) is None


class TestRuntimeCapClock:
    def test_expiry_and_wait_timeout_follow_the_deadline(self, monkeypatch):
        now = {"t": 100.0}
        monkeypatch.setattr(rt, "_now", lambda: now["t"])
        cap = rt.RuntimeCap(900)

        assert cap.deadline == 1000.0
        assert not cap.expired()
        # A whole poll interval must never overshoot the budget.
        assert cap.wait_timeout(5.0) == 5.0
        now["t"] = 999.0
        assert cap.wait_timeout(5.0) == pytest.approx(1.0)
        now["t"] = 1000.0
        assert cap.expired()
        assert cap.wait_timeout(5.0) == 0.05
        assert cap.elapsed == pytest.approx(900.0)

    def test_a_run_that_finished_before_the_deadline_is_not_expired(self, monkeypatch):
        now = {"t": 100.0}
        monkeypatch.setattr(rt, "_now", lambda: now["t"])
        cap = rt.RuntimeCap(900)
        finished = SimpleNamespace(done=lambda: True)
        now["t"] = 1001.0
        agent = SimpleNamespace()

        assert not cap.expired(finished)
        cap.raise_if_expired(agent, "pr triage", finished)  # must not raise

        assert not hasattr(agent, "_cron_termination_reason")

    def test_expiry_interrupts_the_agent_and_names_the_budget(self, monkeypatch):
        now = {"t": 100.0}
        monkeypatch.setattr(rt, "_now", lambda: now["t"])
        cap = rt.RuntimeCap(900)
        interrupted = []
        agent = SimpleNamespace(
            interrupt=lambda message=None, **kw: interrupted.append(message),
            get_activity_summary=lambda: {"last_activity_desc": "terminal: sweep.py"},
        )
        now["t"] = 2046.0  # 1946s into a 900s budget: the live fire ran 32m26s

        with pytest.raises(rt.CronRuntimeCapExceeded) as excinfo:
            cap.raise_if_expired(agent, "aisuite-pr-triage")

        error = str(excinfo.value)
        assert "900s max_runtime_seconds" in error
        assert "1946s" in error
        assert "terminal: sweep.py" in error
        assert interrupted, "the still-running turn must be hard-interrupted, not just abandoned"
        assert agent._cron_termination_reason == rt.RUNTIME_CAP_END_REASON


class TestRuntimeCapStopsTheRun:
    def test_the_watchdog_returns_at_the_cap_instead_of_waiting_for_the_agent(self):
        release = threading.Event()
        interrupted = []

        class Agent:
            def run_conversation(self, prompt, **_kwargs):
                release.wait(10)  # a run that would outlive the test, and the job's budget
                return {"final_response": "too late"}

            def interrupt(self, message=None, **_kwargs):
                interrupted.append(message)
                release.set()

            def get_activity_summary(self):
                return {"last_activity_desc": "terminal: sweep.py"}

        job = {"id": "pr-triage", "max_runtime_seconds": 0.2}
        started = time.monotonic()
        try:
            with pytest.raises(rt.CronRuntimeCapExceeded) as excinfo:
                _run_agent_with_watchdog(
                    Agent(), "triage", job, "pr-triage", "aisuite-pr-triage", "task", None)
        finally:
            release.set()
        elapsed = time.monotonic() - started

        assert elapsed < 3.0, f"cap did not bound the wait (took {elapsed:.1f}s for a 0.2s budget)"
        assert "max_runtime_seconds" in str(excinfo.value)
        assert interrupted, "the abandoned worker must be told to stop"

    def test_run_job_books_the_cap_as_a_failure(self, tmp_path):
        job = {
            "id": "pr-triage", "name": "aisuite-pr-triage", "prompt": "triage",
            "max_runtime_seconds": 0.2,
        }
        release = threading.Event()

        def slow(*_args, **_kwargs):
            release.wait(10)
            return {"final_response": "finished far too late"}

        try:
            with _job_patches(tmp_path, slow) as (fake_db, agent):
                started = time.monotonic()
                success, _output, final_response, error = _run_owned_job(job, tmp_path, fake_db)
                elapsed = time.monotonic() - started
                # The agent is still unwinding in a worker thread, so the session is finalized by
                # that worker's done-callback (deferred teardown): wait for it, don't assume.
                agent.interrupt.side_effect = lambda *_a, **_k: release.set()
                _wait_for(lambda: fake_db.handle.sessions.end.called)
        finally:
            release.set()

        assert success is False
        assert final_response == ""
        assert "max_runtime_seconds" in error
        assert elapsed < 5.0
        assert _wait_for(lambda: fake_db.handle.sessions.end.called)
        assert fake_db.handle.sessions.end.call_args[0][1] == rt.RUNTIME_CAP_END_REASON

    def test_the_cap_notice_does_not_blame_the_provider(self):
        job = {"id": "575caf8a2f75", "name": "aisuite-pr-triage"}
        error = (
            "CronRuntimeCapExceeded: runtime cap exceeded: the run passed its 900s "
            "max_runtime_seconds limit (ran 1946s) and was stopped — last activity: terminal"
        )

        notice = _summarize_cron_failure_for_delivery(job, error)

        assert "900s max_runtime_seconds" in notice
        assert "hermes cron runs 575caf8a2f75" in notice
        assert "model service" not in notice
        assert "rate limit" not in notice.lower()


class TestFailureBooking:
    @pytest.fixture()
    def tmp_cron_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
        monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
        monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
        return tmp_path

    def test_a_guardrail_halt_flips_last_status_and_bumps_the_streak(self, tmp_cron_dir):
        job = create_job(prompt="triage", schedule="every 4h")
        with pytest.raises(rt.CronGuardrailHalt) as excinfo:
            rt.raise_on_guardrail_halt(_halt_result(), None)
        # The exact shape run_job's failure path books.
        error = f"{type(excinfo.value).__name__}: {excinfo.value}"

        assert mark_job_run(job["id"], False, error) is True

        record = get_job(job["id"])
        assert record["last_status"] == "error"
        assert record["failure_streak"] == 1
        assert "identical_cycle_halt" in record["last_error"]
        assert "terminal" in record["last_error"]
        assert record["last_failure"]["detail"] == error

    def test_a_wall_clock_cap_flips_last_status_and_bumps_the_streak(self, tmp_cron_dir, monkeypatch):
        now = {"t": 100.0}
        monkeypatch.setattr(rt, "_now", lambda: now["t"])
        cap = rt.RuntimeCap(900)
        agent = SimpleNamespace(
            interrupt=lambda message=None, **kw: None,
            get_activity_summary=lambda: {"last_activity_desc": "terminal"},
        )
        now["t"] = 1000.1
        with pytest.raises(rt.CronRuntimeCapExceeded) as excinfo:
            cap.raise_if_expired(agent, "aisuite-pr-triage")
        error = f"{type(excinfo.value).__name__}: {excinfo.value}"

        job = create_job(prompt="triage", schedule="every 4h")
        assert mark_job_run(job["id"], False, error) is True

        record = get_job(job["id"])
        assert record["last_status"] == "error"
        assert record["failure_streak"] == 1
        assert "max_runtime_seconds" in record["last_error"]

    def test_other_failures_are_not_claimed_by_the_terminal_copy(self):
        notice = _summarize_cron_failure_for_delivery(
            {"id": "j", "name": "n"}, "RuntimeError: Model output entered a repetition loop")

        assert "tool guardrail" not in notice
        assert "max_runtime_seconds" not in notice
