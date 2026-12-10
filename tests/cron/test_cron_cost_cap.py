"""A cron job's own COST budget: what one run may SPEND, and the ledger that prices it.

Measured on the vox ``aisuite-pr-triage`` lane (cron ``575caf8a2f75``; the ledger at
``profiles/vox/cron/usage_audit.jsonl``): 92 fires with usage data billed 448,542,515 prompt
tokens - median 2,043,787, max 47,989,722. Two fires 79 and 96 minutes long billed 39,590,888
and 14,463,325, so the wall clock does not predict the cost and ``max_runtime_seconds`` cannot
stand in for a cost control.

And the most expensive failure mode was UNMEASURED: 28 of the lane's 120 records carry null
token fields, and the fire the wall-clock cap killed is one of them. The run that spent the most
cost nothing in the only ledger we have.

These tests pin three things: the budget is READ and ENFORCED, a stopped fire is PRICED, and the
two limits (the wall clock and the cost budget) stay distinguishable in the ledger.
"""

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cron import run_termination as rt
from cron.jobs import create_job, get_job, update_job
from cron.scheduler import _run_agent_with_watchdog, _summarize_cron_failure_for_delivery
from tests.cron.test_cron_run_termination import _job_patches, _run_owned_job, _wait_for


def _ledger_rows(tmp_path) -> list[dict]:
    """The usage ledger rows written under this test's Hermes home."""
    path = tmp_path / "cron" / "usage_audit.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def _stored(job_id) -> dict:
    """The stored job record, asserted present."""
    record = get_job(job_id)
    assert record is not None
    return record


def _spending_agent(prompt_tokens: int, turns: int = 3):
    """An agent that reports the spend the provider has billed so far."""
    return SimpleNamespace(
        session_prompt_tokens=prompt_tokens,
        session_completion_tokens=1_234,
        session_total_tokens=prompt_tokens + 1_234,
        iteration_budget=SimpleNamespace(used=turns),
        interrupt=lambda message=None, **kw: None,
        get_activity_summary=lambda: {"last_activity_desc": "terminal: sweep.py"},
    )


class TestCostCapParsing:
    def test_a_positive_token_budget_is_read(self):
        cap = rt.cost_cap({"max_prompt_tokens": 20_000_000})

        assert cap is not None
        assert cap.max_prompt_tokens == 20_000_000
        assert cap.max_turns is None

    def test_a_positive_turn_budget_is_read(self):
        cap = rt.cost_cap({"max_turns": 120})

        assert cap is not None
        assert cap.max_turns == 120
        assert cap.max_prompt_tokens is None

    @pytest.mark.parametrize(
        "job",
        [
            {},
            {"max_prompt_tokens": None},
            {"max_prompt_tokens": 0},
            {"max_prompt_tokens": -5},
            {"max_prompt_tokens": True},
            {"max_prompt_tokens": "not-a-number"},
            {"max_prompt_tokens": 1.5},
            {"max_prompt_tokens": float("inf")},
            {"max_turns": None},
            {"max_turns": 0},
            {"max_turns": -1},
            {"max_turns": True},
        ],
    )
    def test_absent_or_absurd_budgets_are_not_a_budget(self, job):
        # A hand-edited job file must not be able to make every fire fail instantly (0) or
        # to disable the bound by accident.
        assert rt.cost_cap(job) is None


class TestCostCapEnforcement:
    def test_the_budget_is_read_from_the_agent(self):
        cap = rt.CostCap(max_prompt_tokens=20_000_000)
        agent = _spending_agent(24_135_882)

        assert cap.used_prompt_tokens(agent) == 24_135_882
        assert cap.exceeded(agent)

    def test_a_run_under_the_budget_is_not_exceeded(self):
        cap = rt.CostCap(max_prompt_tokens=20_000_000)

        assert not cap.exceeded(_spending_agent(19_999_999))

    def test_the_turn_budget_is_read_from_the_agent(self):
        cap = rt.CostCap(max_turns=40)
        agent = _spending_agent(10, turns=41)

        assert cap.used_turns(agent) == 41
        assert cap.exceeded(agent)

    def test_a_finished_run_is_never_exceeded(self):
        # A run that produced its result is not failed by a budget it crossed afterwards.
        finished = SimpleNamespace(done=lambda: True)

        assert not rt.CostCap(max_prompt_tokens=1).exceeded(_spending_agent(99_999), finished)

    def test_an_agent_without_the_counters_never_trips(self):
        # A counter the agent does not carry is "not reported", never "spent nothing" and
        # never a reason to kill the run.
        assert not rt.CostCap(max_prompt_tokens=1).exceeded(SimpleNamespace())

    def test_the_failure_names_the_budget_that_was_passed(self):
        agent = _spending_agent(24_135_882)

        with pytest.raises(rt.CronCostCapExceeded) as excinfo:
            rt.CostCap(max_prompt_tokens=20_000_000).raise_if_exceeded(agent, "aisuite-pr-triage")

        error = str(excinfo.value)
        assert error.startswith(rt.COST_CAP_PREFIX)
        assert "20,000,000" in error
        assert "24,135,882" in error
        assert "max_prompt_tokens" in error
        assert "terminal: sweep.py" in error
        assert agent._cron_termination_reason == rt.COST_CAP_END_REASON

    def test_the_failure_carries_the_tokens_the_fire_had_spent(self):
        agent = _spending_agent(24_135_882)

        with pytest.raises(rt.CronCostCapExceeded) as excinfo:
            rt.CostCap(max_prompt_tokens=20_000_000).raise_if_exceeded(agent, "aisuite-pr-triage")

        assert excinfo.value.usage["prompt_tokens"] == 24_135_882
        assert excinfo.value.usage["total_tokens"] == 24_137_116


class TestCostCapStopsTheRun:
    def test_the_watchdog_returns_at_the_cost_cap_instead_of_waiting_for_the_agent(self, monkeypatch):
        monkeypatch.setattr("cron.scheduler._CRON_POLL_INTERVAL", 0.05)
        release = threading.Event()
        interrupted = []

        class Agent:
            session_prompt_tokens = 5_000_000
            iteration_budget = SimpleNamespace(used=3)

            def run_conversation(self, prompt, **_kwargs):
                release.wait(10)  # a run that would outlive the test, and the job's budget
                return {"final_response": "too late"}

            def interrupt(self, message=None, **_kwargs):
                interrupted.append(message)
                release.set()

            def get_activity_summary(self):
                return {"last_activity_desc": "terminal: sweep.py"}

        job = {"id": "pr-triage", "max_prompt_tokens": 1_000_000}
        started = time.monotonic()
        try:
            with pytest.raises(rt.CronCostCapExceeded) as excinfo:
                _run_agent_with_watchdog(
                    Agent(), "triage", job, "pr-triage", "aisuite-pr-triage", "task", None)
        finally:
            release.set()
        elapsed = time.monotonic() - started

        assert elapsed < 3.0, f"the budget did not bound the wait (took {elapsed:.1f}s)"
        assert rt.COST_CAP_PREFIX in str(excinfo.value)
        assert interrupted, "the still-running turn must be hard-interrupted, not just abandoned"

    def test_the_turn_budget_stops_the_run_too(self, monkeypatch):
        monkeypatch.setattr("cron.scheduler._CRON_POLL_INTERVAL", 0.05)
        release = threading.Event()

        class Agent:
            session_prompt_tokens = 10
            iteration_budget = SimpleNamespace(used=99)

            def run_conversation(self, prompt, **_kwargs):
                release.wait(10)
                return {"final_response": "too late"}

            def interrupt(self, message=None, **_kwargs):
                release.set()

            def get_activity_summary(self):
                return {"last_activity_desc": "terminal: sweep.py"}

        job = {"id": "pr-triage", "max_turns": 40}
        try:
            with pytest.raises(rt.CronCostCapExceeded) as excinfo:
                _run_agent_with_watchdog(
                    Agent(), "triage", job, "pr-triage", "aisuite-pr-triage", "task", None)
        finally:
            release.set()

        assert "max_turns" in str(excinfo.value)
        assert "99" in str(excinfo.value)


class TestTheTwoLimitsStayApart:
    def test_the_cost_cap_notice_does_not_blame_the_provider(self):
        job = {"id": "575caf8a2f75", "name": "aisuite-pr-triage"}
        error = (
            "CronCostCapExceeded: cost cap exceeded: the run passed its 20,000,000 "
            "prompt-token max_prompt_tokens budget (used 24,135,882) and was stopped "
            "— last activity: terminal"
        )

        notice = _summarize_cron_failure_for_delivery(job, error)

        assert "20,000,000" in notice
        assert "hermes cron runs 575caf8a2f75" in notice
        assert "model service" not in notice
        assert "rate limit" not in notice.lower()

    def test_the_cost_cap_and_the_wall_clock_are_not_confused(self):
        job = {"id": "j", "name": "n"}
        cost_error = (
            "CronCostCapExceeded: cost cap exceeded: the run passed its 20,000,000 "
            "prompt-token max_prompt_tokens budget (used 24,135,882) and was stopped"
        )
        clock_error = (
            "CronRuntimeCapExceeded: runtime cap exceeded: the run passed its 900s "
            "max_runtime_seconds limit (ran 1946s) and was stopped"
        )

        cost_notice = _summarize_cron_failure_for_delivery(job, cost_error)
        clock_notice = _summarize_cron_failure_for_delivery(job, clock_error)

        assert "max_prompt_tokens" in cost_notice
        assert "max_runtime_seconds" not in cost_notice
        assert "max_runtime_seconds" in clock_notice
        assert "max_prompt_tokens" not in clock_notice


class TestStoppedFireIsPriced:
    def _run_capped_fire(self, tmp_path, job, prompt_tokens):
        """Fire a job whose agent reports *prompt_tokens* and let a bound stop it."""
        release = threading.Event()

        def slow(*_args, **_kwargs):
            release.wait(10)
            return {"final_response": "finished far too late"}

        try:
            with _job_patches(tmp_path, slow) as (fake_db, agent):
                agent.session_prompt_tokens = prompt_tokens
                agent.session_completion_tokens = 12_345
                agent.session_total_tokens = prompt_tokens + 12_345
                success, _output, final_response, error = _run_owned_job(job, tmp_path, fake_db)
                agent.interrupt.side_effect = lambda *_a, **_k: release.set()
                _wait_for(lambda: fake_db.handle.sessions.end.called)
        finally:
            release.set()
        return success, final_response, error

    def test_a_cap_killed_fire_is_priced_in_the_ledger(self, tmp_path, monkeypatch):
        monkeypatch.setattr("cron.scheduler._CRON_POLL_INTERVAL", 0.05)
        job = {
            "id": "pr-triage", "name": "aisuite-pr-triage", "prompt": "triage",
            "max_prompt_tokens": 1_000_000,
        }

        success, final_response, error = self._run_capped_fire(tmp_path, job, 7_654_321)

        assert success is False
        assert final_response == ""
        assert rt.COST_CAP_PREFIX in error
        rows = _ledger_rows(tmp_path)
        assert rows, "a stopped fire must still leave a ledger row"
        row = rows[-1]
        # The card's defect: the fire that ran to its bound cost nothing in the only ledger
        # we have. A stopped fire is priced with the tokens it had spent.
        assert row["prompt_tokens"] == 7_654_321
        assert row["completion_tokens"] == 12_345
        assert row["total_tokens"] == 7_666_666
        assert row["stop_reason"] == "cost_cap"

    def test_the_wall_clock_kill_is_priced_too(self, tmp_path, monkeypatch):
        monkeypatch.setattr("cron.scheduler._CRON_POLL_INTERVAL", 0.05)
        job = {
            "id": "pr-triage", "name": "aisuite-pr-triage", "prompt": "triage",
            "max_runtime_seconds": 0.2,
        }

        success, _final_response, error = self._run_capped_fire(tmp_path, job, 4_321_000)

        assert success is False
        assert "max_runtime_seconds" in error
        rows = _ledger_rows(tmp_path)
        row = rows[-1]
        assert row["prompt_tokens"] == 4_321_000
        assert row["stop_reason"] == "runtime_cap"

    def test_the_two_limits_are_distinguishable_in_the_ledger(self, tmp_path, monkeypatch):
        """The card's second leg: the same fire, with and without the cost budget."""
        monkeypatch.setattr("cron.scheduler._CRON_POLL_INTERVAL", 0.05)
        cost_job = {
            "id": "pr-triage", "name": "aisuite-pr-triage", "prompt": "triage",
            "max_prompt_tokens": 1_000_000,
        }
        clock_job = {
            "id": "pr-triage", "name": "aisuite-pr-triage", "prompt": "triage",
            "max_runtime_seconds": 0.2,
        }

        self._run_capped_fire(tmp_path, cost_job, 7_654_321)
        self._run_capped_fire(tmp_path, clock_job, 7_654_321)

        rows = _ledger_rows(tmp_path)
        assert len(rows) == 2
        cost_row, clock_row = rows
        assert cost_row["stop_reason"] == "cost_cap"
        assert clock_row["stop_reason"] == "runtime_cap"
        # Both fires spent the same; only the BOUND that stopped them differs.
        assert cost_row["prompt_tokens"] == clock_row["prompt_tokens"] == 7_654_321
        assert rt.COST_CAP_PREFIX in cost_row["error"]
        assert rt.RUNTIME_CAP_PREFIX in clock_row["error"]

    def test_a_healthy_fire_still_records_its_usage(self, tmp_path):
        job = {"id": "pr-triage", "name": "aisuite-pr-triage", "prompt": "triage"}

        with _job_patches(tmp_path, lambda *a, **k: {"final_response": "done"}) as (fake_db, agent):
            agent.session_prompt_tokens = 1_234_567
            success, _output, _final, _error = _run_owned_job(job, tmp_path, fake_db)

        assert success is True
        row = _ledger_rows(tmp_path)[-1]
        assert row["prompt_tokens"] == 1_234_567
        assert row["stop_reason"] is None


class TestTheBudgetIsSettable:
    @pytest.fixture()
    def tmp_cron_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
        monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
        monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
        return tmp_path

    def test_create_persists_the_budget(self, tmp_cron_dir):
        job = create_job(
            prompt="triage", schedule="every 4h",
            max_prompt_tokens=20_000_000, max_turns=120)

        assert job["max_prompt_tokens"] == 20_000_000
        assert job["max_turns"] == 120
        assert _stored(job["id"])["max_prompt_tokens"] == 20_000_000

    @pytest.mark.parametrize("bad", [0, -5, True, "not-a-number"])
    def test_an_unusable_budget_is_refused_where_it_is_set(self, tmp_cron_dir, bad):
        with pytest.raises(ValueError):
            create_job(prompt="triage", schedule="every 4h", max_prompt_tokens=bad)
        with pytest.raises(ValueError):
            create_job(prompt="triage", schedule="every 4h", max_turns=bad)

    def test_the_budget_can_be_changed_and_cleared(self, tmp_cron_dir):
        job = create_job(prompt="triage", schedule="every 4h", max_prompt_tokens=20_000_000)

        update_job(job["id"], {"max_prompt_tokens": 5_000_000})
        assert _stored(job["id"])["max_prompt_tokens"] == 5_000_000

        update_job(job["id"], {"max_prompt_tokens": ""})
        assert _stored(job["id"]).get("max_prompt_tokens") is None

    def test_a_job_without_a_budget_has_no_cap(self, tmp_cron_dir):
        job = create_job(prompt="triage", schedule="every 4h")

        assert "max_prompt_tokens" not in job
        assert rt.cost_cap(job) is None
