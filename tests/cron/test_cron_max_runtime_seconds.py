"""A job's own wall-clock budget (``max_runtime_seconds``) is settable and validated.

The field was READ by the scheduler (cron/run_termination.py) but had no way to be SET:
``hermes cron create``/``edit`` could not set it, so a budget was only reachable by hand-editing
jobs.json. A budget nobody can set is a budget nobody sets -- and a job whose budget reads as
"no cap" while the operator believes it is bounded is worse than no budget at all.
"""
import pytest

from cron.jobs import create_job, get_job, update_job


class TestMaxRuntimeSeconds:
    def test_create_stores_the_budget(self, tmp_path):
        job = create_job(prompt="triage", schedule="every 4h", max_runtime_seconds=900)
        assert job["max_runtime_seconds"] == 900

    def test_create_without_a_budget_has_none(self, tmp_path):
        job = create_job(prompt="triage", schedule="every 4h")
        assert job.get("max_runtime_seconds") is None

    def test_update_changes_the_budget(self, tmp_path):
        job = create_job(prompt="triage", schedule="every 4h", max_runtime_seconds=900)
        update_job(job["id"], {"max_runtime_seconds": 1800})
        assert get_job(job["id"])["max_runtime_seconds"] == 1800

    def test_update_clears_the_budget(self, tmp_path):
        job = create_job(prompt="triage", schedule="every 4h", max_runtime_seconds=900)
        update_job(job["id"], {"max_runtime_seconds": None})
        assert get_job(job["id"]).get("max_runtime_seconds") is None

    @pytest.mark.parametrize("bad", [0, -5, "abc", True])
    def test_an_unusable_budget_is_refused_at_the_edge(self, tmp_path, bad):
        """The refusal happens where the operator set it, not silently at run time.

        A 0 or negative budget would read as "no cap" at run time, so the job would stay
        unbounded while the operator believed it was bounded.
        """
        with pytest.raises(ValueError):
            create_job(prompt="triage", schedule="every 4h", max_runtime_seconds=bad)

    def test_the_budget_survives_a_reload_of_the_store(self, tmp_path):
        """The budget lives in the job record, so a reload keeps it."""
        job = create_job(prompt="triage", schedule="every 4h", max_runtime_seconds=900)
        assert get_job(job["id"])["max_runtime_seconds"] == 900
