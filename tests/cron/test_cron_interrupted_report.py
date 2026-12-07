"""An orphaned cron fire must report its partial state, not nothing.

A fire whose gateway is killed mid-run used to settle as an EMPTY result: a 0-byte output
document under the job's output dir and a bare "interrupted" notice. The operator was pointed
at a file with nothing in it, so they could not tell which reviews had already been posted --
and a review posted before the kill looks identical to one never posted.

These tests pin the report: what it says (the calls that came back, the ones still in flight,
the agent's last own words), what it never says (raw tool output), and that it is never empty.
"""

from types import SimpleNamespace

import pytest

from cron import interrupted_report as ir


def _call_row(call_id, name, arguments, *, content=""):
    """An assistant row that issued one tool call."""
    return SimpleNamespace(
        role="assistant", content=content, tool_call_id=None, tool_name=None,
        finish_reason="tool_calls", display_kind=None,
        tool_calls=[{"id": call_id, "call_id": call_id,
                     "function": {"name": name, "arguments": arguments}}])


def _result_row(call_id, name, body):
    """A tool row: the result of the call *call_id*."""
    return SimpleNamespace(
        role="tool", content=body, tool_call_id=call_id, tool_name=name,
        finish_reason=None, display_kind=None, tool_calls=None)


class TestSummarizeTranscript:
    def test_a_call_that_came_back_is_done_and_one_that_did_not_is_in_flight(self):
        rows = [
            _call_row("c1", "terminal", '{"command": "gh pr diff 1153"}'),
            _result_row("c1", "terminal", '{"output": "diff --git a/x b/x"}'),
            _call_row("c2", "terminal", '{"command": "gh pr comment 1154 --body ..."}'),
        ]

        summary = ir.summarize_transcript(rows)

        assert summary["tool_calls"] == 2
        assert [name for name, _ in summary["done"]] == ["terminal"]
        assert [name for name, _ in summary["in_flight"]] == ["terminal"]
        assert "gh pr diff 1153" in summary["done"][0][1]
        assert "gh pr comment 1154" in summary["in_flight"][0][1]

    def test_an_empty_transcript_is_no_work_not_an_error(self):
        summary = ir.summarize_transcript([])

        assert summary["tool_calls"] == 0
        assert summary["done"] == []
        assert summary["in_flight"] == []
        assert summary["last_activity"] == ""

    def test_the_agents_own_last_words_are_kept(self):
        """An assistant row can carry its text AND its tool calls; the text is the progress."""
        rows = [
            _call_row("c1", "terminal", '{"command": "sweep.py"}', content="Sweep complete. 45 open PRs, 3 need review."),
            _result_row("c1", "terminal", "ok"),
        ]

        summary = ir.summarize_transcript(rows)

        assert summary["last_activity"] == "Sweep complete. 45 open PRs, 3 need review."

    def test_the_interruption_notice_is_not_the_agents_own_words(self):
        """The boundary row says the run was interrupted; it is not "what it had got to"."""
        rows = [
            _call_row("c1", "terminal", '{"command": "sweep.py"}'),
            _result_row("c1", "terminal", "ok"),
            SimpleNamespace(role="assistant", content=ir.__doc__ and
                            "An automated delivery was interrupted and was not run again.",
                            tool_call_id=None, tool_name=None, finish_reason=None,
                            display_kind="failed_turn", tool_calls=None),
        ]

        summary = ir.summarize_transcript(rows)

        assert summary["last_activity"] == ""
        assert summary["tool_calls"] == 1

    def test_raw_tool_output_never_reaches_the_report(self):
        """A tool result can hold a diff, a CI log, or a token: it must not be echoed."""
        secret = "ghp_DEADBEEFsecretvalue"
        rows = [
            _call_row("c1", "terminal", '{"command": "cat token.txt"}'),
            _result_row("c1", "terminal", f'{{"output": "{secret}"}}'),
        ]

        summary = ir.summarize_transcript(rows)
        report = ir.partial_state_report(job_name="j", job_id="j", summary=summary)

        assert secret not in report
        assert secret not in " ".join(arguments for _, arguments in summary["done"])

    def test_a_malformed_tool_call_row_does_not_lose_the_call(self):
        rows = [SimpleNamespace(role="assistant", content=None, tool_call_id=None, tool_name=None,
                                finish_reason="tool_calls", display_kind=None,
                                tool_calls=[{"function": {"name": "terminal", "arguments": "{not json"}}])]

        summary = ir.summarize_transcript(rows)

        assert summary["tool_calls"] == 1


class TestPartialStateReport:
    def test_the_report_is_never_empty(self):
        """The whole point: an orphan must not produce a 0-byte file."""
        report = ir.partial_state_report(job_name="aisuite-pr-triage", job_id="575caf8a2f75",
                                         summary=ir.summarize_transcript([]))

        assert report.strip()
        assert len(report) > 100

    def test_the_report_names_what_ran_and_what_to_do(self):
        rows = [
            _call_row("c1", "terminal", '{"command": "gh pr diff 1153"}'),
            _result_row("c1", "terminal", "ok"),
            _call_row("c2", "terminal", '{"command": "gh pr comment 1155 --body hi"}'),
        ]
        summary = ir.summarize_transcript(rows)

        report = ir.partial_state_report(job_name="aisuite-pr-triage", job_id="575caf8a2f75",
                                         summary=summary, session_id="local-abc")

        assert "aisuite-pr-triage" in report
        assert "1153" in report
        assert "1155" in report
        assert "IN FLIGHT" in report
        assert "local-abc" in report
        assert "hermes cron run 575caf8a2f75" in report
        assert "VERIFY" in report

    def test_a_fire_that_died_before_acting_says_so(self):
        report = ir.partial_state_report(job_name="j", job_id="j",
                                         summary=ir.summarize_transcript([]))

        assert "No tool call had completed" in report

    def test_a_very_long_call_list_is_capped_but_the_count_is_kept(self):
        rows = []
        for index in range(40):
            rows.append(_call_row(f"c{index}", "terminal", f'{{"command": "gh pr diff {index}"}}'))
            rows.append(_result_row(f"c{index}", "terminal", "ok"))
        summary = ir.summarize_transcript(rows)

        report = ir.partial_state_report(job_name="j", job_id="j", summary=summary)

        assert summary["tool_calls"] == 40
        assert "Tool calls completed: 40 of 40." in report
        assert "not named" in report
        assert report.count("- completed:") <= ir._MAX_NAMED_CALLS


class TestOrphanedFireNotice:
    def test_the_notice_carries_the_partial_state(self):
        notice = ir.orphaned_fire_notice(
            "aisuite-pr-triage", "575caf8a2f75",
            "CronOrphanedFire: 3 of 3 tool calls completed; last progress: 3 need review (#1153, #1154, #1155).")

        assert notice is not None
        assert "aisuite-pr-triage" in notice
        assert "1153" in notice
        assert "VERIFY" in notice
        assert "hermes cron run 575caf8a2f75" in notice

    def test_any_other_error_is_not_an_orphan(self):
        assert ir.orphaned_fire_notice("j", "j", "RuntimeError: HTTP 500") is None
        assert ir.orphaned_fire_notice("j", "j", "") is None

    def test_the_notice_never_blames_the_model_service(self):
        notice = ir.orphaned_fire_notice("j", "j", "CronOrphanedFire: 1 of 2 tool calls completed.")

        assert "model service" not in notice
        assert "rate limit" not in notice.lower()
