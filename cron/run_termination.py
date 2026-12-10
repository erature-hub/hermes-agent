"""Terminal conditions that must book a cron run as FAILED, never as a healthy reply.

Three ways a run can stop without the job being done reach the operator as a green run without this
module:

* **Tool-guardrail halt.** ``run_agent`` ends the turn with an interactive stall prompt ("Tell me
  how you'd like to proceed, or send `continue` and I'll try a different approach") and stashes the
  decision in ``result["guardrail"]``. That prompt is an ordinary ``assistant`` row, so the session
  classifier saw "complete": the fire booked ``cron_complete`` / ``last_status="ok"``, reset
  ``failure_streak`` and delivered a conversational prompt to an unattended chat as a green report.
* **Per-job wall clock.** ``job["max_runtime_seconds"]`` was read nowhere in ``cron/``, so a job
  declared with a 900s budget could hold the pipeline for hours.
* **Per-job cost budget.** The wall clock bounds how long a fire may hold the pipeline; it says
  nothing about what the fire SPENT. Measured on the ``aisuite-pr-triage`` lane: 92 fires billed
  448,542,515 prompt tokens, and two fires 79 and 96 minutes long billed 39,590,888 and 14,463,325
  - the clock does not predict the cost. ``job["max_prompt_tokens"]`` (and ``job["max_turns"]``) are
  the OTHER limit: what one run may spend, in the unit the usage ledger already records.

This module owns detection, the failure text (which carries the guardrail code and tool name into
``last_error``), the delivery copy, and the session end reason for all of them. ``cron/scheduler.py``
calls into it at the four seams that already exist: the agent wait loop, the ``run_job`` result seam,
``_finalize_cron_session``, and ``_summarize_cron_failure_for_delivery``.

Scope: the wall-clock cap is enforced around the AGENT turn (``_run_agent_with_watchdog``), which is
the shape that ran unbounded. A ``no_agent`` job runs a subprocess under its own script timeout
(``cron/scheduler_script.py``) and does not consume this cap. The cost budget is enforced on the
same AGENT turn, for the same reason: a subprocess's spend is its own script's budget.
"""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Any, Optional

from agent.interrupt_compat import request_hard_interrupt
from cron.scheduler_failure_copy import cron_output_dir_display

logger = logging.getLogger(__name__)

# Session ``end_reason`` values (booked by ``_finalize_cron_session`` through :func:`end_reason`).
GUARDRAIL_HALT_END_REASON = "cron_guardrail_halt"
RUNTIME_CAP_END_REASON = "cron_runtime_cap_exceeded"
COST_CAP_END_REASON = "cron_cost_cap_exceeded"
_END_REASONS = frozenset(
    {GUARDRAIL_HALT_END_REASON, RUNTIME_CAP_END_REASON, COST_CAP_END_REASON}
)

# Stable opening phrases of the failure texts. The delivery summarizer keys on them BEFORE the
# provider classifier, exactly like the inactivity watchdog's "idle for Ns (limit Ns)": a job-local
# stop must never be re-diagnosed as a model-service fault.
GUARDRAIL_HALT_PREFIX = "tool guardrail halted the run"
RUNTIME_CAP_PREFIX = "runtime cap exceeded"
COST_CAP_PREFIX = "cost cap exceeded"

# ``ToolGuardrailDecision.action`` values that end the turn (``should_halt``: block | halt).
_HALTING_ACTIONS = frozenset({"block", "halt"})


class CronGuardrailHalt(RuntimeError):
    """The tool guardrails ended the turn before the job was done."""


class CronRuntimeCapExceeded(TimeoutError):
    """The run outlived ``job["max_runtime_seconds"]`` and was stopped."""

    #: Tokens the provider had reported when the run was stopped (see :func:`usage_snapshot`).
    usage: Optional[dict] = None


class CronCostCapExceeded(RuntimeError):
    """The run passed the job's own cost budget (prompt tokens / turns) and was stopped.

    Deliberately NOT a subclass of :class:`CronRuntimeCapExceeded`: the two limits are
    different contracts (SPEND vs ELAPSED TIME) and the ledger, the delivery copy and the
    session end reason must be able to tell them apart.
    """

    #: Tokens the provider had reported when the run was stopped (see :func:`usage_snapshot`).
    usage: Optional[dict] = None


def _now() -> float:
    """Monotonic seconds. Seam for tests: a cap can be expired without sleeping."""
    return time.monotonic()


def _positive_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _budget_int(value: Any) -> Optional[int]:
    """A budget the job declared, as a positive whole number of units.

    ``None`` for unset / zero / negative / non-numeric / fractional values: a hand-edited job
    file must not be able to stop every fire instantly (0) or disable the bound by accident.
    ``bool`` is rejected on purpose (``True`` is not "one token").
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not float(value).is_integer():
            return None
        value = int(value)
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _stamp_end_reason(agent, reason: str) -> None:
    """Carry the stop reason to ``_finalize_cron_session`` (the agent outlives a deferred teardown)."""
    if agent is None:
        return
    try:
        agent._cron_termination_reason = reason
    except AttributeError:  # slotted/foreign agent double: fall back to the lifecycle classifier
        logger.debug("agent %r cannot carry a cron termination reason", type(agent).__name__)


def guardrail_halt_error(result: dict) -> Optional[str]:
    """Failure text when ``result["guardrail"]`` records a halting decision, else ``None``.

    ``run_agent`` sets that key only for a decision that stopped the turn, so the key's presence is
    already the signal; the action is still checked because a future non-halting decision must never
    fail an otherwise healthy run.
    """
    decision = result.get("guardrail")
    if not isinstance(decision, dict):
        return None
    if str(decision.get("action") or "") not in _HALTING_ACTIONS:
        return None
    code = str(decision.get("code") or "guardrail_halt")
    tool = str(decision.get("tool_name") or "")
    detail = f"{code} on {tool}" if tool else code
    count = _positive_int(decision.get("count"))
    if count:
        detail += f" after {count} call{'s' if count != 1 else ''} without progress"
    return f"{GUARDRAIL_HALT_PREFIX} before it finished: {detail}"


def raise_on_guardrail_halt(result: dict, agent=None) -> None:
    """Fail the fire when a tool guardrail, not the job, ended the turn.

    The reply on that path is a prompt addressed to a human sitting in the session ("send
    `continue`"). A cron fire has no such human, so it must book as a failure naming the guardrail
    that fired instead of delivering that prompt as a green report.
    """
    error = guardrail_halt_error(result)
    if error is None:
        return
    _stamp_end_reason(agent, GUARDRAIL_HALT_END_REASON)
    raise CronGuardrailHalt(error)


def end_reason(agent, default: str) -> str:
    """Session end reason for a run this module stopped; ``default`` when it did not stop it.

    The marker wins over the lifecycle classifier's ``cron_incomplete_no_output``: both agree the
    run did not complete, and the marker says WHY (guardrail halt / wall-clock cap).
    """
    marker = getattr(agent, "_cron_termination_reason", None) if agent is not None else None
    return marker if marker in _END_REASONS else default


def runtime_cap_seconds(job: dict) -> Optional[float]:
    """``job["max_runtime_seconds"]`` as a positive, finite number of seconds.

    ``None`` for unset / zero / negative / non-numeric / non-finite values: a hand-edited job file
    must not be able to make every fire fail instantly or never expire (``inf``).
    """
    raw = job.get("max_runtime_seconds")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    return seconds


def usage_snapshot(agent) -> dict:
    """The token totals the provider has REPORTED so far for this run.

    The counters live on the agent, so this is the only record of what a STOPPED fire spent:
    a run that is killed never returns a result, and the usage ledger - the one place spend is
    written down - would otherwise record ``null`` for exactly the fires that burned the most.
    ``None`` (not ``0``) for a counter the agent does not carry: "not reported" and "nothing
    spent" are different facts and the ledger must not confuse them.
    """
    def _count(name: str) -> Optional[int]:
        value = getattr(agent, name, None) if agent is not None else None
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value if value >= 0 else None

    return {
        "prompt_tokens": _count("session_prompt_tokens"),
        "completion_tokens": _count("session_completion_tokens"),
        "total_tokens": _count("session_total_tokens"),
    }


def stop_reason_for(error: Optional[BaseException]) -> Optional[str]:
    """Which terminal condition stopped this run, for the usage ledger.

    The wall clock and the cost budget are DIFFERENT limits and the ledger must be able to
    tell them apart without parsing prose: ``runtime_cap`` vs ``cost_cap`` vs
    ``guardrail_halt``. ``None`` for a failure that was not one of these (a provider fault, a
    lost claim): those are not "the run hit a bound".
    """
    if isinstance(error, CronCostCapExceeded):
        return "cost_cap"
    if isinstance(error, CronRuntimeCapExceeded):
        return "runtime_cap"
    if isinstance(error, CronGuardrailHalt):
        return "guardrail_halt"
    return None


def _last_activity(agent) -> str:
    """One-line "what was it doing" summary for the failure text (best effort)."""
    if not hasattr(agent, "get_activity_summary"):
        return "unknown"
    try:
        activity = agent.get_activity_summary() or {}
    except Exception:  # health: allow BLE001 -- a diagnostics probe must never mask the timeout
        return "unknown"
    if not isinstance(activity, dict):
        return "unknown"
    return str(activity.get("last_activity_desc") or "unknown")


class RuntimeCap:
    """A cron job's ``max_runtime_seconds`` budget, measured from the first agent call.

    Wall clock on purpose: the field caps how long a fire may hold the pipeline, not how much it
    computed. ``time.monotonic`` keeps host clock changes out of the measurement (it pauses across
    host sleep on macOS/Linux; ``AwakeIdleMeter`` exists because the idle watchdog needs to forgive
    that outright, while a declared budget is still spent while the machine is asleep).
    """

    def __init__(self, seconds: float, *, started: Optional[float] = None) -> None:
        self.seconds = float(seconds)
        self.started = _now() if started is None else float(started)
        self.deadline = self.started + self.seconds

    @property
    def elapsed(self) -> float:
        return max(0.0, _now() - self.started)

    def expired(self, future=None) -> bool:
        """True once the budget is spent and the run has not produced a result."""
        if future is not None and future.done():
            return False
        return _now() >= self.deadline

    def wait_timeout(self, poll_s: float) -> float:
        """Poll timeout that cannot overshoot the deadline by a whole poll interval."""
        return max(0.05, min(poll_s, self.deadline - _now()))

    def raise_if_expired(self, agent, job_name: str, future=None) -> None:
        """Stop the run at the cap: hard-interrupt the turn, then fail the fire with the detail."""
        if not self.expired(future):
            return
        _stamp_end_reason(agent, RUNTIME_CAP_END_REASON)
        # The wait loop returns, but the worker thread is still inside run_conversation and would
        # keep burning tokens with nobody reading the result: stop it, as the inactivity watchdog does.
        request_hard_interrupt(
            agent, "Cron job reached its max_runtime_seconds cap",
            tool_reason="cron runtime cap")
        error = (
            f"{RUNTIME_CAP_PREFIX}: the run passed its {_seconds_text(self.seconds)} "
            f"max_runtime_seconds limit (ran {_seconds_text(self.elapsed)}) and was stopped "
            f"— last activity: {_last_activity(agent)}"
        )
        logger.error("Job '%s': %s", job_name, error)
        exc = CronRuntimeCapExceeded(error)
        # Price the stopped run: without this the usage ledger writes null tokens for the fire
        # that ran to the wall clock, which is the most expensive failure mode, unmeasured.
        exc.usage = usage_snapshot(agent)
        raise exc


def runtime_cap(job: dict) -> Optional[RuntimeCap]:
    """The job's wall-clock budget, or ``None`` when it declared none."""
    seconds = runtime_cap_seconds(job)
    return None if seconds is None else RuntimeCap(seconds)


class CostCap:
    """A cron job's own COST budget for one run, measured in the units the ledger records.

    The wall clock bounds how long a fire may hold the pipeline; it says nothing about what the
    fire SPENT. Two budgets, one stop:

    * ``max_prompt_tokens`` - the cumulative prompt tokens the provider has billed for this
      run (``agent.session_prompt_tokens``), the exact number ``usage_audit.jsonl`` records as
      ``prompt_tokens``. The cap and the ledger therefore speak the same unit.
    * ``max_turns`` - the agent's own turn counter (``agent.iteration_budget.used``), the same
      counter the global ``agent.max_turns`` bounds, for a job whose spend is many cheap calls.

    Whichever bound the run crosses first stops it. Both are checked from the agent, so the
    bound sees the spend as it happens rather than after the fact.
    """

    def __init__(
        self,
        *,
        max_prompt_tokens: Optional[int] = None,
        max_turns: Optional[int] = None,
    ) -> None:
        self.max_prompt_tokens = max_prompt_tokens
        self.max_turns = max_turns

    def used_prompt_tokens(self, agent) -> Optional[int]:
        """Prompt tokens billed so far, or ``None`` when the agent does not report them."""
        return usage_snapshot(agent)["prompt_tokens"]

    def used_turns(self, agent) -> Optional[int]:
        """Turns consumed so far, or ``None`` when the agent carries no turn counter."""
        budget = getattr(agent, "iteration_budget", None)
        used = getattr(budget, "used", None)
        if isinstance(used, bool) or not isinstance(used, int):
            return None
        return used if used >= 0 else None

    def breach(self, agent) -> Optional[str]:
        """Which budget the run passed, in the words the failure text uses (``None`` if none)."""
        if self.max_prompt_tokens is not None:
            used = self.used_prompt_tokens(agent)
            if used is not None and used >= self.max_prompt_tokens:
                return (
                    f"its {self.max_prompt_tokens:,} prompt-token max_prompt_tokens budget "
                    f"(used {used:,})"
                )
        if self.max_turns is not None:
            used = self.used_turns(agent)
            if used is not None and used >= self.max_turns:
                return f"its {self.max_turns:,}-turn max_turns budget (used {used:,})"
        return None

    def exceeded(self, agent, future=None) -> bool:
        """True once a budget is spent and the run has not produced a result."""
        if future is not None and future.done():
            return False
        return self.breach(agent) is not None

    def raise_if_exceeded(self, agent, job_name: str, future=None) -> None:
        """Stop the run at the cost budget: hard-interrupt the turn, then fail with the detail."""
        if future is not None and future.done():
            return
        breach = self.breach(agent)
        if breach is None:
            return
        _stamp_end_reason(agent, COST_CAP_END_REASON)
        # The wait loop returns, but the worker thread is still inside run_conversation and would
        # keep spending against nobody: stop it, as the wall-clock cap does.
        request_hard_interrupt(
            agent, "Cron job reached its cost cap",
            tool_reason="cron cost cap")
        error = (
            f"{COST_CAP_PREFIX}: the run passed {breach} and was stopped "
            f"— last activity: {_last_activity(agent)}"
        )
        logger.error("Job '%s': %s", job_name, error)
        exc = CronCostCapExceeded(error)
        # Price the stopped run: the tokens are already spent, and the ledger is where spend
        # is written down. A killed fire must not be the one fire the ledger cannot price.
        exc.usage = usage_snapshot(agent)
        raise exc


def cost_cap(job: dict) -> Optional[CostCap]:
    """The job's cost budget, or ``None`` when it declared none."""
    max_prompt_tokens = _budget_int(job.get("max_prompt_tokens"))
    max_turns = _budget_int(job.get("max_turns"))
    if max_prompt_tokens is None and max_turns is None:
        return None
    return CostCap(max_prompt_tokens=max_prompt_tokens, max_turns=max_turns)


def _seconds_text(value: float) -> str:
    """``900s`` / ``0.2s`` — whole seconds read as integers, fractional caps keep one decimal."""
    return f"{round(value)}s" if value >= 10 else f"{max(value, 0.0):.1f}s"


def _notice_detail(text: str, marker: str) -> str:
    """What follows *marker* in a failure text, minus the exception wrapper and the marker's own tail."""
    lower = (text or "").lower()
    at = lower.find(marker)
    tail = (text or "")[at + len(marker):] if at >= 0 else (text or "")
    tail = re.sub(r"^\s*(?:before it finished)?\s*[:\s—-]+", "", tail, flags=re.IGNORECASE)
    return tail.strip().rstrip(".")


def failure_notice(job_name: str, job_id: str, error_text: str) -> Optional[str]:
    """Delivery copy for a guardrail halt / cap stop, or ``None`` when *error_text* is neither.

    Deterministic shapes only: the plain-language notice names what stopped the run and what to do
    next, instead of the summarizer's provider heuristics blaming the model service for a job that
    simply stalled.
    """
    lower = (error_text or "").strip().lower()
    output_dir = cron_output_dir_display(job_id)
    if GUARDRAIL_HALT_PREFIX in lower:
        detail = _notice_detail(error_text, GUARDRAIL_HALT_PREFIX)
        return (
            f"⚠️ Cron '{job_name}' was stopped by a tool guardrail before it finished: {detail}. "
            f"The job made no progress on its own, so its reply was the interactive \"send "
            f"continue\" prompt — that is a stall, not a report, and it was not delivered as one. "
            f"Read the last tool output under {output_dir} (`hermes cron runs {job_id}`), then fix "
            f"the task or run it again with `hermes cron run {job_id}`."
        )
    if RUNTIME_CAP_PREFIX in lower:
        detail = _notice_detail(error_text, RUNTIME_CAP_PREFIX)
        return (
            f"⚠️ Cron '{job_name}' was stopped at its configured wall-clock cap: {detail}. "
            f"Nothing was delivered from that run; the partial output is under {output_dir} "
            f"(`hermes cron runs {job_id}`). Either shrink the task or raise the job's own "
            f"`max_runtime_seconds` budget, then run it again with `hermes cron run {job_id}`."
        )
    if COST_CAP_PREFIX in lower:
        detail = _notice_detail(error_text, COST_CAP_PREFIX)
        return (
            f"⚠️ Cron '{job_name}' was stopped at its configured cost cap: {detail}. "
            f"Nothing was delivered from that run; the partial output is under {output_dir} "
            f"(`hermes cron runs {job_id}`), and the tokens it had spent are priced in the usage "
            f"ledger. Either shrink the task or raise the job's own `max_prompt_tokens` / "
            f"`max_turns` budget, then run it again with `hermes cron run {job_id}`."
        )
    return None
