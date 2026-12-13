"""Automatic bounded re-runs for scheduled fires that provably ran no tools.

Inspired by Claude Cowork (desktop changelog v1.46388.1, 2026-09-04): "automatic re-runs
(after 5, 15, and 30 minutes) for a scheduled task that could not reach the model at all,
for example right after the computer wakes behind a VPN."

The classes are deliberately narrow:

* model-unreachable: a transient network/DNS failure with zero completed API calls;
* session-storage-busy: the turn failed closed on a locked session store before any
  tool call or tool result in the current turn (#138160).

Either way, re-running cannot double a tool side effect — unlike a generic failure
retry (see PR #16512), which has to answer for one-shot dispatch accounting and mid-run
side effects. Recurring jobs only: finite one-shots are pre-claimed by
``claim_dispatch`` (at-most-times, #38758) and must not regain a consumed dispatch here.

While a retry is pending the failure notice is suppressed (Cowork re-runs silently); a
run that gets past the transient gate — success or not — resets the ladder. Disable with
``cron.retry_unreachable: false`` in config.yaml.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, Optional

from cron import extra_fire
from cron.constants import is_recurring
from hermes_time import now as _hermes_now

logger = logging.getLogger("cron.scheduler")

# Cowork's ladder: re-run after 5, 15, then 30 minutes; then give up until the
# schedule's own next occurrence.
RETRY_DELAYS_SECONDS: tuple[int, ...] = (300, 900, 1800)

MODEL_UNREACHABLE_CAUSE = "model_unreachable"
STORAGE_BUSY_CAUSE = "storage_busy"

# Why a bounded re-run was NOT parked for a failure. The run document must name the
# real reason: "not re-fired" on its own leaves the operator guessing, and a document
# that names the WRONG reason (e.g. "a repeat could double a tool's side effect" for a
# run that never ran a tool) is worse than silence.
DECLINE_SIDE_EFFECTS = "side_effects"
DECLINE_MANUAL_FIRE = "manual_fire"
DECLINE_LADDER_EXHAUSTED = "ladder_exhausted"
DECLINE_REPEAT_BUDGET = "repeat_budget"
DECLINE_NOT_RECURRING = "not_recurring"
DECLINE_PAUSED = "paused"
DECLINE_LADDER_DISABLED = "ladder_disabled"
DECLINE_SCHEDULE_OVERTAKES = "schedule_overtakes"
DECLINE_NO_NEXT_OCCURRENCE = "no_next_occurrence"
DECLINE_UNKNOWN = "unknown"

# Operator-facing sentences for each decline reason.
DECLINE_REASONS: dict[str, str] = {
    DECLINE_SIDE_EFFECTS: (
        "the run had already completed model calls or dispatched tools, so a repeat could"
        " repeat work that already happened"
    ),
    DECLINE_MANUAL_FIRE: (
        "this fire was a manual run-now (or a script/monitor source), which the automatic"
        " ladder does not repeat"
    ),
    DECLINE_LADDER_EXHAUSTED: (
        "the bounded 5/15/30-minute ladder was already exhausted, so the lane waits for its"
        " next scheduled occurrence"
    ),
    DECLINE_REPEAT_BUDGET: "the job's repeat budget is spent, so no further run is scheduled",
    DECLINE_NOT_RECURRING: "the job is not on a recurring schedule, so there is no ladder to spend",
    DECLINE_PAUSED: "the job is paused",
    DECLINE_LADDER_DISABLED: "the automatic re-run ladder is disabled in configuration",
    DECLINE_SCHEDULE_OVERTAKES: (
        "the job's next scheduled occurrence comes before any ladder rung would fire"
    ),
    DECLINE_NO_NEXT_OCCURRENCE: "the job has no computable next occurrence",
    DECLINE_UNKNOWN: "the scheduler declined it",
}

# A locked session store has already outwaited the store's own write patience by
# the time the turn fails closed, so its ladder is shorter: two re-runs, then the
# schedule's own next occurrence.
STORAGE_BUSY_RETRY_DELAYS_SECONDS: tuple[int, ...] = (60, 300)

_RETRY_DELAYS_BY_CAUSE: dict[str, tuple[int, ...]] = {
    MODEL_UNREACHABLE_CAUSE: RETRY_DELAYS_SECONDS,
    STORAGE_BUSY_CAUSE: STORAGE_BUSY_RETRY_DELAYS_SECONDS,
}

# Persisted on the job while a retry cycle is active: {"attempt": <1-based count of
# retries already scheduled>, "at": <ISO instant of the pending retry>, "expr": <the cron
# expression it was planned under>, "cause": <which transient class parked it>}. Cleared
# by any run that gets past the transient gate.
STATE_KEY = "unreachable_retry"


def retry_enabled(cfg: Optional[dict] = None) -> bool:
    """``cron.retry_unreachable`` — default ON (spend-neutral: only fires when zero
    model calls were made)."""
    if cfg is None:
        try:
            from hermes_cli.config import load_config

            cfg = load_config() or {}
        except Exception:  # config unreadable — keep the reliability default
            return True
    cron_cfg = (cfg or {}).get("cron")
    if not isinstance(cron_cfg, dict):
        return True
    return cron_cfg.get("retry_unreachable") is not False


def is_model_unreachable_failure(exc: BaseException, agent: Any = None) -> bool:
    """True when *exc* is a transient network/DNS failure and *agent* (may be ``None``)
    never completed a model call — the run consumed nothing and executed nothing."""
    if int(getattr(agent, "session_api_calls", 0) or 0) > 0:
        return False
    from cron.scheduler_preflight import _is_transient_provider_resolve_error

    return _is_transient_provider_resolve_error(exc)


def is_midstream_cut_failure(
    exc: BaseException, agent: Any = None, result: Any = None,
) -> bool:
    """True when the provider stream died mid-flight and the run proved side-effect free.

    The upstream accepted the request and then closed the connection before the body
    finished, so the turn produced no assistant turn at all. The same proof the ladder
    needs before it may repeat a fire applies: no model call completed and no tool ran.
    Without this, one truncated body costs the lane its whole schedule period — the four
    sage crons each sat at a 3-to-9-deep failure_streak for days on it.
    """
    if int(getattr(agent, "session_api_calls", 0) or 0) > 0:
        return False
    # A tool that already ran is a side effect: repeating the fire could double it.
    if isinstance(result, dict) and result.get("tool_calls_attempted"):
        return False
    from cron.scheduler_preflight import is_transient_stream_cut_error

    return is_transient_stream_cut_error(exc)


def _is_manual_or_script_fire(job: dict[str, Any]) -> bool:
    """True for the fire shapes the ladder refuses by design (see
    :func:`flag_transient_retry_failure`): a manual run-now, or a script/monitor
    source whose trigger the re-run would consume differently."""
    if (job.get("script") or job.get("monitor_script") or job.get("monitor_url")
            or job.get("manual_run_prompt")):
        return True
    try:
        return bool(extra_fire.is_extra(job))
    except Exception:  # health: a diagnostic must never mask the failure it describes
        return False


def retry_decline_reason(
    job: dict[str, Any], *, cause: Optional[str] = None, side_effect_free: bool = True,
) -> str:
    """WHY no bounded re-run was parked for this failure.

    The run document has to name the real reason. "Not re-fired" alone leaves the
    operator guessing, and a document that names the WRONG reason — "a repeat could
    double a tool's side effect" for a run that never ran a tool — is worse than
    silence, because it sends the operator after a side effect that never happened.

    Returns one of the ``DECLINE_*`` constants.
    """
    if not side_effect_free:
        # The run had already dispatched work: a repeat could double a side effect.
        # This dominates every other reason, so it is checked first.
        return DECLINE_SIDE_EFFECTS
    if cause is None:
        # The failure was never flagged: the fire shape (manual run-now, or a
        # script/monitor source) is one the ladder refuses by design.
        if _is_manual_or_script_fire(job):
            return DECLINE_MANUAL_FIRE
        return DECLINE_UNKNOWN
    # Flagged, but ``will_retry`` said no. Mirror its checks, in the SAME order, and
    # report which one refused (cron/unreachable_retry.py::will_retry).
    repeat = job.get("repeat") or {}
    times = repeat.get("times")
    counted = 0 if is_retry_run(job) else 1
    if times is not None and times > 0 and int(repeat.get("completed") or 0) + counted >= times:
        return DECLINE_REPEAT_BUDGET
    from cron.jobs import _parse_aware, compute_next_run

    now = _hermes_now()
    natural_next = _parse_aware(compute_next_run(
        job.get("schedule") or {}, now.isoformat(), timezone=job.get("timezone")))
    if natural_next is None:
        return DECLINE_NO_NEXT_OCCURRENCE
    delays = _retry_delays(_retry_cause(job))
    attempt = int((job.get(STATE_KEY) or {}).get("attempt") or 0)
    if attempt >= len(delays):
        return DECLINE_LADDER_EXHAUSTED
    if not is_recurring(job):
        return DECLINE_NOT_RECURRING
    if job.get("state") == "paused":
        return DECLINE_PAUSED
    if not retry_enabled():
        return DECLINE_LADDER_DISABLED
    from cron.jobs import _instant_at_or_before, _seconds_after

    retry_dt = _seconds_after(now, delays[attempt])
    if _instant_at_or_before(natural_next, retry_dt):
        return DECLINE_SCHEDULE_OVERTAKES
    return DECLINE_UNKNOWN


def stream_cut_recovery_state(
    job: dict[str, Any], exc: BaseException, agent: Any = None, result: Any = None,
    cause: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """What the scheduler will ACTUALLY do about a mid-stream cut, for the run document.

    The run document must report the decision the scheduler made, not a guess from the
    error text. Two things make those different:

    * a cut on the FIRST turn (no model call completed, no tool dispatched) is side-effect
      free, so the bounded ladder may repeat the fire;
    * a cut LATER in a long turn is not (the turn may already have dispatched tools), and
      the lane simply waits for its next scheduled occurrence.

    A document that promises a re-run in the second case tells the operator a recovery is
    coming when none is. ``cause`` is what :func:`flag_transient_retry_failure` decided
    (it refuses the ladder for manual run-nows and script/monitor sources); ``will_retry``
    is the same predicate the scheduler uses to decide whether the automatic re-run is
    really pending, so the document and the delivery notice cannot disagree.

    Returns ``None`` when the failure is not a transport cut at all.
    """
    from cron.scheduler_preflight import is_transient_stream_cut_error

    if not is_transient_stream_cut_error(exc):
        return None
    model_calls = int(getattr(agent, "session_api_calls", 0) or 0)
    tool_calls = 0
    if isinstance(result, dict):
        try:
            tool_calls = int(result.get("tool_calls_attempted") or 0)
        except (TypeError, ValueError):
            tool_calls = 0
    side_effect_free = model_calls == 0 and tool_calls == 0
    # The ladder's own two gates, in the order the scheduler applies them:
    #   1. flag_transient_retry_failure accepted the failure (``cause`` is not None) —
    #      it refuses manual run-nows, script/monitor sources, and side-effected runs;
    #   2. will_retry(job) — the ladder still has a rung, the job is recurring, and the
    #      schedule has not already overtaken the re-run.
    # Both must hold for a re-fire to actually be scheduled.
    eligible = cause is not None and side_effect_free
    retry_scheduled = False
    if eligible:
        try:
            retry_scheduled = bool(will_retry(job))
        except Exception:  # health: a diagnostic must never mask the failure it describes
            retry_scheduled = False
    decline_reason = None
    if not retry_scheduled:
        try:
            decline_reason = retry_decline_reason(
                job, cause=cause, side_effect_free=side_effect_free)
        except Exception:  # health: a diagnostic must never mask the failure it describes
            decline_reason = DECLINE_UNKNOWN
    fallback_route = None
    route = getattr(agent, "_provider_fallback_route", None)
    if route:
        try:
            fb_model, fb_provider = route
        except (TypeError, ValueError):
            fb_model, fb_provider = "", ""
        fallback_route = {"provider": str(fb_provider or ""), "model": str(fb_model or "")}
    elif getattr(agent, "_provider_fallback_active", False):
        fallback_route = {
            "provider": str(getattr(agent, "provider", "") or ""),
            "model": str(getattr(agent, "model", "") or ""),
        }
    return {
        "model_calls": model_calls,
        "tool_calls": tool_calls,
        "side_effect_free": side_effect_free,
        "retry_scheduled": retry_scheduled,
        "decline_reason": decline_reason,
        "fallback_route": fallback_route,
    }


def is_session_storage_busy_failure(result: Any) -> bool:
    """True for a locked-store turn failure no tool of the turn ran before.

    The finalizer stamps ``session_persistence_failed:locked`` when a write hit
    the SQLite lock; on the tool round that is either the tool-call row (saved
    BEFORE its tools run, ``agent/turn_tool_round.py``) or a tool result saved
    after one ran. ``tool_calls_attempted`` (``agent/turn_tool_tally.py``, set
    at the single tool-dispatch seam and exported only when non-zero) is the
    turn-wide proof that nothing was dispatched, whatever a context engine did
    to the transcript."""
    return (isinstance(result, dict) and result.get("failed") is True
            and result.get("failure_reason") == "session_persistence_failed:locked"
            and not result.get("tool_calls_attempted"))


def flag_transient_retry_failure(
    job: dict[str, Any], exc: BaseException, agent: Any = None, result: Any = None,
) -> Optional[str]:
    """Flag a failed run for the bounded ladder; returns its cause or ``None``.

    A run the re-run cannot repeat is never flagged; its failure alerts and the job waits
    for its own next occurrence:

    * a pre-run ``script`` already ran and may have consumed its trigger (a deleted
      readiness file): the re-run sees ``wakeAgent: false`` and records an empty success;
    * a ``monitor_script``/``monitor_url`` source stored the changed output's hash before
      the agent ran (``cron/monitor.py``): the re-run sees no change and stays silent;
    * a manual run-now (``extra_fire``) or a run scoped by a one-fire ``manual_run_prompt``:
      completion consumes that prompt and keeps the pending slot, so a re-run would move
      the slot and run the base prompt instead."""
    if (job.get("script") or job.get("monitor_script") or job.get("monitor_url")
            or job.get("manual_run_prompt") or extra_fire.is_extra(job)):
        return None
    if is_model_unreachable_failure(exc, agent) or is_midstream_cut_failure(exc, agent, result):
        job["_model_unreachable"] = True
        return MODEL_UNREACHABLE_CAUSE
    if is_session_storage_busy_failure(result):
        job["_session_storage_busy"] = True
        return STORAGE_BUSY_CAUSE
    return None


def _normalize_cause(cause: Any) -> str:
    return cause if cause in _RETRY_DELAYS_BY_CAUSE else MODEL_UNREACHABLE_CAUSE


def _retry_cause(job: dict[str, Any]) -> str:
    if job.get("_session_storage_busy"):
        return STORAGE_BUSY_CAUSE
    if job.get("_model_unreachable"):
        return MODEL_UNREACHABLE_CAUSE
    return _normalize_cause((job.get(STATE_KEY) or {}).get("cause"))


def _retry_delays(cause: Any) -> tuple[int, ...]:
    return _RETRY_DELAYS_BY_CAUSE[_normalize_cause(cause)]


def _ladder_applies(job: dict[str, Any]) -> bool:
    """The ladder's applicability gate: recurring, not paused, and enabled in config."""
    return is_recurring(job) and job.get("state") != "paused" and retry_enabled()


def _ladder_instant(job: dict[str, Any], natural_next: Optional[datetime],
                    now: datetime, cause: Any = None) -> Optional[datetime]:
    """The ladder instant ``plan_retry`` parks for this flagged failure, or None when it
    parks nothing: not recurring, paused, disabled, ladder exhausted, or the schedule's
    own *natural_next* fires at or before the rung. The single source of that decision
    for ``plan_retry`` and ``will_retry``."""
    delays = _retry_delays(_retry_cause(job) if cause is None else cause)
    attempt = int((job.get(STATE_KEY) or {}).get("attempt") or 0)
    if attempt >= len(delays) or not _ladder_applies(job):
        return None
    # late: jobs imports this module's helpers
    from cron.jobs import _instant_at_or_before, _seconds_after

    retry_dt = _seconds_after(now, delays[attempt])
    if natural_next is not None and _instant_at_or_before(natural_next, retry_dt):
        return None  # the natural occurrence IS the retry
    return retry_dt


def will_retry(job: dict[str, Any]) -> bool:
    """True iff ``plan_retry`` will park a re-run for this flagged failure, so the scheduler
    may hold the interim notice. Called before ``mark_job_run``."""
    repeat = job.get("repeat") or {}
    times = repeat.get("times")
    counted = 0 if is_retry_run(job) else 1  # a ladder re-run does not count (``ladder_rung``)
    if times is not None and times > 0 and int(repeat.get("completed") or 0) + counted >= times:
        return False  # _advance_after_run completes the job; plan_retry never runs
    from cron.jobs import _parse_aware, compute_next_run

    now = _hermes_now()
    natural_next = _parse_aware(compute_next_run(
        job.get("schedule") or {}, now.isoformat(), timezone=job.get("timezone")))
    if natural_next is None:
        # The natural occurrence is uncomputable (e.g. croniter missing): _advance_after_run
        # leaves the record state=error — terminal — so plan_retry never runs either.
        return False
    return _ladder_instant(job, natural_next, now) is not None


def clear_state(job: dict[str, Any]) -> None:
    """A run got past the transient gate (any outcome): the ladder resets."""
    job.pop(STATE_KEY, None)


def is_retry_fire(job: dict[str, Any], next_run: str) -> bool:
    """True for the exact ladder instant parked by ``plan_retry`` (off the cron lattice).

    The expression fingerprint keeps a direct ``jobs.json`` schedule edit from inheriting the
    exception, as in ``cron.quota_hold.is_recovery_fire``.
    """
    state = job.get(STATE_KEY) or {}
    return state.get("at") == next_run and state.get("expr") == (job.get("schedule") or {}).get("expr")


def is_retry_run(job: dict[str, Any]) -> bool:
    """True when this dispatch snapshot fired the ladder instant parked by ``plan_retry``: a
    re-run of an occurrence that already counted toward ``repeat``, so it must not count again.
    Manual runs carry no ``_scheduled_instant`` and always count."""
    from cron.occurrences import scheduled_instant

    instant = job.get("_scheduled_instant")
    return instant is not None and scheduled_instant((job.get(STATE_KEY) or {}).get("at")) == instant


def plan_retry(job: dict[str, Any], *, cause: Any = MODEL_UNREACHABLE_CAUSE) -> bool:
    """Called under the jobs lock AFTER ``_advance_after_run`` computed the schedule's
    natural ``next_run_at`` for a failed, flagged run. Pulls ``next_run_at`` earlier to
    the ladder instant when that is sooner than the natural occurrence; exhausted or
    inapplicable cycles clear state and leave the schedule untouched. Returns True when
    a retry was scheduled."""
    from cron.jobs import _parse_aware  # late: jobs imports this module's helpers

    cause = _normalize_cause(cause)
    delays = _retry_delays(cause)
    retry_dt = _ladder_instant(job, _parse_aware(job.get("next_run_at")), _hermes_now(), cause)
    attempt = int((job.get(STATE_KEY) or {}).get("attempt") or 0)
    if retry_dt is None:
        if attempt >= len(delays) and _ladder_applies(job):
            # Ladder exhausted: fall back to the natural schedule and reset so the NEXT
            # occurrence gets a fresh ladder if the transient condition persists.
            logger.warning(
                "Job '%s': %s after %d automatic re-runs — waiting for the "
                "scheduled occurrence at %s",
                job.get("name", job.get("id", "?")),
                "session storage still busy" if cause == STORAGE_BUSY_CAUSE else "model unreachable",
                attempt, job.get("next_run_at"))
        clear_state(job)
        return False
    delay = delays[attempt]
    retry_at = retry_dt.isoformat()
    job[STATE_KEY] = {
        "attempt": attempt + 1, "at": retry_at,
        "expr": job["schedule"].get("expr"), "cause": cause,
    }
    job["next_run_at"] = retry_at
    if job.get("state") != "paused":
        job["state"] = "scheduled"
    if cause == STORAGE_BUSY_CAUSE:
        logger.info(
            "Job '%s': session storage busy before any tool ran — automatic re-run %d/%d "
            "in %ds (at %s)",
            job.get("name", job.get("id", "?")), attempt + 1, len(delays), delay, retry_at)
    else:
        logger.info(
            "Job '%s': model unreachable with zero API calls — automatic re-run %d/%d in %ds "
            "(at %s)",
            job.get("name", job.get("id", "?")), attempt + 1, len(delays), delay, retry_at)
    return True
