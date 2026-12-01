"""Latency budget for fallback activation.

The failing shape this exists for: a fallback that answers in ~19 s behind a ~27k-token harness
preamble, activated by a retry loop inside a turn whose owner gives up first. The turn then ends as
"the provider didn't answer" — indistinguishable from the primary being down, because the fallback
converted a primary failure into a slower primary failure.

``agent.run_budget_seconds`` is the turn's own wall-clock deadline (the same knob the run-budget
wrap-up honours). When it is set and an entry's MEASURED p95 cannot fit in what is left of it, the
entry is skipped and the skip is recorded instead of being discovered by spending the budget.
"""

from __future__ import annotations

import time
from typing import Any, Optional


def remaining_turn_budget_seconds(agent: Any) -> Optional[float]:
    """Seconds left in this turn's ``agent.run_budget_seconds`` window; None when unbudgeted.

    Reads the per-turn stamp (``_run_budget_started_at``, armed by the turn context) rather than the
    process start: an init-time fallback in a long-lived gateway process has no turn clock, and a
    budget it cannot measure is a budget it must not enforce.
    """
    budget = getattr(agent, "run_budget_seconds", None)
    started = getattr(agent, "_run_budget_started_at", None)
    if not isinstance(budget, (int, float)) or isinstance(budget, bool) or not budget:
        return None
    if not isinstance(started, (int, float)) or isinstance(started, bool):
        return None
    try:
        return float(budget) - (time.time() - float(started))
    except (OverflowError, ValueError):  # a NaN/Inf budget is not a deadline
        return None


def skip_reason(agent: Any, entry: dict[str, Any]) -> Optional[str]:
    """Why ``entry`` must not be activated, or None when it fits — or was never measured.

    Fails OPEN on every unknown (no budget, no probe, unreadable store): skipping a fallback on
    absent evidence turns a diagnostic into an outage of its own. Only a measured p95 that provably
    exceeds a known remaining budget skips.
    """
    from agent.fallback_probe_store import entry_health

    remaining = remaining_turn_budget_seconds(agent)
    if remaining is None:
        return None
    health = entry_health(entry) or {}
    p95_ms = health.get("p95_ms")
    if p95_ms is None:
        return None
    if p95_ms <= max(0.0, remaining) * 1000.0:
        return None
    return (
        f"measured p95 {p95_ms / 1000:.1f} s does not fit the {max(0.0, remaining):.0f} s left in this "
        f"turn's run budget ({health.get('samples', 0)} probe(s); refresh with `hermes fallback check --live`)"
    )
