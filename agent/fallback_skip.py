"""Fallback-chain entry admission: the per-entry reasons the activation walk skips a candidate.

Split out of ``agent/chat_completion_helpers.py`` so the walk and its admission rules can grow
without growing that file (which is already over its line cap). ``fallback_cooldown.py`` is the
sibling module for the primary's cooldown; this one decides which candidates are worth trying.

Every skip logs why. A skip is a decision recorded once per entry per session, never a silent
retry: the whole point is that the operator can tell "nothing could rescue this turn" apart from
"the provider that could not rescue it was asked five more times".
"""

from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)


def candidate_pool_exhausted(agent, fb_provider: str, fb_model: str) -> bool:
    """True when every credential the candidate would use sits in an exhaustion cooldown longer
    than the retry loop's longest wait (the 600s Retry-After cap): switching to it only fails the
    turn the same way the primary just did (#89401). A short throttle still gets its chance."""
    pool = getattr(agent, "_credential_pool", None)
    if pool is None or (getattr(pool, "provider", "") or "").strip().lower() != fb_provider:
        try:
            from agent.credential_pool import load_pool
            pool = load_pool(fb_provider)
        except Exception:
            return False
    if pool is None or not pool.has_credentials() or pool.has_available(model=fb_model):
        return False
    until = pool.next_available_at(model=fb_model)
    return until is None or until - time.time() > 600


def should_skip_entry(agent, fb: dict, fb_key: tuple, fb_provider: str, fb_model: str, unavailable: set) -> bool:
    """True when the entry is already unavailable, malformed, locally unusable, or resolves
    to the backend that just failed (falling back to it would loop the failure)."""
    if fb_key in unavailable:
        logger.debug("Fallback skip: %s previously marked unavailable", fb_key)
        return True
    if not fb_provider or not fb_model:
        return True
    from agent.fallback_cooldown import _is_entitlement_rejected
    if _is_entitlement_rejected(agent, fb_provider, fb_model):
        logger.info("Fallback skip: %s/%s was rejected as unentitled for this account", fb_provider, fb_model)
        return True
    if candidate_pool_exhausted(agent, fb_provider, fb_model):
        logger.warning("Fallback skip: %s/%s credential pool is exhausted (every entry in cooldown)", fb_provider, fb_model)
        return True
    # Imported lazily: the helper stays in the walk's module (existing tests patch it there), and a
    # module-level import would close the cycle chat_completion_helpers -> fallback_skip -> it.
    from agent.chat_completion_helpers import _fallback_entry_unavailable_without_network
    local_skip_reason = _fallback_entry_unavailable_without_network(agent, fb)
    if local_skip_reason:
        unavailable.add(fb_key)
        logger.warning("Fallback skip: %s/%s is not locally usable (%s); suppressing for this session", fb_provider, fb_model, local_skip_reason)
        return True
    # Identity semantics (axes, shim aliases, credential surfaces, multi-endpoint pools)
    # are owned by agent.backend_identity — do not re-implement comparisons here.
    # Skip entries that resolve to the same backend that just failed — falling back to it loops the failure.
    # See #22548, #62984, #70893.
    from agent.backend_identity import BackendIdentity, should_skip_candidate
    current_ident = BackendIdentity.build(provider=getattr(agent, "provider", ""),
        model=getattr(agent, "model", ""), base_url=str(getattr(agent, "base_url", "") or ""))
    fb_ident = BackendIdentity.build(provider=fb_provider, model=fb_model, base_url=(fb.get("base_url") or ""))
    if should_skip_candidate(fb_ident, current_ident):
        logger.warning(
            "Fallback skip: chain entry %s/%s resolves to the same backend as the current one (%s)",
            fb_provider, fb_model, current_ident.base_url or current_ident.provider)
        return True
    return False


def latency_budget_skip(agent, fb: dict, fb_key: tuple, fb_provider: str, fb_model: str) -> bool:
    """True when the entry's measured p95 cannot fit in what is left of the turn's run budget.

    The skip is RECORDED (log + diagnostic status + ``_fallback_budget_skips``) rather than spent:
    five 19 s attempts inside a 20 s window are a slower primary failure, not a rescue, and the turn
    would still be reported as the primary provider being down. Fail-open — see
    ``agent/fallback_latency_budget.py`` for why an absent measurement never skips.
    """
    from agent.fallback_latency_budget import skip_reason
    reason = skip_reason(agent, fb)
    if not reason:
        return False
    logger.warning("Fallback skip: %s/%s — %s", fb_provider, fb_model, reason)
    skipped = getattr(agent, "_fallback_budget_skips", None)
    if skipped is None:
        skipped = agent._fallback_budget_skips = {}
    skipped[fb_key] = reason
    notified = getattr(agent, "_fallback_budget_notified", None)
    if notified is None:
        notified = agent._fallback_budget_notified = set()
    if fb_key not in notified:  # one line per entry per session, however often the chain is walked
        notified.add(fb_key)
        agent._buffer_diagnostic_status(
            f"⏱ Fallback {fb_model} via {fb_provider} skipped: {reason}.")
    return True
