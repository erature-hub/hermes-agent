"""Fallback activation latency budget: measured p95 vs the turn's remaining run budget.

The failing shape (kanban workers on the antigravity bridge): a fallback that answers in ~19 s
behind a ~27k-token preamble, walked by the retry loop inside a turn whose owner gives up first —
so the card is booked as "the primary provider is down" and the fallback never rescues anything.

Contract under test: an entry whose MEASURED p95 cannot fit in the remaining
``agent.run_budget_seconds`` window is skipped and the skip is recorded; every unknown (no budget,
no probe, unreadable store) fails open, because a diagnostic must never be able to disable failover.
"""
from __future__ import annotations

import json
import time
import types

import pytest

from agent import fallback_latency_budget as budget
from agent import fallback_probe_store as store

_ENTRY = {"provider": "antigravity", "model": "antigravity/gemini-4-neon-medium",
          "base_url": "http://127.0.0.1:8765/v1"}


def _agent(*, budget_seconds: float | None = 30.0, elapsed=5.0):
    """Minimal activation target: only the budget clock and the recording surfaces are read."""
    notices: list[str] = []
    agent = types.SimpleNamespace(
        run_budget_seconds=budget_seconds,
        _run_budget_started_at=(time.time() - elapsed) if budget_seconds else None,
        _buffer_diagnostic_status=notices.append,
        _fallback_activated=False,
    )
    agent.notices = notices
    return agent


def _probe(entry=_ENTRY, samples=(19000, 19500, 20000)):
    # Tests/conftest.py points HERMES_HOME at a per-test dir, so this never touches ~/.hermes.
    for latency in samples:
        store.record_probe(entry, latency_ms=latency, prompt_tokens=26871)


def test_p95_above_the_remaining_budget_skips_with_a_reason():
    _probe()  # p95 = 20.0 s
    reason = budget.skip_reason(_agent(budget_seconds=20.0, elapsed=5.0), _ENTRY)  # 15 s left
    assert reason and "20.0 s" in reason and "15 s" in reason


def test_p95_that_fits_the_remaining_budget_does_not_skip():
    _probe(samples=(900, 1000, 1100))
    assert budget.skip_reason(_agent(budget_seconds=30.0, elapsed=5.0), _ENTRY) is None


def test_an_exhausted_budget_skips_even_a_fast_entry():
    _probe(samples=(900, 1000, 1100))
    assert budget.skip_reason(_agent(budget_seconds=10.0, elapsed=40.0), _ENTRY) is not None


@pytest.mark.parametrize("agent", [
    _agent(budget_seconds=None),                     # no run budget configured: nothing to spend
    _agent(budget_seconds=30.0, elapsed=5.0),        # budgeted, but this entry was never probed
])
def test_no_budget_or_no_measurement_fails_open(agent):
    assert budget.skip_reason(agent, _ENTRY) is None


def test_a_corrupt_store_does_not_disable_failover():
    path = store.store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    assert store.load_entries() == {}
    assert budget.skip_reason(_agent(), _ENTRY) is None


def test_stale_measurements_are_ignored():
    path = store.store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    stale = int(time.time()) - store._STALE_AFTER_S - 60
    path.write_text(json.dumps({"version": 1, "entries": {
        "|".join(store.entry_key(_ENTRY)): {"samples": [{"at": stale, "latency_ms": 20000}], "updated_at": stale},
    }}), encoding="utf-8")
    assert store.entry_health(_ENTRY) is None


def test_p95_is_the_nearest_rank_of_the_observed_window():
    _probe(samples=(1000, 2000, 3000, 4000))  # n=4 -> p95 is the 4th value, not an invented 3.85 s
    health = store.entry_health(_ENTRY)
    assert health is not None and (health["samples"], health["p95_ms"]) == (4, 4000)


def test_probe_store_and_the_activation_walk_agree_on_entry_identity():
    from agent.chat_completion_helpers import _fallback_entry_key

    assert _fallback_entry_key({"provider": "Antigravity"}) == store.entry_key({"provider": "antigravity"})
    assert _fallback_entry_key({**_ENTRY, "base_url": "http://127.0.0.1:8765/v1/"}) == \
        _fallback_entry_key(_ENTRY)  # a trailing slash is not a different entry


def test_activation_skips_the_entry_and_records_the_skip(monkeypatch):
    from agent import chat_completion_helpers as cch

    _probe()
    agent = _agent(budget_seconds=20.0, elapsed=5.0)  # 15 s left, p95 20 s
    agent._fallback_chain = [dict(_ENTRY)]
    agent._fallback_index = 0
    agent.provider, agent.model, agent.base_url = "ollama-cloud", "primary", "http://127.0.0.1:11434/v1"
    agent.quiet_mode = True
    monkeypatch.setattr("agent.route_binding.bind_route_entry",
                        lambda *a, **k: pytest.fail("a skipped entry must never be bound"))

    assert cch.try_activate_fallback(agent) is False
    assert agent.model == "primary"  # no swap happened
    assert cch._fallback_entry_key(_ENTRY) in agent._fallback_budget_skips
    assert any("skipped" in notice and "run budget" in notice for notice in agent.notices)
    assert agent.notices and not any("didn't answer" in notice for notice in agent.notices)
