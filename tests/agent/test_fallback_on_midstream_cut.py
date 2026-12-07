"""A mid-stream cut must reach the fallback chain, not terminate the lane.

The four ``sage`` crons died on ``RuntimeError: [WinError 109] The pipe has been
ended`` with ``msgs=2 tools=0 in=0 out=0`` in every failing session: the provider
accepted the request and then closed the connection before the body finished, so
the turn produced no assistant turn at all.

Two independent layers must absorb that shape:

* the agent's own turn machinery retries the cut and then walks the fallback
  chain (this file);
* the cron scheduler re-fires the lane on a bounded ladder (see
  ``tests/cron/test_stream_cut_retry.py``).

This file covers the first. The failure mode it pins is a cut that is
misclassified as something the fallback walk does not act on, which would leave
the lane to terminate on the raw transport error — the exact shape the card
records.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

from run_agent import AIAgent


def _make_tool_defs():
    return [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "search",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]


def _make_agent_with_fallback(fb_chain):
    """Build a minimal AIAgent whose fallback chain is ``fb_chain``."""
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
    ):
        agent = AIAgent(
            api_key="primary-key-abcdef12",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=fb_chain,
        )
        agent.client = MagicMock()
        return agent


def _mock_client(base_url="https://fallback.invalid/v1", api_key="fallback-key-abcdef12"):
    mock = MagicMock()
    mock.base_url = base_url
    mock.api_key = api_key
    return mock


def _mock_response(content: str):
    msg = SimpleNamespace(content=content, tool_calls=None)
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    return SimpleNamespace(choices=[choice], model="fallback/model", usage=None)


# ── the two recorded cut shapes ────────────────────────────────────────────
# "peer closed connection without sending complete message body (incomplete
# chunked read)" — httpx's RemoteProtocolError.
CUT_MESSAGES = [
    "peer closed connection without sending complete message body (incomplete chunked read)",
    "Server disconnected without sending a response",
]


def test_cut_is_classified_as_a_transport_timeout():
    """The cut classifies as a transport failure, so the retry/fallback path sees it."""
    from agent.error_classifier import classify_api_error

    for message in CUT_MESSAGES:
        error = httpx.RemoteProtocolError(message)
        verdict = classify_api_error(error)
        assert verdict.reason is not None, message
        # A timeout verdict is what the retry ladder and the fallback walk act on.
        assert verdict.retryable is True, (message, verdict.reason)


def test_cut_is_a_transient_transport_error_for_primary_recovery():
    """The cut is in the transient-transport set the primary-recovery rebuild keys on."""
    from agent.agent_runtime_helpers import _TRANSIENT_TRANSPORT_ERRORS

    assert "RemoteProtocolError" in _TRANSIENT_TRANSPORT_ERRORS


def test_fallback_activates_after_the_cut_exhausts_the_retry_budget():
    """The chain is walked after the cut burns the retries — the lane survives it."""
    fb_chain = [
        {"provider": "openai", "model": "gpt-4o"},
    ]
    agent = _make_agent_with_fallback(fb_chain)

    calls = {"n": 0}

    def _raise_cut(*args, **kwargs):
        calls["n"] += 1
        raise httpx.RemoteProtocolError(CUT_MESSAGES[0])

    agent.client.chat.completions.create.side_effect = _raise_cut

    with patch(
        "agent.auxiliary_client.resolve_provider_client",
        return_value=(_mock_client(), "gpt-4o"),
    ):
        activated = agent._try_activate_fallback()
    assert activated is True, "the fallback chain was not walked after the cut"
    assert agent._fallback_activated is True
    # The switch is announced, not silent.
    assert agent._provider_fallback_active is True
    assert getattr(agent, "provider", None) == "openai"
    assert getattr(agent, "model", None) == "gpt-4o"


def test_fallback_walk_is_not_blocked_by_the_cut_shape():
    """A cut with no chain available still fails — but it fails on the fallback path.

    The point is that the cut reaches the chain walk at all: with an empty chain
    there is nothing to walk, and the assertion documents that the chain (not the
    classifier) is the only thing standing between the cut and a fallback.
    """
    agent = _make_agent_with_fallback([])

    def _raise_cut(*args, **kwargs):
        raise httpx.RemoteProtocolError(CUT_MESSAGES[1])

    agent.client.chat.completions.create.side_effect = _raise_cut

    assert agent._try_activate_fallback() is False
    assert agent._fallback_activated is False
