"""Tests for the cron lane fast-fail health gate on a shared local server.

The defect: the ``aisuite-pr-triage`` lane spent 81 minutes and 9 API calls
rediscovering that its local inference server was wedged. A wedged local
server fails every client, so the lane should refuse to start in seconds.
"""

from __future__ import annotations

import email.message
from typing import cast

import pytest

from cron.local_provider_health import (
    _models_probe_url,
    local_server_health_reason,
    probe_local_server,
    shared_local_endpoint,
)


# --- endpoint selection -------------------------------------------------


def test_shared_local_endpoint_uses_job_base_url():
    job = {"model": "unsloth/Qwen4-35B-A3B-GGUF", "base_url": "http://127.0.0.1:8888/v1"}
    assert shared_local_endpoint(job, {}) == "http://127.0.0.1:8888/v1"


def test_shared_local_endpoint_falls_back_to_provider_entry():
    cfg = {"providers": {"unsloth": {"base_url": "http://127.0.0.1:8888/v1"}}}
    job = {"model": "unsloth/Qwen4-35B-A3B-GGUF", "provider": "unsloth"}
    assert shared_local_endpoint(job, cfg) == "http://127.0.0.1:8888/v1"


@pytest.mark.parametrize("base_url", [
    "http://127.0.0.1:8888/v1",
    "http://localhost:8888/v1",
    "http://[::1]:8888/v1",
])
def test_loopback_endpoints_count_as_local(base_url):
    assert shared_local_endpoint({"model": "m", "base_url": base_url}, {}) == base_url


@pytest.mark.parametrize("base_url", [
    "https://api.example.com/v1",
    "http://10.0.0.5:8888/v1",
    "http://192.168.1.20:11434/v1",
])
def test_non_loopback_endpoints_are_not_local(base_url):
    assert shared_local_endpoint({"model": "m", "base_url": base_url}, {}) is None


def test_cloud_model_through_local_proxy_is_not_exposed():
    """A ``:cloud`` model proxied locally holds no local KV cache."""
    job = {"model": "minimax-m3.1-flash:cloud", "base_url": "http://127.0.0.1:11434/v1"}
    assert shared_local_endpoint(job, {}) is None


def test_job_without_base_url_or_provider_entry_is_not_local():
    assert shared_local_endpoint({"model": "m"}, {}) is None
    assert shared_local_endpoint({"model": "m", "provider": "nope"}, {}) is None
    assert shared_local_endpoint(cast(dict, "not-a-dict"), {}) is None


# --- probe URL construction ---------------------------------------------


@pytest.mark.parametrize("base_url,expected", [
    ("http://127.0.0.1:8888/v1", "http://127.0.0.1:8888/v1/models"),
    ("http://127.0.0.1:8888/v1/", "http://127.0.0.1:8888/v1/models"),
    ("http://127.0.0.1:8888", "http://127.0.0.1:8888/v1/models"),
    ("http://127.0.0.1:8888/v1/models", "http://127.0.0.1:8888/v1/models"),
])
def test_models_probe_url(base_url, expected):
    assert _models_probe_url(base_url) == expected


def test_probe_url_of_empty_base_url_is_none():
    assert _models_probe_url("") is None
    assert _models_probe_url("   ") is None


# --- the probe itself ---------------------------------------------------


def test_probe_reports_dead_server_as_not_answering():
    # Port 1 on loopback: connection refused, the canonical "wedged" shape.
    assert probe_local_server("http://127.0.0.1:1/v1", timeout=2.0) is False


def test_probe_treats_an_http_error_status_as_answering():
    """A 401/404 proves the server is UP — only transport failures are 'down'."""
    import urllib.error

    class _Resp:
        status = 401

        def read(self, _n=1):
            return b""

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _raise_http_error(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            "http://127.0.0.1:8888/v1/models", 401, "unauth", email.message.Message(), None)

    import urllib.request

    original = urllib.request.urlopen
    urllib.request.urlopen = _raise_http_error
    try:
        assert probe_local_server("http://127.0.0.1:8888/v1", timeout=2.0) is True
    finally:
        urllib.request.urlopen = original


# --- the gate verdict ---------------------------------------------------


def test_gate_blocks_when_the_local_server_does_not_answer():
    job = {"model": "unsloth/Qwen4-35B-A3B-GGUF", "base_url": "http://127.0.0.1:8888/v1"}
    reason = local_server_health_reason(job, {}, probe=lambda _url: False)
    assert reason is not None
    # The reason must NAME the endpoint and the remedy, not just say "failed".
    assert "127.0.0.1:8888" in reason
    assert "provider" in reason


def test_gate_passes_when_the_local_server_answers():
    job = {"model": "unsloth/Qwen4-35B-A3B-GGUF", "base_url": "http://127.0.0.1:8888/v1"}
    assert local_server_health_reason(job, {}, probe=lambda _url: True) is None


def test_gate_does_not_probe_a_cloud_provider():
    """A transient cloud blip is the provider's business, not this gate's."""
    job = {"model": "minimax-m3.1-flash:cloud", "base_url": "https://api.example.com/v1"}
    called = []

    def _probe(url):
        called.append(url)
        return False

    assert local_server_health_reason(job, {}, probe=_probe) is None
    assert called == []


def test_gate_fails_open_when_the_probe_raises():
    """A probe that errors is not a verdict — the lane must still run."""

    def _boom(_url):
        raise RuntimeError("probe exploded")

    job = {"model": "unsloth/Qwen4-35B-A3B-GGUF", "base_url": "http://127.0.0.1:8888/v1"}
    assert local_server_health_reason(job, {}, probe=_boom) is None


def test_gate_ignores_a_non_local_endpoint_entirely():
    job = {"model": "m", "base_url": "https://api.example.com/v1"}
    called = []

    def _probe(url):
        called.append(url)
        return False

    assert local_server_health_reason(job, {}, probe=_probe) is None
    assert called == []
