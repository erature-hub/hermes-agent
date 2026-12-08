"""The runtime cap a card on a SHARED LOCAL inference server gets by default.

Covers the defect behind t_5e5eff79: an unbounded card worker on the local
llama-server held a 233,878-token KV slot and starved the ``aisuite-pr-triage``
cron lane on the same server. The card's own cap must always win.
"""

from __future__ import annotations

import sqlite3

import pytest

from hermes_cli import kanban_shared_server_runtime as ssr


LOCAL_SHARED_CONFIG = {
    "model": {
        "default": "unsloth/Qwen4-35B-A3B-GGUF",
        "provider": "unsloth",
        "base_url": "http://127.0.0.1:8888/v1",
    },
    "providers": {
        "unsloth": {
            "base_url": "http://127.0.0.1:8888/v1",
            "default_model": "unsloth/Qwen4-35B-A3B-GGUF",
        },
    },
}

CLOUD_PROXY_CONFIG = {
    "model": {
        "default": "minimax-m3.1-flash:cloud",
        "provider": "ollama",
        "base_url": "http://127.0.0.1:11434/v1",
    },
    "providers": {
        "ollama": {
            "base_url": "http://127.0.0.1:11434/v1",
            "default_model": "minimax-m3.1-flash:cloud",
        },
    },
}

REMOTE_CONFIG = {
    "model": {
        "default": "anthropic/claude",
        "provider": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
    },
    "providers": {"anthropic": {"base_url": "https://api.anthropic.com/v1"}},
}


@pytest.mark.parametrize(
    "config,expected",
    [
        (LOCAL_SHARED_CONFIG, "unsloth"),
        (CLOUD_PROXY_CONFIG, None),
        (REMOTE_CONFIG, None),
        ({}, None),
        ("not-a-dict", None),
    ],
)
def test_shared_server_provider_detects_only_local_non_cloud_models(config, expected):
    assert ssr.shared_server_provider(config) == expected


def test_cloud_model_through_a_loopback_proxy_is_not_a_shared_server():
    """A ``:cloud`` model holds no local KV cache, so it is not exposed."""
    assert ssr.shared_server_provider(CLOUD_PROXY_CONFIG) is None


def test_loopback_host_variants_are_local():
    for base_url in ("http://127.0.0.1:8888/v1", "http://localhost:8888/v1", "http://[::1]:8888/v1"):
        config = {
            "model": {"default": "local/gguf", "provider": "p"},
            "providers": {"p": {"base_url": base_url}},
        }
        assert ssr.shared_server_provider(config) == "p", base_url


def _board() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE tasks (id TEXT PRIMARY KEY, assignee TEXT, max_runtime_seconds INTEGER)"
    )
    return conn


def test_default_is_applied_when_the_card_carried_none():
    conn = _board()
    conn.execute("INSERT INTO tasks VALUES ('t1', 'vox', NULL)")
    applied = ssr.apply_shared_server_runtime_default(
        conn, "t1", "vox", cap_seconds=2700)
    assert applied == 2700
    assert conn.execute("SELECT max_runtime_seconds FROM tasks WHERE id='t1'").fetchone()[0] == 2700


def test_the_cards_own_cap_always_wins():
    conn = _board()
    conn.execute("INSERT INTO tasks VALUES ('t1', 'vox', 900)")
    assert ssr.apply_shared_server_runtime_default(conn, "t1", "vox", cap_seconds=2700) is None
    assert conn.execute("SELECT max_runtime_seconds FROM tasks WHERE id='t1'").fetchone()[0] == 900


def test_an_explicit_zero_cap_is_not_overwritten():
    """0 is the explicit opt-out; the default must not fill it in."""
    conn = _board()
    conn.execute("INSERT INTO tasks VALUES ('t1', 'vox', 0)")
    assert ssr.apply_shared_server_runtime_default(conn, "t1", "vox", cap_seconds=2700) is None
    assert conn.execute("SELECT max_runtime_seconds FROM tasks WHERE id='t1'").fetchone()[0] == 0


def test_no_assignee_applies_nothing():
    conn = _board()
    conn.execute("INSERT INTO tasks VALUES ('t1', NULL, NULL)")
    assert ssr.apply_shared_server_runtime_default(conn, "t1", None, cap_seconds=2700) is None
    assert conn.execute("SELECT max_runtime_seconds FROM tasks WHERE id='t1'").fetchone()[0] is None


def test_profile_uses_shared_local_server_reads_the_profile_config(tmp_path, monkeypatch):
    profile_dir = tmp_path / "profiles" / "vox"
    profile_dir.mkdir(parents=True)
    (profile_dir / "config.yaml").write_text(
        "model:\n"
        "  default: unsloth/Qwen4-35B-A3B-GGUF\n"
        "  provider: unsloth\n"
        "providers:\n"
        "  unsloth:\n"
        "    base_url: http://127.0.0.1:8888/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "hermes_cli.profiles.get_profile_dir", lambda name: profile_dir)
    assert ssr.profile_uses_shared_local_server("vox") is True
    assert ssr.shared_server_max_runtime_seconds("vox") == ssr.DEFAULT_SHARED_SERVER_MAX_RUNTIME_SECONDS


def test_profile_uses_shared_local_server_is_false_for_a_missing_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.profiles.get_profile_dir",
        lambda name: tmp_path / "profiles" / name,
    )
    assert ssr.profile_uses_shared_local_server("ghost") is False
    assert ssr.shared_server_max_runtime_seconds("ghost") is None


def test_an_unreadable_profile_config_does_not_raise(tmp_path, monkeypatch):
    """A broken profile config must not crash the dispatch tick."""
    profile_dir = tmp_path / "profiles" / "vox"
    profile_dir.mkdir(parents=True)
    (profile_dir / "config.yaml").write_text("model: [this: is: not: valid\n", encoding="utf-8")
    monkeypatch.setattr(
        "hermes_cli.profiles.get_profile_dir", lambda name: profile_dir)
    assert ssr.profile_uses_shared_local_server("vox") is False
