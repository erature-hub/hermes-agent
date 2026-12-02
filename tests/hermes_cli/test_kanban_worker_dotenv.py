"""A kanban worker spawned as ``python -m`` must load the user's ``.env`` itself.

The worker has no console-script entrypoint, so nothing on its path runs the
startup env load ``hermes_cli.main`` performs. Without it, every ``${env:VAR}``
reference in a profile config resolves to the LITERAL placeholder text, and a
worker that touches the ``github`` or ``hindsight`` MCP server then fails auth.
"""

import importlib
import sys

import pytest

from hermes_cli import env_loader

WORKER_MODULE = "hermes_cli.kanban_worker_client"


@pytest.fixture()
def fresh_worker():
    """Import the worker module from scratch, so its import-time work actually runs."""

    def _import():
        sys.modules.pop(WORKER_MODULE, None)
        return importlib.import_module(WORKER_MODULE)

    try:
        yield _import
    finally:
        sys.modules.pop(WORKER_MODULE, None)


def test_the_worker_loads_the_user_dotenv_on_import(fresh_worker, monkeypatch):
    calls = []
    monkeypatch.setattr(env_loader, "load_hermes_dotenv", lambda **kw: calls.append(kw) or [])

    fresh_worker()

    assert calls, (
        "a worker spawned as `python -m` gets no console-script env load; it must perform "
        "one itself, before any config or tool registry is read"
    )


def test_an_unreadable_dotenv_degrades_the_worker_instead_of_breaking_import(
    fresh_worker, monkeypatch, capsys
):
    """The failure path reports through ``sys.stderr``.

    That is the whole reason the load sits below ``import sys``: run it above the
    stdlib imports and an unreadable ``.env`` raises ``NameError`` while reporting
    the original error -- a worker that cannot start at all, instead of one that
    runs degraded exactly as it did before the load existed.
    """

    def _unreadable(**_kw):
        raise OSError("HERMES_HOME is unreadable")

    monkeypatch.setattr(env_loader, "load_hermes_dotenv", _unreadable)

    module = fresh_worker()

    assert module.OWNER_WAIT_S > 0, "the module must finish importing"
    assert "could not load the user dotenv" in capsys.readouterr().err


def test_a_managed_worker_does_not_redo_the_owners_dependency_probe():
    """The owner already prepared this profile's environment before spawning."""
    from gateway.session_managed_worker import _env_without_lazy_installs

    env = _env_without_lazy_installs({"HERMES_HOME": "/tmp/profile"})

    assert env["HERMES_DISABLE_LAZY_INSTALLS"] == "1"
    assert env["HERMES_HOME"] == "/tmp/profile", "the profile home must survive unchanged"

    inherited = _env_without_lazy_installs(None)

    assert inherited["HERMES_DISABLE_LAZY_INSTALLS"] == "1"
    assert "PATH" in inherited, "`None` still means 'inherit the parent env', just with the flag"
