"""The :8066 native slash-command server is owned by one adapter, started on connect, and stopped.

Contract:
S1 The bot that owns the port starts the native slash server on connect, on the documented port.
S2 Every other bot leaves the port alone (one Mattermost webhook, so a second bind is EADDRINUSE).
S3 ``disconnect`` cleans the runner up and drops the adapter from the live-adapter registry.
S4 ``replace`` (plugin hot reload) cleans the previous runner up before installing the new one.
S5 The handler tables route every built-in command and button op, and a failing one answers instead
   of returning a 500 to the Mattermost webhook.
"""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.mattermost import adapter as adapter_module
from plugins.platforms.mattermost.adapter import MattermostAdapter

REGISTRY_ATTR = "_hermes_mattermost_adapters"
SLASH_SERVER = Path(adapter_module.__file__).with_name("slash_server.py")


class _FakeRunner:
    """Stands in for ``web.AppRunner``: records the port it bound and whether it was cleaned up."""

    def __init__(self, port: int):
        self.port = port
        self.cleaned_up = False
        self.cleanup_calls = 0

    async def cleanup(self) -> None:
        self.cleaned_up = True
        self.cleanup_calls += 1


@pytest.fixture
def registry():
    """Install a fresh process-global live-adapter registry and restore the previous one afterwards."""
    previous = getattr(sys, REGISTRY_ATTR, None)
    reg = {"by_username": {}, "by_user_id": {}}
    setattr(sys, REGISTRY_ATTR, reg)
    yield reg
    if previous is None:
        delattr(sys, REGISTRY_ATTR)
    else:
        setattr(sys, REGISTRY_ATTR, previous)


@pytest.fixture
def started_runners(monkeypatch):
    """Replace the by-path import of slash_server.py so no socket is ever bound."""
    runners: list[_FakeRunner] = []

    async def start_slash_server(port: int):
        runner = _FakeRunner(port)
        runners.append(runner)
        return runner

    monkeypatch.setattr(adapter_module, "_load_native_slash_server",
                        lambda: SimpleNamespace(start_slash_server=start_slash_server))
    return runners


def _adapter(username: str = "era", user_id: str = "era_bot_id") -> MattermostAdapter:
    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="test-token",
                                               extra={"url": "https://mm.example.com"}))
    adapter._bot_user_id, adapter._bot_username = user_id, username
    return adapter


@pytest.mark.asyncio
async def test_connect_starts_the_native_slash_server_and_disconnect_cleans_it_up(
        registry, started_runners, monkeypatch):
    """Contract: S1, S3"""
    adapter = _adapter()

    async def users_me(path):
        assert path == "users/me"
        return {"id": "era_bot_id", "username": "era"}

    monkeypatch.setattr(adapter, "_api_get", users_me)
    monkeypatch.setattr(adapter, "_ws_loop", lambda: _never_ends())

    try:
        assert await adapter.connect() is True
        assert len(started_runners) == 1, started_runners
        assert started_runners[0].port == adapter_module._SLASH_SERVER_PORT == 8066
        assert adapter._slash_runner is started_runners[0]
        assert registry["by_username"]["era"] is adapter
        assert registry["by_user_id"]["era_bot_id"] is adapter

        await adapter.disconnect()
        assert started_runners[0].cleaned_up is True
        assert adapter._slash_runner is None
        assert "era" not in registry["by_username"]
        assert "era_bot_id" not in registry["by_user_id"]
    finally:
        if adapter._session is not None and not adapter._session.closed:
            await adapter._session.close()


@pytest.mark.asyncio
async def test_a_bot_that_does_not_own_the_port_starts_no_slash_server(
        registry, started_runners, monkeypatch):
    """Contract: S2"""
    adapter = _adapter(username="hermes-bot", user_id="bot_user_id")

    async def users_me(_path):
        return {"id": "bot_user_id", "username": "hermes-bot"}

    monkeypatch.setattr(adapter, "_api_get", users_me)
    monkeypatch.setattr(adapter, "_ws_loop", lambda: _never_ends())

    try:
        assert await adapter.connect() is True
        assert started_runners == []
        assert adapter._slash_runner is None
        # The adapter is still reachable by name: only the port is exclusive.
        assert registry["by_username"]["hermes-bot"] is adapter
        await adapter.disconnect()
        assert "hermes-bot" not in registry["by_username"]
    finally:
        if adapter._session is not None and not adapter._session.closed:
            await adapter._session.close()


@pytest.mark.asyncio
async def test_replace_cleans_the_previous_runner_up_before_installing_the_next(
        registry, started_runners):
    """Contract: S4"""
    adapter = _adapter()

    await adapter._start_native_slash_server()
    first = adapter._slash_runner
    assert first is started_runners[0]

    await adapter._start_native_slash_server(replace=True)
    assert first.cleaned_up is True
    assert adapter._slash_runner is started_runners[1]
    assert len(started_runners) == 2

    await adapter._start_native_slash_server()  # already running: no third bind
    assert len(started_runners) == 2


@pytest.mark.asyncio
async def test_a_missing_slash_server_module_leaves_the_transport_connected(registry, monkeypatch):
    """A transport that cannot serve slash commands must still connect."""
    adapter = _adapter()
    monkeypatch.setattr(adapter_module, "_load_native_slash_server", lambda: None)

    await adapter._start_native_slash_server()

    assert adapter._slash_runner is None


async def _never_ends() -> None:
    """Stand-in for the WebSocket loop: a task that outlives connect() until it is cancelled."""
    import asyncio

    await asyncio.Event().wait()


# ---------------------------------------------------------------------------
# Contract S5 — the handler tables
# ---------------------------------------------------------------------------

@pytest.fixture(name="slash_server")
def slash_server_module():
    """Import the listener module by path, the way the adapter does."""
    spec = importlib.util.spec_from_file_location("mattermost_slash_server_under_test", SLASH_SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeRequest:
    """The subset of ``web.Request`` the two handlers touch."""

    def __init__(self, method: str = "POST", form: dict | None = None, body: object = None,
                 session: object = None):
        self.method = method
        self._form = form or {}
        self._body = body
        self.app = {"http_session": session}

    async def post(self) -> dict:
        return self._form

    @property
    def query(self) -> dict:
        return self._form

    async def json(self) -> object:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def _payload(response) -> dict:
    return json.loads(response.text)


@pytest.mark.asyncio
async def test_the_kanban_command_replies_in_channel_with_its_buttons(slash_server, monkeypatch):
    """Contract: S5 — the /kanban entry of the dispatch table."""
    monkeypatch.setattr(slash_server, "_query_kanban",
                        lambda text: (f"BOARD:{text}", [{"text": "buttons"}]))

    response = await slash_server._slash_handler(
        _FakeRequest(form={"command": "/kanban", "text": "blocked", "user_name": "alice"}))

    assert _payload(response) == {"response_type": "in_channel", "username": "Erature Command",
                                  "text": "BOARD:blocked", "attachments": [{"text": "buttons"}]}


@pytest.mark.asyncio
async def test_an_unrouted_command_falls_through_to_the_hermes_router(slash_server, monkeypatch):
    """Contract: S5 — a Hermes session command is handed to the agent, not answered as unknown."""
    routed = []

    async def dispatch_hermes_command(session, form, cmd, text, user_name):
        routed.append((cmd, text))

    monkeypatch.setattr(slash_server, "_dispatch_hermes_command", dispatch_hermes_command)

    response = await slash_server._slash_handler(
        _FakeRequest(form={"command": "/hstatus", "text": "", "user_name": "alice"}))

    assert routed == [("hstatus", "")]
    assert _payload(response)["text"] == "Unknown slash command `/hstatus`."


@pytest.mark.asyncio
async def test_a_failing_command_answers_with_an_error_instead_of_a_500(slash_server, monkeypatch):
    """Contract: S5 — one broken command must not take out Mattermost's webhook."""
    def explode(_text):
        raise RuntimeError("board is locked")

    monkeypatch.setattr(slash_server, "_query_kanban", explode)

    response = await slash_server._slash_handler(
        _FakeRequest(form={"command": "/kanban", "text": "", "user_name": "alice"}))

    body = _payload(response)
    assert body["response_type"] == "in_channel"
    assert "board is locked" in body["text"]


@pytest.mark.asyncio
async def test_a_button_click_answers_with_an_in_place_update(slash_server, monkeypatch):
    """Contract: S5 — the /actions entry of the dispatch table."""
    monkeypatch.setattr(slash_server, "_query_kanban", lambda text: (f"BOARD:{text}", []))

    response = await slash_server._actions_handler(
        _FakeRequest(body={"context": {"op": "kanban_view", "filter": "running"}}))

    assert _payload(response) == {"update": {"message": "BOARD:running"}}


@pytest.mark.asyncio
async def test_a_malformed_button_body_still_shows_the_board(slash_server, monkeypatch):
    """Contract: S5 — an unparseable body is an empty context, not a failed click."""
    monkeypatch.setattr(slash_server, "_query_kanban", lambda text: (f"BOARD:{text}", []))

    response = await slash_server._actions_handler(_FakeRequest(body=ValueError("not json")))

    assert _payload(response) == {"update": {"message": "BOARD:"}}
