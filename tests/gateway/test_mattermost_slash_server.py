"""The :8066 native slash-command server is owned by one adapter, started on connect, and stopped.

Contract:
S1 The bot that owns the port starts the native slash server on connect, on the documented port.
S2 Every other bot leaves the port alone (one Mattermost webhook, so a second bind is EADDRINUSE).
S3 ``disconnect`` cleans the runner up and drops the adapter from the live-adapter registry.
S4 ``replace`` (plugin hot reload) cleans the previous runner up before installing the new one.
S5 The handler tables route every built-in command and button op, and a failing one answers instead
   of returning a 500 to the Mattermost webhook.
S6 Every request is authenticated with the shared integration secret before any handler runs, so a
   caller that cannot present it neither reads nor writes the board. The secret reaches the server
   inside the registered webhook URLs, and Mattermost's own command token is accepted as well.
"""
import importlib.util
import json
import sqlite3
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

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


# ---------------------------------------------------------------------------
# Contract S6 — every :8066 request is authenticated before any handler runs
# ---------------------------------------------------------------------------

# 26 chars of [a-z0-9]: the shape Mattermost's own command Token field requires, so the same
# value can be pasted into a hand-registered command and come back as the form's ``token``.
_SECRET = "".join(("slash", "integration", "seam")) + "0" * 6


def _fake_secrets(secret: str, token: str = "mattermost-bot-token"):
    """A ``get_scoped_secret`` stand-in: profile scope answered from the test, not the host."""

    def _scoped(name, default=None, **_kwargs):
        if name == "MATTERMOST_SLASH_SECRET":
            return secret
        if name == "MATTERMOST_TOKEN":
            return token
        return default

    return _scoped


@pytest.fixture(name="shared_secret")
def shared_secret_fixture(slash_server, monkeypatch):
    """Configure the listener with a known secret the way the profile secret scope would."""
    monkeypatch.setattr(slash_server, "get_scoped_secret", _fake_secrets(_SECRET))
    return _SECRET


class _NullSession:
    """Stands in for the aiohttp client session: no board or Hindsight path uses it here."""

    closed = False

    async def close(self) -> None:
        self.closed = True


@asynccontextmanager
async def _served(module):
    """Run the real application (middleware included) on a real loopback socket."""
    client = TestClient(TestServer(module._build_app(_NullSession())))
    await client.start_server()
    try:
        yield client
    finally:
        await client.close()


def _board(tmp_path, cards=()):
    """A ``kanban.db`` with just the columns these handlers touch."""
    db = tmp_path / "kanban.db"
    conn = sqlite3.connect(str(db))
    try:
        conn.execute(
            "CREATE TABLE tasks (id TEXT PRIMARY KEY, title TEXT, body TEXT, assignee TEXT, "
            "status TEXT, priority INTEGER, created_by TEXT, created_at INTEGER, "
            "consecutive_failures INTEGER DEFAULT 0, claim_lock TEXT, claim_expires INTEGER, "
            "worker_pid INTEGER, last_failure_error TEXT)"
        )
        for card_id, title, status, assignee in cards:
            conn.execute(
                "INSERT INTO tasks (id, title, status, assignee, priority, created_at) "
                "VALUES (?, ?, ?, ?, 2, 0)",
                (card_id, title, status, assignee),
            )
        conn.commit()
    finally:
        conn.close()
    return db


def _rows(db):
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return conn.execute("SELECT id, status FROM tasks ORDER BY id").fetchall()
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_every_route_refuses_a_request_that_cannot_present_the_secret(
        slash_server, shared_secret, tmp_path, monkeypatch):
    """Contract: S6 — the refusal is the middleware's, so it covers every route and method."""
    monkeypatch.setattr(slash_server, "_KANBAN_DB", _board(tmp_path))

    async with _served(slash_server) as client:
        # Read each body before the next request: one pooled connection serves all three.
        answered = []
        for request in (
            lambda: client.get("/slash", params={"text": "/health"}),
            lambda: client.post("/slash", data={"command": "/kanban", "text": ""}),
            lambda: client.post("/actions", json={"context": {"op": "kanban_view"}}),
        ):
            response = await request()
            answered.append((response.status, (await response.text()).lower()))

    assert [status for status, _body in answered] == [401, 401, 401]
    for _status, body in answered:
        assert "secret" in body


@pytest.mark.asyncio
async def test_a_refused_dispatch_never_touches_the_board(
        slash_server, shared_secret, tmp_path, monkeypatch):
    """Contract: S6 — the write path is behind the gate, not merely reported as failed."""
    db = _board(tmp_path)
    monkeypatch.setattr(slash_server, "_KANBAN_DB", db)

    async with _served(slash_server) as client:
        response = await client.post(
            "/slash",
            data={"command": "/dispatch", "text": "@cypher high Break the listener", "user_name": "mallory"},
        )

    assert response.status == 401
    assert _rows(db) == []


@pytest.mark.asyncio
async def test_a_refused_click_cannot_archive_a_card(slash_server, shared_secret, tmp_path, monkeypatch):
    """Contract: S6 — /actions is the other write path, and it is gated the same way."""
    db = _board(tmp_path, cards=[("t_c0ffee", "Keep me", "ready", "cypher")])
    monkeypatch.setattr(slash_server, "_KANBAN_DB", db)

    async with _served(slash_server) as client:
        response = await client.post(
            "/actions", json={"context": {"op": "kanban_cancel_card", "card_id": "t_c0ffee"}},
        )

    assert response.status == 401
    assert _rows(db) == [("t_c0ffee", "ready")]


@pytest.mark.asyncio
async def test_a_valid_secret_still_dispatches_a_card(slash_server, shared_secret, tmp_path, monkeypatch):
    """Contract: S6 — the gate does not break a correctly configured Mattermost."""
    db = _board(tmp_path)
    monkeypatch.setattr(slash_server, "_KANBAN_DB", db)

    async with _served(slash_server) as client:
        response = await client.post(
            "/slash",
            params={"secret": shared_secret},
            data={"command": "/dispatch", "text": "@cypher high Harden the slash listener",
                  "user_name": "alice"},
        )
        status, body = response.status, await response.json()

    assert status == 200
    assert body["response_type"] == "in_channel"
    assert "Dispatched Kanban Card" in body["text"]
    assert [row[1] for row in _rows(db)] == ["ready"]


@pytest.mark.asyncio
async def test_a_wrong_secret_is_refused_like_no_secret_at_all(
        slash_server, shared_secret, tmp_path, monkeypatch):
    """Contract: S6 — a near-miss is not a credential."""
    db = _board(tmp_path)
    monkeypatch.setattr(slash_server, "_KANBAN_DB", db)

    async with _served(slash_server) as client:
        response = await client.post(
            "/slash",
            params={"secret": shared_secret[:-1]},
            data={"command": "/dispatch", "text": "@cypher high Get in", "user_name": "mallory"},
        )

    assert response.status == 401
    assert _rows(db) == []


@pytest.mark.asyncio
async def test_mattermosts_own_command_token_is_accepted_as_the_credential(
        slash_server, shared_secret, tmp_path, monkeypatch):
    """Contract: S6 — a hand-registered command whose Token holds the secret still works.

    Mattermost sends that token back in the form payload, so the operator never has to edit the
    request URL by hand: the two configuration fields just have to agree.
    """
    db = _board(tmp_path)
    monkeypatch.setattr(slash_server, "_KANBAN_DB", db)

    async with _served(slash_server) as client:
        response = await client.post(
            "/slash",
            data={"command": "/kanban", "text": "", "token": shared_secret, "user_name": "alice"},
        )
        status, body = response.status, await response.json()

    assert status == 200
    assert "Hermes Kanban Board" in body["text"]


@pytest.mark.asyncio
async def test_the_secret_can_also_arrive_in_a_header(slash_server, shared_secret, tmp_path, monkeypatch):
    """Contract: S6 — an operator probe (curl, a monitor) uses the header, not a URL it must edit."""
    db = _board(tmp_path)
    monkeypatch.setattr(slash_server, "_KANBAN_DB", db)

    async with _served(slash_server) as client:
        response = await client.post(
            "/slash",
            headers={"X-Hermes-Slash-Secret": shared_secret},
            data={"command": "/kanban", "text": ""},
        )

    assert response.status == 200


@pytest.mark.asyncio
async def test_an_unconfigured_listener_refuses_everything(slash_server, tmp_path, monkeypatch):
    """Contract: S6 — no secret in the profile scope means no access, never open access."""
    db = _board(tmp_path)
    monkeypatch.setattr(slash_server, "_KANBAN_DB", db)
    monkeypatch.setattr(slash_server, "get_scoped_secret", _fake_secrets(""))

    async with _served(slash_server) as client:
        response = await client.post(
            "/slash",
            headers={"X-Hermes-Slash-Secret": _SECRET},
            data={"command": "/dispatch", "text": "@cypher high Anything at all", "user_name": "mallory"},
        )

    assert response.status == 401
    assert _rows(db) == []


def test_the_registered_urls_and_every_button_carry_the_secret(slash_server, shared_secret):
    """Contract: S6 — the credential reaches the server through what we register, not by hand."""
    assert slash_server._slash_webhook_url().endswith(f"/slash?secret={_SECRET}")
    buttons = slash_server._kanban_action_attachments("ready")[0]["actions"]
    assert buttons, "the board renders no buttons to check"
    assert all(action["integration"]["url"].endswith(f"/actions?secret={_SECRET}") for action in buttons)


class _FakeResponse:
    """A response context manager good enough for ``async with session.get(...)``."""

    def __init__(self, status: int = 200, payload=None, headers=None):
        self.status = status
        self._payload = payload
        self.headers = headers or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def json(self):
        return self._payload

    async def read(self):
        return b""


def _fake_sync_session(commands):
    """A Mattermost stand-in that records what the sync would register."""
    calls = SimpleNamespace(gets=[], posts=[], puts=[])

    def _get(url, **kwargs):
        calls.gets.append(url)
        if url.endswith("/api/v4/teams"):
            return _FakeResponse(200, [{"id": "team1"}])
        if url.endswith("/api/v4/commands"):
            return _FakeResponse(200, commands)
        raise AssertionError(f"unexpected GET {url}")

    def _post(url, **kwargs):
        calls.posts.append((url, kwargs.get("json") or {}))
        return _FakeResponse(201, {})

    def _put(url, **kwargs):
        calls.puts.append((url, kwargs.get("json") or {}))
        return _FakeResponse(200, {})

    return SimpleNamespace(get=_get, post=_post, put=_put), calls


@pytest.fixture(name="no_sync_delay")
def no_sync_delay_fixture(slash_server, monkeypatch):
    """The command-menu sync waits two seconds for the gateway to settle; tests do not."""

    async def _sleep(_seconds):
        return None

    monkeypatch.setattr(slash_server, "asyncio", SimpleNamespace(sleep=_sleep))


@pytest.mark.asyncio
async def test_the_sync_registers_a_secret_bearing_url(slash_server, shared_secret, no_sync_delay):
    """Contract: S6 — a command registered without the secret would be dead on arrival."""
    session, calls = _fake_sync_session(commands=[])

    registered = await slash_server.sync_hermes_slash_commands(session)

    assert registered > 0
    assert calls.posts, "the sync registered nothing"
    assert {payload["url"] for _url, payload in calls.posts} == {slash_server._slash_webhook_url()}


@pytest.mark.asyncio
async def test_the_sync_writes_nothing_when_no_secret_is_configured(
        slash_server, no_sync_delay, monkeypatch):
    """Contract: S6 — without a secret the listener is dark, so do not overwrite a live registration."""
    monkeypatch.setattr(slash_server, "get_scoped_secret", _fake_secrets(""))
    session, calls = _fake_sync_session(commands=[])

    assert await slash_server.sync_hermes_slash_commands(session) == 0
    assert calls.gets == [] and calls.posts == [] and calls.puts == []
