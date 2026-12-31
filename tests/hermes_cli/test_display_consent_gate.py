"""Consent-lease gate tests for Bot Screen (Erature vault B3 / G5 / R6 / R7).

Exercises ``bots.desktop.consent``, ``display.observe``, ``_consume_display_ticket``,
``/api/display/ws``, and ``_bridge`` / ``RfbClientFilter`` against a real loopback HTTP server
implementing the vault B2 live-lease contract.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from bots.desktop import consent, lease, rfb_filter, runtime
from hermes_cli.dashboard_auth import ws_tickets
from hermes_cli.web_routers import display
from tests.bot_desktop_lease import reset_lease
from tests.waiting import async_wait_until

_KEY_EVENT = b"\x04\x01\x00\x00\x00\x00\x00\x61"
_POINTER_EVENT = b"\x05\x01\x00\x10\x00\x10"
_FBUR = b"\x03\x00" + b"\x00" * 8
_HANDSHAKE = b"RFB 003.008\n\x01\x00"
_TEST_TOKEN = "tg1.eyJ0aWQiOiJhY21lIiwiZ3ciOiJndy1hY21lIn0.test-signature-value"


class _FakeB2Server:
    """Thread-safe loopback mock implementing the exact B2 live-lease HTTP contract."""

    def __init__(self, *, expected_token: str = _TEST_TOKEN) -> None:
        self.expected_token = expected_token
        self.lock = threading.Lock()
        self.leases: dict[str, dict[str, Any]] = {}
        self.requests: list[dict[str, Any]] = []
        self.delay_s = 0.0
        self.override_response: tuple[int, dict[str, Any] | str, dict[str, str]] | None = None
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                qs = parse_qs(parsed.query)
                token = self.headers.get("X-Erature-Gateway-Token", "")
                with parent.lock:
                    parent.requests.append(
                        {
                            "path": parsed.path,
                            "query": qs,
                            "has_token": bool(token),
                            "token_matches": token == parent.expected_token,
                        }
                    )
                    delay = parent.delay_s
                    override = parent.override_response
                if delay > 0:
                    # The slow upstream IS the stand-in: delay_s simulates B2 trickling (or stalling).
                    time.sleep(delay)  # health: allow HX013 -- the delay is the behaviour under test
                if override is not None:
                    status, body, extra_headers = override
                    self._send(status, body, extra_headers)
                    return
                if not token or token != parent.expected_token:
                    self._send(401, {"detail": {"reason": "token_signature_invalid"}})
                    return
                parts = parsed.path.split("/")
                # /api/remote/gateway/leases/{lease_id}/live
                if (
                    len(parts) != 7
                    or parts[:5] != ["", "api", "remote", "gateway", "leases"]
                    or parts[6] != "live"
                ):
                    self._send(404, {"detail": {"reason": "not_found"}})
                    return
                lease_id = parts[5]
                tid = (qs.get("tenant_id") or [""])[0]
                gid = (qs.get("gateway_id") or [""])[0]
                if not tid or not gid:
                    self._send(422, {"detail": {"reason": "missing_binding"}})
                    return
                with parent.lock:
                    rec = parent.leases.get(lease_id)
                if rec is None or rec["tenant_id"] != tid or rec["gateway_id"] != gid:
                    self._send(404, {"detail": {"reason": "no_lease"}})
                    return
                if not rec.get("live"):
                    self._send(
                        409,
                        {
                            "detail": {
                                "reason": rec.get("reason", "human_has_control"),
                                "live": False,
                                "state": rec.get("state", "revoked"),
                            }
                        },
                    )
                    return
                self._send(200, dict(rec["payload"]))

            def _send(
                self,
                status: int,
                body: dict[str, Any] | str,
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                raw = (
                    body.encode("utf-8")
                    if isinstance(body, str)
                    else json.dumps(body).encode("utf-8")
                )
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in (extra_headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def put_lease(
        self,
        lease_id: str = "lease_0123456789abcdef",
        *,
        tenant_id: str = "acme",
        gateway_id: str = "gw-acme",
        scopes: list[str] | None = None,
        live: bool = True,
        state: str = "active",
        reason: str = "human_has_control",
        ttl_s: float = 600.0,
        payload_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        exp = time.time() + ttl_s
        payload = {
            "live": live,
            "reason": "session_active" if live else reason,
            "lease_id": lease_id,
            "tenant_id": tenant_id,
            "gateway_id": gateway_id,
            "owner_id": "owner-acme",
            "operator_id": "op-support",
            "scopes": scopes if scopes is not None else ["screen:view", "screen:control"],
            "state": state,
            "window_start": time.time() - 10,
            "window_end": exp,
            "expires_at": exp,
            "ticket_id": "tk_1234",
        }
        if payload_override is not None:
            payload.update(payload_override)
        with self.lock:
            self.leases[lease_id] = {
                "tenant_id": tenant_id,
                "gateway_id": gateway_id,
                "live": live,
                "state": state,
                "reason": reason,
                "payload": payload,
            }
        return payload

    def revoke(self, lease_id: str, reason: str = "killswitch") -> None:
        with self.lock:
            rec = self.leases[lease_id]
            rec["live"] = False
            rec["state"] = "revoked"
            rec["reason"] = reason

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def b2_server():
    srv = _FakeB2Server()
    try:
        yield srv
    finally:
        srv.close()


@pytest.fixture
def consent_env(monkeypatch, b2_server):
    ws_tickets._reset_for_tests()
    reset_lease()
    monkeypatch.setenv("HERMES_DISPLAY_CONSENT_REQUIRED", "1")
    monkeypatch.setenv("AISUITE_REMOTE_LIVE_LEASE_URL", b2_server.url)
    monkeypatch.setenv("AISUITE_REMOTE_GATEWAY_TOKEN", _TEST_TOKEN)
    yield b2_server
    ws_tickets._reset_for_tests()
    reset_lease()


class _WsParams:
    def __init__(self, **params: str):
        self.query_params = params


class _OpenWs:
    def __init__(self, close_code: int = 1000) -> None:
        self._code = close_code
        self.finish = asyncio.Event()
        self.closes: list[tuple[int, str]] = []
        self.sent: list[bytes] = []

    async def accept(self) -> None:
        return None

    async def receive(self) -> dict[str, Any]:
        await self.finish.wait()
        return {"type": "websocket.disconnect", "code": self._code}

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closes.append((code, reason))
        self.finish.set()


def _observe(server, params: dict[str, Any]) -> dict[str, Any]:
    return server.handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "display.observe", "params": params}
    )


@pytest.mark.parametrize("raw", ["", "0", "false", "FALSE", "no", "off"])
def test_default_mode_disables_consent_requirement(monkeypatch, raw):
    monkeypatch.setenv("HERMES_DISPLAY_CONSENT_REQUIRED", raw)
    assert consent.consent_required() is False


@pytest.mark.parametrize("raw", ["1", "true", "YES", "on", "enforced"])
def test_support_mode_and_unrecognized_values_fail_closed(monkeypatch, raw):
    monkeypatch.setenv("HERMES_DISPLAY_CONSENT_REQUIRED", raw)
    assert consent.consent_required() is True


def test_default_mode_preserves_upstream_observe_and_consume(monkeypatch, tmp_path):
    from tui_gateway import server

    ws_tickets._reset_for_tests()
    monkeypatch.delenv("HERMES_DISPLAY_CONSENT_REQUIRED", raising=False)
    monkeypatch.delenv("AISUITE_REMOTE_LIVE_LEASE_URL", raising=False)
    monkeypatch.delenv("AISUITE_REMOTE_GATEWAY_TOKEN", raising=False)
    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")

    resp = _observe(server, {})
    assert "result" in resp, resp
    ticket = resp["result"]["ticket"]
    info = display._consume_display_ticket(_WsParams(display_ticket=ticket))
    assert info is not None
    assert "lease_id" not in info
    assert display._consume_display_ticket(_WsParams(display_ticket=ticket)) is None


def test_observe_refuses_without_live_bound_lease_and_mints_no_ticket(
    monkeypatch, tmp_path, consent_env, caplog
):
    from tui_gateway import server

    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")
    consent_env.put_lease("lease_live", tenant_id="acme", gateway_id="gw-acme")
    consent_env.put_lease(
        "lease_revoked", tenant_id="acme", gateway_id="gw-acme", live=False, state="revoked", reason="killswitch"
    )
    consent_env.put_lease(
        "lease_expired", tenant_id="acme", gateway_id="gw-acme", ttl_s=-30
    )
    consent_env.put_lease(
        "lease_diag_only", tenant_id="acme", gateway_id="gw-acme", scopes=["diagnostics"]
    )
    consent_env.put_lease(
        "lease_bad_state", tenant_id="acme", gateway_id="gw-acme", state="granted"
    )
    consent_env.put_lease(
        "lease_str_live",
        tenant_id="acme",
        gateway_id="gw-acme",
        payload_override={"live": "true"},
    )
    consent_env.put_lease(
        "lease_mismatched",
        tenant_id="acme",
        gateway_id="gw-acme",
        payload_override={"tenant_id": "other"},
    )

    cases = [
        ({}, "consent_lease_required"),
        ({"lease_id": "../escape", "tenant_id": "acme", "gateway_id": "gw-acme"}, "consent_lease_invalid"),
        ({"lease_id": "lease_live", "tenant_id": "", "gateway_id": "gw-acme"}, "consent_binding_invalid"),
        ({"lease_id": "lease_live", "tenant_id": "acme", "gateway_id": ""}, "consent_binding_invalid"),
        ({"lease_id": "lease_unknown", "tenant_id": "acme", "gateway_id": "gw-acme"}, "consent_lease_unknown"),
        ({"lease_id": "lease_live", "tenant_id": "globex", "gateway_id": "gw-acme"}, "consent_lease_unknown"),
        ({"lease_id": "lease_live", "tenant_id": "acme", "gateway_id": "gw-other"}, "consent_lease_unknown"),
        ({"lease_id": "lease_revoked", "tenant_id": "acme", "gateway_id": "gw-acme"}, "killswitch"),
        ({"lease_id": "lease_expired", "tenant_id": "acme", "gateway_id": "gw-acme"}, "consent_expired"),
        ({"lease_id": "lease_diag_only", "tenant_id": "acme", "gateway_id": "gw-acme"}, "consent_scope_missing"),
        ({"lease_id": "lease_bad_state", "tenant_id": "acme", "gateway_id": "gw-acme"}, "consent_not_live"),
        ({"lease_id": "lease_str_live", "tenant_id": "acme", "gateway_id": "gw-acme"}, "consent_not_live"),
        ({"lease_id": "lease_mismatched", "tenant_id": "acme", "gateway_id": "gw-acme"}, "consent_binding_mismatch"),
    ]
    for params, expected_code in cases:
        resp = _observe(server, params)
        assert "error" in resp, f"expected refusal for {params}: {resp}"
        assert resp["error"]["data"]["code"] == expected_code, (params, resp)
        assert _TEST_TOKEN not in json.dumps(resp)

    with ws_tickets._lock:
        assert ws_tickets._tickets == {}
    assert _TEST_TOKEN not in caplog.text


def test_observe_refuses_on_bad_config_redirect_and_auth_failure(monkeypatch, tmp_path, consent_env):
    from tui_gateway import server

    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")
    consent_env.put_lease("lease_ok")

    # Missing config.
    monkeypatch.delenv("AISUITE_REMOTE_GATEWAY_TOKEN")
    assert _observe(server, {"lease_id": "lease_ok", "tenant_id": "acme", "gateway_id": "gw-acme"})["error"]["data"]["code"] == "consent_config_missing"

    # Malformed URL / token with CRLF / userinfo.
    monkeypatch.setenv("AISUITE_REMOTE_GATEWAY_TOKEN", "tg1.bad\r\nX-Injected: 1")
    assert _observe(server, {"lease_id": "lease_ok", "tenant_id": "acme", "gateway_id": "gw-acme"})["error"]["data"]["code"] == "consent_config_invalid"

    monkeypatch.setenv("AISUITE_REMOTE_GATEWAY_TOKEN", _TEST_TOKEN)
    monkeypatch.setenv("AISUITE_REMOTE_LIVE_LEASE_URL", "http://user:pass@127.0.0.1:9")
    assert _observe(server, {"lease_id": "lease_ok", "tenant_id": "acme", "gateway_id": "gw-acme"})["error"]["data"]["code"] == "consent_config_invalid"

    monkeypatch.setenv("AISUITE_REMOTE_LIVE_LEASE_URL", "ftp://127.0.0.1:9")
    assert _observe(server, {"lease_id": "lease_ok", "tenant_id": "acme", "gateway_id": "gw-acme"})["error"]["data"]["code"] == "consent_config_invalid"

    # Wrong gateway token -> 401.
    monkeypatch.setenv("AISUITE_REMOTE_LIVE_LEASE_URL", consent_env.url)
    monkeypatch.setenv("AISUITE_REMOTE_GATEWAY_TOKEN", "tg1.wrong.sig")
    assert _observe(server, {"lease_id": "lease_ok", "tenant_id": "acme", "gateway_id": "gw-acme"})["error"]["data"]["code"] == "consent_auth_refused"

    # Redirect must NEVER be followed (prevents forwarding gateway token to another host).
    monkeypatch.setenv("AISUITE_REMOTE_GATEWAY_TOKEN", _TEST_TOKEN)
    redirect_hits: list[str] = []

    class _TrapHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            redirect_hits.append(self.headers.get("X-Erature-Gateway-Token", ""))
            self.send_response(200)
            self.end_headers()

    trap = ThreadingHTTPServer(("127.0.0.1", 0), _TrapHandler)
    trap_thread = threading.Thread(target=trap.serve_forever, daemon=True)
    trap_thread.start()
    try:
        trap_url = f"http://127.0.0.1:{trap.server_address[1]}/steal"
        consent_env.override_response = (302, {}, {"Location": trap_url})
        resp = _observe(server, {"lease_id": "lease_ok", "tenant_id": "acme", "gateway_id": "gw-acme"})
        assert resp["error"]["data"]["code"] == "consent_upstream_redirect"
        assert redirect_hits == []
    finally:
        consent_env.override_response = None
        trap.shutdown()
        trap.server_close()
        trap_thread.join(timeout=5)


def test_observe_does_not_probe_desktop_running_before_consent(monkeypatch, consent_env):
    from tui_gateway import server

    called = []
    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: called.append(1) or None)
    resp = _observe(server, {})
    assert resp["error"]["data"]["code"] == "consent_lease_required"
    assert called == []


def test_ticket_binding_consume_recheck_and_replay_refusal(monkeypatch, tmp_path, consent_env, caplog):
    from tui_gateway import server

    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")
    payload = consent_env.put_lease("lease_bound", scopes=["screen:view"])

    # Live lease mints a single-use ticket carrying the exact lease binding.
    resp = _observe(server, {"lease_id": "lease_bound", "tenant_id": "acme", "gateway_id": "gw-acme"})
    assert "result" in resp, resp
    ticket = resp["result"]["ticket"]

    info = display._consume_display_ticket(_WsParams(display_ticket=ticket))
    assert info is not None
    assert info["lease_id"] == "lease_bound"
    assert info["tenant_id"] == "acme"
    assert info["gateway_id"] == "gw-acme"
    assert info["lease_expires_at"] == pytest.approx(payload["expires_at"])
    assert info["consent_scopes"] == ["screen:view"]
    # Replay remains refused by ws_tickets.
    assert display._consume_display_ticket(_WsParams(display_ticket=ticket)) is None

    # Ticket minted while live, then revoked BEFORE consume -> refused (and spent).
    resp2 = _observe(server, {"lease_id": "lease_bound", "tenant_id": "acme", "gateway_id": "gw-acme"})
    ticket2 = resp2["result"]["ticket"]
    consent_env.revoke("lease_bound")
    assert display._consume_display_ticket(_WsParams(display_ticket=ticket2)) is None

    # Direct mint_ticket without consent fields -> refused while support mode is active.
    naked = ws_tickets.mint_ticket(
        user_id="display:v",
        provider="bot-desktop",
        extra={"hermes_home": str(tmp_path), "viewer_id": "v"},
    )
    assert display._consume_display_ticket(_WsParams(display_ticket=naked)) is None

    assert ticket not in caplog.text
    assert ticket2 not in caplog.text
    assert _TEST_TOKEN not in caplog.text


def test_ws_route_closes_4401_without_leaking_ticket_or_token(monkeypatch, consent_env):
    from hermes_cli import web_server

    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", None, raising=False)
    app = FastAPI()
    app.include_router(display.router)
    client = TestClient(app)

    naked = ws_tickets.mint_ticket(
        user_id="display:v",
        provider="bot-desktop",
        extra={"hermes_home": "/srv/hermes/bot-a", "viewer_id": "v"},
    )
    with client.websocket_connect(f"/api/display/ws?display_ticket={naked}") as conn:
        msg = conn.receive()
    assert msg["type"] == "websocket.close"
    assert msg["code"] == 4401
    reason = msg.get("reason", "")
    assert naked not in reason
    assert _TEST_TOKEN not in reason


def _make_ticket_info(home: str, viewer_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "hermes_home": home,
        "viewer_id": viewer_id,
        "lease_id": payload["lease_id"],
        "tenant_id": payload["tenant_id"],
        "gateway_id": payload["gateway_id"],
        "lease_expires_at": payload["expires_at"],
        "consent_scopes": payload["scopes"],
    }


async def _start_rfb_endpoint(monkeypatch, home: str):
    """Real Unix RFB socket on Linux; loopback TCP pair on Windows (which lacks start_unix_server)."""
    stop = asyncio.Event()

    async def _hold_rfb(_reader, writer):
        try:
            await stop.wait()
        finally:
            writer.close()

    sock_dir = os.path.join(home, "bot-desktop")
    os.makedirs(sock_dir, exist_ok=True)
    if hasattr(asyncio, "start_unix_server"):
        server = await asyncio.start_unix_server(_hold_rfb, path=os.path.join(sock_dir, "rfb.sock"))
    else:
        server = await asyncio.start_server(_hold_rfb, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        async def _open_tcp(_profile_home):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            return reader, writer, None

        monkeypatch.setattr(display, "_open_rfb", _open_tcp)

    server._b3_stop = stop  # type: ignore[attr-defined]
    return server


async def _close_rfb_endpoint(server) -> None:
    server._b3_stop.set()
    server.close()
    await server.wait_closed()


def test_input_gate_requires_both_human_lease_and_control_scope(monkeypatch, consent_env):
    captured: dict[str, Any] = {}

    class _Filter(rfb_filter.RfbClientFilter):
        def __init__(self, allow_input):
            super().__init__(allow_input)
            captured["allow"] = allow_input

    monkeypatch.setattr(rfb_filter, "RfbClientFilter", _Filter)

    async def _run_case(home: str, *, hold_human: bool, scopes: list[str]) -> tuple[bool, bytes]:
        captured.clear()
        server = await _start_rfb_endpoint(monkeypatch, home)
        reset_lease()
        if hold_human:
            lease.acquire("desk-1", profile_key=home)
        payload = consent_env.put_lease("lease_gate", scopes=scopes)
        ws = _OpenWs()
        task = asyncio.create_task(display._bridge(ws, _make_ticket_info(home, "desk-1", payload)))
        try:
            await async_wait_until(lambda: "allow" in captured, what="bridge installed the filter")
            allowed = captured["allow"]()
            flt = rfb_filter.RfbClientFilter(captured["allow"])
            flt.feed(_HANDSHAKE)
            out = flt.feed(_KEY_EVENT + _FBUR + _POINTER_EVENT)
            return allowed, out
        finally:
            ws.finish.set()
            await task
            await _close_rfb_endpoint(server)

    with tempfile.TemporaryDirectory() as home:
        # Both human lease AND screen:control -> input forwarded.
        ok, out = asyncio.run(_run_case(home, hold_human=True, scopes=["screen:view", "screen:control"]))
        assert ok is True
        assert out == _KEY_EVENT + _FBUR + _POINTER_EVENT

    with tempfile.TemporaryDirectory() as home:
        # Human lease held, consent only screen:view -> input dropped, read-only passes.
        ok, out = asyncio.run(_run_case(home, hold_human=True, scopes=["screen:view"]))
        assert ok is False
        assert out == _FBUR

    with tempfile.TemporaryDirectory() as home:
        # Consent has screen:control, Hermes lease NOT human-held -> input dropped.
        ok, out = asyncio.run(_run_case(home, hold_human=False, scopes=["screen:view", "screen:control"]))
        assert ok is False
        assert out == _FBUR


def test_live_revocation_stops_input_within_250ms_and_closes_socket(monkeypatch, consent_env):
    captured: dict[str, Any] = {}

    class _Filter(rfb_filter.RfbClientFilter):
        def __init__(self, allow_input):
            super().__init__(allow_input)
            captured["allow"] = allow_input

    monkeypatch.setattr(rfb_filter, "RfbClientFilter", _Filter)

    async def _run(home: str) -> tuple[float, list[tuple[int, str]], set]:
        server = await _start_rfb_endpoint(monkeypatch, home)
        lease.acquire("desk-1", profile_key=home)
        payload = consent_env.put_lease("lease_rev")
        ws = _OpenWs()
        task = asyncio.create_task(display._bridge(ws, _make_ticket_info(home, "desk-1", payload)))
        try:
            await async_wait_until(lambda: "allow" in captured, what="bridge installed the filter")
            assert captured["allow"]() is True
            t0 = asyncio.get_running_loop().time()
            consent_env.revoke("lease_rev", reason="human_has_control")
            await async_wait_until(lambda: not captured["allow"](), timeout=1.0, interval=0.005)
            elapsed = asyncio.get_running_loop().time() - t0
            await asyncio.wait_for(task, timeout=1.0)
            leftover = {
                t
                for t in asyncio.all_tasks()
                if not t.done() and t.get_coro().__qualname__.startswith("_bridge.")
            }
            return elapsed, ws.closes, leftover
        finally:
            ws.finish.set()
            if not task.done():
                await task
            await _close_rfb_endpoint(server)

    with tempfile.TemporaryDirectory() as home:
        elapsed, closes, leftover = asyncio.run(_run(home))

    assert elapsed <= 0.25, f"revocation took {elapsed:.3f}s (> 0.250s bound)"
    assert any(code == 4401 for code, _ in closes), closes
    assert all(_TEST_TOKEN not in reason for _, reason in closes)
    assert leftover == set()


def test_in_process_on_change_revocation_is_sticky(monkeypatch, consent_env):
    captured: dict[str, Any] = {}

    class _Filter(rfb_filter.RfbClientFilter):
        def __init__(self, allow_input):
            super().__init__(allow_input)
            captured["allow"] = allow_input

    monkeypatch.setattr(rfb_filter, "RfbClientFilter", _Filter)

    async def _run(home: str) -> tuple[bool, list[tuple[int, str]]]:
        server = await _start_rfb_endpoint(monkeypatch, home)
        lease.acquire("desk-1", profile_key=home)
        payload = consent_env.put_lease("lease_onchange")
        ws = _OpenWs()
        task = asyncio.create_task(display._bridge(ws, _make_ticket_info(home, "desk-1", payload)))
        try:
            await async_wait_until(lambda: "allow" in captured, what="bridge installed the filter")
            assert captured["allow"]() is True
            # Even if B2 still reports live=True, in-process notify_revoked must stick.
            consent.notify_revoked("lease_onchange", "killswitch")
            await async_wait_until(lambda: not captured["allow"](), timeout=1.0)
            allowed_after = captured["allow"]()
            await asyncio.wait_for(task, timeout=1.0)
            return allowed_after, ws.closes
        finally:
            ws.finish.set()
            if not task.done():
                await task
            await _close_rfb_endpoint(server)

    with tempfile.TemporaryDirectory() as home:
        allowed_after, closes = asyncio.run(_run(home))

    assert allowed_after is False
    assert any(code == 4401 for code, _ in closes), closes


def test_hung_b2_fails_closed_within_250ms(monkeypatch, consent_env):
    captured: dict[str, Any] = {}

    class _Filter(rfb_filter.RfbClientFilter):
        def __init__(self, allow_input):
            super().__init__(allow_input)
            captured["allow"] = allow_input

    monkeypatch.setattr(rfb_filter, "RfbClientFilter", _Filter)

    async def _run(home: str) -> float:
        server = await _start_rfb_endpoint(monkeypatch, home)
        lease.acquire("desk-1", profile_key=home)
        payload = consent_env.put_lease("lease_hang")
        ws = _OpenWs()
        task = asyncio.create_task(display._bridge(ws, _make_ticket_info(home, "desk-1", payload)))
        try:
            await async_wait_until(lambda: "allow" in captured, what="bridge installed the filter")
            assert captured["allow"]() is True
            t0 = asyncio.get_running_loop().time()
            with consent_env.lock:
                consent_env.delay_s = 0.6
            await async_wait_until(lambda: not captured["allow"](), timeout=1.0, interval=0.005)
            return asyncio.get_running_loop().time() - t0
        finally:
            with consent_env.lock:
                consent_env.delay_s = 0.0
            ws.finish.set()
            await asyncio.wait_for(task, timeout=2.0)
            await _close_rfb_endpoint(server)

    with tempfile.TemporaryDirectory() as home:
        elapsed = asyncio.run(_run(home))

    assert elapsed <= 0.30, f"hung B2 took {elapsed:.3f}s to fail closed"


def test_expiry_stops_input_immediately(monkeypatch, consent_env):
    captured: dict[str, Any] = {}

    class _Filter(rfb_filter.RfbClientFilter):
        def __init__(self, allow_input):
            super().__init__(allow_input)
            captured["allow"] = allow_input

    monkeypatch.setattr(rfb_filter, "RfbClientFilter", _Filter)

    async def _run(home: str) -> bool:
        server = await _start_rfb_endpoint(monkeypatch, home)
        lease.acquire("desk-1", profile_key=home)
        payload = consent_env.put_lease("lease_exp_soon", ttl_s=0.18)
        ws = _OpenWs()
        task = asyncio.create_task(display._bridge(ws, _make_ticket_info(home, "desk-1", payload)))
        try:
            await async_wait_until(lambda: "allow" in captured, what="bridge installed the filter")
            assert captured["allow"]() is True
            # The lease TTL (0.18 s) is the behaviour: input must stop once it lapses.
            await async_wait_until(lambda: not captured["allow"](), timeout=1.0)
            return captured["allow"]()
        finally:
            ws.finish.set()
            await asyncio.wait_for(task, timeout=1.0)
            await _close_rfb_endpoint(server)

    with tempfile.TemporaryDirectory() as home:
        allowed_after = asyncio.run(_run(home))

    assert allowed_after is False


# --- Round 1 review regressions (sentinel): non-HTTP wire and trailing-newline acceptance ---------


class _RawWireServer:
    """Answers every connection with fixed bytes, then closes: a peer that is not speaking HTTP."""

    def __init__(self, response: bytes) -> None:
        self._response = response
        self._sock = socket.socket()
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self.url = f"http://127.0.0.1:{self._sock.getsockname()[1]}"
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            try:
                conn.recv(65536)
                conn.sendall(self._response)
            except OSError:
                pass
            finally:
                conn.close()

    def close(self) -> None:
        try:
            self._sock.close()  # unblocks accept() with OSError on every platform
        except OSError:
            pass
        self._thread.join(timeout=5)


_MALFORMED_STATUS_LINE = b"HTTP/junk not a status line\r\n\r\n"
_INCOMPLETE_CHUNKED_BODY = (
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
    b"40\r\n{\"live\": true, "
)


@pytest.mark.parametrize(
    ("response", "expected_code", "wire_fragment"),
    [
        (_MALFORMED_STATUS_LINE, "consent_upstream_error", "HTTP/junk"),
        (_INCOMPLETE_CHUNKED_BODY, "consent_response_invalid", "IncompleteRead"),
    ],
    ids=["bad-status-line", "incomplete-read"],
)
def test_non_http_wire_fails_closed_without_leaking_wire_text(
    monkeypatch, tmp_path, consent_env, caplog, response, expected_code, wire_fragment
):
    """``http.client.HTTPException`` is not an ``OSError``: uncaught, ``BadStatusLine`` escaped
    ``verify_live_lease`` (its message quotes the raw wire bytes into the RPC error) and
    ``IncompleteRead`` escaped ``_read_bounded_json``, which crashed ticket consumption and killed the
    consent poller so the socket closed ``1000`` instead of ``4401``. Both must be refusals."""
    from tui_gateway import server

    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")
    wire = _RawWireServer(response)
    try:
        monkeypatch.setenv("AISUITE_REMOTE_LIVE_LEASE_URL", wire.url)

        verdict = consent.verify_live_lease(
            lease_id="lease_live", tenant_id="acme", gateway_id="gw-acme"
        )
        assert (verdict.allowed, verdict.reason) == (False, expected_code)

        params = {"lease_id": "lease_live", "tenant_id": "acme", "gateway_id": "gw-acme"}
        resp = _observe(server, params)
        assert resp["error"]["data"]["code"] == expected_code, resp
        assert "ticket" not in json.dumps(resp)

        # A ticket minted before the peer went bad must still be refused at consume, not raise.
        stale = ws_tickets.mint_ticket(
            user_id="display:v",
            provider="bot-desktop",
            extra={
                "hermes_home": str(tmp_path),
                "viewer_id": "v",
                "lease_id": "lease_live",
                "tenant_id": "acme",
                "gateway_id": "gw-acme",
                "lease_expires_at": time.time() + 60,
                "consent_scopes": ["screen:view", "screen:control"],
            },
        )
        assert display._consume_display_ticket(_WsParams(display_ticket=stale)) is None
    finally:
        wire.close()

    assert wire_fragment not in json.dumps(resp)
    assert wire_fragment not in caplog.text
    with ws_tickets._lock:
        assert ws_tickets._tickets == {}


def test_escaping_poller_error_revokes_consent_and_closes_4401(monkeypatch, consent_env):
    """A consent poller that dies leaves the cached decision "live" for the socket's whole lifetime.
    An exception escaping the poll must revoke (4401) instead of falling through to the clean close."""
    captured: dict[str, Any] = {}

    class _Filter(rfb_filter.RfbClientFilter):
        def __init__(self, allow_input):
            super().__init__(allow_input)
            captured["allow"] = allow_input

    monkeypatch.setattr(rfb_filter, "RfbClientFilter", _Filter)

    async def _run(home: str) -> tuple[bool, list[tuple[int, str]]]:
        server = await _start_rfb_endpoint(monkeypatch, home)
        lease.acquire("desk-1", profile_key=home)
        payload = consent_env.put_lease("lease_poll_boom")
        real_verify = consent.verify_live_lease
        calls = {"n": 0}

        def _verify_then_explode(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:  # the bridge's own entry check answers honestly
                return real_verify(**kwargs)
            raise RuntimeError("consent poller exploded")

        monkeypatch.setattr(consent, "verify_live_lease", _verify_then_explode)
        ws = _OpenWs()
        task = asyncio.create_task(display._bridge(ws, _make_ticket_info(home, "desk-1", payload)))
        try:
            await async_wait_until(lambda: "allow" in captured, what="bridge installed the filter")
            assert captured["allow"]() is True
            await asyncio.wait_for(task, timeout=5.0)
            return captured["allow"](), ws.closes
        finally:
            ws.finish.set()
            if not task.done():
                await task
            await _close_rfb_endpoint(server)

    with tempfile.TemporaryDirectory() as home:
        allowed_after, closes = asyncio.run(_run(home))

    assert allowed_after is False
    assert any(code == 4401 for code, _ in closes), closes


@pytest.mark.parametrize("raw", ["lease_live\n", "lease_live\r\n", "acme\n", "gw-acme\n"])
def test_identifier_rejects_trailing_newline(raw):
    """``$`` with ``.match()`` accepts a trailing newline; an identifier is not "everything before \\n"."""
    assert consent._validate_identifier(raw) is None


def test_identifier_still_accepts_the_contract_shapes():
    for ok in ("lease_live", "lease_0123456789abcdef", "gw-acme", "acme", "t.1:2"):
        assert consent._validate_identifier(ok) == ok


def test_ticket_binding_rejects_trailing_newline():
    now = time.time()
    base = {
        "lease_id": "lease_live",
        "tenant_id": "acme",
        "gateway_id": "gw-acme",
        "lease_expires_at": now + 60,
    }
    assert consent.extract_ticket_binding(base, now=now) is not None
    for key in ("lease_id", "tenant_id", "gateway_id"):
        info = {**base, key: base[key] + "\n"}
        assert consent.extract_ticket_binding(info, now=now) is None, key


@pytest.mark.parametrize("reason", ["killswitch\n", "killswitch\r\n", "Killswitch", "kill switch", "x" * 49])
def test_notify_revoked_drops_unsafe_reason(reason):
    seen: list[tuple[str, bool, str]] = []
    off = consent.on_change(lambda lid, live, why: seen.append((lid, live, why)))
    try:
        consent.notify_revoked("lease_x", reason)
    finally:
        off()
    assert seen == [("lease_x", False, "consent_revoked")]


def test_notify_revoked_keeps_a_safe_reason():
    seen: list[tuple[str, bool, str]] = []
    off = consent.on_change(lambda lid, live, why: seen.append((lid, live, why)))
    try:
        consent.notify_revoked("lease_x", "killswitch")
    finally:
        off()
    assert seen == [("lease_x", False, "killswitch")]


def test_upstream_409_reason_with_trailing_newline_is_not_echoed(monkeypatch, tmp_path, consent_env):
    """The 409 refusal reason becomes the RPC error code, so an unsafe one must not be passed through."""
    from tui_gateway import server

    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")
    consent_env.put_lease("lease_ok")
    params = {"lease_id": "lease_ok", "tenant_id": "acme", "gateway_id": "gw-acme"}
    try:
        consent_env.override_response = (409, {"detail": {"reason": "killswitch\n"}}, {})
        assert _observe(server, params)["error"]["data"]["code"] == "consent_not_live"

        consent_env.override_response = (409, {"detail": {"reason": "killswitch"}}, {})
        assert _observe(server, params)["error"]["data"]["code"] == "killswitch"
    finally:
        consent_env.override_response = None

