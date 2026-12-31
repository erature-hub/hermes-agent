"""Consent-lease gate for the Bot Screen display transport (Erature vault B3).

Upstream/default Bot Screen serves a person viewing their own desktop without any external consent
backend. When ``HERMES_DISPLAY_CONSENT_REQUIRED`` is enabled (the Erature appliance support
profile), this module binds ``display.observe``, ``/api/display/ws`` ticket consumption, and the
RFB input gate to a live consent lease asserted by the vault B2 endpoint:

    GET {AISUITE_REMOTE_LIVE_LEASE_URL}/api/remote/gateway/leases/{lease_id}/live
        ?tenant_id=<tid>&gateway_id=<gw>
    X-Erature-Gateway-Token: <AISUITE_REMOTE_GATEWAY_TOKEN>

Only HTTP 200 with ``live: true``, ``state: "active"``, matching ``(lease_id, tenant_id,
gateway_id)``, a finite future expiry, and a screen scope asserts a live lease. Every non-200,
redirect, malformed body, missing config, or transport error fails closed.

Neither the gateway token nor any display ticket is ever logged or returned in error text.
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Optional

CONSENT_REQUIRED_ENV = "HERMES_DISPLAY_CONSENT_REQUIRED"
LIVE_LEASE_URL_ENV = "AISUITE_REMOTE_LIVE_LEASE_URL"
GATEWAY_TOKEN_ENV = "AISUITE_REMOTE_GATEWAY_TOKEN"
GATEWAY_TOKEN_HEADER = "X-Erature-Gateway-Token"

SCREEN_VIEW_SCOPES = frozenset({"screen:view", "screen:control"})
SCREEN_CONTROL_SCOPE = "screen:control"

#: Matches ``hermes_cli/web_routers/display.py::_LEASE_REFRESH_S``.
LEASE_REFRESH_INTERVAL_S = 0.25
#: Background poll cadence in consent mode: strictly less than half the 250 ms cache bound.
CONSENT_POLL_INTERVAL_S = 0.10
HTTP_TIMEOUT_S = 2.0
REFRESH_TIMEOUT_S = 0.25

_MAX_RESPONSE_BYTES = 64 * 1024
_DISABLED_VALUES = frozenset({"0", "false", "no", "off"})
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_SAFE_REASON_RE = re.compile(r"^[a-z0-9_]{1,48}\Z")
_CONTROL_OR_SPACE_RE = re.compile(r"[\x00-\x20\x7f]")

_listeners_lock = threading.Lock()
_listeners: list[Callable[[str, bool, str], None]] = []
_log = logging.getLogger(__name__)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Never follow redirects: forwarding ``X-Erature-Gateway-Token`` to another host would leak it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())


@dataclass(frozen=True)
class ConsentVerdict:
    """Result of checking a consent lease against the B2 live-lease endpoint."""

    allowed: bool
    reason: str
    lease_id: str = ""
    tenant_id: str = ""
    gateway_id: str = ""
    expires_at: float = 0.0
    scopes: tuple[str, ...] = ()

    @property
    def may_observe(self) -> bool:
        return self.allowed and bool(SCREEN_VIEW_SCOPES.intersection(self.scopes))

    @property
    def may_control(self) -> bool:
        return self.allowed and (SCREEN_CONTROL_SCOPE in self.scopes)

    def ticket_extra(self) -> dict[str, Any]:
        """Non-secret lease binding stored in the single-use display ticket's ``extra`` dict."""
        return {
            "lease_id": self.lease_id,
            "tenant_id": self.tenant_id,
            "gateway_id": self.gateway_id,
            "lease_expires_at": self.expires_at,
            "consent_scopes": list(self.scopes),
        }


def consent_required() -> bool:
    """True when support-mode consent enforcement is enabled.

    Unset, empty, or explicit ``0`` / ``false`` / ``no`` / ``off`` keep upstream/default Bot
    Screen behavior unchanged. Any other value (including canonical ``1`` and typos) fails closed
    into consent-required mode.
    """
    raw = os.environ.get(CONSENT_REQUIRED_ENV, "").strip().lower()
    if not raw or raw in _DISABLED_VALUES:
        return False
    return True


def on_change(listener: Callable[[str, bool, str], None]) -> Callable[[], None]:
    """Subscribe to in-process consent-lease transitions ``(lease_id, live, reason)``."""
    with _listeners_lock:
        _listeners.append(listener)

    def _off() -> None:
        with _listeners_lock:
            if listener in _listeners:
                _listeners.remove(listener)

    return _off


def notify_revoked(lease_id: str, reason: str = "consent_revoked") -> None:
    """Notify in-process bridges immediately that ``lease_id`` is no longer live."""
    safe_reason = reason if isinstance(reason, str) and _SAFE_REASON_RE.match(reason) else "consent_revoked"
    with _listeners_lock:
        listeners = list(_listeners)
    for cb in listeners:
        try:
            cb(lease_id, False, safe_reason)
        except Exception:  # health: allow BLE001 -- catch-all over an arbitrary subscriber callback;
            # a subscriber that raises must not block revocation fan-out, and the traceback is logged.
            _log.debug("consent listener raised during revocation", exc_info=True)


def _validate_identifier(value: object) -> Optional[str]:
    if not isinstance(value, str) or not value:
        return None
    if not _IDENTIFIER_RE.match(value) or ".." in value:
        return None
    return value


def _finite_number(value: object) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    if not math.isfinite(num):
        return None
    return num


def _validated_base_url(raw: str) -> Optional[str]:
    if not raw or _CONTROL_OR_SPACE_RE.search(raw):
        return None
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.query or parsed.fragment:
        return None
    return raw.rstrip("/")


def _validated_gateway_token(raw: str) -> Optional[str]:
    if not raw or _CONTROL_OR_SPACE_RE.search(raw):
        return None
    return raw


def extract_ticket_binding(
    info: dict[str, Any], *, now: Optional[float] = None
) -> Optional[tuple[str, str, str, float]]:
    """Extract and validate ``(lease_id, tenant_id, gateway_id, lease_expires_at)`` from a ticket."""
    lease_id = _validate_identifier(info.get("lease_id"))
    tenant_id = _validate_identifier(info.get("tenant_id"))
    gateway_id = _validate_identifier(info.get("gateway_id"))
    expires_at = _finite_number(info.get("lease_expires_at"))
    if lease_id is None or tenant_id is None or gateway_id is None or expires_at is None:
        return None
    current = time.time() if now is None else float(now)
    if expires_at <= current:
        return None
    return (lease_id, tenant_id, gateway_id, expires_at)


def _read_bounded_json(stream) -> Optional[dict[str, Any]]:
    try:
        raw = stream.read(_MAX_RESPONSE_BYTES + 1)
    except (http.client.HTTPException, OSError, ValueError):
        # A body truncated mid-transfer (chunked ``IncompleteRead``), a reset mid-body, or a stream
        # the peer already closed (``ValueError`` on a closed file) is a malformed response, not a
        # verdict: every caller maps ``None`` to a refusal.
        return None
    if len(raw) > _MAX_RESPONSE_BYTES:
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _refusal_reason_from_error_body(exc: urllib.error.HTTPError) -> str:
    # ``_read_bounded_json`` is total over the failure modes of a response body (read errors,
    # truncation, bad UTF-8/JSON), so a malformed body is a plain "not live" here.
    body = _read_bounded_json(exc)
    if not body:
        return "consent_not_live"
    detail = body.get("detail")
    raw_reason = detail.get("reason") if isinstance(detail, dict) else body.get("reason")
    if isinstance(raw_reason, str) and _SAFE_REASON_RE.match(raw_reason):
        return raw_reason
    return "consent_not_live"


def _evaluate_live_payload(
    payload: dict[str, Any],
    *,
    lease_id: str,
    tenant_id: str,
    gateway_id: str,
    require_control: bool,
    now: float,
) -> ConsentVerdict:
    if payload.get("live") is not True or payload.get("state") != "active":
        return ConsentVerdict(False, "consent_not_live")
    if (
        payload.get("lease_id") != lease_id
        or payload.get("tenant_id") != tenant_id
        or payload.get("gateway_id") != gateway_id
    ):
        return ConsentVerdict(False, "consent_binding_mismatch")
    expires_at = _finite_number(payload.get("expires_at"))
    if expires_at is None:
        return ConsentVerdict(False, "consent_response_invalid")
    effective_exp = expires_at
    if "window_end" in payload:
        window_end = _finite_number(payload.get("window_end"))
        if window_end is None:
            return ConsentVerdict(False, "consent_response_invalid")
        effective_exp = min(effective_exp, window_end)
    if effective_exp <= now:
        return ConsentVerdict(False, "consent_expired")
    raw_scopes = payload.get("scopes")
    if not isinstance(raw_scopes, list) or not all(isinstance(s, str) for s in raw_scopes):
        return ConsentVerdict(False, "consent_response_invalid")
    scopes = tuple(sorted(set(raw_scopes)))
    if not SCREEN_VIEW_SCOPES.intersection(scopes):
        return ConsentVerdict(False, "consent_scope_missing")
    if require_control and SCREEN_CONTROL_SCOPE not in scopes:
        return ConsentVerdict(False, "consent_scope_missing")
    return ConsentVerdict(
        allowed=True,
        reason="session_active",
        lease_id=lease_id,
        tenant_id=tenant_id,
        gateway_id=gateway_id,
        expires_at=effective_exp,
        scopes=scopes,
    )


def verify_live_lease(
    *,
    lease_id: object,
    tenant_id: object,
    gateway_id: object,
    require_control: bool = False,
    timeout_s: float = HTTP_TIMEOUT_S,
    now: Optional[float] = None,
) -> ConsentVerdict:
    """Verify ``(lease_id, tenant_id, gateway_id)`` against B2's live-lease endpoint.

    Fails closed on every missing identifier, invalid config, non-200 status, redirect,
    malformed JSON, binding mismatch, expired window, missing scope, or transport failure.
    """
    if lease_id is None or lease_id == "":
        return ConsentVerdict(False, "consent_lease_required")
    lid = _validate_identifier(lease_id)
    if lid is None:
        return ConsentVerdict(False, "consent_lease_invalid")
    tid = _validate_identifier(tenant_id)
    gid = _validate_identifier(gateway_id)
    if tid is None or gid is None:
        return ConsentVerdict(False, "consent_binding_invalid")

    raw_base = os.environ.get(LIVE_LEASE_URL_ENV, "").strip()
    raw_token = os.environ.get(GATEWAY_TOKEN_ENV, "").strip()
    if not raw_base or not raw_token:
        return ConsentVerdict(False, "consent_config_missing")
    base_url = _validated_base_url(raw_base)
    token = _validated_gateway_token(raw_token)
    if base_url is None or token is None:
        return ConsentVerdict(False, "consent_config_invalid")

    query = urllib.parse.urlencode({"tenant_id": tid, "gateway_id": gid})
    url = f"{base_url}/api/remote/gateway/leases/{urllib.parse.quote(lid, safe='')}/live?{query}"
    req = urllib.request.Request(
        url,
        method="GET",
        headers={GATEWAY_TOKEN_HEADER: token, "Accept": "application/json"},
    )
    try:
        with _OPENER.open(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", None)
            if status != 200:
                return ConsentVerdict(False, "consent_not_live")
            payload = _read_bounded_json(resp)
    except urllib.error.HTTPError as exc:
        code = exc.code
        try:
            if code == 401:
                return ConsentVerdict(False, "consent_auth_refused")
            if code == 403:
                return ConsentVerdict(False, "consent_binding_mismatch")
            if code == 404:
                return ConsentVerdict(False, "consent_lease_unknown")
            if code == 409:
                return ConsentVerdict(False, _refusal_reason_from_error_body(exc))
            if 300 <= code < 400:
                return ConsentVerdict(False, "consent_upstream_redirect")
            return ConsentVerdict(False, "consent_upstream_error")
        finally:
            exc.close()
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException):
        # ``http.client.HTTPException`` (``BadStatusLine``, ``IncompleteRead``, ``LineTooLong``) is not
        # an ``OSError``: a proxy or a half-open peer can hand back bytes that are not an HTTP status
        # line, and its message quotes that raw wire text. Fail closed without surfacing it.
        return ConsentVerdict(False, "consent_upstream_error")

    if payload is None:
        return ConsentVerdict(False, "consent_response_invalid")
    current = time.time() if now is None else float(now)
    return _evaluate_live_payload(
        payload,
        lease_id=lid,
        tenant_id=tid,
        gateway_id=gid,
        require_control=require_control,
        now=current,
    )
