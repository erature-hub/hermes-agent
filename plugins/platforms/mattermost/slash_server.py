"""Lightweight native Mattermost Slash Command + Interactive Actions server for Erature & Hindsight.

Listens on port 8066 (started by the primary @era MattermostAdapter) and serves:
  - POST/GET /slash:
      * /kanban [ready|running|blocked|done|stats|<query>]
      * /brief [latest]
      * /recall <query>
      * /retain <memory or directive>
      * /health
      * /dispatch <@agent> [high|normal|low] <title>
      * /signal [top|scan|<query>]
  - POST /actions:
      * Native Mattermost PostActionIntegration button handler (in-place message updates)
  - Background Kanban Transition Watcher:
      * Posts real-time completion (done) and blocker (blocked) alerts to #ops-kanban

Authentication:
  The listener binds 0.0.0.0 and its handlers read and WRITE ``kanban.db``, so it authenticates
  every request before any handler runs (``_require_shared_secret``). The credential is the shared
  value of ``MATTERMOST_SLASH_SECRET``, read through the profile secret scope, and it reaches the
  server inside the registered webhook URLs (``?secret=...``) — for slash commands because
  ``sync_hermes_slash_commands`` registers that URL, and for interactive actions because every
  button's integration URL is built by ``_actions_url()``. Mattermost's own per-command token, sent
  back in the ``token`` form field, is accepted as well, so a command whose Token field holds the
  same value keeps working. No credential, or the wrong one, is refused with 401 and no board or
  Hindsight access at all.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import aiohttp
from aiohttp import web

from gateway.platforms._shared import get_scoped_secret
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)


def _shared_hermes_home() -> Path:
    """The base Hermes home — the board of record lives there, never inside a profile directory.

    ``get_hermes_home()`` follows the active profile, and a slash command must read the same
    ``kanban.db`` regardless of which profile's context the request lands in.
    """
    home = get_hermes_home()
    return home.parent.parent if home.parent.name == "profiles" else home


_HERMES_HOME = _shared_hermes_home()
_KANBAN_DB = _HERMES_HOME / "kanban.db"
_HINDSIGHT_CFG = _HERMES_HOME / "hindsight" / "config.json"
_GATEWAY_PID_FILE = _HERMES_HOME / "gateway.pid"
_HINDSIGHT_URL = "http://127.0.0.1:9999"
_ERATURE_URL = "http://127.0.0.1:8001"
_MATTERMOST_URL = "http://127.0.0.1:8065"
_DASHBOARD_URL = "http://127.0.0.1:9119"
_ACTIONS_BASE_URL = "http://host.docker.internal:8066/actions"
_SLASH_BASE_URL = "http://host.docker.internal:8066/slash"
_SAGE_BOT_USER_ID = "25tpgzieehavl4vbztuevv0o3a"
_OPS_KANBAN_CHANNEL_ID = "s163cokyfpywxpm4djzy5artqc"

# The shared credential Mattermost must present on every :8066 request. It travels inside the
# webhook URLs we register, and Mattermost also echoes it back as the command's ``token`` form
# field when the command's Token is set to the same value.
_SLASH_SECRET_ENV = "MATTERMOST_SLASH_SECRET"
_SLASH_SECRET_HEADER = "X-Hermes-Slash-Secret"
_FORM_CONTENT_TYPES = ("application/x-www-form-urlencoded", "multipart/form-data")

_VALID_ASSIGNEES = {
    "era": "default",
    "default": "default",
    "rayze": "rayze",
    "cypher": "cypher",
    "novella": "novella",
    "sentinel": "sentinel",
    "exo": "exo",
    "vox": "vox",
    "sage": "sage",
    "openclaw": "sage",
    "oc": "sage",
}


def _hindsight_headers() -> dict[str, str]:
    key = str(get_scoped_secret("HINDSIGHT_API_KEY", "") or "").strip()
    if not key and _HINDSIGHT_CFG.exists():
        try:
            data = json.loads(_HINDSIGHT_CFG.read_text(encoding="utf-8-sig"))
            key = str(data.get("apiKey") or data.get("api_key") or "").strip()
        except (OSError, ValueError, AttributeError) as exc:  # unreadable file, bad JSON, non-object
            logger.debug("Mattermost slash: hindsight config unreadable: %s", exc)
    return {"Authorization": f"Bearer {key}"} if key else {}


def _erature_headers() -> dict[str, str]:
    token = str(get_scoped_secret("WIKI_INSIGHTS_SERVICE_TOKEN", "") or "").strip()
    return {"X-Erature-Service-Token": token} if token else {}


def _mattermost_headers() -> dict[str, str]:
    token = str(get_scoped_secret("MATTERMOST_TOKEN", "") or "").strip()
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"} if token else {}


def _slash_secret() -> str:
    """The shared credential every ``:8066`` request must present.

    Read through ``get_scoped_secret`` — never ``os.environ`` — so a multiplexed gateway cannot
    borrow the launch profile's value. Empty means this listener is unconfigured, and an
    unconfigured listener refuses every request.
    """
    return str(get_scoped_secret(_SLASH_SECRET_ENV, "") or "").strip()


def _with_secret(base_url: str) -> str:
    """``base_url`` carrying the shared secret, which Mattermost echoes straight back to us."""
    secret = _slash_secret()
    if not secret:
        return base_url
    joiner = "&" if "?" in base_url else "?"
    return f"{base_url}{joiner}secret={quote(secret, safe='')}"


def _actions_url() -> str:
    """Integration URL for interactive message buttons (every one of them carries the secret)."""
    return _with_secret(_ACTIONS_BASE_URL)


def _slash_webhook_url() -> str:
    """Request URL registered on every Hermes Mattermost slash command (carries the secret)."""
    return _with_secret(_SLASH_BASE_URL)


def _header_credential(request: web.Request) -> str:
    """The secret from our own header, or from an ``Authorization`` header's token value.

    Mattermost sends a custom command's registered token in ``Authorization: Token <token>``
    (``app.DoCommandRequest``), so a command whose Token is set to the same value authenticates
    without any URL edit at all.
    """
    direct = str(request.headers.get(_SLASH_SECRET_HEADER) or "").strip()
    if direct:
        return direct
    scheme, _, value = str(request.headers.get("Authorization") or "").strip().partition(" ")
    if value.strip() and scheme.lower() in ("bearer", "token"):
        return value.strip()
    return ""


async def _presented_credential(request: web.Request) -> str:
    """Every way a caller can present the secret, cheapest first.

    A ``method: P`` command posts a form and carries the secret in the registered URL; a
    ``method: G`` command carries Mattermost's command token in the query string; a button click
    posts JSON to the URL baked into the attachment. Reading the form here is safe — aiohttp
    caches it on the request, so the handler parses the body exactly once.
    """
    header = _header_credential(request)
    if header:
        return header
    query = str(request.query.get("secret") or "").strip()
    if not query and request.method == "GET":
        query = str(request.query.get("token") or "").strip()
    if query:
        return query
    if request.method == "POST" and request.content_type in _FORM_CONTENT_TYPES:
        try:
            form = await request.post()
        except (ValueError, aiohttp.ClientError, UnicodeDecodeError):
            return ""  # unparseable body: no credential, and not worth a 500 to the caller
        return str(form.get("secret") or form.get("token") or "").strip()
    return ""


def _secret_matches(presented: str, expected: str) -> bool:
    """Constant-time compare. An unconfigured listener (no expected value) matches nothing."""
    if not presented or not expected:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


@web.middleware
async def _require_shared_secret(request: web.Request, handler: Any) -> web.StreamResponse:
    """Refuse any ``:8066`` request that cannot prove it comes from the Mattermost server.

    This runs before every handler, so an unauthenticated caller can never read the board, insert
    or archive a card, or reach Hindsight. The credential is never logged.
    """
    expected = _slash_secret()
    presented = await _presented_credential(request)
    if _secret_matches(presented, expected):
        return await handler(request)
    if not expected:
        logger.error(
            "Mattermost slash: refusing %s %s — %s is not set in this profile's secret scope",
            request.method, request.path, _SLASH_SECRET_ENV,
        )
    else:
        logger.warning(
            "Mattermost slash: refused unauthenticated %s %s from %s",
            request.method, request.path, request.remote or "unknown",
        )
    return web.Response(
        status=401,
        text="Unauthorized: a valid Mattermost integration secret is required.\n",
    )


def _kanban_action_attachments(active_filter: str = "") -> list[dict[str, Any]]:
    return [
        {
            "text": "⚡ **Quick Board Controls** _(click to update in-place)_",
            "actions": [
                {
                    "id": "btnkanbanready",
                    "name": "▶️ Ready Queue",
                    "type": "button",
                    "style": "primary" if active_filter == "ready" else "default",
                    "integration": {"url": _actions_url(), "context": {"op": "kanban_view", "filter": "ready"}},
                },
                {
                    "id": "btnkanbanrunning",
                    "name": "🟢 Running",
                    "type": "button",
                    "style": "primary" if active_filter == "running" else "default",
                    "integration": {"url": _actions_url(), "context": {"op": "kanban_view", "filter": "running"}},
                },
                {
                    "id": "btnkanbanblocked",
                    "name": "🔴 Blocked",
                    "type": "button",
                    "style": "danger" if active_filter == "blocked" else "default",
                    "integration": {"url": _actions_url(), "context": {"op": "kanban_view", "filter": "blocked"}},
                },
                {
                    "id": "btnkanbanretry",
                    "name": "🔄 Retry Blocked",
                    "type": "button",
                    "style": "success",
                    "integration": {"url": _actions_url(), "context": {"op": "kanban_retry_blocked"}},
                },
                {
                    "id": "btnkanbanstats",
                    "name": "📊 Board Stats",
                    "type": "button",
                    "style": "primary" if active_filter == "stats" else "default",
                    "integration": {"url": _actions_url(), "context": {"op": "kanban_view", "filter": "stats"}},
                },
            ],
        }
    ]


def _query_kanban(arg: str) -> tuple[str, list[dict[str, Any]]]:
    if not _KANBAN_DB.exists():
        return f"⚠️ `kanban.db` not found at `{_KANBAN_DB}`.", []
    arg_clean = (arg or "").strip().lower()
    conn = sqlite3.connect(f"file:{_KANBAN_DB}?mode=ro", uri=True)
    try:
        counts = dict(conn.execute("SELECT status, COUNT(*) FROM tasks GROUP BY status").fetchall())
        summary = (
            f"### ⚡ Hermes Kanban Board\n"
            f"🟢 **Running:** `{counts.get('running', 0)}` · "
            f"🟡 **Ready:** `{counts.get('ready', 0)}` · "
            f"🔴 **Blocked:** `{counts.get('blocked', 0)}` · "
            f"✅ **Done:** `{counts.get('done', 0)}` · "
            f"📦 **Archived:** `{counts.get('archived', 0)}`\n"
        )
        if arg_clean == "stats":
            by_agent = conn.execute(
                "SELECT COALESCE(assignee, 'unassigned'), status, COUNT(*) "
                "FROM tasks WHERE status IN ('running', 'ready', 'blocked') "
                "GROUP BY assignee, status ORDER BY COUNT(*) DESC"
            ).fetchall()
            if not by_agent:
                return summary + "\n_No active (running/ready/blocked) cards._", _kanban_action_attachments("stats")
            rows = ["| Assignee | Status | Count |", "| :--- | :--- | ---: |"]
            for assignee, st, cnt in by_agent:
                disp = "era" if assignee == "default" else assignee
                rows.append(f"| `@{disp}` | `{st}` | **{cnt}** |")
            return summary + "\n" + "\n".join(rows), _kanban_action_attachments("stats")

        status_map = {
            "ready": ("ready",),
            "running": ("running",),
            "in_progress": ("running",),
            "blocked": ("blocked",),
            "done": ("done",),
        }
        if arg_clean in status_map:
            statuses = status_map[arg_clean]
            placeholders = ",".join("?" for _ in statuses)
            cards = conn.execute(
                f"SELECT id, priority, status, assignee, title FROM tasks "
                f"WHERE status IN ({placeholders}) ORDER BY created_at DESC LIMIT 15",
                statuses,
            ).fetchall()
        elif arg_clean and arg_clean != "active":
            q = f"%{arg.strip()}%"
            cards = conn.execute(
                "SELECT id, priority, status, assignee, title FROM tasks "
                "WHERE title LIKE ? OR id LIKE ? OR assignee LIKE ? "
                "ORDER BY created_at DESC LIMIT 15",
                (q, q, q),
            ).fetchall()
        else:
            cards = conn.execute(
                "SELECT id, priority, status, assignee, title FROM tasks "
                "WHERE status IN ('running', 'ready', 'blocked') "
                "ORDER BY CASE status WHEN 'running' THEN 1 WHEN 'ready' THEN 2 ELSE 3 END, "
                "created_at DESC LIMIT 15"
            ).fetchall()

        if not cards:
            return (
                summary + f"\n_No cards matched filter `{arg_clean or 'active'}`._",
                _kanban_action_attachments(arg_clean),
            )

        prio_labels = {1: "high", 2: "normal", 3: "low"}
        lines = [
            summary,
            "| Card ID | Status | Priority | Owner | Title |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for cid, prio, st, owner, title in cards:
            short_title = (title or "").replace("|", "/").replace("\n", " ")[:85]
            disp_owner = "era" if (not owner or owner == "default") else owner
            prio_str = prio_labels.get(prio, str(prio or "normal"))
            lines.append(f"| `{cid}` | `{st}` | `{prio_str}` | `@{disp_owner}` | {short_title} |")
        return "\n".join(lines), _kanban_action_attachments(arg_clean)
    finally:
        conn.close()


def _retry_blocked_cards(card_id: Optional[str] = None) -> str:
    if not _KANBAN_DB.exists():
        return "⚠️ `kanban.db` not found."
    conn = sqlite3.connect(str(_KANBAN_DB), timeout=5.0)
    try:
        if card_id:
            cur = conn.execute(
                "UPDATE tasks SET status = 'ready', consecutive_failures = 0, "
                "claim_lock = NULL, claim_expires = NULL, worker_pid = NULL "
                "WHERE id = ? AND status = 'blocked'",
                (card_id,),
            )
            conn.commit()
            return f"🔄 Unblocked and re-queued card `{card_id}` (`{cur.rowcount}` updated)."
        cur = conn.execute(
            "UPDATE tasks SET status = 'ready', consecutive_failures = 0, "
            "claim_lock = NULL, claim_expires = NULL, worker_pid = NULL "
            "WHERE status = 'blocked'"
        )
        conn.commit()
        return f"🔄 Unblocked and re-queued **`{cur.rowcount}`** blocked card(s) to `ready`."
    finally:
        conn.close()


def _archive_card(card_id: str) -> str:
    if not _KANBAN_DB.exists():
        return "⚠️ `kanban.db` not found."
    conn = sqlite3.connect(str(_KANBAN_DB), timeout=5.0)
    try:
        cur = conn.execute(
            "UPDATE tasks SET status = 'archived', claim_lock = NULL, worker_pid = NULL WHERE id = ?",
            (card_id,),
        )
        conn.commit()
        return f"📦 Archived card `{card_id}` (`{cur.rowcount}` updated)."
    finally:
        conn.close()


def _dispatch_card(raw_text: str, user_name: str) -> tuple[str, list[dict[str, Any]]]:
    tokens = (raw_text or "").strip().split()
    if not tokens:
        return (
            "⚠️ **Usage:** `/dispatch <@agent> [high|normal|low] <task title>`\n"
            "Example: `/dispatch @cypher high Harden Redis rate-limiter connection pool`",
            [],
        )
    assignee = "cypher"
    priority = 2
    prio_map = {"high": 1, "urgent": 1, "p1": 1, "normal": 2, "p2": 2, "low": 3, "p3": 3}

    first = tokens[0].lstrip("@").lower()
    if first in _VALID_ASSIGNEES:
        assignee = _VALID_ASSIGNEES[first]
        tokens = tokens[1:]
    if tokens and tokens[0].lower() in prio_map:
        priority = prio_map[tokens[0].lower()]
        tokens = tokens[1:]

    title = " ".join(tokens).strip()
    if not title:
        return "⚠️ Please provide a task title after the agent name.", []

    card_id = f"t_{secrets.token_hex(4)}"
    now_ts = int(time.time())
    conn = sqlite3.connect(str(_KANBAN_DB), timeout=5.0)
    try:
        conn.execute(
            "INSERT INTO tasks (id, title, body, assignee, status, priority, created_by, created_at, consecutive_failures) "
            "VALUES (?, ?, ?, ?, 'ready', ?, ?, ?, 0)",
            (
                card_id,
                title,
                f"Dispatched via Mattermost `/dispatch` by @{user_name}.",
                assignee,
                priority,
                user_name,
                now_ts,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    disp_owner = "era" if assignee == "default" else assignee
    prio_name = {1: "high", 2: "normal", 3: "low"}.get(priority, "normal")
    msg = (
        f"### 🚀 Dispatched Kanban Card `{card_id}`\n"
        f"- **Title:** {title}\n"
        f"- **Owner:** `@{disp_owner}` · **Priority:** `{prio_name}` · **Status:** `ready`"
    )
    attachments = [
        {
            "text": f"Manage `{card_id}`:",
            "actions": [
                {
                    "id": "btndispatchqueue",
                    "name": "▶️ View Ready Queue",
                    "type": "button",
                    "style": "primary",
                    "integration": {"url": _actions_url(), "context": {"op": "kanban_view", "filter": "ready"}},
                },
                {
                    "id": "btndispatchcancel",
                    "name": f"🗑️ Archive {card_id}",
                    "type": "button",
                    "style": "danger",
                    "integration": {"url": _actions_url(), "context": {"op": "kanban_cancel_card", "card_id": card_id}},
                },
            ],
        }
    ]
    return msg, attachments


async def _probe_http(session: aiohttp.ClientSession, url: str, headers: Optional[dict[str, str]] = None) -> tuple[bool, int]:
    t0 = time.perf_counter()
    try:
        async with session.get(url, headers=headers or {}, timeout=aiohttp.ClientTimeout(total=2.5)) as resp:
            ms = int((time.perf_counter() - t0) * 1000)
            return resp.status < 500, ms
    except (TimeoutError, aiohttp.ClientError, OSError) as exc:  # refused, timed out, DNS, TLS
        logger.debug("Mattermost slash: probe %s failed: %s", url, exc)
        return False, int((time.perf_counter() - t0) * 1000)


async def _handle_health(session: aiohttp.ClientSession) -> tuple[str, list[dict[str, Any]]]:
    mm_ok, mm_ms = await _probe_http(session, f"{_MATTERMOST_URL}/api/v4/system/ping")
    hs_ok, hs_ms = await _probe_http(session, f"{_HINDSIGHT_URL}/version", _hindsight_headers())
    er_ok, er_ms = await _probe_http(session, f"{_ERATURE_URL}/health", _erature_headers())
    db_ok, db_ms = await _probe_http(session, _DASHBOARD_URL)

    gw_pid = "unknown"
    if _GATEWAY_PID_FILE.exists():
        try:
            gw_pid = str(json.loads(_GATEWAY_PID_FILE.read_text(encoding="utf-8-sig")).get("pid", "unknown"))
        except (OSError, ValueError, AttributeError) as exc:  # unreadable file, bad JSON, non-object
            logger.debug("Mattermost slash: gateway pid file unreadable: %s", exc)

    counts: dict[str, int] = {}
    if _KANBAN_DB.exists():
        conn = sqlite3.connect(f"file:{_KANBAN_DB}?mode=ro", uri=True)
        try:
            counts = dict(conn.execute("SELECT status, COUNT(*) FROM tasks GROUP BY status").fetchall())
        finally:
            conn.close()

    def _badge(ok: bool) -> str:
        return "🟢 `HEALTHY`" if ok else "🔴 `UNREACHABLE`"

    lines = [
        "### 🛡️ Erature Sovereign Stack Telemetry",
        "| Subsystem | Endpoint | Status | Latency |",
        "| :--- | :--- | :--- | ---: |",
        f"| **Mattermost Server** | `127.0.0.1:8065` | {_badge(mm_ok)} | `{mm_ms} ms` |",
        f"| **Hindsight Substrate (`hermes`, `sage`)** | `127.0.0.1:9999` | {_badge(hs_ok)} | `{hs_ms} ms` |",
        f"| **Erature Backend API** | `127.0.0.1:8001` | {_badge(er_ok)} | `{er_ms} ms` |",
        f"| **Hermes Web Dashboard** | `127.0.0.1:9119` | {_badge(db_ok)} | `{db_ms} ms` |",
        f"| **Hermes Multiplex Gateway** | `PID {gw_pid}` (`:8066`) | 🟢 `ACTIVE (8 Crew Profiles)` | `<1 ms` |",
        "",
        f"**Kanban Dispatcher:** 🟢 Running `{counts.get('running', 0)}` · 🟡 Ready `{counts.get('ready', 0)}` · 🔴 Blocked `{counts.get('blocked', 0)}` · ✅ Done `{counts.get('done', 0)}`",
    ]
    attachments = [
        {
            "text": "Telemetry Actions:",
            "actions": [
                {
                    "id": "btnhealthrefresh",
                    "name": "🔄 Refresh Telemetry",
                    "type": "button",
                    "style": "primary",
                    "integration": {"url": _actions_url(), "context": {"op": "health_refresh"}},
                },
                {
                    "id": "btnhealthkanban",
                    "name": "⚡ Open Kanban Board",
                    "type": "button",
                    "style": "default",
                    "integration": {"url": _actions_url(), "context": {"op": "kanban_view", "filter": "active"}},
                },
            ],
        }
    ]
    return "\n".join(lines), attachments


async def _handle_signal(session: aiohttp.ClientSession, arg: str) -> tuple[str, list[dict[str, Any]]]:
    arg_clean = (arg or "").strip().lower()
    headers = _erature_headers()
    try:
        if arg_clean == "scan":
            async with session.post(
                f"{_ERATURE_URL}/api/v1/signals/scan",
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=12),
            ) as resp:
                if resp.status < 400:
                    data = await resp.json()
                    ingested = data.get("ingested") or data.get("new_signals") or 0
                    return f"📡 **Signal Scan Completed:** `{ingested}` new signal(s) ingested.", []
        async with session.get(
            f"{_ERATURE_URL}/api/v1/signals?limit=6",
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=6),
        ) as resp:
            if resp.status == 200:
                payload = await resp.json()
                items = payload if isinstance(payload, list) else (payload.get("signals") or payload.get("items") or [])
                if items:
                    lines = [
                        "### 📡 Top Intelligence Signals",
                        "| Score | Source / Category | Headline |",
                        "| ---: | :--- | :--- |",
                    ]
                    top_title = ""
                    for item in items[:6]:
                        title = str(item.get("title") or item.get("headline") or "Untitled").replace("|", "/")[:90]
                        if not top_title:
                            top_title = title
                        score = item.get("score") or item.get("relevance_score") or "—"
                        src = item.get("source") or item.get("category") or "signal"
                        lines.append(f"| **`{score}`** | `{src}` | {title} |")
                    attachments = []
                    if top_title:
                        attachments = [
                            {
                                "text": "Actuate Top Signal:",
                                "actions": [
                                    {
                                        "id": "btnsignalpromote",
                                        "name": "⚡ Promote Top Signal to Kanban (@rayze)",
                                        "type": "button",
                                        "style": "primary",
                                        "integration": {
                                            "url": _actions_url(),
                                            "context": {
                                                "op": "signal_promote",
                                                "title": f"[SIGNAL] {top_title}",
                                                "assignee": "rayze",
                                            },
                                        },
                                    }
                                ],
                            }
                        ]
                    return "\n".join(lines), attachments
    except Exception as exc:  # health: allow BLE001 -- an optional feed; any failure falls back to the board
        logger.debug("Mattermost /signal query fallback: %s", exc)
    return _query_kanban("ready")


async def _resolve_hindsight_bank(
    session: aiohttp.ClientSession, raw_text: str, channel_id: str, channel_name: str
) -> tuple[str, str]:
    """Return (bank_id, cleaned_text). Routes to bank 'sage' when @sage is targeted or in @sage DM."""
    explicit_agent, cleaned = _extract_agent_target(raw_text, "recall")
    if explicit_agent == "sage":
        return "sage", cleaned
    if explicit_agent is not None:
        return "hermes", cleaned
    ch_info = await _fetch_channel_info(session, channel_id, channel_name)
    eff_name = str(ch_info.get("name") or channel_name)
    if _SAGE_BOT_USER_ID and _SAGE_BOT_USER_ID in eff_name.split("__"):
        return "sage", cleaned
    return "hermes", (raw_text or "").strip()


async def _handle_recall(
    session: aiohttp.ClientSession, query: str, channel_id: str = "", channel_name: str = ""
) -> str:
    bank_id, cleaned = await _resolve_hindsight_bank(session, query, channel_id, channel_name)
    q = cleaned or "recent priorities and deployment status"
    url = f"{_HINDSIGHT_URL}/v1/default/banks/{bank_id}/memories/recall"
    async with session.post(
        url,
        json={"query": q, "budget": "mid"},
        headers=_hindsight_headers(),
        timeout=aiohttp.ClientTimeout(total=18),
    ) as resp:
        if resp.status >= 400:
            return f"⚠️ Hindsight recall (`bank: {bank_id}`) returned HTTP {resp.status}."
        data = await resp.json()
    results = data.get("results") or []
    if not results:
        return f"👁️ **Hindsight Recall** (`bank: {bank_id}`, `{q}`) — _0 memories matched._"
    lines = [f"### 👁️ Hindsight (`bank: {bank_id}`) — Recalled {len(results)} Memories (`{q}`)"]
    for idx, item in enumerate(results[:8], 1):
        text = (item.get("text") or "").replace("\n", " ").strip()
        if len(text) > 260:
            text = text[:260] + "…"
        ftype = item.get("type") or "fact"
        lines.append(f"{idx}. **`[{ftype}]`** {text}")
    return "\n".join(lines)


async def _handle_retain(
    session: aiohttp.ClientSession, content: str, user_name: str, channel_id: str = "", channel_name: str = ""
) -> str:
    bank_id, text = await _resolve_hindsight_bank(session, content, channel_id, channel_name)
    if not text:
        return "⚠️ Usage: `/retain [@sage] <directive, decision, or fact to store in Hindsight>`"
    url = f"{_HINDSIGHT_URL}/v1/default/banks/{bank_id}/memories"
    tags = ["mattermost", "directive", f"profile:{'sage' if bank_id == 'sage' else 'default'}"]
    payload = {
        "items": [
            {
                "content": f"[Mattermost directive from @{user_name}]: {text}",
                "context": "mattermost",
                "tags": tags,
            }
        ],
        "async": False,
    }
    async with session.post(
        url,
        json=payload,
        headers=_hindsight_headers(),
        timeout=aiohttp.ClientTimeout(total=12),
    ) as resp:
        if resp.status >= 400:
            body = await resp.text()
            return f"⚠️ Hindsight retain (`bank: {bank_id}`) failed (HTTP {resp.status}): `{body[:160]}`"
    return f"👁️ **Retained to Hindsight (`bank: {bank_id}`):**\n> {text}"


async def _handle_brief(session: aiohttp.ClientSession) -> tuple[str, list[dict[str, Any]]]:
    try:
        async with session.get(
            f"{_ERATURE_URL}/api/v1/briefs/latest",
            headers=_erature_headers(),
            timeout=aiohttp.ClientTimeout(total=5),
        ) as resp:
            if resp.status == 200:
                b = await resp.json()
                title = b.get("title") or "Latest Executive Brief"
                summary = (b.get("summary") or b.get("content") or "")[:1800]
                if summary:
                    return f"### 🌅 {title}\n\n{summary}", _kanban_action_attachments("")
    except (TimeoutError, aiohttp.ClientError, ValueError, AttributeError) as exc:  # no brief yet
        logger.debug("Mattermost slash: brief unavailable, showing the board: %s", exc)
    return _query_kanban("")


_CHANNEL_TYPE_MAP = {"D": "dm", "G": "group", "P": "group", "O": "channel"}
_CHANNEL_INFO_CACHE: dict[str, dict[str, Any]] = {}

# Curated Hermes session & gateway slash command menu for Mattermost (mirrors Telegram's menu
# plus /reset, /compact, /hstatus, and /hhelp where Mattermost reserves /status and /help).
# Tuple layout: (trigger, canonical_hermes_cmd, display_name, description, args_hint)
_HERMES_MATTERMOST_COMMANDS: list[tuple[str, str, str, str, str]] = [
    # Daily-driver session & model controls
    ("reset", "reset", "Hermes · Reset Session", "Reset the current Hermes session (fresh session ID + history)", "[@agent|all] [name]"),
    ("new", "new", "Hermes · New Session", "Start a new Hermes session (fresh session ID + history)", "[@agent|all] [name]"),
    ("restart", "restart", "Hermes · Restart Gateway", "Gracefully restart the Hermes gateway after draining active runs", ""),
    ("stop", "stop", "Hermes · Stop", "Stop the running Hermes agent or background processes in this chat", "[@agent|all]"),
    ("hstatus", "status", "Hermes · Status", "Show Hermes session, model, token, and context info", "[@agent]"),
    ("model", "model", "Hermes · Model", "View or switch model (session-scoped; --global to persist)", "[@agent] [model] [--provider name] [--global]"),
    ("reasoning", "reasoning", "Hermes · Reasoning", "Manage reasoning effort and display (none/low/medium/high/max/show/hide)", "[@agent] [level|show|hide] [--global]"),
    ("personality", "personality", "Hermes · Personality", "Set or inspect a predefined personality", "[@agent] [name]"),
    ("retry", "retry", "Hermes · Retry", "Retry the last message (resend to agent)", "[@agent]"),
    ("undo", "undo", "Hermes · Undo", "Back up N user turns and re-prompt (default 1)", "[@agent] [N]"),
    ("compress", "compress", "Hermes · Compress Context", "Compress conversation context (here [N] | focus topic | --preview)", "[@agent] [here [N] | focus topic | --preview]"),
    ("compact", "compact", "Hermes · Compact Context", "Compact conversation context (alias for /compress)", "[@agent] [here [N] | focus topic | --preview]"),
    ("context", "context", "Hermes · Context Window", "Show detailed context window usage gauge, breakdown, and compression stats", "[@agent] [all]"),
    ("usage", "usage", "Hermes · Token Usage", "Show token usage and rate limits", "[@agent] [reset [--force]]"),
    ("sessions", "sessions", "Hermes · Sessions", "Browse and resume previous Hermes sessions", "[@agent]"),
    ("resume", "resume", "Hermes · Resume Session", "Resume a previously-named Hermes session", "[@agent] [name]"),
    ("title", "title", "Hermes · Session Title", "Set a title for the current Hermes session", "[@agent] [name]"),
    ("branch", "branch", "Hermes · Branch Session", "Branch the current session (--here stays in current chat)", "[@agent] [--here] [name]"),
    ("save", "save", "Hermes · Save Conversation", "Export the current conversation (json|md|html)", "[@agent] <json|md|html> [filename] [redact]"),
    ("rollback", "rollback", "Hermes · Rollback Checkpoint", "List or restore filesystem checkpoints", "[@agent] [number] [--all]"),
    # Background, steering & multi-turn orchestration
    ("queue", "queue", "Hermes · Queue Prompt", "Queue a prompt for the next turn, or list/edit/rm/move/clear queued prompts", "[@agent] [<prompt>|list|clear]"),
    ("steer", "steer", "Hermes · Steer Turn", "Inject a message after the next tool call without interrupting", "[@agent] <prompt>"),
    ("bg", "bg", "Hermes · Background Run", "Run a prompt in a separate background session", "[@agent] <prompt>"),
    ("btw", "btw", "Hermes · Side Question", "Ask a side question about the current conversation without interrupting it", "[@agent] <question>"),
    ("goal", "goal", "Hermes · Standing Goal", "Set or manage a standing goal Hermes works on across turns until achieved", "[@agent] [text | show | pause | resume | clear | status]"),
    ("subgoal", "subgoal", "Hermes · Subgoal", "Add or manage extra criteria on the active goal", "[@agent] [text | remove N | clear]"),
    ("loop", "loop", "Hermes · Recurring Loop", "Re-run a prompt on a recurring interval in this session", "[@agent] [interval] <prompt> | status | pause | resume | stop"),
    ("heartbeat", "heartbeat", "Hermes · Heartbeat", "Set a recurring prompt that re-enters this session when idle", "[@agent] [every <interval> <prompt> | status | pause | resume | clear]"),
    ("plan", "plan", "Hermes · Plan", "Write a markdown implementation plan to .hermes/plans/ without executing", "[@agent] [task]"),
    ("learn", "learn", "Hermes · Learn Skill", "Learn a reusable skill from anything you describe", "[@agent] <what to learn from>"),
    ("review", "review", "Hermes · Code Review", "Spawn an independent subagent to review the work just discussed", "[@agent] [review instructions]"),
    ("refine", "refine", "Hermes · Refine Memory", "Review this conversation now and save lessons to memory/skills", "[@agent] [focus instructions]"),
    ("moa", "moa", "Hermes · Mixture of Agents", "Run one prompt through the default Mixture of Agents preset", "[@agent] <prompt>"),
    ("agents", "agents", "Hermes · Active Agents", "Show active agents and running tasks", "[@agent]"),
    # Approvals & runtime toggles
    ("approve", "approve", "Hermes · Approve Command", "Approve a pending dangerous command", "[@agent] [session|always]"),
    ("deny", "deny", "Hermes · Deny Command", "Deny a pending dangerous command", "[@agent] [all] [reason]"),
    ("approvals", "approvals", "Hermes · Approvals Mode", "Show or set the persistent dangerous-command approval mode", "[@agent] [manual|smart|off]"),
    ("yolo", "yolo", "Hermes · YOLO Mode", "Toggle YOLO mode (skip all dangerous command approvals)", "[@agent]"),
    ("fast", "fast", "Hermes · Fast Mode", "Fast mode — Priority Processing (normal/fast/auto/cold/ultrafast/status)", "[@agent] [normal|fast|auto|status] [--global]"),
    ("voice", "voice", "Hermes · Voice Mode", "Toggle voice / TTS mode", "[@agent] [on|off|tts|status]"),
    ("verbose", "verbose", "Hermes · Verbose Progress", "Cycle tool progress display: off -> new -> all -> verbose", "[@agent]"),
    ("busy", "busy", "Hermes · Busy Mode", "Control how messages behave while Hermes is working", "[@agent] [queue|steer|interrupt|status]"),
    ("footer", "footer", "Hermes · Reply Footer", "Toggle gateway runtime-metadata footer on final replies", "[@agent] [on|off|status]"),
    ("autoprune", "autoprune", "Hermes · Autoprune", "Turn automatic pruning of old sessions on or off", "[@agent] [on|off|later|status]"),
    ("sethome", "sethome", "Hermes · Set Home Channel", "Set this chat as the Hermes home channel", "[@agent]"),
    ("discard", "discard", "Hermes · Discard Lost Turn", "Drop a turn lost when Hermes restarted so this chat's queue runs again", "[@agent]"),
    ("pause", "pause", "Hermes · Pause Work", "Pause new work globally (emergency stop); '/pause off' resumes", "[reason | off]"),
    # Skills, memory & maintenance
    ("memory", "memory", "Hermes · Memory Gate", "Review pending memory writes / toggle the approval gate", "[@agent] [pending|approve|reject|approval]"),
    ("reload_mcp", "reload-mcp", "Hermes · Reload MCP", "Reload MCP servers from config", "[@agent]"),
    ("reload_skills", "reload-skills", "Hermes · Reload Skills", "Re-scan ~/.hermes/skills/ for newly installed or removed skills", "[@agent]"),
    ("curator", "curator", "Hermes · Skill Curator", "Background skill maintenance (status, run, pin, archive, list-archived)", "[@agent] [subcommand]"),
    ("suggestions", "suggestions", "Hermes · Suggestions", "Review suggested automations (accept/dismiss/catalog)", "[@agent] [accept|dismiss N | catalog]"),
    ("blueprint", "blueprint", "Hermes · Blueprint", "Set up an automation from a blueprint template", "[@agent] [name] [slot=value ...]"),
    ("bundles", "bundles", "Hermes · Skill Bundles", "List skill bundles (aliases /<name> for multiple skills)", "[@agent]"),
    ("init", "init", "Hermes · Init AGENTS.md", "Generate or update AGENTS.md project instructions from a repo scan", "[@agent] [notes]"),
    # Info & diagnostics
    ("commands", "commands", "Hermes · Commands Menu", "Browse all Hermes commands and skills (paginated)", "[@agent] [page]"),
    ("hhelp", "help", "Hermes · Help", "Show available Hermes commands (/hhelp skills lists skill commands)", "[@agent] [skills|<filter>]"),
    ("whoami", "whoami", "Hermes · Whoami", "Show your Hermes slash command access (admin / user)", "[@agent]"),
    ("profile", "profile", "Hermes · Profile Info", "Show active Hermes profile name and home directory", "[@agent]"),
    ("insights", "insights", "Hermes · Usage Insights", "Show usage insights and analytics", "[@agent] [days]"),
    ("diff", "diff", "Hermes · Git Diff", "Show git changes in the working directory", "[@agent] [staged|all|session] [--stat]"),
    ("version", "version", "Hermes · Version", "Show Hermes Agent version", "[@agent]"),
    ("egress", "egress", "Hermes · Egress Status", "Show Docker egress proxy status", "[@agent] [status]"),
    ("platform", "platform", "Hermes · Platform Control", "Pause, resume, or list a failing gateway platform", "<pause|resume|list> [name]"),
    ("update", "update", "Hermes · Update", "Update Hermes Agent to the latest version", ""),
    ("debug", "debug", "Hermes · Debug Report", "Upload debug report (system info + logs) and get shareable links", "[nous|local]"),
]

_HERMES_TRIGGER_TO_CANONICAL: dict[str, str] = {
    trig: canonical for trig, canonical, _, _, _ in _HERMES_MATTERMOST_COMMANDS
}
_HERMES_TRIGGER_TO_CANONICAL.update({
    "reload-mcp": "reload-mcp",
    "reload-skills": "reload-skills",
    "codex-runtime": "codex-runtime",
    "codex_runtime": "codex-runtime",
    "ctx": "context",
    "q": "queue",
    "s": "steer",
    "hb": "heartbeat",
    "bp": "blueprint",
    "v": "version",
})


def _get_adapter_registry() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (by_username, by_user_id) maps of live MattermostAdapter instances in this process."""
    import gc
    import sys as _sys

    reg = getattr(_sys, "_hermes_mattermost_adapters", None)
    if not isinstance(reg, dict):
        reg = {"by_username": {}, "by_user_id": {}}
        _sys._hermes_mattermost_adapters = reg
    by_username = reg.setdefault("by_username", {})
    by_user_id = reg.setdefault("by_user_id", {})

    # Fallback discovery via gc if any profile connected before _hermes_mattermost_adapters existed
    if len(by_user_id) < 8:
        try:
            for obj in gc.get_objects():
                if type(obj).__name__ == "MattermostAdapter" and getattr(obj, "_running", False):
                    b_uid = getattr(obj, "_bot_user_id", None)
                    b_uname = getattr(obj, "_bot_username", None)
                    o_prof = getattr(obj, "_owner_profile", None)
                    if b_uid:
                        by_user_id[str(b_uid)] = obj
                    if b_uname:
                        by_username[str(b_uname).lower()] = obj
                    if o_prof:
                        by_username[str(o_prof).lower()] = obj
        except Exception as exc:  # health: allow BLE001 -- walking gc.get_objects() can raise on any shape
            logger.debug("Mattermost slash: adapter registry gc scan stopped: %s", exc)
    return by_username, by_user_id


async def _fetch_channel_info(
    session: aiohttp.ClientSession, channel_id: str, fallback_name: str
) -> dict[str, Any]:
    if not channel_id:
        return {"type": "D" if "__" in fallback_name else "O", "name": fallback_name}
    cached = _CHANNEL_INFO_CACHE.get(channel_id)
    if cached:
        return cached
    headers = _mattermost_headers()
    if headers:
        try:
            async with session.get(
                f"{_MATTERMOST_URL}/api/v4/channels/{channel_id}",
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=4),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if isinstance(data, dict):
                        _CHANNEL_INFO_CACHE[channel_id] = data
                        return data
        except (TimeoutError, aiohttp.ClientError, ValueError) as exc:
            logger.debug("Mattermost slash: channel info lookup failed for %s: %s", channel_id, exc)
    return {"type": "D" if "__" in fallback_name else "O", "name": fallback_name}


def _extract_agent_target(text: str, canonical_cmd: str) -> tuple[Optional[str], str]:
    """Extract optional leading or trailing @<agent> (or 'all' for reset/new/stop) from slash args."""
    stripped = (text or "").strip()
    if not stripped:
        return None, ""
    tokens = stripped.split()
    first_raw = tokens[0]
    if first_raw.startswith("@"):
        cand = first_raw[1:].lower()
        if cand in _VALID_ASSIGNEES or cand == "all":
            return ("era" if cand == "default" else cand), " ".join(tokens[1:]).strip()
    if first_raw.lower() == "all" and canonical_cmd in {"reset", "new", "stop", "compress", "compact"}:
        return "all", " ".join(tokens[1:]).strip()
    if len(tokens) >= 1 and tokens[-1].startswith("@"):
        cand = tokens[-1][1:].lower()
        if cand in _VALID_ASSIGNEES or cand == "all":
            return ("era" if cand == "default" else cand), " ".join(tokens[:-1]).strip()
    return None, stripped


def _adapter_from_channel_parts(channel_name: str, by_user_id: dict[str, Any]) -> Optional[Any]:
    """The adapter whose bot user id appears in a Hermes DM channel name (``<a>__<b>``), or None."""
    return next((by_user_id[part] for part in channel_name.split("__") if part in by_user_id), None)


async def _adapter_from_dm_members(
    session: aiohttp.ClientSession, channel_id: str, by_user_id: dict[str, Any]
) -> Optional[Any]:
    """The adapter that is a member of this DM channel, or None — a DM never guesses its owner."""
    headers = _mattermost_headers()
    if not headers or not channel_id:
        return None
    try:
        async with session.get(
            f"{_MATTERMOST_URL}/api/v4/channels/{channel_id}/members",
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=4),
        ) as resp:
            if resp.status != 200:
                return None
            members = await resp.json()
    except (TimeoutError, aiohttp.ClientError, ValueError) as exc:
        logger.debug("Mattermost slash: DM member lookup failed for %s: %s", channel_id, exc)
        return None
    if not isinstance(members, list):
        return None
    return next(
        (by_user_id[uid] for uid in (str(m.get("user_id") or "") for m in members if isinstance(m, dict))
         if uid in by_user_id),
        None,
    )


async def _resolve_target_adapters(
    session: aiohttp.ClientSession,
    channel_id: str,
    channel_name: str,
    chat_type: str,
    canonical_cmd: str,
    explicit_agent: Optional[str],
) -> list[Any]:
    by_username, by_user_id = _get_adapter_registry()
    all_unique = list({id(ad): ad for ad in by_user_id.values()}.values()) or list(
        {id(ad): ad for ad in by_username.values()}.values()
    )
    if not all_unique:
        return []

    if explicit_agent == "all":
        matched: list[Any] = []
        for ad in all_unique:
            b_uname = str(getattr(ad, "_bot_username", "")).lower()
            active_keys = getattr(ad, "_active_sessions", {}) or {}
            runner = getattr(ad, "gateway_runner", None)
            store_entries = getattr(getattr(runner, "session_store", None), "_entries", {}) or {}
            if (
                b_uname == "era"
                or any(channel_id in str(k) for k in active_keys)
                or any(channel_id in str(k) for k in store_entries)
            ):
                matched.append(ad)
        return matched or all_unique[:1]

    if explicit_agent:
        ad = by_username.get(explicit_agent.lower())
        if ad is not None:
            return [ad]
        return []

    if chat_type == "dm":
        if "__" in channel_name:
            # Never fall back to @era in a non-Hermes DM channel (e.g. @sage DM)
            found = _adapter_from_channel_parts(channel_name, by_user_id)
            return [found] if found is not None else []
        found = await _adapter_from_dm_members(session, channel_id, by_user_id)
        return [found] if found is not None else []

    # Shared channel without @agent mention:
    # For busy/interrupt commands (/stop, /steer, /queue, /btw, /approve, /deny), route to any
    # adapter currently running an active turn in this channel.
    if canonical_cmd in {"stop", "steer", "queue", "btw", "approve", "deny", "pause"}:
        active_in_channel = [
            ad
            for ad in all_unique
            if any(channel_id in str(k) for k in (getattr(ad, "_active_sessions", {}) or {}))
        ]
        if active_in_channel:
            return active_in_channel

    era_ad = by_username.get("era") or by_username.get("default") or all_unique[0]
    return [era_ad]


async def _dispatch_hermes_command(
    session: aiohttp.ClientSession,
    form: Any,
    cmd: str,
    text: str,
    user_name: str,
) -> Optional[web.Response]:
    canonical_cmd = _HERMES_TRIGGER_TO_CANONICAL.get(cmd, cmd)
    channel_id = str(form.get("channel_id") or "").strip()
    raw_channel_name = str(form.get("channel_name") or "").strip()
    user_id = str(form.get("user_id") or "").strip()
    root_id = str(form.get("root_id") or "").strip()

    ch_info = await _fetch_channel_info(session, channel_id, raw_channel_name)
    eff_channel_name = str(ch_info.get("name") or raw_channel_name)
    raw_type = str(ch_info.get("type") or ("D" if "__" in eff_channel_name else "O"))
    chat_type = _CHANNEL_TYPE_MAP.get(raw_type, "channel")
    is_dm = chat_type == "dm"

    explicit_agent, cleaned_text = _extract_agent_target(text, canonical_cmd)

    adapters = await _resolve_target_adapters(
        session, channel_id, eff_channel_name, chat_type, canonical_cmd, explicit_agent
    )
    if not adapters:
        return web.json_response(
            {
                "response_type": "ephemeral",
                "text": f"⚠️ No connected Hermes Mattermost adapter found to execute `/{canonical_cmd}` in this channel.",
            }
        )

    from gateway.platforms.base import resolve_channel_prompt
    from gateway.platforms.event import MessageEvent, MessageType

    thread_id = None if is_dm else (root_id or None)
    cmd_text = f"/{canonical_cmd} {cleaned_text}".strip()
    for adapter in adapters:
        source = adapter.build_source(
            chat_id=channel_id,
            chat_type=chat_type,
            user_id=user_id,
            user_name=user_name.lstrip("@") or user_id,
            thread_id=thread_id,
        )
        event = MessageEvent(
            text=cmd_text,
            message_type=MessageType.COMMAND,
            source=source,
            raw_message=dict(form),
            message_id="",
            channel_prompt=resolve_channel_prompt(adapter.config.extra, channel_id, None),
        )
        await adapter.handle_message(event)

    return web.json_response({})


async def sync_hermes_slash_commands(session: aiohttp.ClientSession) -> int:
    """Ensure all Hermes session/gateway slash commands are registered on the Mattermost team.

    Every registration carries the shared secret in its request URL: the listener refuses anything
    else, so a URL registered without it would leave the command dead. Without a configured secret
    nothing is written at all — overwriting a working registration with one the listener must
    refuse would only trade a working command for a confusing 401.
    """
    await asyncio.sleep(2)
    headers = _mattermost_headers()
    if not headers:
        return 0
    if not _slash_secret():
        logger.error(
            "Mattermost: %s is not set — the :8066 listener refuses every request, so the slash "
            "command menu is left as registered", _SLASH_SECRET_ENV,
        )
        return 0
    webhook_url = _slash_webhook_url()
    try:
        team_id = str(get_scoped_secret("MATTERMOST_TEAM_ID", "") or "").strip()
        if not team_id:
            async with session.get(
                f"{_MATTERMOST_URL}/api/v4/teams",
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=8),
            ) as resp:
                if resp.status == 200:
                    teams = await resp.json()
                    if isinstance(teams, list) and teams:
                        team_id = str(teams[0].get("id") or "")
        if not team_id:
            return 0

        async with session.get(
            f"{_MATTERMOST_URL}/api/v4/commands",
            headers=headers,
            params={"team_id": team_id, "custom_only": "false"},
            timeout=aiohttp.ClientTimeout(total=18),
        ) as resp:
            if resp.status != 200:
                return 0
            all_cmds = await resp.json()

        builtin_triggers = {str(c.get("trigger") or "").lower() for c in all_cmds if not c.get("id")}
        custom_by_trigger = {
            str(c.get("trigger") or "").lower(): c for c in all_cmds if c.get("id")
        }

        registered_or_updated = 0
        for trig, _canonical, disp_name, desc, hint in _HERMES_MATTERMOST_COMMANDS:
            t_low = trig.lower()
            if t_low in builtin_triggers:
                continue
            existing = custom_by_trigger.get(t_low)
            payload = {
                "team_id": team_id,
                "trigger": t_low,
                "method": "P",
                "url": webhook_url,
                "display_name": disp_name,
                "description": desc[:128],
                "auto_complete": True,
                "auto_complete_desc": desc[:128],
                "auto_complete_hint": hint[:128],
            }
            if existing is None:
                async with session.post(
                    f"{_MATTERMOST_URL}/api/v4/commands",
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=8),
                ) as c_resp:
                    if c_resp.status in (200, 201):
                        registered_or_updated += 1
            else:
                if (
                    existing.get("url") != webhook_url
                    or not existing.get("auto_complete")
                    or existing.get("auto_complete_desc") != desc[:128]
                    or existing.get("auto_complete_hint") != hint[:128]
                ):
                    cmd_id = existing["id"]
                    put_payload = {**existing, **payload, "id": cmd_id}
                    async with session.put(
                        f"{_MATTERMOST_URL}/api/v4/commands/{cmd_id}",
                        headers=headers,
                        json=put_payload,
                        timeout=aiohttp.ClientTimeout(total=8),
                    ) as u_resp:
                        if u_resp.status == 200:
                            registered_or_updated += 1
        if registered_or_updated:
            logger.info(
                "Mattermost: synced %d Hermes session/gateway slash commands on team %s",
                registered_or_updated,
                team_id,
            )
        return registered_or_updated
    except (TimeoutError, aiohttp.ClientError, ValueError, KeyError, TypeError) as exc:
        logger.debug("Mattermost slash command menu sync skipped: %s", exc)
        return 0


async def _builtin_slash_reply(
    session: aiohttp.ClientSession, cmd: str, text: str, form: Any, user_name: str
) -> Optional[tuple[str, list[dict[str, Any]]]]:
    """Run a built-in slash command → (reply, attachments); ``None`` when ``cmd`` is not built in."""
    channel_id = str(form.get("channel_id") or "").strip()
    channel_name = str(form.get("channel_name") or "").strip()

    async def _kanban() -> tuple[str, list[dict[str, Any]]]:
        return _query_kanban(text)

    async def _dispatch() -> tuple[str, list[dict[str, Any]]]:
        return _dispatch_card(text, user_name)

    async def _recall() -> tuple[str, list[dict[str, Any]]]:
        return await _handle_recall(session, text, channel_id, channel_name), []

    async def _retain() -> tuple[str, list[dict[str, Any]]]:
        return await _handle_retain(session, text, user_name, channel_id, channel_name), []

    handlers = {
        "kanban": _kanban,
        "dispatch": _dispatch,
        "brief": lambda: _handle_brief(session),
        "health": lambda: _handle_health(session),
        "signal": lambda: _handle_signal(session, text),
        "recall": _recall,
        "retain": _retain,
    }
    handler = handlers.get(cmd)
    return None if handler is None else await handler()


async def _slash_handler(request: web.Request) -> web.Response:
    if request.method == "POST":
        form = await request.post()
    else:
        form = request.query
    cmd = str(form.get("command") or "").strip().lstrip("/").lower()
    text = str(form.get("text") or "").strip()
    user_name = str(form.get("user_name") or "primarch")

    session: aiohttp.ClientSession = request.app["http_session"]
    attachments: list[dict[str, Any]] = []
    try:
        builtin = await _builtin_slash_reply(session, cmd, text, form, user_name)
        if builtin is None:
            hermes_resp = await _dispatch_hermes_command(session, form, cmd, text, user_name)
            if hermes_resp is not None:
                return hermes_resp
            reply = f"Unknown slash command `/{cmd}`."
        else:
            reply, attachments = builtin
    except Exception as exc:  # health: allow BLE001 -- a slash command must never 500 Mattermost's webhook
        logger.warning("Mattermost slash command /%s error: %s", cmd, exc, exc_info=True)
        reply = f"⚠️ Error executing `/{cmd}`: `{exc}`"

    payload: dict[str, Any] = {
        "response_type": "in_channel",
        "username": "Erature Command",
        "text": reply,
    }
    if attachments:
        payload["attachments"] = attachments
    return web.json_response(payload)


async def _action_reply(
    session: aiohttp.ClientSession, op: str, ctx: dict[str, Any]
) -> tuple[str, list[dict[str, Any]]]:
    """Run one interactive-action op → (message, attachments); an unknown op shows the board."""

    async def _view() -> tuple[str, list[dict[str, Any]]]:
        board_filter = str(ctx.get("filter") or "")
        return _query_kanban(board_filter if board_filter != "active" else "")

    async def _retry() -> tuple[str, list[dict[str, Any]]]:
        card_id = ctx.get("card_id")
        banner = _retry_blocked_cards(str(card_id) if card_id else None)
        board_msg, attachments = _query_kanban("ready")
        return f"{banner}\n\n{board_msg}", attachments

    async def _cancel() -> tuple[str, list[dict[str, Any]]]:
        banner = _archive_card(str(ctx.get("card_id") or ""))
        board_msg, attachments = _query_kanban("ready")
        return f"{banner}\n\n{board_msg}", attachments

    async def _promote() -> tuple[str, list[dict[str, Any]]]:
        title = str(ctx.get("title") or "Investigate signal")
        assignee = str(ctx.get("assignee") or "rayze")
        return _dispatch_card(f"@{assignee} high {title}", "primarch")

    ops = {
        "kanban_view": _view,
        "kanban_retry_blocked": _retry,
        "kanban_cancel_card": _cancel,
        "health_refresh": lambda: _handle_health(session),
        "signal_promote": _promote,
    }
    handler = ops.get(op) or _view
    return await handler()


async def _actions_handler(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except (ValueError, aiohttp.ClientError):  # not JSON, or the wrong content type
        body = {}
    ctx = body.get("context") if isinstance(body, dict) else {}
    if not isinstance(ctx, dict):
        ctx = {}
    op = str(ctx.get("op") or "")
    session: aiohttp.ClientSession = request.app["http_session"]

    msg = ""
    attachments: list[dict[str, Any]] = []
    try:
        msg, attachments = await _action_reply(session, op, ctx)
    except Exception as exc:  # health: allow BLE001 -- a button click must never 500 the Mattermost proxy
        logger.warning("Mattermost action %s failed", op, exc_info=True)
        msg = f"⚠️ Action `{op}` failed: `{exc}`"

    update_obj: dict[str, Any] = {"message": msg}
    if attachments:
        update_obj["props"] = {"attachments": attachments}
    return web.json_response({"update": update_obj})


async def _kanban_event_watcher(app: web.Application) -> None:
    """Watch kanban.db for running->done or running->blocked transitions and notify #ops-kanban."""
    await asyncio.sleep(5)
    known_status: dict[str, str] = {}
    if _KANBAN_DB.exists():
        try:
            conn = sqlite3.connect(f"file:{_KANBAN_DB}?mode=ro", uri=True)
            try:
                for cid, st in conn.execute("SELECT id, status FROM tasks").fetchall():
                    known_status[str(cid)] = str(st or "")
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:  # board locked, or not there yet at boot
            logger.debug("Mattermost slash: kanban watcher could not seed: %s", exc)

    session: aiohttp.ClientSession = app["http_session"]
    while True:
        await asyncio.sleep(12)
        if not _KANBAN_DB.exists():
            continue
        headers = _mattermost_headers()
        if not headers:
            continue
        try:
            conn = sqlite3.connect(f"file:{_KANBAN_DB}?mode=ro", uri=True)
            try:
                rows = conn.execute(
                    "SELECT id, status, assignee, title, last_failure_error FROM tasks "
                    "WHERE status IN ('running', 'done', 'blocked', 'ready')"
                ).fetchall()
            finally:
                conn.close()

            for cid, st, assignee, title, err in rows:
                cid_str = str(cid)
                st_str = str(st or "")
                prev = known_status.get(cid_str)
                known_status[cid_str] = st_str
                if prev is None or prev == st_str:
                    continue
                disp_owner = "era" if (not assignee or assignee == "default") else assignee
                short_title = (title or "").replace("\n", " ")[:110]
                if prev == "running" and st_str == "done":
                    post_payload: dict[str, Any] = {
                        "channel_id": _OPS_KANBAN_CHANNEL_ID,
                        "message": f"✅ **Kanban Card Completed:** `{cid_str}` (`@{disp_owner}`) — {short_title}",
                    }
                    await session.post(f"{_MATTERMOST_URL}/api/v4/posts", headers=headers, json=post_payload)
                elif st_str == "blocked" and prev != "blocked":
                    err_snip = f"\n> `{str(err)[:180]}`" if err else ""
                    post_payload = {
                        "channel_id": _OPS_KANBAN_CHANNEL_ID,
                        "message": f"🔴 **Kanban Card Blocked:** `{cid_str}` (`@{disp_owner}`) — {short_title}{err_snip}",
                        "props": {
                            "attachments": [
                                {
                                    "text": f"Quick Recovery for `{cid_str}`:",
                                    "actions": [
                                        {
                                            "id": "btnunblockcard",
                                            "name": f"🔄 Unblock & Re-queue {cid_str}",
                                            "type": "button",
                                            "style": "success",
                                            "integration": {
                                                "url": _actions_url(),
                                                "context": {"op": "kanban_retry_blocked", "card_id": cid_str},
                                            },
                                        }
                                    ],
                                }
                            ]
                        },
                    }
                    await session.post(f"{_MATTERMOST_URL}/api/v4/posts", headers=headers, json=post_payload)
        except asyncio.CancelledError:
            return
        except Exception as exc:  # health: allow BLE001 -- one bad tick must not stop the watcher
            logger.debug("Kanban event watcher tick error: %s", exc)


def _build_app(session: aiohttp.ClientSession) -> web.Application:
    """The authenticated ``:8066`` application: one middleware in front of two routes.

    Split out of ``start_slash_server`` so a test can drive the real middleware and the real
    handlers without binding a port or starting the watcher.
    """
    app = web.Application(middlewares=[_require_shared_secret])
    app["http_session"] = session
    app.router.add_post("/slash", _slash_handler)
    app.router.add_get("/slash", _slash_handler)
    app.router.add_post("/actions", _actions_handler)
    return app


async def start_slash_server(port: int = 8066) -> web.AppRunner | None:
    try:
        app = _build_app(aiohttp.ClientSession())
        app["watcher_task"] = asyncio.create_task(_kanban_event_watcher(app))
        app["sync_task"] = asyncio.create_task(sync_hermes_slash_commands(app["http_session"]))

        async def _cleanup(app_obj: web.Application) -> None:
            for tk in ("watcher_task", "sync_task"):
                t_obj = app_obj.get(tk)
                if t_obj:
                    t_obj.cancel()
            await app_obj["http_session"].close()

        app.on_cleanup.append(_cleanup)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", port)
        await site.start()
        if not _slash_secret():
            logger.error(
                "Mattermost slash server on :%d has no %s in this profile's secret scope — every "
                "request will be refused with 401 until it is configured", port, _SLASH_SECRET_ENV,
            )
        logger.info(
            "Mattermost native slash & actions server listening on 0.0.0.0:%d (/slash, /actions; "
            "shared-secret auth %s)", port, "ON" if _slash_secret() else "NOT CONFIGURED",
        )
        return runner
    except Exception as exc:  # health: allow BLE001 -- a failed bind must not take the transport down
        logger.warning("Could not start Mattermost slash server on :%d: %s", port, exc, exc_info=True)
        return None
