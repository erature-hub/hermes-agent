"""Missed-DM catch-up answers a DM that arrived while the gateway was restarting — inside a window.

The transport does not redeliver posts missed while the socket was down, so on connect the adapter
replays the latest DM post when the bot still owes an answer. The window is the safety property:
an old post is stale context, not a live question, and answering it out of the blue is worse than
staying quiet.

Contract:
C1 A DM from an allowed user inside the window is replayed as a normal posted event.
C2 A DM older than the window is not.
C3 A DM whose latest post is already the bot's own is not.
C4 A DM from a user who is not explicitly allowed is not looked at, and no user means no lookups.
"""
import json
import time
from types import SimpleNamespace

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.mattermost import adapter as adapter_module
from plugins.platforms.mattermost.adapter import MattermostAdapter

BOT_USER_ID = "bot_user_id"
ALLOWED_USER_ID = "user_123"
MINUTE_MS = 60 * 1000


def _adapter() -> MattermostAdapter:
    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="test-token",
                                               extra={"url": "https://mm.example.com"}))
    adapter._bot_user_id, adapter._bot_username = BOT_USER_ID, "hermes-bot"
    adapter._message_handler = lambda _event: None  # the runner wires this just after connect
    adapter._session = SimpleNamespace(closed=False)  # catch-up only runs on a live session
    return adapter


def _dm_post(sender_id: str, age_ms: int, message: str = "are you there?") -> dict:
    return {"id": "post_dm_1", "user_id": sender_id, "channel_id": "dm_chan", "message": message,
            "create_at": int(time.time() * 1000) - age_ms}


def _wire_api(adapter, latest_post, monkeypatch):
    """Stub the two REST reads catch-up performs, and record the replayed events."""
    calls = {"direct": 0, "replayed": []}

    async def api_post(path, payload):
        assert path == "channels/direct" and payload == [BOT_USER_ID, ALLOWED_USER_ID], (path, payload)
        calls["direct"] += 1
        return {"id": "dm_chan"}

    async def api_get(path):
        assert path == "channels/dm_chan/posts?per_page=5", path
        return {"order": [latest_post["id"]], "posts": {latest_post["id"]: latest_post}}

    async def resolve_username(user_id):
        return "alice" if user_id == ALLOWED_USER_ID else user_id

    async def handle_ws_event(event):
        calls["replayed"].append(event)

    monkeypatch.setattr(adapter, "_api_post", api_post)
    monkeypatch.setattr(adapter, "_api_get", api_get)
    monkeypatch.setattr(adapter, "_resolve_username", resolve_username)
    monkeypatch.setattr(adapter, "_handle_ws_event", handle_ws_event)
    monkeypatch.setattr(adapter_module, "_DM_CATCH_UP_SETTLE_S", 0.0)
    monkeypatch.setattr(adapter_module, "_DM_CATCH_UP_HANDLER_WAIT_S", 1.0)
    monkeypatch.setenv("MATTERMOST_ALLOWED_USERS", ALLOWED_USER_ID)
    return calls


@pytest.mark.asyncio
async def test_a_dm_inside_the_window_is_replayed_as_a_posted_event(monkeypatch):
    """Contract: C1"""
    adapter = _adapter()
    calls = _wire_api(adapter, _dm_post(ALLOWED_USER_ID, 5 * MINUTE_MS), monkeypatch)

    await adapter._catch_up_missed_dms()

    assert len(calls["replayed"]) == 1, calls
    event = calls["replayed"][0]
    assert event["event"] == "posted"
    assert event["data"]["channel_type"] == "D"
    assert event["data"]["sender_name"] == "@alice"
    assert json.loads(event["data"]["post"])["id"] == "post_dm_1"


@pytest.mark.asyncio
@pytest.mark.parametrize("age_ms, replayed", [
    (59 * MINUTE_MS, True),          # inside the default 60-minute window
    (61 * MINUTE_MS, False),         # just outside it
    (6 * 60 * MINUTE_MS, False),     # stale enough to be history, not a question
])
async def test_the_window_boundary_decides_whether_a_dm_is_answered(monkeypatch, age_ms, replayed):
    """Contract: C1, C2"""
    adapter = _adapter()
    calls = _wire_api(adapter, _dm_post(ALLOWED_USER_ID, age_ms), monkeypatch)

    await adapter._catch_up_missed_dms()

    assert (len(calls["replayed"]) == 1) is replayed, calls


@pytest.mark.asyncio
async def test_a_dm_the_bot_already_answered_is_not_replayed(monkeypatch):
    """Contract: C3 — the latest post is the bot's own reply, so there is nothing owed."""
    adapter = _adapter()
    calls = _wire_api(adapter, _dm_post(BOT_USER_ID, 2 * MINUTE_MS, "here is my answer"), monkeypatch)

    await adapter._catch_up_missed_dms()

    assert calls["direct"] == 1, "the channel is inspected"
    assert calls["replayed"] == []


@pytest.mark.asyncio
async def test_a_dm_from_a_user_who_is_not_allowed_is_never_read(monkeypatch):
    """Contract: C4 — no allowed users configured means no channel is opened at all."""
    adapter = _adapter()
    calls = _wire_api(adapter, _dm_post(ALLOWED_USER_ID, MINUTE_MS), monkeypatch)
    monkeypatch.delenv("MATTERMOST_ALLOWED_USERS", raising=False)

    await adapter._catch_up_missed_dms()

    assert calls["direct"] == 0
    assert calls["replayed"] == []
