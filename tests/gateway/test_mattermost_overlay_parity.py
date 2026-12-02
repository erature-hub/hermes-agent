"""Overlay-parity pins for the Mattermost adapter.

The host deployment ran a patched copy of ``plugins/platforms/mattermost/adapter.py``. Five of its
behaviours were never upstreamed, so re-syncing that file from core would have silently deleted
them. Each test below pins one of them: after this file they are contracts of the core adapter
rather than properties of a private copy.

1. typing indicators are thread-scoped (and start before dispatch)
2. an un-mentioned incoming webhook / bot post never reaches the agent (loop guard)
3. a DM is one session: an in-thread DM reply does not fragment it
4. ``delete_message`` speaks the Mattermost DELETE API
5. a thread root in metadata is honoured even when ``reply_mode`` is off
"""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageType
from gateway.session import build_session_key

BOT_USER_ID = "bot_user_id"
BOT_USERNAME = "hermes-bot"


def _make_adapter(reply_mode: str = "off"):
    from plugins.platforms.mattermost.adapter import MattermostAdapter

    config = PlatformConfig(
        enabled=True,
        token="test-token",
        extra={"url": "https://mm.example.com", "reply_mode": reply_mode},
    )
    return MattermostAdapter(config)


def _adapter_handling(reply_mode: str = "off"):
    """An adapter with a stubbed dispatch boundary and a resolved bot identity."""
    adapter = _make_adapter(reply_mode)
    adapter._bot_user_id = BOT_USER_ID
    adapter._bot_username = BOT_USERNAME
    adapter.handle_message = AsyncMock()
    return adapter


def _posted(post: dict, channel_type: str = "O", sender_name: str = "@alice") -> dict:
    return {
        "event": "posted",
        "data": {
            "post": json.dumps(post),
            "channel_type": channel_type,
            "sender_name": sender_name,
        },
    }


async def _drain() -> None:
    """Let fire-and-forget tasks created by the receive loop run to completion."""
    for _ in range(5):
        await asyncio.sleep(0)


def _dispatched_source(adapter):
    return adapter.handle_message.call_args[0][0].source


# ---------------------------------------------------------------------------
# 1. Thread-scoped typing indicators
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_send_typing_carries_the_thread_parent():
    """A thread's typing indicator must land in the thread, not the channel root."""
    adapter = _adapter_handling()
    adapter._api_post = AsyncMock(return_value={})

    await adapter.send_typing("chan_1", {"thread_id": "root_1"})

    path, payload = adapter._api_post.await_args.args
    assert path == f"users/{BOT_USER_ID}/typing"
    assert payload == {"channel_id": "chan_1", "parent_id": "root_1"}


@pytest.mark.asyncio
async def test_send_typing_reads_root_id_as_well_as_thread_id():
    adapter = _adapter_handling()
    adapter._api_post = AsyncMock(return_value={})

    await adapter.send_typing("chan_1", {"root_id": "root_1"})

    assert adapter._api_post.await_args.args[1] == {"channel_id": "chan_1", "parent_id": "root_1"}


@pytest.mark.asyncio
async def test_send_typing_without_thread_metadata_stays_channel_wide():
    adapter = _adapter_handling()
    adapter._api_post = AsyncMock(return_value={})

    await adapter.send_typing("chan_1")

    assert adapter._api_post.await_args.args[1] == {"channel_id": "chan_1"}


@pytest.mark.asyncio
async def test_ws_event_starts_typing_in_the_thread_before_dispatch():
    """The gateway's own typing loop only starts inside handle_message; the peer-thread wait
    (up to ~18 s) runs before that, so the receive loop signals typing itself."""
    adapter = _adapter_handling(reply_mode="thread")
    adapter.send_typing = AsyncMock()
    post = {
        "id": "post_reply",
        "user_id": "user_1",
        "channel_id": "chan_1",
        "root_id": "root_1",
        "message": f"@{BOT_USERNAME} carry on",
    }

    await adapter._handle_ws_event(_posted(post))
    await _drain()

    adapter.send_typing.assert_awaited_once_with("chan_1", {"thread_id": "root_1"})
    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_ws_event_does_not_pretend_to_type_for_a_command():
    adapter = _adapter_handling(reply_mode="thread")
    adapter.send_typing = AsyncMock()
    post = {"id": "post_cmd", "user_id": "user_1", "channel_id": "dm_1", "message": "/new"}

    await adapter._handle_ws_event(_posted(post, channel_type="D"))
    await _drain()

    assert adapter.handle_message.await_args.args[0].message_type is MessageType.COMMAND
    adapter.send_typing.assert_not_awaited()


# ---------------------------------------------------------------------------
# 2. Un-mentioned incoming webhook / bot posts never reach the agent
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_unmentioned_incoming_webhook_post_is_ignored():
    """A webhook post that does not name the bot must not wake it: two webhooks pointed at each
    other would otherwise loop forever."""
    adapter = _adapter_handling()
    post = {
        "id": "hook_1",
        "user_id": "hook_user",
        "channel_id": "dm_1",
        "message": "automated alert",
        "props": {"from_webhook": "true"},
    }

    await adapter._handle_ws_event(_posted(post, channel_type="D"))

    adapter.handle_message.assert_not_called()


@pytest.mark.asyncio
async def test_unmentioned_bot_post_is_ignored():
    adapter = _adapter_handling()
    post = {
        "id": "bot_1",
        "user_id": "peer_bot",
        "channel_id": "dm_1",
        "message": "peer finished",
        "props": {"from_bot": "true"},
    }

    await adapter._handle_ws_event(_posted(post, channel_type="D"))

    adapter.handle_message.assert_not_called()


@pytest.mark.asyncio
async def test_mentioned_incoming_webhook_post_still_dispatches():
    adapter = _adapter_handling()
    post = {
        "id": "hook_2",
        "user_id": "hook_user",
        "channel_id": "dm_1",
        "message": f"@{BOT_USERNAME} deployed",
        "props": {"from_webhook": "true"},
    }

    await adapter._handle_ws_event(_posted(post, channel_type="D"))

    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_webhook_post_naming_the_bot_user_id_still_dispatches():
    adapter = _adapter_handling()
    post = {
        "id": "hook_3",
        "user_id": "hook_user",
        "channel_id": "dm_1",
        "message": f"@{BOT_USER_ID} deployed",
        "props": {"from_bot": "true"},
    }

    await adapter._handle_ws_event(_posted(post, channel_type="D"))

    adapter.handle_message.assert_awaited_once()


# ---------------------------------------------------------------------------
# 3. A DM is one session
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_dm_thread_reply_reuses_the_dm_session():
    """An in-thread DM reply carries root_id on the wire. Using it as the session key splits one
    DM into a session per thread, so the DM keeps thread_id=None."""
    adapter = _adapter_handling(reply_mode="thread")
    top_level = {"id": "dm_post_1", "user_id": "user_1", "channel_id": "dm_1", "message": "hello"}
    in_thread = {
        "id": "dm_post_2",
        "user_id": "user_1",
        "channel_id": "dm_1",
        "root_id": "dm_post_1",
        "message": "and another thing",
    }

    await adapter._handle_ws_event(_posted(top_level, channel_type="D"))
    first = _dispatched_source(adapter)
    await adapter._handle_ws_event(_posted(in_thread, channel_type="D"))
    second = _dispatched_source(adapter)

    assert first.thread_id is None
    assert second.thread_id is None
    assert build_session_key(first) == build_session_key(second)


@pytest.mark.asyncio
async def test_dm_thread_reply_still_caches_its_wire_thread_for_outbound_nesting():
    """The session key ignores the DM's thread; outbound replies must not."""
    adapter = _adapter_handling(reply_mode="thread")
    post = {
        "id": "dm_post_2",
        "user_id": "user_1",
        "channel_id": "dm_1",
        "root_id": "dm_post_1",
        "message": "follow-up",
    }

    await adapter._handle_ws_event(_posted(post, channel_type="D"))

    assert adapter._root_id_cache["dm_post_2"] == "dm_post_1"


@pytest.mark.asyncio
async def test_channel_thread_reply_keeps_its_root_as_the_session_thread():
    """The DM rule must not leak into channels, where threads are real sessions."""
    adapter = _adapter_handling(reply_mode="thread")
    post = {
        "id": "post_reply",
        "user_id": "user_1",
        "channel_id": "chan_1",
        "root_id": "root_1",
        "message": f"@{BOT_USERNAME} keep going",
    }

    await adapter._handle_ws_event(_posted(post))

    assert _dispatched_source(adapter).thread_id == "root_1"


# ---------------------------------------------------------------------------
# 4. delete_message
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_delete_message_uses_the_mattermost_delete_api():
    adapter = _adapter_handling()
    adapter._api = AsyncMock(return_value={"status": "OK"})

    assert await adapter.delete_message("chan_1", "post_9") is True
    assert adapter._api.await_args.args == ("DELETE", "posts/post_9")


@pytest.mark.asyncio
async def test_delete_message_is_false_unless_the_server_confirms():
    """The base adapter returns False; a subclass must not claim success on an unconfirmed call."""
    adapter = _adapter_handling()
    adapter._api = AsyncMock(return_value={})

    assert await adapter.delete_message("chan_1", "post_9") is False


# ---------------------------------------------------------------------------
# 5. A thread root in metadata is honoured when reply_mode is off
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_non_notify_send_nests_under_a_metadata_thread_when_reply_mode_is_off():
    """reply_mode=off must not discard the thread a caller explicitly handed us."""
    adapter = _adapter_handling(reply_mode="off")
    adapter._api_get = AsyncMock(return_value={"id": "reply_post", "root_id": "thread_root"})
    adapter._api_post = AsyncMock(return_value={"id": "new_post"})

    result = await adapter.send("chan_1", "progress", metadata={"thread_id": "reply_post"})

    assert result.success is True
    payload = adapter._api_post.await_args.args[1]
    assert payload["root_id"] == "thread_root"
    assert payload["channel_id"] == "chan_1"


@pytest.mark.asyncio
async def test_metadata_root_id_is_also_honoured_when_reply_mode_is_off():
    adapter = _adapter_handling(reply_mode="off")
    adapter._root_id_cache["root_1"] = "root_1"
    adapter._api_post = AsyncMock(return_value={"id": "new_post"})

    await adapter.send("chan_1", "progress", metadata={"root_id": "root_1"})

    assert adapter._api_post.await_args.args[1]["root_id"] == "root_1"


@pytest.mark.asyncio
async def test_send_without_thread_metadata_stays_flat():
    adapter = _adapter_handling(reply_mode="off")
    adapter._api_post = AsyncMock(return_value={"id": "new_post"})

    await adapter.send("chan_1", "progress")

    assert "root_id" not in adapter._api_post.await_args.args[1]
