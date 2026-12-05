"""The receive loop may not fetch a sender-chosen file without an explicit authorization.

``_download_attachments`` spends the bot's token and disk on a file id the sender chose, so it is a
credentialed side effect: only a literal ``True`` from the gateway's authorization check may start
it. The post itself still dispatches in every case — the runner applies denial/pairing, and a
denied sender must be able to receive that answer.

The host deployment ran a patched copy of this adapter that carried this gate. It was present in
neither ``fork/main`` nor the two stacked Mattermost PRs, so re-syncing the overlay from core would
have silently deleted an authorization control. These tests make the gate a contract of the core
adapter instead of a property of a private copy.
"""
import json
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageType

BOT_USER_ID = "bot_user_id"
BOT_USERNAME = "hermes-bot"


def _adapter_handling(reply_mode: str = "off"):
    """An adapter with a stubbed dispatch boundary, a resolved bot identity and a stubbed fetch."""
    from plugins.platforms.mattermost.adapter import MattermostAdapter

    config = PlatformConfig(
        enabled=True,
        token="test-token",
        extra={"url": "https://mm.example.com", "reply_mode": reply_mode},
    )
    adapter = MattermostAdapter(config)
    adapter._bot_user_id = BOT_USER_ID
    adapter._bot_username = BOT_USERNAME
    adapter.handle_message = AsyncMock()
    adapter._download_attachments = AsyncMock(return_value=(["/cache/inbound.png"], ["image/png"]))
    adapter._api_get = AsyncMock(return_value={})
    return adapter


def _posted(post: dict, channel_type: str = "D", sender_name: str = "@alice") -> dict:
    return {
        "event": "posted",
        "data": {
            "post": json.dumps(post),
            "channel_type": channel_type,
            "sender_name": sender_name,
        },
    }


def _file_post(message: str = "see attached", **overrides) -> dict:
    post = {
        "id": "post_file",
        "user_id": "user_1",
        "channel_id": "dm_1",
        "message": message,
        "file_ids": ["file_1", "file_2"],
    }
    post.update(overrides)
    return post


class _Recorder:
    """An authorization check that records its calls and returns a fixed verdict."""

    def __init__(self, verdict):
        self.verdict = verdict
        self.calls: list[dict] = []

    def __call__(self, user_id, chat_type=None, chat_id=None, *, is_bot=False, thread_id=None):
        self.calls.append({
            "user_id": user_id, "chat_type": chat_type, "chat_id": chat_id,
            "is_bot": is_bot, "thread_id": thread_id,
        })
        return self.verdict


def _dispatched(adapter):
    adapter.handle_message.assert_awaited_once()
    return adapter.handle_message.await_args.args[0]


# ---------------------------------------------------------------------------
# 1. A denied sender's file is not fetched — but the post still dispatches
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_denied_sender_file_post_is_not_downloaded_but_still_dispatches():
    """A denied sender must not spend the bot's token and disk on a file it chose."""
    adapter = _adapter_handling()
    adapter.set_authorization_check(_Recorder(False))

    await adapter._handle_ws_event(_posted(_file_post()))

    adapter._download_attachments.assert_not_awaited()
    event = _dispatched(adapter)
    assert event.media_urls == []
    assert event.media_types == []
    assert event.text == "see attached"  # the runner still sees the post and applies denial


@pytest.mark.asyncio
async def test_unknown_sender_is_not_treated_as_authorized():
    """No registered check means "trust unknown", which is not an authorization."""
    adapter = _adapter_handling()  # never registers a check -> _is_sender_authorized() is None

    await adapter._handle_ws_event(_posted(_file_post()))

    adapter._download_attachments.assert_not_awaited()
    assert _dispatched(adapter).media_urls == []


@pytest.mark.asyncio
async def test_a_truthy_non_boolean_verdict_is_not_an_authorization():
    """Only a literal True gates in a credentialed side effect; "yes" is unknown, not consent."""
    adapter = _adapter_handling()
    adapter.set_authorization_check(_Recorder("yes"))

    await adapter._handle_ws_event(_posted(_file_post()))

    adapter._download_attachments.assert_not_awaited()


# ---------------------------------------------------------------------------
# 2. An authorized sender's file still downloads
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_authorized_sender_file_post_downloads_and_dispatches_as_media():
    adapter = _adapter_handling()
    adapter.set_authorization_check(_Recorder(True))

    await adapter._handle_ws_event(_posted(_file_post()))

    adapter._download_attachments.assert_awaited_once_with(["file_1", "file_2"])
    event = _dispatched(adapter)
    assert event.media_urls == ["/cache/inbound.png"]
    assert event.media_types == ["image/png"]
    assert event.message_type is MessageType.PHOTO


# ---------------------------------------------------------------------------
# 3. The gate speaks the same scope the runner's check expects
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_gate_forwards_the_channel_scope_and_the_thread():
    adapter = _adapter_handling(reply_mode="thread")
    check = _Recorder(True)
    adapter.set_authorization_check(check)

    await adapter._handle_ws_event(_posted(
        _file_post(id="post_reply", root_id="root_1", channel_id="chan_1",
                   message=f"@{BOT_USERNAME} look"),
        channel_type="O"))

    assert check.calls == [{
        "user_id": "user_1", "chat_type": "channel", "chat_id": "chan_1",
        "is_bot": False, "thread_id": "root_1",
    }]


@pytest.mark.asyncio
async def test_an_inbound_bot_post_is_gated_as_a_bot():
    """``props.from_bot`` is the wire's only bot flag; the check must see it."""
    adapter = _adapter_handling()
    check = _Recorder(True)
    adapter.set_authorization_check(check)

    await adapter._handle_ws_event(_posted(_file_post(
        id="post_bot", user_id="peer_bot", props={"from_bot": "true"},
        message=f"@{BOT_USERNAME} look")))

    assert [call["is_bot"] for call in check.calls] == [True]


@pytest.mark.asyncio
async def test_a_configured_peer_bot_is_gated_as_a_bot_without_the_wire_flag():
    adapter = _adapter_handling()
    adapter._is_configured_bot_user = lambda user_id: user_id == "peer_bot"
    check = _Recorder(True)
    adapter.set_authorization_check(check)

    await adapter._handle_ws_event(_posted(_file_post(id="post_bot", user_id="peer_bot",
                                                      message=f"@{BOT_USERNAME} look")))

    assert [call["is_bot"] for call in check.calls] == [True]


# ---------------------------------------------------------------------------
# 4. A file-less post costs no authorization call and no fetch
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_text_post_consults_neither_the_check_nor_the_fetcher():
    adapter = _adapter_handling()
    check = _Recorder(True)
    adapter.set_authorization_check(check)

    await adapter._handle_ws_event(_posted({"id": "post_text", "user_id": "user_1",
                                            "channel_id": "dm_1", "message": "hello"}))

    assert check.calls == []
    adapter._download_attachments.assert_not_awaited()
    assert _dispatched(adapter).message_type is MessageType.TEXT
