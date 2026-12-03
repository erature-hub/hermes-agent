"""Regression for t_0034d4db: a delivery to a DELETED local session retried every 5 s forever.

Found live on this host: the kanban notifier woke a subscription whose local session had been
deleted. Every tick ran ``wake -> admit_route_wake -> restore_completion_route ->
restore_local_session``, whose receipt read answered ``storage_unavailable`` for a receipt that does
not exist at all, so the recovery pass logged a WARNING and the notifier rewound the claim and tried
again — 4,000+ warnings in ``errors.log``, no backoff, no cap.

Three behaviours are pinned here:

* an ABSENT receipt names itself (``field='receipt'``, ``detail='absent'``) and is logged at INFO,
  never as a refusal (a deleted session is a fact, not a fault);
* a wake to a local destination that is neither live nor receipted refuses with the permanent code
  the producers already understand (``PERMANENT_REFUSAL_REASONS``);
* a burst of 100 notifier passes over such a subscription emits a bounded number of warnings and
  drops the subscription, instead of retrying it forever.
"""

import asyncio
import contextlib
import logging

import pytest

from gateway.config import Platform
from gateway.kanban_watchers_notifier import MAX_SEND_FAILURES, _KanbanNotification, _notifier_collect
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_local_recovery import (
    _ReceiptRefused,
    local_destination_gone,
    prepare_local_session,
    restore_completion_route,
)
from gateway.wake import WakeNotAccepted, deliver_wake
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn
from persistence.authority.bindings import RECEIPT_ABSENT, RECEIPT_FIELD, RECEIPT_UNDECODABLE
from persistence.core.errors import AuthorityRefusal

GONE = "local-0000000000000000000000000000000000000000000000000000000000000001"


def _absent(*_args, **_kwargs):
    raise AuthorityRefusal("storage_unavailable", field=RECEIPT_FIELD, detail=RECEIPT_ABSENT)


class _Bindings:
    """A store that holds no creation receipt for anything it is asked about."""

    def receipt(self, _session_id):
        _absent()


class _Persistence:
    bindings = _Bindings()


class _Authority:
    """Just enough authority for the receipt read: ``prepare_local_session`` fails on its first check."""

    persistence = _Persistence()
    sessions: dict = {}


class _Cursor:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


class _ReceiptHolder:
    """The store seam ``local_receipt`` reads: one ``state_meta`` row, or none."""

    def __init__(self, row):
        self._row = row

    @contextlib.contextmanager
    def _read_ctx(self):
        row = self._row

        class _Conn:
            def execute(self, _sql, _params=()):
                return _Cursor(row)

        yield _Conn()


def test_an_absent_receipt_is_named_as_absence_not_a_store_fault():
    from persistence.sqlite.authority._local import local_receipt

    with pytest.raises(AuthorityRefusal) as absent:
        local_receipt(_ReceiptHolder(None), GONE)
    assert (absent.value.reason, absent.value.field, absent.value.detail) == \
        ("storage_unavailable", RECEIPT_FIELD, RECEIPT_ABSENT)

    with pytest.raises(AuthorityRefusal) as corrupt:
        local_receipt(_ReceiptHolder(("{not json",)), GONE)
    # A receipt that does not decode is a fault to retry; only absence is permanent.
    assert (corrupt.value.field, corrupt.value.detail) == (RECEIPT_FIELD, RECEIPT_UNDECODABLE)


def test_a_gone_session_is_reported_once_at_info_not_as_a_refusal(caplog):
    with caplog.at_level(logging.INFO, logger="gateway.session_local_recovery"):
        with pytest.raises(_ReceiptRefused) as refused:
            prepare_local_session(_Authority(), GONE)
    assert (refused.value.field, refused.value.detail) == (RECEIPT_FIELD, RECEIPT_ABSENT)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], caplog.text
    assert GONE in caplog.text and "has no stored creation receipt" in caplog.text


def test_restore_completion_route_reports_a_gone_destination_as_final():
    runner = type("Runner", (), {})()
    runner.session_authority = _Authority()
    assert restore_completion_route(runner, "agent:main:local:dm:" + GONE) is False


def test_a_live_or_foreign_destination_is_never_called_gone(monkeypatch):
    authority = _Authority()
    runner = type("Runner", (), {})()
    runner.session_authority = authority
    local = SessionSource(platform=Platform.LOCAL, chat_id=GONE, chat_type="dm")
    assert local_destination_gone(runner, local) is True
    authority.sessions = {GONE: object()}
    assert local_destination_gone(runner, local) is False
    authority.sessions = {}
    telegram = SessionSource(platform=Platform.TELEGRAM, chat_id=GONE, chat_type="dm")
    assert local_destination_gone(runner, telegram) is False


class _GoneWakeAdapter:
    """Push-capable (no ``supports_async_delivery``) adapter whose runner serves no live session."""

    def __init__(self, runner):
        self.gateway_runner = runner
        self.sent = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append({"chat_id": chat_id, "text": text})

    def set_message_handler(self, handler):
        self._handler = handler


@pytest.mark.asyncio
async def test_a_wake_to_a_deleted_local_session_is_refused_for_good(monkeypatch):
    authority = _Authority()
    runner = type("Runner", (), {})()
    runner.session_authority = authority
    adapter = _GoneWakeAdapter(runner)

    async def no_route(*_args, **_kwargs):
        return False  # nothing to admit to: the route holds no session

    monkeypatch.setattr("gateway.session_automation.admit_route_wake", no_route)
    source = SessionSource(platform=Platform.LOCAL, chat_id=GONE, chat_type="dm")
    with pytest.raises(WakeNotAccepted) as refused:
        await deliver_wake(adapter, text="wake", source=source)
    assert refused.value.reason == "not_found"  # PERMANENT_REFUSAL_REASONS: dropped, not retried


def _setup_runner(adapter, authority):
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner.adapters = {Platform.LOCAL: adapter}
    runner._delivery_adapter_for = lambda source: adapter
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    runner.session_authority = authority
    return runner


@pytest.mark.asyncio
async def test_a_hundred_passes_over_a_gone_destination_are_bounded_and_drop_the_sub(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    authority = _Authority()
    adapter = _GoneWakeAdapter(None)
    runner = _setup_runner(adapter, authority)
    adapter.gateway_runner = runner
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="gone destination", assignee="worker", session_id=GONE)
        kbn.add_notify_sub(conn, task_id=tid, platform="local", chat_id=GONE,
                           chat_type="dm", delivery_mode="notify+wake")
        kb.complete_task(conn, tid, summary="handoff")
    finally:
        conn.close()

    async def no_route(*_args, **_kwargs):
        return False

    monkeypatch.setattr("gateway.session_automation.admit_route_wake", no_route)
    failures = {}
    with caplog.at_level(logging.INFO, logger="gateway"):
        for _ in range(100):
            deliveries = await asyncio.to_thread(_notifier_collect, runner, kb,
                                                 notifier_profile=None, gc_due=False, gc_retention_days=30)
            for delivery in deliveries:
                await _KanbanNotification(runner, delivery, platform_cls=Platform,
                                          sub_fail_counts=failures).deliver()
            conn = kbc.connect()
            try:
                left = conn.execute("SELECT COUNT(*) FROM kanban_notify_subs WHERE task_id=?", (tid,)).fetchone()[0]
            finally:
                conn.close()
            if not left:
                break

    # The dead subscription is gone, and 100 passes did not produce 100 warnings.
    assert left == 0, "a gone destination must drop its subscription, like a dead chat"
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) <= MAX_SEND_FAILURES + 2, [r.getMessage() for r in warnings]
    assert any("wake refused for good" in r.getMessage() for r in warnings), [r.getMessage() for r in warnings]
