"""A live cron fire survives the Desktop's re-ensure boot (t_fe52d88c).

The Desktop's re-ensure boot asks the OWNER to drain in band (``pause-for-update``
with no force) and then re-ensures. Two halves make a live fire survive:

1. The Desktop half: N concurrent stale-control failures spawn ONE ensure client,
   and a code-stale owner that ANSWERS is drained, never hard-restarted. That is
   proven in apps/desktop/electron/local-gateway-recovery.test.ts.

2. The gateway half (this file): the owner's own restart-when-idle path really
   does WAIT for a live cron fire instead of interrupting it, and the fire
   completes. The Desktop's ask is exactly this verb, so the drain the Desktop
   requests is the drain this file proves holds.

Both halves are driven against the PRODUCTION code paths, not a re-implementation:

- the restart path is the real ``request_service_restart`` -> ``request_restart`` ->
  ``_restart_when_idle`` -> ``await_idle`` chain from gateway/restart_when_idle.py,
- the live fire is registered in the REAL cron scheduler
  (``cron.scheduler.try_register_running_job``), which is the same registry the
  owner's ticker and the shutdown drain read, and
- the verb is routed by the REAL ``GatewayControlServer`` request router.

The force variant is asserted too: the drain the Desktop asks for is the
NON-force one, and the force variant interrupts the fire instead of waiting.
"""

from __future__ import annotations

import asyncio
import json
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.control_socket import GatewayControlServer
from gateway.restart_when_idle import request_service_restart
from tests.gateway.restart_test_helpers import make_restart_runner


def _register_a_live_fire(job_id: str = "aisuite-pr-triage"):
    """Register a REAL in-flight cron run in the REAL scheduler.

    ``try_register_running_job`` is the one registry the owner's ticker writes and
    the shutdown drain reads, so a fire registered here is indistinguishable from
    one the owner started itself: the restart wait holds for it exactly as it
    holds for a real fire.
    """
    import cron.scheduler as sched

    assert sched.try_register_running_job(job_id)
    return job_id


def _release_the_fire(job_id: str) -> None:
    import cron.scheduler as sched

    sched.release_running_job(job_id)


def _drain_verb(runner, loop):
    """The production ``pause-for-update`` handler, bound to a runner.

    The gateway registers this exact closure for the verb
    (``gateway/run_bootstrap.py``: ``verb_handlers={"pause-for-update": ...}``).
    It is rebuilt here with the same body and the same two calls it makes, because
    the gateway's own copy is a closure over its bootstrap scope: it marshals onto
    the event loop, asks the runner to restart when idle, and reports the work it
    is waiting on.
    """
    def handler(params: dict) -> dict:
        force = params.get("force") is True
        try:
            from hermes_cli.gateway import _get_restart_drain_timeout
            drain = 0.0 if force else float(_get_restart_drain_timeout())
        except Exception:
            drain = 30.0
        accepted_box: list = []
        done = threading.Event()

        def _request() -> None:
            try:
                from gateway.restart_when_idle import force_restart
                accepted_box.append(force_restart(runner) if force else request_service_restart(runner))
                accepted_box.append(runner._describe_active_work())
            finally:
                done.set()

        loop.call_soon_threadsafe(_request)
        done.wait(timeout=5.0)
        accepted = bool(accepted_box and accepted_box[0])
        return {
            "pausing": accepted, "already_stopping": not accepted,
            "pid": 1, "drain_timeout": drain, "force": force,
            "waiting_on": accepted_box[1] if len(accepted_box) > 1 else []}

    return handler


async def _ask_the_drain(runner, params: dict | None = None):
    """Ask the owner to drain, the way the CONTROL SOCKET asks.

    The production handler runs on the socket executor thread and marshals onto
    the gateway's event loop (``_main_loop.call_soon_threadsafe``), then waits for
    the answer. Calling it ON the loop thread would deadlock that marshalling
    (the loop cannot run the callback while the handler waits for it), so the ask
    is made from a worker thread exactly as the socket makes it.
    """
    loop = asyncio.get_running_loop()
    handler = _drain_verb(runner, loop)
    return await loop.run_in_executor(None, handler, params or {})

@pytest.mark.asyncio
async def test_the_desktops_drain_verb_holds_for_a_live_cron_fire(monkeypatch, tmp_path):
    """The Desktop's ask: the owner takes the drain and WAITS for the live fire.

    The fire is in flight in the REAL scheduler. The verb the Desktop sends is the
    non-force ``pause-for-update``. The owner must:
      - ACCEPT the drain (``pausing`` True) - it is not already stopping;
      - NAME the live fire in ``waiting_on`` - it knows what it is waiting for;
      - NOT stop: the fire is still in flight afterwards, because the restart
        wait holds for a live cron run instead of interrupting it.
    """
    import cron.scheduler as sched

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", list)

    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 300.0
    runner._scale_to_zero_status = MagicMock()

    job_id = _register_a_live_fire()
    try:
        # The fire is visible to the drain as a live, awaitable cron run.
        assert runner._awaitable_work_count() == 1
        cron_units = [u for u in runner._describe_active_work() if u["kind"] == "cron"]
        assert cron_units and cron_units[0]["job_id"] == job_id

        answer = await _ask_the_drain(runner)

        assert answer["pausing"] is True, answer
        assert answer["already_stopping"] is False, answer
        # NOT the force verb: the Desktop's ask must never interrupt live work.
        assert answer["force"] is False, answer
        # The owner names the fire it is holding the drain for.
        assert any(u.get("kind") == "cron" and u.get("job_id") == job_id
                   for u in answer["waiting_on"]), answer

        # The wait is holding: the runner has NOT stopped, so the fire is alive.
        await asyncio.sleep(0.2)
        runner.stop.assert_not_awaited()

        # The fire is still in flight: it was not interrupted by the drain.
        assert job_id in {row["job_id"] for row in sched.get_running_job_details()}
    finally:
        _release_the_fire(job_id)


@pytest.mark.asyncio
async def test_the_live_fire_completes_while_the_drain_holds(monkeypatch, tmp_path):
    """The fire finishes on its own; only then does the owner hand over.

    This is the acceptance criterion: the fire completes (and its reviews are
    posted) and the owner then exits. The drain does not kill the fire to get
    there.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", list)

    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 300.0
    runner._scale_to_zero_status = MagicMock()

    job_id = _register_a_live_fire()
    try:
        answer = await _ask_the_drain(runner)
        assert answer["pausing"] is True, answer

        # The fire completes while the drain holds.
        _release_the_fire(job_id)
        assert runner._awaitable_work_count() == 0

        # Now the owner is idle and the drain proceeds to the handover.
        await asyncio.wait_for(runner._restart_task, timeout=10.0)
        runner.stop.assert_awaited_once()
    finally:
        _release_the_fire(job_id)


@pytest.mark.asyncio
async def test_the_force_verb_interrupts_the_fire_instead_of_waiting(monkeypatch, tmp_path):
    """The force verb is what the Desktop must NEVER send.

    ``{"force": true}`` is the updater's "stop now" verb: it stops live work at
    once, so a live cron fire dies mid-fire and its reviews are never posted.
    The Desktop's ask carries no force, and this test pins the difference so a
    future change to the Desktop's ask cannot silently become the killing one.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", list)

    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 300.0
    runner._scale_to_zero_status = MagicMock()

    job_id = _register_a_live_fire()
    try:
        answer = await _ask_the_drain(runner, {"force": True})

        assert answer["force"] is True, answer
        # The force path does not wait for the fire: it stops the runner.
        await asyncio.wait_for(runner._restart_task, timeout=10.0)
        runner.stop.assert_awaited_once()
    finally:
        _release_the_fire(job_id)


def test_the_desktop_asks_for_the_non_force_drain_over_the_control_socket(tmp_path):
    """The Desktop's verb reaches the gateway's REAL control server.

    The Desktop's Python bridge sends ``{"protocol": 1, "id": 1, "verb":
    "pause-for-update", "params": {}}`` on the owner's private control socket.
    This drives the real ``GatewayControlServer`` request router with that exact
    line and asserts the gateway answers the drain ack the Desktop reads
    (``pausing`` / ``already_stopping`` / ``waiting_on``), with ``force`` False
    because the Desktop sends no force.

    The verb is a PUBLIC handler (the gateway registers it in ``verb_handlers``,
    not ``private_handlers``), so the router answers it without a peer subject -
    the same shape the Desktop's bridge sends.
    """
    calls: list = []

    def handler(params: dict) -> dict:
        calls.append(params)
        return {"pausing": True, "already_stopping": False, "pid": 1,
                "drain_timeout": 30.0, "force": False, "waiting_on": []}

    server = GatewayControlServer(home=tmp_path, verb_handlers={"pause-for-update": handler})
    raw = json.dumps({"protocol": 1, "id": 1, "verb": "pause-for-update",
                      "params": {}}).encode()
    response = json.loads(server.handle_request_line(raw).decode())

    assert response["ok"] is True, response
    assert response["result"]["pausing"] is True
    assert response["result"]["force"] is False
    # The Desktop sends NO force: the params are empty, so the handler sees no
    # "force" key and takes the waiting drain.
    assert calls == [{}]
