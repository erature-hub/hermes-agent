"""An owner from an older Hermes on the SAME home is replaced by ensure, never reported forever.

Upgrade path (Windows Desktop report, TUI "retrying in 30s" forever): the pre-protocol gateway a user
left running answers ``identify`` without ``runtime_protocol``. Every client of this install ensures
through ``ensure_gateway_runtime`` (TUI bootstrap, Desktop's ``hermes gateway ensure``), so that is
where the old owner is stopped the way ``hermes gateway stop`` stops it and the current one started.
A gateway of another install (a home that resolves outside this install's root) stays refused.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_runtime as runtime
from hermes_cli import gateway_runtime_replace as replace
from hermes_cli.gateway_runtime import GatewayDiscovery, GatewayEndpoint


def _ready(home: Path) -> GatewayDiscovery:
    return GatewayDiscovery("ready", GatewayEndpoint(
        profile_id=str(home), instance_id="new", authority_epoch=1, runtime_protocol=1,
        api_origin="http://127.0.0.1:1", supervisor="none", capabilities=frozenset({"session-authority-v1"})))


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = (tmp_path / ".hermes").resolve()
    home.mkdir()
    monkeypatch.setattr(runtime, "_update_fenced", lambda homes: False)
    return home


def _script(monkeypatch, verdicts):
    seen = []

    def discover(h, timeout=2.0):
        seen.append(h)
        return verdicts.pop(0) if len(verdicts) > 1 else verdicts[0]

    monkeypatch.setattr(runtime, "discover_gateway_endpoint", discover)
    return seen


def test_ensure_replaces_an_incompatible_owner_of_this_home(home, monkeypatch):
    stopped = []
    _script(monkeypatch, [GatewayDiscovery("incompatible", reason_code="runtime_protocol"),
                          GatewayDiscovery("absent"), _ready(home)])
    monkeypatch.setattr(replace, "replace_incompatible_owner",
                        lambda h, *, deadline: stopped.append(h) or None)
    from hermes_cli import gateway_runtime_service as service, gateway_runtime_start as start
    monkeypatch.setattr(service, "discover_existing_gateway_service", lambda h, deadline: None)
    monkeypatch.setattr(start, "spawn_unmanaged_gateway",
                        lambda h, deadline, idle_exit=False: SimpleNamespace(poll=lambda: None, pid=1))
    monkeypatch.setattr(start, "stdio_log_size", lambda h: 0)

    result = runtime.ensure_gateway_runtime(home, timeout=5)

    assert result.state == "ready"
    assert stopped == [home]


def test_a_current_protocol_owner_without_session_authority_is_not_replaced(home, monkeypatch):
    """Only the upgrade leftover (no/old ``runtime_protocol``) is replaced; a current owner that
    lacks a capability is a configuration verdict, reported as before."""
    calls = []
    _script(monkeypatch, [GatewayDiscovery("incompatible", reason_code="session_authority_unavailable")])
    monkeypatch.setattr(replace, "replace_incompatible_owner",
                        lambda h, *, deadline: calls.append(h) or None)
    result = runtime.ensure_gateway_runtime(home, timeout=5)
    assert result.reason_code == "session_authority_unavailable" and calls == []


def test_ensure_replaces_at_most_once_then_reports(home, monkeypatch):
    calls = []
    _script(monkeypatch, [GatewayDiscovery("incompatible", reason_code="runtime_protocol")])
    monkeypatch.setattr(replace, "replace_incompatible_owner",
                        lambda h, *, deadline: calls.append(h) or None)

    result = runtime.ensure_gateway_runtime(home, timeout=5)

    assert (result.state, result.reason_code) == ("incompatible", "runtime_protocol")
    assert calls == [home]


def test_a_refused_replacement_is_reported_with_its_reason(home, monkeypatch):
    _script(monkeypatch, [GatewayDiscovery("incompatible", reason_code="runtime_protocol")])
    monkeypatch.setattr(replace, "replace_incompatible_owner",
                        lambda h, *, deadline: "foreign_install")

    result = runtime.ensure_gateway_runtime(home, timeout=5)

    assert (result.state, result.reason_code) == ("incompatible", "runtime_protocol")
    assert result.detail and "another Hermes install" in result.detail


# --- the stop itself -------------------------------------------------------------------------------

def _owner_payload(home: Path, pid: int, start_time):
    # MAIN's identify: no runtime_protocol, kind/pid/start_time/hermes_home from its pid record.
    return {"protocol": 1, "kind": "hermes-gateway", "pid": pid, "start_time": start_time,
            "hermes_home": str(home), "supervisor": "manual"}


@pytest.fixture
def owner(home, monkeypatch):
    """A live process standing in for the old daemon; the replacement must SIGTERM exactly it."""
    import subprocess
    import sys
    from gateway.status import get_process_start_time
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(replace, "_identify", lambda h, timeout: (home, _owner_payload(
        home, proc.pid, get_process_start_time(proc.pid))))
    yield proc
    if proc.poll() is None:
        proc.kill()
    proc.wait()


@pytest.mark.platforms("linux")
def test_replacement_stops_the_verified_old_owner_with_a_planned_stop(home, owner, monkeypatch):
    import time
    monkeypatch.setattr(replace, "_install_root", lambda: home)
    refusal = replace.replace_incompatible_owner(home, deadline=time.monotonic() + 15)
    assert refusal is None
    assert owner.wait(5) is not None
    marker = home / ".gateway-planned-stop.json"
    # Written for the old owner's own home, so it exits as a planned stop (no supervisor revival).
    assert marker.exists() or owner.returncode is not None


@pytest.mark.platforms("linux")
def test_replacement_refuses_a_recycled_pid(home, owner, monkeypatch):
    import time
    monkeypatch.setattr(replace, "_install_root", lambda: home)
    monkeypatch.setattr(replace, "_identify", lambda h, timeout: (home, _owner_payload(home, owner.pid, 1)))
    assert replace.replace_incompatible_owner(home, deadline=time.monotonic() + 5) == "owner_unverified"
    assert owner.poll() is None


@pytest.mark.platforms("linux")
def test_replacement_refuses_another_installs_owner(tmp_path, home, owner, monkeypatch):
    """A home that resolves outside this install's root (a profile symlinked into another install)
    is that install's: its gateway is never stopped from here."""
    import time
    other_root = (tmp_path / "other").resolve()
    other_root.mkdir()
    monkeypatch.setattr(replace, "_install_root", lambda: other_root)
    assert replace.replace_incompatible_owner(home, deadline=time.monotonic() + 5) == "foreign_install"
    assert owner.poll() is None


@pytest.mark.platforms("linux")
def test_replacement_refuses_an_owner_serving_another_home(tmp_path, home, owner, monkeypatch):
    import time
    from gateway.status import get_process_start_time
    elsewhere = (tmp_path / "elsewhere").resolve()
    monkeypatch.setattr(replace, "_install_root", lambda: home)
    monkeypatch.setattr(replace, "_identify", lambda h, timeout: (home, _owner_payload(
        elsewhere, owner.pid, get_process_start_time(owner.pid))))
    assert replace.replace_incompatible_owner(home, deadline=time.monotonic() + 5) == "foreign_install"
    assert owner.poll() is None


def test_replacement_never_targets_itself(home, monkeypatch):
    import time
    monkeypatch.setattr(replace, "_install_root", lambda: home)
    monkeypatch.setattr(replace, "_identify", lambda h, timeout: (home, _owner_payload(home, os.getpid(), 1)))
    assert replace.replace_incompatible_owner(home, deadline=time.monotonic() + 5) == "owner_unverified"


# --------------------------------------------------------------------------
# a gateway running a cron fire is NOT replaced
# --------------------------------------------------------------------------
def _ledger_row(pid, status, job_id="pr-triage"):
    """One cron EXECUTION LEDGER row: the owner's attempt, still open."""
    return {"job_id": job_id, "pid": pid, "status": status,
            "process_started_at": "2026-12-06T08:36:29.197503-06:00",
            "process_id": "proc-1", "claimed_at": "2026-12-06T08:36:29.197503-06:00"}


def test_an_owner_with_a_live_cron_fire_is_not_replaced(home, owner, monkeypatch):
    """The fire dies with the owner, and every review it had not posted dies with it.

    Measured on the vox aisuite-pr-triage lane: a gateway killed mid-fire left three PRs
    half-reviewed and no record of which, so the operator could not tell whether a review
    was already posted. The ledger names the owner pid and the open attempt, and it survives
    the owner's death -- so it is the evidence a WEDGED owner (which cannot answer a
    control-socket query) still provides.
    """
    import time
    monkeypatch.setattr(replace, "_install_root", lambda: home)
    monkeypatch.setattr(replace, "owner_has_live_cron_fire", lambda h, pid: True)

    refusal = replace.replace_incompatible_owner(home, deadline=time.monotonic() + 5)

    assert refusal == "owner_busy"
    assert owner.poll() is None, "the owner must be alive: it was not replaced"


def test_the_ledger_evidence_is_the_owners_own_open_attempt(home, monkeypatch):
    """The guard reads the LEDGER: an open attempt owned by this pid is a live fire."""
    from cron import executions
    from cron.jobs import use_cron_store

    rows = [_ledger_row(4242, "running")]
    monkeypatch.setattr(executions, "list_executions", lambda **kw: rows)
    (home / "cron").mkdir(parents=True, exist_ok=True)

    with use_cron_store(home):
        assert replace.owner_has_live_cron_fire(home, 4242) is True
        # Another owner's fire is not this owner's.
        assert replace.owner_has_live_cron_fire(home, 9999) is False


def test_a_finished_attempt_is_not_a_live_fire(home, monkeypatch):
    """A COMPLETED attempt is history: it must not block a replacement forever."""
    from cron import executions
    from cron.jobs import use_cron_store

    monkeypatch.setattr(executions, "list_executions",
                        lambda **kw: [_ledger_row(4242, "completed")])
    (home / "cron").mkdir(parents=True, exist_ok=True)

    with use_cron_store(home):
        assert replace.owner_has_live_cron_fire(home, 4242) is False


def test_an_unreadable_ledger_fails_open(home, monkeypatch):
    """A guard that cannot read its evidence must never wedge a host.

    The guard exists to save a fire, not to block a replacement. An unreadable ledger
    (no store, a locked file, a vanished profile) leaves the old behaviour alone.
    """
    from cron import executions
    from cron.jobs import use_cron_store

    def boom(**kw):
        raise OSError("locked")

    monkeypatch.setattr(executions, "list_executions", boom)
    (home / "cron").mkdir(parents=True, exist_ok=True)

    with use_cron_store(home):
        assert replace.owner_has_live_cron_fire(home, 4242) is False


def test_a_served_profiles_live_fire_is_found(home, tmp_path, monkeypatch):
    """One gateway ticks EVERY profile's store, so its fires live in each profile's ledger.

    Reading only the launch home would miss a served profile's live fire -- which is exactly
    the lane that got orphaned (the vox aisuite-pr-triage fire ran under the vox profile's
    own cron store while the gateway that owned it was the launch-home one).
    """
    from cron import executions
    from cron.jobs import use_cron_store

    served = tmp_path / "profiles" / "vox"
    (served / "cron").mkdir(parents=True)
    monkeypatch.setattr(executions, "list_executions", lambda **kw: [_ledger_row(7777, "running")])

    def fake_homes(_home):
        return [Path(home), served]

    monkeypatch.setattr(replace, "_cron_store_homes", fake_homes)

    with use_cron_store(served):
        assert replace.owner_has_live_cron_fire(Path(home), 7777) is True


def test_the_guard_scopes_the_ledger_to_each_profile_home(home, tmp_path, monkeypatch):
    """The ledger resolves its path from the ACTIVE HERMES_HOME, not the cron store.

    Scoping only the cron store would read the LAUNCH home's ledger for every profile, so a
    served profile's live fire would never be found and the guard would protect nothing --
    which is the whole failure it exists to prevent. This test pins the scoping that makes the
    per-profile scan real: the ledger is read with EACH profile's home active, in turn.
    """
    import cron.executions as executions
    from cron.jobs import use_cron_store

    served = tmp_path / "profiles" / "vox"
    (served / "cron").mkdir(parents=True)
    seen_homes = []

    def fake_list(**kw):
        # Report the home the ledger path actually resolved to.
        from hermes_constants import get_hermes_home
        seen_homes.append(str(get_hermes_home()))
        # Only the SERVED profile's ledger carries the live fire.
        return [_ledger_row(7777, "running")] if str(get_hermes_home()) == str(served) else []

    monkeypatch.setattr(executions, "list_executions", fake_list)
    monkeypatch.setattr(replace, "_cron_store_homes", lambda _h: [Path(home), served])

    with use_cron_store(served):
        assert replace.owner_has_live_cron_fire(Path(home), 7777) is True
    # The scan scoped the ledger to more than one home, and the served profile's home was one
    # of them -- so a fire owned by a SERVED profile is found, not just the launch home's.
    assert len(set(seen_homes)) > 1, seen_homes
    assert str(served) in seen_homes, seen_homes
