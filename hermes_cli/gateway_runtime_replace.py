"""Replace a gateway left running by an older Hermes on this install's own home.

After an upgrade the old daemon keeps answering the home's control socket, but its ``identify`` has
no ``runtime_protocol`` (it predates the session-authority runtime). Every client of this version
ensures through :func:`hermes_cli.gateway_runtime.ensure_gateway_runtime` (the TUI bootstrap,
Desktop's ``hermes gateway ensure``, ``hermes chat``), so ensure replaces that owner once, exactly as
``hermes gateway stop`` would stop it (a planned-stop marker in the owner's home, then SIGTERM; a
bounded wait; a start-time-guarded force kill), and then starts the current one the normal way.

Refused, never stopped:
- a gateway that speaks a NEWER runtime protocol than this client (a downgrade must not kill it);
- a gateway of another install: its home resolves outside this install's root (a profile symlinked
  into another HERMES root), or the process serves another home than the socket that answered;
- anything whose ``identify`` cannot be pinned to one live process (pid/start time disagree, our
  own process, not a gateway).
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Graceful drain before the guarded force kill; an idle old gateway exits in well under a second.
_GRACEFUL_STOP_SECONDS = 10.0
_FORCED_STOP_SECONDS = 5.0

# One line each, short enough for the TUI's activity row after its "gateway incompatible: " prefix.
REFUSAL_DETAIL = {
    "owner_newer": "a newer Hermes's gateway owns this profile; update Hermes or run: hermes gateway stop",
    "foreign_install": "another Hermes install's gateway owns this profile; stop it there: hermes gateway stop",
    "owner_unverified": "an older Hermes gateway owns this profile and was not verified; run: hermes gateway stop",
    "owner_did_not_exit": "an older Hermes gateway owns this profile and did not stop; run: hermes gateway stop",
    "owner_unreachable": "an older Hermes gateway owns this profile; run: hermes gateway stop",
    "owner_busy": (
        "an older Hermes gateway owns this profile and is running a cron job; it was NOT replaced "
        "so the running job is not killed mid-fire -- wait for the job to finish, then run: "
        "hermes gateway stop"
    ),
}


def _install_root() -> Path:
    from hermes_constants import get_default_hermes_root
    return Path(get_default_hermes_root()).resolve()


def _identify(home: Path, timeout: float) -> tuple[Path, dict] | None:
    """``(control_home, identify payload)`` of the process answering for *home*: its own socket, or
    the default multiplexer's for a served named profile (the same order discovery uses)."""
    from hermes_cli.gateway_runtime_discovery import query_identify
    from hermes_cli.gateway_runtime_multiplex import multiplexer_root_for
    for control in (home, multiplexer_root_for(home)):
        if control is None:
            continue
        try:
            return control, query_identify(control, timeout=timeout)
        except (FileNotFoundError, ConnectionRefusedError):
            continue
    return None


def _same(a: Any, b: Path) -> bool:
    try:
        return os.path.normcase(str(Path(a).resolve())) == os.path.normcase(str(b.resolve()))
    except (OSError, TypeError, ValueError):
        return False


def _within_install(home: Path, root: Path) -> bool:
    home = home.resolve()
    return home == root or (home.parent == root / "profiles")


def _verified_owner(control: Path, payload: dict) -> tuple[int, Any] | str:
    from gateway.status import _GATEWAY_KIND, _pid_exists, get_process_start_time, start_time_fingerprints_match
    protocol = payload.get("runtime_protocol")
    if type(protocol) is int and protocol > 1:
        return "owner_newer"
    if not _within_install(control, _install_root()) or not _same(payload.get("hermes_home"), control):
        return "foreign_install"
    pid, recorded = payload.get("pid"), payload.get("start_time")
    if (payload.get("kind") != _GATEWAY_KIND or type(pid) is not int or pid <= 1
            or pid in {os.getpid(), os.getppid()} or recorded is None or not _pid_exists(pid)):
        return "owner_unverified"
    current = get_process_start_time(pid)
    try:
        if current is None or not start_time_fingerprints_match(recorded, current):
            return "owner_unverified"
    except (TypeError, ValueError):
        return "owner_unverified"
    return pid, current


def _write_planned_stop(control: Path, pid: int, start_time: Any) -> None:
    """The marker ``hermes gateway stop`` writes, in the OWNER's home (it reads its own), so the old
    gateway exits as a planned stop: clean exit, ``stopped`` persisted, no supervisor revival."""
    from gateway.status import _PLANNED_STOP_MARKER_FILENAME, _utc_now_iso, _write_marker
    _write_marker(control / _PLANNED_STOP_MARKER_FILENAME, {
        "target_pid": pid, "target_start_time": start_time,
        "stopper_pid": os.getpid(), "written_at": _utc_now_iso(),
    })


def _wait_gone(pid: int, seconds: float) -> bool:
    from gateway.status import _pid_exists
    end = time.monotonic() + max(seconds, 0.0)
    while _pid_exists(pid):
        if time.monotonic() >= end:
            return False
        time.sleep(0.1)
    return True


def owner_has_live_cron_fire(home: Path, pid: int) -> bool:
    """True when the gateway process *pid* owns a cron fire that is still running.

    A cron fire dies with the gateway that runs it, and every review it had not yet posted dies
    with it. Measured on the vox aisuite-pr-triage lane: a gateway killed mid-fire left three PRs
    half-reviewed and no record of which, so the operator could not tell whether a review was
    already posted. Replacing an owner that is mid-fire is not a clean swap, it is a loss.

    The evidence is the cron EXECUTION LEDGER, not the gateway's own answer: the ledger row
    names the owner pid and the attempt's status, and it survives the owner's death (the
    recovery sweep reads it on the next boot to settle the orphaned fire). A WEDGED owner --
    the case this guard exists for -- cannot answer a control-socket query, but its ledger rows
    are on disk.

    EVERY profile's ledger is read, not just the owner's home: one multiplexed gateway runs
    every profile's fires, and each profile's attempts live in that profile's own cron store.
    Reading only the launch home would miss every served profile's live fire -- which is
    exactly the lane that got orphaned.

    Read-only and fail-OPEN: a ledger that cannot be read (no store, a locked file, a vanished
    profile) must never be the reason a replacement is refused -- the guard exists to save a
    fire, not to wedge a host.
    """
    for store_home in _cron_store_homes(home):
        try:
            from cron.executions import list_executions
            from cron.jobs import use_cron_store
            from hermes_constants import reset_hermes_home_override, set_hermes_home_override

            # The ledger resolves its path from the ACTIVE HERMES_HOME, so scoping the cron
            # store alone would read the launch home's ledger for every profile (and the live
            # fire would never be found). Scope BOTH, the way the scheduler scopes a profile tick.
            home_token = set_hermes_home_override(str(store_home))
            try:
                with use_cron_store(store_home):
                    rows = list_executions(limit=200)
            finally:
                reset_hermes_home_override(home_token)
        except Exception as exc:  # health: allow BLE001 -- an unreadable ledger must not wedge the host
            logger.debug("Cron ledger for %s unreadable while checking the owner's live fire: %s",
                         store_home, exc)
            continue
        for row in rows:
            try:
                if str(row.get("pid") or "") != str(pid):
                    continue
                if str(row.get("status") or "") not in ("claimed", "running"):
                    continue
                return True
            except Exception as exc:  # health: allow BLE001 -- a malformed row must not wedge the host
                logger.debug("Malformed cron execution row while checking the owner's live fire: %s", exc)
                continue
    return False


def _cron_store_homes(home: Path) -> list[Path]:
    """The homes whose cron ledger may hold a fire owned by one gateway process.

    The owner's own home first, then every profile home under the install root: one gateway
    process ticks every profile's store, so its fires are spread across their ledgers.
    """
    homes: list[Path] = []
    seen: set[str] = set()

    def _add(candidate: Path) -> None:
        key = str(candidate)
        if key in seen:
            return
        seen.add(key)
        homes.append(candidate)

    _add(Path(home))
    try:
        from hermes_constants import get_default_hermes_root

        root = Path(get_default_hermes_root())
        profiles_dir = root / "profiles"
        if profiles_dir.is_dir():
            for entry in sorted(profiles_dir.iterdir()):
                if entry.is_dir():
                    _add(entry)
    except Exception as exc:  # health: allow BLE001 -- the owner's own home is still checked
        logger.debug("Could not enumerate profile cron stores while checking the owner's live fire: %s", exc)
    return homes


def replace_incompatible_owner(home: Path, *, deadline: float) -> str | None:
    """Stop the older-Hermes gateway answering for *home*; None once it is gone, else a refusal code
    (see :data:`REFUSAL_DETAIL`). Never starts anything: the caller's ensure loop does that."""
    from gateway.status import terminate_pid
    budget = deadline - time.monotonic()
    if budget <= 0:
        return "owner_unreachable"
    try:
        found = _identify(home, timeout=min(2.0, budget))
    except (OSError, ValueError, TypeError):  # timeout, refused/denied peer, malformed reply
        return "owner_unreachable"
    if found is None:
        return None  # it is already gone: nothing to replace
    control, payload = found
    verdict = _verified_owner(control, payload)
    if isinstance(verdict, str):
        return verdict
    pid, start_time = verdict
    # An owner with a cron fire in flight is NOT replaced: the fire dies with the owner, and
    # every review it had not yet posted is lost. A wedged owner (the case this path exists for)
    # cannot answer a control-socket query, so the ledger -- which names the owner pid and
    # survives the owner's death -- is the evidence. Refuse instead of killing.
    if owner_has_live_cron_fire(home, pid):
        return "owner_busy"
    _write_planned_stop(control, pid, start_time)
    graceful = min(_GRACEFUL_STOP_SECONDS, max(deadline - time.monotonic() - _FORCED_STOP_SECONDS, 1.0))
    try:
        if os.name != "nt":
            # Windows has no SIGTERM for an asyncio loop: the marker watcher IS its graceful stop.
            terminate_pid(pid, expected_start_time=start_time)
        if _wait_gone(pid, graceful):
            return None
        terminate_pid(pid, force=True, expected_start_time=start_time)
    except ProcessLookupError:
        return None
    except (PermissionError, OSError):
        return "owner_did_not_exit" if not _wait_gone(pid, 0) else None
    return None if _wait_gone(pid, _FORCED_STOP_SECONDS) else "owner_did_not_exit"
