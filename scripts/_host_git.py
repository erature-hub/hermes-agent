"""One `git` resolver for every host script, and one fail-closed spawn wrapper.

WHY THIS EXISTS
---------------
Bare `"git"` is a lie on Windows. `CreateProcess` resolves it through PATH, and
on this host PATH[0] is the Hermes MSIX install root
(``C:\\Program Files\\WindowsApps\\NousResearchInc.HermesAgent_…\\ucrt64\\bin``).
A NON-packaged Python — what every cron script here runs under — is not allowed
to execute from that tree, so the spawn dies before git starts::

    subprocess.run(["git", "--version"])
    -> PermissionError: [WinError 5] Access is denied
    subprocess.run([r"C:\\Program Files\\Git\\cmd\\git.exe", "--version"])
    -> rc=0, git 2.50.1

Unguarded, that is a cron-killing traceback instead of a failed read: it killed
the fleet sweep twice in a row (2026-12-03 13:21, 13:24) before
``aisuite_pr_sweep.py`` grew the guard this module now owns for the family.

WHAT IT PROVIDES
----------------
* :func:`git_executable` — a git THIS interpreter can actually spawn: PATH is
  walked with every ``WindowsApps`` entry skipped, then the standard host Git
  install locations are tried, and only then bare ``"git"`` is handed back to
  the OS. Memoised on ``(os.name, PATH)``: PATH cannot usefully change mid-run
  and the SLA helpers call it on every read.
* :func:`run_git` — spawn it, and convert a spawn failure (or a timeout) into
  :class:`GitUnavailable`, a ``RuntimeError``, so callers keep their existing
  "cannot read the repo" contract instead of leaking ``PermissionError``.
* :func:`warn_once` — one stderr line per process per key, so a fleet-wide
  condition stays OBSERVABLE without printing once per PR or once per tick.

``GitUnavailable`` subclasses ``RuntimeError`` ON PURPOSE: every caller here
already treats ``RuntimeError`` as "the read failed", so the guard adds no new
failure type at the call sites that catch it. A spawn failure is never
converted into a clean or empty verdict — "could not tell" must stay
distinguishable from "nothing there".
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
from typing import Callable, Sequence

# One key for every "git could not be spawned" warning, so a machine with a
# broken PATH reports it once instead of once per call site.
GIT_SPAWN_WARN_KEY = "git-spawn"

_LOCK = threading.RLock()
_GIT_EXE_CACHE: dict[tuple[str, str], str] = {}
_WARN_ONCE_SEEN: dict[str, bool] = {}


class GitUnavailable(RuntimeError):
    """A git process could not be started (or did not finish) at all.

    Deliberately a ``RuntimeError``: callers already handle "the read failed"
    as ``RuntimeError``, and a spawn failure must land in that bucket rather
    than escaping as the OS-level ``PermissionError``/``FileNotFoundError``.
    """


def warn_once(key: str, message: str) -> None:
    """Print ``WARNING: message`` to stderr at most once per process per key."""
    with _LOCK:
        if _WARN_ONCE_SEEN.get(key):
            return
        _WARN_ONCE_SEEN[key] = True
    print(f"WARNING: {message}", file=sys.stderr)


def reset_caches() -> None:
    """Drop the memoised git path and the warn-once registry.

    Tests use this to isolate one scenario from the next; production never
    needs it, because neither PATH nor the host Git install moves mid-run.
    """
    with _LOCK:
        _GIT_EXE_CACHE.clear()
        _WARN_ONCE_SEEN.clear()


def is_msix_dir(entry: str) -> bool:
    """True for an MSIX/packaged-app install root (``…\\WindowsApps\\…``).

    Measured 2026-12-03: the Hermes gateway's PATH puts
    ``C:\\Program Files\\WindowsApps\\NousResearchInc.HermesAgent_…\\ucrt64\\bin``
    first. A NON-packaged Python (the interpreter every cron script runs under)
    is not allowed to execute programs from that tree, so spawning it raises
    ``PermissionError: [WinError 5] Access is denied`` before git ever starts.
    """
    return any(part.lower() == "windowsapps" for part in re.split(r"[\\/]+", entry) if part)


def host_git_fallbacks() -> tuple[str, ...]:
    """Standard host Git installs, tried only if PATH offered nothing usable."""
    if os.name != "nt":
        return ()
    program_files = os.environ.get("ProgramFiles") or r"C:\Program Files"
    local_appdata = os.environ.get("LOCALAPPDATA") or ""
    candidates = [
        os.path.join(program_files, "Git", "cmd", "git.exe"),
        os.path.join(program_files, "Git", "bin", "git.exe"),
        os.path.join(program_files, "Git", "mingw64", "bin", "git.exe"),
    ]
    if local_appdata:
        candidates.append(os.path.join(local_appdata, "Programs", "Git", "cmd", "git.exe"))
    return tuple(candidates)


def resolve_git_executable(
    path_value: str,
    fallbacks: Callable[[], Sequence[str]] | None = None,
) -> str:
    """Resolve ``path_value`` to a spawnable git, or ``"git"`` as a last resort."""
    resolver = fallbacks if fallbacks is not None else host_git_fallbacks
    names = ("git.exe", "git") if os.name == "nt" else ("git",)
    for entry in path_value.split(os.pathsep):
        directory = entry.strip().strip('"')
        if not directory or is_msix_dir(directory):
            continue
        for name in names:
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate):
                return candidate
    for candidate in resolver():
        if os.path.isfile(candidate):
            return candidate
    return "git"


def git_executable(fallbacks: Callable[[], Sequence[str]] | None = None) -> str:
    """A ``git`` that THIS interpreter can actually spawn.

    Bare ``"git"`` is wrong on Windows: ``CreateProcess`` resolves it through
    PATH, which is how the MSIX ``git.exe`` above wins the race and kills the
    caller with WinError 5. So walk PATH ourselves, skipping packaged-app
    roots, then try the standard host Git installs, and only then hand
    ``"git"`` back to the OS.

    Memoised on ``(os.name, PATH)``. An INJECTED ``fallbacks`` resolver is a
    test seam and is never memoised, so a monkeypatched fallback list cannot
    poison the real PATH's entry.
    """
    path_value = os.environ.get("PATH", "")
    if fallbacks is not None:
        return resolve_git_executable(path_value, fallbacks)
    key = (os.name, path_value)
    with _LOCK:
        hit = _GIT_EXE_CACHE.get(key)
    if hit is not None:
        return hit
    exe = resolve_git_executable(path_value)
    with _LOCK:
        _GIT_EXE_CACHE[key] = exe
    return exe


def run_git(args: Sequence[str], **kwargs) -> subprocess.CompletedProcess:
    """Run the resolved git with ``args``; never leak a spawn failure.

    ``kwargs`` pass straight through to :func:`subprocess.run`, so each call
    site keeps its own ``env``/``timeout``/``text``/``check`` contract.

    Raises :class:`GitUnavailable` (a ``RuntimeError``) when the process could
    not be started or did not finish — the caller's documented "could not
    read" outcome. A NON-ZERO EXIT is NOT converted: ``check=True`` still
    raises ``CalledProcessError`` and ``check=False`` still returns the
    ``CompletedProcess``, because "git ran and said no" is a different fact
    from "git never ran" and the callers distinguish them.
    """
    exe = git_executable()
    kwargs.setdefault("capture_output", True)
    try:
        return subprocess.run([exe, *args], **kwargs)
    except subprocess.CalledProcessError:
        raise  # a real git failure, not a spawn failure: leave it to the caller
    except (OSError, subprocess.SubprocessError) as exc:
        detail = f"{type(exc).__name__}: {exc}"
        warn_once(
            GIT_SPAWN_WARN_KEY,
            f"could not run `{exe} {args[0] if args else ''}` ({detail}); "
            "git reads will fail closed, not report success",
        )
        raise GitUnavailable(f"could not run `{exe}` ({detail})") from exc
