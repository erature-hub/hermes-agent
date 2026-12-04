"""Hermetic tests for ``scripts/_host_git.py`` — the shared WinError-5 guard.

THE DEFECT THESE PIN
--------------------
Measured on the host (2026-12-03): ``PATH[0]`` is the Hermes MSIX install root
``C:\\Program Files\\WindowsApps\\NousResearchInc.HermesAgent_…\\ucrt64\\bin``, and a
NON-packaged Python — the interpreter every cron job and CI guard here runs
under — may not execute from it::

    subprocess.run(["git", "--version"])                           -> PermissionError [WinError 5]
    subprocess.run([r"C:\\Program Files\\Git\\cmd\\git.exe", …])   -> rc=0, git 2.50.1

Unguarded that is a cron-killing traceback instead of a failed read, so every
spawn of git in ``scripts/{ci,bundles,releases}`` goes through this module.

THE RULE UNDER TEST
-------------------
* resolution never selects a ``WindowsApps`` binary and memoises on PATH;
* ``run_git`` converts a spawn failure into ``GitUnavailable`` — a
  ``RuntimeError``, i.e. the "could not read" bucket callers already catch —
  and never leaks ``PermissionError``;
* a NON-ZERO EXIT is not converted: "git ran and said no" stays distinct from
  "git never ran";
* the condition is warned about once per process, not once per call.

No test touches the network, a real repository, or the live install.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _host_git

MSIX_LEAF = (
    "Program Files", "WindowsApps",
    "NousResearchInc.HermesAgent_2026.7946.591.0_x64__sznbd6dv1j3v4", "ucrt64", "bin",
)


@pytest.fixture(autouse=True)
def _fresh_caches():
    """The resolver memoises on (os.name, PATH); every test starts clean."""
    _host_git.reset_caches()
    yield
    _host_git.reset_caches()


def _git_tree(tmp_path, *parts):
    """Create a directory holding a ``git`` executable and return it."""
    directory = tmp_path.joinpath(*parts)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ("git.exe" if _host_git.os.name == "nt" else "git")).write_text("", encoding="utf-8")
    return directory


def _exe(directory: Path) -> str:
    return str(directory / ("git.exe" if _host_git.os.name == "nt" else "git"))


def _permission_error(argv, **kwargs):
    raise PermissionError(13, "Access is denied")


# ---------------------------------------------------------------------------
# 1. resolution — never select a WindowsApps binary
# ---------------------------------------------------------------------------


def test_msix_path_entry_is_skipped_for_the_host_git(monkeypatch, tmp_path):
    """The MSIX ``ucrt64\\bin`` on PATH is skipped, not executed."""
    msix = _git_tree(tmp_path, *MSIX_LEAF)
    host = _git_tree(tmp_path, "Program Files", "Git", "cmd")
    monkeypatch.setenv("PATH", _host_git.os.pathsep.join([str(msix), str(host)]))

    exe = _host_git.git_executable()

    assert exe == _exe(host)
    assert "windowsapps" not in exe.lower()


def test_first_usable_path_entry_wins(monkeypatch, tmp_path):
    """A later PATH entry must not shadow an earlier spawnable git."""
    first = _git_tree(tmp_path, "tools", "git", "bin")
    second = _git_tree(tmp_path, "Program Files", "Git", "cmd")
    monkeypatch.setenv("PATH", _host_git.os.pathsep.join([str(first), str(second)]))

    assert _host_git.git_executable() == _exe(first)


def test_bare_git_is_only_the_last_resort(monkeypatch, tmp_path):
    """Nothing usable on PATH and no host install: hand ``git`` to the OS."""
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))

    assert _host_git.git_executable(fallbacks=lambda: ()) == "git"


def test_an_injected_fallback_resolver_is_never_memoised(monkeypatch, tmp_path):
    """The test seam stays a seam: a patched fallback cannot poison the real PATH."""
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    host = _git_tree(tmp_path, "Program Files", "Git", "cmd")

    assert _host_git.git_executable(fallbacks=lambda: (str(host / "git.exe"),)) == str(host / "git.exe")
    # Same (os.name, PATH) with the real resolver: the injected answer is not cached.
    assert _host_git.git_executable(fallbacks=lambda: ()) == "git"


def test_is_msix_dir_accepts_both_separators():
    assert _host_git.is_msix_dir(r"C:\Program Files\WindowsApps\App_1\u\bin")
    assert _host_git.is_msix_dir("C:/Program Files/WindowsApps/App_1/u/bin")
    assert not _host_git.is_msix_dir(r"C:\Program Files\Git\cmd")
    assert not _host_git.is_msix_dir("")


# ---------------------------------------------------------------------------
# 2. the shared spawn wrapper
# ---------------------------------------------------------------------------


def test_run_git_converts_a_spawn_failure_and_warns_once(monkeypatch, capsys):
    """OSError/SubprocessError -> GitUnavailable (a RuntimeError), warned once."""
    monkeypatch.setattr(subprocess, "run", _permission_error)

    with pytest.raises(_host_git.GitUnavailable) as first:
        _host_git.run_git(["--version"])
    with pytest.raises(_host_git.GitUnavailable):
        _host_git.run_git(["--version"])

    assert isinstance(first.value, RuntimeError), "callers catch RuntimeError"
    assert not isinstance(first.value, PermissionError)
    warnings = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("WARNING:")]
    assert len(warnings) == 1, f"one warning per process, got {warnings}"


def test_run_git_leaves_a_nonzero_exit_to_the_caller(monkeypatch):
    """`git ran and said no` must stay distinct from `git never ran`."""

    def fake_run(argv, **kwargs):
        if kwargs.get("check"):
            raise subprocess.CalledProcessError(1, argv, b"", b"boom")
        return subprocess.CompletedProcess(argv, 1, "", "boom")

    monkeypatch.setattr(subprocess, "run", fake_run)

    done = _host_git.run_git(["rev-parse", "nope"])
    assert done.returncode == 1

    with pytest.raises(subprocess.CalledProcessError):
        _host_git.run_git(["rev-parse", "nope"], check=True)


def test_run_git_spawns_the_resolved_executable_not_a_bare_name(monkeypatch, tmp_path):
    """The whole point: argv[0] is the resolved path, never a PATH-resolved bare name."""
    host = _git_tree(tmp_path, "Program Files", "Git", "cmd")
    monkeypatch.setattr(_host_git, "git_executable", lambda fallbacks=None: _exe(host))
    seen: list[list[str]] = []

    def fake_run(argv, **kwargs):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)

    _host_git.run_git(["rev-parse", "HEAD"])

    assert seen == [[_exe(host), "rev-parse", "HEAD"]]
    assert "windowsapps" not in seen[0][0].lower()


def test_warn_once_is_keyed_and_reset(monkeypatch, capsys):
    """One line per key per process; reset_caches() re-arms it for the next."""
    _host_git.warn_once("git-spawn", "boom")
    _host_git.warn_once("git-spawn", "boom")
    _host_git.warn_once("other-key", "other")

    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("WARNING:")]
    assert lines == ["WARNING: boom", "WARNING: other"]

    _host_git.reset_caches()
    _host_git.warn_once("git-spawn", "again")
    assert capsys.readouterr().err.strip() == "WARNING: again"
