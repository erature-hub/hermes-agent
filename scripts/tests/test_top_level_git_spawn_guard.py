"""Hermetic tests for the top-level `scripts/*.py` git-spawn guard.

THE DEFECT THESE PIN
--------------------
Measured on this host (2026-12-03): ``PATH[0]`` is the Hermes MSIX install root
``…\\WindowsApps\\NousResearchInc.HermesAgent_…\\ucrt64\\bin``, and a NON-packaged
Python — the interpreter every cron job and CI guard here runs under — may not
execute from it::

    subprocess.run(["git", "--version"])            -> PermissionError [WinError 5]
    subprocess.run([r"C:\\Program Files\\Git\\cmd\\git.exe", …]) -> rc=0

Unguarded that is a dead traceback instead of a failed read, or worse a
*clean verdict* printed from a git that never ran ("no case-colliding paths",
"0 violation(s)", "0 findings", "all contributor emails are mapped").

``scripts/_host_git.py`` is the single resolver (see
``test_host_git_resolver.py``) and ``test_package_git_spawn_guard.py`` covers
``scripts/{ci,bundles,releases}``. THIS file covers the top level: the eleven
scripts that kept hand-rolling ``subprocess.run(["git", …])``.

THE RULE UNDER TEST
-------------------
A spawn failure must fail CLOSED and must never become a clean verdict:

* value-returning helpers return their documented "could not tell" value
  (``None``), never ``[]`` / ``""`` / a success line;
* raising helpers raise a documented error type, never ``PermissionError``;
* CLI entry points return a documented non-zero code that is DISTINCT from
  "git ran and said no";
* the condition is warned about once per process, not once per call;
* the executable actually spawned is never under ``WindowsApps``.

Hermetic by construction: every spawn is intercepted and every path is a
``tmp_path``. No network, no live repository, no live install.

PROVENANCE
----------
Ported from two host-only files (``~/.hermes/scripts/tests/``). Their sections
that targeted host-only scripts (``aisuite_sla_common``, the four cron entry
points, ``verify_home_unwind.py``) are not part of the product and stayed
behind; everything that targets a module in this repo moved here.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPTS_DIR.parent
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import _host_git

MSIX_LEAF = (
    "Program Files",
    "WindowsApps",
    "NousResearchInc.HermesAgent_2026.7946.591.0_x64__sznbd6dv1j3v4",
    "ucrt64",
    "bin",
)

#: The eleven scripts this file exists to cover.
TOP_LEVEL_GUARDED = (
    "audit-old-updater-imports.py",
    "audit_pr_attribution.py",
    "check-case-collisions.py",
    "check-windows-footguns.py",
    "check_bash_shebangs.py",
    "check_no_tmp_literals.py",
    "check_profile_scope_patterns.py",
    "contributor_audit.py",
    "generate_conformance_vectors.py",
    "release.py",
    "write_install_stamp.py",
)


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------


def _load_by_path(filename: str):
    """Import a script by path, so dash-named files work too.

    Registers the module in ``sys.modules`` BEFORE exec: several of these use
    ``@dataclass`` under ``from __future__ import annotations``, and
    dataclasses resolves string annotations through ``sys.modules[cls.__module__]``.

    Nothing is faked here on purpose — ``hermes_cli`` in this repo is the real
    package. A stand-in installed into ``sys.modules`` with ``__path__ = []``
    outlived its test and broke every later file that needed a real submodule
    (``ModuleNotFoundError`` in a full-suite run, green in isolation).
    """
    name = filename.removesuffix(".py").replace("-", "_")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def modules() -> types.SimpleNamespace:
    """Import the eleven guarded scripts once for the whole file."""
    return types.SimpleNamespace(
        **{
            filename.removesuffix(".py").replace("-", "_"): _load_by_path(filename)
            for filename in TOP_LEVEL_GUARDED
        }
    )


@pytest.fixture(autouse=True)
def _fresh_resolver():
    """The resolver memoises on ``(os.name, PATH)`` and warns once per process."""
    _host_git.reset_caches()
    yield
    _host_git.reset_caches()


@pytest.fixture
def host_git(monkeypatch, tmp_path) -> str:
    """PATH with the MSIX bin FIRST and a real-looking host Git second."""
    name = "git.exe" if os.name == "nt" else "git"
    msix = tmp_path.joinpath(*MSIX_LEAF)
    msix.mkdir(parents=True)
    (msix / name).write_text("", encoding="utf-8")
    host = tmp_path / "Program Files" / "Git" / "cmd"
    host.mkdir(parents=True)
    (host / name).write_text("", encoding="utf-8")
    monkeypatch.setenv("PATH", os.pathsep.join([str(msix), str(host)]))
    _host_git.reset_caches()
    return str(host / name)


@pytest.fixture
def denied(host_git, monkeypatch) -> list[list[str]]:
    """The spawn is denied; every attempted argv is recorded."""
    seen: list[list[str]] = []

    def boom(argv, **kwargs):
        seen.append(list(argv))
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(subprocess, "run", boom)
    return seen


@pytest.fixture
def strict_spawn(host_git, monkeypatch) -> list[list[str]]:
    """A stub that enforces CPython's own argument checks, then succeeds empty.

    ``_host_git.run_git`` defaults ``capture_output=True``, which
    ``subprocess.run`` rejects beside an explicit ``stdout=``/``stderr=``. A
    stub that only raises ``PermissionError`` hides that clash, so this one
    mirrors the real validation: a mis-wired call site fails here, not in
    production.
    """
    seen: list[list[str]] = []

    def fake(argv, **kwargs):
        if kwargs.get("capture_output") and (
            kwargs.get("stdout") is not None or kwargs.get("stderr") is not None
        ):
            raise ValueError("stdout/stderr and capture_output are mutually exclusive")
        seen.append(list(argv))
        empty = "" if kwargs.get("text") or kwargs.get("encoding") else b""
        return subprocess.CompletedProcess(argv, 0, empty, empty)

    monkeypatch.setattr(subprocess, "run", fake)
    return seen


def _warnings(recorded) -> list[str]:
    return [ln for ln in recorded.err.splitlines() if ln.startswith("WARNING:")]


def _assert_one_warning(recorded) -> None:
    lines = _warnings(recorded)
    assert len(lines) == 1, f"one warning per process, got {lines}"


def _assert_spawned_host_git(seen: list[list[str]], host_git: str) -> None:
    assert seen, "the helper never reached a spawn — the assertion would prove nothing"
    assert seen[0][0] == host_git, seen[0]
    assert "windowsapps" not in seen[0][0].lower(), seen[0]


# ---------------------------------------------------------------------------
# 1. every guarded entry point fails CLOSED instead of reporting clean
# ---------------------------------------------------------------------------


def test_check_case_collisions_exits_2_on_an_unreadable_index(
    denied, host_git, modules, monkeypatch, capsys, tmp_path
):
    """``no case-colliding paths`` must never be printed from a git that never ran."""
    monkeypatch.setattr(sys, "argv", ["check-case-collisions.py", str(tmp_path)])
    cwd = os.getcwd()
    try:
        assert modules.check_case_collisions.main() == 2
    finally:
        os.chdir(cwd)

    captured = capsys.readouterr()
    assert "no case-colliding paths" not in captured.out
    assert "git could not be spawned" in captured.out
    _assert_spawned_host_git(denied, host_git)


def test_check_bash_shebangs_exits_2_and_never_says_zero_violations(
    denied, host_git, modules, monkeypatch, capsys, tmp_path
):
    monkeypatch.setattr(
        sys, "argv", ["check_bash_shebangs.py", "--root", str(tmp_path)]
    )

    assert modules.check_bash_shebangs.main() == 2

    captured = capsys.readouterr()
    assert "violation(s)" not in captured.out
    assert "could not be spawned" in captured.err
    _assert_spawned_host_git(denied, host_git)


def test_check_no_tmp_literals_degrades_stricter_and_warns_once(
    denied, host_git, modules, capsys, tmp_path
):
    """Unreadable git means NOTHING is excluded: the scan gets stricter, and says so."""
    no_tmp = modules.check_no_tmp_literals

    assert no_tmp._git_ignored(tmp_path) == set()
    assert no_tmp._git_ignored(tmp_path) == set()

    lines = _warnings(capsys.readouterr())
    assert len(lines) == 1, lines
    assert "could not run" in lines[0]
    _assert_spawned_host_git(denied, host_git)


def test_check_profile_scope_patterns_exits_2_rather_than_reporting_zero(
    denied, host_git, modules, monkeypatch, capsys
):
    monkeypatch.setattr(
        sys, "argv", ["check_profile_scope_patterns.py", "--base", "origin/main"]
    )

    assert modules.check_profile_scope_patterns.main() == 2

    captured = capsys.readouterr()
    assert "0 findings" not in captured.out
    assert "COULD NOT RUN" in captured.out
    _assert_spawned_host_git(denied, host_git)


def test_contributor_audit_exits_2_when_history_is_unreadable(
    denied, host_git, modules, monkeypatch, capsys
):
    monkeypatch.setattr(
        sys,
        "argv",
        ["contributor_audit.py", "--since-tag", "v0.0.1", "--until", "HEAD"],
    )

    with pytest.raises(SystemExit) as excinfo:
        modules.contributor_audit.main()

    assert excinfo.value.code == 2
    assert "COULD NOT RUN" in capsys.readouterr().err
    _assert_spawned_host_git(denied, host_git)


def test_check_windows_footguns_treats_an_unspawnable_git_as_unknown(
    denied, host_git, modules, monkeypatch, capsys
):
    """``[]`` means "nothing staged"; ``None`` means "could not look" -> exit 2."""
    footguns = modules.check_windows_footguns

    assert footguns.get_staged_files() is None
    assert footguns.get_diff_files("main") is None

    assert footguns.main([]) == 2

    captured = capsys.readouterr()
    assert "No staged files to scan" not in captured.err
    assert "UNKNOWN" in captured.err
    _assert_spawned_host_git(denied, host_git)


def test_write_install_stamp_records_no_provenance_and_warns_once(
    denied, host_git, modules, capsys, tmp_path
):
    """``None`` is the documented "no provenance" value; it never invents a sha."""
    stamp = modules.write_install_stamp

    assert stamp._run_git("rev-parse", "HEAD", cwd=tmp_path) is None
    assert stamp._run_git("rev-parse", "HEAD", cwd=tmp_path) is None

    lines = _warnings(capsys.readouterr())
    assert len(lines) == 1, lines
    assert "could not run" in lines[0]
    _assert_spawned_host_git(denied, host_git)


def test_conformance_vectors_mark_provenance_unknown(denied, host_git, modules, capsys):
    assert modules.generate_conformance_vectors._oracle_commit() == "unknown"
    assert "provenance is unknown" in capsys.readouterr().err
    _assert_spawned_host_git(denied, host_git)


def test_release_tool_aborts_with_2_instead_of_reading_nothing(
    denied, host_git, modules, capsys
):
    release = modules.release

    with pytest.raises(SystemExit) as git_exit:
        release.git("rev-parse", "HEAD")
    assert git_exit.value.code == 2

    with pytest.raises(SystemExit) as result_exit:
        release.git_result("remote")
    assert result_exit.value.code == 2

    assert "git could not be spawned" in capsys.readouterr().err
    _assert_spawned_host_git(denied, host_git)


# ---------------------------------------------------------------------------
# 2. audit_pr_attribution / audit-old-updater-imports — the two audits
# ---------------------------------------------------------------------------


def test_attribution_new_emails_returns_none_not_an_empty_list(
    denied, host_git, modules
):
    """The fail-closed VALUE: None means "not checked", [] would mean "clean"."""
    assert modules.audit_pr_attribution.new_emails() is None
    _assert_spawned_host_git(denied, host_git)


def test_attribution_main_exits_2_and_never_claims_success(
    denied, host_git, modules, monkeypatch, capsys
):
    monkeypatch.setattr(sys, "argv", ["audit_pr_attribution.py"])

    assert modules.audit_pr_attribution.main() == 2

    captured = capsys.readouterr()
    assert "All contributor emails" not in captured.out
    assert "NOT checked" in captured.err


def test_attribution_entry_point_uses_the_host_git(host_git, modules, monkeypatch):
    """AC1: the audit spawns the resolved git, never a WindowsApps binary."""
    spawns: list[str] = []

    def fake_run(argv, **kwargs):
        spawns.append(argv[0])
        stdout = "base123\n" if "merge-base" in argv else "ada@example.com\n"
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert modules.audit_pr_attribution.new_emails() == ["ada@example.com"]
    assert set(spawns) == {host_git}, spawns


def test_old_updater_audit_git_raises_audit_error(denied, host_git, modules):
    """An unreadable history is an ``AuditError`` (clean exit), never a traceback."""
    module = modules.audit_old_updater_imports

    with pytest.raises(module.AuditError) as excinfo:
        module._git("rev-parse", "HEAD")

    assert not isinstance(excinfo.value, PermissionError)
    assert "could not run" in str(excinfo.value)
    _assert_spawned_host_git(denied, host_git)


def test_old_updater_audit_git_uses_the_host_git(host_git, modules, monkeypatch):
    """AC1: the history walk spawns the resolved git, not a WindowsApps binary."""
    spawns: list[str] = []

    def fake_run(argv, **kwargs):
        spawns.append(argv[0])
        return subprocess.CompletedProcess(argv, 0, b"deadbeef\n", b"")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert modules.audit_old_updater_imports._git("rev-parse", "HEAD") == (
        b"deadbeef\n"
    )
    assert set(spawns) == {host_git}, spawns


# ---------------------------------------------------------------------------
# 3. AC1 end to end: no entry point spawns a WindowsApps git
# ---------------------------------------------------------------------------


def test_checker_entry_points_use_the_host_git(host_git, modules, monkeypatch, tmp_path):
    """Every checker's real call path, MSIX first on PATH, spawns the host git."""
    spawns: list[str] = []

    def fake_run(argv, **kwargs):
        spawns.append(argv[0])
        empty = "" if kwargs.get("text") or kwargs.get("encoding") else b""
        return subprocess.CompletedProcess(argv, 0, empty, empty)

    monkeypatch.setattr(subprocess, "run", fake_run)

    modules.check_bash_shebangs.check(tmp_path)
    modules.check_no_tmp_literals._git_ignored(tmp_path)
    modules.check_profile_scope_patterns._git("status")
    modules.check_windows_footguns.get_staged_files()
    modules.contributor_audit.git("rev-parse", "HEAD")
    modules.generate_conformance_vectors._oracle_commit()
    modules.release.git("remote")
    modules.write_install_stamp._run_git("rev-parse", "HEAD", cwd=tmp_path)
    modules.audit_pr_attribution.new_emails()
    modules.audit_old_updater_imports._git("rev-parse", "HEAD")

    assert spawns, "each entry point must actually spawn git"
    assert set(spawns) == {host_git}, spawns
    assert all("windowsapps" not in exe.lower() for exe in spawns)


# ---------------------------------------------------------------------------
# 4. capture_output / stdout clashes are invisible to a PermissionError stub
# ---------------------------------------------------------------------------


def test_every_site_survives_cpython_argument_validation(
    strict_spawn, host_git, modules, tmp_path
):
    """``run_git`` adds ``capture_output=True``; a caller passing ``stdout=`` breaks.

    A stub that raises before ``subprocess.run`` validates its arguments hides
    that entirely, so this test uses the validating stub and requires the real
    call paths to return rather than raise ``ValueError``.
    """
    modules.check_bash_shebangs.check(tmp_path)
    modules.check_no_tmp_literals._git_ignored(tmp_path)
    modules.check_profile_scope_patterns._git("status")
    modules.check_windows_footguns.get_staged_files()
    modules.check_windows_footguns.get_diff_files("main")
    modules.contributor_audit.git("rev-parse", "HEAD")
    modules.generate_conformance_vectors._oracle_commit()
    modules.release.git("remote")
    modules.release.git_result("remote")
    modules.write_install_stamp._run_git("rev-parse", "HEAD", cwd=tmp_path)
    modules.audit_pr_attribution.new_emails()
    modules.audit_old_updater_imports._git("rev-parse", "HEAD")

    assert strict_spawn, "no spawn reached the stub — the assertion would prove nothing"
    assert all(argv[0] == host_git for argv in strict_spawn), strict_spawn


# ---------------------------------------------------------------------------
# 5. test-isolation guard for the bug this port fixed
# ---------------------------------------------------------------------------


def test_no_test_double_answers_for_a_real_package(modules):
    """No ``hermes_cli`` stand-in may survive with an empty ``__path__``.

    A module-scoped fixture once installed a fake ``hermes_cli`` package into
    ``sys.modules`` and never removed it. ``__path__ = []`` then answered for
    the REAL package, so a later file importing ``hermes_cli.release_channels``
    died with ``ModuleNotFoundError`` — green alone, red in a full-suite run.
    """
    for name, module in list(sys.modules.items()):
        if name != "hermes_cli" and not name.startswith("hermes_cli."):
            continue
        path = getattr(module, "__path__", None)
        if path is None:
            continue  # a plain module, not a package
        assert list(path), f"{name} is a stub package with an empty __path__"
