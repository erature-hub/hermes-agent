"""Every git spawn in ``scripts/{ci,bundles,releases}`` fails closed, hermetically.

THE DEFECT THESE PIN
--------------------
A bare ``"git"`` is resolved by ``CreateProcess`` through PATH, and on an MSIX
install PATH leads with ``C:\\Program Files\\WindowsApps\\…\\ucrt64\\bin``, which
a NON-packaged Python may not execute::

    subprocess.run(["git", "--version"])  -> PermissionError [WinError 5]

Unguarded, a cron job or CI guard dies with a traceback, and — worse — several
of these helpers answer "empty" on a failed read, which reads as *nothing to
do*: an empty sha, an empty diff, an empty offender list, an empty tag list.

THE RULE UNDER TEST (one test per helper)
-----------------------------------------
* ``subprocess.run`` raising ``PermissionError(13)`` never escapes any helper:
  it becomes that helper's documented "could not tell" type or value, and
  never a clean/empty verdict;
* the process that WOULD have been spawned is the resolved host git — never a
  path under ``WindowsApps``;
* ``_host_git.run_git`` warns once per process, so exactly one ``WARNING:``
  line reaches stderr per isolated scenario (a second ``warn_once`` at the
  call site would make two and fail this).

Nothing here touches the network, a real repository, or the live install: the
"spawn" is always a stub, and PATH is a tmp tree.
"""

from __future__ import annotations

import importlib
import json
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
def _fresh_resolver():
    """The resolver memoises on (os.name, PATH) and warn_once on the process."""
    _host_git.reset_caches()
    yield
    _host_git.reset_caches()


@pytest.fixture
def host_git(monkeypatch, tmp_path) -> str:
    """PATH with the MSIX bin FIRST and a real-looking host Git second."""
    name = "git.exe" if _host_git.os.name == "nt" else "git"
    msix = tmp_path.joinpath(*MSIX_LEAF)
    msix.mkdir(parents=True)
    (msix / name).write_text("", encoding="utf-8")
    host = tmp_path / "Program Files" / "Git" / "cmd"
    host.mkdir(parents=True)
    (host / name).write_text("", encoding="utf-8")
    monkeypatch.setenv("PATH", _host_git.os.pathsep.join([str(msix), str(host)]))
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
    """A stub that enforces CPython's own argument checks, then succeeds with no output.

    `_host_git.run_git` defaults `capture_output=True`, which `subprocess.run`
    rejects beside an explicit `stdout=`/`stderr=`. A stub that only raises
    PermissionError hides that; this one mirrors the real validation so a
    mis-wired call fails here instead of in production.
    """
    seen: list[list[str]] = []

    def fake(argv, **kwargs):
        if kwargs.get("capture_output") and (
                kwargs.get("stdout") is not None or kwargs.get("stderr") is not None):
            raise ValueError("stdout/stderr and capture_output are mutually exclusive")
        seen.append(list(argv))
        # Honour the caller's text mode, as `subprocess.run` does.
        empty = "" if kwargs.get("text") or kwargs.get("encoding") else b""
        return subprocess.CompletedProcess(argv, 0, empty, empty)

    monkeypatch.setattr(subprocess, "run", fake)
    return seen


def _module(name: str):
    return importlib.import_module(name)


def _assert_one_warning(recorded) -> None:
    lines = [ln for ln in recorded.err.splitlines() if ln.startswith("WARNING:")]
    assert len(lines) == 1, f"one warning per process, got {lines}"


def _assert_spawned_host_git(seen: list[list[str]], host_git: str) -> None:
    assert seen, "the helper never reached a spawn — the assertion would prove nothing"
    assert seen[0][0] == host_git, seen[0]
    assert "windowsapps" not in seen[0][0].lower(), seen[0]


# ---------------------------------------------------------------------------
# bundles/
# ---------------------------------------------------------------------------


def test_desktop_prepare_git_raises_runtime_error(denied, host_git, capsys, tmp_path):
    mod = _module("scripts.bundles.desktop_prepare")

    with pytest.raises(_host_git.GitUnavailable) as excinfo:
        mod.git(tmp_path, "rev-parse", "HEAD")

    assert isinstance(excinfo.value, RuntimeError), "callers treat RuntimeError as 'read failed'"
    assert not isinstance(excinfo.value, PermissionError)
    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(capsys.readouterr())


def test_payload_snapshot_raises_runtime_error(denied, host_git, capsys, tmp_path):
    mod = _module("scripts.bundles.payload")
    repo = tmp_path / "repo"
    repo.mkdir()
    destination = tmp_path / "out"

    with pytest.raises(_host_git.GitUnavailable) as excinfo:
        mod.snapshot(repo, "HEAD", destination)

    assert isinstance(excinfo.value, RuntimeError)
    assert not destination.exists(), "a failed archive must not leave a payload root behind"
    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(capsys.readouterr())


def test_native_revision_raises_runtime_error(denied, host_git, capsys, tmp_path):
    mod = _module("scripts.bundles.native")

    with pytest.raises(RuntimeError) as excinfo:
        mod._revision_at(tmp_path, "v1.0.0")

    assert "could not be spawned" in str(excinfo.value)
    assert not isinstance(excinfo.value, PermissionError)
    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(capsys.readouterr())


# ---------------------------------------------------------------------------
# ci/ — value-returning helpers, each with its documented fail-closed outcome
# ---------------------------------------------------------------------------


def test_check_lazy_deps_inventory_error_exits_2(denied, host_git, capsys, tmp_path):
    mod = _module("scripts.ci.check_lazy_deps_imports")

    with pytest.raises(SystemExit) as excinfo:
        mod._tracked_python_files(tmp_path)

    assert excinfo.value.code == 2, "an unreadable inventory is exit 2, never an empty pass"
    assert "inventory failed" in capsys.readouterr().err
    _assert_spawned_host_git(denied, host_git)


def test_check_public_surface_refuses_a_clean_diff(denied, host_git, capsys):
    mod = _module("scripts.ci.check_public_surface")

    assert mod.main(["--base", "origin/main", "--head", "HEAD"]) == 2
    assert "refusing to report a clean diff" in capsys.readouterr().err
    _assert_spawned_host_git(denied, host_git)


def test_check_public_surface_show_never_reads_as_absent(denied, host_git):
    mod = _module("scripts.ci.check_public_surface")

    with pytest.raises(mod.SurfaceUnavailable):
        mod._show("origin/main", "agent/prompt_builder.py")

    _assert_spawned_host_git(denied, host_git)


def test_lockfile_diff_writes_no_report_and_exits_2(
        denied, host_git, capsys, tmp_path, monkeypatch):
    mod = _module("scripts.ci.lockfile_diff")
    out = tmp_path / "diff.md"
    monkeypatch.setattr(sys, "argv", ["lockfile_diff.py", "--base", "A", "--head", "B",
                                      "--output", str(out)])

    assert mod.main() == 2
    assert not out.exists(), "an empty report means 'no version changes' to the caller"
    assert "no report written" in capsys.readouterr().err
    _assert_spawned_host_git(denied, host_git)


def test_check_agents_md_size_reports_unknown_inventory(denied, host_git, capsys, tmp_path):
    mod = _module("scripts.ci.check_agents_md_size")
    repo = tmp_path / "repo"
    (repo / "agent").mkdir(parents=True)
    (repo / "agent" / "subdirectory_hints.py").write_text(
        "_MAX_HINT_CHARS = 4000\n", encoding="utf-8")

    assert mod.main(repo) == 2
    assert "git could not be spawned" in capsys.readouterr().err
    _assert_spawned_host_git(denied, host_git)


def test_check_blob_size_git_error(denied, host_git, tmp_path):
    mod = _module("scripts.ci.check_blob_size")

    with pytest.raises(mod.GitError):
        mod._git(tmp_path, "status")

    _assert_spawned_host_git(denied, host_git)


def test_check_blob_size_sizes_git_error(denied, host_git, tmp_path):
    mod = _module("scripts.ci.check_blob_size")

    with pytest.raises(mod.GitError):
        mod._sizes(tmp_path, ["0" * 40])

    _assert_spawned_host_git(denied, host_git)


def test_check_common_ancestor_reports_unknown_ancestry(denied, host_git, capsys):
    mod = _module("scripts.ci.check_common_ancestor")

    assert mod.main() == 2
    assert "ancestry is unknown" in capsys.readouterr().out
    _assert_spawned_host_git(denied, host_git)


def test_check_contributor_emails_reports_unknown_attribution(denied, host_git, capsys, monkeypatch):
    mod = _module("scripts.ci.check_contributor_emails")
    monkeypatch.chdir(Path(__file__).resolve().parents[2])

    assert mod.main() == 2
    assert "attribution is unknown" in capsys.readouterr().out
    _assert_spawned_host_git(denied, host_git)


def test_check_infographic_images_reports_unknown_listing(denied, host_git, capsys):
    mod = _module("scripts.ci.check_infographic_images")

    assert mod.main() == 2
    assert "tracked images are unknown" in capsys.readouterr().out
    _assert_spawned_host_git(denied, host_git)


def test_pr_diff_report_merge_base_raises(denied, host_git, monkeypatch):
    mod = _module("scripts.ci.pr_diff_report")
    monkeypatch.setenv("BASE_REF", "main")

    with pytest.raises(_host_git.GitUnavailable):
        mod.merge_base()

    _assert_spawned_host_git(denied, host_git)


def test_pr_diff_report_base_probe_never_reads_as_absent(denied, host_git, tmp_path):
    mod = _module("scripts.ci.pr_diff_report")

    with pytest.raises(_host_git.GitUnavailable):
        mod.extract_base_snapshot("0" * 40, tmp_path / "base")

    _assert_spawned_host_git(denied, host_git)


def test_scan_supply_chain_never_passes_an_unscanned_diff(denied, host_git, capsys, monkeypatch):
    mod = _module("scripts.ci.scan_supply_chain")
    monkeypatch.setenv("_HERMES_PR_BASE_SHA", "a" * 40)
    monkeypatch.setenv("_HERMES_PR_HEAD_SHA", "b" * 40)

    assert mod.main(["patterns"]) == 3
    assert "unscanned" in capsys.readouterr().out
    _assert_spawned_host_git(denied, host_git)


def test_catalog_changed_entries_reports_unknown_entries(denied, host_git, capsys, monkeypatch):
    mod = _module("scripts.ci.catalog_changed_entries")
    monkeypatch.setattr(sys, "argv", ["catalog_changed_entries.py"])

    assert mod.main() == 3
    assert "unknown" in capsys.readouterr().out
    _assert_spawned_host_git(denied, host_git)


def test_catalog_validate_pinned_entries_keeps_the_127_sentinel(denied, host_git):
    """A missing git is the shell's 127, which every caller already refuses."""
    mod = _module("scripts.ci.catalog_validate_pinned_entries")

    result = mod._run([mod.GIT, "clone", "repo", "dir"], timeout=60)

    assert result.returncode == 127
    _assert_spawned_host_git(denied, host_git)


def test_catalog_changed_entries_wires_streams_compatibly(strict_spawn, host_git, monkeypatch):
    """An explicit stdout must not collide with run_git's capture_output default."""
    mod = _module("scripts.ci.catalog_changed_entries")
    monkeypatch.setattr(sys, "argv", ["catalog_changed_entries.py"])
    monkeypatch.setenv("GITHUB_OUTPUT", str(Path(host_git).parent / "out.txt"))

    assert mod.main() == 0
    assert strict_spawn, "the helper never reached a spawn"
    assert strict_spawn[0][0] == host_git


def test_pr_diff_report_base_probe_wires_streams_compatibly(strict_spawn, host_git, tmp_path):
    """The `cat-file -e` probe passes stderr; capture_output must not be implied."""
    mod = _module("scripts.ci.pr_diff_report")

    mod.extract_base_snapshot("0" * 40, tmp_path / "base")

    assert strict_spawn, "the probe never reached a spawn"
    assert strict_spawn[0][0] == host_git


# ---------------------------------------------------------------------------
# releases/
# ---------------------------------------------------------------------------


def test_distance_raises_instead_of_inventing_a_version(denied, host_git, tmp_path):
    mod = _module("scripts.releases.distance")

    with pytest.raises(_host_git.GitUnavailable):
        mod.dev_version(tmp_path)

    _assert_spawned_host_git(denied, host_git)


def test_distance_cli_exits_2(denied, host_git, capsys, monkeypatch, tmp_path):
    mod = _module("scripts.releases.distance")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["distance.py"])

    with pytest.raises(SystemExit) as excinfo:
        runpy_main(mod)

    assert excinfo.value.code == 2
    assert "dev version is unknown" in capsys.readouterr().err


def test_pick_tags_raises_and_cli_exits_2(denied, host_git, capsys, monkeypatch, tmp_path):
    mod = _module("scripts.releases.pick_tags")

    with pytest.raises(_host_git.GitUnavailable):
        mod.pick_tags(tmp_path, 1)

    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(capsys.readouterr())

    monkeypatch.setattr(sys, "argv", ["pick_tags.py", "--repo", str(tmp_path), "--count", "1"])
    with pytest.raises(SystemExit) as excinfo:
        mod.main()
    assert excinfo.value.code == 2
    assert "no baselines were sampled" in capsys.readouterr().err


def test_stable_output_routes_git_and_raises(denied, host_git, capsys):
    mod = _module("scripts.releases.stable")

    with pytest.raises(_host_git.GitUnavailable):
        mod.output([mod.GIT, "rev-parse", "HEAD"])

    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(capsys.readouterr())


def test_stable_output_still_runs_non_git_commands(monkeypatch):
    """The argv seam is shared with `gh`: routing must not swallow other programs."""
    mod = _module("scripts.releases.stable")
    seen: list[list[str]] = []

    def fake(argv, **kwargs):
        seen.append(list(argv))
        return "ok\n"

    monkeypatch.setattr(subprocess, "check_output", fake)

    assert mod.output(["gh", "api", "repos/x"]) == "ok"
    assert seen == [["gh", "api", "repos/x"]]


def test_sequencer_tag_message_raises(denied, host_git, capsys):
    mod = _module("scripts.releases.sequencer")

    with pytest.raises(_host_git.GitUnavailable):
        mod._tag_message("v1.0.0", "0" * 40)

    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(capsys.readouterr())


def test_commit_build_output_routes_git_and_raises(denied, host_git, capsys, tmp_path):
    mod = _module("scripts.releases.commit_build")

    with pytest.raises(_host_git.GitUnavailable):
        mod.output([mod.GIT, "rev-parse", "HEAD"], tmp_path)

    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(capsys.readouterr())


def test_commit_build_cli_refuses_without_git(denied, host_git, capsys, monkeypatch):
    """main() turns an unspawnable git into one clean refusal, not a traceback."""
    mod = _module("scripts.releases.commit_build")
    monkeypatch.setattr(sys, "argv", ["commit_build.py", "admit"])

    def unavailable(_env):
        raise _host_git.GitUnavailable("could not run `git` (PermissionError: denied)")

    monkeypatch.setattr(mod, "admit", unavailable)

    with pytest.raises(SystemExit) as excinfo:
        mod.main()

    assert "git could not be spawned" in str(excinfo.value)


def test_channel_releases_refuses_a_protected_head(denied, host_git, capsys, monkeypatch):
    mod = _module("scripts.releases.channel_releases")
    # `gh` answers the default branch; only git is the spawn under test.
    monkeypatch.setattr(subprocess, "check_output", lambda argv, **kwargs: "main\n")
    env = {
        "GITHUB_ACTIONS": "true",
        "GITHUB_REPOSITORY": "erature-hub/hermes-agent",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_WORKFLOW_REF": ("erature-hub/hermes-agent/.github/workflows/"
                                "desktop-bundled-release.yml@refs/heads/main"),
        "RELEASE_TAG": "v1.2.3+canary.20260101T000000Z",
        "RELEASE_COMMIT": "a" * 40,
        "RELEASE_TAG_OBJECT": "b" * 40,
        "RELEASE_NEEDS": json.dumps(
            {name: {"result": "success"} for name in mod.CANARY_NEEDS}),
    }

    with pytest.raises(mod.ChannelError):
        mod.admit_transaction("canary-release", env)

    _assert_spawned_host_git(denied, host_git)


def test_entrypoint_git_refuses_and_cli_exits(denied, host_git, capsys, tmp_path):
    mod = _module("scripts.releases.entrypoint")

    with pytest.raises(mod.ReleaseRefused) as excinfo:
        mod._git(tmp_path, "rev-parse", "HEAD")

    assert "release state is unknown" in str(excinfo.value)
    assert not isinstance(excinfo.value, PermissionError)
    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(capsys.readouterr())


def test_entrypoint_ancestry_refuses_rather_than_guessing(denied, host_git, tmp_path):
    mod = _module("scripts.releases.entrypoint")

    with pytest.raises(mod.ReleaseRefused) as excinfo:
        mod._require_ancestry(tmp_path, "a" * 40, "b" * 40)

    assert "cannot verify ancestry" in str(excinfo.value)
    _assert_spawned_host_git(denied, host_git)


def test_entrypoint_changelog_refuses_rather_than_dropping_the_base(denied, host_git, tmp_path):
    mod = _module("scripts.releases.entrypoint")

    with pytest.raises(mod.ReleaseRefused) as excinfo:
        mod._changelog(tmp_path, "erature-hub/hermes-agent", commit="a" * 40, tag="v1.0.0",
                       version="1.0.0", published=("0.1.0", None), no_changelog=False)

    assert "receipt tag" in str(excinfo.value)
    _assert_spawned_host_git(denied, host_git)


def test_store_cli_run_raises_store_error(denied, host_git, capsys):
    mod = _module("scripts.releases.store")

    with pytest.raises(mod.StoreError) as excinfo:
        mod._cli_run([mod.GIT, "ls-remote", "--tags", "origin"])

    assert "could not be spawned" in str(excinfo.value)
    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(capsys.readouterr())


def runpy_main(module):
    """Run a module's ``__main__`` block the way ``python module.py`` would."""
    import runpy

    return runpy.run_path(str(Path(module.__file__)), run_name="__main__")


# ---------------------------------------------------------------------------
# code_health/ — a package whose gitio.git() is the single spawn seam
# ---------------------------------------------------------------------------


def test_code_health_git_raises_git_unavailable(denied, host_git, capsys, tmp_path):
    mod = _module("scripts.code_health.gitio")

    with pytest.raises(_host_git.GitUnavailable) as excinfo:
        mod.git(tmp_path, "rev-parse", "HEAD")

    assert isinstance(excinfo.value, RuntimeError), "cli.main turns RuntimeError into exit 2"
    assert not isinstance(excinfo.value, PermissionError)
    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(capsys.readouterr())


def test_code_health_read_file_never_reads_as_absent(denied, host_git, tmp_path):
    """A denied `git show` must not answer "no file at that rev"."""
    mod = _module("scripts.code_health.gitio")

    with pytest.raises(_host_git.GitUnavailable) as excinfo:
        mod.read_file(tmp_path, "a" * 40, "agent/prompt_builder.py")

    assert isinstance(excinfo.value, RuntimeError)
    assert not isinstance(excinfo.value, PermissionError)
    _assert_spawned_host_git(denied, host_git)


def test_code_health_read_file_still_answers_none_when_git_says_no(monkeypatch, tmp_path):
    """The other half of the distinction: a real "not in that tree" stays None."""
    mod = _module("scripts.code_health.gitio")
    seen: list[list[str]] = []

    def missing(argv, **kwargs):
        seen.append(list(argv))
        return subprocess.CompletedProcess(argv, 128, b"", b"fatal: path does not exist")

    monkeypatch.setattr(subprocess, "run", missing)

    assert mod.read_file(tmp_path, "a" * 40, "gone.py") is None
    assert seen, "the helper never reached a spawn"


# ---------------------------------------------------------------------------
# scripts/ top level — outside the ci/bundles/releases three-pack
# ---------------------------------------------------------------------------


def test_scan_plugin_payloads_never_widens_the_scan(denied, host_git, capsys, tmp_path):
    """A denied `ls-files` must not swap the population the verdict is computed from.

    Pre-fix this fell through to ``sorted(plugin_dir.rglob("*"))`` and reported a
    CLEAN verdict for a directory it never measured — the plugin bytecode gate
    then blesses a set of files nobody read.
    """
    mod = _module("scripts.scan_plugin_payloads")

    with pytest.raises(mod.ScanUnavailable) as excinfo:
        mod._shipped_files(tmp_path)

    assert isinstance(excinfo.value, RuntimeError)
    assert not isinstance(excinfo.value, PermissionError)

    assert mod.main(["scan_plugin_payloads.py", str(tmp_path)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "", "no findings on stdout: there was no scan to report"
    assert "cannot list the tracked files" in captured.err
    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(captured)


def test_scan_plugin_payloads_still_scans_an_untracked_directory(monkeypatch, tmp_path):
    """`git said no such repo` keeps the documented every-file fallback."""
    mod = _module("scripts.scan_plugin_payloads")
    (tmp_path / "thing.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(
        subprocess, "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv, 128, b"", b"fatal: not a git repository"))

    assert mod._shipped_files(tmp_path) == [tmp_path / "thing.py"]


def test_check_detached_spawns_reports_unknown_inventory(denied, host_git, capsys, tmp_path):
    """An unreadable inventory is exit 2, never "no detached spawns"."""
    mod = _module("scripts.check_detached_spawns")

    with pytest.raises(RuntimeError) as excinfo:
        mod._tracked_files(tmp_path)

    assert "cannot list the tracked files" in str(excinfo.value)
    assert not isinstance(excinfo.value, PermissionError)
    assert mod.main([]) == 2
    captured = capsys.readouterr()
    assert "cannot list the tracked files" in captured.err
    _assert_spawned_host_git(denied, host_git)
    _assert_one_warning(captured)
