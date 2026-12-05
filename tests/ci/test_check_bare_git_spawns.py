"""``scripts/ci/check_bare_git_spawns.py`` against real git fixture repos.

The gate exists so a NEW bare-``git`` spawn fails on the PR that adds it. These
tests drive the real CLI (subprocess) over a fresh tracked repo per test, so each
class is pinned on both sides of the contract: the offending shape is RED with
``file:line`` and the resolver advice, and the resolved twin of the same file is
GREEN (a red that the fixture, not the checker, produced would fail the twin).

Fixture files are written under ``scripts/`` because the inventory is
``git ls-files`` over that directory: an untracked worktree copy is never scanned,
and a repo the guard cannot inventory must FAIL rather than scan nothing.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "check_bare_git_spawns.py"
_ADVICE = "route it through `scripts/_host_git.py`"

# Fixture setup spawns the resolver's git, not a bare `"git"`: on this host PATH
# leads with the MSIX install root, where a non-packaged Python may not execute
# anything (the very failure the guard under test exists to prevent).
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import _host_git

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


def _env() -> dict[str, str]:
    """The caller's env minus anything that points git at another repo."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    return env


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [_host_git.git_executable(), *args], cwd=repo, env={**_env(), **_GIT_ENV}, check=True,
        capture_output=True, timeout=120,
    )


def _repo(tmp_path: Path, files: Mapping[str, str], *, track: bool = True) -> Path:
    _git(tmp_path, "init", "-q")
    for relpath, text in files.items():
        path = tmp_path / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    if track:
        _git(tmp_path, "add", "-A")
    return tmp_path


def _check(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(root), *args], cwd=REPO_ROOT, env=_env(),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        stdin=subprocess.DEVNULL, timeout=300, check=False,
    )


def _lines(proc: subprocess.CompletedProcess) -> list[str]:
    return [line for line in proc.stdout.splitlines() if line.strip()]


# ── DIRECT_SPAWN ─────────────────────────────────────────────────────────────────


def test_direct_spawn_is_red_with_file_line_and_the_resolver_advice(tmp_path):
    offending = (
        "import subprocess\n\n\ndef read():\n"
        '    return subprocess.run(["git", "status"], check=False)\n'
    )
    proc = _check(_repo(tmp_path, {"scripts/app.py": offending}))
    assert proc.returncode == 1
    assert any(line.startswith("scripts/app.py:5: DIRECT_SPAWN:") for line in _lines(proc)), proc.stdout
    assert _ADVICE in proc.stdout


def test_the_resolved_twin_of_the_same_file_is_green(tmp_path):
    resolved = (
        "import _host_git\n\n\ndef read():\n"
        '    return _host_git.run_git(("status",), check=False)\n'
    )
    proc = _check(_repo(tmp_path, {"scripts/app.py": resolved}))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "clean" in proc.stderr


def test_argv_built_by_unpacking_is_still_a_direct_spawn(tmp_path):
    offending = (
        "import subprocess\n\n\ndef read(args):\n"
        '    return subprocess.run(["git", *args], check=False)\n'
    )
    proc = _check(_repo(tmp_path, {"scripts/app.py": offending}))
    assert proc.returncode == 1
    assert "scripts/app.py:5: DIRECT_SPAWN:" in proc.stdout


def test_a_shell_command_string_is_a_direct_spawn(tmp_path):
    proc = _check(_repo(tmp_path, {
        "scripts/a.py": 'import os\n\n\ndef f():\n    return os.system("git rev-parse HEAD")\n',
        "scripts/b.py": 'import subprocess\n\n\ndef f():\n'
                        '    return subprocess.run("git status", shell=True, check=False)\n',
    }))
    assert proc.returncode == 1
    assert "scripts/a.py:5: DIRECT_SPAWN:" in proc.stdout
    assert "scripts/b.py:5: DIRECT_SPAWN:" in proc.stdout


def test_a_constant_command_string_without_a_shell_is_not_flagged(tmp_path):
    """``subprocess.run("git status")`` without ``shell=True`` is not a spawn string we can see."""
    proc = _check(_repo(tmp_path, {
        "scripts/a.py": 'import subprocess\n\n\ndef f():\n    return subprocess.run("git status", check=False)\n',
    }))
    assert proc.returncode == 0, proc.stdout


# ── SEPARATE_ARG ────────────────────────────────────────────────────────────────


def test_a_bare_positional_to_a_local_wrapper_is_red(tmp_path):
    offending = (
        "import subprocess\n\n\n"
        "def run(program, *args):\n"
        "    return subprocess.run([program, *args], check=False)\n\n\n"
        'run("git", "merge-base", "a", "b")\n'
    )
    proc = _check(_repo(tmp_path, {"scripts/app.py": offending}))
    assert proc.returncode == 1
    assert any(line.startswith("scripts/app.py:8: SEPARATE_ARG:") for line in _lines(proc)), proc.stdout
    assert _ADVICE in proc.stdout


def test_a_wrapper_reached_through_an_import_is_red(tmp_path):
    proc = _check(_repo(tmp_path, {
        "scripts/_runner.py": (
            "import subprocess\n\n\n"
            "def run(program, *args):\n"
            "    return subprocess.run([program, *args], check=False)\n"
        ),
        "scripts/app.py": 'from _runner import run\n\n\nrun("git", "status")\n',
    }))
    assert proc.returncode == 1
    assert any("scripts/app.py:4: SEPARATE_ARG:" in line for line in _lines(proc)), proc.stdout


def test_a_wrapper_chain_is_still_a_separate_arg(tmp_path):
    offending = (
        "import subprocess\n\n\n"
        "def run(program, *args):\n"
        "    return subprocess.run([program, *args], check=False)\n\n\n"
        "def outer(*args):\n"
        "    return run(*args)\n\n\n"
        'outer("git")\n'
    )
    proc = _check(_repo(tmp_path, {"scripts/app.py": offending}))
    assert proc.returncode == 1
    assert any("scripts/app.py:12: SEPARATE_ARG:" in line for line in _lines(proc)), proc.stdout


def test_a_non_spawning_function_taking_git_is_only_an_argument(tmp_path):
    """Proven not to spawn: reported, never blocking (the fixture's green side)."""
    proc = _check(_repo(tmp_path, {
        "scripts/app.py": (
            "def _validate_artifact(program, entry):\n"
            "    return program in entry\n\n\n"
            'def check(entry):\n    return _validate_artifact("git", entry)\n'
        ),
    }), "--verbose")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any("scripts/app.py:6: ARGUMENT:" in line for line in _lines(proc)), proc.stdout


# ── INDIRECT_SPAWN ──────────────────────────────────────────────────────────────


def test_a_sentinel_passed_into_a_real_spawn_is_red(tmp_path):
    offending = (
        "import subprocess\n\nGIT = \"git\"\n\n\ndef read():\n"
        '    return subprocess.run([GIT, "status"], check=False)\n'
    )
    proc = _check(_repo(tmp_path, {"scripts/app.py": offending}))
    assert proc.returncode == 1
    assert any("scripts/app.py:7: INDIRECT_SPAWN:" in line for line in _lines(proc)), proc.stdout


def test_a_home_grown_resolver_in_argv_is_red(tmp_path):
    """The shape a literal grep cannot see: ``_GIT = _git_exe()`` then spawn ``_GIT``."""
    offending = (
        "import shutil\nimport subprocess\n\n\n"
        "def _git_exe():\n"
        '    return shutil.which("git") or "git"\n\n\n'
        "_GIT = _git_exe()\n\n\n"
        "def read():\n"
        '    return subprocess.run([_GIT, "rev-parse", "HEAD"], check=False)\n'
    )
    proc = _check(_repo(tmp_path, {"scripts/app.py": offending}))
    assert proc.returncode == 1
    assert any("scripts/app.py:13: INDIRECT_SPAWN:" in line for line in _lines(proc)), proc.stdout


def test_the_sanctioned_resolver_in_argv_is_allowed(tmp_path):
    proc = _check(_repo(tmp_path, {
        "scripts/app.py": (
            "import subprocess\n\nimport _host_git\n\n\n"
            "def version():\n"
            "    return subprocess.run([_host_git.git_executable(), \"--version\"], check=False)\n"
        ),
    }))
    assert proc.returncode == 0, proc.stdout


# ── SENTINEL / ARGUMENT / exclusion ─────────────────────────────────────────────


def test_a_sentinel_constant_is_reported_but_never_blocks(tmp_path):
    proc = _check(_repo(tmp_path, {
        "scripts/app.py": (
            "GIT = \"git\"\n\n\ndef output(argv):\n    return argv\n\n\n"
            'output([GIT, "rev-parse", "HEAD"])\n'
        ),
    }), "--verbose")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any("scripts/app.py:1: SENTINEL:" in line for line in _lines(proc)), proc.stdout


def test_lookup_references_are_arguments_not_spawns(tmp_path):
    proc = _check(_repo(tmp_path, {
        "scripts/app.py": (
            "import shutil\n\n\ndef where():\n"
            '    return shutil.which("git")\n\n\n'
            'KIND = {"install_method": "git"}\n'
        ),
    }), "--verbose")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ARGUMENT" in proc.stdout
    assert "SEPARATE_ARG" not in proc.stdout


def test_exception_constructors_are_excluded_entirely(tmp_path):
    """``TimeoutExpired(cmd=[...])`` and ``CalledProcessError(cmd=[...])`` build objects."""
    proc = _check(_repo(tmp_path, {
        "scripts/app.py": (
            "import subprocess\n\n\ndef boom():\n"
            '    return subprocess.TimeoutExpired(cmd=["git", "status"], timeout=1)\n\n\n'
            "def boom2():\n"
            '    return subprocess.CalledProcessError(returncode=1, cmd=["git", "status"])\n'
        ),
    }), "--verbose")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ARGUMENT" not in proc.stdout


# ── inventory: tracked only, fail closed ────────────────────────────────────────


def test_untracked_files_are_not_scanned(tmp_path):
    repo = _repo(tmp_path, {"scripts/clean.py": "x = 1\n"}, track=False)
    (repo / "scripts" / "clean.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "scripts/clean.py")
    (repo / "scripts" / "stray.py").write_text(
        'import subprocess\n\n\nsubprocess.run(["git", "status"])\n', encoding="utf-8")
    proc = _check(repo)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_a_directory_that_is_not_a_repo_fails_closed(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "app.py").write_text("x = 1\n", encoding="utf-8")
    proc = _check(tmp_path)
    assert proc.returncode == 2
    assert "inventory error" in proc.stderr


def test_a_repo_with_no_tracked_scripts_fails_closed(tmp_path):
    repo = _repo(tmp_path, {"README.md": "# nothing to scan\n"})
    proc = _check(repo)
    assert proc.returncode == 2
    assert "refusing to pass" in proc.stderr


def test_an_unparsable_tracked_file_fails_closed(tmp_path):
    proc = _check(_repo(tmp_path, {
        "scripts/app.py": "x = 1\n",
        "scripts/broken.py": "def (:\n",
    }))
    assert proc.returncode == 2
    assert "scripts/broken.py" in proc.stderr


# ── the acceptance the card asks for ────────────────────────────────────────────


def test_this_checkout_has_no_ungated_bare_git_spawn():
    proc = _check(REPO_ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "no bare-git spawns" in proc.stderr


def test_the_gate_is_registered_in_hosted_ci_and_the_local_gate():
    """Enforced without a human remembering: repo-guards runs it, scripts/check runs it."""
    from ruamel.yaml import YAML

    workflow = YAML(typ="base").load(
        (REPO_ROOT / ".github/workflows/repo-guards.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["guards"]["steps"]
    runs = [str(step.get("run", "")) for step in steps]
    assert any("scripts/ci/check_bare_git_spawns.py" in run for run in runs), runs
    runner = (REPO_ROOT / "scripts" / "check").read_text(encoding="utf-8")
    assert '"bare-git-spawns": ["scripts/ci/check_bare_git_spawns.py"]' in runner
