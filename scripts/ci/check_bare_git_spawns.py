#!/usr/bin/env python3
"""Fail when a tracked script spawns a bare ``git`` instead of the shared resolver.

WHY
---
``CreateProcess`` resolves a bare ``"git"`` through PATH. On a Hermes host PATH
starts with the MSIX install root, which a NON-packaged Python may not execute,
so the spawn dies with ``PermissionError [WinError 5]`` before git starts and a
cron read becomes a traceback instead of a failed read. ``scripts/_host_git.py``
resolves a git THIS interpreter can spawn; the 2026-12 conversion routed every
existing spawn through it.

Those conversions are pinned by per-file tests, which protect only the files
they name. This is the whole-tree gate: every tracked ``*.py`` under ``scripts/``
is parsed, and each ``"git"`` literal is classified by the AST context it sits
in, so the NEXT bare spawn fails on the PR that adds it.

CLASSES (the reason this parses instead of ``rg '"git"'``)
---------------------------------------------------------
``DIRECT_SPAWN``    ``"git"`` is argv[0] of a spawn call --
                    ``subprocess.run(["git", "status"])``, an argv built by
                    unpacking (``subprocess.run(["git", *args])``), or a shell
                    string (``subprocess.run("git status", shell=True)``,
                    ``os.system("git status")``). BLOCKING.
``INDIRECT_SPAWN``  argv[0] of a spawn is a module constant that holds the
                    literal (``GIT = "git"`` then ``subprocess.run([GIT, ...])``)
                    or a home-grown resolver's answer (``_GIT = _git_exe()``
                    then ``subprocess.run([_GIT, ...])``). A grep for the
                    literal cannot see either. BLOCKING. ``_host_git.git_executable()``
                    is allowed: it IS the sanctioned resolver.
``SEPARATE_ARG``    the literal is a bare first argument of a function that
                    (transitively) spawns: ``run("git", "merge-base", ...)`` or
                    ``run(["git", ...])``, including a wrapper reached through an
                    import. BLOCKING.
``SENTINEL``        ``GIT = "git"`` passed as a NAME (``output([GIT, ...])``) to a
                    wrapper whose body resolves it. Reported, never blocking: the
                    declaration is the audited opt-in the converted scripts use.
``ARGUMENT``        a reference that can never spawn: ``shutil.which("git")``,
                    ``_validate_artifact("git", ...)``, a dict key, a comparison.
                    Reported under ``--verbose``, never blocking.
``UNRESOLVED``      the literal is a first argument of a call this check cannot
                    tie to a definition (an external package's ``run``). It cannot
                    be proven to spawn, so it is reported and does not block.

``subprocess.TimeoutExpired(cmd=["git", ...])`` and
``subprocess.CalledProcessError(cmd=["git", ...])`` only construct exception
objects; both are excluded from every class.

NOT CAUGHT (a review still has to see these)
--------------------------------------------
* a wrapper that forwards argv[0] straight into a spawn without resolving it
  (``def run(argv): subprocess.run(argv)``): the call site's sentinel looks fine;
* argv[0] read from the environment or a subscript (``os.environ["GIT"]``);
* a shell string whose program name is a variable (``os.system(cmd)``);
* files outside ``scripts/`` (``agent/``, ``hermes_cli/``, ...), a separate
  conversion with its own lanes.

INVENTORY
---------
``git ls-files`` under ``scripts/``: an ignored worktree copy is never scanned,
and a check that cannot build its inventory (not a repo, no tracked ``*.py``,
unreadable or unparsable file) FAILS with exit 2 instead of passing on nothing.

Exit codes: 0 = clean, 1 = blocking sites, 2 = inventory/analysis error.

Usage:
    python scripts/ci/check_bare_git_spawns.py [root] [--verbose]

Wired as a blocking step in ``.github/workflows/repo-guards.yml`` and into
``scripts/check`` (the local gate and its git hooks) as ``bare-git-spawns``.
Contract tests: ``tests/ci/test_check_bare_git_spawns.py``.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.append(str(_SCRIPTS_DIR))
import _host_git

# The literal under audit. Declaring it once is what makes the SENTINEL class
# visible: this file is in its own inventory and reports itself, non-blocking.
GIT = "git"

DIRECT_SPAWN = "DIRECT_SPAWN"
INDIRECT_SPAWN = "INDIRECT_SPAWN"
SEPARATE_ARG = "SEPARATE_ARG"
SENTINEL = "SENTINEL"
ARGUMENT = "ARGUMENT"
UNRESOLVED = "UNRESOLVED"
BLOCKING = frozenset({DIRECT_SPAWN, INDIRECT_SPAWN, SEPARATE_ARG})

# Stdlib callables that start a process, by module. A call to one of these with
# the literal at argv[0] is a spawn on ANY host, so it blocks.
_SPAWN_FUNCTIONS = {
    "subprocess": {
        "run", "call", "check_call", "check_output", "Popen",
        "getoutput", "getstatusoutput",
    },
    "asyncio": {"create_subprocess_exec", "create_subprocess_shell"},
    "os": {
        "system", "popen",
        "spawnv", "spawnve", "spawnvp", "spawnvpe",
        "spawnl", "spawnle", "spawnlp", "spawnlpe",
        "execv", "execve", "execvp", "execvpe",
        "execl", "execle", "execlp", "execlpe",
    },
    "anyio": {"run_process"},
}
# Exception constructors that take a ``cmd``/argv but only build an object.
_EXCEPTION_CONSTRUCTORS = frozenset({
    ("subprocess", "TimeoutExpired"),
    ("subprocess", "CalledProcessError"),
})
# A literal first argument to one of these is a lookup, never a spawn.
_KNOWN_NON_SPAWN = frozenset({
    "which", "get", "getenv", "setdefault", "isfile", "isdir", "exists",
    "startswith", "endswith", "join", "split", "rsplit", "removeprefix",
    "removesuffix", "match", "fullmatch", "search", "format",
})
# A local callable whose name says "a path to git": using its answer as argv[0]
# is a spawn the literal grep cannot see.
_RESOLVER_NAME = re.compile(
    r"(?:^|_)(?:(?:resolve|find|locate|which)_)?git(?:_?(?:exe|executable|path|binary))?$"
)
_SNIPPET_LIMIT = 160
_ADVICE = (
    "route it through `scripts/_host_git.py` — `_host_git.run_git([...])` resolves a git "
    "this interpreter can spawn; a bare \"git\" is resolved by PATH and dies with "
    "WinError 5 under an MSIX install"
)


class _InventoryError(RuntimeError):
    """The inventory could not be built: always exit 2, never a clean 0."""


@dataclass(frozen=True)
class _Site:
    path: str
    line: int
    kind: str
    snippet: str
    detail: str = ""


@dataclass
class _Module:
    relpath: str
    name: str
    tree: ast.Module
    lines: list[str]
    imports: dict[str, tuple[str, str]] = field(default_factory=dict)
    defs: dict[str, ast.AST] = field(default_factory=dict)


def _inventory(root: Path) -> list[str]:
    """Tracked ``*.py`` paths under ``scripts/``, repo-relative and POSIX-shaped."""
    try:
        proc = _host_git.run_git(
            ("-C", str(root), "ls-files", "-z", "--", "scripts"),
            text=True, encoding="utf-8", errors="surrogateescape", check=False,
        )
    except _host_git.GitUnavailable as exc:
        raise _InventoryError(f"git could not be spawned ({exc})") from exc
    if proc.returncode != 0:
        raise _InventoryError(f"git ls-files failed in {root}: {(proc.stderr or '').strip()}")
    paths = [p for p in proc.stdout.split("\0") if p.endswith(".py")]
    if not paths:
        raise _InventoryError(f"no tracked *.py files under {root / 'scripts'} — refusing to pass")
    return paths


def _module_name(relpath: str) -> str:
    return relpath[: -len(".py")].replace("/", ".")


def _package(module_name: str) -> str:
    return module_name.rsplit(".", 1)[0] if "." in module_name else module_name


def _imports(tree: ast.Module, module_name: str) -> dict[str, tuple[str, str]]:
    """Local name -> (module, symbol). A ``""`` symbol means the module itself."""
    table: dict[str, tuple[str, str]] = {}
    package = _package(module_name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    table[alias.asname] = (alias.name, "")
                else:
                    root = alias.name.split(".")[0]
                    table[root] = (root, "")
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                keep = max(len(parts) - (node.level - 1), 0)
                base = ".".join([*parts[:keep], *([base] if base else [])])
            for alias in node.names:
                if alias.name != "*":
                    table[alias.asname or alias.name] = (base, alias.name)
    return table


def _defs(tree: ast.Module) -> dict[str, ast.AST]:
    return {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _load(root: Path, relpaths: list[str]) -> tuple[dict[str, _Module], dict[str, str], list[str]]:
    modules: dict[str, _Module] = {}
    by_stem: dict[str, str] = {}
    errors: list[str] = []
    for relpath in relpaths:
        try:
            source = (root / relpath).read_text(encoding="utf-8-sig")
            tree = ast.parse(source, filename=relpath)
        except (OSError, SyntaxError, ValueError) as exc:
            errors.append(f"{relpath}: cannot read/parse: {exc}")
            continue
        name = _module_name(relpath)
        modules[name] = _Module(relpath, name, tree, source.splitlines(),
                                _imports(tree, name), _defs(tree))
        # `scripts/foo.py` is importable as bare `foo` (every script here puts
        # scripts/ on sys.path), so `import _host_git` must resolve to it.
        if relpath.count("/") == 1:
            by_stem[Path(relpath).stem] = name
    return modules, by_stem, errors


def _dotted(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _canonical(module_ref: str, modules: dict[str, _Module], by_stem: dict[str, str]) -> str:
    if module_ref in modules:
        return module_ref
    return by_stem.get(module_ref, module_ref)


def _target(module: _Module, call: ast.Call,
            modules: dict[str, _Module], by_stem: dict[str, str]) -> tuple[str, str] | None:
    """Resolve ``call``'s callee to (module, symbol) when a definition is reachable."""
    dotted = _dotted(call.func)
    if dotted is None:
        return None
    root, _, rest = dotted.partition(".")
    hit = module.imports.get(root)
    if hit is None:
        if not rest and root in module.defs:
            return (module.name, root)
        return None
    mod, symbol = hit
    if symbol:
        return (_canonical(mod, modules, by_stem), f"{symbol}.{rest}" if rest else symbol)
    if not rest:
        return None
    return (_canonical(mod, modules, by_stem), rest)


def _is_spawn(target: tuple[str, str] | None) -> bool:
    return target is not None and target[1] in _SPAWN_FUNCTIONS.get(target[0], ())


def _is_git_resolver_call(module: _Module, call: ast.Call,
                          modules: dict[str, _Module], by_stem: dict[str, str]) -> bool:
    """A call that answers "a git this process can spawn"."""
    target = _target(module, call, modules, by_stem)
    if target is not None and target[0].endswith("_host_git") and target[1] == "git_executable":
        return False  # the sanctioned resolver: allowed as argv[0]
    name = (_dotted(call.func) or "").rsplit(".", 1)[-1]
    if _RESOLVER_NAME.fullmatch(name):
        return True
    # `shutil.which("git")` / `which("git")` inline in the argv.
    return name == "which" and bool(call.args) and _constant_git(call.args[0])


def _constant_git(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == GIT


def _git_bindings(module: _Module, modules: dict[str, _Module],
                  by_stem: dict[str, str]) -> tuple[dict[str, str], dict[str, str], set[int]]:
    """Module-level ``GIT = "git"`` sentinels and ``_GIT = resolver()`` bindings."""
    sentinels: dict[str, str] = {}
    resolvers: dict[str, str] = {}
    declared: set[int] = set()

    for node in module.tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        if value is None:
            continue
        for target_node in targets:
            if not isinstance(target_node, ast.Name):
                continue
            if _constant_git(value):
                sentinels[target_node.id] = GIT
                declared.add(id(value))
            elif isinstance(value, ast.Call) and _is_git_resolver_call(module, value, modules, by_stem):
                resolvers[target_node.id] = _dotted(value.func) or "resolver"
    return sentinels, resolvers, declared


def _spawners(modules: dict[str, _Module], by_stem: dict[str, str]) -> set[tuple[str, str]]:
    """Every repo function whose body (transitively) starts a process."""
    spawners: set[tuple[str, str]] = set()
    calls: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for module in modules.values():
        for fname, node in module.defs.items():
            callees: list[tuple[str, str]] = []
            for call in ast.walk(node):
                if not isinstance(call, ast.Call):
                    continue
                target = _target(module, call, modules, by_stem)
                if target is None:
                    continue
                if _is_spawn(target):
                    spawners.add((module.name, fname))
                else:
                    callees.append(target)
            calls[(module.name, fname)] = callees
    changed = True
    while changed:  # wrapper -> wrapper -> subprocess
        changed = False
        for key, callees in calls.items():
            if key not in spawners and any(c in spawners for c in callees):
                spawners.add(key)
                changed = True
    return spawners


def _snippet(module: _Module, node: ast.AST) -> str:
    first = getattr(node, "lineno", 0)
    last = getattr(node, "end_lineno", first) or first
    text = " ".join(" ".join(module.lines[first - 1:last]).split())
    return text if len(text) <= _SNIPPET_LIMIT else text[: _SNIPPET_LIMIT - 1] + "…"


def _first_argv(call: ast.Call) -> ast.AST | None:
    if call.args:
        return call.args[0]
    for keyword in call.keywords:
        if keyword.arg in {"cmd", "args"}:
            return keyword.value
    return None


def _is_shell_call(target: tuple[str, str] | None, call: ast.Call) -> bool:
    if target in {("os", "system"), ("os", "popen")}:
        return True
    return any(
        keyword.arg == "shell" and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for keyword in call.keywords
    )


def _literal_git_command(node: ast.AST) -> bool:
    """``"git"`` or a shell command string whose first token is ``git``."""
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return False
    words = node.value.split()
    return bool(words) and words[0] == GIT


def _classify_spawn(module: _Module, call: ast.Call, target: tuple[str, str] | None,
                    sentinels: dict[str, str], resolvers: dict[str, str],
                    modules: dict[str, _Module], by_stem: dict[str, str]) -> tuple[str, str, set[int]]:
    argv = _first_argv(call)
    if argv is None:
        return ("", "", set())
    if isinstance(argv, ast.Constant):
        if isinstance(argv.value, str) and argv.value == GIT:
            return (DIRECT_SPAWN, "argv[0] is the literal program name", {id(argv)})
        if _literal_git_command(argv) and _is_shell_call(target, call):
            return (DIRECT_SPAWN, "shell command string", {id(argv)})
        return ("", "", set())
    if not isinstance(argv, (ast.List, ast.Tuple)) or not argv.elts:
        return ("", "", set())
    first = argv.elts[0]
    if isinstance(first, ast.Starred):
        return ("", "", set())  # argv[0] is unpacked: unknowable here
    if _constant_git(first):
        return (DIRECT_SPAWN, "argv[0] is the literal program name", {id(first)})
    if isinstance(first, ast.Name):
        if sentinels.get(first.id) == GIT:
            return (INDIRECT_SPAWN, f"argv[0] is module constant {first.id} = \"git\"", set())
        if first.id in resolvers:
            return (INDIRECT_SPAWN, f"argv[0] is {first.id} = {resolvers[first.id]}()", set())
        return ("", "", set())
    if isinstance(first, ast.Call) and _is_git_resolver_call(module, first, modules, by_stem):
        return (INDIRECT_SPAWN, "argv[0] comes from a local git resolver", set())
    return ("", "", set())


def _callee_leaf(call: ast.Call) -> str:
    """The last name of a callee, even when the base is a call: ``a().get("git")`` -> ``get``."""
    node = call.func
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _classify_argument(module: _Module, call: ast.Call, target: tuple[str, str] | None,
                       spawners: set[tuple[str, str]],
                       modules: dict[str, _Module], by_stem: dict[str, str]) -> str:
    """A bare ``"git"`` first argument of a non-spawn call: which class?"""
    if target is not None and target in spawners:
        return SEPARATE_ARG
    if target is not None and target[0] in modules and target[1] in modules[target[0]].defs:
        return ARGUMENT  # a repo function proven not to spawn
    if _callee_leaf(call) in _KNOWN_NON_SPAWN:
        return ARGUMENT
    return UNRESOLVED


def _sites(module: _Module, modules: dict[str, _Module], by_stem: dict[str, str],
           spawners: set[tuple[str, str]]) -> list[_Site]:
    sentinels, resolvers, declared = _git_bindings(module, modules, by_stem)
    sites: list[_Site] = []
    consumed: set[int] = set()
    for node in ast.walk(module.tree):
        if not isinstance(node, ast.Call):
            continue
        target = _target(module, node, modules, by_stem)
        if target in _EXCEPTION_CONSTRUCTORS:
            # Only builds an exception object: excluded from every class, including
            # the ARGUMENT note a bare literal would otherwise collect.
            consumed.update(id(sub) for sub in ast.walk(node) if _constant_git(sub))
            continue
        if _is_spawn(target):
            kind, detail, used = _classify_spawn(
                module, node, target, sentinels, resolvers, modules, by_stem)
            consumed |= used
            if kind:
                sites.append(_Site(module.relpath, node.lineno, kind, _snippet(module, node), detail))
            continue
        argv = node.args[0] if node.args else None
        if argv is None:
            continue
        starts_with_git = isinstance(argv, (ast.List, ast.Tuple)) and bool(argv.elts) and (
            _constant_git(argv.elts[0])) or _literal_git_command(argv)
        if not starts_with_git:
            continue
        consumed.add(id(argv.elts[0]) if isinstance(argv, (ast.List, ast.Tuple)) else id(argv))
        kind = _classify_argument(module, node, target, spawners, modules, by_stem)
        sites.append(_Site(module.relpath, node.lineno, kind, _snippet(module, node)))
    for node in ast.walk(module.tree):
        if _constant_git(node) and id(node) not in consumed:
            kind = SENTINEL if id(node) in declared else ARGUMENT
            sites.append(_Site(module.relpath, node.lineno, kind, _snippet(module, node)))
    return sites


def _report(sites: list[_Site], files: int, verbose: bool) -> int:
    blocking = sorted((s for s in sites if s.kind in BLOCKING), key=lambda s: (s.path, s.line))
    for site in blocking:
        detail = f" ({site.detail})" if site.detail else ""
        print(f"{site.path}:{site.line}: {site.kind}: {site.snippet}")
        print(f"    {_ADVICE}{detail}")
    counts = Counter(site.kind for site in sites if site.kind not in BLOCKING)
    if verbose:
        for site in sorted((s for s in sites if s.kind not in BLOCKING), key=lambda s: (s.path, s.line)):
            print(f"{site.path}:{site.line}: {site.kind}: {site.snippet}")
    noted = ", ".join(f"{kind}={counts[kind]}" for kind in (SENTINEL, ARGUMENT, UNRESOLVED) if counts[kind])
    if noted:
        hint = "" if verbose else " (--verbose lists them)"
        print(f"non-blocking references: {noted}{hint}")
    if blocking:
        print(
            f"{len(blocking)} bare-git spawn site(s) under scripts/ ({files} files scanned).",
            file=sys.stderr,
        )
        return 1
    print(f"check_bare_git_spawns: clean — {files} scripts/*.py files, no bare-git spawns.",
          file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="check_bare_git_spawns", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("root", nargs="?", default=None,
                        help="repository root (default: the checkout this script lives in)")
    parser.add_argument("--verbose", action="store_true",
                        help="also list non-blocking references (SENTINEL, ARGUMENT, UNRESOLVED)")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else _SCRIPTS_DIR.parent
    try:
        relpaths = _inventory(root)
    except _InventoryError as exc:
        print(f"inventory error: {exc}", file=sys.stderr)
        return 2
    modules, by_stem, errors = _load(root, relpaths)
    if errors:
        for error in errors:
            print(f"inventory error: {error}", file=sys.stderr)
        print(f"{len(errors)} tracked file(s) could not be analyzed; failing rather than "
              "scanning a partial inventory", file=sys.stderr)
        return 2
    spawners = _spawners(modules, by_stem)
    sites = [site for module in modules.values() for site in _sites(module, modules, by_stem, spawners)]
    return _report(sites, len(modules), args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
