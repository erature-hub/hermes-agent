"""Per-board card-contract validation for Kanban intake exits (pure stdlib).

Boards opt in via ``board.json`` key ``"card_contract"``:

* absent / ``None`` / ``False`` -- no contract (existing behaviour unchanged)
* ``"typed-card/v1"`` -- built-in Ossana typed-card contract (R1-R3 blocking,
  A1-A3 advisory)
* ``{"version": "typed-card/v1", "strict": true}`` -- A1-A3 blocking too
* ``{"version": "typed-card/v1", "required": ["R1", "R2"]}`` -- rule subset
* ``{"version": "<custom>", "required_sections": ["acceptance", "verify"]}``
  -- board-declared required section headings (non-empty)

Malformed or unknown specs fail closed with ``error="contract_invalid"`` instead
of silently disabling the gate.

This module is stdlib-only and never imports ``kanban_db``, so every writer
(``promote_task``, ``recompute_ready``, ``create_task``, ``unblock_task``,
``reopen_review_task``, ``import_board``, dashboard ``_set_status_direct``) can
import it at module scope with no cycle.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

CONTRACT_VERSION = "typed-card/v1"

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "origin": ("origin", "context", "background", "provenance"),
    "task": ("task", "scope", "deliverable", "objective", "what"),
    "acceptance": (
        "acceptance",
        "acceptance criteria",
        "acceptance criteria (all must hold)",
        "done when",
        "definition of done",
        "success criteria",
    ),
    "verify": (
        "verify",
        "verify method",
        "verification",
        "verification steps",
        "how to verify",
        "proof",
        "test plan",
        "checks",
    ),
    "blast": (
        "blast radius",
        "blast radius / constraints",
        "constraints",
        "impact",
        "impact & constraints",
        "scope & constraints",
        "safety",
    ),
}

RULES: dict[str, tuple[str, str, str]] = {
    "R1": ("acceptance", "blocking", "falsifiable acceptance criteria (>=2, each checkable)"),
    "R2": ("verify", "blocking", "explicit verify method (command or named concrete check)"),
    "R3": ("blast", "blocking", "blast-radius / constraints note with substance"),
    "A1": ("origin", "advisory", "origin / context with a provenance anchor"),
    "A2": ("task", "advisory", "explicit TASK statement"),
    "A3": ("", "advisory", "merge-authority clause (Paul retains merge authority)"),
}

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_ITEM_RE = re.compile(r"^(\s*)(?:\d+[.)]|[-*+])\s+(\S.*)$")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")

_COMMAND_VERBS = (
    "cargo", "pnpm", "npm", "npx", "python", "python3", "pytest", "uv", "git",
    "gh", "curl", "hermes", "docker", "jq", "grep", "rg", "node", "bash", "sh",
    "make", "just", "pwsh", "powershell", "sqlite3", "sha256sum", "openssl",
    "pnpm-lock", "vitest", "tsc", "eslint", "ruff", "mypy", "bandit",
)
_COMMAND_ALT = "|".join(re.escape(v) for v in _COMMAND_VERBS)
_COMMAND_RE = re.compile(rf"^\s*(?:\$\s*)?(?:{_COMMAND_ALT})(?:\s|$|\.)")
_COMMAND_INLINE_RE = re.compile(rf"\b(?:{_COMMAND_ALT})\b[^`\n]{{0,120}}")

_PREDICATE_RE = re.compile(
    r"(?:"
    r"\bexit(?:s|ed|ing)?\s+(?:code\s+)?(?:0|non-?zero|[1-9]\d*)\b"
    r"|\bnon-?zero\b"
    r"|\bzero\b"
    r"|\b[≥≤]\s*\d+"
    r"|\b(?:>=|<=)\s*\d+"
    r"|\b\d+\s*/\s*\d+\b"
    r"|\b(?:exactly|at least|at most|no more than|no fewer than|fewer than|more than|within)\b"
    r"|\b(?:must not|cannot|can't|never|no longer)\b"
    r"|\b(?:absent|empty|unchanged|identical|byte-?clean)\b"
    r"|\b(?:reproduc\w*|deterministic\w*|idempotent\w*|hermetic\w*)\b"
    r"|\b(?:fails?|failing|rejects?|refus\w*|blocks?|denied|aborts?)\b"
    r"|\b(?:passes|passing|pass)\s+(?:the\s+)?(?:\d+|all|both|every)\b"
    r"|\b(?:asserts?|assertion|verdict|verifies|verified)\b"
    r"|:(\d{3,5})\b"
    r"|\b[45]\d\d\b"
    r"|\b(?:red|green|RED|GREEN)\b"
    r"|→|->"
    r")"
)

_OBSERVATION_RE = re.compile(
    r"\b(?:appear\w*|match\w*|equal\w*|contains?|contained|recorded|captured|"
    r"emit\w*|produce\w*|increment\w*|decrement\w*|flips?|moves?|changes?|"
    r"present|listed|shown|surfaces?|reports?|returns?|included|identical|"
    r"two consecutive|cross-reference\w*)\b",
    re.IGNORECASE,
)

_STATE_VERB_RE = re.compile(
    r"\b(?:"
    r"appear\w*|match\w*|equal\w*|contains?|contained|recorded|captured|emit\w*|"
    r"produce\w*|increment\w*|decrement\w*|flips?|moves?|changes?|present|listed|"
    r"shown|surfaces?|reports?|returns?|included|identical|names?|cites?|"
    r"documented|documenting|filed|merged|linked|marked|identified|dispositioned|"
    r"accepted|returned|rejected|deleted|removed|created|added|armed|configured|"
    r"bound|pinned|restarted|rebound|reconfigured|updated|promoted|recorded|"
    r"reproduced|replayed"
    r")\b",
    re.IGNORECASE,
)

_ANCHOR_RE = re.compile(
    r"(?:"
    r"[\w./\\-]+\.(?:rs|ts|tsx|js|jsx|mjs|py|md|json|jsonl|ya?ml|toml|sql|sh|ps1|"
    r"html|css|lock|txt):\d+(?:[-–,]\d+)?"
    r"|\bt_[0-9a-f]{8}\b"
    r"|\b(?:PR|issue|#)\s*#?\d+\b"
    r"|\bsha256[:= ]\s*[0-9a-f]{6,}"
    r"|\b[0-9a-f]{40}\b"
    r"|\b[0-9a-f]{7,12}\b"
    r"|\barXiv:\d{4}\.\d{4,5}\b"
    r"|\bhttps?://\S+"
    r"|\b\d{4}-\d{2}-\d{2}(?:T[\d:]+Z?)?\b"
    r")"
)

_PROVENANCE_RE = re.compile(
    _ANCHOR_RE.pattern
    + r"|(?:\b[\w.-]+/[\w./-]+\.(?:rs|ts|tsx|js|py|md|json|jsonl|ya?ml|toml|sql|sh|ps1)\b)"
    + r"|(?:\bossana-[a-z0-9-]+\b)"
    + r"|(?:\bprobe\b)"
)

_SUBSTANCE_RE = re.compile(
    r"(?:"
    r"\b[\w.-]+/[\w./-]+\b"
    r"|\bossana-[a-z0-9-]+\b"
    r"|\bshell/(?:src|tests)\b"
    r"|\b(?:read-?only|no host|no service|no restart|no network|offline|local-?only|"
    r"reversib\w*|rollback|revert\w*|additive|behind (?:a )?flag|no migration\w*|"
    r"single file|one file|no schema change|no new dependency|no credential\w*|"
    r"idempotent\w*|fail-?closed)\b"
    r")",
    re.IGNORECASE,
)

_MERGE_CLAUSE_RE = re.compile(
    r"(?:merge authority|do not merge|must not merge|no merge|Paul (?:retains|merges)|"
    r"human (?:merges|owns)|requires Paul|Paul approves)",
    re.IGNORECASE,
)

_PLACEHOLDER_RE = re.compile(
    r"(?:<[^>\n]{1,60}>|\bTBD\b|\bTODO\b|\bFIXME\b|\bXXX\b|^\s*n/?a\s*$|\bas needed\b|"
    r"see above|same as before|\bN/A\b)",
    re.IGNORECASE,
)

_CHECK_VERB_RE = re.compile(
    r"\b(?:check|verify|inspect|compare|observe|confirm|read back|diff|re-?run|"
    r"measure|probe|walk through|eyeball|review)\b",
    re.IGNORECASE,
)

_DEFERRAL_RE = re.compile(
    r"^\s*(?:see (?:above|acceptance)|as (?:above|stated|per acceptance)|"
    r"same as acceptance criteria?|per the acceptance criteria)\s*\.?\s*$",
    re.IGNORECASE,
)

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_QUOTED_RE = re.compile(r'["\u201c][^"\u201d\n]{3,}["\u201d]')


# ---------------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------------


def normalize_body(body: Optional[str]) -> str:
    """CRLF- and trailing-whitespace-insensitive body text."""
    text = (body or "").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def body_digest(body: Optional[str]) -> str:
    """Full SHA-256 digest of the normalized body, prefixed with ``sha256:``."""
    return "sha256:" + hashlib.sha256(normalize_body(body).encode("utf-8")).hexdigest()


def card_digest(title: Optional[str], body: Optional[str]) -> str:
    """12-hex contract digest matching ``tools/kanban/card_contract.py``."""
    norm = normalize_body(body)
    payload = ((title or "").strip() + "\n" + norm).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Section parsing
# ---------------------------------------------------------------------------


@dataclass
class Section:
    label: str
    key: Optional[str]
    text: str
    items: list[str] = field(default_factory=list)
    code_blocks: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


def _canonical_key(label: str) -> Optional[str]:
    norm = re.sub(r"[*_`]", "", label).strip().lower().rstrip(":").strip()
    norm = re.sub(r"\s*\([^)]*\)\s*$", "", norm).strip()
    norm = re.sub(r"\s+", " ", norm)
    if not norm:
        return None
    for key, aliases in SECTION_ALIASES.items():
        for alias in aliases:
            if norm == alias or norm.startswith(alias + " ") or norm.startswith(alias + ":"):
                return key
    return None


def _label_line(line: str) -> Optional[tuple[str, str]]:
    stripped = line.strip()
    if not stripped:
        return None
    bare = stripped
    if bare.startswith("**") and "**" in bare[2:]:
        close = bare.index("**", 2)
        bare = bare[2:close] + bare[close + 2:]
    match = re.match(r"^([A-Za-z][A-Za-z /&_()-]{0,48}?)\s*:\s*(.*)$", bare)
    if not match:
        return None
    label, rest = match.group(1), match.group(2)
    if _canonical_key(label) is None:
        return None
    return label.strip(), rest.strip()


def _split_items(lines: Sequence[str]) -> list[str]:
    items: list[str] = []
    for line in lines:
        match = _ITEM_RE.match(line)
        if match:
            items.append(match.group(2).strip())
        elif items and line.strip() and not _FENCE_RE.match(line):
            indent = len(line) - len(line.lstrip())
            if indent > 0:
                items[-1] = (items[-1] + " " + line.strip()).strip()
    return items


def _build_section(label: Optional[str], lines: list[str]) -> Optional[Section]:
    if label is None:
        if not any(line.strip() for line in lines):
            return None
        return Section(label="(preamble)", key=None, text="\n".join(lines).strip())
    code: list[str] = []
    fence: Optional[list[str]] = None
    prose: list[str] = []
    for line in lines:
        if _FENCE_RE.match(line):
            if fence is None:
                fence = []
            else:
                code.append("\n".join(fence))
                fence = None
            continue
        (fence if fence is not None else prose).append(line)
    if fence is not None:
        code.append("\n".join(fence))
    return Section(
        label=label,
        key=_canonical_key(label),
        text="\n".join(prose).strip(),
        items=_split_items(prose),
        code_blocks=code,
    )


def parse_sections(body: Optional[str]) -> list[Section]:
    """Split a card body into labelled sections without trusting fenced blocks."""
    text = (body or "").replace("\r\n", "\n").replace("\r", "\n")
    raw: list[tuple[Optional[str], list[str]]] = [(None, [])]
    in_fence = False
    for line in text.split("\n"):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            raw[-1][1].append(line)
            continue
        if not in_fence:
            heading = _HEADING_RE.match(line)
            if heading:
                raw.append((heading.group(2).strip(), []))
                continue
            opener = _label_line(line)
            if opener is not None:
                raw.append((opener[0], [opener[1]] if opener[1] else []))
                continue
        raw[-1][1].append(line)
    return [sec for label, lines in raw if (sec := _build_section(label, lines)) is not None]


def section_of(sections: Iterable[Section], key: str) -> Optional[Section]:
    """First substantive section for *key* (falls back to first matching section)."""
    found: Optional[Section] = None
    for sec in sections:
        if sec.key != key:
            continue
        if found is None:
            found = sec
        if sec.items or sec.code_blocks or len(sec.text) > 60:
            return sec
    return found


def _has_command(section: Section) -> bool:
    for block in section.code_blocks:
        if any(_COMMAND_RE.match(line) for line in block.split("\n")):
            return True
    return any(
        _COMMAND_INLINE_RE.search(span) or _COMMAND_RE.match(span)
        for span in _INLINE_CODE_RE.findall(section.text)
    )


def _is_placeholder(text: str) -> bool:
    return bool(_PLACEHOLDER_RE.search(_INLINE_CODE_RE.sub("", text or "")))


def _criterion_signals(item: str) -> list[str]:
    signals: list[str] = []
    if _COMMAND_INLINE_RE.search(item) or _COMMAND_RE.match(item):
        signals.append("command")
    if _PREDICATE_RE.search(item) or _OBSERVATION_RE.search(item) or _STATE_VERB_RE.search(item):
        signals.append("predicate")
    if _ANCHOR_RE.search(item):
        signals.append("anchor")
    if _INLINE_CODE_RE.search(item):
        signals.append("identifier")
    if _QUOTED_RE.search(item):
        signals.append("quoted")
    if _NUMBER_RE.search(item):
        signals.append("number")
    return signals


def _strip_merge_clause(text: str) -> str:
    kept = [s for s in re.split(r"(?<=[.;])\s+", text) if not _MERGE_CLAUSE_RE.search(s)]
    return " ".join(kept).strip()


# ---------------------------------------------------------------------------
# Rules & verdict model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContractFinding:
    rule: str
    level: str
    ok: bool
    message: str
    hint: str = ""
    description: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "level": self.level,
            "ok": self.ok,
            "description": self.description or RULES.get(self.rule, ("", "", ""))[2],
            "message": self.message,
            "hint": self.hint,
        }


@dataclass(frozen=True)
class ContractSpec:
    version: str
    strict: bool = False
    required_rules: Optional[tuple[str, ...]] = None
    required_sections: Optional[tuple[str, ...]] = None
    invalid_reason: Optional[str] = None

    def to_config(self) -> dict[str, Any]:
        data: dict[str, Any] = {"version": self.version}
        if self.strict:
            data["strict"] = True
        if self.required_rules is not None:
            data["required"] = list(self.required_rules)
        if self.required_sections is not None:
            data["required_sections"] = list(self.required_sections)
        return data


@dataclass(frozen=True)
class ContractVerdict:
    version: str
    digest: str
    body_sha256: str
    findings: tuple[ContractFinding, ...]
    error_code: str = "card_contract_violation"

    @property
    def blocking_failures(self) -> tuple[ContractFinding, ...]:
        return tuple(f for f in self.findings if f.level == "blocking" and not f.ok)

    @property
    def passed(self) -> bool:
        return not self.blocking_failures

    def event_payload(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "verdict": "PASS" if self.passed else "VIOLATION",
            "digest": f"sha256:{self.digest}",
            "body_digest": self.body_sha256,
        }

    def format_refusal(self, *, writer: str = "") -> str:
        prefix = f"card contract violation ({self.version}, sha256:{self.digest})"
        if self.error_code == "contract_invalid":
            prefix = f"card contract configuration invalid ({self.version})"
        if writer:
            prefix = f"{prefix} at {writer}"
        parts = [
            f"{f.rule} ({f.message}" + (f" — {f.hint}" if f.hint else "") + ")"
            for f in self.blocking_failures
        ]
        return f"{prefix}: failing {'; '.join(parts)}"

    def to_refusal_dict(self, *, writer: str = "", task_id: Optional[str] = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": self.error_code,
            "contract": self.version,
            "digest": f"sha256:{self.digest}",
            "body_digest": self.body_sha256,
            "failing_rules": [f.rule for f in self.blocking_failures],
            "findings": [f.as_dict() for f in self.blocking_failures],
            "message": self.format_refusal(writer=writer),
        }
        if writer:
            payload["writer"] = writer
        if task_id:
            payload["task_id"] = task_id
        return payload


class CardContractError(ValueError):
    """Structured refusal raised when a card fails its board's card contract."""

    def __init__(self, verdict: ContractVerdict, *, writer: str = "", task_id: Optional[str] = None):
        self.verdict = verdict
        self.writer = writer
        self.task_id = task_id
        super().__init__(verdict.format_refusal(writer=writer))

    def to_refusal_dict(self) -> dict[str, Any]:
        return self.verdict.to_refusal_dict(writer=self.writer, task_id=self.task_id)


def _check_acceptance(sections: list[Section]) -> ContractFinding:
    level = RULES["R1"][1]
    sec = section_of(sections, "acceptance")
    if sec is None or sec.is_empty:
        return ContractFinding(
            "R1", level, False, "no acceptance section",
            "add `## Acceptance` with >=2 numbered, falsifiable criteria",
        )
    if len(sec.items) < 2:
        return ContractFinding(
            "R1", level, False,
            f"only {len(sec.items)} acceptance item(s); the contract requires >=2",
            "split the acceptance into >=2 checkable statements",
        )
    bad: list[str] = []
    for idx, item in enumerate(sec.items, start=1):
        if _is_placeholder(item):
            bad.append(f"#{idx} (placeholder text)")
        elif len(item) < 12:
            bad.append(f"#{idx} (too short to be falsifiable)")
        elif not _criterion_signals(item):
            bad.append(f"#{idx} (no command, threshold, behaviour predicate or evidence anchor)")
    if bad:
        return ContractFinding(
            "R1", level, False, "acceptance item(s) not falsifiable: " + "; ".join(bad),
            "each criterion needs a command, a threshold/behaviour predicate, "
            "or a file:line / PR / hash anchor",
        )
    return ContractFinding("R1", level, True, f"{len(sec.items)} falsifiable criteria")


def _check_verify(sections: list[Section]) -> ContractFinding:
    level = RULES["R2"][1]
    sec = section_of(sections, "verify")
    if sec is None or (sec.is_empty and not sec.code_blocks):
        return ContractFinding(
            "R2", level, False, "no verify method",
            "add `## Verify` with the exact command (or named concrete check) a reviewer can re-run",
        )
    first_line = sec.text.split("\n")[0] if sec.text else ""
    if _DEFERRAL_RE.match(first_line):
        return ContractFinding(
            "R2", level, False, "verify method defers to the acceptance section",
            "name the command or the concrete check, do not point back at acceptance",
        )
    if _has_command(sec):
        return ContractFinding("R2", level, True, "executable verify command present")
    if (
        sec.items
        and all(_criterion_signals(i) and not _is_placeholder(i) for i in sec.items)
        and _CHECK_VERB_RE.search(sec.text)
    ):
        return ContractFinding("R2", level, True, f"{len(sec.items)} named concrete check(s)")
    if _is_placeholder(sec.text):
        return ContractFinding(
            "R2", level, False, "verify method is a placeholder",
            "replace TBD/n-a/see-above with the command or check to run",
        )
    return ContractFinding(
        "R2", level, False, "verify method names no command and no checkable step",
        "give a runnable command (cargo/pnpm/pytest/hermes/...) or enumerate the checks a reviewer performs",
    )


def _check_blast(sections: list[Section]) -> ContractFinding:
    level = RULES["R3"][1]
    sec = section_of(sections, "blast")
    if sec is None or sec.is_empty:
        return ContractFinding(
            "R3", level, False, "no blast-radius / constraints note",
            "add `## Blast radius` naming the files/crates/surfaces touched and what must not change",
        )
    substance = _strip_merge_clause(sec.text)
    for item in sec.items:
        substance += " " + _strip_merge_clause(item)
    if _is_placeholder(substance) and not _SUBSTANCE_RE.search(substance):
        return ContractFinding(
            "R3", level, False, "blast-radius note is a placeholder",
            "name the surfaces touched, not 'n/a'",
        )
    if not _SUBSTANCE_RE.search(substance):
        return ContractFinding(
            "R3", level, False, "blast-radius note names no surface, path or safety constraint",
            "state the touched files/crates and the reversibility/constraint",
        )
    return ContractFinding("R3", level, True, "blast radius / constraints present")


def _check_origin(sections: list[Section]) -> ContractFinding:
    level = RULES["A1"][1]
    sec = section_of(sections, "origin")
    if sec is None or sec.is_empty:
        return ContractFinding(
            "A1", level, False, "no origin / context section",
            "say where the work comes from (card id, file:line, probe date, URL)",
        )
    if not _PROVENANCE_RE.search(sec.text):
        return ContractFinding(
            "A1", level, False, "origin carries no provenance anchor",
            "cite a card id, file path, file:line, probe date or URL so the claim is traceable",
        )
    return ContractFinding("A1", level, True, "origin anchored")


def _check_task(sections: list[Section]) -> ContractFinding:
    level = RULES["A2"][1]
    sec = section_of(sections, "task")
    if sec is None or len(sec.text) < 20:
        return ContractFinding(
            "A2", level, False, "no explicit TASK statement",
            "state the scoped deliverable in one paragraph (`## TASK`)",
        )
    return ContractFinding("A2", level, True, "task statement present")


def _check_merge_clause(body: str) -> ContractFinding:
    level = RULES["A3"][1]
    if _MERGE_CLAUSE_RE.search(body or ""):
        return ContractFinding("A3", level, True, "merge-authority clause present")
    return ContractFinding(
        "A3", level, False, "no merge-authority clause",
        "state who merges (e.g. 'Paul retains merge authority')",
    )


def _check_required_section(sections: list[Section], name: str) -> ContractFinding:
    target = name.strip().lower()
    canonical = _canonical_key(target)
    for sec in sections:
        sec_norm = re.sub(r"[*_`]", "", sec.label).strip().lower().rstrip(":").strip()
        if (canonical and sec.key == canonical) or sec_norm == target:
            if not sec.is_empty and not _is_placeholder(sec.text):
                return ContractFinding(
                    f"S:{target}", "blocking", True, f"section {name!r} present",
                    description=f"required section {name!r}",
                )
    return ContractFinding(
        f"S:{target}", "blocking", False, f"missing required section {name!r}",
        f"add `## {name}` with non-placeholder content",
        description=f"required section {name!r}",
    )


# ---------------------------------------------------------------------------
# Contract spec parsing & validation
# ---------------------------------------------------------------------------


def _parse_str_list(value: Any, field_name: str) -> tuple[Optional[tuple[str, ...]], Optional[str]]:
    if value is None:
        return None, None
    if not isinstance(value, (list, tuple)) or not all(isinstance(x, str) and x.strip() for x in value):
        return None, f"{field_name} must be a non-empty list of strings"
    cleaned = tuple(x.strip() for x in value)
    if not cleaned:
        return None, f"{field_name} must not be empty"
    return cleaned, None


def parse_contract_spec(raw: Any) -> Optional[ContractSpec]:
    """Parse ``board.json["card_contract"]``.

    Returns ``None`` when no contract is configured (``None`` / ``False`` / ``""``).
    Malformed or unknown values return a ``ContractSpec`` carrying ``invalid_reason``
    so callers fail closed instead of silently disabling enforcement.
    """
    if raw is None or raw is False or raw == "":
        return None
    if isinstance(raw, str):
        version = raw.strip()
        if version == CONTRACT_VERSION:
            return ContractSpec(version=version)
        return ContractSpec(version=version, invalid_reason=f"unknown card_contract version {version!r}")
    if not isinstance(raw, dict):
        return ContractSpec(
            version=str(raw),
            invalid_reason=f"card_contract must be a version string or object, got {type(raw).__name__}",
        )
    version = str(raw.get("version") or "").strip()
    if not version:
        return ContractSpec(version="(missing)", invalid_reason="card_contract.version is required")
    strict = raw.get("strict", False)
    if not isinstance(strict, bool):
        return ContractSpec(version=version, invalid_reason="card_contract.strict must be a boolean")
    required_rules, err = _parse_str_list(raw.get("required"), "card_contract.required")
    if err:
        return ContractSpec(version=version, invalid_reason=err)
    if required_rules is not None:
        unknown = [r for r in required_rules if r not in RULES]
        if unknown:
            return ContractSpec(
                version=version,
                invalid_reason=f"unknown rule id(s) in card_contract.required: {', '.join(unknown)}",
            )
    required_sections, err = _parse_str_list(raw.get("required_sections"), "card_contract.required_sections")
    if err:
        return ContractSpec(version=version, invalid_reason=err)
    if required_sections is None and version != CONTRACT_VERSION:
        return ContractSpec(
            version=version,
            invalid_reason=f"unknown card_contract version {version!r} (set required_sections for a custom contract)",
        )
    return ContractSpec(
        version=version,
        strict=strict,
        required_rules=required_rules,
        required_sections=required_sections,
    )


def validate_contract_spec(raw: Any) -> Optional[dict[str, Any]]:
    """Validate and normalize a contract spec for persistence in ``board.json``."""
    spec = parse_contract_spec(raw)
    if spec is None:
        return None
    if spec.invalid_reason:
        raise ValueError(spec.invalid_reason)
    return spec.to_config()


def evaluate_card(title: Optional[str], body: Optional[str], spec: ContractSpec) -> ContractVerdict:
    """Evaluate ``(title, body)`` against *spec* (pure function)."""
    digest = card_digest(title, body)
    b_digest = body_digest(body)
    if spec.invalid_reason:
        return ContractVerdict(
            version=spec.version,
            digest=digest,
            body_sha256=b_digest,
            findings=(ContractFinding("CONFIG", "blocking", False, spec.invalid_reason, "fix board.json card_contract", "valid board contract config"),),
            error_code="contract_invalid",
        )
    sections = parse_sections(body)
    findings: list[ContractFinding] = []
    if spec.required_sections is not None and spec.version != CONTRACT_VERSION:
        findings.extend(_check_required_section(sections, name) for name in spec.required_sections)
    else:
        raw_findings = (
            _check_acceptance(sections),
            _check_verify(sections),
            _check_blast(sections),
            _check_origin(sections),
            _check_task(sections),
            _check_merge_clause(body or ""),
        )
        required_set = set(spec.required_rules) if spec.required_rules is not None else None
        for finding in raw_findings:
            if required_set is not None:
                level = "blocking" if finding.rule in required_set else "advisory"
            elif spec.strict:
                level = "blocking"
            else:
                level = finding.level
            if level != finding.level:
                finding = ContractFinding(finding.rule, level, finding.ok, finding.message, finding.hint, finding.description)
            findings.append(finding)
        if spec.required_sections:
            findings.extend(_check_required_section(sections, name) for name in spec.required_sections)
    return ContractVerdict(
        version=spec.version,
        digest=digest,
        body_sha256=b_digest,
        findings=tuple(findings),
    )


# ---------------------------------------------------------------------------
# Board metadata resolution from an open SQLite connection
# ---------------------------------------------------------------------------


def _read_contract_raw(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"_malformed": str(exc)}
    if not isinstance(raw, dict):
        return {"_malformed": "board.json must be a JSON object"}
    return raw.get("card_contract")


def _main_db_file(conn: sqlite3.Connection) -> Optional[Path]:
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
    except sqlite3.Error:
        return None
    for row in rows:
        name = row[1] if len(row) > 1 else None
        file_path = row[2] if len(row) > 2 else None
        if name == "main" and file_path:
            return Path(str(file_path))
    return None


def resolve_board_contract(
    conn: sqlite3.Connection,
    *,
    default_db_path: Optional[Path] = None,
    default_meta_path: Optional[Path] = None,
) -> Optional[ContractSpec]:
    """Load the contract configured for the board backing *conn*, or ``None``.

    Looks for ``board.json`` beside ``conn``'s main DB file (covers every named
    board and standalone scratch board copies). If absent and the DB matches
    *default_db_path*, reads *default_meta_path* (the ``default`` board keeps
    its DB at ``<root>/kanban.db`` and metadata under ``boards/default/``).
    """
    db_file = _main_db_file(conn)
    if db_file is None:
        return None
    sibling = db_file.parent / "board.json"
    meta_path: Optional[Path] = sibling if sibling.is_file() else None
    if meta_path is None and default_db_path is not None and default_meta_path is not None:
        try:
            if db_file.resolve() == default_db_path.resolve():
                meta_path = default_meta_path
        except OSError:
            meta_path = None
    if meta_path is None:
        return None
    raw = _read_contract_raw(meta_path)
    if isinstance(raw, dict) and "_malformed" in raw:
        return ContractSpec(
            version="(unreadable)",
            invalid_reason=f"could not read {meta_path.name}: {raw['_malformed']}",
        )
    return parse_contract_spec(raw)


def record_contract_refusal_dedup(
    conn: sqlite3.Connection,
    task_id: str,
    verdict: ContractVerdict,
    *,
    writer: str,
    now: int,
) -> bool:
    """Append a ``contract_refused`` event unless the latest one matches."""
    payload = verdict.to_refusal_dict(writer=writer, task_id=task_id)
    prev = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'contract_refused' "
        "ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    if prev is not None and prev[0]:
        try:
            last = json.loads(prev[0])
        except (TypeError, ValueError):
            last = None
        if (
            isinstance(last, dict)
            and last.get("writer") == writer
            and last.get("digest") == payload["digest"]
            and last.get("failing_rules") == payload["failing_rules"]
        ):
            return False
    conn.execute(
        "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
        "VALUES (?, NULL, 'contract_refused', ?, ?)",
        (task_id, json.dumps(payload, ensure_ascii=False), now),
    )
    return True
