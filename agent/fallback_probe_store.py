"""Measured fallback-entry health: the writer is ``hermes fallback check --live``, the reader is the
activation latency budget (``agent/fallback_latency_budget.py``).

Why a persisted file: the measurement that matters is taken in another process, minutes or hours
before a turn actually needs the chain, so an in-memory sample can never inform the switch.

Why every read failure answers "no measurement": this store is a diagnostic. A missing, corrupt or
stale file must let the fallback proceed; a health probe that can itself disable failover is worse
than no probe at all. Only a p95 that provably exceeds a KNOWN remaining budget skips an entry.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Optional

# Samples kept per entry: enough for a usable p95 (nearest-rank at n=20 is the 19th value), small
# enough that the file stays a diagnostic instead of a log.
_WINDOW = 20
# A bound on entries, so a long-lived host that tried many chains cannot grow the file without end.
_MAX_ENTRIES = 64
# A week-old measurement describes another deployment (or another model behind the same slug).
_STALE_AFTER_S = 7 * 24 * 3600


def entry_key(entry: dict[str, Any]) -> tuple[str, str, str]:
    """The ``(provider, model, base_url)`` identity chain entries are keyed by everywhere.

    One definition: the activation walk, ``hermes fallback check`` and this store must agree, or a
    probe would measure one entry and the switch would budget a different one.
    """
    return (
        str(entry.get("provider") or "").strip().lower(),
        str(entry.get("model") or "").strip(),
        str(entry.get("base_url") or "").strip().rstrip("/"),
    )


def _storage_key(entry: dict[str, Any]) -> str:
    return "|".join(entry_key(entry))


def store_path() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "state" / "fallback_probes.json"


def _is_stale(record: dict[str, Any], now: float) -> bool:
    updated = record.get("updated_at")
    return not isinstance(updated, (int, float)) or (now - float(updated)) > _STALE_AFTER_S


def load_entries(*, now: Optional[float] = None) -> dict[str, dict[str, Any]]:
    """``storage key -> record``; ``{}`` on any read/parse failure or when nothing was ever probed."""
    try:
        raw = json.loads(store_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    entries = raw.get("entries") if isinstance(raw, dict) else None
    if not isinstance(entries, dict):
        return {}
    now = time.time() if now is None else now
    return {
        key: record
        for key, record in entries.items()
        if isinstance(record, dict) and not _is_stale(record, now)
    }


def percentile(samples: list[float], pct: float) -> Optional[float]:
    """Nearest-rank percentile of an unweighted sample window (``None`` when empty).

    Nearest-rank, not interpolated: with a handful of probes an interpolated p95 invents a number
    between two measurements, and the budget gate should only act on a value actually observed.
    """
    values = sorted(float(sample) for sample in samples if isinstance(sample, (int, float)))
    if not values:
        return None
    rank = max(1, math.ceil(pct / 100.0 * len(values)))
    return values[min(rank, len(values)) - 1]


def _samples(record: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
    raw = record.get("samples") if isinstance(record, dict) else None
    return [sample for sample in raw if isinstance(sample, dict)] if isinstance(raw, list) else []


def entry_health(entry: dict[str, Any], *, now: Optional[float] = None) -> Optional[dict[str, Any]]:
    """Measured health of ``entry``, or ``None`` when it was never measured (or the data is stale).

    ``p95_ms``/``median_ms`` describe the provider's own answer latency; ``prompt_tokens`` is what a
    MINIMAL probe cost, so a provider whose harness prepends a large preamble is visible here
    without waiting for an outage.
    """
    record = load_entries(now=now).get(_storage_key(entry))
    samples = _samples(record)
    latencies = [s.get("latency_ms") for s in samples if isinstance(s.get("latency_ms"), (int, float))]
    if not latencies:
        return None
    latest = samples[-1]
    prompt_tokens = latest.get("prompt_tokens")
    return {
        "samples": len(latencies),
        "p95_ms": int(percentile(latencies, 95)),
        "median_ms": int(percentile(latencies, 50)),
        "prompt_tokens": prompt_tokens if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) else None,
        "age_seconds": int(time.time() - float(record["updated_at"])) if isinstance(record.get("updated_at"), (int, float)) else None,
    }


def record_probe(
    entry: dict[str, Any],
    *,
    latency_ms: Optional[int],
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    now: Optional[float] = None,
) -> None:
    """Append one live-probe sample for ``entry``; best-effort, never raises.

    Only a real latency is recorded: a failed probe's wall time measures a timeout, not the
    provider, and folding that into p95 would let one outage skip a healthy fallback later.
    """
    if not isinstance(latency_ms, (int, float)) or isinstance(latency_ms, bool):
        return
    now = time.time() if now is None else now
    key = _storage_key(entry)
    if not key.strip("|"):
        return
    entries = load_entries(now=now)
    samples = _samples(entries.get(key)) + [{
        "at": int(now),
        "latency_ms": int(latency_ms),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }]
    entries[key] = {"samples": samples[-_WINDOW:], "updated_at": int(now)}
    if len(entries) > _MAX_ENTRIES:  # oldest measurement first, so the newest chain survives
        oldest = sorted(entries, key=lambda k: entries[k].get("updated_at") or 0)
        for stale_key in oldest[: len(entries) - _MAX_ENTRIES]:
            entries.pop(stale_key, None)
    _write(entries)


def _write(entries: dict[str, dict[str, Any]]) -> None:
    from utils import atomic_json_write
    from hermes_constants import mkdir_under_hermes_home

    path = store_path()
    try:
        mkdir_under_hermes_home(path.parent)
        atomic_json_write(path, {"version": 1, "entries": entries}, indent=2)
    except OSError:
        # Diagnostics only: a read-only or deleted home must not fail the command that measured.
        pass
