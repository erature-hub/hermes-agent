"""Refuse a Kanban assignee that no dispatcher on this host could ever spawn.

``profile.yaml`` carries a **presentation-only** ``display_name``: this host's
``default`` profile presents as ``era``, ``cypher`` as ``Cypher``. Resolution,
spawning, ``-p <id>`` and every Kanban assignee use the canonical id, so a card
created on the label is invisible to every dispatcher — ``profile_exists()`` is
False, ``_dispatch_lane_task`` appends one ``skipped_nonspawnable`` event and the
card waits forever (measured 2026-12-01: nine open cards on ``assignee=era``, the
oldest 20 h old, on an otherwise healthy provider lane).

The guard is deliberately narrow, and host-scoped:

* a name that resolves to a live profile is always allowed;
* a name that does not resolve but IS a live profile's display name (or Bot Mode
  title) is **refused**: that is a config error — the caller meant a profile that
  is right here — and the message names it (``era`` -> ``default``);
* a name that does not resolve and matches nothing is **advised** about, not
  refused: one board can be shared across Hermes homes
  (``kanban.dispatch_profiles``), so a card bound for a profile on another host
  must stay creatable, and ``skipped_nonspawnable`` is its durable evidence;
* a host that cannot read its profiles root answers "no opinion" — the guard must
  never condemn every card on a host it cannot introspect.
"""

from __future__ import annotations

from typing import Optional


def _resolves(assignee: str) -> Optional[bool]:
    """Can this host spawn *assignee*: True / False, or ``None`` when it cannot say."""
    try:
        from hermes_cli.profiles import profile_exists
    except ImportError:
        return None
    try:
        return bool(profile_exists(assignee))
    except (OSError, ValueError):
        # An unreadable profiles root is not an accusation.
        return None


def display_name_profile(assignee: Optional[str]) -> Optional[str]:
    """Canonical profile id that *assignee* is the presentation label of, if any."""
    if not assignee or not str(assignee).strip():
        return None
    try:
        from hermes_cli.profile_labels import profile_for_display_name
    except ImportError:
        return None
    return profile_for_display_name(str(assignee))


def live_assignee_names() -> list[str]:
    """Profile ids this host can spawn, for an error message."""
    try:
        from hermes_cli.profiles import list_profile_names
    except ImportError:
        return []
    try:
        return list_profile_names()
    except OSError:
        return []


def _live_hint() -> str:
    return ", ".join(live_assignee_names()) or "(none discovered on this host)"


def assignee_refusal(assignee: Optional[str]) -> Optional[str]:
    """Why *assignee* must be refused outright, or ``None`` when the write may proceed.

    Only the display-name alias is refused: the name cannot resolve, yet it is some
    live profile's presentation label, so the intent is unambiguous and the fix is
    mechanical. Every other unresolvable name keeps its existing behaviour (the card
    is created and the dispatcher records ``skipped_nonspawnable``), because a board
    may be shared with homes this one cannot introspect — see the module docstring.
    """
    name = str(assignee or "").strip()
    if not name:
        return None
    if _resolves(name) is not False:
        return None
    canonical = display_name_profile(name)
    if not canonical:
        return None
    return (
        f"{name!r} is the display name of profile {canonical!r}, not a profile itself — "
        f"a card assigned to it could never be dispatched.\n"
        f"        Use {canonical!r} instead (live profiles: {_live_hint()})."
    )


def assignee_advisory(assignee: Optional[str]) -> Optional[str]:
    """A warning for an assignee this host cannot resolve at all, or ``None``.

    Non-blocking by design: the card is created and the dispatcher's
    ``skipped_nonspawnable`` event is the durable record. Saying it at create time
    is what turns "the queue looks fine" into "this card names nothing".
    """
    name = str(assignee or "").strip()
    if not name:
        return None
    if _resolves(name) is not False:
        return None
    if display_name_profile(name):
        return None  # already a hard refusal; never also a warning
    return (
        f"assignee {name!r} is not a profile on this host, so this card will wait in "
        f"ready with a skipped_nonspawnable event rather than run. "
        f"Live profiles: {_live_hint()}. If the profile lives on another host, ignore this."
    )
