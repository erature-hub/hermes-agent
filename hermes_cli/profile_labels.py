"""Resolve a profile's presentation label back to its canonical id.

``profile.yaml`` carries a **presentation-only** ``display_name`` (and a Bot Mode
``title``): this host's ``default`` profile presents as ``era``. Resolution, spawning,
``-p <id>`` and every Kanban assignee use the canonical id, so a surface that accepts
the label silently writes something nothing can resolve — a Kanban card assigned
``era`` can never be dispatched.

Lives here rather than in ``profiles.py`` because that module is already over its
line cap and new behaviour must not grow a facade (see root ``AGENTS.md``). Reads
only ``profile.yaml`` (no config/skill walk) and never raises: an unreadable profile
must not make every other label unresolvable.
"""

from __future__ import annotations

from typing import Optional


def profile_for_display_name(label: str) -> Optional[str]:
    """Canonical id of the profile that *presents* as *label*, or ``None``.

    ``era`` -> ``default``. The canonical id always wins: a label equal to a profile's
    own id (``cypher`` / ``Cypher``) is not an alias, because ``normalize_profile_name``
    already resolves it.
    """
    needle = (label or "").strip().casefold()
    if not needle:
        return None
    from hermes_cli.profiles import get_profile_dir, list_profile_names, read_profile_meta

    for name in list_profile_names():
        if name.casefold() == needle:
            continue
        try:
            meta = read_profile_meta(get_profile_dir(name))
        except (OSError, ValueError):
            continue  # one unreadable profile must not hide the others
        for candidate in (meta.get("display_name"), meta.get("bot_title")):
            if candidate and str(candidate).strip().casefold() == needle:
                return name
    return None
