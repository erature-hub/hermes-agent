"""How to tell whether an inference endpoint is a SHARED LOCAL server.

A model served by a process on THIS host (a llama-server on loopback) sits on a
finite, shared resource: that process's KV cache. One long session can hold
most of the cache and starve every other client on it -- including an
unattended cron lane on the same server -- which then fails with a server-side
"context size exceeded" that looks like the caller's own conversation was too
big.

That is exactly what happened on 2026-12-06: the ``aisuite-pr-triage`` cron
lane on ``:8888`` was refused mid-flight while an unrelated 5h50m card worker
held a 233,878-token slot on the same llama-server.

Two rules decide "shared local":

* the endpoint is a **loopback** address -- the model is served by a process on
  THIS host, so its KV cache is shared with everything else on that host; and
* the resolved model is **NOT** a cloud model (``name:cloud``) -- a cloud model
  reached through a local proxy (``ollama`` on :11434) holds no local KV cache,
  so it is not exposed to this failure.

Both the kanban card cap (``hermes_cli.kanban_shared_server_runtime``) and the
cron lane health gate (``cron.local_provider_health``) decide from these
primitives, so the two can never disagree about what "shared local" means.
"""

from __future__ import annotations

from typing import Any, Optional

#: Loopback hosts that can front a locally-served model.
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]", "0.0.0.0"})

#: A model served by a local proxy but backed by the provider's cloud.
CLOUD_MODEL_SUFFIX = ":cloud"


def is_loopback_base_url(base_url: Any) -> bool:
    """True when ``base_url`` points at this host."""
    if not base_url or not isinstance(base_url, str):
        return False
    text = base_url.strip().lower()
    if text.startswith("http://"):
        text = text[len("http://"):]
    elif text.startswith("https://"):
        text = text[len("https://"):]
    host = text.split("/", 1)[0]
    if host.startswith("["):
        host = host.split("]", 1)[0] + "]"
    else:
        host = host.split(":", 1)[0]
    return host in LOOPBACK_HOSTS


def is_cloud_model(model: Any) -> bool:
    """True when the model is a cloud model proxied through a local endpoint."""
    if not model or not isinstance(model, str):
        return False
    return model.strip().lower().endswith(CLOUD_MODEL_SUFFIX)


def resolved_model(cfg: Any) -> tuple[Optional[str], Optional[str]]:
    """The (provider id, model) a config actually uses.

    ``model.default`` is the profile's chosen model; ``model.provider`` says
    which provider entry serves it. When the config names no default model,
    the provider entry's own ``default_model`` is used.
    """
    if not isinstance(cfg, dict):
        return None, None
    model_cfg = cfg.get("model") or {}
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    providers = cfg.get("providers") or {}
    if not isinstance(providers, dict):
        providers = {}
    provider_id = model_cfg.get("provider")
    entry = providers.get(provider_id) or {}
    if not isinstance(entry, dict):
        entry = {}
    model = model_cfg.get("default") or entry.get("default_model") or entry.get("model")
    return provider_id, model if isinstance(model, str) else None


def shared_local_provider(config: Any) -> Optional[str]:
    """The provider id serving a SHARED LOCAL model, else None.

    Pure: takes a parsed config so the rule is testable without a filesystem.
    """
    if not isinstance(config, dict):
        return None
    provider_id, model = resolved_model(config)
    providers = config.get("providers") or {}
    if not isinstance(providers, dict):
        providers = {}
    entry = providers.get(provider_id) or {}
    if not isinstance(entry, dict):
        entry = {}
    model_cfg = config.get("model") or {}
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    base_url = entry.get("base_url") or model_cfg.get("base_url")
    if not is_loopback_base_url(base_url):
        return None
    if is_cloud_model(model or ""):
        return None
    return provider_id
