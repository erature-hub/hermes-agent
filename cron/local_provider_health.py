"""A cron lane's fast-fail health gate for a SHARED LOCAL inference server.

The ``aisuite-pr-triage`` lane on 2026-12-06 died after 81 minutes and 9 API
calls with a server-side ``Context size has been exceeded``. Hermes diagnosed
the mechanism correctly -- the lane held only 44k tokens against a 300k
window, so the SERVER was out of KV cache -- but the lane had already spent
81 minutes discovering that, one request at a time.

A local inference server that is wedged (loading, respawning, out of KV cache)
fails EVERY client, not just the unlucky one. Measured on that host: a 36.6k
token request to ``:8888`` timed out at 400 s while the identical payload to
``:11434`` answered in 2.71 s -- and even a SMALL request to ``:8888`` timed
out at 120 s. The Studio had respawned llama-server 68 times in one day, each
respawn reloading a 33.2 GB GGUF over ~2 minutes.

So a lane on a shared local server should FAIL FAST when that server is not
answering, instead of burning its whole wall-clock budget rediscovering a
condition that is already visible from the outside.

This module probes the endpoint the lane is about to use and reports whether it
is answering. The probe is deliberately narrow:

* it runs only when the lane's endpoint is a SHARED LOCAL server (see
  ``hermes_cli.inference_server``) -- a cloud provider is not probed, because a
  transient cloud blip is the provider's business and the lane's existing
  retry/transient machinery already handles it;
* it is READ-ONLY (a ``GET`` on the models endpoint) and side-effect free;
* it FAILS OPEN -- any probe error that is not a definite "the server did not
  answer" verdict lets the lane proceed. A health gate that blocks healthy work
  is worse than no health gate.

The gate is what turns "the lane died after 81 minutes" into "the lane failed
in seconds, naming the unreachable endpoint".
"""

from __future__ import annotations

import logging
import urllib.error
import urllib.request
from typing import Any, Optional

from hermes_cli.inference_server import is_cloud_model, is_loopback_base_url

logger = logging.getLogger("cron.scheduler")

#: Seconds to wait for the local server to answer the probe. Short on purpose:
#: the point is to fail the lane FAST, not to wait out a wedged server. A
#: server that is mid-respawn (a ~2 minute model load) is unreachable for the
#: whole window, so a long timeout would defeat the gate.
DEFAULT_PROBE_TIMEOUT_SECONDS = 5.0


def _models_probe_url(base_url: str) -> Optional[str]:
    """The ``/models`` URL for an OpenAI-compatible base URL."""
    text = base_url.strip().rstrip("/")
    if not text:
        return None
    if text.endswith("/v1"):
        return text + "/models"
    if text.endswith("/models"):
        return text
    return text + "/v1/models"


def probe_local_server(base_url: str, timeout: float = DEFAULT_PROBE_TIMEOUT_SECONDS) -> bool:
    """True when the local server ANSWERED the probe (any HTTP status).

    A response of ANY status -- including 401 (auth required) or 404 -- proves
    the server is up and processing requests, which is all this gate asks. Only
    a transport failure (refused, reset, timed out, unreachable host) counts
    as "did not answer".
    """
    url = _models_probe_url(base_url)
    if not url:
        return True  # nothing to probe: fail open
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            resp.read(1)
            return True
    except urllib.error.HTTPError:
        # The server answered -- with an error status. It is UP.
        return True
    except (urllib.error.URLError, OSError, TimeoutError):
        return False
    except Exception:
        # An unexpected probe failure is not a verdict. Fail open.
        logger.debug("local server probe raised; failing open", exc_info=True)
        return True


def shared_local_endpoint(job: dict, cfg: Any) -> Optional[str]:
    """The SHARED LOCAL base URL a job would use, or None.

    None means "not a shared local server" -- either the endpoint is not on
    loopback, or the model is a cloud model proxied through a local endpoint
    (which holds no local KV cache).
    """
    if not isinstance(job, dict):
        return None
    model = job.get("model") or ""
    if is_cloud_model(model):
        return None
    base_url = job.get("base_url")
    if not base_url:
        # Fall back to the configured provider entry for the job's provider.
        provider_id = job.get("provider")
        providers = (cfg or {}).get("providers") or {} if isinstance(cfg, dict) else {}
        entry = providers.get(provider_id) or {} if isinstance(providers, dict) else {}
        if isinstance(entry, dict):
            base_url = entry.get("base_url")
    if not base_url or not isinstance(base_url, str):
        return None
    if not is_loopback_base_url(base_url):
        return None
    return base_url


def local_server_health_reason(job: dict, cfg: Any, *, probe=None) -> Optional[str]:
    """A reason string when the lane's shared local server is not answering.

    Returns None when the lane may proceed -- either the endpoint is not a
    shared local server, or it answered the probe.
    """
    base_url = shared_local_endpoint(job, cfg)
    if not base_url:
        return None
    probe_fn = probe if probe is not None else probe_local_server
    try:
        alive = bool(probe_fn(base_url))
    except Exception:
        logger.debug("shared-local health probe raised; failing open", exc_info=True)
        return None
    if alive:
        return None
    return (
        f"shared local inference server {base_url} did not answer within "
        f"{DEFAULT_PROBE_TIMEOUT_SECONDS:.0f}s — it is down, wedged, or still loading a model. "
        "Unattended work must not share a local inference server with long interactive "
        "sessions: move this job to a non-shared provider (hermes cron edit "
        f"<id> --provider <p> --model <m>), or start the server before the next fire."
    )
