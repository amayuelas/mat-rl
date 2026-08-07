"""Raise the verifiers worker heartbeat timeout for slow-tool environments.

verifiers' EnvRouter restarts a worker that has not sent a heartbeat in
``worker_heartbeat_timeout`` seconds (default 30.0, hardcoded — nothing in the
eval path passes it). That default assumes tool calls return quickly. Ours do
not: ``evaluate_structure`` runs an MLIP relaxation, and relaxation is served
strictly one structure at a time (``relax_max_batch=1``, because batched relax
hits a device-side assert on heterogeneous cells).

Measured 2026-08-03 on equflashv2/A100 during the base-model MT eval:

    reward server   p50      p90      max
    :8310 (mt_id)   8.3s    69.3s   154.1s
    :8300 (st_id)   6.6s    50.9s   123.7s

So p90 is already >2x the heartbeat deadline and the tail is >5x. A rollout
that draws a slow structure blocks past the deadline, the router kills the
worker mid-flight, and every rollout in progress is discarded. Observed
directly: mt_id restarted its worker 5 times in 12 minutes and never advanced
past 0/100 groups, while mt_ood (same code, luckier structures early) ran
normally. The failure is silent in the progress bar — it just never moves.

Raising the timeout does not hide a real hang: a genuinely wedged worker still
trips the (larger) deadline, and the MLIP server has its own request timeout.
It only stops the router from treating "legitimately slow relaxation" as
"dead process".

Override with ``MATRL_WORKER_HEARTBEAT_TIMEOUT`` (seconds). ``install()`` runs
automatically on ``import matrl`` and is a no-op on repeat calls or if
verifiers is not installed.
"""

from __future__ import annotations

import functools
import os

DEFAULT_TIMEOUT_S = 900.0

_installed = False


def _patch(cls) -> bool:
    """Force worker_heartbeat_timeout on a class whose __init__ defaults it."""
    init = getattr(cls, "__init__", None)
    if init is None or getattr(init, "_matrl_heartbeat_patched", False):
        return False
    timeout = float(
        os.environ.get("MATRL_WORKER_HEARTBEAT_TIMEOUT", DEFAULT_TIMEOUT_S)
    )

    @functools.wraps(init)
    def patched(self, *args, **kwargs):
        # Only fill in the default — an explicit caller value still wins.
        kwargs.setdefault("worker_heartbeat_timeout", timeout)
        return init(self, *args, **kwargs)

    patched._matrl_heartbeat_patched = True  # type: ignore[attr-defined]
    cls.__init__ = patched  # type: ignore[method-assign]
    return True


def install() -> bool:
    """Patch EnvRouter/EnvServer. Returns True if anything was patched."""
    global _installed
    if _installed:
        return False
    patched_any = False
    try:
        from verifiers.serve.server.env_router import EnvRouter

        patched_any |= _patch(EnvRouter)
    except Exception:  # noqa: BLE001 - verifiers absent or restructured
        pass
    try:
        from verifiers.serve.server.env_server import EnvServer

        patched_any |= _patch(EnvServer)
    except Exception:  # noqa: BLE001
        pass
    _installed = True
    return patched_any
