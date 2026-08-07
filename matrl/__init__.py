"""MatRL: reinforcement learning environments for crystal structure discovery."""

from pathlib import Path as _Path

# Auto-load API keys and other env from <repo-root>/.env on import. Looking
# anchored to this file (not CWD) so the keys are picked up regardless of
# where the user invokes `vf-eval` / scripts. Soft-fails if python-dotenv
# isn't installed; an explicit shell `export` still wins (override=False).
try:
    from dotenv import load_dotenv as _load_dotenv
except ImportError:  # pragma: no cover
    pass
else:
    _env_file = _Path(__file__).resolve().parents[1] / ".env"
    if _env_file.is_file():
        _load_dotenv(_env_file, override=False)

# Gemini 3 via OpenAI-compat requires thought signatures on replayed tool
# calls; verifiers drops them. Harmless no-op for every other model.
from matrl.gemini_compat import install as _install_gemini_compat

_install_gemini_compat()

# evaluate_structure runs an MLIP relaxation served one structure at a time, so
# tool calls routinely outlast verifiers' 30s worker heartbeat deadline and the
# router kills workers mid-rollout. Raise it before any env server is built.
from matrl.verifiers_heartbeat import install as _install_heartbeat

_install_heartbeat()

from matrl.envs.stability_single_turn import load_environment

__version__ = "0.1.0"

__all__ = ["load_environment", "__version__"]
