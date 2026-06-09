"""Verifiers entrypoint for the multi-turn MatRL agent env.

``prime eval run matrl-multiturn`` resolves env id ``matrl-multiturn`` to module
``matrl_multiturn`` per verifiers ``env_utils.load_environment``.
"""

from matrl.envs.stability_multi_turn import load_environment

__all__ = ["load_environment"]
