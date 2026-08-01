"""Smoke import / load_environment without heavy models (monkeypatch)."""

from __future__ import annotations

from typing import Any

import pytest


from datasets import Dataset


class _Dummy:
    async def score(self, structure: Any) -> dict[str, Any]:
        return {
            "formation_energy": -1.0,
            "e_above_hull": 0.02,
            "valid": True,
        }


class _DummyMace:
    async def score(self, structure: Any) -> dict[str, Any]:
        return {"formation_energy": -1.0}


class _DummyRef:
    async def max_similarity(self, structure):
        return 0.0, None

    async def lookup(self, formula: str):
        return []


def test_load_environment_smoke(monkeypatch):
    import matrl.envs.stability_single_turn as t0

    monkeypatch.setenv("MP_API_KEY", "test-key")
    monkeypatch.delenv("MATRL_WBM_PARQUET", raising=False)
    def _tiny(**kwargs):
        return Dataset.from_list(
            [
                {
                    "prompt": [{"role": "user", "content": "test prompt"}],
                    "answer": "",
                    "info": "{}",
                }
            ]
        )

    monkeypatch.setattr(t0, "build_mp20_dataset", _tiny)
    monkeypatch.setattr(t0, "build_wbm_test_set", _tiny)
    monkeypatch.setattr(t0, "build_reward_engine", lambda: _Dummy())
    monkeypatch.setattr(t0, "build_mace", lambda: _DummyMace())
    monkeypatch.setattr(t0, "build_ref_db", lambda: _DummyRef())

    env = t0.load_environment(max_train_rows=5, max_eval_rows=3)
    assert env is not None
    assert env.eval_dataset is not None
    assert len(env.eval_dataset) <= 5


def test_remote_honest_environment_does_not_build_mace(monkeypatch):
    import matrl.envs.stability_single_turn as t0

    monkeypatch.setenv("MP_API_KEY", "test-key")
    monkeypatch.delenv("MATRL_WBM_PARQUET", raising=False)
    tiny = Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": "test"}],
                "answer": "",
                "info": "{}",
            }
        ]
    )
    remote = _Dummy()
    monkeypatch.setattr(t0, "RemoteMLIPEvaluator", _Dummy)
    monkeypatch.setattr(t0, "build_reward_engine", lambda: remote)
    monkeypatch.setattr(
        t0,
        "build_mace",
        lambda: (_ for _ in ()).throw(AssertionError("MACE must stay disabled")),
    )
    monkeypatch.setattr(t0, "build_ref_db", lambda: _DummyRef())
    monkeypatch.setattr(t0, "build_mp20_dataset", lambda **kwargs: tiny)
    monkeypatch.setattr(t0, "build_wbm_test_set", lambda **kwargs: tiny)

    env = t0.load_environment(
        honest_stability=True,
        max_train_rows=1,
        max_eval_rows=1,
    )

    assert env is not None
