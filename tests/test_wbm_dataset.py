"""WBM OOD dataset builder (parquet)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pymatgen.core import Lattice, Structure

from matrl.data.targets import (
    build_wbm_test_set,
    wbm_steps_from_env,
    wbm_substitution_step,
)


def test_wbm_substitution_step():
    assert wbm_substitution_step("wbm-3-70804") == 3
    assert wbm_substitution_step("mp-123") is None


def test_wbm_steps_from_env_comma(monkeypatch):
    monkeypatch.setenv("MATRL_WBM_STEPS", "4,5")
    assert wbm_steps_from_env() == [4, 5]


def test_wbm_steps_from_env_range(monkeypatch):
    monkeypatch.setenv("MATRL_WBM_STEPS", "3-5")
    assert wbm_steps_from_env() == [3, 4, 5]


def test_build_wbm_test_set_minimal_parquet(tmp_path: Path):
    s = Structure.from_spacegroup(
        225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]]
    )
    row = {
        "material_id": "wbm-1-1",
        "initial_structure": json.dumps(s.as_dict()),
    }
    p = tmp_path / "wbm.parquet"
    import pandas as pd

    pd.DataFrame([row]).to_parquet(p)
    ds = build_wbm_test_set(str(p), n=10, seed=0, max_atoms=20)
    assert len(ds) == 1
    assert json.loads(ds[0]["info"])["split_source"] == "wbm_ood"


def test_build_wbm_test_set_filters_step(tmp_path: Path):
    s = Structure.from_spacegroup(
        225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]]
    )
    rows = [
        {"material_id": "wbm-1-1", "initial_structure": json.dumps(s.as_dict())},
        {"material_id": "wbm-5-1", "initial_structure": json.dumps(s.as_dict())},
    ]
    p = tmp_path / "wbm2.parquet"
    import pandas as pd

    pd.DataFrame(rows).to_parquet(p)
    ds = build_wbm_test_set(str(p), n=10, seed=0, wbm_steps=[5])
    assert len(ds) == 1
