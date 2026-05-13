"""Wyckoff round-trip acceptance (spec §11.1: ≥97% on 1000 MP-20 samples)."""

from __future__ import annotations

import os
import random

import pytest
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure

from matrl.wyckoff.parse import wyckoff_to_structure
from matrl.wyckoff.serialize import structure_to_wyckoff_text


def test_roundtrip_na_cl_rocksalt():
    s = Structure.from_spacegroup(
        225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]]
    )
    text = structure_to_wyckoff_text(s)
    s2 = wyckoff_to_structure(text)
    assert StructureMatcher().fit(s, s2)


@pytest.mark.integration
@pytest.mark.parametrize("n_samples", [1000])
def test_roundtrip_mp20_train(n_samples: int):
    """Requires HF dataset access and network."""
    from datasets import load_dataset

    from matrl.data.targets import DEFAULT_MP20_DATASET, row_to_structure

    ds_id = os.environ.get("MATRL_MP20_DATASET", DEFAULT_MP20_DATASET)
    ds = load_dataset(ds_id, split="train", trust_remote_code=False)
    rng = random.Random(0)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    matcher = StructureMatcher()
    ok = 0
    tried = 0
    for i in idxs:
        if tried >= n_samples:
            break
        tried += 1
        try:
            struct = row_to_structure(ds[i])
        except Exception:
            continue
        if len(struct) > 20:
            continue
        try:
            w = structure_to_wyckoff_text(struct)
            s2 = wyckoff_to_structure(w)
        except Exception:
            continue
        if matcher.fit(struct, s2):
            ok += 1
    rate = ok / tried if tried else 0.0
    assert rate >= 0.97, f"round-trip pass rate {rate:.3f} below 0.97 ({ok}/{tried})"
