"""Tests for PLaID-aligned S.U.N. offline metrics."""

from __future__ import annotations

from pymatgen.core import Lattice, Structure

from matrl.metrics.sun import StructureRecord, compute_sun_metrics


def _cube(formula_elements, a=5.0) -> Structure:
    return Structure.from_spacegroup(
        225, Lattice.cubic(a), formula_elements, [[0, 0, 0], [0.5, 0, 0]]
    )


def test_sun_all_stable_unique_novel():
    s1 = _cube(["Na", "Cl"], 5.64)
    s2 = _cube(["K", "Br"], 6.6)
    records = [
        StructureRecord(s1, e_above_hull=0.0),
        StructureRecord(s2, e_above_hull=0.0),
    ]
    m = compute_sun_metrics(records, train_structures=[])
    assert m.n_stable == 2
    assert m.n_unique == 2
    assert m.n_novel == 2
    assert m.n_sun == 2


def test_sun_duplicate_collapses_count():
    s = _cube(["Na", "Cl"], 5.64)
    records = [
        StructureRecord(s.copy(), e_above_hull=0.0),
        StructureRecord(s.copy(), e_above_hull=0.0),
    ]
    m = compute_sun_metrics(records, train_structures=[])
    assert m.n_stable == 2
    assert m.n_unique == 1  # one representative per duplicate class
    assert m.n_sun == 1


def test_unstable_excluded():
    s = _cube(["Na", "Cl"], 5.64)
    records = [StructureRecord(s, e_above_hull=0.5)]
    m = compute_sun_metrics(records, train_structures=[])
    assert m.n_stable == 0
    assert m.n_sun == 0
