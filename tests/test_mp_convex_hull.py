from __future__ import annotations

import gzip
import pickle
from types import SimpleNamespace

import pytest
from pymatgen.core import Lattice, Structure

from matrl.evaluators.mp_convex_hull import MPConvexHullCache


def test_phase_diagram_is_loaded_once_from_frozen_pickle(tmp_path, capsys):
    path = tmp_path / "phase-diagram.pkl.gz"
    expected = SimpleNamespace(all_entries=[1, 2, 3])
    with gzip.open(path, "wb") as handle:
        pickle.dump(expected, handle)

    hull = MPConvexHullCache(phase_diagram_path=path)
    first = hull.phase_diagram()
    second = hull.phase_diagram()

    assert first is second
    assert first.all_entries == [1, 2, 3]
    output = capsys.readouterr().out
    assert output.count("loading frozen MP phase diagram") == 1
    assert "with 3 entries" in output


def test_candidate_entry_uses_mp_relax_set_hubbards(monkeypatch):
    structure = Structure(
        Lattice.cubic(5.0),
        ["Fe", "Fe", "O", "O", "O"],
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
        ],
    )
    hull = MPConvexHullCache(phase_diagram=SimpleNamespace())
    processed = []

    class FakeCompatibility:
        def process_entry(self, entry, inplace):
            processed.append((entry, inplace))
            return entry

    monkeypatch.setattr(hull, "_compatibility", FakeCompatibility())

    entry = hull.corrected_entry(structure, -25.0)

    assert processed == [(entry, True)]
    assert entry.parameters["run_type"] == "GGA+U"
    assert entry.parameters["is_hubbard"] is True
    assert entry.parameters["hubbards"]["Fe"] > 0
    assert entry.energy == pytest.approx(-25.0)


def test_score_reuses_one_corrected_entry_for_both_hull_values(monkeypatch):
    entry = object()
    calls = []

    class FakePhaseDiagram:
        def get_form_energy_per_atom(self, seen):
            calls.append(("formation", seen))
            return -1.25

        def get_e_above_hull(self, seen, allow_negative):
            calls.append(("hull", seen, allow_negative))
            return 0.04

    hull = MPConvexHullCache(phase_diagram=FakePhaseDiagram())
    monkeypatch.setattr(hull, "corrected_entry", lambda structure, energy: entry)

    assert hull.score(object(), -10.0) == pytest.approx((-1.25, 0.04))
    assert calls == [("formation", entry), ("hull", entry, True)]
