"""MLIPBulkModulusEvaluator: the elastic fit runs on the reward engine's energies.

No MLIP and no MatterSim here — ASE's built-in EMT stands in for the potential,
which lets the same physics be computed two ways: through the reference
`evaluate_with_ase` path and through our engine path. Agreement between them is
the point: it proves the strain-label -> energy plumbing is faithful, so a real
MLIP's energies land in the fit exactly where MatterSim's used to.
"""

from __future__ import annotations

from typing import Any

import pytest
from pymatgen.core import Lattice, Structure

from matrl.evaluators.elastic import (
    MLIPBulkModulusEvaluator,
    engine_supports_elastic,
)


def _cu() -> Structure:
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.61), ["Cu"], [[0, 0, 0]])


class _EMTEngine:
    """Reward-engine shape (`total_energies`) backed by ASE's EMT."""

    backend = "emt"

    def __init__(self, drop: set[int] | None = None) -> None:
        self.drop = drop or set()
        self.batches: list[int] = []

    async def total_energies(self, structures: list[Structure]) -> list[float | None]:
        from ase.calculators.emt import EMT

        self.batches.append(len(structures))
        out: list[float | None] = []
        for i, structure in enumerate(structures):
            if i in self.drop:
                out.append(None)
                continue
            atoms = structure.to_ase_atoms()
            atoms.calc = EMT()
            out.append(float(atoms.get_potential_energy()))
        return out


def _reference_bulk_modulus(structure: Structure) -> float:
    """Same workflow through atomistics' own ASE driver."""
    from ase.calculators.emt import EMT
    from atomistics.calculators.ase import evaluate_with_ase
    from atomistics.workflows import ElasticMatrixWorkflow

    workflow = ElasticMatrixWorkflow(
        structure=structure.to_ase_atoms(),
        num_of_point=5,
        eps_range=0.005,
        sqrt_eta=True,
        fit_order=2,
    )
    evaluated = evaluate_with_ase(
        task_dict=workflow.generate_structures(), ase_calculator=EMT()
    )
    return float(workflow.analyse_structures(output_dict=evaluated)["bulkmodul_hill"])


@pytest.mark.asyncio
async def test_engine_path_matches_the_reference_ase_workflow():
    engine = _EMTEngine()
    got = await MLIPBulkModulusEvaluator(engine).score(_cu())
    expected = _reference_bulk_modulus(_cu())

    assert got["bulk_modulus_gpa"] == pytest.approx(expected, rel=1e-6)
    # EMT copper: the fit is a real modulus, not an artifact of the plumbing.
    assert 100.0 < got["bulk_modulus_gpa"] < 180.0
    # Provenance travels with the number, so a rollout record says which
    # potential produced it.
    assert got["mlip"] == "emt"


@pytest.mark.asyncio
async def test_strain_set_goes_out_as_one_batch():
    """Batching is what makes this affordable against a remote MLIP."""
    engine = _EMTEngine()
    await MLIPBulkModulusEvaluator(engine).score(_cu())

    assert len(engine.batches) == 1
    assert engine.batches[0] > 1


@pytest.mark.asyncio
async def test_missing_energies_refuse_the_fit():
    """A hole in the strain set biases the polynomial — fail loudly instead."""
    engine = _EMTEngine(drop={3})
    with pytest.raises(RuntimeError, match="no energy for 1/"):
        await MLIPBulkModulusEvaluator(engine).score(_cu())


def test_engine_capability_probe():
    class _NoEnergies:
        async def score(self, structure: Any) -> dict:
            return {}

    assert engine_supports_elastic(_EMTEngine())
    assert not engine_supports_elastic(_NoEnergies())
    assert not engine_supports_elastic(None)
    with pytest.raises(TypeError, match="total_energies"):
        MLIPBulkModulusEvaluator(_NoEnergies())


@pytest.mark.asyncio
async def test_reward_engines_expose_the_energy_contract():
    """Both engines `build_reward_engine()` can return must satisfy it."""
    from matrl.evaluators.chgnet_wrapper import CHGNetEvaluator
    from matrl.evaluators.remote_mlip import RemoteMLIPEvaluator

    for cls in (CHGNetEvaluator, RemoteMLIPEvaluator):
        assert callable(getattr(cls, "total_energies", None)), cls.__name__
