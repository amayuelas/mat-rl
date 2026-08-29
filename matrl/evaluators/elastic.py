"""Bulk modulus from the SAME MLIP that computes the training reward.

Why this exists: the elastic workflow fits a polynomial to the energies of
strained copies of a cell, so the number is only meaningful if (a) the cell
sits at a minimum of the potential doing the straining and (b) that potential
is the one the agent is actually paid on. The property tool hands it the
reward engine's relaxed structure, so straining it with a *different*
potential (MatterSim) would fit a curve around a point that is not that
potential's equilibrium — a bulk modulus for a material the reward never saw.

Only ``atomistics`` is needed here (no MatterSim, no e3nn), so this path runs
inside the production training environment.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)

# Matches the MatterSim reference implementation: +-0.5 % strain, 5 points per
# Lagrangian strain direction, quadratic fit.
NUM_OF_POINT = 5
EPS_RANGE = 0.005
FIT_ORDER = 2

# Equilibrium test tolerance, eV/atom. A cell sitting at a minimum of the
# potential cannot be lowered in energy by straining it, so if any strained
# copy comes out BELOW the unstrained one by more than this, the fit is being
# taken around a point that is not a minimum and the modulus it returns is not
# a modulus. The threshold is a numerical-noise allowance, not a physics knob:
# +-0.5% strain on a converged cell moves the energy by ~1e-3 eV/atom upward.
EQUILIBRIUM_TOL_EV_PER_ATOM = 1e-3


def engine_supports_elastic(engine: Any) -> bool:
    """Whether a reward engine can serve raw total energies for strained cells."""
    return callable(getattr(engine, "total_energies", None))


class MLIPBulkModulusEvaluator:
    """Hill bulk modulus (GPa) from the reward engine's own total energies.

    ``engine`` is the object ``build_reward_engine()`` returns — the remote
    MLIP in production, local CHGNet otherwise. Both batch internally
    (``RemoteMLIPEvaluator`` over HTTP, ``CHGNetEvaluator`` over its worker
    pool), so no lock is taken here: the ~13 strained single points of one call
    go out as one batch and concurrent rollouts stay concurrent.
    """

    def __init__(
        self,
        engine: Any,
        *,
        num_of_point: int = NUM_OF_POINT,
        eps_range: float = EPS_RANGE,
        fit_order: int = FIT_ORDER,
    ) -> None:
        if not engine_supports_elastic(engine):
            raise TypeError(
                f"{type(engine).__name__} has no total_energies(); it cannot "
                "back the bulk-modulus tool"
            )
        self._engine = engine
        self._num_of_point = int(num_of_point)
        self._eps_range = float(eps_range)
        self._fit_order = int(fit_order)

    @property
    def backend(self) -> str:
        return getattr(self._engine, "backend", None) or type(self._engine).__name__

    def _workflow(self, structure: "Structure"):
        from atomistics.workflows import ElasticMatrixWorkflow

        workflow = ElasticMatrixWorkflow(
            structure=structure.to_ase_atoms(),
            num_of_point=self._num_of_point,
            eps_range=self._eps_range,
            sqrt_eta=True,
            fit_order=self._fit_order,
        )
        tasks = workflow.generate_structures()["calc_energy"]
        return workflow, tasks

    async def score(self, structure: "Structure") -> dict[str, Any]:
        from pymatgen.io.ase import AseAtomsAdaptor

        workflow, tasks = await asyncio.to_thread(self._workflow, structure)
        labels = list(tasks)
        strained = [AseAtomsAdaptor.get_structure(tasks[label]) for label in labels]

        # The unstrained cell rides along in the same batch (one extra single
        # point on ~13) purely to make the equilibrium test below possible.
        energies = await self._engine.total_energies([structure, *strained])
        e_unstrained, energies = energies[0], energies[1:]
        missing = [label for label, e in zip(labels, energies) if e is None]
        if missing:
            # Partial energies would silently bias the fit, so refuse instead.
            # The tool layer turns this into an error dict and refunds the call.
            raise RuntimeError(
                f"{self.backend} returned no energy for {len(missing)}/"
                f"{len(labels)} strained cells (e.g. {missing[:3]})"
            )

        output = {"energy": {label: float(e) for label, e in zip(labels, energies)}}
        elastic = await asyncio.to_thread(workflow.analyse_structures, output)
        result = {
            "bulk_modulus_gpa": float(elastic["bulkmodul_hill"]),
            "mlip": self.backend,
        }
        result.update(self._equilibrium_check(e_unstrained, energies, len(structure)))
        return result

    @staticmethod
    def _equilibrium_check(
        e_unstrained: Any, strained: list[Any], n_atoms: int
    ) -> dict[str, Any]:
        """How far below the unstrained cell the strained ones fall.

        Reported, not raised: an off-equilibrium fit is a real number for a
        cell that is not at a minimum, which is meaningful to log and
        meaningless to pay for. The caller decides (the bulk-modulus reward
        refuses to score it; the in-rollout tool warns the agent).
        """
        if e_unstrained is None or not n_atoms:
            return {"off_equilibrium": None, "energy_drop_ev_per_atom": None}
        try:
            e0 = float(e_unstrained)
            drop = (e0 - min(float(e) for e in strained)) / n_atoms
        except (TypeError, ValueError):
            return {"off_equilibrium": None, "energy_drop_ev_per_atom": None}
        if drop != drop:  # NaN
            return {"off_equilibrium": None, "energy_drop_ev_per_atom": None}
        return {
            "off_equilibrium": drop > EQUILIBRIUM_TOL_EV_PER_ATOM,
            "energy_drop_ev_per_atom": max(0.0, drop),
        }
