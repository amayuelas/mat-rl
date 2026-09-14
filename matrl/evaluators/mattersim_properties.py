"""In-process MatterSim property predictors.

The optional MatterSim stack is imported only when these evaluators are built.
Models are loaded once and guarded because rollout tool calls are concurrent.

Each model owns its lock. They used to share one, which serialized every
property call in the process: a band-gap call (~0.1 s) queued behind whatever
elastic workflow (~1-5 s) any other rollout happened to be running, and with
one env process serving many concurrent rollouts that cost compounds. The lock
protects a model's own mutable state (the band-gap forward hook stashes the
graph embedding on the instance), which is per-model, not global.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pymatgen.core import Structure


def _device() -> str:
    configured = os.environ.get("MATRL_PROPERTY_DEVICE", "").strip()
    if configured:
        return configured
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class BandGapEvaluator:
    """Fine-tuned MatterSim backbone with a scalar band-gap head."""

    def __init__(
        self,
        checkpoint: str | os.PathLike[str],
        device: str | None = None,
        lock: asyncio.Lock | None = None,
    ):
        import torch
        import torch.nn as nn
        from mattersim.forcefield.potential import Potential

        self.device = device or _device()
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"band-gap checkpoint not found: {path}")

        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        backbone = Potential.from_checkpoint(
            load_path=None, device=self.device, load_training_state=False
        ).model
        backbone.load_state_dict(ckpt["backbone_state_dict"], strict=False)
        units = backbone.model_args["units"]
        head = nn.Sequential(nn.Linear(units, units), nn.SiLU(), nn.Linear(units, 1))
        head.load_state_dict(ckpt["head_state_dict"])

        self._backbone = backbone.to(self.device).eval()
        self._head = head.to(self.device).eval()
        self._embedding = None
        self._hook = self._backbone.graph_conv[-1].register_forward_hook(
            self._capture_embedding
        )
        from mattersim.datasets.utils.convertor import GraphConvertor

        self._convertor = GraphConvertor(
            model_type="m3gnet",
            twobody_cutoff=5.0,
            has_threebody=True,
            threebody_cutoff=4.0,
        )
        self._lock = lock or asyncio.Lock()

    def _capture_embedding(self, _module: Any, _inputs: Any, output: Any) -> None:
        self._embedding = output[0]

    def _calculate(self, structure: "Structure") -> float:
        import torch
        from mattersim.forcefield.potential import batch_to_dict
        from mattersim.utils.atoms_utils import AtomsAdaptor
        from torch_geometric.data import Batch
        from torch_runstats.scatter import scatter

        # MatterSim one-hot encodes Z on-device with num_classes = max_z + 1
        # (94). Z >= 95 does not raise here — it trips a CUDA assert that
        # poisons the context, so every later call in the process fails while
        # /health still answers. That silently zeroed band_gap_target for
        # steps 60-115 of the 9B v2 RL run (2026-09-12). Refuse before the GPU.
        max_z = int(self._backbone.max_z)
        unsupported = sorted({z for z in structure.atomic_numbers if not 1 <= z <= max_z})
        if unsupported:
            raise ValueError(
                f"unsupported atomic numbers {unsupported} (MatterSim max_z={max_z})"
            )
        graph = self._convertor.convert(
            AtomsAdaptor.from_pymatgen_structure(structure)
        )
        if graph is None:
            raise ValueError("could not convert structure to a MatterSim graph")
        batch = Batch.from_data_list([graph]).to(self.device)
        with torch.inference_mode():
            data = batch_to_dict(batch, device=self.device)
            self._backbone(data)
            embedding = self._embedding
            if embedding is None:
                raise RuntimeError("MatterSim backbone produced no graph embedding")
            pooled = scatter(
                embedding,
                data["batch"],
                dim=0,
                dim_size=int(data["num_graphs"]),
                reduce="sum",
            )
            counts = scatter(
                torch.ones(embedding.shape[0], device=embedding.device),
                data["batch"],
                dim=0,
                dim_size=int(data["num_graphs"]),
                reduce="sum",
            ).clamp(min=1)
            pooled = pooled / counts.unsqueeze(-1)
            return float(self._head(pooled).squeeze(-1)[0].item())

    def predict(self, structure: "Structure") -> float:
        """Blocking single prediction. Callers that own their own serialization
        (scripts/band_gap_server.py holds a process-wide lock) use this;
        in-process callers should use ``score``."""
        return self._calculate(structure)

    async def score(self, structure: "Structure") -> dict[str, float]:
        async with self._lock:
            value = await asyncio.to_thread(self._calculate, structure)
        return {"band_gap_ev": value}


class BulkModulusEvaluator:
    """Hill bulk modulus from a MatterSim elastic-response workflow."""

    def __init__(
        self, device: str | None = None, lock: asyncio.Lock | None = None
    ):
        from mattersim.forcefield import MatterSimCalculator

        self._calculator = MatterSimCalculator(device=device or _device())
        self._lock = lock or asyncio.Lock()

    def _calculate(self, structure: "Structure") -> float:
        from atomistics.calculators.ase import evaluate_with_ase
        from atomistics.workflows import ElasticMatrixWorkflow

        workflow = ElasticMatrixWorkflow(
            structure=structure.to_ase_atoms(),
            num_of_point=5,
            eps_range=0.005,
            sqrt_eta=True,
            fit_order=2,
        )
        structures = workflow.generate_structures()
        evaluated = evaluate_with_ase(
            task_dict=structures, ase_calculator=self._calculator
        )
        elastic = workflow.analyse_structures(output_dict=evaluated)
        return float(elastic["bulkmodul_hill"])

    async def score(self, structure: "Structure") -> dict[str, float]:
        async with self._lock:
            value = await asyncio.to_thread(self._calculate, structure)
        return {"bulk_modulus_gpa": value}


def build_property_evaluators(reward_engine: Any = None) -> tuple[Any, Any]:
    """Build the (band gap, bulk modulus) evaluators backing the property tools.

    ``reward_engine`` is what ``build_reward_engine()`` returned for this run.
    When it can serve raw total energies (remote MLIP or local CHGNet), the
    bulk modulus is fitted from ITS energy surface rather than MatterSim's:
    the tool strains the structure that same engine relaxed, and a modulus fit
    with a different potential describes a different material than the one the
    reward pays on. MatterSim stays the fallback for callers without an engine
    (offline tooling, notebooks) and is reported as such.
    """
    device = _device()
    # The band-gap head has no MLIP counterpart — no reward engine predicts
    # band gaps — so it stays MatterSim. Consistency for it is about geometry,
    # which it already gets: the tool feeds it the engine-relaxed structure.
    # In-process or over HTTP depending on MATRL_BAND_GAP_URL; the served form
    # is what a mace-torch training env can actually run (e3nn pin).
    from matrl.evaluators.remote_band_gap import build_band_gap_evaluator

    band_gap = build_band_gap_evaluator(device)

    from matrl.evaluators.elastic import (
        MLIPBulkModulusEvaluator,
        engine_supports_elastic,
    )

    if engine_supports_elastic(reward_engine):
        bulk_modulus = MLIPBulkModulusEvaluator(reward_engine)
        print(
            "[matrl env] bulk-modulus tool: elastic workflow on the reward "
            f"engine ({bulk_modulus.backend})",
            flush=True,
        )
    else:
        bulk_modulus = BulkModulusEvaluator(device, asyncio.Lock())
        print(
            "[matrl env] bulk-modulus tool: MatterSim fallback — reward engine "
            f"{type(reward_engine).__name__} has no total_energies(), so this "
            "number comes from a different potential than the reward",
            flush=True,
        )
    return band_gap, bulk_modulus
