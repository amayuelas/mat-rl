"""Application eval tracks. First application: lead-free perovskite discovery.

Objective (2026-07, project decision): identify candidate materials whose
predicted band gaps match those of known lead-containing perovskites, under
the strict constraint that candidates contain NO lead. Success criteria and
the minimum report: docs/PB_FREE_PEROVSKITE_PROTOCOL.md.

Band-gap scale: candidates are predicted in-episode by the MatterSim head
(``weights/band_gap.pt``, served by scripts/band_gap_server.py). The cached
reference table is the one of the reported run and holds MEGNet predictions;
rebuild it with ``--build-refs`` to put the targets on the MatterSim scale, so
that the predictor's systematic bias cancels in the difference. Never compare a
predicted gap against a DFT or experimental number.

Reference table: cached JSON, rebuilt with ``scripts/pb_free_perovskite_eval.py
--build-refs`` against a running band-gap server, so dataset construction
needs neither network nor MatterSim.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from datasets import Dataset

logger = logging.getLogger(__name__)

# Known Pb-containing perovskites used as band-gap targets: the inorganic
# halide trio (CsPbX3, the photovoltaic family — inorganic analogs of
# MAPbX3), spanning ~1.5-2.3 eV (MEGNet) or ~1.4-2.2 eV (MatterSim). The oxide
# ferroelectrics (PbTiO3/PbZrO3) are absent from the reference DB snapshot
# (checked 2026-07: 198/105 Pb-Ti-O / Pb-Zr-O chemsys rows, zero exact
# formula matches) — add explicit reference rows if you need them.
PB_PEROVSKITE_REFERENCE_FORMULAS = [
    "CsPbI3",
    "CsPbBr3",
    "CsPbCl3",
]

# Spacegroup preference when a reference formula has several polymorphs in
# the reference DB. Cubic aristotype (Pm-3m, 221) FIRST: every CsPbX3 has
# one, it is unambiguously the perovskite arrangement (Pnma 62 also matches
# the non-perovskite delta phase of CsPbI3), and the resulting targets order
# physically (I 1.41 < Br 1.74 < Cl 2.20 eV). Recorded in the reference
# table so the choice is auditable.
PEROVSKITE_SPACEGROUP_PREFERENCE = (221, 62, 140, 99, 127)

DEFAULT_TOLERANCE_EV = 0.2

PB_FREE_PEROVSKITE_TEMPLATE = (
    "Propose a thermodynamically stable, novel inorganic perovskite-type "
    "crystal structure (ABX3 stoichiometry) that contains NO lead (Pb). "
    "Target an electronic band gap of {gap:.2f} eV (within +/-{tol:.2f} eV), "
    "similar to {ref}, a known lead-containing perovskite. "
    "Maximum 20 atoms per primitive cell."
)


def default_reference_table_path() -> Path:
    root = os.environ.get("MATRL_CACHE_DIR", "cache")
    return Path(root) / "applications" / "pb_perovskite_refs.json"


def load_reference_table(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the cached reference table (formula, band_gap, spacegroup, ...).

    Raises with build instructions when missing — the table is a one-time
    artifact of ``scripts/pb_free_perovskite_eval.py --build-refs``.
    """
    p = Path(path) if path is not None else default_reference_table_path()
    if not p.is_file():
        raise FileNotFoundError(
            f"Pb-perovskite reference table not found: {p}. Build it once with\n"
            "  .venv/bin/python scripts/pb_free_perovskite_eval.py --build-refs\n"
            "(needs a band-gap server: scripts/band_gap_server.py, with "
            "MATRL_BAND_GAP_URL pointing at it)"
        )
    refs = json.loads(p.read_text())["references"]
    ok = [r for r in refs if r.get("band_gap") is not None]
    if not ok:
        raise ValueError(f"reference table {p} contains no usable band gaps")
    return ok


def build_pb_free_perovskite_eval_set(
    n_per_reference: int = 160,
    references: list[dict[str, Any]] | None = None,
    tolerance: float = DEFAULT_TOLERANCE_EV,
    seed: int = 0,
) -> Dataset:
    """Eval track: ``n_per_reference`` identical prompts per reference target.

    ``references`` rows need ``formula`` and ``band_gap`` (eV, MatterSim
    scale); omitted -> the cached table. Like the unconditional track, all
    within-target diversity comes from sampling; ``seed`` is recorded in
    ``info`` only.
    """
    refs = references if references is not None else load_reference_table()
    rows: list[dict[str, Any]] = []
    for ref in refs:
        gap = float(ref["band_gap"])
        formula = str(ref["formula"])
        prompt = PB_FREE_PEROVSKITE_TEMPLATE.format(
            gap=gap, tol=tolerance, ref=formula
        )
        info = {
            "target_type": "pb_free_perovskite",
            "forbidden_elements": ["Pb"],
            "target_band_gap": gap,
            "band_gap_tolerance": float(tolerance),
            "reference_formula": formula,
            "reference_mp_id": ref.get("mp_id"),
            "reference_spacegroup": ref.get("spacegroup_number"),
            "split_source": "application_pb_free_perovskite",
            "max_atoms": 20,
            "seed": seed,
        }
        row = {
            "prompt": [{"role": "user", "content": prompt}],
            "answer": "",
            "info": json.dumps(info),
        }
        rows.extend(dict(row) for _ in range(n_per_reference))
    logger.info(
        "build_pb_free_perovskite_eval_set: %d prompts (%d refs x %d)",
        len(rows), len(refs), n_per_reference,
    )
    return Dataset.from_list(rows)
