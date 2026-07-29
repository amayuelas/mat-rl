"""Application eval tracks. First application: lead-free perovskite discovery.

Objective (2026-07, project decision): identify candidate materials whose
predicted band gaps match those of known lead-containing perovskites, under
the strict constraint that candidates contain NO lead. Success metric: band
gap within ±``tolerance`` eV of the reference target (plus the standard
S.U.N. metrics on the same rollouts).

Band-gap scale: both the reference targets and the generated candidates are
scored with the SAME surrogate (matgl ``MEGNet-BandGap-mfi-MP-2019.4.1``,
PBE fidelity — see ``scripts/pb_free_perovskite_eval.py``). Same-model
differences cancel the surrogate's systematic bias, which is what makes a
±0.2 eV tolerance meaningful; the surrogate's ABSOLUTE error vs DFT is
~0.3 eV, so never compare a surrogate candidate gap against a DFT reference
number directly. Additional properties (e.g. optical absorption) are out of
scope: they are not represented in the MP-20 training data.

Reference table: built once by ``scripts/pb_free_perovskite_eval.py
--build-refs`` (ReferenceDB structures -> surrogate gaps) and cached as JSON;
``build_pb_free_perovskite_eval_set`` reads the cache so dataset construction
needs neither network nor the matgl venv.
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
# MAPbX3), spanning ~1.5-2.3 eV on the surrogate-PBE scale. The oxide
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
# physically (I 1.50 < Br 2.16 < Cl 2.28 eV). Recorded in the reference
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
            "(needs the band-gap venv: bash scripts/setup_band_gap_env.sh)"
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

    ``references`` rows need ``formula`` and ``band_gap`` (eV, surrogate-PBE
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
