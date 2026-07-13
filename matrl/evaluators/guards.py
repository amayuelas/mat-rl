"""Shared pathological-cell guard + CUDA recovery for MLIP evaluators.

Model-generated structures (especially at high sampling temperature) can
parse into cells whose neighbor/line graphs allocate tens of GB: many atoms,
super-dense packing, or absurd lattices. One such allocation can OOM the
reward GPU, and without cache recovery every subsequent cuBLAS handle
creation fails (observed 2026-07-13: GPU-7 poisoned ~15 steps into ST RL,
zeroing stability rewards while training continued).

Thresholds mirror scripts/sun_from_eval.py's eval-side guard.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

MAX_ATOMS = 100          # MP-20/discovery cells are <=~50
MAX_VOL_PER_ATOM = 300.0  # huge-volume / isolated atoms
MIN_VOL_PER_ATOM = 3.0    # super-dense: neighbor-graph blowup
MAX_LATTICE_ABC = 50.0    # absurd lattice parameter


def pathological_cell(structure: Any) -> bool:
    """True if the cell should not be given to an MLIP at all."""
    if structure is None:
        return True
    try:
        n = len(structure)
        if n == 0 or n > MAX_ATOMS:
            return True
        vpa = structure.volume / n
        if vpa > MAX_VOL_PER_ATOM or vpa < MIN_VOL_PER_ATOM:
            return True
        if max(structure.lattice.abc) > MAX_LATTICE_ABC:
            return True
    except Exception:
        return True
    return False


def recover_cuda_after(exc: Exception) -> None:
    """Free cached CUDA memory after a CUDA-flavored failure so one blown
    allocation doesn't poison every subsequent evaluator call."""
    if "CUDA" not in str(exc) and "CUBLAS" not in str(exc):
        return
    try:
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()
        logger.warning("CUDA error in evaluator — emptied CUDA cache to recover")
    except Exception:  # torch absent or no cuda — nothing to do
        pass
