"""Single-turn stability inverse design (verifiers SingleTurnEnv)."""

from __future__ import annotations

import logging
import os
from typing import Any

import verifiers as vf

from matrl.data.targets import (
    DEFAULT_WBM_MAX_ATOMS,
    SYSTEM_PROMPT,
    build_mp20_dataset,
    build_unconditional_eval_set,
    build_wbm_test_set,
    wbm_steps_from_env,
)
from matrl.evaluators.mace_wrapper import build_mace
from matrl.evaluators.remote_mlip import RemoteMLIPEvaluator, build_reward_engine
from matrl.evaluators.reference_db import build_ref_db
from matrl.rubrics.builder import build_phase1_rubric

logger = logging.getLogger(__name__)


def load_environment(
    split: str = "train",
    eval_split: str = "val",
    formula_frac: float = 0.2,
    unconditional_frac: float = 0.0,
    dataset_seed: int = 0,
    band_gap_frac: float = 0.0,
    bulk_modulus_frac: float = 0.0,
    band_gap_bin_name: str | None = None,
    bulk_modulus_threshold_gpa: float | None = None,
    unconditional_eval_n: int | None = None,
    pb_free_perovskite_eval_n: int | None = None,
    wbm_parquet: str | None = None,
    wbm_n: int | None = None,
    wbm_seed: int | None = None,
    wbm_max_atoms: int | None = None,
    wbm_steps: list[int] | None = None,
    max_train_rows: int | None = None,
    max_eval_rows: int | None = None,
    eval_row_offset: int = 0,
    rubric_weight_overrides: dict[str, float] | None = None,
    sun_gated_stability: bool = False,
    relaxed_ensemble_stability: bool = False,
    honest_stability: bool = False,
    **kwargs: Any,
) -> vf.Environment:
    vf.ensure_keys(["MP_API_KEY"])

    # ONE shared selection path for the reward engine (equflashv2 remote vs
    # local CHGNet) — see build_reward_engine: matched-pair ST/MT runs must
    # never diverge here, and EXPECT_BACKEND without a URL fails the launch.
    chgnet = build_reward_engine()
    # Honest scoring through the remote reward MLIP has no MACE component.
    # Keep MACE construction unchanged for legacy/local and ensemble modes.
    if honest_stability and isinstance(chgnet, RemoteMLIPEvaluator):
        mace = None
        print(
            "[matrl env] MACE disabled: honest reward is using the remote MLIP",
            flush=True,
        )
    else:
        mace = build_mace()
    ref_db = build_ref_db()

    def _build_train_dataset():
        return build_mp20_dataset(
            split=split,
            formula_frac=formula_frac,
            seed=dataset_seed,
            unconditional_frac=unconditional_frac,
            band_gap_frac=band_gap_frac,
            bulk_modulus_frac=bulk_modulus_frac,
            band_gap_bin_name=band_gap_bin_name,
            bulk_modulus_threshold_gpa=bulk_modulus_threshold_gpa,
            max_rows=max_train_rows,
        )

    if wbm_parquet is not None:
        wbm_path = str(wbm_parquet).strip()
        wbm_path = os.path.expanduser(os.path.expandvars(wbm_path)) if wbm_path else None
    else:
        raw = os.environ.get("MATRL_WBM_PARQUET", "").strip()
        wbm_path = os.path.expanduser(os.path.expandvars(raw)) if raw else None

    if pb_free_perovskite_eval_n is not None:
        # Application eval track (lead-free perovskites, README
        # "Application: lead-free perovskites"): n prompts per Pb-reference
        # target; needs the cached reference table (--build-refs).
        from matrl.data.applications import build_pb_free_perovskite_eval_set
        eval_dataset = build_pb_free_perovskite_eval_set(
            n_per_reference=pb_free_perovskite_eval_n
        )
    elif unconditional_eval_n is not None:
        # Unconditional eval track (free-discovery / mSUN): n identical bare
        # prompts; takes precedence over WBM / MP-20 eval selection.
        eval_dataset = build_unconditional_eval_set(n=unconditional_eval_n)
    elif wbm_path:
        if not os.path.isfile(wbm_path):
            raise FileNotFoundError(
                f"WBM OOD parquet not found ({wbm_path!r}). "
                "Unset MATRL_WBM_PARQUET or pass a valid path to wbm_parquet."
            )
        steps_eff = wbm_steps if wbm_steps is not None else wbm_steps_from_env()
        n_eff = wbm_n if wbm_n is not None else int(os.environ.get("MATRL_WBM_N", "1000"))
        seed_eff = wbm_seed if wbm_seed is not None else int(
            os.environ.get("MATRL_WBM_SEED", "0")
        )
        max_atom_eff = (
            wbm_max_atoms
            if wbm_max_atoms is not None
            else int(os.environ.get("MATRL_WBM_MAX_ATOMS", str(DEFAULT_WBM_MAX_ATOMS)))
        )
        eval_dataset = build_wbm_test_set(
            wbm_path,
            n=n_eff,
            seed=seed_eff,
            max_atoms=max_atom_eff,
            wbm_steps=steps_eff,
        )
    else:
        # Fractions default to the historical eval mix (0.2 / 0.0); pass them
        # explicitly only for train-split trace distillation (plan §7.2).
        eval_dataset = build_mp20_dataset(
            split=eval_split,
            formula_frac=formula_frac,
            seed=dataset_seed,
            unconditional_frac=unconditional_frac,
            band_gap_frac=band_gap_frac,
            bulk_modulus_frac=bulk_modulus_frac,
            band_gap_bin_name=band_gap_bin_name,
            bulk_modulus_threshold_gpa=bulk_modulus_threshold_gpa,
            max_rows=max_eval_rows,
        )

    if eval_row_offset:
        # Skip the prompts an earlier run already used, so a second lane
        # complements it instead of repeating it — see the same block in
        # stability_multi_turn.py. Declared explicitly rather than left to
        # **kwargs below: swallowed there it would silently regenerate rows
        # 0..n-1 and look like a successful complement.
        if eval_row_offset >= len(eval_dataset):
            raise ValueError(
                f"eval_row_offset={eval_row_offset} is past the end of the eval "
                f"set ({len(eval_dataset)} rows)"
            )
        eval_dataset = eval_dataset.select(range(eval_row_offset, len(eval_dataset)))

    parser = vf.XMLParser(["reasoning", "structure"], answer_field="structure")
    rubric = build_phase1_rubric(
        chgnet=chgnet,
        mace=mace,
        ref_db=ref_db,
        parser=parser,
        weight_overrides=rubric_weight_overrides,
        sun_gated_stability=sun_gated_stability,
        relaxed_ensemble_stability=relaxed_ensemble_stability,
        honest_stability=honest_stability,
    )

    return vf.SingleTurnEnv(
        dataset=_build_train_dataset,
        eval_dataset=eval_dataset,
        rubric=rubric,
        parser=parser,
        system_prompt=SYSTEM_PROMPT,
        **kwargs,
    )
