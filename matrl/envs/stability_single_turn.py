"""Single-turn stability inverse design (verifiers SingleTurnEnv)."""

from __future__ import annotations

import os
from typing import Any

import verifiers as vf

from matrl.data.targets import (
    DEFAULT_WBM_MAX_ATOMS,
    SYSTEM_PROMPT,
    build_mp20_dataset,
    build_wbm_test_set,
    wbm_steps_from_env,
)
from matrl.evaluators.chgnet_wrapper import build_chgnet
from matrl.evaluators.mace_wrapper import build_mace
from matrl.evaluators.reference_db import build_ref_db
from matrl.rubrics.stability import (
    group_uniqueness,
    mace_consistency,
    novelty_reward,
    stability_reward,
    validity_reward,
)


def load_environment(
    split: str = "train",
    eval_split: str = "val",
    wbm_parquet: str | None = None,
    wbm_n: int | None = None,
    wbm_seed: int | None = None,
    wbm_max_atoms: int | None = None,
    wbm_steps: list[int] | None = None,
    max_train_rows: int | None = None,
    max_eval_rows: int | None = None,
    **kwargs: Any,
) -> vf.Environment:
    chgnet = build_chgnet()
    mace = build_mace()
    ref_db = build_ref_db()

    # Pass train as a builder so verifiers defers the ~36k-CIF parse until
    # something actually calls get_dataset() (i.e., SFT/RL). vf-eval only
    # touches eval_dataset, so this skips minutes of init time on pure evals.
    def _build_train_dataset():
        return build_mp20_dataset(split=split, max_rows=max_train_rows)

    if wbm_parquet is not None:
        wbm_path = str(wbm_parquet).strip()
        wbm_path = os.path.expanduser(os.path.expandvars(wbm_path)) if wbm_path else None
    else:
        raw = os.environ.get("MATRL_WBM_PARQUET", "").strip()
        wbm_path = os.path.expanduser(os.path.expandvars(raw)) if raw else None

    if wbm_path:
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
        eval_dataset = build_mp20_dataset(split=eval_split, max_rows=max_eval_rows)

    parser = vf.XMLParser(["reasoning", "structure"], answer_field="structure")

    rubric = vf.Rubric(
        funcs=[
            validity_reward,
            stability_reward,
            novelty_reward,
            mace_consistency,
            group_uniqueness,
        ],
        weights=[1.0, 2.0, 0.5, 1.0, 0.3],
        parser=parser,
    )
    rubric.add_class_object("chgnet", chgnet)
    rubric.add_class_object("mace", mace)
    rubric.add_class_object("ref_db", ref_db)
    rubric.add_metric(parser.get_format_reward_func())

    return vf.SingleTurnEnv(
        dataset=_build_train_dataset,
        eval_dataset=eval_dataset,
        rubric=rubric,
        parser=parser,
        system_prompt=SYSTEM_PROMPT,
        **kwargs,
    )
