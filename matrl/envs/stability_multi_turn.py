"""Multi-turn stability inverse design (verifiers StatefulToolEnv).

May 26: five tools (retrieve / propose / substitute / evaluate / submit) and
phase-1 stability-first rubric.
"""

from __future__ import annotations

import os
from typing import Any

import verifiers as vf

from matrl.data.targets import (
    DEFAULT_WBM_MAX_ATOMS,
    SYSTEM_PROMPT_MULTITURN,
    build_mp20_dataset,
    build_wbm_test_set,
    wbm_steps_from_env,
)
from matrl.evaluators.chgnet_wrapper import build_chgnet
from matrl.evaluators.mace_wrapper import build_mace
from matrl.evaluators.reference_db import build_ref_db
from matrl.rubrics.builder import build_phase1_rubric
from matrl.tools import (
    make_check_novelty_tool,
    make_evaluate_tool,
    make_propose_tool,
    make_retrieve_tool,
    make_submit_tool,
    make_substitute_tool,
)

DEFAULT_MAX_TURNS = 8
DEFAULT_MAX_EVALUATIONS = 4


class StabilityMultiTurnEnv(vf.StatefulToolEnv):
    """StatefulToolEnv with hidden ``state`` injection for all tools."""

    def __init__(self, *, max_evaluations: int = DEFAULT_MAX_EVALUATIONS, **kwargs):
        super().__init__(**kwargs)
        self.max_evaluations = int(max_evaluations)

    async def setup_state(self, state: vf.State) -> vf.State:
        state.setdefault("candidates", {})
        state.setdefault("evaluations", {})
        state.setdefault("evaluations_used", 0)
        state.setdefault("evaluation_budget", self.max_evaluations)
        state.setdefault("submission", None)
        state.setdefault("submission_structure", None)
        state.setdefault("best_evaluated", None)
        return state

    def update_tool_args(
        self,
        tool_name: str,
        tool_args: dict,
        messages: vf.Messages,
        state: vf.State,
        **kwargs,
    ) -> dict:
        tool_args["state"] = state
        return tool_args

    @vf.stop
    async def submission_made(self, state: vf.State, **kwargs) -> bool:
        return state.get("submission") is not None


def _format_multiturn_system_prompt(
    max_turns: int, max_evaluations: int, suffix: str | None = None
) -> str:
    prompt = SYSTEM_PROMPT_MULTITURN.format(
        max_evaluations=max_evaluations, max_turns=max_turns
    )
    if suffix:
        prompt = f"{prompt.rstrip()}\n\n{suffix.strip()}\n"
    return prompt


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
    max_turns: int = DEFAULT_MAX_TURNS,
    max_evaluations: int = DEFAULT_MAX_EVALUATIONS,
    system_prompt_suffix: str | None = None,
    rubric_weight_overrides: dict[str, float] | None = None,
    sun_gated_stability: bool = False,
    **kwargs: Any,
) -> vf.Environment:
    vf.ensure_keys(["MP_API_KEY"])

    chgnet = build_chgnet()
    mace = build_mace()
    ref_db = build_ref_db()

    def _build_train_dataset():
        return build_mp20_dataset(
            split=split,
            max_rows=max_train_rows,
            multiturn=True,
            max_evaluations=max_evaluations,
            max_turns=max_turns,
        )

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
            multiturn=True,
            max_evaluations=max_evaluations,
            max_turns=max_turns,
        )
    else:
        eval_dataset = build_mp20_dataset(
            split=eval_split,
            max_rows=max_eval_rows,
            multiturn=True,
            max_evaluations=max_evaluations,
            max_turns=max_turns,
        )

    parser = vf.XMLParser(fields=["reasoning"])
    rubric = build_phase1_rubric(
        chgnet=chgnet,
        mace=mace,
        ref_db=ref_db,
        parser=parser,
        weight_overrides=rubric_weight_overrides,
        sun_gated_stability=sun_gated_stability,
    )

    retrieve_tool = make_retrieve_tool(ref_db=ref_db)
    propose_tool = make_propose_tool()
    substitute_tool = make_substitute_tool()
    check_novelty_tool = make_check_novelty_tool(ref_db=ref_db)
    evaluate_tool = make_evaluate_tool(
        chgnet=chgnet, ref_db=ref_db, budget=max_evaluations, mace=mace
    )
    submit_tool = make_submit_tool()

    env = StabilityMultiTurnEnv(
        max_evaluations=max_evaluations,
        dataset=_build_train_dataset,
        eval_dataset=eval_dataset,
        rubric=rubric,
        parser=parser,
        system_prompt=_format_multiturn_system_prompt(
            max_turns, max_evaluations, suffix=system_prompt_suffix
        ),
        tools=[],
        max_turns=max_turns,
        **kwargs,
    )
    for tool in (
        retrieve_tool,
        propose_tool,
        substitute_tool,
        check_novelty_tool,
        evaluate_tool,
        submit_tool,
    ):
        env.add_tool(tool, args_to_skip=["state"])
    return env
