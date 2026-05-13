"""Multi-turn stability inverse design (verifiers StatefulToolEnv).

Spec: ``plans/matrl_task1_spec.md``. ReAct-style loop with four tools
(propose / evaluate / lookup / submit) plus a rubric that bridges per-rollout
tool state into the inherited Task 0 stability rewards.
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
from matrl.rubrics.multiturn import efficiency_reward, submission_reward
from matrl.rubrics.stability import (
    group_uniqueness,
    mace_consistency,
    novelty_reward,
    stability_reward,
    validity_reward,
)
from matrl.tools import (
    make_evaluate_tool,
    make_lookup_tool,
    make_propose_tool,
    make_submit_tool,
)


# TODO(decision, spec §11.1): defaults below are conservative-ish. Sweep on a
# small held-out set after the first training run.
DEFAULT_MAX_TURNS = 8
DEFAULT_MAX_EVALUATIONS = 4


class StabilityMultiTurnEnv(vf.StatefulToolEnv):
    """StatefulToolEnv that injects per-rollout state into every tool call.

    The four tools (`propose_structure`, `evaluate_structure`, `lookup_similar`,
    `submit`) each accept a ``state: dict`` kwarg. We register them with
    ``args_to_skip=["state"]`` so the LLM-facing JSON schema hides ``state``
    from the model, then re-inject it inside ``update_tool_args``.
    """

    def __init__(self, *, max_evaluations: int = DEFAULT_MAX_EVALUATIONS, **kwargs):
        super().__init__(**kwargs)
        self.max_evaluations = int(max_evaluations)

    async def setup_state(self, state: vf.State) -> vf.State:
        """Seed per-rollout bookkeeping fields (spec §8)."""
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
        """Inject the per-rollout state dict into every tool call.

        Pairs with ``add_tool(tool, args_to_skip=["state"])`` registration in
        ``load_environment``, which removes ``state`` from the schema the
        model sees.
        """
        tool_args["state"] = state
        return tool_args

    @vf.stop
    async def submission_made(self, state: vf.State, **kwargs) -> bool:
        """Terminate the rollout as soon as a candidate has been submitted."""
        return state.get("submission") is not None


def _format_multiturn_system_prompt(max_turns: int, max_evaluations: int) -> str:
    return SYSTEM_PROMPT_MULTITURN.format(
        max_evaluations=max_evaluations, max_turns=max_turns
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
    max_turns: int = DEFAULT_MAX_TURNS,
    max_evaluations: int = DEFAULT_MAX_EVALUATIONS,
    **kwargs: Any,
) -> vf.Environment:
    """Build the Task 1 multi-turn stability environment.

    Mirrors ``stability_single_turn.load_environment``'s CLI surface so
    ``prime eval run`` and other verifiers entrypoints work unchanged. Adds
    two budgets (``max_turns``, ``max_evaluations``) surfaced both in the
    system prompt and in the rollout state.
    """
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

    # Native tool-call channel handles invocations; keep an XMLParser for the
    # `<reasoning>` envelope only, used as a format-reward metric.
    parser = vf.XMLParser(fields=["reasoning"])

    # Rubric order is load-bearing (spec §7.4):
    #   1. submission_reward — bridges state.submission_structure /
    #      best_evaluated into state.structure / state.valid / state.chgnet.
    #   2. validity_reward — Task 0 hard gate.
    #   3. stability_reward — Task 0 primary signal (consumes/sets state.chgnet).
    #   4. novelty_reward / mace_consistency / group_uniqueness — Task 0.
    #   5. efficiency_reward — multi-turn bonus.
    rubric = vf.Rubric(
        funcs=[
            submission_reward,
            validity_reward,
            stability_reward,
            novelty_reward,
            mace_consistency,
            group_uniqueness,
            efficiency_reward,
        ],
        weights=[0.5, 1.0, 4.0, 0.5, 1.0, 0.3, 0.3],
        parser=parser,
    )
    rubric.add_class_object("chgnet", chgnet)
    rubric.add_class_object("mace", mace)
    rubric.add_class_object("ref_db", ref_db)
    rubric.add_metric(parser.get_format_reward_func())

    propose_tool = make_propose_tool()
    evaluate_tool = make_evaluate_tool(
        chgnet=chgnet, ref_db=ref_db, budget=max_evaluations
    )
    lookup_tool = make_lookup_tool(ref_db=ref_db)
    submit_tool = make_submit_tool()

    # Constructed with tools=[]; we then register each tool individually with
    # args_to_skip=["state"] so the LLM-facing JSON schema doesn't advertise
    # the hidden state argument. The StatefulToolEnv `update_tool_args`
    # override above re-injects state at call time.
    env = StabilityMultiTurnEnv(
        max_evaluations=max_evaluations,
        dataset=_build_train_dataset,
        eval_dataset=eval_dataset,
        rubric=rubric,
        parser=parser,
        system_prompt=_format_multiturn_system_prompt(max_turns, max_evaluations),
        tools=[],
        max_turns=max_turns,
        **kwargs,
    )
    for tool in (propose_tool, evaluate_tool, lookup_tool, submit_tool):
        env.add_tool(tool, args_to_skip=["state"])
    return env
