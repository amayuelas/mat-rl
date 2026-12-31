"""Multi-turn stability inverse design (verifiers StatefulToolEnv).

May 26: five tools (retrieve / propose / substitute / evaluate / submit) and
phase-1 stability-first rubric.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import verifiers as vf

from matrl.data.targets import (
    DEFAULT_WBM_MAX_ATOMS,
    FINAL_TURN_PROPOSE_HINT,
    FINAL_TURN_PROPOSE_SENTENCE,
    SYSTEM_PROMPT_MULTITURN,
    XML_REASONING_INSTRUCTIONS,
    xml_reasoning_enabled,
    build_mp20_dataset,
    build_unconditional_eval_set,
    build_wbm_test_set,
    wbm_steps_from_env,
)
from matrl.evaluators.mace_wrapper import build_mace
from matrl.evaluators.remote_mlip import RemoteMLIPEvaluator, build_reward_engine
from matrl.evaluators.reference_db import build_ref_db
from matrl.rubrics.builder import build_phase1_rubric
from matrl.tools import (
    make_band_gap_tool,
    make_bulk_modulus_tool,
    make_check_novelty_tool,
    make_evaluate_tool,
    make_propose_tool,
    make_retrieve_tool,
    make_submit_tool,
    make_substitute_tool,
)
from matrl.tools.timing import add_tool_timing_metrics, timed_tool

logger = logging.getLogger(__name__)

DEFAULT_MAX_TURNS = 8
# 4 → 8 (2026-07, pre-round-3): at budget 4 the RL policy ran ~5.3 blind
# substitutions against ~2.1 evaluations per rollout, and measured stability
# rose steeply with evaluations used (0 evals → 0.031 mean stability reward,
# 2 → 0.117 on eval-rlmt-800). Evaluations are the exploration currency;
# with the batched MLIP service they are no longer the cost bottleneck.
DEFAULT_MAX_EVALUATIONS = 8


def _state_target_type(state: vf.State) -> str | None:
    """Read dataset metadata whether verifiers supplied it as JSON or a dict."""
    info = state.get("info") or {}
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except (TypeError, json.JSONDecodeError):
            return None
    return info.get("target_type") if isinstance(info, dict) else None


class StabilityMultiTurnEnv(vf.StatefulToolEnv):
    """StatefulToolEnv with hidden ``state`` injection for all tools."""

    def __init__(
        self,
        *,
        max_evaluations: int = DEFAULT_MAX_EVALUATIONS,
        turns_remaining_reminder: bool = True,
        strict_application_submit: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.max_evaluations = int(max_evaluations)
        self.turns_remaining_reminder = bool(turns_remaining_reminder)
        self.strict_application_submit = bool(strict_application_submit)

    async def setup_state(self, state: vf.State) -> vf.State:
        # Rubric scoring happens after the last tool-execution opportunity.
        # Persist the env option so its trailing-submit bridge can enforce the
        # exact same policy as the live submit tool.
        state["strict_application_submit"] = self.strict_application_submit
        state.setdefault("candidates", {})
        state.setdefault("evaluations", {})
        state.setdefault("evaluations_used", 0)
        state.setdefault("evaluation_budget", self.max_evaluations)
        state.setdefault("submission", None)
        state.setdefault("submission_structure", None)
        state.setdefault("best_evaluated", None)
        state.setdefault("properties", {})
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

    async def env_response(
        self, messages: vf.Messages, state: vf.State, **kwargs
    ) -> vf.Messages:
        tool_messages = await super().env_response(messages, state, **kwargs)
        if not tool_messages:
            return tool_messages
        if state.get("submission") is not None:
            return tool_messages
        notes: list[str] = []
        # `trajectory` already holds every completed turn; max_turns_reached
        # fires at len(trajectory) >= max_turns. So at render time for the
        # upcoming turn, this many turns remain (including the current one).
        remaining = self.max_turns - len(state.get("trajectory", []))
        if self.turns_remaining_reminder and remaining >= 1:
            # Tools normally execute on the next turn, but a submit emitted on
            # the final turn still counts: submission_reward honors a
            # "trailing" submit (matrl/rubrics/multiturn.py). Keep the urgency
            # at <=2 turns anyway — a failed submit (unknown/invalid
            # candidate) can only be retried if a turn remains to read the
            # error.
            if remaining <= 2:
                if (
                    self.strict_application_submit
                    and _state_target_type(state) == "pb_free_perovskite"
                ):
                    notes.append(
                        f"[Submit now] Only {remaining} turn(s) left. Submit "
                        "a Pb-free ABX3 candidate that has ALREADY completed "
                        "evaluate_structure and then predict_band_gap "
                        "successfully. "
                        "The submit guard rejects missing evidence."
                    )
                else:
                    notes.append(
                        f"[Submit now] Only {remaining} turn(s) left — your next "
                        "message MUST include a submit(candidate_id) tool call. "
                        "You may pair it with other calls in the same message "
                        "(e.g. evaluate_structure(c) AND submit(c) together); do "
                        "NOT spend this turn on a check alone, because its result "
                        "arrives after the episode ends. An unevaluated "
                        "submission beats no submission."
                    )
            else:
                notes.append(
                    f"[{remaining} of {self.max_turns} turns left] Submit "
                    "before they run out: call submit(candidate_id) once you "
                    "have a good candidate. Not submitting incurs a penalty."
                )
        # Reasoning nudge. Measured on the r8 batch-1 collection (2500
        # rollouts, 2026-08-29): requiring <reasoning> from the SYSTEM PROMPT
        # ALONE produced a block on only 36.5% of assistant messages, and just
        # 19% on turn 1 — adherence RISES to 68% by turn 10, so this is not
        # context decay but the model skipping prose while it fires quick tool
        # calls early. The system prompt sits ~3k tokens back; this note is the
        # most recent text in the window on every turn, which is why it wins.
        # Deliberately NOT gated on turns_remaining_reminder: the two are
        # independent, and a run that silences the turn counter still needs
        # reasoning in its traces.
        if xml_reasoning_enabled():
            notes.append(
                "Begin your next message with a <reasoning> block (at most "
                "60 words) explaining what this result tells you and what "
                "you are doing next, then make your tool calls."
            )
        last = tool_messages[-1]
        last["content"] = "\n\n".join(
            [str(last.get("content", "")).rstrip(), *notes]
        )
        return tool_messages


def _format_multiturn_system_prompt(
    max_turns: int,
    max_evaluations: int,
    suffix: str | None = None,
    *,
    property_tools: bool = False,
    band_gap_budget: int = 8,
    bulk_modulus_budget: int = 2,
    final_turn_propose_hint: bool = False,
    strict_application_submit: bool = False,
) -> str:
    prompt = SYSTEM_PROMPT_MULTITURN.format(
        max_evaluations=max_evaluations,
        max_turns=max_turns,
        xml_reasoning_instructions=(
            XML_REASONING_INSTRUCTIONS if xml_reasoning_enabled() else ""
        ),
    )
    if final_turn_propose_hint:
        # Turn-limit ablation: tell the policy what the reward now honors
        # (a propose paired with its submit in the final message), which under
        # a 1-2 turn budget is the only way to submit anything at all.
        assert FINAL_TURN_PROPOSE_SENTENCE in prompt
        prompt = prompt.replace(FINAL_TURN_PROPOSE_SENTENCE, FINAL_TURN_PROPOSE_HINT)
    if property_tools:
        additions = (
            "- predict_band_gap(candidate_id): Predict band gap in eV. "
            f"Budget: {band_gap_budget} successful calls.\n"
            "- calculate_bulk_modulus(candidate_id): Run the expensive elastic "
            f"workflow and return Hill bulk modulus in GPa. Budget: "
            f"{bulk_modulus_budget} successful calls.\n"
        )
        prompt = prompt.replace(
            "- submit(candidate_id):", additions + "- submit(candidate_id):"
        )
        # Listing the tools is not enough. Measured on the r5 pilot (2026-08-19,
        # 51 band-gap prompts): 67% of rollouts never called predict_band_gap,
        # and when they did it was call ~#25 of ~30 — immediately before submit,
        # with no refinement after reading the value. The agent was following
        # the Strategy line it was given, which listed only the stability loop,
        # while the property target appeared solely in the user turn. So the
        # strategy itself has to carry the property loop.
        prompt = prompt.replace(
            "Strategy: retrieve_materials → propose or substitute → "
            "check_novelty → evaluate promising novel candidates → submit "
            "your best within budget.",
            "Strategy: retrieve_materials → propose or substitute → "
            "check_novelty → evaluate promising novel candidates → measure "
            "the requested property → refine until it meets the requested "
            "range or threshold → submit your best within budget.",
        )
        prompt = prompt.replace(
            "Novelty is required, not optional:",
            "When the task asks for a property range or a minimum value, "
            "meeting it is part of your objective, not a detail: measure the "
            "candidate with the matching tool (predict_band_gap for a band "
            "gap, calculate_bulk_modulus for a bulk modulus) BEFORE "
            "submitting. If the measured value does not satisfy the request, "
            "do not submit it — substitute elements or propose a different "
            "candidate and measure again. Chemical intuition alone is not "
            "accurate enough here; the measured number is what counts.\n\n"
            "Novelty is required, not optional:",
        )
    if strict_application_submit:
        prompt = (
            f"{prompt.rstrip()}\n\n"
            "For Pb-free-perovskite tasks only, submit is accepted only for "
            "a parsed Pb-free ternary ABX3 candidate that has already "
            "completed both evaluate_structure and predict_band_gap "
            "successfully, in that order: the band gap must be predicted on "
            "the relaxed structure that evaluate_structure produces. Run "
            "those tools in an earlier tool round; do not submit an "
            "unevaluated or unmeasured candidate.\n"
        )
    if suffix:
        prompt = f"{prompt.rstrip()}\n\n{suffix.strip()}\n"
    return prompt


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
    max_turns: int = DEFAULT_MAX_TURNS,
    max_evaluations: int = DEFAULT_MAX_EVALUATIONS,
    turns_remaining_reminder: bool = True,
    system_prompt_suffix: str | None = None,
    rubric_weight_overrides: dict[str, float] | None = None,
    sun_gated_stability: bool = False,
    relaxed_ensemble_stability: bool = False,
    honest_stability: bool = False,
    property_tools: bool = False,
    band_gap_budget: int = 8,
    bulk_modulus_budget: int = 2,
    # Turn-limit ablation (ablations/turn_limit): rewrite the prompt's
    # final-turn rule to say a propose paired with its submit in one message
    # counts. Off by default so existing lineages keep their exact prompt.
    final_turn_propose_hint: bool = False,
    strict_application_submit: bool = False,
    **kwargs: Any,
) -> vf.Environment:
    vf.ensure_keys(["MP_API_KEY"])

    if strict_application_submit and not property_tools:
        raise ValueError(
            "strict_application_submit=True requires property_tools=True "
            "so predict_band_gap is available"
        )

    # ONE shared selection path for the reward engine (equflashv2 remote vs
    # local CHGNet) — see build_reward_engine: matched-pair ST/MT runs must
    # never diverge here, and EXPECT_BACKEND without a URL fails the launch.
    chgnet = build_reward_engine()
    # Honest remote-MLIP RL has no MACE reward component, so skip loading it
    # in that production mode; all historical/local and ensemble modes retain
    # their existing behavior. MACE now feeds only the rubric's consistency
    # term: evaluate_structure stopped asking it for a bulk modulus it never
    # produced (see matrl/tools/evaluate.py).
    if honest_stability and isinstance(chgnet, RemoteMLIPEvaluator):
        mace = None
        print(
            "[matrl env] MACE disabled: honest reward is using the remote MLIP",
            flush=True,
        )
    else:
        mace = build_mace()
    ref_db = build_ref_db()
    band_gap_evaluator = bulk_modulus_evaluator = None
    if property_tools:
        from matrl.evaluators.mattersim_properties import build_property_evaluators

        # Pass the reward engine: the bulk modulus is fitted from the SAME
        # potential the reward is paid on, on the structure that engine
        # relaxed. See matrl/evaluators/elastic.py.
        band_gap_evaluator, bulk_modulus_evaluator = build_property_evaluators(
            reward_engine=chgnet
        )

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
            multiturn=True,
            max_evaluations=max_evaluations,
            max_turns=max_turns,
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
            multiturn=True,
            max_evaluations=max_evaluations,
            max_turns=max_turns,
        )

    if eval_row_offset:
        # Complement an existing eval run with prompts it never reached.
        # vf-eval's -n takes the FIRST n rows of whatever this returns
        # (Environment.get_eval_dataset -> select(range(n)), no shuffle), so
        # offset 100 with -n 25 yields rows 100..124: disjoint from a previous
        # n=100 run of the same track, and pooling the two gives exactly the
        # n=125 eval set. Without this there is no way to extend a run without
        # re-generating the prompts it already has.
        if eval_row_offset >= len(eval_dataset):
            raise ValueError(
                f"eval_row_offset={eval_row_offset} is past the end of the eval "
                f"set ({len(eval_dataset)} rows)"
            )
        eval_dataset = eval_dataset.select(range(eval_row_offset, len(eval_dataset)))

    parser = vf.XMLParser(fields=["reasoning"])
    rubric = build_phase1_rubric(
        chgnet=chgnet,
        mace=mace,
        ref_db=ref_db,
        parser=parser,
        weight_overrides=rubric_weight_overrides,
        sun_gated_stability=sun_gated_stability,
        relaxed_ensemble_stability=relaxed_ensemble_stability,
        honest_stability=honest_stability,
        # With property_tools on, the rubric grades property targets with the
        # SAME evaluators the agent queries mid-rollout (predict_band_gap /
        # calculate_bulk_modulus).
        band_gap_evaluator=band_gap_evaluator,
        bulk_modulus_evaluator=bulk_modulus_evaluator,
    )

    retrieve_tool = make_retrieve_tool(ref_db=ref_db)
    propose_tool = make_propose_tool()
    substitute_tool = make_substitute_tool()
    check_novelty_tool = make_check_novelty_tool(ref_db=ref_db)
    evaluate_tool = make_evaluate_tool(
        chgnet=chgnet, ref_db=ref_db, budget=max_evaluations
    )
    submit_tool = make_submit_tool(
        strict_application_submit=strict_application_submit
    )
    property_tool_fns = []
    if property_tools:
        property_tool_fns = [
            make_band_gap_tool(evaluator=band_gap_evaluator, budget=band_gap_budget),
            make_bulk_modulus_tool(
                evaluator=bulk_modulus_evaluator, budget=bulk_modulus_budget
            ),
        ]

    env = StabilityMultiTurnEnv(
        max_evaluations=max_evaluations,
        turns_remaining_reminder=turns_remaining_reminder,
        strict_application_submit=strict_application_submit,
        dataset=_build_train_dataset,
        eval_dataset=eval_dataset,
        rubric=rubric,
        parser=parser,
        system_prompt=_format_multiturn_system_prompt(
            max_turns,
            max_evaluations,
            suffix=system_prompt_suffix,
            property_tools=property_tools,
            band_gap_budget=band_gap_budget,
            bulk_modulus_budget=bulk_modulus_budget,
            final_turn_propose_hint=final_turn_propose_hint,
            strict_application_submit=strict_application_submit,
        ),
        tools=[],
        max_turns=max_turns,
        **kwargs,
    )
    # Per-tool wall time -> `<tool>_s` columns alongside `<tool>_calls`.
    # verifiers times each turn (env spans) but not each tool, so without this
    # a slow turn can't be attributed to the MLIP vs the MP API.
    tool_fns = [
        retrieve_tool,
        propose_tool,
        substitute_tool,
        check_novelty_tool,
        evaluate_tool,
        *property_tool_fns,
        submit_tool,
    ]
    tools = [timed_tool(tool) for tool in tool_fns]
    for tool in tools:
        env.add_tool(tool, args_to_skip=["state"])
    # Registered on ToolEnv's own monitor rubric, which is where the sibling
    # `<tool>_calls` metrics live (env.rubric is a RubricGroup — no add_metric).
    add_tool_timing_metrics(env.tool_monitor_rubric, [t.__name__ for t in tools])
    return env
