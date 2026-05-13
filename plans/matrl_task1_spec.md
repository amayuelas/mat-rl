# MatRL Task 1: Multi-Turn Stability Environment

**Implementation spec for the second MatRL environment.**

Owner: Alfonso Mayuelas (NLP Group, UCSB). For an engineer or coding agent implementing the multi-turn / tool-using extension on top of Task 0.

---

## 1. Context (read this first)

MatRL is a suite of RL environments for LLM-based inorganic materials discovery. Task 0 (separate spec) validated the reward function and the verifiers integration in a *single-turn* setting against the PLaID++ baseline.

**This spec covers Task 1**: a *multi-turn, tool-using* extension of Task 0. **Same scientific objective** (stability-targeted inverse design, MP-20 prompts, CHGNet reward, MACE anti-hacking check) — different action space. The agent now operates in a ReAct-style loop: reason → tool call → observation → ... → `submit`. This isolates the **"does iterative refinement help"** question from the multi-property / synthesis questions that come with Tasks 2–4.

Why Task 1 matters for the project narrative:

1. It is the first environment that tests the central research question from the project doc — that *iterative* RL beats *one-shot* generation in sample efficiency and discovery quality. Task 0 alone cannot answer this.
2. It de-risks the tool-call and stateful-rollout machinery before stacking on additional reward objectives (bandgap, Pareto, synthesis).
3. It establishes the budget-aware evaluation protocol (max evaluations as the real compute cost) used by all downstream tasks.

**Out of scope for this spec:**
- Curiosity / exploration bonuses (parked; will go into a separate rubric module once outcome-only is stable).
- Structural-modification tools (`substitute_element`, `adjust_lattice`, etc.). Deliberately deferred — see §11 open decisions. v1 lets the LLM perform edits in its own reasoning by re-proposing.
- Property-targeted prompts (bandgap, conductivity). Those are Task 2.
- SFT / RL trainer config (separate spec). Task 1 RL requires the Task 0 SFT checkpoint plus a short additional SFT pass on tool-call traces — see §10.

**What carries over unchanged from Task 0** (do not re-implement):
- Dataset builders (`matrl/data/targets.py`).
- Wyckoff serialize / parse (`matrl/wyckoff/*`).
- Upstream evaluator interfaces — `CHGNetEvaluator`, `MACEEvaluator`, `ReferenceDB` (`matrl/evaluators/*`). Task 1 reuses them as-is.
- Core reward functions: `validity_reward`, `stability_reward`, `novelty_reward`, `mace_consistency`, `group_uniqueness`.

Task 1 adds: a new env module, a tools module, a small rubric extension, and one new test file.

---

## 2. Stack and dependencies

Identical to Task 0 — no new top-level dependencies.

- **RL framework**: `verifiers` ≥ 0.1.8, using `vf.StatefulToolEnv` (Task 0 used `vf.SingleTurnEnv`).
- **Trainer**: `prime-rl` (later); `prime eval run` for environment validation.
- **Base model**: Qwen3-4B with tool-call SFT cold-start (see §10).
- **MLIPs / structure tooling / data**: unchanged from Task 0.

If `verifiers` exposes a tool-trace parser that differs from Task 0's `XMLParser`, prefer it; otherwise keep `XMLParser` for the assistant's reasoning text and rely on verifiers' native tool-call channel for tool invocations.

---

## 3. Repo layout (delta from Task 0)

New files in **bold**:

```
matrl/
├── envs/
│   ├── task0_stability_singleturn.py
│   └── task1_stability_multiturn.py        # NEW (§5)
├── tools/                                   # NEW
│   ├── __init__.py
│   ├── propose.py                          # propose_structure (§6.1)
│   ├── evaluate.py                         # evaluate_structure (§6.2)
│   ├── lookup.py                           # lookup_similar (§6.3)
│   └── submit.py                           # submit (§6.4)
├── rubrics/
│   ├── stability.py                        # unchanged
│   └── multiturn.py                        # NEW: submission + efficiency (§7)
├── data/
│   └── targets.py                          # reused; add multi-turn system prompt (§4.2)
├── evaluators/                             # unchanged
├── wyckoff/                                # unchanged
└── tests/
    ├── test_wyckoff_roundtrip.py           # unchanged
    ├── test_rubric.py                      # unchanged
    ├── test_env_smoke.py                   # unchanged (Task 0)
    └── test_env_multiturn_smoke.py         # NEW (§12)
```

The env file must export `load_environment(...)` — required by the verifiers CLI.

---

## 4. Dataset

### 4.1 Sources

**Unchanged from Task 0.** Same MP-20 train/val, same WBM OOD test set, same 80/20 element-set vs. formula split. Multi-turn does not change *what targets we sample*, only *how the agent acts*.

### 4.2 System prompt (NEW)

Replaces Task 0's format-only system prompt. The multi-turn prompt teaches:

1. The tool surface and what each tool costs.
2. The Wyckoff format (so `propose_structure` arguments are well-formed).
3. The submission requirement (episodes must end with `submit`).

```python
# matrl/data/targets.py — add alongside the existing SYSTEM_PROMPT
SYSTEM_PROMPT_MULTITURN = """You are a materials scientist tasked with proposing a thermodynamically stable inorganic crystal structure. You work iteratively, using tools to propose candidates, evaluate them, and refine before submitting your final answer.

You have access to these tools:
- propose_structure(wyckoff_text): Register a candidate structure. Cheap — runs a validity check only (parse + charge balance). Returns a candidate_id and validity flag. Does NOT score stability.
- evaluate_structure(candidate_id): Compute formation energy and e_above_hull via CHGNet. Returns nearest-known-material similarity as well. EXPENSIVE — your budget is {max_evaluations} calls per episode.
- lookup_similar(query): Look up known stable materials with similar composition. Cheap, unlimited. Query may be a chemical formula or an element list.
- submit(candidate_id): Submit your final answer. This ends the episode. The submitted structure is scored on stability, novelty, and validator agreement.

Wyckoff text format:
spacegroup: <int>
a=<float> b=<float> c=<float> alpha=<float> beta=<float> gamma=<float>
<element> <multiplicity><letter> <x> <y> <z>
... (one line per unique Wyckoff site)

Notes on stability:
- e_above_hull ≤ 0.0 eV/atom means thermodynamically stable.
- 0.0 < e_above_hull ≤ 0.05 eV/atom is metastable (often synthesizable).
- e_above_hull > 0.1 eV/atom is generally not viable.

Strategy: explore, evaluate the most promising candidate(s), refine if needed, then submit your best structure within budget. You have at most {max_turns} turns total. If you do not submit, your best evaluated candidate is used (with a penalty).
"""
```

Single source of truth: format the `{max_evaluations}` and `{max_turns}` placeholders inside `load_environment` so the prompt always matches the env config.

### 4.3 Row schema

Identical to Task 0 except `prompt[0].content` uses `SYSTEM_PROMPT_MULTITURN` (formatted). The `answer` column remains the Wyckoff text of the matching MP-20 structure — useful for the optional tool-trace SFT pass (§10), ignored by the RL rubric.

### 4.4 Builder change

In `matrl/data/targets.py`, add a `multiturn: bool = False` flag to the dataset builders that swaps the system prompt. Do **not** fork the builder.

```python
def build_mp20_dataset(
    split: str = "train",
    formula_frac: float = 0.2,
    seed: int = 0,
    multiturn: bool = False,
    max_evaluations: int = 4,
    max_turns: int = 8,
) -> Dataset:
    sys_prompt = (
        SYSTEM_PROMPT_MULTITURN.format(
            max_evaluations=max_evaluations, max_turns=max_turns
        )
        if multiturn else SYSTEM_PROMPT
    )
    # ... rest unchanged, replacing SYSTEM_PROMPT with sys_prompt in make_row
```

---

## 5. Environment

### 5.1 Class choice

Use **`vf.StatefulToolEnv`**. State is shared across turns within a rollout (one rollout = one prompt → multi-step tool conversation → terminal).

### 5.2 `load_environment`

```python
# matrl/envs/task1_stability_multiturn.py
import verifiers as vf
from matrl.data.targets import (
    build_mp20_dataset, build_wbm_test_set,
)
from matrl.evaluators.chgnet_wrapper import build_chgnet
from matrl.evaluators.mace_wrapper import build_mace
from matrl.evaluators.reference_db import build_ref_db
from matrl.tools.propose import make_propose_tool
from matrl.tools.evaluate import make_evaluate_tool
from matrl.tools.lookup import make_lookup_tool
from matrl.tools.submit import make_submit_tool
from matrl.rubrics.stability import (
    validity_reward, stability_reward, novelty_reward,
    mace_consistency, group_uniqueness,
)
from matrl.rubrics.multiturn import submission_reward, efficiency_reward


def load_environment(
    split: str = "train",
    eval_split: str = "val",
    wbm_parquet: str | None = None,
    max_turns: int = 8,
    max_evaluations: int = 4,
    **kwargs,
) -> vf.Environment:
    chgnet = build_chgnet()
    mace = build_mace()
    ref_db = build_ref_db()

    train_dataset = build_mp20_dataset(
        split=split, multiturn=True,
        max_evaluations=max_evaluations, max_turns=max_turns,
    )
    eval_dataset = (
        build_wbm_test_set(
            wbm_parquet, multiturn=True,
            max_evaluations=max_evaluations, max_turns=max_turns,
        )
        if wbm_parquet else
        build_mp20_dataset(
            split=eval_split, multiturn=True,
            max_evaluations=max_evaluations, max_turns=max_turns,
        )
    )

    tools = [
        make_propose_tool(),
        make_evaluate_tool(chgnet=chgnet, ref_db=ref_db, budget=max_evaluations),
        make_lookup_tool(ref_db=ref_db),
        make_submit_tool(),
    ]

    parser = vf.XMLParser(fields=["reasoning"])  # tool calls go through native channel

    rubric = vf.Rubric(
        funcs=[
            # 1. Submission gate — must run first, sets state["structure"] from submission
            submission_reward,
            # 2-6. Inherited from Task 0, operating on the submitted structure
            validity_reward,
            stability_reward,
            novelty_reward,
            mace_consistency,
            group_uniqueness,
            # 7. Efficiency bonus — reads state["evaluations_used"]
            efficiency_reward,
        ],
        weights=[0.5, 1.0, 2.0, 0.5, 1.0, 0.3, 0.3],
        parser=parser,
    )
    rubric.add_class_object("chgnet", chgnet)
    rubric.add_class_object("mace", mace)
    rubric.add_class_object("ref_db", ref_db)
    rubric.add_metric(parser.get_format_reward_func())  # observability only

    return vf.StatefulToolEnv(
        dataset=train_dataset,
        eval_dataset=eval_dataset,
        rubric=rubric,
        parser=parser,
        tools=tools,
        max_turns=max_turns,
        # Initial per-rollout state — see §8
        initial_state={
            "candidates": {},
            "evaluations": {},
            "evaluations_used": 0,
            "evaluation_budget": max_evaluations,
            "submission": None,
            "submission_structure": None,
            "best_evaluated": None,
            "turn": 0,
        },
        **kwargs,
    )
```

### 5.3 Termination

The rollout ends when:
1. **`submit` is called** — preferred path. Sets `state["submission"]` and `state["submission_structure"]`; verifiers should stop sampling from the model.
2. **`max_turns` reached without submit** — fallback. Before scoring, the env auto-promotes `state["best_evaluated"]` (if any) into `state["submission_structure"]` so the rubric has something to score. This is done by `submission_reward` (§7.1), not in the env loop, to keep env logic minimal.
3. **No valid candidates ever proposed and max_turns reached** — `submission_structure` stays `None`; entire rubric collapses to zero per `validity_reward`'s gate.

Verifiers should check `state["submission"] is not None` as the terminate-now signal after each tool call (the `submit` tool returns a sentinel verifiers can read; see §6.4).

---

## 6. Tools

All tools are **async** and return `dict` (JSON-serializable). Errors are returned as `{"error": "<message>"}` rather than raising — the agent should learn to recover from tool errors, not have the rollout crash.

Each `make_*_tool()` factory returns a verifiers tool spec (name, description, JSON schema for args, async handler closure that captures the relevant evaluator and writes to `state`).

### 6.1 `propose_structure`

```python
# matrl/tools/propose.py
def make_propose_tool():
    async def propose_structure(wyckoff_text: str, *, state, **kwargs) -> dict:
        """Register a candidate structure. Cheap: parse + charge balance check only.

        Returns:
            {
                "candidate_id": "c<n>",     # always assigned, even if invalid
                "valid": bool,
                "reason": str | None,       # parse error or "not charge balanced"
                "composition": str | None,  # reduced formula if parsable
                "n_atoms": int | None,
            }
        """
        from matrl.wyckoff.parse import wyckoff_to_structure, is_charge_balanced

        cid = f"c{len(state['candidates'])}"
        try:
            struct = wyckoff_to_structure(wyckoff_text)
        except Exception as e:
            state["candidates"][cid] = {"wyckoff": wyckoff_text, "structure": None,
                                       "valid": False, "reason": f"parse error: {e}"}
            return {"candidate_id": cid, "valid": False,
                    "reason": f"parse error: {e}", "composition": None, "n_atoms": None}

        balanced = is_charge_balanced(struct)
        state["candidates"][cid] = {
            "wyckoff": wyckoff_text, "structure": struct,
            "valid": balanced, "reason": None if balanced else "not charge balanced",
        }
        return {
            "candidate_id": cid,
            "valid": balanced,
            "reason": None if balanced else "not charge balanced",
            "composition": struct.composition.reduced_formula,
            "n_atoms": int(struct.num_sites),
        }
    return propose_structure
```

Notes:
- Cheap validity is exposed so the agent can iterate on syntax errors without spending its CHGNet budget.
- Invalid candidates are still recorded (with `valid=False`) so the agent can refer to them by id in its reasoning; they cannot be evaluated or submitted (see §6.2, §6.4).

### 6.2 `evaluate_structure`

```python
# matrl/tools/evaluate.py
def make_evaluate_tool(*, chgnet, ref_db, budget: int):
    async def evaluate_structure(candidate_id: str, *, state, **kwargs) -> dict:
        """Score a candidate with CHGNet. Counts against the per-rollout budget.

        Returns:
            {
                "candidate_id": str,
                "formation_energy": float,   # eV/atom
                "e_above_hull": float,       # eV/atom
                "max_similarity_to_known": float,  # in [0, 1]
                "nearest_known": str | None,
                "evaluations_remaining": int,
            }
            On error: {"error": "...", "evaluations_remaining": int}
        """
        remaining = state["evaluation_budget"] - state["evaluations_used"]
        if remaining <= 0:
            return {"error": "evaluation budget exhausted",
                    "evaluations_remaining": 0}

        cand = state["candidates"].get(candidate_id)
        if cand is None:
            return {"error": f"unknown candidate_id {candidate_id}",
                    "evaluations_remaining": remaining}
        if not cand["valid"]:
            return {"error": f"candidate {candidate_id} is invalid: {cand['reason']}",
                    "evaluations_remaining": remaining}

        chgnet_res = await chgnet.score(cand["structure"])
        sim, nearest = await ref_db.max_similarity(cand["structure"])

        state["evaluations_used"] += 1
        state["evaluations"][candidate_id] = {
            **chgnet_res, "max_similarity_to_known": sim, "nearest_known": nearest,
        }

        # Track best-so-far for the no-submit fallback
        best_id = state.get("best_evaluated")
        if best_id is None or chgnet_res["e_above_hull"] < state["evaluations"][best_id]["e_above_hull"]:
            state["best_evaluated"] = candidate_id

        return {
            "candidate_id": candidate_id,
            "formation_energy": chgnet_res["formation_energy"],
            "e_above_hull": chgnet_res["e_above_hull"],
            "max_similarity_to_known": sim,
            "nearest_known": nearest,
            "evaluations_remaining": state["evaluation_budget"] - state["evaluations_used"],
        }
    return evaluate_structure
```

Notes:
- **CHGNet and novelty are bundled in one tool call.** Two reasons: (a) the agent will almost always want both signals together, (b) consolidating reduces tool-routing noise during early training. The cost is paid once on the CHGNet call; the similarity check is cheap and not budgeted separately.
- **MACE is intentionally not exposed** as a tool. MACE is the held-out anti-reward-hacking validator; exposing it gives the agent a path to double-optimize.

### 6.3 `lookup_similar`

```python
# matrl/tools/lookup.py
def make_lookup_tool(*, ref_db):
    async def lookup_similar(query: str, *, state, top_k: int = 5, **kwargs) -> dict:
        """Look up known stable materials with similar composition.

        Args:
            query: chemical formula (e.g., "LiFePO4") or comma-separated
                   element list (e.g., "Li, Fe, O").

        Returns:
            {"matches": [{"mp_id": str, "formula": str,
                          "e_above_hull": float, "spacegroup": int}, ...]}
        """
        results = await ref_db.lookup(query)
        matches = [
            {"mp_id": r["mp_id"], "formula": r["formula"],
             "e_above_hull": r.get("e_above_hull", 0.0),
             "spacegroup": r.get("spacegroup_number")}
            for r in results[:top_k]
        ]
        return {"matches": matches}
    return lookup_similar
```

Notes:
- Lookups are **unbounded** (cheap). The agent may use this freely for grounding.
- Requires a small extension to `ReferenceDB.lookup` to accept either a formula or an element list — see §10.

### 6.4 `submit`

```python
# matrl/tools/submit.py
def make_submit_tool():
    async def submit(candidate_id: str, *, state, **kwargs) -> dict:
        """Submit a candidate as the final answer. Ends the episode.

        Returns:
            {"submitted": bool, "candidate_id": str, "reason": str | None}
        """
        cand = state["candidates"].get(candidate_id)
        if cand is None:
            return {"submitted": False, "candidate_id": candidate_id,
                    "reason": f"unknown candidate_id {candidate_id}"}
        if not cand["valid"]:
            return {"submitted": False, "candidate_id": candidate_id,
                    "reason": f"candidate {candidate_id} is invalid: {cand['reason']}"}

        state["submission"] = candidate_id
        state["submission_structure"] = cand["structure"]
        # Sentinel for verifiers' termination check
        state["_terminate"] = True
        return {"submitted": True, "candidate_id": candidate_id, "reason": None}
    return submit
```

Notes:
- Cannot submit an invalid candidate. The agent must fix it (re-propose) before submitting.
- Submitting without evaluating is *allowed*. The rubric will score it anyway — submit-without-evaluate is a strategy the agent can learn to avoid via the reward signal.
- The `_terminate` flag is the contract with the env loop; verifiers' `StatefulToolEnv` should check this after each tool call.

---

## 7. Rubric (delta from Task 0)

### 7.1 New: `submission_reward`

**Must run first** in the rubric. Promotes the submitted structure into the slots the inherited Task 0 reward functions read from (`state["structure"]`, `state["valid"]`), and handles the no-submit fallback.

```python
# matrl/rubrics/multiturn.py
async def submission_reward(state, **kwargs) -> float:
    """Bridge state from multi-turn tools into the shape Task 0 rewards expect.

    Returns:
        +1.0 if a valid structure was explicitly submitted.
         0.0 if no submit, but a best-evaluated fallback exists
              (fallback promoted; absence of bonus is the penalty).
        -0.5 if no valid structure exists at all (rollout had no usable output).
    """
    if state.get("submission_structure") is not None:
        state["structure"] = state["submission_structure"]
        state["valid"] = True
        # Propagate cached CHGNet result if we have one (avoids double-scoring)
        sub_id = state.get("submission")
        if sub_id is not None and sub_id in state.get("evaluations", {}):
            state["chgnet"] = state["evaluations"][sub_id]
        return 1.0

    # No submit — fall back to best evaluated candidate, if any
    best_id = state.get("best_evaluated")
    if best_id is not None:
        struct = state["candidates"][best_id]["structure"]
        state["structure"] = struct
        state["valid"] = True
        state["chgnet"] = state["evaluations"][best_id]
        return 0.0  # neutral — structure still gets scored, but no submission bonus

    return -0.5  # no usable output


async def efficiency_reward(state, **kwargs) -> float:
    """Bonus for using fewer evaluations. Only applies if a valid submission exists
    AND it scored well on stability (otherwise we'd be rewarding speed-of-failure).

    Reward: ((budget - used) / budget), gated on submission + stability.
    """
    if state.get("submission") is None:
        return 0.0  # only reward efficiency on explicit submits
    chgnet = state.get("chgnet")
    if chgnet is None or chgnet["e_above_hull"] > 0.1:
        return 0.0  # don't reward "fast failure"
    used = state.get("evaluations_used", 0)
    budget = state.get("evaluation_budget", 1)
    return max(0.0, (budget - used) / max(budget, 1))
```

### 7.2 Inherited reward functions

All five Task 0 reward functions (`validity_reward`, `stability_reward`, `novelty_reward`, `mace_consistency`, `group_uniqueness`) are reused unchanged. They read from `state["structure"]` / `state["valid"]` / `state["chgnet"]`, all of which are populated by `submission_reward`.

One subtlety: `stability_reward` will re-run CHGNet if `state["chgnet"]` is missing. The bridge in `submission_reward` populates the cache for both the explicit-submit path and the fallback path, so re-scoring only happens for submissions the agent never evaluated in-rollout. This is the desired behavior — the rubric is the authoritative scorer; the in-rollout tool is for the agent's visibility.

### 7.3 Weight summary

| Function              | Weight | Source     | Purpose                                        |
| --------------------- | ------ | ---------- | ---------------------------------------------- |
| `submission_reward`   | 0.5    | NEW        | Bonus for explicit submit; bridges state shape |
| `validity_reward`     | 1.0    | Task 0     | Hard gate                                      |
| `stability_reward`    | 2.0    | Task 0     | Primary signal (CHGNet on submission)          |
| `novelty_reward`      | 0.5    | Task 0     | `1 - max_sim` vs ref DB                        |
| `mace_consistency`    | 1.0    | Task 0     | Negative if CHGNet/MACE disagree               |
| `group_uniqueness`    | 0.3    | Task 0     | GRPO-group diversity bonus                     |
| `efficiency_reward`   | 0.3    | NEW        | Bonus for unused evaluation budget             |

Max attainable (valid + stable + novel + MACE-consistent + unique + submitted + no evals used):
`0.5·1 + 1·1 + 2·1 + 0.5·1 + 1·0 + 0.3·0.2 + 0.3·1.0 ≈ 4.36`.
A rollout that hits max_turns without a usable structure scores ≈ `-0.25`. An invalid output scores `0.0` (validity gate dominates).

### 7.4 Execution-order invariant

`submission_reward` MUST be first. `validity_reward` second (depends on `state["structure"]`). `stability_reward` third (consumes / populates `state["chgnet"]`). Everything else can be reordered. Verifiers executes reward functions in insertion order; preserve the order in `vf.Rubric(funcs=[...])`.

---

## 8. State management

The per-rollout `state` dict is the contract between tools, env loop, and rubric. Schema:

```python
{
    # Candidate registry — every propose_structure call writes here
    "candidates": {
        "c0": {"wyckoff": str, "structure": Structure | None,
               "valid": bool, "reason": str | None},
        ...
    },
    # CHGNet + novelty results — keyed by candidate_id
    "evaluations": {
        "c0": {"formation_energy": float, "e_above_hull": float,
               "max_similarity_to_known": float, "nearest_known": str | None, ...},
        ...
    },
    # Budget bookkeeping
    "evaluations_used": int,
    "evaluation_budget": int,
    # Submission
    "submission": str | None,           # candidate_id submitted (or None)
    "submission_structure": Structure | None,
    "best_evaluated": str | None,       # for no-submit fallback
    # Turn count (verifiers may also track this externally)
    "turn": int,
    # Termination sentinel — set by submit tool, read by env loop
    "_terminate": bool,                 # default False
}
```

After the rubric's `submission_reward` runs, the following are also set (so inherited rewards work):

```python
{
    "structure": Structure,             # = submission_structure or best_evaluated.structure
    "valid": True,                      # invariant after the bridge
    "chgnet": dict | None,              # cached if available, else stability_reward computes
}
```

**Mutability rule:** tools and rewards both write to `state`. Tools write *during* the rollout; rewards write *after*. Don't have rewards write keys that tools also write (avoids ordering bugs). The one exception is `state["chgnet"]`, which `submission_reward` populates from `state["evaluations"]` — but it doesn't overwrite tool writes, it derives a new key.

---

## 9. Termination & budgets

Two budgets, both per-rollout, both surfaced in the system prompt so the agent can plan against them.

### 9.1 `max_turns` (default: 8)

Hard cap on the number of LLM-emitted messages (each tool call counts as one turn). Covers reasoning + tool invocations + the final submit. Must be high enough for a typical successful rollout: 1 lookup + 2 proposals + 2 evaluations + 1 refinement + 1 submit = 7, with one slot of slack.

### 9.2 `max_evaluations` (default: 4)

Hard cap on `evaluate_structure` calls — the actual compute-bound resource. Enforced inside the tool (returns `{"error": "evaluation budget exhausted"}` once exceeded). Drives the `efficiency_reward`. Setting this too high lets the agent brute-force; too low and there's no room for iteration.

### 9.3 Termination paths

| Path                                  | What happens                                                                                                       |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `submit` called with valid candidate  | `state["_terminate"]=True`, env loop stops, rubric scores submitted structure. `submission_reward = +1.0`.         |
| `submit` called with invalid candidate | Tool returns error, episode continues. Agent must fix.                                                            |
| `max_turns` reached, no submit        | Env loop stops. `submission_reward` promotes `best_evaluated` to `submission_structure` (if any), returns `0.0`.  |
| `max_turns` reached, no valid candidate | `submission_reward` returns `-0.5`; `validity_reward` returns `0.0`; rollout score collapses.                    |

---

## 10. Upstream interface deltas

Three small additions to interfaces defined in Task 0 §7. None are reimplementations.

### 10.1 `ReferenceDB.lookup` accepts element lists

Task 0 §7.3 specified `lookup(formula: str)`. Extend to accept either a reduced formula or a comma-separated element list:

```python
async def lookup(self, query: str) -> list[dict]:
    """query: 'LiFePO4' (formula) OR 'Li, Fe, P, O' (element list)."""
```

Behaviour: element-list mode returns MP entries whose composition is a subset of the queried elements, sorted by `e_above_hull` ascending. Formula mode returns exact-composition matches. Both modes return the same dict shape.

### 10.2 SFT cold-start delta

Task 0 §10 specified an SFT pass on `<reasoning>...</reasoning><structure>...</structure>` targets. Task 1 RL on top of that SFT model will work, but with poor tool-call hygiene early in training. Recommend a short **tool-trace SFT pass**: generate ~5–10k synthetic traces of the form

```
[user prompt]
<reasoning>I'll first look up similar materials...</reasoning>
[tool_call lookup_similar(...)]
[tool_result {...}]
<reasoning>Based on these, I'll propose...</reasoning>
[tool_call propose_structure(...)]
[tool_result {valid: true, ...}]
[tool_call evaluate_structure(...)]
[tool_result {e_above_hull: 0.03, ...}]
[tool_call submit(...)]
```

Synthesis recipe (separate spec): take an MP-20 ground-truth structure, build a trace that "discovers" it via 1–2 lookups and 1–2 evaluations. The `answer` field already in the dataset is the structure; this just wraps it in a tool-call trajectory. Acceptance: SFT model produces a well-formed tool-call sequence on ≥80% of val prompts (no malformed tool args, ends with `submit`).

### 10.3 CHGNet caching across rollouts

Optional but high-value: hash `Structure` → `chgnet_result` across the whole training run. Many rollouts will re-propose near-duplicates. A simple `lru_cache` keyed on a canonical structure hash (e.g., StructureMatcher fingerprint or composition+spacegroup+lattice-quantized) typically yields a 2–5× speedup. Implement inside `CHGNetEvaluator`, transparent to tools and rubric.

---

## 11. Open decisions (do NOT silently pick)

1. **`max_turns` and `max_evaluations` defaults**. Defaults (8, 4) are conservative-ish. Sweep on a small held-out set after the first training run. Too tight → no time to iterate; too loose → agent learns to brute-force enumerate.
2. **Structural-modification tools**. Currently *not included*. If after the first run the agent shows clear "would have edited but couldn't" failure modes (e.g., repeatedly re-emitting nearly identical Wyckoff text with a single atom changed), add a `modify_structure(candidate_id, op, args)` tool with ops `substitute_element`, `set_lattice`, `change_spacegroup`. Defer until justified by observed behaviour.
3. **Process rewards**. Currently outcome-only (modulo `efficiency_reward`). A small per-improvement bonus (each evaluation that lowers `min(e_above_hull)` so far gets +0.1) would shape gradient signal but risks reward hacking via redundant tiny improvements. Park as an A/B knob.
4. **MACE as tool vs hidden validator**. v1 keeps MACE hidden (§6.2 rationale). If the MACE consistency penalty fires rarely (<5% of rollouts), it's contributing little signal and might be worth exposing — but only after running the experiment to measure.
5. **Tool call channel: native vs XML**. v1 assumes verifiers' native tool-call channel. If `vf.StatefulToolEnv` in the installed verifiers version requires XML-formatted tool calls embedded in assistant messages, adjust the parser and system prompt accordingly. The tool *handlers* don't change.
6. **No-submit penalty magnitude**. `submission_reward` gives `-0.5` for no valid output. This is mild; could be sharper (`-1.0` or `-2.0`) to discourage rollouts that wander without submitting. Calibrate against observed no-submit rate after the first run.
7. **Should `evaluate_structure` accept Wyckoff text directly** (bypassing `propose_structure`)? Currently no — the propose/evaluate split is intentional to surface validity failures cheaply. But if the agent always pairs them, fusing into one tool would reduce token overhead. Revisit after first run.
8. **`group_uniqueness` key for multi-turn**. Inherits Task 0's `(reduced_formula, space_group)` key applied to the *submitted* structure. Could alternatively reward diversity over *all proposed* structures in the group, not just submissions. Probably fine as-is for v1.

Don't choose silently. Leave a `TODO(decision)` comment where applicable and surface it.

---

## 12. Acceptance criteria

In addition to Task 0's criteria (§11 of Task 0 spec, which still apply to inherited components):

1. **Tool error handling**: each tool returns `{"error": ...}` rather than raising for at least these conditions: unknown `candidate_id`, invalid candidate, budget exhausted, malformed Wyckoff input.
2. **Budget enforcement**: with `max_evaluations=2`, the third `evaluate_structure` call returns `{"error": "evaluation budget exhausted", ...}` and `state["evaluations_used"]` is still 2 (no off-by-one).
3. **Submit path**: a scripted rollout that calls `propose → evaluate → submit` on a known stable MP-20 structure produces final reward > 3.0 and `state["submission"] is not None`.
4. **No-submit fallback**: a scripted rollout that calls `propose → evaluate → propose → evaluate` and then exhausts turns produces a non-zero (but `submission_reward = 0.0`) final reward, with `state["structure"]` set to the lower-`e_above_hull` of the two evaluated candidates.
5. **Invalid-submit guard**: a scripted attempt to `submit` an invalid candidate returns `{"submitted": False, ...}` and the episode continues (does not set `_terminate`).
6. **Smoke eval**: `prime eval run` against the SFT-cold-started Qwen3-4B on 20 prompts completes without error. Logs show non-zero `submission_reward`, non-zero `parser.get_format_reward_func()`, and at least one rollout with a positive `efficiency_reward`.
7. **No double-CHGNet**: when the submitted candidate was already evaluated in-rollout, `stability_reward` reads from `state["chgnet"]` rather than re-scoring (verify via a counter on `CHGNetEvaluator.score`).
8. **Group uniqueness wired**: with `rollouts_per_example=4`, all four rollouts submitting the same composition+spacegroup yields all-zero `group_uniqueness`; one unique yields 0.2 for that one. (Same test as Task 0, repeated through the multi-turn pipeline.)

Once 1–8 pass alongside the Task 0 criteria, Task 1 is ready for tool-trace SFT + RL training.

---

## 13. References

All Task 0 references apply. Additional:

- Yao et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR. (Loop structure.)
- Verifiers `StatefulToolEnv` docs: <https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/environments.md>
