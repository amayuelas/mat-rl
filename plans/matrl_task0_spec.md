# MatRL Task 0: Single-Turn Stability Environment

**Implementation spec for the first MatRL environment.**

Owner: Alfonso Mayuelas (NLP Group, UCSB). For an engineer or coding agent implementing the initial scaffolding.

---

## 1. Context (read this first)

MatRL is a suite of RL environments for LLM-based inorganic materials discovery. The full suite will have four progressively complex tasks (stability inverse design → property-targeted → multi-property Pareto → synthesis planning), eventually exposed as a `verifiers` `EnvGroup`.

**This spec covers Task 0 only**: a *single-turn* stability-targeted inverse design environment, used as the baseline against PLaID++ (Xu et al., 2025, arXiv:2509.07150). Task 0 is intentionally simpler than the multi-turn tasks described in the project doc — it exists so we can:

1. Validate the reward function (the hardest scientific component) in the simplest training setting.
2. Provide a clean apples-to-apples comparison against PLaID++ DPO.
3. De-risk the verifiers integration before adding tool calls and multi-turn rollouts.

Multi-turn tool-using environments (Tasks 1–4) will be built on top of this once Task 0 is stable.

**Out of scope for this spec:**
- Multi-turn / tool-using environments
- Curiosity-driven exploration rewards (parked)
- SFT training script (separate spec — but cold-start SFT is a prerequisite for RL to work, see §10)
- CHGNet / MACE / reference-DB *implementations* (only their interfaces are pinned here, see §7)

---

## 2. Stack and dependencies

- **RL framework**: [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) ≥ 0.1.8 (Prime Intellect)
- **Trainer**: `prime-rl` (later); for now, `prime eval run` for environment validation
- **Base model**: Qwen3-4B (for RL); also used for SFT cold-start
- **MLIPs**: CHGNet (primary reward), MACE-MP-0 (anti-reward-hacking check)
- **Structure tooling**: `pymatgen`, `pyxtal` (Wyckoff serialization, per PLaID++ methodology)
- **Data**: MP-20 (Xie et al., 2021) for SFT and RL train; WBM (via Matbench Discovery) for OOD eval

`pyproject.toml` deps (minimum):

```toml
dependencies = [
    "verifiers>=0.1.8",
    "pymatgen>=2024.0.0",
    "pyxtal>=1.0.0",
    "chgnet>=0.3.0",
    "mace-torch>=0.3.0",
    "datasets",
    "mp-api",
    "pandas",
    "pyarrow",
]
```

---

## 3. Repo layout

```
matrl/
├── envs/
│   └── stability_single_turn.py         # verifiers env (§5)
├── data/
│   └── targets.py                       # dataset builder (§4)
├── wyckoff/
│   ├── serialize.py                     # Structure → Wyckoff text
│   └── parse.py                         # Wyckoff text → Structure
├── evaluators/
│   ├── chgnet_wrapper.py                # async CHGNet (§7.1)
│   ├── mace_wrapper.py                  # async MACE-MP-0 (§7.2)
│   └── reference_db.py                  # novelty / lookup (§7.3)
├── rubrics/
│   └── stability.py                     # reward functions (§6)
├── tests/
│   ├── test_wyckoff_roundtrip.py
│   ├── test_rubric.py
│   └── test_env_smoke.py
└── pyproject.toml
```

The environment file must export `load_environment(...)` — required by the verifiers CLI.

---

## 4. Dataset

### 4.1 Sources

- **Train / val**: **MP-20** (Xie et al., 2021) — 45,231 inorganic crystals from Materials Project, all ≤20 atoms. Use the canonical CDVAE train/val/test splits (already standard in this literature; PLaID++ uses them). Available via Hugging Face or the CDVAE repo.
- **OOD test**: **WBM** subset from Matbench Discovery. Compositions not present in MP. Distributed as parquet from the Matbench Discovery release.

### 4.2 Prompt templates

Two target types, sampled 80% element-set / 20% formula:

```python
ELEMENT_SET_TEMPLATE = (
    "Propose a thermodynamically stable inorganic crystal structure "
    "containing the elements: {elements}. Maximum 20 atoms per primitive cell."
)
FORMULA_TEMPLATE = (
    "Propose a thermodynamically stable inorganic crystal structure with "
    "the formula {formula}."
)
```

System prompt teaches the *format spec only*, not a worked example (avoid biasing generation; SFT teaches the format more cleanly):

```python
SYSTEM_PROMPT = """You are a materials scientist proposing inorganic crystal structures.

Output structures in Wyckoff text representation with the following fields:
spacegroup: <int>
a=<float> b=<float> c=<float> alpha=<float> beta=<float> gamma=<float>
<element> <multiplicity><letter> <x> <y> <z>
... (one line per unique Wyckoff site)
"""
```

### 4.3 Row schema

Each row in the HF `Dataset`:

```python
{
    "prompt": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "<element-set or formula prompt>"},
    ],
    "answer": "<Wyckoff text for the matching MP-20 structure>",  # used by SFT only
    "info": '<JSON: elements, formula, target_type, split_source, max_atoms>',
}
```

The `answer` field is consumed by the SFT trainer (the matching MP-20 structure's Wyckoff text) and **ignored by the RL rubric** (reward comes from CHGNet on the model's generated structure, not from string match). Keeping it in the same dataset lets one builder serve both SFT and RL.

### 4.4 Builder skeleton

```python
# matrl/data/targets.py
import json
import random
from datasets import Dataset, load_dataset
from pymatgen.core import Structure
from matrl.wyckoff.serialize import structure_to_wyckoff_text

SYSTEM_PROMPT = """..."""  # as above

ELEMENT_SET_TEMPLATE = "Propose a thermodynamically stable inorganic crystal structure containing the elements: {elements}. Maximum 20 atoms per primitive cell."
FORMULA_TEMPLATE = "Propose a thermodynamically stable inorganic crystal structure with the formula {formula}."


def make_row(structure: Structure, mode: str, split_source: str) -> dict | None:
    """Build one dataset row. mode ∈ {'element_set', 'formula'}.

    Returns None if Wyckoff serialization fails (rare; ~1-3% of MP entries).
    """
    elements = sorted({str(s) for s in structure.composition.elements})
    formula = structure.composition.reduced_formula
    try:
        wyckoff = structure_to_wyckoff_text(structure)
    except Exception:
        return None

    if mode == "element_set":
        user = ELEMENT_SET_TEMPLATE.format(elements=", ".join(elements))
    else:
        user = FORMULA_TEMPLATE.format(formula=formula)

    info = {
        "elements": elements,
        "formula": formula,
        "target_type": mode,
        "split_source": split_source,
        "max_atoms": 20,
    }
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        "answer": wyckoff,
        "info": json.dumps(info),
    }


def build_mp20_dataset(split: str = "train", formula_frac: float = 0.2, seed: int = 0) -> Dataset:
    """Build prompts from canonical MP-20 splits."""
    rng = random.Random(seed)
    mp20 = load_dataset("Materials-Project/MP-20", split=split)  # adjust path to actual mirror
    rows = []
    for item in mp20:
        struct = Structure.from_str(item["cif"], fmt="cif")
        mode = "formula" if rng.random() < formula_frac else "element_set"
        row = make_row(struct, mode=mode, split_source=f"mp20_{split}")
        if row is not None:
            rows.append(row)
    rng.shuffle(rows)
    return Dataset.from_list(rows)


def build_wbm_test_set(parquet_path: str, n: int = 1000, seed: int = 0) -> Dataset:
    """OOD test set from Matbench Discovery's WBM release."""
    import pandas as pd
    rng = random.Random(seed)
    df = pd.read_parquet(parquet_path)
    rows = []
    for _, item in df.sample(n=n, random_state=seed).iterrows():
        struct = Structure.from_dict(item["initial_structure"])
        mode = "formula" if rng.random() < 0.2 else "element_set"
        row = make_row(struct, mode=mode, split_source="wbm_ood")
        if row is not None:
            rows.append(row)
    return Dataset.from_list(rows)
```

### 4.5 Logging

Log Pyxtal serialization failure rate. Expected: 1–3%. If it spikes above 5%, stop and investigate — likely a Pyxtal version issue or a class of structures (e.g., disordered occupancies) we're not handling.

---

## 5. Environment

### 5.1 Class choice

Use **`vf.SingleTurnEnv`** for Task 0. Multi-turn / tool-using versions will use `vf.StatefulToolEnv` and live in separate files.

### 5.2 Parser

Use `vf.XMLParser(fields=["reasoning", "structure"])` to extract the model's reasoning trace and Wyckoff string from a structured completion:

```
<reasoning>...chemical reasoning...</reasoning>
<structure>spacegroup: 166
a=3.0 b=3.0 c=14.5 ...
Li 3a 0.0 0.0 0.0
...</structure>
```

Pass the parser to both the environment and the rubric (so reward functions can access it by name as `parser`).

### 5.3 `load_environment`

```python
# matrl/envs/stability_single_turn.py
import verifiers as vf
from matrl.data.targets import build_mp20_dataset, build_wbm_test_set, SYSTEM_PROMPT
from matrl.evaluators.chgnet_wrapper import build_chgnet
from matrl.evaluators.mace_wrapper import build_mace
from matrl.evaluators.reference_db import build_ref_db
from matrl.rubrics.stability import (
    validity_reward,
    stability_reward,
    novelty_reward,
    mace_consistency,
    group_uniqueness,
)


def load_environment(
    split: str = "train",
    eval_split: str = "val",
    wbm_parquet: str | None = None,
    **kwargs,
) -> vf.Environment:
    chgnet = build_chgnet()
    mace = build_mace()
    ref_db = build_ref_db()

    train_dataset = build_mp20_dataset(split=split)
    eval_dataset = (
        build_wbm_test_set(wbm_parquet) if wbm_parquet
        else build_mp20_dataset(split=eval_split)
    )

    parser = vf.XMLParser(fields=["reasoning", "structure"])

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
    # Format-compliance metric (weight=0; observability only)
    rubric.add_metric(parser.get_format_reward_func())

    return vf.SingleTurnEnv(
        dataset=train_dataset,
        eval_dataset=eval_dataset,
        rubric=rubric,
        parser=parser,
        system_prompt=SYSTEM_PROMPT,
        **kwargs,
    )
```

---

## 6. Rubric (rewards)

All reward functions are **async** and return `float`. Verifiers calls them in insertion order; `state` is shared and mutable across functions in a single rollout.

### 6.1 Reward functions

| Function              | Weight | Purpose                                                        |
| --------------------- | ------ | -------------------------------------------------------------- |
| `validity_reward`     | 1.0    | Hard gate: 1.0 if Wyckoff parses + charge-balanced, else 0.0   |
| `stability_reward`    | 2.0    | Primary signal: bounded transform of CHGNet `e_above_hull`     |
| `novelty_reward`      | 0.5    | `1 - max_similarity_to_known` vs. reference DB                 |
| `mace_consistency`    | 1.0    | Negative reward if CHGNet/MACE disagree by >δ (anti-hacking)   |
| `group_uniqueness`    | 0.3    | Group-level: bonus for being unique within GRPO group          |

Plus a `parser.get_format_reward_func()` metric (weight=0) for observability — first failure mode you'll see is malformed outputs.

### 6.2 Function signatures

```python
# matrl/rubrics/stability.py
import math
import json


async def validity_reward(parser, completion, state, **kwargs) -> float:
    """1.0 if the structure parses and is charge-balanced, else 0.0.

    Stores parsed Structure in state['structure'] for downstream funcs.
    """
    parsed = parser.parse_answer(completion)
    wyckoff = getattr(parsed, "structure", None)
    if not wyckoff:
        return 0.0
    from matrl.wyckoff.parse import wyckoff_to_structure, is_charge_balanced
    try:
        struct = wyckoff_to_structure(wyckoff)
    except Exception:
        return 0.0
    if not is_charge_balanced(struct):
        return 0.0
    state["structure"] = struct
    state["valid"] = True
    return 1.0


async def stability_reward(state, chgnet, **kwargs) -> float:
    """Bounded transform of e_above_hull from CHGNet.

    Returns 0 if invalid. exp(-max(e_hull, 0)/τ) with τ = 0.05 eV/atom.
    """
    if not state.get("valid"):
        return 0.0
    result = await chgnet.score(state["structure"])
    state["chgnet"] = result   # cache for mace_consistency
    e_hull = result["e_above_hull"]
    TAU = 0.05  # eV/atom — TBD §9
    return max(0.0, math.exp(-max(e_hull, 0.0) / TAU))


async def novelty_reward(state, ref_db, **kwargs) -> float:
    """1 - max structural similarity to any known material in ref DB."""
    if not state.get("valid"):
        return 0.0
    sim, nearest = await ref_db.max_similarity(state["structure"])
    state["novelty"] = {"max_sim": sim, "nearest": nearest}
    return 1.0 - sim


async def mace_consistency(state, mace, **kwargs) -> float:
    """Penalty if CHGNet and MACE disagree on formation energy.

    Returns -1.0 if |E_CHGNet - E_MACE| > δ (eV/atom), else 0.0.
    """
    if "chgnet" not in state:
        return 0.0
    mace_result = await mace.score(state["structure"])
    gap = abs(state["chgnet"]["formation_energy"] - mace_result["formation_energy"])
    state["chgnet_mace_gap"] = gap
    DELTA = 0.1  # eV/atom — TBD §9
    return -1.0 if gap > DELTA else 0.0


async def group_uniqueness(states, **kwargs) -> list[float]:
    """Group-level reward: 0.2 bonus if this rollout's structure is unique
    within the GRPO group (defined by composition + space group).

    Plural-arg signature signals to verifiers that this is a group reward.
    """
    keys = []
    for s in states:
        struct = s.get("structure")
        if struct is None:
            keys.append(None)
        else:
            keys.append((struct.composition.reduced_formula, struct.get_space_group_info()[1]))
    return [0.2 if k is not None and keys.count(k) == 1 else 0.0 for k in keys]
```

### 6.3 Execution-order invariant

`validity_reward` MUST be first. It populates `state["structure"]` and `state["valid"]`, which all downstream functions depend on. Verifiers executes reward functions in insertion order; preserve this order in `vf.Rubric(funcs=[...])`.

### 6.4 Final reward

Verifiers computes the weighted sum automatically. With the weights above, a valid + maximally stable + novel + MACE-consistent + unique-within-group structure scores ~`1.0*1 + 2.0*1 + 0.5*1 + 1.0*0 + 0.3*0.2 ≈ 3.56` (before any negative MACE penalty). An invalid output scores `0.0`.

---

## 7. Upstream interfaces (NOT implemented in this spec)

These three modules are blocking dependencies. Implement them with the following **public interfaces**; internal implementation choices (batching, caching, GPU pool management) can vary.

### 7.1 `matrl/evaluators/chgnet_wrapper.py`

```python
class CHGNetEvaluator:
    """Async wrapper around CHGNet for single-point energy evaluation.

    NOTE: No relaxation — single-point only (per project decision; relaxation
    too slow for the reward inner loop).
    """
    async def score(self, structure: "pymatgen.core.Structure") -> dict:
        """
        Returns:
            {
                "formation_energy": float,   # eV/atom
                "e_above_hull": float,       # eV/atom, vs MP convex hull
                "valid": bool,               # False if structure rejected
            }
        """
        ...

def build_chgnet() -> CHGNetEvaluator:
    ...
```

Convex hull reference: precompute and cache the MP convex hull on first run.

### 7.2 `matrl/evaluators/mace_wrapper.py`

```python
class MACEEvaluator:
    """Async wrapper around MACE-MP-0 — used only as a consistency check."""
    async def score(self, structure: "pymatgen.core.Structure") -> dict:
        """Returns {'formation_energy': float}."""
        ...

def build_mace() -> MACEEvaluator:
    ...
```

### 7.3 `matrl/evaluators/reference_db.py`

```python
class ReferenceDB:
    """Materials Project structure index for novelty checks."""
    async def max_similarity(self, structure: "pymatgen.core.Structure") -> tuple[float, str | None]:
        """
        Returns (similarity in [0,1], mp_id of nearest match or None).
        Use pymatgen's StructureMatcher; pre-index MP structures by composition.
        """
        ...

    async def lookup(self, formula: str) -> list[dict]:
        """Return known MP entries with the given reduced formula."""
        ...

def build_ref_db() -> ReferenceDB:
    ...
```

---

## 8. Wyckoff serialization

Two modules, must round-trip on ≥97% of MP-20.

### 8.1 `wyckoff/serialize.py`

```python
def structure_to_wyckoff_text(structure: "pymatgen.core.Structure") -> str:
    """Serialize via Pyxtal, matching PLaID++ format (Xu et al., 2025).

    IMPORTANT: When PLaID++ code is available, replace this with their
    exact serializer for tokenization parity. Until then, follow the
    schema in §4.2.
    """
    ...
```

Format (exact):

```
spacegroup: <int>
a=<float> b=<float> c=<float> alpha=<float> beta=<float> gamma=<float>
<element> <multiplicity><letter> <x:.4f> <y:.4f> <z:.4f>
... (one line per unique Wyckoff site)
```

Whitespace, decimal precision, and field ordering must be deterministic — different conventions break SFT loss meaninglessly.

### 8.2 `wyckoff/parse.py`

```python
def wyckoff_to_structure(text: str) -> "pymatgen.core.Structure":
    """Inverse of structure_to_wyckoff_text. Raises on malformed input."""
    ...

def is_charge_balanced(structure: "pymatgen.core.Structure") -> bool:
    """Use pymatgen's BVAnalyzer or oxidation_state.guess to check."""
    ...
```

### 8.3 Round-trip test (acceptance criterion)

```python
# tests/test_wyckoff_roundtrip.py
def test_roundtrip_mp20_train():
    """For 1000 random MP-20 train structures, parse(serialize(s)) ≈ s.

    'Approximately equal' = pymatgen StructureMatcher with default tolerances.
    Acceptance: ≥97% pass.
    """
    ...
```

---

## 9. Open decisions (do NOT silently pick)

These need a deliberate call before training, not engineer-defaulted:

1. **PLaID++ exact serializer**. We're matching the format; for tokenization parity, swap in PLaID++'s actual serializer from their open-source repo once located. Until then, use the placeholder in §8 and flag this.
2. **Stability transform τ**. Currently `0.05` eV/atom in §6.2. Affects gradient signal sharpness. Sweep on val set after first training run.
3. **MACE consistency threshold δ**. Currently `0.1` eV/atom in §6.2. Should be calibrated against the empirical CHGNet–MACE distribution on MP-20 (compute the distribution before settling).
4. **Group uniqueness key**. Currently `(reduced_formula, space_group)`. Could be looser (composition only) or stricter (full structure hash). Affects how aggressively diversity is rewarded.
5. **Single-turn `max_total_completion_tokens`**. Wyckoff strings can be long for big cells. Set high enough that truncation isn't a confound.

Don't choose silently. If a decision is needed and unclear, leave a `TODO(decision)` comment and surface it.

---

## 10. SFT cold-start (out of scope but blocking)

Task 0 RL training requires an SFT cold-started model. The same `build_mp20_dataset(split="train")` output is the SFT corpus — the `answer` column is the SFT target. Recipe (separate spec, summarized for context):

- Base model: Qwen3-4B
- Method: LoRA fine-tuning (per PLaID++ methodology)
- Objective: standard causal LM on `<reasoning>...</reasoning>\n<structure>...</structure>` targets, where the `<reasoning>` portion can be synthesized (e.g., template "I'll propose a structure with space group X because...") for the SFT data, OR omitted from SFT and learned via RL.
- Acceptance: SFT model produces parseable Wyckoff on ≥80% of val prompts (measured via `parser.get_format_reward_func()`).

Without SFT cold-start, RL will spend most rollouts on malformed outputs and signal will be near zero.

---

## 11. Acceptance criteria

To consider Task 0 environment complete and ready for SFT+RL:

1. **Wyckoff round-trip**: ≥97% on 1000-structure MP-20 sample (§8.3).
2. **Charge-balance detection**: passes test on 50 hand-picked balanced and 50 unbalanced examples.
3. **Smoke eval**: `prime eval run` against base Qwen3-4B (no SFT) on 20 prompts completes without error, even if rewards are mostly zero. Logs show non-zero `parser.get_format_reward_func()` and `num_proposals` metrics.
4. **CHGNet wrapper**: `CHGNetEvaluator().score()` returns sensible values for 10 known stable MP-20 structures (e_above_hull ≈ 0).
5. **Group-uniqueness wiring**: with `rollouts_per_example=4`, all four rollouts producing the same structure yields all zeros; one unique yields 0.2 for that one.

Once 1–5 pass, the env is ready for the SFT cold-start + RL training loop.

---

## 12. References

- Xu et al. (2025). *PLaID++: Crystal Structure Generation with Preference Optimization.* arXiv:2509.07150. **Primary baseline.**
- Xie et al. (2021). *Crystal Diffusion Variational Autoencoder for Periodic Material Generation.* (Source of MP-20.)
- Deng et al. (2023). *CHGNet…* Nature Machine Intelligence.
- Batatia et al. (2023). *MACE-MP-0.* arXiv:2401.00096.
- Riebesell et al. (2025). *Matbench Discovery.* (Source of WBM OOD set.)
- Verifiers docs: <https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/environments.md>
