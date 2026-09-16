"""Build HF datasets for Task 0 prompts (MP-20 train/val, optional WBM OOD)."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from pymatgen.core import Structure

from matrl.wyckoff.serialize import structure_to_wyckoff_text

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_MULTITURN = """You are a materials scientist tasked with proposing a novel inorganic crystal structure that is thermodynamically stable and distinct from known Materials Project entries. You work iteratively, using tools to propose candidates, evaluate them, and refine before submitting your final answer.

You have access to these tools:
- retrieve_materials(query): Look up known Materials Project entries. Cheap, unlimited. Returns e_above_hull, bulk_modulus_gpa, hhi, band_gap when available. Query: formula or element list (e.g. "Li, Fe, O").
- propose_structure(wyckoff_text): Register a candidate structure. Cheap — validity check only (parse + charge balance). Returns candidate_id. Does NOT score stability.
- substitute_element(candidate_id, site_index, new_element): Replace one atom site on an existing candidate. site_index is 0-based over the atoms of YOUR Wyckoff text expanded in order (a 4a site contributes 4 consecutive indices). Cheap — re-validates charge balance.
- check_novelty(candidate_id): Check similarity to known Materials Project entries. Cheap, unlimited. A candidate that matches a known structure (novel=false) earns almost no stability reward — screen BEFORE spending evaluations.
- evaluate_structure(candidate_id): Score stability with an ML interatomic potential (e_above_hull, formation energy) plus an hhi readout. EXPENSIVE — budget is {max_evaluations} calls per episode.
- submit(candidate_id): Submit your final answer. Ends the episode.

Wyckoff text format:
spacegroup: <int>
a=<float> b=<float> c=<float> alpha=<float> beta=<float> gamma=<float>
<element> <multiplicity><letter> <x> <y> <z>
... (one line per unique Wyckoff site)

Rules for site lines:
- <wyckoff_position> is the multiplicity and letter joined with NO space: e.g. `4a`, `8c`, `24f`.
- <x> <y> <z> are decimals in [0, 1) like `0.5000`. Do not use fractions like `1/3`.
- Exactly 5 fields per site line, separated by single spaces.

Notes on stability:
- e_above_hull <= 0.0 eV/atom means thermodynamically stable.
- 0.0 < e_above_hull <= 0.05 eV/atom is metastable (often synthesizable).
- e_above_hull > 0.1 eV/atom is generally not viable.

Novelty is required, not optional: a structure that matches a known Materials Project entry scores ≈0 regardless of stability. Submit only novel candidates.

Strategy: retrieve_materials → propose or substitute → check_novelty → evaluate promising novel candidates → submit your best within budget. You have at most {max_turns} turns total. You MUST end by calling submit(candidate_id); failing to submit forfeits most of your reward.

Turn economics — read carefully, this is where episodes are lost:
- A tool result arrives on the turn AFTER you call it. A plan of "evaluate, see the result, then submit" therefore needs TWO turns. It can never complete on your last turn.
- You may emit SEVERAL tool calls in one message. On your last turn, pair them: call evaluate_structure(c) AND submit(c) together in the same message.
- Submitting your best UNEVALUATED candidate scores far better than not submitting at all. When the turn budget runs out, submit what you have — do not spend the final turn on one more check.
- This holds even when your last evaluation came back BAD: a poor candidate submitted still scores far better than nothing submitted. NEVER answer a bad final-turn result by proposing a new candidate — a proposal made on the final turn can never be submitted.
{xml_reasoning_instructions}"""

# Replaces the last turn-economics line above when the env is built with
# final_turn_propose_hint=True (the turn-limit ablation). True for every
# budget since the reward began honoring a propose_structure paired with its
# submit in the final message (matrl/rubrics/multiturn.py
# _materialize_trailing_proposals); the default prompt keeps the older,
# conservative wording so the prompt of a running lineage does not change
# under it. Candidate ids are assigned in emission order, c0, c1, ..., so the
# id of a proposal in the same message is predictable.
FINAL_TURN_PROPOSE_SENTENCE = (
    "NEVER answer a bad final-turn result by proposing a new candidate — a "
    "proposal made on the final turn can never be submitted."
)
FINAL_TURN_PROPOSE_HINT = (
    "A proposal made on the final turn is only useful if you submit it in the "
    "SAME message: candidate ids are assigned in order (c0, c1, ...), so pair "
    "propose_structure(...) with submit(<its id>) — e.g. your first proposal "
    "is c0. With a very small turn budget this propose-and-submit pair is the "
    "whole episode."
)

# Gemini-era workaround, appended to SYSTEM_PROMPT_MULTITURN unless
# MATRL_XML_REASONING=0. Gemini's OpenAI-compat endpoint exposes no reasoning
# channel, so the r8 collection asked for reasoning as literal <reasoning> XML
# in the visible message (~37% compliance; convert_rollouts_to_sft.py
# relocates it into reasoning_content). A native-reasoning teacher (GLM,
# DeepSeek, Kimi, ...) already reasons in its own channel — for those set
# MATRL_XML_REASONING=0 or the model reasons TWICE, burning output budget
# (measured in the GLM-5.2 pilot, 2026-08-30: 168/186 turns carried BOTH).
XML_REASONING_INSTRUCTIONS = """
Say your reasoning out loud. Begin EVERY message with a <reasoning> block, then emit your tool calls as normal tool calls. Never send a message with empty text.
<reasoning>
At most 60 words: what the last tool result told you, and what you are doing about it on this turn.
</reasoning>

Worked example of one turn — the reasoning is the message text, the call is a real tool call, not text:
<reasoning>
Retrieval returned no K-Nb-Cl entry under 0.1 eV/atom, so the K2NbCl6 antifluorite packing in Fm-3m looks unexplored. Proposing it now, then screening novelty before I spend an evaluation on it.
</reasoning>
→ propose_structure(wyckoff_text="spacegroup: 225 ...")

This holds on the turn you call submit too: say why that candidate is the best one you found.
"""


def xml_reasoning_enabled() -> bool:
    """Whether prompts/nudges should demand literal <reasoning> XML blocks."""
    return os.environ.get("MATRL_XML_REASONING", "1") != "0"


SYSTEM_PROMPT = """You are a materials scientist proposing inorganic crystal structures.

Reply in this exact XML format and nothing else:
<reasoning>
At most 100 words of chemical reasoning. Do not exceed this budget.
</reasoning>
<structure>
spacegroup: <int>
a=<float> b=<float> c=<float> alpha=<float> beta=<float> gamma=<float>
<element> <wyckoff_position> <x> <y> <z>
... (one line per unique Wyckoff site)
</structure>

Rules for site lines:
- <wyckoff_position> is the multiplicity and letter joined with NO space: e.g. `4a`, `8c`, `24f`.
- <x> <y> <z> are decimals in [0, 1) like `0.5000`. Do not use fractions like `1/3`.
- Exactly 5 fields per site line, separated by single spaces.

Worked example for NaCl (rock salt):
<reasoning>
Rock salt structure of NaCl, Fm-3m (225), with Na on 4a and Cl on 4b.
</reasoning>
<structure>
spacegroup: 225
a=5.6402 b=5.6402 c=5.6402 alpha=90.00 beta=90.00 gamma=90.00
Na 4a 0.0000 0.0000 0.0000
Cl 4b 0.5000 0.5000 0.5000
</structure>
"""

# "composed only of": round-3 wording. The earlier "containing the elements"
# permitted (and RL round 2 exploited) adding extra elements — the constraint
# gate now enforces the exact element set, and the prompt states that contract.
ELEMENT_SET_TEMPLATE = (
    "Propose a thermodynamically stable inorganic crystal structure "
    "composed only of the elements: {elements}. Maximum 20 atoms per primitive cell."
)
FORMULA_TEMPLATE = (
    "Propose a thermodynamically stable inorganic crystal structure with "
    "the formula {formula}."
)
# Unconditional mode: no composition constraint. Deliberately does NOT condition
# on atom count (a diffusion-model artifact — the LLM choosing its own cell is
# part of what we measure). Feeds the mSUN / PLaID++ / Park&Walsh comparison;
# see plans/matrl_eval_conditioning_plan.md §5.
UNCONDITIONAL_TEMPLATE = (
    "Propose a thermodynamically stable, novel inorganic crystal structure. "
    "Maximum 20 atoms per primitive cell."
)

# Property-conditioned modes (PLaID++ task definitions, adopted 2026-08-25).
#
# What changed and why: rounds 5-6 conditioned on a CONTINUOUS per-row target
# with a tight window ("band gap near 2.34 eV +/-0.2"). That is a strictly
# harder task than the literature baseline we compare against, and r6 measured
# no RL gain on it (band-gap lift 4.31 -> 3.29, bulk flat at 2.09). PLaID++
# (arXiv 2509.07150) conditions on COARSE CLASSES instead: band gap in one of
# three bins, bulk modulus above a threshold. Adopting their definitions makes
# our numbers directly comparable to theirs AND makes the reward far denser
# (a bin is a ~1 eV window, not a 0.2 eV one).
#
# Consequence worth stating: the target no longer comes from the source row,
# so prompts are no longer "achievable by construction" and the machinery that
# existed to enforce that (the band-gap agreement filter, the bulk enrichment
# table as a prompt dependency, the eligible-fraction rescaling) is gone. The
# bins are populated enough in MP-20 that per-row achievability is moot:
# measured on the train pool, 30% of rows sit >=3 eV, 50% in [1, 3), 20% <1.
BAND_GAP_TEMPLATE = (
    "Propose a thermodynamically stable inorganic crystal structure with "
    "{description}. Maximum 20 atoms per primitive cell."
)

# (lo, hi, prompt phrase). hi=None means unbounded above.
# The low bin starts at 0.1 eV rather than 0.0 on purpose: ~half of MP-20 is
# metallic, so a bin containing zero would be satisfied by almost any structure
# a stability-trained policy already emits — every rollout in a GRPO group
# would score 1.0 and the advantage would be identically zero. Asking for a
# small but REAL gap keeps the bin a target instead of a freebie.
BAND_GAP_BINS: dict[str, tuple[float, float | None, str]] = {
    "wide": (
        3.0,
        None,
        "a wide electronic band gap of at least 3.0 eV (PBE scale)",
    ),
    "moderate": (
        1.0,
        3.0,
        "a moderate electronic band gap between 1.0 and 3.0 eV (PBE scale)",
    ),
    "low": (
        0.1,
        1.0,
        "a small but non-zero electronic band gap between 0.1 and 1.0 eV "
        "(PBE scale)",
    ),
}
# Sampling mix over the bins. `low` is down-weighted because it is the
# cheapest bin to satisfy from a stability-trained prior (see above); wide and
# moderate carry the signal.
DEFAULT_BAND_GAP_BIN_WEIGHTS: dict[str, float] = {
    "wide": 0.45,
    "moderate": 0.45,
    "low": 0.10,
}

# Bulk modulus: one-sided threshold, PLaID++'s "superhard" framing.
BULK_MODULUS_TEMPLATE = (
    "Propose a thermodynamically stable inorganic crystal structure with a "
    "bulk modulus of at least {k:.0f} GPa. Maximum 20 atoms per primitive "
    "cell."
)
# PLaID++ trains and reports on a single >=325 GPa threshold. We do NOT train
# there: measured on the equflashv2-enriched MP-20 pool (n=5005), only 0.8% of
# real materials clear 325 GPa (>=150: 25.4%, >=200: 8.6%, >=300: 1.1%). Their
# DPO ranks (high-BM, low-BM) pairs, so a gradient exists even when neither
# side clears the bar; our GRPO groups of 8 would contain no hit at all and
# produce zero advantage. So training draws from a ladder of thresholds and
# the reward ramps below each one, while 325 stays available as the
# paper-comparable EVAL threshold.
BULK_MODULUS_THRESHOLDS_GPA: tuple[float, ...] = (150.0, 200.0, 300.0)
DEFAULT_BULK_MODULUS_THRESHOLD_WEIGHTS: tuple[float, ...] = (0.5, 0.3, 0.2)
# The thresholds are absolute numbers, so they only mean what they say on the
# potential that grades them: backends disagree by tens of GPa (MgO:
# equflashv2 162 vs CHGNet 111), which moves a 300 GPa bar by ~1.5x. Rows
# record the backend the ladder was calibrated on so the grader can warn.
BULK_MODULUS_THRESHOLD_SCALE = "equflashv2"

DEFAULT_PROPERTY_TARGETS_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "property_targets"
)


def band_gap_bin(name: str) -> tuple[float, float | None, str]:
    try:
        return BAND_GAP_BINS[name]
    except KeyError:
        raise ValueError(
            f"unknown band-gap bin {name!r}; expected one of "
            f"{sorted(BAND_GAP_BINS)}"
        ) from None


def sample_band_gap_bin(rng: random.Random) -> str:
    names = list(BAND_GAP_BINS)
    weights = [DEFAULT_BAND_GAP_BIN_WEIGHTS[n] for n in names]
    return rng.choices(names, weights=weights, k=1)[0]


def sample_bulk_modulus_threshold(rng: random.Random) -> float:
    return rng.choices(
        list(BULK_MODULUS_THRESHOLDS_GPA),
        weights=list(DEFAULT_BULK_MODULUS_THRESHOLD_WEIGHTS),
        k=1,
    )[0]


def load_bulk_targets(
    split: str, parquet_path: str | os.PathLike[str] | None = None
) -> dict[str, tuple[float, str]]:
    """material_id -> (bulk_modulus_gpa, mlip backend) from the enrichment table.

    No longer a PROMPT dependency: thresholds are fixed numbers, not per-row
    enriched targets, so a build never reads this. It survives as the
    empirical modulus distribution behind
    ``matrl.metrics.property_baseline`` — the "what would luck give you"
    denominator for threshold hit rates.

    Resolution order: explicit path, ``MATRL_BULK_TARGETS_PARQUET``, then the
    default ``data/property_targets/mp20_<split>_bulk.parquet``.
    """
    path = Path(
        parquet_path
        or os.environ.get("MATRL_BULK_TARGETS_PARQUET", "").strip()
        or DEFAULT_PROPERTY_TARGETS_DIR / f"mp20_{split}_bulk.parquet"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"bulk-modulus target table not found: {path}. Build it against "
            "the SAME reward engine the run will use: "
            f".venv/bin/python scripts/enrich_bulk_modulus_targets.py "
            f"--split {split}"
        )
    import pandas as pd

    df = pd.read_parquet(path)
    return {
        str(r["material_id"]): (float(r["bulk_modulus_gpa"]), str(r["mlip"]))
        for _, r in df.iterrows()
    }


# Default HF dataset; override via MATRL_MP20_DATASET.
# The canonical `Materials-Project/MP-20` is no longer published on the Hub;
# `nimashoghi/mp20` is a faithful CDVAE-style mirror with train/val/test splits of
# 27136/9047/9046 and a `cif` column matching the row_to_structure expectations.
DEFAULT_MP20_DATASET = "nimashoghi/mp20"

# On-disk cache for built (prompt, answer) rows. Building from scratch is
# dominated by pyxtal symmetry analysis (~50-500ms/row × ~36k rows) and is
# pure waste on every re-run. Cache is keyed by (dataset, split, seed,
# formula_frac); override with MATRL_CACHE_DIR; force rebuild with
# MATRL_REBUILD_CACHE=1.
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "cache" / "mp20"

# OOD eval: Matbench Discovery WBM parquet (see README). Set MATRL_WBM_PARQUET to enable.
DEFAULT_WBM_MAX_ATOMS = 20


def row_to_structure(item: dict[str, Any]) -> Structure:
    """Resolve structure from an HF row (handles common MP-20 column layouts)."""
    if item.get("cif"):
        return Structure.from_str(str(item["cif"]), fmt="cif")
    s = item.get("structure")
    if s is None:
        raise KeyError("Row has neither 'cif' nor 'structure'")
    if isinstance(s, str):
        return Structure.from_str(s, fmt="json")
    if isinstance(s, dict):
        return Structure.from_dict(s)
    raise TypeError(f"Unsupported structure column type: {type(s)}")


def wbm_steps_from_env(env_var: str = "MATRL_WBM_STEPS") -> list[int] | None:
    """Parse ``\"4,5\"`` or ``\"3-5\"`` (inclusive range) from an environment variable."""
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return None
    out: list[int] = []
    for part in raw.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part and part[0].isdigit():
            a, _, b = part.partition("-")
            if a.isdigit() and b.isdigit():
                lo, hi = int(a), int(b)
                if lo > hi:
                    lo, hi = hi, lo
                out.extend(range(lo, hi + 1))
                continue
        out.append(int(part))
    return out or None


def wbm_substitution_step(material_id: Any) -> int | None:
    """Parse WBM substitution round from id like ``wbm-3-70804`` -> ``3``."""
    if material_id is None:
        return None
    s = str(material_id).strip()
    if not s.startswith("wbm-"):
        return None
    parts = s.split("-")
    if len(parts) >= 3 and parts[1].isdigit():
        return int(parts[1])
    return None


def _coerce_struct_arrays(d: dict[str, Any]) -> dict[str, Any]:
    """Coerce numpy object-arrays inside a pymatgen-dict to plain lists.

    Some WBM-compatible parquets (e.g. ``nimashoghi/wbm``) store
    ``lattice.matrix`` and per-site ``xyz``/``abc`` as numpy object-arrays of
    1-D arrays. pymatgen ``Lattice.__init__`` calls
    ``np.array(matrix, dtype=float64).reshape(3, 3)`` which fails on that
    shape (``setting an array element with a sequence``). Normalize so
    ``Structure.from_dict`` can ingest the row.
    """
    import numpy as _np

    lat = d.get("lattice")
    if isinstance(lat, dict):
        m = lat.get("matrix")
        if isinstance(m, _np.ndarray) and m.dtype == object:
            lat["matrix"] = [list(map(float, row)) for row in m]
    sites = d.get("sites")
    if isinstance(sites, (list, _np.ndarray)):
        for site in sites:
            if isinstance(site, dict):
                for k in ("xyz", "abc"):
                    v = site.get(k)
                    if isinstance(v, _np.ndarray):
                        site[k] = [float(x) for x in v]
    return d


def wbm_row_to_structure(row: dict[str, Any]) -> Structure | None:
    """Extract initial pymatgen Structure from a WBM / Matbench-style table row."""
    for key in ("initial_structure", "structure"):
        val = row.get(key)
        if val is None:
            continue
        if isinstance(val, dict):
            if "lattice" in val and ("sites" in val or "species" in val):
                return Structure.from_dict(_coerce_struct_arrays(val))
            if "structure" in val and isinstance(val["structure"], dict):
                return Structure.from_dict(_coerce_struct_arrays(val["structure"]))
        if isinstance(val, str) and val.strip().startswith("{"):
            return Structure.from_str(val, fmt="json")
    cse = row.get("computed_structure_entry")
    if isinstance(cse, dict) and "structure" in cse:
        return Structure.from_dict(cse["structure"])
    return None


def make_row(
    structure: Structure,
    mode: str,
    split_source: str,
    *,
    band_gap_bin_name: str | None = None,
    bulk_modulus_min_gpa: float | None = None,
) -> dict[str, Any] | None:
    """Build one dataset row.

    mode ∈ {'element_set', 'formula', 'unconditional', 'band_gap',
    'bulk_modulus'}; ``band_gap_bin_name`` (a key of ``BAND_GAP_BINS``) is
    required for the band_gap mode, ``bulk_modulus_min_gpa`` (GPa) for the
    bulk_modulus mode. Both conditions are drawn from a fixed ladder rather
    than from ``structure`` — the source row only sizes the corpus slice.
    """
    if mode == "unconditional":
        # No constraint, no reference answer: the source structure only sizes
        # the corpus slice. Every unconditional prompt is identical — sample
        # diversity comes from temperature sampling, and the in-group duplicate
        # gate does the anti-collapse work during GRPO.
        return {
            "prompt": [{"role": "user", "content": UNCONDITIONAL_TEMPLATE}],
            "answer": "",
            "info": json.dumps(
                {
                    "target_type": "unconditional",
                    "split_source": split_source,
                    "max_atoms": 20,
                }
            ),
        }

    elements = sorted({str(el) for el in structure.composition.elements})
    formula = structure.composition.reduced_formula
    try:
        wyckoff = structure_to_wyckoff_text(structure)
    except Exception as e:
        logger.debug("Wyckoff serialization failed: %s", e)
        return None

    if mode == "element_set":
        user = ELEMENT_SET_TEMPLATE.format(elements=", ".join(elements))
    elif mode == "formula":
        user = FORMULA_TEMPLATE.format(formula=formula)
    elif mode == "band_gap":
        if band_gap_bin_name is None:
            return None
        gap_lo, gap_hi, gap_phrase = band_gap_bin(band_gap_bin_name)
        user = BAND_GAP_TEMPLATE.format(description=gap_phrase)
    elif mode == "bulk_modulus":
        if bulk_modulus_min_gpa is None:
            return None
        user = BULK_MODULUS_TEMPLATE.format(k=bulk_modulus_min_gpa)
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    if mode == "bulk_modulus":
        # Same shape as band_gap below: no composition keys (the constraint IS
        # the property). ``k_scale`` is the backend the threshold ladder was
        # calibrated on, so a grader running a different potential can warn
        # that the bar it is enforcing is not the bar that was set.
        info: dict[str, Any] = {
            "target_type": "bulk_modulus",
            "target_bulk_modulus_min_gpa": float(bulk_modulus_min_gpa),
            "k_scale": BULK_MODULUS_THRESHOLD_SCALE,
            "source_formula": formula,
            "split_source": split_source,
            "max_atoms": 20,
        }
    elif mode == "band_gap":
        # No composition keys: composition is free, so the constraint gate
        # (metrics.sun.constraint_satisfied) returns None and the stability
        # reward's constraint factor stays 1.0 — the property target is graded
        # by its own rubric component (band_gap_target_reward), not the gate.
        # `source_formula` is provenance only, deliberately NOT `formula`.
        info: dict[str, Any] = {
            "target_type": "band_gap",
            "band_gap_bin": band_gap_bin_name,
            "target_band_gap_min": float(gap_lo),
            "target_band_gap_max": None if gap_hi is None else float(gap_hi),
            "gap_scale": "MP PBE",
            "source_formula": formula,
            "split_source": split_source,
            "max_atoms": 20,
        }
    else:
        info = {
            "elements": elements,
            "formula": formula,
            "target_type": mode,
            "split_source": split_source,
            "max_atoms": 20,
        }
    # User-only messages: SingleTurnEnv prepends `system_prompt` (avoids duplicate system).
    return {
        "prompt": [{"role": "user", "content": user}],
        "answer": wyckoff,
        "info": json.dumps(info),
    }


def _mp20_cache_path(
    ds_id: str,
    split: str,
    seed: int,
    formula_frac: float,
    unconditional_frac: float = 0.0,
    band_gap_frac: float = 0.0,
    bulk_modulus_frac: float = 0.0,
    band_gap_bin_name: str | None = None,
    bulk_modulus_threshold_gpa: float | None = None,
    multiturn: bool = False,
    max_evaluations: int = 4,
    max_turns: int = 8,
) -> Path:
    cache_dir = Path(os.environ.get("MATRL_CACHE_DIR", str(DEFAULT_CACHE_DIR)))
    key = f"{ds_id.replace('/', '_')}__{split}__seed{seed}__ff{int(formula_frac * 100)}"
    # Prompt-template version: bump when template TEXT *or* the meaning of a
    # row changes, so cached rows can't silently serve a stale task.
    #   v2 = "composed only of" (round 3)
    #   v3 = PLaID++ property tasks (band-gap bins, bulk-modulus thresholds)
    # v3 is not cosmetic: the property fracs are unchanged between r6 and r7,
    # so without this bump a v2 cache built from the WINDOWED task would be a
    # cache hit for a bin-task run. `target_type` is the same string in both,
    # so the reward would not reject those rows — it would grade windowed rows
    # against bin keys they do not carry, and quietly pay 0 all run.
    key = f"{key}__tv3"
    # Suffix only when nonzero so pre-existing caches stay valid.
    if unconditional_frac > 0:
        key = f"{key}__uf{int(unconditional_frac * 100)}"
    if band_gap_frac > 0:
        key = f"{key}__bgf{int(band_gap_frac * 100)}"
        if band_gap_bin_name:
            key = f"{key}bin{band_gap_bin_name}"
    if bulk_modulus_frac > 0:
        key = f"{key}__bmf{int(bulk_modulus_frac * 100)}"
        if bulk_modulus_threshold_gpa is not None:
            key = f"{key}k{int(bulk_modulus_threshold_gpa)}"
    # Keep single-turn cache hits stable; only append a multi-turn suffix when
    # multiturn=True, even though current row contents are identical (the system
    # prompt is set on the env, not in rows). Defensive — see Task 1 plan §2.1.
    if multiturn:
        key = f"{key}__mt__me{max_evaluations}__mtn{max_turns}"
    return cache_dir / f"{key}.parquet"


def build_mp20_dataset(
    split: str = "train",
    formula_frac: float = 0.2,
    unconditional_frac: float = 0.0,
    band_gap_frac: float = 0.0,
    bulk_modulus_frac: float = 0.0,
    band_gap_bin_name: str | None = None,
    bulk_modulus_threshold_gpa: float | None = None,
    seed: int = 0,
    dataset_id: str | None = None,
    max_rows: int | None = None,
    multiturn: bool = False,
    max_evaluations: int = 4,
    max_turns: int = 8,
    **legacy: Any,
) -> Dataset:
    """Build prompts from MP-20 (canonical HF dataset; CDVAE-style splits if present).

    Mode mix: ``formula_frac`` + ``unconditional_frac`` + ``band_gap_frac`` +
    ``bulk_modulus_frac`` of rows become formula / unconditional / band-gap /
    bulk-modulus prompts; the remainder are element_set. Every row is eligible
    for every mode — property conditions are drawn from a fixed ladder
    (``BAND_GAP_BINS``, ``BULK_MODULUS_THRESHOLDS_GPA``), not from the source
    row — so ``*_frac`` is exactly the built share with no rescaling.

    ``band_gap_bin_name`` / ``bulk_modulus_threshold_gpa`` pin every property
    row to one condition instead of sampling the ladder. Training samples;
    eval tracks pin, so a track reports one number for one condition (this is
    how the PLaID++-comparable ">=325 GPa" and per-bin band-gap tracks are
    built).

    ``legacy`` absorbs the windowed-task knobs (``band_gap_min_ev``,
    ``band_gap_agreement_max_ev``, ``band_gap_agreement_parquet``,
    ``bulk_targets_parquet``). They no longer have anything to filter and are
    ignored with a warning rather than raising, so an old config or eval
    script names a stale knob instead of failing a launch hours in.
    """
    if band_gap_bin_name is not None:
        band_gap_bin(band_gap_bin_name)  # raises on a typo, before any I/O
    stale = sorted(k for k in legacy if legacy[k] not in (None, 0, 0.0, ""))
    if stale:
        logger.warning(
            "build_mp20_dataset: ignoring %s — the windowed property task "
            "they filtered for was replaced by the PLaID++ bin/threshold "
            "task (band-gap bins are populated by construction, and bulk "
            "thresholds are fixed numbers rather than enriched per-row "
            "targets). Drop them from the config.",
            ", ".join(stale),
        )
    prop_fracs = formula_frac + unconditional_frac + band_gap_frac + bulk_modulus_frac
    if prop_fracs > 1.0:
        raise ValueError(
            "formula_frac + unconditional_frac + band_gap_frac + "
            f"bulk_modulus_frac must be <= 1.0 (got {formula_frac} + "
            f"{unconditional_frac} + {band_gap_frac} + {bulk_modulus_frac})"
        )
    rng = random.Random(seed)
    ds_id = dataset_id or DEFAULT_MP20_DATASET
    env_ds = os.environ.get("MATRL_MP20_DATASET")
    if env_ds:
        ds_id = env_ds

    cache_path = _mp20_cache_path(
        ds_id,
        split,
        seed,
        formula_frac,
        unconditional_frac=unconditional_frac,
        band_gap_frac=band_gap_frac,
        bulk_modulus_frac=bulk_modulus_frac,
        band_gap_bin_name=band_gap_bin_name,
        bulk_modulus_threshold_gpa=bulk_modulus_threshold_gpa,
        multiturn=multiturn,
        max_evaluations=max_evaluations,
        max_turns=max_turns,
    )
    force_rebuild = os.environ.get("MATRL_REBUILD_CACHE", "").strip() not in ("", "0", "false", "False")
    if not force_rebuild and cache_path.is_file():
        logger.info("build_mp20_dataset: cache hit %s", cache_path)
        ds = Dataset.from_parquet(str(cache_path))
        if max_rows is not None and max_rows < len(ds):
            ds = ds.select(range(max_rows))
        return ds

    try:
        mp20 = load_dataset(ds_id, split=split, trust_remote_code=False)
    except Exception:
        # Some mirrors expose only a single split name (e.g. "train"); retry full then select.
        full = load_dataset(ds_id, trust_remote_code=False)
        if isinstance(full, dict) and split in full:
            mp20 = full[split]
        elif hasattr(full, "keys") and split in full.keys():
            mp20 = full[split]  # type: ignore[index]
        else:
            # DatasetDict: pick first available if requested split missing
            keys = list(full.keys())  # type: ignore[union-attr]
            logger.warning("Split %r not found on %s; using %r", split, ds_id, keys[0])
            mp20 = full[keys[0]]  # type: ignore[index]

    # No eligibility pre-pass any more. Under the windowed task a property row
    # needed a usable per-row target (a non-metallic MP gap that the grading
    # head agreed with; an enriched modulus), which disqualified most rows and
    # forced a rescaled draw so `*_frac` still meant the built share. Bin and
    # threshold conditions are drawn from a ladder, so every row qualifies and
    # the draw is the plain fraction.
    rows: list[dict[str, Any]] = []
    n_fail = 0
    n_ok = 0
    mode_counts: dict[str, int] = {}
    bin_counts: dict[str, int] = {}
    threshold_counts: dict[float, int] = {}
    for i, item in enumerate(mp20):
        if max_rows is not None and i >= max_rows:
            break
        try:
            struct = row_to_structure(item)
        except Exception as e:
            logger.debug("Skipping row %s: %s", i, e)
            n_fail += 1
            continue
        if len(struct) > 20:
            continue
        # First draw is the legacy one: byte-identical formula/unconditional/
        # element_set sequence for a given seed. The property draw is a SECOND
        # random number taken only when a property mode is enabled, so legacy
        # corpora keep their exact RNG stream.
        r = rng.random()
        if r < formula_frac:
            mode = "formula"
        elif r < formula_frac + unconditional_frac:
            mode = "unconditional"
        else:
            mode = "element_set"
            if band_gap_frac > 0 or bulk_modulus_frac > 0:
                rest = max(1.0 - formula_frac - unconditional_frac, 1e-6)
                bg_p = min(band_gap_frac / rest, 1.0)
                bm_p = min(bulk_modulus_frac / rest, 1.0)
                r2 = rng.random()
                if r2 < bg_p:
                    mode = "band_gap"
                elif r2 < bg_p + bm_p:
                    mode = "bulk_modulus"
        gap_bin = k_min = None
        if mode == "band_gap":
            gap_bin = band_gap_bin_name or sample_band_gap_bin(rng)
        elif mode == "bulk_modulus":
            k_min = (
                float(bulk_modulus_threshold_gpa)
                if bulk_modulus_threshold_gpa is not None
                else sample_bulk_modulus_threshold(rng)
            )
        row = make_row(
            struct,
            mode=mode,
            split_source=f"mp20_{split}",
            band_gap_bin_name=gap_bin,
            bulk_modulus_min_gpa=k_min,
        )
        if row is None:
            n_fail += 1
            continue
        rows.append(row)
        n_ok += 1
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
        if gap_bin is not None:
            bin_counts[gap_bin] = bin_counts.get(gap_bin, 0) + 1
        if k_min is not None:
            threshold_counts[k_min] = threshold_counts.get(k_min, 0) + 1
    total = n_ok + n_fail
    rate = (n_fail / total) if total else 0.0
    logger.info(
        "build_mp20_dataset: serialization failures ~%.2f%% (%s / %s rows)",
        100.0 * rate,
        n_fail,
        total,
    )
    if band_gap_frac > 0 or bulk_modulus_frac > 0:
        logger.info(
            "build_mp20_dataset: mode mix %s; band-gap bins %s; "
            "bulk-modulus thresholds %s",
            {k: mode_counts.get(k, 0) for k in sorted(mode_counts)},
            {k: bin_counts[k] for k in sorted(bin_counts)},
            {k: threshold_counts[k] for k in sorted(threshold_counts)},
        )
    rng.shuffle(rows)
    ds = Dataset.from_list(rows)

    # Only persist a "full" build to the cache; partial smoke builds (max_rows
    # set) would poison future cache hits.
    if max_rows is None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            ds.to_parquet(str(cache_path))
            logger.info("build_mp20_dataset: cached %d rows -> %s", len(ds), cache_path)
        except Exception as e:
            logger.warning("build_mp20_dataset: cache write failed (%s): %s", cache_path, e)

    return ds


def build_wbm_test_set(
    parquet_path: str,
    n: int = 1000,
    seed: int = 0,
    max_atoms: int = DEFAULT_WBM_MAX_ATOMS,
    wbm_steps: list[int] | None = None,
    multiturn: bool = False,
    max_evaluations: int = 4,
    max_turns: int = 8,
) -> Dataset:
    """OOD test set from Matbench Discovery WBM (or compatible) parquet.

    Expected columns (any one path to structure is enough):
    - ``initial_structure`` (pymatgen dict or JSON string) — Matbench standard
    - ``structure`` — fallback
    - ``computed_structure_entry`` with nested ``structure`` — CSE-style rows

    ``wbm_steps`` optionally restricts to substitution rounds parsed from ``material_id``
    (e.g. ``[4, 5]`` for harder OOD). ``None`` keeps all rows that pass filters.
    """
    import pandas as pd

    if not parquet_path:
        raise ValueError("parquet_path must be a non-empty path to a WBM parquet file")
    path = os.path.expanduser(os.path.expandvars(parquet_path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"WBM parquet not found: {path}")

    rng = random.Random(seed)
    df = pd.read_parquet(path)
    if wbm_steps is not None:
        allowed = set(wbm_steps)

        def _keep(mid: Any) -> bool:
            step = wbm_substitution_step(mid)
            return step is not None and step in allowed

        if "material_id" in df.columns:
            df = df[df["material_id"].map(_keep)]
        else:
            logger.warning(
                "wbm_steps=%s set but no material_id column; skipping step filter",
                wbm_steps,
            )
    pool: list[Structure] = []
    for rec in df.to_dict(orient="records"):
        struct = wbm_row_to_structure(rec)
        if struct is None or len(struct) > max_atoms:
            continue
        pool.append(struct)
    if not pool:
        raise ValueError(
            f"No usable WBM rows in {path!r} (check columns and max_atoms={max_atoms})"
        )
    rng.shuffle(pool)
    take = pool[: min(n, len(pool))]
    rows: list[dict[str, Any]] = []
    n_fail = 0
    for struct in take:
        mode = "formula" if rng.random() < 0.2 else "element_set"
        row = make_row(struct, mode=mode, split_source="wbm_ood")
        if row is None:
            n_fail += 1
            continue
        rows.append(row)
    logger.info(
        "build_wbm_test_set: %s prompts from %s (serialization failures: %s)",
        len(rows),
        path,
        n_fail,
    )
    return Dataset.from_list(rows)


def build_unconditional_eval_set(n: int = 800, seed: int = 0) -> Dataset:
    """Eval track of ``n`` identical unconditional prompts (free-discovery / mSUN
    comparison). All diversity comes from sampling; uniqueness-at-scale is the
    load-bearing metric. ``seed`` is recorded in ``info`` only, to distinguish
    otherwise-identical runs in saved results."""
    info = {
        "target_type": "unconditional",
        "split_source": "unconditional_eval",
        "max_atoms": 20,
        "seed": seed,
    }
    row = {
        "prompt": [{"role": "user", "content": UNCONDITIONAL_TEMPLATE}],
        "answer": "",
        "info": json.dumps(info),
    }
    return Dataset.from_list([dict(row) for _ in range(n)])
