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
- substitute_element(candidate_id, site_index, new_element): Replace one atom site on an existing candidate. Cheap — re-validates charge balance.
- check_novelty(candidate_id): Check similarity to known Materials Project entries. Cheap, unlimited. A candidate that matches a known structure (novel=false) earns almost no stability reward — screen BEFORE spending evaluations.
- evaluate_structure(candidate_id): Score with CHGNet (e_above_hull, formation energy) plus an hhi readout. EXPENSIVE — budget is {max_evaluations} calls per episode.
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
"""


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

# Property-conditioned mode (PLaID++-style: the condition is a plain sentence
# in the prompt; theirs reads "The band gap is {x}."). Composition is left
# free on purpose — the constraint IS the property, mirroring the application
# track — and the target comes from the source row's own MP PBE band gap, so
# every prompt has at least one real structure achieving it (PLaID enriches
# training rows with matched DFT values for the same reason). The grading
# head (weights/band_gap.pt) is fine-tuned on MP PBE gaps, so target and
# grader share a scale by construction.
BAND_GAP_TEMPLATE = (
    "Propose a thermodynamically stable inorganic crystal structure with an "
    "electronic band gap near {gap:.2f} eV (within +/-{tol:.2f} eV, PBE "
    "scale). Maximum 20 atoms per primitive cell."
)
# Same tolerance as the application track (applications.DEFAULT_TOLERANCE_EV):
# one definition of a "hit" everywhere a band-gap target is graded.
DEFAULT_BAND_GAP_TOL_EV = 0.2

# Bulk-modulus conditioning. Unlike band gap, MP-20 rows carry no modulus, so
# targets come from an enrichment table: the REWARD MLIP's own elastic fit on
# the source structure (scripts/enrich_bulk_modulus_targets.py). That keeps
# prompt target, in-rollout tool (calculate_bulk_modulus) and grader on one
# potential — backends disagree by tens of GPa (MgO: equflashv2 162 vs CHGNet
# 111), so the table records which backend produced each target.
BULK_MODULUS_TEMPLATE = (
    "Propose a thermodynamically stable inorganic crystal structure with a "
    "bulk modulus near {k:.0f} GPa (within +/-{tol:.0f} GPa). "
    "Maximum 20 atoms per primitive cell."
)
# Moduli span ~10-450 GPa, so the hit window is relative (10%) with an
# absolute floor: +/-2 GPa on a 20 GPa target would be tighter than the
# MLIP fit itself resolves.
BULK_MODULUS_TOL_FRAC = 0.1
BULK_MODULUS_TOL_MIN_GPA = 5.0
DEFAULT_PROPERTY_TARGETS_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "property_targets"
)


def bulk_modulus_tolerance_gpa(target_gpa: float) -> float:
    return max(BULK_MODULUS_TOL_MIN_GPA, BULK_MODULUS_TOL_FRAC * float(target_gpa))


def load_band_gap_agreement(
    split: str, parquet_path: str | os.PathLike[str] | None = None
) -> dict[str, float]:
    """material_id -> |head prediction - MP gap| from the agreement table.

    The band-gap target is MP's DFT value but the grader is the fine-tuned
    head, and the two agree within +-0.2 eV only ~71% of the time (measured
    2026-08-19, 150 non-metallic train rows; median disagreement on the rest
    0.32 eV). Prompting on a disagreeing row asks for a value the grader will
    not return even for the exact source structure. This table lets
    ``build_mp20_dataset`` keep DFT-grounded targets and drop the unachievable
    rows, rather than retargeting to the surrogate's own opinion. Built by
    scripts/enrich_band_gap_agreement.py.
    """
    path = Path(
        parquet_path
        or os.environ.get("MATRL_BAND_GAP_AGREEMENT_PARQUET", "").strip()
        or DEFAULT_PROPERTY_TARGETS_DIR / f"mp20_{split}_bandgap.parquet"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"band-gap agreement table not found: {path}. Build it against "
            "the SAME band-gap server the run will grade with: "
            f".venv/bin/python scripts/enrich_band_gap_agreement.py "
            f"--split {split}"
        )
    import pandas as pd

    df = pd.read_parquet(path)
    return {str(r["material_id"]): float(r["abs_err"]) for _, r in df.iterrows()}


def load_bulk_targets(
    split: str, parquet_path: str | os.PathLike[str] | None = None
) -> dict[str, tuple[float, str]]:
    """material_id -> (bulk_modulus_gpa, mlip backend) from the enrichment table.

    Resolution order: explicit path, ``MATRL_BULK_TARGETS_PARQUET``, then the
    default ``data/property_targets/mp20_<split>_bulk.parquet``. Raises with
    build instructions when missing — the table is a one-time artifact of the
    enrichment script, like the application track's reference table.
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


def _row_band_gap(item: dict[str, Any]) -> float | None:
    """A usable band-gap target from a raw MP-20 row, else None."""
    val = item.get("band_gap")
    if val is None:
        return None
    try:
        gap = float(val)
    except (TypeError, ValueError):
        return None
    if gap != gap or gap < 0.0:
        return None
    return gap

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
    band_gap: float | None = None,
    band_gap_tol: float = DEFAULT_BAND_GAP_TOL_EV,
    bulk_modulus: float | None = None,
    bulk_modulus_scale: str | None = None,
) -> dict[str, Any] | None:
    """Build one dataset row.

    mode ∈ {'element_set', 'formula', 'unconditional', 'band_gap',
    'bulk_modulus'}; ``band_gap`` (eV, PBE scale) is required for the band_gap
    mode, ``bulk_modulus`` (GPa) + ``bulk_modulus_scale`` (the MLIP backend
    that produced it) for the bulk_modulus mode.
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
        if band_gap is None:
            return None
        user = BAND_GAP_TEMPLATE.format(gap=band_gap, tol=band_gap_tol)
    elif mode == "bulk_modulus":
        if bulk_modulus is None:
            return None
        user = BULK_MODULUS_TEMPLATE.format(
            k=bulk_modulus, tol=bulk_modulus_tolerance_gpa(bulk_modulus)
        )
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    if mode == "bulk_modulus":
        # Same shape as band_gap below: no composition keys (the constraint IS
        # the property), and the target's scale — the MLIP backend whose
        # elastic fit produced it — travels with the row so the grader can
        # detect a mismatched engine.
        info: dict[str, Any] = {
            "target_type": "bulk_modulus",
            "target_bulk_modulus_gpa": float(bulk_modulus),
            "bulk_modulus_tolerance_gpa": bulk_modulus_tolerance_gpa(bulk_modulus),
            "k_scale": bulk_modulus_scale or "unknown",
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
            "target_band_gap": float(band_gap),
            "band_gap_tolerance": float(band_gap_tol),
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
    band_gap_min_ev: float = 0.0,
    band_gap_agreement_max_ev: float | None = None,
    bulk_modulus_frac: float = 0.0,
    multiturn: bool = False,
    max_evaluations: int = 4,
    max_turns: int = 8,
) -> Path:
    cache_dir = Path(os.environ.get("MATRL_CACHE_DIR", str(DEFAULT_CACHE_DIR)))
    key = f"{ds_id.replace('/', '_')}__{split}__seed{seed}__ff{int(formula_frac * 100)}"
    # Prompt-template version: bump when template TEXT changes so cached rows
    # can't silently serve stale wording (v2 = "composed only of", round 3).
    key = f"{key}__tv2"
    # Suffix only when nonzero so pre-existing caches stay valid.
    if unconditional_frac > 0:
        key = f"{key}__uf{int(unconditional_frac * 100)}"
    if band_gap_frac > 0:
        key = f"{key}__bgf{int(band_gap_frac * 100)}"
        if band_gap_min_ev > 0:
            key = f"{key}min{int(band_gap_min_ev * 100)}"
        if band_gap_agreement_max_ev is not None:
            key = f"{key}ag{int(band_gap_agreement_max_ev * 100)}"
    if bulk_modulus_frac > 0:
        # NOTE: the key does not hash the target table; after re-running the
        # enrichment script, rebuild with MATRL_REBUILD_CACHE=1.
        key = f"{key}__bmf{int(bulk_modulus_frac * 100)}"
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
    band_gap_min_ev: float = 0.0,
    band_gap_agreement_max_ev: float | None = None,
    band_gap_agreement_parquet: str | None = None,
    bulk_modulus_frac: float = 0.0,
    bulk_targets_parquet: str | None = None,
    seed: int = 0,
    dataset_id: str | None = None,
    max_rows: int | None = None,
    multiturn: bool = False,
    max_evaluations: int = 4,
    max_turns: int = 8,
) -> Dataset:
    """Build prompts from MP-20 (canonical HF dataset; CDVAE-style splits if present).

    Mode mix: ``formula_frac`` + ``unconditional_frac`` + ``band_gap_frac`` of
    rows become formula / unconditional / band-gap-target prompts; the
    remainder are element_set. The planned joint-run mix is 60/20/20
    element_set/formula/unconditional (formula_frac=0.2,
    unconditional_frac=0.2); the default keeps the historical 80/20
    conditional corpus. See plans/matrl_eval_conditioning_plan.md §5.
    Band-gap rows draw their target from the source row's own MP PBE gap; a
    row without one falls back to element_set (counted and logged).
    ``band_gap_min_ev`` additionally excludes small-gap sources from the
    band_gap mode (fallback to element_set): ~half of MP-20 is metallic, so an
    unfiltered mix makes "gap near 0.00" the majority target and any metal a
    trivial hit. Eval tracks use 0.5 eV; training may keep 0.0 deliberately
    (asking for metals is also conditioning).
    """
    prop_fracs = formula_frac + unconditional_frac + band_gap_frac + bulk_modulus_frac
    if prop_fracs > 1.0:
        raise ValueError(
            "formula_frac + unconditional_frac + band_gap_frac + "
            f"bulk_modulus_frac must be <= 1.0 (got {formula_frac} + "
            f"{unconditional_frac} + {band_gap_frac} + {bulk_modulus_frac})"
        )
    # Loaded up front so a missing enrichment table fails the launch, not the
    # first bulk_modulus draw.
    bulk_targets = (
        load_bulk_targets(split, bulk_targets_parquet)
        if bulk_modulus_frac > 0
        else {}
    )
    bg_agreement = (
        load_band_gap_agreement(split, band_gap_agreement_parquet)
        if band_gap_frac > 0 and band_gap_agreement_max_ev is not None
        else {}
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
        band_gap_min_ev=band_gap_min_ev,
        band_gap_agreement_max_ev=band_gap_agreement_max_ev,
        bulk_modulus_frac=bulk_modulus_frac,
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

    # Property modes can only use rows that HAVE a usable target, and the
    # band-gap filters are aggressive (min_ev drops ~67% of rows, the
    # agreement filter ~29% of what is left). Drawing uniformly and falling
    # back on rejection would silently deliver a fraction of the requested
    # share — measured: asking 25% would yield ~6%. So the draw is rescaled by
    # each mode's eligible fraction, which makes `*_frac` mean "share of the
    # BUILT dataset" for every mode. Eligibility is computed from columns
    # only (no CIF parsing), so the pre-pass is cheap.
    def _eligible_fraction(predicate) -> float:
        try:
            ids = mp20["material_id"]
            gaps = mp20["band_gap"] if "band_gap" in mp20.column_names else [None] * len(ids)
        except Exception:  # noqa: BLE001 — unknown schema: skip rescaling
            return 1.0
        # Only the rows this build will actually walk. Enrichment tables are
        # written in dataset order, so coverage inside a small max_rows window
        # is far higher than across the whole split — measuring globally would
        # over-boost the rescale (observed: 30% requested -> 58% built).
        if max_rows is not None:
            ids, gaps = ids[:max_rows], gaps[:max_rows]
        n = len(ids)
        if not n:
            return 1.0
        hits = sum(predicate(str(i), g) for i, g in zip(ids, gaps))
        return max(hits / n, 1e-6)

    def _bg_eligible(mid: str, gap: Any) -> bool:
        try:
            g = float(gap)
        except (TypeError, ValueError):
            return False
        if g != g or g < band_gap_min_ev:
            return False
        if band_gap_agreement_max_ev is None:
            return True
        err = bg_agreement.get(mid)
        return err is not None and err <= band_gap_agreement_max_ev

    bg_elig_frac = (
        _eligible_fraction(_bg_eligible)
        if band_gap_frac > 0 and (band_gap_min_ev > 0 or band_gap_agreement_max_ev is not None)
        else 1.0
    )
    bm_elig_frac = (
        _eligible_fraction(lambda mid, _g: mid in bulk_targets)
        if bulk_modulus_frac > 0
        else 1.0
    )
    if band_gap_frac > 0 or bulk_modulus_frac > 0:
        logger.info(
            "build_mp20_dataset: eligible fractions — band_gap %.2f, "
            "bulk_modulus %.2f (draw rescaled so *_frac is the built share)",
            bg_elig_frac, bm_elig_frac,
        )
        # A mode cannot exceed (its eligible fraction) x (the mass left after
        # formula/unconditional). Asking for more is not an error — it just
        # saturates — but it must not do so silently, or a run reports a mix
        # it never had.
        rest_mass = max(1.0 - formula_frac - unconditional_frac, 0.0)
        for name, frac, elig in (
            ("band_gap", band_gap_frac, bg_elig_frac),
            ("bulk_modulus", bulk_modulus_frac, bm_elig_frac),
        ):
            ceiling = elig * rest_mass
            if frac > ceiling + 1e-9:
                logger.warning(
                    "build_mp20_dataset: %s_frac=%.2f exceeds the achievable "
                    "%.2f (eligible %.2f x remaining mass %.2f) — the built "
                    "share will saturate there. Enrich more rows or lower the "
                    "fraction.",
                    name, frac, ceiling, elig, rest_mass,
                )

    rows: list[dict[str, Any]] = []
    n_fail = 0
    n_ok = 0
    n_bg_missing = 0
    n_bm_missing = 0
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
        mid = str(item.get("material_id") or "")
        if r < formula_frac:
            mode = "formula"
        elif r < formula_frac + unconditional_frac:
            mode = "unconditional"
        else:
            mode = "element_set"
            if band_gap_frac > 0 or bulk_modulus_frac > 0:
                rest = max(1.0 - formula_frac - unconditional_frac, 1e-6)
                bg_p = (
                    min(band_gap_frac / bg_elig_frac, rest) / rest
                    if _bg_eligible(mid, item.get("band_gap"))
                    else 0.0
                )
                bm_p = (
                    min(bulk_modulus_frac / bm_elig_frac, rest) / rest
                    if mid in bulk_targets
                    else 0.0
                )
                r2 = rng.random()
                if r2 < bg_p:
                    mode = "band_gap"
                elif r2 < bg_p + bm_p:
                    mode = "bulk_modulus"
        # Pure property track (frac >= 1.0): a row that did not land in the
        # property mode is not wanted at all. The eligibility rescale routes
        # ineligible rows straight to element_set, which never reaches the
        # drop rule below, so a "pure" track silently came out mixed —
        # measured: mt_prop built 300 rows as {element_set, band_gap}, which
        # would dilute the very hit-rate the track exists to report.
        if band_gap_frac >= 1.0 and mode != "band_gap":
            n_bg_missing += 1
            continue
        if bulk_modulus_frac >= 1.0 and mode != "bulk_modulus":
            n_bm_missing += 1
            continue
        gap = _row_band_gap(item) if mode == "band_gap" else None
        if mode == "band_gap" and gap is not None and gap < band_gap_min_ev:
            gap = None
        if mode == "band_gap" and gap is not None and band_gap_agreement_max_ev is not None:
            # Unachievable target: the grader does not return this row's DFT
            # value even for this row's own structure.
            err = bg_agreement.get(mid)
            if err is None or err > band_gap_agreement_max_ev:
                gap = None
        if mode == "band_gap" and gap is None:
            n_bg_missing += 1
            if band_gap_frac >= 1.0:
                # frac 1.0 declares a pure property track (st_prop/mt_prop):
                # a row without a usable target is dropped, so every prompt
                # in the track carries one.
                continue
            # Mixed training corpus: keep the row useful as element_set
            # rather than shrinking the dataset; count stays visible.
            mode = "element_set"
        k = k_scale = None
        if mode == "bulk_modulus":
            k, k_scale = bulk_targets.get(mid, (None, None))
            if k is None:
                # Same pure-track-vs-mixed rule as band_gap above.
                n_bm_missing += 1
                if bulk_modulus_frac >= 1.0:
                    continue
                mode = "element_set"
        row = make_row(
            struct,
            mode=mode,
            split_source=f"mp20_{split}",
            band_gap=gap,
            bulk_modulus=k,
            bulk_modulus_scale=k_scale,
        )
        if row is None:
            n_fail += 1
            continue
        rows.append(row)
        n_ok += 1
    total = n_ok + n_fail
    rate = (n_fail / total) if total else 0.0
    logger.info(
        "build_mp20_dataset: serialization failures ~%.2f%% (%s / %s rows)",
        100.0 * rate,
        n_fail,
        total,
    )
    if band_gap_frac > 0 and n_bg_missing:
        logger.warning(
            "build_mp20_dataset: %d band_gap-mode draws had no usable target "
            "(missing/NaN/below %.2f eV floor) — %s",
            n_bg_missing,
            band_gap_min_ev,
            "rows dropped (pure property track)"
            if band_gap_frac >= 1.0
            else "fell back to element_set",
        )
    if bulk_modulus_frac > 0 and n_bm_missing:
        logger.warning(
            "build_mp20_dataset: %d bulk_modulus-mode draws had no enriched "
            "target — %s",
            n_bm_missing,
            "rows dropped (pure property track)"
            if bulk_modulus_frac >= 1.0
            else "fell back to element_set",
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
