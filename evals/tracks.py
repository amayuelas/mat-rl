"""Track registry: what each evaluation track asks the model, and how.

A track is a family (what is being conditioned on) x a lineage (single- or
multi-turn environment). This module is the ONLY place that knows how a track
maps onto a verifiers environment and its arguments; generate.py hands the
result to vf-eval, judge.py and report.py use the same objects to know which
tracks are property-conditioned.

    >>> select("id,bulk", "both", protocol)
    [st_id, mt_id, st_bulk, mt_bulk]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from evals.protocol import Protocol

FAMILIES: tuple[str, ...] = ("id", "ood", "uncond", "bandgap", "bulk")
LINEAGES: tuple[str, ...] = ("st", "mt")

FAMILY_DESCRIPTIONS = {
    "id": "in-domain: composition-conditioned prompts from the MP-20 validation split",
    "ood": "out-of-domain: composition-conditioned prompts from WBM",
    "uncond": "unconditional: identical bare prompts, diversity from sampling",
    "bandgap": "conditioned on a band-gap bin (wide / moderate / low), composition free",
    "bulk": "conditioned on a bulk-modulus threshold, composition free",
}

ENV_IDS = {"st": "matrl", "mt": "matrl-multiturn"}

# Rubric weights that make the property reward functions exist at all. The
# rubric only registers a reward whose weight is non-zero (matrl/rubrics/
# builder.py), so without this a property track's rollouts carry no
# band_gap_target_reward / bulk_modulus_target_reward column and the
# reward's own hit-rate (the reference view) cannot be read back. The SUN
# judging is independent of these weights.
PROPERTY_RUBRIC_WEIGHTS = {"band_gap_target": 0.5, "bulk_modulus_target": 0.5}


@dataclass(frozen=True)
class Track:
    family: str
    lineage: str
    env_id: str
    env_args: dict[str, Any]

    @property
    def name(self) -> str:
        return f"{self.lineage}_{self.family}"

    @property
    def prop(self) -> str | None:
        """Conditioned property: 'band_gap' | 'bulk_modulus' | None."""
        return {"bandgap": "band_gap", "bulk": "bulk_modulus"}.get(self.family)

    @property
    def needs_band_gap_server(self) -> bool:
        # Generation: the rubric's band-gap reward and (MT) the predict_band_gap
        # tool both call the served head. Judging needs it for band gap too.
        return self.family == "bandgap"

    @property
    def is_multi_turn(self) -> bool:
        return self.lineage == "mt"

    def __repr__(self) -> str:  # keeps doctest-style listings readable
        return self.name


def build_track(
    family: str, lineage: str, protocol: Protocol, n_prompts: int | None = None,
    row_offset: int = 0, max_turns: int | None = None,
    env_overrides: dict[str, Any] | None = None,
) -> Track:
    """``n_prompts`` overrides the protocol's prompts-per-track (e.g. a larger
    unconditional sample for an external benchmark); it is recorded in the
    run manifest, not in the protocol stamp. ``row_offset`` skips that many
    eval rows first, so a second run can generate the prompts a first one did
    not reach (offset 100 + n 25 = prompts 100..124) and the two pool into one
    larger sample.

    ``max_turns`` overrides the protocol's multi-turn episode budget for the
    turn-limit ablation (ablations/turn_limit); ``env_overrides`` are extra
    environment arguments merged LAST (e.g. the prompt hint that ablation's
    policies were trained with). Both are recorded per track in the manifest
    — they change what the number means, so a run carrying them must say so
    in its name and must never be pooled with a protocol-default run."""
    if family not in FAMILIES:
        raise ValueError(f"unknown track family {family!r}; expected one of {FAMILIES}")
    if lineage not in LINEAGES:
        raise ValueError(f"unknown lineage {lineage!r}; expected one of {LINEAGES}")

    # honest_stability: the r3+ rubric — the structure is relaxed by the
    # training reward before scoring, exactly as during training. Applies to
    # every track so rollout-time rewards stay comparable across tracks.
    args: dict[str, Any] = {"honest_stability": True}
    n = n_prompts or protocol.sampling.n_prompts

    if family == "ood":
        args["wbm_parquet"] = str(protocol.tracks.get("ood", {}).get("wbm_parquet"))
    elif family == "uncond":
        args["unconditional_eval_n"] = n
    elif family in ("bandgap", "bulk"):
        # Every prompt is property-conditioned; composition is left free.
        args.update({"formula_frac": 0.0, "unconditional_frac": 0.0})
        if family == "bandgap":
            args["band_gap_frac"] = 1.0
            cond = protocol.band_gap_condition()
            if cond != "ladder":
                args["band_gap_bin_name"] = cond
        else:
            args["bulk_modulus_frac"] = 1.0
            cond = protocol.bulk_condition()
            if cond != "ladder":
                args["bulk_modulus_threshold_gpa"] = float(cond)
        args["rubric_weight_overrides"] = dict(PROPERTY_RUBRIC_WEIGHTS)

    if row_offset:
        if family == "uncond":
            raise ValueError(
                "row_offset is meaningless for the unconditional track — every "
                "prompt is identical, so raise n_prompts instead"
            )
        args["eval_row_offset"] = int(row_offset)

    if lineage == "mt":
        args["max_turns"] = protocol.multi_turn.max_turns
        args["max_evaluations"] = protocol.multi_turn.max_evaluations
        if family in ("bandgap", "bulk"):
            # predict_band_gap / calculate_bulk_modulus tools, as in training.
            args["property_tools"] = True
        if max_turns is not None:
            if int(max_turns) < 1:
                raise ValueError(f"max_turns must be >= 1 (got {max_turns})")
            args["max_turns"] = int(max_turns)
    elif max_turns is not None:
        raise ValueError("max_turns applies to multi-turn tracks only (--lineage mt)")

    if env_overrides:
        args.update(dict(env_overrides))

    return Track(family=family, lineage=lineage, env_id=ENV_IDS[lineage], env_args=args)


def parse_families(spec: str | None) -> list[str]:
    """'id,bulk' -> ['id', 'bulk'];  None / '' / 'all' -> every family."""
    if not spec or spec.strip().lower() == "all":
        return list(FAMILIES)
    out: list[str] = []
    for item in spec.split(","):
        item = item.strip().lower()
        if not item:
            continue
        if item not in FAMILIES:
            raise ValueError(
                f"unknown track {item!r}; choose from {', '.join(FAMILIES)} (or 'all')"
            )
        if item not in out:
            out.append(item)
    return out


def parse_lineages(spec: str | None) -> list[str]:
    """'st' | 'mt' | 'both' (default) -> lineages, single-turn first."""
    value = (spec or "both").strip().lower()
    if value == "both":
        return list(LINEAGES)
    if value in LINEAGES:
        return [value]
    raise ValueError(f"lineage must be st, mt or both (got {spec!r})")


def select(
    tracks: str | None, lineage: str | None, protocol: Protocol,
    n_prompts: int | None = None, row_offset: int = 0,
    max_turns: int | None = None, env_overrides: dict[str, Any] | None = None,
) -> list[Track]:
    """Tracks to run, grouped by family in FAMILIES order, st before mt."""
    return [
        build_track(f, l, protocol, n_prompts, row_offset, max_turns, env_overrides)
        for f in parse_families(tracks)
        for l in parse_lineages(lineage)
    ]


def from_name(name: str, protocol: Protocol) -> Track:
    """'mt_bulk' -> Track (inverse of Track.name)."""
    lineage, _, family = name.partition("_")
    return build_track(family, lineage, protocol)
