"""Base-rate correction for property-target hit rates.

A raw hit@tol is confounded: how often an UNCONDITIONED proposal lands in the
window varies enormously with where the target sits in the property's
distribution. Measured on the equflashv2-enriched MP-20 train pool (n=5005,
tolerance = max(5 GPa, 10%)):

    target    1 GPa -> base rate  0.3%      target  100 GPa -> base rate 10.9%
    target   10 GPa -> base rate  0.7%      target  150 GPa -> base rate 13.7%
    target  400 GPa -> base rate  0.5%

So a policy that only ever proposes ~120 GPa materials scores ~14% on
mid-range targets with zero conditioning ability, while a genuinely
controllable policy scores lower on tail targets. Report LIFT — hit rate over
the base rate of the same prompts — alongside the raw number, and the metric
stops rewarding distribution-matching.

This is also why band gap takes a floor (`band_gap_min_ev=0.5`) and bulk
modulus does not: band gap's trivial region (metals at ~0 eV) is the DENSE
part of its distribution, so excluding it removes free wins; the soft-modulus
region is the SPARSE tail, so excluding it would remove the hardest prompts.
"""

from __future__ import annotations

from collections.abc import Sequence


def base_rate(target: float, tolerance: float, pool: Sequence[float]) -> float:
    """Fraction of ``pool`` inside ``target ± tolerance``.

    ``pool`` is the property's empirical distribution — the enrichment table
    for bulk modulus, the MP-20 ``band_gap`` column for band gap. That is the
    distribution an unconditioned generator is drawing from, which is exactly
    what "by luck" should mean here.
    """
    values = [float(v) for v in pool if v is not None and float(v) == float(v)]
    if not values:
        return 0.0
    lo, hi = target - tolerance, target + tolerance
    return sum(lo <= v <= hi for v in values) / len(values)


def hit_rate_with_lift(
    records: Sequence[tuple[float, float, bool]], pool: Sequence[float]
) -> dict[str, float]:
    """Aggregate hit rate, expected-by-luck rate, and their ratio.

    ``records`` is one ``(target, tolerance, hit)`` per scored rollout, so the
    baseline is computed against the SAME target mix the policy faced — no
    reweighting, and a track whose targets happen to sit in the dense region
    cannot inflate the lift.

    Returns ``hit_rate``, ``base_rate`` (mean per-prompt base rate) and
    ``lift`` (hit_rate / base_rate; ``inf`` when the baseline rounds to zero
    and the policy still hit, 0.0 when nothing hit).
    """
    if not records:
        return {"n": 0, "hit_rate": 0.0, "base_rate": 0.0, "lift": 0.0}
    hits = sum(1 for _, _, hit in records if hit)
    hit_rate = hits / len(records)
    base = sum(base_rate(t, tol, pool) for t, tol, _ in records) / len(records)
    if base <= 0.0:
        lift = float("inf") if hits else 0.0
    else:
        lift = hit_rate / base
    return {
        "n": len(records),
        "hit_rate": round(hit_rate, 4),
        "base_rate": round(base, 4),
        "lift": lift if lift == float("inf") else round(lift, 2),
    }
