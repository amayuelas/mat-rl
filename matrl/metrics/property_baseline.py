"""Base-rate correction for property-target hit rates.

A raw hit rate is confounded: how often an UNCONDITIONED proposal satisfies a
condition varies enormously with where that condition sits in the property's
distribution. Measured on the equflashv2-enriched MP-20 train pool (n=5005)
for the bulk-modulus thresholds, and on the MP-20 band-gap column for the bins:

    >=150 GPa -> 25.4%      band gap >=3 eV     -> 30.2%
    >=200 GPa ->  8.6%      band gap [1, 3) eV  -> 50.1%
    >=300 GPa ->  1.1%      band gap [0.1, 1)   -> 16.5%
    >=325 GPa ->  0.8%

So a policy that only ever proposes ~120 GPa materials scores 25% on the
easiest threshold with zero conditioning ability. Report LIFT — hit rate over
the base rate of the same prompts — and the metric stops rewarding
distribution-matching.

Two conditioned rates matter here, not one. Under a threshold task the
cheapest route to a hit is to copy a known superhard material straight out of
``retrieve_materials``, which is a retrieval result rather than a generation
result. So ``hit_rate_with_lift`` also reports the NOVEL hit rate and the
per-1000 count of novel hits — the latter being the quantity PLaID++ reports
(S.U.N. crystals satisfying the condition per 1,000 samples), which is what
makes the two sets of numbers comparable at all.
"""

from __future__ import annotations

from collections.abc import Sequence

# One condition, in the same form the row carries it: (lo, hi). ``hi=None``
# means unbounded above, which is how a one-sided threshold is expressed
# (``(325.0, None)``); a band-gap bin uses both ends.
Interval = tuple[float, float | None]


def base_rate(interval: Interval, pool: Sequence[float]) -> float:
    """Fraction of ``pool`` satisfying ``interval``.

    ``pool`` is the property's empirical distribution — the enrichment table
    for bulk modulus, the MP-20 ``band_gap`` column for band gap. That is the
    distribution an unconditioned generator draws from, which is exactly what
    "by luck" should mean here.
    """
    values = [float(v) for v in pool if v is not None and float(v) == float(v)]
    if not values:
        return 0.0
    lo, hi = interval
    top = float("inf") if hi is None else float(hi)
    return sum(float(lo) <= v <= top for v in values) / len(values)


def hit_rate_with_lift(
    records: Sequence[tuple[Interval, bool, bool | None]],
    pool: Sequence[float],
) -> dict[str, float]:
    """Aggregate hit rate, novel-hit rate, expected-by-luck rate, and lift.

    ``records`` is one ``(interval, hit, novel)`` per scored rollout, so the
    baseline is computed against the SAME condition mix the policy faced — no
    reweighting, and a track whose prompts happen to sit in the dense region
    cannot inflate the lift. ``novel`` may be None (novelty not scored), in
    which case that rollout is excluded from the novel-hit denominator rather
    than counted as not-novel.

    Returns ``hit_rate``, ``base_rate`` (mean per-prompt base rate), ``lift``
    (hit_rate / base_rate; ``inf`` when the baseline rounds to zero and the
    policy still hit, 0.0 when nothing hit), plus ``novel_hit_rate``,
    ``novel_lift`` and ``novel_hits_per_1000`` — the PLaID++-comparable count.
    """
    if not records:
        return {
            "n": 0,
            "hit_rate": 0.0,
            "base_rate": 0.0,
            "lift": 0.0,
            "n_novelty_scored": 0,
            "novel_hit_rate": 0.0,
            "novel_lift": 0.0,
            "novel_hits_per_1000": 0.0,
        }
    n = len(records)
    hits = sum(1 for _, hit, _ in records if hit)
    hit_rate = hits / n
    base = sum(base_rate(interval, pool) for interval, _, _ in records) / n

    scored = [(hit, novel) for _, hit, novel in records if novel is not None]
    novel_hits = sum(1 for hit, novel in scored if hit and novel)
    novel_hit_rate = novel_hits / len(scored) if scored else 0.0

    def _lift(rate: float) -> float:
        if base <= 0.0:
            return float("inf") if rate > 0.0 else 0.0
        return round(rate / base, 2)

    return {
        "n": n,
        "hit_rate": round(hit_rate, 4),
        "base_rate": round(base, 4),
        "lift": _lift(hit_rate),
        "n_novelty_scored": len(scored),
        "novel_hit_rate": round(novel_hit_rate, 4),
        # Against the same base rate: novelty is a property of the generator,
        # not of the condition, so the "by luck" denominator does not move.
        "novel_lift": _lift(novel_hit_rate),
        "novel_hits_per_1000": round(1000.0 * novel_hit_rate, 1),
    }
