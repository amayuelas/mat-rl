"""Base-rate / lift correction for property-condition hit rates."""

from __future__ import annotations

import math

from matrl.metrics.property_baseline import base_rate, hit_rate_with_lift

# Stand-in for a property distribution piled up in the middle, like the
# measured MP-20 bulk-modulus pool (p1 15 GPa, median 100, p99 308).
POOL = [10.0] + [100.0] * 8 + [400.0]

EASY = (100.0, None)   # a bar 90% of the pool clears
HARD = (325.0, None)   # PLaID++'s superhard bar: 10% of this pool


def test_base_rate_is_the_fraction_of_the_pool_satisfying_the_condition():
    assert base_rate(EASY, POOL) == 0.9
    assert base_rate(HARD, POOL) == 0.1
    assert base_rate((50.0, 150.0), POOL) == 0.8  # a bounded bin
    assert base_rate(EASY, []) == 0.0


def test_base_rate_ignores_nans():
    assert base_rate((50.0, 150.0), [100.0, float("nan"), None]) == 1.0


def test_lift_separates_controllability_from_distribution_matching():
    """Two policies, same raw hit rate, different actual skill.

    A only ever proposes ~100 GPa materials: it clears the easy bar for free
    and never the hard one. B clears the hard bar, which luck rarely delivers.
    Raw hit rate calls them equal; lift does not.
    """
    a = hit_rate_with_lift([(EASY, True, None), (HARD, False, None)], POOL)
    b = hit_rate_with_lift([(EASY, False, None), (HARD, True, None)], POOL)

    assert a["hit_rate"] == b["hit_rate"] == 0.5
    assert a["base_rate"] == b["base_rate"]  # same prompt mix
    assert a["lift"] == b["lift"]  # prompt-matched: neither is credited for the mix

    # A policy that clears ONLY the free bar scores lift ~1.
    free = hit_rate_with_lift([(EASY, True, None)] * 9 + [(EASY, False, None)], POOL)
    assert free["base_rate"] == 0.9
    assert free["lift"] == 1.0

    # Clearing a bar luck never delivers is a huge lift.
    hard = hit_rate_with_lift([((500.0, None), True, None)] * 4, POOL)
    assert math.isinf(hard["lift"])


def test_novel_hit_rate_is_reported_separately():
    """Under a threshold task the cheapest hit is to copy a known superhard
    material, so the reportable number is hit AND novel."""
    copier = hit_rate_with_lift([(HARD, True, False)] * 10, POOL)
    generator = hit_rate_with_lift([(HARD, True, True)] * 10, POOL)

    assert copier["hit_rate"] == generator["hit_rate"] == 1.0
    assert copier["novel_hit_rate"] == 0.0
    assert copier["novel_lift"] == 0.0
    assert generator["novel_hit_rate"] == 1.0


def test_novel_hits_per_1000_is_the_plaid_comparable_count():
    """PLaID++ reports S.U.N. crystals meeting the condition per 1,000
    samples (e.g. 40 superhard); this is the same quantity."""
    records = [(HARD, True, True)] * 4 + [(HARD, True, False)] * 6 + [
        (HARD, False, True)
    ] * 90

    assert hit_rate_with_lift(records, POOL)["novel_hits_per_1000"] == 40.0


def test_unscored_novelty_is_excluded_not_counted_as_not_novel():
    mixed = hit_rate_with_lift(
        [(HARD, True, True), (HARD, True, None), (HARD, False, None)], POOL
    )

    assert mixed["n"] == 3
    assert mixed["n_novelty_scored"] == 1
    assert mixed["novel_hit_rate"] == 1.0


def test_empty_and_all_miss_cases():
    assert hit_rate_with_lift([], POOL)["n"] == 0
    miss = hit_rate_with_lift([(HARD, False, True)], POOL)
    assert miss["hit_rate"] == 0.0 and miss["lift"] == 0.0
    assert miss["novel_hits_per_1000"] == 0.0
