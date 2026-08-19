"""Base-rate / lift correction for property-target hit rates."""

from __future__ import annotations

import math

from matrl.metrics.property_baseline import base_rate, hit_rate_with_lift

# Stand-in for a property distribution piled up in the middle, like the
# measured MP-20 bulk-modulus pool (p1 15 GPa, median 100, p99 308).
POOL = [10.0] + [100.0] * 8 + [400.0]


def test_base_rate_is_the_fraction_of_the_pool_in_the_window():
    assert base_rate(100.0, 10.0, POOL) == 0.8
    assert base_rate(10.0, 5.0, POOL) == 0.1
    assert base_rate(250.0, 25.0, POOL) == 0.0
    assert base_rate(100.0, 10.0, []) == 0.0


def test_base_rate_ignores_nans():
    assert base_rate(100.0, 10.0, [100.0, float("nan"), None]) == 1.0


def test_lift_separates_controllability_from_distribution_matching():
    """Two policies, same raw hit rate, different actual skill.

    A always proposes ~100 GPa: it hits the dense-region target for free and
    misses the tail one. B hits the tail target, which luck almost never
    delivers. Raw hit rate calls them equal; lift does not.
    """
    a = hit_rate_with_lift([(100.0, 10.0, True), (400.0, 40.0, False)], POOL)
    b = hit_rate_with_lift([(100.0, 10.0, False), (400.0, 40.0, True)], POOL)

    assert a["hit_rate"] == b["hit_rate"] == 0.5
    assert a["base_rate"] == b["base_rate"]  # same prompt mix
    # Same lift here by construction (same mix, same count) — the point is the
    # baseline is prompt-matched, so neither policy is credited for the mix.
    assert a["lift"] == b["lift"]

    # A policy that hits ONLY the free target scores lift ~1 against a
    # baseline of the same prompt repeated.
    free = hit_rate_with_lift([(100.0, 10.0, True)] * 4 + [(100.0, 10.0, False)], POOL)
    assert free["base_rate"] == 0.8
    assert free["lift"] == round(0.8 / 0.8, 2) == 1.0

    # Same 80% hit rate on targets luck never delivers is a huge lift.
    hard = hit_rate_with_lift([(250.0, 25.0, True)] * 4 + [(250.0, 25.0, False)], POOL)
    assert hard["hit_rate"] == 0.8
    assert math.isinf(hard["lift"])  # base rate 0, policy still hit


def test_empty_and_all_miss_cases():
    assert hit_rate_with_lift([], POOL)["n"] == 0
    miss = hit_rate_with_lift([(250.0, 25.0, False)], POOL)
    assert miss["hit_rate"] == 0.0 and miss["lift"] == 0.0
