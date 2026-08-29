"""ReferenceDB must not serialize unrelated lookups.

A single process-wide lock around every MP fetch cost 197 s of a 341 s rollout
on the r5 pilot and held effective concurrency at 26 of 64. These tests pin the
two properties that matter: different keys run in parallel, the same key is
fetched once.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from pymatgen.core import Lattice, Structure

from matrl.evaluators.reference_db import ReferenceDB


def _si(a: float = 5.43) -> Structure:
    return Structure(Lattice.cubic(a), ["Si"], [[0, 0, 0]])


@pytest.mark.asyncio
async def test_distinct_lookups_run_concurrently(monkeypatch):
    db = ReferenceDB()
    calls: list[str] = []

    def slow_fetch(formula: str):
        calls.append(formula)
        time.sleep(0.3)  # stands in for the MP round trip
        return []

    monkeypatch.setattr(db, "_fetch_mp_ids", slow_fetch)

    t0 = time.perf_counter()
    await asyncio.gather(*[db.lookup(f"X{i}") for i in range(6)])
    elapsed = time.perf_counter() - t0

    assert len(calls) == 6
    # Serialized would be ~1.8 s; concurrent ~0.3 s. Assert well below the
    # serialized floor rather than near the parallel ideal, so the test is not
    # flaky on a loaded machine.
    assert elapsed < 1.0, f"lookups serialized: {elapsed:.2f}s for 6 x 0.3s"


@pytest.mark.asyncio
async def test_same_key_is_fetched_once(monkeypatch):
    """Single-flight: the dedup the global lock provided must survive.

    Patches the MP client itself, BELOW the layer that owns the cache, so the
    real caching path runs — patching _fetch_mp_ids would bypass the very
    behavior under test.
    """
    monkeypatch.setenv("MP_API_KEY", "test-key")
    db = ReferenceDB()
    calls: list[list[str]] = []

    def slow_fetch(elements):
        calls.append(list(elements))
        time.sleep(0.2)
        return []

    import matrl.evaluators.mp_client as mp_client

    monkeypatch.setattr(mp_client, "fetch_entries_in_chemsys", slow_fetch)
    await asyncio.gather(*[db.lookup("NaCl") for _ in range(5)])

    # First call populates the cache; the rest wait on the key lock, then read it.
    assert len(calls) == 1, f"duplicate MP fetches for one key: {calls}"


@pytest.mark.asyncio
async def test_similarity_and_lookup_do_not_block_each_other(monkeypatch):
    db = ReferenceDB()

    def slow_fetch(formula: str):
        time.sleep(0.3)
        return []

    monkeypatch.setattr(db, "_fetch_mp_ids", slow_fetch)

    t0 = time.perf_counter()
    await asyncio.gather(db.lookup("LiFePO4"), db.max_similarity(_si()))
    assert time.perf_counter() - t0 < 0.55
