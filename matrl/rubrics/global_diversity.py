"""Run-wide marginal diversity: credit that decays with how often a structure
has ALREADY been generated, anywhere in the run.

WHY THIS EXISTS (measured 2026-09-21 on the saved rl-mt-uncond-2500 structures,
orb-mpa, E_hull < 0.1):

    11,233 matcher-duplicate pairs
        34 within the same prompt group   (0.3%)
    11,199 ACROSS different groups        (99.7%)

and 97% of uncond rollouts are already unique INSIDE their own group. The
policy learned precisely what r9 pays for: ``group_diversity`` (weight 1.5)
makes an in-group duplicate cost about a third of total reward, while a
cross-group duplicate only loses the ``RepetitionMemory`` gate on the stability
term -- about 0.15. So duplication moved out of the group rather than away.

This module pays the cross-group case on the same footing as the in-group one.

TWO DESIGN CONSTRAINTS, both learned the hard way:

1. MARGINAL, NOT FLAT. Under GRPO the advantage is group-relative, so a penalty
   that lands equally on all 16 members shifts the group mean and leaves every
   advantage unchanged: felt, never learned. This is the documented
   ``sun_bonus`` -> ``sun_marginal`` lesson. Credit here is 1/(1+k) in the
   PRIOR count k, so structures with different histories score differently
   inside one group, and the gradient points at the less-repeated one.

2. THE COARSE KEY IS SUFFICIENT. (reduced_formula, spacegroup) and
   StructureMatcher cluster the 1,464 metastable uncond structures IDENTICALLY
   -- 508 clusters each, and 0 of the 11,233 matcher-duplicate pairs are missed
   by the key. So a hashable O(1) key is not an approximation here, which is
   what makes a run-wide registry affordable at all: StructureMatcher is
   ~24 ms/pair and could not be run against a whole run's history.

Shared across env workers via SQLite (stdlib, WAL, atomic). ``num_workers = 8``
means 8 separate PROCESSES, so a per-process dict -- what ``RepetitionMemory``
uses -- fragments the history 8 ways.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from typing import Any

logger = logging.getLogger(__name__)

# Disable the whole mechanism (restores r9 behaviour) with MATRL_GLOBAL_DIVERSITY=0.
def _enabled() -> bool:
    return os.environ.get("MATRL_GLOBAL_DIVERSITY", "1") != "0"


def _db_path() -> str | None:
    return os.environ.get("MATRL_GLOBAL_DIV_DB") or None


class _Registry:
    """Counts how many times each key has been SCORED so far, run-wide.

    SQLite because the callers are separate processes. WAL + a busy timeout
    handles 8 workers writing concurrently; the table is tiny (one row per
    distinct key) so contention is brief.

    Falls back to a process-local dict when MATRL_GLOBAL_DIV_DB is unset, and
    says so loudly ONCE -- a silently per-process registry would reproduce the
    exact fragmentation bug this module exists to fix, while looking healthy.
    """

    def __init__(self, table: str) -> None:
        self._table = table
        self._lock = threading.Lock()
        self._local: dict[Any, int] = {}
        self._conn: sqlite3.Connection | None = None
        self._warned = False
        path = _db_path()
        if path:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                self._conn = sqlite3.connect(path, timeout=30.0, isolation_level=None)
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
                self._conn.execute(
                    f"CREATE TABLE IF NOT EXISTS {table} "
                    "(k TEXT PRIMARY KEY, n INTEGER NOT NULL)"
                )
            except Exception as ex:
                logger.error("global diversity: SQLite unusable at %s (%s) — "
                             "falling back to a PER-PROCESS registry, which "
                             "fragments history across env workers", path, ex)
                self._conn = None

    def _warn_local(self) -> None:
        if not self._warned:
            self._warned = True
            logger.error(
                "global diversity (%s): MATRL_GLOBAL_DIV_DB is unset, so the "
                "registry is PER-PROCESS. With num_workers=8 the run-wide "
                "history is fragmented 8 ways and this term is much weaker "
                "than its weight implies. Set MATRL_GLOBAL_DIV_DB in the "
                "launch env.", self._table,
            )

    def prior_counts_and_add(self, keys: list[Any]) -> list[int]:
        """Prior scored-count for each key, then record this batch.

        Prior means BEFORE this call, so identical keys inside one batch share a
        count. That is deliberate: making the credit depend on position within
        the batch would inject ordering noise into the advantage for no signal.
        ``None`` keys are never counted and never stored.
        """
        if self._conn is None:
            self._warn_local()
            with self._lock:
                out = [self._local.get(k, 0) if k is not None else 0 for k in keys]
                for k in keys:
                    if k is not None:
                        self._local[k] = self._local.get(k, 0) + 1
                return out

        skeys = [None if k is None else repr(k) for k in keys]
        distinct = {k for k in skeys if k is not None}
        with self._lock:
            try:
                cur = self._conn.execute("BEGIN IMMEDIATE")
                counts: dict[str, int] = {}
                if distinct:
                    qs = ",".join("?" * len(distinct))
                    ordered = list(distinct)
                    for row in self._conn.execute(
                        f"SELECT k, n FROM {self._table} WHERE k IN ({qs})", ordered
                    ):
                        counts[row[0]] = int(row[1])
                    # One increment per OCCURRENCE in this batch.
                    inc: dict[str, int] = {}
                    for k in skeys:
                        if k is not None:
                            inc[k] = inc.get(k, 0) + 1
                    self._conn.executemany(
                        f"INSERT INTO {self._table}(k, n) VALUES(?, ?) "
                        "ON CONFLICT(k) DO UPDATE SET n = n + excluded.n",
                        [(k, v) for k, v in inc.items()],
                    )
                self._conn.execute("COMMIT")
                return [0 if k is None else counts.get(k, 0) for k in skeys]
            except Exception as ex:
                try:
                    self._conn.execute("ROLLBACK")
                except Exception:
                    pass
                # A registry outage must not silently become "everything is
                # fresh" — that would reward duplication. Treat as unknown:
                # zero credit for the batch, and say so.
                logger.error("global diversity (%s): registry write failed (%s); "
                             "scoring this batch as unknown", self._table, ex)
                raise


_registries: dict[str, _Registry] = {}
_registries_lock = threading.Lock()


def _registry(table: str) -> _Registry:
    with _registries_lock:
        r = _registries.get(table)
        if r is None:
            r = _Registry(table)
            _registries[table] = r
        return r


def structural_key(struct) -> tuple[str, int] | None:
    """(reduced_formula, spacegroup) — the same key RepetitionMemory uses, and
    measured equivalent to StructureMatcher clustering on this data."""
    if struct is None:
        return None
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    try:
        spg = int(SpacegroupAnalyzer(struct, symprec=0.1).get_space_group_number())
        return (struct.composition.reduced_formula, spg)
    except Exception:
        return None


def composition_key(struct) -> str | None:
    """Anonymized formula (A2B3-style): the stoichiometry CLASS.

    698 of 736 stable uncond structures were ABC (1:1:1), so the collapse is
    partly at the ratio level, upstream of both the uniqueness and novelty
    filters. This key is a plain string, so the term costs nothing.
    """
    if struct is None:
        return None
    try:
        return str(struct.composition.anonymized_formula)
    except Exception:
        return None


def _marginal(prior: int) -> float:
    """1/(1+k): full credit the first time a structure is scored, half the
    second, a third the third. Strictly marginal credit would be 1-or-0 (the
    k+1-th copy adds nothing to a distinct count), but that cliff is exactly
    what gave ``sun_bonus`` zero GRPO advantage once the whole group repeated.
    """
    return 1.0 / (1.0 + max(0, int(prior)))


async def global_diversity_reward(states: list[dict[str, Any]], **kwargs) -> list[float]:
    """Run-wide structural marginal diversity. See module docstring."""
    if not _enabled():
        return [0.0] * len(states)
    keys = [structural_key(s.get("structure")) for s in states]
    try:
        priors = _registry("seen_structures").prior_counts_and_add(keys)
    except Exception:
        return [0.0] * len(states)
    out: list[float] = []
    for i, k in enumerate(keys):
        if k is None:
            out.append(0.0)
            continue
        states[i]["global_prior_count"] = priors[i]
        out.append(_marginal(priors[i]))
    return out


async def composition_diversity_reward(states: list[dict[str, Any]], **kwargs) -> list[float]:
    """Run-wide marginal diversity over the anonymized formula."""
    if not _enabled():
        return [0.0] * len(states)
    keys = [composition_key(s.get("structure")) for s in states]
    try:
        priors = _registry("seen_compositions").prior_counts_and_add(keys)
    except Exception:
        return [0.0] * len(states)
    out: list[float] = []
    for i, k in enumerate(keys):
        if k is None:
            out.append(0.0)
            continue
        states[i]["composition_prior_count"] = priors[i]
        out.append(_marginal(priors[i]))
    return out
