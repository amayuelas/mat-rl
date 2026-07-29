"""Metrics for application eval tracks (lead-free perovskite discovery).

Pure functions over (structure, info, predicted band gap) triples — no matgl,
no network — so the aggregation is unit-testable and the surrogate stays
isolated in its own venv (scripts/pb_free_perovskite_eval.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def is_pb_free(structure: Any, forbidden: set[str] | None = None) -> bool:
    """True when the structure avoids every forbidden element (default: Pb)."""
    if structure is None:
        return False
    bad = forbidden or {"Pb"}
    try:
        got = {str(el) for el in structure.composition.elements}
    except Exception:  # noqa: BLE001 - malformed structure counts as failure
        return False
    return not (bad & got)


def is_abx3(structure: Any) -> bool:
    """True for ternary 1:1:3 stoichiometry (perovskite-type composition).

    Deliberately composition-level: prototype matching (is the *arrangement*
    perovskite?) is expensive and was flaky at scale (fit_anonymous timeouts,
    see report rlmt_800); ABX3 + stability + the prompt is the v1 contract.
    """
    if structure is None:
        return False
    try:
        amts = sorted(
            structure.composition.reduced_composition.get_el_amt_dict().values()
        )
    except Exception:  # noqa: BLE001
        return False
    return len(amts) == 3 and amts == [1.0, 1.0, 3.0]


def band_gap_hit(
    gap: float | None, target: float, tolerance: float
) -> bool:
    """Success = predicted gap within ±tolerance of the target (same scale!)."""
    if gap is None or gap != gap:
        return False
    return abs(float(gap) - float(target)) <= float(tolerance)


@dataclass
class ApplicationMetrics:
    n_total: int = 0
    n_reconstructed: int = 0
    n_pb_free: int = 0
    n_abx3: int = 0
    n_gap_scored: int = 0
    # Successes at the configured tolerance, gated on the hard constraint
    # (a Pb-containing candidate can never count, whatever its gap).
    n_gap_hit: int = 0
    n_full_success: int = 0  # pb-free AND abx3 AND gap within tolerance
    abs_gap_errors: list[float] = field(default_factory=list)
    per_reference: dict[str, dict[str, Any]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        errs = sorted(self.abs_gap_errors)
        n = len(errs)
        return {
            "n": self.n_total,
            "reconstructed": self.n_reconstructed,
            "pb_free": self.n_pb_free,
            "abx3": self.n_abx3,
            "gap_scored": self.n_gap_scored,
            "gap_hit": self.n_gap_hit,
            "full_success": self.n_full_success,
            "full_success_rate": (
                round(self.n_full_success / self.n_total, 4) if self.n_total else None
            ),
            "abs_gap_err_median": round(errs[n // 2], 3) if n else None,
            "abs_gap_err_mean": round(sum(errs) / n, 3) if n else None,
            "per_reference": self.per_reference,
        }


def compute_application_metrics(
    structures: list[Any],
    infos: list[dict[str, Any]],
    gaps: list[float | None],
) -> ApplicationMetrics:
    """Aggregate the lead-free perovskite metrics for one run.

    ``gaps`` are surrogate predictions aligned with ``structures`` (None for
    rows that could not be scored). Success accounting per row:
    pb_free (hard constraint) -> abx3 -> |gap - target| <= tolerance.
    """
    m = ApplicationMetrics(n_total=len(structures))
    for struct, info, gap in zip(structures, infos, gaps):
        info = info or {}
        ref = str(info.get("reference_formula") or "?")
        per = m.per_reference.setdefault(
            ref,
            {"n": 0, "target": info.get("target_band_gap"),
             "pb_free": 0, "abx3": 0, "gap_hit": 0, "full_success": 0},
        )
        per["n"] += 1
        if struct is None:
            continue
        m.n_reconstructed += 1

        forbidden = set(info.get("forbidden_elements") or ["Pb"])
        pb_free = is_pb_free(struct, forbidden)
        abx3 = is_abx3(struct)
        m.n_pb_free += pb_free
        m.n_abx3 += abx3
        per["pb_free"] += pb_free
        per["abx3"] += abx3

        target = info.get("target_band_gap")
        tol = float(info.get("band_gap_tolerance") or 0.2)
        if gap is not None and gap == gap:
            m.n_gap_scored += 1
        if target is None or gap is None or gap != gap:
            continue
        m.abs_gap_errors.append(abs(float(gap) - float(target)))
        hit = band_gap_hit(gap, float(target), tol)
        # Hard constraint: Pb-containing candidates never count as hits.
        if pb_free and hit:
            m.n_gap_hit += 1
            per["gap_hit"] += 1
            if abx3:
                m.n_full_success += 1
                per["full_success"] += 1
    return m
