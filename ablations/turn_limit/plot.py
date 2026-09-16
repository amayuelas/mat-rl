#!/usr/bin/env python
"""The turn-limit figure: S.U.N. of the final RL model versus its episode budget T.

    .venv/bin/python ablations/turn_limit/plot.py                 # from report-results/ablations/turn_limit/summary.json
    .venv/bin/python ablations/turn_limit/plot.py --summary X.json --out dir/

Panel (a): S.U.N. (%, REF judge) at E_hull <= 0 (solid) and < 0.1 (dashed),
one color per track, against T.
Panel (b): turns the policy actually uses per episode against the budget,
with the evaluate_structure calls per episode — whether extra turns are spent.

Missing T are simply absent, so this runs on a partial ablation. Writes
turn_limit.png and turn_limit.pdf.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY = REPO / "report-results" / "ablations" / "turn_limit" / "summary.json"
DEFAULT_OUT = REPO / "report-results" / "ablations" / "turn_limit"

TRACKS = {
    "mt_ood": ("out-of-domain (WBM)", "#d62728"),
    "mt_id": ("in-domain (MP-20)", "#1f77b4"),
    "mt_bandgap": ("band gap", "#2ca02c"),
    "mt_bulk": ("bulk modulus", "#9467bd"),
}


def _arms(summary: dict):
    return sorted(summary["arms"].items(), key=lambda kv: int(kv[0]))


def _series(summary: dict, track: str, key: str):
    xs, ys = [], []
    for T, a in _arms(summary):
        e = (a.get("tracks") or {}).get(track)
        if e and e.get(key) is not None and e.get("n"):
            xs.append(int(T)); ys.append(100.0 * e[key] / e["n"])
    return xs, ys


def _rollout_series(summary: dict, track: str, key: str):
    xs, ys = [], []
    for T, a in _arms(summary):
        s = ((a.get("tracks") or {}).get(track) or {}).get("rollouts")
        if s and s.get(key) is not None:
            xs.append(int(T)); ys.append(s[key])
    return xs, ys


def build(summary: dict, out_dir: Path, judge: str) -> list[Path]:
    Ts = sorted(int(t) for t in summary["arms"]) or [2, 5, 10, 20]
    present = [t for t in TRACKS if any(t in (a.get("tracks") or {}) for _, a in _arms(summary))]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.2, 3.9))

    for track in present:
        label, color = TRACKS[track]
        xs, ys = _series(summary, track, "stable_SUN")
        if xs:
            ax_a.plot(xs, ys, "-o", color=color, label=f"{label}, stable ($E_\\mathrm{{hull}} \\leq 0$)")
        xs, ys = _series(summary, track, "metastable_SUN")
        if xs:
            ax_a.plot(xs, ys, "--s", color=color, mfc="white", label=f"{label}, metastable ($E_\\mathrm{{hull}} < 0.1$)")
    ax_a.set_ylabel(f"S.U.N. (%, {judge})")
    ax_a.set_title("(a) S.U.N. vs episode budget")
    ax_a.set_ylim(bottom=0)
    ax_a.legend(fontsize=8, frameon=False)

    ax_b.plot(Ts, Ts, ":", color="0.5", label="budget (uses every turn)")
    for track in present:
        label, color = TRACKS[track]
        xs, ys = _rollout_series(summary, track, "turns_mean")
        if xs:
            ax_b.plot(xs, ys, "-o", color=color, label=f"{label}: turns used")
        xs, ys = _rollout_series(summary, track, "evals_mean")
        if xs:
            ax_b.plot(xs, ys, "--^", color=color, mfc="white", label=f"{label}: evaluate calls")
    ax_b.set_ylabel("per episode (mean)")
    ax_b.set_title("(b) budget spent")
    ax_b.set_ylim(bottom=0)
    ax_b.legend(fontsize=8, frameon=False)

    for ax in (ax_a, ax_b):
        ax.set_xscale("log")
        ax.set_xticks(Ts); ax.set_xticklabels([str(t) for t in Ts]); ax.minorticks_off()
        ax.set_xlabel("turn budget $T$ at evaluation")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "turn_limit.png", out_dir / "turn_limit.pdf"]
    for p in paths:
        fig.savefig(p, dpi=200 if p.suffix == ".png" else None, bbox_inches="tight")
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    summary = json.loads(args.summary.read_text())
    if not summary.get("arms"):
        raise SystemExit(f"{args.summary}: no budgets with data yet (run aggregate.py after an eval finishes)")
    for p in build(summary, args.out, summary.get("reference_judge", "REF")):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
