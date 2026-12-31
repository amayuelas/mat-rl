#!/usr/bin/env python
"""The turn-limit figure: S.U.N. of one model versus its episode budget T.

    .venv/bin/python ablations/turn_limit/plot.py --compare rl,gemini31   # THE figure
    .venv/bin/python ablations/turn_limit/plot.py                 # from report-results/ablations/turn_limit/summary.json
    .venv/bin/python ablations/turn_limit/plot.py --suite gemini31
    .venv/bin/python ablations/turn_limit/plot.py --summary X.json --out dir/

--suite / --out read that directory's summary.json (what aggregate.py just
wrote there), so an arm set's table and figure live together.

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
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from figstyle import PNG_DPI, ROW3, rc  # noqa: E402  — one style for all figures
# The ablation row is placed at a third of the text width, so its type and
# lines are set larger than the house default to read at that size.
ABLATION_TYPE = {"font.size": 11.5, "axes.labelsize": 11.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                 "legend.fontsize": 10, "lines.linewidth": 2.6, "axes.linewidth": 1.0, "lines.markersize": 7,
                 # Same canvas for all three panels: no tight crop, layout fitted inside it.
                 "savefig.bbox": "standard", "figure.constrained_layout.use": True}

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import SUITES  # noqa: E402  — one definition of the arm sets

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

    single = len(present) == 1   # one track: name it in the title, keep legend labels short
    for track in present:
        label, color = TRACKS[track]
        prefix = "" if single else f"{label}, "
        xs, ys = _series(summary, track, "stable_SUN")
        if xs:
            ax_a.plot(xs, ys, "-o", color=color, label=f"{prefix}stable ($E_\\mathrm{{hull}} \\leq 0$)")
        xs, ys = _series(summary, track, "metastable_SUN")
        if xs:
            ax_a.plot(xs, ys, "--s", color=color, mfc="white", label=f"{prefix}metastable ($E_\\mathrm{{hull}} < 0.1$)")
    ax_a.set_ylabel(f"S.U.N. (%, {judge})")
    ax_a.set_title("(a) S.U.N. vs episode budget" + (f" — {TRACKS[present[0]][0]}" if single else ""))
    ax_a.set_ylim(bottom=0)
    ax_a.legend(fontsize=8, frameon=False, loc="center right")

    ax_b.plot(Ts, Ts, ":", color="0.5", label="budget (uses every turn)")
    for track in present:
        label, color = TRACKS[track]
        xs, ys = _rollout_series(summary, track, "turns_mean")
        if xs:
            ax_b.plot(xs, ys, "-o", color=color, label="turns used" if single else f"{label}: turns used")
        xs, ys = _rollout_series(summary, track, "evals_mean")
        if xs:
            ax_b.plot(xs, ys, "--^", color=color, mfc="white", label="evaluate_structure calls" if single else f"{label}: evaluate calls")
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
    paths = [out_dir / "turn_limit_panels.png", out_dir / "turn_limit_panels.pdf"]
    for p in paths:
        fig.savefig(p, dpi=200 if p.suffix == ".png" else None, bbox_inches="tight")
    return paths


def build_compare(suites: list[str], out_dir: Path, track: str) -> list[Path]:
    """THE paper figure: S.U.N. vs T for several models on shared axes.

    Single column width, no title (the caption carries it), Type-42 fonts so the
    PDF stays editable. Colour = model, line style = stability threshold, and the
    two are given separate legends so four series read as a 2x2, not as four
    unrelated lines.

    The RL arms alone cannot say whether the plateau at T=10 is the task or the
    budget the policy was trained at; a model that never saw a budget can.
    """
    # Style lives in figstyle so this figure and the analysis figures agree when
    # they sit in the same row; ROW3 is the three-across canvas.
    with rc(**ABLATION_TYPE):
        fig, ax = plt.subplots(figsize=ROW3)
        Ts: set[int] = set()
        judge = "REF"
        model_handles, ymax = [], 0.0
        for name in suites:
            suite = SUITES[name]
            summary = json.loads((REPO / suite["out"] / f"summary{suite['stem']}.json").read_text())
            judge = summary.get("reference_judge", judge)
            color = suite["color"]
            for key, style, fill, tag in (("stable_SUN", "-o", color, "stable"),
                                          ("metastable_SUN", "--s", "white", "metastable")):
                xs, ys = _series(summary, track, key)
                if not xs:
                    continue
                Ts |= set(xs)
                ymax = max(ymax, *ys)
                ax.plot(xs, ys, style, color=color, mfc=fill, mew=1.3, lw=1.9, ms=6,
                        clip_on=False, zorder=3)
            model_handles.append(Line2D([], [], color=color, lw=1.9, label=suite["legend"]))
        if not Ts:
            raise SystemExit(f"no data for track {track} in suites {suites}")

        order = sorted(Ts)
        ax.set_xscale("log")
        ax.set_xticks(order)
        ax.set_xticklabels([str(t) for t in order])
        ax.minorticks_off()
        ax.set_xlabel("Max turns")
        ax.set_ylabel("S.U.N. rate (%)")
        ax.set_ylim(0, ymax * 1.55)
        ax.margins(x=0.06)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)

        # Two legends: colour (which model) goes in the empty upper-left corner,
        # line style (which stability threshold) in the empty space on the right. Four combined
        # entries would repeat each model name and not fit at column width.
        thresh_handles = [
            Line2D([], [], color="0.35", ls="-", marker="o", mfc="0.35", lw=1.9, ms=6,
                   label="$E_\\mathrm{hull}\\leq 0$"),
            Line2D([], [], color="0.35", ls="--", marker="s", mfc="white", mew=1.3, lw=1.9, ms=6,
                   label="$E_\\mathrm{hull}<0.1$"),
        ]
        leg_models = ax.legend(handles=model_handles, loc="upper left", frameon=False,
                               handlelength=1.8, labelspacing=0.3, handletextpad=0.5,
                               borderaxespad=0.4)
        ax.add_artist(leg_models)
        ax.legend(handles=thresh_handles, loc="center right", bbox_to_anchor=(1.04, 0.34),
                  frameon=False, handlelength=1.5, labelspacing=0.3, handletextpad=0.4)

        out_dir.mkdir(parents=True, exist_ok=True)
        paths = [out_dir / "turn_limit.png", out_dir / "turn_limit.pdf"]
        for path in paths:
            fig.savefig(path, dpi=PNG_DPI if path.suffix == ".png" else None)
        plt.close(fig)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=sorted(SUITES), default="rl", help="which arm set (default: rl)")
    ap.add_argument("--summary", type=Path, default=None, help="default: <out>/summary.json")
    ap.add_argument("--out", type=Path, default=None, help="default: the suite's directory")
    ap.add_argument("--compare", help="comma-separated suites to overlay in ONE S.U.N.-vs-T panel, e.g. rl,gemini31")
    ap.add_argument("--compare-track", default="mt_ood", help="the track to overlay (default mt_ood)")
    args = ap.parse_args()
    if args.compare:
        suites = [x.strip() for x in args.compare.split(",") if x.strip()]
        bad = [x for x in suites if x not in SUITES]
        if bad:
            raise SystemExit(f"unknown suite(s): {bad}; have {sorted(SUITES)}")
        out = Path(args.out or SUITES["rl"]["out"])
        for p in build_compare(suites, out if out.is_absolute() else REPO / out, args.compare_track):
            print(f"wrote {p}")
        return 0
    out = Path(args.out or SUITES[args.suite]["out"])
    out = out if out.is_absolute() else REPO / out
    summary_path = args.summary or (out / f"summary{SUITES[args.suite]['stem']}.json")
    summary = json.loads(summary_path.read_text())
    if not summary.get("arms"):
        raise SystemExit(f"{summary_path}: no budgets with data yet (run aggregate.py after an eval finishes)")
    for p in build(summary, out, summary.get("reference_judge", "REF")):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
