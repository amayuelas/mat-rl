#!/usr/bin/env python
"""What tools does the agent actually reach for, and what did training change?

Descriptive companion to `feedback_gradient.py`: that one shows the agent ACTS
on tool results, this one shows where it spends its calls. Grouped bars rather
than stacked, because the totals differ by 2.6x across the lineage (10.5 -> 27.0
calls/episode) and a stacked segment that does not share a baseline cannot be
compared across arms.

Per-tool counts are top-level fields in results.jsonl (`<tool>_calls`), written
by the env's metrics, so nothing here re-parses rollouts.

Note on `evaluate_structure`: this counts CALLS, including ones that errored
(invalid candidate, exhausted budget). `feedback_gradient.py` counts productive
evaluations -- ones that returned an e_above_hull -- so its number is lower
(4.5 vs 6.8 for RL on mt_ood). Same tool, different question.

    .venv/bin/python analysis/tool_usage.py --track mt_ood
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from figstyle import INK, INK2, MODEL, ROW3, SERIES, frame, rc, save  # noqa: E402
# The ablation row is placed at a third of the text width, so its type and
# lines are set larger than the house default to read at that size.
ABLATION_TYPE = {"font.size": 11.5, "axes.labelsize": 11.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                 "legend.fontsize": 10, "lines.linewidth": 2.6, "axes.linewidth": 1.0, "lines.markersize": 7,
                 # Same canvas for all three panels: no tight crop, layout fitted inside it.
                 "savefig.bbox": "standard", "figure.constrained_layout.use": True}

# Colors follow the entity across the figure pair: RL, SFT and Base keep the
# same hue here as in feedback_gradient.py.
BLUE, ORANGE, AQUA = SERIES[0], SERIES[1], SERIES[2]

# Lineage order, drawn top-to-bottom within each tool group.
ARMS = (("base-4b", "Base", MODEL["base"]),
        ("sft-mt-r9", "SFT", MODEL["sft"]),
        ("rl-mt-r9-200", "SFT+RL (ours)", MODEL["rl"]))
# The property tools are track-gated (they only exist on mt_bandgap / mt_bulk),
# so on other tracks they are structurally zero and are dropped rather than
# plotted as two empty rows.
PROPERTY_TOOLS = ("predict_band_gap", "calculate_bulk_modulus")
TOOLS = ("retrieve_materials", "propose_structure", "substitute_element",
         "check_novelty", "evaluate_structure", *PROPERTY_TOOLS, "submit")
# Wrapped at the underscore: in a square canvas a gutter wide enough for
# "retrieve_materials" on one line costs the bars a third of their length.
LABEL = {
    "retrieve_materials": "retrieve_\nmaterials",
    "propose_structure": "propose_\nstructure",
    "substitute_element": "substitute_\nelement",
    "check_novelty": "check_\nnovelty",
    "evaluate_structure": "evaluate_\nstructure",
    "predict_band_gap": "predict_\nband_gap",
    "calculate_bulk_modulus": "calculate_\nbulk_modulus",
    "submit": "submit",
}
SORT_BY = "rl-mt-r9-200"
# A tool no arm reaches for is a row of invisible bars; keep it out of the
# figure and say so in the caption (substitute_element: ~0.02 calls/episode).
MIN_CALLS = 0.1


def measure(eval_root: Path, run: str, track: str) -> dict | None:
    files = list((eval_root / run / track).rglob("results.jsonl"))
    if len(files) != 1:
        return None
    recs = [json.loads(x) for x in files[0].read_text().splitlines() if x.strip()]
    if not recs:
        return None
    return {
        "run": run, "episodes": len(recs),
        "calls": {t: st.mean([r.get(f"{t}_calls", 0) or 0 for r in recs]) for t in TOOLS},
        "total": st.mean([r.get("total_tool_calls", 0) or 0 for r in recs]),
        "turns": st.mean([r.get("num_turns", 0) or 0 for r in recs]),
    }


def plot(rows: dict[str, dict], tools: list[str], track: str, out: Path) -> None:
    """Paper figure: bars, axes, legend. Everything else belongs in the caption."""
    n = len(tools)
    fig, ax = plt.subplots(figsize=ROW3)
    frame(ax, grid="x")

    arms = [a for a in ARMS if a[0] in rows]
    h = 0.84 / len(arms)          # leaves a ~2px surface gap between bars
    ys = list(range(n))
    xmax = 0.0
    for i, (run, label, color) in enumerate(arms):
        vals = [rows[run]["calls"][t] for t in tools]
        xmax = max(xmax, max(vals))
        off = (len(arms) - 1) / 2 * h - i * h
        ax.barh([y + off for y in ys], vals, height=h * 0.92, color=color,
                zorder=3, label=label)

    ax.set_yticks(ys)
    ax.set_yticklabels([LABEL[t] for t in tools], color=INK, linespacing=1.1)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.04)
    ax.set_xlabel("tool calls per episode", labelpad=4)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    leg = ax.legend(loc="lower right", frameon=False, handlelength=0.8, borderaxespad=0.0,
                    labelspacing=0.22, borderpad=0.0, handletextpad=0.4)
    for t in leg.get_texts():
        t.set_color(INK2)
    for p in save(fig, out):
        print(f"wrote {p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", type=Path, default=REPO / "runs" / "eval")
    ap.add_argument("--track", default="mt_ood")
    ap.add_argument("--out", type=Path,
                    default=REPO / "report-results" / "analysis" / "tool_usage")
    a = ap.parse_args()
    rows = {}
    for run, label, _c in ARMS:
        m = measure(a.eval_root, run, a.track)
        if m is None:
            print(f"[skip] {run}/{a.track}: no single results.jsonl")
            continue
        rows[run] = m
        print(f"{label:18s} {m['total']:5.1f} calls/ep  " +
              "  ".join(f"{t.split('_')[0][:6]}={m['calls'][t]:.1f}" for t in TOOLS))
    if not rows:
        raise SystemExit("nothing to plot")
    # Drop tools no arm ever calls on this track (the track-gated property tools).
    tools = [t for t in TOOLS if any(r["calls"][t] >= MIN_CALLS for r in rows.values())]
    tools.sort(key=lambda t: rows.get(SORT_BY, next(iter(rows.values())))["calls"][t],
               reverse=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    (a.out.parent / f"{a.out.name}_{a.track}.json").write_text(json.dumps(rows, indent=2))
    with rc(**ABLATION_TYPE):
        plot(rows, tools, a.track, a.out.parent / f"{a.out.name}_{a.track}")


if __name__ == "__main__":
    main()
