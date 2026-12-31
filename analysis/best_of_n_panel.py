"""Discussion-row panel: held-out S.U.N. of the best of k episodes against
stability evaluations per prompt (SFT, RL, Gemini; solid E_hull <= 0, dashed
E_hull < 0.1). Same canvas and type as the other two panels in the row.
Reads report-results/analysis/best_of_n_mt_ood.json (analysis/best_of_n.py)."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from figstyle import MODEL, ROW3, frame, rc, save  # noqa: E402

sys.path.insert(0, str(REPO / "analysis"))
from feedback_gradient import ABLATION_TYPE  # noqa: E402

ARMS = [("SFT", "SFT", MODEL["sft"]), ("RL", "SFT+RL (ours)", MODEL["rl"]), ("Gemini 3.1 Pro", "Gemini 3.1 Pro", MODEL["gemini"])]
data = json.loads((REPO / "report-results/analysis/best_of_n_mt_ood.json").read_text())

with rc(**ABLATION_TYPE):
    fig, ax = plt.subplots(figsize=ROW3)
    for key, style, fill in (("stable", "-o", None), ("metastable", "--s", "white")):
        for name, _, color in ARMS:
            c = [r for r in data[name]["curve"] if r["evals"] <= 30]
            ax.plot([r["evals"] for r in c], [r[key] for r in c], style, color=color,
                    mfc=fill or color, mew=1.3, lw=1.9, ms=5, clip_on=False, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([3, 6, 12, 24], ["3", "6", "12", "24"])
    ax.minorticks_off()
    ax.set_xlabel("Stability evaluations")
    ax.set_ylabel("S.U.N. rate (%)")
    ax.set_ylim(0, 64)
    frame(ax, grid="y")
    models = [Line2D([], [], color=c, lw=1.9, label=l) for _, l, c in ARMS]
    leg = ax.legend(handles=models, loc="upper left", frameon=False, handlelength=1.5,
                    labelspacing=0.3, handletextpad=0.5, borderaxespad=0.3)
    ax.add_artist(leg)
    thresholds = [Line2D([], [], color="0.35", ls="-", marker="o", lw=1.9, ms=5, label="$E_\\mathrm{hull}\\leq 0$"),
                  Line2D([], [], color="0.35", ls="--", marker="s", mfc="white", mew=1.3, lw=1.9, ms=5,
                         label="$E_\\mathrm{hull}<0.1$")]
    ax.legend(handles=thresholds, loc="center left", bbox_to_anchor=(0.0, 0.6), frameon=False,
              handlelength=1.5, labelspacing=0.3, handletextpad=0.4, borderaxespad=0.3)
    print(save(fig, REPO / "report-results/analysis/best_of_n_panel_mt_ood"))
