"""Predicted band gap of lead-free ABX3 submissions against each lead reference.

One strip per reference; the shaded band is the +/-0.2 eV target window.
Reads results/perovskite/candidates.jsonl.
Only submissions whose band gap the agent predicted in-episode have a gap.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/perovskite/candidates.jsonl"
OUT = Path(__file__).resolve().parent

REFS = [("CsPbI3", "CsPb$\\mathrm{I_3}$"), ("CsPbBr3", "CsPb$\\mathrm{Br_3}$"), ("CsPbCl3", "CsPb$\\mathrm{Cl_3}$")]
ACCENT = "#0072B2"  # RL (ours), as in figstyle.MODEL

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif", "font.serif": ["Nimbus Roman"],
                     "mathtext.fontset": "stix", "font.size": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 8})
rows = [json.loads(line) for line in RUN.open()]
rng = np.random.default_rng(0)
ticklabels = []

fig, ax = plt.subplots(figsize=(5.2, 2.2))
for i, (ref, label) in enumerate(REFS):
    rs = [r for r in rows if r["reference"] == ref and r["pb_free"] and r["abx3"] and r["band_gap"] is not None]
    target, tol = rs[0]["target_band_gap"], rs[0]["tolerance"]
    y0 = len(REFS) - 1 - i
    ax.axvspan(target - tol, target + tol, ymin=(y0 + 0.08) / 3, ymax=(y0 + 0.92) / 3, color="0.88", lw=0)
    ax.plot([target] * 2, [y0 - 0.42, y0 + 0.42], color="0.45", lw=1)
    for kind in ("unstable", "stable", "success"):
        sel = [r for r in rs if (r["full_success"] if kind == "success" else
                                 (r["stable"] and not r["full_success"]) if kind == "stable" else not r["stable"])]
        x = np.array([r["band_gap"] for r in sel])
        y = y0 + rng.uniform(-0.3, 0.3, len(x))
        if kind == "unstable":
            ax.scatter(x, y, s=8, facecolors="none", edgecolors="0.7", linewidths=0.5)
        elif kind == "stable":
            ax.scatter(x, y, s=8, color="0.35", lw=0)
        else:
            ax.scatter(x, y, s=18, color=ACCENT, edgecolors="white", linewidths=0.5, zorder=3)
    ticklabels.append(f"{label}\n{target:.2f} eV")

ax.set_yticks(range(len(REFS)), ticklabels[::-1])
ax.set_ylim(-0.55, len(REFS) - 0.3)
ax.set_xlim(0, 7)
ax.set_xlabel("Predicted band gap (eV)")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[
    Line2D([], [], ls="", marker="o", ms=4, mfc="none", mec="0.7", label="unstable"),
    Line2D([], [], ls="", marker="o", ms=4, color="0.35", label="stable"),
    Line2D([], [], ls="", marker="o", ms=5.5, color=ACCENT, mec="white", label="success"),
], fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, handletextpad=0.2, columnspacing=1.2)
fig.tight_layout()
fig.savefig(OUT / "perovskite_gap.pdf")
fig.savefig(OUT / "perovskite_gap.png", dpi=200)
print("wrote", OUT / "perovskite_gap.pdf")
