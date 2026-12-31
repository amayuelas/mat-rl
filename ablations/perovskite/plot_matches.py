"""Lead-free matches against each lead reference's band gap (main-text panel).

One row per distinct success, grouped by lead reference: the reference's
target gap (line) and +/-0.2 eV window (band), and the material's median
predicted gap over its successful episodes (dot).
Reads results/perovskite/full_success_structures.json.
"""

import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results/perovskite/full_success_structures.json"
OUT = Path(__file__).resolve().parent
REFS = {"CsPbI3": 1.500, "CsPbBr3": 2.156, "CsPbCl3": 2.282}
TOL = 0.2
ACCENT = "#1f77b4"


def tex(formula):
    return "$\\mathrm{" + re.sub(r"(\d+)", r"_{\1}", formula) + "}$"


plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7})
gaps = defaultdict(list)
for r in json.loads(SRC.read_text()):
    gaps[(r["reference"], r["formula"])].append(r["band_gap"])

fig, ax = plt.subplots(figsize=(2.5, 2.4))
y, ticks, labels = 0.0, [], []
for ref, target in REFS.items():
    hits = sorted((median(v), f) for (rr, f), v in gaps.items() if rr == ref)
    top = y + len(hits) - 1
    ax.fill_betweenx([y - 0.45, top + 0.45], target - TOL, target + TOL, color="0.9", lw=0)
    ax.plot([target] * 2, [y - 0.45, top + 0.45], color="0.35", lw=1.2)
    ax.text(target + TOL + 0.03, (y + top) / 2, f"{tex(ref)}\n{target:.2f} eV", va="center", fontsize=6.5, color="0.25")
    for g, f in hits:
        ax.scatter([g], [y], s=18, color=ACCENT, edgecolors="white", linewidths=0.6, zorder=3)
        ticks.append(y)
        labels.append(tex(f))
        y += 1
    y += 0.8
ax.set_yticks(ticks, labels)
ax.invert_yaxis()
ax.set_xlim(1.25, 3.0)
ax.set_xticks([1.5, 2.0, 2.5])
ax.set_xlabel("Predicted band gap (eV)")
ax.set_yticklabels(labels, fontsize=6.5)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(OUT / "perovskite_matches.pdf")
fig.savefig(OUT / "perovskite_matches.png", dpi=250)
