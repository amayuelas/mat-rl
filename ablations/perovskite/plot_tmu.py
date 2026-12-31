"""Goldschmidt tolerance factor t vs octahedral factor mu for the lead
references and the agent's lead-free successes.

t = (r_A + r_X) / (sqrt(2) (r_B + r_X)),  mu = r_B / r_X, with Shannon radii
(A 12-fold, B and X 6-fold). Sn2+ has no Shannon entry; 1.10 A is used (with 1.18 A,
KSnBr3 moves to the t edge at 0.811). CsBaI3 sits on the edge (t = 0.8127). The shaded region is the halide-perovskite formability
window of Li et al., Acta Cryst. B 64, 702 (2008): 0.813 < t < 1.107,
0.442 < mu < 0.895.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from figstyle import INK2, INK3, SERIES, frame, rc, save  # noqa: E402

R_A = {"Cs": 1.88, "Rb": 1.72, "K": 1.64, "Tl": 1.70}
R_B = {"Pb": 1.19, "Sn": 1.10, "Ge": 0.73, "Mg": 0.72, "Cd": 0.95, "Ba": 1.35}
R_X = {"I": 2.20, "Br": 1.96, "Cl": 1.81}
REFS = [("Cs", "Pb", "I"), ("Cs", "Pb", "Br"), ("Cs", "Pb", "Cl")]
FOUND = [("K", "Sn", "Br"), ("Rb", "Sn", "I"), ("K", "Ge", "I"), ("Cs", "Mg", "I"),
         ("Rb", "Mg", "I"), ("Cs", "Ba", "I"), ("Tl", "Cd", "Cl")]
# Label offsets in points, placed by hand so no two labels collide.
OFFSET = {"CsPbI3": (5, 7), "CsPbBr3": (6, 0), "CsPbCl3": (6, 2), "KSnBr3": (-5, 2),
          "RbSnI3": (-5, -5), "KGeI3": (0, 8), "CsMgI3": (0, 8), "RbMgI3": (0, -8),
          "CsBaI3": (-5, 3), "TlCdCl3": (5, -6)}
HA = {"KSnBr3": "right", "RbSnI3": "right", "CsBaI3": "right", "KGeI3": "center",
      "RbMgI3": "center", "CsMgI3": "center"}
PAPER = {"font.family": "serif", "font.serif": ["Nimbus Roman"], "mathtext.fontset": "stix",
         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
         "legend.fontsize": 7}


def factors(a, b, x):
    return (R_A[a] + R_X[x]) / (2 ** 0.5 * (R_B[b] + R_X[x])), R_B[b] / R_X[x]


def tex(a, b, x):
    return f"{a}{b}{x}$_3$"


with rc(**PAPER):
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    ax.fill_between([0.813, 1.107], 0.442, 0.895, color="0.92", lw=0, zorder=0)
    for group, marker, color, size, label in [(REFS, "s", "0.45", 22, "Lead reference"),
                                              (FOUND, "o", SERIES[0], 24, "Found by the agent")]:
        pts = [factors(*c) for c in group]
        ax.scatter([t for t, _ in pts], [m for _, m in pts], marker=marker, s=size, color=color,
                   edgecolors="white", linewidths=0.6, zorder=3, label=label)
        for c, (t, m) in zip(group, pts):
            key = "".join(c) + "3"
            ax.annotate(tex(*c), (t, m), xytext=OFFSET[key], textcoords="offset points", fontsize=6.5,
                        ha=HA.get(key, "left"), va="center", color=INK2 if group is REFS else "0.1")
    ax.text(1.0, 0.87, "perovskite\nregion", ha="center", va="top", fontsize=7, color=INK3, style="italic")
    ax.axhline(0.442, color=INK3, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.set_xlim(0.76, 1.06)
    ax.set_ylim(0.24, 0.9)
    ax.set_xlabel(r"Tolerance factor $t$")
    ax.set_ylabel(r"Octahedral factor $\mu$")
    frame(ax, grid="y")
    ax.grid(False)
    ax.legend(frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    print(save(fig, Path(__file__).resolve().parent / "perovskite_tmu"))
