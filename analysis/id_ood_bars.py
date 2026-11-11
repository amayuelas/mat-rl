"""Bar version of the paper's ID/OOD table, as two panels for subfigures:
held-out consensus S.U.N. rate per model, in-domain vs out-of-domain, at
E_hull <= 0 (id_ood_bars_stable) and E_hull < 0.1 (id_ood_bars_metastable).

Error bars are bootstrap standard errors over prompts (8 episodes per prompt,
rollout i belongs to prompt i // 8), the same as the table's subscripts.
Type is Times (Nimbus Roman) at the paper's caption size, so the panels are
included at their natural width (no rescaling in LaTeX).

    .venv/bin/python analysis/id_ood_bars.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from matplotlib.patches import Patch
import matplotlib.colors  # noqa: E402
from figstyle import INK2, INK3, MODEL, frame, rc, save  # noqa: E402

# The three Qwen settings carry the model name so they read as stages of one model.
MODELS = [("Qwen3.5-4B\nBase", "base-4b", "base"), ("Qwen3.5-4B\nSFT", "sft-mt-r9", "sft"),
          ("Qwen3.5-4B\nSFT+RL", "rl-mt-r9-200", "rl"),
          ("GLM-5.3\nFlash", "glm53-flash", "glm"), ("Gemini\n3.1 Pro", "teacher-gemini31", "gemini"),
          ("Gemini\n4 Argon", "gemini4argon", "gemini4")]
TRACKS = [("mt_id", "In-domain"), ("mt_ood", "Out-of-domain")]
PANELS = [("stable", 12.5), ("metastable", 42)]
PAPER = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 7.5,
         "legend.fontsize": 7.5, "hatch.linewidth": 1.0}
OOD_TINT = 0.6  # out-of-domain fill: the model hue mixed this far toward white
OOD_HATCH = "///"


def tint(color, f=OOD_TINT):
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple(rgb + (1 - rgb) * f)


def consensus_flags(run, track, key):
    d = json.loads((REPO / f"results/{run}/raw/{track}.json").read_text())
    flags = [d["judges"][j][key]["sun_flags"] for j in d["consensus"]["judges"]]
    return np.array([all(f[i] == "1" for f in flags) for i in range(len(flags[0]))], float)


def mean_se(x, n_boot=2000, seed=0):
    groups = [x[k:k + 8] for k in range(0, len(x), 8)]
    rng = np.random.default_rng(seed)
    boots = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
             for _ in range(n_boot)]
    return 100 * x.mean(), 100 * np.std(boots)


# Qwen stages, a gap, then the frontier models.
# Qwen labels ("Qwen3.5-4B") are the widest, so that group is spaced further apart.
xs = np.array([0, 1.56, 3.12, 4.45, 5.55, 6.68])
width = 0.36
for key, ymax in PANELS:
    with rc(**PAPER):
        fig, ax = plt.subplots(figsize=(2.86, 2.1))
        for t, (track, label) in enumerate(TRACKS):
            stats = [mean_se(consensus_flags(run, track, key)) for _, run, _ in MODELS]
            colors = [MODEL[c] for _, _, c in MODELS]
            # In-domain solid; out-of-domain an opaque light tint of the same hue
            # with full-strength hatching and outline, so the hatch stays legible.
            ax.bar(xs + (t - 0.5) * width, [m for m, _ in stats], width * 0.9,
                   yerr=[s for _, s in stats],
                   color=colors if t == 0 else [tint(c) for c in colors],
                   hatch=None if t == 0 else OOD_HATCH, edgecolor=colors if t else "none",
                   linewidth=0 if t == 0 else 0.8,
                   error_kw=dict(lw=0.6, capsize=1.5, capthick=0.6, ecolor=INK2))
        ax.axvline(3.79, color=INK3, lw=0.5, ls=(0, (2, 2)))
        ax.set_xticks(xs, [m for m, _, _ in MODELS])
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.55, 7.05)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("S.U.N. rate (%)")
        frame(ax, grid="y")
        if key == "stable":
            handles = [Patch(facecolor=INK2, label="In-domain"),
                       Patch(facecolor=tint(INK2), hatch=OOD_HATCH, edgecolor=INK2, lw=0.8,
                             label="Out-of-domain")]
            ax.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0),
                      handlelength=1.0, handletextpad=0.4, borderaxespad=0.2)
        # Fail loudly rather than ship colliding tick labels.
        fig.canvas.draw()
        boxes = [t.get_window_extent() for t in ax.get_xticklabels()]
        gaps = [b.x0 - a.x1 for a, b in zip(boxes, boxes[1:])]
        assert min(gaps) > 0, f"x tick labels overlap: gaps {gaps} px"
        print(key, "min label gap (pt):", round(min(gaps) * 72 / fig.dpi, 1))
        print(save(fig, REPO / f"analysis/figures/id_ood_bars_{key}"))
