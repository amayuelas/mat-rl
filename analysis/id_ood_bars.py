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

# Qwen3.5-4B stages first: Base, then SFT and SFT+RL once per SFT teacher (the
# teacher's episodes are the training data), then the frontier models. The Qwen
# ticks carry only the stage; brackets under the axis name the data and the model.
MODELS = [("Base", "base-4b", "base"),
          ("SFT", "sft-mt-r9", "sft"), ("SFT+RL", "rl-mt-r9-200", "rl"),
          ("SFT", "sft-mt-argon-4b", "sft_argon"), ("SFT+RL", "rl-mt-argon-4b-300", "rl_argon"),
          ("GLM-5.3\nFlash", "glm53-flash", "glm"), ("Gemini\n3.1 Pro", "teacher-gemini31", "gemini"),
          ("Gemini\n4 Argon", "gemini4argon", "gemini4")]
# (first group, last group, label, row): row 0 sits right under the stage ticks.
BRACKETS = [(1, 2, "3.1 Pro data", 0), (3, 4, "Argon data", 0), (0, 4, "Qwen3.5-4B", 1)]
TRACKS = [("mt_id", "In-domain"), ("mt_ood", "Out-of-domain")]
PANELS = [("stable", 12.5), ("metastable", 42)]
PAPER = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 7.5,
         "legend.fontsize": 7.5, "hatch.linewidth": 1.0}
OOD_TINT = 0.6  # out-of-domain fill: the model hue mixed this far toward white
OOD_HATCH = "///"
ARGON_SHADE = 0.42  # Argon-trained Qwen: the stage hue mixed this far toward black


def shade(color, f=ARGON_SHADE):
    return tuple(np.array(matplotlib.colors.to_rgb(color)) * (1 - f))


# Same hue per training stage; the darker grade marks the Gemini 4 Argon SFT data.
COLOR = {**MODEL, "sft_argon": shade(MODEL["sft"]), "rl_argon": shade(MODEL["rl"])}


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


# Qwen stages (the two teacher pairs set slightly apart), a gap, then the frontier models.
xs = np.array([0, 0.82, 1.76, 2.78, 3.72, 4.98, 6.1, 7.22])
SPLIT = (xs[4] + xs[5]) / 2
width = 0.36
for key, ymax in PANELS:
    with rc(**PAPER):
        fig, ax = plt.subplots(figsize=(2.86, 2.1))
        for t, (track, label) in enumerate(TRACKS):
            stats = [mean_se(consensus_flags(run, track, key)) for _, run, _ in MODELS]
            colors = [COLOR[c] for _, _, c in MODELS]
            # In-domain solid; out-of-domain an opaque light tint of the same hue
            # with full-strength hatching and outline, so the hatch stays legible.
            ax.bar(xs + (t - 0.5) * width, [m for m, _ in stats], width * 0.9,
                   yerr=[s for _, s in stats],
                   color=colors if t == 0 else [tint(c) for c in colors],
                   hatch=None if t == 0 else OOD_HATCH, edgecolor=colors if t else "none",
                   linewidth=0 if t == 0 else 0.8,
                   error_kw=dict(lw=0.6, capsize=1.5, capthick=0.6, ecolor=INK2))
        ax.axvline(SPLIT, color=INK3, lw=0.5, ls=(0, (2, 2)))
        ax.set_xticks(xs, [m for m, _, _ in MODELS])
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.5, 7.72)
        # Brackets under the Qwen ticks, in axes-fraction y so both panels match.
        trans = ax.get_xaxis_transform()
        for a, b, text, row in BRACKETS:
            y = -0.115 - 0.105 * row
            ax.plot([xs[a] - 0.38, xs[b] + 0.38], [y, y], color=INK3, lw=0.5, transform=trans,
                    clip_on=False)
            ax.text((xs[a] + xs[b]) / 2, y - 0.015, text, transform=trans, ha="center", va="top",
                    fontsize=6, color=INK2)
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
