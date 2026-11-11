"""One definition of how a paper figure looks, for `ablations/` and `analysis/`.

Figures that sit side by side in a row have to agree on point sizes, line
weights and canvas size, or the row reads as three figures borrowed from three
papers. The values here are the ones already in use in the turn-limit figure:
single-column type at 9pt, Type-42 fonts so the PDF stays editable, no title
(the caption carries it).

The canvas is the thing that must NOT be rescaled in LaTeX. Include figures at
their natural size (``\\includegraphics{...}`` with no width=), because scaling
a figure scales its type with it, and three figures scaled by different factors
have three different font sizes on the page no matter what this file says.

    ROW3   three across \\textwidth  (2.3in square)   <- the analysis row
    COL    one per column           (3.4in square)
    WIDE   full width, two panels   (7.0 x 3.0in)

Usage:

    from figstyle import ROW3, rc, frame
    with rc():
        fig, ax = plt.subplots(figsize=ROW3)
        ...
        frame(ax, grid="x")
"""

from __future__ import annotations

from contextlib import contextmanager

import matplotlib.pyplot as plt

# Canvas sizes, in inches. Square for the row members so a row of them has a
# flat top and bottom edge.
ROW3 = (2.3, 2.3)
COL = (3.4, 3.4)
WIDE = (7.0, 3.0)

# Ink. Text never wears a series color; a colored mark beside it carries
# identity instead.
INK = "#0b0b0b"
INK2 = "#52514e"
INK3 = "#8a8984"
# Plain white: the page is white, and an off-white panel shows up as a
# visible rectangle behind the figure in print.
SURFACE = "#ffffff"

# Categorical hues: Okabe-Ito (colour-blind safe), assigned in this fixed order
# and never cycled.
SERIES = ("#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7")

# One colour per model across every figure in the paper, so a reader who learns
# "blue = RL" in one panel reads every other panel the same way.
MODEL = {
    "rl": "#0072B2",       # RL (ours), blue
    "sft": "#009E73",      # SFT, bluish green
    "base": "#8a8984",     # Base, grey
    "gemini": "#D55E00",   # Gemini 3.1 Pro, vermillion
    "glm": "#CC79A7",      # GLM-5.3 Flash, reddish purple
    "gemini4": "#E69F00",  # Gemini 4 Argon, orange (sibling of Gemini 3.1's vermillion)
}

RC = {
    # Times, to match the ICLR body text; STIX for math in the same face.
    "font.family": "serif",
    "font.serif": ["Nimbus Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "lines.markersize": 5,
    "pdf.fonttype": 42,          # keep text as text in the PDF
    "ps.fonttype": 42,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
}

PNG_DPI = 400


@contextmanager
def rc(**overrides):
    """Apply the house rcParams for the duration of one figure."""
    with plt.rc_context({**RC, **overrides}):
        yield


def frame(ax, grid: str = "y") -> None:
    """Recessive frame: two spines, one grid direction, ticks in muted ink."""
    hide = ["top", "right"] + (["left"] if grid == "x" else [])
    for side in hide:
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        if ax.spines[side].get_visible():
            ax.spines[side].set_color(INK3)
    ax.tick_params(length=3, width=0.8)
    ax.grid(True, axis=grid, color=INK3, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, stem) -> list:
    """Write <stem>.png and <stem>.pdf with the house DPI."""
    from pathlib import Path
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    for p in paths:
        fig.savefig(p, dpi=PNG_DPI if p.suffix == ".png" else None)
    plt.close(fig)
    return paths
