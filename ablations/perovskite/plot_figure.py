"""Main-text perovskite figure: (left) lead reference vs a lead-free match,
rendered with OVITO (appendix figure).

Runs in the plotting venv (OVITO wants a writable HOME on the share):
  .viz-venv/bin/python ablations/perovskite/plot_figure.py
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from pymatgen.core import Lattice, Structure

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_trajectory import _display_atoms  # noqa: E402

SRC = ROOT / "results/perovskite/full_success_structures.json"
OUT = Path(__file__).resolve().parent
REFS = {"CsPbI3": 1.500, "CsPbBr3": 2.156, "CsPbCl3": 2.282}
TOL = 0.2
ACCENT = "#1f77b4"
# A site muted violet, B site grey (Pb) / teal (Sn), halide orange (I) / red (Br).
COLORS = {"Cs": (0.62, 0.52, 0.78), "K": (0.62, 0.52, 0.78), "Pb": (0.40, 0.40, 0.45),
          "Sn": (0.30, 0.62, 0.62), "I": (0.93, 0.55, 0.20), "Br": (0.78, 0.25, 0.22)}


def tex(formula):
    return "$\\mathrm{" + re.sub(r"(\d+)", r"_{\1}", formula) + "}$"


def cubic(a, A, B, X):
    return Structure(Lattice.cubic(a), [A, B, X, X, X],
                     [[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])


def render(structure, b_site, path, size=700):
    """OVITO render with BX6 octahedra around the B-site cation."""
    from ovito.io.ase import ase_to_ovito
    from ovito.modifiers import CoordinationPolyhedraModifier, CreateBondsModifier, SelectTypeModifier
    from ovito.pipeline import Pipeline, StaticSource
    from ovito.vis import TachyonRenderer, Viewport

    data = ase_to_ovito(_display_atoms(structure))
    colors = {}
    for t in data.particles_.particle_types_.types:
        t.radius = 0.5 if t.name != b_site else 0.42
        t.color = COLORS.get(t.name, tuple(t.color))
        colors[t.name] = tuple(t.color)
    data.cell.vis.line_width = 0.05
    data.cell.vis.rendering_color = (0.35, 0.35, 0.35)
    a = structure.lattice.a
    pipe = Pipeline(source=StaticSource(data=data))
    pipe.modifiers.append(CreateBondsModifier(cutoff=a * 0.55))
    pipe.modifiers.append(SelectTypeModifier(property="Particle Type", types={b_site}))
    pipe.modifiers.append(CoordinationPolyhedraModifier())
    out = pipe.compute()
    out.particles.bonds.vis.enabled = False
    if "coord-polyhedra" in out.surfaces:
        out.surfaces["coord-polyhedra"].vis.surface_transparency = 0.45
        out.surfaces["coord-polyhedra"].vis.surface_color = colors[b_site]
    pipe.add_to_scene()
    try:
        vp = Viewport(type=Viewport.Type.Ortho, camera_dir=(1.0, 0.6, -0.45))
        vp.zoom_all(size=(size, size))
        vp.render_image(filename=str(path), size=(size, size), background=(1, 1, 1),
                        renderer=TachyonRenderer(ambient_occlusion=True, shadows=False, antialiasing=True))
    finally:
        pipe.remove_from_scene()
    return colors


rows = json.loads(SRC.read_text())
gaps = defaultdict(list)
for r in rows:
    gaps[(r["reference"], r["formula"])].append(r["band_gap"])

# Left: CsPbI3 reference (idealised cubic cell) and the agent's KSnBr3.
ksnbr3 = next(r for r in rows if r["formula"] == "KSnBr3")
panels = [
    (cubic(6.3, "Cs", "Pb", "I"), "Pb", f"{tex('CsPbI3')}\nlead reference\n1.50 eV"),
    (Structure.from_dict(ksnbr3["structure"]), "Sn",
     f"{tex('KSnBr3')}\nfound by the agent\n{median(gaps[('CsPbI3', 'KSnBr3')]):.2f} eV"),
]

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8})
fig = plt.figure(figsize=(4.2, 2.4))
gs = fig.add_gridspec(1, 2, wspace=0.1)
for k, (s, b, title) in enumerate(panels):
    ax = fig.add_subplot(gs[0, k])
    png = OUT / f"render_{s.composition.reduced_formula}.png"
    colors = render(s, b, png)
    ax.imshow(mpimg.imread(png))
    ax.set_axis_off()
    ax.set_title(title, fontsize=7.5, linespacing=1.3)
    syms = [sp.symbol for sp in s.species[:3]]
    for j, sym in enumerate(syms):
        ax.text(0.5 + (j - 1) * 0.24, -0.02, sym, transform=ax.transAxes, fontsize=7, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=colors[sym], edgecolor="none", alpha=0.9))

fig.savefig(OUT / "perovskite_structures.pdf", bbox_inches="tight")
fig.savefig(OUT / "perovskite_structures.png", dpi=250, bbox_inches="tight")
print("ok")
