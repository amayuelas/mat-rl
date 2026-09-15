#!/usr/bin/env python
"""Visualise how a multi-turn rollout edits its crystal over the episode.

Replays the tool transcript of a ``results.jsonl`` rollout (the same replay
``evals/reconstruct.py`` uses, but keeping every candidate at every turn) and
draws, per rollout, a two-row figure:

  top    - the episode timeline: one marker per candidate per turn, y = the
           in-episode ``e_above_hull`` returned by ``evaluate_structure``.
           Proposals that were never evaluated sit in a "proposed only" band,
           invalid ones (parse / charge-balance failure) in an "invalid" band.
           Substitutions are drawn as an edge from the pre- to post-edit
           energy of the same candidate; the submitted candidate is ringed.
  bottom - an OVITO ray-traced render (shaded atoms, bonds, cation
           coordination polyhedra, cell) of every scored state in episode
           order, so a substitution shows as before/after (capped, see
           --max-panels), with the submitted one outlined. The per-panel PNGs
           are kept next to the figure in rollN_renders/.

Also writes a cross-run summary: best-so-far e_above_hull vs turn, median and
IQR per run, so the "does the model make progress over turns" question has one
figure.

Energies are the in-episode MLIP numbers the agent saw, not the eval-judge
protocol numbers, so they are labelled as such.

Runs in the plotting venv (.viz-venv: pymatgen, ase, pyxtal, matplotlib,
ovito), not the eval venv; OVITO wants a writable HOME on the share:

  HOME=/share/edc/home/aamayuelasfernandez .viz-venv/bin/python scripts/plot_trajectory.py \
      --run rl-mt-r9-200 --track mt_id --rollout 508
  .viz-venv/bin/python scripts/plot_trajectory.py --summary rl-mt-r9-200

Outputs land in reports/figures/trajectories/.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load_wyckoff_parser():
    """Import matrl/wyckoff/parse.py by path: importing the ``matrl`` package
    pulls in the training stack (verifiers etc.), which the plotting venv
    (.viz-venv: pymatgen + ovito) deliberately does not carry."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_wyckoff_parse", os.path.join(ROOT, "matrl", "wyckoff", "parse.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.wyckoff_to_structure


wyckoff_to_structure = _load_wyckoff_parser()


def _tool_calls(msg: dict):
    """Same as evals.reconstruct._tool_calls (copied to avoid the matrl import)."""
    for tc in msg.get("tool_calls") or []:
        if isinstance(tc, str):
            tc = json.loads(tc)
        fn = tc.get("function") or tc
        name = fn.get("name") or tc.get("name")
        args = fn.get("arguments") or tc.get("arguments") or "{}"
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        yield name, args

OUT_DIR = os.path.join(ROOT, "reports", "figures", "trajectories")

# dataviz reference palette (light mode), fixed order, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
INK3 = "#8a8983"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"


# ----------------------------------------------------------------------------
# Replay
# ----------------------------------------------------------------------------


@dataclass
class Event:
    turn: int
    kind: str  # propose | substitute | novelty | evaluate | submit
    cid: str
    valid: bool | None = None
    e_hull: float | None = None
    detail: str = ""


@dataclass
class Candidate:
    cid: str
    turn_created: int
    structure: object | None  # pymatgen Structure at the latest edit
    history: list = field(default_factory=list)  # (turn, structure) after each edit
    valid: bool = False
    reason: str | None = None


@dataclass
class Trajectory:
    example_id: int
    formula: str
    elements: list[str]
    n_turns: int
    candidates: dict[str, Candidate]
    events: list[Event]
    submitted: str | None
    reward: float | None


_NUDGE_RE = re.compile(r"(?:\n\n|  )\[(?:\d+ of \d+ turns left|Submit now)")


def _parse_tool_payload(content: str):
    # the env appends a turn-pressure nudge ("[3 of 10 turns left] ...",
    # "[Submit now] ...") after the payload dict; separator varies by run.
    body = _NUDGE_RE.split(content, 1)[0].strip()
    for loader in (ast.literal_eval, json.loads):
        try:
            v = loader(body)
            if isinstance(v, dict):
                return v
        except (ValueError, SyntaxError, TypeError):
            continue
    return None


def replay(row: dict, build_structures: bool = True) -> Trajectory:
    """Replay a rollout, keeping every candidate's state after every edit.

    ``build_structures=False`` skips the Wyckoff parse (the slow part) and only
    tracks events and energies; enough for the summary curves.
    """
    completion = row["completion"]
    cands: dict[str, Candidate] = {}
    events: list[Event] = []
    order = 0
    turn = 0
    submitted = None
    pending: list[tuple[str, dict]] = []  # tool calls awaiting their result

    for msg in completion:
        role = msg.get("role")
        if role == "assistant":
            turn += 1
            pending = list(_tool_calls(msg))
            for name, args in pending:
                if name == "retrieve_materials":
                    events.append(Event(turn, "retrieve", "", detail=str(args.get("query", ""))))
                elif name == "propose_structure":
                    cid = f"c{order}"
                    order += 1
                    s = None
                    if build_structures:
                        try:
                            s = wyckoff_to_structure(str(args.get("wyckoff_text", "")).strip())
                        except Exception:
                            s = None
                    c = Candidate(cid, turn, s)
                    if s is not None:
                        c.history.append((turn, s))
                    cands[cid] = c
                elif name == "substitute_element":
                    cid = str(args.get("candidate_id"))
                    c = cands.get(cid)
                    if c is not None and c.structure is not None:
                        try:
                            s2 = c.structure.copy()
                            s2.replace(int(args["site_index"]), str(args["new_element"]))
                            c.structure = s2
                            c.history.append((turn, s2))
                        except Exception:
                            pass
                elif name == "submit":
                    cid = str(args.get("candidate_id"))
                    c = cands.get(cid)
                    if c is not None and (c.structure is not None or not build_structures):
                        submitted = cid
        elif role == "tool":
            # tool results arrive in call order; pop the matching pending call
            name, args = pending.pop(0) if pending else (None, {})
            payload = _parse_tool_payload(msg.get("content") or "")
            if payload is None:
                continue
            cid = str(payload.get("candidate_id") or args.get("candidate_id") or "")
            if name == "propose_structure":
                c = cands.get(cid)
                if c is not None:
                    c.valid = bool(payload.get("valid"))
                    c.reason = payload.get("reason")
                events.append(Event(turn, "propose", cid, valid=bool(payload.get("valid")),
                                    detail=str(payload.get("composition") or payload.get("reason") or "")))
            elif name == "substitute_element":
                c = cands.get(cid)
                if c is not None:
                    c.valid = bool(payload.get("valid"))
                events.append(Event(turn, "substitute", cid, valid=bool(payload.get("valid")),
                                    detail=f"site {args.get('site_index')} -> {args.get('new_element')}"))
            elif name == "check_novelty":
                events.append(Event(turn, "novelty", cid, valid=payload.get("novel"),
                                    detail=f"sim={payload.get('max_similarity_to_known')}"))
            elif name == "evaluate_structure":
                eh = payload.get("e_above_hull")
                ok = isinstance(eh, (int, float)) and math.isfinite(eh)
                if "error" in payload and not cid:
                    # error payloads carry no candidate_id; recover from the call args
                    cid = str(args.get("candidate_id"))
                events.append(Event(turn, "evaluate", cid, valid=ok,
                                    e_hull=float(eh) if ok else None,
                                    detail=str(payload.get("error") or "")))
            elif name == "submit":
                events.append(Event(turn, "submit", cid, valid=bool(payload.get("submitted"))))

    info = row.get("info") or {}
    return Trajectory(
        example_id=row.get("example_id"),
        formula=info.get("formula", ""),
        elements=info.get("elements", []),
        n_turns=turn,
        candidates=cands,
        events=events,
        submitted=submitted,
        reward=row.get("reward"),
    )


def best_so_far(traj: Trajectory) -> list[float]:
    """Per turn (1..n_turns): the lowest evaluated e_above_hull seen so far (nan before any)."""
    out = []
    best = math.nan
    by_turn: dict[int, list[float]] = {}
    for e in traj.events:
        if e.kind == "evaluate" and e.e_hull is not None:
            by_turn.setdefault(e.turn, []).append(e.e_hull)
    for t in range(1, traj.n_turns + 1):
        for v in by_turn.get(t, []):
            best = v if math.isnan(best) else min(best, v)
        out.append(best)
    return out


# ----------------------------------------------------------------------------
# IO
# ----------------------------------------------------------------------------


def results_path(run: str, track: str) -> str:
    pat = os.path.join(ROOT, "runs", "eval", run, track, "evals", "matrl-multiturn--eval-model", "*", "results.jsonl")
    fs = sorted(glob.glob(pat))
    if not fs:
        raise FileNotFoundError(pat)
    return fs[-1]


def load_rows(run: str, track: str, wanted: set[int] | None = None) -> dict[int, dict]:
    rows = {}
    with open(results_path(run, track)) as fh:
        for i, line in enumerate(fh):
            if wanted is not None and i not in wanted:
                continue
            rows[i] = json.loads(line)
    return rows


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _display_atoms(structure):
    """ASE Atoms for one cell: every site plus its periodic images on the
    cell faces, non-periodic — what the Materials Project viewer draws."""
    from ase import Atoms

    lat = structure.lattice
    eps = 0.02
    syms, pos = [], []
    for site in structure:
        f = np.mod(site.frac_coords, 1.0)
        f[np.abs(f - 1.0) < eps] = 0.0
        shifts = [[0.0, 1.0] if abs(fx) < eps else [0.0] for fx in f]
        for dx in shifts[0]:
            for dy in shifts[1]:
                for dz in shifts[2]:
                    syms.append(site.specie.symbol)
                    pos.append(lat.get_cartesian_coords(f + [dx, dy, dz]))
    return Atoms(symbols=syms, positions=pos, cell=lat.matrix, pbc=False)


def render_structure_png(structure, path: str, size: int = 700) -> dict[str, tuple]:
    """Ray-traced crystal render with OVITO (Tachyon, ambient occlusion):
    shaded atoms, bonds, translucent coordination polyhedra around the
    cation, cell outline. Returns {element: rgb} as drawn, for the legend."""
    from ovito.io.ase import ase_to_ovito
    from ovito.modifiers import CoordinationPolyhedraModifier, CreateBondsModifier, SelectTypeModifier
    from ovito.pipeline import Pipeline, StaticSource
    from ovito.vis import TachyonRenderer, Viewport

    data = ase_to_ovito(_display_atoms(structure))
    colors = {}
    for t in data.particles_.particle_types_.types:
        t.radius = 0.42
        colors[t.name] = tuple(t.color)
    data.cell.vis.line_width = 0.05
    data.cell.vis.rendering_color = (0.35, 0.35, 0.35)
    dmat = structure.distance_matrix
    dmin = float(dmat[dmat > 0.1].min()) if (dmat > 0.1).any() else 3.0
    en = {sp.symbol: sp.X for sp in structure.composition}
    cation = min(en, key=lambda s: (en[s] if en[s] == en[s] else 99))

    pipe = Pipeline(source=StaticSource(data=data))
    pipe.modifiers.append(CreateBondsModifier(cutoff=dmin * 1.25))
    pipe.modifiers.append(SelectTypeModifier(property="Particle Type", types={cation}))
    pipe.modifiers.append(CoordinationPolyhedraModifier())
    out = pipe.compute()
    out.particles.bonds.vis.width = 0.18
    if "coord-polyhedra" in out.surfaces:
        out.surfaces["coord-polyhedra"].vis.surface_transparency = 0.65
        out.surfaces["coord-polyhedra"].vis.surface_color = colors.get(cation, (0.7, 0.7, 0.7))
    pipe.add_to_scene()
    try:
        vp = Viewport(type=Viewport.Type.Ortho, camera_dir=(1.0, 0.6, -0.45))
        vp.zoom_all(size=(size, size))
        vp.render_image(filename=path, size=(size, size), background=(1, 1, 1),
                        renderer=TachyonRenderer(ambient_occlusion=True, shadows=False, antialiasing=True))
    finally:
        pipe.remove_from_scene()
    return colors


def _render_structure(ax, structure, title: str, highlight: bool, cache_dir: str, key: str):
    """Place an OVITO render in a 2D matplotlib axis with title and element pills."""
    import matplotlib.image as mpimg
    from ase.data import atomic_numbers

    png = os.path.join(cache_dir, f"{key}.png")
    colors = render_structure_png(structure, png)
    ax.imshow(mpimg.imread(png))
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=10, color=INK, pad=4, linespacing=1.3)
    symbols = sorted({sp.symbol for sp in structure.composition}, key=lambda s: atomic_numbers[s])
    n = len(symbols)
    for k, sym in enumerate(symbols):
        x = 0.5 + (k - (n - 1) / 2) * 0.24
        ax.text(x, -0.05, sym, transform=ax.transAxes, fontsize=9.5, color=INK, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=colors.get(sym, (0.7, 0.7, 0.7)),
                          edgecolor="none", alpha=0.9))
    if highlight:
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_edgecolor(SERIES[0])
            side.set_linewidth(1.8)


def plot_rollout(traj: Trajectory, run: str, track: str, idx: int, max_panels: int = 8, out_dir: str = OUT_DIR,
                 e_cap: float = 1.2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    evaluated = [e for e in traj.events if e.kind == "evaluate" and e.e_hull is not None]
    e_vals = [e.e_hull for e in evaluated]
    # colour by candidate id, fixed order of first evaluation; beyond 8 fold to grey
    palette: dict[str, str] = {}
    for e in evaluated:
        if e.cid not in palette:
            palette[e.cid] = SERIES[len(palette)] if len(palette) < len(SERIES) else INK3
    if traj.submitted and traj.submitted not in palette:
        palette[traj.submitted] = SERIES[len(palette)] if len(palette) < len(SERIES) else INK3

    # y-layout: energies on a linear axis, capped so one absurd candidate (tens
    # of eV/atom) doesn't flatten the rest; capped points are drawn at the cap
    # with their true value written next to them. Two shelf rows above for
    # candidates that never got an energy.
    ymax = min(max(e_vals), e_cap) if e_vals else 1.0
    ymin = min(0.0, min(e_vals)) if e_vals else 0.0
    span = max(ymax - ymin, 0.2)
    y_prop = ymax + 0.22 * span
    y_inval = ymax + 0.40 * span

    # which panels to render: one per scored state (candidate as it was when
    # evaluated), in episode order, so a substitution shows as before/after.
    # The submitted candidate is appended if it was edited after its last score.
    def state_at(cid: str, turn: int):
        hist = traj.candidates[cid].history
        past = [s for t, s in hist if t <= turn]
        return past[-1] if past else None

    panels: list[tuple[str, int, object, float | None]] = []  # (cid, turn, structure, e_hull)
    for e in evaluated:
        s = state_at(e.cid, e.turn)
        if s is not None:
            panels.append((e.cid, e.turn, s, e.e_hull))
    if traj.submitted:
        c = traj.candidates[traj.submitted]
        last_scored = max((t for cid, t, _, _ in panels if cid == traj.submitted), default=-1)
        if c.structure is not None and c.history and c.history[-1][0] > last_scored:
            panels.append((traj.submitted, c.history[-1][0], c.structure, None))
    if len(panels) > max_panels:
        sub = [p for p in panels if p[0] == traj.submitted]
        rest = [p for p in panels if p[0] != traj.submitted][: max_panels - len(sub)]
        panels = sorted(rest + sub, key=lambda p: p[1])
    n_panels = max(len(panels), 1)

    fig = plt.figure(figsize=(max(9.0, 2.2 * n_panels), 9.2), facecolor=SURFACE)
    gs = fig.add_gridspec(3, n_panels, height_ratios=[0.55, 1.05, 1.15], hspace=0.5, wspace=0.12,
                          left=0.09, right=0.98, top=0.90, bottom=0.04)
    ax_a = fig.add_subplot(gs[0, :])
    ax = fig.add_subplot(gs[1, :], sharex=ax_a)
    _style(ax)

    def formula_at(cid: str, turn: int) -> str:
        s = state_at(cid, turn)
        return s.composition.reduced_formula if s is not None else cid

    # ---- action strip: which tool the model called on each turn ---------------
    rows = [("retrieve", "retrieve"), ("propose", "propose"), ("novelty", "check novelty"),
            ("evaluate", "evaluate"), ("substitute", "substitute"), ("submit", "submit")]
    ax_a.set_facecolor(SURFACE)
    for side in ax_a.spines.values():
        side.set_visible(False)
    ax_a.tick_params(length=0, labelsize=8, colors=INK2, labelbottom=False)
    ax_a.set_yticks(range(len(rows)))
    ax_a.set_yticklabels([label for _, label in rows][::-1])
    ax_a.set_ylim(-0.6, len(rows) - 0.4)
    for r in range(len(rows)):
        ax_a.axhline(r, color=GRID, linewidth=0.8, zorder=0)
    for t in range(1, traj.n_turns + 1):
        for k, (kind, _) in enumerate(rows):
            y = len(rows) - 1 - k
            evs = [e for e in traj.events if e.kind == kind and e.turn == t]
            if not evs:
                continue
            ok = sum(1 for e in evs if e.valid is not False)
            bad = len(evs) - ok
            col = INK if kind == "submit" else INK2
            ax_a.plot(t, y, marker="o", ms=13 if len(evs) > 1 else 8, color=col, ls="none", zorder=3)
            if len(evs) > 1:
                ax_a.text(t, y, str(len(evs)), fontsize=7, color=SURFACE, ha="center", va="center", zorder=4,
                          weight="bold")
            if bad:
                ax_a.text(t + 0.16, y, f"✗{bad}", fontsize=7, color=INK3, ha="left", va="center")
    ax_a.text(0.0, 1.06, "tool calls per turn  (✗ = invalid / failed)", transform=ax_a.transAxes,
              fontsize=8, color=INK2, va="bottom")

    # ---- energy chart: only scored candidates -------------------------------
    ax.axhspan(0.0, 0.1, color=SERIES[0], alpha=0.06, zorder=0)
    ax.axhline(0.0, color=INK2, linewidth=0.9, zorder=1)
    ax.text(0.6, 0.05, "metastable band (< 0.1 eV/atom)", fontsize=7, color=INK3, va="center", ha="left")
    ax.text(0.6, -0.01 * span, "convex hull", fontsize=7, color=INK2, va="top", ha="left")

    by_cid: dict[str, list[tuple[int, float]]] = {}
    for e in evaluated:
        by_cid.setdefault(e.cid, []).append((e.turn, e.e_hull))
    # best-so-far step, the "progress" read of the episode
    bsf = best_so_far(traj)
    xs_b = [t for t, v in zip(range(1, traj.n_turns + 1), bsf) if v == v]
    ys_b = [min(v, e_cap) for v in bsf if v == v]
    if len(xs_b) > 1:
        ax.step(xs_b, ys_b, where="post", color=INK3, linewidth=1.0, linestyle=(0, (3, 2)), zorder=2)
        ax.text(xs_b[-1] + 0.45, ys_b[-1], "best\nso far", fontsize=7, color=INK3, va="bottom", ha="right",
                linespacing=1.0)

    # labels: within a turn, push each label up until it clears the one below it
    label_y: dict[tuple[str, int], float] = {}
    min_gap = 0.07 * span
    for t in sorted({t for pts in by_cid.values() for t, _ in pts}):
        here = sorted(((min(v, e_cap), cid) for cid, pts in by_cid.items() for tt, v in pts if tt == t))
        prev = -math.inf
        for v, cid in here:
            y = max(v + 0.012 * span, prev + min_gap)
            label_y[(cid, t)] = y
            prev = y

    for cid, pts in by_cid.items():
        col = palette[cid]
        for k, (t, v) in enumerate(pts):
            y = min(v, e_cap)
            if v > e_cap:
                ax.plot(t, y, marker="^", ms=9, mfc=col, mec=SURFACE, mew=1.5, ls="none", zorder=4)
                txt = f"{cid} · {formula_at(cid, t)}  ({v:+.1f})"
            else:
                ax.plot(t, y, marker="o", ms=9, mfc=col, mec=SURFACE, mew=1.5, ls="none", zorder=4)
                txt = f"{cid} · {formula_at(cid, t)}" if k == 0 or formula_at(cid, t) != formula_at(
                    cid, pts[k - 1][0]) else cid
            ax.annotate(txt, (t, label_y.get((cid, t), y)), xytext=(8, 0), textcoords="offset points",
                        fontsize=7.5, color=INK2, va="center", zorder=5)
        # a re-score of the same candidate follows an edit: draw the edit as an arrow
        for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
            edits = [e.detail for e in traj.events if e.kind == "substitute" and e.cid == cid and t0 < e.turn <= t1]
            ax.annotate("", (t1, min(v1, e_cap)), (t0, min(v0, e_cap)),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, linestyle="--", shrinkA=6, shrinkB=6),
                        zorder=3)
            if edits:
                ax.text((t0 + t1) / 2, (min(v0, e_cap) + min(v1, e_cap)) / 2 + 0.04 * span,
                        "substitute " + "; ".join(edits).replace("->", "→"), fontsize=7.5, color=col,
                        ha="center", va="bottom")

    if traj.submitted:
        sub_turn = next((e.turn for e in traj.events if e.kind == "submit"), traj.n_turns)
        pts = by_cid.get(traj.submitted)
        if pts:
            px, py = pts[-1][0], min(pts[-1][1], e_cap)
            ax.plot(px, py, marker="o", ms=17, mfc="none", mec=INK, mew=1.5, ls="none", zorder=5)
            ax.annotate(f"submitted at turn {sub_turn}", (px, py), xytext=(8, -14), textcoords="offset points",
                        fontsize=7.5, color=INK, va="top")
        else:
            ax.axvline(sub_turn, color=INK, linewidth=0.8, linestyle=":")
            ax.text(sub_turn, ymax, f" submitted {traj.submitted} (unscored)", fontsize=7.5, color=INK)

    ax.set_xlim(0.5, traj.n_turns + 0.5)
    ax.set_xticks(range(1, traj.n_turns + 1))
    ax.set_xlabel("turn", fontsize=8.5, color=INK2)
    ax.set_ylabel("energy above hull (eV/atom)\nin-episode MLIP", fontsize=8.5, color=INK2)
    ax.set_ylim(ymin - 0.08 * span, ymax + 0.25 * span)

    n_prop = sum(1 for e in traj.events if e.kind == "propose")
    n_eval = len(evaluated)
    n_sub = sum(1 for e in traj.events if e.kind == "substitute")
    fig.text(0.09, 0.965, f"{run} · {track} · rollout {idx} · target {traj.formula}",
             fontsize=11, color=INK, weight="semibold")
    fig.text(0.09, 0.94,
             f"{traj.n_turns} turns · {n_prop} proposals · {n_eval} evaluations · {n_sub} substitutions"
             f" · submitted {traj.submitted or 'nothing'} · reward {traj.reward:.2f}"
             if traj.reward is not None else "",
             fontsize=8.5, color=INK2)
    handles = [
        Line2D([], [], marker="o", ms=7, color=INK3, mfc=INK3, ls="none", label="scored candidate"),
        Line2D([], [], color=INK3, lw=1.4, ls="--", label="same candidate, re-scored after an edit"),
        Line2D([], [], color=INK3, lw=1.0, ls=(0, (3, 2)), label="best so far"),
        Line2D([], [], marker="o", ms=11, mfc="none", mec=INK, ls="none", label="submitted"),
    ]
    ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="upper right", ncol=4, labelcolor=INK2,
              bbox_to_anchor=(1.0, 1.12))

    # bottom row: renders, one per scored state (OVITO PNGs cached next to the figure)
    render_dir = os.path.join(out_dir, run, track, f"roll{idx}_renders")
    os.makedirs(render_dir, exist_ok=True)
    # the submitted candidate's final state is its last panel
    sub_panel = max((j for j, p in enumerate(panels) if p[0] == traj.submitted), default=None)
    for j, (cid, t, s, eh) in enumerate(panels):
        axp = fig.add_subplot(gs[2, j])
        try:
            sg = s.get_space_group_info()[0]
        except Exception:  # noqa: BLE001
            sg = "?"
        score = f"{eh:+.2f} eV/atom" if eh is not None else "unscored"
        title = f"{cid} · turn {t}\n{s.composition.reduced_formula} · {sg}\n{score}"
        try:
            _render_structure(axp, s, title, highlight=(j == sub_panel), cache_dir=render_dir, key=f"{cid}_t{t}")
        except Exception as exc:  # noqa: BLE001
            axp.set_axis_off()
            axp.text(0.5, 0.5, f"render failed\n{exc}", transform=axp.transAxes, ha="center", va="center",
                     fontsize=7, color=INK3)
        # colour swatch tying the panel to the timeline
        axp.text(0.04, 0.96, "■", transform=axp.transAxes, fontsize=10, color=palette.get(cid, INK3),
                 ha="center", va="center")
    if not panels:
        axp = fig.add_subplot(gs[2, :])
        axp.set_axis_off()
        axp.text(0.5, 0.5, "no candidate was evaluated or submitted", ha="center", va="center", color=INK3)

    os.makedirs(os.path.join(out_dir, run, track), exist_ok=True)
    out = os.path.join(out_dir, run, track, f"roll{idx}.png")
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_storyboard(traj: Trajectory, run: str, track: str, idx: int, out_dir: str = OUT_DIR,
                    max_per_col: int = 3):
    """Storyboard layout: one column per turn. The header says what the model
    did in that turn; a crystal is drawn in the turn it was created (proposed
    or produced by a substitution) with the score it received later. Turns
    that only retrieve, check novelty or score are narrow text-only columns.
    The submitted candidate is framed in blue and repeated large on the
    right; arrows join its successive versions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch

    evaluated = [e for e in traj.events if e.kind == "evaluate" and e.e_hull is not None]

    # score per structure version: (cid, version-turn) -> (e_hull, scored-at-turn), first score wins
    score_of: dict[tuple[str, int], tuple[float, int]] = {}
    for e in evaluated:
        hist = traj.candidates[e.cid].history
        vers = [t for t, _ in hist if t <= e.turn]
        if vers:
            score_of.setdefault((e.cid, vers[-1]), (e.e_hull, e.turn))

    # per turn: header lines and panels [cid, version, structure|None, note]
    headers: dict[int, list[str]] = {t: [] for t in range(1, traj.n_turns + 1)}
    panels: dict[int, list[list]] = {t: [] for t in range(1, traj.n_turns + 1)}
    by_turn: dict[tuple[int, str], list[Event]] = {}
    for e in traj.events:
        by_turn.setdefault((e.turn, e.kind), []).append(e)
    for t in range(1, traj.n_turns + 1):
        if (t, "retrieve") in by_turn:
            qs = [e.detail for e in by_turn[(t, "retrieve")] if e.detail]
            headers[t].append("looked up\nknown materials" + (f"\n({len(qs)} queries)" if len(qs) > 1 else ""))
        if (t, "propose") in by_turn:
            evs = by_turn[(t, "propose")]
            bad = sum(1 for e in evs if e.valid is False)
            headers[t].append(f"proposed {len(evs)}\ncandidate{'s' if len(evs) != 1 else ''}"
                              + (f"\n({bad} invalid)" if bad else ""))
            for e in evs:
                c = traj.candidates.get(e.cid)
                # the version created this turn, not the candidate's latest state
                s = next((st for tt, st in c.history if tt == t), None) if c is not None else None
                note = "" if e.valid else ("invalid: " + (e.detail or "").replace("parse error: ", ""))
                panels[t].append([e.cid, t, s, note])
        if (t, "novelty") in by_turn:
            ids = [e.cid for e in by_turn[(t, "novelty")]]
            headers[t].append("checked novelty:\n" + ", ".join(ids))
        if (t, "substitute") in by_turn:
            for e in by_turn[(t, "substitute")]:
                headers[t].append(f"substituted {e.cid}:\n" + e.detail.replace("->", "→"))
                c = traj.candidates.get(e.cid)
                s = next((st for tt, st in c.history if tt == t), None) if c is not None else None
                if s is not None and not any(p[0] == e.cid and p[1] == t for p in panels[t]):
                    panels[t].append([e.cid, t, s, "edited from " + e.cid])
        if (t, "evaluate") in by_turn:
            parts = []
            for e in by_turn[(t, "evaluate")]:
                parts.append(f"{e.cid} {e.e_hull:+.2f}" if e.e_hull is not None else f"{e.cid} failed")
            headers[t].append("scored (eV/atom):\n" + "\n".join(parts))
        if (t, "submit") in by_turn:
            for e in by_turn[(t, "submit")]:
                headers[t].append(f"submitted {e.cid}" if e.valid else f"submit {e.cid} rejected")
        # turns with no tool call are dropped from the figure
        if len(panels[t]) > max_per_col:
            keep = [p for p in panels[t] if p[2] is not None]
            keep.sort(key=lambda p: score_of.get((p[0], p[1]), (math.inf, 0))[0])
            dropped = len(panels[t]) - (max_per_col - 1)
            panels[t] = keep[: max_per_col - 1] + [[f"+{dropped} more", t, None, "not shown"]]

    sub = traj.submitted
    sub_turn = next((e.turn for e in traj.events if e.kind == "submit"), None)
    final = traj.candidates[sub].structure if sub and traj.candidates[sub].structure is not None else None
    n_rows = max(1, max(len(v) for v in panels.values()))
    turns = [t for t in range(1, traj.n_turns + 1) if headers[t]]
    widths = [1.0 if panels[t] else 0.7 for t in turns] + ([1.4] if final is not None else [])
    n_cols = len(widths)
    head_lines = max(len("\n".join(headers[t]).split("\n")) for t in turns)
    header_h = 0.7 + 0.22 * head_lines  # inches: turn label + header text
    fig_w = 2.7 * sum(widths) + 0.5
    fig_h = 2.9 * n_rows + header_h + 0.5
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=SURFACE)
    top = 1 - (0.2 + header_h) / fig_h
    gs = fig.add_gridspec(n_rows, n_cols, width_ratios=widths, hspace=0.45, wspace=0.15,
                          left=0.015, right=0.99, top=top, bottom=0.06)
    head_y = top + 0.15 / fig_h  # header text hangs down from head_y + 0.5/fig_h

    def col_center(j):
        b = gs[0, j].get_position(fig)
        return (b.x0 + b.x1) / 2

    render_dir = os.path.join(out_dir, run, track, f"roll{idx}_renders")
    os.makedirs(render_dir, exist_ok=True)
    axes: dict[tuple[str, int], object] = {}
    for j, t in enumerate(turns):
        cx = col_center(j)
        key_turn = (t, "substitute") in by_turn or (t, "submit") in by_turn
        fig.text(cx, top + (header_h - 0.05) / fig_h, f"turn {t}", fontsize=14, color=INK, ha="center", va="top",
                 weight="semibold")
        fig.text(cx, top + (header_h - 0.42) / fig_h, "\n".join(headers[t]), fontsize=10.5,
                 color=INK if key_turn else INK2,
                 ha="center", va="top", linespacing=1.35, weight="semibold" if key_turn else "normal",
                 wrap=True)
        # a thin column separator
        b = gs[0, j].get_position(fig)
        if j > 0:
            fig.add_artist(plt.Line2D([b.x0 - 0.5 * (b.x0 - gs[0, j - 1].get_position(fig).x1)] * 2,
                                      [0.05, top + header_h / fig_h], color=GRID, lw=0.8))
        for i, (cid, ver, s, note) in enumerate(panels[t]):
            axp = fig.add_subplot(gs[i, j])
            if s is None:
                axp.set_axis_off()
                axp.text(0.5, 0.55, cid, transform=axp.transAxes, ha="center", va="center", fontsize=11, color=INK2)
                axp.text(0.5, 0.4, note, transform=axp.transAxes, ha="center", va="top", fontsize=9, color=INK3,
                         wrap=True)
                continue
            axes[(cid, ver)] = axp
            try:
                sg = s.get_space_group_info()[0]
            except Exception:  # noqa: BLE001
                sg = "?"
            if (cid, ver) in score_of:
                eh, t_sc = score_of[(cid, ver)]
                score = f"{eh:+.2f} eV/atom (scored turn {t_sc})"
            elif note.startswith("invalid"):
                eh, score = None, note
            else:
                eh, score = None, "never scored"
            title = f"{cid} · {s.composition.reduced_formula} · {sg}\n{score}"
            try:
                _render_structure(axp, s, title, highlight=False, cache_dir=render_dir, key=f"{cid}_t{ver}")
            except Exception as exc:  # noqa: BLE001
                axp.set_axis_off()
                axp.text(0.5, 0.5, f"render failed\n{exc}", transform=axp.transAxes, ha="center", va="center",
                         fontsize=7, color=INK3)
            if eh is not None and eh < 0.1:
                axp.text(0.97, 0.97, "metastable", transform=axp.transAxes, fontsize=9, color=SERIES[2],
                         ha="right", va="top", weight="semibold")
            if cid == sub:
                for side in axp.spines.values():
                    side.set_visible(True)
                    side.set_edgecolor(SERIES[0])
                    side.set_linewidth(1.5)

    if final is not None:
        axr = fig.add_subplot(gs[: min(2, n_rows), n_cols - 1])
        fin_ver = traj.candidates[sub].history[-1][0]
        eh = score_of.get((sub, fin_ver), (None, None))[0]
        try:
            sg = final.get_space_group_info()[0]
        except Exception:  # noqa: BLE001
            sg = "?"
        score = f"{eh:+.2f} eV/atom" if eh is not None else "not scored"
        title = f"{sub} · {final.composition.reduced_formula} · {sg}\n{score}"
        _render_structure(axr, final, title, highlight=True, cache_dir=render_dir, key=f"{sub}_final")
        cx = col_center(n_cols - 1)
        fig.text(cx, top + (header_h - 0.05) / fig_h, "result", fontsize=14, color=INK, ha="center", va="top",
                 weight="semibold")
        fig.text(cx, top + (header_h - 0.42) / fig_h, f"submitted {sub} at turn {sub_turn}" if sub_turn else "submitted",
                 fontsize=10.5, color=INK, ha="center", va="top", weight="semibold")
        chain = sorted([k for k in axes if k[0] == sub], key=lambda k: k[1])
        for a, b in zip(chain, chain[1:]):
            con = ConnectionPatch(xyA=(1.0, 0.5), coordsA=axes[a].transAxes, xyB=(0.0, 0.5),
                                  coordsB=axes[b].transAxes, arrowstyle="-|>", color=SERIES[0], lw=1.8,
                                  shrinkA=4, shrinkB=4, zorder=10)
            fig.add_artist(con)

    # no title block: run / rollout / target go in the figure caption

    os.makedirs(os.path.join(out_dir, run, track), exist_ok=True)
    out = os.path.join(out_dir, run, track, f"roll{idx}.png")
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_summary(runs: list[str], track: str, out_dir: str = OUT_DIR, max_turns: int = 10):
    """Best-so-far e_above_hull vs turn, median + IQR per run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), facecolor=SURFACE)
    for a in (ax, ax2):
        _style(a)
    stats_rows = []
    for k, run in enumerate(runs):
        col = SERIES[k % len(SERIES)]
        rows = load_rows(run, track)
        curves = []
        first_eval_turn = []
        for r in rows.values():
            try:
                t = replay(r, build_structures=False)
            except Exception:
                continue
            b = best_so_far(t)
            b = (b + [b[-1] if b else math.nan] * max_turns)[:max_turns]
            curves.append(b)
            ft = next((e.turn for e in t.events if e.kind == "evaluate" and e.e_hull is not None), None)
            first_eval_turn.append(ft)
        arr = np.array(curves, dtype=float)
        x = np.arange(1, max_turns + 1)
        med = np.nanmedian(arr, axis=0)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        frac_eval = np.mean(~np.isnan(arr), axis=0)
        ax.fill_between(x, q1, q3, color=col, alpha=0.12, linewidth=0)
        ax.plot(x, med, color=col, linewidth=2, label=run)
        ax.annotate(run, (x[-1], med[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=col,
                    va="center")
        ax2.plot(x, frac_eval, color=col, linewidth=2, label=run)
        ax2.annotate(run, (x[-1], frac_eval[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5,
                     color=col, va="center")
        stats_rows.append((run, len(curves), float(med[-1]) if med.size else math.nan, float(frac_eval[-1])))
    ax.axhline(0.0, color=INK2, linewidth=0.8)
    ax.set_xlabel("turn", fontsize=8.5, color=INK2)
    ax.set_ylabel("best e_above_hull so far (eV/atom), in-episode MLIP", fontsize=8.5, color=INK2)
    ax.set_title("median · IQR band · rollouts with ≥1 evaluation by that turn", fontsize=8.5, color=INK2, loc="left")
    ax.set_xticks(range(1, max_turns + 1))
    ax2.set_xlabel("turn", fontsize=8.5, color=INK2)
    ax2.set_ylabel("fraction of rollouts with ≥1 evaluation", fontsize=8.5, color=INK2)
    ax2.set_ylim(0, 1.02)
    ax2.set_xticks(range(1, max_turns + 1))
    ax.legend(fontsize=7.5, frameon=False, labelcolor=INK2)
    fig.suptitle(f"Progress over turns · {track}", x=0.06, ha="left", fontsize=11, color=INK, weight="semibold")
    fig.tight_layout(rect=(0, 0, 0.97, 0.95))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"summary_{track}_best_ehull_vs_turn.png")
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    return out, stats_rows


# ----------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="eval run name under runs/eval/")
    ap.add_argument("--track", default="mt_id")
    ap.add_argument("--rollout", type=int, nargs="*", default=[], help="rollout line indices in results.jsonl")
    ap.add_argument("--max-panels", type=int, default=8)
    ap.add_argument("--layout", choices=["storyboard", "timeline"], default="storyboard",
                    help="storyboard: one column per turn with the crystals of that turn (default); "
                         "timeline: tool-call strip + energy chart + render row")
    ap.add_argument("--summary", nargs="*", metavar="RUN", help="runs for the best-so-far-vs-turn summary")
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    if args.run and args.rollout:
        rows = load_rows(args.run, args.track, set(args.rollout))
        for i in args.rollout:
            if i not in rows:
                print(f"rollout {i} not found", file=sys.stderr)
                continue
            if args.layout == "storyboard":
                out = plot_storyboard(replay(rows[i]), args.run, args.track, i, args.out_dir)
            else:
                out = plot_rollout(replay(rows[i]), args.run, args.track, i, args.max_panels, args.out_dir)
            print(out)
    if args.summary:
        out, stats = plot_summary(args.summary, args.track, args.out_dir)
        print(out)
        for run, n, med, fe in stats:
            print(f"  {run:16s} n={n:4d}  median best e_hull @last turn={med:.3f}  frac evaluated={fe:.2f}")
    if not (args.run and args.rollout) and not args.summary:
        ap.error("give --run/--rollout and/or --summary")


if __name__ == "__main__":
    main()
