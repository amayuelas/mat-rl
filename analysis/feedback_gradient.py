#!/usr/bin/env python
"""Does the agent act on tool feedback? One figure, one claim.

At every turn boundary where `evaluate_structure` came back, ask what the NEXT
turn does: submit, or keep working. Condition that on the best e_above_hull the
agent is holding. An agent that reads its tools cashes out when it has a stable
candidate and keeps revising when it does not; an agent that ignores them
submits at the same rate either way.

Three things make the measurement mean what it says:

  * The decision point is the TURN, not the tool call. The agent batches
    propose/evaluate inside a single turn, so "the action after an evaluation"
    is nearly always just the next call of the same batch -- measured that way
    every arm reads flat (~20% vs 22%), which is an artifact of batching, not a
    finding about feedback.
  * Only turns with evaluation budget LEFT count. `evaluations_remaining` comes
    back in the tool payload; a submit issued after the budget hit zero is
    forced, not chosen, and would inflate the unstable bucket.
  * Buckets are the rubric's own thresholds: 0.1 eV/atom is the S.U.N.
    metastable line (matrl/rubrics/stability.py), 0.03 the MP-20 median CHGNet
    e_above_hull from scripts/calibrate_rubric_thresholds.py.

Reads rollouts that already exist under runs/eval/. Nothing is regenerated.

    .venv/bin/python analysis/feedback_gradient.py --track mt_ood
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from figstyle import INK2, MODEL, ROW3, SERIES, SURFACE, frame, rc, save  # noqa: E402
# The ablation row is placed at a third of the text width, so its type and
# lines are set larger than the house default to read at that size.
ABLATION_TYPE = {"font.size": 11.5, "axes.labelsize": 11.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                 "legend.fontsize": 10, "lines.linewidth": 2.6, "axes.linewidth": 1.0, "lines.markersize": 7,
                 # Same canvas for all three panels: no tight crop, layout fitted inside it.
                 "savefig.bbox": "standard", "figure.constrained_layout.use": True}

GOOD, MID = 0.03, 0.1
BUCKETS = ("stable", "metastable", "unstable")
BUCKET_LAB = ("≤0.03", "0.03–0.1", ">0.1")
BLUE, ORANGE, AQUA, VIOLET = SERIES[0], SERIES[1], SERIES[2], SERIES[4]

# The training lineage, plus the teacher as a reference. Gemini is violet, not
# orange: orange is Base in the tool-usage panel that sits beside this one; `ref=True` draws dashed -- it is a different model family, not a step
# in our pipeline.
ARMS = (
    ("rl-mt-r9-200", "SFT+RL (ours)", MODEL["rl"], False),
    ("sft-mt-r9", "SFT", MODEL["sft"], False),
    ("teacher-gemini31", "Gemini 3.1 Pro", MODEL["gemini"], True),
)
BASE = "base-4b"


def _bucket(e: float) -> str:
    if e <= GOOD:
        return "stable"
    return "metastable" if e <= MID else "unstable"


def _calls(msg: dict) -> list[tuple]:
    out = []
    for tc in msg.get("tool_calls") or []:
        if isinstance(tc, str):
            try:
                tc = json.loads(tc)
            except ValueError:
                continue
        fn = tc.get("function") or tc
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        out.append((tc.get("id"), str(fn.get("name") or ""),
                    args if isinstance(args, dict) else {}))
    return out


def _content(msg: dict) -> dict:
    """Tool results are a python dict repr (vLLM) or JSON (API modes)."""
    c = msg.get("content")
    if isinstance(c, dict):
        return c
    if not isinstance(c, str):
        return {}
    for parse in (json.loads, ast.literal_eval):
        try:
            v = parse(c)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(v, dict):
            return v
    return {}


def _turns(rec: dict) -> list[tuple[list, dict]]:
    out: list[tuple[list, dict]] = []
    pend: tuple[list, dict] | None = None
    for m in rec.get("completion") or []:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            if pend is not None:
                out.append(pend)
            pend = (_calls(m), {})
        elif m.get("role") == "tool" and pend is not None:
            pend[1][m.get("tool_call_id")] = _content(m)
    if pend is not None:
        out.append(pend)
    return out


def measure(eval_root: Path, run: str, track: str) -> dict | None:
    files = list((eval_root / run / track).rglob("results.jsonl"))
    if len(files) != 1:
        return None
    tab = {b: {"submit": 0, "n": 0} for b in BUCKETS}
    n_ep = n_eval = 0
    for line in files[0].read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        n_ep += 1
        T = _turns(rec)
        best: float | None = None
        for t, (calls, res) in enumerate(T):
            saw = False
            remaining: list[float] = []
            for cid, name, _args in calls:
                if name != "evaluate_structure":
                    continue
                r = res.get(cid) or {}
                if r.get("evaluations_remaining") is not None:
                    remaining.append(float(r["evaluations_remaining"]))
                if r.get("e_above_hull") is not None:
                    saw = True
                    n_eval += 1
                    e = float(r["e_above_hull"])
                    best = e if best is None else min(best, e)
            if not saw or best is None or t + 1 >= len(T):
                continue
            if remaining and min(remaining) < 1:      # budget gone: forced
                continue
            b = _bucket(best)
            tab[b]["n"] += 1
            tab[b]["submit"] += any(nm == "submit" for _, nm, _ in T[t + 1][0])
    return {
        "run": run, "track": track, "episodes": n_ep,
        "evals_per_episode": n_eval / n_ep if n_ep else 0.0,
        "buckets": {b: {"n": v["n"],
                        "p_submit": (v["submit"] / v["n"]) if v["n"] else None}
                    for b, v in tab.items()},
    }


def plot(rows: dict[str, dict], base: dict | None, track: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=ROW3)
    frame(ax, grid="y")

    xs = [0, 1, 2]
    dy = {"rl-mt-r9-200": 0, "sft-mt-r9": 0, "teacher-gemini31": 13}
    top = 0.0
    for run, label, color, ref in ARMS:
        r = rows.get(run)
        if r is None:
            continue
        ys = [r["buckets"][b]["p_submit"] * 100 for b in BUCKETS]
        top = max(top, max(ys))
        ax.plot(xs, ys, color=color, lw=2.1,
                ls=(0, (5, 3)) if ref else "-", marker="o", ms=7,
                markeredgecolor=SURFACE, markeredgewidth=1.4, zorder=3,
                solid_capstyle="round",
                label=label)
        ax.annotate(f"{ys[0]:.0f}%", xy=(xs[0], ys[0]), xytext=(9, dy[run]),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=10.5, color=color, fontweight="bold")

    ax.set_xticks(xs)
    ax.set_xticklabels(BUCKET_LAB, color=INK2, linespacing=1.3)
    ax.set_xlim(-0.25, 2.45)
    ax.invert_xaxis()
    ax.set_ylim(0, top * 1.55)
    ax.set_xlabel(r"best $E_\mathrm{hull}$ held (eV/atom)", labelpad=4)
    ax.set_ylabel("next turn submits (%)")
    leg = ax.legend(loc="upper left", frameon=False, handlelength=1.6,
                    labelspacing=0.3, borderpad=0.0, handletextpad=0.5)
    for t in leg.get_texts():
        t.set_color(INK2)

    for path in save(fig, out):
        print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", type=Path, default=REPO / "runs" / "eval")
    ap.add_argument("--track", default="mt_ood")
    ap.add_argument("--out", type=Path,
                    default=REPO / "report-results" / "analysis" / "feedback_gradient")
    a = ap.parse_args()
    rows, base = {}, None
    for run, label, _c, _r in ARMS:
        m = measure(a.eval_root, run, a.track)
        if m is None:
            print(f"[skip] {run}/{a.track}: no single results.jsonl")
            continue
        rows[run] = m
        b = m["buckets"]
        print(f"{label:28s} {m['evals_per_episode']:.1f} eval/ep  " + "  ".join(
            f"{k}={b[k]['p_submit']:.0%} (n={b[k]['n']})" for k in BUCKETS))
    base = measure(a.eval_root, BASE, a.track)
    if base:
        print(f"{'base (untrained)':28s} {base['evals_per_episode']:.1f} eval/ep")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    (a.out.parent / f"{a.out.name}_{a.track}.json").write_text(
        json.dumps({"arms": rows, "base": base}, indent=2))
    with rc(**ABLATION_TYPE):
        plot(rows, base, a.track, a.out.parent / f"{a.out.name}_{a.track}")


if __name__ == "__main__":
    main()
