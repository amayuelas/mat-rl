"""Eval-vs-steps convergence curves from the checkpoint sweep.

Reads runs/ckpt-sweep/{st,mt}_step*/evals/*/*/results.jsonl, computes
per-checkpoint means of the key rubric components, writes a markdown table
and a plot to report-results/plots/. Step 0 = the shared sft270 parent
(numbers from the main eval table, same condition/settings).
"""

from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report-results" / "plots"

# sft270 home-ID rows from eval_summary.csv (the step-0 point).
SFT0 = {
    "st": {"reward": 2.284, "stability": 0.130, "validity": 0.912, "novelty": 0.710, "uniq": 0.169},
    "mt": {"reward": 2.020, "stability": 0.106, "validity": 0.925, "novelty": 0.902, "uniq": 0.369},
}
KEYS = {"stability": "stability_reward", "validity": "validity_reward",
        "novelty": "novelty_reward", "uniq": "group_diversity_reward"}


def load(run: str) -> dict:
    p = sorted(glob.glob(f"{ROOT}/runs/ckpt-sweep/{run}/evals/*/*/results.jsonl"))[-1]
    rows = [json.loads(l) for l in open(p)]
    out = {"reward": statistics.mean(float(r["reward"]) for r in rows)}
    for k, mk in KEYS.items():
        out[k] = statistics.mean(float(r["metrics"].get(mk, 0.0)) for r in rows)
    return out


curves: dict[str, dict[int, dict]] = {"st": {0: SFT0["st"]}, "mt": {0: SFT0["mt"]}, "mtv5": {}}
for d in sorted(glob.glob(f"{ROOT}/runs/ckpt-sweep/*_step*")):
    name = Path(d).name
    method, step = name.split("_step")
    if not glob.glob(f"{d}/evals/*/*/results.jsonl"):
        continue
    curves.setdefault(method, {})[int(step)] = load(name)
# v5 is the continuation of mt from cumulative step 150; anchor its curve there.
if curves["mtv5"] and 150 in curves["mt"]:
    curves["mtv5"][150] = curves["mt"][150]

# markdown table
lines = ["| step | st reward | st stability | st validity | mt reward | mt stability | mt validity | mt uniq | v5 stability | v5 uniq |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
steps = sorted(set(curves["st"]) | set(curves["mt"]) | set(curves["mtv5"]))
for s in steps:
    a, b, c = curves["st"].get(s, {}), curves["mt"].get(s, {}), curves["mtv5"].get(s, {})
    f = lambda d, k: f"{d[k]:.3f}" if k in d else "—"
    lines.append(f"| {s} | {f(a,'reward')} | {f(a,'stability')} | {f(a,'validity')} | "
                 f"{f(b,'reward')} | {f(b,'stability')} | {f(b,'validity')} | {f(b,'uniq')} | "
                 f"{f(c,'stability')} | {f(c,'uniq')} |")
table = "\n".join(lines)
(OUT / "ckpt_sweep_table.md").write_text(table + "\n")
print(table)

# plot
SERIES = [("st", "tab:blue", "o-", "single-turn"),
          ("mt", "tab:red", "o-", "multi-turn v4"),
          ("mtv5", "tab:orange", "s--", "multi-turn v5 (anti-collapse)")]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for key, ax in zip(["stability", "reward", "uniq"], axes):
    for method, color, style, label in SERIES:
        if not curves.get(method):
            continue
        xs = sorted(curves[method])
        ys = [curves[method][x][key] for x in xs]
        ax.plot(xs, ys, style, color=color, label=label)
    ax.set_title(f"eval {key} (home ID condition)")
    ax.set_xlabel("RL step (cumulative)")
    ax.grid(alpha=0.3)
    ax.legend()
axes[0].axhspan(0, 0.01, alpha=0)  # keep ylim sane
fig.suptitle("Checkpoint sweep: eval metrics vs RL steps (n=20×4 per point)")
fig.tight_layout()
fig.savefig(OUT / "ckpt_sweep.png", dpi=150)
print("\nwrote ckpt_sweep.png")
