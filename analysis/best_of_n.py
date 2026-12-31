"""Best-of-N at matched stability-evaluation budget: searching more or searching better?

For each prompt, draw k of its 8 episodes, keep the submission with the lowest
reward-MLIP (equflashv2) E_hull -- the same signal evaluate_structure returns --
and score it with the held-out consensus S.U.N. flags (orb-mpa AND esen) from
results/<run>/raw/<track>.json. Averaged over all k-subsets of each prompt.
Budget on the x-axis = k x the run's mean evaluate_structure calls per episode.

Caveat: the S.U.N. flags come from the full 800-episode batch, so uniqueness is
judged against all episodes, not only the selected ones.

    .venv/bin/python analysis/best_of_n.py --track mt_ood
"""

import argparse
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))
from tool_usage import measure  # noqa: E402

csv.field_size_limit(10**9)
RUNS = [("Base", "base-4b"), ("SFT", "sft-mt-r9"), ("RL", "rl-mt-r9-200"),
        ("Gemini 3.1 Pro", "teacher-gemini31"), ("GLM-5.3 Flash", "glm53-flash")]


def load(run, track):
    raw = json.loads((REPO / f"results/{run}/raw/{track}.json").read_text())
    judges = raw["consensus"]["judges"]
    flags = {key: [all(raw["judges"][j][key]["sun_flags"][i] == "1" for j in judges)
                   for i in range(raw["n"])] for key in ("stable", "metastable")}
    by_prompt = defaultdict(list)
    path = REPO / f"results/{run}/structures/{track}_relaxed_equflashv2.csv"
    if not path.exists():
        return None, raw["n"]
    for row in csv.DictReader(path.open()):
        i = int(row["rollout_index"])
        e = row["e_above_hull_ev_per_atom"]
        e = float(e) if e not in ("", "nan", "None") else np.inf
        by_prompt[row["example_id"]].append((e, flags["stable"][i], flags["metastable"][i]))
    return by_prompt, raw["n"]


def best_of_k(by_prompt, n_prompts, k, per_prompt=8):
    rates = {"stable": [], "metastable": []}
    for eps in by_prompt.values():
        # Episodes with no submitted structure count as misses.
        full = eps + [(np.inf, False, False)] * (per_prompt - len(eps))
        s = m = c = 0
        for sub in itertools.combinations(range(per_prompt), k):
            best = min((full[j] for j in sub), key=lambda t: t[0])
            s += best[1]; m += best[2]; c += 1
        rates["stable"].append(s / c); rates["metastable"].append(m / c)
    missing = n_prompts - len(by_prompt)  # prompts with no structure at all
    return {key: 100 * sum(v) / (len(v) + missing) for key, v in rates.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="mt_ood")
    a = ap.parse_args()
    out = {}
    for label, run in RUNS:
        by_prompt, n = load(run, a.track)
        if by_prompt is None:
            print(f"[skip] {run}: no equflashv2 structures"); continue
        use = measure(REPO / "runs" / "eval", run, a.track)
        evals = use["calls"]["evaluate_structure"] if use else float("nan")
        rows = []
        for k in range(1, 9):
            r = best_of_k(by_prompt, n // 8, k)
            rows.append({"k": k, "evals": round(k * evals, 2), **{x: round(y, 2) for x, y in r.items()}})
        out[label] = {"run": run, "evals_per_episode": evals, "curve": rows}
        print(f"{label:15s} evals/ep {evals:.2f}  " + "  ".join(
            f"k={r['k']}: {r['evals']:.1f}ev {r['stable']:.1f}/{r['metastable']:.1f}" for r in rows[:4]))
    dest = REPO / "report-results/analysis" / f"best_of_n_{a.track}.json"
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest)


if __name__ == "__main__":
    main()
