#!/usr/bin/env python
"""Does the SHORT training-reward relax (20 steps / fmax 0.1) rank structures
the same way as the JUDGE protocol (200 / 0.02), under the same model?

The reward optimizes the short protocol; the metric is defined at the deep
one. If the two disagree on which structures are stable / better, the reward
is training against noise (variance -> diluted GRPO advantage) or worse, a
biased proxy (fast-relaxers systematically favored). If they agree, the r3
speed decision was free and the protocol stays.

Samples real policy structures from the r4 eval rollouts (both lineages: ST is
the hacked population, MT is what round 5 trains), relaxes each under BOTH
protocols via the same RemoteMLIPEvaluator the reward uses, and reports:
  - Spearman rank correlation of e_above_hull
  - stable@0.1 flag agreement + the disagreement matrix
  - who wins disagreements (does deep relax rescue or expose short-relax calls?)
"""
from __future__ import annotations

import argparse, asyncio, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sun_from_eval import reconstruct_mt, reconstruct_st  # noqa: E402


def sample_structures(run_dir: str, lineage: str, n: int, seed: int = 7):
    rows = []
    for f in Path(run_dir).rglob("results.jsonl"):
        rows.extend(json.loads(l) for l in open(f))
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows:
        comp = r.get("completion")
        if not comp:
            continue
        try:
            s = (reconstruct_mt(comp) if lineage == "mt" else reconstruct_st(comp))
        except Exception:
            continue
        if s is not None:
            out.append(s)
        if len(out) >= n:
            break
    return out


async def relax_all(structs, ev, steps, fmax):
    async def one(s):
        try:
            r = await ev.relax_score(s, steps=steps, fmax=fmax)
            return r.get("e_above_hull", float("nan"))
        except Exception:
            return float("nan")
    return await asyncio.gather(*(one(s) for s in structs))


def spearman(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x == x and y == y]
    n = len(pairs)
    if n < 3:
        return float("nan"), n
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk
    ra, rb = ranks([p[0] for p in pairs]), ranks([p[1] for p in pairs])
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return (num / den if den else float("nan")), n


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=150, help="structures per lineage")
    ap.add_argument("--url", default="http://127.0.0.1:8300")
    args = ap.parse_args()

    from matrl.evaluators.remote_mlip import RemoteMLIPEvaluator
    ev = RemoteMLIPEvaluator(
        score_url=f"{args.url}/score", relax_url=f"{args.url}/relax"
    )

    report = {}
    for lineage, run in (("st", "runs/eval-rl-st-full-800/st_id"),
                         ("mt", "runs/eval-rl-mt-full-800/mt_id")):
        structs = sample_structures(run, lineage, args.n)
        print(f"[{lineage}] {len(structs)} structures reconstructed", flush=True)
        short = await relax_all(structs, ev, 20, 0.1)
        print(f"[{lineage}] short protocol done", flush=True)
        deep = await relax_all(structs, ev, 200, 0.02)
        print(f"[{lineage}] deep protocol done", flush=True)

        rho, n_ok = spearman(short, deep)
        TH = 0.1
        both = sum(1 for a, b in zip(short, deep) if a == a and b == b)
        ss = sum(1 for a, b in zip(short, deep) if a == a and b == b and a <= TH and b <= TH)
        uu = sum(1 for a, b in zip(short, deep) if a == a and b == b and a > TH and b > TH)
        s_only = sum(1 for a, b in zip(short, deep) if a == a and b == b and a <= TH and b > TH)
        d_only = sum(1 for a, b in zip(short, deep) if a == a and b == b and a > TH and b <= TH)
        report[lineage] = {
            "n_scored": both, "spearman_rho": round(rho, 4),
            "stable_both": ss, "unstable_both": uu,
            "stable_short_only": s_only, "stable_deep_only": d_only,
            "flag_agreement": round((ss + uu) / both, 4) if both else None,
        }
        print(f"[{lineage}] rho={rho:.3f} agreement={(ss+uu)/both*100:.1f}% "
              f"short-only-stable={s_only} deep-only-stable={d_only}", flush=True)

    print("\n=== CALIBRATION ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
