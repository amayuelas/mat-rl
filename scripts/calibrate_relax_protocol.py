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
    ap.add_argument("--lineages", default="st,mt")
    args = ap.parse_args()

    from matrl.evaluators.remote_mlip import RemoteMLIPEvaluator
    ev = RemoteMLIPEvaluator(
        score_url=f"{args.url}/score", relax_url=f"{args.url}/relax"
    )

    # (label, steps, fmax). 500/0.02 is PLaID-exact — the gold standard; it
    # also tests whether the 200/0.02 judge protocol is itself converged.
    PROTOCOLS = [("20/0.1", 20, 0.1), ("200/0.02", 200, 0.02), ("500/0.02", 500, 0.02)]
    TH = 0.1
    report: dict = {}
    values: dict = {}
    LINEAGES = {"st": "runs/eval-rl-st-full-800/st_id",
                "mt": "runs/eval-rl-mt-full-800/mt_id"}
    # --lineages mt: the 500/0.02 pass on the ST population is effectively
    # unmeasurable — its hack structures poison equflashv2 every ~15min at
    # that depth, and each restart discards the in-flight batch (~3h without
    # completing 150 structures on 2026-08-11). MT is also the population
    # round 5 trains on.
    for lineage, run in ((l, LINEAGES[l]) for l in args.lineages.split(",")):
        structs = sample_structures(run, lineage, args.n)
        print(f"[{lineage}] {len(structs)} structures reconstructed", flush=True)
        e: dict[str, list[float]] = {}
        for label, steps, fmax in PROTOCOLS:
            e[label] = await relax_all(structs, ev, steps, fmax)
            print(f"[{lineage}] {label} done", flush=True)
        values[lineage] = e
        rep = {}
        for i in range(len(PROTOCOLS)):
            for j in range(i + 1, len(PROTOCOLS)):
                la, lb = PROTOCOLS[i][0], PROTOCOLS[j][0]
                a, b = e[la], e[lb]
                rho, _ = spearman(a, b)
                pairs = [(x, y) for x, y in zip(a, b) if x == x and y == y]
                n = len(pairs)
                ss = sum(1 for x, y in pairs if x <= TH and y <= TH)
                uu = sum(1 for x, y in pairs if x > TH and y > TH)
                ao = sum(1 for x, y in pairs if x <= TH and y > TH)
                bo = sum(1 for x, y in pairs if x > TH and y <= TH)
                rep[f"{la} vs {lb}"] = {
                    "n": n, "rho": round(rho, 4),
                    "agree": round((ss + uu) / n, 4) if n else None,
                    f"stable_only_{la}": ao, f"stable_only_{lb}": bo,
                }
                print(f"[{lineage}] {la} vs {lb}: rho={rho:.3f} "
                      f"agree={(ss+uu)/n*100:.1f}% only-{la}={ao} only-{lb}={bo}", flush=True)
        report[lineage] = rep

    Path("runs/calibrate_relax_values.json").write_text(json.dumps(values))
    print("\n=== CALIBRATION ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
