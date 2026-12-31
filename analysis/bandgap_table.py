"""Band-gap discoveries per 1,000 submissions (paper Table 2), with bootstrap SEs.

A rollout counts at threshold t if it is S.U.N. under both held-out judges
(orb-mpa and esen) and its gap exceeds t on both judges' relaxed geometries.
Gaps come from the agent's tool model (the MatterSim head stored in the raw
judge output) and, if analysis/megnet_bandgap.py has been run, from MEGNet.
SEs resample prompts (example_id) with replacement; S.U.N. flags stay those of
the full batch, since uniqueness is judged over all submissions.

  python analysis/bandgap_table.py results/rl-mt-r9-200 mt_bandgap
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

JUDGES = ("orb-mpa", "esen")
THRESHOLDS = (1.0, 2.0, 3.0)
N_BOOT = 2000

csv.field_size_limit(10**9)


def main(results_dir: str, task: str) -> None:
    root = Path(results_dir)
    raw = json.loads((root / "raw" / f"{task}.json").read_text())
    n = raw["n"]

    rows = list(csv.DictReader((root / "structures" / f"{task}_relaxed_{JUDGES[0]}.csv").open()))
    prompt = np.full(n, -1)
    for r in rows:
        prompt[int(r["rollout_index"])] = int(r["example_id"])
    # Rollouts with no structure still count in the denominator; give them their slot's prompt.
    per_prompt = n // len(set(prompt[prompt >= 0]))
    missing = prompt < 0
    prompt[missing] = np.arange(n)[missing] // per_prompt

    gaps = {"tool": {j: np.array([p if p is not None else np.nan for p in raw["judges"][j]["property"]["predictions"]], dtype=float) for j in JUDGES}}
    megnet_path = root / "megnet" / f"{task}_megnet.json"
    if megnet_path.exists():
        mg = json.loads(megnet_path.read_text())
        gaps["megnet"] = {}
        for j in JUDGES:
            a = np.full(n, np.nan)
            for idx, g in mg[j].items():
                if g is not None:
                    a[int(idx)] = g
            gaps["megnet"][j] = a

    prompts = np.unique(prompt)
    groups = [np.flatnonzero(prompt == p) for p in prompts]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(N_BOOT)]

    print(f"{task}: n={n}, prompts={len(prompts)}")
    in_range(root, task, raw, gaps, boot)
    for level in ("stable", "metastable"):
        sun = np.all([np.array([c == "1" for c in raw["judges"][j][level]["sun_flags"]]) for j in JUDGES], axis=0)
        for model, g in gaps.items():
            cells = []
            for t in THRESHOLDS:
                ok = sun & np.all([np.nan_to_num(g[j], nan=-1.0) > t for j in JUDGES], axis=0)
                per_1000 = 1000 * ok.sum() / n
                se = np.std([1000 * ok[b].sum() / len(b) for b in boot])
                cells.append(f">{t:g} eV {per_1000:5.1f} ± {se:4.1f}")
            print(f"  {level:10s} {model:6s}  " + "   ".join(cells))


def in_range(root: Path, task: str, raw: dict, gaps: dict, boot: list) -> None:
    """Share of submissions in the requested range under both judges, against MP-20.

    The MP-20 rate uses the same predictor on all of the MP-20 test split
    (metals included), averaged over the same mix of requested ranges. The
    DFT row reproduces what the paper reported against its non-metal pool.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from evals.judge import condition_of, in_condition, load_rows, row_info  # noqa: PLC0415

    run = raw.get("run") or root.name
    conds = [condition_of(row_info(r), "band_gap") for r in load_rows(Path("runs/eval") / run / task)]
    submitted = np.array([c is not None and all(raw["judges"][j]["property"]["predictions"][i] is not None for j in JUDGES) for i, c in enumerate(conds)])

    mp20 = {}
    for model in ("tool", "megnet"):
        path = Path("report-results/analysis") / f"mp20_test_bandgap_{model}.json"
        if path.exists():
            vals = np.array([v for v in json.loads(path.read_text()).values() if v[1] is not None], dtype=float)
            mp20.setdefault("dft", vals[:, 0])
            mp20[model] = vals[:, 1]

    print(f"  in requested range, both judges ({submitted.sum()} submissions)")
    for model, g in gaps.items():
        hit = np.array([s and all(in_condition(g[j][i], c[1], c[2]) for j in JUDGES) for i, (s, c) in enumerate(zip(submitted, conds))])
        rate = hit[submitted].mean()
        se = np.std([hit[b][submitted[b]].mean() for b in boot])
        line = f"    {model:6s} agent {100 * rate:4.1f} ± {100 * se:3.1f}%"
        for ref in (model, "dft"):
            if ref in mp20:
                base = np.mean([_share(mp20[ref], c[1], c[2]) for c, s in zip(conds, submitted) if s])
                line += f"   MP-20 test ({ref}) {100 * base:4.1f}%"
        print(line)


def _share(values: np.ndarray, lo: float, hi: float | None) -> float:
    return float(((values >= lo) & (values <= (np.inf if hi is None else hi))).mean())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
