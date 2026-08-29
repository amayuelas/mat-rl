#!/usr/bin/env python
"""Record where the band-gap GRADER agrees with MP's DFT gap.

The band-gap task takes its target from MP's PBE column but grades with the
fine-tuned head. Measured 2026-08-19 on 150 non-metallic MP-20 train rows: the
head reproduces the MP value within +-0.2 eV only 71% of the time (median
disagreement on the rest: 0.32 eV). So ~29% of band-gap prompts cannot be hit
even by proposing the exact structure the target came from — a hard ceiling of
0.71 on hit@tol that has nothing to do with the policy.

Two ways to fix it. Retargeting (target := the head's own prediction) makes
every prompt achievable but makes the target a surrogate's opinion rather than
a DFT value. FILTERING (keep MP's DFT target, but only prompt on structures
where the head agrees) keeps targets physically meaningful AND achievable, at
the cost of dropping ~29% of the candidate pool — which is affordable: ~27k
train rows x ~33% non-metallic x 71% agreeing ~= 6.3k usable prompts, far more
than a 10% training share needs. This script produces the table that filter
reads; build_mp20_dataset(band_gap_agreement_max_ev=...) applies it.

Usage (band-gap server must be serving):
    export MATRL_BAND_GAP_URL=http://127.0.0.1:8306/band_gap
    .venv/bin/python scripts/enrich_band_gap_agreement.py --split train --n 6000

Output: data/property_targets/mp20_<split>_bandgap.parquet
        (material_id, mp_band_gap, head_band_gap, abs_err)
"""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "property_targets"


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=None, help="max NEW rows to score")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--min-gap", type=float, default=0.0,
                    help="skip rows below this MP gap (metals are filtered by "
                         "band_gap_min_ev at prompt-build time anyway)")
    ap.add_argument("--concurrency", type=int, default=32,
                    help="concurrent scores; the client coalesces them into "
                         "batched requests, so this is the batch size")
    ap.add_argument("--flush-every", type=int, default=250)
    args = ap.parse_args()
    out = args.out or DEFAULT_OUT_DIR / f"mp20_{args.split}_bandgap.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    from datasets import load_dataset

    from matrl.data.targets import DEFAULT_MP20_DATASET, row_to_structure
    from matrl.evaluators.remote_band_gap import RemoteBandGapEvaluator

    ev = RemoteBandGapEvaluator()
    print(f"[bg-agree] grader: {ev.check_server()}", flush=True)

    done: dict[str, dict] = {}
    if out.is_file():
        prev = pd.read_parquet(out)
        done = {str(r["material_id"]): dict(r) for _, r in prev.iterrows()}
        print(f"[bg-agree] resuming: {len(done)} rows scored", flush=True)

    ds = load_dataset(DEFAULT_MP20_DATASET, split=args.split)
    sem = asyncio.Semaphore(args.concurrency)
    rows = list(done.values())
    n_new = n_err = 0
    t0 = time.time()

    async def score_one(item: dict) -> dict | None:
        nonlocal n_err
        async with sem:
            try:
                mp_gap = item.get("band_gap")
                if mp_gap is None:
                    return None
                mp_gap = float(mp_gap)
                if mp_gap != mp_gap or mp_gap < args.min_gap:
                    return None
                structure = row_to_structure(item)
                if structure is None or len(structure) > 20:
                    return None
                pred = float((await ev.score(structure))["band_gap_ev"])
            except Exception as exc:  # noqa: BLE001
                n_err += 1
                if n_err <= 5:
                    print(f"[bg-agree] row failed: {exc}", flush=True)
                return None
            return {
                "material_id": str(item.get("material_id") or ""),
                "mp_band_gap": round(mp_gap, 4),
                "head_band_gap": round(pred, 4),
                "abs_err": round(abs(pred - mp_gap), 4),
            }

    pending: list[asyncio.Task] = []

    async def drain() -> None:
        nonlocal n_new
        for task in pending:
            row = await task
            if row is None:
                continue
            rows.append(row)
            done[row["material_id"]] = row
            n_new += 1
            if n_new % args.flush_every == 0:
                pd.DataFrame(rows).to_parquet(out, index=False)
                print(f"[bg-agree] {n_new} new ({n_new/(time.time()-t0):.1f}/s)",
                      flush=True)
        pending.clear()

    for item in ds:
        mid = str(item.get("material_id") or "")
        if not mid or mid in done:
            continue
        if args.n is not None and n_new + len(pending) >= args.n:
            break
        pending.append(asyncio.create_task(score_one(item)))
        if len(pending) >= args.concurrency * 2:
            await drain()
    await drain()

    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    await ev.aclose()
    agree = (df.abs_err <= 0.2).mean() if len(df) else 0.0
    print(f"[bg-agree] done: {len(df)} rows ({n_err} errors), "
          f"{100*agree:.0f}% within +-0.2 eV -> {out} ({time.time()-t0:.0f}s)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
