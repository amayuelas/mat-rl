"""Enrich MP-20 rows with reward-MLIP bulk-modulus targets.

PLaID++ enriches its training rows with matbench DFT K_VRH matched by
StructureMatcher. We go one step further on consistency: the target is the
REWARD ENGINE's own elastic fit (matrl/evaluators/elastic.py) on the source
structure, so the number in the prompt, the grader
(bulk_modulus_target_reward) and the in-rollout tool (calculate_bulk_modulus)
are all the same potential. A matbench DFT target graded by an MLIP fit would
mix scales (measured: MgO is 162 GPa on equflashv2 but 111 GPa on CHGNet — the
backend matters, which is why it is recorded per row).

Cost: ~0.4 s/structure against a warm equflashv2 server (13 strained
single-points, one batched /score round trip) — the full MP-20 train split is
an ~3 h job, the test split ~1 h, an eval-track pool minutes.

Usage (reward engine selected exactly like training — env vars decide):

    # remote (production-consistent): start the server first
    bash scripts/run_mlip_servers.sh --backends equflashv2 --gpus 7
    export MATRL_MLIP_SCORE_URL=http://127.0.0.1:8300/score
    export MATRL_MLIP_RELAX_URL=http://127.0.0.1:8300/relax
    export MATRL_MLIP_EXPECT_BACKEND=equflashv2

    .venv/bin/python scripts/enrich_bulk_modulus_targets.py --split test
    .venv/bin/python scripts/enrich_bulk_modulus_targets.py --split train

Output: data/property_targets/mp20_<split>_bulk.parquet with columns
(material_id, formula, bulk_modulus_gpa, mlip). Incremental + resumable:
already-enriched material_ids are skipped on re-run, so an interrupted pass
loses at most --flush-every rows of work.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "property_targets"


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=None,
                    help="stop after enriching this many NEW rows (default: all)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output parquet (default: data/property_targets/"
                         "mp20_<split>_bulk.parquet)")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="concurrent elastic fits (each is one batched "
                         "/score round trip on the reward server)")
    ap.add_argument("--shard", default=None, metavar="I/K",
                    help="process only dataset rows with index %% K == I "
                         "(e.g. 3/8). Use one shard per server/GPU with a "
                         "distinct --out, then merge the shard parquets.")
    ap.add_argument("--skip-parquet", type=Path, action="append", default=[],
                    help="treat material_ids in these parquets as already "
                         "done (without copying them into --out) — lets "
                         "shards skip work a previous single-process run "
                         "finished.")
    ap.add_argument("--flush-every", type=int, default=100,
                    help="write the parquet every N enriched rows")
    args = ap.parse_args()
    out = args.out or DEFAULT_OUT_DIR / f"mp20_{args.split}_bulk.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    from datasets import load_dataset

    from matrl.data.targets import DEFAULT_MP20_DATASET, row_to_structure
    from matrl.evaluators.elastic import MLIPBulkModulusEvaluator
    from matrl.evaluators.remote_mlip import build_reward_engine

    engine = build_reward_engine()
    if hasattr(engine, "check_backend"):
        engine.check_backend()
    evaluator = MLIPBulkModulusEvaluator(engine)
    print(f"[enrich] reward engine: {evaluator.backend}", flush=True)

    shard_i, shard_k = None, None
    if args.shard:
        shard_i, shard_k = (int(x) for x in args.shard.split("/"))
        if not (0 <= shard_i < shard_k):
            raise SystemExit(f"bad --shard {args.shard!r}")

    done: dict[str, dict] = {}
    if out.is_file():
        prev = pd.read_parquet(out)
        # Targets from a different backend are a different scale — refuse to
        # mix them in one file rather than silently averaging two potentials.
        other = set(prev["mlip"].unique()) - {evaluator.backend}
        if other:
            raise SystemExit(
                f"{out} already holds targets from {sorted(other)}; current "
                f"engine is {evaluator.backend}. Use a different --out or "
                "rebuild with a matching engine."
            )
        done = {str(r["material_id"]): dict(r) for _, r in prev.iterrows()}
        print(f"[enrich] resuming: {len(done)} rows already enriched", flush=True)
    skip_ids: set[str] = set()
    for skip_path in args.skip_parquet:
        if skip_path.is_file():
            skip_ids |= set(pd.read_parquet(skip_path)["material_id"].astype(str))
    if skip_ids:
        print(f"[enrich] skipping {len(skip_ids)} ids from --skip-parquet", flush=True)

    ds = load_dataset(DEFAULT_MP20_DATASET, split=args.split)
    sem = asyncio.Semaphore(args.concurrency)
    rows = list(done.values())
    n_new = n_err = 0
    t0 = time.time()

    def _flush() -> None:
        pd.DataFrame(rows).to_parquet(out, index=False)

    async def enrich_one(item: dict) -> dict | None:
        nonlocal n_err
        async with sem:
            try:
                structure = row_to_structure(item)
                if structure is None or len(structure) > 20:
                    return None
                result = await evaluator.score(structure)
                k = float(result["bulk_modulus_gpa"])
                # Same physical-sanity window PLaID uses for its high-bulk
                # tier (they cap at 725 GPa): a negative or absurd fit is a
                # degenerate geometry, not a target anyone should be prompted
                # with.
                if not math.isfinite(k) or k <= 0 or k > 725:
                    return None
                return {
                    "material_id": str(item.get("material_id") or ""),
                    "formula": structure.composition.reduced_formula,
                    "bulk_modulus_gpa": round(k, 2),
                    "mlip": result.get("mlip") or evaluator.backend,
                }
            except Exception as exc:  # noqa: BLE001 — one bad row must not kill a 3 h pass
                n_err += 1
                if n_err <= 10:
                    print(f"[enrich] row failed: {exc}", flush=True)
                return None

    pending: list[asyncio.Task] = []
    for row_index, item in enumerate(ds):
        if shard_k is not None and row_index % shard_k != shard_i:
            continue
        mid = str(item.get("material_id") or "")
        if not mid or mid in done or mid in skip_ids:
            continue
        if args.n is not None and n_new + len(pending) >= args.n:
            break
        pending.append(asyncio.create_task(enrich_one(item)))
        if len(pending) >= args.concurrency * 4:
            for task in pending:
                row = await task
                if row is not None:
                    rows.append(row)
                    done[row["material_id"]] = row
                    n_new += 1
                    if n_new % args.flush_every == 0:
                        _flush()
                        rate = n_new / max(1e-9, time.time() - t0)
                        print(f"[enrich] {n_new} new rows ({rate:.1f}/s)", flush=True)
            pending = []
    for task in pending:
        row = await task
        if row is not None:
            rows.append(row)
            done[row["material_id"]] = row
            n_new += 1

    _flush()
    if hasattr(engine, "aclose"):
        await engine.aclose()
    print(
        f"[enrich] done: +{n_new} rows ({n_err} errors) -> {out} "
        f"({len(rows)} total, backend {evaluator.backend}, "
        f"{time.time() - t0:.0f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
