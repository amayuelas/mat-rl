#!/usr/bin/env python
"""Calibrate the rubric's two threshold constants by sampling MP-20.

For N random MP-20 structures (which are known to be on or near the
Materials Project convex hull), we run CHGNet and MACE single-point and
record:

  * CHGNet-predicted ``e_above_hull`` against the MP phase diagram —
    informs ``TAU_E_HULL`` (the stability_reward decay scale).
  * |CHGNet - MACE| formation-energy gap — informs
    ``DELTA_MACE_EV_PER_ATOM`` (the disagreement threshold that triggers
    the mace_consistency penalty).

Both constants live in ``matrl/rubrics/stability.py`` and are flagged
TODO("calibrate") in the source. This script produces the data needed
to set principled values.

Requires ``MP_API_KEY`` (e_above_hull uses MP phase diagrams). The
CHGNet/MACE wrappers run on the GPU pointed at by ``CUDA_VISIBLE_DEVICES``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import matrl  # noqa: F401 — loads .env
from datasets import load_dataset
from matrl.data.targets import row_to_structure
from matrl.evaluators.chgnet_wrapper import build_chgnet
from matrl.evaluators.mace_wrapper import build_mace


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    n = len(sorted_vals)
    idx = max(0, min(n - 1, int(round((p / 100) * (n - 1)))))
    return sorted_vals[idx]


async def main_async(args: argparse.Namespace) -> None:
    print(f"Loading {args.dataset} split={args.split} ...")
    ds = load_dataset(args.dataset, split=args.split, trust_remote_code=False)
    print(f"  total rows: {len(ds)}")

    rng = random.Random(args.seed)
    idxs = rng.sample(range(len(ds)), min(args.n, len(ds)))
    print(f"Sampling {len(idxs)} rows (seed={args.seed})")

    print("Loading CHGNet + MACE ...", flush=True)
    chgnet = build_chgnet()
    mace = build_mace()
    print("Models loaded.")

    rows: list[dict] = []
    n_struct_fail = 0
    n_chgnet_nan = 0
    n_mace_nan = 0
    t0 = time.time()

    for i, idx in enumerate(idxs):
        raw = ds[idx]
        try:
            s = row_to_structure(raw)
        except Exception:
            n_struct_fail += 1
            continue
        if len(s) > args.max_atoms:
            continue
        try:
            chg = await chgnet.score(s)
            mac = await mace.score(s)
        except Exception as e:
            print(f"  [{i}] {raw.get('material_id')}: scoring error {type(e).__name__}: {str(e)[:140]}")
            n_chgnet_nan += 1
            continue
        e_hull = chg.get("e_above_hull", float("nan"))
        chg_e = chg.get("formation_energy", float("nan"))
        mac_e = mac.get("formation_energy", float("nan"))
        chg_ok = e_hull == e_hull and chg_e == chg_e
        mac_ok = mac_e == mac_e
        if not chg_ok:
            n_chgnet_nan += 1
        if not mac_ok:
            n_mace_nan += 1
        if not (chg_ok and mac_ok):
            continue
        row = {
            "material_id": raw.get("material_id"),
            "formula": raw.get("pretty_formula"),
            "mp_e_above_hull": float(raw.get("e_above_hull") or float("nan")),
            "chgnet_e_above_hull": float(e_hull),
            "chgnet_formation_energy": float(chg_e),
            "mace_formation_energy": float(mac_e),
            "gap": abs(float(chg_e) - float(mac_e)),
            "n_sites": len(s),
        }
        rows.append(row)

        if (i + 1) % args.log_every == 0 or (i + 1) == len(idxs):
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (len(idxs) - (i + 1)) / rate if rate > 0 else 0
            print(
                f"  [{i + 1}/{len(idxs)}] ok={len(rows)} "
                f"struct_fail={n_struct_fail} chgnet_nan={n_chgnet_nan} mace_nan={n_mace_nan}  "
                f"rate={rate:.2f}/s eta={eta:.0f}s",
                flush=True,
            )

    if not rows:
        print("\nNo successful samples — bailing out.")
        return

    # Persist per-row stats
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    e_hulls = sorted(r["chgnet_e_above_hull"] for r in rows)
    gaps = sorted(r["gap"] for r in rows)
    mp_e_hulls = sorted(r["mp_e_above_hull"] for r in rows if r["mp_e_above_hull"] == r["mp_e_above_hull"])

    print()
    print("=" * 72)
    print(f"CALIBRATION SUMMARY  (n_ok={len(rows)})")
    print("=" * 72)
    print()
    print(f"MP-stored e_above_hull (eV/atom) — the ground-truth label:")
    for p in (10, 25, 50, 75, 90, 95, 99):
        print(f"  p{p:>2}: {percentile(mp_e_hulls, p):.4f}")
    print(f"  max: {mp_e_hulls[-1]:.4f}   mean: {sum(mp_e_hulls)/len(mp_e_hulls):.4f}")
    print()
    print(f"CHGNet-predicted e_above_hull (eV/atom):")
    for p in (10, 25, 50, 75, 90, 95, 99):
        print(f"  p{p:>2}: {percentile(e_hulls, p):.4f}")
    print(f"  max: {e_hulls[-1]:.4f}   mean: {sum(e_hulls)/len(e_hulls):.4f}")
    print()
    print(f"|CHGNet - MACE| formation-energy gap (eV/atom):")
    for p in (10, 25, 50, 75, 90, 95, 99):
        print(f"  p{p:>2}: {percentile(gaps, p):.4f}")
    print(f"  max: {gaps[-1]:.4f}   mean: {sum(gaps)/len(gaps):.4f}")

    # ------- Recommendations -------
    tau_current = 0.05
    delta_current = 0.10
    # TAU: want exp(-MP-baseline e_hull / TAU) to give meaningful reward
    # (~0.37) for MP-grade structures. Use p75 of CHGNet's prediction so 75%
    # of real MP-20 structures clear that bar.
    tau_suggested = max(0.05, percentile(e_hulls, 75))
    # DELTA: penalty should fire only when disagreement exceeds what MP-grade
    # structures themselves produce. Use p95 of MP-20 gap distribution as the
    # threshold (so the bottom 5% of agreement on real materials still passes).
    delta_suggested = max(0.05, percentile(gaps, 95))

    print()
    print("=" * 72)
    print("RECOMMENDATIONS")
    print("=" * 72)
    print()
    print(f"TAU_E_HULL  (current = {tau_current} eV/atom)")
    print(f"  At current TAU, exp(-1.0/{tau_current}) = {math.exp(-1.0/tau_current):.2e}")
    print(f"  -> any structure with e_hull > ~0.3 has effectively zero reward.")
    print(f"  Suggested: {tau_suggested:.4f} eV/atom  (p75 of CHGNet e_hull on MP-20)")
    print(f"  At suggested TAU, exp(-1.0/{tau_suggested:.4f}) = {math.exp(-1.0/tau_suggested):.2e}")
    print(f"  -> meaningful gradient for structures up to ~3x this TAU.")
    print()
    print(f"DELTA_MACE_EV_PER_ATOM  (current = {delta_current} eV/atom)")
    print(f"  Current penalty fires on {sum(1 for g in gaps if g > delta_current)}/{len(gaps)} "
          f"({100*sum(1 for g in gaps if g > delta_current)/len(gaps):.1f}%) of MP-20 structures already.")
    print(f"  Suggested: {delta_suggested:.4f} eV/atom  (p95 of MP-20 gap)")
    print(f"  At suggested DELTA, penalty fires on "
          f"{sum(1 for g in gaps if g > delta_suggested)}/{len(gaps)} "
          f"({100*sum(1 for g in gaps if g > delta_suggested)/len(gaps):.1f}%) of MP-20 structures.")

    print()
    print(f"Wrote per-row data to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="nimashoghi/mp20")
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--n", type=int, default=200, help="Sample size (default %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-atoms", type=int, default=20)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--output", default="runs/calibration/mp20_thresholds.jsonl")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
