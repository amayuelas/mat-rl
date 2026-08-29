#!/usr/bin/env python
"""Read a teacher-collection pilot and report the numbers that set the mix.

The collection mix oversamples property modes to offset the convert-time hit
gate (plans/property_conditioning_protocol.md). The oversample factor rests on
one unmeasured quantity: how often the teacher actually LANDS inside a
property target window. This reports it, plus everything else needed to decide
whether to launch the full run unchanged.

Usage:
  .venv/bin/python scripts/analyze_pilot.py runs/distill-mt-gemini31-r5-pilot
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

TARGET_SHARES = {  # the frozen RL mix we want the SURVIVING corpus to approximate
    "element_set": 0.50, "formula": 0.20, "unconditional": 0.10,
    "band_gap": 0.10, "bulk_modulus": 0.10,
}
PROPERTY_METRIC = {
    "band_gap": "band_gap_target_reward",
    "bulk_modulus": "bulk_modulus_target_reward",
}


def _info(rec: dict) -> dict:
    info = rec.get("info")
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except (TypeError, ValueError):
            return {}
    return info if isinstance(info, dict) else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--min-novelty", type=float, default=0.5)
    args = ap.parse_args()

    rows = [
        json.loads(line)
        for f in glob.glob(f"{args.run_dir}/evals/*/*/results.jsonl")
        for line in open(f)
        if line.strip()
    ]
    if not rows:
        print(f"no rollouts under {args.run_dir}")
        return 1

    collected: Counter = Counter()
    quality_ok: Counter = Counter()   # passes the composition-trace gates
    kept: Counter = Counter()         # + property hit gate  == becomes SFT data
    hits: Counter = Counter()
    scored: Counter = Counter()       # property rows whose metric exists
    err: defaultdict = defaultdict(Counter)
    tool_calls: Counter = Counter()
    reward_sum: defaultdict = defaultdict(float)

    for rec in rows:
        m = rec.get("metrics") or {}
        mode = _info(rec).get("target_type") or "?"
        collected[mode] += 1
        for tool in ("predict_band_gap", "calculate_bulk_modulus",
                     "evaluate_structure"):
            tool_calls[tool] += m.get(f"{tool}_calls", 0) or 0
        ok = (
            m.get("validity_reward") == 1.0
            and (m.get("stability_reward", 0.0) or 0.0) > 0
            and (m.get("novelty_reward", 0.0) or 0.0) >= args.min_novelty
            and m.get("submission_reward") == 1.0
        )
        if not ok:
            if m.get("validity_reward") != 1.0:
                err[mode]["validity"] += 1
            elif not (m.get("stability_reward", 0.0) or 0.0) > 0:
                err[mode]["stability"] += 1
            elif not (m.get("novelty_reward", 0.0) or 0.0) >= args.min_novelty:
                err[mode]["novelty"] += 1
            else:
                err[mode]["submit"] += 1
            continue
        quality_ok[mode] += 1
        metric = PROPERTY_METRIC.get(mode)
        if metric is None:
            kept[mode] += 1
            continue
        if metric not in m:
            err[mode]["metric_missing"] += 1
            continue
        scored[mode] += 1
        reward_sum[mode] += float(m[metric])
        if float(m[metric]) >= 1.0:
            hits[mode] += 1
            kept[mode] += 1

    total_kept = sum(kept.values())
    print(f"=== pilot: {len(rows)} rollouts, {total_kept} would become SFT rows "
          f"({100*total_kept/len(rows):.0f}%) ===\n")
    print(f"{'mode':<15}{'collected':>10}{'quality':>9}{'kept':>7}"
          f"{'yield':>8}{'share':>8}{'target':>8}")
    for mode in sorted(collected, key=lambda k: -collected[k]):
        y = kept[mode] / collected[mode] if collected[mode] else 0
        share = kept[mode] / total_kept if total_kept else 0
        tgt = TARGET_SHARES.get(mode)
        print(f"{mode:<15}{collected[mode]:>10}{quality_ok[mode]:>9}{kept[mode]:>7}"
              f"{100*y:>7.0f}%{100*share:>7.0f}%"
              f"{('%.0f%%' % (100*tgt)) if tgt else '-':>8}")

    print("\n--- property hit-rate (the number the oversample rests on) ---")
    for mode, metric in PROPERTY_METRIC.items():
        n = scored[mode]
        if not n:
            print(f"{mode:<15} no scored rollouts "
                  f"(missing metric: {err[mode]['metric_missing']}) — is the "
                  f"reward weight enabled in the collection args?")
            continue
        hr = hits[mode] / n
        print(f"{mode:<15} {hits[mode]}/{n} quality traces hit = {100*hr:.0f}%"
              f"   (mean partial credit {reward_sum[mode]/n:.2f})")
    # Collection shares go as target_share / yield, NORMALIZED across modes —
    # an un-normalized "collect X%" reads as impossible (four modes each
    # needing 60%) when the achievable answer is simply their ratio.
    print("\n--- collection mix implied by these yields ---")
    weights = {}
    for mode, tgt in TARGET_SHARES.items():
        y = kept[mode] / collected[mode] if collected.get(mode) else 0.0
        if y > 0:
            weights[mode] = tgt / y
    tot_w = sum(weights.values())
    if tot_w:
        for mode in TARGET_SHARES:
            w = weights.get(mode)
            if w is None:
                print(f"  {mode:<15} no yield measured")
                continue
            print(f"  {mode:<15} collect {100*w/tot_w:5.1f}%  "
                  f"(now {100*collected[mode]/len(rows):4.1f}%)  "
                  f"-> ~{100*TARGET_SHARES[mode]:.0f}% of the corpus")

    print("\n--- did the teacher USE the new tools? ---")
    for tool in ("predict_band_gap", "calculate_bulk_modulus", "evaluate_structure"):
        print(f"{tool:<24}{tool_calls[tool]:>6} calls "
              f"({tool_calls[tool]/len(rows):.2f}/rollout)")

    print("\n--- drop reasons by mode ---")
    for mode in sorted(err, key=lambda k: -sum(err[k].values())):
        if err[mode]:
            print(f"{mode:<15}{dict(err[mode])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
