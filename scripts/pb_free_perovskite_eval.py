#!/usr/bin/env python
"""Application eval: Pb-free perovskite discovery, scored per the protocol.

Scores multi-turn rollouts of the ``pb_free_perovskite`` track against
docs/PB_FREE_PEROVSKITE_PROTOCOL.md. Everything is read from the saved
transcripts — the ``evaluate_structure`` and ``predict_band_gap`` results the
agent obtained in-episode — so the candidate gaps are on the same MatterSim
scale (weights/band_gap.pt) as the reference targets and nothing is
re-predicted. See matrl.metrics.application.replay_rollout for how a
submission and its evidence are recovered.

Usage:
  # score one or more runs (results.jsonl files, or dirs searched recursively)
  .venv/bin/python scripts/pb_free_perovskite_eval.py \\
      runs/smoke-pb-free-perovskite-strict --out runs/smoke-pb-free-perovskite-strict/app

  # rebuild the reference table from a running band-gap server
  MATRL_BAND_GAP_URL=http://127.0.0.1:8306/band_gap \\
      .venv/bin/python scripts/pb_free_perovskite_eval.py --build-refs

--out writes summary.json (the minimum report) and candidates.jsonl (one row
per rollout: formula, e_above_hull, similarity, predicted gap, target, abs
error, and why it failed).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def find_results(specs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for spec in specs:
        p = Path(spec)
        if p.is_file():
            paths.append(p)
        elif p.is_dir():
            found = sorted(p.rglob("results.jsonl"))
            if not found:
                raise SystemExit(f"no results.jsonl under {p}")
            paths.extend(found)
        else:
            raise SystemExit(f"not found: {p}")
    return paths


def _info(row: dict) -> dict:
    info = row.get("info")
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except json.JSONDecodeError:
            info = {}
    return info if isinstance(info, dict) else {}


def score(paths: list[Path], tolerance: float | None) -> tuple[dict, list[dict]]:
    from matrl.metrics.application import replay_rollout, summarize

    rows, completed = [], []
    for path in paths:
        for line in path.open():
            if not line.strip():
                continue
            r = json.loads(line)
            info = _info(r)
            if info.get("target_type") != "pb_free_perovskite":
                continue
            if tolerance is not None:
                info["band_gap_tolerance"] = tolerance
            out = replay_rollout(r.get("completion") or [], info)
            out["source"] = str(path)
            out["example_id"] = r.get("example_id")
            rows.append(out)
            completed.append(bool(r.get("is_completed", True)) and not r.get("error"))
    if not rows:
        raise SystemExit("no pb_free_perovskite rollouts found")
    return summarize(rows, completed), rows


def build_refs(out_path: Path) -> None:
    """ReferenceDB structures -> MatterSim gaps (via the band-gap server)."""
    import matrl  # noqa: F401  (.env autoload)
    from matrl.data.applications import (
        PB_PEROVSKITE_REFERENCE_FORMULAS,
        PEROVSKITE_SPACEGROUP_PREFERENCE,
    )
    from matrl.evaluators.reference_db import build_ref_db
    from matrl.evaluators.remote_band_gap import RemoteBandGapEvaluator

    async def _run():
        db = build_ref_db()
        evaluator = RemoteBandGapEvaluator()
        evaluator.check_server()
        refs = []
        for formula in PB_PEROVSKITE_REFERENCE_FORMULAS:
            rows = [r for r in await db.lookup(formula) if r.get("structure")]
            if not rows:
                print(f"[refs] {formula}: no reference structures", file=sys.stderr)
                continue
            row = next(
                (r for spg in PEROVSKITE_SPACEGROUP_PREFERENCE
                 for r in rows if r.get("spacegroup_number") == spg),
                rows[0],
            )
            gap = (await evaluator.score(row["structure"]))["band_gap_ev"]
            refs.append({
                "formula": formula,
                "band_gap": round(float(gap), 6),
                "mp_id": row.get("mp_id"),
                "spacegroup_number": row.get("spacegroup_number"),
                "gap_scale": "MatterSim fine-tuned head: weights/band_gap.pt",
            })
        return refs

    refs = asyncio.run(_run())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"references": refs}, indent=2) + "\n")
    print(json.dumps({"references": refs}, indent=2))
    print(f"[refs] wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("specs", nargs="*", help="results.jsonl files or run dirs")
    p.add_argument("--out", default=None,
                   help="dir for summary.json + candidates.jsonl")
    p.add_argument("--tolerance", type=float, default=None,
                   help="override the per-row band-gap tolerance (eV)")
    p.add_argument("--build-refs", action="store_true",
                   help="rebuild the reference table from the band-gap server")
    p.add_argument("--refs-out", default=None,
                   help="reference table path (default: cache/applications/...)")
    args = p.parse_args()

    if args.build_refs:
        from matrl.data.applications import default_reference_table_path

        build_refs(Path(args.refs_out) if args.refs_out
                   else default_reference_table_path())
        return
    if not args.specs:
        p.error("give results.jsonl files / run dirs, or --build-refs")

    summary, rows = score(find_results(args.specs), args.tolerance)
    print(json.dumps(summary, indent=2))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        with (out / "candidates.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {out}/summary.json and {out}/candidates.jsonl")


if __name__ == "__main__":
    main()
