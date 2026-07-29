#!/usr/bin/env python
"""Application eval: lead-free perovskite discovery (band-gap matched, no Pb).

Objective: candidates whose predicted band gap falls within ±tolerance
(default 0.2 eV) of a known Pb-containing perovskite's gap, while containing
no lead. Reports, per run and per reference target: reconstruction rate,
Pb-free rate (hard constraint), ABX3-stoichiometry rate, |ΔEg| stats, and the
success rates (gap hit; full success = Pb-free ∧ ABX3 ∧ gap hit). S.U.N. on
the same rollouts comes from scripts/sun_from_eval.py as usual.

Band gaps come from matgl's pretrained MEGNet-BandGap-mfi-MP-2019.4.1 (PBE
fidelity), which lives in its own venv (bash scripts/setup_band_gap_env.sh —
matgl pins its own torch; same isolation pattern as the MLIP backends). This
script shells out to that venv via its --worker mode. Reference targets are
scored by the SAME surrogate so systematic bias cancels in the difference —
never mix surrogate candidate gaps with DFT reference numbers.

Usage:
  # one-time: build the reference table (targets for the eval prompts)
  .venv/bin/python scripts/pb_free_perovskite_eval.py --build-refs

  # score eval runs (same st:/mt: specs as sun_from_eval)
  .venv/bin/python scripts/pb_free_perovskite_eval.py mt:runs/eval-X/mt_app

  # tolerance sweep is free — gaps are computed once
  .venv/bin/python scripts/pb_free_perovskite_eval.py --tolerance 0.5 mt:...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FIDELITY_PBE = 0  # MEGNet-mfi state index for the PBE fidelity


# ------------------------------------------------------------- worker ------
# Runs INSIDE the band-gap venv (matgl + pymatgen only; no matrl imports).


def worker_main(payload_path: str) -> None:
    import matgl  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from pymatgen.core import Structure  # noqa: PLC0415

    payload = json.loads(Path(payload_path).read_text())
    model = matgl.load_model(payload.get("model", "MEGNet-BandGap-mfi-MP-2019.4.1"))
    state = torch.tensor([int(payload.get("fidelity", FIDELITY_PBE))])
    gaps: list[float | None] = []
    for cif in payload["cifs"]:
        if not cif:
            gaps.append(None)
            continue
        try:
            s = Structure.from_str(cif, fmt="cif")
            gaps.append(float(model.predict_structure(s, state_attr=state)))
        except Exception as e:  # noqa: BLE001 — one bad cell must not kill the batch
            print(f"worker: prediction failed: {str(e)[:200]}", file=sys.stderr)
            gaps.append(None)
    print(json.dumps({"gaps": gaps}))


# ------------------------------------------------------------- driver ------


def bandgap_python() -> str:
    p = os.environ.get("MATRL_BANDGAP_PYTHON") or str(
        REPO_ROOT / ".mlip-envs" / "bandgap" / "bin" / "python"
    )
    if not os.access(p, os.X_OK):
        raise SystemExit(
            f"band-gap venv python not found: {p}\n"
            "build it once: bash scripts/setup_band_gap_env.sh "
            "(or set MATRL_BANDGAP_PYTHON)"
        )
    return p


def predict_gaps(cifs: list[str | None]) -> list[float | None]:
    """Score CIFs through the band-gap venv; returns aligned gaps (eV)."""
    if not cifs:
        return []
    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, dir=os.environ.get("TMPDIR")
    ) as f:
        json.dump({"cifs": cifs, "fidelity": FIDELITY_PBE}, f)
        payload = f.name
    try:
        out = subprocess.run(
            [bandgap_python(), os.path.abspath(__file__), "--worker", payload],
            capture_output=True, text=True, timeout=3600, check=True,
        )
        return json.loads(out.stdout.strip().splitlines()[-1])["gaps"]
    except subprocess.CalledProcessError as e:
        raise SystemExit(
            f"band-gap worker failed (exit {e.returncode}):\n{e.stderr[-2000:]}"
        ) from e
    finally:
        os.unlink(payload)


def build_refs(out_path: Path) -> None:
    """ReferenceDB structures -> surrogate gaps -> cached reference table."""
    import asyncio

    import matrl  # noqa: F401  (.env autoload)
    from matrl.data.applications import (
        PB_PEROVSKITE_REFERENCE_FORMULAS,
        PEROVSKITE_SPACEGROUP_PREFERENCE,
    )
    from matrl.evaluators.reference_db import build_ref_db

    async def _fetch():
        db = build_ref_db()
        picked = []
        for formula in PB_PEROVSKITE_REFERENCE_FORMULAS:
            rows = [r for r in await db.lookup(formula) if r.get("structure")]
            if not rows:
                print(f"[refs] {formula}: no reference structures found", file=sys.stderr)
                continue
            row = next(
                (r for spg in PEROVSKITE_SPACEGROUP_PREFERENCE
                 for r in rows if r.get("spacegroup_number") == spg),
                rows[0],
            )
            picked.append((formula, row))
        return picked

    picked = asyncio.run(_fetch())
    cifs = [row["structure"].to(fmt="cif") for _, row in picked]
    print(f"[refs] scoring {len(cifs)} reference structures with the surrogate ...")
    gaps = predict_gaps(cifs)
    refs = [
        {
            "formula": formula,
            "band_gap": round(gap, 3) if gap is not None else None,
            "mp_id": row.get("mp_id"),
            "spacegroup_number": row.get("spacegroup_number"),
            "gap_scale": "MEGNet-BandGap-mfi PBE (surrogate)",
        }
        for (formula, row), gap in zip(picked, gaps)
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"references": refs}, indent=2))
    print(json.dumps({"references": refs}, indent=2))
    print(f"[refs] wrote {out_path}")


def score_runs(specs: list[str], tolerance: float | None) -> None:
    import matrl  # noqa: F401
    from matrl.metrics.application import compute_application_metrics

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from sun_from_eval import reconstruct_mt, reconstruct_st  # noqa: PLC0415

    summary = {}
    for spec in specs:
        kind, run_dir = spec.split(":", 1)
        path = sorted(glob.glob(f"{run_dir}/evals/*/*/results.jsonl"))[-1]
        rows = [json.loads(line) for line in open(path)]
        if kind == "st":
            structs = [reconstruct_st(r.get("completion") or []) for r in rows]
        else:
            structs = [reconstruct_mt(r.get("completion") or []) for r in rows]
        infos = []
        for r in rows:
            info = r.get("info")
            if isinstance(info, str):
                try:
                    info = json.loads(info)
                except json.JSONDecodeError:
                    info = {}
            infos.append(info if isinstance(info, dict) else {})
        if tolerance is not None:
            for info in infos:
                info["band_gap_tolerance"] = tolerance

        cifs = []
        for s in structs:
            try:
                cifs.append(s.to(fmt="cif") if s is not None else None)
            except Exception:  # noqa: BLE001
                cifs.append(None)
        print(f"[{spec}] predicting band gaps for "
              f"{sum(1 for c in cifs if c)} structures ...")
        gaps = predict_gaps(cifs)

        m = compute_application_metrics(structs, infos, gaps).as_dict()
        name = run_dir.rstrip("/").split("runs/")[-1]
        summary[name] = m
        print(name, "->", json.dumps(m), flush=True)
    print("\n=== FINAL ===")
    print(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("specs", nargs="*", help="run specs like mt:runs/eval-X/mt_app")
    p.add_argument("--build-refs", action="store_true",
                   help="build + cache the reference band-gap table, then exit")
    p.add_argument("--refs-out", default=None,
                   help="reference table path (default: cache/applications/...)")
    p.add_argument("--tolerance", type=float, default=None,
                   help="override the per-row band-gap tolerance (eV)")
    p.add_argument("--worker", metavar="PAYLOAD_JSON",
                   help=argparse.SUPPRESS)  # internal: runs inside bandgap venv
    args = p.parse_args()

    if args.worker:
        worker_main(args.worker)
        return
    if args.build_refs:
        from matrl.data.applications import default_reference_table_path

        build_refs(Path(args.refs_out) if args.refs_out
                   else default_reference_table_path())
        return
    if not args.specs:
        p.error("give run specs (mt:runs/...) or --build-refs")
    score_runs(args.specs, args.tolerance)


if __name__ == "__main__":
    main()
