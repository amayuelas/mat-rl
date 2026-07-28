"""Compare a modal_bench_mlips.py samples-CSV run against the CSV's eSEN reference.

Usage:
    uv run python scripts/compare_bench_to_reference.py \
        report-results/mlip_bench/bench_A100_<ts>.json

For each arm: per-structure relaxed e/atom vs reference (reference
relaxed_energy is TOTAL eV -> divided by n_atoms parsed from the cif),
mean absolute deviation, and success/error counts. Local + free.
"""

from __future__ import annotations

import json
import statistics
import sys

from pymatgen.core import Structure


def main(path: str) -> None:
    d = json.load(open(path))
    ref = d.get("reference") or {}
    if not ref:
        sys.exit("run has no reference (not a --samples-csv run)")

    # n_atoms per sample: parse the source CSV rows again via stored cifs?
    # The bench JSON doesn't store cifs; recover n_atoms from the samples csv.
    import csv
    import random

    csv.field_size_limit(10_000_000)
    rows = None
    if d.get("samples_csv"):
        with open(d["samples_csv"], newline="") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("cif") or "").strip()]

    natoms: dict[str, int] = {}
    for name in ref:
        i = int(name.removeprefix("row"))
        try:
            natoms[name] = len(Structure.from_str(rows[i]["cif"], fmt="cif"))
        except Exception:  # noqa: BLE001
            pass

    print(f"{'arm':8} {'n_ok':>5} {'n_err':>5} {'MAD vs eSEN (meV/atom)':>24} "
          f"{'median |d|':>11} {'worst':>8}")
    for arm, r in (d.get("results") or {}).items():
        if r.get("fatal"):
            print(f"{arm:8} FATAL")
            continue
        e = (r.get("relax") or {}).get("e_per_atom") or {}
        devs, n_err = [], 0
        for name, epa in e.items():
            if epa is None or name not in natoms:
                n_err += 1
                continue
            try:
                ref_total = float(ref[name]["ref_relaxed_energy"])
            except (TypeError, ValueError):
                continue
            devs.append(abs(epa - ref_total / natoms[name]) * 1000)
        if devs:
            print(f"{arm:8} {len(devs):5d} {n_err:5d} "
                  f"{statistics.mean(devs):24.1f} {statistics.median(devs):11.1f} "
                  f"{max(devs):8.1f}")
        else:
            print(f"{arm:8} {0:5d} {n_err:5d}  (no comparable rows)")


if __name__ == "__main__":
    main(sys.argv[1])
