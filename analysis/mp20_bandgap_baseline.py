"""Predict band gaps of MP-20 structures, for a base rate on the same predictor.

The in-range rate of the agent's submissions is measured with a predictor, so
the MP-20 rate it is compared against should use the same predictor, and all
of MP-20 (metals included), since the agent can submit metals too.

Tool model (MatterSim head), in the mattersim venv:
  CUDA_VISIBLE_DEVICES=7 .mlip-envs/mattersim/bin/python analysis/mp20_bandgap_baseline.py tool
MEGNet, in the band-gap venv:
  CUDA_VISIBLE_DEVICES=7 .mlip-envs/bandgap/bin/python analysis/mp20_bandgap_baseline.py megnet

Writes report-results/analysis/mp20_test_bandgap_<model>.json:
  {material_id: [dft_gap, predicted_gap or null]}
"""

import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data" / "mp20_canonical" / "test.csv"

csv.field_size_limit(10**9)


def tool_predictor():
    import torch

    spec = importlib.util.spec_from_file_location(
        "_matrl_mattersim_props", ROOT / "matrl" / "evaluators" / "mattersim_properties.py"
    )
    props = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(props)
    ev = props.BandGapEvaluator(ROOT / "weights" / "band_gap.pt", "cuda" if torch.cuda.is_available() else "cpu")
    return ev._calculate


def megnet_predictor():
    import matgl
    import torch

    torch.set_default_device("cuda" if torch.cuda.is_available() else "cpu")
    model = matgl.load_model("MEGNet-BandGap-mfi-MP-2019.4.1")
    state = torch.tensor([0])  # PBE fidelity
    return lambda s: float(model.predict_structure(s, state_attr=state))


def main(which: str) -> None:
    from pymatgen.core import Structure

    predict = {"tool": tool_predictor, "megnet": megnet_predictor}[which]()
    rows = list(csv.DictReader(SPLIT.open()))
    out: dict[str, list] = {}
    t0 = time.time()
    for i, r in enumerate(rows):
        try:
            gap = float(predict(Structure.from_str(r["cif"], fmt="cif")))
        except Exception as e:  # noqa: BLE001 — one bad cell must not kill the batch
            print(f"{r['material_id']}: {str(e)[:200]}", file=sys.stderr)
            gap = None
        out[r["material_id"]] = [float(r["band_gap"]), gap]
        if (i + 1) % 1000 == 0:
            print(f"{which} {i + 1}/{len(rows)} {time.time() - t0:.0f}s", flush=True)

    dest = ROOT / "report-results" / "analysis" / f"mp20_test_bandgap_{which}.json"
    dest.write_text(json.dumps(out))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main(sys.argv[1])
