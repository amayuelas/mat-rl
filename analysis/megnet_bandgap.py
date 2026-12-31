"""Re-score band-gap eval submissions with MEGNet, a predictor held out from training.

The agent's band-gap tool and the default grader are the same MatterSim head, so
band-gap results are not held out. This predicts the gap of every submitted
structure, as relaxed by each held-out judge, with matgl's pretrained
MEGNet-BandGap-mfi-MP-2019.4.1 at PBE fidelity (the predictor family PLaID++ used).

Runs inside the band-gap venv:
  CUDA_VISIBLE_DEVICES=7 .mlip-envs/bandgap/bin/python analysis/megnet_bandgap.py \
      results/rl-mt-r9-200 mt_bandgap

Writes <results_dir>/megnet/<task>_megnet.json:
  {judge: {rollout_index: gap_eV or null}}
"""

import csv
import json
import sys
import time
from pathlib import Path

import matgl
import torch
from pymatgen.core import Structure

JUDGES = ("orb-mpa", "esen")
FIDELITY_PBE = 0  # MEGNet-mfi state index for the PBE fidelity

csv.field_size_limit(10**9)


def main(results_dir: str, task: str) -> None:
    root = Path(results_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_default_device(device)
    model = matgl.load_model("MEGNet-BandGap-mfi-MP-2019.4.1")
    state = torch.tensor([FIDELITY_PBE])
    print(f"device={device}", flush=True)

    out: dict[str, dict[int, float | None]] = {}
    for judge in JUDGES:
        path = root / "structures" / f"{task}_relaxed_{judge}.csv"
        rows = list(csv.DictReader(path.open()))
        gaps: dict[int, float | None] = {}
        t0 = time.time()
        for i, row in enumerate(rows):
            idx = int(row["rollout_index"])
            try:
                s = Structure.from_dict(json.loads(row["structure"]))
                gaps[idx] = float(model.predict_structure(s, state_attr=state))
            except Exception as e:  # noqa: BLE001 — one bad cell must not kill the batch
                print(f"{judge} rollout {idx}: {str(e)[:200]}", file=sys.stderr)
                gaps[idx] = None
            if (i + 1) % 100 == 0:
                print(f"{judge} {i + 1}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
        out[judge] = gaps

    dest = root / "megnet" / f"{task}_megnet.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
