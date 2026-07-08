"""Benchmark CHGNet vs MACE single-point + relaxation speed on real generated
structures, to size the relax-in-reward design. Run with CUDA_VISIBLE_DEVICES set."""
import os, time, glob, json, statistics, sys

import matrl  # noqa  (.env)
from scripts.sun_from_eval import reconstruct_mt

N = int(os.environ.get("BENCH_N", "12"))

# --- gather real generated structures (strict reconstruct, non-pathological) ---
rows = []
for f in glob.glob("runs/ctrl-mt-submit/sft270_rem_on/evals/*/*/results.jsonl"):
    rows += [json.loads(l) for l in open(f)]
structs = []
for r in rows:
    s = reconstruct_mt(r.get("completion") or [])
    if s is not None and len(s) <= 40 and s.volume / len(s) < 200:
        structs.append(s)
    if len(structs) >= N:
        break
print(f"structures: {len(structs)}  (sizes: {sorted(len(s) for s in structs)})")


def timeit(fn, items):
    ts = []
    for s in items:
        t0 = time.perf_counter()
        try:
            fn(s)
        except Exception as e:
            print("   err:", str(e)[:80])
        ts.append(time.perf_counter() - t0)
    return ts


def report(label, ts):
    print(f"{label:34} median={statistics.median(ts)*1000:8.1f} ms  "
          f"mean={statistics.mean(ts)*1000:8.1f} ms  (n={len(ts)})")


def bench_chgnet(device):
    os.environ["CHGNET_DEVICE"] = device
    from chgnet.model import StructOptimizer
    from chgnet.model.model import CHGNet
    model = CHGNet.load(use_device=device)
    opt = StructOptimizer(use_device=device)
    # warmup
    model.predict_structure(structs[0])
    report(f"CHGNet[{device}] single-point", timeit(lambda s: model.predict_structure(s), structs))
    for steps in (20, 50, 200):
        report(f"CHGNet[{device}] relax {steps:>3} steps",
               timeit(lambda s: opt.relax(s, fmax=0.1, steps=steps, verbose=False), structs))


def bench_mace(device, relax_steps=(50,)):
    os.environ["MACE_DEVICE"] = device
    from matrl.evaluators.mace_wrapper import build_mace
    from ase.optimize import FIRE
    from ase.filters import FrechetCellFilter
    from pymatgen.io.ase import AseAtomsAdaptor
    import asyncio
    mace = build_mace()
    calc = mace._calc
    ad = AseAtomsAdaptor()
    asyncio.get_event_loop().run_until_complete(mace.score(structs[0]))  # warmup
    report(f"MACE[{device}] single-point",
           timeit(lambda s: asyncio.get_event_loop().run_until_complete(mace.score(s)), structs))

    def mace_relax(s, steps):
        at = ad.get_atoms(s); at.calc = calc
        FIRE(FrechetCellFilter(at), logfile=None).run(fmax=0.1, steps=steps)
    for steps in relax_steps:
        report(f"MACE[{device}] relax {steps:>3} steps", timeit(lambda s: mace_relax(s, steps), structs))


which = sys.argv[1] if len(sys.argv) > 1 else "all"
if which in ("all", "chgnet-gpu"):
    bench_chgnet("cuda")
if which in ("all", "mace-gpu"):
    bench_mace("cuda", relax_steps=(50, 200))
if which in ("all", "chgnet-cpu"):
    bench_chgnet("cpu")
