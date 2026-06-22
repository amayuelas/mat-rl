"""Validate + time the relaxed+ensemble reward on real generated structures."""
import os, time, glob, json, asyncio
import matrl  # noqa (.env)
from scripts.sun_from_eval import reconstruct_mt
from matrl.evaluators.chgnet_wrapper import build_chgnet
from matrl.evaluators.mace_wrapper import build_mace
from matrl.rubrics.stability import stability_reward_relaxed_ensemble, RELAX_STEPS

N = int(os.environ.get("BENCH_N", "8"))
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
print(f"structures: {len(structs)}  relax_steps={RELAX_STEPS}")

chgnet = build_chgnet()
mace = build_mace()
states = [{"valid": True, "structure": s} for s in structs]

t0 = time.perf_counter()
rewards = asyncio.get_event_loop().run_until_complete(
    stability_reward_relaxed_ensemble(states, chgnet, mace))
dt = time.perf_counter() - t0

print(f"\nTOTAL {dt:.1f}s for {len(states)} rollouts -> {dt/len(states)*1000:.0f} ms/rollout\n")
for i, (st, rw) in enumerate(zip(states, rewards)):
    chg = st.get("chgnet", {}).get("e_above_hull")
    mc = st.get("mace_relaxed", {}).get("e_above_hull")
    eg = st.get("ensemble_gate")
    chgs = f"{chg:+.3f}" if isinstance(chg, float) else "  nan"
    mcs = f"{mc:+.3f}" if isinstance(mc, float) else "  nan"
    egs = f"{eg:.2f}" if isinstance(eg, float) else " nan"
    print(f"  [{i}] reward={rw:.3f}  chgnet_e_hull={chgs}  mace_e_hull={mcs}  ens_gate={egs}")
