"""Stage 2 — judge generated structures with the MLIP fleet.

For every track: reconstruct each rollout's structure, relax it under the
protocol (same steps / fmax for every judge), score e_above_hull against the
frozen MP hull, and compute S.U.N. per judge at both stability thresholds.
Property tracks additionally get the property predicted on each judge's OWN
relaxed geometry, so "S.U.N. and in-condition" is one consistent verdict per
judge. Held-out judges are combined into a unanimous consensus; the training
reward is a reference column that never enters it.

Output: results/<name>/raw/<track>.json — one file per track holding every
judge's counts, per-structure flags, relax convergence and timing, and the
consensus. report.py reads those.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from evals import fleet as fleet_mod
from evals import reconstruct as recon
from evals.generate import read_manifest, results_files, run_dir
from evals.protocol import REPO, Protocol
from evals.tracks import Track, from_name

RESULTS_ROOT = REPO / "results"

# A pass whose relax requests mostly failed is a non-result, not a poor
# result: a failed relax scores as "not stable", so a server restart mid-pass
# silently turns discoveries into non-discoveries (2026-08-10: 674/738 relax
# failures reported 42 novel; the same rollouts re-judged gave 287).
MAX_FAILED_FRAC = 0.15
# Multi-turn: a strict pass measures submit-rate, not chemistry, when the
# agent rarely submits (Qwen3.5-4B base: 2 submits in 800 rollouts). Below
# this submit rate a last-proposed fallback pass is added for diagnosis.
FALLBACK_BELOW_SUBMIT_RATE = 0.5
# Concurrency cap for the per-structure property calls (each bulk call is a
# ~14-point batch on the judge's /score endpoint).
PROPERTY_CONCURRENCY = 16


def results_dir(name: str) -> Path:
    return RESULTS_ROOT / name


# ---------------------------------------------------------------------------
# rows / structures


def load_rows(track_dir: Path) -> list[dict]:
    files = results_files(track_dir)
    if len(files) != 1:
        raise SystemExit(
            f"{track_dir}: expected exactly 1 results.jsonl, found {len(files)} "
            "(orphan contamination or unfinished generation)"
        )
    with open(files[0]) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def row_info(row: dict) -> dict | None:
    info = row.get("info")
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except json.JSONDecodeError:
            return None
    return info if isinstance(info, dict) else None


def _structure_for(args: tuple[list, str, bool]):
    completion, lineage, submit_fallback = args
    s = recon.reconstruct(lineage, completion, submit_fallback=submit_fallback)
    return None if recon.pathological(s) else s


def structures_for(rows: list[dict], lineage: str, submit_fallback: bool) -> list:
    """Reconstruct one structure per rollout, in rollout order.

    Pure CPU (pymatgen from_spacegroup, ~2.3 s per MT rollout), so a
    10k-rollout track took ~7 h serially (2026-09-25) with the judge GPUs
    idle. Fanned over processes; pool.map preserves order.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(r.get("completion") or [], lineage, submit_fallback) for r in rows]
    workers = min(32, max(1, (os.cpu_count() or 1) // 2), len(jobs))
    if workers <= 1 or len(jobs) < 64:
        return [_structure_for(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        return list(pool.map(_structure_for, jobs, chunksize=16))


# ---------------------------------------------------------------------------
# judges


class Judge:
    """One MLIP backend (all its replicas) behind one verified evaluator."""

    def __init__(self, backend: str, servers: list[fleet_mod.Server], hull) -> None:
        from matrl.evaluators.remote_mlip import RemoteMLIPEvaluator

        self.backend = backend
        self.servers = servers
        self.ev = RemoteMLIPEvaluator(
            score_url=servers[0].score_url,
            relax_url=fleet_mod.relax_url_list(servers),
            hull_cache=hull,
            expect_backend=backend,
        )
        # Raises if the port serves a different model — a mislabeled judge
        # column is the one error a table cannot show.
        self.ev.check_backend()

    async def relax_all(self, structs: list, steps: int, fmax: float) -> list[dict | None]:
        async def one(s):
            if s is None:
                return None
            r = await self.ev.relax_score(s, steps=steps, fmax=fmax)
            if r.get("failure_kind") == "infrastructure":
                raise RuntimeError(
                    f"{self.backend}: infrastructure failure after retries: "
                    f"{r.get('error_code')}: {r.get('error', '')}"
                )
            eh = r.get("e_above_hull")
            return {
                "structure": r.get("relaxed_structure", s),
                "e_above_hull": None if eh is None or eh != eh else float(eh),
                "relax_info": r.get("relax_info") or {},
            }

        return await asyncio.gather(*(one(s) for s in structs))


# Judge-time client bounds. A batched judge (esen, equflashv2) relaxes a whole
# work list to 500 steps before answering, which can take well over the
# client's rollout-time defaults (30 min per future, 1 h per request); the
# 2026-09-10 mt_id pass died that way with the server still computing. Judging
# is offline, so wait as long as it takes. Work-list size is deliberately NOT
# overridden: the client's default is backend-aware (512 for autobatched
# backends, 32 otherwise) and a server rejects anything over its own limit.
JUDGE_CLIENT_ENV = {
    "MATRL_MLIP_FUTURE_TIMEOUT_S": "14400",
    "MATRL_MLIP_TIMEOUT_S": "14400",
}


def build_judges(
    protocol: Protocol, requested: list[str] | None, *, reference_only: bool = False,
) -> tuple[Judge, list[Judge]]:
    """(reference judge, held-out judges) from whatever fleet is up.

    ``reference_only`` scores with the training reward alone (no held-out
    judges, so no consensus) — the quick internal read for ablations, never a
    headline number."""
    import os

    from matrl.evaluators.mp_convex_hull import global_hull_cache

    for k, v in JUDGE_CLIENT_ENV.items():
        os.environ.setdefault(k, v)
    fleet = fleet_mod.discover()
    print("[judge] fleet:\n" + fleet_mod.describe(fleet), file=sys.stderr)
    if reference_only:
        heldout_names: list[str] = []
    else:
        heldout_names = list(requested) if requested else list(protocol.judges.heldout)
    for b in heldout_names:
        if b == protocol.judges.reference:
            raise SystemExit(f"{b} is the training reward; it is the reference column, not a held-out judge")
        if b not in protocol.judges.heldout + protocol.judges.optional:
            raise SystemExit(f"{b} is not a judge in the protocol (held-out {protocol.judges.heldout}, optional {protocol.judges.optional})")
    missing = fleet_mod.require(fleet, [protocol.judges.reference, *heldout_names], what="judges")
    if missing:
        raise SystemExit(
            f"judges not up: {missing} — bash scripts/run_mlip_servers.sh --backends {','.join(missing)}"
        )
    hull = global_hull_cache()
    ref = Judge(protocol.judges.reference, fleet[protocol.judges.reference], hull)
    heldout = [Judge(b, fleet[b], hull) for b in heldout_names]
    return ref, heldout


# ---------------------------------------------------------------------------
# S.U.N.


# Prototype (species-blind) novelty is a diagnostic that no table reports, and
# it is what made judging slow: fit_anonymous against every MP entry of the
# chemsys, with a 20 s timeout per candidate, ~150 candidates per judge at the
# metastable threshold -> ~1 h per judge per track. Off unless asked for.
PROTOTYPE_NOVELTY = os.environ.get("MATRL_JUDGE_PROTOTYPE_NOVELTY", "0") == "1"


def sun_flags(
    structs: list, e_hulls: list, train: list, threshold: float,
    structural_novelty: bool = PROTOTYPE_NOVELTY,
) -> list[dict]:
    from matrl.metrics.sun import StructureRecord, compute_sun_metrics

    records = [StructureRecord(structure=s, e_above_hull=e) for s, e in zip(structs, e_hulls)]
    m = compute_sun_metrics(
        records, train_structures=train, e_above_hull_threshold=threshold,
        structural_novelty=structural_novelty,
    )
    return m.per_structure


def sun_flags_parallel(
    jobs: dict[tuple[str, str], tuple[list, list, float]], train: list
) -> dict[tuple[str, str], list[dict]]:
    """Run sun_flags for every (judge, threshold) job in its own process.

    The matcher is pure CPU and serial per job; judges x thresholds are
    independent, so this is a clean fan-out. Processes, not threads: the
    prototype-novelty guard uses SIGALRM, which only works on a main thread.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    if len(jobs) <= 1:
        return {k: sun_flags(s, e, train, thr) for k, (s, e, thr) in jobs.items()}
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=ctx) as pool:
        futs = {k: pool.submit(sun_flags, s, e, train, thr) for k, (s, e, thr) in jobs.items()}
        return {k: f.result() for k, f in futs.items()}


def novelty_reference(structs: list) -> list:
    """MP entries for every chemical system in the batch (composition is
    invariant under relaxation, so one reference set serves every judge)."""
    from matrl.evaluators.reference_db import build_ref_db

    ref_db = build_ref_db()
    train: list = []
    seen: set = set()
    for s in structs:
        if s is None:
            continue
        key = tuple(sorted({str(el) for el in s.composition.elements}))
        if key in seen:
            continue
        seen.add(key)
        train.extend(r[1] for r in ref_db._fetch_chemsys(key))
    return train


# ---------------------------------------------------------------------------
# property scoring (bandgap / bulk tracks)


def condition_of(info: dict | None, prop: str) -> tuple[str, float, float | None] | None:
    """(label, lo, hi) the row was conditioned on, or None."""
    if not info or info.get("target_type") != prop:
        return None
    if prop == "band_gap":
        lo, hi = info.get("target_band_gap_min"), info.get("target_band_gap_max")
        if lo is None:
            return None
        return str(info.get("band_gap_bin") or f"[{lo},{hi})"), float(lo), (None if hi is None else float(hi))
    k = info.get("target_bulk_modulus_min_gpa")
    if k is None:
        return None
    return f"{float(k):.0f}", float(k), None


def in_condition(value: float | None, lo: float, hi: float | None) -> bool:
    if value is None or value != value:
        return False
    return lo <= value <= (float("inf") if hi is None else hi)


REWARD_METRIC = {"band_gap": "band_gap_target_reward", "bulk_modulus": "bulk_modulus_target_reward"}


def reward_hit(row: dict, prop: str) -> bool | None:
    """The rollout-time reward's own verdict (1.0 == inside the condition)."""
    metric = REWARD_METRIC[prop]
    v = row.get(metric)
    if v is None:
        v = (row.get("metrics") or {}).get(metric)
    if not isinstance(v, (int, float)):
        return None
    return float(v) >= 0.999


async def predict_property(
    prop: str, structs: list, judge: Judge, band_gap_url: str | None
) -> list[dict | None]:
    """Property of each (judge-relaxed) structure, or None on failure."""
    sem = asyncio.Semaphore(PROPERTY_CONCURRENCY)
    if prop == "band_gap":
        from matrl.evaluators.remote_band_gap import RemoteBandGapEvaluator

        if not band_gap_url:
            raise SystemExit("bandgap track but no band-gap server up")
        bg = RemoteBandGapEvaluator(band_gap_url)

        async def one(s):
            if s is None:
                return None
            async with sem:
                try:
                    return {"value": float((await bg.score(s))["band_gap_ev"])}
                except Exception as e:  # noqa: BLE001
                    return {"value": None, "error": str(e)[:200]}
    else:
        from matrl.evaluators.elastic import MLIPBulkModulusEvaluator

        bm = MLIPBulkModulusEvaluator(judge.ev)

        async def one(s):
            if s is None:
                return None
            async with sem:
                try:
                    r = await bm.score(s)
                    return {
                        "value": float(r["bulk_modulus_gpa"]),
                        "off_equilibrium": bool(r.get("off_equilibrium")),
                    }
                except Exception as e:  # noqa: BLE001
                    return {"value": None, "error": str(e)[:200]}

    return await asyncio.gather(*(one(s) for s in structs))


def property_summary(
    prop: str, rows: list[dict], preds: list[dict | None], flags: list[dict], protocol: Protocol
) -> dict[str, Any]:
    """Hit rates on the judge's geometry, gated by its S.U.N. verdict."""
    n_total = len(rows)
    per_cond: dict[str, dict[str, Any]] = {}
    n_cond = hits = stable_hits = sun_hits = 0
    base_sum = 0.0
    n_ref = ref_hits = 0
    # One char per rollout: '1' hit, '0' judged miss, '-' no structure / no
    # condition. Consensus across judges is computed from these.
    hit_flags = ["-"] * n_total
    for i, (row, pred, flag) in enumerate(zip(rows, preds, flags)):
        cond = condition_of(row_info(row), prop)
        if cond is None:
            continue
        label, lo, hi = cond
        c = per_cond.setdefault(label, {"n": 0, "judged": 0, "hits": 0, "stable_hits": 0, "sun_hits": 0, "reward_hits": 0, "reward_n": 0})
        c["n"] += 1
        rh = reward_hit(row, prop)
        if rh is not None:
            n_ref += 1
            c["reward_n"] += 1
            if rh:
                ref_hits += 1
                c["reward_hits"] += 1
        if pred is None:
            continue
        n_cond += 1
        c["judged"] += 1
        base = protocol.base_rate(prop, label)
        base_sum += base if base is not None else 0.0
        hit = in_condition(pred.get("value"), lo, hi) and not pred.get("off_equilibrium")
        hit_flags[i] = "1" if hit else "0"
        if hit:
            hits += 1
            c["hits"] += 1
            if flag.get("stable"):
                stable_hits += 1
                c["stable_hits"] += 1
            if flag.get("sun"):
                sun_hits += 1
                c["sun_hits"] += 1
    base_rate = base_sum / n_cond if n_cond else None
    hit_rate = hits / n_cond if n_cond else None
    return {
        "property": prop,
        "n_conditioned": n_cond,          # reconstructed rows with a condition
        "hits": hits,
        "hit_rate": None if hit_rate is None else round(hit_rate, 4),
        "base_rate": None if base_rate is None else round(base_rate, 4),
        "lift": (None if not base_rate or hit_rate is None else round(hit_rate / base_rate, 2)),
        "stable_hits": stable_hits,        # E_hull <= stable threshold AND hit
        "sun_hits": sun_hits,              # S.U.N. AND hit — the PLaID++ quantity
        "sun_hits_per_1000": round(1000.0 * sun_hits / n_total, 1) if n_total else None,
        "reward_hit_rate": round(ref_hits / n_ref, 4) if n_ref else None,  # rollout-time reward's view
        "per_condition": per_cond,
        "hit_flags": "".join(hit_flags),
    }


# ---------------------------------------------------------------------------
# convergence / timing


def relax_stats(results: list[dict | None], fmax: float) -> dict[str, Any]:
    n_relaxed = sum(1 for r in results if r and r["e_above_hull"] is not None)
    fm = [r["relax_info"].get("final_fmax") for r in results if r and r["e_above_hull"] is not None]
    fm = [f for f in fm if isinstance(f, (int, float))]
    ns = [r["relax_info"].get("nsteps") for r in results if r]
    ns = [int(n) for n in ns if isinstance(n, (int, float))]
    converged = sum(1 for f in fm if f <= fmax + 1e-9)
    return {
        "relaxed": n_relaxed,
        "with_final_fmax": len(fm),
        "converged": converged,
        "hit_step_cap": len(fm) - converged,
        "converged_frac": round(converged / len(fm), 4) if fm else None,
        "nsteps_p50": statistics.median(ns) if ns else None,
        "nsteps_max": max(ns) if ns else None,
    }


def failed_frac(timing: dict) -> float:
    relax = (timing.get("endpoints") or {}).get("relax") or {}
    req = relax.get("requests") or 0
    return (relax.get("failed_requests") or 0) / req if req else 0.0


# ---------------------------------------------------------------------------
# one pass over one track


def export_structures(
    export_dir: Path, track: Track, rows: list[dict], structs: list,
    judges: list, relaxed: list[list[dict | None]],
    flags: dict[tuple[str, str], list[dict]], fmax: float,
    limit: int | None = None,
) -> list[Path]:
    """Write a track's structures as CSVs an external benchmark can ingest.

      <track>_generated.csv        the structure each rollout produced, as emitted
      <track>_relaxed_<judge>.csv  the same structures after that judge's protocol relax

    The ``structure`` column is pymatgen Structure JSON — LeMat-GenBench's
    preferred input column, read by `run_benchmarks.py --csv`. Every other
    column is provenance. Only rollouts that produced a structure are written,
    in rollout order, duplicates kept: uniqueness is the benchmark's to judge.
    """
    import csv

    export_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def dump(path: Path, records: list[dict]) -> None:
        fields = list(records[0]) if records else ["structure"]
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(records)
        written.append(path)

    generated = [
        {
            "structure": json.dumps(s.as_dict()),
            "rollout_index": i,
            "example_id": row.get("example_id"),
            "formula": s.composition.reduced_formula,
            "n_sites": len(s),
        }
        for i, (row, s) in enumerate(zip(rows, structs))
        if s is not None
    ]
    # With `limit`, every file is also written to genbench_n<limit>/ cut to
    # exactly `limit` rows: the first rollouts that produced a structure, in
    # rollout order — no selection on quality, the identical rollout set in
    # every file. Benchmarks with a fixed sample size read that folder.
    sub = export_dir / f"genbench_n{limit}" if limit else None

    def dump_both(filename: str, records: list[dict]) -> None:
        dump(export_dir / filename, records)
        if sub is not None:
            sub.mkdir(parents=True, exist_ok=True)
            dump(sub / filename, records[:limit])

    if limit and len(generated) < limit:
        print(
            f"[export] WARNING {track.name}: {len(generated)} structures, fewer than "
            f"the requested {limit}; genbench_n{limit}/ holds all of them",
            file=sys.stderr,
        )
    dump_both(f"{track.name}_generated.csv", generated)

    for judge, results in zip(judges, relaxed):
        stable = flags[(judge.backend, "stable")]
        metastable = flags[(judge.backend, "metastable")]
        records = []
        for i, (s, r) in enumerate(zip(structs, results)):
            if s is None:
                continue
            r = r or {}
            rs = r.get("structure") or s
            ff = (r.get("relax_info") or {}).get("final_fmax")
            eh = r.get("e_above_hull")
            records.append({
                "structure": json.dumps(rs.as_dict()),
                "rollout_index": i,
                "example_id": rows[i].get("example_id"),
                "formula": rs.composition.reduced_formula,
                "n_sites": len(rs),
                # False: the judge could not relax/score it; `structure` is
                # then the unrelaxed input cell.
                "relax_ok": eh is not None,
                "e_above_hull_ev_per_atom": eh,
                "final_fmax": ff,
                "converged": ff is not None and ff <= fmax + 1e-9,
                "sun_stable": bool(stable[i].get("sun")),
                "sun_metastable": bool(metastable[i].get("sun")),
            })
        dump_both(f"{track.name}_relaxed_{judge.backend}.csv", records)
    return written


def write_export_readme(out: Path, manifest: dict, protocol: Protocol, judges: list[str], reference: str) -> None:
    d = out / "structures"
    if not d.is_dir():
        return
    files = "\n".join(f"- `{p.relative_to(d)}`" for p in sorted(d.rglob("*.csv")))
    subsets = sorted(p.name for p in d.glob("genbench_n*") if p.is_dir())
    subset_note = "".join(
        f"- `{s}/` — the same files cut to exactly {s.removeprefix('genbench_n')} structures: the first\n"
        f"  rollouts that produced a structure, in rollout order (no selection on quality;\n"
        f"  the identical rollout set in every file). **This is the benchmark submission.**\n"
        for s in subsets
    )
    submit_dir = f"{subsets[0]}/" if subsets else ""

    # Sampling shape is per track: a complement lane can take one track to a
    # larger n than the rest of the run, and one run-level number would then
    # mislabel every other track here.
    def _shape(entry: dict) -> tuple[int, int, int]:
        return (
            entry.get("n_prompts", manifest.get("n_prompts", protocol.sampling.n_prompts)),
            entry.get("rollouts_per_prompt",
                      manifest.get("rollouts_per_prompt", protocol.sampling.rollouts_per_prompt)),
            entry.get("row_offset", 0),
        )

    def _render(shape: tuple[int, int, int]) -> str:
        n, r, off = shape
        return f"{n} prompts × {r} rollouts" + (f", from eval row {off}" if off else "")

    entries = manifest.get("tracks") or {}
    shapes = {name: _shape(e) for name, e in entries.items()}
    if len(set(shapes.values())) == 1:
        sampling_line = f"{_render(next(iter(shapes.values())))} per track"
    elif not shapes:
        sampling_line = _render(_shape({}))
    else:
        sampling_line = " · ".join(f"`{k}` {_render(v)}" for k, v in sorted(shapes.items()))

    (d / "README.md").write_text(f"""# Exported structures — `{out.name}`

Model `{manifest.get('model')}` · run `runs/eval/{manifest.get('name')}` ·
{sampling_line} ·
protocol `{protocol.name}` ({protocol.digest}): relax {protocol.relax.steps} steps / fmax {protocol.relax.fmax}, {protocol.relax.optimizer}.

## Files

{files}

- `*_generated.csv` — each rollout's structure exactly as the model produced it
  (multi-turn: the explicitly submitted candidate). Rollouts without a structure
  and pathological cells are omitted; `rollout_index` keeps the original position.
- `*_relaxed_<judge>.csv` — the same structures after relaxation by `<judge>`
  under the protocol above. `relax_ok=False` rows could not be relaxed and carry
  the unrelaxed cell. `e_above_hull_ev_per_atom` is against the frozen MP-2023-02
  hull (MP2020 corrections); `sun_stable` / `sun_metastable` are our S.U.N.
  verdicts at E_hull <= {protocol.stability.stable} / < {protocol.stability.metastable}.
{subset_note}- The `structure` column is pymatgen Structure JSON. Duplicates are kept.

## LeMat-GenBench

GenBench evaluates structures as submitted (no re-relaxation) and asks for
structures relaxed by the generation pipeline. The pipeline's own MLIP is
`{reference}` (the training reward), so the primary submission is
`*_relaxed_{reference}.csv`. The held-out-judge relaxations ({', '.join(j for j in judges if j != reference)})
are sensitivity checks — note GenBench's own ensemble includes Orb-v3, so an
orb-relaxed set is not independent of it.

```
uv run scripts/run_benchmarks.py --csv {d}/{submit_dir}<track>_relaxed_{reference}.csv \\
    --config comprehensive_multi_mlip_hull --name {out.name}
```
""")


async def judge_track(
    track: Track, rows: list[dict], ref: Judge, heldout: list[Judge], protocol: Protocol,
    *, submit_fallback: bool, band_gap_url: str | None, log=print,
    export_dir: Path | None = None,
    export_n: int | None = None,
) -> dict[str, Any]:
    structs = structures_for(rows, track.lineage, submit_fallback)
    n = len(rows)
    n_recon = sum(1 for s in structs if s is not None)
    log(f"  reconstructed {n_recon}/{n}" + (" (submit fallback)" if submit_fallback else ""))
    if n and n_recon / n < 0.05:
        log(f"  WARNING reconstructed only {n_recon}/{n} — check submit-rate / replay before reading SUN")

    steps, fmax = protocol.relax.steps, protocol.relax.fmax
    train = await asyncio.to_thread(novelty_reference, structs)

    judges = [ref, *heldout]
    t0 = time.perf_counter()
    relaxed = await asyncio.gather(*(j.relax_all(structs, steps, fmax) for j in judges))
    log(f"  relaxed on {len(judges)} judges in {(time.perf_counter() - t0)/60:.1f} min")

    thresholds = {"stable": protocol.stability.stable, "metastable": protocol.stability.metastable}
    # S.U.N. matcher for every judge x threshold at once (separate processes).
    t0 = time.perf_counter()
    jobs = {
        (judge.backend, key): (
            [r["structure"] if r else None for r in results],
            [r["e_above_hull"] if r else None for r in results],
            thr,
        )
        for judge, results in zip(judges, relaxed)
        for key, thr in thresholds.items()
    }
    all_flags = await asyncio.to_thread(sun_flags_parallel, jobs, train)
    log(f"  S.U.N. matcher for {len(judges)} judges x {len(thresholds)} thresholds in {(time.perf_counter() - t0)/60:.1f} min")

    out_judges: dict[str, Any] = {}
    per_judge_flags: dict[str, dict[str, list[dict]]] = {}
    for judge, results in zip(judges, relaxed):
        j_structs = [r["structure"] if r else None for r in results]
        e_hulls = [r["e_above_hull"] if r else None for r in results]
        flags = {key: all_flags[(judge.backend, key)] for key in thresholds}
        per_judge_flags[judge.backend] = flags
        entry: dict[str, Any] = {
            "role": "reference" if judge is ref else "heldout",
            "n": n,
            "reconstructed": n_recon,
            "relax": relax_stats(results, fmax),
            "timing": judge.ev.timing_stats(),
        }
        for key, fl in flags.items():
            entry[key] = sun_entry(fl, j_structs, thresholds[key])
        ff = failed_frac(entry["timing"])
        if ff > MAX_FAILED_FRAC:
            entry["suppressed"] = f"{ff*100:.0f}% of relax requests failed — re-run this pass"
            log(f"  SUPPRESSED {judge.backend}: {entry['suppressed']}")
        if track.prop:
            preds = await predict_property(track.prop, j_structs, judge, band_gap_url)
            entry["property"] = property_summary(track.prop, rows, preds, flags["stable"], protocol)
            entry["property"]["predictions"] = [None if p is None else p.get("value") for p in preds]
        entry["e_above_hull"] = [None if e is None else round(e, 4) for e in e_hulls]
        out_judges[judge.backend] = entry
        log(f"  {judge.backend:<11} SUN {entry['stable']['SUN']:>4} (<=0)  {entry['metastable']['SUN']:>4} (<0.1)"
            f"  converged {entry['relax']['converged_frac']}"
            + (f"  hits {entry['property']['sun_hits']} SUN∧hit" if track.prop else ""))

    consensus = held_out_consensus(
        [j.backend for j in heldout], per_judge_flags, out_judges, thresholds, n, track.prop
    )

    if export_dir is not None and not submit_fallback:
        paths = await asyncio.to_thread(
            export_structures, export_dir, track, rows, structs, judges, relaxed, all_flags, fmax,
            export_n,
        )
        log(f"  exported {len(paths)} structure CSVs to {export_dir}")

    return {
        "track": track.name,
        "family": track.family,
        "lineage": track.lineage,
        "property": track.prop,
        "submit_fallback": submit_fallback,
        "n": n,
        "reconstructed": n_recon,
        "submit_rate": recon.submit_rate(rows) if track.is_multi_turn else None,
        "align_key": hashlib.sha1("|".join("" if s is None else s.composition.reduced_formula for s in structs).encode()).hexdigest()[:16],
        "judges": out_judges,
        "consensus": consensus,
        "judged_at": datetime.now().isoformat(timespec="seconds"),
        "uniqueness": UNIQUENESS,
    }


UNIQUENESS = "class-representative (sun.py 2026-09-24)"


def sun_entry(fl: list[dict], j_structs: list, threshold: float) -> dict[str, Any]:
    return {
        "threshold": threshold,
        "stable": sum(1 for f in fl if f["stable"]),
        "unique": sum(1 for f in fl if f["unique"]),
        "novel": sum(1 for f in fl if f["novel"]),
        "novel_prototype": sum(1 for f in fl if f.get("novel_prototype")),
        "SUN": sum(1 for f in fl if f["sun"]),
        "sun_flags": "".join("-" if s is None else ("1" if f["sun"] else "0") for s, f in zip(j_structs, fl)),
    }


def held_out_consensus(
    names: list[str], per_judge_flags: dict[str, dict[str, list[dict]]],
    out_judges: dict[str, Any], thresholds: dict[str, float], n: int, prop: str | None,
) -> dict[str, Any]:
    """Unanimous / majority / any over the held-out judges only. The
    reference never votes."""
    consensus: dict[str, Any] = {"judges": names, "n": n}
    for key in thresholds:
        if not names:
            # Reference-only pass: "unanimous over zero judges" would be
            # vacuously true for every rollout. There is no consensus.
            consensus[key] = None
            continue
        votes = [sum(bool(per_judge_flags[j][key][i]["sun"]) for j in names) for i in range(n)]
        need = len(names) // 2 + 1
        consensus[key] = {
            "SUN_unanimous": sum(1 for v in votes if v == len(names)),
            "SUN_majority": sum(1 for v in votes if v >= need),
            "SUN_any": sum(1 for v in votes if v > 0),
        }
    if prop and names:
        hit_votes = [
            sum(
                out_judges[j]["property"]["hit_flags"][i] == "1"
                and per_judge_flags[j]["stable"][i]["sun"]
                for j in names
            )
            for i in range(n)
        ]
        consensus["property"] = {
            "sun_hits_unanimous": sum(1 for v in hit_votes if v == len(names)),
            "sun_hits_any": sum(1 for v in hit_votes if v > 0),
            "sun_hits_unanimous_per_1000": round(1000.0 * sum(1 for v in hit_votes if v == len(names)) / n, 1) if n else None,
        }
    return consensus


# ---------------------------------------------------------------------------
# driver


async def judge_run(
    name: str, protocol: Protocol, *, tracks: list[str] | None = None,
    judges: list[str] | None = None, force: bool = False, allow_failed: bool = False, log=print,
    export_n: int | None = None, reference_only: bool = False,
) -> None:
    manifest = read_manifest(name)
    stamp = manifest.get("protocol") or {}
    if stamp.get("digest") and stamp["digest"] != protocol.digest:
        raise SystemExit(
            f"{name} was generated under protocol {stamp.get('name')}/{stamp.get('digest')} but "
            f"evals/protocol.toml is now {protocol.name}/{protocol.digest}. Judging under a different "
            "protocol than generation is allowed only deliberately: restore the file or re-generate."
        )
    available = manifest.get("tracks") or {}
    wanted = tracks or list(available)
    out = results_dir(name)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(protocol.stamp(), indent=2))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    ref, heldout = build_judges(protocol, judges, reference_only=reference_only)
    fleet = fleet_mod.discover()
    bg = fleet_mod.band_gap_server(fleet)
    band_gap_url = f"{bg.base_url}/band_gap" if bg else None
    log(f"[judge] reference={ref.backend} held-out={[j.backend for j in heldout]}"
        f"{' (REFERENCE ONLY — no consensus)' if reference_only else ''} "
        f"relax {protocol.relax.steps}/{protocol.relax.fmax} band-gap={'up' if bg else 'none'} "
        f"prototype-novelty={'on' if PROTOTYPE_NOVELTY else 'off'}")

    first = True
    for tname in wanted:
        entry = available.get(tname)
        if entry is None:
            log(f"  {tname}: not in this run — skipped")
            continue
        if entry.get("status") != "ok" and not allow_failed:
            log(f"  {tname}: generation FAILED ({'; '.join(entry.get('reasons') or [])}) — skipped (pass --allow-failed to judge anyway)")
            continue
        track = from_name(tname, protocol)
        if track.needs_band_gap_server and not band_gap_url:
            raise SystemExit(f"{tname} needs the band-gap server for judging — bash scripts/run_mlip_servers.sh --backends bandgap")
        target = out / "raw" / f"{tname}.json"
        if target.is_file() and not force:
            log(f"  {tname}: already judged ({target.name}); --force to redo")
            continue
        rows = load_rows(run_dir(name) / tname)
        if not first:
            # Fresh evaluators per track so each track's timing (and the
            # failed-request fraction that gates suppression) is its own.
            ref, heldout = build_judges(protocol, judges, reference_only=reference_only)
        first = False
        log(f"=== {tname}: {len(rows)} rollouts ===")
        result = await judge_track(
            track, rows, ref, heldout, protocol, submit_fallback=False,
            band_gap_url=band_gap_url, log=log, export_dir=out / "structures",
            export_n=export_n,
        )
        target.write_text(json.dumps(result, indent=1))
        log(f"  wrote {target.relative_to(REPO)}")

        sr = result.get("submit_rate")
        if reference_only and track.is_multi_turn and sr is not None and sr < FALLBACK_BELOW_SUBMIT_RATE:
            # Reference-only runs are quick internal comparisons. The diagnostic
            # fallback relaxes every non-submitting rollout again (764/800 at a
            # 2-turn budget) and OOMed the shared reward GPU mid-ablation
            # (2026-09-16); it is never the reported number anyway.
            log(f"  submit rate {sr:.2f} < {FALLBACK_BELOW_SUBMIT_RATE}: fallback pass SKIPPED (reference-only run)")
        elif track.is_multi_turn and sr is not None and sr < FALLBACK_BELOW_SUBMIT_RATE:
            log(f"  submit rate {sr:.2f} < {FALLBACK_BELOW_SUBMIT_RATE}: adding last-proposed fallback pass (diagnostic)")
            fb = await judge_track(track, rows, ref, heldout, protocol, submit_fallback=True, band_gap_url=band_gap_url, log=log)
            (out / "raw" / f"{tname}_fb.json").write_text(json.dumps(fb, indent=1))
    write_export_readme(
        out, manifest, protocol,
        [ref.backend, *(j.backend for j in heldout)], ref.backend,
    )
    log("[judge] done")


# ---------------------------------------------------------------------------
# rescore: recompute S.U.N. from the exported relaxed structures, no relaxing


def rescore_run(name: str, protocol: Protocol, *, tracks: list[str] | None = None, log=print) -> None:
    """Recompute every S.U.N. count of an already-judged run from the relaxed
    structures it exported (structures/<track>_relaxed_<judge>.csv), without
    touching a relax server. For when the S.U.N. definition changes, not the
    relaxation (2026-09-24: uniqueness went from "matches nothing else" to one
    representative per class). E_hull, relax stats and property predictions
    are kept; the pre-rescore counts are kept under each entry's "pre_rescore".

    A track judged before structure export existed has no CSVs and is
    skipped with a warning — it needs a real `judge --force`.
    """
    import csv

    from pymatgen.core import Structure

    out = results_dir(name)
    raws = sorted(p for p in (out / "raw").glob("*.json") if not p.stem.endswith("_fb"))
    csv.field_size_limit(1 << 30)
    for raw_path in raws:
        tname = raw_path.stem
        if tracks and tname not in tracks:
            continue
        result = json.loads(raw_path.read_text())
        n = result["n"]
        judges = list(result["judges"])
        sdir = out / "structures"
        missing = [j for j in judges if not (sdir / f"{tname}_relaxed_{j}.csv").is_file()]
        if missing:
            log(f"  {name}/{tname}: no relaxed-structure export for {missing} — SKIPPED (needs judge --force)")
            continue

        per_judge: dict[str, tuple[list, list]] = {}
        for j in judges:
            structs: list = [None] * n
            ehull: list = [None] * n
            with open(sdir / f"{tname}_relaxed_{j}.csv", newline="") as fh:
                for rec in csv.DictReader(fh):
                    i = int(rec["rollout_index"])
                    if rec["relax_ok"] != "True" or rec["e_above_hull_ev_per_atom"] in ("", None):
                        continue
                    structs[i] = Structure.from_dict(json.loads(rec["structure"]))
                    ehull[i] = float(rec["e_above_hull_ev_per_atom"])
            # The export must be the judged pass: same E_hull the raw file holds.
            saved = result["judges"][j]["e_above_hull"]
            bad = sum(1 for a, b in zip(ehull, saved)
                      if (a is None) != (b is None) or (a is not None and abs(round(a, 4) - b) > 1e-4))
            if bad:
                raise SystemExit(f"{name}/{tname}/{j}: export disagrees with raw E_hull on {bad} rows — refusing")
            per_judge[j] = (structs, ehull)

        generated = [s for j in judges for s in per_judge[j][0] if s is not None]
        train = novelty_reference(generated)
        thresholds = {k: result["judges"][judges[0]][k]["threshold"] for k in ("stable", "metastable")}
        jobs = {(j, k): (per_judge[j][0], per_judge[j][1], thr) for j in judges for k, thr in thresholds.items()}
        t0 = time.perf_counter()
        all_flags = sun_flags_parallel(jobs, train)

        per_judge_flags: dict[str, dict[str, list[dict]]] = {}
        rows = None
        for j in judges:
            entry = result["judges"][j]
            flags = {k: all_flags[(j, k)] for k in thresholds}
            per_judge_flags[j] = flags
            # setdefault: a second rescore keeps the ORIGINAL judged counts.
            entry.setdefault("pre_rescore", {k: {f: entry[k][f] for f in ("unique", "SUN")} for k in thresholds})
            for k in thresholds:
                entry[k] = sun_entry(flags[k], per_judge[j][0], thresholds[k])
            if result.get("property") and "property" in entry:
                if rows is None:
                    rows = load_rows(run_dir(name) / tname)
                # Hits are NOT re-derived: the off_equilibrium verdict behind
                # them is not stored (bulk: re-deriving turned 5 hits into 25).
                # The judged per-rollout hit_flags are authoritative; only the
                # S.U.N. gate on them changes.
                prop = entry["property"]
                entry["pre_rescore"].setdefault("property_sun_hits", prop.get("sun_hits"))
                hf = prop["hit_flags"]
                stable_sun = flags["stable"]
                prop["sun_hits"] = sum(1 for i in range(n) if hf[i] == "1" and stable_sun[i].get("sun"))
                prop["sun_hits_per_1000"] = round(1000.0 * prop["sun_hits"] / n, 1) if n else None
                for c in prop["per_condition"].values():
                    c["sun_hits"] = 0
                for i, row in enumerate(rows):
                    cond = condition_of(row_info(row), result["property"])
                    if cond and hf[i] == "1" and stable_sun[i].get("sun"):
                        prop["per_condition"][cond[0]]["sun_hits"] += 1
        names = [j for j in judges if result["judges"][j]["role"] == "heldout"]
        result.setdefault("consensus_pre_rescore", result.get("consensus"))
        result["consensus"] = held_out_consensus(
            names, per_judge_flags, result["judges"], thresholds, n, result.get("property")
        )
        result["rescored_at"] = datetime.now().isoformat(timespec="seconds")
        result["uniqueness"] = UNIQUENESS
        raw_path.write_text(json.dumps(result, indent=1))

        # Keep the exported CSVs' S.U.N. columns in step with the raw file.
        for j in judges:
            for path in [sdir / f"{tname}_relaxed_{j}.csv", *sdir.glob(f"genbench_n*/{tname}_relaxed_{j}.csv")]:
                with open(path, newline="") as fh:
                    recs = list(csv.DictReader(fh))
                for rec in recs:
                    i = int(rec["rollout_index"])
                    rec["sun_stable"] = bool(per_judge_flags[j]["stable"][i].get("sun"))
                    rec["sun_metastable"] = bool(per_judge_flags[j]["metastable"][i].get("sun"))
                with open(path, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(recs[0]) if recs else ["structure"])
                    w.writeheader()
                    w.writerows(recs)

        summary = "  ".join(
            f"{j} {result['judges'][j]['pre_rescore']['stable']['SUN']}->{result['judges'][j]['stable']['SUN']}"
            f"/{result['judges'][j]['pre_rescore']['metastable']['SUN']}->{result['judges'][j]['metastable']['SUN']}"
            for j in judges
        )
        log(f"  {name}/{tname}: SUN (<=0 / <0.1) {summary}  [{(time.perf_counter() - t0)/60:.1f} min]")
