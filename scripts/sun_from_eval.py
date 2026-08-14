#!/usr/bin/env python
"""Compute PLaID-aligned S.U.N. metrics from saved eval runs.

vf-eval results don't carry env state, so final structures are reconstructed:
- single-turn: parse the <structure> block from the completion.
- multi-turn: replay propose_structure / substitute_element / submit tool
  calls from the message log (mirroring the env tools' semantics).

e_above_hull is recomputed with CHGNet + the MP hull (results only store the
gated stability *reward*, which is not invertible). Novelty reference set =
MP entries for each batch's chemical systems via ReferenceDB.

Usage:
  python scripts/sun_from_eval.py st:runs/eval-X/st_id mt:runs/eval-Y/mt_id ...

Judging (see README "MLIP backends"):
  --relax            CHGNet relax+score (default judge)
  --mace             held-out MACE relax judge
  --remote           single remote MLIP server (MATRL_MLIP_SCORE_URL)
  --judges [spec]    held-out MLIP panel, all judges in parallel. Bare
                     --judges = orb-mpa + eqv3 + esen on the default ports
                     (scripts/run_mlip_servers.sh); or pass
                     "orb-mpa@http://host:8301,esen@http://host:8303".
                     Emits one SUN row per judge plus a consensus row, and
                     per-judge wall/compute timing. Implies --relax.
  --limit N          score only the first N rows of each run (smoke-testing
                     the judge fleet; truncated SUN rates are not comparable
                     to full-run numbers).
"""

from __future__ import annotations

import ast
import asyncio
import glob
import json
import os
import sys
import time

import matrl  # noqa: F401  (.env autoload)
from matrl.evaluators.chgnet_wrapper import build_chgnet
from matrl.evaluators.reference_db import build_ref_db
from matrl.metrics.sun import (
    STABLE_THRESHOLD_METASTABLE,
    StructureRecord,
    compute_sun_metrics,
    constraint_satisfied,
)
from matrl.wyckoff.parse import wyckoff_to_structure


# Judge relaxation protocol. Upstream sets these to the full PLaID values
# (500 / 0.02) and asserts they equal matrl.rubrics.stability's; this fork pins
# the judge at the 200-step cap the base / teacher / SFT results in
# results/RESULTS.md were produced under, so RL rows stay comparable to them.
#
# fmax is the convergence criterion and 200 is only a ceiling, so structures
# that converge sooner are unaffected — the cap matters only for the tail.
# Re-judging every existing model at 500 would cost ~2 days of compute for a
# difference confined to slow-converging cells.
#
# The reward path is deliberately shallower still (stability.RELAX_STEPS = 20 /
# fmax 0.1): relax is served one structure at a time, and an ST RL step is
# 64x8 = 512 rollouts, so the deep protocol makes RL reward-gated for weeks.
# That mismatch is a known, accepted trade — revisit it once batched relax is
# verified (scripts/slurm_test_equflash_autobatcher.sh).
#
# MATRL_JUDGE_RELAX_STEPS / _FMAX override without editing this file.
RELAX_STEPS = int(os.environ.get("MATRL_JUDGE_RELAX_STEPS", "200"))
RELAX_FMAX = float(os.environ.get("MATRL_JUDGE_RELAX_FMAX", "0.02"))


def _tool_calls(msg: dict):
    for tc in msg.get("tool_calls") or []:
        if isinstance(tc, str):
            tc = json.loads(tc)
        fn = tc.get("function") or tc
        name = fn.get("name") or tc.get("name")
        args = fn.get("arguments") or tc.get("arguments") or "{}"
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        yield name, args


def reconstruct_mt(completion: list[dict], submit_fallback: bool = False):
    """Replay the tool transcript to the submitted structure.

    Strict by default: returns the explicitly submitted candidate, or None if
    the agent never submitted a valid candidate — the headline metric, which
    holds the agent to actually committing within its turn budget.

    ``submit_fallback=True`` is a DIAGNOSTIC ONLY (opt-in via --submit-fallback):
    it falls back to the best evaluated candidate (lowest finite e_above_hull)
    when there is no explicit submit. Useful to quantify how much score the
    no-submit episodes are leaving on the table, but it is not how we score the
    agent — we want genuine in-budget submission, not an auto-promoted fallback.

    The fallback takes the LAST successfully-proposed candidate — where the
    agent ended up, not the best thing it built.

    It deliberately does NOT pick the best-scoring evaluated candidate, even
    though that data is available. Choosing the candidate with the lowest
    e_above_hull selects on the exact quantity the judge then reports, so the
    resulting SUN is optimised against the metric. Measured on the Qwen3.5-4B
    base model's mt_id (800 rollouts), best-evaluated selection gave a held-out
    consensus of 15 vs single-turn's 6 — an advantage that came substantially
    from best-of-N selection on the judged quantity rather than from better
    chemistry. Last-proposed keeps the fallback a single, unselected structure,
    which is what makes it comparable to the single-turn track (where the model
    emits exactly one structure and gets no second pick).

    Why a fallback is needed at all: strict reconstruction requires an explicit
    `submit`. The base model submitted in 2 of 800 mt_id rollouts while
    proposing in 781 and evaluating in 441, so the strict number measured
    submit-rate, not structure quality — 2 reconstructed against the 240 the
    env's own rubric had accepted as valid.

    ``MATRL_FALLBACK_BEST_EVALUATED=1`` restores the best-evaluated behaviour
    for diagnostics (quantifying how much the agent left on the table), but it
    must not be used for reported SUN.
    """
    candidates: dict[str, object] = {}
    order = 0
    pending: list[str] = []  # candidate ids awaiting tool-result confirmation
    evals: dict[str, float] = {}  # candidate_id -> e_above_hull (finite only)
    submitted = None
    for msg in completion:
        if msg.get("role") == "assistant":
            for name, args in _tool_calls(msg):
                if name == "propose_structure":
                    cid = f"c{order}"
                    order += 1
                    try:
                        candidates[cid] = wyckoff_to_structure(
                            str(args.get("wyckoff_text", "")).strip()
                        )
                    except Exception:
                        candidates[cid] = None
                elif name == "substitute_element":
                    cid = str(args.get("candidate_id"))
                    s = candidates.get(cid)
                    if s is not None:
                        try:
                            s2 = s.copy()
                            s2.replace(int(args["site_index"]), str(args["new_element"]))
                            candidates[cid] = s2
                        except Exception:
                            pass
                elif name == "submit":
                    sid = str(args.get("candidate_id"))
                    if candidates.get(sid) is not None:
                        submitted = candidates[sid]
        elif msg.get("role") == "tool":
            content = msg.get("content") or ""
            payload = None
            for loader in (ast.literal_eval, json.loads):
                try:
                    payload = loader(content)
                    break
                except (ValueError, SyntaxError, TypeError):
                    continue
            if not isinstance(payload, dict):
                continue
            # keep candidate numbering honest if env rejected a propose
            if "candidate_id" in payload and "valid" in payload:
                pending.append(payload["candidate_id"])
            # record evaluate_structure (and submit) readouts for the fallback
            cid = payload.get("candidate_id")
            eh = payload.get("e_above_hull")
            if cid is not None and isinstance(eh, (int, float)) and eh == eh:
                evals[str(cid)] = float(eh)
    if submitted is None and submit_fallback:
        if evals and os.environ.get("MATRL_FALLBACK_BEST_EVALUATED") == "1":
            # Diagnostic only — selects on the judged quantity. Never report.
            best_id = min(evals, key=lambda k: evals[k])
            submitted = candidates.get(best_id)
        if submitted is None:  # last candidate the agent managed to build
            for cid in reversed(list(candidates)):
                if candidates[cid] is not None:
                    submitted = candidates[cid]
                    break
    return submitted


def reconstruct_st(completion: list[dict]):
    text = completion[-1].get("content") or "" if completion else ""
    if "<structure>" not in text:
        return None
    block = text.split("<structure>", 1)[1].split("</structure>", 1)[0]
    try:
        return wyckoff_to_structure(block.strip())
    except Exception:
        return None


async def score_all(structs, chgnet, per_struct_timeout=120):
    """Raw CHGNet scoring with a per-structure wall-clock timeout.

    The size guard in main() catches most pathological cells, but CHGNet's
    line-graph construction can still blow up on dense in-range cells (observed:
    90+ min on one base-model junk structure). CHGNet runs in an executor
    thread, so SIGALRM (the MACE judge's approach) would escape the event loop
    instead of the one call — asyncio.wait_for is the async-safe equivalent.
    A timed-out call leaks its worker thread (can't be cancelled), which is an
    accepted cost; the timed-out structure scores as a non-discovery."""
    import asyncio as _asyncio

    out = []
    n_timeout = 0
    for s in structs:
        if s is None:
            out.append(None)
            continue
        try:
            r = await _asyncio.wait_for(chgnet.score(s), timeout=per_struct_timeout)
            out.append(r.get("e_above_hull"))
        except _asyncio.TimeoutError:
            n_timeout += 1
            out.append(None)
        except Exception:
            out.append(None)
    if n_timeout:
        print(f"[chgnet raw] {n_timeout}/{len(structs)} structures timed out "
              f"(>{per_struct_timeout}s) -> scored as non-discovery", file=sys.stderr)
    return out


def relax_and_score_all(structs, hull, relaxer, per_struct_timeout=90):
    """PLaID++-style protocol: MLIP-relax each structure, score the relaxed
    geometry/energy against the hull. Returns (relaxed_structs, e_hulls).

    Guards (added 2026-07-17 after MT extracts ran past a 2.5h cap): skip
    pathological cells before relaxing, and wall-clock-cap each relaxation so
    a few spinning cells can't hold the whole batch hostage. Same
    pattern as the raw CHGNet scorer and the RL reward path."""
    import signal

    def _alarm(signum, frame):
        raise _Timeout()

    signal.signal(signal.SIGALRM, _alarm)
    relaxed, e_hulls = [], []
    n_timeout = n_path = 0
    for s in structs:
        if s is None:
            relaxed.append(None)
            e_hulls.append(None)
            continue
        from matrl.evaluators.guards import pathological_cell

        if pathological_cell(s):
            n_path += 1
            relaxed.append(None)
            e_hulls.append(None)
            continue
        signal.alarm(per_struct_timeout)
        try:
            res = relaxer.relax(
                s, fmax=RELAX_FMAX, steps=RELAX_STEPS, verbose=False
            )
            s1 = res["final_structure"]
            e_tot = float(res["trajectory"].energies[-1])
            relaxed.append(s1)
            e_hulls.append(float(hull.e_above_hull(s1, e_tot)))
        except _Timeout:
            n_timeout += 1
            relaxed.append(None)
            e_hulls.append(None)
        except Exception:
            relaxed.append(s)
            e_hulls.append(None)
        finally:
            signal.alarm(0)
    if n_timeout or n_path:
        print(f"[relax] {n_path} pathological, {n_timeout} timed out "
              f"(>{per_struct_timeout}s) -> scored as non-discovery", file=sys.stderr)
    return relaxed, e_hulls


class _Timeout(Exception):
    pass


def mace_relax_and_score_all(structs, hull, calc, per_struct_timeout=60):
    """Held-out MACE judge: ASE-relax each structure with the MACE calculator
    (cell+positions) and score the relaxed e_above_hull. Same protocol as
    relax_and_score_all but a *different* MLIP, so a CHGNet-reward run can be
    judged on a model it never optimized against (anti-reward-hacking).

    A per-structure SIGALRM wall-clock timeout guards against pathological cells
    that make ASE FIRE + FrechetCellFilter spin without hitting the step cap
    (those score as None = non-discovery, like the CHGNet pathological guard)."""
    import signal
    from ase.optimize import FIRE
    from ase.filters import FrechetCellFilter
    from pymatgen.io.ase import AseAtomsAdaptor

    def _alarm(signum, frame):
        raise _Timeout()

    signal.signal(signal.SIGALRM, _alarm)
    ad = AseAtomsAdaptor()
    relaxed, e_hulls = [], []
    n_timeout = 0
    for s in structs:
        if s is None:
            relaxed.append(None)
            e_hulls.append(None)
            continue
        signal.alarm(per_struct_timeout)
        try:
            at = ad.get_atoms(s)
            at.calc = calc
            FIRE(FrechetCellFilter(at), logfile=None).run(
                fmax=RELAX_FMAX, steps=RELAX_STEPS
            )
            s1 = ad.get_structure(at)
            e_tot = float(at.get_potential_energy())
            relaxed.append(s1)
            e_hulls.append(float(hull.e_above_hull(s1, e_tot)))
        except _Timeout:
            n_timeout += 1
            relaxed.append(None)
            e_hulls.append(None)
        except Exception:
            relaxed.append(s)
            e_hulls.append(None)
        finally:
            signal.alarm(0)
    if n_timeout:
        print(f"[mace judge] {n_timeout}/{len(structs)} structures timed out "
              f"(>{per_struct_timeout}s) -> scored as non-discovery", file=sys.stderr)
    return relaxed, e_hulls


async def remote_relax_and_score_all(
    structs, evaluator, steps=RELAX_STEPS, fmax=RELAX_FMAX
):
    """Held-out judge via a remote MLIP service (orb-mpa / eqv3 / esen). Relaxes
    + scores each structure through RemoteMLIPEvaluator (which micro-batches and
    does hull math against the same MPConvexHullCache). Concurrent via gather so
    the server batches the requests. A model the reward never saw -> valid
    anti-hacking judge, same role as the MACE relax judge."""
    import asyncio as _asyncio

    async def _one(s):
        if s is None:
            return None, None
        r = await evaluator.relax_score(s, steps=steps, fmax=fmax)
        if r.get("failure_kind") == "infrastructure":
            raise RuntimeError(
                "remote judge infrastructure failure after retries: "
                f"{r.get('error_code', 'unknown')}: {r.get('error', '')}"
            )
        rs = r.get("relaxed_structure", s)
        eh = r.get("e_above_hull")
        if eh is None or eh != eh:  # NaN / invalid -> non-discovery
            return (rs if rs is not None else s), None
        return rs, float(eh)

    results = await _asyncio.gather(*(_one(s) for s in structs))
    relaxed = [r[0] for r in results]
    e_hulls = [r[1] for r in results]
    n_fail = sum(1 for e in e_hulls if e is None) - sum(1 for s in structs if s is None)
    if n_fail > 0:
        print(f"[remote judge] {n_fail} structures scored invalid/failed "
              f"-> non-discovery", file=sys.stderr)
    return relaxed, e_hulls


# Held-out test panel: none of these three is the training reward engine
# (equflashv2), so agreement between them is evidence the policy found real
# stability rather than a quirk of the model it was rewarded by. Ports match
# scripts/run_mlip_servers.sh.
DEFAULT_TEST_JUDGES = (
    "orb-mpa@http://127.0.0.1:8301,"
    "eqv3@http://127.0.0.1:8302,"
    "esen@http://127.0.0.1:8303"
)


def parse_judges(spec: str) -> list[tuple[str, str]]:
    """``"backend@base_url,..."`` -> [(backend, base_url)].

    ``default`` expands to the three held-out judges above. A bare backend
    name (``esen``) takes that backend's default port. Base URLs are given
    without the endpoint: /score, /relax and /health are derived.
    """
    defaults = dict(
        pair.split("@", 1) for pair in DEFAULT_TEST_JUDGES.split(",")
    )
    if spec.strip() in ("", "default", "all"):
        spec = DEFAULT_TEST_JUDGES
    out: list[tuple[str, str]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "@" in item:
            backend, url = item.split("@", 1)
        elif item in defaults:
            backend, url = item, defaults[item]
        else:
            raise SystemExit(
                f"--judges: {item!r} has no default port; use backend@url "
                f"(known defaults: {', '.join(sorted(defaults))})"
            )
        out.append((backend.strip(), url.strip().rstrip("/")))
    return out


def build_judges(specs: list[tuple[str, str]]):
    """One verified RemoteMLIPEvaluator per judge (fails fast on mismatch)."""
    from matrl.evaluators.mp_convex_hull import global_hull_cache
    from matrl.evaluators.remote_mlip import RemoteMLIPEvaluator

    hull = global_hull_cache()
    judges = []
    for backend, base in specs:
        ev = RemoteMLIPEvaluator(
            score_url=f"{base}/score",
            relax_url=f"{base}/relax",
            hull_cache=hull,
            expect_backend=backend,
        )
        # Raises if that port is serving a different model — otherwise a
        # mislabeled judge column silently becomes the headline number.
        ev.check_backend()
        print(f"[judge] {backend} ready at {base}", file=sys.stderr)
        judges.append((backend, ev))
    return judges


async def judge_all_parallel(
    structs, judges, steps=RELAX_STEPS, fmax=RELAX_FMAX
):
    """Relax + score the same structures through every judge concurrently.

    Judges live on separate servers/GPUs, so the gather is real parallelism:
    wall time is the slowest judge, not the sum. Each judge returns its OWN
    relaxed geometries — SUN is then computed per judge on its own output,
    which is what makes the columns comparable.
    """
    async def _one(name, ev):
        t0 = time.perf_counter()
        relaxed, e_hulls = await remote_relax_and_score_all(
            structs, ev, steps=steps, fmax=fmax
        )
        return {
            "judge": name,
            "structs": relaxed,
            "e_hulls": e_hulls,
            "wall_s": time.perf_counter() - t0,
            "timing": ev.timing_stats(),
        }

    t0 = time.perf_counter()
    results = await asyncio.gather(*(_one(n, ev) for n, ev in judges))
    total = time.perf_counter() - t0
    slowest = max((r["wall_s"] for r in results), default=0.0)
    serial = sum(r["wall_s"] for r in results)
    print(
        f"[judges] {len(results)} judges in {total:.1f}s wall "
        f"(slowest judge {slowest:.1f}s; serial would be {serial:.1f}s, "
        f"speedup {serial / total:.2f}x)",
        file=sys.stderr,
    )
    return results


def consensus_counts(per_judge_flags: dict[str, list[dict]]) -> dict:
    """Unanimous / majority SUN across judges, per structure index."""
    names = list(per_judge_flags)
    if not names:
        return {}
    n = len(per_judge_flags[names[0]])
    votes = [
        sum(bool(per_judge_flags[j][i].get("sun")) for j in names)
        for i in range(n)
    ]
    need = len(names) // 2 + 1
    return {
        "judges": names,
        "n": n,
        "sun_unanimous": sum(1 for v in votes if v == len(names)),
        "sun_majority": sum(1 for v in votes if v >= need),
        "sun_any": sum(1 for v in votes if v > 0),
        "sun_per_judge": {
            j: sum(1 for f in per_judge_flags[j] if f.get("sun")) for j in names
        },
    }


def _judges_arg(argv: list[str]) -> tuple[str | None, list[str]]:
    """Extract ``--judges [spec]`` -> (spec or None, argv minus the flag+value).

    A bare ``--judges`` means the default panel. The value is only consumed
    when it looks like a judge spec (``backend@url``, ``default``/``all``, or a
    known backend name) so it can never swallow a ``st:runs/...`` run spec.
    """
    known = {p.split("@", 1)[0] for p in DEFAULT_TEST_JUDGES.split(",")}
    rest: list[str] = []
    spec: str | None = None
    skip = False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            continue
        if a.startswith("--judges="):
            spec = a.split("=", 1)[1] or "default"
            continue
        if a == "--judges":
            nxt = argv[i + 1] if i + 1 < len(argv) else ""
            if nxt in ("default", "all") or "@" in nxt or nxt in known:
                spec, skip = nxt, True
            else:
                spec = "default"
            continue
        rest.append(a)
    return spec, rest


def _limit_arg(argv: list[str]) -> tuple[int, list[str]]:
    """Extract ``--limit N`` / ``--limit=N`` -> (N or 0, argv without it)."""
    rest: list[str] = []
    limit = 0
    skip = False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            continue
        if a.startswith("--limit="):
            limit = int(a.split("=", 1)[1])
            continue
        if a == "--limit" and i + 1 < len(argv):
            limit, skip = int(argv[i + 1]), True
            continue
        rest.append(a)
    return limit, rest


async def main():
    argv = sys.argv[1:]
    # --judges [spec]: score through several held-out MLIP servers in parallel
    # (default panel: orb-mpa + eqv3 + esen). Implies --relax.
    judges_spec, argv = _judges_arg(argv)
    multi_judge = judges_spec is not None
    relax = "--relax" in argv or multi_judge
    mace_judge = "--mace" in argv  # held-out MACE relax judge (with --relax)
    remote_judge = "--remote" in argv  # held-out remote-MLIP relax judge
    submit_fallback = "--submit-fallback" in argv  # opt-in diagnostic only
    limit, argv = _limit_arg(argv)
    specs = [a for a in argv if not a.startswith("--")]
    chgnet = build_chgnet()
    ref_db = build_ref_db()
    relaxer = None
    mace_calc = None
    remote_eval = None
    judges: list = []
    if relax:
        from matrl.evaluators.mp_convex_hull import global_hull_cache
        hull = global_hull_cache()
        if multi_judge:
            judges = build_judges(parse_judges(judges_spec or "default"))
        elif remote_judge:
            # URLs from MATRL_MLIP_SCORE_URL / MATRL_MLIP_RELAX_URL — point at
            # whichever judge backend's server is up (orb-mpa / eqv3 / esen).
            from matrl.evaluators.remote_mlip import build_remote_mlip
            remote_eval = build_remote_mlip()
        elif mace_judge:
            from matrl.evaluators.mace_wrapper import build_mace
            mace_calc = build_mace()._calc
        else:
            from chgnet.model import StructOptimizer
            relaxer = StructOptimizer()
    summary = {}
    for spec in specs:
        kind, run_dir = spec.split(":", 1)
        path = sorted(glob.glob(f"{run_dir}/evals/*/*/results.jsonl"))[-1]
        rows = [json.loads(l) for l in open(path)]
        if limit:
            # Smoke-test size: SUN rates from a truncated set are not
            # comparable to full-run numbers, so this is for checking the
            # judge fleet end to end, not for reporting.
            rows = rows[:limit]
        if kind == "st":
            structs = [reconstruct_st(r.get("completion") or []) for r in rows]
        else:
            structs = [
                reconstruct_mt(r.get("completion") or [], submit_fallback=submit_fallback)
                for r in rows
            ]
        # Guard: untrained models emit Wyckoff text that parses into pathological
        # cells (thousands of atoms, OR few atoms in a huge lattice with
        # "isolated atoms" at the graph cutoff). CHGNet's neighbor-graph on these
        # allocates enormous memory and triggers the system OOM-killer, which can
        # take down *any* concurrent job. Real MP-20 / discovery cells are
        # <=~50 atoms at ~10-40 A^3/atom; null out anything implausible so it
        # scores as a non-discovery instead of crashing the process.
        def _pathological(s):
            if s is None:
                return False
            try:
                if len(s) > 100:                 # MP-20/discovery cells are <=~50
                    return True
                if s.volume / len(s) > 300:      # huge-volume / isolated atoms
                    return True
                if s.volume / len(s) < 3:        # super-dense: neighbor graph blowup
                    return True
                if max(s.lattice.abc) > 50:      # absurd lattice parameter
                    return True
            except Exception:
                return True
            return False
        structs = [None if _pathological(s) else s for s in structs]
        # Each entry is one scored view of this run: (judge label, structures
        # as that judge relaxed them, e_above_hull under that judge). The
        # single-judge paths produce exactly one entry, so everything below
        # (metrics, constraints, summary) is judge-agnostic.
        judged: list[tuple[str, list, list]] = []
        judge_timings: dict[str, dict] = {}
        if relax and multi_judge:
            for res in await judge_all_parallel(structs, judges):
                judged.append((res["judge"], res["structs"], res["e_hulls"]))
                judge_timings[res["judge"]] = {
                    "wall_s": round(res["wall_s"], 2), **res["timing"],
                }
        elif relax and remote_judge:
            judged.append(
                ("", *await remote_relax_and_score_all(structs, remote_eval))
            )
        elif relax and mace_judge:
            judged.append(("", *mace_relax_and_score_all(structs, hull, mace_calc)))
        elif relax:
            judged.append(("", *relax_and_score_all(structs, hull, relaxer)))
        else:
            judged.append(("", structs, await score_all(structs, chgnet)))

        # Novelty reference: MP entries for every chemsys in the batch.
        # Composition is invariant under relaxation, so this is built once
        # from the pre-relax cells and shared by every judge.
        train = []
        seen = set()
        for s in structs:
            if s is None:
                continue
            key = tuple(sorted({str(el) for el in s.composition.elements}))
            if key in seen:
                continue
            seen.add(key)
            train.extend(r[1] for r in ref_db._fetch_chemsys(key))

        base_name = run_dir.rstrip("/").split("runs/")[-1]
        per_judge_flags: dict[str, list[dict]] = {}
        for judge_name, judge_structs, e_hulls in judged:
            records = [
                StructureRecord(structure=s, e_above_hull=e)
                for s, e in zip(judge_structs, e_hulls)
            ]
            m = compute_sun_metrics(
                records, train_structures=train,
                e_above_hull_threshold=STABLE_THRESHOLD_METASTABLE,
                structural_novelty=True,
            )

            # Constraint satisfaction (conditional prompts only): did the model
            # honor its element set / formula? 'sat' = literal reading (prompted
            # elements ⊆ generated), 'exact' = no extra elements smuggled in.
            n_cond = n_sat = n_exact = 0
            for row, s in zip(rows, judge_structs):
                info = row.get("info")
                if isinstance(info, str):
                    try:
                        info = json.loads(info)
                    except json.JSONDecodeError:
                        info = None
                if not isinstance(info, dict) or s is None:
                    continue
                cs = constraint_satisfied(s, info)
                if cs is None:
                    continue
                n_cond += 1
                n_sat += bool(cs["satisfied"])
                n_exact += bool(cs["exact"])

            name = f"{base_name}::{judge_name}" if judge_name else base_name
            summary[name] = {
                "n": m.n_total,
                "reconstructed": sum(1 for s in judge_structs if s is not None),
                "stable@0.1": m.n_stable,
                "unique": m.n_unique,
                "novel": m.n_novel,
                "novel_prototype": m.n_novel_prototype,
                "SUN": m.n_sun,
                "sun_rate": round(m.n_sun / m.n_total, 4),
                "constraint_n": n_cond,
                "constraint_sat": round(n_sat / n_cond, 4) if n_cond else None,
                "constraint_exact": round(n_exact / n_cond, 4) if n_cond else None,
            }
            if judge_name:
                summary[name]["judge"] = judge_name
                summary[name]["judge_timing"] = judge_timings.get(judge_name)
                per_judge_flags[judge_name] = m.per_structure
                # Per-structure SUN verdicts, so judges can run in SEPARATE
                # invocations (hours apart, different fleets) and consensus be
                # computed afterwards by scripts/merge_judge_consensus.py.
                # One char per structure, rollout order: '1' SUN, '0' judged
                # not-SUN, '-' not reconstructed. align_key fingerprints the
                # reconstructed-structure sequence (reduced formulas), so the
                # merge tool can refuse to join passes over different inputs —
                # e.g. one run with --submit-fallback and one without.
                summary[name]["sun_flags"] = "".join(
                    "-" if s is None else ("1" if f.get("sun") else "0")
                    for s, f in zip(judge_structs, m.per_structure)
                )
                import hashlib
                summary[name]["align_key"] = hashlib.sha1(
                    "|".join(
                        "" if s is None else s.composition.reduced_formula
                        for s in judge_structs
                    ).encode()
                ).hexdigest()[:16]
            print(name, "->", summary[name], flush=True)

        if len(per_judge_flags) > 1:
            # Cross-judge agreement: 'unanimous' is the conservative discovery
            # count (every held-out model calls it SUN), 'majority' the
            # headline. Divergence between them measures how much a claimed
            # discovery depends on which MLIP scored it.
            summary[f"{base_name}::consensus"] = consensus_counts(per_judge_flags)
            print(
                base_name, "-> consensus", summary[f"{base_name}::consensus"],
                flush=True,
            )
    print("\n=== FINAL ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
