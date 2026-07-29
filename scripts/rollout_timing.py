#!/usr/bin/env python
"""Where does a rollout's wall time actually go?

Reads the timing `verifiers` already writes into every ``results.jsonl`` — no
re-run needed, this works on runs recorded months ago — and breaks a rollout
into the phases you can act on:

  generation      the agent loop: LLM calls + tool execution, interleaved
    model         summed LLM spans (one per turn)
    env           summed environment spans (one per turn = that turn's tools)
  scoring         the rubric: stability reward, novelty, MACE consistency

Per-tool attribution (``<tool>_s`` columns) needs
matrl/tools/timing.py, which only affects runs started after it landed. Older
runs still get the phase/turn breakdown; the script says so rather than
printing zeros as if the tools were free.

Usage:
    # one or more run dirs (same specs sun_from_eval takes, minus the kind:)
    .venv/bin/python scripts/rollout_timing.py runs/eval-rlmt-800/mt_id

    # compare arms, and reconcile against what the MLIP servers report
    .venv/bin/python scripts/rollout_timing.py runs/eval-*/mt_id \
        --servers equflashv2@http://127.0.0.1:8300

    # machine-readable
    .venv/bin/python scripts/rollout_timing.py runs/eval-rlmt-800/mt_id --json
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
import urllib.request
from pathlib import Path
from typing import Any

# Tools whose time is worth attributing (matches the multi-turn env).
TOOL_NAMES = [
    "retrieve_materials",
    "propose_structure",
    "substitute_element",
    "check_novelty",
    "evaluate_structure",
    "submit",
]


def _rows(run_dir: str) -> tuple[str, list[dict]]:
    paths = sorted(glob.glob(f"{run_dir.rstrip('/')}/evals/*/*/results.jsonl"))
    if not paths:
        raise SystemExit(f"no results.jsonl under {run_dir}/evals/*/*/")
    path = paths[-1]
    return path, [json.loads(line) for line in open(path)]


def _spans_total(timing: dict, key: str) -> float:
    spans = ((timing or {}).get(key) or {}).get("spans") or []
    return float(sum(s.get("duration", 0.0) for s in spans))


def _phase(timing: dict, key: str) -> float:
    return float(((timing or {}).get(key) or {}).get("duration", 0.0) or 0.0)


def _stats(xs: list[float]) -> dict[str, float]:
    xs = [x for x in xs if x == x]
    if not xs:
        return {"n": 0, "median": 0.0, "mean": 0.0, "p90": 0.0, "total": 0.0}
    ordered = sorted(xs)
    return {
        "n": len(xs),
        "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "p90": ordered[min(len(ordered) - 1, int(0.9 * (len(ordered) - 1)))],
        "total": sum(ordered),
    }


def analyze(run_dir: str) -> dict[str, Any]:
    path, rows = _rows(run_dir)
    timings = [r.get("timing") or {} for r in rows]
    have_timing = sum(1 for t in timings if t)
    out: dict[str, Any] = {
        "run": run_dir,
        "results": path,
        "rollouts": len(rows),
        "rollouts_with_timing": have_timing,
        "phases": {},
        "tools": {},
        "turns": _stats([float(r.get("num_turns") or 0) for r in rows]),
    }
    if not have_timing:
        return out

    out["phases"] = {
        "generation": _stats([_phase(t, "generation") for t in timings]),
        "model_llm": _stats([_spans_total(t, "model") for t in timings]),
        "env_tools": _stats([_spans_total(t, "env") for t in timings]),
        "scoring": _stats([_phase(t, "scoring") for t in timings]),
        "setup": _stats([_phase(t, "setup") for t in timings]),
    }

    # Per-tool seconds, present only for runs recorded after tool timing landed.
    per_tool = {}
    for name in TOOL_NAMES:
        key = f"{name}_s"
        vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
        if vals:
            per_tool[name] = _stats(vals)
    out["tools"] = per_tool
    out["has_tool_timing"] = bool(per_tool)

    # Longest single env span seen: the worst-case turn, which is what stalls
    # a rollout batch even when the median looks fine.
    worst = 0.0
    for t in timings:
        for s in ((t.get("env") or {}).get("spans") or []):
            worst = max(worst, float(s.get("duration", 0.0)))
    out["worst_env_span_s"] = round(worst, 2)
    return out


def _fetch(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=15) as r:  # noqa: S310
            return json.loads(r.read().decode())
    except Exception:  # noqa: BLE001
        return None


def server_stats(specs: list[str]) -> list[dict]:
    out = []
    for spec in specs:
        name, _, base = spec.partition("@")
        base = (base or name).rstrip("/")
        snap = _fetch(f"{base}/stats")
        if snap is None:
            out.append({"backend": name, "error": f"unreachable: {base}/stats"})
            continue
        eps = snap.get("endpoints") or {}
        out.append({
            "backend": snap.get("backend", name),
            "requests": sum(e.get("requests", 0) for e in eps.values()),
            "structures": sum(e.get("structures", 0) for e in eps.values()),
            "gpu_seconds_busy": snap.get("gpu_seconds_busy"),
            "gpu_utilization_frac": snap.get("gpu_utilization_frac"),
            "gpu_mem_peak_mb": snap.get("gpu_mem_peak_mb"),
            "score_p50_s": ((eps.get("score") or {}).get("per_structure_s") or {}).get("p50_s"),
            "relax_p50_s": ((eps.get("relax") or {}).get("per_structure_s") or {}).get("p50_s"),
        })
    return out


def _row(label: str, s: dict[str, float], share: float | None = None) -> str:
    pct = f"{100 * share:5.1f}%" if share is not None else "     -"
    return (f"  {label:<16} {s['median']:>9.2f} {s['mean']:>9.2f} "
            f"{s['p90']:>9.2f} {s['total']:>11.1f} {pct:>7}")


def print_report(analyses: list[dict]) -> None:
    for a in analyses:
        print(f"\n=== {a['run']} ===")
        print(f"  rollouts: {a['rollouts']} "
              f"(timing on {a['rollouts_with_timing']}), "
              f"median turns: {a['turns']['median']:.0f}")
        if not a["phases"]:
            print("  no timing recorded in this run")
            continue
        ph = a["phases"]
        rollout_total = ph["generation"]["total"] + ph["scoring"]["total"]
        print(f"  {'phase':<16} {'median':>9} {'mean':>9} {'p90':>9} "
              f"{'total_s':>11} {'share':>7}")
        print(_row("generation", ph["generation"],
                   ph["generation"]["total"] / rollout_total if rollout_total else None))
        print(_row("- LLM calls", ph["model_llm"],
                   ph["model_llm"]["total"] / rollout_total if rollout_total else None))
        print(_row("- env/tools", ph["env_tools"],
                   ph["env_tools"]["total"] / rollout_total if rollout_total else None))
        print(_row("scoring/rubric", ph["scoring"],
                   ph["scoring"]["total"] / rollout_total if rollout_total else None))
        print(f"  worst single turn (env span): {a['worst_env_span_s']:.1f}s")

        if a.get("has_tool_timing"):
            env_total = ph["env_tools"]["total"]
            print(f"\n  {'tool':<16} {'median':>9} {'mean':>9} {'p90':>9} "
                  f"{'total_s':>11} {'share':>7}")
            for name, s in sorted(
                a["tools"].items(), key=lambda kv: -kv[1]["total"]
            ):
                print(_row(name, s, s["total"] / env_total if env_total else None))
        else:
            print("\n  per-tool timing: not recorded in this run "
                  "(predates matrl/tools/timing.py) — "
                  "env/tools total above is turn-level only")


def print_servers(stats: list[dict]) -> None:
    if not stats:
        return
    print("\n=== MLIP servers (cumulative, since each server started) ===")
    print(f"  {'backend':<12} {'requests':>9} {'structs':>9} {'GPU-s':>9} "
          f"{'util':>7} {'score p50':>10} {'relax p50':>10}")
    for s in stats:
        if "error" in s:
            print(f"  {s['backend']:<12} {s['error']}")
            continue
        util = s.get("gpu_utilization_frac")
        print(f"  {s['backend']:<12} {s['requests']:>9} {s['structures']:>9} "
              f"{s.get('gpu_seconds_busy') or 0:>9.1f} "
              f"{(f'{100 * util:.1f}%' if util is not None else '-'):>7} "
              f"{s.get('score_p50_s') or 0:>10.4f} "
              f"{s.get('relax_p50_s') or 0:>10.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", help="run dirs containing evals/*/*/results.jsonl")
    p.add_argument("--servers", default="",
                   help="backend@base_url,... to also report /stats for")
    p.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = p.parse_args()

    run_dirs: list[str] = []
    for r in args.runs:
        run_dirs.extend(sorted(glob.glob(r)) or [r])

    analyses, failed = [], []
    for run in run_dirs:
        try:
            analyses.append(analyze(run))
        except SystemExit as e:
            failed.append(f"{run}: {e}")
    servers = server_stats(
        [s for s in args.servers.split(",") if s.strip()]
    ) if args.servers else []

    if args.json:
        print(json.dumps({"runs": analyses, "servers": servers,
                          "skipped": failed}, indent=2))
    else:
        print_report(analyses)
        print_servers(servers)
        for f in failed:
            print(f"\nskipped {f}", file=sys.stderr)
    if not analyses:
        sys.exit(1)


if __name__ == "__main__":
    main()
