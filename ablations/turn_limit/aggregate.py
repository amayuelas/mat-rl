#!/usr/bin/env python
"""Turn-limit ablation summary: one model, one row per turn budget T.

    .venv/bin/python ablations/turn_limit/aggregate.py

Reads results/abl-turns-T<T>/ (raw/mt_*.json + manifest) and the rollouts in
runs/eval/abl-turns-T<T>/<track>/ (turns actually used, tool calls), writes

    report-results/ablations/turn_limit/RESULTS.md     the table
    report-results/ablations/turn_limit/summary.json   the same numbers (plot.py reads it)

Missing T render as absent, so this can be run at any point of the chain.
All eval numbers are the REFERENCE judge (equflashv2, the training reward) —
an internal comparison across T, not the held-out headline.
"""

from __future__ import annotations

import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
EVAL = REPO / "runs" / "eval"
OUT_DIR = REPO / "report-results" / "ablations" / "turn_limit"
ARMS = (2, 5, 10, 20)
TRACKS = ("mt_id", "mt_ood", "mt_bandgap", "mt_bulk")
REF = "equflashv2"
NAME = "abl-turns-T{T}"


def _tool_names(msg: dict) -> list[str]:
    out = []
    for tc in msg.get("tool_calls") or []:
        if isinstance(tc, str):
            try:
                tc = json.loads(tc)
            except ValueError:
                continue
        fn = tc.get("function") or tc
        if fn.get("name"):
            out.append(str(fn["name"]))
    return out


def _rollout_stats(T: int, track: str) -> dict[str, Any] | None:
    files = list((EVAL / NAME.format(T=T) / track).rglob("results.jsonl"))
    if len(files) != 1:
        return None
    turns, evals, calls, capped, submitted = [], [], [], 0, 0
    for line in files[0].read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        asst = [m for m in (r.get("completion") or []) if isinstance(m, dict) and m.get("role") == "assistant"]
        names = [n for m in asst for n in _tool_names(m)]
        turns.append(len(asst))
        evals.append(names.count("evaluate_structure"))
        calls.append(len(names))
        capped += r.get("stop_condition") == "max_turns_reached"
        submitted += "submit" in names
    n = len(turns)
    if not n:
        return None
    return {
        "n": n, "turns_mean": round(statistics.mean(turns), 2), "turns_max": max(turns),
        "hit_budget_frac": round(capped / n, 3), "evals_mean": round(statistics.mean(evals), 2),
        "tool_calls_mean": round(statistics.mean(calls), 1), "submit_call_frac": round(submitted / n, 3),
    }


def _load_T(T: int) -> dict[str, Any] | None:
    d = RESULTS / NAME.format(T=T)
    if not (d / "raw").is_dir():
        return None
    out: dict[str, Any] = {"tracks": {}, "manifest": {}}
    mf = d / "manifest.json"
    if mf.is_file():
        out["manifest"] = json.loads(mf.read_text())
    for t in TRACKS:
        f = d / "raw" / f"{t}.json"
        if not f.is_file():
            continue
        r = json.loads(f.read_text())
        j = (r.get("judges") or {}).get(REF) or {}
        if not j or j.get("suppressed"):
            continue
        entry = {
            "n": r["n"], "reconstructed": r["reconstructed"], "submit_rate": r.get("submit_rate"),
            "stable_SUN": j["stable"]["SUN"], "metastable_SUN": j["metastable"]["SUN"],
            "stable_count": j["stable"]["stable"], "unique": j["stable"]["unique"], "novel": j["stable"]["novel"],
            "relax_converged": (j.get("relax") or {}).get("converged_frac"),
            "rollouts": _rollout_stats(T, t),
        }
        p = j.get("property")
        if p:
            entry["property"] = {
                "hits": p.get("hits"), "judged": p.get("n_conditioned"), "sun_hits": p.get("sun_hits"),
                "sun_hits_per_1000": None if p.get("sun_hits") is None or not r["n"] else round(1000.0 * p["sun_hits"] / r["n"], 1),
            }
        out["tracks"][t] = entry
    m = out["manifest"]
    out["model"] = m.get("model")
    out["max_turns_recorded"] = m.get("max_turns")
    out["env_overrides"] = m.get("env_overrides")
    return out


def _fmt(x, n=None):
    if x is None:
        return "–"
    return f"{x} ({100*x/n:.1f}%)" if n else str(x)


def build() -> tuple[str, dict[str, Any]]:
    summary: dict[str, Any] = {"generated": datetime.now().isoformat(timespec="seconds"), "reference_judge": REF, "arms": {}}
    for T in ARMS:
        a = _load_T(T)
        if a:
            summary["arms"][str(T)] = a
    arms = [int(k) for k in summary["arms"]]
    models = {a.get("model") for a in summary["arms"].values()}

    md = [
        "# Turn-limit ablation (Ablation 2): the final RL model evaluated at different episode budgets T\n",
        f"Generated {summary['generated']} by `ablations/turn_limit/aggregate.py`; never hand-edit. "
        "Design and how to run: `ablations/turn_limit/README.md`.\n",
        f"**Model:** {', '.join(f'`{m}`' for m in models) or '–'} (no retraining; only the eval budget `max_turns` changes). "
        f"**Judge:** `{REF}` only — the training reward, i.e. the REF column of the main results, no held-out consensus. "
        "Internal comparison across T; not comparable to the held-out headline in `results/RESULTS.md`.\n",
    ]
    if not arms:
        md.append("_No T has results yet._\n")
        return "\n".join(md), summary

    md.append("## S.U.N. (REF judge) per turn budget\n")
    md.append("| T | track | n | recon. (submitted) | SUN ≤ 0 | SUN < 0.1 | stable ≤ 0 | unique | novel | relax conv. |")
    md.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for T in arms:
        for t, e in summary["arms"][str(T)]["tracks"].items():
            n = e["n"]
            conv = e.get("relax_converged")
            md.append(
                f"| {T} | `{t}` | {n} | {_fmt(e['reconstructed'], n)} | {_fmt(e['stable_SUN'], n)} | "
                f"{_fmt(e['metastable_SUN'], n)} | {e['stable_count']} | {e['unique']} | {e['novel']} | "
                f"{'–' if conv is None else f'{100*conv:.0f}%'} |"
            )
    md.append("")

    md.append("## How the budget is spent (from the rollouts)\n")
    md.append("| T | track | turns used (mean / max) | episodes hitting the budget | evaluate calls / episode | tool calls / episode | episodes with a submit call |")
    md.append("|---:|---|---:|---:|---:|---:|---:|")
    for T in arms:
        for t, e in summary["arms"][str(T)]["tracks"].items():
            s = e.get("rollouts")
            if not s:
                continue
            md.append(
                f"| {T} | `{t}` | {s['turns_mean']} / {s['turns_max']} | {100*s['hit_budget_frac']:.0f}% | "
                f"{s['evals_mean']} | {s['tool_calls_mean']} | {100*s['submit_call_frac']:.0f}% |"
            )
    md.append("")

    prop_rows = [
        f"| {T} | `{t}` | {_fmt(e['property']['hits'], e['property']['judged'])} | {_fmt(e['property']['sun_hits_per_1000'])} |"
        for T in arms for t, e in summary["arms"][str(T)]["tracks"].items() if e.get("property")
    ]
    if prop_rows:
        md.append("## Property-conditioned tracks (REF judge)\n")
        md.append("| T | track | hit rate | SUN∧hit / 1000 |\n|---:|---|---:|---:|")
        md.extend(prop_rows)
        md.append("")

    md.append("## Provenance\n")
    md.append("| T | run | max_turns recorded | env overrides |\n|---:|---|---:|---|")
    for T in arms:
        a = summary["arms"][str(T)]
        md.append(f"| {T} | `results/{NAME.format(T=T)}` | {a.get('max_turns_recorded')} | `{json.dumps(a.get('env_overrides'))}` |")
    md.append("")
    md.append("Points are 800 rollouts each: at 2–5 % S.U.N. that is 16–40 structures, so ±1 pp is the noise floor — read the trend, not adjacent differences.\n")
    return "\n".join(md), summary


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md, summary = build()
    (OUT_DIR / "RESULTS.md").write_text(md)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT_DIR.relative_to(REPO)}/RESULTS.md ({len(summary['arms'])} budget(s) with data)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
