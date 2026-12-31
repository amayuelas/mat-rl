#!/usr/bin/env python
"""Turn-limit ablation summary: one model, one row per turn budget T.

    .venv/bin/python ablations/turn_limit/aggregate.py                    # --suite rl
    .venv/bin/python ablations/turn_limit/aggregate.py --suite gemini31

Reads results/<run>/ (raw/mt_*.json + manifest) and the rollouts in
runs/eval/<run>/<track>/ (turns actually used, tool calls), writes

    <out>/RESULTS.md     the table
    <out>/summary.json   the same numbers (plot.py reads it)

One arm set (SUITES below) per --out, because a table may only compare budgets
of ONE model. A suite is a run-name template (``{T}`` is the budget) plus any
aliases — a budget whose arm was generated outside the ablation. The teacher's
protocol eval already IS its T=10 arm (same model, track, prompt, protocol and
budget), so re-running it would only buy a second sample of a point we have.
Every field can still be overridden on the command line.

Missing T render as absent, so this can be run at any point of the chain.
All eval numbers are the REFERENCE judge (equflashv2, the training reward) —
an internal comparison across T, not the held-out headline.
"""

from __future__ import annotations

import argparse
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
LABEL = "the final RL model"
SUITES: dict[str, dict[str, Any]] = {
    "rl": {
        "name": NAME, "label": LABEL, "arms": "2,5,10,20", "alias": [],
        "tracks": ",".join(TRACKS), "out": "report-results/ablations/turn_limit",
        "stem": "", "legend": "SFT+RL (ours)", "color": "#0072B2",
    },
    "gemini31": {
        "name": "abl-turns-T{T}-gemini31", "label": "the Gemini 3.1 Pro teacher",
        "arms": "2,5,10,20", "alias": ["10=teacher-gemini31"],
        "tracks": "mt_ood", "out": "report-results/ablations/turn_limit",
        "stem": "_gemini31", "legend": "Gemini 3.1 Pro", "color": "#D55E00",
    },
}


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


def _rollout_stats(run: str, track: str) -> dict[str, Any] | None:
    files = list((EVAL / run / track).rglob("results.jsonl"))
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


def _load_T(run: str, tracks: tuple[str, ...] = TRACKS) -> dict[str, Any] | None:
    d = RESULTS / run
    if not (d / "raw").is_dir():
        return None
    out: dict[str, Any] = {"run": run, "tracks": {}, "manifest": {}}
    mf = d / "manifest.json"
    if mf.is_file():
        out["manifest"] = json.loads(mf.read_text())
    for t in tracks:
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
            "rollouts": _rollout_stats(run, t),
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


def build(runs: dict[int, str], label: str = LABEL, tracks: tuple[str, ...] = TRACKS) -> tuple[str, dict[str, Any]]:
    summary: dict[str, Any] = {"generated": datetime.now().isoformat(timespec="seconds"), "reference_judge": REF, "label": label, "arms": {}}
    for T, run in sorted(runs.items()):
        a = _load_T(run, tracks)
        if a:
            summary["arms"][str(T)] = a
    arms = [int(k) for k in summary["arms"]]
    models = {a.get("model") for a in summary["arms"].values()}

    md = [
        f"# Turn-limit ablation (Ablation 2): {label} evaluated at different episode budgets T\n",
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
        md.append(f"| {T} | `results/{a['run']}` | {a.get('max_turns_recorded')} | `{json.dumps(a.get('env_overrides'))}` |")
    md.append("")
    md.append("Points are 800 rollouts each: at 2–5 % S.U.N. that is 16–40 structures, so ±1 pp is the noise floor — read the trend, not adjacent differences.\n")
    return "\n".join(md), summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=sorted(SUITES), default="rl", help="which arm set (default: rl)")
    ap.add_argument("--arms", help="turn budgets, comma separated")
    ap.add_argument("--name", help="run-name template; {T} is the budget")
    ap.add_argument("--alias", action="append", metavar="T=RUN",
                    help="use RUN as budget T's arm instead of the template (repeatable)")
    ap.add_argument("--label", help="how the arm set is named in the title")
    ap.add_argument("--tracks", help="tracks to table, comma separated — an aliased arm may carry more than the ablation ran")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    suite = SUITES[args.suite]
    for k in ("arms", "name", "alias", "label", "tracks", "out"):
        if getattr(args, k) is None:
            setattr(args, k, suite[k])
    args.out = Path(args.out)

    runs = {int(t): args.name.format(T=int(t)) for t in args.arms.split(",") if t.strip()}
    for a in args.alias:
        T, _, run = a.partition("=")
        if not run:
            raise SystemExit(f"--alias wants T=RUN, got {a!r}")
        runs[int(T)] = run

    out_dir = args.out if args.out.is_absolute() else REPO / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = suite["stem"]
    md, summary = build(runs, args.label, tuple(t.strip() for t in args.tracks.split(",") if t.strip()))
    (out_dir / f"RESULTS{stem}.md").write_text(md)
    (out_dir / f"summary{stem}.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {out_dir}/RESULTS{stem}.md ({len(summary['arms'])} budget(s) with data)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
