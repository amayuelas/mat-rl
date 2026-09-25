#!/usr/bin/env python
"""MatRL evaluation — the one entrypoint.

    .venv/bin/python evals/run.py generate <name> --model <path|id> [--mode local|gemini|api|openrouter]
                                  [--tracks id,ood,uncond,bandgap,bulk] [--lineage st|mt|both]
                                  [--gpus 0,1] [--detach]
    .venv/bin/python evals/run.py judge    <name> [--tracks ...] [--judges orb-mpa,esen[,eqv3]] [--force]
    .venv/bin/python evals/run.py report
    .venv/bin/python evals/run.py status   <name>
    .venv/bin/python evals/run.py stop     <name>
    .venv/bin/python evals/run.py tracks   [--tracks ...] [--lineage ...]     # show what would run
    .venv/bin/python evals/run.py fleet                                        # which servers are up

<name> names both the run (runs/eval/<name>/) and the results directory
(results/<name>/). Read evals/README.md for the protocol.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from evals import fleet as fleet_mod  # noqa: E402
from evals import generate as gen  # noqa: E402
from evals import tracks as tracks_mod  # noqa: E402
from evals.protocol import load_protocol  # noqa: E402


def _log_to(path: Path):
    """Append to the run log; echo to the terminal only when there is one
    (a --detach child already has stdout redirected into that same log)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    echo = sys.stdout.isatty()

    def log(msg: str) -> None:
        line = f"[{datetime.now():%F %T}] {msg}"
        if echo:
            print(line, flush=True)
        with open(path, "a") as fh:
            fh.write(line + "\n")

    return log


def cmd_tracks(args) -> int:
    protocol = load_protocol(args.protocol)
    for t in tracks_mod.select(args.tracks, args.lineage, protocol):
        print(f"{t.name:<12} {t.env_id:<16} {json.dumps(t.env_args)}")
    return 0


def cmd_fleet(args) -> int:
    print(fleet_mod.describe(fleet_mod.discover()))
    return 0


def cmd_generate(args) -> int:
    protocol = load_protocol(args.protocol)
    env_overrides = json.loads(args.env_args) if args.env_args else None
    if env_overrides is not None and not isinstance(env_overrides, dict):
        raise SystemExit("--env-args must be a JSON object")
    tracks = tracks_mod.select(
        args.tracks, args.lineage, protocol,
        n_prompts=args.n_prompts, row_offset=args.row_offset,
        max_turns=args.max_turns, env_overrides=env_overrides,
    )
    if args.detach:
        # Re-exec ourselves in a new session so the shell can go away; the
        # child records its process groups for `stop`.
        argv = [a for a in sys.argv if a != "--detach"]
        log = gen.run_dir(args.name) / "generate.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, *argv], stdout=open(log, "ab"), stderr=subprocess.STDOUT,
            start_new_session=True, cwd=str(REPO),
        )
        with open(gen.run_dir(args.name) / "pgids", "a") as fh:
            fh.write(f"{os.getpgid(proc.pid)} generate\n")
        print(f"detached: pid {proc.pid}, log {log}\n  status: evals/run.py status {args.name}")
        return 0
    log = _log_to(gen.run_dir(args.name) / "generate.log")
    log(f"protocol {protocol.name} ({protocol.digest}); tracks {[t.name for t in tracks]}")
    failed = gen.generate(
        args.name, model=args.model, mode=args.mode, tracks=tracks, protocol=protocol,
        gpus=args.gpus, vllm_port=args.vllm_port, mem_util=args.gpu_mem_util,
        thinking=not args.no_thinking, xml_reasoning=not args.no_xml_reasoning,
        n_prompts=args.n_prompts, row_offset=args.row_offset,
        max_concurrent=args.max_concurrent,
        sampling_args=json.loads(args.sampling_args) if args.sampling_args else None,
        max_turns=args.max_turns, env_overrides=env_overrides,
        resume=args.resume, log=log,
    )
    return 1 if failed else 0


def cmd_judge(args) -> int:
    from evals import judge as judge_mod

    protocol = load_protocol(args.protocol)
    log = _log_to(gen.run_dir(args.name) / "judge.log")
    tracks = [t.name for t in tracks_mod.select(args.tracks, args.lineage, protocol)] if (args.tracks or args.lineage) else None
    judges = [j.strip() for j in args.judges.split(",") if j.strip()] if args.judges else None
    if args.reference_only and judges:
        raise SystemExit("--reference-only and --judges are mutually exclusive")
    asyncio.run(judge_mod.judge_run(
        args.name, protocol, tracks=tracks, judges=judges, force=args.force,
        allow_failed=args.allow_failed, log=log, export_n=args.export_n,
        reference_only=args.reference_only,
    ))
    if not args.no_report:
        from evals import report

        print(f"wrote {report.build()}")
    return 0


def cmd_rescore(args) -> int:
    from evals import judge as judge_mod

    protocol = load_protocol(args.protocol)
    log = _log_to(gen.run_dir(args.name) / "judge.log")
    tracks = [t.strip() for t in args.tracks.split(",")] if args.tracks else None
    judge_mod.rescore_run(args.name, protocol, tracks=tracks, log=log)
    if not args.no_report:
        from evals import report

        print(f"wrote {report.build()}")
    return 0


def cmd_report(args) -> int:
    from evals import report

    print(f"wrote {report.build()}")
    return 0


def cmd_status(args) -> int:
    print(gen.status(args.name))
    return 0


def cmd_stop(args) -> int:
    print(gen.stop(args.name))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evals/run.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", default=None, help="protocol TOML (default: evals/protocol.toml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def track_args(sp):
        sp.add_argument("--tracks", default=None, help=f"comma list of {', '.join(tracks_mod.FAMILIES)} (default: all)")
        sp.add_argument("--lineage", default=None, help="st | mt | both (default: both)")

    sp = sub.add_parser("tracks", help="print the tracks a selection expands to")
    track_args(sp); sp.set_defaults(fn=cmd_tracks)

    sp = sub.add_parser("fleet", help="show the MLIP / band-gap servers that are up")
    sp.set_defaults(fn=cmd_fleet)

    sp = sub.add_parser("generate", help="generate rollouts for the selected tracks")
    sp.add_argument("name")
    sp.add_argument("--model", required=True, help="local weights path / HF id, or API model id")
    sp.add_argument("--mode", default="local", choices=gen.MODES)
    track_args(sp)
    sp.add_argument("--gpus", default="0", help="GPU ids for vLLM; several = tensor-parallel (local mode)")
    sp.add_argument("--vllm-port", type=int, default=8313)
    sp.add_argument("--gpu-mem-util", type=float, default=0.85)
    sp.add_argument("--no-thinking", action="store_true", help="disable the thinking channel (legacy v6 protocol)")
    sp.add_argument("--no-xml-reasoning", action="store_true",
                    help="drop the <reasoning>-XML instruction from the MT prompt (models trained r8+ with MATRL_XML_REASONING=0)")
    sp.add_argument("--n-prompts", type=int, default=None,
                    help="prompts per track, overriding the protocol (x rollouts_per_prompt = rollouts); recorded in the manifest")
    sp.add_argument("--row-offset", type=int, default=0,
                    help="skip this many eval rows before the first prompt, so this run COMPLEMENTS "
                         "an earlier one instead of repeating it (--row-offset 100 --n-prompts 25 "
                         "adds prompts 100-124 to an existing 100-prompt track); recorded per track")
    sp.add_argument("--max-concurrent", type=int, default=None,
                    help="cap on in-flight rollouts per track (vf-eval -c)")
    sp.add_argument("--max-turns", type=int, default=None,
                    help="multi-turn episode budget, overriding the protocol's (turn-limit ablation, "
                         "ablations/turn_limit); recorded per track in the manifest — name the run after it")
    sp.add_argument("--env-args", default=None,
                    help="JSON object of extra environment arguments merged into every track "
                         "(e.g. '{\"final_turn_propose_hint\": true}' for policies trained with it); recorded in the manifest")
    sp.add_argument("--sampling-args", default=None,
                    help="JSON merged into vf-eval --sampling-args, e.g. an OpenRouter reasoning limit "
                         "'{\"extra_body\": {\"reasoning\": {\"effort\": \"medium\"}}}'; recorded in the manifest")
    sp.add_argument("--resume", action="store_true", help="skip tracks already complete in this run")
    sp.add_argument("--detach", action="store_true", help="run in the background (see status / stop)")
    sp.set_defaults(fn=cmd_generate)

    sp = sub.add_parser("judge", help="relax + score generated structures with the judge fleet")
    sp.add_argument("name")
    track_args(sp)
    sp.add_argument("--judges", default=None, help="held-out judges to use (default: protocol heldout list)")
    sp.add_argument("--reference-only", action="store_true",
                    help="score with the training reward (REF) only — no held-out judges, no consensus. "
                         "For quick internal comparisons (ablations); never for a headline number")
    sp.add_argument("--force", action="store_true", help="re-judge tracks that already have results")
    sp.add_argument("--allow-failed", action="store_true", help="judge tracks whose generation was marked failed")
    sp.add_argument("--export-n", type=int, default=None,
                    help="also export exactly N structures per file to structures/genbench_n<N>/ (first N in rollout order)")
    sp.add_argument("--no-report", action="store_true")
    sp.set_defaults(fn=cmd_judge)

    sp = sub.add_parser("rescore", help="recompute S.U.N. from a judged run's exported relaxed structures (no relaxing)")
    sp.add_argument("name")
    sp.add_argument("--tracks", default=None, help="comma list of track names, e.g. mt_id,mt_ood (default: all judged)")
    sp.add_argument("--no-report", action="store_true")
    sp.set_defaults(fn=cmd_rescore)

    sp = sub.add_parser("report", help="rebuild results/RESULTS.md")
    sp.set_defaults(fn=cmd_report)

    sp = sub.add_parser("status", help="where a run is"); sp.add_argument("name"); sp.set_defaults(fn=cmd_status)
    sp = sub.add_parser("stop", help="kill every process group of a run"); sp.add_argument("name"); sp.set_defaults(fn=cmd_stop)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
