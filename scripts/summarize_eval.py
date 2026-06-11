"""Append a vf-eval run to report-results/eval_summary.csv and print its md rows.

Usage:
    python scripts/summarize_eval.py <results.jsonl> --id st_id_gpt54 \
        --model gpt-5.4 --notes "single-turn, mp20:val, rubric v4"

Computes the eval_summary table columns from per-rollout records: weighted
reward mean/std, per-component means (unweighted), pass@k / pass^k on
validity, truncation, token usage, and generation timing. Markdown rows are
printed for manual paste into eval_summary.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

CSV_PATH = Path(__file__).resolve().parent.parent / "report-results" / "eval_summary.csv"


def _mean(xs: list[float]) -> float:
    return statistics.mean(xs) if xs else float("nan")


def _std(xs: list[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def summarize(path: Path) -> dict:
    rows = [json.loads(line) for line in path.open() if line.strip()]
    by_example: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_example[r["example_id"]].append(r)

    n = len(by_example)
    r_per = max(len(v) for v in by_example.values())

    def metric(name: str) -> list[float]:
        return [float(r["metrics"].get(name, 0.0)) for r in rows]

    def pass_at(k: int) -> float:
        return _mean(
            [
                1.0 if any(float(x["metrics"]["validity_reward"]) == 1.0 for x in v[:k]) else 0.0
                for v in by_example.values()
            ]
        )

    def pass_caret(k: int) -> float:
        return _mean(
            [
                1.0 if all(float(x["metrics"]["validity_reward"]) == 1.0 for x in v[:k]) else 0.0
                for v in by_example.values()
            ]
        )

    rewards = [float(r["reward"]) for r in rows]
    # Errored rollouts can lack token_usage/timing; exclude them from those
    # averages (they still count in rewards/metrics).
    tok_rows = [r for r in rows if "token_usage" in r]
    gen_times = [
        float(r["timing"]["generation"]["duration"])
        for r in rows
        if r.get("timing", {}).get("generation")
    ] or [0.0]
    return {
        "n": n,
        "r": r_per,
        "reward_mean": _mean(rewards),
        "reward_std": _std(rewards),
        "format_mean": _mean(metric("format_reward_func")),
        "validity_mean": _mean(metric("validity_reward")),
        "validity_std": _std(metric("validity_reward")),
        "stability_mean": _mean(metric("stability_reward")),
        "stability_std": _std(metric("stability_reward")),
        "novelty_mean": _mean(metric("novelty_reward")),
        "novelty_std": _std(metric("novelty_reward")),
        "mace_mean": _mean(metric("mace_consistency")),
        "mace_std": _std(metric("mace_consistency")),
        "uniq_mean": _mean(metric("group_diversity_reward")),
        "uniq_std": _std(metric("group_diversity_reward")),
        "submission_mean": _mean(metric("submission_reward")),
        "efficiency_mean": _mean(metric("efficiency_reward")),
        "pass_at_1": pass_at(1),
        "pass_at_2": pass_at(2),
        "pass_at_4": pass_at(4),
        "pass_caret_1": pass_caret(1),
        "pass_caret_2": pass_caret(2),
        "pass_caret_4": pass_caret(4),
        "truncation_rate": _mean([1.0 if r.get("is_truncated") else 0.0 for r in rows]),
        "output_tokens_avg": _mean([float(r["token_usage"]["output_tokens"]) for r in tok_rows]),
        "input_tokens_avg": _mean([float(r["token_usage"]["input_tokens"]) for r in tok_rows]),
        "gen_time_mean_s": round(_mean(gen_times)),
        "gen_time_max_s": round(max(gen_times)),
        "num_turns_mean": _mean(metric("num_turns")),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--csv", type=Path, default=CSV_PATH)
    args = ap.parse_args()

    s = summarize(args.results)

    with args.csv.open() as f:
        header = next(csv.reader(f))
    row = {"id": args.id, "model": args.model, "notes": args.notes}
    for col in header:
        if col in s:
            v = s[col]
            row[col] = f"{v:.3f}" if isinstance(v, float) else v
    with args.csv.open("a", newline="") as f:
        csv.DictWriter(f, fieldnames=header).writerow({c: row.get(c, "") for c in header})

    f3 = lambda k: f"{s[k]:.3f}"
    print(f"appended to {args.csv}")
    print("\nheadline md row:")
    print(
        f"| `{args.id}` | `{args.model}` | {s['reward_mean']:.3f} ± {s['reward_std']:.2f} "
        f"| {f3('format_mean')} | {f3('validity_mean')} | {f3('stability_mean')} "
        f"| {f3('novelty_mean')} | {f3('mace_mean')} | {f3('uniq_mean')} "
        f"| {f3('submission_mean')} | {f3('efficiency_mean')} |"
    )
    print("\npass md row:")
    print(
        f"| `{args.id}` | {f3('pass_at_1')} | {f3('pass_at_2')} | {f3('pass_at_4')} "
        f"| {f3('pass_caret_1')} | {f3('pass_caret_2')} | {f3('pass_caret_4')} |"
    )
    print("\ninference md row:")
    print(
        f"| `{args.id}` | {s['gen_time_mean_s']} s (max {s['gen_time_max_s']} s) "
        f"| {s['output_tokens_avg']:.0f} | {s['truncation_rate']:.0%} | {s['input_tokens_avg']:.0f} |"
    )
    print(f"\nnum_turns mean: {s['num_turns_mean']:.2f}")


if __name__ == "__main__":
    main()
