#!/usr/bin/env python
"""LEGACY — builds results/RESULTS-legacy-200steps.md from the 200-step-protocol raw SUN JSON.

Superseded by evals/ (500/0.02 protocol, `evals/run.py report` ->
results/RESULTS.md). This generator only reads results directories WITHOUT a
protocol.json, i.e. the ones produced by scripts/eval_pipeline.sh, so the two
protocols never share a table.

One master file, regenerated from scratch each run, so adding a model is:

    bash scripts/judge_eval_run.sh <model-dir> <run-name>   # writes raw/*.json
    python scripts/build_results_tables.py                  # rebuilds RESULTS.md

Reads `results/<model>/raw/{reference,heldout}_<track>.json` — the output of
sun_from_eval.py run twice per track:
  reference_*  --judges equflashv2          (the TRAINING REWARD, not held out)
  heldout_*    --judges orb-mpa,eqv3        (held out; carries the consensus row)

The two-file split is not cosmetic: the consensus row must be computed over the
held-out judges ONLY. Running one pass with all three would fold the reward
model into the consensus and destroy the very gap the report exists to show.

Layout follows the standing reporting convention (memory:
results-reporting-convention): ST and MT always separate, per-judge columns,
base before teacher, headline = reward-vs-held-out gap.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
OUT = RESULTS / "RESULTS-legacy-200steps.md"

# Display order. Models not listed here are appended alphabetically, so a new
# checkpoint shows up without editing this file.
MODEL_ORDER = ["base", "teacher", "sft-st", "sft-mt", "rl-st", "rl-mt"]
MODEL_LABELS = {
    "base": "Qwen3.5-4B (base)",
    "teacher": "Gemini 3.1 Pro (teacher)",
    "sft-st": "SFT single-turn",
    "sft-mt": "SFT multi-turn",
    "rl-st": "RL single-turn",
    "rl-mt": "RL multi-turn",
}
ST_TRACKS = ["st_id", "st_ood", "st_uncond", "st_app"]
MT_TRACKS = ["mt_id", "mt_ood", "mt_uncond", "mt_app"]


# A pass whose relax requests mostly FAILED is not a poor result, it is a
# non-result: sun_from_eval scores a failed relax as "not stable", so a server
# restart mid-pass silently converts structures into non-discoveries. Measured
# 2026-08-10: reference_st_id failed 674/738 requests and reported 42 novel
# (5.2%); the identical rollouts re-judged gave 287 (35.9%). Nothing flagged
# it -- the poison signature only fires when EVERY structure fails.
MAX_FAILED_FRAC = float(os.environ.get("MATRL_MAX_FAILED_FRAC", "0.15"))

_SUPPRESSED: list[str] = []


def _failed_frac(entry: dict) -> float:
    relax = (entry.get("judge_timing") or {}).get("endpoints", {}).get("relax", {})
    req = relax.get("requests") or 0
    return (relax.get("failed_requests") or 0) / req if req else 0.0


def _first_entry(path: Path, suffix: str) -> dict | None:
    """Return the payload whose key ends with `suffix`, or None.

    Suppresses (returns None for) any pass that lost more than
    MAX_FAILED_FRAC of its relax requests, so a broken pass renders as an
    empty cell rather than a plausible-looking low number.
    """
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    for key, value in data.items():
        if key.endswith(suffix):
            frac = _failed_frac(value)
            if frac > MAX_FAILED_FRAC:
                _SUPPRESSED.append(
                    f"{path.parent.parent.name}/{path.name}{suffix}: "
                    f"{frac*100:.0f}% of relax requests failed — SUPPRESSED"
                )
                return None
            return value
    return None


def load_track(model_dir: Path, track: str) -> dict:
    """Collect every judge's view of one track into a flat dict."""
    raw = model_dir / "raw"
    return {
        "equflashv2": _first_entry(raw / f"reference_{track}.json", "::equflashv2"),
        "orb-mpa": _first_entry(raw / f"heldout_{track}.json", "::orb-mpa"),
        "eqv3": _first_entry(raw / f"heldout_{track}.json", "::eqv3"),
        "consensus": _first_entry(raw / f"heldout_{track}.json", "::consensus"),
    }


def _sun_cell(entry: dict | None) -> str:
    if not entry:
        return "–"
    n = entry.get("n") or 0
    sun = entry.get("SUN", 0)
    rate = (sun / n * 100) if n else 0.0
    return f"{sun} ({rate:.1f}%)"


def _consensus_cell(entry: dict | None) -> str:
    if not entry:
        return "–"
    n = entry.get("n") or 0
    unan = entry.get("sun_unanimous", 0)
    rate = (unan / n * 100) if n else 0.0
    return f"{unan} ({rate:.1f}%)"


def _rate(entry: dict | None, key: str = "SUN") -> float | None:
    if not entry:
        return None
    n = entry.get("n") or 0
    return (entry.get(key, 0) / n * 100) if n else None


def sun_table(model_dir: Path, tracks: list[str]) -> str:
    head = (
        "| track | n | equflashv2 (REF) | orb-mpa | eqv3 | held-out consensus |\n"
        "|---|---:|---:|---:|---:|---:|\n"
    )
    rows = []
    for track in tracks:
        data = load_track(model_dir, track)
        present = [v for v in data.values() if v]
        if not present:
            continue
        n = next((v.get("n") for v in present if v.get("n")), 0)
        rows.append(
            f"| `{track}` | {n} | {_sun_cell(data['equflashv2'])} | "
            f"{_sun_cell(data['orb-mpa'])} | {_sun_cell(data['eqv3'])} | "
            f"{_consensus_cell(data['consensus'])} |"
        )
    if not rows:
        return head + "| _(no data yet)_ | | | | | |\n"
    return head + "\n".join(rows) + "\n"


def gap_table(model_dir: Path, tracks: list[str]) -> str:
    head = (
        "| track | equflashv2 (reward) | held-out consensus | gap |\n"
        "|---|---:|---:|---:|\n"
    )
    rows = []
    for track in tracks:
        data = load_track(model_dir, track)
        ref = _rate(data["equflashv2"])
        con = _rate(data["consensus"], "sun_unanimous")
        if ref is None or con is None:
            continue
        rows.append(f"| `{track}` | {ref:.1f}% | {con:.1f}% | {ref - con:+.1f} pp |")
    if not rows:
        return ""
    return head + "\n".join(rows) + "\n"


def funnel_table(model_dir: Path, tracks: list[str], judge: str) -> str:
    """S/U/N funnel for one judge — shows WHERE candidates die."""
    head = (
        f"| track | reconstructed | stable@0.1 | unique | novel | SUN |\n"
        "|---|---:|---:|---:|---:|---:|\n"
    )
    rows = []
    for track in tracks:
        e = load_track(model_dir, track)[judge]
        if not e:
            continue
        rows.append(
            f"| `{track}` | {e.get('reconstructed', 0)} | {e.get('stable@0.1', 0)} | "
            f"{e.get('unique', 0)} | {e.get('novel', 0)} | {e.get('SUN', 0)} |"
        )
    if not rows:
        return ""
    return head + "\n".join(rows) + "\n"


def model_section(model_dir: Path) -> str:
    name = model_dir.name
    label = MODEL_LABELS.get(name, name)
    parts = [f"## {label}\n"]
    provenance = model_dir / "PROVENANCE.md"
    if provenance.is_file():
        parts.append(provenance.read_text().strip() + "\n")
    for title, tracks in (("Single-turn", ST_TRACKS), ("Multi-turn", MT_TRACKS)):
        parts.append(f"### {title}\n")
        parts.append(sun_table(model_dir, tracks))
        gap = gap_table(model_dir, tracks)
        if gap:
            parts.append(f"\n**Reward vs held-out gap ({title.lower()})**\n\n{gap}")
        funnel = funnel_table(model_dir, tracks, "equflashv2")
        if funnel:
            parts.append(
                f"\n<details><summary>S/U/N funnel — equflashv2 ({title.lower()})"
                f"</summary>\n\n{funnel}\n</details>\n"
            )
        parts.append("")
    return "\n".join(parts)


HEADER = """# MatRL eval results — LEGACY 200-step protocol

**Superseded.** These rows were judged at 200 relaxation steps / fmax 0.02 with
orb-mpa + eqv3 held out and stability at E_hull < 0.1 only. New evaluations use
`evals/` (500 steps, orb-mpa + esen, E_hull ≤ 0 headline) and land in
`results/RESULTS.md`; the two are not directly comparable.

Consolidated S.U.N. results across every evaluated model. **Regenerated by
`scripts/build_results_tables.py` — edit the raw JSON or the generator, not
this file.**

## How to read this

- **Single-turn and multi-turn are always separate.** They are different
  environments (MT gets 10 turns and 8 evaluation calls); merging them is
  meaningless.
- **`equflashv2` is the REFERENCE column, not a held-out judge.** It is the
  model the policy is rewarded against, so it is in-distribution by
  construction and will flatter the policy.
- **`orb-mpa` and `eqv3` are held out.** Neither ever rewarded the policy.
- **The held-out consensus is unanimous agreement between those two only.**
  With two judges, `need = 2//2+1 = 2`, so majority ≡ unanimous; `any` is the
  permissive bound.
- **The headline number is the gap** between the reference column and the
  held-out consensus. A large positive gap means discoveries the reward model
  credits do not survive judges that never paid for them — i.e. reward
  hacking. A small gap means the stability signal is real.
- SUN cells are `count (rate%)` over `n` rollouts.

## Caveats that apply to every row

- SUN requires stable **and** unique **and** novel. A zero can come from any
  of the three; read the funnel to see which. Structures that are stable but
  already in MP score zero — that is a novelty result, not a stability
  failure.
- Rates from truncated or smoke runs are **not** comparable to full-grid
  numbers and must not be mixed into these tables.
- `novel` is measured against the MP reference set for each batch's chemical
  systems, not against the training data.

"""

FOOTER = """
## Adding a new model

1. Run the eval grid → `runs/<run-name>/<track>/`.
2. Judge each track twice (reference and held-out are separate passes so the
   consensus excludes the reward model):

   ```
   .venv/bin/python scripts/sun_from_eval.py <st|mt>:runs/<run>/<track> \\
     --judges "equflashv2@http://127.0.0.1:8300" > results/<model>/raw/reference_<track>.json
   .venv/bin/python scripts/sun_from_eval.py <st|mt>:runs/<run>/<track> \\
     --judges "orb-mpa@http://127.0.0.1:8301,eqv3@http://127.0.0.1:8302" \\
     > results/<model>/raw/heldout_<track>.json
   ```

   (Strip everything before `=== FINAL ===` — `scripts/sun_one.sh` does this.)
3. Optionally add `results/<model>/PROVENANCE.md` — run name, date, n/r,
   checkpoint path. It is inlined verbatim under the model heading.
4. `python scripts/build_results_tables.py`

Add the directory name to `MODEL_ORDER` in the generator to control placement;
unlisted models are appended alphabetically.
"""


def main() -> None:
    models = sorted(
        p for p in RESULTS.iterdir()
        if p.is_dir() and (p / "raw").is_dir() and not (p / "protocol.json").is_file()
    )
    ordered = [RESULTS / m for m in MODEL_ORDER if (RESULTS / m) in models]
    ordered += [m for m in models if m not in ordered]

    body = "".join(model_section(m) + "\n" for m in ordered)
    if not ordered:
        body = "_No results yet._\n"
    OUT.write_text(HEADER + body + FOOTER)
    print(f"wrote {OUT} ({len(ordered)} model(s): {', '.join(m.name for m in ordered)})")


if __name__ == "__main__":
    main()

    if _SUPPRESSED:
        print("\n!! SUPPRESSED PASSES (not reported — re-run them):", file=sys.stderr)
        for line in _SUPPRESSED:
            print("   " + line, file=sys.stderr)
