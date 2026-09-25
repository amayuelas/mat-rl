"""Stage 3 — results/RESULTS.md from results/<model>/raw/*.json.

Regenerated from scratch every time; never hand-edit the output. Only result
directories carrying a protocol.json are included, grouped by protocol, so a
table never mixes relax protocols. Legacy (200-step) results stay in
results/RESULTS-legacy-200steps.md.

Reporting convention (memory: results-reporting-convention):
  - single-turn and multi-turn are ALWAYS separate tables
  - one column per judge; the training reward is labelled REF, never held out
  - held-out consensus = unanimous over the held-out judges
  - headline = the gap between REF and the held-out consensus
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals.protocol import REPO, read_stamp
from evals.tracks import FAMILIES, FAMILY_DESCRIPTIONS

RESULTS = REPO / "results"
OUT = RESULTS / "RESULTS.md"

# Display order; unlisted models are appended alphabetically.
MODEL_ORDER = ["base", "teacher", "sft-st", "sft-mt", "rl-st", "rl-mt"]
MODEL_LABELS = {
    "base": "Qwen3.5-4B (base)",
    "teacher": "Gemini (teacher)",
    "sft-st": "SFT single-turn",
    "sft-mt": "SFT multi-turn",
    "rl-st": "RL single-turn",
    "rl-mt": "RL multi-turn",
}


def _load(model_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in sorted((model_dir / "raw").glob("*.json")):
        try:
            out[f.stem] = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
    return out


def _pct(count: int | None, n: int | None) -> str:
    if count is None or not n:
        return "–"
    return f"{count} ({100 * count / n:.1f}%)"


def _judge(result: dict, backend: str) -> dict | None:
    e = (result.get("judges") or {}).get(backend)
    if not e or e.get("suppressed"):
        return None
    return e


def _sun(result: dict, backend: str, key: str) -> int | None:
    e = _judge(result, backend)
    return None if e is None else e[key]["SUN"]


def _consensus(result: dict, key: str) -> int | None:
    c = (result.get("consensus") or {}).get(key)
    return None if not c else c["SUN_unanimous"]


def _tracks_of(results: dict[str, dict], lineage: str) -> list[dict]:
    rows = [r for r in results.values() if r.get("lineage") == lineage and not r.get("submit_fallback")]
    return sorted(rows, key=lambda r: FAMILIES.index(r["family"]) if r["family"] in FAMILIES else 99)


def sun_table(results: list[dict], ref: str, heldout: list[str], key: str) -> str:
    head = "| track | n | recon. | " + f"{ref} (REF) | " + " | ".join(heldout) + " | held-out consensus |\n"
    head += "|---|---:|---:|" + "---:|" * (len(heldout) + 2) + "\n"
    rows = []
    for r in results:
        n = r["n"]
        cells = [_pct(_sun(r, ref, key), n)] + [_pct(_sun(r, j, key), n) for j in heldout]
        rows.append(f"| `{r['track']}` | {n} | {r['reconstructed']} | " + " | ".join(cells) + f" | {_pct(_consensus(r, key), n)} |")
    return head + ("\n".join(rows) + "\n" if rows else "| _(no data)_ |\n")


def gap_table(results: list[dict], ref: str, key: str) -> str:
    rows = []
    for r in results:
        n = r["n"]
        a, c = _sun(r, ref, key), _consensus(r, key)
        if a is None or c is None or not n:
            continue
        rows.append(f"| `{r['track']}` | {100*a/n:.1f}% | {100*c/n:.1f}% | {100*(a-c)/n:+.1f} pp |")
    if not rows:
        return ""
    return f"| track | {ref} (reward) | held-out consensus | gap |\n|---|---:|---:|---:|\n" + "\n".join(rows) + "\n"


def funnel_table(results: list[dict], judges: list[str]) -> str:
    head = "| track | judge | recon. | stable ≤0 | stable <0.1 | unique | novel | SUN ≤0 | SUN <0.1 | relax converged |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    rows = []
    for r in results:
        for j in judges:
            e = _judge(r, j)
            if e is None:
                continue
            conv = e["relax"].get("converged_frac")
            rows.append(
                f"| `{r['track']}` | {j} | {e['reconstructed']} | {e['stable']['stable']} | {e['metastable']['stable']} | "
                f"{e['stable']['unique']} | {e['stable']['novel']} | {e['stable']['SUN']} | {e['metastable']['SUN']} | "
                f"{'–' if conv is None else f'{100*conv:.0f}%'} |"
            )
    return head + "\n".join(rows) + "\n" if rows else ""


def property_table(results: list[dict], ref: str, heldout: list[str]) -> str:
    """bandgap / bulk tracks: hit rates on each judge's geometry, per condition."""
    head = ("| track | condition | n | reward hit (REF, rollout) | " + " | ".join(f"hit {j}" for j in heldout)
            + " | SUN∧hit " + " / ".join(heldout) + " | consensus /1000 | base rate | lift (" + heldout[0] + ") |\n")
    head += "|---|---|---:|---:|" + "---:|" * len(heldout) + "---:|---:|---:|---:|\n"
    rows = []
    for r in results:
        if not r.get("property"):
            continue
        first = _judge(r, heldout[0])
        if first is None or "property" not in first:
            continue
        conds = list(first["property"]["per_condition"])
        n = r["n"]
        # overall row, then one per condition
        for label in ["all", *conds]:
            def pick(backend: str) -> dict | None:
                e = _judge(r, backend)
                if e is None or "property" not in e:
                    return None
                p = e["property"]
                return p if label == "all" else p["per_condition"].get(label)
            fp = pick(heldout[0])
            if fp is None:
                continue
            n_c = n if label == "all" else fp["n"]
            rp = pick(ref)
            ref_hit = "–"
            if rp is not None:
                if label == "all":
                    ref_hit = "–" if rp.get("reward_hit_rate") is None else f"{100*rp['reward_hit_rate']:.1f}%"
                elif rp.get("reward_n"):
                    ref_hit = f"{100*rp['reward_hits']/rp['reward_n']:.1f}%"
            hit_cells = []
            sun_cells = []
            for j in heldout:
                p = pick(j)
                if p is None:
                    hit_cells.append("–"); sun_cells.append("–"); continue
                judged = p.get("n_conditioned") if label == "all" else p.get("judged")
                hit_cells.append(_pct(p["hits"], judged))
                sun_cells.append(str(p["sun_hits"]))
            if label == "all":
                cons = (r.get("consensus") or {}).get("property") or {}
                per1000 = cons.get("sun_hits_unanimous_per_1000")
                base, lift = fp.get("base_rate"), fp.get("lift")
            else:
                per1000 = None
                base = None
                lift = None
            rows.append(
                f"| `{r['track']}` | {label} | {n_c} | {ref_hit} | " + " | ".join(hit_cells) + " | "
                + " / ".join(sun_cells) + f" | {'–' if per1000 is None else per1000} | "
                + f"{'–' if base is None else f'{100*base:.1f}%'} | {'–' if lift is None else lift} |"
            )
    return head + "\n".join(rows) + "\n" if rows else ""


def model_section(model_dir: Path, ref: str, heldout: list[str]) -> str:
    name = model_dir.name
    results = _load(model_dir)
    manifest = {}
    mf = model_dir / "manifest.json"
    if mf.is_file():
        try:
            manifest = json.loads(mf.read_text())
        except (OSError, json.JSONDecodeError):
            manifest = {}
    parts = [f"## {MODEL_LABELS.get(name, name)}\n"]
    if manifest:
        tr = manifest.get("tracks") or {}
        n_ok = sum(1 for t in tr.values() if t.get("status") == "ok")
        parts.append(
            f"**Model:** `{manifest.get('model')}` · **mode:** {manifest.get('mode')} · "
            f"**run:** `runs/eval/{manifest.get('name')}` · **generated:** {str(manifest.get('started', ''))[:10]} · "
            f"tracks ok: {n_ok}/{len(tr)}\n"
        )
        # S.U.N. uniqueness changed 2026-09-24 (one representative per class,
        # was "matches nothing else"): a track judged before that and never
        # rescored undercounts SUN and must not be compared with fixed rows.
        stale = sorted(t for t, r in _load(model_dir).items()
                       if not t.endswith("_fb") and "uniqueness" not in r)
        if stale:
            parts.append(
                f"> ⚠ **Old S.U.N. uniqueness rule** on {', '.join(f'`{t}`' for t in stale)}: every copy of a "
                "repeated structure was dropped, so SUN is undercounted vs the fixed rows. "
                "`evals/run.py rescore` (needs exported structures) or `judge --force` fixes it.\n"
            )
        # Deviations from the protocol's episode budget / env args (turn-limit
        # ablation): say so in the section, or the row reads as a protocol run.
        mt_over = manifest.get("max_turns")
        env_over = manifest.get("env_overrides")
        if mt_over is not None or env_over:
            bits = []
            if mt_over is not None:
                bits.append(f"**max_turns override:** {mt_over} (protocol default in `evals/protocol.toml`)")
            if env_over:
                bits.append(f"**env overrides:** `{json.dumps(env_over, sort_keys=True)}`")
            parts.append("⚠ NOT a protocol-default run — " + " · ".join(bits) + ". Compare only within its ablation.\n")
    suppressed = [f"{t}/{j}: {e['suppressed']}" for t, r in results.items() for j, e in (r.get("judges") or {}).items() if e.get("suppressed")]
    if suppressed:
        parts.append("**Suppressed passes (re-run):** " + "; ".join(suppressed) + "\n")
    judges = [ref, *heldout]
    for title, lineage in (("Single-turn", "st"), ("Multi-turn", "mt")):
        rows = _tracks_of(results, lineage)
        if not rows:
            continue
        parts.append(f"### {title}\n")
        parts.append("**S.U.N. at E_hull ≤ 0 (headline, PLaID++ 'stable')**\n\n" + sun_table(rows, ref, heldout, "stable"))
        gap = gap_table(rows, ref, "stable")
        if gap:
            parts.append(f"\n**Reward vs held-out gap ({title.lower()}, E_hull ≤ 0)**\n\n{gap}")
        parts.append("\n<details><summary>S.U.N. at E_hull &lt; 0.1 (metastable)</summary>\n\n" + sun_table(rows, ref, heldout, "metastable") + "\n</details>\n")
        funnel = funnel_table(rows, judges)
        if funnel:
            parts.append("\n<details><summary>S/U/N funnel per judge, with relax convergence</summary>\n\n" + funnel + "\n</details>\n")
        prop = property_table(rows, ref, heldout)
        if prop:
            parts.append(f"\n**Property-conditioned tracks ({title.lower()})** — hit = predicted property inside the prompt's condition, on that judge's relaxed geometry; SUN∧hit = the PLaID++ quantity\n\n" + prop)
        fbs = [r for r in results.values() if r.get("lineage") == lineage and r.get("submit_fallback")]
        if fbs:
            parts.append("\n<details><summary>Multi-turn last-proposed fallback (diagnostic: submit rate was low)</summary>\n\n" + sun_table(fbs, ref, heldout, "stable") + "\n</details>\n")
        parts.append("")
    return "\n".join(parts)


def header(protocol_name: str, stamp: dict, ref: str, heldout: list[str]) -> str:
    p = stamp.get("protocol", {})
    relax, stab, samp = p.get("relax", {}), p.get("stability", {}), p.get("sampling", {})
    families = "\n".join(f"- `{f}` — {FAMILY_DESCRIPTIONS[f]}" for f in FAMILIES)
    return f"""# MatRL eval results — protocol `{protocol_name}`

Regenerated by `evals/run.py report` — edit `evals/` or the raw JSON, never this file.
Protocol: `evals/protocol.toml` (digest `{stamp.get('digest')}`). Legacy 200-step results: `results/RESULTS-legacy-200steps.md`.

**Protocol in one line:** every structure relaxed {relax.get('steps')} steps / fmax {relax.get('fmax')} ({relax.get('optimizer')}) by each judge;
E_hull against the frozen MP-2023-02 hull with MP2020 corrections; stable ≤ {stab.get('stable_ev_per_atom')}, metastable < {stab.get('metastable_ev_per_atom')};
n = {samp.get('n_prompts')} prompts × {samp.get('rollouts_per_prompt')} rollouts per track.

## How to read this

- **Single-turn and multi-turn are always separate.** Different environments; merging them is meaningless.
- **`{ref}` is the REFERENCE column, not a held-out judge.** It is the training reward — in-distribution by construction.
- **`{'`, `'.join(heldout)}` are held out**; the consensus is unanimous agreement between them only.
- **The headline is the gap** between the reference and the held-out consensus. A large positive gap = discoveries the
  reward credits do not survive judges that never paid for them (reward hacking). A small gap = the signal is real.
- SUN = stable ∧ unique-in-batch ∧ novel-vs-MP, deduplicated. `recon.` = rollouts that produced a structure
  (multi-turn: an explicit `submit`). Cells are `count (rate%)` over `n` rollouts.
- `relax converged` = fraction of relaxes whose final max force met fmax before the step cap. If this is low the
  step cap, not the physics, is deciding stability.
- Property tracks: `hit` = predicted property inside the prompt's condition on the judge's relaxed geometry;
  `SUN∧hit` per 1000 samples is the PLaID++-comparable count; `lift` = hit rate / MP-20 base rate of the same conditions.

Tracks:
{families}

"""


def build(out: Path = OUT) -> Path:
    groups: dict[tuple[str, str], list[Path]] = defaultdict(list)
    stamps: dict[tuple[str, str], dict] = {}
    for d in sorted(p for p in RESULTS.iterdir() if p.is_dir() and (p / "raw").is_dir()):
        stamp = read_stamp(d)
        if not stamp:
            continue  # legacy layout: reported by scripts/build_results_tables.py
        key = (stamp.get("name", "?"), stamp.get("digest", "?"))
        groups[key].append(d)
        stamps[key] = stamp
    body = []
    for key, dirs in groups.items():
        stamp = stamps[key]
        judges = stamp.get("protocol", {}).get("judges", {})
        ref = judges.get("reference", "equflashv2")
        # Columns = the held-out judges that actually judged something in
        # this group (a run judged with an optional judge standing in for an
        # unavailable one must show that column, not an empty one), in the
        # protocol's heldout-then-optional order.
        present: set[str] = set()
        for d in dirs:
            for r in _load(d).values():
                present.update(j for j, e in (r.get("judges") or {}).items() if e.get("role") == "heldout")
        order = list(judges.get("heldout", [])) + list(judges.get("optional", []))
        heldout = [j for j in order if j in present] + sorted(present - set(order))
        if not heldout:
            heldout = list(judges.get("heldout", []))
        ordered = [d for m in MODEL_ORDER for d in dirs if d.name == m]
        ordered += [d for d in dirs if d not in ordered]
        body.append(header(key[0], stamp, ref, heldout))
        body.extend(model_section(d, ref, heldout) + "\n" for d in ordered)
    if not body:
        body = ["# MatRL eval results\n\n_No results under the current protocol yet._\n"]
    out.write_text("".join(body))
    return out
