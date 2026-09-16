# evals/ — model evaluation

One protocol (`protocol.toml`), one CLI (`run.py`), three stages:

```
generate  →  judge  →  report
rollouts     relax+score    results/RESULTS.md
runs/eval/<name>/<track>/   results/<name>/raw/<track>.json
```

## Quick start

```bash
# 0. fleet (once per machine): training reward + held-out judges + band-gap head
bash scripts/run_mlip_servers.sh --backends equflashv2,orb-mpa,esen,bandgap --gpus 7,6,5,7
.venv/bin/python evals/run.py fleet                 # what is up

# 1. see what a selection expands to
.venv/bin/python evals/run.py tracks --tracks id,ood,bulk --lineage mt

# 2. generate (local vLLM model or API model)
.venv/bin/python evals/run.py generate rl-mt-r9 --model runs/rl/qwen35_mt_r9/weights/step_200 \
    --tracks id,ood,uncond,bandgap,bulk --lineage mt --gpus 0,1 --detach
.venv/bin/python evals/run.py generate teacher --model gemini-3.1-pro-preview --mode gemini --detach
# OpenRouter models; --sampling-args is recorded in the manifest (not the protocol stamp).
# Reasoning models can spend the whole 16k completion cap thinking: limit them with
# reasoning.effort (reasoning.max_tokens is ignored for GLM-5.3) and pin the provider.
.venv/bin/python evals/run.py generate glm53-flash --model z-ai/glm-5.3-flash --mode openrouter \
    --tracks id,ood --lineage mt --no-xml-reasoning \
    --sampling-args '{"extra_body": {"reasoning": {"effort": "medium"}, "provider": {"order": ["z-ai"], "allow_fallbacks": false}}}' --detach
.venv/bin/python evals/run.py status rl-mt-r9      # / stop

# 3. judge (rebuilds the report when done)
.venv/bin/python evals/run.py judge rl-mt-r9

# 4. report only
.venv/bin/python evals/run.py report
```

### Exporting structures for an external benchmark (LeMat-GenBench)

`judge` always writes each track's structures to `results/<name>/structures/`:
`<track>_generated.csv` (as the model produced them) and
`<track>_relaxed_<judge>.csv` (after that judge's protocol relax), with a
`structure` column of pymatgen JSON — the format `run_benchmarks.py --csv` reads.
GenBench scores structures as submitted and uses exactly 2,500 per model:

```bash
# 320 x 8 = 2560 rollouts, so >= 2500 survive strict multi-turn reconstruction
.venv/bin/python evals/run.py generate rl-mt-uncond-2500 --model <weights> \
    --tracks uncond --lineage mt --n-prompts 320 --max-concurrent 64 --no-xml-reasoning --detach
.venv/bin/python evals/run.py judge rl-mt-uncond-2500 --export-n 2500
# -> results/rl-mt-uncond-2500/structures/genbench_n2500/  (first 2500 in rollout order)
```

`--n-prompts` / `--max-concurrent` are recorded in the run manifest, not the
protocol stamp, so the run stays on the same protocol. See the generated
`structures/README.md` for which file to submit.

### Adding samples to a track you already ran

A property track's headline (`SUN∧hit per 1000`) is a count per 1,000 samples,
so the default 100 × 8 = 800 makes it an extrapolation. `--row-offset` skips the
prompts an earlier run already used, so a second lane *complements* it instead of
repeating it (`get_eval_dataset` takes the first n rows, in order, never shuffled):

```bash
# the first run used --n-prompts 100 = prompts 0..99; this adds prompts 100..124
.venv/bin/python evals/run.py generate rl-mt-r9-200-bg25 --model <weights> \
    --tracks bandgap --lineage mt --n-prompts 25 --row-offset 100 --no-xml-reasoning --detach
```

Then concatenate the lane's `results.jsonl` into the first run's track directory
(one file per track, or `judge` refuses it) and **re-judge the pooled set in one
pass**: `unique` in S.U.N. means "no match *within the batch*", so judging the
two halves separately and adding the counts overcounts.

```bash
.venv/bin/python evals/run.py judge rl-mt-r9-200 --tracks bandgap --lineage mt --force
```

`--n-prompts` / `--row-offset` are recorded per track, so one track can carry a
larger sample than the rest of the run without relabelling the others.

`<name>` is both the run directory (`runs/eval/<name>/`) and the results
directory (`results/<name>/`). Pick something you will recognise in a table
(`base`, `teacher`, `sft-mt-r9`, `rl-mt-r9-200`).

## What is measured

**Tracks** = family × lineage. `--tracks` picks families, `--lineage` picks
single-turn (`st`), multi-turn (`mt`) or both.

| family | prompt | source |
|---|---|---|
| `id` | "propose a stable structure with elements {…}" | MP-20 validation split |
| `ood` | same, compositions never seen in training | WBM |
| `uncond` | bare prompt, n identical copies | — |
| `bandgap` | "… with a {wide ≥3 / moderate 1–3 / low 0.1–1 eV} band gap", composition free | MP-20 val rows, bin from the ladder (`[tracks.bandgap]`) |
| `bulk` | "… with a bulk modulus of at least {k} GPa", composition free | MP-20 val rows, k = 325 (PLaID++'s bar; `[tracks.bulk]`) |

Every track: `n_prompts × rollouts_per_prompt` rollouts (100 × 8 = 800).
Multi-turn episodes get `max_turns` / `max_evaluations` (10 / 8) and, on the
property tracks, the `predict_band_gap` / `calculate_bulk_modulus` tools.

**Judging.** Each rollout's structure is reconstructed from its transcript
(`reconstruct.py`; multi-turn requires an explicit `submit`), then every judge
relaxes it under the same protocol — **500 steps, fmax 0.02, FIRE +
FrechetCellFilter** — and scores E_hull against the frozen MP-2023-02 hull
(MP2020 corrections). Per judge, per track:

- **S.U.N.** at **E_hull ≤ 0** (headline; PLaID++ "stable") and at **< 0.1**
  (metastable). Unique = no StructureMatcher match in the batch; novel = no
  match in MP for the batch's chemical systems.
- **relax converged** — fraction whose final max force met fmax before the
  step cap. The server reports `final_fmax` (+ `nsteps` on the serial path);
  if this fraction is low, the cap is deciding stability, not the physics.
- **property tracks** — the property is predicted on *that judge's* relaxed
  geometry: band gap from the served band-gap head (the model the bins are
  written in), bulk modulus from an elastic fit on the judge's own energies
  (off-equilibrium fits count as misses). `hit` = inside the prompt's
  condition; `SUN∧hit per 1000` is the PLaID++-comparable number; `lift` =
  hit rate / MP-20 base rate of the same conditions. The rollout-time
  reward's own hit rate is shown as the reference view.

**Judges.** `equflashv2` is the training reward → reported as **REF**, never
in the consensus. Held-out: `orb-mpa` + `esen` (eSEN-30M-OAM, the PLaID++
judge). `eqv3` is optional (`--judges orb-mpa,esen,eqv3`; serial-only, slow).
Consensus = unanimous over the held-out judges. **The headline read is the gap
between REF and the consensus** — large = reward hacking.

## Guarantees the code enforces

- Preflight fails loudly on: missing phase diagram, verifiers heartbeat
  timeout < 300 s (kills MT workers silently), orphaned `vf-eval` processes
  (they hold GPUs and write into the output tree), an existing run dir,
  missing API keys, reward / band-gap server not up.
- Every child runs in its own process group, recorded in
  `runs/eval/<name>/pgids`; `stop` kills the trees.
- A track is verified when it finishes (exactly one `results.jsonl`, ≥ 90 %
  of expected rollouts) and marked `failed` in `manifest.json` otherwise;
  `judge` refuses failed tracks unless `--allow-failed`.
- Each judge evaluator verifies the backend it is talking to; a pass that lost
  > 15 % of its relax requests is **suppressed** (rendered `–`), never shown as
  a plausible low number.
- The protocol is stamped into `results/<name>/protocol.json`; `judge` refuses
  to judge a run generated under a different protocol, and `report` never puts
  two protocols in one table. Change `protocol.toml` → bump `[protocol].name`.

## Layout

```
evals/
  protocol.toml   the protocol (judges, relax, thresholds, sampling, track conditions, base rates)
  protocol.py     loader + stamp
  tracks.py       family × lineage → environment id + arguments
  fleet.py        discover MLIP / band-gap servers by what they serve
  reconstruct.py  rollout transcript → structure
  generate.py     preflight, vLLM, vf-eval per track, verify, manifest
  judge.py        relax + SUN (two thresholds) + property + consensus
  report.py       results/RESULTS.md
  run.py          CLI
tests/test_evals_*.py
```

Legacy pipeline (200-step protocol; produced everything in
`results/RESULTS-legacy-200steps.md`): `scripts/eval_pipeline.sh`,
`run_eval_grid.sh`, `judge_parallel_generic.sh`, `sun_from_eval.py`,
`build_results_tables.py`. Kept for reproduction, not for new evals.

## Cost

Per model, all 10 tracks: ~8 000 structures × 3 judges. With batched relax
(esen, equflashv2) and a couple of orb-mpa replicas, judging is a few hours;
generation is ~20 min per ST track and ~1–1.5 h per MT track on one GPU.
Adding `eqv3` (serial, ~11 s/structure at 200 steps) puts judging past a day.
