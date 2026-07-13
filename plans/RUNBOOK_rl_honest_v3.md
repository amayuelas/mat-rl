# Runbook: honest-reward RL (v3 lineages) — sibling-server launch

Written 2026-07-12 for launching on a sibling host (this host's GPUs are
squatted by a root DeepSpeed job). Everything lives on /share/edc, so paths
are identical on any sibling. The waiting pipeline on the original host has
been STOPPED — nothing else will launch these runs; double-launching would
collide on the shared output_dir.

## What we are training

Two sequential GRPO runs (prime-rl), one per lineage, both from the 2026-07
from-scratch Gemini-distilled cold starts:

| run | config | init checkpoint | ceiling |
|---|---|---|---|
| 1. single-turn | `configs/rl/qwen35_st_honest.toml` | `runs/sft/qwen35_st_v3/weights/step_700` | 500 steps |
| 2. multi-turn | `configs/rl/qwen35_mt_honest.toml` | `runs/sft/qwen35_mt_v3/weights/step_180` | 400 steps |

Reward = HONEST design (matrl/rubrics/stability.py):
relaxed-CHGNet stability shaping × novelty gate × composition-novelty factor
(0.3 for polymorphs of on-hull compositions) × in-group duplicate factor
(0.05) × **constraint gate (NEW, 0.3 on off-prompt chemistry — phase-1
measured drift)**, plus terminal S.U.N.-conjunction bonus (weight 1.0, also
constraint-gated) and group_diversity 1.5. No MACE anywhere in the reward.
Train prompts: MP-20 train, 60/20/20 element_set/formula/unconditional.

Ceilings are guardrails, not targets: **stop on reward plateau** (see
Monitoring). prime-rl resume is broken — never rely on resuming; kill at
plateau (weights are checkpointed every 20 steps), and if still climbing at
the ceiling, relaunch a continuation as a fresh run from the last weights.

## Preconditions on the sibling

1. **8 fully free A100s** (project decision: no degraded RL; check
   `nvidia-smi` — any process >1 GiB on any GPU means wait).
2. `/share/edc` mounted (repo, HF cache, checkpoints all live there).
3. The prime-rl venv at `/share/edc/home/aamayuelasfernandez/prime-rl-upgrade`
   and uv at `/share/edc/home/aamayuelasfernandez/.uv-latest/uv` (both on the
   share — should just work).
4. `MP_API_KEY` — auto-loaded from the repo `.env` on `import matrl`; no
   action needed.
5. Repo at latest main (`git pull`): constraint gate + configs are commits
   up to `Raise RL step ceilings…`.

## Launch (one command)

```bash
cd /share/edc/home/aamayuelasfernandez/mat-rl
nohup bash scripts/rl_pipeline_when_free.sh > runs/rl/pipeline.log 2>&1 &
```

The script waits for all-free GPUs (poll 10 min), then runs ST → MT
sequentially. Logs: `runs/rl/qwen35_st_honest.log`, then
`runs/rl/qwen35_mt_honest.log`. Markers on stdout/pipeline.log:
`GPUs free` / `ST_RL_DONE` / `MT_RL_DONE` / `*_FAILED` / `RL_PIPELINE_DONE`.

Manual equivalent (if you want the runs by hand):

```bash
cd /share/edc/home/aamayuelasfernandez/prime-rl-upgrade
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
MACE_DEVICE=cuda:7 CHGNET_DEVICE=cuda:7 \
/share/edc/home/aamayuelasfernandez/.uv-latest/uv run --no-sync rl \
  @ /share/edc/home/aamayuelasfernandez/mat-rl/configs/rl/qwen35_st_honest.toml
# then the mt config
```

GPU layout is enforced by the config: 4 train + 3 infer; **cuda:7 stays free
for CHGNet/MACE** (a vLLM replica cohabiting with MACE previously caused
cusolver errors and an API-server segfault — hence MACE_DEVICE/CHGNET_DEVICE
above).

## Monitoring / plateau stop

- Reward curve: grep the run log for step lines; also
  `scripts/plot_training.py` works on prime-rl logs.
- Per-mode health: rewards broken out by prompt mode via
  `scripts/reward_by_target_type.py` on any saved eval/rollout results —
  if the unconditional mode's reward lags badly, that's the 60/20/20 mix
  rebalance signal (plan §5).
- Plateau rule of thumb: flat mean reward over ~60 consecutive steps → kill
  the run (Ctrl-C / kill the uv process is safe; weights/ snapshots every 20
  steps are already on disk).
- Storage: runs are large. After a run finishes AND its eval is done, delete
  `runs/rl/<run>/checkpoints/` (optimizer/resume state — useless, resume is
  broken) and `broadcasts/` (transient scratch); keep `weights/`.

## Evals after each run (can run back on any host)

ST run (compare vs sft-st MACE baseline 11/16/9 SUN per 800):

```bash
cd /share/edc/home/aamayuelasfernandez/mat-rl
W=$(ls -d runs/rl/qwen35_st_honest/weights/step_* | sort -t_ -k2 -n | tail -1)
# vLLM needs processor configs prime-rl doesn't write:
SNAP=$(ls -d $HF_HOME/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)
cp "$SNAP"/preprocessor_config.json "$SNAP"/video_preprocessor_config.json "$W"/
TRACKS="st_id st_ood st_uncond" bash scripts/run_eval_grid.sh "$PWD/$W" eval-rlst-800 local 0 8311
# scoring (raw + held-out MACE judge):
SPECS="st:runs/eval-rlst-800/st_id st:runs/eval-rlst-800/st_ood st:runs/eval-rlst-800/st_uncond"
python scripts/sun_from_eval.py $SPECS
python scripts/sun_from_eval.py --relax --mace $SPECS
```

MT run (baseline sft-mt MACE 27/26/15): same with
`TRACKS="mt_id mt_ood mt_uncond"`, `mt:` specs, weights from
`runs/rl/qwen35_mt_honest/weights/`.

If the final checkpoint isn't obviously the best (reward dipped late), sweep:
eval 2–3 checkpoints (`checkpoint_sweep.sh` / `plot_ckpt_sweep.py` are the
old tooling).

Metrics to watch vs phase-1 (report-results/phase1_baseline/report.md):
S.U.N. under the MACE judge (the headline), **unique/stable ratio** (did
diversity pressure fix the duplicate collapse), **constraint_sat** (did the
gate hold ~0.98), **novel_prototype share** (discovering vs decorating).
Any claimed discovery then goes to DFT certification
(scripts/dft_calibrate.py, ~50 stratified) before we use the word.

## Known failure modes

- Root daemon reclaims GPUs mid-run → run dies; relaunch from scratch
  (weights snapshots survive).
- vLLM serve fails on RL weights → missing processor configs; copy from the
  base snapshot (see eval block).
- CHGNet wedges on pathological cells during eval scoring → the scorer has a
  120 s per-structure timeout since commit `Harden raw CHGNet scoring…`;
  don't remove it.
