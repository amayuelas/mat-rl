# Turn limit

S.U.N. rate of one model evaluated with a limit of T = 2, 5, 10 and 20 turns. Nothing is
retrained: the prompts, the tools and the 8 stability evaluations are those of the main
evaluation, on the out-of-domain track (800 episodes per T). Structures are judged with the
reward potential only, so these numbers are comparable across T but not with the held-out
consensus.

```bash
for T in 2 5 10 20; do
  .venv/bin/python evals/run.py generate abl-turns-T$T --model amayuelas/Qwen3.5-4B-MatRL-MT-RL \
      --tracks ood --lineage mt --max-turns $T --no-xml-reasoning --gpus 0
  .venv/bin/python evals/run.py judge abl-turns-T$T --reference-only
done
.venv/bin/python ablations/turn_limit/aggregate.py   # needs the episodes in runs/eval/
.venv/bin/python ablations/turn_limit/plot.py        # reads report-results/ablations/turn_limit/
```

For Gemini 3.1 Pro use `--mode gemini`; its T = 10 point is the main evaluation
(`results/teacher-gemini31`).

An episode ends at the turn limit before the tools of its last turn run, so at T = 2 only one
turn of tools is executed and the second must submit.
