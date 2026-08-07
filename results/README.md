# results/

Clean, human-readable eval reports (distinct from raw `runs/` output and the
older `report-results/` dumps).

Layout, per model (`base/`, `teacher/`):
- `sun.md`          — SUN table: single-turn AND multi-turn reported separately,
                      per-judge columns [equflashv2 (REFERENCE — training reward,
                      not held-out) | orb-mpa | eqv3 | held-out consensus],
                      broken out by track (id/ood/uncond/app). Headline = the
                      gap between equflashv2 and the held-out judges.
- `reward_speed.md` — equflashv2 reward-server throughput during generation
                      (per-structure serial relax latency + structures/s).
- `raw/`            — per-track, per-judge SUN JSON from sun_from_eval.

Reward split: train = equflashv2-OAM; held-out test judges = orb-mpa + eqv3.
See memory: mlip-train-test-reward-split, results-reporting-convention.
