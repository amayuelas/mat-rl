**Model:** `runs/sft/qwen35_st_r4/weights/step_696` (Qwen3.5-4B, SFT single-turn) ·
**Run:** `runs/eval-sftst-r4-800` · **Date:** 2026-08-05 · **n=100 × r=8 = 800/track**

SFT data: `datasets/sft_st_train.jsonl` — 1856 rows distilled from
`gemini-3.1-pro-preview` on **mp20_train**, rejection-sampled through the matrl
rubric. 696 steps (3 epochs), seq_len 2048, final loss 0.027.

Evaluated on **mp20_val** — disjoint from the SFT data by construction.
Reward-path relaxation 20 steps / fmax 0.1, identical to the base and teacher
runs, so all four models are directly comparable.
