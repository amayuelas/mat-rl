**Model:** `runs/sft/qwen35_mt_r4/weights/step_459` (Qwen3.5-4B, SFT multi-turn) ·
**Run:** `runs/eval-sftmt-r4-800` · **Date:** 2026-08-06 · **n=100 × r=8 = 800/track**

SFT data: `datasets/sft_mt_train.jsonl` — 1220 rows from 1500 teacher rollouts
on **mp20_train** (81% accept), r3 env shape (10 turns / 8 evaluations).
459 steps (3 epochs), seq_len 12288, final loss 0.024.

Evaluated on **mp20_val**. Submit rate 798/800 (99.8%) versus the base model's
2/800 — so unlike base, the strict (submit-required) SUN numbers measure
structure quality rather than submit-rate, and no fallback pass is needed.
