# prime-rl patches

Local changes to `/share/edc/home/aamayuelasfernandez/prime-rl-upgrade`, which is
a checkout of `PrimeIntellect-ai/prime-rl` — a third-party repo we cannot push
to. Its working tree is the only place these fixes exist, so a re-clone, a
`git checkout`, or a submodule update **silently discards them**.

They are kept here because at least one fails silently when missing: without
`0002`, prime-rl's SFT loader raises on every Qwen3.8 trace, logs a per-row
warning, returns `None`, and trains on an **empty dataset** while the run looks
healthy. Losing these is not a crash, it is a bad result.

Base commits they were generated against:

| repo | commit |
| --- | --- |
| `prime-rl-upgrade` | `0695f9caa` |
| `deps/renderers` (submodule) | `e6dba5a` |

## Apply

```bash
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
git -C "$PRIME" apply /path/to/patches/prime-rl/0001-sft-allow-explicit-default-renderer.patch
git -C "$PRIME/deps/renderers" apply /path/to/patches/prime-rl/0002-default-renderer-defer-unrenderable-prefixes.patch
```

## Verify (do this — the failure mode is silent)

```bash
cd "$PRIME" && HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
  /share/edc/home/aamayuelasfernandez/.uv-latest/uv run --no-sync python - <<'PY'
import json
from transformers import AutoTokenizer
from renderers.base import create_renderer, build_training_sample
from renderers.configs import DefaultRendererConfig
rows = [json.loads(l) for l in open(
    "/share/edc/home/aamayuelasfernandez/mat-rl/datasets/matrl_sft_mt_r9/train.jsonl")][:20]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B")
r = create_renderer(tok, DefaultRendererConfig())
ok = sum(bool(build_training_sample(r, x["messages"],
         role_to_mask=lambda m: m["role"] == "assistant", tools=x.get("tools"))[0]) for x in rows)
print(f"rendered {ok}/{len(rows)} — expect 20/20; 0/20 means patch 0002 is missing")
PY
```

## Delta (NCSA) — prime-rl at `bbb90a1b4`, renderers at `d470786`

The Delta checkout (`/projects/bhoc/aamayuelasfernandez/prime-rl-upgrade`) is
newer than the base above. There:

* `0002` applies unchanged (applied 2026-09-03).
* `0001` does NOT apply and is not needed: upstream removed the
  `DefaultRenderer` guard from `trainer/sft/train.py` … and moved it into
  `SFTConfig.validate_typed_renderer` (`packages/prime-rl-configs/src/prime_rl/configs/sft.py`),
  which rejects `renderer.name = "default"` outright. **`0003` is the port of
  `0001` to that location** (applied 2026-09-03).

```bash
PRIME=/projects/bhoc/aamayuelasfernandez/prime-rl-upgrade
git -C "$PRIME" apply patches/prime-rl/0003-configs-sft-allow-explicit-default-renderer.patch
git -C "$PRIME/deps/renderers" apply patches/prime-rl/0002-default-renderer-defer-unrenderable-prefixes.patch
```

`scripts/delta_sft.sbatch` greps for both patches at startup and refuses to
launch without them, because the failure mode of a missing `0002` is a run
that trains on nothing.

## What each patch does

### 0001 — `src/prime_rl/trainer/sft/train.py`

prime-rl refuses to start when a configured `[renderer]` resolves to
`DefaultRenderer`, to catch an *accidental* fallback. Asking for
`name = "default"` by name is a deliberate choice, and for Qwen3.8-27B it is the
only correct one: no hand-coded renderer exists, and the nearest ones
(`qwen3.5` / `qwen3.6`) drop the `reasoning_effort` system preamble that model's
own template injects — 9794 vs 9832 tokens on row 0. The patch narrows the guard
to the accidental case.

Safe here because the Qwen3.8 template is not position-dependent in the way the
guard is about: `preserve_thinking` defaults to true, so a message renders
identically at any position.

### 0002 — `deps/renderers/renderers/default.py`

`DefaultRenderer` builds per-token loss masks by rendering message *prefixes*.
The Qwen3.8 template raises `TemplateError: No user query found in messages.` on
a system-only prefix, so every trace failed.

The patch defers leading prefixes the template refuses and attributes them as
one block, guarded so deferral can only ever span `system`/`user` messages —
both non-trainable under this project's loss mask — and re-raises the moment an
`assistant` or `tool` message is involved, where per-message attribution must
stay exact or the loss mask would be wrong.

Verified: 100/100 sampled traces render byte-identical to
`apply_chat_template`; trainable-token fraction 0.502, matching the 9B's 0.504.

### `0004` — trainer: DefaultRenderer needs an explicit role filter (added 2026-09-03)

`trainer/sft/data.py` passes `role_to_mask=None` for the default assistant-only
loss so the renderer's `sampled_mask` decides. `DefaultRenderer` never populates
`sampled_mask`, so `build_training_sample` raises `ValueError` on every row; the
loader catches it, logs a skip, and trains on an **empty dataset** (same silent
failure as missing `0002`). `0004` uses the role filter whenever the renderer is
a `DefaultRenderer`. Apply with:

```bash
git -C "$PRIME" apply /path/to/patches/prime-rl/0004-sft-data-default-renderer-role-filter.patch
```

Found by `scripts/delta_sft.sbatch --prepare`, whose filter mirrors the trainer's
call and rendered 0/1123 rows. `scripts/filter_corpus_by_render_length.py` now
always passes the assistant filter (token counts are identical either way).

### `0005` — RL trainer: NCCL weight broadcast with `fsdp_cpu_offload` (added 2026-09-07, Delta)

`trainer/rl/broadcast/nccl.py` resolves each layer's DTensors with
`full_tensor()` and hands the result to `PyNcclCommunicator.broadcast`, which
asserts the tensor is on the communicator's CUDA device. With
`fsdp_cpu_offload = true` (the only trainer layout that fits a 27B full
fine-tune with fp32 Adam) the shards live on the host, `full_tensor()` gathers
on the host, and every weight sync dies with
`AssertionError: this nccl communicator is created to work on cuda:0, but the
input tensor is on cpu` (Delta smoke 21866088). `0005` records the communicator
device and moves each resolved tensor onto it before preprocessing/broadcast.
Generated against Delta's prime-rl `bbb90a1b4`; `scripts/delta_rl.sbatch`
greps for it at startup.

```bash
git -C "$PRIME" apply /path/to/patches/prime-rl/0005-rl-nccl-broadcast-move-offloaded-weights-to-device.patch
```
