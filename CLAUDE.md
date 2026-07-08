# Project instructions

## Storage: always write to /share/edc, never local disk

ALWAYS store everything — run outputs, checkpoints, weights, eval results,
caches, logs, temp artifacts — under the share filesystem:

    /share/edc/home/aamayuelasfernandez/

The local disk (`/local`, the `sandbox-local` volume) is shared across many
users/containers and is chronically near 100% full — writing scratch there
will fail or get evicted. The share has tens of TB free. Concretely:

- Keep all run output under `mat-rl/runs/` (already on /share). Never point an
  `output_dir` at `/local`, `/tmp`, or `$HOME` if `$HOME` resolves to /local.
- HF cache: `HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE` (set it
  in every launch env; see [[hf-home-and-qwen35-blocker]] in memory).
- If a tool insists on a local cache (vLLM torch-compile, torchinductor),
  point it at the share via env var rather than letting it default to /local.

## Housekeeping

RL runs are large (~hundreds of GB each). `run_default/broadcasts/` is
transient inter-process scratch — safe to delete once a run finishes. Old
completed runs' `checkpoints/` (optimizer/resume state) can be deleted while
keeping `weights/` if you only need to eval/serve, not resume training.
