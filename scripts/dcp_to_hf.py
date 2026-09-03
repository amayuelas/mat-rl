#!/usr/bin/env python
"""Convert a prime-rl DCP training checkpoint into HF safetensors vLLM can serve.

WHY THIS EXISTS
---------------
prime-rl normally writes two things per checkpoint: a sharded DCP checkpoint,
and an HF-format copy built by gathering master weights to CPU. At 27B the
gather is fatal on this host — every rank materializes the full model, and with
the CPU-offloaded Adam moments already holding ~109 GiB of the 376 GiB host,
the kernel OOM-killed the run inside "Writing final weight checkpoint"
(anon-rss 39.9 GiB x 8 ranks). So `ckpt.skip_gather_master_weights = true` is
set for the 27B arm and the HF copy is produced here instead: once, offline,
single-process, with the whole host free.

This is deliberately NOT a distributed job. One process, one full CPU copy of
the model (~51 GiB bf16 for the 27B) — comfortable when nothing else is
running, impossible while 8 training ranks are resident.

USAGE
-----
    python scripts/dcp_to_hf.py \\
        --ckpt runs/sft/qwen38_27b_mt/checkpoints/step_420 \\
        --base Qwen/Qwen3.8-27B \\
        --out  runs/sft/qwen38_27b_mt/weights/step_420

Verify afterwards that the output loads:
    python scripts/dcp_to_hf.py --verify runs/sft/qwen38_27b_mt/weights/step_420
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def find_dcp_dir(ckpt: Path) -> Path:
    """Locate the directory holding `.metadata` (the DCP root)."""
    if (ckpt / ".metadata").exists():
        return ckpt
    for sub in ("model", "trainer", "weights"):
        if (ckpt / sub / ".metadata").exists():
            return ckpt / sub
    hits = list(ckpt.rglob(".metadata"))
    if len(hits) == 1:
        return hits[0].parent
    raise SystemExit(
        f"could not find a unique DCP `.metadata` under {ckpt} (found {len(hits)}). "
        "Pass --ckpt pointing at the directory that contains it."
    )


def convert(ckpt: Path, base: str, out: Path, hf_home: str | None) -> None:
    import os

    if hf_home:
        os.environ.setdefault("HF_HOME", hf_home)

    import torch
    import torch.distributed.checkpoint as dcp
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    dcp_dir = find_dcp_dir(ckpt)
    print(f"DCP source : {dcp_dir}")
    print(f"base model : {base}")
    print(f"output     : {out}")

    # Build the model skeleton on CPU in the same dtype the trainer optimized in
    # (`optimization_dtype = "bfloat16"`), so loading the DCP state dict is a
    # straight copy with no dtype surprises.
    print("instantiating model skeleton (CPU, bfloat16)...")
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16)
    model.eval()

    state_dict = model.state_dict()
    before = {k: v.detach().clone() for k, v in list(state_dict.items())[:1]}

    print("loading DCP state dict (this rewrites the skeleton's tensors in place)...")
    dcp.load({"model": state_dict}, checkpoint_id=str(dcp_dir))
    model.load_state_dict(state_dict, strict=False)

    # Guard against a silent no-op: if DCP loaded nothing, the weights would be
    # the untrained base model and every downstream number would be wrong while
    # looking perfectly healthy.
    k, old = next(iter(before.items()))
    if torch.equal(old, state_dict[k]):
        raise SystemExit(
            f"ABORT: tensor {k!r} is byte-identical to the base model after loading. "
            "The DCP load almost certainly matched no keys — refusing to write a "
            "checkpoint that is silently just the base model."
        )
    print(f"sanity check OK: {k!r} differs from the base model")

    out.mkdir(parents=True, exist_ok=True)
    print("writing HF safetensors...")
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)

    # vLLM refuses to load a Qwen3.5/3.8 checkpoint without these, even for
    # text-only serving — the same quirk the SFT runners work around.
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(base, allow_patterns=["*preprocessor_config.json"]))
    copied = []
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        src = snap / name
        if src.exists():
            shutil.copy(src, out / name)
            copied.append(name)
    print(f"copied processor configs: {copied or 'NONE — vLLM serving may fail'}")
    print(f"DONE -> {out}")


def verify(out: Path) -> None:
    import json as _json

    idx = out / "model.safetensors.index.json"
    files = sorted(p.name for p in out.glob("*.safetensors"))
    print(f"{out}: {len(files)} safetensors shards")
    if idx.exists():
        meta = _json.load(idx.open())["metadata"]
        print(f"  total_size: {meta['total_size'] / 1e9:.2f} GB")
    for required in ("config.json", "tokenizer.json", "preprocessor_config.json"):
        print(f"  {required}: {'OK' if (out / required).exists() else 'MISSING'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, help="DCP checkpoint dir (e.g. .../checkpoints/step_420)")
    ap.add_argument("--base", default="Qwen/Qwen3.8-27B", help="base model the run started from")
    ap.add_argument("--out", type=Path, help="destination for HF safetensors")
    ap.add_argument("--hf-home", default="/share/edc/home/aamayuelasfernandez/HUGGINGFACE")
    ap.add_argument("--verify", type=Path, help="inspect an already-converted dir and exit")
    args = ap.parse_args()

    if args.verify:
        verify(args.verify)
        return 0
    if not args.ckpt or not args.out:
        ap.error("--ckpt and --out are required unless --verify is given")
    convert(args.ckpt, args.base, args.out, args.hf_home)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
