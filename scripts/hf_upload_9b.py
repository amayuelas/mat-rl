#!/usr/bin/env python
"""Upload the final 9B SFT and RL checkpoints to the Hub, one commit per repo.

  HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
    .venv/bin/python scripts/hf_upload_9b.py [--only sft|rl] [--private] [--verify-only]

The run dirs are read, never modified. Each commit holds:
  * every file in the weights dir except the trainer's STABLE marker
  * README.md from reports/hf_cards/<repo name>/
  * config.json with "dtype" float32 -> bfloat16. The RL trainer stamps its
    fp32 *optimization* dtype into the config, but every tensor is stored BF16.
    Left as-is, dtype="auto" loads the model and vLLM serves it at 2x memory.
  * the vLLM processor configs from the Qwen3.5-9B snapshot, if the launcher's
    background copier missed them (it raced the RL exit on step_40, as on r9b)

Afterwards every uploaded file is checked against the Hub listing: size for
all files, and sha256 for the LFS ones.
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO = Path("/share/edc/home/aamayuelasfernandez/mat-rl")
SNAP = next(Path("/share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/"
                 "models--Qwen--Qwen3.5-9B/snapshots").iterdir())
PROCESSOR_CONFIGS = ("preprocessor_config.json", "video_preprocessor_config.json")
SKIP = {"STABLE", "README.md"}

# RL: overall step 200 = SFT step_420 -> 30 -> 50 -> 60 -> 70 -> 90 -> 160 -> 200.
# Each segment was a weights-only restart; the last one's step_40 is step 200.
TARGETS = {
    "sft": ("amayuelas/Qwen3.5-9B-MatRL-MT-SFT",
            REPO / "runs/sft/qwen35_9b_mt/weights/step_420", "final SFT checkpoint (step 420)"),
    "rl": ("amayuelas/Qwen3.5-9B-MatRL-MT-RL",
           REPO / "runs/rl/qwen35_9b_mt_prop/weights/step_40", "final RL checkpoint (overall step 200)"),
}


def build_files(weights: Path, repo_id: str) -> dict[str, Path | bytes]:
    files: dict[str, Path | bytes] = {
        p.name: p for p in sorted(weights.iterdir()) if p.is_file() and p.name not in SKIP
    }
    for name in PROCESSOR_CONFIGS:
        files.setdefault(name, SNAP / name)

    cfg_text = (weights / "config.json").read_text()
    cfg = json.loads(cfg_text)
    dtypes = {cfg.get("dtype"), cfg.get("text_config", {}).get("dtype")}
    if "float32" in dtypes:
        stored = tensor_dtypes(weights)
        if stored != {"BF16"}:
            sys.exit(f"FATAL {weights}: config says float32 but tensors are {stored}; not rewriting")
        files["config.json"] = cfg_text.replace('"dtype": "float32"', '"dtype": "bfloat16"').encode()

    card = REPO / "reports/hf_cards" / repo_id.split("/")[1] / "README.md"
    if not card.is_file():
        sys.exit(f"FATAL missing model card {card}")
    files["README.md"] = card

    missing = {"config.json", "model.safetensors.index.json", "tokenizer.json",
               "chat_template.jinja", *PROCESSOR_CONFIGS} - files.keys()
    if missing:
        sys.exit(f"FATAL {weights} lacks {sorted(missing)}")
    shards = set(json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"].values())
    if shards - files.keys():
        sys.exit(f"FATAL {weights} lacks shards {sorted(shards - files.keys())}")
    return files


def tensor_dtypes(weights: Path) -> set[str]:
    out = set()
    for shard in weights.glob("*.safetensors"):
        with open(shard, "rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        out |= {v["dtype"] for k, v in header.items() if k != "__metadata__"}
    return out


def sha256(src: Path | bytes) -> str:
    if isinstance(src, bytes):
        return hashlib.sha256(src).hexdigest()
    h = hashlib.sha256()
    with open(src, "rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
    return h.hexdigest()


def size(src: Path | bytes) -> int:
    return len(src) if isinstance(src, bytes) else src.stat().st_size


def verify(api: HfApi, repo_id: str, files: dict[str, Path | bytes]) -> bool:
    remote = {s.rfilename: s for s in api.model_info(repo_id, files_metadata=True).siblings}
    lfs = [n for n in files if n in remote and remote[n].lfs]
    with ThreadPoolExecutor(8) as pool:
        local_sha = dict(zip(lfs, pool.map(lambda n: sha256(files[n]), lfs)))
    ok = True
    for name, src in sorted(files.items()):
        r = remote.get(name)
        if r is None:
            print(f"  MISSING  {name}"); ok = False; continue
        if r.size != size(src):
            print(f"  SIZE     {name}: local {size(src)} hub {r.size}"); ok = False; continue
        if r.lfs and r.lfs.sha256 != local_sha[name]:
            print(f"  SHA256   {name}"); ok = False; continue
        print(f"  ok       {name} ({r.size / 1e9:.2f} GB{', sha256' if r.lfs else ''})")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=TARGETS)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if not os.environ.get("HF_HOME", "").startswith("/share/"):
        sys.exit("FATAL set HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE")

    api = HfApi()
    all_ok = True
    for key in [args.only] if args.only else list(TARGETS):
        repo_id, weights, what = TARGETS[key]
        files = build_files(weights, repo_id)
        total = sum(size(s) for s in files.values())
        print(f"[{key}] {weights} -> {repo_id}: {len(files)} files, {total / 1e9:.1f} GB", flush=True)
        if not args.verify_only:
            api.create_repo(repo_id, repo_type="model", private=args.private, exist_ok=True)
            ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=s if isinstance(s, bytes) else str(s))
                   for n, s in files.items()]
            info = api.create_commit(repo_id, ops, commit_message=f"Upload {what}")
            print(f"[{key}] committed {info.oid[:10]} -> {info.commit_url}", flush=True)
        ok = verify(api, repo_id, files)
        print(f"[{key}] {'VERIFIED' if ok else 'VERIFY FAILED'} https://huggingface.co/{repo_id}", flush=True)
        all_ok &= ok
    print("HF_UPLOAD_9B_DONE" if all_ok else "HF_UPLOAD_9B_FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
