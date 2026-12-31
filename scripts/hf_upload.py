#!/usr/bin/env python
"""Upload a checkpoint to the Hugging Face Hub and verify it.

  python scripts/hf_upload.py <weights dir> <user/repo> [--private] [--verify-only]

One commit holds every file in the weights directory (except the trainer's
STABLE marker) plus model_cards/<repo>/README.md. config.json is rewritten so
its dtype is bfloat16: the RL trainer stamps its fp32 *optimization* dtype into
the config while the tensors are stored in bf16, which would make
``dtype="auto"`` and vLLM load the model at twice the memory. The weights
directory itself is never modified. Afterwards every file is compared with the
Hub listing: size for all files, sha256 for the LFS ones.
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO = Path(__file__).resolve().parent.parent
PROCESSOR_CONFIGS = ("preprocessor_config.json", "video_preprocessor_config.json")
REQUIRED = {"config.json", "model.safetensors.index.json", "tokenizer.json",
            "chat_template.jinja", *PROCESSOR_CONFIGS}
SKIP = {"STABLE", "README.md"}


def tensor_dtypes(weights: Path) -> set[str]:
    out = set()
    for shard in weights.glob("*.safetensors"):
        with open(shard, "rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        out |= {v["dtype"] for k, v in header.items() if k != "__metadata__"}
    return out


def build_files(weights: Path, repo_id: str) -> dict[str, Path | bytes]:
    files: dict[str, Path | bytes] = {
        p.name: p for p in sorted(weights.iterdir()) if p.is_file() and p.name not in SKIP
    }
    if missing := REQUIRED - files.keys():
        sys.exit(f"{weights} lacks {sorted(missing)}")
    shards = set(json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"].values())
    if shards - files.keys():
        sys.exit(f"{weights} lacks shards {sorted(shards - files.keys())}")
    if (dtypes := tensor_dtypes(weights)) != {"BF16"}:
        sys.exit(f"expected bf16 tensors only, found {dtypes}")
    config = (weights / "config.json").read_text()
    files["config.json"] = config.replace('"dtype": "float32"', '"dtype": "bfloat16"').encode()
    card = REPO / "model_cards" / repo_id.split("/")[1] / "README.md"
    if not card.is_file():
        sys.exit(f"missing model card {card}")
    files["README.md"] = card
    return files


def size(src: Path | bytes) -> int:
    return len(src) if isinstance(src, bytes) else src.stat().st_size


def sha256(src: Path | bytes) -> str:
    if isinstance(src, bytes):
        return hashlib.sha256(src).hexdigest()
    with open(src, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(api: HfApi, repo_id: str, files: dict[str, Path | bytes]) -> bool:
    remote = {s.rfilename: s for s in api.model_info(repo_id, files_metadata=True).siblings}
    lfs = [n for n in files if n in remote and remote[n].lfs]
    with ThreadPoolExecutor(8) as pool:
        local_sha = dict(zip(lfs, pool.map(lambda n: sha256(files[n]), lfs)))
    ok = True
    for name, src in sorted(files.items()):
        r = remote.get(name)
        if r is None:
            problem = "missing on the Hub"
        elif r.size != size(src):
            problem = f"size differs: local {size(src)}, Hub {r.size}"
        elif r.lfs and r.lfs.sha256 != local_sha[name]:
            problem = "sha256 differs"
        else:
            print(f"  ok    {name}")
            continue
        print(f"  FAIL  {name}: {problem}")
        ok = False
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path)
    ap.add_argument("repo_id")
    ap.add_argument("--private", action="store_true", help="only applies when the repo is created")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--message", default="Upload checkpoint")
    args = ap.parse_args()

    api = HfApi()
    files = build_files(args.weights, args.repo_id)
    print(f"{args.weights} -> {args.repo_id}: {len(files)} files, {sum(map(size, files.values())) / 1e9:.1f} GB")
    if not args.verify_only:
        api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=s if isinstance(s, bytes) else str(s))
               for n, s in files.items()]
        print("committed", api.create_commit(args.repo_id, ops, commit_message=args.message).commit_url)
    ok = verify(api, args.repo_id, files)
    print("VERIFIED" if ok else "VERIFICATION FAILED", f"https://huggingface.co/{args.repo_id}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
