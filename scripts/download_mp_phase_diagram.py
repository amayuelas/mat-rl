#!/usr/bin/env python3
"""Download the frozen Matbench Discovery MP phase diagram."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

URL = "https://ndownloader.figshare.com/files/48241624"
SHA256 = "f7fc992230e88dcf26bab2e85fa1ed4fdf6b047c06479bfd8b7a1e003f242d1e"
DEFAULT_DEST = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "2023-02-07-ppd-mp.pkl.gz"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.is_file():
        actual = sha256(dest)
        if actual != SHA256:
            raise RuntimeError(
                f"checksum mismatch for existing file {dest}: {actual}"
            )
        print(f"already present: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {URL} -> {dest}")
    try:
        with urllib.request.urlopen(URL) as response, partial.open("wb") as handle:  # noqa: S310
            digest = hashlib.sha256()
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise RuntimeError(
                "downloaded phase diagram checksum mismatch: "
                f"{digest.hexdigest()}"
            )
        partial.replace(dest)
    finally:
        if partial.exists():
            partial.unlink()
    print(f"downloaded {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
