#!/usr/bin/env python3
"""Download pinned weights, without CUDA/model imports or inference."""

from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models",
        nargs="+",
        default=["inkling"],
        choices=["inkling", "ifm_ouro", "ifm_huginn"],
    )
    p.add_argument("--model-dir", required=True)
    args = p.parse_args()
    lock = json.loads(Path("configs/loop_spec/assets.lock.json").read_text())
    from huggingface_hub import snapshot_download

    for name in args.models:
        asset = lock[name]
        target = Path(args.model_dir) / asset["local_dir"]
        snapshot_download(
            asset["repo"], revision=asset["revision"], local_dir=target, max_workers=4
        )
        (target / "loop-spec-asset.json").write_text(json.dumps(asset, indent=2) + "\n")
        print(
            json.dumps(
                {"model": name, "directory": str(target), "revision": asset["revision"]}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
