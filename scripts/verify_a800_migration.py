#!/usr/bin/env python3
"""Verify selected offline assets and environment imports; never benchmark models."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time


MODELS = (
    "IFM__LoopedLM-P1-moe-ouro-500b",
    "IFM__LoopedLM-P1-moe-huginn-500b",
    "thinkingmachines__Inkling-2-Mini",
)
COMMITS = {
    "upstream/wavefront": "434520932897fcc1e26898891c7e2feaa6ab099f",
    "upstream/loopspec": "41aa710ed7c9ce908cffa03597be5d1df19d7b56",
    "upstream/loopahead": "562719e77e944e9e3df2365a98dcd54c3b8cf51c",
    "code/ifm-ouro": "eec6c7ad24e955c191bb8a9b48de3a98de4e7727",
    "code/ifm-huginn": "142558e3454129b69a3abdfbf9a2f5c9a2bf7ea8",
    "code/inkling": "b09303de6bf89064e8cd8d03cf0e74c0f5dc8d42",
    "xllm-loop": "755c7b3a91081fe0f83500eabd53bd2490b8b745",
}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Manifest path escapes root: {relative}")
    return result


def run(*args: str, env: dict | None = None) -> str:
    return subprocess.check_output(args, text=True, env=env).strip()


def inspect_safetensors(path: Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as stream:
        count = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < count < min(size, 64 << 20):
            raise ValueError(f"Invalid safetensors header: {path}")
        header = json.loads(stream.read(count))
    tensors = {key: val for key, val in header.items() if key != "__metadata__"}
    for key, spec in tensors.items():
        start, end = spec["data_offsets"]
        if not 0 <= start <= end <= size - count - 8:
            raise ValueError(f"Invalid tensor offset: {path.name}:{key}")
    return {"file": path.name, "tensor_count": len(tensors), "bytes": size}


def inspect_environment(root: Path, kind: str) -> dict:
    code = '''import json,sys,torch,triton,transformers,tiktoken,safetensors
v={"python":sys.version.split()[0],"prefix":sys.prefix,"torch":torch.__version__,
   "cuda_build":torch.version.cuda,"triton":triton.__version__,
   "transformers":transformers.__version__}
if sys.argv[1]=="inkling":
 import vllm
 from vllm.models.inkling2.quant_config import Inkling2QuantConfig
 from vllm.model_executor.models.registry import ModelRegistry
 v["vllm"]=vllm.__version__
 v["min_capability"]=Inkling2QuantConfig.get_min_capability()
 assert "Inkling2LoopForConditionalGeneration" in ModelRegistry.get_supported_archs()
 assert v["vllm"]=="0.35.0rc1.dev55+g7cc0ac013"
 assert v["torch"]=="2.14.0+cu130" and v["transformers"]=="5.24.1"
 assert v["min_capability"]<=80
else:
 import einops,blobfile,sentencepiece,typeguard,numpy
 assert v["torch"]=="2.13.0+cu130" and v["transformers"]=="5.15.0"
print(json.dumps(v))'''
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
    value = json.loads(run(str(root / "envs" / kind / "bin/python"), "-c", code, kind, env=env))
    if Path(value["prefix"]).resolve() != root / "envs" / kind:
        raise ValueError(f"Interpreter resolved outside migrated environment: {value}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    report = {"passed": False, "root": str(root), "started_unix": time.time()}
    try:
        manifest = json.loads(args.manifest.read_text())
        total = 0
        for entry in manifest["files"]:
            path = safe_path(root, entry["path"])
            if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
                raise ValueError(f"Size or SHA256 mismatch: {entry['path']}")
            total += entry["bytes"]
        report["files"] = {"count": len(manifest["files"]), "bytes": total, "sha256_match": True}
        report["models"] = {}
        for name in MODELS:
            directory = root / "models" / name
            json.loads((directory / "config.json").read_text())
            index = json.loads((directory / "model.safetensors.index.json").read_text())
            for shard in set(index["weight_map"].values()):
                if not safe_path(directory.resolve(), shard).is_file():
                    raise FileNotFoundError(f"Missing shard: {name}/{shard}")
            report["models"][name] = [inspect_safetensors(p) for p in sorted(directory.glob("*.safetensors"))]
        report["commits"] = {}
        for relative, commit in COMMITS.items():
            actual = run("git", "-C", str(root / relative), "rev-parse", "HEAD")
            if actual != commit:
                raise ValueError(f"Commit mismatch: {relative}: {actual}")
            report["commits"][relative] = actual
        report["environments"] = {kind: inspect_environment(root, kind) for kind in ("ifm", "inkling")}
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
    report["finished_unix"] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
