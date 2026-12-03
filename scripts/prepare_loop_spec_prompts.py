#!/usr/bin/env python3
"""Pinned public benchmark/train prompts. Downloads text only; no model loading."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCES = {
    "math": ("openai/gsm8k", "main", "740312add88f781978c0658806c59bc2815b9866"),
    "code_train": (
        "google-research-datasets/mbpp",
        "full",
        "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
    ),
    "code_eval": (
        "openai/openai_humaneval",
        None,
        "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    ),
    "dialogue": (
        "HuggingFaceH4/ultrachat_200k",
        None,
        "8049631c405ae6576f93f445c6b8166f76f5505a",
    ),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="runs/loop-spec-data/prompts.jsonl")
    p.add_argument("--train-per-domain", type=int, default=192)
    p.add_argument("--eval-per-domain", type=int, default=32)
    p.add_argument("--only-eval", action="store_true")
    p.add_argument("--only-train", action="store_true")
    p.add_argument(
        "--domains",
        nargs="+",
        choices=["math", "code", "dialogue"],
        default=["math", "code", "dialogue"],
    )
    args = p.parse_args()
    if args.only_eval and args.only_train:
        p.error("--only-eval and --only-train are mutually exclusive")
    # File-based loading avoids repository-info API rate limits for pinned H2
    # train sources. Other domains retain the original streaming loader.
    from loop_spec.dataset_files import locked_rows

    rows = []
    seen = set()
    used_files = {}
    completed = 0
    heldout_splits = [True] if args.only_eval else [False] if args.only_train else [False, True]
    total = len(args.domains) * len(heldout_splits)
    for domain in args.domains:
        for heldout in heldout_splits:
            key = (
                "code_eval"
                if domain == "code" and heldout
                else "code_train"
                if domain == "code"
                else domain
            )
            repo, name, revision = SOURCES[key]
            split = (
                ("test_sft" if heldout else "train_sft")
                if domain == "dialogue"
                else ("test" if heldout else "train")
            )
            stream, file_record = locked_rows(key, repo, name, revision, split)
            if file_record is not None:
                used_files[f"{key}:{split}"] = file_record
            if stream is None:
                from datasets import load_dataset

                stream = load_dataset(repo, name, split=split, revision=revision, streaming=True)
            count = args.eval_per_domain if heldout else args.train_per_domain
            done = 0
            for index, item in enumerate(stream):
                if domain == "math":
                    prompt = (
                        item["question"]
                        + "\nExplain your reasoning and give the final numerical answer."
                    )
                elif domain == "code":
                    prompt = item["prompt"] if heldout else item["text"]
                else:
                    user = next(
                        (m["content"] for m in item["messages"] if m["role"] == "user"),
                        None,
                    )
                    if not user:
                        continue
                    prompt = user
                digest = hashlib.sha256(prompt.encode()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                assigned = (
                    "eval"
                    if heldout
                    else ("calibration" if int(digest[:8], 16) % 4 == 0 else "train")
                )
                rows.append(
                    dict(
                        id=f"{domain}-{split}-{index}",
                        domain=domain,
                        prompt=prompt,
                        format="raw" if domain == "code" and heldout else "chat",
                        split=assigned,
                        source=dict(repo=repo, revision=revision, split=split, index=index,
                                    **({"filename": file_record["filename"], "sha256": file_record["sha256"]} if file_record else {})),
                    )
                )
                done += 1
                if done >= count:
                    break
            if done < count:
                raise RuntimeError(
                    f"Only {done} usable rows from {repo}:{split}, requested {count}"
                )
            completed += 1
            print(
                "::orx:: "
                + json.dumps(
                    dict(phase="data", step=completed, of=total, unit="sources")
                ),
                flush=True,
            )
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    path.with_suffix(".sources.json").write_text(
        json.dumps(
            dict(
                sources=SOURCES,
                locked_files=used_files,
                note="Training/gate calibration use train splits only. GSM8K test and HumanEval are eval-only. No benchmark code is executed.",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            dict(
                rows=len(rows),
                path=str(path),
                splits={
                    s: sum(r["split"] == s for r in rows)
                    for s in ["train", "calibration", "eval"]
                },
            )
        )
    )


if __name__ == "__main__":
    main()
