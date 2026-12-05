"""No model imports in this module; device reservation precedes CUDA import."""

from __future__ import annotations
from contextlib import contextmanager
import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import time


@contextmanager
def reserve_gpu(cfg):
    if platform.system() != "Linux":
        raise RuntimeError(
            "Model probes run only on the remote Linux GPU server; local Mac checks use validate/tests"
        )
    from loop_research.gpu_utils import GPULock, query_gpus

    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    requested = os.environ.get("LOOP_GPU_INDEX")
    if not requested and cfg.get("gpu_index") is not None:
        requested = str(cfg["gpu_index"])
    wait_sibling_sec = max(0, int(cfg.get("gpu_wait_for_sibling_sec", 0)))
    poll_sec = max(1, int(cfg.get("gpu_wait_poll_sec", 15)))
    deadline = time.monotonic() + wait_sibling_sec
    waited_once = False

    while True:
        sibling_locked_any = False
        for gpu in query_gpus():
            if requested and str(gpu.index) != requested:
                continue
            if (
                allowed is not None
                and str(gpu.index) not in allowed.split(",")
                and gpu.uuid not in allowed.split(",")
            ):
                continue
            if gpu.mem_total_mib < cfg.get("min_vram_mib", 0):
                continue
            attempt = GPULock(gpu.index)
            if not gpu.is_idle:
                # Check if this busy GPU is held by one of OUR sibling GPULocks (never wait for other users)
                if wait_sibling_sec > 0:
                    if attempt.try_acquire():
                        attempt.release()
                    else:
                        sibling_locked_any = True
                continue
            if attempt.try_acquire():
                # Recheck after acquiring the advisory lock; other users may not use our lock.
                fresh = next(g for g in query_gpus() if g.uuid == gpu.uuid)
                if not fresh.is_idle:
                    attempt.release()
                    continue
                os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                os.environ["CUDA_VISIBLE_DEVICES"] = gpu.uuid
                try:
                    yield {
                        "index": gpu.index,
                        "uuid": gpu.uuid,
                        "name": gpu.name,
                        "vram_mib": gpu.mem_total_mib,
                    }
                finally:
                    attempt.release()
                return
            else:
                sibling_locked_any = True

        if wait_sibling_sec > 0 and sibling_locked_any and time.monotonic() < deadline:
            if not waited_once:
                print(
                    f"[preflight] All free GPUs are currently locked by sibling Phase 1 runs; "
                    f"waiting politely up to {wait_sibling_sec}s (never touching other users' GPUs)...",
                    flush=True,
                )
                waited_once = True
            time.sleep(poll_sec)
            continue
        break

    raise RuntimeError(
        "No idle GPU satisfies the explicitly allowed devices and VRAM requirement; stopped without waiting or using an occupied GPU"
    )


def provenance(cfg):
    versions = {}
    for name in ["torch", "triton", "vllm", "transformers", "huggingface_hub", "numpy"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    commit = os.environ.get("ORX_COMMIT")
    if not commit:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = "snapshot"
    return {
        "versions": versions,
        "commit": commit,
        "config": cfg,
        "platform": platform.platform(),
    }


def inkling_capabilities():
    import importlib
    import inspect

    required = {
        "vllm.models.inkling2.nvidia.loop": ["Inkling2LoopModel"],
        "vllm.models.inkling2.nvidia.moe": ["Inkling2MoE"],
        "vllm.models.inkling2.nvidia.ops.moe": [
            "_TOKENS_DONE",
            "_place_experts",
            "_selection_keys",
            "route",
        ],
        "vllm.models.inkling2.nvidia.ops.trtllm_bmm": [
            "ExpertPlan",
            "expert_plan",
            "operand",
        ],
    }
    sources = {}
    for name, attrs in required.items():
        module = importlib.import_module(name)
        for attr in attrs:
            if not hasattr(module, attr):
                raise RuntimeError(
                    f"Pinned Inkling private API missing {name}.{attr}; use the documented vLLM build"
                )
        source = inspect.getsourcefile(module)
        sources[name] = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopModel

    if not hasattr(Inkling2LoopModel, "_run_layer"):
        raise RuntimeError("Inkling _run_layer instrumentation interface missing")
    return sources
