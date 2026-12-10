"""Official WaveFront/LoopSpec schedulers with a full-prefix Inkling diagnostic.

This is an executable GREEDY CORRECTNESS REFERENCE, not a faithful incremental
performance port. At each readout the oracle recomputes the entire prefix at
that readout's depth. Consequently shallow prompt KV differs from the authors'
full-depth prefill, and no intermediate hidden computation is reused. No timing
from this module is eligible for a method-speed comparison table.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

MANIFEST = Path(__file__).with_name("inkling_baselines_manifest.json")


def verify_sources(root: Path) -> dict:
    manifest = json.loads(MANIFEST.read_text())
    for method, record in manifest["upstream"].items():
        for rel, expected in record["sha256"].items():
            path = root / method / rel
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(f"Unpinned source {path}: {actual} != {expected}")
    return manifest


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_loopspec(root: Path):
    verify_sources(root)
    return _module("_inkling_official_loopspec_pipeline", root / "loopspec/sglang_recurrent/loopspec/pipeline.py")


def load_wavefront(root: Path):
    verify_sources(root)
    # Private package name avoids collision with either project's `src` package.
    name = "_inkling_official_wavefront"
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(root / "wavefront/src/decoding")]
    sys.modules[name] = pkg
    import importlib
    return (importlib.import_module(name + ".scheduler"),
            importlib.import_module(name + ".state"),
            importlib.import_module(name + ".policy"))


@contextmanager
def temporary_loop_depth(config, depth: int):
    """Use the installed config's writable override; restore None exactly.

    num_loop_passes is a read-only computed property in pinned vLLM. Setting
    loop_num_passes changes its result without rewriting checkpoint metadata.
    This diagnostic deliberately requests shallow depths at runtime, rather
    than reconstructing or loading a new reduced-depth serving model.
    """
    if not hasattr(config, "loop_num_passes"):
        raise RuntimeError("Installed Inkling config lacks loop_num_passes override")
    original = config.loop_num_passes
    config.loop_num_passes = depth
    try:
        if config.num_loop_passes != depth:
            raise RuntimeError("Installed Inkling depth override is ineffective")
        yield
    finally:
        config.loop_num_passes = original


class VLLMFullPrefixOracle:
    """One eager native model; new request/cache lifetime for every readout.

    Depth changes happen between synchronous LLM.generate calls. The original
    full-depth model config is restored even on exceptions. Native requests
    manage both attention and convolution cache allocation/release, so this
    diagnostic never truncates raw sconv buffers or reuses speculative caches.
    """
    def __init__(self, model_path: str, *, max_model_len: int = 1024,
                 gpu_memory_utilization: float = 0.75, seed: int = 42):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM
        from ..phase1.inkling_common import extract_model_runner
        self.llm = LLM(model=model_path, tensor_parallel_size=1,
                       enforce_eager=True, enable_prefix_caching=False,
                       enable_chunked_prefill=False, async_scheduling=False,
                       max_num_seqs=1, max_num_batched_tokens=max_model_len,
                       max_model_len=max_model_len, seed=seed,
                       gpu_memory_utilization=gpu_memory_utilization,
                       limit_mm_per_prompt={"image": 0})
        self.runner = extract_model_runner(self.llm)
        self.config = self.runner.model.model.config
        self.total_depth = int(self.config.num_loop_passes)
        if self.total_depth != 3:
            raise ValueError(f"Expected Inkling R=3; found {self.total_depth}")
        self.calls = 0
        self.forwarded_prefix_tokens = 0
        self.max_model_len = max_model_len
        self.device = self.runner.device

    def logits(self, prefix: list[int], depth: int):
        import torch
        from vllm import SamplingParams
        if not prefix or not 1 <= depth <= self.total_depth:
            raise ValueError("nonempty prefix and depth in 1..R required")
        if len(prefix) + 1 > self.max_model_len:
            raise ValueError("prefix exceeds configured native request capacity")
        captured = []
        outer = self.runner.model
        original = outer.compute_logits
        def capture(*args, **kwargs):
            logits = original(*args, **kwargs)
            captured.append(logits.detach().clone())
            return logits
        outer.compute_logits = capture
        depth_context = temporary_loop_depth(self.config, depth)
        try:
            depth_context.__enter__()
            result = self.llm.generate([{"prompt_token_ids": prefix}],
                                      SamplingParams(max_tokens=1, temperature=0,
                                                     ignore_eos=True), use_tqdm=False)
            torch.cuda.synchronize(self.device)
            if len(captured) != 1:
                raise RuntimeError(f"Expected one logit call, got {len(captured)}")
            logits = captured[0][-1]
            token = result[0].outputs[0].token_ids[0]
            if int(logits.argmax().item()) != token:
                raise RuntimeError("Captured raw logits disagree with native greedy sampling")
            self.calls += 1
            self.forwarded_prefix_tokens += len(prefix)
            return logits
        finally:
            outer.compute_logits = original
            depth_context.__exit__(*sys.exc_info())

    def predict(self, prefix: list[int], depth: int) -> int:
        return int(self.logits(prefix, depth).argmax().item())


class FullPrefixLoopSpecExecutor:
    """Run the UNMODIFIED author's logical pipeline, including q2 branch pruning.

    Branch paths are immutable token tuples. Pruning selects live tuples rather
    than mutating KV: every oracle readout is an independent native request.
    This preserves logical proposal/acceptance, but not incremental numerics,
    full-depth prompt caches, or reuse. Greedy only.
    """
    def __init__(self, pipeline: Any, oracle: Any, prompt: list[int], *,
                 draft_depth: int = 1, second_step: int | None = None,
                 eos_token_id: int | None = None):
        self.pipeline = pipeline
        self.oracle = oracle
        self.prompt = tuple(prompt)
        self.schedule = pipeline.PipelineSchedule(oracle.total_depth, draft_depth, second_step)
        self.eos = eos_token_id
        self.paths: dict[int, tuple[int, ...]] = {}
        self.cycles = self.rejections = self.q2_acceptances = 0

    def should_stop(self, output_ids):
        return self.eos is not None and output_ids[-1] == self.eos

    def forward(self, lanes):
        results = []
        self.cycles += 1
        for lane in lanes:
            if lane.branch not in self.paths:
                parent = self.paths.get(lane.parent_branch, self.prompt)
                self.paths[lane.branch] = (*parent, lane.token)
            end = lane.stage + self.schedule.step_size - 1
            kind = self.schedule.endpoint_kinds.get(end)
            prediction = self.oracle.predict(list(self.paths[lane.branch]), end + 1) if kind else 0
            proposed = kind == "q1" or (kind == "q2" and prediction != lane.first_token)
            accepted = None
            if kind == "final" and lane.first_token is not None:
                if prediction == lane.first_token:
                    accepted = self.schedule.proposal_stage
                elif lane.second_token is not None and prediction == lane.second_token:
                    accepted = self.schedule.second_stage
                    self.q2_acceptances += 1
                else:
                    self.rejections += 1
            results.append(self.pipeline.PipelineResult(
                state=lane.branch, prediction=prediction, proposed=proposed,
                accepted_stage=accepted,
                proposal_action="argmax" if kind == "q2" and proposed else None))
        return results

    def retain_branches(self, lanes, accepted_stage=None):
        # Keep ancestors until their newborn children have materialized paths.
        # The logical tree is tiny (R=3); immutable prefixes cannot contaminate
        # another branch. Empty retention releases the entire request.
        if not lanes:
            self.paths.clear()


class FullPrefixWavefrontBlocks:
    """Official WFD P/R/C interface, evaluated through the diagnostic oracle."""
    def __init__(self, oracle, state_module):
        self.oracle, self.types = oracle, state_module
        self.T_total = oracle.total_depth
        self.prompt = []

    def prefill(self, input_ids, T_total, T_draft):
        self.prompt = input_ids.flatten().tolist()
        state = self.types.WavefrontState(prefix_len=len(self.prompt),
                                         T_total=T_total, T_draft=T_draft)
        return state, self.oracle.logits(self.prompt, T_total)

    def P_dyn(self, state):
        state.active_r.extend(state.active_p)
        state.active_p = []
        return state, True

    def R_dyn(self, state):
        from copy import copy
        ongoing = []
        for token in state.active_r:
            if not token.is_alive:
                continue
            token.step += 1
            if token.step == state.T_total:
                token.role = "verify"
                state.active_c.append(token)
            else:
                ongoing.append(token)
                if token.step == state.T_draft:
                    state.active_c.append(copy(token))
        state.active_r = ongoing
        return state, bool(state.active_c)

    def C_multi_dyn(self, state):
        tokens = sorted(state.active_c, key=lambda t: (t.role != "verify", t.position))
        logits = []
        for source in tokens:
            prefix = list(self.prompt)
            for pos in range(state.prefix_len, source.position + 1):
                offset = pos - state.prefix_len
                if offset < len(state.committed):
                    prefix.append(state.committed[offset])
                else:
                    tok = state.find_active_prc(pos)
                    if tok is None:
                        raise RuntimeError(f"Missing speculative source at position {pos}")
                    prefix.append(tok.token_id)
            logits.append(self.oracle.logits(prefix, source.step))
        return state, sum(t.role == "verify" for t in tokens), logits


def generate_reference(method: str, oracle: Any, prompt_ids: list[int], *,
                       upstream_root: Path, max_new_tokens: int = 128,
                       draft_depth: int = 1, second_step: int | None = None,
                       eos_token_id: int | None = None) -> dict:
    """Callable B1 harness API. Output is explicitly excluded from speed tables."""
    if method not in ("ar", "wavefront", "loopspec"):
        raise ValueError(method)
    if not prompt_ids or max_new_tokens < 1:
        raise ValueError("nonempty prompt and positive generation budget required")
    if not 1 <= draft_depth < oracle.total_depth:
        raise ValueError("draft depth must be 1..R-1")
    t0 = time.perf_counter()
    trace = {}
    if method == "ar":
        tokens = []
        while len(tokens) < max_new_tokens:
            tokens.append(oracle.predict(prompt_ids + tokens, oracle.total_depth))
            if tokens[-1] == eos_token_id:
                break
    elif method == "loopspec":
        pipeline = load_loopspec(upstream_root)
        executor = FullPrefixLoopSpecExecutor(pipeline, oracle, prompt_ids,
                                             draft_depth=draft_depth,
                                             second_step=second_step,
                                             eos_token_id=eos_token_id)
        first = oracle.predict(prompt_ids, oracle.total_depth)
        if first == eos_token_id:
            tokens = [first]
        else:
            tokens = pipeline.continue_pipelined(first, max_new_tokens, executor)
        trace = {"cycles": executor.cycles, "rejections": executor.rejections,
                 "q2_acceptances": executor.q2_acceptances}
    else:
        import torch
        scheduler, state_module, policy_module = load_wavefront(upstream_root)
        blocks = FullPrefixWavefrontBlocks(oracle, state_module)
        policy = policy_module.SsdPolicy(T_total=oracle.total_depth, T_draft=draft_depth)
        tokens, official_trace = scheduler.generate_wavefront_dynamic(
            blocks, torch.tensor(prompt_ids, device=oracle.device), max_new_tokens,
            policy, eos_token_id)
        trace = {"cycles": official_trace.n_r_calls,
                 "rejections": official_trace.n_drafts_rejected}
    return {"method": method, "token_ids": tokens, "trace": trace,
            "diagnostic_wall_s": time.perf_counter() - t0,
            "backend": "full_prefix_depth_recompute", "formal_speed_eligible": False,
            "prefix_semantics": "all prefix positions recomputed at readout depth"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--prompt-ids", type=Path, help="JSON array of token IDs")
    parser.add_argument("--method", choices=("ar", "wavefront", "loopspec"), default="loopspec")
    parser.add_argument("--draft-depth", type=int, default=1)
    parser.add_argument("--second-step", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--eos-token-id", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument("--parity", action="store_true", help="Also run matched full-prefix AR and compare tokens")
    args = parser.parse_args()
    verify_sources(args.upstream_root)
    if args.check_sources:
        print(json.dumps({"sources_verified": True, "model_loaded": False}))
        return
    if not args.model or not args.prompt_ids:
        parser.error("execution requires --model and --prompt-ids")
    oracle = VLLMFullPrefixOracle(args.model, max_model_len=args.max_model_len)
    row = generate_reference(args.method, oracle, json.loads(args.prompt_ids.read_text()),
                             upstream_root=args.upstream_root,
                             max_new_tokens=args.max_new_tokens, draft_depth=args.draft_depth,
                             second_step=args.second_step, eos_token_id=args.eos_token_id)
    if args.parity:
        ar = generate_reference("ar", oracle, json.loads(args.prompt_ids.read_text()),
                                upstream_root=args.upstream_root,
                                max_new_tokens=args.max_new_tokens, eos_token_id=args.eos_token_id)
        a, b = ar["token_ids"], row["token_ids"]
        row["ar_token_ids"] = a
        row["greedy_parity"] = a == b
        row["first_divergence"] = next((i for i, pair in enumerate(zip(a, b))
                                         if pair[0] != pair[1]),
                                        min(len(a), len(b)) if len(a) != len(b) else None)
    row.update(oracle_calls=oracle.calls, forwarded_prefix_tokens=oracle.forwarded_prefix_tokens)
    payload = json.dumps(row, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)
    if args.parity and not row["greedy_parity"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
