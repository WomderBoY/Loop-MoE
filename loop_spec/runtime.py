"""Real model adapters for diagnostic probes; imports are server-only.

Collect in eager mode, one unchunked request at a time. These calls are NOT
used for latency claims. H1/H6 have their own native-kernel CUDA-graph timing.
"""

from __future__ import annotations
import types
from pathlib import Path
import torch
from .config import PROFILES, topology


def _first_tensor(output):
    return output[0] if isinstance(output, (tuple, list)) else output


class Inkling:
    kernel_name = (
        "Inkling native NVFP4/MXFP8 expert GEMMs + masked/forced Triton router"
    )

    def __init__(self, model_path, cfg):
        import os

        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM
        from loop_research.inkling2_vllm_hook import extract_vllm_model_from_llm

        self.cfg = cfg
        self.profile = PROFILES["inkling"]
        self.topo = topology("inkling")
        self.experts, self.k = self.profile["experts"], self.profile["k"]
        self.llm = LLM(
            model=str(model_path),
            tensor_parallel_size=1,
            trust_remote_code=False,
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            max_num_seqs=1,
            max_model_len=cfg["max_model_len"],
            max_num_batched_tokens=cfg["max_model_len"],
            gpu_memory_utilization=cfg["gpu_memory_utilization"],
            limit_mm_per_prompt={"image": 0},
            seed=cfg["seed"],
        )
        self.outer = extract_vllm_model_from_llm(self.llm)
        self.model = self.outer.model
        self.tokenizer = self.llm.get_tokenizer()
        self.eos = self.tokenizer.eos_token_id
        self.hidden = self.profile["hidden"]
        self.vocab = int(self.model.config.vocab_size)  # excludes padded LM-head rows
        if (
            len(self.model.layers) != 24
            or self.model.loop_core != range(6, 18)
            or self.model.config.num_loop_passes != 3
        ):
            raise RuntimeError("Inkling topology changed; update/validate the adapter")
        if not all(
            hasattr(self.model.layers[i].mlp.experts, "sm120") for i in range(24)
        ):
            raise RuntimeError(
                "Unsupported vLLM Inkling expert interface; see preflight"
            )
        self._benchmark_x = {}

    def encode(self, text):
        from .tokenization import token_ids

        return token_ids(
            self.tokenizer.encode(text, add_special_tokens=True), vocab_size=self.vocab
        )

    def encode_prompt(self, row):
        from .tokenization import encode_prompt

        return encode_prompt(self.tokenizer, row, vocab_size=self.vocab)

    def generate(self, ids, count):
        from vllm import SamplingParams
        from .tokenization import token_ids

        out = self.llm.generate(
            [{"prompt_token_ids": token_ids(ids, vocab_size=self.vocab)}],
            SamplingParams(temperature=0, max_tokens=count),
            use_tqdm=False,
        )
        return list(out[0].outputs[0].token_ids)

    def _call(self, ids):
        from vllm import SamplingParams

        if len(ids) + 1 > self.cfg["max_model_len"]:
            raise ValueError("Input exceeds max_model_len; no silent truncation")
        return self.llm.generate(
            [{"prompt_token_ids": ids}],
            SamplingParams(temperature=0, max_tokens=1),
            use_tqdm=False,
        )

    def _native_ids(self, moe, x):
        if hasattr(moe, "routed_expert_ids"):
            return moe.routed_expert_ids(x.contiguous())
        from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts

        return select_experts(
            x.contiguous(),
            moe.gate.weight,
            moe.gate.bias,
            moe.gate.topk,
            moe.gate.route_scale,
            moe.all_experts,
        )[0]

    def _route_forward(
        self, moe, x, *, allowed=None, forced=None, renorm=False, gamma=1.0
    ):
        from .inkling_route import _build_masked_route
        from vllm.models.inkling2.nvidia.ops.trtllm_bmm import expert_plan, ExpertPlan
        from loop_research.inkling2_vllm_hook import _bucket_eager_max_ctas

        gate, experts = moe.gate, moe.experts
        if not (experts.sm120 or experts.sm100):
            raise RuntimeError(
                "Masked Inkling probes require native SM100/SM120 kernels; no silent fallback"
            )
        plan = expert_plan(
            x.shape[0], gate.topk, experts.num_experts, experts.nvfp4, experts.shapes
        )
        # Fixed shape, computed before graph execution; native expert weight format unchanged.
        if plan.kernels == (0, 0):
            plan = ExpertPlan(
                plan.tile, max(2, _bucket_eager_max_ctas(plan.max_ctas)), plan.kernels
            )
        route_fn = _build_masked_route()
        routing, quantized = route_fn(
            x.contiguous(),
            gate.weight,
            gate.bias,
            gate.counters,
            experts.counts,
            self.k,
            self.k,
            float(gate.route_scale),
            gamma,
            True,
            experts.expert_bounds,
            plan,
            *experts.scales("w13"),
            allowed=allowed,
            forced=forced,
            renorm=renorm,
        )
        return experts(x, routing, quantized, plan, reduce=True, push=None)

    def verify_route(self):
        moe = self.model.layers[self.cfg["h1"]["layers"][0]].mlp
        x = torch.randn(8, self.hidden, device="cuda", dtype=torch.bfloat16)
        native = moe(x)
        full = torch.ones(8, self.experts, device="cuda", dtype=torch.bool)
        test = self._route_forward(moe, x, allowed=full)
        zero = self._route_forward(moe, x, allowed=~full)
        diff = float((native.float() - test.float()).abs().max())
        if not torch.allclose(native, test, rtol=0.015, atol=0.03):
            raise RuntimeError(
                f"Masked/native Inkling route parity failed: max_abs={diff}"
            )
        if not bool(torch.isfinite(zero).all()) or not bool((zero == 0).all()):
            raise RuntimeError("Zero-expert residual fallback is not finite/exact zero")
        return {
            "max_abs": diff,
            "all_expert_mask_matches_native": True,
            "zero_expert_exact_zero": True,
            "test_dtype": str(x.dtype),
            "is_fp32_lossless_certificate": False,
        }

    def union_callable(self, lid, tokens, ids):
        # Same X and weights for every union at a fixed (layer,M); change only route IDs.
        key = (lid, tokens)
        if key not in self._benchmark_x:
            self._benchmark_x[key] = torch.randn(
                tokens, self.hidden, dtype=torch.bfloat16, device="cuda"
            )
        x = self._benchmark_x[key]
        moe = self.model.layers[lid].mlp
        return lambda: self._route_forward(moe, x, forced=ids)

    @torch.inference_mode()
    def trace(self, ids, *, screen=None):
        routes, features, final_top1, patches = {}, {}, [], []
        native = self.model._run_layer
        expected = len(ids)

        def run_layer(this, i, pass_idx, *args, **kwargs):
            output = native(i, pass_idx, *args, **kwargs)
            if i == self.profile["end"] - 1:
                feat = _first_tensor(output[1])
                # The pinned native conv_mix returns (queries, tokens, hidden).
                # Retain the first query stream, matching the list-output case.
                if feat.ndim == 3:
                    feat = feat[0]
                if feat.shape != (expected, self.hidden):
                    raise RuntimeError(
                        f"Unchunked feature alignment failed: {feat.shape}, expected T={expected}"
                    )
                features[pass_idx] = feat.detach().cpu()
            return output

        self.model._run_layer = types.MethodType(run_layer, self.model)
        try:
            for lid, layer in enumerate(self.model.layers):
                moe, original = layer.mlp, layer.mlp.forward
                patches.append((moe, original))

                def make_wrapper(lid, moe, original):
                    def wrapped(x, reduce=True, push=None, lora=None, pass_idx=0):
                        if x.shape[0] != expected:
                            raise RuntimeError(
                                f"Prefill row alignment failed: T={x.shape[0]}, expected {expected}"
                            )
                        native_ids = self._native_ids(moe, x)
                        routes[(lid, pass_idx)] = (
                            native_ids.detach().cpu().to(torch.int16)
                        )
                        restricted = (
                            screen is not None
                            and pass_idx == 0
                            and lid < self.profile["end"]
                        )
                        if not restricted:
                            return original(
                                x,
                                reduce=reduce,
                                push=push,
                                lora=lora,
                                pass_idx=pass_idx,
                            )
                        if not reduce or push is not None or lora is not None:
                            raise RuntimeError(
                                "Screening requires TP=1 without fused allreduce/LoRA"
                            )
                        prefix = screen["prefix_len"]
                        if prefix <= 0 or prefix >= expected:
                            raise ValueError(
                                "Screening must have an exact prefix and nonempty draft suffix"
                            )
                        from .tensor_ops import screen_native_intersection

                        logits = torch.nn.functional.linear(
                            x.float(), moe.gate.weight.float()
                        )
                        lp = torch.nn.functional.logsigmoid(
                            logits.gather(1, native_ids.long())
                        )
                        weights = torch.softmax(lp, -1) * moe.gate.route_scale
                        _, _, pool = screen_native_intersection(
                            native_ids[prefix:],
                            weights[prefix:],
                            native_ids[prefix - 1 : prefix],
                            self.experts,
                            quota=screen["quota"],
                            noise=screen["noise"],
                        )
                        # Prefix exact, suffix approximated; scratch request is always discarded.
                        allowed = torch.ones(
                            expected, self.experts, device=x.device, dtype=torch.bool
                        )
                        allowed[prefix:] = pool
                        if screen["noise"] > 0:
                            significant = torch.zeros_like(allowed[prefix:])
                            significant.scatter_(
                                1,
                                native_ids[prefix:].long(),
                                weights[prefix:] > screen["noise"],
                            )
                            allowed[prefix:] &= significant
                        return self._route_forward(
                            moe,
                            x,
                            allowed=allowed,
                            renorm=screen["renorm"],
                            gamma=screen.get("gamma", 1.0),
                        )

                    return wrapped

                moe.forward = make_wrapper(lid, moe, original)

            def output_hook(module, args, out):
                hidden = _first_tensor(out)
                for start in range(0, expected, 32):
                    logits = self.outer.compute_logits(hidden[start : start + 32])
                    final_top1.append(logits.argmax(-1).detach().cpu())

            handle = self.outer.register_forward_hook(output_hook)
            try:
                self._call(ids)
            finally:
                handle.remove()
        finally:
            self.model._run_layer = native
            for moe, original in patches:
                moe.forward = original
        if len(routes) != len(self.topo) or len(features) != self.profile["loops"]:
            raise RuntimeError("Missing logical visits in trace")
        return {
            "token_ids": torch.tensor(ids),
            "routes": torch.stack([routes[(v["layer"], v["loop"])] for v in self.topo]),
            "features": torch.stack(
                [features[r] for r in range(self.profile["loops"])]
            ),
            "final_top1": torch.cat(final_top1),
            "topology": self.topo,
            "screen": screen,
            "feature_kind": "first-query-next-sublayer-mix-after-core-pass",
        }

    def next_logits(self, ids):
        result = []

        def output_hook(module, args, out):
            result.append(
                self.outer.compute_logits(_first_tensor(out)[-1:]).float().cpu()[0]
            )

        handle = self.outer.register_forward_hook(output_hook)
        try:
            self._call(ids)
        finally:
            handle.remove()
        return result[0].tolist()


class IFM:
    kernel_name = "project IFM zero-copy Triton indexed expert kernel (auxiliary, not grouped GEMM)"

    def __init__(self, model_path, cfg, xllm_dir):
        from loop_research.ifm_runtime import (
            bootstrap_xllm,
            load_ifm_model_for_autograd,
        )

        bootstrap_xllm(xllm_dir, attention_backend="sdpa")
        self.model, self.tokenizer, _ = load_ifm_model_for_autograd(
            model_path, device="cuda:0", attention_backend="sdpa"
        )
        self.cfg, self.profile = cfg, PROFILES[cfg["model"]]
        self.topo = topology(cfg["model"])
        self.k, self.experts = self.profile["k"], self.profile["experts"]
        if (
            len(self.model.layers),
            int(self.model.loop_start_layer),
            int(self.model.loop_end_layers),
            int(self.model.loop_times),
        ) != (
            self.profile["layers"],
            self.profile["start"],
            self.profile["end"],
            self.profile["loops"],
        ):
            raise RuntimeError("IFM topology differs from profile")
        from loop_research.ifm_fast_engine import IFMFastMoEExecutor

        old_topo = [dict(vid=i, layer_id=v["layer"]) for i, v in enumerate(self.topo)]
        self.fast = IFMFastMoEExecutor(self.model, old_topo, [2] * len(old_topo))
        self.hidden, self.vocab = (
            self.fast.model_dim,
            self.model.output.weight.shape[0]
            if hasattr(self.model.output, "weight")
            else 0,
        )
        self.eos = getattr(self.tokenizer, "eos_id", None)
        self._benchmark_x = {}

    def encode(self, text):
        return self.tokenizer.encode(text, bos=True, eos=False)

    def encode_prompt(self, row):
        return self.encode(row["prompt"])

    @torch.inference_mode()
    def next_logits(self, ids):
        return (
            self.model(
                torch.tensor([ids], device="cuda"), multi_segments=False, cache=None
            )[0][0, -1]
            .float()
            .cpu()
            .tolist()
        )

    def generate(self, ids, count):
        result = []
        for _ in range(count):
            token = max(enumerate(self.next_logits(ids + result)), key=lambda x: x[1])[
                0
            ]
            result.append(token)
            if token == self.eos:
                break
        return result

    @torch.inference_mode()
    def trace(self, ids, *, screen=None):
        routes, features, calls, handles = {}, {}, [0] * self.profile["layers"], []
        for lid, layer in enumerate(self.model.layers):

            def router_hook(module, args, out, lid=lid):
                scores, idx = out[0], out[1]
                loop = calls[lid]
                calls[lid] += 1
                routes[(lid, loop)] = (
                    idx.reshape(len(ids), self.k).detach().cpu().to(torch.int16)
                )
                if screen is None or loop != 0 or lid >= self.profile["end"]:
                    return out
                from .tensor_ops import screen_native_intersection

                prefix = screen["prefix_len"]
                if not 0 < prefix < len(ids):
                    raise ValueError("Invalid screening suffix")
                flat_ids, flat_weights = (
                    idx.reshape(-1, self.k),
                    scores.reshape(-1, self.k),
                )
                _, masked, _ = screen_native_intersection(
                    flat_ids[prefix:],
                    flat_weights[prefix:],
                    flat_ids[prefix - 1 : prefix],
                    self.experts,
                    quota=screen["quota"],
                    noise=screen["noise"],
                    gamma=screen.get("gamma", 1.0),
                    renormalize=screen["renorm"],
                )
                new_scores = flat_weights.clone()
                new_scores[prefix:] = masked
                return (new_scores.reshape_as(scores), *out[1:])

            def layer_hook(module, args, out, lid=lid):
                if lid == self.profile["end"] - 1:
                    features[calls[lid] - 1] = _first_tensor(out)[0].detach().cpu()

            handles += [
                layer.moe.router.register_forward_hook(router_hook),
                layer.register_forward_hook(layer_hook),
            ]
        try:
            out = self.model(
                torch.tensor([ids], device="cuda"), multi_segments=False, cache=None
            )[0]
            final = out[0].argmax(-1).detach().cpu()
            self.vocab = out.shape[-1]
        finally:
            for handle in handles:
                handle.remove()
        if len(routes) != len(self.topo) or len(features) != self.profile["loops"]:
            raise RuntimeError("IFM logical visit or feature alignment failed")
        return {
            "token_ids": torch.tensor(ids),
            "routes": torch.stack([routes[(v["layer"], v["loop"])] for v in self.topo]),
            "features": torch.stack(
                [features[r] for r in range(self.profile["loops"])]
            ),
            "final_top1": final,
            "topology": self.topo,
            "screen": screen,
            "feature_kind": "layer-output-after-core-pass",
            "screening_note": "diagnostic zero weights; native IFM dispatch may still read dropped experts",
        }

    def union_callable(self, lid, tokens, ids):
        from loop_research.ifm_fast_engine import triton_indexed_moe_decode

        key = (lid, tokens)
        if key not in self._benchmark_x:
            self._benchmark_x[key] = torch.randn(
                tokens, self.hidden, dtype=torch.bfloat16, device="cuda"
            )
        x, weights = (
            self._benchmark_x[key],
            torch.full(
                (tokens, self.k), 1 / self.k, dtype=torch.bfloat16, device="cuda"
            ),
        )
        views = self.fast._w_views[lid]
        return lambda: triton_indexed_moe_decode(x, ids, weights, *views)

    def verify_route(self):
        from loop_research.ifm_fast_engine import (
            triton_indexed_moe_decode,
            pytorch_indexed_moe_ref,
        )

        x = torch.randn(2, self.hidden, dtype=torch.bfloat16, device="cuda")
        ids = torch.tensor([[0, 1], [1, 2]], device="cuda")
        weights = torch.full((2, 2), 0.5, device="cuda", dtype=torch.bfloat16)
        views = self.fast._w_views[0]
        test, ref = (
            triton_indexed_moe_decode(x, ids, weights, *views),
            pytorch_indexed_moe_ref(x, ids, weights, *views),
        )
        diff = float((test.float() - ref.float()).abs().max())
        if not torch.allclose(test, ref, atol=0.05, rtol=0.02):
            raise RuntimeError(f"IFM fused/reference MoE mismatch: {diff}")
        return {
            "max_abs": diff,
            "test_dtype": str(x.dtype),
            "is_fp32_lossless_certificate": False,
        }


def create_adapter(model_path, cfg, xllm_dir=None):
    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"Model directory missing: {model_path}")
    return (
        Inkling(model_path, cfg)
        if cfg["model"] == "inkling"
        else IFM(model_path, cfg, xllm_dir)
    )
