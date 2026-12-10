"""Experimental eager B1 Inkling cache contexts and native WaveFront backend.

Uses the model's allocated cache tensors exclusively, with simple contiguous
block tables. No native LLM requests may run concurrently with this backend.
Native cache/layout guardrails fail closed. GPU parity has NOT been established.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import time
from typing import Any

from .inkling_baselines import load_wavefront
from .inkling_recurrent_primitives import InklingRecurrentPrimitives


def _inference_mode(function):
    """Lazy torch import keeps pure Python branch tests dependency-free."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        import torch
        with torch.inference_mode():
            return function(*args, **kwargs)
    return wrapped


def validate_kernel_page_stride(group):
    """Contiguous working pages must not span other layers' packed pages."""
    kernel_size = group.kernel_block_size or group.kv_cache_spec.block_size
    natural_stride = group.kv_cache_spec.block_size // kernel_size
    actual_stride = group.kernel_block_stride
    if actual_stride not in (0, natural_stride):
        raise RuntimeError(
            f"Interleaved packed KV pages unsupported: kernel_block_stride={actual_stride}, "
            f"contiguous stride={natural_stride}. Use a layer-compact LBNHC cache layout; "
            "do not bypass native packed-page mapping.")


def reserve_group_pages(attn_groups, kv_groups, capacity, num_blocks):
    """Reserve distinct manager-block IDs in vLLM's SHARED device page pool.

    KVCacheTensor groups overlay bytes (kv_cache_interface.py:631-641). Only
    owners within the same kv_cache_group_id may share a physical block table.
    Block zero is kept reserved, matching native BlockPool's null convention.
    """
    if capacity <= 0:
        raise ValueError("Cache capacity must be positive")
    plans, cursor = {}, 1
    for outer_id, groups in enumerate(attn_groups):
        for group in groups:
            gid = getattr(group, "kv_cache_group_id", outer_id)
            if gid != outer_id or not 0 <= gid < len(kv_groups):
                raise RuntimeError("Attention group and native KV group IDs disagree")
            native = kv_groups[gid]
            if getattr(native, "host_resident", False):
                raise RuntimeError("Native B1 context requires device-resident cache groups")
            manager_size = native.block_size
            if group.kv_cache_spec.block_size != manager_size:
                raise RuntimeError("Native manager/attention-group block sizes disagree")
            if gid not in plans:
                count = (capacity + manager_size - 1) // manager_size
                if cursor + count > num_blocks:
                    raise RuntimeError(
                        f"Shared KV pool capacity insufficient: group {gid} needs "
                        f"manager blocks [{cursor},{cursor + count}), pool has {num_blocks}")
                plans[gid] = {"kv_cache_group_id": gid, "manager_base": cursor,
                              "manager_end": cursor + count, "manager_block_size": manager_size}
                cursor += count
    return plans


def kernel_page_range(plan, kernel_size, capacity):
    manager_size = plan["manager_block_size"]
    if kernel_size <= 0 or manager_size % kernel_size:
        raise RuntimeError("Kernel block size must divide native manager block size")
    ratio = manager_size // kernel_size
    base = plan["manager_base"] * ratio
    count = (capacity + kernel_size - 1) // kernel_size
    return {**plan, "kernel_base": base, "kernel_end": base + count,
            "kernel_block_size": kernel_size}


def native_cache_token_axis(owner, cache, block_size):
    """Pinned vLLM exposes logical [B,H,N,C] views for every cache owner.

    vllm/v1/kv_cache_interface.py:299-315,359-367 defines this independently
    of physical layout stride order. Inkling attention transposes axes 1/2
    only when deriving its attention-kernel view (attention.py:360-369).
    Never infer a token axis from equal-sized dimensions.
    """
    heads = int(owner.num_kv_heads)
    width = int(owner.head_size if hasattr(owner, "stream_ranges") else 2 * owner.head_dim)
    expected_tail = (heads, block_size, width)
    if cache.ndim != 4 or tuple(cache.shape[1:]) != expected_tail:
        raise RuntimeError(
            f"Unsupported native BHNC cache for {owner.prefix}: {tuple(cache.shape)}; "
            f"expected [blocks,{heads},{block_size},{width}]")
    return 2


def cache_token_row(cache, block_size, token_axis, position, base_block=0):
    """Return a writable [heads,channels] row under an explicit layout contract."""
    block, offset = divmod(position, block_size)
    block += base_block
    if token_axis == 1:
        return cache[block, offset]
    if token_axis == 2:
        return cache[block, :, offset, :]
    raise ValueError(f"Unsupported explicit token axis {token_axis}")


def clear_cache_rows(cache, token_axis, blocks, offsets):
    """Vectorized suffix invalidation; independent of physical tensor strides."""
    if token_axis == 1:
        cache[blocks, offsets] = 0
    elif token_axis == 2:
        cache[blocks, :, offsets, :] = 0
    else:
        raise ValueError(f"Unsupported explicit token axis {token_axis}")


class NativeB1CacheContext:
    """Direct B1 metadata over reserved physical pages of native cache owners.

    All recurrent pass owners are already distinct in native Inkling. WaveFront
    uses ONE coda timeline, matching pinned Parcae WaveFront's coda_base slots.
    Prefix pages are never recycled in this first eager backend. Absolute slots
    make attention and short-convolution suffix invalidation unambiguous.
    """
    def __init__(self, runner: Any, capacity: int):
        import torch
        self.runner, self.capacity = runner, capacity
        self.device = runner.device
        self.entries = []
        self.layout_audit = []
        self.page_ranges = {}
        group_plans = reserve_group_pages(
            runner.attn_groups, runner.kv_cache_config.kv_cache_groups,
            capacity, runner.kv_cache_config.num_blocks)
        owners = runner.vllm_config.compilation_config.static_forward_context
        for outer_id, group_list in enumerate(runner.attn_groups):
            for group in group_list:
                validate_kernel_page_stride(group)
                builder = group.get_metadata_builder()
                block_size = group.kernel_block_size or group.kv_cache_spec.block_size
                blocks = (capacity + block_size - 1) // block_size
                gid = getattr(group, "kv_cache_group_id", outer_id)
                page_range = kernel_page_range(group_plans[gid], block_size, capacity)
                base, end = page_range["kernel_base"], page_range["kernel_end"]
                block_table = torch.arange(base, end, dtype=torch.int32, device=self.device).unsqueeze(0)
                for name in group.layer_names:
                    owner = owners[name]
                    cache = owner.kv_cache
                    # Logical BHNC for BOTH attention and sconv, independent
                    # of LBNHC versus other physical stride layouts.
                    token_axis = native_cache_token_axis(owner, cache, block_size)
                    if cache.shape[0] < end:
                        raise RuntimeError(f"Insufficient physical pages for {name}: need [{base},{end}), have {cache.shape[0]}")
                    self.page_ranges[name] = page_range
                    self.entries.append((name, owner, cache, block_size, blocks, token_axis, builder, block_table))
                    self.layout_audit.append({
                        "owner": name, "owner_class": type(owner).__name__,
                        "shape": list(cache.shape), "strides": list(cache.stride()),
                        "token_axis": token_axis, "kernel_block_size": block_size,
                        "kernel_block_stride": group.kernel_block_stride,
                        **page_range,
                    })
        if not self.entries:
            raise RuntimeError("No native cache owners found")
        self.reset()

    @_inference_mode
    def reset(self):
        for name, _, cache, _, _, _, _, _ in self.entries:
            pages = self.page_ranges[name]
            cache[pages["kernel_base"]:pages["kernel_end"]].zero_()

    @_inference_mode
    def drop_positions_at_and_after(self, position: int):
        import torch
        if not 0 <= position <= self.capacity:
            raise ValueError("rollback outside reserved capacity")
        if position == self.capacity:
            return
        positions = torch.arange(position, self.capacity, device=self.device, dtype=torch.long)
        for name, _, cache, size, _, axis, _, _ in self.entries:
            blocks, offsets = positions // size + self.page_ranges[name]["kernel_base"], positions % size
            clear_cache_rows(cache, axis, blocks, offsets)

    def _selected_entries(self, names=None):
        if names is None:
            return self.entries
        names = list(names)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate cache owner names in prefix selection")
        available = {entry[0]: entry for entry in self.entries}
        missing = set(names) - set(available)
        if missing:
            raise ValueError(f"Unknown cache owners in prefix selection: {sorted(missing)}")
        return [available[name] for name in names]

    @_inference_mode
    def snapshot_prefix(self, length, names=None):
        if not 0 <= length <= self.capacity:
            raise ValueError("Prefix snapshot outside context capacity")
        snapshot = {}
        for name, _, cache, size, _, _, _, _ in self._selected_entries(names):
            base = self.page_ranges[name]["kernel_base"]
            count = (length + size - 1) // size
            snapshot[name] = {"kernel_base": base, "blocks": count,
                              "pages": cache[base:base + count].clone()}
        return snapshot

    @_inference_mode
    def restore_prefix(self, snapshot, names=None):
        entries = self._selected_entries(names)
        missing = {entry[0] for entry in entries} - set(snapshot)
        if missing:
            raise RuntimeError(f"Prefix snapshot lacks selected cache owners: {sorted(missing)}")
        for name, _, cache, _, _, _, _, _ in entries:
            saved = snapshot[name]
            base, count = saved["kernel_base"], saved["blocks"]
            pages = self.page_ranges[name]
            if base != pages["kernel_base"] or base + count > pages["kernel_end"]:
                raise RuntimeError("Snapshot physical page range differs from current context")
            cache[base:base + count].copy_(saved["pages"])

    @contextmanager
    def forward(self, positions, *, audit=None):
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import set_forward_context
        from vllm.v1.attention.backend import CommonAttentionMetadata
        q = int(positions.numel())
        if q < 1:
            raise ValueError("empty forward")
        host_positions = positions.tolist()
        start, end = host_positions[0], host_positions[-1]
        if host_positions != list(range(start, end + 1)) or end >= self.capacity:
            raise ValueError("B1 context requires contiguous positions within capacity")
        q_cpu = torch.tensor([0, q], dtype=torch.int32)
        seq_cpu = torch.tensor([end + 1], dtype=torch.int32)
        q_gpu, seq_gpu = q_cpu.to(self.device), seq_cpu.to(self.device)
        metadata, slot_mappings = {}, {}
        # Build each group's metadata once; layers sharing the builder receive
        # the same object. B1 group tables use the owner's actual kernel pages,
        # so bypass packed runner group->kernel block mapping deliberately.
        built = {}
        for name, _, _, size, _, _, builder, table in self.entries:
            base = self.page_ranges[name]["kernel_base"]
            key = id(builder), base
            if key not in built:
                slots = (positions + base * size).to(torch.int64)
                cm = CommonAttentionMetadata(
                    query_start_loc=q_gpu, query_start_loc_cpu=q_cpu,
                    seq_lens=seq_gpu, seq_lens_cpu_upper_bound=seq_cpu,
                    num_reqs=1, num_actual_tokens=q, max_query_len=q,
                    max_seq_len=end + 1, block_table_tensor=table,
                    slot_mapping=slots, positions=positions,
                    is_prefilling=torch.tensor([start == 0], dtype=torch.bool))
                built[key] = builder.build(0, cm), slots
            metadata[name], slot_mappings[name] = built[key]
        if audit is not None:
            audit.update(positions=host_positions, query_start_loc=q_cpu.tolist(),
                         seq_lens=seq_cpu.tolist(), is_prefilling=start == 0, groups=[])
            seen = set()
            for name, _, _, size, _, _, builder, _ in self.entries:
                if id(builder) in seen:
                    continue
                seen.add(id(builder))
                md = metadata[name]
                item = {"example_layer": name, "builder": type(builder).__name__,
                        "block_size": size, **self.page_ranges[name]}
                for field in ("block_table", "block_table_tensor", "slot_mapping", "query_start", "seq_idx", "query_lens_cpu",
                              "seq_lens_cpu", "num_decode_reqs", "num_prefill_reqs",
                              "num_decode_tokens", "num_prefill_tokens"):
                    value = getattr(md, field, None)
                    if value is not None:
                        item[field] = value.tolist() if hasattr(value, "tolist") else value
                audit["groups"].append(item)
        with torch.inference_mode(), set_current_vllm_config(self.runner.vllm_config):
            with set_forward_context(metadata, self.runner.vllm_config,
                                     num_tokens=q, cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                     slot_mapping=slot_mappings,
                                     is_padding=torch.zeros(q, dtype=torch.bool, device=self.device)):
                yield


class IncrementalWavefrontBlocks:
    """Actual native P / single R / C, with author's linear-wave rollback.

    Serial token execution respects scalar pass_idx. At a tick's coda endpoints,
    process final/earlier positions first, then the leading shallow source. This
    matches shared-coda causal semantics; no shallow prompt recomputation occurs.
    """
    def __init__(self, runner: Any, state_module: Any, capacity: int = 256):
        self.runner, self.types = runner, state_module
        self.model = runner.model.model
        self.device = runner.device
        self.T_total = int(self.model.config.num_loop_passes)
        if self.T_total != 3:
            raise ValueError("This Inkling backend requires R=3")
        if getattr(self.model.config, "loop_share_cache", False):
            raise ValueError("Independent per-pass KV required")
        self.cache = NativeB1CacheContext(runner, capacity)
        self.primitives = InklingRecurrentPrimitives(self.model)

    def _positions(self, start, length=1):
        import torch
        return torch.arange(start, start + length, dtype=torch.long, device=self.device)

    def prefill(self, input_ids, T_total, T_draft):
        import torch
        if T_total != self.T_total or not 1 <= T_draft < T_total:
            raise ValueError("Unsupported WaveFront depth")
        ids = input_ids.flatten()
        positions = self._positions(0, ids.numel())
        self.cache.reset()
        with self.cache.forward(positions):
            hidden = self.model(positions, self.model.embed_input_ids(ids))
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            logits = self.runner.model.compute_logits(hidden[-1:])[0]
        state = self.types.WavefrontState(prefix_len=ids.numel(), kv_cache=self.cache,
                                         T_total=T_total, T_draft=T_draft)
        return state, logits

    def P_dyn(self, state):
        import torch
        for token in state.active_p:
            positions = self._positions(token.position)
            with self.cache.forward(positions):
                ids = torch.tensor([token.token_id], device=self.device, dtype=torch.long)
                token.hidden = self.primitives.prelude(positions, self.model.embed_input_ids(ids))
            state.active_r.append(token)
        state.active_p = []
        return state, True

    def R_dyn(self, state):
        from copy import copy
        ongoing = []
        # Earlier positions first: all same-depth dependencies are ready before
        # a later position reaches that depth, even in non-dividing draft cycles.
        for token in sorted(state.active_r, key=lambda t: t.position):
            if not token.is_alive:
                continue
            with self.cache.forward(token.hidden.positions):
                self.primitives.advance(token.hidden)
            token.step += 1
            if token.step == state.T_total:
                token.role = "verify"
                state.active_c.append(token)
            else:
                ongoing.append(token)
                if token.step == state.T_draft:
                    source = copy(token)
                    source.hidden = token.hidden.clone()
                    state.active_c.append(source)
        state.active_r = ongoing
        return state, bool(state.active_c)

    def C_multi_dyn(self, state):
        tokens = sorted(state.active_c, key=lambda t: (t.role != "verify", t.position))
        logits = []
        for token in tokens:
            with self.cache.forward(token.hidden.positions):
                hidden = self.primitives.coda(token.hidden)
                logits.append(self.runner.model.compute_logits(hidden)[0])
        return state, sum(t.role == "verify" for t in tokens), logits


@_inference_mode
def generate_incremental_wavefront(runner, prompt_ids: list[int], *, upstream_root: Path,
                                   max_new_tokens: int = 16, draft_depth: int = 1,
                                   eos_token_id: int | None = None, capacity: int = 256):
    """Callable experimental backend; requires remote parity before speed use."""
    import torch
    if not prompt_ids or max_new_tokens < 1:
        raise ValueError("nonempty prompt and positive budget required")
    if len(prompt_ids) + max_new_tokens + 1 > capacity:
        raise ValueError("prompt + generation exceeds cache capacity")
    scheduler, state_module, policy_module = load_wavefront(upstream_root)
    blocks = IncrementalWavefrontBlocks(runner, state_module, capacity)
    policy = policy_module.SsdPolicy(T_total=3, T_draft=draft_depth)
    torch.cuda.synchronize(runner.device)
    start = time.perf_counter()
    tokens, trace = scheduler.generate_wavefront_dynamic(
        blocks, torch.tensor(prompt_ids, device=runner.device), max_new_tokens,
        policy, eos_token_id)
    torch.cuda.synchronize(runner.device)
    return {"method": "wavefront", "backend": "native_incremental_eager_experimental",
            "token_ids": tokens, "diagnostic_wall_s": time.perf_counter() - start,
            "formal_speed_eligible": False, "cache_layouts": blocks.cache.layout_audit,
            "trace": {"cycles": trace.n_r_calls, "rejections": trace.n_drafts_rejected}}


@_inference_mode
def generate_incremental_ar(runner, prompt_ids: list[int], *, max_new_tokens: int = 16,
                            eos_token_id: int | None = None, capacity: int = 256):
    """Matched native eager baseline using the identical direct cache context."""
    import torch
    from types import SimpleNamespace
    if not prompt_ids or max_new_tokens < 1 or len(prompt_ids) + max_new_tokens + 1 > capacity:
        raise ValueError("Invalid prompt/generation capacity")
    types = SimpleNamespace(WavefrontState=lambda **kwargs: SimpleNamespace(**kwargs))
    blocks = IncrementalWavefrontBlocks(runner, types, capacity)
    torch.cuda.synchronize(runner.device)
    start = time.perf_counter()
    state, logits = blocks.prefill(torch.tensor(prompt_ids, device=runner.device), 3, 1)
    tokens = [int(logits.argmax().item())]
    while len(tokens) < max_new_tokens and tokens[-1] != eos_token_id:
        positions = blocks._positions(len(prompt_ids) + len(tokens) - 1)
        with blocks.cache.forward(positions):
            ids = torch.tensor([tokens[-1]], dtype=torch.long, device=runner.device)
            carry = blocks.primitives.prelude(positions, blocks.model.embed_input_ids(ids))
            for _ in range(3):
                blocks.primitives.advance(carry)
            hidden = blocks.primitives.coda(carry)
            logits = runner.model.compute_logits(hidden)[0]
        tokens.append(int(logits.argmax().item()))
    torch.cuda.synchronize(runner.device)
    return {"method": "ar", "backend": "native_incremental_eager_experimental",
            "token_ids": tokens, "diagnostic_wall_s": time.perf_counter() - start,
            "formal_speed_eligible": False, "cache_layouts": blocks.cache.layout_audit}


class BranchNode:
    """One token replica; immutable ancestry plus sparse per-timeline own rows."""
    def __init__(self, branch, token, position, parent=None):
        self.branch, self.token, self.position, self.parent = branch, token, position, parent
        self.carry = None
        self.rows = {}

    def ancestors(self):
        chain, parent = [], self.parent
        while parent is not None:
            chain.append(parent)
            parent = parent.parent
        return reversed(chain)


def retain_sparse_nodes(nodes, lanes):
    """Retain actual and not-yet-initialized lanes' full physical ancestry.

    Logical LoopSpec ancestry is re-rooted after selection. Physical token
    ancestry must persist until all later depth timelines have been computed.
    """
    keep = set()
    for lane in lanes:
        node = nodes.get(lane.branch)
        if node is None:
            node = nodes.get(lane.parent_branch)
        while node is not None:
            keep.add(node.branch)
            node = node.parent
    return {branch: node for branch, node in nodes.items() if branch in keep}


class IncrementalLoopSpecExecutor:
    """Official LoopSpec pipeline executor using native sparse branch cache rows.

    At each role, restore only that role's ancestor K/V+sconv rows into the native
    working pages, execute the current input once, and snapshot its own new rows.
    Prompt cache remains immutable. Post timelines are keyed by readout depth,
    matching the author's request.post(endpoint_stages, branch_ids) mapping.
    This first eager version copies ancestry per role (cost included in timing).
    """
    def __init__(self, runner, pipeline, prompt_ids, *, draft_depth=1,
                 second_step=None, eos_token_id=None, capacity=256):
        self.runner, self.pipeline = runner, pipeline
        self.model = runner.model.model
        self.device = runner.device
        self.primitives = InklingRecurrentPrimitives(self.model)
        self.schedule = pipeline.PipelineSchedule(self.primitives.total_depth, draft_depth, second_step)
        self.cache = NativeB1CacheContext(runner, capacity)
        self.entries = {entry[0]: entry for entry in self.cache.entries}
        self.prompt_ids, self.eos = prompt_ids, eos_token_id
        self.nodes = {}
        self.role_names = {}
        core = self.model.loop_core
        for role, indexes, passes in (
            ("pre", range(core.start), [0]),
            ("core", core, range(self.primitives.total_depth)),
            ("post", range(core.stop, len(self.model.layers)), [0]),
        ):
            for pass_idx in passes:
                names = []
                for i in indexes:
                    layer = self.model.layers[i]
                    names.append(layer.attn._pass_cache(pass_idx)[0])
                    names.append(layer.conv_states[pass_idx].prefix)
                if any(name not in self.entries for name in names):
                    raise RuntimeError(f"Native cache owner missing for {role}/{pass_idx}")
                self.role_names[role, pass_idx] = names
        self.cycles = self.rejections = self.q2_acceptances = 0
        self.first = self._prefill()

    def _positions(self, position, length=1):
        import torch
        return torch.arange(position, position + length, dtype=torch.long, device=self.device)

    def _prefill(self):
        """Author request.py:111-182: pre/core once, post at EACH endpoint.

        A coda has attention and convolution in Inkling. The q1/q2/final
        prompt histories must be built from that depth's own recurrent carry,
        not borrowed from the final prompt. coda() clones carry internally.
        """
        import torch
        positions = self._positions(0, len(self.prompt_ids))
        ids = torch.tensor(self.prompt_ids, device=self.device, dtype=torch.long)
        post_names = self.role_names["post", 0]
        self.post_prompt_cache = {}
        final_logits = None
        with self.cache.forward(positions):
            carry = self.primitives.prelude(positions, self.model.embed_input_ids(ids))
            for stage in range(self.primitives.total_depth):
                self.primitives.advance(carry)
                if stage not in self.schedule.endpoint_kinds:
                    continue
                hidden = self.primitives.coda(carry)
                self.post_prompt_cache[stage] = self.cache.snapshot_prefix(
                    len(self.prompt_ids), names=post_names)
                if stage == self.primitives.total_depth - 1:
                    final_logits = self.runner.model.compute_logits(hidden[-1:])[0]
        if final_logits is None:
            raise RuntimeError("LoopSpec prompt did not reach final readout endpoint")
        return int(final_logits.argmax().item())

    def _row(self, name, position):
        _, _, tensor, size, _, axis, _, _ = self.entries[name]
        base = self.cache.page_ranges[name]["kernel_base"]
        return cache_token_row(tensor, size, axis, position, base)

    def _hydrate(self, node, names, endpoint):
        if endpoint is not None:
            if endpoint not in self.post_prompt_cache:
                raise RuntimeError(f"Missing post prompt timeline for endpoint {endpoint}")
            # Restoring whole prefix pages can cover generated slots in the
            # last page. Restore branch ancestors AFTER this, then clear self.
            self.cache.restore_prefix(self.post_prompt_cache[endpoint], names=names)
        for ancestor in node.ancestors():
            for name in names:
                key = name, endpoint
                if key not in ancestor.rows:
                    raise RuntimeError(f"Missing ancestor cache timeline {name}/{endpoint} at pos {ancestor.position}, branch {ancestor.branch}")
                self._row(name, ancestor.position).copy_(ancestor.rows[key])
        for name in names:
            self._row(name, node.position).zero_()

    def _snapshot(self, node, names, endpoint):
        for name in names:
            node.rows[name, endpoint] = self._row(name, node.position).clone()

    def should_stop(self, tokens):
        return self.eos is not None and tokens[-1] == self.eos

    def _get_node(self, lane):
        if lane.branch not in self.nodes:
            if lane.parent_branch is not None and lane.parent_branch not in self.nodes:
                raise RuntimeError("New lane lost its physical parent ancestry")
            self.nodes[lane.branch] = BranchNode(
                lane.branch, lane.token, len(self.prompt_ids) + lane.index - 1,
                self.nodes.get(lane.parent_branch))
        node = self.nodes[lane.branch]
        if node.token != lane.token:
            raise RuntimeError("A branch ID was reused with a different input token")
        return node

    def forward(self, lanes):
        import torch
        results = []
        self.cycles += 1
        # Official pipeline preserves parent-before-descendant ordering. Explicit
        # position ordering here keeps it correct even if supplied lane order
        # changes; results are returned in the original lane order below.
        outcomes = {}
        for lane in sorted(lanes, key=lambda lane: lane.index):
            node = self._get_node(lane)
            positions = self._positions(node.position)
            if node.carry is None:
                names = self.role_names["pre", 0]
                self._hydrate(node, names, None)
                with self.cache.forward(positions):
                    ids = torch.tensor([node.token], dtype=torch.long, device=self.device)
                    node.carry = self.primitives.prelude(positions, self.model.embed_input_ids(ids))
                self._snapshot(node, names, None)
            if node.carry.depth != lane.stage:
                raise RuntimeError("Logical stage and native carry depth disagree")
            for _ in range(self.schedule.step_size):
                depth = node.carry.depth
                names = self.role_names["core", depth]
                self._hydrate(node, names, None)
                with self.cache.forward(positions):
                    self.primitives.advance(node.carry)
                self._snapshot(node, names, None)
            end = node.carry.depth - 1
            kind = self.schedule.endpoint_kinds.get(end)
            prediction, proposed, accepted = 0, False, None
            if kind:
                names = self.role_names["post", 0]
                self._hydrate(node, names, end)
                with self.cache.forward(positions):
                    hidden = self.primitives.coda(node.carry)
                    prediction = int(self.runner.model.compute_logits(hidden)[0].argmax().item())
                self._snapshot(node, names, end)
                proposed = kind == "q1" or (kind == "q2" and prediction != lane.first_token)
                if kind == "final" and lane.first_token is not None:
                    if prediction == lane.first_token:
                        accepted = self.schedule.proposal_stage
                    elif lane.second_token is not None and prediction == lane.second_token:
                        accepted = self.schedule.second_stage
                        self.q2_acceptances += 1
                    else:
                        self.rejections += 1
            outcomes[lane.branch] = self.pipeline.PipelineResult(
                state=lane.branch, prediction=prediction, proposed=proposed,
                accepted_stage=accepted,
                proposal_action="argmax" if kind == "q2" and proposed else None)
        return [outcomes[lane.branch] for lane in lanes]

    def retain_branches(self, lanes, accepted_stage=None):
        self.nodes = retain_sparse_nodes(self.nodes, lanes)


@_inference_mode
def generate_incremental_loopspec(runner, prompt_ids: list[int], *, upstream_root: Path,
                                  max_new_tokens: int = 16, draft_depth: int = 1,
                                  second_step: int | None = None,
                                  eos_token_id: int | None = None, capacity: int = 256):
    """Native eager q1/q2 sparse-cache port, experimental until remote parity."""
    import torch
    from .inkling_baselines import load_loopspec
    if not prompt_ids or max_new_tokens < 1 or len(prompt_ids) + max_new_tokens + 1 > capacity:
        raise ValueError("Invalid prompt/generation capacity")
    pipeline = load_loopspec(upstream_root)
    torch.cuda.synchronize(runner.device)
    start = time.perf_counter()
    executor = IncrementalLoopSpecExecutor(
        runner, pipeline, prompt_ids, draft_depth=draft_depth, second_step=second_step,
        eos_token_id=eos_token_id, capacity=capacity)
    if executor.should_stop([executor.first]):
        tokens = [executor.first]
        executor.retain_branches(())
    else:
        tokens = pipeline.continue_pipelined(executor.first, max_new_tokens, executor)
    torch.cuda.synchronize(runner.device)
    return {"method": "loopspec", "backend": "native_incremental_eager_experimental",
            "token_ids": tokens, "diagnostic_wall_s": time.perf_counter() - start,
            "formal_speed_eligible": False, "cache_layouts": executor.cache.layout_audit,
            "trace": {"cycles": executor.cycles, "rejections": executor.rejections,
                      "q2_acceptances": executor.q2_acceptances}}


def main():
    import argparse
    import json
    from .inkling_baselines import VLLMFullPrefixOracle, generate_reference
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt-ids', type=Path, required=True)
    parser.add_argument('--upstream-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-new-tokens', type=int, default=8)
    parser.add_argument('--max-model-len', type=int, default=1024)
    parser.add_argument('--capacity', type=int, default=256)
    parser.add_argument('--eos-token-id', type=int)
    args = parser.parse_args()
    prompt = json.loads(args.prompt_ids.read_text())
    oracle = VLLMFullPrefixOracle(args.model, max_model_len=args.max_model_len)
    native = generate_reference('ar', oracle, prompt, upstream_root=args.upstream_root,
                                max_new_tokens=args.max_new_tokens, eos_token_id=args.eos_token_id)
    rows = {'native_ar': native}
    print('::orx:: '+json.dumps({'phase':'incremental_pilot','step':1,'of':5}),flush=True)
    # Save every successfully completed mode before attempting the next one.
    # A later failure leaves the preceding actual streams reviewable.
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2) + '\n')
    save()
    for completed, (name, function, extra) in enumerate((
        ('incremental_ar', generate_incremental_ar, {}),
        ('wavefront_d1', generate_incremental_wavefront, {'upstream_root': args.upstream_root}),
        ('loopspec_q1', generate_incremental_loopspec, {'upstream_root': args.upstream_root}),
        ('loopspec_q2', generate_incremental_loopspec, {'upstream_root': args.upstream_root, 'second_step': 2}),
    ),2):
        row = function(oracle.runner, prompt, max_new_tokens=args.max_new_tokens,
                       capacity=args.capacity, eos_token_id=args.eos_token_id, **extra)
        row['native_ar_parity'] = row['token_ids'] == native['token_ids']
        rows[name] = row
        save()
        print(json.dumps({'mode': name, 'parity': row['native_ar_parity'], 'tokens': row['token_ids']}), flush=True)
        print('::orx:: '+json.dumps({'phase':'incremental_pilot','step':completed,'of':5,
              'm':{'min_exact_rate':min(float(v['native_ar_parity']) for k,v in rows.items() if k!='native_ar')}}),flush=True)
        if not row['native_ar_parity']:
            raise SystemExit(2)


if __name__ == '__main__':
    main()
