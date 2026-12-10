"""Eager Inkling prelude / single-pass / coda primitives for backend development.

Call ONLY under a native vLLM forward context with correctly provisioned KV and
sconv metadata. These functions do real native layer work. They do NOT allocate,
fork or roll back physical caches; clone/select operate on AttnRes carry only.
No complete incremental generation backend is claimed by this module.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any


@dataclass
class InklingCarry:
    stack: Any                 # [blocks+1,T,D], includes complete/partial AttnRes
    num_blocks: int
    prelude_blocks: int
    prelude_partial: Any       # [T,D]
    prelude_dests: Any         # [queries,T,D]
    bank: Any                  # preceding recurrent pass messages, or None
    inputs: Any                # [queries,T,D], current layer's prepared attention
    positions: Any             # [T]
    depth: int                 # number of completed recurrent passes

    def clone(self) -> "InklingCarry":
        return self.select(None)

    def select(self, rows) -> "InklingCarry":
        """Copy token rows, for branch carry or same-depth grouping.

        This is NOT KV/sconv rollback. Physical cache context must be selected
        independently and consistently by the caller before any native layer.
        """
        def token(x):
            if x is None:
                return None
            return x.clone() if rows is None else x.index_select(0, rows).clone()
        def query(x):
            if x is None:
                return None
            return x.clone() if rows is None else x.index_select(1, rows).clone()
        return InklingCarry(query(self.stack), self.num_blocks, self.prelude_blocks,
                            token(self.prelude_partial), query(self.prelude_dests),
                            query(self.bank), query(self.inputs), token(self.positions), self.depth)


class InklingRecurrentPrimitives:
    """Borrow native weights/operators, preserve full AttnRes recurrent carry.

    The scalar pass_idx restriction is respected: one advance call processes
    token rows of a SINGLE depth. A mixed-depth scheduler must group rows first.
    Each pass leaves coda-ready inputs. This changes only a discarded mix at an
    intermediate pass's last layer: the next pass explicitly restores prelude
    inputs, as in native loop.py:355-374. Numerical parity still needs GPU checks.
    """
    def __init__(self, loop_model):
        self.model = loop_model
        self.total_depth = int(loop_model.config.num_loop_passes)

    def _plan(self, tokens):
        from vllm.models.inkling2.nvidia.sconv import conv_metadata
        workspace = self.model.allreduce_workspace
        if workspace is not None and conv_metadata(self.model.layers[0].conv_state) is not None:
            return workspace.plan(tokens)
        return [(False, False)] * 2

    def prelude(self, positions, inputs_embeds) -> InklingCarry:
        from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
        model = self.model
        tokens, hidden = inputs_embeds.shape
        stack = inputs_embeds.new_empty((model._max_loop_blocks() + 1, tokens, hidden))
        stack[0].copy_(inputs_embeds)
        count, inputs = 0, None
        tau, plan = model._log_scaling_tau(positions), self._plan(tokens)
        for i in range(model.loop_core.start):
            nxt = i + 1
            count, inputs = model._run_layer(
                i, 0, stack, count, inputs, None,
                model.attn_res.attn_queries[nxt - 1], model.layers[nxt].attn_norm,
                positions, tau, plan)
        partial = stack[count].clone()
        dests = attn_res(stack[:count], partial, None,
                         model.attn_res.attn_queries[model.loop_core.start - 1],
                         None, 0.0, True)
        return InklingCarry(stack, count, count, partial, dests,
                            None, inputs, positions.clone(), 0)

    def advance(self, carry: InklingCarry) -> InklingCarry:
        """Mutate one same-depth group through exactly one native recurrent pass."""
        model = self.model
        if not 0 <= carry.depth < self.total_depth:
            raise ValueError("recurrent depth outside target model")
        if carry.depth:
            carry.bank = carry.stack[carry.prelude_blocks + 1:carry.num_blocks + 1].clone()
            carry.num_blocks = carry.prelude_blocks
            carry.stack[carry.num_blocks].copy_(carry.prelude_partial)
            carry.inputs = carry.prelude_dests
        tau = model._log_scaling_tau(carry.positions)
        plan = self._plan(carry.positions.numel())
        for i in model.loop_core:
            # A coda-ready mix is safe to preserve at every depth: recurrence
            # discards it and restarts from prelude_dests on the next advance.
            nxt = i + 1
            carry.num_blocks, carry.inputs = model._run_layer(
                i, carry.depth, carry.stack, carry.num_blocks, carry.inputs,
                carry.bank if carry.depth else None,
                model.attn_res.attn_queries[nxt - 1],
                None if carry.depth and nxt < model.loop_core.stop else model.layers[nxt].attn_norm,
                carry.positions, tau, plan)
        carry.depth += 1
        return carry

    def coda(self, carry: InklingCarry):
        """Run native coda on copied carry, preserving the recurrent continuation.

        Caller installs the author-specific coda KV+sconv timeline: WaveFront
        shares one causal coda timeline; LoopSpec separates post endpoints and
        branches. Do not infer timeline semantics from carry.depth alone.
        """
        model = self.model
        if not 1 <= carry.depth <= self.total_depth:
            raise ValueError("coda requires at least one completed recurrent pass")
        state = carry.clone()
        tau = model._log_scaling_tau(state.positions)
        plan = self._plan(state.positions.numel())
        for i in range(model.loop_core.stop, len(model.layers)):
            if i + 1 == len(model.layers):
                query, norm = model.attn_res.output_query, model.norm
            else:
                query, norm = model.attn_res.attn_queries[i], model.layers[i + 1].attn_norm
            state.num_blocks, state.inputs = model._run_layer(
                i, 0, state.stack, state.num_blocks, state.inputs, None,
                query, norm, state.positions, tau, plan)
        return state.inputs[0]
