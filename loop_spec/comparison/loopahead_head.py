"""Official LoopAhead LAD, copied from upstream drafter.py (first two classes).
Source: https://github.com/zixuan264/LoopAhead
Revision: 562719e77e944e9e3df2365a98dcd54c3b8cf51c
Only upstream utility constants are inlined. Features are normalized target states;
embedding/head are frozen full target matrices, not Phase3 distilled heads.
"""
import torch
from torch import nn
from torch.nn import functional as F
DEPTHS = {"r1": 1, "r2": 2, "r4": 4, "r12": 2, "delta12": 2}
DEPTH_INDEX = {1: 0, 2: 1, 4: 2}


class DraftBlock(nn.Module):

    def __init__(self, dim, intermediate, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.RMSNorm(dim, eps=1e-06)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attention_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim, eps=1e-06)
        self.gate = nn.Linear(dim, intermediate, bias=False)
        self.up = nn.Linear(dim, intermediate, bias=False)
        self.down = nn.Linear(intermediate, dim, bias=False)

    def forward(self, x):
        (b, length, dim) = x.shape
        (q, k, v) = (
            self.qkv(self.norm1(x)).view(b, length, 3, self.heads, dim // self.heads).unbind(2)
        )
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        x = x + self.attention_out(y.transpose(1, 2).reshape(b, length, dim))
        z = self.norm2(x)
        return x + self.down(F.silu(self.gate(z)) * self.up(z))


class BlockDrafter(nn.Module):

    def __init__(self, config, variant, embedding_weight, head_weight):
        super().__init__()
        self.config = dict(config)
        self.variant = variant
        self.depth = DEPTHS[variant]
        self.register_buffer("embedding_weight", embedding_weight.detach(), persistent=False)
        self.register_buffer("head_weight", head_weight.detach(), persistent=False)
        (dim, target_dim) = (config["hidden_size"], head_weight.shape[1])
        self.fuse = nn.Linear(2 * target_dim, dim, bias=False)
        self.anchor_projection = nn.Linear(target_dim, dim, bias=False)
        self.position = nn.Embedding(config["window"] + config["max_drafts"], dim)
        self.depth_embedding = nn.Embedding(4, dim)
        self.blocks = nn.ModuleList(
            [
                DraftBlock(dim, config["intermediate_size"], config["num_heads"])
                for _ in range(config["num_layers"])
            ]
        )
        self.norm = nn.RMSNorm(dim, eps=1e-06)
        self.output = nn.Linear(dim, target_dim, bias=False)
        nn.init.normal_(self.position.weight, std=0.02)
        nn.init.normal_(self.depth_embedding.weight, std=0.02)
        nn.init.zeros_(self.output.weight)

    def hidden_states(self, features, anchors, horizons=None):
        horizons = self.config["max_drafts"] if horizons is None else horizons
        index = DEPTH_INDEX[self.depth]
        current = features[:, :, index]
        if self.variant == "r12":
            previous = features[:, :, 0]
        elif self.variant == "delta12":
            previous = current - features[:, :, 0]
        else:
            previous = current
        window = current.shape[1]
        positions = self.position.weight
        memory = self.fuse(torch.cat([current, previous], dim=-1))
        memory = memory + positions[:window]
        anchor = self.anchor_projection(F.embedding(anchors, self.embedding_weight))
        queries = (
            anchor[:, None]
            + memory[:, -1:]
            + positions[window : window + horizons]
            + self.depth_embedding.weight[self.depth - 1]
        )
        x = torch.cat([memory, queries], dim=1)
        for layer in self.blocks:
            x = layer(x)
        return current[:, -1:] + self.output(self.norm(x[:, window:]))

    def forward(self, features, anchors, horizons=None):
        return F.linear(self.hidden_states(features, anchors, horizons), self.head_weight)



def load_adapted_head(checkpoint, embedding_weight, head_weight, *, model_kind):
    """Load our newly trained head; reject another architecture's checkpoint."""
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['target']['model_kind'] != model_kind:
        raise ValueError('LAD checkpoint belongs to a different target architecture')
    if saved['upstream'] != '562719e77e944e9e3df2365a98dcd54c3b8cf51c':
        raise ValueError('LAD checkpoint source revision mismatch')
    model = make_drafter(saved['config'], saved['variant'], embedding_weight, head_weight)
    model.load_state_dict(saved['model'])
    return model.to(embedding_weight.device).eval().requires_grad_(False)


class SoftcappedDrafter(BlockDrafter):
    """Inkling adaptation: preserve the target's fixed monotonic logit softcap."""
    def forward(self, features, anchors, horizons=None):
        logits = super().forward(features, anchors, horizons)
        cap = float(self.config['readout_softcap'])
        return cap * torch.tanh(logits.float() / cap)


def make_drafter(config, variant, embedding_weight, head_weight):
    cls = SoftcappedDrafter if config.get('readout_softcap', 0) else BlockDrafter
    return cls(config, variant, embedding_weight, head_weight)
