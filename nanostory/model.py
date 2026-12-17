"""A small GPT-style transformer, written from scratch.
 
The model reads a sequence of token ids and, at every position, predicts
which token comes next.
 
    token ids -> embeddings -> [transformer block] x N -> layer norm -> logits

Three parts can be switched between the original GPT-2 design and the newer
Llama-style design (see ARCHS at the bottom for the named combinations):

    norm  "layernorm" (GPT-2)        or "rmsnorm" (Llama)
    pos   "learned" position table   or "rope" (rotary position embeddings)
    mlp   "gelu" (GPT-2)             or "swiglu" (Llama)
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4096  
    block_size: int = 256  
    n_layer: int = 9         
    n_head: int = 6        
    n_embd: int = 288        
    dropout: float = 0.0     

    norm: str = "layernorm"  # "layernorm" | "rmsnorm"
    pos: str = "learned"     # "learned" | "rope"
    mlp: str = "gelu"        # "gelu" | "swiglu"
    rope_base: float = 10000.0


def make_norm(cfg):
    if cfg.norm == "layernorm":
        return nn.LayerNorm(cfg.n_embd)
    if cfg.norm == "rmsnorm":
        return nn.RMSNorm(cfg.n_embd)
    raise ValueError(f"unknown norm: {cfg.norm}")


# ---------------------------------------------------------------------------
# Rotary position embeddings (RoPE)
# ---------------------------------------------------------------------------

def rope_angles(head_dim, block_size, base):
    """Precompute cos/sin of the rotation angle for every (position, pair)."""
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(block_size).float()
    angles = torch.outer(positions, freqs)  # (block_size, head_dim/2)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate each pair of dimensions of x by its position's angle.

    x: (B, n_head, T, head_dim). Pairs are (dim i, dim i + head_dim/2), the
    "half-split" layout used by Llama and GPT-NeoX.
    """
    T = x.size(2)
    cos, sin = cos[:T], sin[:T]
    x1, x2 = x.float().chunk(2, dim=-1)
    # 2D rotation: (x1, x2) -> (x1 cos - x2 sin, x1 sin + x2 cos)
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.type_as(x)  # back to bf16 under autocast


class CausalSelfAttention(nn.Module):
    """Lets each token look at earlier tokens and pull in information.

    "Causal" means a token can only attend to itself and tokens before it,
    never after. Otherwise it could cheat by peeking at the answer.
    """

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x, rope=None):
        B, T, C = x.shape  # batch, time (sequence length), channels (n_embd)
        q, k, v = self.qkv(x).split(C, dim=2)

        # Reshape to (B, n_head, T, head_dim) so each head works independently.
        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        # RoPE
        if rope is not None:
            cos, sin = rope
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        # softmax(q @ k^T / sqrt(head_dim)) @ v, with future positions masked.
        # PyTorch's fused version is much faster and uses less memory than
        # writing it out by hand (it uses FlashAttention on your GPU).
        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """A small feed-forward network

    gelu:   proj(gelu(fc(x)))                hidden size 4 * n_embd
    swiglu: proj(silu(gate(x)) * fc(x))      hidden size 8/3 * n_embd
    """

    def __init__(self, cfg):
        super().__init__()
        self.kind = cfg.mlp
        if cfg.mlp == "gelu":
            hidden = 4 * cfg.n_embd
        elif cfg.mlp == "swiglu":
            hidden = int(8 * cfg.n_embd / 3)
            self.gate = nn.Linear(cfg.n_embd, hidden, bias=False)
        else:
            raise ValueError(f"unknown mlp: {cfg.mlp}")
        self.fc = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.proj = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        if self.kind == "swiglu":
            h = F.silu(self.gate(x)) * self.fc(x)
        else:
            h = F.gelu(self.fc(x))
        return self.drop(self.proj(h))


class Block(nn.Module):
    """Single transformer block: attention, then MLP, each with a residual."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x, rope=None):
        x = x + self.attn(self.ln1(x), rope)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # what each token is
        if cfg.pos == "learned":
            self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)  # where it is
        elif cfg.pos == "rope":
            # No position table: position enters inside attention instead.
            # The angles are fixed, not learned, so they're stored as buffers
            cos, sin = rope_angles(cfg.n_embd // cfg.n_head, cfg.block_size, cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            raise ValueError(f"unknown pos: {cfg.pos}")
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = make_norm(cfg)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying: the input embedding and the output layer share one
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2 trick: shrink the layers that write into the residual stream,
        # so the sum over many blocks doesn't grow too large at the start.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())  # tied weights count once

    def forward(self, idx, targets=None):
        """idx: (B, T) token ids. targets: (B, T) the next token at each spot.

        Returns logits (B, T, vocab_size) and, if targets are given, the
        average cross-entropy loss.
        """
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence of {T} > block_size"

        x = self.tok_emb(idx)
        rope = None
        if self.cfg.pos == "learned":
            x = x + self.pos_emb(torch.arange(T, device=idx.device))
        else:
            rope = (self.rope_cos, self.rope_sin)
        x = self.drop(x)

        for block in self.blocks:
            x = block(x, rope)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_token=None):
        """Extend idx (B, T) one token at a time by sampling from the model."""
        for _ in range(max_new_tokens):
            # Only the last block_size tokens fit in the context window.
            context = idx[:, -self.cfg.block_size :]
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature  # scores for the next token

            if top_k is not None:
                # Ignore everything except the k most likely tokens.
                kth = torch.topk(logits, top_k).values[:, [-1]]
                logits[logits < kth] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if stop_token is not None and (next_id == stop_token).all():
                break
        return idx


# Named architectures, used with `python -m nanostory.train --arch <name>`.
# Each step adds one change, so their effects can be measured one at a time.
ARCHS = {
    "baseline": dict(norm="layernorm", pos="learned", mlp="gelu"),  # GPT-2 style
    "rmsnorm":  dict(norm="rmsnorm",   pos="learned", mlp="gelu"),
    "rope":     dict(norm="rmsnorm",   pos="rope",    mlp="gelu"),
    "modern":   dict(norm="rmsnorm",   pos="rope",    mlp="swiglu"),  # Llama style
}


if __name__ == "__main__":

    # TEST 
    for name, arch in ARCHS.items():
        cfg = GPTConfig(**arch)
        model = GPT(cfg)
        idx = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
        targets = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
        _, loss = model(idx, targets)
        print(f"{name:9s} parameters: {model.num_params():,} | initial loss {loss.item():.3f}")