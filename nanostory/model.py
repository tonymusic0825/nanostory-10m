"""A small GPT-style transformer, written from scratch.
 
The model reads a sequence of token ids and, at every position, predicts
which token comes next.
 
    token ids -> embeddings -> [transformer block] x N -> layer norm -> logits
"""

import math
from dataclasses import dataclass
import torch
import torch.nn as nn 
import torch.nn.functional as F

@dataclass
class GPTConfig:
    vocab_size: int = 4096  
    block_size: int = 256    # Context size 
    n_layer: int = 9        
    n_head: int = 6         
    n_embd: int = 288        
    dropout: float = 0.0     

class CausalSelfAttention(nn.Module):
    """Industry standard causal-self attention layer"""
 
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)
 
    def forward(self, x):
        B, T, C = x.shape  # batch, time (sequence length), channels (n_embd)
        q, k, v = self.qkv(x).split(C, dim=2)
 
        # Reshape to (B, n_head, T, head_dim) so each head works independently.
        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)
 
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
    """Small FeedForward Network"""
 
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
 
    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))

class Block(nn.Module):
    """Single transformer block: attention, then MLP, each with a residual."""
 
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)
 
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class NanoStory(nn.Module):
    """NanoStory Full Model"""
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd) 
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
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
 
    def num_params(self, include_pos_emb=True):
        n = sum(p.numel() for p in self.parameters())  # tied weights count once
        if not include_pos_emb:
            n -= self.pos_emb.weight.numel()
        return n
 
    def forward(self, idx, targets=None):
        """idx: (B, T) token ids. targets: (B, T) the next token at each spot.
 
        Returns logits (B, T, vocab_size) and, if targets are given, the
        average cross-entropy loss.
        """
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence of {T} > block_size"
        pos = torch.arange(T, device=idx.device)
 
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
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

if __name__ == "__main__":
    
    # TEST
    cfg = GPTConfig()
    model = NanoStory(cfg)
    print(f"parameters: {model.num_params():,}")
 
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    targets = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    logits, loss = model(idx, targets=targets)
    print(f"logits shape: {tuple(logits.shape)}")
    print(f"initial loss: {loss.item():.3f} (expected ~{math.log(cfg.vocab_size):.3f})")