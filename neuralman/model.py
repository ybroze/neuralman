"""A small causal transformer over APU events.

Nothing novel: a decoder-only GPT, because the task is exactly next-token
prediction over a ~700-symbol language. It is deliberately small. The corpus is
about ten million tokens, so a model with hundreds of millions of parameters
would simply memorize Mega Man 2 and hand it back, which is a worse outcome
than a model that has had to generalize.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    vocab_size: int = 768
    block_size: int = 512
    layers: int = 6
    heads: int = 6
    dim: int = 384
    dropout: float = 0.15

    def __post_init__(self):
        if self.dim % self.heads:
            raise ValueError(f"dim {self.dim} must divide into {self.heads} heads")


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        batch, time, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=2)
        shape = (batch, time, self.heads, dim // self.heads)
        q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))
        # Fused kernel; also handles the causal mask, so we never build one.
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        out = out.transpose(1, 2).contiguous().view(batch, time, dim)
        return self.resid_drop(self.proj(out))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.dim)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.dim)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.dim, 4 * cfg.dim, bias=False),
            nn.GELU(),
            nn.Linear(4 * cfg.dim, cfg.dim, bias=False),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class NesGPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.positions = nn.Embedding(cfg.block_size, cfg.dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.ln_f = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.head.weight = self.tokens.weight  # tied

        self.apply(self._init)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                # Scale residual paths by depth, as in GPT-2.
                nn.init.normal_(param, std=0.02 / math.sqrt(2 * cfg.layers))

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    @property
    def parameter_count(self) -> int:
        """Trainable parameters, not double-counting the tied head."""
        return sum(p.numel() for p in self.parameters()) - self.head.weight.numel()

    def forward(self, idx, targets=None):
        _, time = idx.shape
        if time > self.cfg.block_size:
            raise ValueError(f"sequence of {time} exceeds block size {self.cfg.block_size}")
        pos = torch.arange(time, device=idx.device)
        x = self.drop(self.tokens(idx) + self.positions(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
        )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, stop=None):
        """Sample a continuation, cropping context to the block size as it grows."""
        self.eval()
        finished = torch.zeros(len(idx), dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            window = idx[:, -self.cfg.block_size :]
            logits, _ = self(window)
            logits = logits[:, -1, :] / max(temperature, 1e-6)

            if top_k:
                kth = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth, -float("inf"))
            if top_p:
                logits = _nucleus(logits, top_p)

            nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
            if stop is not None:
                # Rows finish at different steps, so the stop has to be
                # remembered per row; `decode` truncates each one at its own.
                finished |= nxt.squeeze(1) == stop
                if finished.all():
                    break
        return idx


def _nucleus(logits, top_p):
    """Keep the smallest set of tokens whose probabilities reach top_p."""
    ordered, order = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(ordered, dim=-1)
    # Shifted cumulative sum, so the most likely token always survives.
    drop = probs.cumsum(dim=-1) - probs > top_p
    return logits.masked_fill(torch.zeros_like(drop).scatter(1, order, drop), -float("inf"))


def best_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
