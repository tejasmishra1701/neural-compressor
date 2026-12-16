"""Run the model one byte at a time without redoing earlier work (a key-value cache).

The problem: to predict byte t + 1, model.forward() processes all t bytes
again, although nothing about bytes 0..t-1 has changed. For a 4,096-byte chunk
that is thousands of times more work than needed.

What can be reused: in a causal model, the representation of position s
depends only on positions <= s, so it never changes once computed. The only
thing later positions ever read from position s is its attention *key* and
*value* in each layer. So keep those (the "KV cache"). Feeding one new byte
then costs: one embedding, and per layer one query compared against the stored
keys, plus the per-position MLP. One token of work instead of t.

What happens when the context is full: positions are learned absolute
embeddings, so the stored keys and values are tied to their positions and
cannot simply be shifted along. Instead the oldest half is dropped, and the
cache is rebuilt from the newest half in one ordinary batched pass. The model
therefore always sees between context/2 and context bytes of history.

The encoder and decoder each drive a Stepper the same way, so they perform
the same floating-point operations in the same order: same batch size, same
cache contents, rebuilds at the same positions.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from nc.model import Block, ByteTransformer


class Stepper:
    """Incremental inference for `batch` independent byte sequences in parallel."""

    def __init__(self, model: ByteTransformer, batch: int) -> None:
        cfg = model.cfg
        if cfg.context < 2:
            raise ValueError("context must be at least 2 for incremental stepping")
        self.model = model
        self.blocks = [b for b in model.blocks if isinstance(b, Block)]
        self.batch = batch
        self.context = cfg.context
        self.keep = cfg.context // 2  # how many of the newest bytes survive a rebuild
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        shape = (batch, cfg.n_heads, cfg.context, self.head_dim)
        # One key store and one value store per layer, filled left to right.
        self.keys = [torch.zeros(shape) for _ in self.blocks]
        self.values = [torch.zeros(shape) for _ in self.blocks]
        # The bytes currently in the window, needed to rebuild the cache.
        self.tokens = torch.zeros((batch, cfg.context), dtype=torch.long)
        self.n = 0  # positions filled so far

    def _split_heads(self, t: Tensor) -> Tensor:
        """(B, T, C) -> (B, H, T, C/H)"""
        B, T, _ = t.shape
        return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def _rebuild(self) -> None:
        """Window full: keep the newest half, recompute its keys and values at positions 0.."""
        m = self.model
        h = self.keep
        kept = self.tokens[:, self.context - h :].clone()
        x = m.tok_emb(kept) + m.pos_emb(torch.arange(h))
        for i, block in enumerate(self.blocks):
            q, k, v = block.attn.qkv(block.norm1(x)).split(x.shape[-1], dim=2)
            q, k, v = self._split_heads(q), self._split_heads(k), self._split_heads(v)
            self.keys[i][:, :, :h] = k
            self.values[i][:, :, :h] = v
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y = y.transpose(1, 2).reshape(x.shape)
            x = x + block.attn.proj(y)
            x = x + block.mlp(block.norm2(x))
        self.tokens[:, :h] = kept
        self.n = h

    def feed(self, tokens: Tensor) -> Tensor:
        """Append one byte per sequence. tokens: (B,). Returns logits (B, 256)
        for the byte that follows it."""
        if self.n == self.context:
            self._rebuild()
        m, n = self.model, self.n
        self.tokens[:, n] = tokens
        # (B, 1, C): the new byte at position n.
        x = (m.tok_emb(tokens) + m.pos_emb.weight[n])[:, None, :]
        for i, block in enumerate(self.blocks):
            q, k, v = block.attn.qkv(block.norm1(x)).split(x.shape[-1], dim=2)
            q, k, v = self._split_heads(q), self._split_heads(k), self._split_heads(v)
            self.keys[i][:, :, n : n + 1] = k
            self.values[i][:, :, n : n + 1] = v
            # The new position attends to everything stored so far, itself included.
            # No mask is needed: nothing later than position n exists yet.
            y = F.scaled_dot_product_attention(
                q, self.keys[i][:, :, : n + 1], self.values[i][:, :, : n + 1]
            )
            y = y.transpose(1, 2).reshape(x.shape)
            x = x + block.attn.proj(y)
            x = x + block.mlp(block.norm2(x))
        self.n = n + 1
        return m.head(m.norm_f(x))[:, 0]


def window_starts(length: int, context: int) -> list[int]:
    """For each fed position j in 0..length-1, the index where its window begins.

    This is the Stepper's window policy written out plainly: start at 0, and each
    time `context` positions are filled, drop all but the newest context // 2.
    The byte fed at j is predicted-from window tokens[start : j + 1].
    """
    keep = context // 2
    starts = []
    start, n = 0, 0
    for j in range(length):
        if n == context:
            start = j - keep
            n = keep
        starts.append(start)
        n += 1
    return starts
