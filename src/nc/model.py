"""A small decoder-only transformer over raw bytes.

Input: a sequence of byte values (0..255). Output: for every position, 256
scores (logits) for what the *next* byte will be. Softmax of the logits is the
probability table the arithmetic coder will use.

Shapes used in comments: B = batch size, T = sequence length, C = model width
(d_model), H = number of attention heads.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

VOCAB_SIZE = 256  # one token per byte value; no tokenizer


@dataclass
class ModelConfig:
    n_layers: int = 2
    d_model: int = 64
    n_heads: int = 2
    context: int = 128  # longest sequence the model can see, in bytes
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")


class CausalSelfAttention(nn.Module):
    """Lets every position gather information from itself and earlier positions.

    Each position produces three vectors from its current representation:
      - a query: "what am I looking for?"
      - a key:   "what do I contain?"
      - a value: "what do I hand over if someone attends to me?"
    Position t scores every position s by the dot product query_t . key_s,
    turns the scores into weights with softmax, and takes the weighted average
    of the values. "Causal" means scores for s > t are forced to -infinity
    before the softmax, so position t cannot see the future. Without that the
    model could read the byte it is supposed to predict.

    "Multi-head" means C is split into H smaller pieces that attend
    independently, so one head can track, say, the previous byte while another
    looks for the matching opening bracket.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.dropout = cfg.dropout
        # One linear layer produces query, key and value together (3 * C outputs).
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        # Mixes the heads' results back into one C-wide vector.
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, H, T, C/H): each head becomes its own "batch" dimension.
        q = q.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        k = k.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        v = v.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)

        # Computes softmax(q @ k^T / sqrt(C/H) + causal mask) @ v. The division by
        # sqrt of the head width keeps the scores at a scale where softmax is not
        # saturated. is_causal=True applies the "no looking ahead" mask.
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )

        # (B, H, T, C/H) -> (B, T, C): put the heads back side by side.
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    """Per-position feed-forward network: widen 4x, GELU, narrow back.

    Attention moves information between positions; this processes it in place.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """One transformer layer, pre-norm: x + attn(norm(x)), then x + mlp(norm(x)).

    The `x + ...` is a residual connection: each sub-layer only adds a correction
    to a running "stream" of information, which keeps gradients flowing in deep
    stacks. Pre-norm (normalising the input of each sub-layer, not the output)
    trains more stably than the original post-norm arrangement.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ByteTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(VOCAB_SIZE, cfg.d_model)
        # Attention itself has no notion of order, so each position gets a learned
        # vector added to say where it is. (Rotary embeddings are a later upgrade.)
        self.pos_emb = nn.Embedding(cfg.context, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, VOCAB_SIZE, bias=False)
        # Weight tying: the output layer reuses the input embedding matrix. Scoring
        # "how much does this vector look like byte b's embedding" is a sensible
        # output rule, and it saves 256 * C parameters.
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # The last layer of each residual branch starts smaller, scaled by depth,
        # so the sum of all branches starts with roughly unit variance.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # Small weights (std 0.02) make the initial logits nearly equal, so the
        # model starts out predicting "any byte is equally likely": loss ln(256).
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        # parameters() yields the tied matrix once, so this is the true count.
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: Tensor) -> Tensor:
        """idx: (B, T) integer byte values. Returns logits (B, T, 256).

        logits[:, t] is the prediction for the byte at position t + 1.
        """
        _, T = idx.shape
        if self.cfg.context < T:
            raise ValueError(f"sequence length {T} exceeds context {self.cfg.context}")
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm_f(x))


def loss_nats(logits: Tensor, targets: Tensor) -> Tensor:
    """Mean cross-entropy in nats: the average of -ln p(correct next byte)."""
    return F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))


def nats_to_bits(nats: float) -> float:
    """Convert a loss in nats to bits. Per byte, this is the compression rate."""
    return nats / math.log(2)
