"""Turn model logits into the integer frequency table the arithmetic coder needs.

This is the single place where floating point becomes integers. The encoder
and the decoder both call logits_to_cum(); as long as they feed it identical
logits they get identical tables, and from there on everything is integer
arithmetic that cannot drift.
"""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from nc.coder import MAX_TOTAL

NUM_SYMBOLS = 256
TOTAL = MAX_TOTAL  # every table sums to exactly 2^16


def logits_to_cum_batch(logits: Tensor) -> list[list[int]]:
    """Map (B, 256) logits to B cumulative tables, each 257 integers from 0 to TOTAL.

    Every byte gets a frequency of at least 1. A byte with frequency 0 could
    never be encoded, and the model being confidently wrong must cost bits, not
    break the file. The price is a floor on probability of 1/65536, i.e. no byte
    can ever cost more than 16 bits.
    """
    if logits.dim() != 2 or logits.shape[1] != NUM_SYMBOLS:
        raise ValueError(f"expected (B, {NUM_SYMBOLS}) logits, got shape {tuple(logits.shape)}")
    # float64 on CPU, always: the same precision and the same code path on both sides.
    x = logits.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("logits contain NaN or infinity")
    p = torch.softmax(x, dim=1)

    # Hand every byte 1 up front, then share out the remaining TOTAL - 256 in
    # proportion to p, rounding down. Rounding down means each row's sum can fall
    # short of TOTAL by up to 256.
    freqs = torch.floor(p * (TOTAL - NUM_SYMBOLS)).to(torch.int64) + 1
    # Give each row's shortfall to its most likely byte (argmax returns the first
    # index on ties, so this is deterministic). It is the byte most likely to
    # occur, so that is where the extra probability saves the most bits.
    top = torch.argmax(p, dim=1, keepdim=True)
    freqs.scatter_add_(1, top, TOTAL - freqs.sum(dim=1, keepdim=True))

    cum = torch.zeros((x.shape[0], NUM_SYMBOLS + 1), dtype=torch.int64)
    cum[:, 1:] = torch.cumsum(freqs, dim=1)
    return cum.tolist()


def logits_to_cum(logits: Tensor) -> list[int]:
    """One table from 256 logits; see logits_to_cum_batch."""
    if logits.shape != (NUM_SYMBOLS,):
        raise ValueError(f"expected {NUM_SYMBOLS} logits, got shape {tuple(logits.shape)}")
    return logits_to_cum_batch(logits[None, :])[0]


def symbol_bits(cum: Sequence[int], symbol: int) -> float:
    """Bits an ideal coder spends on `symbol` under this table: -log2(freq / total)."""
    return -math.log2((cum[symbol + 1] - cum[symbol]) / cum[-1])
